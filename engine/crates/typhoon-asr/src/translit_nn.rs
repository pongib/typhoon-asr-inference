//! The learned Latin -> Thai transliterator: a character-level Transformer trained by
//! `engine/tools/translit_train.py` (3 + 3 layers, d 256 by default; the recipe of the reference
//! Python pipeline, see `pipeline.rs`, on two public romanisation sets), run here with beam search so a
//! Latin-script keyword entry gets the Thai spellings the acoustic model is likely to emit.
//! Loads `models/translit/{config.json, vocab.json, model.safetensors}` (the PyTorch state dict as
//! exported: `nn.Transformer`, post-norm, ReLU, batch_first).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};

use crate::tensor::{LayerNorm, Linear, Mat};
use crate::weights::Weights;

#[derive(serde::Deserialize)]
struct Config {
    d_model: usize,
    n_heads: usize,
    n_layers: usize,
    ff: usize,
    max_pos: usize,
    pad: usize,
    bos: usize,
    eos: usize,
    max_src: usize,
    max_tgt: usize,
}

#[derive(serde::Deserialize)]
struct VocabFile {
    src: Vec<String>,
    tgt: Vec<String>,
}

struct Attention {
    in_proj: Linear, // [3d, d]
    out_proj: Linear,
    heads: usize,
}

struct EncLayer {
    sa: Attention,
    ff1: Linear,
    ff2: Linear,
    n1: LayerNorm,
    n2: LayerNorm,
}

struct DecLayer {
    sa: Attention,
    ca: Attention,
    ff1: Linear,
    ff2: Linear,
    n1: LayerNorm,
    n2: LayerNorm,
    n3: LayerNorm,
}

pub struct Transliterator {
    d: usize,
    src_emb: Vec<f32>, // [ns, d]
    tgt_emb: Vec<f32>, // [nt, d]
    pos: Vec<f32>,     // [max_pos, d]
    enc: Vec<EncLayer>,
    enc_norm: LayerNorm,
    dec: Vec<DecLayer>,
    dec_norm: LayerNorm,
    out: Linear,
    src_stoi: HashMap<char, usize>,
    tgt_itos: Vec<String>,
    pad: usize,
    bos: usize,
    eos: usize,
    max_src: usize,
    max_tgt: usize,
    max_pos: usize,
    cache: std::sync::Mutex<HashMap<(String, usize), Vec<(String, f32)>>>,
}

fn linear(w: &Weights, name: &str, out_f: usize, in_f: usize) -> Result<Linear> {
    let wt = w.get_checked(&format!("{name}.weight"), &[out_f, in_f])?;
    let b = w.get_checked(&format!("{name}.bias"), &[out_f])?;
    Ok(Linear::new(out_f, in_f, wt, Some(b)))
}

fn norm(w: &Weights, name: &str, d: usize) -> Result<LayerNorm> {
    Ok(LayerNorm::new(w.get_checked(&format!("{name}.weight"), &[d])?, w.get_checked(&format!("{name}.bias"), &[d])?))
}

fn attention(w: &Weights, name: &str, d: usize, heads: usize) -> Result<Attention> {
    let in_w = w.get_checked(&format!("{name}.in_proj_weight"), &[3 * d, d])?;
    let in_b = w.get_checked(&format!("{name}.in_proj_bias"), &[3 * d])?;
    Ok(Attention { in_proj: Linear::new(3 * d, d, in_w, Some(in_b)), out_proj: linear(w, &format!("{name}.out_proj"), d, d)?, heads })
}

impl Attention {
    /// `x` [n, d] queries, `kv` [m, d] keys/values (the same matrix for self-attention);
    /// `causal`: query i may only see keys <= i (n == m).
    fn forward(&self, x: &Mat, kv: &Mat, causal: bool) -> Mat {
        let d = x.cols;
        let h = self.heads;
        let dh = d / h;
        let (n, m) = (x.rows, kv.rows);
        let q_all = self.in_proj.forward(x); // [n, 3d]; only the q third is used from x
        let kv_all = if std::ptr::eq(x, kv) { None } else { Some(self.in_proj.forward(kv)) };
        let kv_ref = kv_all.as_ref().unwrap_or(&q_all);
        let scale = 1.0 / (dh as f32).sqrt();
        let mut out = Mat::zeros(n, d);
        let mut scores = vec![0.0f32; m];
        for i in 0..n {
            let qrow = &q_all.row(i)[..d];
            for hd in 0..h {
                let q = &qrow[hd * dh..(hd + 1) * dh];
                let mut mx = f32::NEG_INFINITY;
                let last = if causal { i + 1 } else { m };
                for j in 0..last {
                    let k = &kv_ref.row(j)[d + hd * dh..d + (hd + 1) * dh];
                    let s: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                    scores[j] = s;
                    mx = mx.max(s);
                }
                let mut z = 0.0f32;
                for j in 0..last {
                    scores[j] = (scores[j] - mx).exp();
                    z += scores[j];
                }
                let o = &mut out.row_mut(i)[hd * dh..(hd + 1) * dh];
                for j in 0..last {
                    let p = scores[j] / z;
                    let v = &kv_ref.row(j)[2 * d + hd * dh..2 * d + (hd + 1) * dh];
                    for (oo, vv) in o.iter_mut().zip(v) {
                        *oo += p * vv;
                    }
                }
            }
        }
        self.out_proj.forward(&out)
    }
}

fn add_inplace(a: &mut Mat, b: &Mat) {
    for (x, y) in a.data.iter_mut().zip(&b.data) {
        *x += y;
    }
}

fn relu_inplace(a: &mut Mat) {
    for x in a.data.iter_mut() {
        if *x < 0.0 {
            *x = 0.0;
        }
    }
}

impl Transliterator {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg: Config = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).with_context(|| format!("read {}", dir.join("config.json").display()))?)?;
        let vocab: VocabFile = serde_json::from_str(&std::fs::read_to_string(dir.join("vocab.json"))?)?;
        let w = Weights::open(&dir.join("model.safetensors"))?;
        let d = cfg.d_model;
        let (ns, nt) = (vocab.src.len(), vocab.tgt.len());
        let mut enc = Vec::new();
        for i in 0..cfg.n_layers {
            let p = format!("tf.encoder.layers.{i}");
            enc.push(EncLayer {
                sa: attention(&w, &format!("{p}.self_attn"), d, cfg.n_heads)?,
                ff1: linear(&w, &format!("{p}.linear1"), cfg.ff, d)?,
                ff2: linear(&w, &format!("{p}.linear2"), d, cfg.ff)?,
                n1: norm(&w, &format!("{p}.norm1"), d)?,
                n2: norm(&w, &format!("{p}.norm2"), d)?,
            });
        }
        let mut dec = Vec::new();
        for i in 0..cfg.n_layers {
            let p = format!("tf.decoder.layers.{i}");
            dec.push(DecLayer {
                sa: attention(&w, &format!("{p}.self_attn"), d, cfg.n_heads)?,
                ca: attention(&w, &format!("{p}.multihead_attn"), d, cfg.n_heads)?,
                ff1: linear(&w, &format!("{p}.linear1"), cfg.ff, d)?,
                ff2: linear(&w, &format!("{p}.linear2"), d, cfg.ff)?,
                n1: norm(&w, &format!("{p}.norm1"), d)?,
                n2: norm(&w, &format!("{p}.norm2"), d)?,
                n3: norm(&w, &format!("{p}.norm3"), d)?,
            });
        }
        let src_stoi = vocab.src.iter().enumerate().filter_map(|(i, s)| s.chars().next().filter(|_| s.chars().count() == 1).map(|c| (c, i))).collect();
        Ok(Transliterator {
            d,
            src_emb: w.get_checked("se.weight", &[ns, d])?,
            tgt_emb: w.get_checked("te.weight", &[nt, d])?,
            pos: w.get_checked("pos.weight", &[cfg.max_pos, d])?,
            enc,
            enc_norm: norm(&w, "tf.encoder.norm", d)?,
            dec,
            dec_norm: norm(&w, "tf.decoder.norm", d)?,
            out: linear(&w, "out", nt, d)?,
            src_stoi,
            tgt_itos: vocab.tgt,
            pad: cfg.pad,
            bos: cfg.bos,
            eos: cfg.eos,
            max_src: cfg.max_src,
            max_tgt: cfg.max_tgt,
            max_pos: cfg.max_pos,
            cache: Default::default(),
        })
    }

    fn embed(&self, table: &[f32], ids: &[usize]) -> Mat {
        let d = self.d;
        let scale = (d as f32).sqrt();
        let mut m = Mat::zeros(ids.len(), d);
        for (i, &id) in ids.iter().enumerate() {
            let row = m.row_mut(i);
            let e = &table[id * d..(id + 1) * d];
            let p = &self.pos[(i.min(self.max_pos - 1)) * d..(i.min(self.max_pos - 1) + 1) * d];
            for j in 0..d {
                row[j] = e[j] * scale + p[j];
            }
        }
        m
    }

    fn encode(&self, src: &[usize]) -> Mat {
        let mut x = self.embed(&self.src_emb, src);
        for l in &self.enc {
            let a = l.sa.forward(&x, &x, false);
            add_inplace(&mut x, &a);
            l.n1.forward_inplace(&mut x);
            let mut f = l.ff1.forward(&x);
            relu_inplace(&mut f);
            let f2 = l.ff2.forward(&f);
            add_inplace(&mut x, &f2);
            l.n2.forward_inplace(&mut x);
        }
        self.enc_norm.forward_inplace(&mut x);
        x
    }

    /// Log-probabilities of the next character after `prefix` (full decoder pass; sequences are
    /// a dozen characters, so no incremental state is kept). The reference `beam` is tested against.
    #[cfg(test)]
    fn next_logp(&self, mem: &Mat, prefix: &[usize]) -> Vec<f32> {
        let mut x = self.embed(&self.tgt_emb, prefix);
        for l in &self.dec {
            let a = l.sa.forward(&x, &x, true);
            add_inplace(&mut x, &a);
            l.n1.forward_inplace(&mut x);
            let c = l.ca.forward(&x, mem, false);
            add_inplace(&mut x, &c);
            l.n2.forward_inplace(&mut x);
            let mut f = l.ff1.forward(&x);
            relu_inplace(&mut f);
            let f2 = l.ff2.forward(&f);
            add_inplace(&mut x, &f2);
            l.n3.forward_inplace(&mut x);
        }
        self.dec_norm.forward_inplace(&mut x);
        let last = Mat::from_vec(1, self.d, x.row(x.rows - 1).to_vec());
        let logits = self.out.forward(&last);
        let row = logits.row(0);
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = row.iter().map(|v| (v - mx).exp()).sum();
        let lz = mx + z.ln();
        row.iter().map(|v| v - lz).collect()
    }

    /// Keys and values of the memory for every decoder layer's cross-attention (once per word).
    fn memory_kv(&self, mem: &Mat) -> Vec<(Mat, Mat)> {
        let d = self.d;
        self.dec
            .iter()
            .map(|l| {
                let p = l.ca.in_proj.forward(mem); // [m, 3d]
                let mut k = Mat::zeros(mem.rows, d);
                let mut v = Mat::zeros(mem.rows, d);
                for j in 0..mem.rows {
                    k.row_mut(j).copy_from_slice(&p.row(j)[d..2 * d]);
                    v.row_mut(j).copy_from_slice(&p.row(j)[2 * d..3 * d]);
                }
                (k, v)
            })
            .collect()
    }

    /// One decoder position with the self-attention keys / values of the earlier positions cached
    /// per layer (`cache[l]` = (K, V) rows); appends this position and returns log-probabilities of
    /// the next character. Equal to `next_logp` on the full prefix (causal attention makes earlier
    /// positions independent of later ones).
    fn step_cached(&self, mem_kv: &[(Mat, Mat)], cache: &mut [(Vec<f32>, Vec<f32>)], tok: usize, pos: usize) -> Vec<f32> {
        let d = self.d;
        let h = self.dec[0].sa.heads;
        let dh = d / h;
        let scale = 1.0 / (dh as f32).sqrt();
        let mut x = self.embed_at(&self.tgt_emb, tok, pos); // [1, d]
        for (l, layer) in self.dec.iter().enumerate() {
            // self-attention over the cached positions plus this one
            let qkv = layer.sa.in_proj.forward(&x);
            let (kc, vc) = &mut cache[l];
            kc.extend_from_slice(&qkv.row(0)[d..2 * d]);
            vc.extend_from_slice(&qkv.row(0)[2 * d..3 * d]);
            let n = kc.len() / d;
            let q = &qkv.row(0)[..d];
            let mut att = Mat::zeros(1, d);
            let mut sc = vec![0.0f32; n];
            for hd in 0..h {
                let qh = &q[hd * dh..(hd + 1) * dh];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..n {
                    let kh = &kc[j * d + hd * dh..j * d + (hd + 1) * dh];
                    let v: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                    sc[j] = v;
                    mx = mx.max(v);
                }
                let mut z = 0.0f32;
                for j in 0..n {
                    sc[j] = (sc[j] - mx).exp();
                    z += sc[j];
                }
                let o = &mut att.row_mut(0)[hd * dh..(hd + 1) * dh];
                for j in 0..n {
                    let pj = sc[j] / z;
                    let vh = &vc[j * d + hd * dh..j * d + (hd + 1) * dh];
                    for (oo, vv) in o.iter_mut().zip(vh) {
                        *oo += pj * vv;
                    }
                }
            }
            let a = layer.sa.out_proj.forward(&att);
            add_inplace(&mut x, &a);
            layer.n1.forward_inplace(&mut x);
            // cross-attention over the memory
            let qkv2 = layer.ca.in_proj.forward(&x);
            let (mk, mv) = &mem_kv[l];
            let m = mk.rows;
            let mut att2 = Mat::zeros(1, d);
            let mut sc2 = vec![0.0f32; m];
            for hd in 0..h {
                let qh = &qkv2.row(0)[hd * dh..(hd + 1) * dh];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..m {
                    let kh = &mk.row(j)[hd * dh..(hd + 1) * dh];
                    let v: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                    sc2[j] = v;
                    mx = mx.max(v);
                }
                let mut z = 0.0f32;
                for j in 0..m {
                    sc2[j] = (sc2[j] - mx).exp();
                    z += sc2[j];
                }
                let o = &mut att2.row_mut(0)[hd * dh..(hd + 1) * dh];
                for j in 0..m {
                    let pj = sc2[j] / z;
                    let vh = &mv.row(j)[hd * dh..(hd + 1) * dh];
                    for (oo, vv) in o.iter_mut().zip(vh) {
                        *oo += pj * vv;
                    }
                }
            }
            let c = layer.ca.out_proj.forward(&att2);
            add_inplace(&mut x, &c);
            layer.n2.forward_inplace(&mut x);
            let mut f = layer.ff1.forward(&x);
            relu_inplace(&mut f);
            let f2 = layer.ff2.forward(&f);
            add_inplace(&mut x, &f2);
            layer.n3.forward_inplace(&mut x);
        }
        self.dec_norm.forward_inplace(&mut x);
        let logits = self.out.forward(&x);
        let row = logits.row(0);
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = row.iter().map(|v| (v - mx).exp()).sum();
        let lz = mx + z.ln();
        row.iter().map(|v| v - lz).collect()
    }

    fn embed_at(&self, table: &[f32], id: usize, pos: usize) -> Mat {
        let d = self.d;
        let scale = (d as f32).sqrt();
        let mut m = Mat::zeros(1, d);
        let e = &table[id * d..(id + 1) * d];
        let pp = pos.min(self.max_pos - 1);
        let p = &self.pos[pp * d..(pp + 1) * d];
        for j in 0..d {
            m.row_mut(0)[j] = e[j] * scale + p[j];
        }
        m
    }

    /// Beam-`k` spellings of one lower-cased Latin word, best first, with their log-probabilities
    /// (the search of the training script's `beam`, with the decoder states cached per beam).
    pub fn word(&self, w: &str, k: usize) -> Vec<(String, f32)> {
        let key = (w.to_lowercase(), k);
        if let Some(v) = self.cache.lock().unwrap().get(&key) {
            return v.clone();
        }
        let mut src: Vec<usize> = key.0.chars().take(self.max_src).map(|c| self.src_stoi.get(&c).copied().unwrap_or(self.pad)).collect();
        src.push(self.eos);
        let mem = self.encode(&src);
        let mem_kv = self.memory_kv(&mem);
        type Cache = Vec<(Vec<f32>, Vec<f32>)>;
        let empty: Cache = vec![(Vec::new(), Vec::new()); self.dec.len()];
        // a beam: its ids, score, and the decoder cache after its last consumed position
        let mut beams: Vec<(Vec<usize>, f32, Cache)> = vec![(vec![self.bos], 0.0, empty)];
        let mut done: Vec<(Vec<usize>, f32)> = Vec::new();
        for _ in 0..self.max_tgt {
            // step every beam on its last id, collect candidates by parent
            let mut cand: Vec<(usize, usize, f32)> = Vec::new(); // (parent, next id, score)
            for (bi, (ids, lp, cache)) in beams.iter_mut().enumerate() {
                let pos = ids.len() - 1;
                let logp = self.step_cached(&mem_kv, cache, ids[pos], pos);
                let mut top: Vec<(usize, f32)> = logp.iter().cloned().enumerate().collect();
                top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                for &(i, v) in top.iter().take(k) {
                    cand.push((bi, i, *lp + v));
                }
            }
            cand.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
            let mut next: Vec<(Vec<usize>, f32, Cache)> = Vec::new();
            for (bi, i, sc) in cand {
                let mut ids = beams[bi].0.clone();
                ids.push(i);
                if i == self.eos {
                    done.push((ids, sc));
                } else {
                    next.push((ids, sc, beams[bi].2.clone()));
                }
                if next.len() >= k {
                    break;
                }
            }
            beams = next;
            if beams.is_empty() || done.len() >= 2 * k {
                break;
            }
        }
        let beams: Vec<(Vec<usize>, f32)> = beams.into_iter().map(|(ids, lp, _)| (ids, lp)).collect();
        done.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let pick = if done.is_empty() { beams } else { done };
        let out: Vec<(String, f32)> = pick.into_iter().take(k).map(|(ids, lp)| (ids.iter().filter(|&&i| i > 2).map(|&i| self.tgt_itos[i].as_str()).collect::<String>(), lp)).collect();
        self.cache.lock().unwrap().insert(key, out.clone());
        out
    }

    /// Thai-script aliases of a mixed-script entry: each Latin word -> its top-`k` spellings,
    /// digits spelled out, Thai parts kept, at most `max_alias` combinations.
    pub fn aliases(&self, entry: &str, k: usize, max_alias: usize) -> Vec<String> {
        let mut variants: Vec<String> = vec![String::new()];
        let mut cur = String::new();
        let mut kind_prev = 9u8;
        let mut parts: Vec<String> = Vec::new();
        for c in entry.chars() {
            let kind = if c.is_ascii_alphabetic() { 0 } else if c.is_ascii_digit() { 1 } else if c.is_whitespace() { 3 } else { 2 };
            if kind != kind_prev && !cur.is_empty() {
                parts.push(std::mem::take(&mut cur));
            }
            cur.push(c);
            kind_prev = kind;
        }
        if !cur.is_empty() {
            parts.push(cur);
        }
        for p in parts {
            let opts: Vec<String> = if p.chars().all(|c| c.is_ascii_alphabetic()) {
                let w = self.word(&p, k);
                if w.is_empty() { vec![p.clone()] } else { w.into_iter().map(|(s, _)| s).collect() }
            } else if p.chars().all(|c| c.is_ascii_digit()) {
                vec![p.chars().map(|c| crate::translit::word_to_thai(&c.to_string()).into_iter().next().unwrap_or_default()).collect()]
            } else if p.chars().any(|c| !c.is_ascii()) {
                vec![p.clone()]
            } else {
                vec![String::new()]
            };
            let mut next = Vec::new();
            for v in &variants {
                for o in &opts {
                    if next.len() >= max_alias {
                        break;
                    }
                    next.push(format!("{v}{o}"));
                }
            }
            variants = next;
        }
        let plain: String = entry.chars().filter(|c| !c.is_whitespace()).collect();
        let mut seen = std::collections::HashSet::new();
        variants.into_iter().filter(|v| !v.is_empty() && *v != plain && seen.insert(v.clone())).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_step_equals_full_pass() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/translit");
        if !dir.join("model.safetensors").exists() {
            return;
        }
        let t = Transliterator::load(&dir).unwrap();
        let mut src: Vec<usize> = "stanley".chars().map(|c| t.src_stoi[&c]).collect();
        src.push(t.eos);
        let mem = t.encode(&src);
        let mem_kv = t.memory_kv(&mem);
        let mut cache = vec![(Vec::new(), Vec::new()); t.dec.len()];
        let prefix = [t.bos, 10, 20, 30];
        for pos in 0..prefix.len() {
            let a = t.step_cached(&mem_kv, &mut cache, prefix[pos], pos);
            let b = t.next_logp(&mem, &prefix[..=pos]);
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() < 1e-3, "pos {pos}: {x} vs {y}");
            }
        }
    }

    #[test]
    fn spells_like_the_python_model() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/translit");
        if !dir.join("model.safetensors").exists() {
            return;
        }
        let t = Transliterator::load(&dir).unwrap();
        // the Python model's beam-3 output for models/translit as shipped (6 epochs): spelling and log-prob
        let cases: &[(&str, &[(&str, f32)])] = &[
            ("stanley", &[("สแตนลีย์", -0.86), ("สแตนเลย์", -1.73), ("สแตนเลย", -2.94)]),
            ("warorot", &[("วโรรส", -0.53), ("วโรโรจน์", -2.39), ("วโรรถ", -2.51)]),
            ("khlong", &[("คล่อง", -0.67), ("คลอง", -2.09), ("คล้อง", -2.53)]),
            ("toei", &[("เตย", -0.27), ("เต่ย", -3.59), ("เต๋ย", -3.92)]),
            ("chatuchak", &[("จตุจักร", -0.36), ("จาตุจักร", -3.45), ("จตุฉักร", -5.46)]),
            ("tbilisi", &[("บิลิซี", -2.25), ("บีลีซี", -3.1), ("ทิบิลิซี", -3.87)]),
            ("silicon", &[("ซิลิคอน", -0.25), ("ซิลิคัน", -4.52), ("ซิลิคอล", -5.04)]),
            ("valley", &[("วัลเลย์", -1.32), ("วาลเลย์", -1.88), ("วอลเลย์", -2.25)]),
            ("pomelo", &[("โปเมโล", -1.69), ("โพเมโล", -2.47), ("พอเมโล", -2.54)]),
            ("lvmh", &[("ลวีมีช", -2.46), ("ลวีมช์", -2.47), ("ลวีเอ็มช", -3.82)]),
        ];
        if std::fs::read_to_string(dir.join("config.json")).unwrap().contains("\"epochs\": 6") {
            for (w, want) in cases {
                let got = t.word(w, 3);
                let gs: Vec<&str> = got.iter().map(|(s, _)| s.as_str()).collect();
                let ws: Vec<&str> = want.iter().map(|(s, _)| *s).collect();
                assert_eq!(gs, ws, "{w}: {got:?}");
                for ((_, lp), (_, wl)) in got.iter().zip(want.iter()) {
                    assert!((lp - wl).abs() < 0.02, "{w}: {got:?}");
                }
            }
        }
        let w = t.word("stanley", 3);
        assert!(!w.is_empty());
        assert!(w.iter().all(|(s, _)| s.chars().all(|c| ('ก'..='๛').contains(&c) || c == ' ')), "{w:?}");
        let a = t.aliases("Khlong Toei", 3, 6);
        assert!(a.iter().any(|s| s.starts_with("คล")), "{a:?}");
        assert!(t.aliases("ฉะเชิงเทรา", 3, 6).is_empty());
    }
}
