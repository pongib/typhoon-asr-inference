//! The verified keyword pipeline: list entry -> surfaces (the spelling, the client's
//! spoken forms, Thai aliases of Latin words) -> one spot per entry on the CTC head (`kwspot`) ->
//! loose gates -> each survivor spliced alone into the transcript and judged by the verifier on
//! the spotter's numbers, both heads' second opinions (`score`) and cross-script similarity
//! (`xsim`) -> overlaps resolved by probability -> written in with edge snapping (`transplant`).
//! Without a verifier, fixed gates (tau / worst-piece floor / short penalty) decide instead.
//!
//! A port of the reference Python pipeline that the hybrid model's authors wrote for keyword
//! boosting (its `Booster`), on this engine's decodes; `kwspot`, `translit`, `translit_nn`,
//! `xsim`, `verify` and `transplant` are ports of its parts and say where they differ.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use anyhow::Result;

use crate::decoder::Decoded;
use crate::kws::{Entry, Hit};
use crate::kwspot::{self, FoldedPieces, Lattice, MarginStats, Spotted};
use crate::model::Model;
use crate::score::{ctc_loglik, PrefixStates, TdtScorer};
use crate::spm::SpmEncoder;
use crate::tensor::Mat;
use crate::translit_nn::Transliterator;
use crate::transplant::{self, CharFrames, Edit};
use crate::verify::{self, Evidence, Scored, Verifier};
use crate::xsim;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AliasMode {
    None,
    Rule,
    Nn,
    NnRule,
}

/// Knobs of the pipeline; the defaults are the reference pipeline's where this engine has the part.
#[derive(Clone, Debug)]
pub struct PipelineCfg {
    /// the spotter's limits (waiting on a character, skipped characters). `Booster::new` replaces them
    /// with the loaded verifier's (`verify::SpotterCfg`): the limits its training rows were dumped with
    pub spotter: verify::SpotterCfg,
    pub skip_pen_latin: Option<f32>,
    pub skip_pen_thai: Option<f32>,
    pub aliases: AliasMode,
    pub nn_k: usize,
    pub max_alias: usize,
    /// use the verifier when one is loaded (else the fixed gates below)
    pub verify: bool,
    /// edge snapping of the written keyword (0, 1, 2)
    pub snap: u8,
    /// fixed gates (no verifier): per-character score thresholds, worst-piece floor, short penalty
    pub tau: f32,
    pub tau_latin: f32,
    pub floor: f32,
    pub floor_per_char: f32,
    pub short_pen: f32,
    pub short_len: usize,
    /// tokens of context on each side of a splice inside the transducer window
    pub window_ctx: usize,
    /// verifier thresholds; `None` = the verifier file's (`TYPHOON_KWS_THETA=thai[,latin]` fills them
    /// in when the caller left them unset)
    pub theta: Option<f32>,
    pub theta_latin: Option<f32>,
    /// loose gates in front of the verifier: per-character score, worst piece (+ 0.05 per character)
    pub loose_tau: f32,
    pub loose_floor: f32,
    /// Thai spellings of abbreviations in an entry (ก.พ. -> กุมภาพันธ์ / กุมภา, พ.ศ. -> พอศอ) as extra surfaces
    pub abbrev_aliases: bool,
}

impl Default for PipelineCfg {
    fn default() -> Self {
        PipelineCfg {
            spotter: verify::SpotterCfg::default(),
            skip_pen_latin: Some(-5.0),
            skip_pen_thai: Some(-5.0),
            aliases: AliasMode::NnRule,
            nn_k: 3,
            max_alias: 6,
            verify: true,
            snap: 2,
            tau: -2.0,
            tau_latin: -1.5,
            floor: -7.0,
            floor_per_char: 0.05,
            short_pen: 0.75,
            short_len: 6,
            window_ctx: 1,
            theta: None,
            theta_latin: None,
            loose_tau: verify::LOOSE_TAU,
            loose_floor: -14.0, // wider than the Python original's -11: the verifier sees the worst piece and decides
            abbrev_aliases: true,
        }
    }
}

/// One entry's best spot and what the verifier made of it (for `spot --dump-features` and the
/// test page).
#[derive(Clone, Debug, serde::Serialize)]
pub struct Candidate {
    pub entry: usize,
    pub text: String,
    /// the surface that scored best (the spelling itself, a spoken form or an alias)
    pub surface: String,
    pub via_alias: bool,
    pub spot: Spotted,
    pub k: usize,
    pub lat: bool,
    /// passed the loose gates (verifier) / the fixed gates
    pub gated: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Evidence>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p: Option<f32>,
    pub accepted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edited: Option<String>,
}

pub struct BoostOutput {
    pub text: String,
    pub hits: Vec<Hit>,
    pub candidates: Vec<Candidate>,
}

pub struct Booster {
    pub fold: FoldedPieces,
    pub spm: SpmEncoder,
    pub translit: Option<Transliterator>,
    pub verifier: Option<Verifier>,
    /// first stage: a verifier fitted without the transducer-window features; a candidate
    /// under its threshold is rejected before the window is computed (`kws_verifier_stage1.json`,
    /// `TYPHOON_KWS_STAGE1=path|off`)
    pub stage1: Option<Verifier>,
    pub cfg: PipelineCfg,
    lattices: Mutex<HashMap<String, Option<Lattice>>>,
}

/// Per-utterance work shared by every entry.
struct Utt<'a> {
    m: &'a Model,
    logp: Mat,
    stats: MarginStats,
    cf: CharFrames,
    ctc_text: String,
    base_chars: Vec<char>,
    spans: Vec<(usize, usize)>,
    al: Vec<Option<usize>>,
    base: &'a Decoded,
    // lazily built for the verifier
    prefix: Option<PrefixStates>,
    tdt: Option<TdtScorer<'a>>,
    ll_ctc_base: Option<f32>,
    windows: HashMap<(usize, usize), f32>,
}

/// `thai[,latin]` -> the two acceptance thresholds (one value serves both scripts); `None` unless
/// every value is a probability.
fn parse_thetas(s: &str) -> Option<(f32, f32)> {
    let v: Vec<f32> = s.split(',').map(|x| x.trim().parse::<f32>().ok().filter(|p| (0.0..=1.0).contains(p))).collect::<Option<_>>()?;
    match v.as_slice() {
        [t] => Some((*t, *t)),
        [t, l] => Some((*t, *l)),
        _ => None,
    }
}

impl Booster {
    pub fn new(m: &Model, model_dir: &Path, cfg: PipelineCfg) -> Result<Option<Self>> {
        let tok_path = model_dir.join("tokenizer.json");
        if m.ctc.is_none() || !tok_path.exists() {
            return Ok(None);
        }
        // the operating point is the deployment's to choose: the verifier file carries defaults
        let mut cfg = cfg;
        if let Ok(v) = std::env::var("TYPHOON_KWS_THETA") {
            let (t, l) = parse_thetas(&v).ok_or_else(|| anyhow::anyhow!("TYPHOON_KWS_THETA takes thai[,latin], each between 0 and 1: got `{v}`"))?;
            cfg.theta.get_or_insert(t);
            cfg.theta_latin.get_or_insert(l);
        }
        let spm = SpmEncoder::load(&tok_path)?;
        let translit_dir = model_dir.parent().map(|p| p.join("translit")).filter(|p| p.join("model.safetensors").exists());
        let translit = match translit_dir {
            Some(d) => Some(Transliterator::load(&d)?),
            None => None,
        };
        let verifier_path = std::env::var("TYPHOON_KWS_VERIFIER").map(std::path::PathBuf::from).unwrap_or_else(|_| model_dir.join("kws_verifier.json"));
        let verifier = if verifier_path.exists() { Some(Verifier::load(&verifier_path)?) } else { None };
        // the spotter runs the way it did for the verifier's training rows
        if let Some(v) = &verifier {
            cfg.spotter = v.spotter;
        }
        let stage1 = match std::env::var("TYPHOON_KWS_STAGE1").ok().as_deref() {
            Some("off") | Some("0") | Some("none") => None,
            Some(p) => Some(Verifier::load(Path::new(p))?),
            None => {
                let p = model_dir.join("kws_verifier_stage1.json");
                if p.exists() && verifier.is_some() { Some(Verifier::load(&p)?) } else { None }
            }
        };
        if let (Some(v), Some(s1)) = (&verifier, &stage1) {
            if s1.spotter != v.spotter {
                anyhow::bail!("the first-stage verifier was fitted on another spotter ({:?}) than the verifier ({:?}): refit them on the same rows", s1.spotter, v.spotter);
            }
        }
        Ok(Some(Booster { fold: FoldedPieces::new(&m.tokenizer), spm, translit, verifier, stage1, cfg, lattices: Mutex::new(HashMap::new()) }))
    }

    pub fn describe(&self) -> String {
        format!(
            "aliases {:?}{}, verifier {}, snap {}, spotter {}",
            self.cfg.aliases,
            if self.translit.is_some() { " (nn loaded)" } else { " (no nn model)" },
            self.verifier.as_ref().map_or("none (fixed gates)".to_string(), |v| format!("{} theta {}/{}", v.kind, self.cfg.theta.unwrap_or(v.theta), self.cfg.theta_latin.unwrap_or(v.theta_latin))),
            self.cfg.snap,
            {
                let lim = |v: Option<usize>| v.map_or("none".to_string(), |n| n.to_string());
                format!("max-gap {} skip-div {}", lim(self.cfg.spotter.max_gap), lim(self.cfg.spotter.skip_div))
            }
        ) + &self.stage1.as_ref().map_or(String::new(), |s| format!(", stage 1 rejects under {}/{}", s.theta, s.theta_latin))
    }

    fn lattice(&self, surface: &str) -> Option<Lattice> {
        let key = self.fold.normalize(surface);
        if key.is_empty() {
            return None;
        }
        let mut c = self.lattices.lock().unwrap();
        c.entry(key.clone()).or_insert_with(|| Lattice::build(&self.fold, &key)).clone()
    }

    /// Thai spellings of a Latin-bearing entry, by the configured route.
    pub fn aliases(&self, entry: &str) -> Vec<String> {
        if !crate::translit::has_latin(entry) {
            return Vec::new();
        }
        let mut out: Vec<String> = Vec::new();
        match (self.cfg.aliases, &self.translit) {
            (AliasMode::None, _) => {}
            (AliasMode::Rule, _) | (AliasMode::Nn, None) | (AliasMode::NnRule, None) => out = crate::translit::aliases(entry, 4),
            (AliasMode::Nn, Some(t)) => out = t.aliases(entry, self.cfg.nn_k, self.cfg.max_alias),
            (AliasMode::NnRule, Some(t)) => {
                out = t.aliases(entry, self.cfg.nn_k, self.cfg.max_alias);
                out.extend(crate::translit::aliases(entry, 4).into_iter().take(2));
            }
        }
        let mut seen = std::collections::HashSet::new();
        out.into_iter().filter(|s| seen.insert(s.clone())).collect()
    }

    /// Spot every entry (best surface each) on one utterance's CTC log-probs. `loose`: the candidates
    /// go on to the loose gates (a verifier decides, or they are being dumped to fit one), so a
    /// surface is only given up when it cannot reach the loose score gate; otherwise the fixed gates'.
    fn spot_entries(&self, u: &Utt, entries: &[Entry], loose: bool) -> Vec<Candidate> {
        let gate = if loose { self.cfg.loose_tau } else { self.cfg.tau.min(self.cfg.tau_latin) };
        let mut out = Vec::with_capacity(entries.len());
        for (ei, e) in entries.iter().enumerate() {
            let lat = crate::translit::has_latin(&e.text);
            let mut surfaces: Vec<(String, bool)> = vec![(e.text.clone(), false)];
            surfaces.extend(e.spoken.iter().map(|s| (s.clone(), true)));
            surfaces.extend({ let _s = crate::profile::span("kws.aliases"); self.aliases(&e.text) }.into_iter().map(|s| (s, true)));
            if self.cfg.abbrev_aliases {
                surfaces.extend(crate::translit::thai_abbrev_aliases(&e.text).into_iter().map(|s| (s, true)));
            }
            let mut best: Option<(Spotted, String, bool, usize)> = None;
            for (surf, via) in surfaces {
                let Some(lat_) = self.lattice(&surf) else { continue };
                let surf_lat = crate::translit::has_latin(&surf);
                let skip = if surf_lat { self.cfg.skip_pen_latin } else { self.cfg.skip_pen_thai };
                if kwspot::bound(&lat_, &u.stats, skip) < gate - 1e-3 {
                    continue;
                }
                let budget = self.cfg.spotter.skip_div.map_or(usize::MAX, |d| (lat_.k / d.max(1)).max(2)); // skipped characters at most
                if let Some(s) = kwspot::spot(&lat_, &u.logp, &u.stats, self.cfg.spotter.max_gap, skip, budget) {
                    if best.as_ref().map_or(true, |b| s.score > b.0.score) {
                        best = Some((s, surf, via, lat_.k));
                    }
                }
            }
            if let Some((spot, surface, via, k)) = best {
                out.push(Candidate { entry: ei, text: e.text.clone(), surface, via_alias: via, spot, k, lat, gated: false, evidence: None, p: None, accepted: false, edited: None });
            }
        }
        out
    }

    fn utt<'a>(&self, m: &'a Model, enc: &Mat, base: &'a Decoded) -> Result<Utt<'a>> {
        let ctc = m.ctc.as_ref().ok_or_else(|| anyhow::anyhow!("keyword boosting needs the CTC head"))?;
        let logp = ctc.log_probs(enc);
        let stats = MarginStats::new(&logp, ctc.blank);
        let ctc_dec = ctc.greedy(enc);
        let cf = CharFrames::from_decoded(&m.tokenizer, &ctc_dec);
        let ctc_text = cf.text();
        let (base_chars, spans) = token_char_spans(&m.tokenizer, &base.tokens);
        let al = transplant::align_ctc(&cf, &base_chars);
        Ok(Utt { m, logp, stats, cf, ctc_text, base_chars, spans, al, base, prefix: None, tdt: None, ll_ctc_base: None, windows: HashMap::new() })
    }

    /// The whole pipeline on one encoder output and its transducer decode.
    pub fn boost(&self, m: &Model, enc: &Mat, base: &Decoded, entries: &[Entry], report: bool) -> Result<BoostOutput> {
        let mut u = { let _s = crate::profile::span("kws.utt"); self.utt(m, enc, base)? };
        let verifier = if self.cfg.verify { self.verifier.as_ref() } else { None };
        let mut cands = { let _s = crate::profile::span("kws.spot"); self.spot_entries(&u, entries, verifier.is_some() || report) };
        let fs = m.enc_frame_s();
        let alias_fn = |s: &str| self.aliases(s);
        let variants = xsim::Variants::new(&alias_fn);
        let accepted: Vec<usize>; // indices into cands, time order
        if verifier.is_some() || report {
            // loose gates, evidence (and the probability when a verifier is loaded)
            let mut scored: Vec<Scored> = Vec::new();
            // the first stage only when it can save the window: not for a report (training rows
            // need every feature)
            let stage1 = if report { None } else { self.stage1.as_ref().filter(|_| verifier.is_some()) };
            // the extended block: for a verifier fitted with it, and for a report (the rows carry it)
            let want_extra = report || verifier.map_or(false, |v| v.wants_extra()) || stage1.map_or(false, |v| v.wants_extra());
            let gated: Vec<(usize, Spotted)> = if want_extra {
                cands.iter().enumerate().filter(|(_, c)| verify::loose_ok_at(c.spot.score, c.spot.min, c.k, self.cfg.loose_tau, self.cfg.loose_floor)).map(|(i, c)| (i, c.spot)).collect()
            } else {
                Vec::new()
            };
            for (ci, c) in cands.iter_mut().enumerate() {
                let loose = verify::loose_ok_at(c.spot.score, c.spot.min, c.k, self.cfg.loose_tau, self.cfg.loose_floor);
                if !loose {
                    continue;
                }
                let (mut ev, edited, job) = { let _s = crate::profile::span("kws.evidence"); self.evidence(&mut u, enc, c, &variants, stage1.is_none())? };
                if want_extra {
                    let _s = crate::profile::span("kws.extended");
                    ev.extra = self.extended_features(&u, c, ci, &gated, ev.nchg);
                }
                if let Some(s1) = stage1 {
                    let p1 = s1.prob_of(&ev);
                    if p1 < s1.threshold(c.lat) {
                        c.p = Some(p1);
                        c.gated = true;
                        c.evidence = Some(ev);
                        continue; // an obvious decoy: no transducer window for it
                    }
                    if let Some((s, e)) = job {
                        let _s = crate::profile::span("kws.evidence");
                        let (dtdt, ll, win) = self.tdt_evidence(&mut u, enc, c, s, e);
                        ev.dtdt = dtdt;
                        ev.ll_tdt_base = ll;
                        ev.win = win;
                    }
                }
                if let Some(v) = verifier {
                    let p = v.prob_of(&ev);
                    c.p = Some(p);
                    c.gated = true;
                    scored.push(Scored { idx: ci, p, t0: c.spot.t0, t1: c.spot.t1, lat: c.lat });
                }
                c.evidence = Some(ev);
                if report {
                    c.edited = Some(edited);
                }
            }
            if let Some(v) = verifier {
                let kept = verify::resolve(&scored, self.cfg.theta.unwrap_or(v.theta), self.cfg.theta_latin.unwrap_or(v.theta_latin));
                accepted = kept.iter().map(|k| k.idx).collect();
            } else {
                accepted = self.fixed_gates(&mut cands);
            }
        } else {
            accepted = self.fixed_gates(&mut cands);
        }
        // write them in
        let mut edits: Vec<Edit> = Vec::new();
        let mut hits = Vec::new();
        for &ci in &accepted {
            let c = &mut cands[ci];
            c.accepted = true;
            let kw = c.text.clone();
            let mut sound = |seg: &str| xsim::sound_similarity(&variants, &kw, seg);
            let e = if self.cfg.snap >= 2 {
                transplant::edit_for(&u.cf, &u.al, &u.base_chars, c.spot.t0, c.spot.t1, &c.text, self.cfg.snap, Some(&mut sound))
            } else {
                transplant::edit_for(&u.cf, &u.al, &u.base_chars, c.spot.t0, c.spot.t1, &c.text, self.cfg.snap, None)
            };
            if let Some(e) = e {
                edits.push(e);
            }
            hits.push(Hit {
                text: c.text.clone(),
                spoken: (c.surface != c.text).then(|| c.surface.clone()),
                start_s: c.spot.t0 as f32 * fs,
                end_s: (c.spot.t1 + 1) as f32 * fs,
                score: c.p.unwrap_or(c.spot.score),
            });
        }
        let text = if edits.is_empty() { u.base_chars.iter().collect::<String>() } else { transplant::apply(&u.base_chars, &edits) };
        Ok(BoostOutput { text: tidy_spaces(&text), hits, candidates: if report { cands } else { Vec::new() } })
    }

    /// The fixed gates of v2: thresholds per script with a short-keyword penalty, the worst-piece
    /// floor, overlaps by `(score - threshold) * k`. Returns the accepted candidates in time order.
    fn fixed_gates(&self, cands: &mut [Candidate]) -> Vec<usize> {
        let mut pri: Vec<(f32, usize)> = Vec::new();
        for (ci, c) in cands.iter_mut().enumerate() {
            let mut th = if c.lat { self.cfg.tau_latin } else { self.cfg.tau };
            if self.cfg.short_pen > 0.0 && c.k < self.cfg.short_len {
                th += self.cfg.short_pen * (self.cfg.short_len - c.k) as f32;
            }
            let floor_ok = c.spot.min + self.cfg.floor_per_char * c.k as f32 >= self.cfg.floor;
            c.gated = floor_ok && c.spot.score >= th;
            if c.gated {
                pri.push(((c.spot.score - th) * c.k.max(1) as f32, ci));
            }
        }
        pri.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut taken: Vec<usize> = Vec::new();
        for (_, ci) in pri {
            let c = &cands[ci].spot;
            if taken.iter().all(|&t| c.t1 < cands[t].spot.t0 || c.t0 > cands[t].spot.t1) {
                taken.push(ci);
            }
        }
        taken.sort_by_key(|&ci| cands[ci].spot.t0);
        taken
    }

    /// Everything the verifier looks at for one gated candidate (and the edited text).
    /// The evidence of one candidate; with `with_tdt` false the transducer window is left out
    /// (zeros) and the splice span it would need is returned for `tdt_evidence`.
    fn evidence(&self, u: &mut Utt, enc: &Mat, c: &Candidate, variants: &xsim::Variants, with_tdt: bool) -> Result<(Evidence, String, Option<(usize, usize)>)> {
        let m = u.m;
        let edit = transplant::edit_for(&u.cf, &u.al, &u.base_chars, c.spot.t0, c.spot.t1, &c.text, 0, None);
        let (s, e, edited): (usize, usize, Vec<char>) = match &edit {
            Some(ed) => (ed.start, ed.end, transplant::apply(&u.base_chars, std::slice::from_ref(ed)).chars().collect()),
            None => (0, 0, u.base_chars.clone()),
        };
        let changed = edited != u.base_chars;
        let nchg = if changed { transplant::edit_distance(&u.base_chars, &edited) } else { 0 };
        let edited_s: String = edited.iter().collect();
        // CTC, whole sentence
        let blank = m.ctc.as_ref().unwrap().blank;
        let ll_base = match u.ll_ctc_base {
            Some(v) => v,
            None => {
                let v = ctc_loglik(&u.logp, blank, &self.spm.encode(&u.base_chars.iter().collect::<String>()));
                u.ll_ctc_base = Some(v);
                v
            }
        };
        let dctc = if changed { let _s = crate::profile::span("kws.ctc_ll"); ctc_loglik(&u.logp, blank, &self.spm.encode(&edited_s)) - ll_base } else { 0.0 };
        // transducer, the window around the edit
        let (mut dtdt, mut ll_tdt_base, mut win) = (0.0f32, 0.0f32, 0usize);
        let mut job = None;
        if changed && edit.is_some() {
            if with_tdt {
                let (a, b, w) = self.tdt_evidence(u, enc, c, s, e);
                dtdt = a;
                ll_tdt_base = b;
                win = w;
            } else {
                job = Some((s, e));
            }
        }
        let xm = { let _s = crate::profile::span("kws.xsim"); xsim::measure(variants, &c.text, &u.base_chars, &edited, &u.ctc_text) };
        let ev = Evidence {
            s: c.spot.score,
            m: c.spot.min,
            k: c.k,
            lat: c.lat,
            dtdt,
            ll_tdt_base,
            dctc,
            changed,
            nchg,
            x: xsim::vector(&xm, c.lat, c.k),
            via_alias: c.via_alias,
            win,
            extra: Vec::new(),
        };
        Ok((ev, edited_s, job))
    }

    /// The `verify::EXTENDED` block of one gated candidate (`ci` in the candidate list; `gated` =
    /// every candidate of this request past the loose gates, with its spot).
    fn extended_features(&self, u: &Utt, c: &Candidate, ci: usize, gated: &[(usize, Spotted)], nchg: usize) -> Vec<f32> {
        let k = c.k.max(1) as f32;
        let last = u.stats.rowmax.len().saturating_sub(1);
        let (t0, t1) = (c.spot.t0.min(last), c.spot.t1.min(last));
        // span confidence: the CTC head's own greedy decode over the span
        let (frames, mean, worst, blanks) = span_stats(&u.stats.rowmax, &u.stats.blank_col, t0, t1);
        // competition: the other gated candidates of the list on the same stretch of audio
        let others: Vec<f32> = gated.iter().filter(|(i, s)| *i != ci && !(s.t1 < t0 || s.t0 > t1)).map(|(_, s)| s.score).collect();
        let best_other = others.iter().copied().reduce(f32::max).unwrap_or(verify::NO_OTHER);
        let rank = gated.len() - gated.iter().filter(|(_, s)| s.score < c.spot.score).count();
        // the keyword's shape
        let nk = xsim::norm(&c.text);
        let n_nk = nk.chars().count().max(1) as f32;
        let digits = c.text.chars().filter(|ch| ch.is_ascii_digit() || ('\u{0e50}'..='\u{0e59}').contains(ch)).count() as f32;
        let latin = c.text.chars().filter(|ch| ch.is_ascii_alphabetic()).count() as f32;
        // fuzzy presence: is something close to the keyword already in the text
        let nb = xsim::norm(&u.base_chars.iter().collect::<String>());
        let nc = xsim::norm(&u.ctc_text);
        vec![
            frames,
            frames / k,
            mean,
            worst,
            blanks / frames,
            (frames - blanks) / k,
            others.len() as f32,
            best_other,
            c.spot.score - best_other,
            rank as f32,
            gated.len() as f32,
            nk.chars().count() as f32,
            self.spm.encode(&c.text.replace(' ', "")).len() as f32,
            c.text.split_whitespace().count() as f32,
            digits / n_nk,
            latin / n_nk,
            xsim::partial_ratio(&nk, &nb),
            xsim::partial_ratio(&nk, &nc),
            nchg as f32 / n_nk,
            c.spot.min - c.spot.score,
        ]
    }

    /// The transducer's opinion of a splice over the window around it: (edited minus base
    /// log-likelihood, the base's own, the window length in frames).
    fn tdt_evidence(&self, u: &mut Utt, enc: &Mat, c: &Candidate, s: usize, e: usize) -> (f32, f32, usize) {
        let m = u.m;
        let (dtdt, ll_tdt_base, win);
        {
            if u.prefix.is_none() {
                let _s = crate::profile::span("kws.prefix_states");
                u.prefix = Some(PrefixStates::new(&m.decoder, &u.base.tokens));
                u.tdt = Some(TdtScorer::new(&m.decoder, enc));
            }
            let n = u.base.tokens.len();
            let ctx = self.cfg.window_ctx;
            let mut ua = u.spans.iter().position(|&(_, b)| b > s).unwrap_or(n);
            let mut ub = u.spans.iter().rposition(|&(a, _)| a < e.max(s + 1)).map_or(ua, |i| i + 1);
            if ub < ua {
                ub = ua;
            }
            ua = ua.saturating_sub(ctx);
            ub = ub.saturating_add(ctx).min(n);
            let t0 = if ua == 0 { 0 } else { u.base.frames[ua - 1] + u.base.durations.get(ua - 1).copied().unwrap_or(0) };
            let t1 = if ub < n { u.base.frames[ub] } else { enc.rows };
            let (cs, ce) = if ua < ub { (u.spans[ua].0.min(s), u.spans[ub - 1].1.max(e)) } else { (s, e) };
            let word_start = cs == 0 || u.base_chars.get(cs.wrapping_sub(1)) == Some(&' ');
            let base_frag: String = u.base_chars[cs..ce].iter().collect();
            let edited_frag: String = u.base_chars[cs..s].iter().chain(c.text.chars().collect::<Vec<_>>().iter()).chain(u.base_chars[e..ce].iter()).collect();
            let tdt = u.tdt.as_ref().unwrap();
            let st = &u.prefix.as_ref().unwrap().states[ua.min(n)];
            let lb = match u.windows.get(&(ua, ub)) {
                Some(&v) => v,
                None => {
                    let v = tdt.window(st, &self.spm.encode_fragment(&base_frag, word_start), t0, t1);
                    u.windows.insert((ua, ub), v);
                    v
                }
            };
            let le = { let _s = crate::profile::span("kws.tdt_window"); tdt.window(st, &self.spm.encode_fragment(&edited_frag, word_start), t0, t1) };
            ll_tdt_base = lb;
            dtdt = if le <= -1e29 || lb <= -1e29 { -50.0 } else { le - lb };
            win = t1.saturating_sub(t0);
        }
        (dtdt, ll_tdt_base, win)
    }
}

/// The decoded text of a token sequence (as `Tokenizer::decode`) with each token's character span.
pub fn token_char_spans(tok: &crate::tokenizer::Tokenizer, tokens: &[usize]) -> (Vec<char>, Vec<(usize, usize)>) {
    let mut chars: Vec<char> = Vec::new();
    let mut spans = Vec::with_capacity(tokens.len());
    for &id in tokens {
        let start = chars.len();
        if let Some(p) = tok.pieces.get(id) {
            if id == tok.unk_id {
                chars.extend(" \u{2047} ".chars());
            } else if !(p.starts_with('<') && p.ends_with('>') && p.len() > 2) {
                chars.extend(p.chars().map(|c| if c == '\u{2581}' { ' ' } else { c }));
            }
        }
        spans.push((start, chars.len()));
    }
    let lead = chars.iter().take_while(|&&c| c == ' ').count();
    if lead > 0 {
        chars.drain(..lead);
        for s in spans.iter_mut() {
            s.0 = s.0.saturating_sub(lead);
            s.1 = s.1.saturating_sub(lead);
        }
    }
    (chars, spans)
}

/// A 1–12 character unit repeated at least four times in a row (spaces ignored): the mark of a
/// transducer decode stuck in a loop, which the CTC head never produces.
pub fn has_loop(text: &str) -> bool {
    let c: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
    let n = c.len();
    for len in 1..=12usize {
        if 4 * len > n {
            break;
        }
        let mut run = 1usize;
        let mut i = len;
        while i + len <= n {
            if c[i..i + len] == c[i - len..i] {
                run += 1;
                if run >= 4 {
                    return true;
                }
            } else {
                run = 1;
            }
            i += len;
        }
    }
    false
}

/// Over the frames `t0..=t1` of the CTC head's output: how many there are, the mean and the minimum
/// of the frame's best log-prob (`rowmax`), and how many of them are blank (`blank_col` = blank's
/// log-prob minus the frame's best, so 0 where blank wins).
fn span_stats(rowmax: &[f32], blank_col: &[f32], t0: usize, t1: usize) -> (f32, f32, f32, f32) {
    if rowmax.is_empty() || t1 < t0 {
        return (1.0, 0.0, 0.0, 0.0);
    }
    let (mut sum, mut worst, mut blanks) = (0.0f32, f32::INFINITY, 0usize);
    for t in t0..=t1 {
        sum += rowmax[t];
        worst = worst.min(rowmax[t]);
        blanks += (blank_col[t] >= 0.0) as usize;
    }
    let n = (t1 - t0 + 1) as f32;
    (n, sum / n, worst, blanks as f32)
}

fn tidy_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for c in s.chars() {
        if c == ' ' {
            if !prev_space {
                out.push(' ');
            }
            prev_space = true;
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    out.trim_end().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thetas_from_the_environment_switch() {
        assert_eq!(parse_thetas("0.3"), Some((0.3, 0.3)));
        assert_eq!(parse_thetas("0.5, 0.05"), Some((0.5, 0.05)));
        assert_eq!(parse_thetas("0.5,1.5"), None); // not a probability
        assert_eq!(parse_thetas("0.5,0.3,0.1"), None);
        assert_eq!(parse_thetas("loose"), None);
        assert_eq!(parse_thetas(""), None);
    }

    #[test]
    fn span_stats_over_a_span() {
        // frames:          0     1     2     3     4
        let rowmax = [-0.1, -0.5, -0.2, -1.5, -0.3];
        let blank = [0.0, -2.0, -0.7, 0.0, -4.0]; // blank wins frames 0 and 3
        let (n, mean, worst, blanks) = span_stats(&rowmax, &blank, 1, 3);
        assert_eq!(n, 3.0);
        assert!((mean - (-0.5 - 0.2 - 1.5) / 3.0).abs() < 1e-6);
        assert_eq!(worst, -1.5);
        assert_eq!(blanks, 1.0);
        assert_eq!(span_stats(&rowmax, &blank, 4, 4), (1.0, -0.3, -0.3, 0.0));
        assert_eq!(span_stats(&[], &[], 0, 0), (1.0, 0.0, 0.0, 0.0)); // nothing to look at
    }

    #[test]
    fn loops_are_found() {
        assert!(has_loop("ครับ ครับ ครับ ครับ"));
        assert!(has_loop("สวัสดีลาลาลาลาลา"));
        assert!(!has_loop("ครับ ครับ ครับ"));
        assert!(!has_loop("วันนี้อากาศดีมาก ไปเที่ยวกันไหม"));
    }

    #[test]
    fn spans_follow_decode() {
        let pieces: Vec<String> = ["<unk>", "\u{2581}ผม", "ใช้", "\u{2581}ภาษา", "x"].iter().map(|s| s.to_string()).collect();
        let tok = crate::tokenizer::Tokenizer::from_pieces(pieces);
        let (chars, spans) = token_char_spans(&tok, &[1, 2, 3]);
        assert_eq!(chars.iter().collect::<String>(), tok.decode(&[1, 2, 3]));
        assert_eq!(spans, vec![(0, 2), (2, 5), (5, 10)]);
    }
}
