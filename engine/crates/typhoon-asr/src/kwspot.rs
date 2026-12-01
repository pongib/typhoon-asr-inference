//! Candidate spotting for the verified keyword pipeline: a port of the lattice spotter of
//! the reference Python pipeline (see `pipeline.rs`; itself after the model card's spotter), which
//! differs from the card recipe in `kws.rs` in four ways that matter for a verifier downstream:
//!
//! * the lattice is case-insensitive and built over every surface of every piece (with or without
//!   the word boundary), and characters no piece can emit are dropped from the keyword;
//! * a path scores per *character* of the keyword, in margins (`log p(piece) - max over the frame`,
//!   so 0 is "the greedy choice"); between pieces a path may stay on a node paying
//!   `max(blank, repeat)` per frame. The original has a `max_gap` of 6 frames for this, but resets
//!   the count whenever a piece could be emitted into the node, which is on every frame once every
//!   character is a piece by itself (true of the vocabularies here, see the tests): it never cuts a
//!   path, and a name with a pause in it (a first and a last name, a number read digit by digit) is
//!   spotted whole. `max_gap: None` is that behaviour (proved in formal/lean/Kws/KwspotGap.lean);
//!   `Some(n)` counts the frames a path really waits and cuts it after `n` (what
//!   `verify::SpotterCfg::LEGACY` verifiers were fitted on);
//! * a character may be skipped at a flat penalty (an epsilon edge: one misheard letter no longer
//!   zeroes the whole lattice);
//! * the worst single piece along the path is reported, which gates near-duplicate decoys.
//!
//! One spot per keyword (its best end frame). Everything after the spot — aliases, verification,
//! transplant — lives in `pipeline.rs`.

use std::collections::{HashMap, HashSet};

use unicode_normalization::UnicodeNormalization;

use crate::tensor::Mat;
use crate::tokenizer::{SaraAm, Tokenizer};

const NEG: f32 = -1e9;
const MAX_PIECE_CHARS: usize = 24;

/// Case-folded piece surfaces (word boundary stripped) -> every id with that surface.
pub struct FoldedPieces {
    map: HashMap<String, Vec<usize>>,
    charset: HashSet<char>,
    sara_am: SaraAm,
}

impl FoldedPieces {
    pub fn new(tok: &Tokenizer) -> Self {
        let mut map: HashMap<String, Vec<usize>> = HashMap::new();
        let mut charset = HashSet::new();
        for (i, p) in tok.pieces.iter().enumerate() {
            if p.starts_with('<') && p.ends_with('>') && p.len() > 2 {
                continue;
            }
            let s: String = p.trim_start_matches('\u{2581}').to_lowercase();
            if s.is_empty() {
                continue;
            }
            charset.extend(s.chars());
            map.entry(s).or_default().push(i);
        }
        FoldedPieces { map, charset, sara_am: SaraAm::of(&tok.pieces) }
    }

    /// NFKC, lower case, SARA AM in the form the pieces use (NFKC decomposes it), whitespace
    /// removed, then only the characters some piece can emit (digits, `@`, punctuation vanish: the
    /// spliced text is still the listed spelling).
    pub fn normalize(&self, kw: &str) -> String {
        let mut chars: Vec<char> = kw.nfkc().flat_map(|c| c.to_lowercase()).collect();
        self.sara_am.apply(&mut chars);
        chars.into_iter().filter(|c| !c.is_whitespace() && *c != '\u{2581}' && self.charset.contains(c)).collect()
    }

    pub fn can_emit(&self, c: char) -> bool {
        self.charset.contains(&c)
    }
}

#[derive(Clone, Debug)]
pub struct LEdge {
    pub from: usize,
    pub to: usize,
    pub ids: Vec<usize>,
}

/// The segmentation lattice of one normalised surface: nodes are character positions `0..=k`,
/// an edge covers `surface[from..to]` with every piece of that surface.
#[derive(Clone, Debug)]
pub struct Lattice {
    pub surface: String,
    pub k: usize,
    pub edges: Vec<LEdge>,
}

impl Lattice {
    /// `None` when the surface is empty or some character is not reachable through pieces.
    pub fn build(fold: &FoldedPieces, surface: &str) -> Option<Lattice> {
        let chars: Vec<char> = surface.chars().collect();
        let k = chars.len();
        if k == 0 {
            return None;
        }
        let mut edges = Vec::new();
        let mut reach = vec![false; k + 1];
        reach[0] = true;
        for u in 0..k {
            if !reach[u] {
                continue;
            }
            let mut s = String::new();
            for v in u + 1..=k.min(u + MAX_PIECE_CHARS) {
                s.push(chars[v - 1]);
                if let Some(ids) = fold.map.get(&s) {
                    edges.push(LEdge { from: u, to: v, ids: ids.clone() });
                    reach[v] = true;
                }
            }
        }
        reach[k].then_some(Lattice { surface: surface.to_string(), k, edges })
    }
}

/// Per-utterance quantities shared by every keyword: the per-frame maximum, the blank margin and,
/// per token, its best margin over all frames (for the upper bound that skips hopeless keywords).
pub struct MarginStats {
    pub rowmax: Vec<f32>,
    pub blank_col: Vec<f32>,
    pub tokmax: Vec<f32>,
}

impl MarginStats {
    pub fn new(lp: &Mat, blank: usize) -> Self {
        let (t_len, v) = (lp.rows, lp.cols);
        let mut rowmax = vec![0.0f32; t_len];
        let mut blank_col = vec![0.0f32; t_len];
        let mut tokmax = vec![f32::NEG_INFINITY; v];
        for t in 0..t_len {
            let row = lp.row(t);
            let mx = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            rowmax[t] = mx;
            blank_col[t] = row[blank] - mx;
            for (m, &x) in tokmax.iter_mut().zip(row) {
                *m = m.max(x - mx);
            }
        }
        MarginStats { rowmax, blank_col, tokmax }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Spotted {
    /// best path sum of margins divided by the number of characters (<= 0)
    pub score: f32,
    /// first / last frame of the path (inclusive)
    pub t0: usize,
    pub t1: usize,
    /// the worst single piece (or stay, or skip) margin along the path
    pub min: f32,
}

/// Upper bound on any path's score: every piece on its best frame anywhere, skips at their penalty,
/// stays free. A keyword whose bound is below the loose gate cannot produce a candidate.
pub fn bound(lat: &Lattice, st: &MarginStats, skip_pen: Option<f32>) -> f32 {
    let mut best = vec![f32::NEG_INFINITY; lat.k + 1];
    best[0] = 0.0;
    let mut by_from: Vec<Vec<usize>> = vec![Vec::new(); lat.k + 1];
    for (i, e) in lat.edges.iter().enumerate() {
        by_from[e.from].push(i);
    }
    for u in 0..lat.k {
        if best[u] == f32::NEG_INFINITY {
            continue;
        }
        for &ei in &by_from[u] {
            let e = &lat.edges[ei];
            let w = e.ids.iter().map(|&id| st.tokmax[id]).fold(f32::NEG_INFINITY, f32::max);
            let s = best[u] + w;
            if s > best[e.to] {
                best[e.to] = s;
            }
        }
        if let Some(p) = skip_pen {
            if u >= 1 && u + 1 <= lat.k {
                let s = best[u] + p;
                if s > best[u + 1] {
                    best[u + 1] = s;
                }
            }
        }
    }
    best[lat.k] / lat.k.max(1) as f32
}

/// Token-passing Viterbi of one lattice over the log-probs: the best spot of the keyword, or `None`
/// when no path reaches the end. `max_gap`: most frames in a row a path may wait on one node (`None`:
/// as long as it likes, at `max(blank, repeat)` per frame); `skip_pen`: a character may be skipped at
/// this penalty (never the first one); `budget`: most skips on one path.
pub fn spot(lat: &Lattice, lp: &Mat, st: &MarginStats, max_gap: Option<usize>, skip_pen: Option<f32>, budget: usize) -> Option<Spotted> {
    let t_len = lp.rows;
    let k = lat.k;
    let ne = lat.edges.len();
    if t_len == 0 || ne == 0 {
        return None;
    }
    // em[e][t] = best margin of edge e's pieces on frame t
    let mut em = vec![0.0f32; ne * t_len];
    for (ei, e) in lat.edges.iter().enumerate() {
        let row = &mut em[ei * t_len..(ei + 1) * t_len];
        for t in 0..t_len {
            let r = lp.row(t);
            let mx = st.rowmax[t];
            row[t] = e.ids.iter().map(|&id| r[id] - mx).fold(f32::NEG_INFINITY, f32::max);
        }
    }
    let blank_col = &st.blank_col;
    let mut cur = vec![NEG; k + 1];
    cur[0] = 0.0;
    let mut start = vec![-1i64; k + 1];
    let mut last = vec![-1i64; k + 1];
    let mut gap = vec![0i64; k + 1];
    let mut mn = vec![0.0f32; k + 1];
    let mut ed = vec![0usize; k + 1];
    let (mut nxt, mut nstart, mut nlast, mut ngap, mut nmn, mut ned) = (cur.clone(), start.clone(), last.clone(), gap.clone(), mn.clone(), ed.clone());
    let mut best: Option<Spotted> = None;
    for t in 0..t_len {
        if let Some(g) = max_gap {
            for u in 1..=k {
                if gap[u] > g as i64 {
                    cur[u] = NEG;
                }
            }
        }
        nxt.copy_from_slice(&cur);
        nstart.copy_from_slice(&start);
        nlast.copy_from_slice(&last);
        nmn.copy_from_slice(&mn);
        ned.copy_from_slice(&ed);
        for u in 1..=k {
            nxt[u] = NEG;
        }
        for u in 0..=k {
            ngap[u] = gap[u] + 1;
        }
        ngap[0] = 0;
        if nxt[0] < 0.0 {
            nxt[0] = 0.0;
            nstart[0] = t as i64;
            nlast[0] = -1;
            nmn[0] = 0.0;
            ned[0] = 0;
        }
        // consuming edges: a piece emitted on this frame
        for (ei, e) in lat.edges.iter().enumerate() {
            let u = e.from;
            if u != 0 && cur[u] <= NEG / 2.0 {
                continue;
            }
            let (base, s0) = if u > 0 { (cur[u], start[u]) } else { (cur[0].max(0.0), if cur[0] > 0.0 { start[0] } else { t as i64 }) };
            let m = em[ei * t_len + t];
            let sc = base + m;
            if sc > nxt[e.to] {
                nxt[e.to] = sc;
                nstart[e.to] = s0;
                nlast[e.to] = ei as i64;
                ngap[e.to] = 0;
                nmn[e.to] = (if u > 0 { mn[u] } else { 0.0 }).min(m);
                ned[e.to] = if u > 0 { ed[u] } else { 0 };
            }
        }
        // stays: blank, or the last piece repeated, whichever is cheaper
        for u in 1..=k {
            if cur[u] > NEG / 2.0 {
                let rep = if last[u] >= 0 { em[last[u] as usize * t_len + t] } else { NEG };
                let step = blank_col[t].max(rep);
                let sc = cur[u] + step;
                if sc > nxt[u] {
                    nxt[u] = sc;
                    nstart[u] = start[u];
                    nlast[u] = last[u];
                    ngap[u] = gap[u] + 1; // a stay is a stay (the Python original leaves the reset of the consuming
                    ned[u] = ed[u];      //  edge above in place here, so its count never grows: see the module note)
                    nmn[u] = mn[u].min(step);
                }
            }
        }
        // epsilon skips, left to right within the frame (never the first character)
        if let Some(p) = skip_pen {
            for u in 1..k {
                if nxt[u] > NEG / 2.0 && ned[u] < budget && nxt[u] + p > nxt[u + 1] {
                    nxt[u + 1] = nxt[u] + p;
                    nstart[u + 1] = nstart[u];
                    nlast[u + 1] = nlast[u];
                    ngap[u + 1] = ngap[u];
                    nmn[u + 1] = nmn[u].min(p);
                    ned[u + 1] = ned[u] + 1;
                }
            }
        }
        std::mem::swap(&mut cur, &mut nxt);
        std::mem::swap(&mut start, &mut nstart);
        std::mem::swap(&mut last, &mut nlast);
        std::mem::swap(&mut gap, &mut ngap);
        std::mem::swap(&mut mn, &mut nmn);
        std::mem::swap(&mut ed, &mut ned);
        if cur[k] > NEG / 2.0 {
            let norm = cur[k] / k.max(1) as f32;
            if best.map_or(true, |b| norm > b.score) {
                best = Some(Spotted { score: norm, t0: start[k].max(0) as usize, t1: t, min: mn[k] });
            }
            cur[k] = NEG;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> (Tokenizer, FoldedPieces) {
        let pieces: Vec<String> = ["<unk>", "a", "b", "c", "ab", "bc", "\u{2581}a", "\u{2581}", "x"].iter().map(|s| s.to_string()).collect();
        let tok = Tokenizer::from_pieces(pieces);
        let fold = FoldedPieces::new(&tok);
        (tok, fold)
    }

    /// log-probs with one dominant token per frame (`seq`), everything else far below; blank = last column
    fn frames(seq: &[usize], v: usize) -> Mat {
        let mut m = Mat::zeros(seq.len(), v);
        for (t, &k) in seq.iter().enumerate() {
            for j in 0..v {
                m.row_mut(t)[j] = if j == k { -0.01 } else { -8.0 };
            }
        }
        m
    }

    #[test]
    fn lattice_folds_case_and_boundaries() {
        let (_, fold) = toy();
        assert_eq!(fold.normalize(" A b-C "), "abc"); // '-' is not in the charset
        // SARA AM follows the vocabulary: this one has no U+0E33, so the keyword is decomposed (NFKC)
        // and the nikhahit, which no piece emits here, is dropped as before
        assert_eq!(fold.normalize("a\u{0e33}b"), "ab");
        let pieces: Vec<String> = ["<unk>", "ท\u{0e33}", "ก", "a"].iter().map(|s| s.to_string()).collect();
        let composed = FoldedPieces::new(&Tokenizer::from_pieces(pieces));
        assert_eq!(composed.normalize("ท\u{0e33} ก"), "ท\u{0e33}ก");
        assert_eq!(composed.normalize("ท\u{0e4d}\u{0e32}ก"), "ท\u{0e33}ก"); // typed decomposed
        let lat = Lattice::build(&fold, "abc").unwrap();
        let spans: Vec<(usize, usize, Vec<usize>)> = lat.edges.iter().map(|e| (e.from, e.to, e.ids.clone())).collect();
        assert_eq!(spans, vec![(0, 1, vec![1, 6]), (0, 2, vec![4]), (1, 2, vec![2]), (1, 3, vec![5]), (2, 3, vec![3])]);
        assert!(Lattice::build(&fold, "zz").is_none());
    }

    /// In the vocabularies of the public checkpoints every character a piece can emit is a piece by
    /// itself, so the lattice of any surface has the edge `u -> u+1` at every character: what the proofs
    /// about the waiting limit assume of a lattice (`UnitLattice` in formal/lean/Kws/KwspotGap.lean).
    #[test]
    fn every_character_of_the_public_vocabularies_is_a_piece() {
        for model in ["typhoon-asr-realtime", "typhoon-isan-asr-realtime", "typhoon-asr-edge", "typhoon-asr-edge-streaming"] {
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models").join(model).join("vocab.json");
            if !p.exists() {
                continue;
            }
            let fold = FoldedPieces::new(&Tokenizer::load(&p).unwrap());
            let mut chars: Vec<char> = fold.charset.iter().copied().collect();
            chars.sort();
            let inside_only: Vec<char> = chars.iter().copied().filter(|c| !fold.map.contains_key(&c.to_string())).collect();
            assert!(inside_only.is_empty(), "{model}: {inside_only:?} appear only inside longer pieces");
            let surface: String = chars.iter().take(40).collect();
            let lat = Lattice::build(&fold, &surface).unwrap();
            for u in 0..lat.k {
                assert!(lat.edges.iter().any(|e| e.from == u && e.to == u + 1), "{model}: no edge {u} -> {}", u + 1);
            }
        }
    }

    /// The model of `spot` that the proofs of formal/lean are about (Kws/Kwspot.lean) against this code,
    /// on the same generated inputs: small lattices, integer margins with many ties, with and without
    /// skips, budgets and waiting limits. The model's answers are the lines of
    /// formal/lean/kwspot_fixture.txt, printed by formal/lean/PrintFixture.lean; the generator there
    /// (`Fixture.genCase`) draws in the order this loop does.
    #[test]
    fn agrees_with_the_lean_model() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../formal/lean/kwspot_fixture.txt");
        let Ok(model) = std::fs::read_to_string(&path) else { return };
        let mut x: u64 = 20261125;
        let mut rnd = |m: u64| -> u64 {
            x = (1103515245 * x + 12345) % 2147483648;
            (x / 65536) % m
        };
        let mut inputs = 0;
        for (case, want) in model.lines().enumerate() {
            let k = 2 + rnd(5) as usize;
            let t_len = 1 + rnd(12) as usize;
            let mut edges: Vec<LEdge> = Vec::new();
            for u in 0..k {
                for v in u + 1..=k {
                    if rnd(2) == 1 {
                        let id = edges.len();
                        edges.push(LEdge { from: u, to: v, ids: vec![id] });
                    }
                }
            }
            let ne = edges.len();
            // a column per edge, the blank, and a column at 0 that is every frame's best: the margins are the values
            let mut lp = Mat::zeros(t_len, ne + 2);
            for i in 0..ne {
                for t in 0..t_len {
                    lp.row_mut(t)[i] = -(rnd(4) as f32);
                }
            }
            for t in 0..t_len {
                lp.row_mut(t)[ne] = -(rnd(4) as f32);
            }
            let skip = match rnd(3) {
                0 => None,
                1 => Some(-1.0),
                _ => Some(-3.0),
            };
            let budget = match rnd(3) {
                0 => usize::MAX,
                1 => 0,
                _ => 1,
            };
            let max_gap = match rnd(4) {
                0 => None,
                g => Some(g as usize - 1),
            };
            let lat = Lattice { surface: String::new(), k, edges };
            let st = MarginStats::new(&lp, ne);
            let got = match spot(&lat, &lp, &st, max_gap, skip, budget) {
                None => "N".to_string(),
                Some(s) => format!("{},{},{},{}", (s.score * k as f32).round() as i64, s.t0, s.t1, s.min as i64),
            };
            assert_eq!(got, want, "input {case}: {k} characters, {t_len} frames, {ne} edges, skip {skip:?}, budget {budget}, limit {max_gap:?}");
            inputs += 1;
        }
        assert_eq!(inputs, 2000);
    }

    #[test]
    fn perfect_match_scores_zero() {
        let (_, fold) = toy();
        let blank = 8;
        let lat = Lattice::build(&fold, "abc").unwrap();
        let lp = frames(&[blank, 1, 2, 3, blank, blank], 9);
        let st = MarginStats::new(&lp, blank);
        let s = spot(&lat, &lp, &st, Some(6), None, usize::MAX).unwrap();
        assert!((s.score - 0.0).abs() < 1e-5, "{s:?}");
        assert_eq!((s.t0, s.t1), (1, 3));
        assert!(s.min > -1e-3);
        assert!(bound(&lat, &st, None) >= s.score - 1e-6);
    }

    #[test]
    fn skip_edge_lets_one_character_through() {
        let (_, fold) = toy();
        let blank = 8;
        let lat = Lattice::build(&fold, "abc").unwrap();
        let lp = frames(&[1, 3, blank], 9); // "b" never emitted
        let st = MarginStats::new(&lp, blank);
        let plain = spot(&lat, &lp, &st, Some(6), None, usize::MAX).unwrap();
        assert!(plain.score < -2.0, "{plain:?}"); // must pay a -8 piece somewhere
        let skipped = spot(&lat, &lp, &st, Some(6), Some(-5.0), usize::MAX).unwrap();
        assert!((skipped.score - (-5.0 / 3.0)).abs() < 1e-4, "{skipped:?}");
        assert_eq!(skipped.min, -5.0);
        assert!(spot(&lat, &lp, &st, Some(6), Some(-5.0), 0).unwrap().score < -2.0); // no budget: no skip
    }

    #[test]
    fn gap_limit_breaks_a_path() {
        let (_, fold) = toy();
        let blank = 8;
        let lat = Lattice::build(&fold, "abc").unwrap();
        let mut seq = vec![1];
        seq.extend(std::iter::repeat(blank).take(8));
        seq.extend([2, 3]);
        let lp = frames(&seq, 9);
        let st = MarginStats::new(&lp, blank);
        let wide = spot(&lat, &lp, &st, Some(10), None, usize::MAX).unwrap();
        assert!(wide.score > -0.1, "{wide:?}");
        let narrow = spot(&lat, &lp, &st, Some(3), None, usize::MAX).unwrap();
        assert!(narrow.score < -1.0, "{narrow:?}"); // the stay chain over 8 blanks is cut; a worse path remains
        // no limit: a pause inside the keyword costs nothing, however long (the reference spotter's behaviour)
        let free = spot(&lat, &lp, &st, None, None, usize::MAX).unwrap();
        assert!(free.score > -0.1 && (free.t0, free.t1) == (0, 10), "{free:?}");
        let mut long = vec![1];
        long.extend(std::iter::repeat(blank).take(40));
        long.extend([2, 3]);
        let lp = frames(&long, 9);
        let st = MarginStats::new(&lp, blank);
        assert!(spot(&lat, &lp, &st, None, None, usize::MAX).unwrap().score > -0.5);
        assert!(spot(&lat, &lp, &st, Some(6), None, usize::MAX).unwrap().score < -1.0);
    }
}

