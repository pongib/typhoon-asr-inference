//! The keyword verifier: spotter evidence, both heads' second opinions and cross-script
//! similarity of one candidate -> the probability that writing it in is right. A gradient-boosted
//! classifier exported to plain JSON by `engine/tools/kws_verifier_fit.py` (scikit-learn
//! HistGradientBoosting; the same feature code produced its training rows, through
//! `spot --dump-features`). After the verifier of the reference Python pipeline (see `pipeline.rs`); the feature set
//! differs where this engine's second opinions do (the transducer score is a window, not the
//! whole sentence, see `score.rs`).

use std::path::Path;

use anyhow::{Context, Result};

/// Loose gates a spot has to pass to become a candidate at all (per-character score and the
/// worst piece, relaxed by 0.05 per character).
pub const LOOSE_TAU: f32 = -3.0;
pub const LOOSE_FLOOR: f32 = -11.0;
pub const FLOOR_PER_CHAR: f32 = 0.05;

pub fn loose_ok(score: f32, min: f32, k: usize) -> bool {
    loose_ok_at(score, min, k, LOOSE_TAU, LOOSE_FLOOR)
}

pub fn loose_ok_at(score: f32, min: f32, k: usize, tau: f32, floor: f32) -> bool {
    score >= tau && min + FLOOR_PER_CHAR * k as f32 >= floor
}

/// Everything measured about one candidate, in the order the classifier was fitted on.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Evidence {
    /// spotter: per-character margin score, worst piece, characters, Latin script
    pub s: f32,
    pub m: f32,
    pub k: usize,
    pub lat: bool,
    /// transducer window log-likelihood: edited minus base, and the base's own value
    pub dtdt: f32,
    pub ll_tdt_base: f32,
    /// CTC whole-sentence log-likelihood: edited minus base
    pub dctc: f32,
    /// the splice changed the text; character edit distance base -> edited
    pub changed: bool,
    pub nchg: usize,
    /// cross-script evidence (`xsim::vector`)
    pub x: [f32; crate::xsim::N_EXTRA],
    /// the keyword came through an alias (a transliteration) rather than its own spelling
    pub via_alias: bool,
    /// window length in frames the transducer score was taken over
    pub win: usize,
    /// the further evidence an extended verifier reads (`EXTENDED`, filled by `pipeline::Booster`): empty
    /// unless a verifier asks for it or the candidates are being dumped
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra: Vec<f32>,
}

pub const N_FEATURES: usize = 27 + crate::xsim::N_EXTRA + 3;

/// What an extended verifier looks at beyond the `N_FEATURES` above: the 20 further features
/// of the reference pipeline's newer verifier, in its order and with its definitions (`nk` = the entry
/// lower-cased without spaces, hyphens, dots and apostrophes). None of them needs the transducer
/// window, so a first-stage verifier can use them all. Two things are this engine's own, as they
/// already are for the features above: `K` is the number of characters of the surface the spotter
/// matched (the entry itself, or the spoken form or alias that scored best), and the competition
/// features are taken over the gated candidates of the request's own list - what a served request
/// has - so a verifier is fitted on rows dumped per list condition.
pub const EXTENDED: [&str; 20] = [
    "span_frames",          // frames of the spotted span
    "span_frames_per_char", // ... / K
    "span_greedy_mean",     // mean and minimum over the span of the frame's best log-prob (CTC confidence)
    "span_greedy_min",
    "span_blank_frac",      // share of the span's frames whose best token is blank
    "span_emits_per_char",  // frames of the span whose best token is not blank, / K
    "n_overlap",            // other gated candidates whose span overlaps this one
    "best_other_s",         // the best spot score among them (NO_OTHER when there is none)
    "s_minus_best_other",
    "s_rank",               // rank of the spot score among the utterance's gated candidates, 1 = best
    "n_cands",              // gated candidates in the utterance
    "kw_chars",             // len(nk)
    "kw_pieces",            // pieces of the entry without its spaces
    "kw_words",             // whitespace-separated words of the entry
    "kw_digit_frac",        // digits (Arabic and Thai) / len(nk)
    "kw_latin_frac",        // Latin letters / len(nk)
    "fuzzy_base",           // partial_ratio(nk, normalised base text)
    "fuzzy_ctc",            // partial_ratio(nk, normalised CTC greedy text)
    "nchg_per_char",        // characters the splice changed / len(nk)
    "m_minus_s",            // worst piece margin minus the mean score
];
pub const N_EXTENDED: usize = EXTENDED.len();
pub const N_FEATURES_EXT: usize = N_FEATURES + N_EXTENDED;
/// `best_other_s` of a candidate nothing competes with (as in the reference pipeline)
pub const NO_OTHER: f32 = -20.0;

/// The entries of the feature vector that come from the transducer window (`dtdt`, its
/// normalisations and Latin slopes, the window length and the base window likelihood per
/// frame): a first-stage verifier (`kws_verifier_stage1.json`, fitted with `--mask-tdt`) sees them
/// as 0 and rejects the obvious decoys before the window is computed.
pub const TDT_FEATURES: [usize; 8] = [4, 6, 11, 18, 20, 25, 36, 37];

impl Evidence {
    /// The feature vector: the Python original's 27 (13 base + Latin flag + 13 Latin slopes), the
    /// 8 cross-script ones, then three of this engine's own (alias route, window length, the
    /// base window likelihood per frame).
    pub fn features(&self) -> Vec<f32> {
        let k = self.k.max(1) as f32;
        let fl = self.m + FLOOR_PER_CHAR * k;
        let l = self.lat as u8 as f32;
        let c = self.nchg.max(1) as f32;
        let base = [
            self.s,
            fl,
            self.k.min(30) as f32,
            6f32 - k.min(6.0),
            self.dtdt / k,
            self.dctc / k,
            self.dtdt,
            self.dctc,
            self.changed as u8 as f32,
            self.nchg.min(40) as f32,
            self.nchg as f32 / k,
            self.dtdt / c,
            self.dctc / c,
        ];
        let mut v = Vec::with_capacity(N_FEATURES);
        v.extend_from_slice(&base);
        v.push(l);
        v.extend(base.iter().map(|x| l * x));
        v.extend_from_slice(&self.x);
        v.push(self.via_alias as u8 as f32);
        v.push(self.win as f32);
        v.push(if self.win > 0 { self.ll_tdt_base / self.win as f32 } else { 0.0 });
        v
    }

    /// `features()` followed by the `EXTENDED` block (zeros when it was not computed).
    pub fn features_ext(&self) -> Vec<f32> {
        let mut v = self.features();
        v.extend_from_slice(&self.extra);
        v.resize(N_FEATURES_EXT, 0.0);
        v
    }

    /// The vector a verifier fitted on `n_features` features expects.
    pub fn features_for(&self, n_features: usize) -> Vec<f32> {
        if n_features == N_FEATURES_EXT {
            self.features_ext()
        } else {
            self.features()
        }
    }
}

/// How the spotter ran when a verifier's training rows were dumped. A verifier judges candidates as
/// that spotter produces them, so the pipeline runs the spotter the same way (`spotter` in the
/// verifier file). A file without the entry was fitted on `SpotterCfg::LEGACY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SpotterCfg {
    /// most frames in a row a path may wait on one character; `null` = no limit
    pub max_gap: Option<usize>,
    /// a path may skip at most one character in `skip_div` (two at least); `null` = no limit
    pub skip_div: Option<usize>,
}

impl SpotterCfg {
    /// What verifier files without a `spotter` entry were fitted on.
    pub const LEGACY: SpotterCfg = SpotterCfg { max_gap: Some(6), skip_div: Some(4) };
}

impl Default for SpotterCfg {
    /// No limits, as the reference pipeline's spotter runs: a path waits as long as it likes at
    /// `max(blank, repeat)` per frame and skips as many characters as its score can pay for (the
    /// loose gate on the per-character score stops it at about three in five).
    fn default() -> Self {
        SpotterCfg { max_gap: None, skip_div: None }
    }
}

#[derive(serde::Deserialize)]
struct TreeJson {
    feat: Vec<usize>,
    thr: Vec<f32>,
    left: Vec<usize>,
    right: Vec<usize>,
    leaf: Vec<bool>,
    value: Vec<f32>,
    miss_left: Vec<bool>,
}

#[derive(serde::Deserialize)]
struct VerifierJson {
    #[serde(default)]
    kind: String,
    n_features: usize,
    baseline: f32,
    trees: Vec<TreeJson>,
    #[serde(default = "default_theta")]
    theta: f32,
    #[serde(default)]
    theta_latin: Option<f32>,
    #[serde(default)]
    spotter: Option<SpotterCfg>,
}

fn default_theta() -> f32 {
    0.5
}

/// Binary gradient-boosted trees as exported from scikit-learn: raw score = baseline + sum of
/// leaf values, p = sigmoid(raw). A sample goes left when `x[feat] <= thr` (NaN where the
/// training data's missing values went).
pub struct Verifier {
    trees: Vec<TreeJson>,
    baseline: f32,
    pub n_features: usize,
    pub theta: f32,
    pub theta_latin: f32,
    pub kind: String,
    /// the spotter its training rows came from
    pub spotter: SpotterCfg,
}

impl Verifier {
    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let j: VerifierJson = serde_json::from_str(&s).with_context(|| format!("parse {}", path.display()))?;
        if j.n_features != N_FEATURES && j.n_features != N_FEATURES_EXT {
            anyhow::bail!("{}: fitted on {} features, this engine computes {} (or {} with the extended block)", path.display(), j.n_features, N_FEATURES, N_FEATURES_EXT);
        }
        Ok(Verifier { theta_latin: j.theta_latin.unwrap_or(j.theta), theta: j.theta, n_features: j.n_features, baseline: j.baseline, trees: j.trees, kind: j.kind, spotter: j.spotter.unwrap_or(SpotterCfg::LEGACY) })
    }

    pub fn raw(&self, x: &[f32]) -> f32 {
        let mut out = self.baseline;
        for t in &self.trees {
            let mut n = 0usize;
            while !t.leaf[n] {
                let v = x[t.feat[n]];
                n = if v.is_nan() {
                    if t.miss_left[n] { t.left[n] } else { t.right[n] }
                } else if v <= t.thr[n] {
                    t.left[n]
                } else {
                    t.right[n]
                };
            }
            out += t.value[n];
        }
        out
    }

    pub fn prob(&self, x: &[f32]) -> f32 {
        1.0 / (1.0 + (-self.raw(x)).exp())
    }

    /// The probability for a candidate's evidence, in the feature layout this verifier was fitted on.
    pub fn prob_of(&self, ev: &Evidence) -> f32 {
        self.prob(&ev.features_for(self.n_features))
    }

    /// Fitted with the `EXTENDED` block: the pipeline has to compute it.
    pub fn wants_extra(&self) -> bool {
        self.n_features == N_FEATURES_EXT
    }

    pub fn threshold(&self, lat: bool) -> f32 {
        if lat { self.theta_latin } else { self.theta }
    }
}

/// A candidate with its probability and frame span.
#[derive(Clone, Debug)]
pub struct Scored {
    pub idx: usize,
    pub p: f32,
    pub t0: usize,
    pub t1: usize,
    pub lat: bool,
}

/// Keep the candidates at or above their threshold, best first, dropping any that overlaps a kept
/// span; returned in time order.
pub fn resolve(cands: &[Scored], theta: f32, theta_latin: f32) -> Vec<Scored> {
    let mut ok: Vec<&Scored> = cands.iter().filter(|c| c.p >= if c.lat { theta_latin } else { theta }).collect();
    ok.sort_by(|a, b| b.p.partial_cmp(&a.p).unwrap().then(a.t0.cmp(&b.t0)));
    let mut taken: Vec<Scored> = Vec::new();
    for c in ok {
        if taken.iter().all(|k| c.t1 < k.t0 || c.t0 > k.t1) {
            taken.push(c.clone());
        }
    }
    taken.sort_by_key(|c| c.t0);
    taken
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trees_evaluate_like_the_export() {
        // one tree: x[0] <= 0.5 -> leaf -1 ; else leaf +2 ; baseline 0.1
        let j = r#"{"kind":"gbdt","n_features":38,"baseline":0.1,"theta":0.4,"theta_latin":0.3,
            "trees":[{"feat":[0,0,0],"thr":[0.5,0,0],"left":[1,0,0],"right":[2,0,0],"leaf":[false,true,true],"value":[0,-1.0,2.0],"miss_left":[true,false,false]}]}"#;
        let dir = std::env::temp_dir().join(format!("verifier_test_{}.json", std::process::id()));
        std::fs::write(&dir, j).unwrap();
        let v = Verifier::load(&dir).unwrap();
        let mut x = vec![0.0f32; N_FEATURES];
        assert!((v.raw(&x) - (-0.9)).abs() < 1e-6);
        x[0] = 1.0;
        assert!((v.raw(&x) - 2.1).abs() < 1e-6);
        x[0] = f32::NAN;
        assert!((v.raw(&x) - (-0.9)).abs() < 1e-6);
        assert_eq!((v.theta, v.theta_latin), (0.4, 0.3));
        assert_eq!(v.spotter, SpotterCfg::LEGACY); // an older file says nothing about the spotter
        // a file that does: `null` is "no limit"
        std::fs::write(&dir, j.replacen("\"kind\":\"gbdt\"", "\"kind\":\"gbdt\",\"spotter\":{\"max_gap\":null,\"skip_div\":4}", 1)).unwrap();
        assert_eq!(Verifier::load(&dir).unwrap().spotter, SpotterCfg { max_gap: None, skip_div: Some(4) });
        assert_eq!(SpotterCfg::default(), SpotterCfg { max_gap: None, skip_div: None });
        let _ = std::fs::remove_file(&dir);
    }

    #[test]
    fn resolve_keeps_disjoint_best_first() {
        let c = vec![
            Scored { idx: 0, p: 0.9, t0: 0, t1: 5, lat: false },
            Scored { idx: 1, p: 0.8, t0: 3, t1: 8, lat: false },
            Scored { idx: 2, p: 0.35, t0: 10, t1: 12, lat: true },
            Scored { idx: 3, p: 0.35, t0: 14, t1: 15, lat: false },
        ];
        let r = resolve(&c, 0.4, 0.3);
        assert_eq!(r.iter().map(|x| x.idx).collect::<Vec<_>>(), vec![0, 2]);
    }

    #[test]
    fn feature_vector_length() {
        let mut e = Evidence { k: 5, nchg: 3, win: 10, ll_tdt_base: -5.0, ..Default::default() };
        assert_eq!(e.features().len(), N_FEATURES);
        assert_eq!(e.features_ext().len(), N_FEATURES_EXT); // zeros for a block that was not computed
        e.extra = (0..N_EXTENDED).map(|i| i as f32 + 1.0).collect();
        let v = e.features_ext();
        assert_eq!(&v[..N_FEATURES], &e.features()[..]);
        assert_eq!(v[N_FEATURES], 1.0);
        assert_eq!(v[N_FEATURES_EXT - 1], N_EXTENDED as f32);
        assert_eq!(e.features_for(N_FEATURES).len(), N_FEATURES);
        assert_eq!(e.features_for(N_FEATURES_EXT).len(), N_FEATURES_EXT);
    }
}
