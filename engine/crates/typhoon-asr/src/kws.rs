//! Keyword boosting on the CTC head: "tau-splice" keyword spotting, the recipe the hybrid model's
//! card describes (hence `card` in the options; the verified pipeline of `pipeline.rs` builds on it).
//!
//! For every keyword of a bias list, all SentencePiece segmentations of the (NFKC-normalised)
//! keyword form a small token lattice; the lattice is Viterbi-aligned against the CTC per-frame
//! log-probs `[T, V+1]` so that each piece is emitted on one frame (optionally stretched over
//! following frames), consecutive pieces may be separated by up to `max_gap` blank frames, and the
//! alignment may start and end anywhere. Spots whose path score (sum of the frame log-probs) is
//! at least `tau` are kept, overlapping spots are resolved greedily by score, and each accepted
//! spot replaces the tokens the greedy decode emitted inside its frame span with the keyword text.
//!
//! The CTC head is frame-aligned with the TDT head (same encoder, 80 ms frames), so the spliced
//! transcript can be based either on the CTC greedy decode or on the TDT decode.
//!
//! Long lists: before a keyword's alignment runs, three upper bounds on the score any alignment of
//! it could reach are tried, cheapest first: every piece on its best frame anywhere (a lattice walk
//! over per-token maxima computed once per utterance); the pieces in order over blocks of 8 frames
//! (a lattice walk per block over per-token block maxima); and the pieces in order over the frames,
//! within `max_gap` frames of each other and stretched at their real cost, but with the blank
//! frames in between free (a sliding-window DP, O(T x edges)). A keyword whose bound is below `tau`
//! cannot produce a spot and is skipped; the spots found are exactly those of the full search
//! (`TYPHOON_KWS_NOPRUNE=1` runs the full search for every keyword, `TYPHOON_KWS_DEBUG=1` prints
//! how many keywords each stage let through and the time of each stage).

use std::collections::HashMap;

use unicode_normalization::UnicodeNormalization;

use crate::decoder::Decoded;
use crate::tensor::Mat;
use crate::tokenizer::Tokenizer;

const MAX_PIECE_CHARS: usize = 24;

/// How a candidate alignment is scored against `tau` (and ranked against overlapping spots).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ScoreMode {
    /// sum of the frame log-probs along the path
    Raw,
    /// that sum divided by the number of pieces
    Mean,
    /// log-likelihood ratio against the greedy path over the same frames (sum of per-frame maxima)
    Llr,
    /// the ratio divided by the number of pieces
    LlrMean,
}

impl std::str::FromStr for ScoreMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "raw" | "sum" => Ok(ScoreMode::Raw),
            "mean" => Ok(ScoreMode::Mean),
            "llr" => Ok(ScoreMode::Llr),
            "llr-mean" | "llrmean" | "llr_mean" => Ok(ScoreMode::LlrMean),
            _ => Err(anyhow::anyhow!("unknown score mode {s:?} (raw | mean | llr | llr-mean)")),
        }
    }
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Spot {
    /// index into the keyword list handed to `spot_all`
    pub keyword: usize,
    /// first / last encoder frame of the alignment (inclusive)
    pub start: usize,
    pub end: usize,
    /// the score in the spotter's `ScoreMode` (compared with `tau`)
    pub score: f32,
    /// sum of the frame log-probs along the best path
    pub raw: f32,
    /// raw minus the greedy path's score over the same frames (<= 0)
    pub llr: f32,
    /// number of pieces on the path
    pub pieces: usize,
}

/// A keyword the spotter accepted, in seconds of audio (what a transcription returns).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Hit {
    /// the entry's text, as spliced into the transcript
    pub text: String,
    /// the spoken form that matched, when the entry was found through one that differs from its text
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spoken: Option<String>,
    pub start_s: f32,
    pub end_s: f32,
    /// the spot's score (per-piece mean log-prob by default; compared with `tau`)
    pub score: f32,
}

/// One entry of a keyword list as a client writes it: the text to put in the transcript, the
/// forms it may be spoken as (each is aligned on its own; the text itself always is), and an
/// optional threshold of its own.
///
/// Text form: `text`, or `text = spoken | spoken | …` (`=` and `|` are reserved; an entry that
/// needs them literally goes in the JSON object form). JSON form: a string in that syntax, or
/// `{"text": "Linux", "spoken": ["ลินุกซ์", "ลีนุกซ์"], "tau": -5}` (`spoken` may be a
/// single string; `tau` optional).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Entry {
    pub text: String,
    #[serde(default, deserialize_with = "one_or_many")]
    pub spoken: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tau: Option<f32>,
}

fn one_or_many<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    use serde::Deserialize;
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    Ok(match OneOrMany::deserialize(d)? {
        OneOrMany::One(s) => vec![s],
        OneOrMany::Many(v) => v,
    })
}

impl Entry {
    pub fn plain(text: &str) -> Entry {
        Entry { text: text.trim().to_string(), spoken: Vec::new(), tau: None }
    }

    /// `text` or `text = spoken | spoken`; `None` when the text is empty.
    pub fn parse(line: &str) -> Option<Entry> {
        let line = line.trim();
        let (text, spoken) = match line.split_once('=') {
            Some((t, s)) => (t.trim(), s.split('|').map(str::trim).filter(|x| !x.is_empty()).map(String::from).collect()),
            None => (line, Vec::new()),
        };
        if text.is_empty() {
            return None;
        }
        Some(Entry { text: text.to_string(), spoken, tau: None }.tidy())
    }

    /// spoken forms trimmed, deduplicated, and never the text itself
    fn tidy(mut self) -> Entry {
        self.text = self.text.trim().to_string();
        let mut seen = std::collections::HashSet::new();
        seen.insert(self.text.clone());
        self.spoken = self.spoken.iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty() && seen.insert(s.clone())).collect();
        self
    }

    /// every form the entry is aligned with: its text, then its spoken forms
    pub fn forms(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.text.as_str()).chain(self.spoken.iter().map(String::as_str))
    }
}

/// A keyword list as a request carries it: a JSON array (strings in the text syntax, or entry
/// objects) or entries separated by commas and newlines (`loose` also splits on spaces and reads
/// every word literally — the OpenAI `prompt` field). Duplicates are dropped, first one wins.
/// Text that merely starts with `[` but is not JSON is read as text; a JSON array with an element
/// that is neither a string nor an entry object is an error (what the client did wrong).
pub fn parse_list(text: &str, loose: bool) -> Result<Vec<Entry>, String> {
    let text = text.trim();
    let split = |t: &str| -> Vec<Entry> {
        t.split(|c: char| c == ',' || c == '\n' || c == '\r' || (loose && c.is_whitespace()))
            .filter_map(|x| if loose { Some(Entry::plain(x)).filter(|e| !e.text.is_empty()) } else { Entry::parse(x) })
            .collect()
    };
    let items = match serde_json::from_str::<Vec<serde_json::Value>>(text) {
        Ok(v) if text.starts_with('[') => {
            let mut items = Vec::with_capacity(v.len());
            for (i, it) in v.into_iter().enumerate() {
                match it {
                    serde_json::Value::String(s) => items.extend(Entry::parse(&s)),
                    serde_json::Value::Object(_) => match serde_json::from_value::<Entry>(it) {
                        Ok(e) => items.extend(Some(e.tidy()).filter(|e| !e.text.is_empty())),
                        Err(e) => return Err(format!("keyword entry {i}: {e} (an entry is a string, or {{\"text\": …, \"spoken\": [...], \"tau\": …}})")),
                    },
                    other => return Err(format!("keyword entry {i}: {other} is neither a string nor an entry object")),
                }
            }
            items
        }
        _ => split(text),
    };
    let mut seen = std::collections::HashSet::new();
    Ok(items.into_iter().filter(|e| seen.insert(serde_json::to_string(e).unwrap_or_default())).collect())
}

#[derive(Clone)]
struct Edge {
    from: usize,
    to: usize,
    token: usize,
}

/// One keyword compiled into its piece lattice. An entry with spoken forms compiles into one
/// `Keyword` per form, all carrying the entry's text.
#[derive(Clone)]
pub struct Keyword {
    /// what a spot of it puts in the transcript
    pub text: String,
    /// the form the lattice was built from (the text itself for a plain entry)
    pub spoken: String,
    /// the entry's own threshold, if it has one
    pub tau: Option<f32>,
    edges: Vec<Edge>,
    n_nodes: usize,
}

impl Keyword {
    /// number of lattice edges (segmentation pieces) — the cost of aligning the keyword
    pub fn n_edges(&self) -> usize {
        self.edges.len()
    }
}

pub struct KeywordSpotter {
    piece_ids: HashMap<String, usize>,
    /// the form of SARA AM the pieces are written in (keywords are brought to it)
    sara_am: crate::tokenizer::SaraAm,
    pub blank: usize,
    pub max_gap: usize,
    pub tau: f32,
    pub mode: ScoreMode,
}

/// SentencePiece-style text normalisation: NFKC (Thai SARA AM `ำ` becomes `ํ` + `า`, which is also
/// how a model whose tokenizer uses that normaliser emits it; `KeywordSpotter::compile` then brings it to the form
/// of the vocabulary), spaces become the word-boundary piece `▁`.
pub fn normalize_keyword(s: &str) -> Vec<char> {
    s.nfkc().map(|c| if c.is_whitespace() { '\u{2581}' } else { c }).collect()
}

/// Per-frame and per-token quantities every keyword's alignment needs; computed once per
/// log-prob matrix (one pass over it). The per-token values are those the score mode uses:
/// the log-prob itself, or the log-prob minus the frame's maximum for the llr modes.
struct FrameStats {
    /// prefix sums of the blank log-prob (gap scoring)
    blank_cum: Vec<f32>,
    /// prefix sums of the per-frame maximum (the greedy path)
    max_cum: Vec<f32>,
    /// the per-frame maximum itself
    rowmax: Vec<f32>,
    /// per block of frames and token, the best frame of the block: `[nblocks][vocab]`
    blockmax: Vec<f32>,
    /// per token, the best frame of all
    tokmax: Vec<f32>,
}

impl FrameStats {
    fn new(logp: &Mat, blank: usize, llr: bool, block: usize) -> Self {
        let (t_len, v) = (logp.rows, logp.cols);
        let nb = t_len.div_ceil(block);
        let mut blank_cum = vec![0.0f32; t_len + 1];
        let mut max_cum = vec![0.0f32; t_len + 1];
        let mut rowmax = vec![0.0f32; t_len];
        let mut blockmax = vec![f32::NEG_INFINITY; nb * v];
        for t in 0..t_len {
            let row = logp.row(t);
            let mx = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            rowmax[t] = mx;
            blank_cum[t + 1] = blank_cum[t] + row[blank];
            max_cum[t + 1] = max_cum[t] + mx;
            // `max` rather than a compare-and-store: the loop then vectorises
            let bm = &mut blockmax[(t / block) * v..(t / block + 1) * v];
            if llr {
                for (m, &x) in bm.iter_mut().zip(row) {
                    *m = m.max(x - mx);
                }
            } else {
                for (m, &x) in bm.iter_mut().zip(row) {
                    *m = m.max(x);
                }
            }
        }
        let mut tokmax = vec![f32::NEG_INFINITY; v];
        for b in 0..nb {
            for (m, &x) in tokmax.iter_mut().zip(&blockmax[b * v..(b + 1) * v]) {
                *m = m.max(x);
            }
        }
        FrameStats { blank_cum, max_cum, rowmax, blockmax, tokmax }
    }
}

/// `TYPHOON_KWS_NOPRUNE=1`: align every keyword in full (no upper-bound test)
fn prune_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_KWS_NOPRUNE").is_err())
}

/// `TYPHOON_KWS_DEBUG=1`: one line per `spot_all` call on stderr (frames, keywords through each
/// stage, time per stage)
fn debug_enabled() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_KWS_DEBUG").is_ok())
}

/// How far a keyword got: its pieces cannot reach `tau` even on their best frames; not in order
/// over the blocks; not in order within the gaps over the frames; aligned in full.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Pieces,
    Blocks,
    Order,
    Full,
}

/// slack on the bound so that float rounding can never drop a spot the full search would keep
const BOUND_SLACK: f32 = 1e-2;

impl KeywordSpotter {
    pub fn new(tok: &Tokenizer, blank: usize, max_gap: usize, tau: f32) -> Self {
        let mut piece_ids = HashMap::with_capacity(tok.pieces.len());
        for (i, p) in tok.pieces.iter().enumerate() {
            if !(p.starts_with('<') && p.ends_with('>')) {
                piece_ids.insert(p.clone(), i);
            }
        }
        KeywordSpotter { piece_ids, sara_am: crate::tokenizer::SaraAm::of(&tok.pieces), blank, max_gap, tau, mode: ScoreMode::Mean }
    }

    pub fn with_mode(mut self, mode: ScoreMode) -> Self {
        self.mode = mode;
        self
    }

    /// Build the segmentation lattice of one keyword; `None` when some character cannot be
    /// produced by any piece (then the model could never have emitted it either).
    pub fn compile(&self, text: &str) -> Option<Keyword> {
        let mut chars = normalize_keyword(text);
        self.sara_am.apply(&mut chars);
        let n = chars.len();
        if n == 0 {
            return None;
        }
        let mut edges = Vec::new();
        let mut reach = vec![false; n + 1];
        reach[0] = true;
        for i in 0..n {
            if !reach[i] {
                continue;
            }
            let mut s = String::new();
            for j in i + 1..=n.min(i + MAX_PIECE_CHARS) {
                s.push(chars[j - 1]);
                if let Some(&id) = self.piece_ids.get(&s) {
                    edges.push(Edge { from: i, to: j, token: id });
                    reach[j] = true;
                }
                // word-initial variant: the piece carrying the preceding word boundary
                if i == 0 && !s.starts_with('\u{2581}') {
                    if let Some(&id) = self.piece_ids.get(&format!("\u{2581}{s}")) {
                        edges.push(Edge { from: i, to: j, token: id });
                        reach[j] = true;
                    }
                }
            }
        }
        if !reach[n] {
            return None;
        }
        Some(Keyword { text: text.to_string(), spoken: text.to_string(), tau: None, edges, n_nodes: n + 1 })
    }

    /// Compile a whole list of plain entries, in order; entries no piece can produce are left out.
    pub fn compile_all<S: AsRef<str>>(&self, texts: &[S]) -> Vec<Keyword> {
        texts.iter().filter_map(|t| self.compile(t.as_ref())).collect()
    }

    /// Compile an entry: one keyword per form (the text, then each spoken form), every one
    /// writing the entry's text; forms no piece can produce are left out.
    pub fn compile_entry(&self, e: &Entry) -> Vec<Keyword> {
        e.forms()
            .filter_map(|f| self.compile(f))
            .map(|mut k| {
                k.text = e.text.clone();
                k.tau = e.tau;
                k
            })
            .collect()
    }

    /// Compile a list of entries, in order.
    pub fn compile_entries(&self, entries: &[Entry]) -> Vec<Keyword> {
        entries.iter().flat_map(|e| self.compile_entry(e)).collect()
    }

    /// frames per block of the block bound: the next piece must start within `max_gap + 1` frames
    /// of the previous one, so it lies in the same block or the next
    fn block_frames(&self) -> usize {
        (self.max_gap + 2).max(8)
    }

    fn frame_stats(&self, logp: &Mat) -> FrameStats {
        FrameStats::new(logp, self.blank, matches!(self.mode, ScoreMode::Llr | ScoreMode::LlrMean), self.block_frames())
    }

    /// Upper bound 1: every piece on its best frame anywhere (gaps and stretched frames only ever
    /// subtract), i.e. the best lattice path under per-token maxima. `None` when the bound says
    /// no alignment can reach `tau`; otherwise the bound itself.
    fn bound_pieces(&self, fs: &FrameStats, kw: &Keyword, tau: f32) -> Option<f32> {
        let per_piece = matches!(self.mode, ScoreMode::Mean | ScoreMode::LlrMean);
        let tm = &fs.tokmax;
        // edges are stored by increasing source node, so one pass relaxes the whole DAG
        let mut node = vec![f32::NEG_INFINITY; kw.n_nodes];
        node[0] = 0.0;
        for e in &kw.edges {
            if node[e.from] == f32::NEG_INFINITY {
                continue;
            }
            let w = if per_piece { tm[e.token] - tau } else { tm[e.token] };
            let c = node[e.from] + w;
            if c > node[e.to] {
                node[e.to] = c;
            }
        }
        let bound = node[kw.n_nodes - 1];
        let ok = if per_piece { bound >= -BOUND_SLACK } else { bound >= tau - BOUND_SLACK };
        ok.then_some(bound)
    }

    /// Upper bound 2: the pieces in order over blocks of frames, each piece at its block's best
    /// frame, the next piece in the same block or the next one (the gap is shorter than a block),
    /// a stretch across a block boundary at the block's best value, everything else free. A lattice
    /// walk per block: O(T / block x edges).
    fn bound_blocks(&self, fs: &FrameStats, kw: &Keyword, tau: f32) -> Option<f32> {
        let per_piece = matches!(self.mode, ScoreMode::Mean | ScoreMode::LlrMean);
        let adj = if per_piece { tau } else { 0.0 };
        let v = fs.tokmax.len();
        let nb = fs.blockmax.len() / v.max(1);
        let ne = kw.edges.len();
        let nn = kw.n_nodes;
        let neg = f32::NEG_INFINITY;
        let mut f_prev = vec![neg; ne];
        let mut f_cur = vec![neg; ne];
        let mut g_prev = vec![neg; nn];
        let mut g_cur = vec![neg; nn];
        g_prev[0] = 0.0;
        let mut bound = neg;
        for b in 0..nb {
            let bm = &fs.blockmax[b * v..(b + 1) * v];
            for x in g_cur.iter_mut() {
                *x = neg;
            }
            g_cur[0] = 0.0;
            // edges by increasing source node: every edge into a node is done before its outgoing ones
            for (ei, e) in kw.edges.iter().enumerate() {
                let m = bm[e.token];
                let enter = if e.from == 0 {
                    0.0
                } else {
                    let (a, c) = (g_prev[e.from], g_cur[e.from]);
                    if a > c {
                        a
                    } else {
                        c
                    }
                };
                let x = enter + (m - adj); // the piece emitted in this block
                let y = f_prev[ei] + m; // or stretched into it from the block before
                let val = if x > y { x } else { y };
                f_cur[ei] = val;
                if val > g_cur[e.to] {
                    g_cur[e.to] = val;
                }
            }
            if g_cur[nn - 1] > bound {
                bound = g_cur[nn - 1];
            }
            std::mem::swap(&mut f_prev, &mut f_cur);
            std::mem::swap(&mut g_prev, &mut g_cur);
        }
        let ok = if per_piece { bound >= -BOUND_SLACK } else { bound >= tau - BOUND_SLACK };
        ok.then_some(bound)
    }

    /// Upper bound 3: the pieces in order over the frames, each on one frame or stretched over the
    /// following ones at the real cost, the next piece within `max_gap` frames of the previous one,
    /// but the blank frames in between free (they only subtract) and no blank required between
    /// two identical pieces. A sliding-window DP over (edge, frame): O(T x edges).
    fn bound_ordered(&self, logp: &Mat, fs: &FrameStats, kw: &Keyword, tau: f32) -> Option<f32> {
        let t_len = logp.rows;
        let ne = kw.edges.len();
        let nn = kw.n_nodes;
        let llr = matches!(self.mode, ScoreMode::Llr | ScoreMode::LlrMean);
        let per_piece = matches!(self.mode, ScoreMode::Mean | ScoreMode::LlrMean);
        let adj = if per_piece { tau } else { 0.0 };
        let neg = f32::NEG_INFINITY;
        // per node, a monotone queue of (frame, best score of a path ending at that node on that
        // frame) over the last max_gap + 1 frames, in a ring of capacity `w`
        let w = self.max_gap + 3;
        let mut ring: Vec<(usize, f32)> = vec![(0, neg); nn * w];
        let mut head = vec![0usize; nn];
        let mut len = vec![0usize; nn];
        let mut f_prev = vec![neg; ne];
        let mut f_cur = vec![neg; ne];
        let mut g = vec![neg; nn];
        let mut bound = neg;
        for t in 0..t_len {
            let row = logp.row(t);
            let rm = fs.rowmax[t];
            // the previous piece's last frame must lie in [t - 1 - max_gap, t - 1]
            let lo = (t + 1).saturating_sub(self.max_gap + 2);
            for n in 1..nn {
                while len[n] > 0 && ring[n * w + head[n]].0 < lo {
                    head[n] = (head[n] + 1) % w;
                    len[n] -= 1;
                }
                g[n] = neg;
            }
            for (ei, e) in kw.edges.iter().enumerate() {
                let base = {
                    let v = row[e.token];
                    if llr {
                        v - rm
                    } else {
                        v
                    }
                };
                let enter = if e.from == 0 {
                    0.0
                } else if len[e.from] > 0 {
                    ring[e.from * w + head[e.from]].1
                } else {
                    neg
                };
                let a = enter + (base - adj); // emit the piece here
                let b = f_prev[ei] + base; // or stretch it from the previous frame
                let v = if a > b { a } else { b };
                f_cur[ei] = v;
                if v > g[e.to] {
                    g[e.to] = v;
                }
            }
            if g[nn - 1] > bound {
                bound = g[nn - 1];
            }
            for n in 1..nn - 1 {
                let v = g[n];
                if v == neg {
                    continue;
                }
                while len[n] > 0 {
                    let bi = (head[n] + len[n] - 1) % w;
                    if ring[n * w + bi].1 <= v {
                        len[n] -= 1;
                    } else {
                        break;
                    }
                }
                let bi = (head[n] + len[n]) % w;
                ring[n * w + bi] = (t, v);
                len[n] += 1;
            }
            std::mem::swap(&mut f_prev, &mut f_cur);
        }
        let ok = if per_piece { bound >= -BOUND_SLACK } else { bound >= tau - BOUND_SLACK };
        ok.then_some(bound)
    }

    /// Which stage lets the keyword through (every bound is exact: `Full` is the only stage at
    /// which a spot can exist).
    fn stage(&self, logp: &Mat, fs: &FrameStats, kw: &Keyword, tau: f32) -> Stage {
        if self.bound_pieces(fs, kw, tau).is_none() {
            Stage::Pieces
        } else if self.bound_blocks(fs, kw, tau).is_none() {
            Stage::Blocks
        } else if self.bound_ordered(logp, fs, kw, tau).is_none() {
            Stage::Order
        } else {
            Stage::Full
        }
    }

    /// Best-scoring, non-overlapping occurrences of one keyword in the log-probs `[T, V+1]`.
    pub fn spot(&self, logp: &Mat, kw: &Keyword, keyword_idx: usize) -> Vec<Spot> {
        let fs = self.frame_stats(logp);
        self.spot_with(logp, &fs, kw, keyword_idx, self.tau)
    }

    fn spot_with(&self, logp: &Mat, fs: &FrameStats, kw: &Keyword, keyword_idx: usize, tau: f32) -> Vec<Spot> {
        self.spot_core(logp, fs, kw, keyword_idx, tau, prune_enabled())
    }

    fn spot_core(&self, logp: &Mat, fs: &FrameStats, kw: &Keyword, keyword_idx: usize, tau: f32, prune: bool) -> Vec<Spot> {
        let t_len = logp.rows;
        let ne = kw.edges.len();
        if t_len == 0 || ne == 0 {
            return Vec::new();
        }
        if prune && self.stage(logp, fs, kw, tau) != Stage::Full {
            return Vec::new();
        }
        // dp[t][e] = (score, start, pieces): edge e's token emitted (or stretched) on frame t
        let neg = f32::NEG_INFINITY;
        let mut dp = vec![(neg, 0usize, 0u32); t_len * ne];
        // edges that can follow each node
        let mut by_from: Vec<Vec<usize>> = vec![Vec::new(); kw.n_nodes];
        for (ei, e) in kw.edges.iter().enumerate() {
            by_from[e.from].push(ei);
        }
        let blank_cum = &fs.blank_cum;
        let max_cum = &fs.max_cum;
        for t in 0..t_len {
            let row = logp.row(t);
            for &ei in &by_from[0] {
                let s = row[kw.edges[ei].token];
                if s > dp[t * ne + ei].0 {
                    dp[t * ne + ei] = (s, t, 1);
                }
            }
        }
        let mut cands: Vec<Spot> = Vec::new();
        for t in 0..t_len {
            for ei in 0..ne {
                let (sc, start, np) = dp[t * ne + ei];
                if sc == neg {
                    continue;
                }
                let e = &kw.edges[ei];
                if e.to == kw.n_nodes - 1 {
                    let llr = sc - (max_cum[t + 1] - max_cum[start]);
                    let score = match self.mode {
                        ScoreMode::Raw => sc,
                        ScoreMode::Mean => sc / np as f32,
                        ScoreMode::Llr => llr,
                        ScoreMode::LlrMean => llr / np as f32,
                    };
                    cands.push(Spot { keyword: keyword_idx, start, end: t, score, raw: sc, llr, pieces: np as usize });
                }
                if t + 1 < t_len {
                    // stretch the same token over the next frame
                    let s2 = sc + logp.row(t + 1)[e.token];
                    if s2 > dp[(t + 1) * ne + ei].0 {
                        dp[(t + 1) * ne + ei] = (s2, start, np);
                    }
                }
                for &nj in &by_from[e.to] {
                    let e2 = &kw.edges[nj];
                    // CTC needs a blank between two identical consecutive tokens
                    let min_gap = if e2.token == e.token { 1 } else { 0 };
                    for g in min_gap..=self.max_gap {
                        let t2 = t + 1 + g;
                        if t2 >= t_len {
                            break;
                        }
                        let s2 = sc + (blank_cum[t2] - blank_cum[t + 1]) + logp.row(t2)[e2.token];
                        if s2 > dp[t2 * ne + nj].0 {
                            dp[t2 * ne + nj] = (s2, start, np + 1);
                        }
                    }
                }
            }
        }
        cands.retain(|c| c.score >= tau);
        cands.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        let mut kept: Vec<Spot> = Vec::new();
        for c in cands {
            if kept.iter().all(|k| c.end < k.start || c.start > k.end) {
                kept.push(c);
            }
        }
        kept
    }

    /// Spot every keyword of a list; overlaps between keywords resolved greedily by score.
    pub fn spot_all(&self, logp: &Mat, keywords: &[Keyword]) -> Vec<Spot> {
        self.spot_all_tau(logp, keywords, self.tau)
    }

    /// `spot_all` with a threshold other than the spotter's own (an entry's own `tau` wins over it).
    pub fn spot_all_tau(&self, logp: &Mat, keywords: &[Keyword], tau: f32) -> Vec<Spot> {
        let t0 = std::time::Instant::now();
        let fs = self.frame_stats(logp);
        let t1 = std::time::Instant::now();
        let mut all: Vec<Spot> = Vec::new();
        if debug_enabled() {
            // stage counts and times, then the full searches
            let (mut n1, mut n2, mut n3, mut n4) = (0usize, 0usize, 0usize, 0usize);
            let (mut tb1, mut tb2, mut tb3) = (0.0f64, 0.0f64, 0.0f64);
            let mut full: Vec<usize> = Vec::new();
            for (i, kw) in keywords.iter().enumerate() {
                let tau = kw.tau.unwrap_or(tau);
                let a = std::time::Instant::now();
                let p = self.bound_pieces(&fs, kw, tau);
                tb1 += a.elapsed().as_secs_f64();
                if p.is_none() {
                    n1 += 1;
                    continue;
                }
                let b = std::time::Instant::now();
                let q = self.bound_blocks(&fs, kw, tau);
                tb2 += b.elapsed().as_secs_f64();
                if q.is_none() {
                    n2 += 1;
                    continue;
                }
                let c = std::time::Instant::now();
                let o = self.bound_ordered(logp, &fs, kw, tau);
                tb3 += c.elapsed().as_secs_f64();
                if o.is_none() {
                    n3 += 1;
                    continue;
                }
                n4 += 1;
                full.push(i);
            }
            let t2 = std::time::Instant::now();
            for &i in &full {
                all.extend(self.spot_core(logp, &fs, &keywords[i], i, keywords[i].tau.unwrap_or(tau), false));
            }
            let t3 = std::time::Instant::now();
            eprintln!(
                "kws: T={} keywords={} pruned: pieces={} blocks={} order={} aligned={} spots={} | stats {:.2} ms, pieces {:.2} ms, blocks {:.2} ms, order {:.2} ms, full {:.2} ms",
                logp.rows, keywords.len(), n1, n2, n3, n4, all.len(), (t1 - t0).as_secs_f64() * 1e3, tb1 * 1e3, tb2 * 1e3, tb3 * 1e3, (t3 - t2).as_secs_f64() * 1e3
            );
        } else {
            for (i, kw) in keywords.iter().enumerate() {
                all.extend(self.spot_with(logp, &fs, kw, i, kw.tau.unwrap_or(tau)));
            }
        }
        all.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.start.cmp(&b.start)));
        let mut kept: Vec<Spot> = Vec::new();
        for c in all {
            if kept.iter().all(|k| c.end < k.start || c.start > k.end) {
                kept.push(c);
            }
        }
        kept.sort_by_key(|s| s.start);
        kept
    }
}

/// Replace the tokens of a greedy decode that were emitted inside each spot's frame span
/// (widened by `pad` frames on both sides) with the keyword text; returns the spliced transcript.
pub fn splice(tok: &Tokenizer, base: &Decoded, spots: &[Spot], keywords: &[Keyword], pad: usize) -> String {
    let mut out = String::new();
    let mut i = 0usize;
    let n = base.tokens.len();
    let mut pending: Vec<usize> = Vec::new();
    let flush = |pending: &mut Vec<usize>, out: &mut String| {
        if !pending.is_empty() {
            let piece = tok.decode(pending);
            if !out.is_empty() && tok.pieces[pending[0]].starts_with('\u{2581}') && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str(&piece);
            pending.clear();
        }
    };
    for sp in spots {
        let lo = sp.start.saturating_sub(pad);
        let hi = sp.end + pad;
        while i < n && base.frames[i] < lo {
            pending.push(base.tokens[i]);
            i += 1;
        }
        flush(&mut pending, &mut out);
        let mut had_boundary = false;
        while i < n && base.frames[i] <= hi {
            if tok.pieces[base.tokens[i]].starts_with('\u{2581}') {
                had_boundary = true;
            }
            i += 1;
        }
        let kw = &keywords[sp.keyword].text;
        let latin = kw.chars().any(|c| c.is_ascii_alphabetic());
        if !out.is_empty() && (had_boundary || latin) && !out.ends_with(' ') {
            out.push(' ');
        }
        out.push_str(kw);
        if latin {
            out.push(' ');
        }
    }
    while i < n {
        pending.push(base.tokens[i]);
        i += 1;
    }
    flush(&mut pending, &mut out);
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_tokenizer() -> Tokenizer {
        Tokenizer::from_pieces(vec!["<unk>".into(), "ก".into(), "ข".into(), "กข".into(), "▁".into(), "▁ก".into(), "a".into()])
    }

    #[test]
    fn lattice_has_all_segmentations() {
        let tok = toy_tokenizer();
        let sp = KeywordSpotter::new(&tok, 7, 6, -2.0);
        let kw = sp.compile("กข").unwrap();
        // ก+ข, กข, ▁ก+ข  -> 4 edges (ก, ▁ก, กข, ข)
        assert_eq!(kw.edges.len(), 4);
        assert!(sp.compile("z").is_none());
        assert_eq!(sp.compile_all(&["กข", "z", "a"]).len(), 2);
    }

    #[test]
    fn spots_and_splices() {
        let tok = toy_tokenizer();
        let blank = 7;
        let sp = KeywordSpotter::new(&tok, blank, 6, -2.0);
        // frames: blank blank ก blank ข blank a blank  (8 frames, 8 classes)
        let seq = [blank, blank, 1, blank, 2, blank, 6, blank];
        let mut logp = Mat::from_vec(8, 8, vec![-10.0; 64]);
        for (t, &k) in seq.iter().enumerate() {
            logp.row_mut(t)[k] = -0.01;
        }
        let kws = vec![sp.compile("กข").unwrap(), sp.compile("a").unwrap()];
        let spots = sp.spot_all(&logp, &kws);
        assert_eq!(spots.len(), 2);
        assert_eq!((spots[0].start, spots[0].end, spots[0].keyword), (2, 4, 0));
        assert_eq!((spots[1].start, spots[1].end, spots[1].keyword), (6, 6, 1));
        // splice into a greedy decode that misread ข as ก
        let base = Decoded { tokens: vec![1, 1, 6], frames: vec![2, 4, 6], durations: vec![] };
        let text = splice(&tok, &base, &spots, &kws, 0);
        assert_eq!(text, "กข a");
        // a keyword that is not there scores far below tau
        let kw2 = sp.compile("ขข").unwrap();
        assert!(sp.spot(&logp, &kw2, 0).is_empty());
        // a per-call threshold low enough accepts it
        assert!(!sp.spot_all_tau(&logp, &[kw2], -30.0).is_empty());
    }

    /// An entry found through a spoken form writes its text; an entry's own tau wins over the
    /// request's; the forms of one entry never spot the same span twice.
    #[test]
    fn spoken_forms_write_the_text() {
        let tok = toy_tokenizer();
        let blank = 7;
        let sp = KeywordSpotter::new(&tok, blank, 6, -2.0);
        let seq = [blank, blank, 1, blank, 2, blank, 6, blank];
        let mut logp = Mat::from_vec(8, 8, vec![-10.0; 64]);
        for (t, &k) in seq.iter().enumerate() {
            logp.row_mut(t)[k] = -0.01;
        }
        // "a" is what the audio says at frame 6; "กข" is said at frames 2-4 but should be written "b"
        // ("b" itself is not in the vocabulary: only the spoken form can find it)
        let entries = parse_list("b = กข | ข ก, a", false).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0], Entry { text: "b".into(), spoken: vec!["กข".into(), "ข ก".into()], tau: None });
        let kws = sp.compile_entries(&entries);
        // "b" cannot be compiled, "กข" and "ข ก" can, "a" can
        assert_eq!(kws.iter().map(|k| (k.text.as_str(), k.spoken.as_str())).collect::<Vec<_>>(), vec![("b", "กข"), ("b", "ข ก"), ("a", "a")]);
        let spots = sp.spot_all(&logp, &kws);
        assert_eq!(spots.iter().map(|s| (s.start, s.end, kws[s.keyword].text.as_str(), kws[s.keyword].spoken.as_str())).collect::<Vec<_>>(), vec![(2, 4, "b", "กข"), (6, 6, "a", "a")]);
        let base = Decoded { tokens: vec![1, 1, 6], frames: vec![2, 4, 6], durations: vec![] };
        assert_eq!(splice(&tok, &base, &spots, &kws, 0), "b a");
        // an entry's own threshold: "ขข" is not there (score far below -2) but its tau of -30 accepts it
        let lax = sp.compile_entries(&parse_list(r#"[{"text": "ขข", "tau": -30}]"#, false).unwrap());
        assert_eq!(lax.len(), 1);
        assert!(!sp.spot_all(&logp, &lax).is_empty());
        assert!(sp.spot_all(&logp, &sp.compile_entries(&parse_list("ขข", false).unwrap())).is_empty());
    }

    #[test]
    fn lists_in_every_shape() {
        let e = |t: &str, s: &[&str]| Entry { text: t.into(), spoken: s.iter().map(|x| x.to_string()).collect(), tau: None };
        assert_eq!(parse_list("ฉะเชิงเทรา, กรุงเทพ ,,\nTyphoon", false).unwrap(), vec![e("ฉะเชิงเทรา", &[]), e("กรุงเทพ", &[]), e("Typhoon", &[])]);
        assert_eq!(parse_list(r#"["a", " b ", "", "a"]"#, false).unwrap(), vec![e("a", &[]), e("b", &[])]);
        // a space inside an entry is part of it unless the list is loose (OpenAI prompt), which also reads `=` literally
        assert_eq!(parse_list("New York, Bangkok", false).unwrap(), vec![e("New York", &[]), e("Bangkok", &[])]);
        assert_eq!(parse_list("New York, Bangkok", true).unwrap(), vec![e("New", &[]), e("York", &[]), e("Bangkok", &[])]);
        assert_eq!(parse_list("a=b", true).unwrap(), vec![e("a=b", &[])]);
        // not valid JSON: read as text
        assert_eq!(parse_list("[x", false).unwrap(), vec![e("[x", &[])]);
        assert!(parse_list("  \n , ", false).unwrap().is_empty());
        // spoken forms: text syntax, JSON strings and JSON objects; the text is never its own spoken form
        assert_eq!(parse_list("Linux = ลินุกซ์ | ลีนุกซ์ | Linux |\nSilicon Valley=ซิลิคอนวัลเลย์", false).unwrap(), vec![e("Linux", &["ลินุกซ์", "ลีนุกซ์"]), e("Silicon Valley", &["ซิลิคอนวัลเลย์"])]);
        assert_eq!(parse_list(r#"["Linux = ลินุกซ์", {"text": "Silicon Valley", "spoken": "ซิลิคอนวัลเลย์"}, {"text": "x", "spoken": ["y", "y", "x"], "tau": -5.5}]"#, false).unwrap(),
            vec![e("Linux", &["ลินุกซ์"]), e("Silicon Valley", &["ซิลิคอนวัลเลย์"]), Entry { text: "x".into(), spoken: vec!["y".into()], tau: Some(-5.5) }]);
        // an empty text drops the entry; an entry with nothing after `=` is plain
        assert_eq!(parse_list("= x, y =", false).unwrap(), vec![e("y", &[])]);
        // the same entry twice is one entry
        assert_eq!(parse_list("a = b\na = b", false).unwrap().len(), 1);
        // a JSON array with something that is not an entry is the client's error
        assert!(parse_list(r#"[{"spoken": "y"}]"#, false).is_err());
        assert!(parse_list(r#"["a", 5]"#, false).is_err());
    }

    /// The upper-bound test must never remove a spot the full search keeps: random log-prob
    /// matrices, random keywords over a toy vocabulary, every score mode, several thresholds.
    #[test]
    fn pruning_keeps_every_spot() {
        use rand::{Rng, SeedableRng};
        let pieces: Vec<String> = ["<unk>", "ก", "ข", "ค", "กข", "ขค", "▁ก", "▁", "a", "b", "ab"].iter().map(|s| s.to_string()).collect();
        let tok = Tokenizer::from_pieces(pieces);
        let blank = tok.pieces.len();
        let v = blank + 1;
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let texts = ["กข", "ขค", "กขค", "ก", "ab", "a b", "ค ก", "กกข"];
        let modes = [ScoreMode::Raw, ScoreMode::Mean, ScoreMode::Llr, ScoreMode::LlrMean];
        let (mut n_pruned, mut n_total, mut n_spots) = (0usize, 0usize, 0usize);
        let mut by_stage = [0usize; 4];
        for case in 0..400 {
            let t_len = 3 + (case * 7) % 60;
            let mut logp = Mat::zeros(t_len, v);
            for t in 0..t_len {
                // random log-probs: blank-heavy, one random class boosted, then normalised
                let row = logp.row_mut(t);
                for x in row.iter_mut() {
                    *x = rng.gen_range(-12.0f32..-3.0);
                }
                row[blank] = rng.gen_range(-3.0f32..0.0);
                let k = rng.gen_range(0..v);
                row[k] = rng.gen_range(-2.5f32..0.0);
                let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let lse = mx + row.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
                for x in row.iter_mut() {
                    *x -= lse;
                }
            }
            for &mode in &modes {
                for &tau in &[-0.5f32, -2.0, -4.0, -8.0] {
                    let sp = KeywordSpotter::new(&tok, blank, case % 7, tau).with_mode(mode);
                    let kws = sp.compile_all(&texts);
                    let fs = sp.frame_stats(&logp);
                    for (i, kw) in kws.iter().enumerate() {
                        let full = sp.spot_core(&logp, &fs, kw, i, tau, false);
                        let pruned = sp.spot_core(&logp, &fs, kw, i, tau, true);
                        n_total += 1;
                        n_spots += full.len();
                        let st = sp.stage(&logp, &fs, kw, tau);
                        by_stage[st as usize] += 1;
                        if st != Stage::Full {
                            n_pruned += 1;
                        }
                        assert_eq!(full.len(), pruned.len(), "mode {mode:?} tau {tau} kw {} case {case}", kw.text);
                        for (a, b) in full.iter().zip(&pruned) {
                            assert_eq!((a.start, a.end, a.score.to_bits(), a.pieces), (b.start, b.end, b.score.to_bits(), b.pieces));
                        }
                    }
                }
            }
        }
        assert!(n_pruned > 0 && n_pruned < n_total && n_spots > 0, "pruned {n_pruned} of {n_total}, {n_spots} spots");
        // every stage must have decided something, or the test is not exercising it
        assert!(by_stage.iter().all(|&n| n > 0), "stages {by_stage:?}");
    }
}
