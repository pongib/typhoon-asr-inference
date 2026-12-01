//! Patch decoding: the greedy transducer decode with *local* alternatives.
//!
//! The adaptive beam (`decoder.rs::decode_beam`) buys 0.2-0.3 CER on every set, but
//! carries each alternative to the end of the utterance: a 33M decode pays 2-3x the joint rounds
//! and prediction-network steps, which no kernel work recovers (the per-call cost of those two is
//! what the decoder is made of). Two thirds of what the beam changes are edits of one or two
//! tokens, so this decoder keeps the greedy path as it is and, where the runner-up token (or
//! duration) is within `margin` nats, spawns an *alternative* that walks on its own only until it
//! lands on a frame the greedy path visited with the same last token (it has "rejoined") - a
//! handful of rounds. The rejoined stretch is a candidate patch: replace the greedy tokens of that
//! stretch by the alternative's. Each patch is judged by the transducer's own log-probability
//! difference over the stretch plus `ctc_weight` times the CTC head's log-likelihood difference of
//! the whole sentence with and without the patch (the same two opinions the beam's final
//! rescoring uses); patches above `theta` are written in, best first, non-overlapping.
//!
//! Without a close call the decode is exactly `greedy` (the normalisers are only computed while
//! an alternative is alive); the CTC head runs only when there is a candidate.

use crate::decoder::{Decoded, Hyp, TransducerDecoder, LOOKAHEAD};
use crate::tensor::{argmax, Mat};

/// Frames on each side of a patch's stretch the CTC opinion is taken over (doubled until the
/// stretch aligns), and the score when only one side aligns at all.
const CTC_MARGIN: usize = 8;
const CTC_UNALIGNABLE: f32 = 10.0;

fn ctc_margin() -> usize {
    static F: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_PATCH_CTC_MARGIN").ok().and_then(|v| v.parse().ok()).filter(|&n| n >= 1).unwrap_or(CTC_MARGIN))
}

/// Settings of `TransducerDecoder::decode_patch`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PatchCfg {
    /// a runner-up token within this many nats of the best spawns an alternative
    pub margin: f32,
    /// a runner-up duration within this many nats spawns one too (0 = never)
    pub dur_margin: f32,
    /// an alternative this many nats behind the greedy path over the same frames is dropped
    pub prune: f32,
    /// rounds (joint blocks) an alternative may live without rejoining
    pub horizon: usize,
    /// alternatives alive at once
    pub max_alts: usize,
    /// weight of the CTC head's log-likelihood difference
    pub ctc_weight: f32,
    /// a patch is written when its transducer gain + ctc_weight * CTC gain exceeds this
    pub theta: f32,
    /// an alternative may itself branch at a close call this many times (1 = never: only the
    /// greedy path branches); compounds the runner-ups of a stretch like a small beam would
    pub depth: usize,
    /// a close call between scripts (the Thai and the Latin spelling of a word) spawns a
    /// *script alternative* within `script_margin` nats; it is a whole word long, so it lives
    /// `script_horizon` rounds and is pruned at `script_prune` nats; at most `script_alts` alive
    /// (0 = no script alternatives: such close calls follow the ordinary rules). Off in the
    /// preset: `3.0, 24, 10, 3` spells more Thai loanwords in Thai at no decoder cost,
    /// but the benchmarks' own scorers move by at most 0.05 either way
    pub script_margin: f32,
    pub script_horizon: usize,
    pub script_prune: f32,
    pub script_alts: usize,
}

impl PatchCfg {
    pub fn preset() -> Self {
        PatchCfg { margin: 1.0, dur_margin: 0.5, prune: 5.0, horizon: 8, max_alts: 3, ctc_weight: 1.0, theta: 0.0, depth: 1, script_margin: 3.0, script_horizon: 24, script_prune: 10.0, script_alts: 0 }
    }

    /// `margin[,dur_margin[,prune[,horizon[,max_alts[,ctc_weight[,theta[,depth[,script_margin[,script_horizon[,script_prune[,script_alts]]]]]]]]]]]`; "1" or "on" =
    /// the preset, "0" / "off" = none.
    pub fn parse(v: &str) -> Option<Self> {
        let v = v.trim();
        if v.is_empty() || v == "0" || v == "off" || v == "none" {
            return None;
        }
        if v == "1" || v == "on" {
            return Some(Self::preset());
        }
        let mut c = Self::preset();
        let parts: Vec<&str> = v.split(',').collect();
        c.margin = parts.first()?.trim().parse().ok()?;
        if let Some(d) = parts.get(1) {
            c.dur_margin = d.trim().parse().ok()?;
        }
        if let Some(p) = parts.get(2) {
            c.prune = p.trim().parse().ok()?;
        }
        if let Some(h) = parts.get(3) {
            c.horizon = h.trim().parse().ok()?;
        }
        if let Some(m) = parts.get(4) {
            c.max_alts = m.trim().parse().ok()?;
        }
        if let Some(w) = parts.get(5) {
            c.ctc_weight = w.trim().parse().ok()?;
        }
        if let Some(t) = parts.get(6) {
            c.theta = t.trim().parse().ok()?;
        }
        if let Some(d) = parts.get(7) {
            c.depth = d.trim().parse().ok()?;
        }
        if let Some(m) = parts.get(8) {
            c.script_margin = m.trim().parse().ok()?;
        }
        if let Some(h) = parts.get(9) {
            c.script_horizon = h.trim().parse().ok()?;
        }
        if let Some(p) = parts.get(10) {
            c.script_prune = p.trim().parse().ok()?;
        }
        if let Some(a) = parts.get(11) {
            c.script_alts = a.trim().parse().ok()?;
        }
        Some(c)
    }
}

/// Script of a sentencepiece piece by its first character after the word marker: 1 = Thai,
/// 2 = Latin, 3 = the bare marker (this vocabulary spells Latin words as the marker followed by
/// single letters, so a Thai piece against the bare marker is a script switch too), 0 = neither
/// (digits, punctuation, control pieces).
pub fn script_class(piece: &str) -> u8 {
    if piece == "\u{2581}" {
        return 3;
    }
    for ch in piece.chars() {
        if ch == '\u{2581}' {
            continue;
        }
        if ('\u{0E00}'..='\u{0E7F}').contains(&ch) {
            return 1;
        }
        return if ch.is_ascii_alphabetic() { 2 } else { 0 };
    }
    0
}

/// A local edit of the greedy tokens: `tokens[start..end]` replaced by `tokens` (with their
/// frames / durations), and how the two heads judged it.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Patch {
    pub start: usize,
    pub end: usize,
    pub tokens: Vec<usize>,
    /// the greedy tokens of the stretch (`tokens[start..end]` before the patch)
    #[serde(default)]
    pub orig: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub frames: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub durations: Vec<usize>,
    /// transducer log-prob of the alternative minus the greedy path over the rejoined stretch
    pub dtdt: f32,
    /// CTC log-likelihood of the patched sentence minus the greedy one
    pub dctc: f32,
    /// the alternative came from a runner-up duration rather than token
    pub from_dur: bool,
    /// frame of the close call
    pub t: usize,
    /// written into the output
    pub applied: bool,
    /// the close call's gap (nats) between the greedy choice and the alternative's
    #[serde(default)]
    pub gap: f32,
    /// rounds the alternative lived, and frames from the close call to the rejoin
    #[serde(default)]
    pub rounds: usize,
    #[serde(default)]
    pub n_frames: usize,
    /// CTC evidence inside the window: the greedy CTC pieces contain the patch's tokens / the
    /// greedy tokens as a run, and the weakest token's best frame log-posterior on each side
    #[serde(default)]
    pub ctc_has_new: bool,
    #[serde(default)]
    pub ctc_has_old: bool,
    #[serde(default)]
    pub sup_new: f32,
    #[serde(default)]
    pub sup_old: f32,
    /// the alternative was a script switch (Thai vs Latin spelling)
    #[serde(default)]
    pub script: bool,
}

impl Patch {
    pub fn score(&self, ctc_weight: f32) -> f32 {
        self.dtdt + ctc_weight * self.dctc
    }
}

/// What a patch decode did (for the bench JSON / tuning).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PatchStats {
    pub alts: usize,
    pub rounds: usize,
    pub cands: usize,
    pub applied: usize,
}

struct Alt {
    h: Hyp,
    /// greedy tokens emitted before the close call, and its frame
    branch_u: usize,
    branch_t: usize,
    rounds: usize,
    from_dur: bool,
    /// the close call's gap in nats
    gap: f32,
    /// how many branchings this alternative is away from the greedy path
    depth: usize,
    /// cloned from the greedy path right after its token with the same token pending: its first
    /// prediction-network step is the greedy path's (copied, not computed)
    twin: bool,
    /// spawned at a close call between scripts (its own margin / horizon / prune)
    script: bool,
}

/// Joint rows per round for an alternative (`TYPHOON_PATCH_ALT_ROWS`, default 4): most live a
/// round or two, so a block shorter than the greedy path's 8 wastes fewer rows.
fn alt_rows() -> usize {
    static F: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_PATCH_ALT_ROWS").ok().and_then(|v| v.parse().ok()).filter(|&n| n >= 1).unwrap_or(4))
}

/// One decision of the greedy path while alternatives were alive: frame, tokens emitted before
/// it, and the path log-prob before it.
#[derive(Clone, Copy, Debug)]
struct Visit {
    t: usize,
    u: usize,
    cum: f32,
}

/// Best and runner-up of a logit row (index, value); `k2 == usize::MAX` when there is no runner-up.
/// The best is `argmax` (the greedy choice, bit for bit); the runner-up the better argmax of the
/// two sides of it.
#[inline]
fn top2(row: &[f32]) -> (usize, f32, usize, f32) {
    let k1 = argmax(row);
    let v1 = row[k1];
    let (mut k2, mut v2) = (usize::MAX, f32::NEG_INFINITY);
    if k1 > 0 {
        let a = argmax(&row[..k1]);
        k2 = a;
        v2 = row[a];
    }
    if k1 + 1 < row.len() {
        let b = k1 + 1 + argmax(&row[k1 + 1..]);
        if row[b] > v2 {
            k2 = b;
            v2 = row[b];
        }
    }
    (k1, v1, k2, v2)
}

/// log-sum-exp of the token logits (given their max) and the log-prob of the best duration with
/// its index: `(lz, di, ld)`.
#[inline]
fn normalisers(row: &[f32], n_tok: usize, n_dur: usize, v1: f32) -> (f32, usize, f32) {
    let lz = v1 + crate::fastmath::sum_exp_sub(&row[..n_tok], v1).ln();
    if n_dur > 0 {
        let d = &row[n_tok..];
        let di = argmax(d);
        let dm = d[di];
        let dz: f32 = d.iter().map(|&x| (x - dm).exp()).sum();
        (lz, di, -dz.ln())
    } else {
        (lz, 0, 0.0)
    }
}

/// Apply `patches` (those with `applied`) to the greedy decode.
pub fn apply_patches(base: &Decoded, patches: &[Patch]) -> Decoded {
    let mut out = base.clone();
    let mut order: Vec<&Patch> = patches.iter().filter(|p| p.applied).collect();
    order.sort_by(|a, b| b.start.cmp(&a.start)); // right to left keeps earlier indices valid
    for p in order {
        out.tokens.splice(p.start..p.end, p.tokens.iter().cloned());
        if out.frames.len() >= p.end {
            out.frames.splice(p.start..p.end, p.frames.iter().cloned());
        }
        if !out.durations.is_empty() && out.durations.len() >= p.end {
            out.durations.splice(p.start..p.end, p.durations.iter().cloned());
        }
    }
    out
}

/// Choose which candidates to write: score above `theta`, best first, no two overlapping (a
/// patch touching another's range counts as overlapping). Sets `applied`; returns the count.
pub fn select_patches(patches: &mut [Patch], ctc_weight: f32, theta: f32) -> usize {
    let mut idx: Vec<usize> = (0..patches.len()).filter(|&i| patches[i].score(ctc_weight) > theta).collect();
    idx.sort_by(|&a, &b| patches[b].score(ctc_weight).partial_cmp(&patches[a].score(ctc_weight)).unwrap());
    let mut taken: Vec<(usize, usize)> = Vec::new();
    let mut n = 0;
    for i in idx {
        let (s, e) = (patches[i].start, patches[i].end);
        if taken.iter().all(|&(ts, te)| s > te || e < ts) {
            taken.push((s, e));
            patches[i].applied = true;
            n += 1;
        }
    }
    n
}

impl TransducerDecoder {
    /// Greedy decoding with local alternatives (see the module doc). `ctc_lp` is called when
    /// there is a candidate, with the frame windows the candidates need (an empty list = every
    /// frame): the CTC head's per-frame log-probs `[T, V+1]` (rows outside the windows may be
    /// anything when the third value says they were left out) and its blank id. Returns the
    /// (patched) decode, every candidate with its scores, and counters.
    /// `canon`: re-tokenises a stretch of pieces canonically (the text's sentencepiece encoding)
    /// before the CTC head judges it, so a patch is not penalised for spelling the same text in
    /// other pieces than the CTC head would emit (`TYPHOON_PATCH_CTC_CANON`).
    pub fn decode_patch(&self, enc: &Mat, cfg: &PatchCfg, ctc_lp: &dyn Fn(&[(usize, usize)]) -> Option<(Mat, usize, bool)>, canon: Option<&dyn Fn(&[usize]) -> Vec<usize>>) -> (Decoded, Vec<Patch>, PatchStats) {
        let t_len = enc.rows;
        let jh = self.joint_out.in_f;
        let n_out = self.joint_out.out_f;
        let n_dur = self.durations.len();
        let n_tok = n_out - n_dur;
        let enc_proj = self.joint_enc.forward(enc);
        let (st0, p0) = self.sos_state();
        let mut parent = Hyp { out: Decoded::default(), t: 0, last_frame: usize::MAX, emitted_here: 0, st: st0.clone(), pred_proj: p0.clone(), score: 0.0, pending: None };
        let mut alts: Vec<Alt> = Vec::new();
        let mut finished: Vec<Alt> = Vec::new();
        let mut visits: Vec<Visit> = Vec::new();
        let mut patches: Vec<Patch> = Vec::new();
        let mut stats = PatchStats::default();
        let mut hidden = Mat::zeros(LOOKAHEAD * (1 + cfg.max_alts), jh);
        let mut logits = Mat::zeros(LOOKAHEAD * (1 + cfg.max_alts), n_out);
        let mut hin = Mat::zeros(1, self.lstm.hidden);
        let mut gates = Mat::zeros(1, 4 * self.lstm.hidden);
        let mut pred_in = Mat::zeros(1, self.lstm.hidden);
        let mut pred_proj = Mat::zeros(1, jh);
        let mut parent_done = t_len == 0;
        let dur_of = |di: usize, k: usize| if n_dur > 0 { self.durations[di] } else if k == self.blank { 1 } else { 0 };

        while !parent_done || !alts.is_empty() {
            stats.rounds += 1;
            // ---- deferred prediction-network steps: every pending hypothesis in one pass over the
            // recurrent weights; a duration twin takes the greedy path's stepped state
            {
                let _s = crate::profile::span("patch.lstm");
                let hsz = self.lstm.hidden;
                let parent_tok = parent.pending;
                let mut todo: Vec<(usize, usize)> = Vec::with_capacity(1 + alts.len()); // (slot, token): 0 = greedy path, i + 1 = alts[i]
                let mut copies: Vec<usize> = Vec::new();
                if let Some(k) = parent.pending.take() {
                    if parent.t < t_len {
                        todo.push((0, k));
                    }
                }
                for (i, a) in alts.iter_mut().enumerate() {
                    let twin = std::mem::replace(&mut a.twin, false);
                    if let Some(k) = a.h.pending.take() {
                        if a.h.t >= t_len {
                            continue;
                        }
                        if twin && parent_tok == Some(k) && parent.t < t_len {
                            copies.push(i);
                        } else {
                            todo.push((i + 1, k));
                        }
                    }
                }
                if todo.len() == 1 {
                    let (s, k) = todo[0];
                    let h = if s == 0 { &mut parent } else { &mut alts[s - 1].h };
                    self.lstm.step(k, &mut h.st, &mut hin, &mut gates);
                    pred_in.data.copy_from_slice(&h.st.h);
                    self.joint_pred.forward_into(&pred_in, &mut pred_proj);
                    h.pred_proj.copy_from_slice(&pred_proj.data);
                } else if todo.len() > 1 {
                    let hs: Vec<&[f32]> = todo.iter().map(|&(s, _)| if s == 0 { parent.st.h.as_slice() } else { alts[s - 1].h.st.h.as_slice() }).collect();
                    let mut gv: Vec<Vec<f32>> = (0..todo.len()).map(|_| vec![0.0f32; 4 * hsz]).collect();
                    self.lstm.hh.matvec_multi(&hs, &mut gv);
                    drop(hs);
                    for (j, &(s, k)) in todo.iter().enumerate() {
                        let h = if s == 0 { &mut parent } else { &mut alts[s - 1].h };
                        let tb = &self.lstm.table[k * 4 * hsz..(k + 1) * 4 * hsz];
                        crate::fastmath::lstm_gates(&gv[j], tb, hsz, &mut h.st.c, &mut h.st.h);
                    }
                    let hs: Vec<&[f32]> = todo.iter().map(|&(s, _)| if s == 0 { parent.st.h.as_slice() } else { alts[s - 1].h.st.h.as_slice() }).collect();
                    let mut pv: Vec<Vec<f32>> = (0..todo.len()).map(|_| vec![0.0f32; jh]).collect();
                    self.joint_pred.matvec_multi(&hs, &mut pv);
                    drop(hs);
                    for (j, &(s, _)) in todo.iter().enumerate() {
                        let h = if s == 0 { &mut parent } else { &mut alts[s - 1].h };
                        h.pred_proj.copy_from_slice(&pv[j]);
                    }
                }
                for &i in &copies {
                    alts[i].h.st.h.copy_from_slice(&parent.st.h);
                    alts[i].h.st.c.copy_from_slice(&parent.st.c);
                    alts[i].h.pred_proj.copy_from_slice(&parent.pred_proj);
                }
            }
            // ---- one joint call for the greedy block and every alternative's block
            let n_old = alts.len();
            let mut blocks: Vec<(usize, usize)> = Vec::with_capacity(1 + n_old);
            if !parent_done {
                blocks.push((parent.t, LOOKAHEAD.min(t_len - parent.t)));
            }
            let ar = alt_rows();
            // an alternative walks only up to the greedy path's reach this round (a rejoin needs
            // the greedy visit of the frame): rows past it would be wasted
            let reach = if parent_done { t_len } else { (parent.t + LOOKAHEAD).min(t_len) };
            for a in &alts {
                blocks.push((a.h.t, ar.min(reach.saturating_sub(a.h.t))));
            }
            let total: usize = blocks.iter().map(|b| b.1).sum();
            {
                let _s = crate::profile::span("patch.joint");
                if hidden.rows < total {
                    hidden = Mat::zeros(total, jh);
                    logits = Mat::zeros(total, n_out);
                }
                let mut r = 0usize;
                let mut bi = 0usize;
                if !parent_done {
                    let (t0, nb) = blocks[0];
                    for b in 0..nb {
                        let e = enc_proj.row(t0 + b);
                        for (h, (&x, &p)) in hidden.row_mut(r + b).iter_mut().zip(e.iter().zip(parent.pred_proj.iter())) {
                            *h = (x + p).max(0.0);
                        }
                    }
                    r += nb;
                    bi = 1;
                }
                for a in &alts {
                    let (t0, nb) = blocks[bi];
                    for b in 0..nb {
                        let e = enc_proj.row(t0 + b);
                        for (h, (&x, &p)) in hidden.row_mut(r + b).iter_mut().zip(e.iter().zip(a.h.pred_proj.iter())) {
                            *h = (x + p).max(0.0);
                        }
                    }
                    r += nb;
                    bi += 1;
                }
                if hidden.rows == total {
                    self.joint_out.forward_into_rows(&hidden, &mut logits);
                } else {
                    let sub = Mat { rows: total, cols: jh, data: hidden.data[..total * jh].to_vec() };
                    let mut out = Mat::zeros(total, n_out);
                    self.joint_out.forward_into_rows(&sub, &mut out);
                    logits.data[..total * n_out].copy_from_slice(&out.data);
                }
            }
            let _sw = crate::profile::span("patch.walk");
            // ---- the greedy path walks its block, spawning alternatives at close calls
            let mut row0 = 0usize;
            let mut bi = 0usize;
            if !parent_done {
                let (t0, nb) = blocks[0];
                let mut hit: Option<(usize, usize)> = None;
                let mut hit_dur_alt: Option<(usize, f32)> = None;
                while parent.t < t0 + nb {
                    let row = logits.row(row0 + parent.t - t0);
                    let (k1, v1, k2, v2) = top2(&row[..n_tok]);
                    let n_script = alts.iter().filter(|a| a.script).count();
                    let can_branch = alts.len() - n_script < cfg.max_alts;
                    // a close call between scripts (the Thai and the Latin spelling of a word): the
                    // alternative is a whole word long, so it gets its own margin / horizon / prune
                    // (the runner-up only: the best token of the other script instead was tried -
                    // more Thai spellings, but other test sets and the decoder time lose)
                    let script_sw = cfg.script_alts > 0
                        && k2 != usize::MAX
                        && k1 != self.blank
                        && k2 != self.blank
                        && k1 < self.script.len()
                        && k2 < self.script.len()
                        && matches!((self.script[k1], self.script[k2]), (1, 2) | (1, 3) | (2, 1) | (3, 1));
                    let branch_script = script_sw && n_script < cfg.script_alts && v1 - v2 < cfg.script_margin;
                    let branch = branch_script || (can_branch && k2 != usize::MAX && v1 - v2 < cfg.margin);
                    let mut dur_alt: Option<(usize, f32)> = None; // (duration, log-prob gap)
                    let mut di = if n_dur > 0 { argmax(&row[n_tok..]) } else { 0 };
                    if can_branch && n_dur > 1 && cfg.dur_margin > 0.0 {
                        let d = &row[n_tok..];
                        let (mut d2, mut w2) = (usize::MAX, f32::NEG_INFINITY);
                        for (i, &w) in d.iter().enumerate() {
                            if i != di && w > w2 {
                                d2 = i;
                                w2 = w;
                            }
                        }
                        if d2 != usize::MAX && d[di] - w2 < cfg.dur_margin {
                            dur_alt = Some((self.durations[d2], w2 - d[di]));
                        }
                    }
                    let scored = branch || dur_alt.is_some() || !alts.is_empty() || !finished.is_empty();
                    let (lz, ld) = if scored {
                        let (lz, di2, ld) = normalisers(row, n_tok, n_dur, v1);
                        di = di2;
                        (lz, ld)
                    } else {
                        (0.0, 0.0)
                    };
                    if scored {
                        visits.push(Visit { t: parent.t, u: parent.out.tokens.len(), cum: parent.score });
                    }
                    if branch {
                        let mut c = parent.clone();
                        c.score += v2 - lz + ld;
                        self.apply_choice(&mut c, k2, dur_of(di, k2), t_len, &mut hin, &mut gates, &mut pred_in);
                        alts.push(Alt { h: c, branch_u: parent.out.tokens.len(), branch_t: parent.t, rounds: 0, from_dur: false, gap: v1 - v2, depth: 1, twin: false, script: branch_script });
                        stats.alts += 1;
                    }
                    if scored {
                        parent.score += v1 - lz + ld;
                    }
                    if k1 == self.blank {
                        if let Some((d_alt, dw)) = dur_alt {
                            let mut c = parent.clone();
                            c.score += dw;
                            c.t = parent.t + d_alt.max(1);
                            alts.push(Alt { h: c, branch_u: parent.out.tokens.len(), branch_t: parent.t, rounds: 0, from_dur: true, gap: -dw, depth: 1, twin: false, script: false });
                            stats.alts += 1;
                        }
                        parent.t += dur_of(di, k1).max(1);
                    } else {
                        hit = Some((k1, dur_of(di, k1)));
                        hit_dur_alt = dur_alt;
                        break;
                    }
                }
                if let Some((k, d)) = hit {
                    let (t_before, u_before) = (parent.t, parent.out.tokens.len());
                    self.apply_choice(&mut parent, k, d, t_len, &mut hin, &mut gates, &mut pred_in);
                    if let Some((d_alt, dw)) = hit_dur_alt {
                        let mut c = parent.clone();
                        c.score += dw;
                        c.t = t_before + d_alt;
                        if let Some(last) = c.out.durations.last_mut() {
                            *last = d_alt;
                        }
                        if d_alt == 0 && c.emitted_here >= self.max_symbols {
                            c.t += 1;
                        }
                        c.pending = if c.t < t_len { Some(k) } else { None };
                        alts.push(Alt { h: c, branch_u: u_before, branch_t: t_before, rounds: 0, from_dur: true, gap: -dw, depth: 1, twin: true, script: false });
                        stats.alts += 1;
                    }
                }
                if parent.t >= t_len {
                    parent_done = true;
                    visits.push(Visit { t: t_len, u: parent.out.tokens.len(), cum: parent.score });
                }
                row0 += nb;
                bi = 1;
            }
            // ---- the alternatives that existed at the start of the round walk theirs (never past
            // the greedy path: a rejoin needs the greedy visit of the frame)
            let limit = if parent_done { t_len } else { parent.t };
            let mut children: Vec<Alt> = Vec::new();
            for a in alts.iter_mut().take(n_old) {
                let (t0, nb) = blocks[bi];
                bi += 1;
                a.rounds += 1;
                while a.h.t < t0 + nb && a.h.t <= limit {
                    if visits.iter().any(|v| v.t == a.h.t) && rejoin_visit(&visits, a, &parent.out.tokens).is_some() {
                        break; // resolved below
                    }
                    let row = logits.row(row0 + a.h.t - t0);
                    let (k1, v1, k2, v2) = top2(&row[..n_tok]);
                    let (lz, di, ld) = normalisers(row, n_tok, n_dur, v1);
                    // an alternative branches too (depth permitting): the child keeps the same
                    // stretch (the greedy path's branch point) with one more runner-up in it
                    if a.depth < cfg.depth && k2 != usize::MAX && v1 - v2 < cfg.margin && n_old + children.len() < cfg.max_alts {
                        let mut c = a.h.clone();
                        c.score += v2 - lz + ld;
                        self.apply_choice(&mut c, k2, dur_of(di, k2), t_len, &mut hin, &mut gates, &mut pred_in);
                        children.push(Alt { h: c, branch_u: a.branch_u, branch_t: a.branch_t, rounds: a.rounds, from_dur: a.from_dur, gap: a.gap.max(v1 - v2), depth: a.depth + 1, twin: false, script: a.script });
                        stats.alts += 1;
                    }
                    a.h.score += v1 - lz + ld;
                    if k1 == self.blank {
                        a.h.t += dur_of(di, k1).max(1);
                    } else {
                        let d = dur_of(di, k1);
                        self.apply_choice(&mut a.h, k1, d, t_len, &mut hin, &mut gates, &mut pred_in);
                        break;
                    }
                }
                row0 += nb;
            }
            alts.append(&mut children);
            drop(_sw);
            // ---- resolve: finished, rejoined, pruned, expired
            let mut i = 0;
            while i < alts.len() {
                let a = &alts[i];
                let (horizon, prune) = if a.script { (cfg.script_horizon, cfg.script_prune) } else { (cfg.horizon, cfg.prune) };
                let mut resolved: Option<Option<Patch>> = None; // Some(patch?) = remove
                if a.h.t >= t_len {
                    let a = alts.remove(i);
                    finished.push(a);
                    continue;
                }
                if let Some(v) = rejoin_visit(&visits, a, &parent.out.tokens) {
                    let since = &a.h.out.tokens[a.branch_u..];
                    let same = since == &parent.out.tokens[a.branch_u..v.u];
                    resolved = Some(if same {
                        None
                    } else {
                        Some(Patch {
                            start: a.branch_u,
                            end: v.u,
                            tokens: since.to_vec(),
                            orig: parent.out.tokens[a.branch_u..v.u].to_vec(),
                            frames: a.h.out.frames[a.branch_u..].to_vec(),
                            durations: if n_dur > 0 { a.h.out.durations[a.branch_u..].to_vec() } else { Vec::new() },
                            dtdt: a.h.score - v.cum,
                            dctc: 0.0,
                            from_dur: a.from_dur,
                            t: a.branch_t,
                            applied: false,
                            gap: a.gap,
                            rounds: a.rounds,
                            n_frames: v.t - a.branch_t,
                            script: a.script,
                            ..Default::default()
                        })
                    });
                } else if a.rounds > horizon {
                    resolved = Some(None);
                } else if prune > 0.0 {
                    // the greedy path's log-prob at its latest decision at or before the alternative's frame
                    if let Some(v) = visits.iter().rev().find(|v| v.t <= a.h.t && v.t >= a.branch_t) {
                        if a.h.score - v.cum < -prune {
                            resolved = Some(None);
                        }
                    }
                }
                match resolved {
                    Some(p) => {
                        if let Some(p) = p {
                            patches.push(p);
                        }
                        alts.remove(i);
                    }
                    None => i += 1,
                }
            }
        }
        // alternatives that reached the end: the tail is the patch
        if let Some(fin) = visits.last().filter(|v| v.t == t_len) {
            for a in finished {
                let since = &a.h.out.tokens[a.branch_u..];
                if since == &parent.out.tokens[a.branch_u..] {
                    continue;
                }
                patches.push(Patch {
                    start: a.branch_u,
                    end: parent.out.tokens.len(),
                    tokens: since.to_vec(),
                    orig: parent.out.tokens[a.branch_u..].to_vec(),
                    frames: a.h.out.frames[a.branch_u..].to_vec(),
                    durations: if n_dur > 0 { a.h.out.durations[a.branch_u..].to_vec() } else { Vec::new() },
                    dtdt: a.h.score - fin.cum,
                    dctc: 0.0,
                    from_dur: a.from_dur,
                    t: a.branch_t,
                    applied: false,
                    gap: a.gap,
                    rounds: a.rounds,
                    n_frames: t_len - a.branch_t,
                    script: a.script,
                    ..Default::default()
                });
            }
        }
        stats.cands = patches.len();
        if patches.is_empty() {
            return (parent.out, patches, stats);
        }
        // ---- the CTC head's opinion of every patch: the log-likelihood of the stretch with and
        // without it over the frames around it (the greedy emission frames of the tokens
        // involved, widened until both fit), not the whole utterance; the head itself is asked
        // for those windows only
        {
            let _s = crate::profile::span("patch.ctc");
            let toks = &parent.out.tokens;
            let frames = &parent.out.frames;
            let n = toks.len();
            let spans: Vec<(usize, usize)> = patches.iter().map(|p| {
                let (mut f0, mut f1) = (usize::MAX, 0usize);
                for &f in frames[p.start..p.end].iter().chain(p.frames.iter()) {
                    f0 = f0.min(f);
                    f1 = f1.max(f);
                }
                if f0 == usize::MAX {
                    (p.t, p.t)
                } else {
                    (f0, f1)
                }
            }).collect();
            let m0 = ctc_margin();
            let wins: Vec<(usize, usize)> = spans.iter().map(|&(f0, f1)| (f0.saturating_sub(m0), (f1 + m0 + 1).min(t_len))).collect();
            let mut got = ctc_lp(&wins);
            let mut windowed = got.as_ref().map_or(false, |g| g.2);
            if got.is_some() {
                for (pi, p) in patches.iter_mut().enumerate() {
                    let (f0, f1) = spans[pi];
                    let mut margin = m0;
                    p.dctc = loop {
                        let w0 = f0.saturating_sub(margin);
                        let w1 = (f1 + margin + 1).min(t_len);
                        if windowed && (w0 < wins[pi].0 || w1 > wins[pi].1) {
                            // the window had to widen past what was computed: get every frame
                            got = ctc_lp(&[]);
                            windowed = false;
                            if got.is_none() {
                                break 0.0;
                            }
                        }
                        let (lp, blank, _) = got.as_ref().unwrap();
                        let blank = *blank;
                        // the greedy tokens emitted inside the window: a contiguous range around the stretch
                        let s0 = p.start - (0..p.start).rev().take_while(|&i| frames[i] >= w0).count();
                        let e0 = p.end + (p.end..n).take_while(|&i| frames[i] < w1).count();
                        let mut cand: Vec<usize> = toks[s0..p.start].to_vec();
                        cand.extend_from_slice(&p.tokens);
                        cand.extend_from_slice(&toks[p.end..e0]);
                        let (base_seq, cand_seq): (std::borrow::Cow<[usize]>, std::borrow::Cow<[usize]>) = match canon {
                            Some(f) => (std::borrow::Cow::Owned(f(&toks[s0..e0])), std::borrow::Cow::Owned(f(&cand))),
                            None => (std::borrow::Cow::Borrowed(&toks[s0..e0]), std::borrow::Cow::Borrowed(&cand[..])),
                        };
                        let base = crate::score::ctc_loglik_range(lp, blank, &base_seq, w0, w1);
                        let edit = crate::score::ctc_loglik_range(lp, blank, &cand_seq, w0, w1);
                        let fits = |x: f32| x > -1e29;
                        if fits(base) && fits(edit) {
                            // CTC evidence for a learned judge: the greedy CTC pieces of the window and
                            // how well each side's tokens are supported by some frame
                            let mut pieces: Vec<usize> = Vec::new();
                            let mut prev = usize::MAX;
                            for t in w0..w1 {
                                let k = argmax(lp.row(t));
                                if k != prev && k != blank {
                                    pieces.push(k);
                                }
                                prev = k;
                            }
                            let has = |seq: &[usize]| !seq.is_empty() && pieces.windows(seq.len()).any(|w| w == seq);
                            let sup = |seq: &[usize]| seq.iter().map(|&k| (w0..w1).map(|t| lp.row(t)[k]).fold(f32::NEG_INFINITY, f32::max)).fold(0.0f32, f32::min);
                            p.ctc_has_new = has(&p.tokens);
                            p.ctc_has_old = has(&p.orig);
                            p.sup_new = sup(&p.tokens);
                            p.sup_old = sup(&p.orig);
                            break edit - base;
                        }
                        if w0 == 0 && w1 == t_len {
                            // one of the two cannot be aligned even over the whole utterance
                            break if fits(edit) { CTC_UNALIGNABLE } else if fits(base) { -CTC_UNALIGNABLE } else { 0.0 };
                        }
                        margin *= 2;
                    };
                }
            }
        }
        stats.applied = select_patches(&mut patches, cfg.ctc_weight, cfg.theta);
        let out = if stats.applied > 0 { apply_patches(&parent.out, &patches) } else { parent.out };
        (out, patches, stats)
    }
}

/// The greedy visit an alternative rejoins at: the greedy path decided at the alternative's frame
/// after the close call, having emitted at least one token since, and the alternative's last token
/// is the greedy token before that decision (an alternative with no token yet rejoins as a pure
/// deletion of the greedy tokens of the stretch).
fn rejoin_visit(visits: &[Visit], a: &Alt, parent_tokens: &[usize]) -> Option<Visit> {
    let since = &a.h.out.tokens[a.branch_u..];
    visits.iter().filter(|v| v.t == a.h.t && v.t > a.branch_t && v.u > a.branch_u).find(|v| match since.last() {
        None => true,
        Some(&last) => parent_tokens[v.u - 1] == last,
    }).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_specs() {
        assert_eq!(PatchCfg::parse("1"), Some(PatchCfg::preset()));
        assert_eq!(PatchCfg::parse("off"), None);
        let c = PatchCfg::parse("0.7,0.3,4,6,2,1.5,0.2").unwrap();
        assert_eq!((c.margin, c.dur_margin, c.prune, c.horizon, c.max_alts, c.ctc_weight, c.theta), (0.7, 0.3, 4.0, 6, 2, 1.5, 0.2));
        assert!(PatchCfg::parse("x").is_none());
    }

    #[test]
    fn selection_and_application() {
        let base = Decoded { tokens: vec![1, 2, 3, 4, 5], frames: vec![0, 2, 4, 6, 8], durations: vec![2, 2, 2, 2, 1] };
        let mut ps = vec![
            Patch { start: 1, end: 2, tokens: vec![9], frames: vec![2], durations: vec![2], dtdt: 0.5, dctc: 0.2, ..Default::default() },
            Patch { start: 1, end: 3, tokens: vec![8, 8], frames: vec![2, 3], durations: vec![1, 1], dtdt: 0.4, dctc: 0.1, ..Default::default() },
            Patch { start: 4, end: 5, tokens: vec![], frames: vec![], durations: vec![], dtdt: -0.1, dctc: 0.3, ..Default::default() },
            Patch { start: 3, end: 3, tokens: vec![7], frames: vec![6], durations: vec![0], dtdt: -2.0, dctc: 0.1, ..Default::default() },
        ];
        let n = select_patches(&mut ps, 1.0, 0.0);
        assert_eq!(n, 2); // the overlapping second-best and the negative one are left out
        assert!(ps[0].applied && !ps[1].applied && ps[2].applied && !ps[3].applied);
        let out = apply_patches(&base, &ps);
        assert_eq!(out.tokens, vec![1, 9, 3, 4]);
        assert_eq!(out.frames, vec![0, 2, 4, 6]);
        assert_eq!(out.durations, vec![2, 2, 2, 2]);
    }
}
