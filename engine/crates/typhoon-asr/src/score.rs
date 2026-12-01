//! Second opinions for the keyword verifier: how much a transcript with a keyword
//! spliced in is liked by each head of the hybrid model.
//!
//! * `ctc_loglik`: log P(tokens | audio) under the CTC head, the standard forward algorithm over
//!   the per-frame log-probs — cheap, so it runs over the whole sentence.
//! * `TdtScorer`: log P(tokens | audio) under the transducer head with the TDT forward
//!   algorithm (`alpha[t, u]` over frames and emitted tokens, durations as jumps). Every `(t, u)`
//!   pair needs the joint network, so this one runs over a *window*: the frames around the splice,
//!   from the prediction-network state the base text had reached before the window. Base text and
//!   edited text are scored over the same window from the same state, and their difference is the
//!   feature. (The Python original scores whole sentences; the window keeps a request's verifier
//!   cost in the milliseconds.)

use crate::decoder::{LstmState, TransducerDecoder};
use crate::tensor::Mat;

const NEG: f32 = -1e30;

#[inline]
fn lse(a: f32, b: f32) -> f32 {
    if a < b {
        lse(b, a)
    } else if b <= NEG / 2.0 {
        a
    } else {
        a + (b - a).exp().ln_1p()
    }
}

/// CTC log-likelihood of `tokens` given per-frame log-probs `[T, V+1]` (`blank` = the blank column).
pub fn ctc_loglik(logp: &Mat, blank: usize, tokens: &[usize]) -> f32 {
    ctc_loglik_range(logp, blank, tokens, 0, logp.rows)
}

/// `ctc_loglik` over the frames `[t0, t1)` only (the path starts at `t0` and ends at `t1 - 1`):
/// how a local edit changes the CTC opinion, without the whole utterance's forward.
pub fn ctc_loglik_range(logp: &Mat, blank: usize, tokens: &[usize], t0: usize, t1: usize) -> f32 {
    let t1 = t1.min(logp.rows);
    if t1 <= t0 {
        return if tokens.is_empty() { 0.0 } else { NEG };
    }
    let t_len = t1 - t0;
    if tokens.is_empty() {
        return (t0..t1).map(|t| logp.row(t)[blank]).sum();
    }
    // extended labels: blank, y1, blank, y2, ..., yL, blank
    let s_len = 2 * tokens.len() + 1;
    let lab = |s: usize| if s % 2 == 0 { blank } else { tokens[s / 2] };
    let mut prev = vec![NEG; s_len];
    let mut cur = vec![NEG; s_len];
    let r0 = logp.row(t0);
    prev[0] = r0[blank];
    if s_len > 1 {
        prev[1] = r0[tokens[0]];
    }
    for t in 1..t_len {
        let row = logp.row(t0 + t);
        for s in 0..s_len {
            let mut a = prev[s];
            if s >= 1 {
                a = lse(a, prev[s - 1]);
            }
            if s >= 2 && s % 2 == 1 && lab(s) != lab(s - 2) {
                a = lse(a, prev[s - 2]);
            }
            cur[s] = if a <= NEG / 2.0 { NEG } else { a + row[lab(s)] };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let mut out = prev[s_len - 1];
    if s_len >= 2 {
        out = lse(out, prev[s_len - 2]);
    }
    out
}

/// The prediction network's state after each prefix of a token sequence: `states[u]` is the state
/// (and its joint projection) after `tokens[..u]`, `states[0]` the SOS state.
pub struct PrefixStates {
    pub states: Vec<(LstmState, Vec<f32>)>,
}

impl PrefixStates {
    pub fn new(dec: &TransducerDecoder, tokens: &[usize]) -> Self {
        let jh = dec.joint_out.in_f;
        let (st0, p0) = dec.sos_state();
        let mut st = st0.clone();
        let mut states = Vec::with_capacity(tokens.len() + 1);
        states.push((st.clone(), p0.clone()));
        let mut hin = Mat::zeros(1, dec.lstm.hidden);
        let mut gates = Mat::zeros(1, 4 * dec.lstm.hidden);
        let mut pred_in = Mat::zeros(1, dec.lstm.hidden);
        let mut pred_proj = Mat::zeros(1, jh);
        for &k in tokens {
            dec.lstm.step(k, &mut st, &mut hin, &mut gates);
            pred_in.data.copy_from_slice(&st.h);
            dec.joint_pred.forward_into(&pred_in, &mut pred_proj);
            states.push((st.clone(), pred_proj.data.clone()));
        }
        PrefixStates { states }
    }
}

/// Transducer log-likelihood over a frame window.
pub struct TdtScorer<'a> {
    pub dec: &'a TransducerDecoder,
    /// the encoder output projected by the joint (`[T, jh]`), once per utterance
    pub enc_proj: Mat,
}

impl<'a> TdtScorer<'a> {
    pub fn new(dec: &'a TransducerDecoder, enc: &Mat) -> Self {
        TdtScorer { dec, enc_proj: dec.joint_enc.forward(enc) }
    }

    /// log P(`tokens` emitted within frames `[t0, t1)`, the path landing exactly on `t1`), starting
    /// from the prediction state `start` (state and joint projection after the prefix). `t1` may be
    /// `T` (the end of the utterance). Returns `NEG` when no path fits.
    pub fn window(&self, start: &(LstmState, Vec<f32>), tokens: &[usize], t0: usize, t1: usize) -> f32 {
        let dec = self.dec;
        let t_len = self.enc_proj.rows;
        let t1 = t1.min(t_len);
        if t1 <= t0 {
            return if tokens.is_empty() { 0.0 } else { NEG };
        }
        let w = t1 - t0;
        let u_len = tokens.len();
        let jh = dec.joint_out.in_f;
        let n_out = dec.joint_out.out_f;
        let n_dur = dec.durations.len();
        let n_tok = n_out - n_dur;
        // prediction projections for u = 0..=U from `start`
        let mut projs: Vec<Vec<f32>> = Vec::with_capacity(u_len + 1);
        projs.push(start.1.clone());
        {
            let mut st = start.0.clone();
            let mut hin = Mat::zeros(1, dec.lstm.hidden);
            let mut gates = Mat::zeros(1, 4 * dec.lstm.hidden);
            let mut pred_in = Mat::zeros(1, dec.lstm.hidden);
            let mut pred_proj = Mat::zeros(1, jh);
            for &k in tokens {
                dec.lstm.step(k, &mut st, &mut hin, &mut gates);
                pred_in.data.copy_from_slice(&st.h);
                dec.joint_pred.forward_into(&pred_in, &mut pred_proj);
                projs.push(pred_proj.data.clone());
            }
        }
        // joint for every (t, u): one GEMM over w * (U+1) rows
        let rows = w * (u_len + 1);
        let mut hidden = Mat::zeros(rows, jh);
        for t in 0..w {
            let e = self.enc_proj.row(t0 + t);
            for u in 0..=u_len {
                let h = hidden.row_mut(t * (u_len + 1) + u);
                for j in 0..jh {
                    h[j] = (e[j] + projs[u][j]).max(0.0);
                }
            }
        }
        let mut logits = Mat::zeros(rows, n_out);
        dec.joint_out.forward_into_rows(&hidden, &mut logits);
        // per (t,u): log p(blank), log p(next token), log p(duration k)
        let mut lblank = vec![NEG; rows];
        let mut ltok = vec![NEG; rows];
        let mut ldur = vec![0.0f32; rows * n_dur.max(1)];
        for r in 0..rows {
            let row = logits.row(r);
            let u = r % (u_len + 1);
            let mx = row[..n_tok].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let z: f32 = row[..n_tok].iter().map(|&x| (x - mx).exp()).sum();
            let lz = mx + z.ln();
            lblank[r] = row[dec.blank] - lz;
            if u < u_len {
                ltok[r] = row[tokens[u]] - lz;
            }
            if n_dur > 0 {
                let d = &row[n_tok..];
                let dm = d.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let dz: f32 = d.iter().map(|&x| (x - dm).exp()).sum();
                let ldz = dm + dz.ln();
                for k in 0..n_dur {
                    ldur[r * n_dur + k] = d[k] - ldz;
                }
            }
        }
        // forward over (t, u), t in 0..=w (row w = landing only)
        let durs: Vec<usize> = if n_dur > 0 { dec.durations.clone() } else { vec![1] };
        let dur_lp = |r: usize, k: usize| if n_dur > 0 { ldur[r * n_dur + k] } else { 0.0 };
        let idx = |t: usize, u: usize| t * (u_len + 1) + u;
        let mut alpha = vec![NEG; (w + 1) * (u_len + 1)];
        alpha[0] = 0.0;
        for t in 0..=w {
            for u in 0..=u_len {
                if t == 0 && u == 0 {
                    continue;
                }
                let mut acc = NEG;
                for (k, &d) in durs.iter().enumerate() {
                    if d > t {
                        continue;
                    }
                    let s = t - d;
                    if s >= w {
                        continue; // no emission at the landing row
                    }
                    if d >= 1 {
                        let a = alpha[idx(s, u)];
                        if a > NEG / 2.0 {
                            acc = lse(acc, a + lblank[idx(s, u)] + dur_lp(idx(s, u), k));
                        }
                    }
                    if u >= 1 {
                        let a = alpha[idx(s, u - 1)];
                        if a > NEG / 2.0 && !(n_dur == 0 && d != 0) {
                            acc = lse(acc, a + ltok[idx(s, u - 1)] + dur_lp(idx(s, u - 1), k));
                        }
                    }
                }
                if n_dur == 0 && u >= 1 && t < w {
                    // plain RNN-T: a token keeps the frame
                    let a = alpha[idx(t, u - 1)];
                    if a > NEG / 2.0 {
                        acc = lse(acc, a + ltok[idx(t, u - 1)]);
                    }
                }
                alpha[idx(t, u)] = acc;
            }
        }
        alpha[idx(w, u_len)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_prefers_the_greedy_path() {
        // 4 frames, vocab 3 + blank(3): frames say a, a, blank, b
        let mut lp = Mat::zeros(4, 4);
        let rows = [[-0.1, -3.0, -3.0, -3.0], [-0.1, -3.0, -3.0, -3.0], [-3.0, -3.0, -3.0, -0.1], [-3.0, -0.1, -3.0, -3.0]];
        for (t, r) in rows.iter().enumerate() {
            lp.row_mut(t).copy_from_slice(r);
        }
        let ab = ctc_loglik(&lp, 3, &[0, 1]);
        let aab = ctc_loglik(&lp, 3, &[0, 0, 1]);
        let b = ctc_loglik(&lp, 3, &[1]);
        assert!(ab > aab && ab > b, "{ab} {aab} {b}");
        assert!(ab > -1.0, "{ab}");
        // "a a" needs a blank between: the only blank frame is frame 2, so a a b is impossible-ish
        assert!(aab < -5.0, "{aab}");
        assert!(ctc_loglik(&lp, 3, &[]) < -8.0);
    }

    #[test]
    fn lse_is_sane() {
        assert!((lse(0.0, 0.0) - 2f32.ln()).abs() < 1e-6);
        assert_eq!(lse(NEG, -1.0), -1.0);
        assert_eq!(lse(-1.0, NEG), -1.0);
    }
}
