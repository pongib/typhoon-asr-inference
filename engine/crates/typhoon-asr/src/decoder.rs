//! Transducer prediction network (1-layer LSTM, blank-as-pad embedding) + joint network +
//! greedy decoding, for both plain RNN-T and TDT (token-and-duration transducer) joints, plus
//! the auxiliary CTC head of the hybrid model.
//!
//! TDT greedy follows NeMo's `GreedyBatchedTDTInfer` label-looping algorithm (the `greedy_batch`
//! strategy the model was evaluated with) for a single utterance:
//!   * at frame `t` the joint gives `V+1` token logits and `D` duration logits;
//!     token = argmax over the token logits, `d` = durations[argmax over the duration logits]
//!   * blank  -> `t += max(d, 1)` (a blank with duration 0 is forced to advance one frame)
//!   * token  -> emit it at `t`, update the prediction network, `t += d`; if `d == 0` and this
//!               frame already carries `max_symbols` emissions, force `t += 1`
//! With durations = [] (or [0,1,...] absent) the same loop degenerates to RNN-T greedy
//! (every blank advances exactly one frame).
//!
//! Speed tricks (all exact w.r.t. the sequential loop):
//! * The joint output layer is memory-bound, so while the prediction state is unchanged the
//!   joint for a block of `LOOKAHEAD` frames is one small GEMM; blanks (and their duration
//!   jumps) are consumed inside the block, a token restarts the block at the new frame.
//! * The LSTM's input projection depends only on the emitted token: `W_ih·E[k] + b_ih + b_hh`
//!   is precomputed for the whole vocabulary, leaving one W_hh·h product per step.
//! * Every utterance starts from the same prediction state (the SOS step on a zero state), so
//!   that state and its joint projection are computed once per model, and the prediction network
//!   is not advanced after a token that ends the utterance. Each saves one 4 MB pass over
//!   W_hh + W_pred out of the ~20 an utterance needs.

use crate::tensor::{argmax, relu_inplace, Linear, Mat};

pub const LOOKAHEAD: usize = 8;

pub struct Lstm {
    pub hidden: usize,
    /// recurrent weight [4H, H] (no bias; both biases live in `table`)
    pub hh: Linear,
    /// [vocab+1][4H] = W_ih · E[k] + b_ih + b_hh   (row `blank` = biases only, E[blank] = 0)
    pub table: Vec<f32>,
}

#[derive(Clone)]
pub struct LstmState {
    pub h: Vec<f32>,
    pub c: Vec<f32>,
}

impl Lstm {
    pub fn new(input: usize, hidden: usize, embed: &[f32], n_tokens: usize, w_ih: Vec<f32>, w_hh: Vec<f32>, b_ih: Vec<f32>, b_hh: Vec<f32>) -> Self {
        assert_eq!(w_ih.len(), 4 * hidden * input);
        assert_eq!(w_hh.len(), 4 * hidden * hidden);
        assert_eq!(embed.len(), n_tokens * input);
        // table = E · W_ihᵀ + (b_ih + b_hh): one GEMM at load time (W_ih is [4H, input] row-major,
        // so B = W_ihᵀ has row stride 1 and column stride `input`)
        let mut table = vec![0.0f32; n_tokens * 4 * hidden];
        crate::tensor::gemm_f32(n_tokens, 4 * hidden, input, embed, input, 1, &w_ih, 1, input, &mut table, 4 * hidden, 1, false);
        for tok in 0..n_tokens {
            let row = &mut table[tok * 4 * hidden..(tok + 1) * 4 * hidden];
            for g in 0..4 * hidden {
                row[g] += b_ih[g] + b_hh[g];
            }
        }
        Lstm { hidden, hh: Linear::new(4 * hidden, hidden, w_hh, None), table }
    }

    pub fn zero_state(&self) -> LstmState {
        LstmState { h: vec![0.0; self.hidden], c: vec![0.0; self.hidden] }
    }

    /// One step with input token `tok` (use the blank id for the SOS step).
    pub fn step(&self, tok: usize, st: &mut LstmState, hin: &mut Mat, gates: &mut Mat) {
        let hsz = self.hidden;
        hin.data.copy_from_slice(&st.h);
        { let _s = crate::profile::span("dec.lstm.hh"); self.hh.forward_into(hin, gates); }
        let _s = crate::profile::span("dec.lstm.gates");
        let tb = &self.table[tok * 4 * hsz..(tok + 1) * 4 * hsz];
        crate::fastmath::lstm_gates(gates.row(0), tb, hsz, &mut st.c, &mut st.h);
    }
}

/// `TYPHOON_BEAM_LSTM_BATCH=n`: batch the prediction-network step through the GEMM path from this
/// many states up (default: never — the bf16 matvec per state wins at these sizes)
fn lstm_batch_min() -> usize {
    static F: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_BEAM_LSTM_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX))
}

impl Lstm {
    /// One step for several states at once (`toks[i]` into `sts[i]`): the recurrent weights are
    /// read once for all of them.
    pub fn step_rows(&self, toks: &[usize], sts: &mut [LstmState], hin: &mut Mat, gates: &mut Mat) {
        let n = toks.len();
        let hsz = self.hidden;
        if n <= lstm_batch_min() {
            // the single-row path of `step` (a matvec, the fastest kernel for one state)
            if hin.rows != 1 {
                *hin = Mat::zeros(1, hsz);
                *gates = Mat::zeros(1, 4 * hsz);
            }
            for i in 0..n {
                self.step(toks[i], &mut sts[i], hin, gates);
            }
            return;
        }
        if hin.rows != n {
            *hin = Mat::zeros(n, hsz);
            *gates = Mat::zeros(n, 4 * hsz);
        }
        for (i, st) in sts.iter().enumerate() {
            hin.row_mut(i).copy_from_slice(&st.h);
        }
        self.hh.forward_into_rows(hin, gates);
        for (i, st) in sts.iter_mut().enumerate() {
            let tb = &self.table[toks[i] * 4 * hsz..(toks[i] + 1) * 4 * hsz];
            crate::fastmath::lstm_gates(gates.row(i), tb, hsz, &mut st.c, &mut st.h);
        }
    }
}

/// Decoding state of one utterance inside a batch (`TransducerDecoder::batch_new` / `batch_step`).
pub struct BatchItem {
    pub enc_proj: Mat,
    pub st: LstmState,
    pub pred_proj: Vec<f32>,
    pub t: usize,
    last_frame: usize,
    emitted_here: usize,
    pub out: Decoded,
}

impl BatchItem {
    pub fn done(&self) -> bool {
        self.t >= self.enc_proj.rows
    }
}

pub struct TransducerDecoder {
    pub pred_hidden: usize,
    pub lstm: Lstm,
    pub joint_enc: Linear,  // enc_hidden -> joint_hidden
    pub joint_pred: Linear, // pred_hidden -> joint_hidden
    pub joint_out: Linear,  // joint_hidden -> vocab+1 (+ n_durations for TDT)
    pub blank: usize,
    pub max_symbols: usize,
    /// TDT duration table (encoder frames); empty for a plain RNN-T joint
    pub durations: Vec<usize>,
    /// the prediction state after the SOS step and its joint projection (input-independent),
    /// filled by the first decode with the kernels that later calls would use
    pub sos: std::sync::OnceLock<(LstmState, Vec<f32>)>,
    /// script class per output id (0 = neither / blank, 1 = Thai, 2 = Latin), for the patch
    /// decoder's script-switch alternatives (`patch::script_class`); empty = none
    pub script: Vec<u8>,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Decoded {
    pub tokens: Vec<usize>,
    /// encoder frame index at which each token was emitted
    pub frames: Vec<usize>,
    /// TDT: the duration (frames) predicted with each token; empty for RNN-T / CTC
    pub durations: Vec<usize>,
}

impl TransducerDecoder {
    pub fn is_tdt(&self) -> bool {
        !self.durations.is_empty()
    }

    /// (LSTM state, joint projection of its output) after the SOS step: blank token (zero
    /// embedding) through the LSTM from the zero state.
    pub fn sos_state(&self) -> &(LstmState, Vec<f32>) {
        self.sos.get_or_init(|| {
            let mut st = self.lstm.zero_state();
            let mut hin = Mat::zeros(1, self.lstm.hidden);
            let mut gates = Mat::zeros(1, 4 * self.lstm.hidden);
            self.lstm.step(self.blank, &mut st, &mut hin, &mut gates);
            let pred_in = Mat::from_vec(1, self.lstm.hidden, st.h.clone());
            let mut pred_proj = Mat::zeros(1, self.joint_out.in_f);
            self.joint_pred.forward_into(&pred_in, &mut pred_proj);
            (st, pred_proj.data)
        })
    }

    /// Pack the decoder's linears for AMX / bf16 matvec; returns how many were packed.
    pub fn enable_amx(&mut self) -> usize {
        let mut n = 0;
        for l in [&mut self.lstm.hh, &mut self.joint_enc, &mut self.joint_pred, &mut self.joint_out] {
            n += l.enable_amx() as usize;
        }
        for l in [&mut self.lstm.hh, &mut self.joint_pred, &mut self.joint_out] {
            l.enable_bf16_matvec();
        }
        // TYPHOON_DEC_I8=1: int8 weights (per-row scales) for the one-row products (prediction
        // network, joint projection of a state); =amx: also the AMX int8 (W8A8) joint output
        // projection for the frame blocks - at one thread the decoder streams ~100 MB of weights
        // per utterance, so halving the bytes is what it buys
        if let Ok(mode) = std::env::var("TYPHOON_DEC_I8") {
            if mode != "0" && mode != "off" {
                for l in [&mut self.lstm.hh, &mut self.joint_pred, &mut self.joint_out] {
                    l.enable_i8_matvec();
                }
                if mode == "amx" || mode == "all" {
                    self.joint_out.enable_amx_int8();
                }
            }
        }
        n
    }

    /// Apple Silicon: switch the decoder's linears to the Accelerate layout; returns how many.
    pub fn enable_accelerate(&mut self) -> usize {
        let mut n = 0;
        for l in [&mut self.lstm.hh, &mut self.joint_enc, &mut self.joint_pred, &mut self.joint_out] {
            n += l.enable_accelerate(false) as usize;
        }
        n
    }

    /// The decoder's linears in 8 bits (`TYPHOON_PRECISION=int8`); returns how many.
    pub fn enable_int8(&mut self) -> usize {
        let mut n = 0;
        for l in [&mut self.lstm.hh, &mut self.joint_enc, &mut self.joint_pred, &mut self.joint_out] {
            n += l.enable_int8() as usize;
        }
        n
    }

    /// logits[b, :] = W_out · relu(enc_proj[t+b] + pred_proj) + b_out for b in 0..nb
    fn joint_block(&self, enc_proj: &Mat, t: usize, nb: usize, pred_proj: &[f32], hidden: &mut Mat, logits: &mut Mat) {
        let jh = self.joint_out.in_f;
        for b in 0..nb {
            let e = enc_proj.row(t + b);
            let h = hidden.row_mut(b);
            for j in 0..jh {
                h[j] = e[j] + pred_proj[j];
            }
            relu_inplace(h);
        }
        if hidden.rows == nb {
            self.joint_out.forward_into_rows(hidden, logits);
        } else {
            let sub = Mat { rows: nb, cols: jh, data: hidden.data[..nb * jh].to_vec() };
            let mut out = Mat::zeros(nb, logits.cols);
            self.joint_out.forward_into_rows(&sub, &mut out);
            logits.data[..nb * logits.cols].copy_from_slice(&out.data);
        }
    }

    /// Walk one utterance's block of logits (rows for frames t0..t0+nb with the current prediction
    /// state): consume blanks and their duration jumps, stop at the first token. Returns the token
    /// and its duration, with `t` advanced to the emission frame (or past the block).
    #[inline]
    fn walk_block(&self, logits: &[f32], t0: usize, nb: usize, t: &mut usize) -> Option<(usize, usize)> {
        let n_out = self.joint_out.out_f;
        let n_dur = self.durations.len();
        let n_tok = n_out - n_dur;
        while *t < t0 + nb {
            let row = &logits[(*t - t0) * n_out..(*t - t0 + 1) * n_out];
            let k = argmax(&row[..n_tok]);
            let d = if n_dur > 0 { self.durations[argmax(&row[n_tok..])] } else if k == self.blank { 1 } else { 0 };
            if k == self.blank {
                *t += d.max(1);
            } else {
                return Some((k, d));
            }
        }
        None
    }

    /// Start batched decoding of one utterance (encoder output [T, enc_hidden]).
    pub fn batch_new(&self, enc: &Mat) -> BatchItem {
        let enc_proj = self.joint_enc.forward(enc);
        let (st, pred_proj) = self.sos_state().clone();
        BatchItem { enc_proj, st, pred_proj, t: 0, last_frame: usize::MAX, emitted_here: 0, out: Decoded::default() }
    }

    /// One round over a batch: the joint for every active utterance's next block in one GEMM (the
    /// weights are read once for the whole batch), the block walk per utterance, then the LSTM /
    /// prediction projection for the utterances that emitted a token, again with one pass over
    /// each weight. Per utterance the arithmetic is exactly that of `greedy`. Returns the number
    /// of utterances still active.
    pub fn batch_step(&self, items: &mut [&mut BatchItem]) -> usize {
        let jh = self.joint_out.in_f;
        let n_out = self.joint_out.out_f;
        let n_dur = self.durations.len();
        let active: Vec<usize> = (0..items.len()).filter(|&i| items[i].t < items[i].enc_proj.rows).collect();
        if active.is_empty() {
            return 0;
        }
        // ---- joint for all active blocks
        let mut nbs = Vec::with_capacity(active.len());
        let mut total = 0;
        for &i in &active {
            let it = &items[i];
            let nb = LOOKAHEAD.min(it.enc_proj.rows - it.t);
            nbs.push(nb);
            total += nb;
        }
        let mut hidden = Mat::uninit(total, jh);
        let mut r = 0;
        for (ai, &i) in active.iter().enumerate() {
            let it = &items[i];
            for b in 0..nbs[ai] {
                let e = it.enc_proj.row(it.t + b);
                let h = hidden.row_mut(r);
                for j in 0..jh {
                    h[j] = e[j] + it.pred_proj[j];
                }
                relu_inplace(h);
                r += 1;
            }
        }
        let mut logits = Mat::uninit(total, n_out);
        self.joint_out.forward_into_rows(&hidden, &mut logits);
        // ---- walk each block
        let mut emitters: Vec<(usize, usize)> = Vec::new(); // (item, token)
        let mut r0 = 0;
        for (ai, &i) in active.iter().enumerate() {
            let nb = nbs[ai];
            let it = &mut items[i];
            let t0 = it.t;
            let block = &logits.data[r0 * n_out..(r0 + nb) * n_out];
            if let Some((k, d)) = self.walk_block(block, t0, nb, &mut it.t) {
                let t = it.t;
                it.out.tokens.push(k);
                it.out.frames.push(t);
                if n_dur > 0 {
                    it.out.durations.push(d);
                }
                if t == it.last_frame {
                    it.emitted_here += 1;
                } else {
                    it.last_frame = t;
                    it.emitted_here = 1;
                }
                it.t += d;
                if d == 0 && it.emitted_here >= self.max_symbols {
                    it.t += 1;
                }
                // a token that ends the utterance needs no new prediction state
                if it.t < it.enc_proj.rows {
                    emitters.push((i, k));
                }
            }
            r0 += nb;
        }
        // ---- LSTM step + prediction projection for the emitters, weights read once per batch
        if !emitters.is_empty() {
            let hsz = self.lstm.hidden;
            let hs: Vec<&[f32]> = emitters.iter().map(|&(i, _)| items[i].st.h.as_slice()).collect();
            let mut gates: Vec<Vec<f32>> = (0..emitters.len()).map(|_| vec![0.0f32; 4 * hsz]).collect();
            self.lstm.hh.matvec_multi(&hs, &mut gates);
            for (ei, &(i, k)) in emitters.iter().enumerate() {
                let it = &mut items[i];
                let tb = &self.lstm.table[k * 4 * hsz..(k + 1) * 4 * hsz];
                crate::fastmath::lstm_gates(&gates[ei], tb, hsz, &mut it.st.c, &mut it.st.h);
            }
            let hs: Vec<&[f32]> = emitters.iter().map(|&(i, _)| items[i].st.h.as_slice()).collect();
            let mut projs: Vec<Vec<f32>> = (0..emitters.len()).map(|_| vec![0.0f32; jh]).collect();
            self.joint_pred.matvec_multi(&hs, &mut projs);
            for (ei, &(i, _)) in emitters.iter().enumerate() {
                items[i].pred_proj.copy_from_slice(&projs[ei]);
            }
        }
        items.iter().filter(|it| it.t < it.enc_proj.rows).count()
    }

    /// Greedy decode of encoder output [T, enc_hidden].
    pub fn greedy(&self, enc: &Mat) -> Decoded {
        let t_len = enc.rows;
        let jh = self.joint_out.in_f;
        let n_out = self.joint_out.out_f;
        let n_dur = self.durations.len();
        let n_tok = n_out - n_dur; // vocab + blank
        debug_assert!(self.blank < n_tok);
        // project all encoder frames once: [T, jh]
        let enc_proj = self.joint_enc.forward(enc);

        let mut st = self.lstm.zero_state();
        let mut hin = Mat::zeros(1, self.lstm.hidden);
        let mut gates = Mat::zeros(1, 4 * self.lstm.hidden);
        let mut pred_in = Mat::zeros(1, self.lstm.hidden);
        let mut pred_proj = Mat::zeros(1, jh);
        let mut hidden = Mat::zeros(LOOKAHEAD, jh);
        let mut logits = Mat::zeros(LOOKAHEAD, n_out);

        // SOS: blank token (zero embedding) through the LSTM - the same for every utterance
        {
            let (st0, p0) = self.sos_state();
            st.h.copy_from_slice(&st0.h);
            st.c.copy_from_slice(&st0.c);
            pred_proj.data.copy_from_slice(p0);
        }

        let mut out = Decoded::default();
        let mut t = 0usize;
        let mut last_frame = usize::MAX;
        let mut emitted_here = 0usize;
        while t < t_len {
            let nb = LOOKAHEAD.min(t_len - t);
            let t0 = t;
            { let _s = crate::profile::span("dec.joint"); self.joint_block(&enc_proj, t0, nb, &pred_proj.data, &mut hidden, &mut logits); }
            let _sa = crate::profile::span("dec.argmax");
            // walk the block: blanks (and their duration jumps) are consumed here, a token
            // updates the prediction network and restarts the block at the new frame
            let mut hit = None;
            while t < t0 + nb {
                let row = &logits.data[(t - t0) * n_out..(t - t0 + 1) * n_out];
                let k = argmax(&row[..n_tok]);
                // TDT: the predicted duration; RNN-T: a blank advances one frame, a token stays
                let d = if n_dur > 0 { self.durations[argmax(&row[n_tok..])] } else if k == self.blank { 1 } else { 0 };
                if k == self.blank {
                    t += d.max(1);
                } else {
                    hit = Some((k, d));
                    break;
                }
            }
            drop(_sa);
            if let Some((k, d)) = hit {
                out.tokens.push(k);
                out.frames.push(t);
                if n_dur > 0 {
                    out.durations.push(d);
                }
                if t == last_frame {
                    emitted_here += 1;
                } else {
                    last_frame = t;
                    emitted_here = 1;
                }
                t += d;
                if d == 0 && emitted_here >= self.max_symbols {
                    t += 1; // NeMo: force a blank after max_symbols emissions on one frame
                }
                if t >= t_len {
                    break; // the utterance is over: no joint will read a new prediction state
                }
                self.lstm.step(k, &mut st, &mut hin, &mut gates);
                pred_in.data.copy_from_slice(&st.h);
                { let _s = crate::profile::span("dec.pred"); self.joint_pred.forward_into(&pred_in, &mut pred_proj); }
            }
        }
        out
    }
}

/// The greedy transducer decode of one stream, carried across chunks: the prediction
/// network's state and projection, the frame pointer (a TDT duration may jump past the end of a
/// chunk) and the max-symbols bookkeeping. Feeding the chunks of an utterance one after the
/// other emits what `greedy` emits on the whole encoder output; what is emitted never changes.
pub struct StreamDecoder {
    st: LstmState,
    hin: Mat,
    gates: Mat,
    pred_in: Mat,
    pred_proj: Mat,
    hidden: Mat,
    logits: Mat,
    /// absolute frame the decode is at
    pub t: usize,
    last_frame: usize,
    emitted_here: usize,
    /// encoder frames consumed so far
    pub n_frames: usize,
    pub out: Decoded,
}

impl TransducerDecoder {
    pub fn stream_new(&self) -> StreamDecoder {
        let jh = self.joint_out.in_f;
        let n_out = self.joint_out.out_f;
        let (st0, p0) = self.sos_state();
        let mut st = self.lstm.zero_state();
        st.h.copy_from_slice(&st0.h);
        st.c.copy_from_slice(&st0.c);
        StreamDecoder {
            st,
            hin: Mat::zeros(1, self.lstm.hidden),
            gates: Mat::zeros(1, 4 * self.lstm.hidden),
            pred_in: Mat::zeros(1, self.lstm.hidden),
            pred_proj: Mat::from_vec(1, jh, p0.clone()),
            hidden: Mat::zeros(LOOKAHEAD, jh),
            logits: Mat::zeros(LOOKAHEAD, n_out),
            t: 0,
            last_frame: usize::MAX,
            emitted_here: 0,
            n_frames: 0,
            out: Decoded::default(),
        }
    }

    /// Decode the next chunk of encoder frames (`enc` [m, d]); returns how many tokens it emitted
    /// (they are appended to `sd.out` with absolute frame indices).
    pub fn stream_step(&self, sd: &mut StreamDecoder, enc: &Mat) -> usize {
        let m = enc.rows;
        if m == 0 {
            return 0;
        }
        let n_dur = self.durations.len();
        let enc_proj = self.joint_enc.forward(enc); // [m, jh]
        let base = sd.n_frames;
        sd.n_frames += m;
        let n_before = sd.out.tokens.len();
        while sd.t < base + m {
            let t0 = sd.t - base; // local
            let nb = LOOKAHEAD.min(m - t0);
            self.joint_block(&enc_proj, t0, nb, &sd.pred_proj.data, &mut sd.hidden, &mut sd.logits);
            let mut tl = t0;
            let hit = self.walk_block(&sd.logits.data, t0, nb, &mut tl);
            sd.t = base + tl;
            if let Some((k, d)) = hit {
                sd.out.tokens.push(k);
                sd.out.frames.push(sd.t);
                if n_dur > 0 {
                    sd.out.durations.push(d);
                }
                if sd.t == sd.last_frame {
                    sd.emitted_here += 1;
                } else {
                    sd.last_frame = sd.t;
                    sd.emitted_here = 1;
                }
                sd.t += d;
                if d == 0 && sd.emitted_here >= self.max_symbols {
                    sd.t += 1; // NeMo: force a blank after max_symbols emissions on one frame
                }
                // the prediction network advances even when the chunk is over: the next chunk's
                // joints read the new state (an utterance that ends here never reads it, as in
                // `greedy`, which stops before this step)
                self.lstm.step(k, &mut sd.st, &mut sd.hin, &mut sd.gates);
                sd.pred_in.data.copy_from_slice(&sd.st.h);
                self.joint_pred.forward_into(&sd.pred_in, &mut sd.pred_proj);
            }
        }
        sd.out.tokens.len() - n_before
    }
}

/// Settings of the adaptive beam (`TransducerDecoder::decode_beam`).
#[derive(Clone, Copy, Debug)]
pub struct BeamCfg {
    /// most hypotheses alive at once (1 = greedy)
    pub max_hyps: usize,
    /// a step branches when the runner-up token is within this many nats of the best
    pub margin: f32,
    /// weight of the CTC head's log-likelihood when the finished hypotheses are compared
    pub ctc_weight: f32,
    /// a hypothesis this many nats behind the best one near its frame is dropped (0 = never)
    pub prune: f32,
    /// TDT: a step also branches on the runner-up duration when it is within this many nats (0 = off)
    pub dur_margin: f32,
}

impl BeamCfg {
    /// The preset for `n` hypotheses: branch within 1 nat, prune 5 nats behind,
    /// duration branching within 0.5 nat, CTC weight 1.
    pub fn preset(n: usize) -> Self {
        BeamCfg { max_hyps: n, margin: 1.0, ctc_weight: 1.0, prune: 5.0, dur_margin: 0.5 }
    }

    /// `N[,margin[,ctc_weight[,prune[,dur_margin]]]]` (the `TYPHOON_BEAM` syntax).
    pub fn parse(v: &str) -> Option<Self> {
        let mut it = v.split(',').map(|x| x.trim().parse::<f32>().ok());
        let n = it.next().flatten()? as usize;
        let mut c = BeamCfg::preset(n);
        if let Some(Some(m)) = it.next() {
            c.margin = m;
        }
        if let Some(Some(w)) = it.next() {
            c.ctc_weight = w;
        }
        if let Some(Some(p)) = it.next() {
            c.prune = p;
        }
        if let Some(Some(d)) = it.next() {
            c.dur_margin = d;
        }
        Some(c)
    }
}

/// One hypothesis of the adaptive beam.
#[derive(Clone)]
pub(crate) struct Hyp {
    pub(crate) out: Decoded,
    pub(crate) t: usize,
    pub(crate) last_frame: usize,
    pub(crate) emitted_here: usize,
    pub(crate) st: LstmState,
    pub(crate) pred_proj: Vec<f32>,
    /// log-prob of the choices made so far (tokens, blanks and their durations)
    pub(crate) score: f32,
    /// a token emitted but not yet fed to the prediction network (done in a batch at the start
    /// of the next round, so a hypothesis that dies first never pays for it)
    pub(crate) pending: Option<usize>,
}

impl TransducerDecoder {
    /// Greedy decoding that branches where it is unsure: at a step whose runner-up token is
    /// within `margin` nats of the best, a second hypothesis takes the runner-up (up to
    /// `max_hyps` alive, the lowest average log-prob per frame pruned). Finished hypotheses are
    /// compared by their path log-prob plus `ctc_weight` times the CTC head's log-likelihood of
    /// their tokens (`ctc` = the CTC log-probs and blank id). With `max_hyps = 1` this is `greedy`.
    /// Returns the winner and the number of distinct hypotheses that finished.
    pub fn decode_beam(&self, enc: &Mat, cfg: &BeamCfg, ctc: Option<(&Mat, usize)>) -> (Decoded, usize) {
        let t_len = enc.rows;
        let jh = self.joint_out.in_f;
        let n_out = self.joint_out.out_f;
        let n_dur = self.durations.len();
        let n_tok = n_out - n_dur;
        let enc_proj = self.joint_enc.forward(enc);
        let mut hin = Mat::zeros(1, self.lstm.hidden);
        let mut gates = Mat::zeros(1, 4 * self.lstm.hidden);
        let mut pred_in = Mat::zeros(1, self.lstm.hidden);
        let mut hidden = Mat::zeros(LOOKAHEAD, jh);
        let mut logits = Mat::zeros(LOOKAHEAD, n_out);
        let (st0, p0) = self.sos_state();
        let mut alive: Vec<Hyp> = vec![Hyp { out: Decoded::default(), t: 0, last_frame: usize::MAX, emitted_here: 0, st: st0.clone(), pred_proj: p0.clone(), score: 0.0, pending: None }];
        let mut bhin = Mat::zeros(1, self.lstm.hidden);
        let mut bgates = Mat::zeros(1, 4 * self.lstm.hidden);
        let mut done: Vec<Hyp> = Vec::new();
        while !alive.is_empty() {
            let mut next: Vec<Hyp> = Vec::new();
            let mut cur = std::mem::take(&mut alive);
            let n_cur = cur.len();
            // the prediction network for every hypothesis that emitted a token last round: one
            // pass over the recurrent weights for all of them
            {
                let _sl = crate::profile::span("beam.lstm");
                let idx: Vec<usize> = (0..n_cur).filter(|&i| cur[i].pending.is_some() && cur[i].t < t_len).collect();
                if !idx.is_empty() {
                    let toks: Vec<usize> = idx.iter().map(|&i| cur[i].pending.take().unwrap()).collect();
                    let mut sts: Vec<LstmState> = idx.iter().map(|&i| std::mem::replace(&mut cur[i].st, LstmState { h: Vec::new(), c: Vec::new() })).collect();
                    self.lstm.step_rows(&toks, &mut sts, &mut bhin, &mut bgates);
                    let n = idx.len();
                    let mut pin = Mat::zeros(n, self.lstm.hidden);
                    for (r, st) in sts.iter().enumerate() {
                        pin.row_mut(r).copy_from_slice(&st.h);
                    }
                    let mut pp = Mat::zeros(n, jh);
                    let _sp = crate::profile::span("beam.pred");
                    if n <= lstm_batch_min() {
                        let mut one = Mat::zeros(1, self.lstm.hidden);
                        let mut out1 = Mat::zeros(1, jh);
                        for r in 0..n {
                            one.data.copy_from_slice(pin.row(r));
                            self.joint_pred.forward_into(&one, &mut out1);
                            pp.row_mut(r).copy_from_slice(&out1.data);
                        }
                    } else {
                        self.joint_pred.forward_into_rows(&pin, &mut pp);
                    }
                    for (r, &i) in idx.iter().enumerate() {
                        cur[i].st = std::mem::replace(&mut sts[r], LstmState { h: Vec::new(), c: Vec::new() });
                        cur[i].pred_proj = pp.row(r).to_vec();
                    }
                }
                for h in cur.iter_mut() {
                    h.pending = None; // a finished hypothesis needs no state
                }
            }
            // one joint call for every live hypothesis's block: the output weights (the cost of a
            // joint call, which is what they stream) are read once per round, not once per
            // hypothesis; hypotheses with the same tokens have the same prediction state, so a
            // (state, frame) row is computed once and shared
            let blocks: Vec<(usize, usize)> = cur.iter().map(|h| (h.t, LOOKAHEAD.min(t_len.saturating_sub(h.t)))).collect();
            let _sr = crate::profile::span("beam.rows");
            let mut row_of: Vec<usize> = Vec::with_capacity(n_cur); // first row of each hypothesis's block
            let total_rows: usize = blocks.iter().map(|b| b.1).sum();
            {
                if hidden.rows < total_rows {
                    hidden = Mat::zeros(total_rows, jh);
                    logits = Mat::zeros(total_rows, n_out);
                }
                let mut r = 0usize;
                for (h, &(t0, nb)) in cur.iter().zip(&blocks) {
                    row_of.push(r);
                    for b in 0..nb {
                        let e = enc_proj.row(t0 + b);
                        let row = hidden.row_mut(r + b);
                        for j in 0..jh {
                            row[j] = (e[j] + h.pred_proj[j]).max(0.0);
                        }
                    }
                    r += nb;
                }
            }
            drop(_sr);
            let _sj = crate::profile::span("beam.joint");
            if total_rows > 0 {
                if hidden.rows == total_rows {
                    self.joint_out.forward_into_rows(&hidden, &mut logits);
                } else {
                    let sub = Mat { rows: total_rows, cols: jh, data: hidden.data[..total_rows * jh].to_vec() };
                    let mut out = Mat::zeros(total_rows, n_out);
                    self.joint_out.forward_into_rows(&sub, &mut out);
                    logits.data[..total_rows * n_out].copy_from_slice(&out.data);
                }
            }
            drop(_sj);
            let _sw = crate::profile::span("beam.walk");
            for (hi, mut h) in cur.into_iter().enumerate() {
                let (t0, nb) = blocks[hi];
                if h.t >= t_len {
                    done.push(h);
                    continue;
                }
                // walk this hypothesis's block like greedy
                let mut hit: Option<(usize, usize, usize)> = None; // (token, duration, dur index)
                let mut hit_dur_alt: Option<(usize, f32)> = None;
                while h.t < t0 + nb {
                    let rr = row_of[hi] + h.t - t0;
                    let row = &logits.data[rr * n_out..(rr + 1) * n_out];
                    // top two raw logits (their difference is the softmax margin)
                    let (mut k1, mut k2, mut v1, mut v2) = (0usize, usize::MAX, f32::NEG_INFINITY, f32::NEG_INFINITY);
                    for (k, &v) in row[..n_tok].iter().enumerate() {
                        if v > v1 {
                            k2 = k1;
                            v2 = v1;
                            k1 = k;
                            v1 = v;
                        } else if v > v2 {
                            k2 = k;
                            v2 = v;
                        }
                    }
                    let branch = k2 != usize::MAX && v1 - v2 < cfg.margin && next.len() + (n_cur - hi) < cfg.max_hyps;
                    // the path score only matters once hypotheses compete: a lone hypothesis skips
                    // the normalisers (the choices are the greedy ones either way)
                    let scored = branch || n_cur + next.len() > 1 || !done.is_empty();
                    let (lz, ld) = if scored {
                        let z = crate::fastmath::sum_exp_sub(&row[..n_tok], v1);
                        let ld = if n_dur > 0 {
                            let d = &row[n_tok..];
                            let dm = d.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let dz: f32 = d.iter().map(|&x| (x - dm).exp()).sum();
                            d[argmax(d)] - dm - dz.ln()
                        } else {
                            0.0
                        };
                        (v1 + z.ln(), ld)
                    } else {
                        (0.0, 0.0)
                    };
                    let di = if n_dur > 0 { argmax(&row[n_tok..]) } else { 0 };
                    let dur_of = |k: usize| if n_dur > 0 { self.durations[di] } else if k == self.blank { 1 } else { 0 };
                    // branch on the runner-up before the choice is applied
                    if branch {
                        let mut c = h.clone();
                        c.score += v2 - lz + ld;
                        self.apply_choice(&mut c, k2, dur_of(k2), t_len, &mut hin, &mut gates, &mut pred_in);
                        next.push(c);
                    }
                    // TDT: the runner-up duration of the best token is a branch too; it is taken
                    // after the parent's choice below (same token, so the same prediction state)
                    let mut dur_alt: Option<(usize, f32)> = None;
                    if n_dur > 1 && cfg.dur_margin > 0.0 && next.len() + (n_cur - hi) < cfg.max_hyps {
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
                    if scored {
                        h.score += v1 - lz + ld;
                    }
                    if k1 == self.blank {
                        if let Some((d_alt, dw)) = dur_alt {
                            // a blank with the other duration: same state, another frame
                            let mut c = h.clone();
                            c.score += dw;
                            c.t = h.t + d_alt.max(1);
                            next.push(c);
                        }
                        h.t += dur_of(k1).max(1);
                    } else {
                        hit = Some((k1, dur_of(k1), di));
                        hit_dur_alt = dur_alt;
                        break;
                    }
                }
                if let Some((k, d, _)) = hit {
                    let t_before = h.t;
                    self.apply_choice(&mut h, k, d, t_len, &mut hin, &mut gates, &mut pred_in);
                    if let Some((d_alt, dw)) = hit_dur_alt {
                        // the same token emitted with the other duration: the stepped state is shared
                        let mut c = h.clone();
                        c.score += dw;
                        c.t = t_before + d_alt;
                        if let Some(last) = c.out.durations.last_mut() {
                            *last = d_alt;
                        }
                        if d_alt == 0 && c.emitted_here >= self.max_symbols {
                            c.t += 1;
                        }
                        if c.t < t_len {
                            c.pending = Some(k); // the parent may have ended the utterance without a step
                        }
                        next.push(c);
                    }
                }
                if h.t >= t_len {
                    done.push(h);
                } else {
                    next.push(h);
                }
            }
            drop(_sw);
            let _sp = crate::profile::span("beam.merge");
            // hypotheses that reached the same frame with the same tokens are one path from here
            // on: keep the better-scored one
            if next.len() > 1 {
                next.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
                let mut seen: std::collections::HashSet<(usize, Vec<usize>)> = std::collections::HashSet::new();
                next.retain(|h| seen.insert((h.t, h.out.tokens.clone())));
            }
            // drop hypotheses far behind the best one at a similar frame
            if cfg.prune > 0.0 && next.len() > 1 {
                let snapshot: Vec<(usize, f32)> = next.iter().map(|h| (h.t, h.score)).collect();
                next.retain(|h| {
                    let best = snapshot.iter().filter(|(t, _)| t.abs_diff(h.t) <= LOOKAHEAD).map(|(_, s)| *s).fold(f32::NEG_INFINITY, f32::max);
                    h.score >= best - cfg.prune
                });
            }
            // prune by average log-prob per frame consumed
            if next.len() > cfg.max_hyps {
                next.sort_by(|a, b| (b.score / b.t.max(1) as f32).partial_cmp(&(a.score / a.t.max(1) as f32)).unwrap());
                next.truncate(cfg.max_hyps);
            }
            alive = next;
        }
        // finished: distinct token sequences, best total score (one hypothesis needs no rescoring)
        let mut best: Option<(f32, Decoded)> = None;
        let mut seen: std::collections::HashSet<Vec<usize>> = std::collections::HashSet::new();
        let mut n_distinct = 0usize;
        let several = done.iter().skip(1).any(|h| h.out.tokens != done[0].out.tokens);
        for h in done {
            if !seen.insert(h.out.tokens.clone()) {
                continue;
            }
            n_distinct += 1;
            let mut total = h.score;
            if let (Some((lp, blank)), true) = (ctc, several) {
                total += cfg.ctc_weight * crate::score::ctc_loglik(lp, blank, &h.out.tokens);
            }
            if best.as_ref().map_or(true, |(b, _)| total > *b) {
                best = Some((total, h.out));
            }
        }
        (best.map(|b| b.1).unwrap_or_default(), n_distinct)
    }

    /// Apply one decision to a hypothesis: a blank jumps `d` frames; a token is emitted at the
    /// current frame, the prediction network steps, and the frame advances by `d` (TDT) with
    /// NeMo's forced blank after `max_symbols` emissions on one frame.
    pub(crate) fn apply_choice(&self, h: &mut Hyp, k: usize, d: usize, t_len: usize, hin: &mut Mat, gates: &mut Mat, pred_in: &mut Mat) {
        if k == self.blank {
            h.t += d.max(1);
            return;
        }
        h.out.tokens.push(k);
        h.out.frames.push(h.t);
        if !self.durations.is_empty() {
            h.out.durations.push(d);
        }
        if h.t == h.last_frame {
            h.emitted_here += 1;
        } else {
            h.last_frame = h.t;
            h.emitted_here = 1;
        }
        h.t += d;
        if d == 0 && h.emitted_here >= self.max_symbols {
            h.t += 1;
        }
        if h.t >= t_len {
            return;
        }
        let _ = (hin, gates, pred_in);
        h.pending = Some(k);
    }
}

/// The hybrid model's CTC head: one 1x1 conv (= linear) from the encoder output to
/// vocab + blank logits per frame, decoded greedily (argmax, collapse repeats, drop blanks).
pub struct CtcHead {
    pub proj: Linear, // enc_hidden -> vocab+1
    pub blank: usize,
}

impl CtcHead {
    pub fn enable_amx(&mut self) -> usize {
        self.proj.enable_amx() as usize
    }

    pub fn enable_accelerate(&mut self) -> usize {
        self.proj.enable_accelerate(true) as usize
    }

    /// Raw per-frame logits [T, vocab+1].
    pub fn logits(&self, enc: &Mat) -> Mat {
        self.proj.forward(enc)
    }

    /// Per-frame log-probabilities [T, vocab+1] (what NeMo's `ctc_decoder` returns).
    pub fn log_probs(&self, enc: &Mat) -> Mat {
        let mut m = self.logits(enc);
        for r in 0..m.rows {
            let row = m.row_mut(r);
            let mx = row[argmax(row)];
            let lse = mx + crate::fastmath::sum_exp_sub(row, mx).ln();
            for v in row.iter_mut() {
                *v -= lse;
            }
        }
        m
    }

    /// `log_probs` for the frame ranges `[a, b)` only (the patch decoder's windows): the head runs
    /// on those rows and the result is scattered into a `[T, V+1]` matrix whose other rows are 0.
    pub fn log_probs_rows(&self, enc: &Mat, ranges: &[(usize, usize)]) -> Mat {
        let rows: usize = ranges.iter().map(|&(a, b)| b.saturating_sub(a)).sum();
        let mut sub = Mat::zeros(rows, enc.cols);
        let mut r = 0;
        for &(a, b) in ranges {
            for t in a..b.min(enc.rows) {
                sub.row_mut(r).copy_from_slice(enc.row(t));
                r += 1;
            }
        }
        let lp = self.log_probs(&sub);
        let mut out = Mat::zeros(enc.rows, lp.cols);
        let mut r = 0;
        for &(a, b) in ranges {
            for t in a..b.min(enc.rows) {
                out.row_mut(t).copy_from_slice(lp.row(r));
                r += 1;
            }
        }
        out
    }

    /// Greedy CTC decode: `frames[i]` is the first frame of the run that produced token i.
    pub fn greedy(&self, enc: &Mat) -> Decoded {
        let lg = self.logits(enc);
        let mut out = Decoded::default();
        let mut prev = usize::MAX;
        for t in 0..lg.rows {
            let k = argmax(lg.row(t));
            if k != prev && k != self.blank {
                out.tokens.push(k);
                out.frames.push(t);
            }
            prev = k;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A joint whose output is a fixed per-frame table (independent of the prediction state), so
    /// the decode loop can be checked against hand-computed TDT semantics.
    fn fixed_decoder(table: &[Vec<f32>], n_tok: usize, durations: Vec<usize>, max_symbols: usize) -> (TransducerDecoder, Mat) {
        let t_len = table.len();
        let n_out = n_tok + durations.len();
        // enc: one-hot frame index; joint_enc = identity-ish so enc_proj[t] = one-hot(t) in jh = t_len
        let jh = t_len;
        let enc = {
            let mut m = Mat::zeros(t_len, t_len);
            for t in 0..t_len {
                m.row_mut(t)[t] = 1.0;
            }
            m
        };
        let joint_enc = Linear::new(jh, t_len, {
            let mut w = vec![0.0; jh * t_len];
            for i in 0..jh {
                w[i * t_len + i] = 1.0;
            }
            w
        }, None);
        let ph = 4;
        let joint_pred = Linear::new(jh, ph, vec![0.0; jh * ph], None); // ignores the prediction net
        let mut w_out = vec![0.0; n_out * jh];
        for t in 0..t_len {
            for o in 0..n_out {
                w_out[o * jh + t] = table[t][o];
            }
        }
        let joint_out = Linear::new(n_out, jh, w_out, None);
        let embed = vec![0.0; (n_tok) * ph];
        let lstm = Lstm::new(ph, ph, &embed, n_tok, vec![0.0; 16 * ph], vec![0.0; 16 * ph], vec![0.0; 4 * ph], vec![0.0; 4 * ph]);
        let dec = TransducerDecoder { pred_hidden: ph, lstm, joint_enc, joint_pred, joint_out, blank: n_tok - 1, max_symbols, durations, sos: std::sync::OnceLock::new(), script: Vec::new() };
        (dec, enc)
    }

    fn row(tok_scores: &[f32], dur_scores: &[f32]) -> Vec<f32> {
        let mut v = tok_scores.to_vec();
        v.extend_from_slice(dur_scores);
        v
    }

    #[test]
    fn tdt_blank_jumps_and_token_durations() {
        // 3 tokens + blank (id 3), durations [0,1,2,3]
        let b = 3;
        let _ = b;
        let table = vec![
            row(&[0.0, 0.0, 0.0, 1.0], &[0.0, 0.0, 1.0, 0.0]), // t0: blank, d=2 -> t=2
            row(&[9.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0]), // t1: skipped
            row(&[0.0, 1.0, 0.0, 0.0], &[0.0, 0.0, 0.0, 1.0]), // t2: token 1, d=3 -> t=5
            row(&[9.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0]), // t3: skipped
            row(&[9.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0]), // t4: skipped
            row(&[0.0, 0.0, 1.0, 0.0], &[0.0, 1.0, 0.0, 0.0]), // t5: token 2, d=1 -> t=6
            row(&[0.0, 0.0, 0.0, 1.0], &[1.0, 0.0, 0.0, 0.0]), // t6: blank with d=0 -> forced +1
            row(&[1.0, 0.0, 0.0, 0.0], &[0.0, 1.0, 0.0, 0.0]), // t7: token 0, d=1 -> end
        ];
        let (dec, enc) = fixed_decoder(&table, 4, vec![0, 1, 2, 3], 10);
        let d = dec.greedy(&enc);
        assert_eq!(d.tokens, vec![1, 2, 0]);
        assert_eq!(d.frames, vec![2, 5, 7]);
        assert_eq!(d.durations, vec![3, 1, 1]);
    }

    #[test]
    fn tdt_max_symbols_forces_advance() {
        // frame 0 always says "token 0 with duration 0": must stop after max_symbols emissions
        let table = vec![
            row(&[1.0, 0.0, 0.0], &[1.0, 0.0]), // t0: token 0, d=0 forever
            row(&[0.0, 0.0, 1.0], &[0.0, 1.0]), // t1: blank d=1
            row(&[0.0, 1.0, 0.0], &[0.0, 1.0]), // t2: token 1 d=1
        ];
        let (dec, enc) = fixed_decoder(&table, 3, vec![0, 1], 3);
        let d = dec.greedy(&enc);
        assert_eq!(d.tokens, vec![0, 0, 0, 1]);
        assert_eq!(d.frames, vec![0, 0, 0, 2]);
    }

    #[test]
    fn rnnt_plain_when_no_durations() {
        let table = vec![
            row(&[0.0, 0.0, 1.0], &[]), // blank
            row(&[1.0, 0.0, 0.0], &[]), // token 0 (then blank again on re-eval? no: fixed table -> emits until max_symbols)
            row(&[0.0, 0.0, 1.0], &[]),
        ];
        let (dec, enc) = fixed_decoder(&table, 3, vec![], 2);
        let d = dec.greedy(&enc);
        // frame 1 keeps predicting token 0 (state-independent joint) -> capped at max_symbols=2
        assert_eq!(d.tokens, vec![0, 0]);
        assert_eq!(d.frames, vec![1, 1]);
    }

    #[test]
    fn ctc_greedy_collapses() {
        // 2 tokens + blank(2); frames: 0 0 b 0 1 1 b b
        let seq = [0usize, 0, 2, 0, 1, 1, 2, 2];
        let mut enc = Mat::zeros(seq.len(), 3);
        for (t, &k) in seq.iter().enumerate() {
            enc.row_mut(t)[k] = 1.0;
        }
        let proj = Linear::new(3, 3, vec![1., 0., 0., 0., 1., 0., 0., 0., 1.], None);
        let head = CtcHead { proj, blank: 2 };
        let d = head.greedy(&enc);
        assert_eq!(d.tokens, vec![0, 0, 1]);
        assert_eq!(d.frames, vec![0, 3, 4]);
        let lp = head.log_probs(&enc);
        let s: f32 = lp.row(0).iter().map(|v| v.exp()).sum();
        assert!((s - 1.0).abs() < 1e-5);
    }
}
