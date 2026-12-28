//! FastConformer encoder (NeMo ConformerEncoder, `rel_pos` self-attention, full context).
//!
//! Layer: x += 0.5*FF1(LN(x)); x += RelMHSA(LN(x)); x += Conv(LN(x)); x += 0.5*FF2(LN(x)); x = LN(x)
//!
//! A cache-aware streaming checkpoint is the same network with (1) chunked-limited
//! attention - frame i sees its own chunk of `chunk` frames and `left_chunks` whole chunks before
//! it (`RelPosAttention::chunk`), (2) a causal depthwise conv (`ConvModule::pad_lo` = kernel - 1,
//! nothing after) and (3) causal subsampling. The offline `forward` applies the mask, so one
//! full-sequence pass gives what the stream gives; `forward_stream` is the stream itself: one
//! chunk at a time with per-layer caches of the attention keys / values (the `left_chunks`
//! chunks before) and of the depthwise conv's history (NeMo's `cache_last_channel` /
//! `cache_last_time`).

use crate::subsampling::DwStridingSubsampling;
use crate::profile::span;
use crate::fastmath::glu_into;
use crate::tensor::{silu_inplace, softmax_inplace, LayerNorm, Linear, Mat};
#[allow(unused_imports)]
use crate::tensor::relu_inplace;

pub struct FeedForward {
    pub norm: LayerNorm,
    pub lin1: Linear,
    pub lin2: Linear,
}

impl FeedForward {
    /// returns lin2(silu(lin1(norm(x))))
    pub fn forward(&self, x: &Mat) -> Mat {
        let h = { let _s = span("ff.norm"); self.norm.forward(x) };
        let h = { let _s = span("ff.lin1"); self.lin1.forward_act(&h, crate::amx::Act::Silu) };
        let _s = span("ff.lin2");
        self.lin2.forward(&h)
    }

    /// x += alpha * lin2(silu(lin1(norm(x))))  (residual fused into the last GEMM's epilogue)
    pub fn forward_add(&self, x: &mut Mat, alpha: f32) {
        let h = { let _s = span("ff.norm"); self.norm.forward(x) };
        // On the AMX path the wide intermediate never exists as f32: lin1 writes its activated
        // output as the bf16 tile panels lin2 reads (the same values).
        #[cfg(target_arch = "x86_64")]
        if let (Some(p1), Some(p2), true) = (self.lin1.amx_bf16(h.rows), self.lin2.amx_bf16(h.rows), self.lin1.out_f % 32 == 0 && !ff_ref()) {
            let mut panels = FF_PANELS.with(|c| std::mem::take(&mut *c.borrow_mut()));
            { let _s = span("ff.lin1"); crate::amx::linear_bf16_act_to_panels(&h.data, h.rows, p1, self.lin1.b.as_deref(), crate::amx::Act::Silu, &mut panels); }
            { let _s = span("ff.lin2"); crate::amx::linear_bf16_axpy_from_panels(&panels, h.rows, p2, self.lin2.b.as_deref(), alpha, &mut x.data); }
            FF_PANELS.with(|c| *c.borrow_mut() = panels);
            return;
        }
        let h = { let _s = span("ff.lin1"); self.lin1.forward_act(&h, crate::amx::Act::Silu) };
        let _s = span("ff.lin2");
        self.lin2.forward_axpy_into(&h, alpha, x);
    }
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    /// lin1's output as lin2's input panels, reused across calls
    static FF_PANELS: std::cell::RefCell<crate::aligned::AVec<u16>> = const { std::cell::RefCell::new(crate::aligned::AVec::new()) };
}

/// `TYPHOON_FF_REF=1`: the feed-forward module through an f32 matrix between its two linears
#[cfg(target_arch = "x86_64")]
fn ff_ref() -> bool {
    use std::sync::OnceLock;
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_FF_REF").is_ok())
}

pub struct RelPosAttention {
    pub norm: LayerNorm,
    pub n_heads: usize,
    pub d_k: usize,
    /// fused [3*d_model, d_model] (q, k, v stacked) + bias
    pub qkv: Linear,
    pub pos: Linear, // no bias
    pub out: Linear,
    pub bias_u: Vec<f32>, // [h * d_k]
    pub bias_v: Vec<f32>,
    /// chunked-limited attention: (chunk size, chunks before it a frame may see); None = full
    pub chunk: Option<(usize, usize)>,
}

/// Softmax of row `srow` (length t) restricted to the keys row `i` may see; the rest is 0.
#[inline]
fn softmax_masked(srow: &mut [f32], i: usize, t: usize, chunk: Option<(usize, usize)>) {
    match chunk {
        None => softmax_inplace(srow),
        Some((cs, lc)) => {
            let c = i / cs;
            let lo = cs * c.saturating_sub(lc);
            let hi = (cs * (c + 1)).min(t);
            for v in srow[..lo].iter_mut() {
                *v = 0.0;
            }
            softmax_inplace(&mut srow[lo..hi]);
            for v in srow[hi..].iter_mut() {
                *v = 0.0;
            }
        }
    }
}

impl RelPosAttention {
    /// x: [T, D], pe: [2T-1, D] (position T-1 ... -(T-1)) -> [T, D]
    /// x: [T, D], pe: [2T-1, D]; `cached` = this layer's positional projection if precomputed:
    /// (`p` rows [2T-1, D], `pt` = the transposed full-length projection [D, R] with row stride
    /// `stride` whose columns `off .. off+2T-1` belong to this T)
    pub fn forward(&self, x: &Mat, pe: &Mat, cached: Option<(&[f32], &[f32], usize, usize)>) -> Mat {
        let ctx = self.context(x, pe, cached);
        let _s = span("att.out");
        self.out.forward(&ctx)
    }

    /// x += attention(x)  (output projection accumulated in place)
    pub fn forward_add(&self, x: &mut Mat, pe: &Mat, cached: Option<(&[f32], &[f32], usize, usize)>) {
        let ctx = self.context(x, pe, cached);
        let _s = span("att.out");
        self.out.forward_axpy_into(&ctx, 1.0, x);
    }

    /// the per-head context [T, D] before the output projection
    fn context(&self, x: &Mat, pe: &Mat, cached: Option<(&[f32], &[f32], usize, usize)>) -> Mat {
        let h = { let _s = span("att.norm"); self.norm.forward(x) };
        let qkv = { let _s = span("att.qkv"); self.qkv.forward(&h) }; // [T, 3D]
        let mut ctx = Mat::uninit(h.rows, h.cols);
        self.heads(&qkv.data, h.rows, pe, cached, &mut ctx.data);
        ctx
    }

    /// x += attention(x) where `x` stacks several utterances: `segs` holds (first row, T) of each
    /// and `cached(T)` the positional projection for that length. The normalisation and the
    /// q/k/v and output projections run once over all rows - one pass over each weight for the
    /// whole batch - while the head products are per utterance. Row for row this is the arithmetic
    /// of `forward_add` on the utterance alone.
    pub fn forward_add_segs<'a, F>(&self, x: &mut Mat, segs: &[(usize, usize)], cached: F)
    where
        F: Fn(usize) -> Option<(&'a [f32], &'a [f32], usize, usize)>,
    {
        let h = { let _s = span("att.norm"); self.norm.forward(x) };
        let qkv = { let _s = span("att.qkv"); self.qkv.forward(&h) }; // [sum T, 3D]
        let d = h.cols;
        let mut ctx = Mat::uninit(h.rows, d);
        for &(r0, t) in segs {
            let c = cached(t);
            let pe = if c.is_some() { Mat::zeros(0, d) } else { rel_pos_emb(t, d) };
            self.heads(&qkv.data[r0 * 3 * d..(r0 + t) * 3 * d], t, &pe, c, &mut ctx.data[r0 * d..(r0 + t) * d]);
        }
        let _s = span("att.out");
        self.out.forward_axpy_into(&ctx, 1.0, x);
    }

    /// The per-head context of one utterance: `qkv` holds its T rows of [q | k | v] (3D per row),
    /// the result goes to `ctx` [T, D].
    fn heads(&self, qkv: &[f32], t: usize, pe: &Mat, cached: Option<(&[f32], &[f32], usize, usize)>, ctx: &mut [f32]) {
        let d = self.qkv.in_f;
        let nh = self.n_heads;
        let dk = self.d_k;
        debug_assert_eq!(qkv.len(), t * 3 * d);
        debug_assert_eq!(ctx.len(), t * d);
        // the positional projection [2T-1, D] depends only on T, not on the input: read it straight
        // from the cache when present
        let p_own;
        let p: &[f32] = match cached {
            Some((pc, _, _, _)) => pc,
            None => {
                p_own = { let _s = span("att.pos"); self.pos.forward(pe) }; // [2T-1, D]
                &p_own.data
            }
        };
        let _s_heads = span("att.heads");
        let scale = 1.0 / (dk as f32).sqrt();
        // Kᵀ [D][T] and Pᵀ [D][2T-1] once per layer (row hd*dk+j = feature j of head hd)
        let r_all = 2 * t - 1;
        let kt_all = {
            let _s = span("att.h.prep");
            let mut kt_all = uninit_vec(d * t);
            transpose_into(&qkv[d..], t, d, 3 * d, &mut kt_all);
            kt_all
        };
        // Pᵀ [D][2T-1]: from the cache (row stride `pt_stride`, column offset `pt_off`) or transposed now
        let pt_own;
        let (pt_all, pt_stride, pt_off): (&[f32], usize, usize) = match cached {
            Some((_, ptc, stride, off)) if !ptc.is_empty() => (ptc, stride, off),
            _ => {
                let _s = span("att.h.prep");
                let mut v = uninit_vec(d * r_all);
                transpose_into(p, r_all, d, d, &mut v);
                pt_own = v;
                (&pt_own, r_all, 0)
            }
        };

        // rows r_lo..r_hi of one head's context, written to `dst` [rows, dk]
        let head_rows = |hd: usize, r_lo: usize, r_hi: usize, dst: &mut [f32]| {
            use crate::sgemm::gemm_bk;
            let qo = hd * dk;
            let vo = 2 * d + hd * dk;
            let rows = r_hi - r_lo;
            const RB: usize = 24;
            // one reusable per-thread scratch: qu | qv | scores | band
            let n_qu = rows * dk;
            let n_scores = rows * t;
            let n_band = RB * (t + RB - 1);
            HEAD_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.len() < 2 * n_qu + n_scores + n_band {
                sc.resize(2 * n_qu + n_scores + n_band, 0.0);
            }
            let (qu, rest) = sc.split_at_mut(n_qu);
            let (qv, rest) = rest.split_at_mut(n_qu);
            let (scores, band) = rest.split_at_mut(n_scores);
            let band = &mut band[..n_band];
            let _sp = span("att.h.prep");
            // (slices of one length, so that the two sums are computed a register at a time)
            let (bu, bv) = (&self.bias_u[qo..qo + dk], &self.bias_v[qo..qo + dk]);
            for (ii, i) in (r_lo..r_hi).enumerate() {
                let q = &qkv[i * 3 * d + qo..i * 3 * d + qo + dk];
                let (qur, qvr) = (&mut qu[ii * dk..(ii + 1) * dk], &mut qv[ii * dk..(ii + 1) * dk]);
                for j in 0..dk {
                    qur[j] = q[j] + bu[j];
                    qvr[j] = q[j] + bv[j];
                }
            }
            let kt = &kt_all[hd * dk * t..(hd + 1) * dk * t]; // [dk][T]
            let pt = &pt_all[hd * dk * pt_stride + pt_off..]; // [dk][2T-1] rows with stride pt_stride
            drop(_sp);
            // scores[i, j] = qu[i]·k[j] + qv[i]·p[(T-1) - i + j]   (relative position i - j)
            { let _s = span("att.h.ac"); gemm_bk(rows, t, dk, qu, dk, kt, t, scores, t, false); }
            let _sb = span("att.h.bd+sm");
            // the p term only needs a band of T columns per row: for rows i0..i1 the needed
            // p rows are r_lo = T - i1 ..= 2T-2-i0, i.e. T + (i1-i0) - 1 columns
            let mut i0 = r_lo;
            while i0 < r_hi {
                let i1 = (i0 + RB).min(r_hi);
                let p_lo = t - i1;
                let cols = t + (i1 - i0) - 1;
                gemm_bk(i1 - i0, cols, dk, &qv[(i0 - r_lo) * dk..], dk, &pt[p_lo..], pt_stride, band, cols, false);
                for i in i0..i1 {
                    let brow = &band[(i - i0) * cols..(i - i0 + 1) * cols];
                    let srow = &mut scores[(i - r_lo) * t..(i - r_lo + 1) * t];
                    let off = i1 - 1 - i;
                    for j in 0..t {
                        srow[j] = (srow[j] + brow[off + j]) * scale;
                    }
                    softmax_masked(srow, i, t, self.chunk);
                }
                i0 = i1;
            }
            drop(_sb);
            // out[i, :] = Σ_j scores[i, j] · v[j, :]   (v rows are n-contiguous inside qkv)
            let _so = span("att.h.out");
            gemm_bk(rows, dk, t, scores, t, &qkv[vo..], 3 * d, dst, dk, false);
            })
        };
        let head_amx = |hd: usize| -> Vec<f32> {
            use crate::amx::{linear_bf16, PackedBf16};
            let r = 2 * t - 1;
            let qo = hd * dk;
            let ko = d + hd * dk;
            let vo = 2 * d + hd * dk;
            let mut qu = vec![0.0f32; t * dk];
            let mut qv = vec![0.0f32; t * dk];
            let mut kmat = vec![0.0f32; t * dk]; // [T, dk]  ("weight" layout N=T, K=dk)
            for i in 0..t {
                let q = &qkv[i * 3 * d + qo..i * 3 * d + qo + dk];
                let kk = &qkv[i * 3 * d + ko..i * 3 * d + ko + dk];
                for j in 0..dk {
                    qu[i * dk + j] = q[j] + self.bias_u[qo + j];
                    qv[i * dk + j] = q[j] + self.bias_v[qo + j];
                }
                kmat[i * dk..(i + 1) * dk].copy_from_slice(kk);
            }
            let mut pmat = vec![0.0f32; r * dk]; // [R, dk]
            for i in 0..r {
                pmat[i * dk..(i + 1) * dk].copy_from_slice(&p[i * d + hd * dk..i * d + (hd + 1) * dk]);
            }
            let kp = PackedBf16::pack(&kmat, t, dk).unwrap();
            let pp = PackedBf16::pack(&pmat, r, dk).unwrap();
            let mut ac = vec![0.0f32; t * t];
            let mut bd = vec![0.0f32; t * r];
            linear_bf16(&qu, t, &kp, None, &mut ac);
            linear_bf16(&qv, t, &pp, None, &mut bd);
            // scores (zero padded to a multiple of 32 columns for the next product's K)
            let kpad = t.div_ceil(32) * 32;
            let mut scores = vec![0.0f32; t * kpad];
            for i in 0..t {
                let srow = &mut scores[i * kpad..i * kpad + t];
                let brow = &bd[i * r..(i + 1) * r];
                let arow = &ac[i * t..(i + 1) * t];
                for j in 0..t {
                    srow[j] = (arow[j] + brow[t - 1 - i + j]) * scale;
                }
                softmax_masked(srow, i, t, self.chunk);
            }
            // out = scores [T, T] . v [T, dk]  ->  "weight" layout w[n=dk][k=T] = vᵀ, K padded
            let mut vt = vec![0.0f32; dk * kpad];
            for j in 0..t {
                let vr = &qkv[j * 3 * d + vo..j * 3 * d + vo + dk];
                for n in 0..dk {
                    vt[n * kpad + j] = vr[n];
                }
            }
            let vp = PackedBf16::pack(&vt, dk, kpad).unwrap();
            let mut out = vec![0.0f32; t * dk];
            linear_bf16(&scores, t, &vp, None, &mut out);
            out
        };
        // bf16 attention saves ~3 ms per 7 s clip but doubles the encoder error; off by default.
        let use_amx = crate::amx::amx_available() && std::env::var("TYPHOON_ATT_AMX").is_ok() && t >= 8;
        // every task writes its own (head, row block) region of the context matrix
        let cm = crate::pool::SharedMut::new(ctx);
        let scatter = |hd: usize, r_lo: usize, o: &[f32]| {
            for (ii, i) in (r_lo..r_lo + o.len() / dk).enumerate() {
                let dst = unsafe { cm.slice(i * d + hd * dk, i * d + (hd + 1) * dk) };
                dst.copy_from_slice(&o[ii * dk..(ii + 1) * dk]);
            }
        };
        if use_amx {
            crate::pool::run(nh, |hd| scatter(hd, 0, &head_amx(hd)));
        } else {
            // row blocks: enough (head, block) tasks for two rounds over the pool, blocks of at
            // most 48 rows so the per-thread band scratch stays small (T=56, 8 threads: 4 blocks
            // of 14 rows x 4 heads = 16 tasks)
            let factor: usize = std::env::var("TYPHOON_ATT_TASKS").ok().and_then(|s| s.parse().ok()).unwrap_or(2);
            let min_blocks = (factor * crate::pool::threads()).div_ceil(nh).max(1);
            let n_rb = t.div_ceil(48).max(min_blocks).min(t);
            let rb_rows = t.div_ceil(n_rb);
            crate::pool::run(nh * n_rb, |task| {
                let (hd, rb) = (task / n_rb, task % n_rb);
                let (r_lo, r_hi) = (rb * rb_rows, ((rb + 1) * rb_rows).min(t));
                if r_lo >= r_hi {
                    return;
                }
                let mut o = uninit_vec((r_hi - r_lo) * dk);
                head_rows(hd, r_lo, r_hi, &mut o);
                scatter(hd, r_lo, &o);
            });
        }
        drop(_s_heads);
    }
}

impl RelPosAttention {
    /// x += attention(x) for the `m` frames of one chunk against the cached keys / values of the
    /// chunks before it (`cache.k` / `cache.v`, [n_c, D] each) and the chunk itself; `p` holds the
    /// positional projection rows for positions n_k-1 ..= -(n_k-1), n_k = n_c + m. The arithmetic
    /// per (query, key) pair is that of `heads` on the full sequence with the chunk mask: row i of
    /// the chunk is row n_c + i of the n_k-frame window and sees every window frame.
    pub fn forward_add_stream(&self, x: &mut Mat, cache: &mut LayerCache, p: &[f32]) {
        let h = self.norm.forward(x);
        let qkv = self.qkv.forward(&h); // [m, 3D]
        let d = h.cols;
        let m = h.rows;
        let nh = self.n_heads;
        let dk = self.d_k;
        let n_c = cache.k.len() / d;
        let n_k = n_c + m;
        debug_assert_eq!(p.len(), (2 * n_k - 1) * d);
        let scale = 1.0 / (dk as f32).sqrt();
        let mut ctx = Mat::zeros(m, d);
        let mut scores = vec![0.0f32; n_k];
        let mut qu = vec![0.0f32; dk];
        let mut qv = vec![0.0f32; dk];
        for hd in 0..nh {
            let qo = hd * dk;
            for i in 0..m {
                let q = &qkv.data[i * 3 * d + qo..i * 3 * d + qo + dk];
                for j in 0..dk {
                    qu[j] = q[j] + self.bias_u[qo + j];
                    qv[j] = q[j] + self.bias_v[qo + j];
                }
                let iw = n_c + i; // row of the window
                for j in 0..n_k {
                    let k: &[f32] = if j < n_c { &cache.k[j * d + qo..j * d + qo + dk] } else { &qkv.data[(j - n_c) * 3 * d + d + qo..(j - n_c) * 3 * d + d + qo + dk] };
                    let r = (n_k - 1) - iw + j; // relative position iw - j
                    let pr = &p[r * d + qo..r * d + qo + dk];
                    let mut ac = 0.0f32;
                    let mut bd = 0.0f32;
                    for e in 0..dk {
                        ac += qu[e] * k[e];
                        bd += qv[e] * pr[e];
                    }
                    scores[j] = (ac + bd) * scale;
                }
                softmax_inplace(&mut scores[..n_k]);
                let out = &mut ctx.data[i * d + qo..i * d + qo + dk];
                for j in 0..n_k {
                    let sj = scores[j];
                    if sj == 0.0 {
                        continue;
                    }
                    let v: &[f32] = if j < n_c { &cache.v[j * d + qo..j * d + qo + dk] } else { &qkv.data[(j - n_c) * 3 * d + 2 * d + qo..(j - n_c) * 3 * d + 2 * d + qo + dk] };
                    for e in 0..dk {
                        out[e] += sj * v[e];
                    }
                }
            }
        }
        // the cache: this chunk's keys / values appended, the oldest frames beyond `cap` dropped
        for i in 0..m {
            cache.k.extend_from_slice(&qkv.data[i * 3 * d + d..i * 3 * d + 2 * d]);
            cache.v.extend_from_slice(&qkv.data[i * 3 * d + 2 * d..i * 3 * d + 3 * d]);
        }
        let n_now = cache.k.len() / d;
        if n_now > cache.cap {
            let drop = (n_now - cache.cap) * d;
            cache.k.drain(..drop);
            cache.v.drain(..drop);
        }
        self.out.forward_axpy_into(&ctx, 1.0, x);
    }
}

/// One conformer layer's streaming state: the attention keys / values of the last `cap` frames
/// (NeMo `cache_last_channel`, here already projected) and the depthwise conv's input history
/// (`cache_last_time`: the last pad_lo post-GLU rows, zeros at the start).
#[derive(Clone)]
pub struct LayerCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub cap: usize,
    pub conv: Vec<f32>,
}

thread_local! {
    static HEAD_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A Vec<f32> whose every element the caller writes before reading (skips the zero fill).
#[inline]
pub(crate) fn uninit_vec(n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    // SAFETY: f32 has no invalid bit patterns; callers overwrite every element before reading
    unsafe { v.set_len(n) };
    v
}

/// dst[c][r] = src[r][c] for r in 0..rows, c in 0..cols (src row stride `src_rs`), 16x16 blocked.
pub fn transpose_into(src: &[f32], rows: usize, cols: usize, src_rs: usize, dst: &mut [f32]) {
    debug_assert!(dst.len() >= rows * cols);
    debug_assert!(rows == 0 || src.len() >= (rows - 1) * src_rs + cols);
    const B: usize = 16;
    #[allow(unused_assignments)] // aarch64 always overwrites both
    let (mut r16, mut c16) = (0, 0);
    #[cfg(target_arch = "x86_64")]
    if crate::fastmath::has_avx512() {
        r16 = rows / B * B;
        c16 = cols / B * B;
        // SAFETY: the 16x16 blocks lie inside rows x cols of both buffers (checked above)
        unsafe { transpose_blocks_avx512(src.as_ptr(), r16, c16, src_rs, dst.as_mut_ptr(), rows) };
        if r16 != 0 && r16 != rows {
            // the last rows % 16 rows: one more band of 16 rows that overlaps the previous one
            // (moving the same values twice is harmless)
            let r0 = rows - B;
            unsafe { transpose_blocks_avx512(src.as_ptr().add(r0 * src_rs), B, c16, src_rs, dst.as_mut_ptr().add(r0), rows) };
            r16 = rows;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let (r4, c4) = (rows / 4 * 4, cols / 4 * 4);
        // SAFETY: the 4x4 blocks lie inside rows x cols of both buffers
        unsafe { transpose_blocks_neon(src.as_ptr(), r4, c4, src_rs, dst.as_mut_ptr(), rows) };
        r16 = r4;
        c16 = c4;
        if r4 != 0 && r4 != rows {
            let r0 = rows - 4;
            unsafe { transpose_blocks_neon(src.as_ptr().add(r0 * src_rs), 4, c4, src_rs, dst.as_mut_ptr().add(r0), rows) };
            r16 = rows;
        }
    }
    // whatever the vector blocks did not cover: rows r16.. over all columns, then columns c16..
    // over the first r16 rows
    let mut scalar = |r_lo: usize, r_hi: usize, c_lo: usize, c_hi: usize| {
        let mut r0 = r_lo;
        while r0 < r_hi {
            let r1 = (r0 + B).min(r_hi);
            let mut c0 = c_lo;
            while c0 < c_hi {
                let c1 = (c0 + B).min(c_hi);
                for r in r0..r1 {
                    let s = &src[r * src_rs + c0..r * src_rs + c1];
                    for (c, v) in (c0..c1).zip(s.iter()) {
                        dst[c * rows + r] = *v;
                    }
                }
                c0 = c1;
            }
            r0 = r1;
        }
    };
    scalar(r16, rows, 0, cols);
    scalar(0, r16, c16, cols);
}

/// 4x4 blocks of the transpose (pure data movement); `rows` and `cols` are multiples of 4.
#[cfg(target_arch = "aarch64")]
unsafe fn transpose_blocks_neon(src: *const f32, rows: usize, cols: usize, src_rs: usize, dst: *mut f32, dst_rs: usize) {
    use core::arch::aarch64::*;
    let mut r0 = 0;
    while r0 < rows {
        let (s0, s1, s2, s3) = (src.add(r0 * src_rs), src.add((r0 + 1) * src_rs), src.add((r0 + 2) * src_rs), src.add((r0 + 3) * src_rs));
        let mut c0 = 0;
        while c0 < cols {
            let (v0, v1, v2, v3) = (vld1q_f32(s0.add(c0)), vld1q_f32(s1.add(c0)), vld1q_f32(s2.add(c0)), vld1q_f32(s3.add(c0)));
            let (t0, t1) = (vtrn1q_f32(v0, v1), vtrn2q_f32(v0, v1));
            let (t2, t3) = (vtrn1q_f32(v2, v3), vtrn2q_f32(v2, v3));
            vst1q_f32(dst.add(c0 * dst_rs + r0), vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
            vst1q_f32(dst.add((c0 + 1) * dst_rs + r0), vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
            vst1q_f32(dst.add((c0 + 2) * dst_rs + r0), vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
            vst1q_f32(dst.add((c0 + 3) * dst_rs + r0), vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
            c0 += 4;
        }
        r0 += 4;
    }
}

/// 16x16 blocks of the transpose with unpack / lane-shuffle networks (pure data movement).
/// `rows` and `cols` are multiples of 16; `dst` rows have length `dst_rs`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_blocks_avx512(src: *const f32, rows: usize, cols: usize, src_rs: usize, dst: *mut f32, dst_rs: usize) {
    use core::arch::x86_64::*;
    let mut r0 = 0;
    while r0 < rows {
        let mut c0 = 0;
        while c0 < cols {
            let v: [__m512; 16] = core::array::from_fn(|i| _mm512_loadu_ps(src.add((r0 + i) * src_rs + c0)));
            // 4x4 transposes inside the 128-bit lanes
            let mut a = [_mm512_setzero_ps(); 16];
            for i in 0..8 {
                a[2 * i] = _mm512_unpacklo_ps(v[2 * i], v[2 * i + 1]);
                a[2 * i + 1] = _mm512_unpackhi_ps(v[2 * i], v[2 * i + 1]);
            }
            let pd = |x: __m512| _mm512_castps_pd(x);
            let mut b = [_mm512_setzero_ps(); 16];
            for i in 0..4 {
                b[4 * i] = _mm512_castpd_ps(_mm512_unpacklo_pd(pd(a[4 * i]), pd(a[4 * i + 2])));
                b[4 * i + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(pd(a[4 * i]), pd(a[4 * i + 2])));
                b[4 * i + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(pd(a[4 * i + 1]), pd(a[4 * i + 3])));
                b[4 * i + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(pd(a[4 * i + 1]), pd(a[4 * i + 3])));
            }
            // b[4i + j] lane L = column 4L + j of rows 4i..4i+4; gather the four row groups per column
            for j in 0..4 {
                let c_lo_a = _mm512_shuffle_f32x4::<0x88>(b[j], b[4 + j]);
                let c_hi_a = _mm512_shuffle_f32x4::<0xdd>(b[j], b[4 + j]);
                let c_lo_b = _mm512_shuffle_f32x4::<0x88>(b[8 + j], b[12 + j]);
                let c_hi_b = _mm512_shuffle_f32x4::<0xdd>(b[8 + j], b[12 + j]);
                let col = |c: usize| dst.add((c0 + c) * dst_rs + r0);
                _mm512_storeu_ps(col(j), _mm512_shuffle_f32x4::<0x88>(c_lo_a, c_lo_b));
                _mm512_storeu_ps(col(8 + j), _mm512_shuffle_f32x4::<0xdd>(c_lo_a, c_lo_b));
                _mm512_storeu_ps(col(4 + j), _mm512_shuffle_f32x4::<0x88>(c_hi_a, c_hi_b));
                _mm512_storeu_ps(col(12 + j), _mm512_shuffle_f32x4::<0xdd>(c_hi_a, c_hi_b));
            }
            c0 += 16;
        }
        r0 += 16;
    }
}

/// Relative sinusoidal positional embeddings for length `t`: rows r = 0..2t-1 hold
/// position p = (t-1) - r, pe[p, 2i] = sin(p * w_i), pe[p, 2i+1] = cos(p * w_i),
/// w_i = exp(-2i * ln(10000) / d).
pub fn rel_pos_emb(t: usize, d: usize) -> Mat {
    let n = 2 * t - 1;
    let mut pe = Mat::zeros(n, d);
    let half = d / 2;
    let mut div = vec![0.0f32; half];
    for i in 0..half {
        div[i] = (-((2 * i) as f32) * (10000f32).ln() / d as f32).exp();
    }
    for r in 0..n {
        let p = (t as f32 - 1.0) - r as f32;
        let row = pe.row_mut(r);
        for i in 0..half {
            let a = p * div[i];
            row[2 * i] = a.sin();
            row[2 * i + 1] = a.cos();
        }
    }
    pe
}

pub struct ConvModule {
    pub norm: LayerNorm,
    pub pw1: Linear, // D -> 2D (GLU)
    /// depthwise kernel stored tap-major [K][D] with BatchNorm folded in, bias [D]
    pub dw_w: Vec<f32>,
    pub dw_b: Vec<f32>,
    pub kernel: usize,
    /// zero rows before the first frame ((kernel-1)/2 symmetric, kernel-1 causal); after the last
    /// frame the conv is padded with kernel - 1 - pad_lo rows
    pub pad_lo: usize,
    pub pw2: Linear, // D -> D
}

impl ConvModule {
    /// x += conv(x) for one chunk of a stream: the depthwise conv reads `hist` ([pad_lo, D], the
    /// post-GLU rows before this chunk) instead of zeros before its first row, and `hist` is left
    /// holding the chunk's last pad_lo rows. Needs the causal conv (nothing after the last frame).
    pub fn forward_add_stream(&self, x: &mut Mat, hist: &mut Vec<f32>) {
        debug_assert_eq!(self.pad_lo + 1, self.kernel, "streaming needs the causal depthwise conv");
        let h = self.norm.forward(x);
        let (t, d) = (h.rows, h.cols);
        let g = self.pw1.forward(&h); // [T, 2D]
        let mut a = Mat::uninit(t, d);
        for i in 0..t {
            let gr = g.row(i);
            glu_into(&gr[..d], &gr[d..], a.row_mut(i));
        }
        let pad = self.pad_lo;
        debug_assert_eq!(hist.len(), pad * d);
        // a_ext = hist ++ a: output row i reads a_ext rows i .. i + kernel
        let mut y = Mat::uninit(t, d);
        for i in 0..t {
            let yr = y.row_mut(i);
            yr.copy_from_slice(&self.dw_b);
            for tap in 0..self.kernel {
                let src = i + tap; // index into a_ext
                let ar: &[f32] = if src < pad { &hist[src * d..(src + 1) * d] } else { a.row(src - pad) };
                let wt = &self.dw_w[tap * d..(tap + 1) * d];
                for c in 0..d {
                    yr[c] += wt[c] * ar[c];
                }
            }
            silu_inplace(yr);
        }
        // the history: the last pad rows of a_ext
        let mut ext = std::mem::take(hist);
        ext.extend_from_slice(&a.data);
        let keep = ext.len() - pad * d;
        ext.drain(..keep);
        *hist = ext;
        self.pw2.forward_axpy_into(&y, 1.0, x);
    }

    pub fn forward(&self, x: &Mat) -> Mat {
        let y = self.pre_pw2(x);
        let _s = span("conv.pw2");
        self.pw2.forward(&y)
    }

    /// x += conv(x)
    pub fn forward_add(&self, x: &mut Mat) {
        let y = self.pre_pw2(x);
        let _s = span("conv.pw2");
        self.pw2.forward_axpy_into(&y, 1.0, x);
    }

    /// x += conv(x) for several utterances stacked in `x` (`segs` = (first row, T) of each): the
    /// pointwise convs see all rows at once, the depthwise conv is zero padded at every utterance
    /// boundary, so each row gets what `forward_add` gives it for its utterance alone.
    pub fn forward_add_segs(&self, x: &mut Mat, segs: &[(usize, usize)]) {
        let y = self.pre_pw2_segs(x, segs);
        let _s = span("conv.pw2");
        self.pw2.forward_axpy_into(&y, 1.0, x);
    }

    /// everything up to the second pointwise conv: silu(dw(glu(pw1(norm(x)))))
    fn pre_pw2(&self, x: &Mat) -> Mat {
        self.pre_pw2_segs(x, &[(0, x.rows)])
    }

    fn pre_pw2_segs(&self, x: &Mat, segs: &[(usize, usize)]) -> Mat {
        let h = { let _s = span("conv.norm"); self.norm.forward(x) };
        let t = h.rows;
        let d = h.cols;
        let g = { let _s = span("conv.pw1"); self.pw1.forward(&h) }; // [T, 2D]
        let _s_dw = span("conv.glu+dw");
        // GLU over channels: a * sigmoid(b)
        let mut a = Mat::uninit(t, d);
        let par = t >= 16 && crate::pool::threads() > 1;
        if par {
            let am = crate::pool::SharedMut::new(&mut a.data);
            crate::pool::run_chunks(t, 4, |r0, r1| {
                let ac = unsafe { am.slice(r0 * d, r1 * d) };
                for (i, ar) in ac.chunks_mut(d).enumerate() {
                    let gr = g.row(r0 + i);
                    glu_into(&gr[..d], &gr[d..], ar);
                }
            });
        } else {
            for i in 0..t {
                let gr = g.row(i);
                glu_into(&gr[..d], &gr[d..], a.row_mut(i));
            }
        }
        // depthwise conv over time, zero padded, then SiLU
        let k = self.kernel;
        let pad = self.pad_lo;
        let mut y = Mat::uninit(t, d);
        // rows [lo, hi) of the utterance that row i belongs to (the conv is zero padded outside)
        let bounds = |i: usize| -> (usize, usize) {
            if segs.len() == 1 {
                return (0, t);
            }
            let &(r0, tl) = segs.iter().find(|&&(r0, tl)| i >= r0 && i < r0 + tl).expect("row outside every segment");
            (r0, r0 + tl)
        };
        let dw_row = |i: usize, yr: &mut [f32]| {
            let (lo, hi) = bounds(i);
            yr.copy_from_slice(&self.dw_b);
            for tap in 0..k {
                let src = i as isize + tap as isize - pad as isize;
                if src < lo as isize || src as usize >= hi {
                    continue;
                }
                let ar = a.row(src as usize);
                let wt = &self.dw_w[tap * d..(tap + 1) * d];
                for c in 0..d {
                    yr[c] += wt[c] * ar[c];
                }
            }
            silu_inplace(yr);
        };
        if par {
            let ym = crate::pool::SharedMut::new(&mut y.data);
            crate::pool::run_chunks(t, 4, |r0, r1| {
                let yc = unsafe { ym.slice(r0 * d, r1 * d) };
                for (i, yr) in yc.chunks_mut(d).enumerate() {
                    dw_row(r0 + i, yr);
                }
            });
        } else {
            for (i, yr) in y.data.chunks_mut(d).enumerate() {
                dw_row(i, yr);
            }
        }
        drop(_s_dw);
        y
    }
}

pub struct ConformerLayer {
    pub ff1: FeedForward,
    pub attn: RelPosAttention,
    pub conv: ConvModule,
    pub ff2: FeedForward,
    pub norm_out: LayerNorm,
}

impl ConformerLayer {
    pub fn forward(&self, x: &mut Mat, pe: &Mat, cached: Option<(&[f32], &[f32], usize, usize)>) {
        self.forward_pf(x, pe, cached, None)
    }

    /// `next_ff1_lin1` = the first weight of the following layer, prefetched during this one
    pub fn forward_pf(&self, x: &mut Mat, pe: &Mat, cached: Option<(&[f32], &[f32], usize, usize)>, next_ff1_lin1: Option<&Linear>) {
        let pf = weight_prefetch();
        if pf {
            self.ff1.lin2.prefetch_weights();
            self.attn.qkv.prefetch_weights();
        }
        self.ff1.forward_add(x, 0.5);
        if pf {
            self.attn.out.prefetch_weights();
            self.conv.pw1.prefetch_weights();
        }
        self.attn.forward_add(x, pe, cached);
        if pf {
            self.conv.pw2.prefetch_weights();
            self.ff2.lin1.prefetch_weights();
        }
        self.conv.forward_add(x);
        if pf {
            self.ff2.lin2.prefetch_weights();
            if let Some(l) = next_ff1_lin1 {
                l.prefetch_weights();
            }
        }
        self.ff2.forward_add(x, 0.5);
        let _s = span("layer.norm_out");
        self.norm_out.forward_inplace(x);
    }
}

impl ConformerLayer {
    /// One layer over several utterances stacked in `x` (see `ConformerEncoder::forward_batch`).
    pub fn forward_segs<'a, F>(&self, x: &mut Mat, segs: &[(usize, usize)], cached: F)
    where
        F: Fn(usize) -> Option<(&'a [f32], &'a [f32], usize, usize)>,
    {
        self.ff1.forward_add(x, 0.5);
        self.attn.forward_add_segs(x, segs, cached);
        self.conv.forward_add_segs(x, segs);
        self.ff2.forward_add(x, 0.5);
        let _s = span("layer.norm_out");
        self.norm_out.forward_inplace(x);
    }
}

impl ConformerLayer {
    /// One chunk of a stream through the layer (see `ConformerEncoder::forward_stream`).
    pub fn forward_stream(&self, x: &mut Mat, cache: &mut LayerCache, p: &[f32]) {
        self.ff1.forward_add(x, 0.5);
        self.attn.forward_add_stream(x, cache, p);
        self.conv.forward_add_stream(x, &mut cache.conv);
        self.ff2.forward_add(x, 0.5);
        self.norm_out.forward_inplace(x);
    }
}

#[inline]
#[allow(dead_code)]
fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    for (yi, xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

pub struct ConformerEncoder {
    pub pre_encode: DwStridingSubsampling,
    pub layers: Vec<ConformerLayer>,
    pub d_model: usize,
    pub xscale: f32,
    /// per layer, `pos.forward(rel_pos_emb(POS_CACHE_T, d))`: rows for positions
    /// POS_CACHE_T-1 ..= -(POS_CACHE_T-1); an utterance of T frames uses the middle 2T-1 rows
    pub pos_cache: Vec<Mat>,
    /// the same, transposed: [d][2*POS_CACHE_T-1] per layer (what the attention band GEMM reads)
    pub pos_t_cache: Vec<Vec<f32>>,
    /// streaming checkpoints: frames of attention left context kept per layer (NeMo
    /// `last_channel_cache_size`, = att_context_size[0]); 0 = not a streaming checkpoint
    pub cache_frames: usize,
}

/// `TYPHOON_WPF=1`: prefetch the next GEMM's packed weights into L2 while the current op runs
pub fn weight_prefetch() -> bool {
    use std::sync::OnceLock;
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_WPF").is_ok())
}

/// longest utterance (encoder frames = 80 ms) whose positional projections are precomputed: 80 s
pub const POS_CACHE_T: usize = 1000;
/// row stride of the transposed cache: 2*POS_CACHE_T-1 = 1999 rounded up to 2016 (+ 16 to stay
/// clear of 4 KB multiples: 2016 * 4 = 8064 B)
pub const POS_T_STRIDE: usize = 2016 + 16;

impl ConformerEncoder {
    /// Precompute every layer's positional projection for utterances up to POS_CACHE_T frames
    /// (the same GEMM kernel as at run time, so the cached rows are bit-identical).
    pub fn build_pos_cache(&mut self) {
        let pe = rel_pos_emb(POS_CACHE_T, self.d_model);
        let r = 2 * POS_CACHE_T - 1;
        let d = self.d_model;
        self.pos_cache = self.layers.iter().map(|l| l.attn.pos.forward(&pe)).collect();
        // A transposed copy was neutral at best (strided B rows in the band GEMM), so the
        // small per-utterance transpose stays and this cache is left empty.
        let _ = (r, d);
        self.pos_t_cache = Vec::new();
    }

    fn cached_pos(&self, layer: usize, t: usize) -> Option<(&[f32], &[f32], usize, usize)> {
        if t > POS_CACHE_T || self.pos_cache.len() != self.layers.len() {
            return None;
        }
        let off = POS_CACHE_T - t;
        let d = self.d_model;
        let pt: &[f32] = self.pos_t_cache.get(layer).map_or(&[], |v| v.as_slice());
        Some((&self.pos_cache[layer].data[off * d..(off + 2 * t - 1) * d], pt, POS_T_STRIDE, off))
    }

    /// feats [T, 80] -> encoder output [T', d_model]
    pub fn forward(&self, feats: &Mat) -> Mat {
        let mut x = { let _s = span("pre_encode"); self.pre_encode.forward(feats) };
        if self.xscale != 1.0 {
            for v in x.data.iter_mut() {
                *v *= self.xscale;
            }
        }
        let t = x.rows;
        // the sinusoid table is only needed when a layer has no cached projection
        let pe = if self.cached_pos(0, t).is_some() { Mat::zeros(0, self.d_model) } else { let _s = span("att.pe"); rel_pos_emb(t, self.d_model) };
        if weight_prefetch() {
            self.layers[0].ff1.lin1.prefetch_weights();
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let next = self.layers.get(i + 1).map(|l| &l.ff1.lin1);
            layer.forward_pf(&mut x, &pe, self.cached_pos(i, t), next);
        }
        x
    }

    /// Several utterances through the layers together: their frames are stacked into one matrix,
    /// so every linear (feed-forward, q/k/v, attention output, pointwise convs) is one product over
    /// all of them and each weight is read once for the whole batch instead of once per utterance -
    /// the engine is bound by that read. Subsampling, the attention heads and the
    /// depthwise convs stay per utterance. Every output row is bit-identical to `forward` on the
    /// utterance alone: a row of a product does not depend on the other rows.
    pub fn forward_batch(&self, feats: &[&Mat]) -> Vec<Mat> {
        if feats.len() <= 1 {
            return feats.iter().map(|f| self.forward(f)).collect();
        }
        let d = self.d_model;
        let pres: Vec<Mat> = feats.iter().map(|f| { let _s = span("pre_encode"); self.pre_encode.forward(f) }).collect();
        let rows: usize = pres.iter().map(|p| p.rows).sum();
        let mut segs = Vec::with_capacity(pres.len());
        let mut data: Vec<f32> = Vec::with_capacity(rows * d);
        for pre in &pres {
            segs.push((data.len() / d, pre.rows));
            data.extend_from_slice(&pre.data);
        }
        drop(pres);
        if self.xscale != 1.0 {
            for v in data.iter_mut() {
                *v *= self.xscale;
            }
        }
        let mut x = Mat::from_vec(rows, d, data);
        for (i, layer) in self.layers.iter().enumerate() {
            layer.forward_segs(&mut x, &segs, |t| self.cached_pos(i, t));
        }
        segs.iter().map(|&(r0, t)| Mat::from_vec(t, d, x.data[r0 * d..(r0 + t) * d].to_vec())).collect()
    }

    /// Fresh per-layer caches for one stream.
    pub fn new_caches(&self) -> Vec<LayerCache> {
        self.layers.iter().map(|l| LayerCache { k: Vec::new(), v: Vec::new(), cap: self.cache_frames, conv: vec![0.0; l.conv.pad_lo * self.d_model] }).collect()
    }

    /// One step of a stream: `feats` = the pre-encode cache frames (the last frames of the
    /// previous chunk, as many as the subsampling needs) followed by the chunk's frames; the
    /// first `drop` subsampled rows (those the cache frames produce) are discarded. Returns the
    /// chunk's encoder frames and advances `caches`.
    pub fn forward_stream(&self, feats: &Mat, drop: usize, caches: &mut [LayerCache]) -> Mat {
        let pre = self.pre_encode.forward(feats);
        let d = self.d_model;
        assert!(pre.rows >= drop, "chunk too short: {} subsampled rows, {} to drop", pre.rows, drop);
        let m = pre.rows - drop;
        let mut x = Mat::from_vec(m, d, pre.data[drop * d..].to_vec());
        if self.xscale != 1.0 {
            for v in x.data.iter_mut() {
                *v *= self.xscale;
            }
        }
        if m == 0 {
            return x;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let n_k = caches[i].k.len() / d + m;
            let p_own;
            let p: &[f32] = match self.cached_pos(i, n_k) {
                Some((pc, _, _, _)) => pc,
                None => {
                    p_own = layer.attn.pos.forward(&rel_pos_emb(n_k, d));
                    &p_own.data
                }
            };
            layer.forward_stream(&mut x, &mut caches[i], p);
        }
        x
    }

    /// Same as `forward` but returns the intermediate tensors used by the verification tool.
    pub fn forward_debug(&self, feats: &Mat, n_layers: usize) -> (Mat, Mat, Mat) {
        let pre = self.pre_encode.forward(feats);
        let mut x = pre.clone();
        for v in x.data.iter_mut() {
            *v *= self.xscale;
        }
        let scaled = x.clone();
        let t = x.rows;
        let pe = rel_pos_emb(t, self.d_model);
        for (i, layer) in self.layers.iter().enumerate().take(n_layers) {
            layer.forward(&mut x, &pe, self.cached_pos(i, t));
        }
        (pre, scaled, x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_matches_scalar() {
        for &(rows, cols, rs) in &[(55usize, 256usize, 768usize), (109, 256, 256), (16, 16, 16), (7, 5, 9), (33, 48, 50), (64, 512, 1536)] {
            let src: Vec<f32> = (0..(rows - 1) * rs + cols).map(|i| i as f32 * 0.5 - 3.0).collect();
            let mut dst = vec![f32::NAN; rows * cols];
            transpose_into(&src, rows, cols, rs, &mut dst);
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(dst[c * rows + r].to_bits(), src[r * rs + c].to_bits(), "{rows}x{cols} at ({r},{c})");
                }
            }
        }
    }
}
