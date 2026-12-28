//! `dw_striding` 8x convolutional subsampling (NeMo ConvSubsampling):
//!   Conv2d(1->C, 3x3, s2, p1) + ReLU
//!   [DWConv2d(C, 3x3, s2, p1) + PWConv2d(C->C, 1x1) + ReLU] x 2
//!   flatten (C x F') -> Linear(C*F' -> d_model)
//!
//! A cache-aware streaming checkpoint (`causal_downsampling`) uses NeMo's CausalConv2D instead:
//! the same convs with zero padding 2 before and 1 after on both axes (kernel - 1 and stride - 1),
//! so an output frame only reads input frames up to its own position (and 80 mel bins give 11
//! frequency rows instead of 10). `pad_t` / `pad_f` hold (before, after) per axis.
//!
//! Activations are kept channels-last, i.e. [T, F, C], so the depthwise taps are contiguous
//! across channels and the pointwise convs are plain GEMMs over T*F positions.

use crate::profile::span;
use crate::tensor::{Linear, Mat};

pub struct DwStridingSubsampling {
    pub channels: usize,
    pub feat_in: usize,
    pub d_model: usize,
    /// zero padding (before, after) over time and over frequency of every conv
    pub pad_t: (usize, usize),
    pub pad_f: (usize, usize),
    /// conv.0 bias lives in this Linear (kept for shape checks); weights are used tap-major below
    conv0: Linear,
    /// conv.0 weight tap-major [9][C]
    conv0_t: Vec<f32>,
    /// depthwise weights tap-major [9][C] + bias [C], pointwise Linear(C->C), for the two stages
    dw_w: [Vec<f32>; 2],
    dw_b: [Vec<f32>; 2],
    pw: [Linear; 2],
    /// Linear(C*F3 -> d_model)
    out: Linear,
}

/// im2col width for the first conv: 9 real taps padded to an AMX-friendly 32
pub const CONV0_K: usize = 32;

thread_local! {
    static RING: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    static SV: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Output time rows per band of the fused depthwise + pointwise stages. A band is one pointwise
/// GEMM over `rows * f` positions: with a thread pool the bands are the parallel tasks, so they
/// stay small (>= 32 positions); single-threaded a band is the smallest whole number of 32-row
/// tile blocks (no zero-padded tile rows), at most 16 time rows so it stays L2-sized.
fn band_rows(f: usize, parallel: bool) -> usize {
    if parallel {
        return (32usize).div_ceil(f).max(1);
    }
    let (mut a, mut b) = (f.max(1), 32usize);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    (32 / a).clamp(1, 16)
}

#[inline]
pub fn conv_out_len(len: usize) -> usize {
    // kernel 3, stride 2, padding 1: floor((len + 2 - 3) / 2) + 1
    (len + 2 - 3) / 2 + 1
}

/// kernel 3, stride 2 with `pads` zeros in total around the input
#[inline]
pub fn conv_out_len_p(len: usize, pads: usize) -> usize {
    (len + pads - 3) / 2 + 1
}

impl DwStridingSubsampling {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        channels: usize,
        feat_in: usize,
        d_model: usize,
        conv0_w: Vec<f32>,
        conv0_b: Vec<f32>,
        dw_w: [Vec<f32>; 2],
        dw_b: [Vec<f32>; 2],
        pw: [Linear; 2],
        out: Linear,
        causal: bool,
    ) -> Self {
        let (pad_t, pad_f) = if causal { ((2, 1), (2, 1)) } else { ((1, 1), (1, 1)) };
        assert_eq!(conv0_w.len(), channels * 9);
        assert_eq!(conv0_b.len(), channels);
        let mut dw_t: [Vec<f32>; 2] = [vec![0.0; channels * 9], vec![0.0; channels * 9]];
        for i in 0..2 {
            assert_eq!(dw_w[i].len(), channels * 9);
            assert_eq!(dw_b[i].len(), channels);
            assert_eq!(pw[i].in_f, channels);
            assert_eq!(pw[i].out_f, channels);
            for ch in 0..channels {
                for tap in 0..9 {
                    dw_t[i][tap * channels + ch] = dw_w[i][ch * 9 + tap];
                }
            }
        }
        let pf = pad_f.0 + pad_f.1;
        let f3 = conv_out_len_p(conv_out_len_p(conv_out_len_p(feat_in, pf), pf), pf);
        assert_eq!(out.in_f, channels * f3, "subsampling out-proj input dim");
        assert_eq!(out.out_f, d_model);
        // conv0 weight [C][9] -> Linear [C][32] (taps 9..32 are zero)
        let mut w32 = vec![0.0f32; channels * CONV0_K];
        for ch in 0..channels {
            w32[ch * CONV0_K..ch * CONV0_K + 9].copy_from_slice(&conv0_w[ch * 9..(ch + 1) * 9]);
        }
        let mut conv0_t = vec![0.0f32; 9 * channels];
        for ch in 0..channels {
            for tap in 0..9 {
                conv0_t[tap * channels + ch] = conv0_w[ch * 9 + tap];
            }
        }
        let conv0 = Linear::new(channels, CONV0_K, w32, Some(conv0_b));
        DwStridingSubsampling { channels, feat_in, d_model, pad_t, pad_f, conv0, conv0_t, dw_w: dw_t, dw_b, pw, out }
    }

    /// Frequency rows after the three stride-2 convs (10 for 80 mel bins, 11 when causal).
    pub fn freq_out(feat_in: usize, causal: bool) -> usize {
        let pf = if causal { 3 } else { 2 };
        conv_out_len_p(conv_out_len_p(conv_out_len_p(feat_in, pf), pf), pf)
    }

    #[inline]
    fn len_t(&self, len: usize) -> usize {
        conv_out_len_p(len, self.pad_t.0 + self.pad_t.1)
    }

    #[inline]
    fn len_f(&self, len: usize) -> usize {
        conv_out_len_p(len, self.pad_f.0 + self.pad_f.1)
    }

    /// Pack the conv / projection weights for AMX; returns how many were packed.
    pub fn enable_amx(&mut self) -> usize {
        let mut n = 0;
        for l in self.pw.iter_mut() {
            n += l.enable_amx() as usize;
        }
        n += self.out.enable_amx() as usize;
        n
    }

    /// The pointwise projections and the output projection in 8 bits (`TYPHOON_PRECISION=int8`).
    pub fn enable_int8(&mut self) -> usize {
        let mut n = 0;
        for l in self.pw.iter_mut() {
            n += l.enable_int8() as usize;
        }
        n += self.out.enable_int8() as usize;
        n
    }

    /// Apple Silicon: switch the pointwise convs and the output projection to the Accelerate layout.
    pub fn enable_accelerate(&mut self) -> usize {
        let mut n = 0;
        for l in self.pw.iter_mut() {
            n += l.enable_accelerate(false) as usize; // 256 KB, used once per band
        }
        n += self.out.enable_accelerate(true) as usize;
        n
    }

    pub fn out_len(&self, t: usize) -> usize {
        self.len_t(self.len_t(self.len_t(t)))
    }

    /// feats: [T, feat_in] -> [T3, d_model]
    pub fn forward(&self, feats: &Mat) -> Mat {
        assert_eq!(feats.cols, self.feat_in);
        let c = self.channels;
        let (t0, f0) = (feats.rows, feats.cols);
        let (t1, f1) = (self.len_t(t0), self.len_f(f0));
        // an output position (t, f) reads input rows 2t + dt - plt, columns 2f + df - plf (zero
        // outside the input)
        let (plt, plf) = (self.pad_t.0 as isize, self.pad_f.0 as isize);

        // ---- stage 0: full conv 1 -> C as a rank-9 update: for every output position the
        // 9 input taps are scalars broadcast against the [9][C] tap-major kernel (channels-last),
        // ReLU fused. Each output time row is independent (parallel over rows).
        let _s0 = span("pre.conv0");
        let bias = self.conv0.b.as_deref().unwrap_or(&[]);
        let par = crate::pool::threads() > 1 && t1 >= 32;
        let conv0_time_row = |t: usize, xrows: &mut [f32]| {
            // the 9 input taps of every output position as scalars (0 outside the padded input:
            // adding 0·w keeps the sums bit-identical to skipping the tap)
            SV.with(|cell| {
                let mut sv = cell.borrow_mut();
                sv.clear();
                sv.resize(f1 * 9, 0.0);
                for dt in 0..3 {
                    let it = (2 * t + dt) as isize - plt;
                    if it < 0 || it as usize >= t0 {
                        continue;
                    }
                    let irow = &feats.data[it as usize * f0..(it as usize + 1) * f0];
                    for f in 0..f1 {
                        for df in 0..3 {
                            let jf = (2 * f + df) as isize - plf;
                            if jf >= 0 && (jf as usize) < f0 {
                                sv[f * 9 + dt * 3 + df] = irow[jf as usize];
                            }
                        }
                    }
                }
                conv0_row(&sv, f1, &self.conv0_t, bias, c, xrows);
            })
        };
        // Stage 0 fused with stage 1 per band of stage-1 output time rows: the conv0 rows the band
        // needs (2R+1 for R output rows) are produced into a per-task ring, the depthwise conv
        // writes the band's rows into a small buffer, and the band goes straight into the
        // pointwise GEMM while still in L1/L2 (no 10 MB conv0 intermediate, no 2.4 MB dw
        // intermediate). Rows shared by neighbouring bands are recomputed (cheap).
        let (t2, f2) = (self.len_t(t1), self.len_f(f1));
        let mut x1 = Mat::uninit(t2 * f2, c);
        let (w1, b1) = (&self.dw_w[0], &self.dw_b[0]);
        let rows_per_band = band_rows(f2, par);
        let n_bands = t2.div_ceil(rows_per_band);
        let xm1 = crate::pool::SharedMut::new(&mut x1.data);
        let band = |bi: usize, ring: &mut Vec<f32>| {
            let ta = bi * rows_per_band;
            let tb = ((bi + 1) * rows_per_band).min(t2);
            // conv0 rows 2*ta-plt ..= 2*(tb-1)+2-plt (index r - r_lo in the ring)
            let r_lo = 2 * ta as isize - plt;
            let r_hi = 2 * (tb - 1) as isize + 2 - plt; // inclusive
            let n_ring = (r_hi - r_lo + 1) as usize;
            ring.resize(n_ring * f1 * c, 0.0);
            let mut valid = vec![false; n_ring];
            let _sc = span("pre.c0");
            for (ri, r) in (r_lo..=r_hi).enumerate() {
                if r < 0 || r as usize >= t1 {
                    continue;
                }
                conv0_time_row(r as usize, &mut ring[ri * f1 * c..(ri + 1) * f1 * c]);
                valid[ri] = true;
            }
            drop(_sc);
            let _sd = span("pre.dw1");
            let mut y = Mat::uninit((tb - ta) * f2, c);
            let mut taps: [(usize, usize); 9] = [(0, 0); 9];
            for t in ta..tb {
                for f in 0..f2 {
                    let mut nt = 0;
                    for dt in 0..3 {
                        let r = (2 * t + dt) as isize - plt;
                        let ri = (r - r_lo) as usize;
                        if !valid[ri] {
                            continue;
                        }
                        for df in 0..3 {
                            let jf = (2 * f + df) as isize - plf;
                            if jf < 0 || jf as usize >= f1 {
                                continue;
                            }
                            taps[nt] = (ri * f1 + jf as usize, dt * 3 + df);
                            nt += 1;
                        }
                    }
                    let yi = (t - ta) * f2 + f;
                    dw_position(&taps[..nt], ring, w1, b1, c, y.row_mut(yi));
                }
            }
            drop(_sd);
            let _sp = span("pre.pw1");
            let dst = unsafe { xm1.slice(ta * f2 * c, tb * f2 * c) };
            self.pw[0].forward_act_slice(&y, crate::amx::Act::Relu, dst);
        };
        if par && n_bands > 1 {
            crate::pool::run(n_bands, |bi| RING.with(|r| band(bi, &mut r.borrow_mut())));
        } else {
            let mut ring = Vec::new();
            for bi in 0..n_bands {
                band(bi, &mut ring);
            }
        }
        drop(_s0);
        let mut x = x1;
        let (mut tc, mut fc) = (t2, f2);

        // ---- stage 2: depthwise 3x3 s2 + pointwise + ReLU, fused per band of output time rows so
        // the depthwise output feeds the pointwise GEMM while it is still in L1/L2
        for s in 1..2 {
            let _s1 = span("pre.stage2");
            let (tn, fn_) = (self.len_t(tc), self.len_f(fc));
            let w = &self.dw_w[s];
            let b = &self.dw_b[s];
            let xr = &x;
            let mut out = Mat::uninit(tn * fn_, c);
            let om = crate::pool::SharedMut::new(&mut out.data);
            let rows_per_band = band_rows(fn_, par);
            let n_bands = tn.div_ceil(rows_per_band);
            let band = |bi: usize| {
                let t0 = bi * rows_per_band;
                let t1 = ((bi + 1) * rows_per_band).min(tn);
                let mut y = Mat::uninit((t1 - t0) * fn_, c);
                let mut taps: [(usize, usize); 9] = [(0, 0); 9];
                for t in t0..t1 {
                    for f in 0..fn_ {
                        let mut nt = 0;
                        for dt in 0..3 {
                            let it = (2 * t + dt) as isize - plt;
                            if it < 0 || it as usize >= tc {
                                continue;
                            }
                            for df in 0..3 {
                                let jf = (2 * f + df) as isize - plf;
                                if jf < 0 || jf as usize >= fc {
                                    continue;
                                }
                                taps[nt] = (it as usize * fc + jf as usize, dt * 3 + df);
                                nt += 1;
                            }
                        }
                        let yi = (t - t0) * fn_ + f;
                        dw_position(&taps[..nt], &xr.data, w, b, c, y.row_mut(yi));
                    }
                }
                let dst = unsafe { om.slice(t0 * fn_ * c, t1 * fn_ * c) };
                self.pw[s].forward_act_slice(&y, crate::amx::Act::Relu, dst);
            };
            if par && n_bands > 1 {
                crate::pool::run(n_bands, band);
            } else {
                for bi in 0..n_bands {
                    band(bi);
                }
            }
            x = out;
            tc = tn;
            fc = fn_;
        }

        // ---- flatten to [T3, C*F3] with index c*F3 + f (NeMo: transpose(1,2).reshape)
        let _s3 = span("pre.out");
        let mut flat = Mat::uninit(tc, c * fc);
        let fm = crate::pool::SharedMut::new(&mut flat.data);
        let xr = &x;
        crate::pool::run_chunks(tc, 4, |t0, t1| {
            for t in t0..t1 {
                let orow = unsafe { fm.slice(t * c * fc, (t + 1) * c * fc) };
                for f in 0..fc {
                    let irow = xr.row(t * fc + f);
                    for ch in 0..c {
                        orow[ch * fc + f] = irow[ch];
                    }
                }
            }
        });
        self.out.forward(&flat)
    }
}

/// One conv0 output time row: out[f][c] = relu(bias[c] + Σ_tap sv[f][tap] · w[tap][c]) for
/// f in 0..n_pos. Channel chunks of 16 are the outer loop so the nine tap weight vectors stay in
/// registers across all positions (the previous kernel reloaded them 9x per position).
#[inline]
fn conv0_row(sv: &[f32], n_pos: usize, w: &[f32], bias: &[f32], c: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if c % 16 == 0 && crate::fastmath::has_avx512() {
            unsafe { conv0_row_avx512(sv, n_pos, w, bias, c, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if c % 4 == 0 {
        unsafe { conv0_row_neon(sv, n_pos, w, bias, c, out) };
        return;
    }
    for f in 0..n_pos {
        let o = &mut out[f * c..(f + 1) * c];
        o.copy_from_slice(bias);
        for tap in 0..9 {
            let s = sv[f * 9 + tap];
            let wt = &w[tap * c..(tap + 1) * c];
            for ch in 0..c {
                o[ch] += s * wt[ch];
            }
        }
        for v in o.iter_mut() {
            *v = v.max(0.0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn conv0_row_avx512(sv: &[f32], n_pos: usize, w: &[f32], bias: &[f32], c: usize, out: &mut [f32]) {
    use core::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let mut ch = 0;
    while ch < c {
        let wv: [__m512; 9] = core::array::from_fn(|tap| _mm512_loadu_ps(w.as_ptr().add(tap * c + ch)));
        let bv = _mm512_loadu_ps(bias.as_ptr().add(ch));
        for f in 0..n_pos {
            let s = sv.as_ptr().add(f * 9);
            let mut acc = bv;
            for tap in 0..9 {
                acc = _mm512_fmadd_ps(_mm512_set1_ps(*s.add(tap)), wv[tap], acc);
            }
            _mm512_storeu_ps(out.as_mut_ptr().add(f * c + ch), _mm512_max_ps(acc, zero));
        }
        ch += 16;
    }
}

/// out[c] = relu(bias[c] + Σ_taps sv · w[tap][c]) for one conv0 output position.
#[inline]
#[allow(dead_code)]
fn conv0_position(taps: &[(f32, usize)], w: &[f32], bias: &[f32], c: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if c % 16 == 0 && crate::fastmath::has_avx512() {
            unsafe { conv0_position_avx512(taps, w, bias, c, out) };
            return;
        }
    }
    out.copy_from_slice(bias);
    for &(sv, tap) in taps {
        let wt = &w[tap * c..(tap + 1) * c];
        for ch in 0..c {
            out[ch] += sv * wt[ch];
        }
    }
    for v in out.iter_mut() {
        *v = v.max(0.0);
    }
}

/// out[c] = bias[c] + Σ_taps x[row][c] · w[tap][c] for one depthwise output position.
#[inline]
fn dw_position(taps: &[(usize, usize)], x: &[f32], w: &[f32], bias: &[f32], c: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if c % 16 == 0 && crate::fastmath::has_avx512() {
            unsafe { dw_position_avx512(taps, x, w, bias, c, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if c % 4 == 0 {
        unsafe { dw_position_neon(taps, x, w, bias, c, out) };
        return;
    }
    out.copy_from_slice(bias);
    for &(row, tap) in taps {
        let irow = &x[row * c..(row + 1) * c];
        let wt = &w[tap * c..(tap + 1) * c];
        for ch in 0..c {
            out[ch] += wt[ch] * irow[ch];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn conv0_position_avx512(taps: &[(f32, usize)], w: &[f32], bias: &[f32], c: usize, out: &mut [f32]) {
    use core::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let mut ch = 0;
    while ch < c {
        let mut acc = _mm512_loadu_ps(bias.as_ptr().add(ch));
        for &(sv, tap) in taps {
            let wv = _mm512_loadu_ps(w.as_ptr().add(tap * c + ch));
            acc = _mm512_fmadd_ps(_mm512_set1_ps(sv), wv, acc);
        }
        _mm512_storeu_ps(out.as_mut_ptr().add(ch), _mm512_max_ps(acc, zero));
        ch += 16;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dw_position_avx512(taps: &[(usize, usize)], x: &[f32], w: &[f32], bias: &[f32], c: usize, out: &mut [f32]) {
    use core::arch::x86_64::*;
    let mut ch = 0;
    while ch < c {
        let mut acc = _mm512_loadu_ps(bias.as_ptr().add(ch));
        for &(row, tap) in taps {
            let xv = _mm512_loadu_ps(x.as_ptr().add(row * c + ch));
            let wv = _mm512_loadu_ps(w.as_ptr().add(tap * c + ch));
            acc = _mm512_fmadd_ps(xv, wv, acc);
        }
        _mm512_storeu_ps(out.as_mut_ptr().add(ch), acc);
        ch += 16;
    }
}

/// NEON `conv0_row`: channel chunks of 8 are the outer loop so the 18 tap weight vectors stay in
/// registers across all positions; fused multiply-adds in tap order, like the AVX-512 kernel.
#[cfg(target_arch = "aarch64")]
unsafe fn conv0_row_neon(sv: &[f32], n_pos: usize, w: &[f32], bias: &[f32], c: usize, out: &mut [f32]) {
    use core::arch::aarch64::*;
    let zero = vdupq_n_f32(0.0);
    let mut ch = 0;
    while ch + 8 <= c {
        let wa: [float32x4_t; 9] = core::array::from_fn(|tap| vld1q_f32(w.as_ptr().add(tap * c + ch)));
        let wb: [float32x4_t; 9] = core::array::from_fn(|tap| vld1q_f32(w.as_ptr().add(tap * c + ch + 4)));
        let (ba, bb) = (vld1q_f32(bias.as_ptr().add(ch)), vld1q_f32(bias.as_ptr().add(ch + 4)));
        for f in 0..n_pos {
            let s = sv.as_ptr().add(f * 9);
            let (mut a0, mut a1) = (ba, bb);
            for tap in 0..9 {
                let x = vld1q_dup_f32(s.add(tap));
                a0 = vfmaq_f32(a0, x, wa[tap]);
                a1 = vfmaq_f32(a1, x, wb[tap]);
            }
            vst1q_f32(out.as_mut_ptr().add(f * c + ch), vmaxq_f32(a0, zero));
            vst1q_f32(out.as_mut_ptr().add(f * c + ch + 4), vmaxq_f32(a1, zero));
        }
        ch += 8;
    }
    while ch < c {
        let wa: [float32x4_t; 9] = core::array::from_fn(|tap| vld1q_f32(w.as_ptr().add(tap * c + ch)));
        let ba = vld1q_f32(bias.as_ptr().add(ch));
        for f in 0..n_pos {
            let s = sv.as_ptr().add(f * 9);
            let mut a0 = ba;
            for tap in 0..9 {
                a0 = vfmaq_f32(a0, vld1q_dup_f32(s.add(tap)), wa[tap]);
            }
            vst1q_f32(out.as_mut_ptr().add(f * c + ch), vmaxq_f32(a0, zero));
        }
        ch += 4;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dw_position_neon(taps: &[(usize, usize)], x: &[f32], w: &[f32], bias: &[f32], c: usize, out: &mut [f32]) {
    use core::arch::aarch64::*;
    let mut ch = 0;
    while ch < c {
        let mut acc = vld1q_f32(bias.as_ptr().add(ch));
        for &(row, tap) in taps {
            let xv = vld1q_f32(x.as_ptr().add(row * c + ch));
            let wv = vld1q_f32(w.as_ptr().add(tap * c + ch));
            acc = vfmaq_f32(acc, xv, wv);
        }
        vst1q_f32(out.as_mut_ptr().add(ch), acc);
        ch += 4;
    }
}
