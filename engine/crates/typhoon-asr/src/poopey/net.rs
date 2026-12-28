//! The network of a PoopeyASR checkpoint (Paxa PoopeyASR, arXiv 2612.05198), written from the
//! model's reference code: a frame encoder at 50 frames a second, a classifier that says where a
//! syllable ends, one vector per syllable pooled from its frames, a larger encoder over the
//! syllables, and a small decoder that writes each syllable's characters at a few places (CTC).
//!
//! Every block is the same pre-norm Transformer block: LayerNorm, one linear for queries, keys
//! and values, plain scaled dot-product attention (no relative positions: position comes from a
//! grouped convolution added once before the blocks), an output linear, LayerNorm, and a
//! feed-forward pair with GELU. The linear layers are the engine's `Linear`, so they take the
//! AMX bf16 kernel where the CPU has one.

use crate::sgemm::gemm_bk;
use crate::tensor::{LayerNorm, Linear, Mat};
use crate::weights::Weights;
use anyhow::{anyhow, Result};

use super::PoopeyCfg;

/// mel bins after the two frequency strides of the front end (128 -> 64 -> 32)
const F1: usize = 64;
const F2: usize = 32;
/// channels of the two front-end convolutions
const CH: usize = 32;
/// rows of queries one attention task works on (a whole number of the product kernel's row blocks)
const ROW_BLOCK: usize = 24;

// ---------------------------------------------------------------- GELU

/// exp(x) for x <= 0: range reduction and a degree-6 polynomial (relative error about 2e-7)
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    let x = x.max(-87.0);
    let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
    let r = x - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_889)))));
    p * f32::from_bits(((n as i32 + 127) as u32) << 23)
}

/// GELU with the error function (PyTorch's default), erf by Abramowitz and Stegun 7.1.26
/// (absolute error below 1.5e-7).
#[inline(always)]
fn gelu1(x: f32) -> f32 {
    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t * (0.254_829_6 + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    let erf = 1.0 - poly * exp_neg(-z * z);
    let erf = if x < 0.0 { -erf } else { erf };
    0.5 * x * (1.0 + erf)
}

/// GELU over 16 or 8 values at a time: the operations of `gelu1` in the same order (no fused
/// multiply-add), so every lane has the bits the scalar code gives.
#[cfg(target_arch = "x86_64")]
mod simd {
    use core::arch::x86_64::*;

    macro_rules! gelu_body {
        ($v:ty, $set1:ident, $mul:ident, $add:ident, $sub:ident, $div:ident, $max:ident, $floor:ident, $pow2:expr, $abs:expr, $neg_where_negative:expr, $x:ident) => {{
            let x = $x;
            let z = $mul($abs(x), $set1(std::f32::consts::FRAC_1_SQRT_2));
            let t = $div($set1(1.0), $add($set1(1.0), $mul($set1(0.327_591_1), z)));
            let mut poly = $add($set1(-1.453_152_1), $mul(t, $set1(1.061_405_4)));
            poly = $add($set1(1.421_413_8), $mul(t, poly));
            poly = $add($set1(-0.284_496_72), $mul(t, poly));
            poly = $add($set1(0.254_829_6), $mul(t, poly));
            poly = $mul(t, poly);
            // exp(-z * z)
            let e = {
                let v = $max($sub($set1(0.0), $mul(z, z)), $set1(-87.0));
                let n = $floor($add($mul(v, $set1(std::f32::consts::LOG2_E)), $set1(0.5)));
                let r = $sub($sub(v, $mul(n, $set1(0.693_359_4))), $mul(n, $set1(-2.121_944_4e-4)));
                let mut p = $add($set1(0.008_333_334), $mul(r, $set1(0.001_388_889)));
                p = $add($set1(0.041_666_668), $mul(r, p));
                p = $add($set1(0.166_666_67), $mul(r, p));
                p = $add($set1(0.5), $mul(r, p));
                p = $add($set1(1.0), $mul(r, p));
                p = $add($set1(1.0), $mul(r, p));
                $mul(p, $pow2(n))
            };
            let erf = $neg_where_negative(x, $sub($set1(1.0), $mul(poly, e)));
            $mul($mul($set1(0.5), x), $add($set1(1.0), erf))
        }};
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn gelu_avx512(x: &mut [f32]) {
        #[inline(always)]
        unsafe fn pow2(n: __m512) -> __m512 {
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23))
        }
        #[inline(always)]
        unsafe fn abs(x: __m512) -> __m512 {
            _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(x), _mm512_set1_epi32(0x7fff_ffff)))
        }
        #[inline(always)]
        unsafe fn neg_where_negative(x: __m512, v: __m512) -> __m512 {
            let neg = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ);
            _mm512_mask_sub_ps(v, neg, _mm512_setzero_ps(), v)
        }
        #[inline(always)]
        unsafe fn floor(x: __m512) -> __m512 {
            _mm512_roundscale_ps(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)
        }
        let n = x.len() / 16 * 16;
        let p = x.as_mut_ptr();
        let mut i = 0;
        while i < n {
            let v = _mm512_loadu_ps(p.add(i));
            let y = gelu_body!(__m512, _mm512_set1_ps, _mm512_mul_ps, _mm512_add_ps, _mm512_sub_ps, _mm512_div_ps, _mm512_max_ps, floor, pow2, abs, neg_where_negative, v);
            _mm512_storeu_ps(p.add(i), y);
            i += 16;
        }
        for v in x[n..].iter_mut() {
            *v = super::gelu1(*v);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn gelu_avx2(x: &mut [f32]) {
        #[inline(always)]
        unsafe fn pow2(n: __m256) -> __m256 {
            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23))
        }
        #[inline(always)]
        unsafe fn abs(x: __m256) -> __m256 {
            _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff)))
        }
        #[inline(always)]
        unsafe fn neg_where_negative(x: __m256, v: __m256) -> __m256 {
            let neg = _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ);
            _mm256_blendv_ps(v, _mm256_sub_ps(_mm256_setzero_ps(), v), neg)
        }
        let n = x.len() / 8 * 8;
        let p = x.as_mut_ptr();
        let mut i = 0;
        while i < n {
            let v = _mm256_loadu_ps(p.add(i));
            let y = gelu_body!(__m256, _mm256_set1_ps, _mm256_mul_ps, _mm256_add_ps, _mm256_sub_ps, _mm256_div_ps, _mm256_max_ps, _mm256_floor_ps, pow2, abs, neg_where_negative, v);
            _mm256_storeu_ps(p.add(i), y);
            i += 8;
        }
        for v in x[n..].iter_mut() {
            *v = super::gelu1(*v);
        }
    }
}

/// x = GELU(x) in place
pub fn gelu_inplace(x: &mut [f32]) {
    let run = |part: &mut [f32]| {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::fastmath::has_avx512() {
                // SAFETY: the CPU has AVX-512F
                unsafe { simd::gelu_avx512(part) };
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: the CPU has AVX2
                unsafe { simd::gelu_avx2(part) };
                return;
            }
        }
        for v in part.iter_mut() {
            *v = gelu1(*v);
        }
    };
    if x.len() >= 1 << 15 && crate::pool::threads() > 1 {
        let n = x.len();
        let xm = crate::pool::SharedMut::new(x);
        // SAFETY: the chunks are disjoint
        crate::pool::run_chunks(n, 1 << 13, |lo, hi| run(unsafe { xm.slice(lo, hi) }));
    } else {
        run(x);
    }
}

// ---------------------------------------------------------------- loading helpers

fn linear(w: &Weights, prefix: &str, out_f: usize, in_f: usize) -> Result<Linear> {
    let wt = w.get_checked(&format!("{prefix}.weight"), &[out_f, in_f])?;
    let b = w.get_checked(&format!("{prefix}.bias"), &[out_f])?;
    Ok(Linear::new(out_f, in_f, wt, Some(b)))
}

fn layer_norm(w: &Weights, prefix: &str, d: usize) -> Result<LayerNorm> {
    Ok(LayerNorm::new(w.get_checked(&format!("{prefix}.weight"), &[d])?, w.get_checked(&format!("{prefix}.bias"), &[d])?))
}

// ---------------------------------------------------------------- grouped 1-D convolution

/// `nn.Conv1d(d, d, k, groups = g)` over the rows of a [T, d] matrix: the position term of the
/// two encoders. One small product per group (the taps of a group's channels against its filters).
pub struct GroupConv {
    d: usize,
    groups: usize,
    k: usize,
    /// per group: [k * cg][cg], tap-major then input channel, one row per (tap, input channel)
    w: Vec<Vec<f32>>,
    b: Vec<f32>,
}

impl GroupConv {
    fn load(w: &Weights, prefix: &str, d: usize, groups: usize, k: usize) -> Result<Self> {
        let cg = d / groups;
        let wt = w.get_checked(&format!("{prefix}.weight"), &[d, cg, k])?;
        let b = w.get_checked(&format!("{prefix}.bias"), &[d])?;
        let per = (0..groups)
            .map(|g| {
                let mut m = vec![0f32; k * cg * cg];
                for co in 0..cg {
                    for ci in 0..cg {
                        for j in 0..k {
                            m[(j * cg + ci) * cg + co] = wt[((g * cg + co) * cg + ci) * k + j];
                        }
                    }
                }
                m
            })
            .collect();
        Ok(GroupConv { d, groups, k, w: per, b })
    }

    /// y[t] = b + sum over taps j of w[j] . x[t - left + j], rows outside 0..T read as zero.
    /// Only the rows `t0..` of the output are computed and returned ([T - t0, d]).
    pub fn forward(&self, x: &Mat, left: usize, t0: usize) -> Mat {
        let (t, d, k) = (x.rows, self.d, self.k);
        let cg = d / self.groups;
        let n = t - t0;
        let mut y = Mat::uninit(n, d);
        let outs: Vec<std::sync::Mutex<Vec<f32>>> = (0..self.groups).map(|_| std::sync::Mutex::new(Vec::new())).collect();
        crate::pool::run(self.groups, |g| {
            // the taps of this group's channels, one row an output frame: [n, k * cg]
            let mut cols = vec![0f32; n * k * cg];
            for (r, row) in cols.chunks_exact_mut(k * cg).enumerate() {
                for j in 0..k {
                    let src = (t0 + r + j) as isize - left as isize;
                    if src >= 0 && (src as usize) < t {
                        row[j * cg..(j + 1) * cg].copy_from_slice(&x.row(src as usize)[g * cg..(g + 1) * cg]);
                    }
                }
            }
            let mut out = vec![0f32; n * cg];
            gemm_bk(n, cg, k * cg, &cols, k * cg, &self.w[g], cg, &mut out, cg, false);
            *outs[g].lock().unwrap() = out;
        });
        for (g, out) in outs.into_iter().enumerate() {
            let out = out.into_inner().unwrap();
            let bias = &self.b[g * cg..(g + 1) * cg];
            for r in 0..n {
                let dst = &mut y.row_mut(r)[g * cg..(g + 1) * cg];
                for ((o, v), b) in dst.iter_mut().zip(&out[r * cg..(r + 1) * cg]).zip(bias) {
                    *o = v + b;
                }
            }
        }
        y
    }
}

// ---------------------------------------------------------------- the Transformer block

#[cfg(target_arch = "x86_64")]
thread_local! {
    /// the key and value panels of the last attention on this thread, kept for the next one
    static ATT_PANELS: std::cell::Cell<(Vec<f32>, Vec<f32>)> = const { std::cell::Cell::new((Vec::new(), Vec::new())) };
}

pub struct Block {
    n1: LayerNorm,
    qkv: Linear,
    o: Linear,
    n2: LayerNorm,
    f1: Linear,
    f2: Linear,
    heads: usize,
    d: usize,
}

impl Block {
    fn load(w: &Weights, prefix: &str, d: usize, heads: usize) -> Result<Self> {
        Ok(Block {
            n1: layer_norm(w, &format!("{prefix}.n1"), d)?,
            qkv: linear(w, &format!("{prefix}.qkv"), 3 * d, d)?,
            o: linear(w, &format!("{prefix}.o"), d, d)?,
            n2: layer_norm(w, &format!("{prefix}.n2"), d)?,
            f1: linear(w, &format!("{prefix}.f1"), 4 * d, d)?,
            f2: linear(w, &format!("{prefix}.f2"), d, 4 * d)?,
            heads,
            d,
        })
    }

    fn linears(&mut self) -> [&mut Linear; 4] {
        [&mut self.qkv, &mut self.o, &mut self.f1, &mut self.f2]
    }

    /// The block over `x` [Q, d], every row attending to the rows `keys(q)` of `past` followed
    /// by `x` (`past`: the block's inputs of earlier frames, [P, d], or empty). `keys(q)` is the
    /// half-open range of key rows row q may see, in the joined numbering.
    pub fn forward(&self, x: &mut Mat, past: Option<&Mat>, keys: &(dyn Fn(usize) -> (usize, usize) + Sync)) {
        use crate::profile::span;
        let (d, h) = (self.d, self.heads);
        let dk = d / h;
        let q_rows = x.rows;
        let p_rows = past.map_or(0, |p| p.rows);
        let t = p_rows + q_rows;
        // LayerNorm and the query / key / value projection of every row in view
        let _s = span("pb.norm");
        let y = match past {
            Some(p) if p.rows > 0 => {
                let mut joined = Mat::uninit(t, d);
                joined.data[..p_rows * d].copy_from_slice(&p.data);
                joined.data[p_rows * d..].copy_from_slice(&x.data);
                self.n1.forward_inplace(&mut joined);
                joined
            }
            _ => self.n1.forward(x),
        };
        drop(_s);
        let qkv = {
            let _s = span("pb.qkv");
            self.qkv.forward(&y)
        };
        drop(y);
        let _s = span("pb.att");
        let scale = 1.0 / (dk as f32).sqrt();
        let mut att = Mat::uninit(q_rows, d);
        let am = crate::pool::SharedMut::new(&mut att.data);
        let n_rb = q_rows.div_ceil(ROW_BLOCK);
        #[cfg(target_arch = "x86_64")]
        let panels = crate::f32k::isa();
        #[cfg(not(target_arch = "x86_64"))]
        let panels: Option<()> = None;
        if let Some(_isa) = panels {
            #[cfg(target_arch = "x86_64")]
            {
                // Each head's keys in panels of 16 keys, [h][t / 16][dk][16], and its values in
                // panels of 16 of their dk numbers, [h][dk / 16][t][16]: the two products read
                // their right operands as streams, the way a linear layer reads a packed weight
                // (where they lie in `qkv`, a step of the kernel is a jump of a page).
                let (np_k, np_v) = (t.div_ceil(16), dk.div_ceil(16));
                let (mut kp, mut vp) = ATT_PANELS.with(|c| c.take());
                if kp.len() < h * np_k * dk * 16 {
                    kp.resize(h * np_k * dk * 16, 0.0);
                }
                if vp.len() < h * np_v * t * 16 {
                    vp.resize(h * np_v * t * 16, 0.0);
                }
                for hd in 0..h {
                    for pk in 0..np_k {
                        let (r0, band) = (pk * 16, (t - pk * 16).min(16));
                        let dst = &mut kp[(hd * np_k + pk) * dk * 16..][..dk * 16];
                        if band == 16 {
                            crate::encoder::transpose_into(&qkv.data[r0 * 3 * d + d + hd * dk..], 16, dk, 3 * d, dst);
                        } else {
                            // the last keys: the rest of the panel is not a key (never read as one)
                            for c in 0..dk {
                                for i in 0..16 {
                                    dst[c * 16 + i] = if i < band { qkv.data[(r0 + i) * 3 * d + d + hd * dk + c] } else { 0.0 };
                                }
                            }
                        }
                    }
                    for p in 0..np_v {
                        let w = (dk - p * 16).min(16);
                        for l in 0..t {
                            let dst = &mut vp[((hd * np_v + p) * t + l) * 16..][..16];
                            dst[..w].copy_from_slice(&qkv.data[l * 3 * d + 2 * d + hd * dk + p * 16..][..w]);
                            dst[w..].fill(0.0);
                        }
                    }
                }
                let (kpr, vpr) = (&kp, &vp);
                crate::pool::run(h * n_rb, |task| {
                    let (hd, rb) = (task / n_rb, task % n_rb);
                    let (r0, r1) = (rb * ROW_BLOCK, ((rb + 1) * ROW_BLOCK).min(q_rows));
                    let rows = r1 - r0;
                    // the block's rows see keys lo..hi at most; a row that sees fewer has the rest masked
                    let (lo, hi) = (r0..r1).map(keys).fold((t, 0), |(a, b), (l, u)| (a.min(l), b.max(u)));
                    let n = hi - lo;
                    // whole panels of keys: lo_a..hi_a (the scores of the keys outside lo..hi are not used)
                    let (lo_a, hi_a) = (lo / 16 * 16, hi.div_ceil(16) * 16);
                    let n_a = hi_a - lo_a;
                    let mut scores = crate::encoder::uninit_vec(rows * n_a);
                    let qa = &qkv.data[(p_rows + r0) * 3 * d + hd * dk..];
                    // SAFETY: rows of dk numbers 3 * d apart in qkv; the key panels lo_a / 16 .. of
                    // head hd; scores is [rows][n_a], of which the columns below min(hi_a, t) - lo_a are written
                    unsafe {
                        crate::f32k::rows_by_panels(_isa, rows, hi_a.min(t) - lo_a, dk, qa.as_ptr(), 3 * d, kpr.as_ptr().add((hd * np_k + lo_a / 16) * dk * 16), dk * 16, scores.as_mut_ptr(), n_a)
                    };
                    for i in 0..rows {
                        let srow = &mut scores[i * n_a + (lo - lo_a)..i * n_a + (hi - lo_a)];
                        let (l, u) = keys(r0 + i);
                        for v in srow.iter_mut() {
                            *v *= scale;
                        }
                        if l > lo || u < hi {
                            for v in srow[..l - lo].iter_mut() {
                                *v = f32::NEG_INFINITY;
                            }
                            for v in srow[u - lo..].iter_mut() {
                                *v = f32::NEG_INFINITY;
                            }
                        }
                        crate::tensor::softmax_inplace(srow);
                    }
                    let mut out = crate::encoder::uninit_vec(rows * np_v * 16);
                    // SAFETY: the rows' n weights start at column lo - lo_a of scores; the value
                    // panels of head hd from key lo on; out is [rows][np_v * 16]
                    unsafe {
                        crate::f32k::rows_by_panels(_isa, rows, dk, n, scores.as_ptr().add(lo - lo_a), n_a, vpr.as_ptr().add((hd * np_v * t + lo) * 16), t * 16, out.as_mut_ptr(), np_v * 16)
                    };
                    for i in 0..rows {
                        // SAFETY: the columns of head hd in row r0 + i belong to this task alone
                        let dst = unsafe { am.slice((r0 + i) * d + hd * dk, (r0 + i) * d + (hd + 1) * dk) };
                        dst.copy_from_slice(&out[i * np_v * 16..i * np_v * 16 + dk]);
                    }
                });
                ATT_PANELS.with(|c| c.set((kp, vp)));
            }
        } else {
            // the keys of every head with the frames along the row: [h][dk][t]
            let mut kt = vec![0f32; h * dk * t];
            for r in 0..t {
                let row = &qkv.row(r)[d..2 * d];
                for hd in 0..h {
                    for c in 0..dk {
                        kt[(hd * dk + c) * t + r] = row[hd * dk + c];
                    }
                }
            }
            crate::pool::run(h * n_rb, |task| {
                let (hd, rb) = (task / n_rb, task % n_rb);
                let (r0, r1) = (rb * ROW_BLOCK, ((rb + 1) * ROW_BLOCK).min(q_rows));
                let rows = r1 - r0;
                // the block's rows see keys lo..hi at most; a row that sees fewer has the rest masked
                let (lo, hi) = (r0..r1).map(keys).fold((t, 0), |(a, b), (l, u)| (a.min(l), b.max(u)));
                let n = hi - lo;
                let mut scores = vec![0f32; rows * n];
                let qa = &qkv.data[(p_rows + r0) * 3 * d + hd * dk..];
                gemm_bk(rows, n, dk, qa, 3 * d, &kt[hd * dk * t + lo..], t, &mut scores, n, false);
                for (i, srow) in scores.chunks_exact_mut(n).enumerate() {
                    let (l, u) = keys(r0 + i);
                    for v in srow.iter_mut() {
                        *v *= scale;
                    }
                    if l > lo || u < hi {
                        for v in srow[..l - lo].iter_mut() {
                            *v = f32::NEG_INFINITY;
                        }
                        for v in srow[u - lo..].iter_mut() {
                            *v = f32::NEG_INFINITY;
                        }
                    }
                    crate::tensor::softmax_inplace(srow);
                }
                let mut out = vec![0f32; rows * dk];
                gemm_bk(rows, dk, n, &scores, n, &qkv.data[lo * 3 * d + 2 * d + hd * dk..], 3 * d, &mut out, dk, false);
                for i in 0..rows {
                    // SAFETY: the columns of head hd in row r0 + i belong to this task alone
                    let dst = unsafe { am.slice((r0 + i) * d + hd * dk, (r0 + i) * d + (hd + 1) * dk) };
                    dst.copy_from_slice(&out[i * dk..(i + 1) * dk]);
                }
            });
        }
        drop(qkv);
        drop(_s);
        let o = {
            let _s = span("pb.o");
            self.o.forward(&att)
        };
        for (a, b) in x.data.iter_mut().zip(&o.data) {
            *a += b;
        }
        let y2 = {
            let _s = span("pb.norm");
            self.n2.forward(x)
        };
        let mut f = {
            let _s = span("pb.f1");
            self.f1.forward(&y2)
        };
        {
            let _s = span("pb.gelu");
            gelu_inplace(&mut f.data);
        }
        let g = {
            let _s = span("pb.f2");
            self.f2.forward(&f)
        };
        for (a, b) in x.data.iter_mut().zip(&g.data) {
            *a += b;
        }
    }

    /// The block with every row in view of every other (a whole clip, or the syllables of one).
    pub fn forward_full(&self, x: &mut Mat) {
        let t = x.rows;
        self.forward(x, None, &move |_| (0, t));
    }
}

// ---------------------------------------------------------------- the network

pub struct Net {
    pub cfg: PoopeyCfg,
    /// first convolution, [kt][kf][co]
    c1_w: Vec<f32>,
    c1_b: Vec<f32>,
    /// second convolution, [kt][kf][ci][co]
    c2_w: Vec<f32>,
    c2_b: Vec<f32>,
    /// the second convolution as a linear layer over its 9 x 32 taps, for the packed f32 kernels
    /// (x86-64; elsewhere the plain loops)
    c2_packed: Option<crate::f32k::PackedF32>,
    proj: Linear,
    pos: GroupConv,
    pub fblocks: Vec<Block>,
    pub(super) fnorm: LayerNorm,
    cut: Vec<Linear>,
    q: Linear,
    to_b: Linear,
    /// [64][db]
    dur: Vec<f32>,
    bpos: GroupConv,
    bblocks: Vec<Block>,
    bnorm: LayerNorm,
    cproj: Linear,
    /// [upmax][dc]
    rep: Vec<f32>,
    cblocks: Vec<Block>,
    cnorm: LayerNorm,
    ch: Linear,
    pub n_params: usize,
}

/// What `Net::read` returns: the character logits of every place and the syllable each place
/// belongs to.
pub struct Reading {
    pub logits: Mat,
    pub slot: Vec<usize>,
}

/// Taps of the forward pass, by stage name (for `verify`).
pub type Taps = Vec<(String, Mat)>;

fn tap(taps: &mut Option<&mut Taps>, name: &str, m: &Mat) {
    if let Some(t) = taps.as_deref_mut() {
        t.push((name.to_string(), m.clone()));
    }
}

impl Net {
    pub fn load(w: &Weights, cfg: PoopeyCfg) -> Result<Self> {
        let (df, db, dc) = (cfg.df, cfg.db, cfg.dc);
        if df % cfg.hf != 0 || db % cfg.hb != 0 || dc % cfg.hc != 0 || df % 16 != 0 || db % 16 != 0 {
            return Err(anyhow!("config.json: widths {df} / {db} / {dc} do not divide by their heads or by the 16 groups of the position convolutions"));
        }
        let c1 = w.get_checked("c1.weight", &[CH, 1, 3, 3])?;
        let mut c1_w = vec![0f32; 9 * CH];
        for co in 0..CH {
            for kt in 0..3 {
                for kf in 0..3 {
                    c1_w[(kt * 3 + kf) * CH + co] = c1[(co * 3 + kt) * 3 + kf];
                }
            }
        }
        let c2 = w.get_checked("c2.weight", &[CH, CH, 3, 3])?;
        let mut c2_w = vec![0f32; 9 * CH * CH];
        for co in 0..CH {
            for ci in 0..CH {
                for kt in 0..3 {
                    for kf in 0..3 {
                        c2_w[((kt * 3 + kf) * CH + ci) * CH + co] = c2[((co * CH + ci) * 3 + kt) * 3 + kf];
                    }
                }
            }
        }
        // [co][(kt, kf, ci)]: the taps in the order the loops and the packing below lay them out
        let mut c2_rows = vec![0f32; CH * 9 * CH];
        for co in 0..CH {
            for k in 0..9 * CH {
                c2_rows[co * 9 * CH + k] = c2_w[k * CH + co];
            }
        }
        let c2_packed = crate::f32k::PackedF32::pack(&c2_rows, CH, 9 * CH);
        let blocks = |name: &str, n: usize, d: usize, heads: usize| -> Result<Vec<Block>> {
            (0..n).map(|i| Block::load(w, &format!("{name}.{i}"), d, heads)).collect()
        };
        // the boundary classifier: l1 .. ln over [2 df] -> hidden.. -> 2
        let mut widths = vec![2 * df];
        widths.extend(&cfg.cut.hidden);
        widths.push(2);
        let cut = (1..widths.len()).map(|i| linear(w, &format!("cut.l{i}"), widths[i], widths[i - 1])).collect::<Result<Vec<_>>>()?;
        let n_params = w.names().iter().map(|n| w.shape(n).map(|s| s.iter().product::<usize>()).unwrap_or(0)).sum();
        Ok(Net {
            c1_w,
            c1_b: w.get_checked("c1.bias", &[CH])?,
            c2_w,
            c2_b: w.get_checked("c2.bias", &[CH])?,
            c2_packed,
            proj: linear(w, "proj", df, CH * F2)?,
            pos: GroupConv::load(w, "pos", df, 16, 31)?,
            fblocks: blocks("fblocks", cfg.lf, df, cfg.hf)?,
            fnorm: layer_norm(w, "fnorm", df)?,
            cut,
            q: linear(w, "q", cfg.nq, df)?,
            to_b: linear(w, "to_b", db, cfg.nq * df)?,
            dur: w.get_checked("dur.weight", &[64, db])?,
            bpos: GroupConv::load(w, "bpos", db, 16, 15)?,
            bblocks: blocks("bblocks", cfg.lb, db, cfg.hb)?,
            bnorm: layer_norm(w, "bnorm", db)?,
            cproj: linear(w, "cproj", dc, db)?,
            rep: w.get_checked("rep", &[cfg.upmax, dc])?,
            cblocks: blocks("cblocks", cfg.lc, dc, cfg.hc)?,
            cnorm: layer_norm(w, "cnorm", dc)?,
            ch: linear(w, "ch", cfg.nch + 1, dc)?,
            n_params,
            cfg,
        })
    }

    /// Every linear layer of the network, for switching on a fast path.
    pub fn linears(&mut self) -> Vec<&mut Linear> {
        let mut v: Vec<&mut Linear> = vec![&mut self.proj, &mut self.q, &mut self.to_b, &mut self.cproj, &mut self.ch];
        v.extend(self.cut.iter_mut());
        for b in self.fblocks.iter_mut().chain(self.bblocks.iter_mut()).chain(self.cblocks.iter_mut()) {
            v.extend(b.linears());
        }
        v
    }

    /// The two convolutions and the linear layer for frames `t0..t1`: [t1 - t0, df]. `mel` holds
    /// the levelled rows from row 0 (rows it does not have read as zero, as do the outputs of
    /// the first convolution from frame `olen` on: what lies past the sound).
    pub fn front(&self, mel: &Mat, t0: usize, t1: usize, olen: usize) -> Mat {
        self.front_at(mel, 0, t0, t1, olen)
    }

    /// `front` over rows kept from row `row0` on (a stream drops the rows it has passed): `mel`'s
    /// first row is row `row0`, and frames `t0 - 1 ..= t1` must not need a row before it.
    pub fn front_at(&self, mel: &Mat, row0: usize, t0: usize, t1: usize, olen: usize) -> Mat {
        let n = t1 - t0;
        // first convolution for frames t0 - 1 ..= t1 (the second one looks one frame each way),
        // channels last: [n + 2][F1][CH]
        let mut a = vec![0f32; (n + 2) * F1 * CH];
        let am = crate::pool::SharedMut::new(&mut a);
        crate::pool::run_chunks(n + 2, 8, |i0, i1| {
            for i in i0..i1 {
                let t = (t0 + i) as isize - 1;
                if t < 0 || t as usize >= olen {
                    continue;
                }
                // SAFETY: frame i belongs to this task alone
                let frame = unsafe { am.slice(i * F1 * CH, (i + 1) * F1 * CH) };
                for f in 0..F1 {
                    // the 32 sums of a position stay in registers over its nine taps (the same
                    // additions in the same order as summing in place)
                    let mut acc = [0f32; CH];
                    acc.copy_from_slice(&self.c1_b);
                    for kt in 0..3 {
                        let row = 2 * t + kt as isize - 1 - row0 as isize;
                        if row < 0 || row as usize >= mel.rows {
                            continue;
                        }
                        let mrow = mel.row(row as usize);
                        for kf in 0..3 {
                            let bin = 2 * f as isize + kf as isize - 1;
                            if bin < 0 || bin as usize >= mel.cols {
                                continue;
                            }
                            let v = mrow[bin as usize];
                            let w: &[f32; CH] = self.c1_w[(kt * 3 + kf) * CH..(kt * 3 + kf + 1) * CH].try_into().expect("32 channels a tap");
                            for c in 0..CH {
                                acc[c] += v * w[c];
                            }
                        }
                    }
                    for (o, a) in frame[f * CH..(f + 1) * CH].iter_mut().zip(&acc) {
                        *o = a.max(0.0);
                    }
                }
            }
        });
        // second convolution (stride 2 over the bins) and ReLU, written as the linear layer reads
        // it: channel-major, then bin
        let mut b = Mat::uninit(n, CH * F2);
        let bm = crate::pool::SharedMut::new(&mut b.data);
        if let Some(packed) = &self.c2_packed {
            // as a linear layer: every (frame, bin) is a row of its 9 x 32 taps, a few frames at a time
            const FRAMES: usize = 4;
            crate::pool::run_chunks(n.div_ceil(FRAMES), 1, |c0, c1| {
                let mut cols = vec![0f32; FRAMES * F2 * 9 * CH];
                let mut out = vec![0f32; FRAMES * F2 * CH];
                for c in c0..c1 {
                    let (r0, r1) = (c * FRAMES, ((c + 1) * FRAMES).min(n));
                    for r in r0..r1 {
                        for f in 0..F2 {
                            let row = &mut cols[((r - r0) * F2 + f) * 9 * CH..((r - r0) * F2 + f + 1) * 9 * CH];
                            for kt in 0..3 {
                                let frame = &a[(r + kt) * F1 * CH..(r + kt + 1) * F1 * CH];
                                for kf in 0..3 {
                                    let dst = &mut row[(kt * 3 + kf) * CH..(kt * 3 + kf + 1) * CH];
                                    let bin = 2 * f as isize + kf as isize - 1;
                                    if bin < 0 || bin as usize >= F1 {
                                        dst.fill(0.0);
                                    } else {
                                        dst.copy_from_slice(&frame[bin as usize * CH..(bin as usize + 1) * CH]);
                                    }
                                }
                            }
                        }
                    }
                    let rows = (r1 - r0) * F2;
                    crate::f32k::linear_f32_st(&cols[..rows * 9 * CH], rows, packed, Some(&self.c2_b), &mut out[..rows * CH]);
                    for r in r0..r1 {
                        // SAFETY: row r belongs to this task alone
                        let dst = unsafe { bm.slice(r * CH * F2, (r + 1) * CH * F2) };
                        for f in 0..F2 {
                            let src = &out[((r - r0) * F2 + f) * CH..((r - r0) * F2 + f + 1) * CH];
                            for (co, v) in src.iter().enumerate() {
                                dst[co * F2 + f] = v.max(0.0);
                            }
                        }
                    }
                }
            });
            return self.proj.forward(&b);
        }
        crate::pool::run_chunks(n, 4, |r0, r1| {
            let mut acc = [0f32; CH];
            for r in r0..r1 {
                // SAFETY: row r belongs to this task alone
                let out = unsafe { bm.slice(r * CH * F2, (r + 1) * CH * F2) };
                for f in 0..F2 {
                    acc.copy_from_slice(&self.c2_b);
                    for kt in 0..3 {
                        let frame = &a[(r + kt) * F1 * CH..(r + kt + 1) * F1 * CH];
                        for kf in 0..3 {
                            let bin = 2 * f as isize + kf as isize - 1;
                            if bin < 0 || bin as usize >= F1 {
                                continue;
                            }
                            let src = &frame[bin as usize * CH..(bin as usize + 1) * CH];
                            let w = &self.c2_w[(kt * 3 + kf) * CH * CH..(kt * 3 + kf + 1) * CH * CH];
                            for (ci, v) in src.iter().enumerate() {
                                if *v == 0.0 {
                                    continue; // after a ReLU: about half of them
                                }
                                for (o, w) in acc.iter_mut().zip(&w[ci * CH..(ci + 1) * CH]) {
                                    *o += v * w;
                                }
                            }
                        }
                    }
                    for (co, v) in acc.iter().enumerate() {
                        out[co * F2 + f] = v.max(0.0);
                    }
                }
            }
        });
        self.proj.forward(&b)
    }

    /// The position term over the front's outputs: h[t] + GELU(conv of the 31 frames up to t).
    /// `front` holds frames from `lo` rows before the first one wanted (`skip` rows are context).
    pub fn with_pos(&self, front: &Mat, skip: usize) -> Mat {
        let mut p = self.pos.forward(front, 30, skip);
        gelu_inplace(&mut p.data);
        for (o, v) in p.data.iter_mut().zip(&front.data[skip * front.cols..]) {
            *o += v;
        }
        p
    }

    /// A whole clip's frame states: levelled mel rows [n, 128] -> [olen, df].
    pub fn frames(&self, mel: &Mat, mut taps: Option<&mut Taps>) -> Mat {
        let n = mel.rows;
        let olen = if n > 0 { (n - 1) / 2 + 1 } else { 0 };
        let front = {
            let _s = crate::profile::span("poopey.front");
            self.front(mel, 0, olen, olen)
        };
        tap(&mut taps, "front", &front);
        let mut h = self.with_pos(&front, 0);
        tap(&mut taps, "pos", &h);
        for (i, b) in self.fblocks.iter().enumerate() {
            let _s = crate::profile::span("poopey.fblock");
            b.forward_full(&mut h);
            tap(&mut taps, &format!("f{i}"), &h);
        }
        self.fnorm.forward_inplace(&mut h);
        tap(&mut taps, "fnorm", &h);
        h
    }

    /// The boundary classifier on the states `h` [T, df]: its two outputs for every frame, each
    /// frame read with the next one (`last`: the clip ends here and the final frame is read with
    /// zeros; else the final frame has no verdict yet and the result has T - 1 rows).
    pub fn cut(&self, h: &Mat, last: bool) -> Mat {
        let (t, d) = (h.rows, h.cols);
        let n = if last { t } else { t.saturating_sub(1) };
        let mut p = Mat::zeros(n, 2 * d);
        for r in 0..n {
            let row = p.row_mut(r);
            row[..d].copy_from_slice(h.row(r));
            if r + 1 < t {
                row[d..].copy_from_slice(h.row(r + 1));
            }
        }
        for (i, l) in self.cut.iter().enumerate() {
            p = l.forward(&p);
            if i + 1 < self.cut.len() {
                gelu_inplace(&mut p.data);
            }
        }
        p
    }

    /// Read syllables: frame states `h` [T, df] and the frames of each syllable (`bounds[k]` =
    /// first frame and one past the last, in order, covering 0..T) -> the character logits of
    /// every place.
    pub fn read(&self, h: &Mat, bounds: &[(usize, usize)], mut taps: Option<&mut Taps>) -> Reading {
        let c = &self.cfg;
        let (df, k) = (c.df, bounds.len());
        // attention pooling: nq queries, each a softmax over the syllable's frames
        let w = self.q.forward(h);
        let mut pooled = Mat::zeros(k, c.nq * df);
        let mut a = Vec::new();
        for (s, &(f0, f1)) in bounds.iter().enumerate() {
            for j in 0..c.nq {
                a.clear();
                a.extend((f0..f1).map(|t| w.row(t)[j]));
                crate::tensor::softmax_inplace(&mut a);
                let dst = &mut pooled.row_mut(s)[j * df..(j + 1) * df];
                for (t, wt) in (f0..f1).zip(&a) {
                    for (o, v) in dst.iter_mut().zip(h.row(t)) {
                        *o += wt * v;
                    }
                }
            }
        }
        tap(&mut taps, "pooled", &pooled);
        let mut z = self.to_b.forward(&pooled);
        for (s, &(f0, f1)) in bounds.iter().enumerate() {
            let e = (f1 - f0).min(63);
            for (o, v) in z.row_mut(s).iter_mut().zip(&self.dur[e * c.db..(e + 1) * c.db]) {
                *o += v;
            }
        }
        tap(&mut taps, "z0", &z);
        let mut p = self.bpos.forward(&z, 7, 0);
        gelu_inplace(&mut p.data);
        for (o, v) in z.data.iter_mut().zip(&p.data) {
            *o += v;
        }
        tap(&mut taps, "zpos", &z);
        for (i, b) in self.bblocks.iter().enumerate() {
            let _s = crate::profile::span("poopey.bblock");
            b.forward_full(&mut z);
            tap(&mut taps, &format!("b{i}"), &z);
        }
        self.bnorm.forward_inplace(&mut z);
        tap(&mut taps, "bnorm", &z);
        // each syllable's places: its vector plus a learned term for the place
        let places: Vec<usize> = bounds.iter().map(|&(f0, f1)| (c.up + 2 * ((f1 - f0) / 12)).min(c.upmax)).collect();
        let cp = self.cproj.forward(&z);
        let total: usize = places.iter().sum();
        let mut u = Mat::uninit(total, c.dc);
        let mut slot = Vec::with_capacity(total);
        let mut r = 0;
        for (s, &n) in places.iter().enumerate() {
            for i in 0..n {
                for ((o, v), e) in u.row_mut(r).iter_mut().zip(cp.row(s)).zip(&self.rep[i * c.dc..(i + 1) * c.dc]) {
                    *o = v + e;
                }
                slot.push(s);
                r += 1;
            }
        }
        tap(&mut taps, "p0", &u);
        for (i, b) in self.cblocks.iter().enumerate() {
            let _s = crate::profile::span("poopey.cblock");
            b.forward_full(&mut u);
            tap(&mut taps, &format!("c{i}"), &u);
        }
        self.cnorm.forward_inplace(&mut u);
        let logits = self.ch.forward(&u);
        tap(&mut taps, "logits", &logits);
        Reading { logits, slot }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_matches_its_definition() {
        // erf from a long series, in f64
        let erf = |x: f64| -> f64 {
            let (mut s, mut term) = (x, x);
            for n in 1..200 {
                term *= -x * x / n as f64;
                s += term / (2 * n + 1) as f64;
            }
            s * 2.0 / std::f64::consts::PI.sqrt()
        };
        let mut xs: Vec<f32> = (-600..=600).map(|i| i as f32 * 0.01).collect();
        let want: Vec<f64> = xs.iter().map(|x| 0.5 * *x as f64 * (1.0 + erf(*x as f64 / std::f64::consts::SQRT_2))).collect();
        gelu_inplace(&mut xs);
        for (g, w) in xs.iter().zip(&want) {
            assert!((*g as f64 - w).abs() < 2e-6, "{g} vs {w}");
        }
        // the scalar and the vector paths agree to the last bit (the same operations in the same order)
        let src: Vec<f32> = (0..1003).map(|i| (i as f32 * 0.37).sin() * 9.0).chain([0.0, -0.0, 1e-30, -1e-30, 40.0, -40.0]).collect();
        let want: Vec<u32> = src.iter().map(|v| gelu1(*v).to_bits()).collect();
        let mut a = src.clone();
        gelu_inplace(&mut a);
        assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut a = src.clone();
            unsafe { simd::gelu_avx2(&mut a) };
            assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);
        }
    }
}
