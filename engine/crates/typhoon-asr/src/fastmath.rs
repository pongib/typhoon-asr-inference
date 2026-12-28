//! Vectorised elementwise math. `f32::exp` is a libm call that LLVM cannot vectorise, so
//! activations (SiLU, sigmoid/GLU, softmax) use a polynomial exp: range reduction
//! x = k·ln2 + r, exp(r) by a degree-6 polynomial, 2^k via the exponent bits.
//! Relative error ~2e-7. On x86-64 with AVX-512F the loops run 16 lanes wide via intrinsics;
//! elsewhere the scalar code below is used (it is written so LLVM can auto-vectorise it).

const LOG2E: f32 = 1.442_695_04;
const LN2_HI: f32 = 0.693_145_75;
const LN2_LO: f32 = 1.428_606_8e-6;

#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let k = (x * LOG2E + 0.5).floor();
    let r = x - k * LN2_HI - k * LN2_LO;
    let p = 1.0
        + r * (1.0
            + r * (0.5 + r * (0.166_666_67 + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_889)))));
    let e = f32::from_bits(((k as i32 + 127) << 23) as u32);
    e * p
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

#[inline(always)]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn exp16(x: __m512) -> __m512 {
        let x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0)), _mm512_set1_ps(88.0));
        let k = _mm512_roundscale_ps::<0x01>(_mm512_fmadd_ps(x, _mm512_set1_ps(super::LOG2E), _mm512_set1_ps(0.5))); // floor
        let r = _mm512_fnmadd_ps(k, _mm512_set1_ps(super::LN2_HI), x);
        let r = _mm512_fnmadd_ps(k, _mm512_set1_ps(super::LN2_LO), r);
        let mut p = _mm512_set1_ps(0.001_388_889);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.008_333_334));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.041_666_668));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.166_666_67));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0));
        let ki = _mm512_cvtps_epi32(k);
        let e = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(ki, _mm512_set1_epi32(127))));
        _mm512_mul_ps(e, p)
    }

    /// LSTM cell update for 16 lanes at a time (gates in PyTorch order i, f, g, o):
    /// c = σ(i)·c + σ(i)… see `lstm_gates`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn lstm_gates(pre: &[f32], tb: &[f32], hsz: usize, c: &mut [f32], h: &mut [f32]) {
        let one = _mm512_set1_ps(1.0);
        let two = _mm512_set1_ps(2.0);
        let sigmoid = |v: __m512| _mm512_div_ps(one, _mm512_add_ps(one, exp16(_mm512_sub_ps(_mm512_setzero_ps(), v))));
        // tanh(x) = 1 - 2 / (1 + exp(2x))
        let tanh = |v: __m512| _mm512_sub_ps(one, _mm512_div_ps(two, _mm512_add_ps(one, exp16(_mm512_mul_ps(two, v)))));
        let mut j = 0;
        while j < hsz {
            let ld = |off: usize| _mm512_add_ps(_mm512_loadu_ps(pre.as_ptr().add(off + j)), _mm512_loadu_ps(tb.as_ptr().add(off + j)));
            let ig = sigmoid(ld(0));
            let fg = sigmoid(ld(hsz));
            let gg = tanh(ld(2 * hsz));
            let og = sigmoid(ld(3 * hsz));
            let cv = _mm512_loadu_ps(c.as_ptr().add(j));
            let cn = _mm512_fmadd_ps(fg, cv, _mm512_mul_ps(ig, gg));
            _mm512_storeu_ps(c.as_mut_ptr().add(j), cn);
            _mm512_storeu_ps(h.as_mut_ptr().add(j), _mm512_mul_ps(og, tanh(cn)));
            j += 16;
        }
    }

    /// x * sigmoid(x) for 16 lanes: the operations of `silu_inplace`
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn silu16(v: __m512) -> __m512 {
        let e = exp16(_mm512_sub_ps(_mm512_setzero_ps(), v));
        _mm512_div_ps(v, _mm512_add_ps(_mm512_set1_ps(1.0), e))
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn silu_inplace(x: &mut [f32]) {
        let n = x.len();
        let p = x.as_mut_ptr();
        let one = _mm512_set1_ps(1.0);
        let mut i = 0;
        while i + 16 <= n {
            let v = _mm512_loadu_ps(p.add(i));
            let e = exp16(_mm512_sub_ps(_mm512_setzero_ps(), v));
            _mm512_storeu_ps(p.add(i), _mm512_div_ps(v, _mm512_add_ps(one, e)));
            i += 16;
        }
        while i < n {
            *p.add(i) = super::silu(*p.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn glu_into(a: &[f32], g: &[f32], out: &mut [f32]) {
        let n = out.len();
        let one = _mm512_set1_ps(1.0);
        let mut i = 0;
        while i + 16 <= n {
            let av = _mm512_loadu_ps(a.as_ptr().add(i));
            let gv = _mm512_loadu_ps(g.as_ptr().add(i));
            let e = exp16(_mm512_sub_ps(_mm512_setzero_ps(), gv));
            _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_div_ps(av, _mm512_add_ps(one, e)));
            i += 16;
        }
        while i < n {
            out[i] = a[i] * super::sigmoid(g[i]);
            i += 1;
        }
    }

    /// 16 lanes of the *scalar* `super::exp`: the same operations in the same order with every
    /// product and sum rounded separately (no FMA), so each lane is bit-identical to the scalar
    /// function. Used for the lanes the 16-wide loops used to hand to the scalar tail.
    #[inline]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn exp16_as_scalar(x: __m512) -> __m512 {
        let x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(-87.0)), _mm512_set1_ps(88.0));
        let k = _mm512_roundscale_ps::<0x01>(_mm512_add_ps(_mm512_mul_ps(x, _mm512_set1_ps(super::LOG2E)), _mm512_set1_ps(0.5))); // floor
        let r = _mm512_sub_ps(x, _mm512_mul_ps(k, _mm512_set1_ps(super::LN2_HI)));
        let r = _mm512_sub_ps(r, _mm512_mul_ps(k, _mm512_set1_ps(super::LN2_LO)));
        let mut p = _mm512_mul_ps(r, _mm512_set1_ps(0.001_388_889));
        p = _mm512_mul_ps(r, _mm512_add_ps(_mm512_set1_ps(0.008_333_334), p));
        p = _mm512_mul_ps(r, _mm512_add_ps(_mm512_set1_ps(0.041_666_668), p));
        p = _mm512_mul_ps(r, _mm512_add_ps(_mm512_set1_ps(0.166_666_67), p));
        p = _mm512_mul_ps(r, _mm512_add_ps(_mm512_set1_ps(0.5), p));
        p = _mm512_mul_ps(r, _mm512_add_ps(_mm512_set1_ps(1.0), p));
        p = _mm512_add_ps(_mm512_set1_ps(1.0), p);
        let ki = _mm512_cvttps_epi32(k);
        let e = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(ki, _mm512_set1_epi32(127))));
        _mm512_mul_ps(e, p)
    }

    /// In-place softmax, bit-identical to the scalar-max + `exp_sub_sum` + scalar-tail version it
    /// replaces: the maximum is order-independent, the full 16-lane chunks use the same `exp16`
    /// and lane accumulator, and the last `n % 16` elements go through `exp16_as_scalar` and are
    /// added to the sum one by one in index order, as the scalar tail loop did.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn softmax_inplace(x: &mut [f32]) {
        let n = x.len();
        let p = x.as_mut_ptr();
        let full = n / 16 * 16;
        let tail = n - full;
        let tmask: u16 = ((1u32 << tail) - 1) as u16;
        let mut mv = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut i = 0;
        while i < full {
            mv = _mm512_max_ps(mv, _mm512_loadu_ps(p.add(i)));
            i += 16;
        }
        if tail > 0 {
            mv = _mm512_mask_max_ps(mv, tmask, mv, _mm512_maskz_loadu_ps(tmask, p.add(full)));
        }
        let m = _mm512_reduce_max_ps(mv);
        let mb = _mm512_set1_ps(m);
        let mut acc = _mm512_setzero_ps();
        let mut i = 0;
        while i < full {
            let e = exp16(_mm512_sub_ps(_mm512_loadu_ps(p.add(i)), mb));
            _mm512_storeu_ps(p.add(i), e);
            acc = _mm512_add_ps(acc, e);
            i += 16;
        }
        let mut s = _mm512_reduce_add_ps(acc);
        if tail > 0 {
            let e = exp16_as_scalar(_mm512_sub_ps(_mm512_maskz_loadu_ps(tmask, p.add(full)), mb));
            _mm512_mask_storeu_ps(p.add(full), tmask, e);
            let mut lanes = [0.0f32; 16];
            _mm512_storeu_ps(lanes.as_mut_ptr(), e);
            for l in lanes.iter().take(tail) {
                s += *l;
            }
        }
        let inv = _mm512_set1_ps(1.0 / s);
        let mut i = 0;
        while i < full {
            _mm512_storeu_ps(p.add(i), _mm512_mul_ps(_mm512_loadu_ps(p.add(i)), inv));
            i += 16;
        }
        if tail > 0 {
            _mm512_mask_storeu_ps(p.add(full), tmask, _mm512_mul_ps(_mm512_maskz_loadu_ps(tmask, p.add(full)), inv));
        }
    }

    /// LayerNorm of `R` rows at once (`cols` a multiple of 16): `y_r = (x_r - mean_r) / sqrt(var_r +
    /// eps) * gamma + beta`. Per row the arithmetic is exactly `super::layernorm_row` (16 lane sums
    /// in chunk order, the lanes added one by one in lane order, separate multiplies and adds); the
    /// rows are interleaved so their serial add chains overlap instead of running one after another.
    /// `x` and `y` may be the same rows (each output element depends only on the same input element).
    #[target_feature(enable = "avx512f")]
    pub unsafe fn layernorm_rows<const R: usize>(x: [*const f32; R], cols: usize, gamma: &[f32], beta: &[f32], eps: f32, y: [*mut f32; R]) {
        let nf = cols as f32;
        let hsum = |acc: &[__m512; R]| -> [f32; R] {
            let mut lanes = [[0.0f32; 16]; R];
            for r in 0..R {
                _mm512_storeu_ps(lanes[r].as_mut_ptr(), acc[r]);
            }
            let mut s = [0.0f32; R];
            for j in 0..16 {
                for r in 0..R {
                    s[r] += lanes[r][j];
                }
            }
            s
        };
        let mut acc = [_mm512_setzero_ps(); R];
        let mut c = 0;
        while c < cols {
            for r in 0..R {
                acc[r] = _mm512_add_ps(acc[r], _mm512_loadu_ps(x[r].add(c)));
            }
            c += 16;
        }
        let sum = hsum(&acc);
        let mut mean = [_mm512_setzero_ps(); R];
        for r in 0..R {
            mean[r] = _mm512_set1_ps(sum[r] / nf);
        }
        let mut acc2 = [_mm512_setzero_ps(); R];
        let mut c = 0;
        while c < cols {
            for r in 0..R {
                let d = _mm512_sub_ps(_mm512_loadu_ps(x[r].add(c)), mean[r]);
                acc2[r] = _mm512_add_ps(acc2[r], _mm512_mul_ps(d, d));
            }
            c += 16;
        }
        let ss = hsum(&acc2);
        let mut inv = [_mm512_setzero_ps(); R];
        for r in 0..R {
            inv[r] = _mm512_set1_ps(1.0 / (ss[r] / nf + eps).sqrt());
        }
        let mut c = 0;
        while c < cols {
            let g = _mm512_loadu_ps(gamma.as_ptr().add(c));
            let b = _mm512_loadu_ps(beta.as_ptr().add(c));
            for r in 0..R {
                let v = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x[r].add(c)), mean[r]), inv[r]);
                _mm512_storeu_ps(y[r].add(c), _mm512_add_ps(_mm512_mul_ps(v, g), b));
            }
            c += 16;
        }
    }

    /// x[i] = exp(x[i] - m); returns the sum
    #[target_feature(enable = "avx512f")]
    pub unsafe fn exp_sub_sum(x: &mut [f32], m: f32) -> f32 {
        let n = x.len();
        let p = x.as_mut_ptr();
        let mv = _mm512_set1_ps(m);
        let mut acc = _mm512_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            let e = exp16(_mm512_sub_ps(_mm512_loadu_ps(p.add(i)), mv));
            _mm512_storeu_ps(p.add(i), e);
            acc = _mm512_add_ps(acc, e);
            i += 16;
        }
        let mut s = _mm512_reduce_add_ps(acc);
        while i < n {
            let e = super::exp(*p.add(i) - m);
            *p.add(i) = e;
            s += e;
            i += 1;
        }
        s
    }
}

/// AVX2 with FMA (x86-64 without AVX-512): the same formulas as the AVX-512 code above, eight
/// lanes at a time with fused multiply-adds in the same places, so a lane computes exactly what
/// an AVX-512 lane does. What is left over at the end of a slice goes through the scalar code.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp8(x: __m256) -> __m256 {
        let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(88.0));
        let k = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(super::LOG2E), _mm256_set1_ps(0.5)));
        let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(super::LN2_HI), x);
        let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(super::LN2_LO), r);
        let mut p = _mm256_set1_ps(0.001_388_889);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.008_333_334));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041_666_668));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.166_666_67));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
        let ki = _mm256_cvtps_epi32(k);
        let e = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(ki, _mm256_set1_epi32(127))));
        _mm256_mul_ps(e, p)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn lstm_gates(pre: &[f32], tb: &[f32], hsz: usize, c: &mut [f32], h: &mut [f32]) {
        let one = _mm256_set1_ps(1.0);
        let two = _mm256_set1_ps(2.0);
        let sigmoid = |v: __m256| _mm256_div_ps(one, _mm256_add_ps(one, exp8(_mm256_sub_ps(_mm256_setzero_ps(), v))));
        let tanh = |v: __m256| _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(one, exp8(_mm256_mul_ps(two, v)))));
        let mut j = 0;
        while j < hsz {
            let ld = |off: usize| _mm256_add_ps(_mm256_loadu_ps(pre.as_ptr().add(off + j)), _mm256_loadu_ps(tb.as_ptr().add(off + j)));
            let ig = sigmoid(ld(0));
            let fg = sigmoid(ld(hsz));
            let gg = tanh(ld(2 * hsz));
            let og = sigmoid(ld(3 * hsz));
            let cv = _mm256_loadu_ps(c.as_ptr().add(j));
            let cn = _mm256_fmadd_ps(fg, cv, _mm256_mul_ps(ig, gg));
            _mm256_storeu_ps(c.as_mut_ptr().add(j), cn);
            _mm256_storeu_ps(h.as_mut_ptr().add(j), _mm256_mul_ps(og, tanh(cn)));
            j += 8;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn silu_inplace(x: &mut [f32]) {
        let n = x.len();
        let p = x.as_mut_ptr();
        let one = _mm256_set1_ps(1.0);
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(p.add(i));
            let e = exp8(_mm256_sub_ps(_mm256_setzero_ps(), v));
            _mm256_storeu_ps(p.add(i), _mm256_div_ps(v, _mm256_add_ps(one, e)));
            i += 8;
        }
        while i < n {
            *p.add(i) = super::silu(*p.add(i));
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn glu_into(a: &[f32], g: &[f32], out: &mut [f32]) {
        let n = out.len();
        let one = _mm256_set1_ps(1.0);
        let mut i = 0;
        while i + 8 <= n {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let gv = _mm256_loadu_ps(g.as_ptr().add(i));
            let e = exp8(_mm256_sub_ps(_mm256_setzero_ps(), gv));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_div_ps(av, _mm256_add_ps(one, e)));
            i += 8;
        }
        while i < n {
            out[i] = a[i] * super::sigmoid(g[i]);
            i += 1;
        }
    }

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), v);
        lanes.iter().sum()
    }

    /// x[i] = exp(x[i] - m); returns the sum
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_sub_sum(x: &mut [f32], m: f32) -> f32 {
        let n = x.len();
        let p = x.as_mut_ptr();
        let mv = _mm256_set1_ps(m);
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= n {
            let e = exp8(_mm256_sub_ps(_mm256_loadu_ps(p.add(i)), mv));
            _mm256_storeu_ps(p.add(i), e);
            acc = _mm256_add_ps(acc, e);
            i += 8;
        }
        let mut s = hsum(acc);
        while i < n {
            let e = super::exp(*p.add(i) - m);
            *p.add(i) = e;
            s += e;
            i += 1;
        }
        s
    }

    /// LayerNorm of one row whose length is a multiple of 8 (`x` and `y` may be the same row).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn layernorm_row(x: *const f32, cols: usize, gamma: &[f32], beta: &[f32], eps: f32, y: *mut f32) {
        let nf = cols as f32;
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut c = 0;
        while c + 16 <= cols {
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(x.add(c)));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(x.add(c + 8)));
            c += 16;
        }
        if c < cols {
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(x.add(c)));
        }
        let mean = hsum(_mm256_add_ps(a0, a1)) / nf;
        let mv = _mm256_set1_ps(mean);
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut c = 0;
        while c + 16 <= cols {
            let (d0, d1) = (_mm256_sub_ps(_mm256_loadu_ps(x.add(c)), mv), _mm256_sub_ps(_mm256_loadu_ps(x.add(c + 8)), mv));
            a0 = _mm256_fmadd_ps(d0, d0, a0);
            a1 = _mm256_fmadd_ps(d1, d1, a1);
            c += 16;
        }
        if c < cols {
            let d0 = _mm256_sub_ps(_mm256_loadu_ps(x.add(c)), mv);
            a0 = _mm256_fmadd_ps(d0, d0, a0);
        }
        let inv = _mm256_set1_ps(1.0 / (hsum(_mm256_add_ps(a0, a1)) / nf + eps).sqrt());
        let mut c = 0;
        while c < cols {
            let v = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x.add(c)), mv), inv);
            _mm256_storeu_ps(y.add(c), _mm256_fmadd_ps(v, _mm256_loadu_ps(gamma.as_ptr().add(c)), _mm256_loadu_ps(beta.as_ptr().add(c))));
            c += 8;
        }
    }
}

/// NEON (Apple Silicon and other AArch64): the same formulas as the AVX-512 code above, four
/// lanes at a time with fused multiply-adds in the same places, so a lane computes exactly what
/// an AVX-512 lane does.
#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    #[inline(always)]
    pub unsafe fn exp4(x: float32x4_t) -> float32x4_t {
        let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0)), vdupq_n_f32(88.0));
        let k = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5), x, vdupq_n_f32(super::LOG2E))); // floor
        let r = vfmsq_f32(x, k, vdupq_n_f32(super::LN2_HI));
        let r = vfmsq_f32(r, k, vdupq_n_f32(super::LN2_LO));
        let mut p = vdupq_n_f32(0.001_388_889);
        p = vfmaq_f32(vdupq_n_f32(0.008_333_334), p, r);
        p = vfmaq_f32(vdupq_n_f32(0.041_666_668), p, r);
        p = vfmaq_f32(vdupq_n_f32(0.166_666_67), p, r);
        p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
        let ki = vcvtq_s32_f32(k);
        let e = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ki, vdupq_n_s32(127))));
        vmulq_f32(e, p)
    }

    pub unsafe fn silu_inplace(x: &mut [f32]) {
        let n = x.len();
        let p = x.as_mut_ptr();
        let one = vdupq_n_f32(1.0);
        let mut i = 0;
        while i + 4 <= n {
            let v = vld1q_f32(p.add(i));
            let e = exp4(vnegq_f32(v));
            vst1q_f32(p.add(i), vdivq_f32(v, vaddq_f32(one, e)));
            i += 4;
        }
        while i < n {
            *p.add(i) = super::silu(*p.add(i));
            i += 1;
        }
    }

    pub unsafe fn glu_into(a: &[f32], g: &[f32], out: &mut [f32]) {
        let n = out.len();
        let one = vdupq_n_f32(1.0);
        let mut i = 0;
        while i + 4 <= n {
            let av = vld1q_f32(a.as_ptr().add(i));
            let e = exp4(vnegq_f32(vld1q_f32(g.as_ptr().add(i))));
            vst1q_f32(out.as_mut_ptr().add(i), vdivq_f32(av, vaddq_f32(one, e)));
            i += 4;
        }
        while i < n {
            out[i] = a[i] * super::sigmoid(g[i]);
            i += 1;
        }
    }

    /// In-place softmax: vector maximum, exp of the full 4-lane chunks, scalar tail.
    pub unsafe fn softmax_inplace(x: &mut [f32]) {
        let n = x.len();
        let p = x.as_mut_ptr();
        let full = n / 4 * 4;
        let mut m = f32::NEG_INFINITY;
        if full > 0 {
            let mut mv = vld1q_f32(p);
            let mut i = 4;
            while i < full {
                mv = vmaxq_f32(mv, vld1q_f32(p.add(i)));
                i += 4;
            }
            m = vmaxvq_f32(mv);
        }
        for i in full..n {
            m = m.max(*p.add(i));
        }
        let mb = vdupq_n_f32(m);
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0;
        while i < full {
            let e = exp4(vsubq_f32(vld1q_f32(p.add(i)), mb));
            vst1q_f32(p.add(i), e);
            acc = vaddq_f32(acc, e);
            i += 4;
        }
        let mut s = vaddvq_f32(acc);
        for i in full..n {
            let e = super::exp(*p.add(i) - m);
            *p.add(i) = e;
            s += e;
        }
        let inv = 1.0 / s;
        let iv = vdupq_n_f32(inv);
        let mut i = 0;
        while i < full {
            vst1q_f32(p.add(i), vmulq_f32(vld1q_f32(p.add(i)), iv));
            i += 4;
        }
        for i in full..n {
            *p.add(i) *= inv;
        }
    }

    /// LSTM cell update, 4 lanes at a time (see `lstm_gates`).
    pub unsafe fn lstm_gates(pre: &[f32], tb: &[f32], hsz: usize, c: &mut [f32], h: &mut [f32]) {
        let one = vdupq_n_f32(1.0);
        let two = vdupq_n_f32(2.0);
        let sigmoid = |v: float32x4_t| vdivq_f32(one, vaddq_f32(one, exp4(vnegq_f32(v))));
        // tanh(x) = 1 - 2 / (1 + exp(2x))
        let tanh = |v: float32x4_t| vsubq_f32(one, vdivq_f32(two, vaddq_f32(one, exp4(vmulq_f32(two, v)))));
        let mut j = 0;
        while j < hsz {
            let ld = |off: usize| vaddq_f32(vld1q_f32(pre.as_ptr().add(off + j)), vld1q_f32(tb.as_ptr().add(off + j)));
            let ig = sigmoid(ld(0));
            let fg = sigmoid(ld(hsz));
            let gg = tanh(ld(2 * hsz));
            let og = sigmoid(ld(3 * hsz));
            let cv = vld1q_f32(c.as_ptr().add(j));
            let cn = vfmaq_f32(vmulq_f32(ig, gg), fg, cv);
            vst1q_f32(c.as_mut_ptr().add(j), cn);
            vst1q_f32(h.as_mut_ptr().add(j), vmulq_f32(og, tanh(cn)));
            j += 4;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn has_avx512() -> bool {
    use std::sync::OnceLock;
    static F: OnceLock<bool> = OnceLock::new();
    // TYPHOON_F32_ISA=avx2: run as a CPU without AVX-512 would (and without AMX, see `amx`)
    *F.get_or_init(|| is_x86_feature_detected!("avx512f") && std::env::var("TYPHOON_F32_ISA").map_or(true, |v| v != "avx2"))
}

/// AVX2 and FMA, for the CPUs that have no AVX-512 (or are told to run without it).
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn has_avx2() -> bool {
    use std::sync::OnceLock;
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
}

#[cfg(target_arch = "x86_64")]
pub(crate) use avx512::silu16;

/// x * sigmoid(x) for 8 lanes: the operations of the AVX2 `silu_inplace`
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn silu8(v: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    let e = avx2::exp8(_mm256_sub_ps(_mm256_setzero_ps(), v));
    _mm256_div_ps(v, _mm256_add_ps(_mm256_set1_ps(1.0), e))
}

pub fn silu_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        unsafe { avx512::silu_inplace(x) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe { avx2::silu_inplace(x) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::silu_inplace(x) };
        return;
    }
    #[allow(unreachable_code)]
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

/// One LSTM cell update: gates `pre[4H] + tb[4H]` (PyTorch order i, f, g, o) ->
/// c = σ(f)·c + σ(i)·tanh(g), h = σ(o)·tanh(c).
pub fn lstm_gates(pre: &[f32], tb: &[f32], hsz: usize, c: &mut [f32], h: &mut [f32]) {
    debug_assert!(pre.len() >= 4 * hsz && tb.len() >= 4 * hsz && c.len() == hsz && h.len() == hsz);
    #[cfg(target_arch = "x86_64")]
    if hsz % 16 == 0 && has_avx512() {
        unsafe { avx512::lstm_gates(pre, tb, hsz, c, h) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if hsz % 8 == 0 && !has_avx512() && has_avx2() {
        unsafe { avx2::lstm_gates(pre, tb, hsz, c, h) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if hsz % 4 == 0 {
        unsafe { neon::lstm_gates(pre, tb, hsz, c, h) };
        return;
    }
    let tanh = |x: f32| 1.0 - 2.0 / (1.0 + exp(2.0 * x));
    for j in 0..hsz {
        let i = sigmoid(pre[j] + tb[j]);
        let f = sigmoid(pre[hsz + j] + tb[hsz + j]);
        let g = tanh(pre[2 * hsz + j] + tb[2 * hsz + j]);
        let o = sigmoid(pre[3 * hsz + j] + tb[3 * hsz + j]);
        c[j] = f * c[j] + i * g;
        h[j] = o * tanh(c[j]);
    }
}

/// out[i] = a[i] * sigmoid(g[i])
pub fn glu_into(a: &[f32], g: &[f32], out: &mut [f32]) {
    debug_assert_eq!(a.len(), g.len());
    debug_assert_eq!(a.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        unsafe { avx512::glu_into(a, g, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        unsafe { avx2::glu_into(a, g, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::glu_into(a, g, out) };
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..out.len() {
        out[i] = a[i] * sigmoid(g[i]);
    }
}

/// `sum(exp(x - m))` without touching `x` (the normaliser of a log-softmax whose maximum `m` is
/// known): the vector exp through a thread-local scratch copy.
pub fn sum_exp_sub(x: &[f32], m: f32) -> f32 {
    thread_local! { static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) }; }
    SCRATCH.with(|sc| {
        let mut v = sc.borrow_mut();
        v.clear();
        v.extend_from_slice(x);
        #[cfg(target_arch = "x86_64")]
        if has_avx512() {
            return unsafe { avx512::exp_sub_sum(&mut v, m) };
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            return unsafe { avx2::exp_sub_sum(&mut v, m) };
        }
        let mut s = 0.0f32;
        for e in v.iter_mut() {
            *e = exp(*e - m);
            s += *e;
        }
        s
    })
}

/// In-place softmax over a slice.
pub fn softmax_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() && softmax_vector() {
        unsafe { avx512::softmax_inplace(x) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if softmax_vector() {
        unsafe { neon::softmax_inplace(x) };
        return;
    }
    softmax_inplace_ref(x)
}

/// `TYPHOON_SOFTMAX_REF=1` / `TYPHOON_LN_REF=1` select the reference row-at-a-time code paths
/// (for A/B timing and for checking that the vector paths are bit-identical).
fn softmax_vector() -> bool {
    use std::sync::OnceLock;
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_SOFTMAX_REF").is_err())
}

#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn layernorm_grouped() -> bool {
    use std::sync::OnceLock;
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_LN_REF").is_err())
}

/// The reference softmax: scalar maximum, 16-lane exp with a scalar tail.
pub fn softmax_inplace_ref(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    #[cfg(target_arch = "x86_64")]
    let s = if has_avx512() {
        unsafe { avx512::exp_sub_sum(x, m) }
    } else if has_avx2() {
        unsafe { avx2::exp_sub_sum(x, m) }
    } else {
        let mut s = 0.0f32;
        for v in x.iter_mut() {
            *v = exp(*v - m);
            s += *v;
        }
        s
    };
    #[cfg(not(target_arch = "x86_64"))]
    let s = {
        let mut s = 0.0f32;
        for v in x.iter_mut() {
            *v = exp(*v - m);
            s += *v;
        }
        s
    };
    let inv = 1.0 / s;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// LayerNorm of `rows` rows of `cols` elements (`x` and `y` row-major, possibly the same buffer):
/// groups of 8 rows through the interleaved AVX-512 kernel, bit-identical per row to
/// `layernorm_row`.
///
/// # Safety
/// `x` must be readable and `y` writable for `rows * cols` elements; they may be equal but must
/// not partially overlap.
pub unsafe fn layernorm_block(x: *const f32, y: *mut f32, rows: usize, cols: usize, gamma: &[f32], beta: &[f32], eps: f32) {
    let mut r = 0;
    #[cfg(target_arch = "x86_64")]
    if cols % 16 == 0 && has_avx512() && layernorm_grouped() {
        while r + 8 <= rows {
            let xs: [*const f32; 8] = core::array::from_fn(|i| x.add((r + i) * cols));
            let ys: [*mut f32; 8] = core::array::from_fn(|i| y.add((r + i) * cols));
            avx512::layernorm_rows::<8>(xs, cols, gamma, beta, eps, ys);
            r += 8;
        }
        while r + 4 <= rows {
            let xs: [*const f32; 4] = core::array::from_fn(|i| x.add((r + i) * cols));
            let ys: [*mut f32; 4] = core::array::from_fn(|i| y.add((r + i) * cols));
            avx512::layernorm_rows::<4>(xs, cols, gamma, beta, eps, ys);
            r += 4;
        }
        while r < rows {
            avx512::layernorm_rows::<1>([x.add(r * cols)], cols, gamma, beta, eps, [y.add(r * cols)]);
            r += 1;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if cols % 8 == 0 && !has_avx512() && has_avx2() {
        while r < rows {
            avx2::layernorm_row(x.add(r * cols), cols, gamma, beta, eps, y.add(r * cols));
            r += 1;
        }
        return;
    }
    let mut tmp = vec![0.0f32; cols];
    while r < rows {
        // through a copy so that x == y is fine for the reference path too
        tmp.copy_from_slice(std::slice::from_raw_parts(x.add(r * cols), cols));
        layernorm_row(&tmp, gamma, beta, eps, std::slice::from_raw_parts_mut(y.add(r * cols), cols));
        r += 1;
    }
}

/// LayerNorm of one row: y = (x - mean) / sqrt(var + eps) * gamma + beta (biased variance).
pub fn layernorm_row(x: &[f32], gamma: &[f32], beta: &[f32], eps: f32, y: &mut [f32]) {
    let n = x.len();
    let mut acc = [0.0f32; 16];
    let mut it = x.chunks_exact(16);
    for c in &mut it {
        for j in 0..16 {
            acc[j] += c[j];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for v in it.remainder() {
        sum += v;
    }
    let mean = sum / n as f32;
    let mut acc2 = [0.0f32; 16];
    let mut it = x.chunks_exact(16);
    for c in &mut it {
        for j in 0..16 {
            let d = c[j] - mean;
            acc2[j] += d * d;
        }
    }
    let mut ss: f32 = acc2.iter().sum();
    for v in it.remainder() {
        let d = v - mean;
        ss += d * d;
    }
    let inv = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        y[i] = (x[i] - mean) * inv * gamma[i] + beta[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_accuracy() {
        let mut worst = 0.0f32;
        let mut x = -30.0f32;
        while x < 30.0 {
            let a = exp(x);
            let b = x.exp();
            let rel = ((a - b) / b).abs();
            worst = worst.max(rel);
            x += 0.0137;
        }
        assert!(worst < 1e-6, "worst rel err {worst}");
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-7);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
    }

    /// the AVX2 code against the scalar functions, on any CPU that has AVX2 and FMA
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_paths_match_scalar() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            return;
        }
        let close = |a: f32, b: f32| (a - b).abs() <= 2e-6 * (1.0 + b.abs());
        let xs: Vec<f32> = (0..203).map(|i| (i as f32 * 0.731).sin() * 9.0).collect();
        // SiLU and GLU
        let mut a = xs.clone();
        unsafe { avx2::silu_inplace(&mut a) };
        for (v, x) in a.iter().zip(&xs) {
            assert!(close(*v, silu(*x)), "silu({x}) = {v}");
        }
        let g: Vec<f32> = xs.iter().rev().cloned().collect();
        let mut out = vec![0f32; xs.len()];
        unsafe { avx2::glu_into(&xs, &g, &mut out) };
        for i in 0..xs.len() {
            assert!(close(out[i], xs[i] * sigmoid(g[i])));
        }
        // exp and its sum
        let mut e = xs.clone();
        let s = unsafe { avx2::exp_sub_sum(&mut e, 9.0) };
        let want: Vec<f32> = xs.iter().map(|x| exp(x - 9.0)).collect();
        for (v, w) in e.iter().zip(&want) {
            assert!(close(*v, *w));
        }
        assert!(close(s, want.iter().sum()));
        // layer norm
        for cols in [8usize, 40, 256] {
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.37).cos() * 3.0 + 0.5).collect();
            let gamma: Vec<f32> = (0..cols).map(|i| 1.0 + (i % 5) as f32 * 0.1).collect();
            let beta: Vec<f32> = (0..cols).map(|i| (i % 3) as f32 * 0.2 - 0.1).collect();
            let mut want = vec![0f32; cols];
            layernorm_row(&x, &gamma, &beta, 1e-5, &mut want);
            let mut got = vec![0f32; cols];
            unsafe { avx2::layernorm_row(x.as_ptr(), cols, &gamma, &beta, 1e-5, got.as_mut_ptr()) };
            for (v, w) in got.iter().zip(&want) {
                assert!((v - w).abs() <= 1e-5 * (1.0 + w.abs()), "layer norm of {cols}: {v} vs {w}");
            }
        }
        // LSTM cell
        let hsz = 24;
        let pre: Vec<f32> = (0..4 * hsz).map(|i| (i as f32 * 0.21).sin() * 2.0).collect();
        let tb: Vec<f32> = (0..4 * hsz).map(|i| (i as f32 * 0.13).cos()).collect();
        let c0: Vec<f32> = (0..hsz).map(|i| (i as f32 * 0.4).sin()).collect();
        let (mut c1, mut h1) = (c0.clone(), vec![0f32; hsz]);
        unsafe { avx2::lstm_gates(&pre, &tb, hsz, &mut c1, &mut h1) };
        let tanh = |x: f32| 1.0 - 2.0 / (1.0 + exp(2.0 * x));
        for j in 0..hsz {
            let (i, f, g, o) = (sigmoid(pre[j] + tb[j]), sigmoid(pre[hsz + j] + tb[hsz + j]), tanh(pre[2 * hsz + j] + tb[2 * hsz + j]), sigmoid(pre[3 * hsz + j] + tb[3 * hsz + j]));
            let c = f * c0[j] + i * g;
            assert!(close(c1[j], c) && close(h1[j], o * tanh(c)), "lstm lane {j}");
        }
    }

    #[test]
    fn vector_paths_match_scalar() {
        let xs: Vec<f32> = (0..1000).map(|i| (i as f32 - 500.0) * 0.02).collect();
        let mut a = xs.clone();
        silu_inplace(&mut a);
        for (i, v) in a.iter().enumerate() {
            let want = xs[i] / (1.0 + (-xs[i]).exp());
            assert!((v - want).abs() < 1e-5 * (1.0 + want.abs()), "silu {i}: {v} vs {want}");
        }
        let mut g = vec![0.0f32; xs.len()];
        glu_into(&xs, &xs, &mut g);
        for (i, v) in g.iter().enumerate() {
            let want = xs[i] / (1.0 + (-xs[i]).exp());
            assert!((v - want).abs() < 1e-5 * (1.0 + want.abs()), "glu {i}");
        }
        let mut s = xs.clone();
        softmax_inplace(&mut s);
        let total: f32 = s.iter().sum();
        assert!((total - 1.0).abs() < 1e-4);
        // vector softmax and grouped layer norm are bit-identical to the reference paths
        for n in [1usize, 7, 16, 23, 55, 56, 64, 95, 109, 375] {
            let v: Vec<f32> = (0..n).map(|i| ((i * 7919 + n * 31) % 997) as f32 * 0.023 - 9.0).collect();
            let (mut a, mut b) = (v.clone(), v.clone());
            softmax_inplace(&mut a);
            softmax_inplace_ref(&mut b);
            // bit-identical on x86 (the AVX-512 path reproduces the reference); close on NEON
            #[cfg(target_arch = "x86_64")]
            assert!(a.iter().zip(b.iter()).all(|(p, q)| p.to_bits() == q.to_bits()), "softmax n={n}");
            assert!(a.iter().zip(b.iter()).all(|(p, q)| (p - q).abs() <= 2e-6), "softmax n={n}");
        }
        for (rows, cols) in [(1usize, 256usize), (5, 256), (13, 512), (55, 256), (64, 64)] {
            let x: Vec<f32> = (0..rows * cols).map(|i| ((i * 104729) % 1009) as f32 * 0.01 - 5.0).collect();
            let g: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
            let bt: Vec<f32> = (0..cols).map(|i| (i % 5) as f32 * 0.03 - 0.06).collect();
            let mut want = vec![0.0f32; rows * cols];
            for r in 0..rows {
                layernorm_row(&x[r * cols..(r + 1) * cols], &g, &bt, 1e-5, &mut want[r * cols..(r + 1) * cols]);
            }
            let mut got = vec![0.0f32; rows * cols];
            unsafe { layernorm_block(x.as_ptr(), got.as_mut_ptr(), rows, cols, &g, &bt, 1e-5) };
            // the AVX-512 kernel gives the reference's bits, as does the kernel of every other
            // architecture; the AVX2 one (a CPU without AVX-512, or TYPHOON_F32_ISA=avx2) adds up
            // in another order
            #[cfg(target_arch = "x86_64")]
            let exact = has_avx512();
            #[cfg(not(target_arch = "x86_64"))]
            let exact = true;
            let same = |p: &f32, q: &f32| if exact { p.to_bits() == q.to_bits() } else { (p - q).abs() <= 1e-5 * (1.0 + q.abs()) };
            assert!(got.iter().zip(want.iter()).all(|(p, q)| same(p, q)), "layernorm {rows}x{cols}");
            let mut inplace = x.clone();
            unsafe { layernorm_block(inplace.as_ptr(), inplace.as_mut_ptr(), rows, cols, &g, &bt, 1e-5) };
            assert!(inplace.iter().zip(want.iter()).all(|(p, q)| same(p, q)), "layernorm in place {rows}x{cols}");
            // and in place it is the same computation, on either kernel
            assert!(inplace.iter().zip(got.iter()).all(|(p, q)| p.to_bits() == q.to_bits()), "layernorm in place against not in place {rows}x{cols}");
        }
        let mut y = vec![0.0f32; 37];
        let x37: Vec<f32> = (0..37).map(|i| i as f32).collect();
        layernorm_row(&x37, &vec![1.0; 37], &vec![0.0; 37], 1e-5, &mut y);
        let m: f32 = y.iter().sum::<f32>() / 37.0;
        assert!(m.abs() < 1e-5);
    }
}
