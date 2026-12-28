//! int8 kernels for the linear layers: weights and activations in 8 bits (W8A8).
//!
//! y[M, N] = x[M, K] · Wᵀ + b with both operands in 8 bits and the sums in 32-bit integers:
//!
//! * the weight is quantised once, when the model is loaded, with one scale per output
//!   (`amx::quantize_rows_i8`: q = round(w / scale), scale = max|w| / 127 over the output's row);
//! * every row of x is quantised when the product is called, with its own scale and offset
//!   (`row_rule`: the row's range laid over the 256 steps of a byte), so a row's result does
//!   not depend on which other rows are multiplied with it: a stream and a whole clip, or one
//!   thread and eight, give the same numbers;
//! * the integer sum is exact, and the result is `sum as f32 * scale_row * scale_output + bias`,
//!   then the activation where one follows.
//!
//! Two kinds of kernel compute the same integer sums and share the last step, so a product is
//! the same numbers on either (and a model's transcripts are: 2,105 of 2,105 clips, three
//! models, tiles against AVX-512 VNNI on one machine):
//!
//! * VNNI, `vpdpbusd`: 64 multiply-adds an instruction where an f32 FMA does 16, and two start
//!   a cycle. It multiplies unsigned bytes by signed ones, so the packed weight holds q + 128
//!   and the kernel takes 128 times the sum of the row's bytes off again at the end
//!   (`Fin::corr`). The layout is that of the f32 kernels (`f32k`): panels of 16 outputs,
//!   `[N / 16][K / 4][16][4]` (64 bytes for 4 inputs), blocks of up to 24 rows of x copied a
//!   fixed number of bytes apart (`XB`), K in chunks, N in groups of panels, the first block of
//!   a product asking for the weights a panel ahead. AVX-512 VNNI, or AVX-VNNI with 256-bit
//!   registers (a panel in two halves, 6 rows).
//! * the AMX int8 tiles, `tdpbssd`, on a CPU that has them and for a product of 8 rows or more
//!   (`tiles_range`): 32 rows against 32 outputs over 64 inputs a step.
//!
//! Between a CPU with AVX-512 and one without, the f32 code around the linear layers (layer
//! norm, softmax) differs in the last bit, as on the f32 path; in 8 bits such a difference can
//! move a value to the next step, and 5 to 10 % of the transcripts differ between the two (the
//! error rate does not).
//!
//! Threads split the outputs, one range each.

use crate::aligned::AVec;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::_MM_HINT_T1;
use std::sync::OnceLock;

/// outputs a panel
pub const NR: usize = 16;
/// steps (of 4 inputs) a chunk of K, about (see `step_chunk`; never more than `XB / 4`)
#[cfg(target_arch = "x86_64")]
const KS: usize = 256;
/// panels a group
#[cfg(target_arch = "x86_64")]
const NC: usize = 32;
/// Bytes between two rows of a block's copy of x: an odd number of cache lines, and no fewer
/// than a chunk of K. A constant, so that the kernel reaches every row from one moving pointer
/// (see `f32k`'s `XS`).
#[cfg(target_arch = "x86_64")]
const XB: usize = 1344;
#[cfg(target_arch = "x86_64")]
const _: () = assert!((KS + KS / 4) * 4 <= XB && XB % 64 == 0 && (XB / 64) % 2 == 1);
/// rows a block may hold, on any instruction set
#[cfg(target_arch = "x86_64")]
const MR_MAX: usize = 24;
/// rows a product has to have for its first block to ask for weights ahead (as in `f32k`)
#[cfg(target_arch = "x86_64")]
const PF_ROWS: usize = 8;
#[cfg(target_arch = "x86_64")]
const PF_HINT: i32 = _MM_HINT_T1;
/// inputs a tile holds (the AMX path): a row of a tile is 64 bytes
const TK: usize = 64;
/// rows a product has to have for the tiles to take it (below, the VNNI kernels; the results
/// are the same either way)
#[cfg(target_arch = "x86_64")]
const TILE_ROWS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Isa {
    /// AVX-512 VNNI: 16 outputs a register
    Vnni512,
    /// AVX-VNNI: 8 outputs a register
    Vnni256,
}

impl Isa {
    pub fn name(self) -> &'static str {
        match self {
            Isa::Vnni512 => "AVX-512 VNNI",
            Isa::Vnni256 => "AVX-VNNI",
        }
    }
}

/// The instruction set the int8 kernels run on, or None when the CPU has neither.
/// (`TYPHOON_F32_ISA=avx2` makes the engine behave as on a CPU without AVX-512 here as well.)
pub fn isa() -> Option<Isa> {
    static ISA: OnceLock<Option<Isa>> = OnceLock::new();
    *ISA.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::fastmath::has_avx512() && std::arch::is_x86_feature_detected!("avx512vnni") && std::arch::is_x86_feature_detected!("avx512bw") {
                return Some(Isa::Vnni512);
            }
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("avxvnni") {
                return Some(Isa::Vnni256);
            }
        }
        None
    })
}

/// What the backend line says about the kernels in use.
pub fn kernels() -> String {
    match (isa(), crate::amx::amx_available()) {
        (Some(i), true) => format!("AMX tiles + {}", i.name()),
        (Some(i), false) => i.name().to_string(),
        (None, _) => "-".to_string(),
    }
}

/// A weight [N][K] quantised and packed for the kernels: panels of 16 outputs, each
/// `[K / 4][16][4]` bytes holding q + 128 (128, i.e. q = 0, where there is no output or input).
// only the x86-64 kernels read it: no other architecture makes one
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub struct PackedQ8 {
    pub n: usize,
    pub k: usize,
    /// steps of 4 inputs
    kq: usize,
    isa: Isa,
    data: AVec<u8>,
    /// one scale per output, zero where a panel has no output
    scales: AVec<f32>,
    /// the sum of every output's weights (of q, not of the stored q + 128): what a row's offset
    /// is multiplied by
    wsum: AVec<i32>,
    /// on a CPU with AMX: q itself as tiles, `[N / 16][K / 64][16][16][4]` (zero where there is
    /// no output or input), for `tiles_range`
    tiles: Option<AVec<i8>>,
}

impl PackedQ8 {
    /// None when the CPU has no instruction set the kernels are written for.
    pub fn pack(w: &[f32], n: usize, k: usize) -> Option<Self> {
        let isa = isa()?;
        if n == 0 || k == 0 {
            return None;
        }
        assert_eq!(w.len(), n * k);
        let (q, sc) = crate::amx::quantize_rows_i8(w, n, k);
        // (the scales and sums are kept for whole pairs of panels: a tile block has 32 outputs)
        let (np, kq) = (n.div_ceil(NR), k.div_ceil(4));
        let np2 = n.div_ceil(2 * NR) * 2;
        let mut data: AVec<u8> = AVec::zeroed(np * kq * NR * 4);
        data.fill(128);
        for (o, row) in q.chunks_exact(k).enumerate() {
            let base = (o / NR) * kq * NR * 4 + (o % NR) * 4;
            for (l, v) in row.iter().enumerate() {
                data[base + (l / 4) * NR * 4 + l % 4] = (*v as i32 + 128) as u8;
            }
        }
        let mut scales: AVec<f32> = AVec::zeroed(np2 * NR);
        scales[..n].copy_from_slice(&sc);
        let mut wsum: AVec<i32> = AVec::zeroed(np2 * NR);
        for (o, row) in q.chunks_exact(k).enumerate() {
            wsum[o] = row.iter().map(|v| *v as i32).sum();
        }
        let tiles = crate::amx::amx_available().then(|| {
            let kb = k.div_ceil(TK);
            let mut t: AVec<i8> = AVec::zeroed(np2 * kb * TK * NR);
            for (o, row) in q.chunks_exact(k).enumerate() {
                for (l, v) in row.iter().enumerate() {
                    // tile (o / 16, l / 64), row (l % 64) / 4, output o % 16, byte l % 4
                    t[((o / NR) * kb + l / TK) * TK * NR + ((l % TK) / 4) * NR * 4 + (o % NR) * 4 + l % 4] = *v;
                }
            }
            t
        });
        Some(PackedQ8 { n, k, kq, isa, data, scales, wsum, tiles })
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    #[cfg(target_arch = "x86_64")]
    fn panels(&self) -> usize {
        self.n.div_ceil(NR)
    }
}

// ---------------------------------------------------------------- the rows of x in 8 bits

/// How a row of x is put into 8 bits, from its smallest and largest value: the scale and the
/// offset. The row's range, widened to hold zero, is laid over the 256 steps of a byte:
/// scale = (hi - lo) / 255, and zero lands on step `round(-lo / scale)`; the kernel's bytes are
/// signed, so the offset returned is that step less 128. (A row of zeros: scale 1, offset 0.)
///
/// Against the symmetric rule (scale = max|x| / 127, no offset: half the steps unused for a row
/// that is never negative, as after a ReLU), measured on 2,105 held-out clips with three models:
/// 1.5 to 4 % more transcripts equal to the f32 path's, and the error rate of the largest model
/// back at f32's (11.26 against 11.35; f32 11.25), for 2 % of the speed.
#[inline]
fn row_rule(lo: f32, hi: f32) -> (f32, i32) {
    let (lo, hi) = (lo.min(0.0), hi.max(0.0));
    if hi - lo > 0.0 {
        let s = (hi - lo) / 255.0;
        (s, ((-lo / s).round().clamp(0.0, 255.0) as i32) - 128)
    } else {
        (1.0, 0)
    }
}

/// One value in 8 bits: round(v / scale) (half away from zero) + offset, held to a signed byte.
#[inline(always)]
fn quant1(v: f32, inv: f32, off: f32) -> i8 {
    ((v * inv).round() + off).clamp(-128.0, 127.0) as i8
}

fn quantize_row_scalar(x: &[f32], q: &mut [i8]) -> (f32, i32, i32) {
    let (lo, hi) = x.iter().fold((0f32, 0f32), |(l, h), v| (l.min(*v), h.max(*v)));
    let (s, off) = row_rule(lo, hi);
    let inv = 1.0 / s;
    let mut sum = 0i32;
    for (o, v) in q.iter_mut().zip(x) {
        *o = quant1(*v, inv, off as f32);
        sum += *o as i32;
    }
    (s, off, sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_row_avx512(x: &[f32], q: &mut [i8]) -> (f32, i32, i32) {
    use core::arch::x86_64::*;
    let n = x.len() / 16 * 16;
    let (xp, qp) = (x.as_ptr(), q.as_mut_ptr());
    let (mut mn, mut mx) = (_mm512_setzero_ps(), _mm512_setzero_ps());
    let mut i = 0;
    while i < n {
        let v = _mm512_loadu_ps(xp.add(i));
        mn = _mm512_min_ps(mn, v);
        mx = _mm512_max_ps(mx, v);
        i += 16;
    }
    let (mut lo, mut hi) = (_mm512_reduce_min_ps(mn), _mm512_reduce_max_ps(mx));
    for v in &x[n..] {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    let (s, off) = row_rule(lo, hi);
    let inv = 1.0 / s;
    let (invv, half, one, offv) = (_mm512_set1_ps(inv), _mm512_set1_ps(0.5), _mm512_set1_ps(1.0), _mm512_set1_ps(off as f32));
    let (cl, ch) = (_mm512_set1_ps(-128.0), _mm512_set1_ps(127.0));
    let absm = _mm512_set1_epi32(0x7fff_ffff);
    let signm = _mm512_set1_epi32(i32::MIN);
    let mut sumv = _mm512_setzero_si512();
    let mut i = 0;
    while i < n {
        // round half away from zero, as f32::round does: the whole part, and one more where the
        // rest is a half or over (the difference is exact)
        let v = _mm512_mul_ps(_mm512_loadu_ps(xp.add(i)), invv);
        let t = _mm512_roundscale_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(v);
        let d = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(_mm512_sub_ps(v, t)), absm));
        let away = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(d, half);
        let step = _mm512_castsi512_ps(_mm512_or_epi32(_mm512_castps_si512(one), _mm512_and_epi32(_mm512_castps_si512(v), signm)));
        let r = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(_mm512_mask_add_ps(t, away, t, step), offv), cl), ch);
        let qi = _mm512_cvttps_epi32(r);
        sumv = _mm512_add_epi32(sumv, qi);
        _mm_storeu_si128(qp.add(i) as *mut __m128i, _mm512_cvtepi32_epi8(qi));
        i += 16;
    }
    let mut sum = _mm512_reduce_add_epi32(sumv);
    for (o, v) in q[n..].iter_mut().zip(&x[n..]) {
        *o = quant1(*v, inv, off as f32);
        sum += *o as i32;
    }
    (s, off, sum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_row_avx2(x: &[f32], q: &mut [i8]) -> (f32, i32, i32) {
    use core::arch::x86_64::*;
    let n = x.len() / 8 * 8;
    let (xp, qp) = (x.as_ptr(), q.as_mut_ptr());
    let (mut mn, mut mx) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0;
    while i < n {
        let v = _mm256_loadu_ps(xp.add(i));
        mn = _mm256_min_ps(mn, v);
        mx = _mm256_max_ps(mx, v);
        i += 8;
    }
    let (mut ln, mut lx) = ([0f32; 8], [0f32; 8]);
    _mm256_storeu_ps(ln.as_mut_ptr(), mn);
    _mm256_storeu_ps(lx.as_mut_ptr(), mx);
    let (mut lo, mut hi) = (ln.iter().fold(0f32, |a, v| a.min(*v)), lx.iter().fold(0f32, |a, v| a.max(*v)));
    for v in &x[n..] {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    let (s, off) = row_rule(lo, hi);
    let inv = 1.0 / s;
    let (invv, half, one, offv) = (_mm256_set1_ps(inv), _mm256_set1_ps(0.5), _mm256_set1_ps(1.0), _mm256_set1_ps(off as f32));
    let (cl, ch) = (_mm256_set1_ps(-128.0), _mm256_set1_ps(127.0));
    let absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let signm = _mm256_castsi256_ps(_mm256_set1_epi32(i32::MIN));
    let mut sumv = _mm256_setzero_si256();
    let mut i = 0;
    while i < n {
        let v = _mm256_mul_ps(_mm256_loadu_ps(xp.add(i)), invv);
        let t = _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(v);
        let d = _mm256_and_ps(_mm256_sub_ps(v, t), absm);
        let away = _mm256_cmp_ps::<_CMP_GE_OQ>(d, half);
        let step = _mm256_or_ps(one, _mm256_and_ps(v, signm));
        let r = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(_mm256_add_ps(t, _mm256_and_ps(away, step)), offv), cl), ch);
        let qi = _mm256_cvttps_epi32(r);
        sumv = _mm256_add_epi32(sumv, qi);
        // 8 x i32 -> 8 x i8 (the values fit)
        let w16 = _mm_packs_epi32(_mm256_castsi256_si128(qi), _mm256_extracti128_si256::<1>(qi));
        _mm_storel_epi64(qp.add(i) as *mut __m128i, _mm_packs_epi16(w16, w16));
        i += 8;
    }
    let mut sl = [0i32; 8];
    _mm256_storeu_si256(sl.as_mut_ptr() as *mut __m256i, sumv);
    let mut sum: i32 = sl.iter().sum();
    for (o, v) in q[n..].iter_mut().zip(&x[n..]) {
        *o = quant1(*v, inv, off as f32);
        sum += *o as i32;
    }
    (s, off, sum)
}

/// One row of x in 8 bits by `row_rule`: byte = round(x / scale) + offset. Returns the scale,
/// the offset and the sum of the bytes.
pub fn quantize_row(x: &[f32], q: &mut [i8]) -> (f32, i32, i32) {
    debug_assert_eq!(x.len(), q.len());
    #[cfg(target_arch = "x86_64")]
    {
        if crate::fastmath::has_avx512() && std::arch::is_x86_feature_detected!("avx512bw") {
            // SAFETY: the CPU has AVX-512F and BW
            return unsafe { quantize_row_avx512(x, q) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU has AVX2
            return unsafe { quantize_row_avx2(x, q) };
        }
    }
    quantize_row_scalar(x, q)
}

// ---------------------------------------------------------------- the kernels

/// What turns the integer sums of a block into the result, at the end of the last chunk of K.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Fin {
    /// per row of the block: 128 times the sum of the row's bytes (the weights are stored + 128)
    corr: *const i32,
    /// per row of the block: its offset (`row_rule`)
    off: *const i32,
    /// per output of the first panel: the sum of its weights
    wsum: *const i32,
    /// per row of the block: its scale
    sr: *const f32,
    /// per output of the first panel: its scale (16 a panel)
    sc: *const f32,
    /// per output of the first panel: the bias, or null
    bias: *const f32,
    /// the activation the results go through: 0 none, 1 ReLU, 2 SiLU
    act: u8,
}

#[cfg(target_arch = "x86_64")]
mod vnni512 {
    use super::{Fin, NR, PF_HINT, XB};
    use core::arch::x86_64::*;

    /// integer sums to results: (sum - corr) as f32 * scale of the row * scales of the outputs
    /// + bias, then the activation
    #[inline(always)]
    pub(super) unsafe fn finish(acc: __m512i, i: usize, f: &Fin, ws: __m512i, sc: __m512, bias: Option<__m512>) -> __m512 {
        // the sum of byte x weight, from the sum of byte x (weight + 128) and of (byte - offset) x weight
        let c = _mm512_sub_epi32(_mm512_sub_epi32(acc, _mm512_set1_epi32(*f.corr.add(i))), _mm512_mullo_epi32(_mm512_set1_epi32(*f.off.add(i)), ws));
        let v = _mm512_mul_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(c), _mm512_set1_ps(*f.sr.add(i))), sc);
        let v = match bias {
            Some(b) => _mm512_add_ps(v, b),
            None => v,
        };
        match f.act {
            1 => _mm512_max_ps(v, _mm512_setzero_ps()),
            2 => crate::fastmath::silu16(v),
            _ => v,
        }
    }

    /// `MR` rows of x against one panel over `steps` groups of 4 inputs. x: row 0 at `x`, rows
    /// `XB` bytes apart; the panel's 64 bytes of the first step at `w`. y: row 0 at `y`, rows
    /// `y_rs` floats apart; it holds the integer sums so far unless `first`, and receives the
    /// integer sums, or with `fin` the results. `mask`: the outputs that exist. `PF`: at every
    /// step, ask for the weights `pf` bytes after the ones read.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn panel<const MR: usize, const PF: bool>(steps: usize, x: *const i8, w: *const u8, pf: usize, y: *mut f32, y_rs: usize, first: bool, fin: Option<&Fin>, mask: u16) {
        let mut acc = [_mm512_setzero_si512(); MR];
        if !first {
            for i in 0..MR {
                acc[i] = _mm512_maskz_loadu_epi32(mask, y.add(i * y_rs) as *const i32);
            }
        }
        let (mut xp, mut wp) = (x, w);
        let end = x.add(steps * 4);
        while xp < end {
            if PF {
                _mm_prefetch::<PF_HINT>(wp.wrapping_add(pf) as *const i8);
            }
            let wv = _mm512_loadu_si512(wp as *const __m512i);
            for i in 0..MR {
                acc[i] = _mm512_dpbusd_epi32(acc[i], wv, _mm512_set1_epi32((xp.add(i * XB) as *const i32).read_unaligned()));
            }
            xp = xp.add(4);
            wp = wp.add(NR * 4);
        }
        match fin {
            None => {
                for i in 0..MR {
                    _mm512_mask_storeu_epi32(y.add(i * y_rs) as *mut i32, mask, acc[i]);
                }
            }
            Some(f) => {
                let sc = _mm512_maskz_loadu_ps(mask, f.sc);
                let ws = _mm512_maskz_loadu_epi32(mask, f.wsum);
                let bias = if f.bias.is_null() { None } else { Some(_mm512_maskz_loadu_ps(mask, f.bias)) };
                for i in 0..MR {
                    _mm512_mask_storeu_ps(y.add(i * y_rs), mask, finish(acc[i], i, f, ws, sc, bias));
                }
            }
        }
    }

    /// `MR` rows of x against `P` panels: the shapes of few rows. As `panel`; panel j at
    /// `w + j * w_ps` (bytes), its outputs 16 floats on in y, `masks[j]` its outputs that exist.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub unsafe fn block<const MR: usize, const P: usize>(steps: usize, x: *const i8, w: *const u8, w_ps: usize, y: *mut f32, y_rs: usize, first: bool, fin: Option<&Fin>, masks: &[u16]) {
        let mut acc = [[_mm512_setzero_si512(); MR]; P];
        if !first {
            for j in 0..P {
                for i in 0..MR {
                    acc[j][i] = _mm512_maskz_loadu_epi32(masks[j], y.add(i * y_rs + j * NR) as *const i32);
                }
            }
        }
        for l in 0..steps {
            let mut xv = [_mm512_setzero_si512(); MR];
            for i in 0..MR {
                xv[i] = _mm512_set1_epi32((x.add(i * XB + l * 4) as *const i32).read_unaligned());
            }
            for j in 0..P {
                let wv = _mm512_loadu_si512(w.add(j * w_ps + l * NR * 4) as *const __m512i);
                for i in 0..MR {
                    acc[j][i] = _mm512_dpbusd_epi32(acc[j][i], wv, xv[i]);
                }
            }
        }
        for j in 0..P {
            match fin {
                None => {
                    for i in 0..MR {
                        _mm512_mask_storeu_epi32(y.add(i * y_rs + j * NR) as *mut i32, masks[j], acc[j][i]);
                    }
                }
                Some(f) => {
                    let sc = _mm512_maskz_loadu_ps(masks[j], f.sc.add(j * NR));
                    let ws = _mm512_maskz_loadu_epi32(masks[j], f.wsum.add(j * NR));
                    let bias = if f.bias.is_null() { None } else { Some(_mm512_maskz_loadu_ps(masks[j], f.bias.add(j * NR))) };
                    for i in 0..MR {
                        _mm512_mask_storeu_ps(y.add(i * y_rs + j * NR), masks[j], finish(acc[j][i], i, f, ws, sc, bias));
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod vnni256 {
    use super::{Fin, NR, PF_HINT, XB};
    use core::arch::x86_64::*;

    /// the mask of an 8-output half from the low or high byte of a panel's mask
    #[inline(always)]
    unsafe fn half_mask(bits: u16) -> __m256i {
        let b = bits as i32;
        _mm256_setr_epi32(-(b & 1), -((b >> 1) & 1), -((b >> 2) & 1), -((b >> 3) & 1), -((b >> 4) & 1), -((b >> 5) & 1), -((b >> 6) & 1), -((b >> 7) & 1))
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn finish(acc: __m256i, i: usize, f: &Fin, ws: __m256i, sc: __m256, bias: Option<__m256>) -> __m256 {
        let c = _mm256_sub_epi32(_mm256_sub_epi32(acc, _mm256_set1_epi32(*f.corr.add(i))), _mm256_mullo_epi32(_mm256_set1_epi32(*f.off.add(i)), ws));
        let v = _mm256_mul_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(c), _mm256_set1_ps(*f.sr.add(i))), sc);
        let v = match bias {
            Some(b) => _mm256_add_ps(v, b),
            None => v,
        };
        match f.act {
            1 => _mm256_max_ps(v, _mm256_setzero_ps()),
            2 => crate::fastmath::silu8(v),
            _ => v,
        }
    }

    /// As `vnni512::block`, a panel in two halves of 8 outputs (`P` = 1 is the one-panel kernel).
    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub unsafe fn block<const MR: usize, const P: usize, const PF: bool>(steps: usize, x: *const i8, w: *const u8, w_ps: usize, pf: usize, y: *mut f32, y_rs: usize, first: bool, fin: Option<&Fin>, masks: &[u16]) {
        let mut lo = [[_mm256_setzero_si256(); MR]; P];
        let mut hi = [[_mm256_setzero_si256(); MR]; P];
        if !first {
            for j in 0..P {
                for i in 0..MR {
                    lo[j][i] = _mm256_maskload_epi32(y.add(i * y_rs + j * NR) as *const i32, half_mask(masks[j]));
                    hi[j][i] = _mm256_maskload_epi32(y.add(i * y_rs + j * NR + 8) as *const i32, half_mask(masks[j] >> 8));
                }
            }
        }
        for l in 0..steps {
            let mut xv = [_mm256_setzero_si256(); MR];
            for i in 0..MR {
                xv[i] = _mm256_set1_epi32((x.add(i * XB + l * 4) as *const i32).read_unaligned());
            }
            for j in 0..P {
                let wp = w.add(j * w_ps + l * NR * 4);
                if PF {
                    _mm_prefetch::<PF_HINT>(wp.wrapping_add(pf) as *const i8);
                }
                let wl = _mm256_loadu_si256(wp as *const __m256i);
                let wh = _mm256_loadu_si256(wp.add(32) as *const __m256i);
                for i in 0..MR {
                    lo[j][i] = _mm256_dpbusd_avx_epi32(lo[j][i], wl, xv[i]);
                    hi[j][i] = _mm256_dpbusd_avx_epi32(hi[j][i], wh, xv[i]);
                }
            }
        }
        for j in 0..P {
            let (ml, mh) = (half_mask(masks[j]), half_mask(masks[j] >> 8));
            match fin {
                None => {
                    for i in 0..MR {
                        _mm256_maskstore_epi32(y.add(i * y_rs + j * NR) as *mut i32, ml, lo[j][i]);
                        _mm256_maskstore_epi32(y.add(i * y_rs + j * NR + 8) as *mut i32, mh, hi[j][i]);
                    }
                }
                Some(f) => {
                    let (scl, sch) = (_mm256_maskload_ps(f.sc.add(j * NR), ml), _mm256_maskload_ps(f.sc.add(j * NR + 8), mh));
                    let (wsl, wsh) = (_mm256_maskload_epi32(f.wsum.add(j * NR), ml), _mm256_maskload_epi32(f.wsum.add(j * NR + 8), mh));
                    let (bl, bh) = if f.bias.is_null() { (None, None) } else { (Some(_mm256_maskload_ps(f.bias.add(j * NR), ml)), Some(_mm256_maskload_ps(f.bias.add(j * NR + 8), mh))) };
                    for i in 0..MR {
                        _mm256_maskstore_ps(y.add(i * y_rs + j * NR), ml, finish(lo[j][i], i, f, wsl, scl, bl));
                        _mm256_maskstore_ps(y.add(i * y_rs + j * NR + 8), mh, finish(hi[j][i], i, f, wsh, sch, bh));
                    }
                }
            }
        }
    }
}

/// K in equal chunks of at most about `KS` steps.
#[cfg(target_arch = "x86_64")]
fn step_chunk(kq: usize) -> usize {
    let chunks = kq.div_ceil(KS + KS / 4);
    kq.div_ceil(chunks)
}

/// rows a block may hold
#[cfg(target_arch = "x86_64")]
fn max_rows(isa: Isa) -> usize {
    match isa {
        Isa::Vnni512 => MR_MAX,
        Isa::Vnni256 => 6,
    }
}

/// the panels a block of `mr` rows takes at once
#[cfg(target_arch = "x86_64")]
fn shape(isa: Isa, mr: usize) -> usize {
    match isa {
        // vpdpbusd takes five cycles and two start a cycle: ten sums or more keep a core busy
        Isa::Vnni512 => match mr {
            1 => 8,
            2..=3 => 4,
            4..=7 => 2,
            _ => 1,
        },
        // 16 registers of 8 outputs, two a panel
        Isa::Vnni256 => match mr {
            1 => 4,
            2 => 2,
            _ => 1,
        },
    }
}

/// A block of x's rows copied `XB` bytes apart. Only what was copied in is read.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct XBlock(std::mem::MaybeUninit<[i8; MR_MAX * XB]>);

/// One block through the kernel compiled for its shape.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn run_block(isa: Isa, mr: usize, p: usize, steps: usize, x: *const i8, w: *const u8, w_ps: usize, pf: usize, y: *mut f32, y_rs: usize, first: bool, fin: Option<&Fin>, masks: &[u16]) {
    macro_rules! one512 {
        ($($r:literal),+) => {
            match (mr, pf != 0) {
                $(
                    ($r, false) => vnni512::panel::<$r, false>(steps, x, w, 0, y, y_rs, first, fin, masks[0]),
                    ($r, true) => vnni512::panel::<$r, true>(steps, x, w, pf, y, y_rs, first, fin, masks[0]),
                )+
                _ => unreachable!("no kernel for {mr} rows"),
            }
        };
    }
    macro_rules! many512 {
        ($(($r:literal, $q:literal)),+) => {
            match (mr, p) {
                $(($r, $q) => vnni512::block::<$r, $q>(steps, x, w, w_ps, y, y_rs, first, fin, masks),)+
                _ => unreachable!("no kernel for {mr} rows x {p} panels"),
            }
        };
    }
    macro_rules! any256 {
        ($(($r:literal, $q:literal)),+) => {
            match (mr, p, pf != 0) {
                $(
                    ($r, $q, false) => vnni256::block::<$r, $q, false>(steps, x, w, w_ps, 0, y, y_rs, first, fin, masks),
                    ($r, $q, true) => vnni256::block::<$r, $q, true>(steps, x, w, w_ps, pf, y, y_rs, first, fin, masks),
                )+
                _ => unreachable!("no kernel for {mr} rows x {p} panels"),
            }
        };
    }
    match (isa, p) {
        (Isa::Vnni512, 1) => one512!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
        (Isa::Vnni512, _) => many512!((1, 2), (1, 4), (1, 8), (2, 2), (2, 4), (3, 2), (3, 4), (4, 2), (5, 2), (6, 2), (7, 2)),
        (Isa::Vnni256, _) => any256!((1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (3, 1), (4, 1), (5, 1), (6, 1)),
    }
}

/// The rows of a product in 8 bits: `[m][kp]` bytes (kp = K rounded up to 4, the rest zero),
/// each row's scale, its correction (128 times the sum of its bytes) and its offset.
#[cfg(target_arch = "x86_64")]
struct Rows {
    q: *const i8,
    kp: usize,
    scales: *const f32,
    corr: *const i32,
    off: *const i32,
}
// SAFETY: read-only views shared between the threads of one product
#[cfg(target_arch = "x86_64")]
unsafe impl Send for Rows {}
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for Rows {}

/// The panels `p0..p1` of the product, every row: one thread's share (see `f32k::panels_range`).
#[cfg(target_arch = "x86_64")]
unsafe fn panels_range(rows: &Rows, m: usize, w: &PackedQ8, bias: Option<&[f32]>, act: u8, y: *mut f32, p0: usize, p1: usize) {
    let (n, kq, isa) = (w.n, w.kq, w.isa);
    let np = w.panels();
    let ks_max = step_chunk(kq);
    let mr_max = max_rows(isa);
    let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
    let full = [0xFFFFu16; 8];
    let mut xb = XBlock(std::mem::MaybeUninit::uninit());
    let xb = xb.0.as_mut_ptr() as *mut i8;
    let panel_bytes = kq * NR * 4;
    let mut g0 = p0;
    while g0 < p1 {
        let g1 = (g0 + NC).min(p1);
        let mut s0 = 0;
        while s0 < kq {
            let ks = ks_max.min(kq - s0);
            let (first, last) = (s0 == 0, s0 + ks == kq);
            let mut i0 = 0;
            while i0 < m {
                let mr = mr_max.min(m - i0);
                let xs = if mr > 1 {
                    for i in 0..mr {
                        std::ptr::copy_nonoverlapping(rows.q.add((i0 + i) * rows.kp + s0 * 4), xb.add(i * XB), ks * 4);
                    }
                    xb as *const i8
                } else {
                    rows.q.add(i0 * rows.kp + s0 * 4)
                };
                let p_max = shape(isa, mr);
                let mut p = g0;
                while p < g1 {
                    // as many panels as the shape takes: a power of two
                    let mut q = p_max;
                    while q > g1 - p {
                        q /= 2;
                    }
                    let mut masks = full;
                    if p + q == np && n % NR != 0 {
                        masks[q - 1] = (1u16 << (n % NR)) - 1;
                    }
                    let fin = Fin { corr: rows.corr.add(i0), off: rows.off.add(i0), wsum: w.wsum.as_ptr().add(p * NR), sr: rows.scales.add(i0), sc: w.scales.as_ptr().add(p * NR), bias: if bias_ptr.is_null() { bias_ptr } else { bias_ptr.add(p * NR) }, act };
                    // (the bias of the last panel is read through its mask, as the scales are: nothing past n)
                    let pf = if i0 == 0 && m >= PF_ROWS && q == 1 { panel_bytes } else { 0 };
                    run_block(isa, mr, q, ks, xs, w.data.as_ptr().add(p * panel_bytes + s0 * NR * 4), panel_bytes, pf, y.add(i0 * n + p * NR), n, first, if last { Some(&fin) } else { None }, &masks[..q]);
                    p += q;
                }
                i0 += mr;
            }
            s0 += ks;
        }
        g0 = g1;
    }
}

/// 32 rows of x against 32 outputs on the AMX int8 tiles: the integer sums of byte x weight
/// into `c` ([32][32], row after row). x: row 0 at `a`, rows `a_rs` bytes apart, read 64 bytes a
/// step where they lie (a tile load takes its 16 rows at any distance); the two weight tiles of
/// a step at `b0` and `b1`, a kilobyte each, one after the other over the `kb` steps.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe fn tile_block(a: *const i8, a_rs: usize, b0: *const i8, b1: *const i8, kb: usize, next: usize, c: *mut i32) {
    use core::arch::asm;
    use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    asm!("tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3", options(nostack, nomem));
    for k in 0..kb {
        // the weight tiles two steps on, into the first-level cache; in the last steps that is
        // the start of the next block of outputs, `next` bytes further (0: there is none)
        let j = k + 2;
        let ahead = if j < kb { Some(j * TK * NR) } else if next != 0 && j - kb < kb { Some(next + (j - kb) * TK * NR) } else { None };
        if let Some(o) = ahead {
            let mut l = 0;
            while l < TK * NR {
                _mm_prefetch::<_MM_HINT_T0>(b0.wrapping_add(o + l));
                _mm_prefetch::<_MM_HINT_T0>(b1.wrapping_add(o + l));
                l += 64;
            }
        }
        asm!(
            "tileloadd tmm4, [{a0} + {sa}]",
            "tileloadd tmm6, [{b0} + {s}]",
            "tdpbssd tmm0, tmm4, tmm6",
            "tileloadd tmm7, [{b1} + {s}]",
            "tdpbssd tmm1, tmm4, tmm7",
            "tileloadd tmm5, [{a1} + {sa}]",
            "tdpbssd tmm2, tmm5, tmm6",
            "tdpbssd tmm3, tmm5, tmm7",
            a0 = in(reg) a.add(k * TK),
            a1 = in(reg) a.add(16 * a_rs + k * TK),
            sa = in(reg) a_rs,
            b0 = in(reg) b0.add(k * TK * NR),
            b1 = in(reg) b1.add(k * TK * NR),
            s = in(reg) 64usize,
            options(nostack, readonly)
        );
    }
    asm!(
        "tilestored [{c00} + {sc}], tmm0",
        "tilestored [{c01} + {sc}], tmm1",
        "tilestored [{c10} + {sc}], tmm2",
        "tilestored [{c11} + {sc}], tmm3",
        c00 = in(reg) c,
        c01 = in(reg) c.add(16),
        c10 = in(reg) c.add(16 * 32),
        c11 = in(reg) c.add(16 * 32 + 16),
        sc = in(reg) 128usize,
        options(nostack)
    );
}

/// The integer sums of a tile block to results in y, as the VNNI kernels' last step does it.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn tile_finish(c: *const i32, n_rows: usize, fin: &Fin, y: *mut f32, y_rs: usize, masks: [u16; 2]) {
    use core::arch::x86_64::*;
    for j in 0..2 {
        if masks[j] == 0 {
            continue;
        }
        let sc = _mm512_maskz_loadu_ps(masks[j], fin.sc.add(j * NR));
        let ws = _mm512_maskz_loadu_epi32(masks[j], fin.wsum.add(j * NR));
        let bias = if fin.bias.is_null() { None } else { Some(_mm512_maskz_loadu_ps(masks[j], fin.bias.add(j * NR))) };
        for i in 0..n_rows {
            let acc = _mm512_loadu_si512(c.add(i * 32 + j * NR) as *const __m512i);
            _mm512_mask_storeu_ps(y.add(i * y_rs + j * NR), masks[j], vnni512::finish(acc, i, fin, ws, sc, bias));
        }
    }
}

/// The blocks `b0..b1` of 32 outputs of the product on the AMX tiles, every row: one thread's
/// share. The weight tiles hold the weights themselves, so nothing is taken off for a +128.
#[cfg(target_arch = "x86_64")]
unsafe fn tiles_range(rows: &Rows, m: usize, w: &PackedQ8, tiles: &AVec<i8>, bias: Option<&[f32]>, act: u8, y: *mut f32, b0: usize, b1: usize) {
    #[repr(C, align(64))]
    struct Sums(std::mem::MaybeUninit<[i32; 32 * 32]>);
    static NOTHING: [i32; 32] = [0; 32];
    crate::amx::ensure_tiles();
    let n = w.n;
    let kb = w.k.div_ceil(TK);
    let bias_ptr = bias.map_or(std::ptr::null(), |b| b.as_ptr());
    let mut sums = Sums(std::mem::MaybeUninit::uninit());
    let sp = sums.0.as_mut_ptr() as *mut i32;
    for nbi in b0..b1 {
        let c0 = nbi * 32;
        let cols = (n - c0).min(32);
        let masks = [if cols >= 16 { 0xFFFFu16 } else { (1u16 << cols) - 1 }, if cols >= 32 { 0xFFFF } else if cols > 16 { (1u16 << (cols - 16)) - 1 } else { 0 }];
        let (t0, t1) = (tiles.as_ptr().add(2 * nbi * kb * TK * NR), tiles.as_ptr().add((2 * nbi + 1) * kb * TK * NR));
        let mut r0 = 0;
        while r0 < m {
            // (only the last block of rows runs on into the next block of outputs)
            let next = if r0 + 32 >= m && nbi + 1 < b1 { 2 * kb * TK * NR } else { 0 };
            tile_block(rows.q.add(r0 * rows.kp), rows.kp, t0, t1, kb, next, sp);
            let fin = Fin { corr: NOTHING.as_ptr(), off: rows.off.add(r0), wsum: w.wsum.as_ptr().add(c0), sr: rows.scales.add(r0), sc: w.scales.as_ptr().add(c0), bias: if bias_ptr.is_null() { bias_ptr } else { bias_ptr.add(c0) }, act };
            tile_finish(sp, (m - r0).min(32), &fin, y.add(r0 * n + c0), n, masks);
            r0 += 32;
        }
    }
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    /// the rows of the last product in 8 bits, kept for the next one (bytes, scales, corrections and offsets)
    static SCRATCH: std::cell::Cell<(Vec<i8>, Vec<f32>, Vec<i32>)> = const { std::cell::Cell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// y[m, n] = x[m, k] · Wᵀ + bias in 8 bits (see the module's first lines).
pub fn linear_q8(x: &[f32], m: usize, w: &PackedQ8, bias: Option<&[f32]>, y: &mut [f32]) {
    linear_q8_with(x, m, w, bias, crate::amx::Act::None, y, true)
}

/// y = act(x · Wᵀ + bias): the activation is applied where the results leave the registers, a
/// register of 16 (or 8) results at a time, on the thread that computed them.
pub fn linear_q8_act(x: &[f32], m: usize, w: &PackedQ8, bias: Option<&[f32]>, act: crate::amx::Act, y: &mut [f32]) {
    linear_q8_with(x, m, w, bias, act, y, true)
}

/// `linear_q8` on the calling thread alone (for a caller that is itself one task of the pool).
pub fn linear_q8_st(x: &[f32], m: usize, w: &PackedQ8, bias: Option<&[f32]>, y: &mut [f32]) {
    linear_q8_with(x, m, w, bias, crate::amx::Act::None, y, false)
}

fn linear_q8_with(x: &[f32], m: usize, w: &PackedQ8, bias: Option<&[f32]>, act: crate::amx::Act, y: &mut [f32], threads: bool) {
    let (n, k) = (w.n, w.k);
    assert_eq!(x.len(), m * k, "x is [m][k]");
    assert_eq!(y.len(), m * n, "y is [m][n]");
    if let Some(b) = bias {
        assert_eq!(b.len(), n);
    }
    if m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // the tiles read rows of whole 64-byte steps, 32 rows at a time (what lies past the last
        // row is read and not used)
        let on_tiles = w.tiles.is_some() && m >= TILE_ROWS;
        let kp = if on_tiles { w.k.div_ceil(TK) * TK } else { w.kq * 4 };
        let m_buf = if on_tiles { m.div_ceil(32) * 32 } else { m };
        let nthreads = if threads { crate::pool::threads() } else { 1 };
        let (mut q, mut scales, mut corr) = SCRATCH.with(|s| s.take());
        // (no need to clear: every byte, scale and correction that is used is written below)
        if q.len() < m_buf * kp + 64 {
            q.resize(m_buf * kp + 64, 0);
        }
        if scales.len() < m {
            scales.resize(m, 0.0);
        }
        // (the corrections of the m rows, then their offsets)
        if corr.len() < 2 * m {
            corr.resize(2 * m, 0);
        }
        {
            let (qp, sp, cp) = (SendPtr(q.as_mut_ptr()), SendPtr(scales.as_mut_ptr()), SendPtr(corr.as_mut_ptr()));
            let quant = |r0: usize, r1: usize| {
                let (qp, sp, cp) = (&qp, &sp, &cp);
                for r in r0..r1 {
                    // SAFETY: row r's bytes, scale and correction belong to this task alone
                    unsafe {
                        let dst = std::slice::from_raw_parts_mut(qp.0.add(r * kp), kp);
                        let (s, off, sum) = quantize_row(&x[r * k..(r + 1) * k], &mut dst[..k]);
                        // (the bytes past K meet weights stored as 128, i.e. 0, but count in the
                        // correction: they are zero)
                        dst[k..].fill(0);
                        *sp.0.add(r) = s;
                        *cp.0.add(r) = 128 * sum;
                        *cp.0.add(m + r) = off;
                    }
                }
            };
            if nthreads > 1 && m >= 16 && m * k >= (1 << 16) {
                crate::pool::run_chunks(m, 4, quant);
            } else {
                quant(0, m);
            }
        }
        let act = match act {
            crate::amx::Act::None => 0u8,
            crate::amx::Act::Relu => 1,
            crate::amx::Act::Silu => 2,
        };
        // SAFETY: corr holds 2 * m values
        let rows = Rows { q: q.as_ptr(), kp, scales: scales.as_ptr(), corr: corr.as_ptr(), off: unsafe { corr.as_ptr().add(m) } };
        let np = w.panels();
        let yp = SendPtr(y.as_mut_ptr());
        if let (Some(tiles), true) = (&w.tiles, on_tiles) {
            let nb = n.div_ceil(32);
            if nthreads <= 1 || nb < 2 || m * n * k < (1 << 22) {
                // SAFETY: the blocks cover y's columns; the row buffer holds whole blocks of 32 rows
                unsafe { tiles_range(&rows, m, w, tiles, bias, act, yp.0, 0, nb) };
            } else {
                let t = nthreads.min(nb);
                crate::pool::run_static_n(t, |j| {
                    let (rows, yp) = (&rows, &yp);
                    // SAFETY: the ranges are disjoint ranges of blocks, i.e. of y's columns
                    unsafe { tiles_range(rows, m, w, tiles, bias, act, yp.0, j * nb / t, (j + 1) * nb / t) };
                });
            }
        } else if nthreads <= 1 || np < 2 || (m > 16 && m * n * k < (1 << 22)) || (m <= 16 && n * k < (1 << 17)) {
            // SAFETY: the panels cover y's columns; the sizes were checked above
            unsafe { panels_range(&rows, m, w, bias, act, yp.0, 0, np) };
        } else if m <= 16 {
            // few rows: every thread always takes the same slice of the weight (see `f32k`)
            let t = crate::pool::dec_threads().min(np);
            crate::pool::run_static_n(t, |j| {
                let (rows, yp) = (&rows, &yp);
                // SAFETY: thread j writes the columns of its panels only
                unsafe { panels_range(rows, m, w, bias, act, yp.0, j * np / t, (j + 1) * np / t) };
            });
        } else {
            // one range of panels a thread (a product is over in tens of microseconds: handing
            // out smaller pieces costs more than an uneven split loses)
            let t = nthreads.min(np);
            crate::pool::run_static_n(t, |j| {
                let (rows, yp) = (&rows, &yp);
                // SAFETY: the ranges are disjoint ranges of panels, i.e. of y's columns
                unsafe { panels_range(rows, m, w, bias, act, yp.0, j * np / t, (j + 1) * np / t) };
            });
        }
        SCRATCH.with(|s| s.set((q, scales, corr)));
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (x, bias, act, y, threads);
        unreachable!("PackedQ8 is only made on x86-64");
    }
}

#[cfg(target_arch = "x86_64")]
struct SendPtr<T>(*mut T);
// SAFETY: the pointers are shared between the threads of one product, which write disjoint parts
#[cfg(target_arch = "x86_64")]
unsafe impl<T> Send for SendPtr<T> {}
#[cfg(target_arch = "x86_64")]
unsafe impl<T> Sync for SendPtr<T> {}

#[cfg(test)]
mod tests {
    use super::*;

    /// the product as the module's first lines define it, one value at a time
    #[cfg(target_arch = "x86_64")]
    fn reference(x: &[f32], m: usize, w: &[f32], n: usize, k: usize, b: Option<&[f32]>) -> Vec<f32> {
        let (wq, ws) = crate::amx::quantize_rows_i8(w, n, k);
        let mut y = vec![0f32; m * n];
        let mut q = vec![0i8; k];
        for i in 0..m {
            let (s, off, _) = quantize_row_scalar(&x[i * k..(i + 1) * k], &mut q);
            for o in 0..n {
                // a byte stands for (byte - offset) steps of the row's scale
                let c: i32 = (0..k).map(|l| (q[l] as i32 - off) * wq[o * k + l] as i32).sum();
                let v = c as f32 * s * ws[o];
                y[i * n + o] = match b {
                    Some(b) => v + b[o],
                    None => v,
                };
            }
        }
        y
    }

    /// `tiles`: on the AMX tiles where the product has the rows for them (a CPU with AMX), else
    /// on the VNNI kernels of `isa` whatever the CPU has
    #[cfg(target_arch = "x86_64")]
    fn check(isa: Isa, tiles: bool, m: usize, n: usize, k: usize, with_bias: bool) {
        // rows of both signs, rows that are never negative (every third) and one of zeros
        let x: Vec<f32> = (0..m * k)
            .map(|i| {
                let (r, v) = (i / k, ((i * 37 % 101) as f32 - 50.0) * 0.013 * (1.0 + (i / k) as f32));
                if r == 4 { 0.0 } else if r % 3 == 1 { v.abs() } else { v }
            })
            .collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 53 % 89) as f32 - 44.0) * 0.007).collect();
        let b: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.3 - 1.0).collect();
        let bias = with_bias.then_some(&b[..]);
        let mut packed = PackedQ8::pack(&w, n, k).expect("a CPU with VNNI");
        packed.isa = isa;
        if !tiles {
            packed.tiles = None;
        }
        let mut y = vec![7.0f32; m * n];
        linear_q8(&x, m, &packed, bias, &mut y);
        let want = reference(&x, m, &w, n, k, bias);
        for (i, (a, b)) in y.iter().zip(&want).enumerate() {
            assert!(a.to_bits() == b.to_bits(), "{isa:?} tiles {tiles} {m}x{n}x{k} bias {with_bias}: y[{i}] = {a}, want {b}");
        }
    }

    #[test]
    fn the_kernels_give_the_integer_product_exactly() {
        #[cfg(target_arch = "x86_64")]
        {
            let mut isas = Vec::new();
            if std::arch::is_x86_feature_detected!("avx512vnni") && std::arch::is_x86_feature_detected!("avx512bw") {
                isas.push(Isa::Vnni512);
            }
            if std::arch::is_x86_feature_detected!("avxvnni") {
                isas.push(Isa::Vnni256);
            }
            // (the tiles, where the CPU has them, give the same numbers: checked with the first set)
            let amx = crate::amx::amx_available();
            for (i, isa) in isas.into_iter().enumerate() {
                for tiles in [false, true] {
                    if tiles && !(amx && i == 0) {
                        continue;
                    }
                    // every row-block shape, a partial last panel, K not a multiple of 4 or 64, one and several chunks of K
                    for m in [1usize, 2, 3, 4, 5, 6, 7, 8, 13, 24, 25, 31, 32, 33, 50, 64, 70] {
                        for (n, k) in [(1usize, 1usize), (5, 3), (16, 32), (17, 33), (40, 64), (129, 70), (300, 700), (640, 96), (70, 1536), (33, 2050)] {
                            check(isa, tiles, m, n, k, true);
                            check(isa, tiles, m, n, k, false);
                        }
                    }
                    // more than a group of panels, and enough work for the threads
                    check(isa, tiles, 60, 1100, 384, true);
                    check(isa, tiles, 3, 1100, 1300, true);
                    check(isa, tiles, 300, 640, 2048, true);
                }
            }
        }
    }

    /// an activation as the kernels apply it: a register of results at a time from the start of a row
    #[cfg(target_arch = "x86_64")]
    fn activate(isa: Isa, act: crate::amx::Act, y: &mut [f32], n: usize) {
        use core::arch::x86_64::*;
        for row in y.chunks_exact_mut(n) {
            for part in row.chunks_mut(NR) {
                let mut v = [0f32; NR];
                v[..part.len()].copy_from_slice(part);
                // SAFETY: the test only runs an instruction set the CPU has
                unsafe {
                    match (act, isa) {
                        (crate::amx::Act::None, _) => {}
                        (crate::amx::Act::Relu, _) => v.iter_mut().for_each(|x| *x = _mm_cvtss_f32(_mm_max_ss(_mm_set_ss(*x), _mm_setzero_ps()))),
                        (crate::amx::Act::Silu, Isa::Vnni512) => _mm512_storeu_ps(v.as_mut_ptr(), crate::fastmath::silu16(_mm512_loadu_ps(v.as_ptr()))),
                        (crate::amx::Act::Silu, Isa::Vnni256) => {
                            _mm256_storeu_ps(v.as_mut_ptr(), crate::fastmath::silu8(_mm256_loadu_ps(v.as_ptr())));
                            _mm256_storeu_ps(v.as_mut_ptr().add(8), crate::fastmath::silu8(_mm256_loadu_ps(v.as_ptr().add(8))));
                        }
                    }
                }
                part.copy_from_slice(&v[..part.len()]);
            }
        }
    }

    #[test]
    fn the_activation_is_applied_to_the_same_results() {
        #[cfg(target_arch = "x86_64")]
        {
            let mut isas = Vec::new();
            if std::arch::is_x86_feature_detected!("avx512vnni") && std::arch::is_x86_feature_detected!("avx512bw") {
                isas.push(Isa::Vnni512);
            }
            if std::arch::is_x86_feature_detected!("avxvnni") {
                isas.push(Isa::Vnni256);
            }
            for isa in isas {
                for (m, n, k) in [(1usize, 40usize, 64usize), (7, 129, 70), (50, 300, 700), (60, 1100, 384)] {
                    let x: Vec<f32> = (0..m * k).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
                    let w: Vec<f32> = (0..n * k).map(|i| ((i * 53 % 89) as f32 - 44.0) * 0.007).collect();
                    let b: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.3 - 1.0).collect();
                    let mut packed = PackedQ8::pack(&w, n, k).expect("a CPU with VNNI");
                    packed.isa = isa;
                    if isa == Isa::Vnni256 {
                        packed.tiles = None; // (the tiles finish with 16 results a register)
                    }
                    for act in [crate::amx::Act::Relu, crate::amx::Act::Silu] {
                        let mut want = reference(&x, m, &w, n, k, Some(&b));
                        activate(isa, act, &mut want, n);
                        let mut y = vec![7.0f32; m * n];
                        linear_q8_act(&x, m, &packed, Some(&b), act, &mut y);
                        for (i, (a, b)) in y.iter().zip(&want).enumerate() {
                            assert!(a.to_bits() == b.to_bits(), "{isa:?} {m}x{n}x{k}: y[{i}] = {a}, want {b}");
                        }
                    }
                }
            }
            // the two widths of SiLU give the same bits, so do the two kernels
            if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                use core::arch::x86_64::*;
                let v: Vec<f32> = (0..16 * 64).map(|i| ((i * 7919 % 4001) as f32 - 2000.0) * 0.006).collect();
                for c in v.chunks_exact(16) {
                    let (mut a, mut b) = ([0f32; 16], [0f32; 16]);
                    // SAFETY: both instruction sets were detected
                    unsafe {
                        _mm512_storeu_ps(a.as_mut_ptr(), crate::fastmath::silu16(_mm512_loadu_ps(c.as_ptr())));
                        _mm256_storeu_ps(b.as_mut_ptr(), crate::fastmath::silu8(_mm256_loadu_ps(c.as_ptr())));
                        _mm256_storeu_ps(b.as_mut_ptr().add(8), crate::fastmath::silu8(_mm256_loadu_ps(c.as_ptr().add(8))));
                    }
                    assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
                }
            }
        }
    }

    #[test]
    fn rows_are_quantised_as_the_plain_rule_says() {
        // halves, values that round to the ends, a row of zeros, tails that are not a whole register
        for len in [1usize, 7, 8, 15, 16, 17, 31, 64, 100, 257] {
            for seed in 0..6usize {
                let x: Vec<f32> = (0..len)
                    .map(|i| match seed {
                        0 => 0.0,
                        1 => (i as f32 - len as f32 / 2.0) * 0.5,
                        2 => ((i * 7919 + 13) % 2001) as f32 / 1000.0 - 1.0,
                        3 => if i == 0 { 127.0 } else { i as f32 + 0.5 },
                        4 => -(((i * 104729) % 977) as f32) * 1e-3,
                        _ => ((i * 31 % 255) as f32 - 127.0) * 3.7e-5,
                    })
                    .collect();
                let (mut q, mut want) = (vec![0i8; len], vec![0i8; len]);
                let (s, off, sum) = quantize_row(&x, &mut q);
                let (ws, woff, wsum) = quantize_row_scalar(&x, &mut want);
                assert_eq!((s.to_bits(), off, sum), (ws.to_bits(), woff, wsum), "len {len} seed {seed}");
                assert_eq!(q, want, "len {len} seed {seed}");
                // zero is a step of the row: it comes back as zero
                if let Some(z) = x.iter().position(|v| *v == 0.0) {
                    assert_eq!(q[z] as i32, off, "len {len} seed {seed}");
                }
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    let mut q2 = vec![0i8; len];
                    let (s2, off2, sum2) = unsafe { quantize_row_avx2(&x, &mut q2) };
                    assert_eq!((s2.to_bits(), off2, sum2, &q2), (ws.to_bits(), woff, wsum, &want), "avx2 len {len} seed {seed}");
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn chunks_of_k_fit_the_row_buffer() {
        for kq in 1..3000 {
            assert!(step_chunk(kq) * 4 <= XB, "{kq}");
        }
        assert_eq!(step_chunk(256), 256);
        assert_eq!(step_chunk(384), 192);
        assert_eq!(step_chunk(512), 256);
    }
}
