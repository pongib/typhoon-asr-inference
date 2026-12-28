//! Packed f32 kernels for the linear layers: what an x86-64 CPU without AMX runs.
//!
//! y[M, N] = x[M, K] · Wᵀ + b in plain f32 (nothing is rounded to fewer bits). The weight is
//! packed once, when the model is loaded, into panels of 16 outputs: `[N / 16][K][16]`, so the
//! kernel reads it as one stream of 64 bytes a step. A general-purpose GEMM has to rearrange
//! both operands on every call (and this weight comes to it transposed); for a layer that is
//! multiplied thousands of times that is most of its time.
//!
//! The micro-kernel keeps a block of `MR` rows of x against `P` panels in registers: per input
//! `l` it loads each panel's 16 weights once and adds them, scaled by x[i][l], to the
//! accumulator of every row. AVX-512: up to 24 accumulators of 16 floats, the scalar broadcast
//! from memory inside the FMA. AVX2: a panel is two halves of 8, up to 6 rows. A product of few
//! rows (the decoder multiplies one vector at a time) takes several panels at once instead, so
//! that there are still eight independent accumulators and the FMA units stay busy.
//!
//! Blocking: K in chunks of about 256 inputs and N in groups of 32 panels, so that the weights
//! of a group (512 KB) stay in the second-level cache while the rows of x go by. The rows of a
//! block are first copied, a chunk of K at a time, to a small buffer in which they lie a fixed
//! number of floats apart (`XS`): the kernel then reaches every row at a constant offset from
//! one moving pointer, and the rows cannot push each other out of the first-level cache
//! whatever K is. The first block of rows of a product of eight rows or more asks for the
//! weights a panel ahead of reading them (`PF_HINT`). Threads split the panels; each writes its
//! own columns of y.
//!
//! The attention products (`sgemm::gemm_bk`) run on the same kernels through `gemm_rows`.
//!
//! The instruction set is found at run time (`isa`): AVX-512F, else AVX2 with FMA, else none
//! (the caller keeps its portable path). `TYPHOON_F32_ISA=avx2|avx512|off` overrides it.

use crate::aligned::AVec;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::_MM_HINT_T1;
use std::sync::OnceLock;

/// outputs a panel
pub const NR: usize = 16;
/// inputs a chunk, about (see `k_chunk`; a chunk is never longer than `XS`). Measured on a
/// Sapphire Rapids core with the three models: 128 and 192 inputs and groups of 16 or 64 panels
/// are within 3 % of these, mostly below.
#[cfg(target_arch = "x86_64")]
const KC: usize = 256;
/// panels a group
#[cfg(target_arch = "x86_64")]
const NC: usize = 32;
/// Floats between two rows of a block's copy of x: whole cache lines, an odd number of them (so
/// the rows fall into different sets of the first-level cache), and no fewer than a chunk of K.
///
/// It is a constant on purpose. With the rows where the caller has them, K floats apart, the
/// 24 row addresses of a step are 24 values the compiler cannot keep in 16 registers; it derived
/// each from the one before with an addition, and that chain of 24 additions, not the two FMA
/// units, set the pace: 13 multiply-adds a cycle of the 32 a Sapphire Rapids core can do. From
/// a constant distance every address is the moving pointer plus a number written into the
/// instruction: 27 a cycle on the same core.
#[cfg(target_arch = "x86_64")]
const XS: usize = 336;
// (the longest chunk `k_chunk` makes, and an odd number of cache lines)
#[cfg(target_arch = "x86_64")]
const _: () = assert!(KC + KC / 4 <= XS && XS % 16 == 0 && (XS / 16) % 2 == 1);
/// How the kernel asks for weights ahead of reading them: into the second-level cache. A model's
/// weights are far larger than the caches, so when a layer comes round again its weights are
/// back in memory, and the first block of rows of a product reads them as fast as memory hands
/// them over. That block therefore requests, at every step, the weights it will need one panel
/// later; the blocks after it find them in the cache. For a product of few rows (one block)
/// that is the whole product. (Into the first-level cache instead, or two and three panels
/// ahead: the same or slower.)
#[cfg(target_arch = "x86_64")]
const PF_HINT: i32 = _MM_HINT_T1;
/// Rows a product has to have for its first block to ask ahead. With fewer the block reads
/// several panels at once and is as fast as the cache hands them over; there the requests only
/// add work, and the products of that kind that matter (a decoder that multiplies one vector at
/// a time) have their weights in the cache already: with the requests its decoding took a fifth
/// longer.
#[cfg(target_arch = "x86_64")]
const PF_ROWS: usize = 8;
/// rows a block may hold, on any instruction set
#[cfg(target_arch = "x86_64")]
const MR_MAX: usize = 24;

/// A block's copy of x: `MR_MAX` rows, `XS` floats apart. Only what was copied in is read.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct XBlock(std::mem::MaybeUninit<[f32; MR_MAX * XS]>);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Isa {
    Avx512,
    Avx2,
}

impl Isa {
    pub fn name(self) -> &'static str {
        match self {
            Isa::Avx512 => "AVX-512",
            Isa::Avx2 => "AVX2",
        }
    }
}

/// The instruction set the packed kernels run on, or None when the CPU has neither.
pub fn isa() -> Option<Isa> {
    static ISA: OnceLock<Option<Isa>> = OnceLock::new();
    *ISA.get_or_init(|| {
        let want = std::env::var("TYPHOON_F32_ISA").unwrap_or_default();
        if want == "off" {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        {
            let avx2 = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
            if crate::fastmath::has_avx512() {
                return Some(Isa::Avx512);
            }
            if avx2 {
                return Some(Isa::Avx2);
            }
        }
        None
    })
}

/// A weight [N][K] packed for the kernels: panels of 16 outputs, each `[K][16]` (the last panel
/// padded with zeros).
pub struct PackedF32 {
    pub n: usize,
    pub k: usize,
    isa: Isa,
    data: AVec<f32>,
}

impl PackedF32 {
    /// None when the CPU has no instruction set the kernels are written for.
    pub fn pack(w: &[f32], n: usize, k: usize) -> Option<Self> {
        let isa = isa()?;
        if n == 0 || k == 0 {
            return None;
        }
        assert_eq!(w.len(), n * k);
        let np = n.div_ceil(NR);
        let mut data: AVec<f32> = AVec::zeroed(np * k * NR);
        for (o, row) in w.chunks_exact(k).enumerate() {
            let base = (o / NR) * k * NR + o % NR;
            for (l, v) in row.iter().enumerate() {
                data[base + l * NR] = *v;
            }
        }
        Some(PackedF32 { n, k, isa, data })
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    #[cfg(target_arch = "x86_64")]
    fn panels(&self) -> usize {
        self.n.div_ceil(NR)
    }

    /// One weight row back (for the code that reads a single output's weights).
    pub fn row(&self, o: usize, out: &mut [f32]) {
        let base = (o / NR) * self.k * NR + o % NR;
        for (l, v) in out.iter_mut().enumerate() {
            *v = self.data[base + l * NR];
        }
    }
}

/// K in equal chunks of at most about `KC` inputs.
#[cfg(target_arch = "x86_64")]
fn k_chunk(k: usize) -> usize {
    let chunks = k.div_ceil(KC + KC / 4);
    k.div_ceil(chunks)
}

/// what the accumulators start from
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
enum Init {
    Zero,
    /// the bias, 16 values a panel
    Bias(*const f32),
    /// what y holds (a later chunk of K)
    Y,
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{Init, NR, PF_HINT, XS};
    use core::arch::x86_64::*;

    /// `MR` rows of x against one panel over `kc` inputs. x: row 0 at `x`, rows `XS` floats
    /// apart; the panel's 16 weights of the first input at `w`, of the next one `w_step` floats
    /// on; y: row 0 at `y`, rows `y_rs` apart; `mask`: the outputs that exist (y is not touched
    /// outside them). `PF`: at every step, ask for the weights `pf` floats after the ones read
    /// (`PF_HINT`). `MASKED`: w is not a packed panel and ends with the outputs that exist, so
    /// it is read through the mask as well.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn panel<const MR: usize, const PF: bool, const MASKED: bool>(kc: usize, x: *const f32, w: *const f32, w_step: usize, pf: usize, y: *mut f32, y_rs: usize, init: Init, mask: u16) {
        let mut acc = [_mm512_setzero_ps(); MR];
        match init {
            Init::Zero => {}
            Init::Bias(b) => {
                let bv = _mm512_maskz_loadu_ps(mask, b);
                for i in 0..MR {
                    acc[i] = bv;
                }
            }
            Init::Y => {
                for i in 0..MR {
                    acc[i] = _mm512_maskz_loadu_ps(mask, y.add(i * y_rs));
                }
            }
        }
        // (two moving pointers and constant offsets: see `XS`)
        let (mut xp, mut wp) = (x, w);
        let end = x.add(kc);
        while xp < end {
            if PF {
                _mm_prefetch::<PF_HINT>(wp.wrapping_add(pf) as *const i8);
            }
            let wv = if MASKED { _mm512_maskz_loadu_ps(mask, wp) } else { _mm512_loadu_ps(wp) };
            for i in 0..MR {
                acc[i] = _mm512_fmadd_ps(_mm512_set1_ps(*xp.add(i * XS)), wv, acc[i]);
            }
            xp = xp.add(1);
            wp = wp.add(w_step);
        }
        for i in 0..MR {
            _mm512_mask_storeu_ps(y.add(i * y_rs), mask, acc[i]);
        }
    }

    /// `MR` rows of x against `P` panels of a packed weight over `kc` inputs: the shapes of few
    /// rows. x as for `panel`; panel j at `w + j * w_ps`, 16 floats an input; y: row 0 of panel
    /// 0 at `y`, rows `y_rs` apart; `masks[j]`: the outputs of panel j that exist.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn block<const MR: usize, const P: usize>(kc: usize, x: *const f32, w: *const f32, w_ps: usize, y: *mut f32, y_rs: usize, init: Init, masks: &[u16]) {
        let mut acc = [[_mm512_setzero_ps(); MR]; P];
        match init {
            Init::Zero => {}
            Init::Bias(b) => {
                for j in 0..P {
                    let bv = _mm512_maskz_loadu_ps(masks[j], b.add(j * NR));
                    for i in 0..MR {
                        acc[j][i] = bv;
                    }
                }
            }
            Init::Y => {
                for j in 0..P {
                    for i in 0..MR {
                        acc[j][i] = _mm512_maskz_loadu_ps(masks[j], y.add(i * y_rs + j * NR));
                    }
                }
            }
        }
        for l in 0..kc {
            for j in 0..P {
                let wv = _mm512_loadu_ps(w.add(j * w_ps + l * NR));
                for i in 0..MR {
                    acc[j][i] = _mm512_fmadd_ps(_mm512_set1_ps(*x.add(i * XS + l)), wv, acc[j][i]);
                }
            }
        }
        for j in 0..P {
            for i in 0..MR {
                _mm512_mask_storeu_ps(y.add(i * y_rs + j * NR), masks[j], acc[j][i]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Init, NR, PF_HINT, XS};
    use core::arch::x86_64::*;

    /// the mask of an 8-float half from the low or high byte of a panel's mask
    #[inline(always)]
    unsafe fn half_mask(bits: u16) -> __m256i {
        let b = bits as i32;
        _mm256_setr_epi32(-(b & 1), -((b >> 1) & 1), -((b >> 2) & 1), -((b >> 3) & 1), -((b >> 4) & 1), -((b >> 5) & 1), -((b >> 6) & 1), -((b >> 7) & 1))
    }

    /// As `avx512::panel`, the panel in two halves of 8 floats.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn panel<const MR: usize, const PF: bool, const MASKED: bool>(kc: usize, x: *const f32, w: *const f32, w_step: usize, pf: usize, y: *mut f32, y_rs: usize, init: Init, mask: u16) {
        let (ml, mh) = (half_mask(mask), half_mask(mask >> 8));
        let mut lo = [_mm256_setzero_ps(); MR];
        let mut hi = [_mm256_setzero_ps(); MR];
        match init {
            Init::Zero => {}
            Init::Bias(b) => {
                let (bl, bh) = (_mm256_maskload_ps(b, ml), _mm256_maskload_ps(b.add(8), mh));
                for i in 0..MR {
                    lo[i] = bl;
                    hi[i] = bh;
                }
            }
            Init::Y => {
                for i in 0..MR {
                    lo[i] = _mm256_maskload_ps(y.add(i * y_rs), ml);
                    hi[i] = _mm256_maskload_ps(y.add(i * y_rs + 8), mh);
                }
            }
        }
        let (mut xp, mut wp) = (x, w);
        let end = x.add(kc);
        while xp < end {
            if PF {
                _mm_prefetch::<PF_HINT>(wp.wrapping_add(pf) as *const i8);
            }
            let (wl, wh) = if MASKED { (_mm256_maskload_ps(wp, ml), _mm256_maskload_ps(wp.add(8), mh)) } else { (_mm256_loadu_ps(wp), _mm256_loadu_ps(wp.add(8))) };
            for i in 0..MR {
                let xv = _mm256_broadcast_ss(&*xp.add(i * XS));
                lo[i] = _mm256_fmadd_ps(xv, wl, lo[i]);
                hi[i] = _mm256_fmadd_ps(xv, wh, hi[i]);
            }
            xp = xp.add(1);
            wp = wp.add(w_step);
        }
        if mask == 0xFFFF {
            for i in 0..MR {
                _mm256_storeu_ps(y.add(i * y_rs), lo[i]);
                _mm256_storeu_ps(y.add(i * y_rs + 8), hi[i]);
            }
        } else {
            for i in 0..MR {
                _mm256_maskstore_ps(y.add(i * y_rs), ml, lo[i]);
                _mm256_maskstore_ps(y.add(i * y_rs + 8), mh, hi[i]);
            }
        }
    }

    /// As `avx512::block`, a panel in two halves of 8 floats.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn block<const MR: usize, const P: usize>(kc: usize, x: *const f32, w: *const f32, w_ps: usize, y: *mut f32, y_rs: usize, init: Init, masks: &[u16]) {
        let mut lo = [[_mm256_setzero_ps(); MR]; P];
        let mut hi = [[_mm256_setzero_ps(); MR]; P];
        match init {
            Init::Zero => {}
            Init::Bias(b) => {
                for j in 0..P {
                    let (bl, bh) = (_mm256_maskload_ps(b.add(j * NR), half_mask(masks[j])), _mm256_maskload_ps(b.add(j * NR + 8), half_mask(masks[j] >> 8)));
                    for i in 0..MR {
                        lo[j][i] = bl;
                        hi[j][i] = bh;
                    }
                }
            }
            Init::Y => {
                for j in 0..P {
                    for i in 0..MR {
                        lo[j][i] = _mm256_maskload_ps(y.add(i * y_rs + j * NR), half_mask(masks[j]));
                        hi[j][i] = _mm256_maskload_ps(y.add(i * y_rs + j * NR + 8), half_mask(masks[j] >> 8));
                    }
                }
            }
        }
        for l in 0..kc {
            for j in 0..P {
                let wl = _mm256_loadu_ps(w.add(j * w_ps + l * NR));
                let wh = _mm256_loadu_ps(w.add(j * w_ps + l * NR + 8));
                for i in 0..MR {
                    let xv = _mm256_broadcast_ss(&*x.add(i * XS + l));
                    lo[j][i] = _mm256_fmadd_ps(xv, wl, lo[j][i]);
                    hi[j][i] = _mm256_fmadd_ps(xv, wh, hi[j][i]);
                }
            }
        }
        for j in 0..P {
            if masks[j] == 0xFFFF {
                for i in 0..MR {
                    _mm256_storeu_ps(y.add(i * y_rs + j * NR), lo[j][i]);
                    _mm256_storeu_ps(y.add(i * y_rs + j * NR + 8), hi[j][i]);
                }
            } else {
                for i in 0..MR {
                    _mm256_maskstore_ps(y.add(i * y_rs + j * NR), half_mask(masks[j]), lo[j][i]);
                    _mm256_maskstore_ps(y.add(i * y_rs + j * NR + 8), half_mask(masks[j] >> 8), hi[j][i]);
                }
            }
        }
    }
}

/// rows a block may hold
#[cfg(target_arch = "x86_64")]
fn max_rows(isa: Isa) -> usize {
    match isa {
        Isa::Avx512 => MR_MAX,
        Isa::Avx2 => 6,
    }
}

/// the panels a block of `mr` rows takes at once
#[cfg(target_arch = "x86_64")]
fn shape(isa: Isa, mr: usize) -> usize {
    match isa {
        // 16 floats a register: at least eight accumulators, at most 24
        Isa::Avx512 => match mr {
            1 => 8,
            2..=3 => 4,
            4..=7 => 2,
            _ => 1,
        },
        // 16 registers of 8 floats, two a panel: 6 rows of one panel, or fewer rows of more
        Isa::Avx2 => match mr {
            1 => 4,
            2..=3 => 2,
            _ => 1,
        },
    }
}

/// One block of `mr` rows through the kernel compiled for its shape: against one panel (`p` =
/// 1; `pf` and `masked` as the kernel's `PF` and `MASKED`), or against `p` panels of a packed
/// weight, `w_ps` floats apart.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn run_block(isa: Isa, mr: usize, p: usize, kc: usize, x: *const f32, w: *const f32, w_ps: usize, w_step: usize, pf: usize, masked: bool, y: *mut f32, y_rs: usize, init: Init, masks: &[u16]) {
    macro_rules! one {
        ($m:ident, $($r:literal),+) => {
            match (mr, masked, pf != 0) {
                $(
                    ($r, false, false) => $m::panel::<$r, false, false>(kc, x, w, w_step, 0, y, y_rs, init, masks[0]),
                    ($r, false, true) => $m::panel::<$r, true, false>(kc, x, w, w_step, pf, y, y_rs, init, masks[0]),
                    ($r, true, _) => $m::panel::<$r, false, true>(kc, x, w, w_step, 0, y, y_rs, init, masks[0]),
                )+
                _ => unreachable!("no kernel for {mr} rows"),
            }
        };
    }
    macro_rules! many {
        ($m:ident, $(($r:literal, $q:literal)),+) => {
            match (mr, p) {
                $(($r, $q) => $m::block::<$r, $q>(kc, x, w, w_ps, y, y_rs, init, masks),)+
                _ => unreachable!("no kernel for {mr} rows x {p} panels"),
            }
        };
    }
    match (isa, p) {
        (Isa::Avx512, 1) => one!(avx512, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
        (Isa::Avx512, _) => many!(avx512, (1, 2), (1, 4), (1, 8), (2, 2), (2, 4), (3, 2), (3, 4), (4, 2), (5, 2), (6, 2), (7, 2)),
        (Isa::Avx2, 1) => one!(avx2, 1, 2, 3, 4, 5, 6),
        (Isa::Avx2, _) => many!(avx2, (1, 2), (1, 4), (2, 2), (3, 2)),
    }
}

/// The panels `p0..p1` of the product, every row: one thread's share.
///
/// The rows of a block are first copied, a chunk of K at a time, to a buffer in which they lie
/// `XS` floats apart, and the kernel reads them there: a plain copy of at most 24 KB, which
/// costs what half a panel does, for the up to 32 panels the block is used for. (A block of one
/// row is read where it is.)
#[cfg(target_arch = "x86_64")]
unsafe fn panels_range(x: *const f32, m: usize, w: &PackedF32, bias: Option<&[f32]>, y: *mut f32, p0: usize, p1: usize) {
    let (n, k, isa) = (w.n, w.k, w.isa);
    let np = w.panels();
    let kc_max = k_chunk(k);
    let mr_max = max_rows(isa);
    // (the kernel reads the bias of the last panel through its mask, so nothing past it is touched)
    let bias_ptr = bias.map(|b| b.as_ptr());
    let full = [0xFFFFu16; 8];
    let mut xb = XBlock(std::mem::MaybeUninit::uninit());
    let xb = xb.0.as_mut_ptr() as *mut f32;
    let mut g0 = p0;
    while g0 < p1 {
        let g1 = (g0 + NC).min(p1);
        let mut l0 = 0;
        while l0 < k {
            let kc = kc_max.min(k - l0);
            let mut i0 = 0;
            while i0 < m {
                let mr = mr_max.min(m - i0);
                let xs = if mr > 1 {
                    for i in 0..mr {
                        std::ptr::copy_nonoverlapping(x.add((i0 + i) * k + l0), xb.add(i * XS), kc);
                    }
                    xb as *const f32
                } else {
                    x.add(i0 * k + l0)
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
                    let init = if l0 > 0 {
                        Init::Y
                    } else {
                        match bias_ptr {
                            Some(b) => Init::Bias(b.add(p * NR)),
                            None => Init::Zero,
                        }
                    };
                    // the first block of rows finds the group's weights wherever the last use of the
                    // layer left them, and asks for the panel after the one it reads (`PF_HINT`)
                    let pf = if i0 == 0 && m >= PF_ROWS && q == 1 { k * NR } else { 0 };
                    run_block(isa, mr, q, kc, xs, w.data.as_ptr().add((p * k + l0) * NR), k * NR, NR, pf, false, y.add(i0 * n + p * NR), n, init, &masks[..q]);
                    p += q;
                }
                i0 += mr;
            }
            l0 += kc;
        }
        g0 = g1;
    }
}

/// C[m, n] (+)= A[m, k] · B[k, n] on the calling thread, with the kernels of the linear layers:
/// A's rows `a_rs` floats apart, B's rows (n floats each) `b_rs` apart, C's rows `c_rs` apart.
/// The attention products: neither operand is a weight, so nothing is packed beforehand; B is
/// read where it is, 16 columns at a time, and A's rows go through the block copy.
///
/// # Safety
/// The pointers must cover (m - 1) * a_rs + k, (k - 1) * b_rs + n and (m - 1) * c_rs + n floats,
/// and the CPU must have `isa`.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn gemm_rows(isa: Isa, m: usize, n: usize, k: usize, a: *const f32, a_rs: usize, b: *const f32, b_rs: usize, c: *mut f32, c_rs: usize, accumulate: bool) {
    if m == 0 || n == 0 {
        return;
    }
    let kc_max = k_chunk(k.max(1));
    let mr_max = max_rows(isa);
    let mut xb = XBlock(std::mem::MaybeUninit::uninit());
    let xb = xb.0.as_mut_ptr() as *mut f32;
    let mut i0 = 0;
    while i0 < m {
        let mr = mr_max.min(m - i0);
        let mut l0 = 0;
        loop {
            let kc = kc_max.min(k - l0);
            let xs = if mr > 1 {
                for i in 0..mr {
                    std::ptr::copy_nonoverlapping(a.add((i0 + i) * a_rs + l0), xb.add(i * XS), kc);
                }
                xb as *const f32
            } else {
                a.add(i0 * a_rs + l0)
            };
            let init = if l0 > 0 || accumulate { Init::Y } else { Init::Zero };
            let mut j = 0;
            while j < n {
                let nc = (n - j).min(NR);
                let mask = [if nc == NR { 0xFFFFu16 } else { (1u16 << nc) - 1 }];
                run_block(isa, mr, 1, kc, xs, b.add(l0 * b_rs + j), 0, b_rs, 0, nc < NR, c.add(i0 * c_rs + j), c_rs, init, &mask);
                j += NR;
            }
            l0 += kc;
            if l0 >= k {
                break;
            }
        }
        i0 += mr;
    }
}

/// C[m, n] = A[m, k] · Pᵀ on the calling thread, P given as panels of 16 outputs the way a packed
/// weight is laid out: panel p at `w + p * w_ps`, the 16 weights of its input l at `+ l * 16`.
/// A's rows are `a_rs` floats apart, C's `c_rs`; of the last panel only the outputs below `n`
/// are written. For right operands that are not weights but are used for many rows (the keys
/// and the values of an attention head): the sums are those of `gemm_rows`, value for value.
///
/// # Safety
/// The pointers must cover (m - 1) * a_rs + k, the panels' (np - 1) * w_ps + k * 16 and
/// (m - 1) * c_rs + n floats (np = n / 16 rounded up), and the CPU must have `isa`.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn rows_by_panels(isa: Isa, m: usize, n: usize, k: usize, a: *const f32, a_rs: usize, w: *const f32, w_ps: usize, c: *mut f32, c_rs: usize) {
    if m == 0 || n == 0 {
        return;
    }
    let np = n.div_ceil(NR);
    let kc_max = k_chunk(k.max(1));
    let mr_max = max_rows(isa);
    let mut xb = XBlock(std::mem::MaybeUninit::uninit());
    let xb = xb.0.as_mut_ptr() as *mut f32;
    let mut i0 = 0;
    while i0 < m {
        let mr = mr_max.min(m - i0);
        let mut l0 = 0;
        loop {
            let kc = kc_max.min(k - l0);
            let xs = if mr > 1 {
                for i in 0..mr {
                    std::ptr::copy_nonoverlapping(a.add((i0 + i) * a_rs + l0), xb.add(i * XS), kc);
                }
                xb as *const f32
            } else {
                a.add(i0 * a_rs + l0)
            };
            let init = if l0 > 0 { Init::Y } else { Init::Zero };
            for p in 0..np {
                let mask = [if p + 1 == np && n % NR != 0 { (1u16 << (n % NR)) - 1 } else { 0xFFFFu16 }];
                run_block(isa, mr, 1, kc, xs, w.add(p * w_ps + l0 * NR), 0, NR, 0, false, c.add(i0 * c_rs + p * NR), c_rs, init, &mask);
            }
            l0 += kc;
            if l0 >= k {
                break;
            }
        }
        i0 += mr;
    }
}

/// `linear_f32` on the calling thread alone (for a caller that is itself one task of the pool).
pub fn linear_f32_st(x: &[f32], m: usize, w: &PackedF32, bias: Option<&[f32]>, y: &mut [f32]) {
    assert_eq!(x.len(), m * w.k, "x is [m][k]");
    assert_eq!(y.len(), m * w.n, "y is [m][n]");
    if let Some(b) = bias {
        assert_eq!(b.len(), w.n);
    }
    if m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the sizes were checked above
    unsafe {
        panels_range(x.as_ptr(), m, w, bias, y.as_mut_ptr(), 0, w.panels())
    };
    #[cfg(not(target_arch = "x86_64"))]
    unreachable!("PackedF32 is only made on x86-64");
}

/// y[m, n] = x[m, k] · Wᵀ + bias.
pub fn linear_f32(x: &[f32], m: usize, w: &PackedF32, bias: Option<&[f32]>, y: &mut [f32]) {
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
        let np = w.panels();
        let threads = crate::pool::threads();
        let (xp, yp) = (SendPtr(x.as_ptr() as *mut f32), SendPtr(y.as_mut_ptr()));
        // a product worth less than about a tenth of a millisecond is not worth waking threads for
        // (few rows: what counts is the weight to read, half a megabyte of it and up)
        if threads <= 1 || np < 2 || (m > 16 && m * n * k < (1 << 21)) || (m <= 16 && n * k < (1 << 17)) {
            // SAFETY: the panels cover y's columns; x, y and the packed weight have the sizes checked above
            unsafe { panels_range(xp.0, m, w, bias, yp.0, 0, np) };
            return;
        }
        if m <= 16 {
            // few rows: the product is as fast as the weight can be read, so every thread
            // always takes the same slice of it and keeps that slice in its own cache
            let t = crate::pool::dec_threads().min(np);
            crate::pool::run_static_n(t, |j| {
                let (xp, yp) = (&xp, &yp);
                // SAFETY: thread j writes the columns of its panels only
                unsafe { panels_range(xp.0, m, w, bias, yp.0, j * np / t, (j + 1) * np / t) };
            });
            return;
        }
        crate::pool::run_chunks(np, 2, |p0, p1| {
            let (xp, yp) = (&xp, &yp);
            // SAFETY: the chunks are disjoint ranges of panels, i.e. of y's columns
            unsafe { panels_range(xp.0, m, w, bias, yp.0, p0, p1) };
        });
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (x, bias, y);
        unreachable!("PackedF32 is only made on x86-64");
    }
}

#[cfg(target_arch = "x86_64")]
struct SendPtr(*mut f32);
// SAFETY: the pointers are shared between the threads of one product, which write disjoint columns
#[cfg(target_arch = "x86_64")]
unsafe impl Send for SendPtr {}
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for SendPtr {}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "x86_64")]
    use super::*;

    #[cfg(target_arch = "x86_64")]
    fn reference(x: &[f32], m: usize, w: &[f32], n: usize, k: usize, b: Option<&[f32]>) -> Vec<f32> {
        let mut y = vec![0f32; m * n];
        for i in 0..m {
            for o in 0..n {
                let mut s = b.map_or(0.0, |b| b[o] as f64);
                for l in 0..k {
                    s += x[i * k + l] as f64 * w[o * k + l] as f64;
                }
                y[i * n + o] = s as f32;
            }
        }
        y
    }

    #[cfg(target_arch = "x86_64")]
    fn check(isa: Isa, m: usize, n: usize, k: usize, with_bias: bool) {
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 53 % 89) as f32 - 44.0) * 0.007).collect();
        let b: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.3 - 1.0).collect();
        let bias = with_bias.then_some(&b[..]);
        let np = n.div_ceil(NR);
        let mut data: AVec<f32> = AVec::zeroed(np * k * NR);
        for o in 0..n {
            for l in 0..k {
                data[((o / NR) * k + l) * NR + o % NR] = w[o * k + l];
            }
        }
        let packed = PackedF32 { n, k, isa, data };
        let mut y = vec![7.0f32; m * n];
        linear_f32(&x, m, &packed, bias, &mut y);
        let want = reference(&x, m, &w, n, k, bias);
        for (i, (a, b)) in y.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= 2e-4 * (1.0 + b.abs()), "{isa:?} {m}x{n}x{k} bias {with_bias}: y[{i}] = {a}, want {b}");
        }
        let mut row = vec![0f32; k];
        packed.row(n - 1, &mut row);
        assert_eq!(row, w[(n - 1) * k..]);
    }

    #[test]
    fn the_kernels_give_the_plain_product() {
        #[cfg(target_arch = "x86_64")]
        {
            let mut isas = Vec::new();
            if std::arch::is_x86_feature_detected!("avx512f") {
                isas.push(Isa::Avx512);
            }
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                isas.push(Isa::Avx2);
            }
            for isa in isas {
                // every row-block shape, a partial last panel, one and several chunks of K, many panels
                for m in [1usize, 2, 3, 4, 5, 6, 7, 8, 13, 24, 25, 31, 50] {
                    for (n, k) in [(1usize, 1usize), (5, 3), (16, 32), (17, 33), (40, 64), (129, 70), (300, 700), (640, 96), (70, 512), (33, 1024)] {
                        check(isa, m, n, k, true);
                        check(isa, m, n, k, false);
                    }
                }
                // more than a group of panels, and enough work for the threads
                check(isa, 60, 1100, 384, true);
                check(isa, 3, 1100, 1300, true);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn chunks_of_k_are_even() {
        assert_eq!(k_chunk(256), 256);
        assert_eq!(k_chunk(320), 320);
        assert_eq!(k_chunk(384), 192);
        assert_eq!(k_chunk(1024), 256);
        assert_eq!(k_chunk(2048), 293);
        assert_eq!(k_chunk(7), 7);
        // no chunk is longer than the distance between two rows of a block's copy
        for k in 1..5000 {
            assert!(k_chunk(k) <= XS, "{k}");
        }
    }
}
