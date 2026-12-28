//! Intel AMX (Advanced Matrix Extensions) bf16 GEMM for Sapphire/Emerald Rapids.
//!
//! C[M,N] (f32) = A[M,K] (bf16, row-major) · B[K,N] where B is pre-packed from a PyTorch
//! [N,K] weight into VNNI tiles: for every (n-block of 16, k-block of 32) a 16x64-byte tile
//! whose row r holds, for n in 0..16, the pair (W[n][k0+2r], W[n][k0+2r+1]).
//!
//! One TDPBF16PS does a 16x32 · 32x16 -> 16x16 f32 block (16 KFLOP); the kernel keeps a 2x2
//! block of accumulator tiles (32x32 of C) live over the whole K loop.
//!
//! Memory is what bounds this kernel, not the multiplier: with every tile row on one
//! cache line a tile load is 2.8 ns and a k-step (4 loads + 4 TDPs) 27.5 ns, i.e. the kernel wants
//! 2 KB of weights every 27.5 ns = 73 GB/s, while one core streams 33 GB/s from L3 and 13.5 GB/s
//! from DRAM. The tiles of one n-tile are contiguous over k (two ascending streams per 32-column
//! block, which the hardware prefetcher follows) and the kernel prefetches them two k-steps ahead
//! into L1; storing the two n-tiles interleaved as a single stream and prefetching tens of KB ahead
//! into L2 were both measured slower.
//!
//! Everything here is behind runtime detection (`amx_available()`); on other CPUs the f32
//! path is used.

// most of this file is only called from the x86-64 code paths
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use crate::aligned::AVec;
#[cfg(target_arch = "x86_64")]
use crate::aligned::Aligned64;
#[cfg(target_arch = "x86_64")]
use std::arch::asm;
use std::sync::OnceLock;

pub const TILE_M: usize = 16; // rows per A/C tile
pub const TILE_K: usize = 32; // bf16 elements per A row / K per B tile
pub const TILE_N: usize = 16; // columns per B/C tile

#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    // round to nearest even
    let r = ((b >> 16) & 1) + 0x7FFF;
    ((b.wrapping_add(r)) >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// Weight packed for the AMX kernel.
pub struct PackedBf16 {
    pub n: usize,      // original out_features
    pub k: usize,      // in_features (multiple of 32)
    pub n_pad: usize,  // n rounded up to 32
    /// tiles laid out [n_blk][k_blk][16 rows][16 n][2] bf16; 64-byte aligned so every tile row is
    /// one cache line (a tile load from an unaligned buffer is 6.5x slower, see `aligned`)
    pub data: AVec<u16>,
}

impl PackedBf16 {
    /// `w` is [n, k] row-major (PyTorch Linear layout).
    pub fn pack(w: &[f32], n: usize, k: usize) -> Option<Self> {
        if k % TILE_K != 0 {
            return None;
        }
        assert_eq!(w.len(), n * k);
        let n_pad = n.div_ceil(2 * TILE_N) * 2 * TILE_N;
        let nb = n_pad / TILE_N;
        let kb = k / TILE_K;
        let mut data: AVec<u16> = AVec::zeroed(nb * kb * TILE_M * TILE_N * 2);
        for nbi in 0..nb {
            for kbi in 0..kb {
                let base = (nbi * kb + kbi) * TILE_M * TILE_N * 2;
                for r in 0..TILE_M {
                    for nn in 0..TILE_N {
                        let n_idx = nbi * TILE_N + nn;
                        for p in 0..2 {
                            let k_idx = kbi * TILE_K + 2 * r + p;
                            let v = if n_idx < n { w[n_idx * k + k_idx] } else { 0.0 };
                            data[base + (r * TILE_N + nn) * 2 + p] = f32_to_bf16(v);
                        }
                    }
                }
            }
        }
        Some(PackedBf16 { n, k, n_pad, data })
    }

    /// The two tile streams of 32-column block `nb2i` (columns 0..16 and 16..32): k/32 tiles of
    /// 1 KB each, the second right after the first.
    #[inline]
    fn streams(&self, nb2i: usize) -> (*const u16, *const u16) {
        let run = self.k / TILE_K * TILE_M * TILE_N * 2;
        unsafe {
            let b = self.data.as_ptr().add(nb2i * 2 * run);
            (b, b.add(run))
        }
    }
}

static AMX_OK: OnceLock<bool> = OnceLock::new();

/// True when the CPU has AMX-BF16 and the kernel granted tile-data permission.
pub fn amx_available() -> bool {
    *AMX_OK.get_or_init(|| {
        if std::env::var("TYPHOON_NO_AMX").is_ok() || std::env::var("TYPHOON_F32_ISA").is_ok_and(|v| v == "avx2") || crate::precision::precision() == crate::precision::Precision::F32 {
            return false;
        }
        detect()
    })
}

#[cfg(target_arch = "x86_64")]
fn detect() -> bool {
    // CPUID.(EAX=7,ECX=0):EDX bit 24 = AMX-TILE, bit 22 = AMX-BF16
    // (`__cpuid_count` is an unsafe fn on older toolchains and a safe one on newer ones)
    #[allow(unused_unsafe)]
    let r = unsafe { std::arch::x86_64::__cpuid_count(7, 0) };
    let has_tile = (r.edx >> 24) & 1 == 1;
    let has_bf16 = (r.edx >> 22) & 1 == 1;
    let has_int8 = (r.edx >> 25) & 1 == 1;
    if !(has_tile && has_bf16 && has_int8) {
        return false;
    }
    // arch_prctl(ARCH_REQ_XCOMP_PERM = 0x1023, XFEATURE_XTILEDATA = 18)
    let rc = unsafe { libc_syscall_arch_prctl(0x1023, 18) };
    // (unsafe needed: raw syscall)
    rc == 0
}

#[cfg(not(target_arch = "x86_64"))]
fn detect() -> bool {
    false
}

#[cfg(target_arch = "x86_64")]
unsafe fn libc_syscall_arch_prctl(code: i64, arg: i64) -> i64 {
    // SYS_arch_prctl = 158 on x86_64 Linux
    let ret: i64;
    asm!(
        "syscall",
        inlateout("rax") 158i64 => ret,
        in("rdi") code,
        in("rsi") arg,
        lateout("rcx") _,
        lateout("r11") _,
        options(nostack)
    );
    ret
}

/// 64-byte tile configuration (palette 1): 8 tiles, rows/colsb per tile.
#[repr(C, align(64))]
struct TileCfg {
    palette: u8,
    start_row: u8,
    reserved: [u8; 14],
    colsb: [u16; 16],
    rows: [u8; 16],
}

impl TileCfg {
    fn full() -> Self {
        let mut c = TileCfg { palette: 1, start_row: 0, reserved: [0; 14], colsb: [0; 16], rows: [0; 16] };
        for i in 0..8 {
            c.colsb[i] = 64;
            c.rows[i] = 16;
        }
        c
    }
}

// Thread-local "tiles are configured" flag: ldtilecfg once per thread, tilerelease never
// (the OS saves/restores tile state on context switch).
thread_local! {
    static TILES_CONFIGURED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Software prefetch of the weight stream (`TYPHOON_AMX_NOPF=1` turns it off).
fn prefetch_enabled() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_AMX_NOPF").is_err())
}

/// Row-block-outer loop order keeps the 32 x K A panel L1-resident while B streams from L2:
/// +25 % on K=512 shapes, neutral on K=2048 (measured on Emerald Rapids). Default on.
fn order_m_outer() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    // n-outer (B read once, A re-read from L1) measured 3 % faster at 1 thread on SPR;
    // TYPHOON_AMX_MOUTER=1 restores the m-outer order
    *F.get_or_init(|| std::env::var("TYPHOON_AMX_MOUTER").is_ok())
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) unsafe fn ensure_tiles() {
    TILES_CONFIGURED.with(|c| {
        if !c.get() {
            let cfg = TileCfg::full();
            asm!("ldtilecfg [{cfg}]", cfg = in(reg) &cfg as *const TileCfg, options(nostack, readonly));
            c.set(true);
        }
    });
}

/// k-steps ahead the weight tiles are prefetched into L1 (`TYPHOON_AMX_PFD`, default 2)
fn prefetch_distance() -> usize {
    static D: OnceLock<usize> = OnceLock::new();
    *D.get_or_init(|| std::env::var("TYPHOON_AMX_PFD").ok().and_then(|s| s.parse().ok()).unwrap_or(2))
}

/// What a block kernel prefetches while it runs: the weight tiles `near` k-steps ahead into L1
/// (0 = nothing); in the last steps of a block that is the start of the next column block,
/// `next` u16 elements further on (0 = this is the last block).
#[derive(Clone, Copy)]
struct Pf {
    near: usize,
    next: usize,
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_1k(p: *const u16) {
    let p = p as *const i8;
    let mut off = 0;
    while off < 1024 {
        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(p.add(off));
        off += 64;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_step(b0: *const u16, b1: *const u16, k: usize, kb: usize, pf: Pf) {
    const TILE: usize = TILE_M * TILE_N * 2;
    if pf.near == 0 {
        return;
    }
    let j = k + pf.near;
    if j < kb {
        prefetch_1k(b0.add(j * TILE));
        prefetch_1k(b1.add(j * TILE));
    } else if pf.next != 0 && j - kb < kb {
        prefetch_1k(b0.add(pf.next + (j - kb) * TILE));
        prefetch_1k(b1.add(pf.next + (j - kb) * TILE));
    }
}

/// Compute a 32x32 block: C[32 rows, 32 cols] = A[32, K] · B, where `a` points at the packed
/// A panel for this row block ([kb][2 tiles][16 rows][32 bf16], every tile contiguous) and
/// `b0`/`b1` at the two packed weight tile streams of the column block. Results stored to `c`
/// (f32) with `c_stride` bytes.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe fn block_32x32(a: *const u16, b0: *const u16, b1: *const u16, kb: usize, pf: Pf, c: *mut f32, c_stride: usize) {
    // tmm0..3 = C00 C01 C10 C11 ; tmm4,5 = A0 A1 ; tmm6,7 = B0 B1
    asm!("tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3", options(nostack, nomem));
    const TILE: usize = TILE_M * TILE_N * 2; // u16 elements per 1 KB tile
    for k in 0..kb {
        let a0 = a.add(k * 2 * TILE);
        let bk0 = b0.add(k * TILE);
        let bk1 = b1.add(k * TILE);
        prefetch_step(b0, b1, k, kb, pf);
        asm!(
            "tileloadd tmm4, [{a0} + {s}]",
            "tileloadd tmm6, [{b0} + {s}]",
            "tdpbf16ps tmm0, tmm4, tmm6",
            "tileloadd tmm7, [{b1} + {s}]",
            "tdpbf16ps tmm1, tmm4, tmm7",
            "tileloadd tmm5, [{a0} + {s} + 1024]",
            "tdpbf16ps tmm2, tmm5, tmm6",
            "tdpbf16ps tmm3, tmm5, tmm7",
            a0 = in(reg) a0,
            b0 = in(reg) bk0,
            b1 = in(reg) bk1,
            s = in(reg) 64usize,
            options(nostack, readonly)
        );
    }
    let c01 = c.add(16);
    let c10 = c.add(16 * c_stride / 4);
    let c11 = c10.add(16);
    asm!(
        "tilestored [{c00} + {sc}], tmm0",
        "tilestored [{c01} + {sc}], tmm1",
        "tilestored [{c10} + {sc}], tmm2",
        "tilestored [{c11} + {sc}], tmm3",
        c00 = in(reg) c,
        c01 = in(reg) c01,
        c10 = in(reg) c10,
        c11 = in(reg) c11,
        sc = in(reg) c_stride,
        options(nostack)
    );
}

/// f32 -> bf16 (round to nearest even) for 16 lanes, AVX-512F only.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn cvt16_f32_bf16(src: *const f32, dst: *mut u16) {
    use core::arch::x86_64::*;
    _mm256_storeu_si256(dst as *mut __m256i, bf16_16(_mm512_loadu_ps(src)));
}

/// 16 f32 -> 16 bf16, round to nearest even (the arithmetic of `f32_to_bf16`)
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn bf16_16(x: core::arch::x86_64::__m512) -> core::arch::x86_64::__m256i {
    use core::arch::x86_64::*;
    let v = _mm512_castps_si512(x);
    let lsb = _mm512_and_si512(_mm512_srli_epi32::<16>(v), _mm512_set1_epi32(1));
    let r = _mm512_add_epi32(_mm512_add_epi32(v, _mm512_set1_epi32(0x7FFF)), lsb);
    _mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(r))
}

/// Pack A[m, k] (f32, row stride k) into bf16 tile panels: [mb][kb][2][16][32], zero padded.
#[cfg(target_arch = "x86_64")]
fn pack_a_panels(x: &[f32], m: usize, k: usize, m_pad: usize, out: &mut [u16]) {
    let kb = k / TILE_K;
    const TILE: usize = TILE_M * TILE_K;
    let use_avx = std::arch::is_x86_feature_detected!("avx512f");
    for i in 0..m {
        let mb = i / (2 * TILE_M);
        let t = (i / TILE_M) % 2;
        let r = i % TILE_M;
        let src = &x[i * k..(i + 1) * k];
        for kk in 0..kb {
            let base = ((mb * kb + kk) * 2 + t) * TILE + r * TILE_K;
            let s = &src[kk * TILE_K..(kk + 1) * TILE_K];
            if use_avx {
                unsafe {
                    cvt16_f32_bf16(s.as_ptr(), out.as_mut_ptr().add(base));
                    cvt16_f32_bf16(s.as_ptr().add(16), out.as_mut_ptr().add(base + 16));
                }
            } else {
                for j in 0..TILE_K {
                    out[base + j] = f32_to_bf16(s[j]);
                }
            }
        }
    }
    let _ = m_pad;
}

/// Fused epilogue applied while copying tiles out (data is L1-resident at that point).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
    None,
    Relu,
    Silu,
}

#[inline(always)]
fn apply_act(act: Act, v: &mut [f32]) {
    match act {
        Act::None => {}
        Act::Relu => {
            for x in v.iter_mut() {
                *x = x.max(0.0);
            }
        }
        Act::Silu => crate::fastmath::silu_inplace(v),
    }
}

/// The epilogue of one full-width block with AVX-512: `rows` x 32 results in `scratch` (row stride
/// 32) get the bias, then either go through the activation into `y` or are added to it scaled by
/// `alpha`. Element for element the operations of the scalar epilogue in the same order
/// (s + b, then silu, or y + alpha * (s + b)), so the results are bit-identical.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn epilogue_avx512(scratch: *const f32, rows: usize, bias: Option<*const f32>, silu: bool, axpy: Option<f32>, y: *mut f32, y_stride: usize) {
    use core::arch::x86_64::*;
    let (b0, b1) = match bias {
        Some(b) => (_mm512_loadu_ps(b), _mm512_loadu_ps(b.add(16))),
        None => (_mm512_setzero_ps(), _mm512_setzero_ps()),
    };
    let has_bias = bias.is_some();
    for r in 0..rows {
        let s = scratch.add(r * 2 * TILE_N);
        let mut v0 = _mm512_loadu_ps(s);
        let mut v1 = _mm512_loadu_ps(s.add(16));
        if has_bias {
            v0 = _mm512_add_ps(v0, b0);
            v1 = _mm512_add_ps(v1, b1);
        }
        let d = y.add(r * y_stride);
        if let Some(alpha) = axpy {
            let al = _mm512_set1_ps(alpha);
            v0 = _mm512_add_ps(_mm512_loadu_ps(d), _mm512_mul_ps(al, v0));
            v1 = _mm512_add_ps(_mm512_loadu_ps(d.add(16)), _mm512_mul_ps(al, v1));
        } else if silu {
            v0 = crate::fastmath::silu16(v0);
            v1 = crate::fastmath::silu16(v1);
        }
        _mm512_storeu_ps(d, v0);
        _mm512_storeu_ps(d.add(16), v1);
    }
}

/// The epilogue of a block whose results feed the next linear: `rows` x 32 results get the bias
/// and the activation and are rounded to bf16 into the 32 x 32 region `dst` of that linear's tile
/// panels; the rows below `rows` (zero padding of the last row block) are written as zeros. The
/// values are those of `epilogue_avx512` followed by `pack_a_panels`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn epilogue_panels_avx512(scratch: *const f32, rows: usize, bias: Option<*const f32>, silu: bool, dst: *mut u16) {
    use core::arch::x86_64::*;
    let (b0, b1) = match bias {
        Some(b) => (_mm512_loadu_ps(b), _mm512_loadu_ps(b.add(16))),
        None => (_mm512_setzero_ps(), _mm512_setzero_ps()),
    };
    let has_bias = bias.is_some();
    for r in 0..rows {
        let s = scratch.add(r * 2 * TILE_N);
        let mut v0 = _mm512_loadu_ps(s);
        let mut v1 = _mm512_loadu_ps(s.add(16));
        if has_bias {
            v0 = _mm512_add_ps(v0, b0);
            v1 = _mm512_add_ps(v1, b1);
        }
        if silu {
            v0 = crate::fastmath::silu16(v0);
            v1 = crate::fastmath::silu16(v1);
        }
        let d = dst.add(r * TILE_K) as *mut __m256i;
        _mm256_storeu_si256(d, bf16_16(v0));
        _mm256_storeu_si256(d.add(1), bf16_16(v1));
    }
    for r in rows..2 * TILE_M {
        let d = dst.add(r * TILE_K) as *mut __m256i;
        _mm256_storeu_si256(d, _mm256_setzero_si256());
        _mm256_storeu_si256(d.add(1), _mm256_setzero_si256());
    }
}

/// What a linear does with a finished block.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Sink {
    /// y = act(result)
    Store,
    /// y += alpha * result
    Axpy(f32),
    /// act(result), rounded to bf16, into the tile panels of the linear that follows
    Panels,
}

/// scratch[rows x 32] += bias, in place (the first step of the epilogue when the activation is
/// applied on the scratch).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn bias_avx512(scratch: *mut f32, rows: usize, bias: *const f32) {
    use core::arch::x86_64::*;
    let (b0, b1) = (_mm512_loadu_ps(bias), _mm512_loadu_ps(bias.add(16)));
    for r in 0..rows {
        let s = scratch.add(r * 2 * TILE_N);
        _mm512_storeu_ps(s, _mm512_add_ps(_mm512_loadu_ps(s), b0));
        _mm512_storeu_ps(s.add(16), _mm512_add_ps(_mm512_loadu_ps(s.add(16)), b1));
    }
}

/// `TYPHOON_EPI_REF=1`: the scalar epilogue (reference for the vector one)
fn epilogue_ref() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_EPI_REF").is_ok())
}

/// y[M, n] = act(x[M, k] · Wᵀ + bias). `x` is f32 row-major; A is packed into bf16 tile panels,
/// rows processed in blocks of 32 (zero padded). Every 32x32 block is accumulated in tiles,
/// stored to a 4 KB stack scratch and copied to `y` with bias + activation fused. Work is split
/// across threads over 32-column blocks or, for tall inputs, over row blocks.
#[cfg(target_arch = "x86_64")]
pub fn linear_bf16(x: &[f32], m: usize, w: &PackedBf16, bias: Option<&[f32]>, y: &mut [f32]) {
    linear_bf16_act(x, m, w, bias, Act::None, y)
}

#[cfg(target_arch = "x86_64")]
pub fn linear_bf16_act(x: &[f32], m: usize, w: &PackedBf16, bias: Option<&[f32]>, act: Act, y: &mut [f32]) {
    linear_bf16_epi(x, m, w, bias, act, None, y)
}

/// y += alpha * (x · Wᵀ + b): the residual add fused into the tile epilogue.
#[cfg(target_arch = "x86_64")]
pub fn linear_bf16_axpy(x: &[f32], m: usize, w: &PackedBf16, bias: Option<&[f32]>, alpha: f32, y: &mut [f32]) {
    linear_bf16_epi(x, m, w, bias, Act::None, Some(alpha), y)
}

#[cfg(target_arch = "x86_64")]
fn linear_bf16_epi(x: &[f32], m: usize, w: &PackedBf16, bias: Option<&[f32]>, act: Act, axpy: Option<f32>, y: &mut [f32]) {
    linear_bf16_epi_with(x, m, w, bias, act, axpy, y, std::arch::is_x86_feature_detected!("avx512f") && !epilogue_ref())
}

/// `TYPHOON_DEBUG_SWEEP=1`: where does this weight live right now? time one read of it (which
/// also warms it)
#[cfg(target_arch = "x86_64")]
fn sweep_weight(w: &PackedBf16) {
    if !debug_sweep() {
        return;
    }
    let t = std::time::Instant::now();
    let mut acc = 0u64;
    let p = w.data.as_ptr() as *const u64;
    let lines = w.data.len() * 2 / 64;
    for i in 0..lines {
        unsafe {
            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>((p as *const i8).wrapping_add(i * 64 + 2048));
            acc = acc.wrapping_add(*p.add(i * 8));
        }
    }
    std::hint::black_box(acc);
    let ns = t.elapsed().as_nanos() as u64;
    SWEEP.with(|c| {
        let mut v = c.borrow_mut();
        v.0 += lines as u64 * 64;
        v.1 += ns;
    });
}

/// x [m, k] as bf16 tile panels (zero padded to whole 32-row blocks) in this thread's reusable
/// buffer; hand it back with `put_panels`.
#[cfg(target_arch = "x86_64")]
fn pack_input(x: &[f32], m: usize, k: usize, par: bool) -> AVec<u16> {
    let m_pad = m.div_ceil(2 * TILE_M) * 2 * TILE_M;
    // only the last row block (the one with padding rows) is cleared, the others are fully overwritten
    let mut a = A_PANELS.with(|c| std::mem::take(&mut *c.borrow_mut()));
    a.grow_zeroed(m_pad * k);
    let last_panel = (m_pad / (2 * TILE_M) - 1) * 2 * TILE_M * k;
    a[last_panel..m_pad * k].fill(0);
    if par && m > 2 * TILE_M {
        let rows_per = 2 * TILE_M;
        let panel = rows_per * k;
        let (a_base, a_len) = (a.as_mut_ptr() as usize, a.len());
        crate::pool::run(a_len.div_ceil(panel), |mb| {
            let r0 = mb * rows_per;
            let r1 = (r0 + rows_per).min(m);
            if r1 > r0 {
                // SAFETY: every task writes its own panel
                let chunk = unsafe { std::slice::from_raw_parts_mut((a_base as *mut u16).add(mb * panel), panel.min(a_len - mb * panel)) };
                pack_a_panels(&x[r0 * k..r1 * k], r1 - r0, k, rows_per, chunk);
            }
        });
    } else {
        pack_a_panels(x, m, k, m_pad, &mut a);
    }
    a
}

#[cfg(target_arch = "x86_64")]
fn put_panels(a: AVec<u16>) {
    A_PANELS.with(|c| *c.borrow_mut() = a);
}

/// engine threads split the blocks of a product of this size
#[cfg(target_arch = "x86_64")]
fn parallel(m: usize, n: usize, k: usize) -> bool {
    crate::pool::threads() > 1 && (m * n * k) >= (1 << 20)
}

/// `vec_epi` = the AVX-512 epilogue for full-width blocks (false: the scalar one everywhere)
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn linear_bf16_epi_with(x: &[f32], m: usize, w: &PackedBf16, bias: Option<&[f32]>, act: Act, axpy: Option<f32>, y: &mut [f32], vec_epi: bool) {
    assert_eq!(x.len(), m * w.k);
    assert_eq!(y.len(), m * w.n);
    sweep_weight(w);
    let a = pack_input(x, m, w.k, parallel(m, w.n, w.k));
    let sink = match axpy {
        Some(alpha) => Sink::Axpy(alpha),
        None => Sink::Store,
    };
    linear_blocks(&a, m, w, bias, act, sink, y.as_mut_ptr() as usize, vec_epi);
    put_panels(a);
}

/// act(x · Wᵀ + b) rounded to bf16 straight into the tile panels the next linear reads
/// (`linear_bf16_axpy_from_panels`, whose K is this N), without the f32 matrix in between: the
/// panels hold what `linear_bf16_act` followed by the packing of its output would, bit for bit.
/// N must be a multiple of 32.
#[cfg(target_arch = "x86_64")]
pub fn linear_bf16_act_to_panels(x: &[f32], m: usize, w: &PackedBf16, bias: Option<&[f32]>, act: Act, panels: &mut AVec<u16>) {
    linear_bf16_act_to_panels_with(x, m, w, bias, act, panels, std::arch::is_x86_feature_detected!("avx512f") && !epilogue_ref())
}

#[cfg(target_arch = "x86_64")]
fn linear_bf16_act_to_panels_with(x: &[f32], m: usize, w: &PackedBf16, bias: Option<&[f32]>, act: Act, panels: &mut AVec<u16>, vec_epi: bool) {
    assert_eq!(x.len(), m * w.k);
    assert_eq!(w.n % (2 * TILE_N), 0);
    sweep_weight(w);
    let m_pad = m.div_ceil(2 * TILE_M) * 2 * TILE_M;
    panels.grow_zeroed(m_pad * w.n);
    let a = pack_input(x, m, w.k, parallel(m, w.n, w.k));
    linear_blocks(&a, m, w, bias, act, Sink::Panels, panels.as_mut_ptr() as usize, vec_epi);
    put_panels(a);
}

/// y += alpha * (h · Wᵀ + b) where h comes as the tile panels `linear_bf16_act_to_panels` wrote.
#[cfg(target_arch = "x86_64")]
pub fn linear_bf16_axpy_from_panels(panels: &AVec<u16>, m: usize, w: &PackedBf16, bias: Option<&[f32]>, alpha: f32, y: &mut [f32]) {
    linear_bf16_axpy_from_panels_with(panels, m, w, bias, alpha, y, std::arch::is_x86_feature_detected!("avx512f") && !epilogue_ref())
}

#[cfg(target_arch = "x86_64")]
fn linear_bf16_axpy_from_panels_with(panels: &AVec<u16>, m: usize, w: &PackedBf16, bias: Option<&[f32]>, alpha: f32, y: &mut [f32], vec_epi: bool) {
    let m_pad = m.div_ceil(2 * TILE_M) * 2 * TILE_M;
    assert!(panels.len() >= m_pad * w.k);
    assert_eq!(y.len(), m * w.n);
    sweep_weight(w);
    linear_blocks(&panels[..m_pad * w.k], m, w, bias, Act::None, Sink::Axpy(alpha), y.as_mut_ptr() as usize, vec_epi);
}

/// The block loops of a linear over packed input panels `a` ([m_pad / 32][k / 32][2][16][32] bf16).
/// `out` is the f32 output matrix [m, n] (`Sink::Store` / `Sink::Axpy`) or the tile panels of the
/// next linear (`Sink::Panels`, m_pad * n bf16).
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn linear_blocks(a: &[u16], m: usize, w: &PackedBf16, bias: Option<&[f32]>, act: Act, sink: Sink, out: usize, vec_epi: bool) {
    let k = w.k;
    let n = w.n;
    let m_pad = m.div_ceil(2 * TILE_M) * 2 * TILE_M;
    debug_assert!(a.len() >= m_pad * k);
    let nthreads = crate::pool::threads();
    let par = parallel(m, n, k);
    let kb = k / TILE_K;
    let nb2 = w.n_pad / (2 * TILE_N); // 32-column blocks
    let mb2 = m_pad / (2 * TILE_M); // 32-row blocks
    let a_ptr = a.as_ptr() as usize;
    let w_ref = &*w;
    let near = if prefetch_enabled() { prefetch_distance() } else { 0 };
    let axpy = match sink {
        Sink::Axpy(alpha) => Some(alpha),
        _ => None,
    };
    let block = |nbi: usize, mbi: usize| unsafe {
        ensure_tiles();
        let a_blk = (a_ptr as *const u16).add(mbi * 2 * TILE_M * k);
        let r0 = mbi * 2 * TILE_M;
        let c0 = nbi * 2 * TILE_N;
        let (b0, b1) = w_ref.streams(nbi);
        // the next column block's streams start 2 * kb tiles further on
        let pf = Pf { near, next: if nbi + 1 < nb2 { 2 * kb * TILE_M * TILE_N * 2 } else { 0 } };
        // the tile stores write 64-byte rows: keep the scratch on a cache-line boundary
        let mut scratch_u = Aligned64(std::mem::MaybeUninit::<[f32; 4 * TILE_M * TILE_N]>::uninit());
        let rows = (m - r0).min(2 * TILE_M);
        let cols = (n - c0).min(2 * TILE_N);
        if rows <= TILE_M {
            block_16x32(a_blk, b0, b1, kb, pf, scratch_u.0.as_mut_ptr() as *mut f32, 2 * TILE_N * 4);
        } else {
            block_32x32(a_blk, b0, b1, kb, pf, scratch_u.0.as_mut_ptr() as *mut f32, 2 * TILE_N * 4);
        }
        // SAFETY: the tile stores above wrote rows * 32 elements (16 rows in the 16-row kernel)
        let sp = scratch_u.0.as_mut_ptr() as *mut f32;
        if sink == Sink::Panels {
            // this block is the 32 x 32 region (row block mbi, k-step nbi) of the next linear's panels
            let dst = (out as *mut u16).add((mbi * nb2 + nbi) * 2 * TILE_M * TILE_K);
            let bp = bias.map(|b| b.as_ptr().add(c0));
            if vec_epi && act != Act::Relu {
                epilogue_panels_avx512(sp, rows, bp, act == Act::Silu, dst);
            } else {
                let scratch: &mut [f32] = std::slice::from_raw_parts_mut(sp, rows * 2 * TILE_N);
                if let Some(b) = bias {
                    for r in 0..rows {
                        for j in 0..2 * TILE_N {
                            scratch[r * 2 * TILE_N + j] += b[c0 + j];
                        }
                    }
                }
                apply_act(act, scratch);
                let d = std::slice::from_raw_parts_mut(dst, 2 * TILE_M * TILE_K);
                for (i, v) in d.iter_mut().enumerate() {
                    *v = if i < rows * TILE_K { f32_to_bf16(scratch[i]) } else { 0 };
                }
            }
            return;
        }
        let yp = out as *mut f32;
        if vec_epi && cols == 2 * TILE_N {
            // y has rows r0.., columns c0..c0+32
            let bp = bias.map(|b| b.as_ptr().add(c0));
            if act == Act::Relu && axpy.is_none() {
                // max(x, 0) stays the scalar path's call, so its result for -0.0 is the same
                if let Some(b) = bp {
                    bias_avx512(sp, rows, b);
                }
                apply_act(act, std::slice::from_raw_parts_mut(sp, rows * 2 * TILE_N));
                epilogue_avx512(sp, rows, None, false, None, yp.add(r0 * n + c0), n);
            } else {
                epilogue_avx512(sp, rows, bp, act == Act::Silu, axpy, yp.add(r0 * n + c0), n);
            }
            return;
        }
        let scratch: &mut [f32] = std::slice::from_raw_parts_mut(sp, rows * 2 * TILE_N);
        if let Some(b) = bias {
            let bb = &b[c0..c0 + cols];
            for r in 0..rows {
                let row = &mut scratch[r * 2 * TILE_N..r * 2 * TILE_N + cols];
                for j in 0..cols {
                    row[j] += bb[j];
                }
            }
        }
        if let Some(alpha) = axpy {
            for r in 0..rows {
                let dst = std::slice::from_raw_parts_mut(yp.add((r0 + r) * n + c0), cols);
                for (d, s) in dst.iter_mut().zip(scratch[r * 2 * TILE_N..r * 2 * TILE_N + cols].iter()) {
                    *d += alpha * *s;
                }
            }
        } else {
            // one activation call per block (the scratch is L1-resident)
            apply_act(act, &mut scratch[..rows * 2 * TILE_N]);
            for r in 0..rows {
                let dst = std::slice::from_raw_parts_mut(yp.add((r0 + r) * n + c0), cols);
                dst.copy_from_slice(&scratch[r * 2 * TILE_N..r * 2 * TILE_N + cols]);
            }
        }
    };
    if !par {
        if order_m_outer() {
            for mbi in 0..mb2 {
                for nbi in 0..nb2 {
                    block(nbi, mbi);
                }
            }
        } else {
            for nbi in 0..nb2 {
                for mbi in 0..mb2 {
                    block(nbi, mbi);
                }
            }
        }
    } else if mb2 == 1 && nb2 >= nthreads {
        // one row block (decoder joint): fixed column ranges per thread keep each thread's slice
        // of the weight in its own L2 across the decode loop
        let dt = crate::pool::dec_threads();
        crate::pool::run_static_n(dt, |j| {
            for nbi in j * nb2 / dt..(j + 1) * nb2 / dt {
                block(nbi, 0);
            }
        });
    } else if nb2 >= 2 * nthreads || (nb2 >= nthreads && !few_col_pairs()) {
        // one task per column block: its row blocks read the same weight tiles, which then come
        // from memory once and stay on one core (with N = 256 on 8 threads this replaced the
        // earlier per-pair split)
        crate::pool::run(nb2, |nbi| {
            for mbi in 0..mb2 {
                block(nbi, mbi);
            }
        });
    } else {
        // fewer column blocks than threads: one task per (column block, row block) pair
        crate::pool::run(nb2 * mb2, |ti| block(ti / mb2, ti % mb2));
    }
}

/// `TYPHOON_FEWCOL=pair`: split a product with as many column blocks as threads into (column
/// block, row block) pairs, the earlier split
fn few_col_pairs() -> bool {
    static M: OnceLock<bool> = OnceLock::new();
    *M.get_or_init(|| std::env::var("TYPHOON_FEWCOL").as_deref() == Ok("pair"))
}

thread_local! {
    static A_PANELS: std::cell::RefCell<AVec<u16>> = const { std::cell::RefCell::new(AVec::new()) };
    static SWEEP: std::cell::RefCell<(u64, u64)> = const { std::cell::RefCell::new((0, 0)) };
}

/// `TYPHOON_DEBUG_SWEEP=1`: read every packed weight once before it is used and time it
fn debug_sweep() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_DEBUG_SWEEP").is_ok())
}

/// (bytes, nanoseconds) of the debug sweeps on this thread since the last call
pub fn take_sweep_stats() -> (u64, u64) {
    SWEEP.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

/// Pure TMUL throughput: ns per TDPBF16PS with the operands already in tiles (4 independent
/// accumulators, no loads), for the micro-benchmark.
#[cfg(target_arch = "x86_64")]
pub fn tmul_bench(iters: usize) -> f64 {
    let a = vec![0x3f80u16; 4 * TILE_M * TILE_K];
    let mut c = vec![0f32; 4 * TILE_M * TILE_N];
    unsafe {
        ensure_tiles();
        asm!("tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3", options(nostack, nomem));
        asm!(
            "tileloadd tmm4, [{a} + {s}]", "tileloadd tmm5, [{a} + {s}]",
            "tileloadd tmm6, [{a} + {s}]", "tileloadd tmm7, [{a} + {s}]",
            a = in(reg) a.as_ptr(), s = in(reg) 64usize, options(nostack, readonly)
        );
        let t = std::time::Instant::now();
        for _ in 0..iters {
            asm!(
                "tdpbf16ps tmm0, tmm4, tmm6", "tdpbf16ps tmm1, tmm4, tmm7",
                "tdpbf16ps tmm2, tmm5, tmm6", "tdpbf16ps tmm3, tmm5, tmm7",
                options(nostack, nomem)
            );
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / (iters * 4) as f64;
        asm!("tilestored [{c} + {s}], tmm0", c = in(reg) c.as_mut_ptr(), s = in(reg) 128usize, options(nostack));
        ns + c[0] as f64 * 0.0
    }
}

/// Tile load throughput: ns per TILELOADD from an L1-resident 4 KB buffer (4 loads per iteration).
#[cfg(target_arch = "x86_64")]
pub fn tileload_bench(iters: usize) -> f64 {
    let a = vec![0x3f80u16; 4 * TILE_M * TILE_K];
    unsafe {
        ensure_tiles();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            asm!(
                "tileloadd tmm4, [{a} + {s}]", "tileloadd tmm5, [{b} + {s}]",
                "tileloadd tmm6, [{c} + {s}]", "tileloadd tmm7, [{d} + {s}]",
                a = in(reg) a.as_ptr(), b = in(reg) a.as_ptr().add(TILE_M * TILE_K), c = in(reg) a.as_ptr().add(2 * TILE_M * TILE_K), d = in(reg) a.as_ptr().add(3 * TILE_M * TILE_K),
                s = in(reg) 64usize, options(nostack, readonly)
            );
        }
        t.elapsed().as_secs_f64() * 1e9 / (iters * 4) as f64
    }
}

/// Tile loads all into the same register (WAW chain) and with the T1 hint: ns per load.
#[cfg(target_arch = "x86_64")]
pub fn tileload_bench2(iters: usize) -> (f64, f64) {
    let a = vec![0x3f80u16; 4 * TILE_M * TILE_K];
    unsafe {
        ensure_tiles();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            asm!(
                "tileloadd tmm4, [{a} + {s}]", "tileloadd tmm4, [{b} + {s}]",
                "tileloadd tmm4, [{c} + {s}]", "tileloadd tmm4, [{d} + {s}]",
                a = in(reg) a.as_ptr(), b = in(reg) a.as_ptr().add(TILE_M * TILE_K), c = in(reg) a.as_ptr().add(2 * TILE_M * TILE_K), d = in(reg) a.as_ptr().add(3 * TILE_M * TILE_K),
                s = in(reg) 64usize, options(nostack, readonly)
            );
        }
        let same = t.elapsed().as_secs_f64() * 1e9 / (iters * 4) as f64;
        let t = std::time::Instant::now();
        for _ in 0..iters {
            asm!(
                "tileloaddt1 tmm4, [{a} + {s}]", "tileloaddt1 tmm5, [{b} + {s}]",
                "tileloaddt1 tmm6, [{c} + {s}]", "tileloaddt1 tmm7, [{d} + {s}]",
                a = in(reg) a.as_ptr(), b = in(reg) a.as_ptr().add(TILE_M * TILE_K), c = in(reg) a.as_ptr().add(2 * TILE_M * TILE_K), d = in(reg) a.as_ptr().add(3 * TILE_M * TILE_K),
                s = in(reg) 64usize, options(nostack, readonly)
            );
        }
        let t1 = t.elapsed().as_secs_f64() * 1e9 / (iters * 4) as f64;
        (same, t1)
    }
}

/// Tile loads / k-steps with the tile buffer starting `off` bytes past a 64-byte boundary: with
/// off = 0 every 64-byte tile row is one cache line, otherwise every row straddles two lines.
/// Returns (ns per TILELOADD, ns per k-step of 4 loads + 4 TDPs).
#[cfg(target_arch = "x86_64")]
pub fn align_bench(iters: usize, off: usize) -> (f64, f64) {
    let buf = vec![0x3f80u16; 4 * TILE_M * TILE_K + 64];
    let aligned = (buf.as_ptr() as usize + 63) & !63;
    let a = (aligned + off) as *const u16;
    let mut c = vec![0f32; 4 * TILE_M * TILE_N];
    unsafe {
        ensure_tiles();
        let t = std::time::Instant::now();
        for _ in 0..iters {
            asm!(
                "tileloadd tmm4, [{a} + {s}]", "tileloadd tmm5, [{b} + {s}]",
                "tileloadd tmm6, [{c} + {s}]", "tileloadd tmm7, [{d} + {s}]",
                a = in(reg) a, b = in(reg) a.add(TILE_M * TILE_K), c = in(reg) a.add(2 * TILE_M * TILE_K), d = in(reg) a.add(3 * TILE_M * TILE_K),
                s = in(reg) 64usize, options(nostack, readonly)
            );
        }
        let load = t.elapsed().as_secs_f64() * 1e9 / (iters * 4) as f64;
        asm!("tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3", options(nostack, nomem));
        let t = std::time::Instant::now();
        for _ in 0..iters {
            asm!(
                "tileloadd tmm4, [{a0} + {s}]",
                "tileloadd tmm6, [{b0} + {s}]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tileloadd tmm7, [{b1} + {s}]",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "tileloadd tmm5, [{a1} + {s}]",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                a0 = in(reg) a, a1 = in(reg) a.add(TILE_M * TILE_K),
                b0 = in(reg) a.add(2 * TILE_M * TILE_K), b1 = in(reg) a.add(3 * TILE_M * TILE_K),
                s = in(reg) 64usize, options(nostack, readonly)
            );
        }
        let kstep = t.elapsed().as_secs_f64() * 1e9 / iters as f64;
        asm!("tilestored [{c} + {s}], tmm0", c = in(reg) c.as_mut_ptr(), s = in(reg) 128usize, options(nostack));
        (load, kstep + c[0] as f64 * 0.0)
    }
}

/// Loads + TDPs of one k-step with a fixed dependency shape but the same tiles every step
/// (operands in L1): ns per k-step of the real kernel's instruction mix.
#[cfg(target_arch = "x86_64")]
pub fn kstep_bench(iters: usize) -> f64 {
    let a = vec![0x3f80u16; 4 * TILE_M * TILE_K];
    let mut c = vec![0f32; 4 * TILE_M * TILE_N];
    unsafe {
        ensure_tiles();
        asm!("tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3", options(nostack, nomem));
        let t = std::time::Instant::now();
        for _ in 0..iters {
            asm!(
                "tileloadd tmm4, [{a0} + {s}]",
                "tileloadd tmm6, [{b0} + {s}]",
                "tdpbf16ps tmm0, tmm4, tmm6",
                "tileloadd tmm7, [{b1} + {s}]",
                "tdpbf16ps tmm1, tmm4, tmm7",
                "tileloadd tmm5, [{a1} + {s}]",
                "tdpbf16ps tmm2, tmm5, tmm6",
                "tdpbf16ps tmm3, tmm5, tmm7",
                a0 = in(reg) a.as_ptr(), a1 = in(reg) a.as_ptr().add(TILE_M * TILE_K),
                b0 = in(reg) a.as_ptr().add(2 * TILE_M * TILE_K), b1 = in(reg) a.as_ptr().add(3 * TILE_M * TILE_K),
                s = in(reg) 64usize, options(nostack, readonly)
            );
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / iters as f64;
        asm!("tilestored [{c} + {s}], tmm0", c = in(reg) c.as_mut_ptr(), s = in(reg) 128usize, options(nostack));
        ns + c[0] as f64 * 0.0
    }
}

/// Nanoseconds per 32x32xK block of the raw tile kernel with L1-resident operands (the
/// compute floor of `linear_bf16`), for the micro-benchmark.
#[cfg(target_arch = "x86_64")]
pub fn block_bench(k: usize, iters: usize) -> f64 {
    let kb = k / TILE_K;
    let a = vec![0x3f80u16; 2 * TILE_M * k];
    let b = vec![0x3f80u16; 2 * TILE_N * k];
    let mut c = vec![0f32; 4 * TILE_M * TILE_N];
    let t = std::time::Instant::now();
    for _ in 0..iters {
        unsafe {
            ensure_tiles();
            block_32x32(a.as_ptr(), b.as_ptr(), b.as_ptr().add(TILE_N * k), kb, Pf { near: 0, next: 0 }, c.as_mut_ptr(), 2 * TILE_N * 4);
        }
    }
    t.elapsed().as_secs_f64() * 1e9 / iters as f64 + c[0] as f64 * 0.0
}

impl PackedBf16 {
    /// Pull the packed tiles into L2 (`prefetcht1`), issued while an earlier op is running so the
    /// tile loads of this weight later hit L2 instead of L3.
    #[cfg(target_arch = "x86_64")]
    pub fn prefetch_l2(&self) {
        let p = self.data.as_ptr() as *const i8;
        let bytes = self.data.len() * 2;
        let mut off = 0;
        while off < bytes {
            unsafe { core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T1 }>(p.add(off)) };
            off += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    pub fn prefetch_l2(&self) {}
}

/// Same as `block_32x32` for a row block with at most 16 live rows: only the first A tile is
/// loaded and multiplied (the decoder's joint runs 8-frame blocks).
#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe fn block_16x32(a: *const u16, b0: *const u16, b1: *const u16, kb: usize, pf: Pf, c: *mut f32, c_stride: usize) {
    asm!("tilezero tmm0", "tilezero tmm1", options(nostack, nomem));
    const TILE: usize = TILE_M * TILE_N * 2;
    for k in 0..kb {
        let a0 = a.add(k * 2 * TILE);
        let bk0 = b0.add(k * TILE);
        let bk1 = b1.add(k * TILE);
        prefetch_step(b0, b1, k, kb, pf);
        asm!(
            "tileloadd tmm4, [{a0} + {s}]",
            "tileloadd tmm6, [{b0} + {s}]",
            "tdpbf16ps tmm0, tmm4, tmm6",
            "tileloadd tmm7, [{b1} + {s}]",
            "tdpbf16ps tmm1, tmm4, tmm7",
            a0 = in(reg) a0,
            b0 = in(reg) bk0,
            b1 = in(reg) bk1,
            s = in(reg) 64usize,
            options(nostack, readonly)
        );
    }
    let c01 = c.add(16);
    asm!(
        "tilestored [{c00} + {sc}], tmm0",
        "tilestored [{c01} + {sc}], tmm1",
        c00 = in(reg) c,
        c01 = in(reg) c01,
        sc = in(reg) c_stride,
        options(nostack)
    );
}

/// y[m, n] = x[m, k] · Wᵀ + b for a few rows (2..=16) with the row-major bf16 weight copy and
/// AVX512-BF16 `vdpbf16ps`: the weights stream through ordinary loads (not the serialised tile
/// loads), x is rounded to bf16 once (as the AMX path does for its A tiles). Register blocking:
/// MR (<= 8) rows x 2 output columns = 16 accumulators, every x load feeds two dot products and
/// every weight load feeds MR. The products are exact, the f32 accumulation order differs from AMX.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bf16,avx512bw")]
unsafe fn small_gemm_rows<const MR: usize>(w: &[u16], n0: usize, n1: usize, k: usize, xb: *const u16, bias: Option<&[f32]>, y: *mut f32, y_stride: usize) {
    use core::arch::x86_64::*;
    let kc = k / 32;
    let mut n = n0;
    while n < n1 {
        let two = n + 1 < n1;
        let w0 = w.as_ptr().add(n * k);
        let w1 = if two { w0.add(k) } else { w0 };
        let mut acc0 = [_mm512_setzero_ps(); MR];
        let mut acc1 = [_mm512_setzero_ps(); MR];
        for c in 0..kc {
            let wv0 = std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(w0.add(c * 32) as *const __m512i));
            let wv1 = std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(w1.add(c * 32) as *const __m512i));
            for r in 0..MR {
                let xv = std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(xb.add(r * k + c * 32) as *const __m512i));
                acc0[r] = _mm512_dpbf16_ps(acc0[r], xv, wv0);
                acc1[r] = _mm512_dpbf16_ps(acc1[r], xv, wv1);
            }
        }
        let b0 = bias.map_or(0.0, |b| b[n]);
        let b1 = if two { bias.map_or(0.0, |b| b[n + 1]) } else { 0.0 };
        for r in 0..MR {
            *y.add(r * y_stride + n) = _mm512_reduce_add_ps(acc0[r]) + b0;
            if two {
                *y.add(r * y_stride + n + 1) = _mm512_reduce_add_ps(acc1[r]) + b1;
            }
        }
        n += 2;
    }
}

/// Dispatch over row chunks of at most 8 (MR is a const generic so the accumulators stay in zmm).
#[cfg(target_arch = "x86_64")]
pub unsafe fn small_gemm_bf16_avx512(w: &[u16], n0: usize, n1: usize, k: usize, xb: &[u16], m: usize, bias: Option<&[f32]>, y: &mut [f32], y_stride: usize) {
    debug_assert_eq!(k % 32, 0);
    let mut r0 = 0;
    while r0 < m {
        let mr = (m - r0).min(8);
        let xp = xb.as_ptr().add(r0 * k);
        let yp = y.as_mut_ptr().add(r0 * y_stride);
        match mr {
            8 => small_gemm_rows::<8>(w, n0, n1, k, xp, bias, yp, y_stride),
            7 => small_gemm_rows::<7>(w, n0, n1, k, xp, bias, yp, y_stride),
            6 => small_gemm_rows::<6>(w, n0, n1, k, xp, bias, yp, y_stride),
            5 => small_gemm_rows::<5>(w, n0, n1, k, xp, bias, yp, y_stride),
            4 => small_gemm_rows::<4>(w, n0, n1, k, xp, bias, yp, y_stride),
            3 => small_gemm_rows::<3>(w, n0, n1, k, xp, bias, yp, y_stride),
            2 => small_gemm_rows::<2>(w, n0, n1, k, xp, bias, yp, y_stride),
            _ => small_gemm_rows::<1>(w, n0, n1, k, xp, bias, yp, y_stride),
        }
        r0 += mr;
    }
}

/// ys[b][row] = W[row, :] · xs[b] + bias[row] for several vectors at once: every weight chunk is
/// loaded once and used for all vectors, and per (row, vector) the arithmetic is exactly that of
/// `matvec_bf16_avx512` (two accumulators over the same chunk order, the single-accumulator
/// widening path for the rows the 4-row loop would not cover), so the results are bit-identical
/// to calling it once per vector. Up to 8 vectors per pass (16 accumulators in zmm).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn matvec_bf16_multi_avx512(w: &[u16], n: usize, k: usize, xs: &[&[f32]], bias: Option<&[f32]>, ys: &mut [&mut [f32]]) {
    use core::arch::x86_64::*;
    debug_assert_eq!(k % 16, 0);
    debug_assert_eq!(xs.len(), ys.len());
    let k32 = k / 32 * 32;
    let nb = xs.len();
    // permuted copies of every x (unpack lane order), contiguous [nb][k32]
    let mut xp = vec![0.0f32; nb * k32.max(1)];
    for (b, x) in xs.iter().enumerate() {
        let mut c = 0;
        while c < k32 {
            let src = &x[c..c + 32];
            let dst = &mut xp[b * k32 + c..b * k32 + c + 32];
            for l in 0..4 {
                for e in 0..4 {
                    dst[l * 4 + e] = src[l * 8 + e];
                    dst[16 + l * 4 + e] = src[l * 8 + 4 + e];
                }
            }
            c += 32;
        }
    }
    let zero = _mm512_setzero_si512();
    let n4 = n / 4 * 4; // rows the 4-row loop of the single kernel covers
    let mut b0 = 0;
    while b0 < nb {
        let bn = (nb - b0).min(8);
        for row in 0..n {
            let wr = w.as_ptr().add(row * k);
            let mut a = [_mm512_setzero_ps(); 8];
            let mut bb = [_mm512_setzero_ps(); 8];
            if row < n4 {
                let mut j = 0;
                while j < k32 {
                    let v = _mm512_loadu_si512(wr.add(j) as *const __m512i);
                    let wl = _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, v));
                    let wh = _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, v));
                    for b in 0..bn {
                        let xq = xp.as_ptr().add((b0 + b) * k32 + j);
                        a[b] = _mm512_fmadd_ps(wl, _mm512_loadu_ps(xq), a[b]);
                        bb[b] = _mm512_fmadd_ps(wh, _mm512_loadu_ps(xq.add(16)), bb[b]);
                    }
                    j += 32;
                }
                while j < k {
                    let wv = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(wr.add(j) as *const __m256i))));
                    for b in 0..bn {
                        a[b] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xs[b0 + b].as_ptr().add(j)), a[b]);
                    }
                    j += 16;
                }
                for b in 0..bn {
                    ys[b0 + b][row] = _mm512_reduce_add_ps(_mm512_add_ps(a[b], bb[b]));
                }
            } else {
                // tail rows of the single kernel: one accumulator, 16-wide widening
                let mut j = 0;
                while j < k {
                    let wv = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(wr.add(j) as *const __m256i))));
                    for b in 0..bn {
                        a[b] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(xs[b0 + b].as_ptr().add(j)), a[b]);
                    }
                    j += 16;
                }
                for b in 0..bn {
                    ys[b0 + b][row] = _mm512_reduce_add_ps(a[b]);
                }
            }
        }
        b0 += bn;
    }
    if let Some(bias) = bias {
        for y in ys.iter_mut() {
            for i in 0..n {
                y[i] += bias[i];
            }
        }
    }
}

/// f32 rows -> bf16 rows (round to nearest even, the same conversion as the A-tile packing).
#[cfg(target_arch = "x86_64")]
pub fn rows_to_bf16(x: &[f32], out: &mut [u16]) {
    debug_assert_eq!(x.len(), out.len());
    if std::arch::is_x86_feature_detected!("avx512f") && x.len() % 16 == 0 {
        let mut i = 0;
        while i < x.len() {
            unsafe { cvt16_f32_bf16(x.as_ptr().add(i), out.as_mut_ptr().add(i)) };
            i += 16;
        }
    } else {
        for (o, v) in out.iter_mut().zip(x.iter()) {
            *o = f32_to_bf16(*v);
        }
    }
}

pub fn avx512bf16_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static F: OnceLock<bool> = OnceLock::new();
        // vdpbf16ps zmm runs at ~2 cycles per instruction here, slower than the AMX tile path
        // for the joint blocks (5.6 vs 2.5 ms per clip at 1 thread) -> opt-in only
        return *F.get_or_init(|| std::arch::is_x86_feature_detected!("avx512bf16") && std::env::var("TYPHOON_DPBF16").is_ok());
    }
    #[allow(unreachable_code)]
    false
}

/// `TYPHOON_MV_PF`: rows ahead the bf16 matvec prefetches (default 8 = two 4-row groups, 0 = off)
pub fn matvec_prefetch_rows() -> usize {
    static D: OnceLock<usize> = OnceLock::new();
    *D.get_or_init(|| std::env::var("TYPHOON_MV_PF").ok().and_then(|s| s.parse().ok()).unwrap_or(8))
}

/// y[n] = W[n, :] · x + b with bf16 row-major weights (memory-bound path for M <= 4).
/// Weights are widened to f32 on the fly (AVX-512F), so only the bandwidth is halved: 32 bf16
/// are loaded at once and widened with two unpacks (a bf16 is the high half of its f32), which
/// leaves the values in a lane-interleaved order, so `x` is permuted into that order once per
/// call. The products are exact f32, identical to widening one by one.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn matvec_bf16_avx512(w: &[u16], n: usize, k: usize, x: &[f32], bias: Option<&[f32]>, y: &mut [f32]) {
    use core::arch::x86_64::*;
    debug_assert_eq!(k % 16, 0);
    let k32 = k / 32 * 32;
    // x permuted to the unpack order: per 32 elements, lo = [0..4, 8..12, 16..20, 24..28], hi = the rest
    let mut xp_stack = Aligned64(std::mem::MaybeUninit::<[f32; 4096]>::uninit());
    // every element of xp[..k32] is written by the permutation loop below before it is read
    let xp: &mut [f32] = if k32 <= 4096 {
        std::slice::from_raw_parts_mut(xp_stack.0.as_mut_ptr() as *mut f32, k32)
    } else {
        std::slice::from_raw_parts_mut(std::alloc::alloc(std::alloc::Layout::from_size_align(k32 * 4, 64).unwrap()) as *mut f32, k32)
    };
    let mut c = 0;
    while c < k32 {
        let src = &x[c..c + 32];
        for l in 0..4 {
            for e in 0..4 {
                xp[c + l * 4 + e] = src[l * 8 + e];
                xp[c + 16 + l * 4 + e] = src[l * 8 + 4 + e];
            }
        }
        c += 32;
    }
    let zero = _mm512_setzero_si512();
    let xs = x.as_ptr();
    let xpp = xp.as_ptr();
    // rows ahead that are prefetched while 4 rows are multiplied (0 = off): the weight is read as
    // four interleaved 2k-byte runs, a pattern the hardware prefetcher re-learns for every group
    let pf_rows = matvec_prefetch_rows();
    let w_end = w.as_ptr().add(n * k);
    let mut row = 0;
    while row + 4 <= n {
        let w0 = w.as_ptr().add(row * k);
        let w1 = w0.add(k);
        let w2 = w1.add(k);
        let w3 = w2.add(k);
        let pf = if pf_rows != 0 { w0.wrapping_add(pf_rows * k) } else { w_end };
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut b0 = _mm512_setzero_ps();
        let mut b1 = _mm512_setzero_ps();
        let mut b2 = _mm512_setzero_ps();
        let mut b3 = _mm512_setzero_ps();
        let mut j = 0;
        while j < k32 {
            let xlo = _mm512_loadu_ps(xpp.add(j));
            let xhi = _mm512_loadu_ps(xpp.add(j + 16));
            let ld = |p: *const u16| _mm512_loadu_si512(p as *const __m512i);
            let wl = |v: __m512i| _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, v));
            let wh = |v: __m512i| _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, v));
            if pf.wrapping_add(3 * k) < w_end {
                // the same four lines of the group `pf_rows` rows further on
                _mm_prefetch::<{ _MM_HINT_T0 }>(pf.add(j) as *const i8);
                _mm_prefetch::<{ _MM_HINT_T0 }>(pf.add(k + j) as *const i8);
                _mm_prefetch::<{ _MM_HINT_T0 }>(pf.add(2 * k + j) as *const i8);
                _mm_prefetch::<{ _MM_HINT_T0 }>(pf.add(3 * k + j) as *const i8);
            }
            let v0 = ld(w0.add(j));
            let v1 = ld(w1.add(j));
            let v2 = ld(w2.add(j));
            let v3 = ld(w3.add(j));
            a0 = _mm512_fmadd_ps(wl(v0), xlo, a0);
            b0 = _mm512_fmadd_ps(wh(v0), xhi, b0);
            a1 = _mm512_fmadd_ps(wl(v1), xlo, a1);
            b1 = _mm512_fmadd_ps(wh(v1), xhi, b1);
            a2 = _mm512_fmadd_ps(wl(v2), xlo, a2);
            b2 = _mm512_fmadd_ps(wh(v2), xhi, b2);
            a3 = _mm512_fmadd_ps(wl(v3), xlo, a3);
            b3 = _mm512_fmadd_ps(wh(v3), xhi, b3);
            j += 32;
        }
        // tail of 16 (k % 32 == 16)
        while j < k {
            let xv = _mm512_loadu_ps(xs.add(j));
            let l = |p: *const u16| _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(p as *const __m256i))));
            a0 = _mm512_fmadd_ps(l(w0.add(j)), xv, a0);
            a1 = _mm512_fmadd_ps(l(w1.add(j)), xv, a1);
            a2 = _mm512_fmadd_ps(l(w2.add(j)), xv, a2);
            a3 = _mm512_fmadd_ps(l(w3.add(j)), xv, a3);
            j += 16;
        }
        y[row] = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
        y[row + 1] = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
        y[row + 2] = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
        y[row + 3] = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
        row += 4;
    }
    if k32 > 4096 {
        std::alloc::dealloc(xpp as *mut u8, std::alloc::Layout::from_size_align(k32 * 4, 64).unwrap());
    }
    while row < n {
        let w0 = w.as_ptr().add(row * k);
        let mut a0 = _mm512_setzero_ps();
        let mut j = 0;
        while j < k {
            let xv = _mm512_loadu_ps(xs.add(j));
            let wv = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(_mm256_loadu_si256(w0.add(j) as *const __m256i))));
            a0 = _mm512_fmadd_ps(wv, xv, a0);
            j += 16;
        }
        y[row] = _mm512_reduce_add_ps(a0);
        row += 1;
    }
    if let Some(b) = bias {
        for i in 0..n {
            y[i] += b[i];
        }
    }
}

// ------------------------------------------------------------------------------------------
// int8 (W8A8) path: per-output-channel int8 weights, per-row (per frame) dynamic int8
// activations, int32 accumulation with TDPBSSD, f32 epilogue y = c * s_row * s_col + bias.
// ------------------------------------------------------------------------------------------

pub const TILE_K8: usize = 64; // int8 elements per A row / K per B tile

/// Weight packed for the int8 AMX kernel: tiles [n_blk][k_blk][16 rows][16 n][4] (VNNI-4).
pub struct PackedI8 {
    pub n: usize,
    pub k: usize,
    pub n_pad: usize,
    pub data: AVec<i8>,
    pub scales: Vec<f32>, // per output channel, len n_pad (0 for padding)
}

impl PackedI8 {
    pub fn pack(w: &[f32], n: usize, k: usize) -> Option<Self> {
        if k % TILE_K8 != 0 {
            return None;
        }
        assert_eq!(w.len(), n * k);
        let (q, sc) = quantize_rows_i8(w, n, k);
        let n_pad = n.div_ceil(2 * TILE_N) * 2 * TILE_N;
        let nb = n_pad / TILE_N;
        let kb = k / TILE_K8;
        let mut data: AVec<i8> = AVec::zeroed(nb * kb * TILE_M * TILE_N * 4);
        for nbi in 0..nb {
            for kbi in 0..kb {
                let base = (nbi * kb + kbi) * TILE_M * TILE_N * 4;
                for r in 0..TILE_M {
                    for nn in 0..TILE_N {
                        let n_idx = nbi * TILE_N + nn;
                        for p in 0..4 {
                            let k_idx = kbi * TILE_K8 + 4 * r + p;
                            data[base + (r * TILE_N + nn) * 4 + p] = if n_idx < n { q[n_idx * k + k_idx] } else { 0 };
                        }
                    }
                }
            }
        }
        let mut scales = vec![0f32; n_pad];
        scales[..n].copy_from_slice(&sc);
        Some(PackedI8 { n, k, n_pad, data, scales })
    }

    #[inline]
    fn tile(&self, nbi: usize, kbi: usize) -> *const i8 {
        let kb = self.k / TILE_K8;
        unsafe { self.data.as_ptr().add((nbi * kb + kbi) * TILE_M * TILE_N * 4) }
    }
}

/// Quantise A[m, k] rows to int8 with per-row scales and pack into tile panels
/// [mb][kb][2][16 rows][64]. Returns the per-row scales (len m_pad, 0 for padding).
#[cfg(target_arch = "x86_64")]
fn pack_a_panels_i8(x: &[f32], m: usize, k: usize, m_pad: usize, out: &mut [i8]) -> Vec<f32> {
    let kb = k / TILE_K8;
    const TILE: usize = TILE_M * TILE_K8;
    let mut scales = vec![0f32; m_pad];
    for i in 0..m {
        let src = &x[i * k..(i + 1) * k];
        let amax = src.iter().fold(0f32, |acc, v| acc.max(v.abs()));
        let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        scales[i] = s;
        let inv = 1.0 / s;
        let mb = i / (2 * TILE_M);
        let t = (i / TILE_M) % 2;
        let r = i % TILE_M;
        for kk in 0..kb {
            let base = ((mb * kb + kk) * 2 + t) * TILE + r * TILE_K8;
            let sv = &src[kk * TILE_K8..(kk + 1) * TILE_K8];
            let dst = &mut out[base..base + TILE_K8];
            for j in 0..TILE_K8 {
                dst[j] = (sv[j] * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    scales
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe fn block_32x32_i8(a: *const i8, b0: *const i8, b1: *const i8, kb: usize, c: *mut i32, c_stride: usize) {
    asm!("tilezero tmm0", "tilezero tmm1", "tilezero tmm2", "tilezero tmm3", options(nostack, nomem));
    const TILE: usize = TILE_M * TILE_K8; // bytes per 1 KB tile
    for k in 0..kb {
        let a0 = a.add(k * 2 * TILE);
        let a1 = a0.add(TILE);
        let bk0 = b0.add(k * TILE);
        let bk1 = b1.add(k * TILE);
        asm!(
            "tileloadd tmm4, [{a0} + {s}]",
            "tileloadd tmm6, [{b0} + {s}]",
            "tdpbssd tmm0, tmm4, tmm6",
            "tileloadd tmm7, [{b1} + {s}]",
            "tdpbssd tmm1, tmm4, tmm7",
            "tileloadd tmm5, [{a1} + {s}]",
            "tdpbssd tmm2, tmm5, tmm6",
            "tdpbssd tmm3, tmm5, tmm7",
            a0 = in(reg) a0,
            a1 = in(reg) a1,
            b0 = in(reg) bk0,
            b1 = in(reg) bk1,
            s = in(reg) 64usize,
            options(nostack, readonly)
        );
    }
    let c01 = c.add(16);
    let c10 = c.add(16 * c_stride / 4);
    let c11 = c10.add(16);
    asm!(
        "tilestored [{c00} + {sc}], tmm0",
        "tilestored [{c01} + {sc}], tmm1",
        "tilestored [{c10} + {sc}], tmm2",
        "tilestored [{c11} + {sc}], tmm3",
        c00 = in(reg) c,
        c01 = in(reg) c01,
        c10 = in(reg) c10,
        c11 = in(reg) c11,
        sc = in(reg) c_stride,
        options(nostack)
    );
}

/// y[M, n] = act(dequant(Aq[M, k] · Wqᵀ) + bias) with int8 tiles.
#[cfg(target_arch = "x86_64")]
pub fn linear_i8_act(x: &[f32], m: usize, w: &PackedI8, bias: Option<&[f32]>, act: Act, y: &mut [f32]) {
    let k = w.k;
    let n = w.n;
    assert_eq!(x.len(), m * k);
    assert_eq!(y.len(), m * n);
    let m_pad = m.div_ceil(2 * TILE_M) * 2 * TILE_M;
    let nthreads = crate::pool::threads();
    let par = nthreads > 1 && (m * n * k) >= (1 << 20);
    let kb = k / TILE_K8;
    let nb2 = w.n_pad / (2 * TILE_N);
    let mb2 = m_pad / (2 * TILE_M);
    let mut a: AVec<i8> = AVec::zeroed(m_pad * k);
    let row_scales = pack_a_panels_i8(x, m, k, m_pad, &mut a);
    let a_ptr = a.as_ptr() as usize;
    let y_ptr = y.as_mut_ptr() as usize;
    let w_ref = &*w;
    let rs = &row_scales;
    let block = |nbi: usize, mbi: usize| unsafe {
        ensure_tiles();
        let a_blk = (a_ptr as *const i8).add(mbi * 2 * TILE_M * k);
        let r0 = mbi * 2 * TILE_M;
        let c0 = nbi * 2 * TILE_N;
        let yp = y_ptr as *mut f32;
        let mut scratch_a = Aligned64([0i32; 4 * TILE_M * TILE_N]);
        let scratch = &mut scratch_a.0;
        block_32x32_i8(a_blk, w_ref.tile(2 * nbi, 0), w_ref.tile(2 * nbi + 1, 0), kb, scratch.as_mut_ptr(), 2 * TILE_N * 4);
        let rows = (m - r0).min(2 * TILE_M);
        let cols = (n - c0).min(2 * TILE_N);
        let mut outf = [0f32; 4 * TILE_M * TILE_N];
        for r in 0..rows {
            let sr = rs[r0 + r];
            let src = &scratch[r * 2 * TILE_N..r * 2 * TILE_N + cols];
            let dst = &mut outf[r * 2 * TILE_N..r * 2 * TILE_N + cols];
            let sc = &w_ref.scales[c0..c0 + cols];
            match bias {
                Some(b) => {
                    let bb = &b[c0..c0 + cols];
                    for j in 0..cols {
                        dst[j] = src[j] as f32 * sr * sc[j] + bb[j];
                    }
                }
                None => {
                    for j in 0..cols {
                        dst[j] = src[j] as f32 * sr * sc[j];
                    }
                }
            }
        }
        apply_act(act, &mut outf[..rows * 2 * TILE_N]);
        for r in 0..rows {
            let dst = std::slice::from_raw_parts_mut(yp.add((r0 + r) * n + c0), cols);
            dst.copy_from_slice(&outf[r * 2 * TILE_N..r * 2 * TILE_N + cols]);
        }
    };
    if !par {
        for nbi in 0..nb2 {
            for mbi in 0..mb2 {
                block(nbi, mbi);
            }
        }
    } else if nb2 >= 2 * nthreads || nb2 >= mb2 {
        crate::pool::run(nb2, |nbi| {
            for mbi in 0..mb2 {
                block(nbi, mbi);
            }
        });
    } else {
        crate::pool::run(mb2, |mbi| {
            for nbi in 0..nb2 {
                block(nbi, mbi);
            }
        });
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub fn linear_i8_act(_x: &[f32], _m: usize, _w: &PackedI8, _bias: Option<&[f32]>, _act: Act, _y: &mut [f32]) {
    unreachable!("AMX path only exists on x86_64")
}

/// Per-row symmetric int8 quantisation of a [n, k] weight: q = round(w / scale_row).
pub fn quantize_rows_i8(w: &[f32], n: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; n * k];
    let mut scales = vec![0f32; n];
    for r in 0..n {
        let row = &w[r * k..(r + 1) * k];
        let amax = row.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        scales[r] = s;
        let inv = 1.0 / s;
        for j in 0..k {
            q[r * k + j] = (row[j] * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (q, scales)
}

/// y[n] = scale[n] · (Wq[n, :] · x) + b with int8 row-major weights widened on the fly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn matvec_i8_avx512(w: &[i8], scales: &[f32], n: usize, k: usize, x: &[f32], bias: Option<&[f32]>, y: &mut [f32]) {
    use core::arch::x86_64::*;
    debug_assert_eq!(k % 16, 0);
    let xs = x.as_ptr();
    let l = |p: *const i8| _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p as *const __m128i)));
    let mut row = 0;
    while row + 4 <= n {
        let w0 = w.as_ptr().add(row * k);
        let w1 = w0.add(k);
        let w2 = w1.add(k);
        let w3 = w2.add(k);
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut j = 0;
        while j < k {
            let xv = _mm512_loadu_ps(xs.add(j));
            a0 = _mm512_fmadd_ps(l(w0.add(j)), xv, a0);
            a1 = _mm512_fmadd_ps(l(w1.add(j)), xv, a1);
            a2 = _mm512_fmadd_ps(l(w2.add(j)), xv, a2);
            a3 = _mm512_fmadd_ps(l(w3.add(j)), xv, a3);
            j += 16;
        }
        y[row] = _mm512_reduce_add_ps(a0) * scales[row];
        y[row + 1] = _mm512_reduce_add_ps(a1) * scales[row + 1];
        y[row + 2] = _mm512_reduce_add_ps(a2) * scales[row + 2];
        y[row + 3] = _mm512_reduce_add_ps(a3) * scales[row + 3];
        row += 4;
    }
    while row < n {
        let w0 = w.as_ptr().add(row * k);
        let mut a0 = _mm512_setzero_ps();
        let mut j = 0;
        while j < k {
            a0 = _mm512_fmadd_ps(l(w0.add(j)), _mm512_loadu_ps(xs.add(j)), a0);
            j += 16;
        }
        y[row] = _mm512_reduce_add_ps(a0) * scales[row];
        row += 1;
    }
    if let Some(b) = bias {
        for i in 0..n {
            y[i] += b[i];
        }
    }
}

pub fn matvec_i8(w: &[i8], scales: &[f32], n: usize, k: usize, x: &[f32], bias: Option<&[f32]>, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if k % 16 == 0 && std::arch::is_x86_feature_detected!("avx512f") {
        unsafe { matvec_i8_avx512(w, scales, n, k, x, bias, y) };
        return;
    }
    for row in 0..n {
        let wr = &w[row * k..(row + 1) * k];
        let mut s = 0.0f32;
        for j in 0..k {
            s += wr[j] as f32 * x[j];
        }
        y[row] = s * scales[row] + bias.map_or(0.0, |b| b[row]);
    }
}

/// Portable fallback for `matvec_bf16_avx512`.
pub fn matvec_bf16_scalar(w: &[u16], n: usize, k: usize, x: &[f32], bias: Option<&[f32]>, y: &mut [f32]) {
    for row in 0..n {
        let wr = &w[row * k..(row + 1) * k];
        let mut s = 0.0f32;
        for j in 0..k {
            s += bf16_to_f32(wr[j]) * x[j];
        }
        y[row] = s + bias.map_or(0.0, |b| b[row]);
    }
}

pub fn matvec_bf16(w: &[u16], n: usize, k: usize, x: &[f32], bias: Option<&[f32]>, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if k % 16 == 0 && std::arch::is_x86_feature_detected!("avx512f") {
        unsafe { matvec_bf16_avx512(w, n, k, x, bias, y) };
        return;
    }
    matvec_bf16_scalar(w, n, k, x, bias, y)
}

#[cfg(not(target_arch = "x86_64"))]
pub fn linear_bf16(_x: &[f32], _m: usize, _w: &PackedBf16, _bias: Option<&[f32]>, _y: &mut [f32]) {
    unreachable!("AMX path only exists on x86_64")
}

#[cfg(not(target_arch = "x86_64"))]
pub fn linear_bf16_axpy(_x: &[f32], _m: usize, _w: &PackedBf16, _bias: Option<&[f32]>, _alpha: f32, _y: &mut [f32]) {
    unreachable!("AMX path on a non-x86 target")
}

#[cfg(not(target_arch = "x86_64"))]
pub fn linear_bf16_act(_x: &[f32], _m: usize, _w: &PackedBf16, _bias: Option<&[f32]>, _act: Act, _y: &mut [f32]) {
    unreachable!("AMX path only exists on x86_64")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip() {
        for v in [0.0f32, 1.0, -1.5, 3.14159, 1e-3, 123456.0] {
            let r = bf16_to_f32(f32_to_bf16(v));
            assert!((r - v).abs() <= v.abs() * 4e-3 + 1e-6, "{v} -> {r}");
        }
    }

    #[test]
    fn amx_int8_linear_matches_reference() {
        if !amx_available() {
            return;
        }
        let (m, n, k) = (37, 50, 128);
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 104729) % 89) as f32 / 89.0 - 0.5).collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        let packed = PackedI8::pack(&w, n, k).unwrap();
        let mut y = vec![0f32; m * n];
        linear_i8_act(&x, m, &packed, Some(&bias), Act::None, &mut y);
        for i in 0..m {
            let mut want = 0.0f32;
            let mut got_max = 0.0f32;
            for j in 0..n {
                let mut s = bias[j];
                for l in 0..k {
                    s += x[i * k + l] * w[j * k + l];
                }
                want = want.max(s.abs());
                got_max = got_max.max((y[i * n + j] - s).abs());
            }
            assert!(got_max < 0.05 * (1.0 + want), "row {i}: max err {got_max} vs scale {want}");
        }
    }

    #[test]
    fn matvec_i8_matches_reference() {
        let (n, k) = (37, 64);
        let x: Vec<f32> = (0..k).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 104729) % 89) as f32 / 89.0 - 0.5).collect();
        let (q, sc) = quantize_rows_i8(&w, n, k);
        let mut y = vec![0f32; n];
        matvec_i8(&q, &sc, n, k, &x, None, &mut y);
        for j in 0..n {
            let mut s = 0.0f32;
            let mut ref_ = 0.0f32;
            for l in 0..k {
                s += q[j * k + l] as f32 * x[l];
                ref_ += w[j * k + l] * x[l];
            }
            s *= sc[j];
            assert!((y[j] - s).abs() < 1e-4 * (1.0 + s.abs()), "{j}: {} vs {s}", y[j]);
            assert!((y[j] - ref_).abs() < 0.05 * (1.0 + ref_.abs()), "{j}: quantised {} vs f32 {ref_}", y[j]);
        }
    }

    #[test]
    fn matvec_bf16_matches_reference() {
        let (n, k) = (37, 64);
        let x: Vec<f32> = (0..k).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 104729) % 89) as f32 / 89.0 - 0.5).collect();
        let wb: Vec<u16> = w.iter().map(|v| f32_to_bf16(*v)).collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        let mut y = vec![0f32; n];
        matvec_bf16(&wb, n, k, &x, Some(&bias), &mut y);
        for j in 0..n {
            let mut s = bias[j];
            for l in 0..k {
                s += bf16_to_f32(wb[j * k + l]) * x[l];
            }
            assert!((y[j] - s).abs() < 1e-4 * (1.0 + s.abs()), "{j}: {} vs {s}", y[j]);
        }
    }

    /// the AVX-512 epilogue gives the bits of the scalar one: every activation, with and without
    /// bias, plain and accumulating, row counts on both sides of the 16 / 32 row kernels, widths
    /// with and without a partial last column block
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn vector_epilogue_is_bit_identical() {
        if !amx_available() || !std::arch::is_x86_feature_detected!("avx512f") {
            eprintln!("AMX / AVX-512 not available, skipping");
            return;
        }
        let mut seed = 0x2545F4914F6CDD1Du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 8.0
        };
        // every shape stays under the size the engine threads split (the tests share one process
        // and the pool takes one caller at a time)
        for &(m, n, k) in &[(1usize, 32usize, 64usize), (5, 96, 64), (16, 64, 256), (17, 100, 64), (32, 96, 128), (46, 128, 128), (70, 70, 64), (184, 64, 64)] {
            assert!(m * n * k < 1 << 20);
            let mut x: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
            for v in x.iter_mut().step_by(7) {
                *v = 0.0;
            }
            let w: Vec<f32> = (0..n * k).map(|_| rnd() * 0.1).collect();
            let bias: Vec<f32> = (0..n).map(|_| rnd()).collect();
            let y0: Vec<f32> = (0..m * n).map(|_| rnd()).collect();
            let packed = PackedBf16::pack(&w, n, k).unwrap();
            for act in [Act::None, Act::Relu, Act::Silu] {
                for b in [None, Some(bias.as_slice())] {
                    for axpy in [None, Some(0.5f32), Some(1.0)] {
                        if axpy.is_some() && act != Act::None {
                            continue;
                        }
                        let (mut ys, mut yv) = (y0.clone(), y0.clone());
                        linear_bf16_epi_with(&x, m, &packed, b, act, axpy, &mut ys, false);
                        linear_bf16_epi_with(&x, m, &packed, b, act, axpy, &mut yv, true);
                        let same = ys.iter().zip(yv.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
                        assert!(same, "m={m} n={n} k={k} act={act:?} bias={} axpy={axpy:?}", b.is_some());
                    }
                }
            }
        }
    }

    /// lin1 -> bf16 panels -> lin2 (the fused feed-forward path) gives the bits of lin1 into an
    /// f32 matrix followed by lin2 on it, with the vector and the scalar epilogue
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn panels_between_two_linears_are_bit_identical() {
        if !amx_available() || !std::arch::is_x86_feature_detected!("avx512f") {
            eprintln!("AMX / AVX-512 not available, skipping");
            return;
        }
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 6.0
        };
        // shapes under the size the engine threads split, see `vector_epilogue_is_bit_identical`
        for &(m, d, h) in &[(1usize, 64usize, 128usize), (5, 64, 256), (16, 64, 64), (17, 96, 128), (32, 64, 256), (46, 64, 256), (70, 64, 128), (120, 64, 128)] {
            assert!(m * d * h < 1 << 20);
            let x: Vec<f32> = (0..m * d).map(|_| rnd()).collect();
            let w1: Vec<f32> = (0..h * d).map(|_| rnd() * 0.1).collect();
            let b1: Vec<f32> = (0..h).map(|_| rnd()).collect();
            let w2: Vec<f32> = (0..d * h).map(|_| rnd() * 0.1).collect();
            let b2: Vec<f32> = (0..d).map(|_| rnd()).collect();
            let y0: Vec<f32> = (0..m * d).map(|_| rnd()).collect();
            let (p1, p2) = (PackedBf16::pack(&w1, h, d).unwrap(), PackedBf16::pack(&w2, d, h).unwrap());
            for act in [Act::None, Act::Relu, Act::Silu] {
                for alpha in [0.5f32, 1.0] {
                    // reference: f32 matrix in between, scalar epilogue
                    let mut hm = vec![0f32; m * h];
                    linear_bf16_epi_with(&x, m, &p1, Some(&b1), act, None, &mut hm, false);
                    let mut y_ref = y0.clone();
                    linear_bf16_epi_with(&hm, m, &p2, Some(&b2), Act::None, Some(alpha), &mut y_ref, false);
                    for vec_epi in [false, true] {
                        // a dirty buffer: the padding rows must be cleared by the writer
                        let mut panels = AVec::<u16>::zeroed(m.div_ceil(32) * 32 * h + 64);
                        panels.fill(0x3F80);
                        let mut y = y0.clone();
                        linear_bf16_act_to_panels_with(&x, m, &p1, Some(&b1), act, &mut panels, vec_epi);
                        linear_bf16_axpy_from_panels_with(&panels, m, &p2, Some(&b2), alpha, &mut y, vec_epi);
                        let same = y.iter().zip(y_ref.iter()).all(|(a, b)| a.to_bits() == b.to_bits());
                        assert!(same, "m={m} d={d} h={h} act={act:?} alpha={alpha} vec_epi={vec_epi}");
                    }
                }
            }
        }
    }

    #[test]
    fn amx_linear_matches_reference() {
        if !amx_available() {
            eprintln!("AMX not available, skipping");
            return;
        }
        let (m, n, k) = (37, 50, 64);
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 104729) % 89) as f32 / 89.0 - 0.5).collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        let packed = PackedBf16::pack(&w, n, k).unwrap();
        let mut y = vec![0f32; m * n];
        linear_bf16(&x, m, &packed, Some(&bias), &mut y);
        // reference with bf16-rounded inputs
        for i in 0..m {
            for j in 0..n {
                let mut s = bias[j];
                for l in 0..k {
                    s += bf16_to_f32(f32_to_bf16(x[i * k + l])) * bf16_to_f32(f32_to_bf16(w[j * k + l]));
                }
                let got = y[i * n + j];
                assert!((got - s).abs() < 1e-3 * (1.0 + s.abs()), "({i},{j}) got {got} want {s}");
            }
        }
    }
}
