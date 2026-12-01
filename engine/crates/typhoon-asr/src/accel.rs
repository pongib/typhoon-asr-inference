//! Apple Silicon: matrix products through Accelerate.
//!
//! On a Mac there is no AMX-bf16 path; what is fast there is Accelerate's `cblas_sgemm`, which
//! runs f32 products on the matrix coprocessor of the M-series chips (measured on an M2 Pro:
//! 1.1 TFLOP/s for the 56 x 256 x 1024 product of a feed-forward layer, against ~60 GFLOP/s for
//! a NEON kernel on one performance core). It is the same route MLX takes on its CPU backend.
//! The products stay f32 end to end, so this path gives NeMo's f32 results (`verify` ALL MATCH)
//! and none of the bf16 rounding of the AMX path.
//!
//! Two details matter for speed: Accelerate is much faster when the second operand is given as
//! B[k][n] than when it has to transpose a PyTorch-layout weight [n][k] on every call (587 vs 170
//! GFLOP/s for the 8-row joint product), so `Linear` keeps its weight pre-transposed on this
//! path; and the buffers are 64-byte aligned like everywhere else.
//!
//! Only compiled on macOS; `TYPHOON_NO_ACCELERATE=1` falls back to the portable gemm crate.

use std::sync::OnceLock;

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_sgemm(
        layout: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    /// vForce: y[i] = ln(x[i]) for i in 0..*n (y may be x)
    fn vvlogf(y: *mut f32, x: *const f32, n: *const i32);
}

/// In-place natural log of a slice through vForce (the mel front end takes 80 logs per frame).
pub fn ln_inplace(x: &mut [f32]) {
    let n = x.len() as i32;
    // SAFETY: x is valid for n elements; vvlogf allows y == x
    unsafe { vvlogf(x.as_mut_ptr(), x.as_ptr(), &n) };
}

const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;

/// Accelerate is linked on every macOS build; this is the runtime switch.
pub fn available() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_NO_ACCELERATE").is_err())
}

/// Weights of at least this many bytes are copied to a per-thread scratch before a product
/// (`TYPHOON_STAGE_KB`, 0 = never).
fn stage_min_bytes() -> usize {
    static D: OnceLock<usize> = OnceLock::new();
    *D.get_or_init(|| std::env::var("TYPHOON_STAGE_KB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(256) * 1024)
}

thread_local! {
    static STAGE: std::cell::RefCell<crate::aligned::AVec<f32>> = const { std::cell::RefCell::new(crate::aligned::AVec::new()) };
}

/// C[m,n] = A[m,k] · B[k][n] for a weight that is used once per utterance (an encoder linear).
///
/// Such a weight has not been touched since the previous utterance, and Accelerate reads memory
/// it has not seen recently very slowly: the 4 MB weight of a 115M feed-forward layer takes 466 us
/// cold against 99 us when the same buffer is reused, and pre-reading it does not help (382 us) -
/// the matrix coprocessor pays for every page it has no translation for. `memcpy` streams the same
/// 4 MB in 78 us, so the weight is copied into one per-thread scratch buffer, always the same
/// pages, and multiplied from there: 178 us in total.
pub fn sgemm_staged(m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], c: &mut [f32], ldc: usize) {
    let len = k * n;
    let min = stage_min_bytes();
    if min == 0 || len * 4 < min {
        return sgemm(m, n, k, a, lda, b, n, false, c, ldc, false);
    }
    STAGE.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.grow_zeroed(len);
        sc[..len].copy_from_slice(&b[..len]);
        sgemm(m, n, k, a, lda, &sc[..len], n, false, c, ldc, false);
    });
}

/// C[m,n] (+)= A[m,k] · B, all row-major with leading dimensions `lda` / `ldb` / `ldc`.
/// `b_transposed = false`: B is [k][n]; `true`: B is given as [n][k] (a PyTorch weight).
#[allow(clippy::too_many_arguments)]
pub fn sgemm(m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize, b_transposed: bool, c: &mut [f32], ldc: usize, accumulate: bool) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    assert!(a.len() >= (m - 1) * lda + k, "sgemm: A too short");
    assert!(c.len() >= (m - 1) * ldc + n, "sgemm: C too short");
    if b_transposed {
        assert!(b.len() >= (n - 1) * ldb + k, "sgemm: B too short");
    } else {
        assert!(b.len() >= (k - 1) * ldb + n, "sgemm: B too short");
    }
    // SAFETY: the three buffers cover the regions cblas reads / writes (checked above)
    unsafe {
        cblas_sgemm(
            ROW_MAJOR,
            NO_TRANS,
            if b_transposed { TRANS } else { NO_TRANS },
            m as i32,
            n as i32,
            k as i32,
            1.0,
            a.as_ptr(),
            lda as i32,
            b.as_ptr(),
            ldb as i32,
            if accumulate { 1.0 } else { 0.0 },
            c.as_mut_ptr(),
            ldc as i32,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgemm_matches_naive_both_layouts() {
        let (m, n, k) = (7usize, 5usize, 11usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.11).cos()).collect(); // [k][n]
        let mut bt = vec![0.0f32; n * k]; // [n][k]
        for l in 0..k {
            for j in 0..n {
                bt[j * k + l] = b[l * n + j];
            }
        }
        let mut want = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                want[i * n + j] = (0..k).map(|l| a[i * k + l] * b[l * n + j]).sum();
            }
        }
        let mut c = vec![0.0f32; m * n];
        sgemm(m, n, k, &a, k, &b, n, false, &mut c, n, false);
        assert!(c.iter().zip(want.iter()).all(|(x, y)| (x - y).abs() < 1e-4));
        sgemm(m, n, k, &a, k, &bt, k, true, &mut c, n, true);
        assert!(c.iter().zip(want.iter()).all(|(x, y)| (x - 2.0 * y).abs() < 1e-4));
    }
}
