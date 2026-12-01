//! Small f32 GEMM for the attention products (K = 64 or K = T): C[m,n] (+)= A[m,k] · B[k,n]
//! with A row-major (row stride `a_rs`) and B given as [k][n] rows (row stride `b_rs`, n
//! contiguous). AVX-512 register-blocked micro-kernel: 24 rows x 16 columns of C live in zmm
//! accumulators, one B row load + 24 broadcast-FMAs per k. Exact f32 (no bf16 anywhere).

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use core::arch::x86_64::*;

    /// One MR x 16 block over the full K. `mask` selects the valid columns (n tail).
    #[target_feature(enable = "avx512f")]
    unsafe fn block<const MR: usize>(k: usize, a: *const f32, a_rs: usize, b: *const f32, b_rs: usize, c: *mut f32, c_rs: usize, mask: u16, accumulate: bool) {
        let mut acc = [_mm512_setzero_ps(); MR];
        if accumulate {
            for i in 0..MR {
                acc[i] = _mm512_maskz_loadu_ps(mask, c.add(i * c_rs));
            }
        }
        for l in 0..k {
            let bv = _mm512_maskz_loadu_ps(mask, b.add(l * b_rs));
            for i in 0..MR {
                acc[i] = _mm512_fmadd_ps(_mm512_set1_ps(*a.add(i * a_rs + l)), bv, acc[i]);
            }
        }
        for i in 0..MR {
            _mm512_mask_storeu_ps(c.add(i * c_rs), mask, acc[i]);
        }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn rows_dispatch(mr: usize, k: usize, a: *const f32, a_rs: usize, b: *const f32, b_rs: usize, c: *mut f32, c_rs: usize, mask: u16, acc: bool) {
        match mr {
            24 => block::<24>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            23 => block::<23>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            22 => block::<22>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            21 => block::<21>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            20 => block::<20>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            19 => block::<19>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            18 => block::<18>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            17 => block::<17>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            16 => block::<16>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            15 => block::<15>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            14 => block::<14>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            13 => block::<13>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            12 => block::<12>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            11 => block::<11>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            10 => block::<10>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            9 => block::<9>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            8 => block::<8>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            7 => block::<7>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            6 => block::<6>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            5 => block::<5>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            4 => block::<4>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            3 => block::<3>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            2 => block::<2>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            1 => block::<1>(k, a, a_rs, b, b_rs, c, c_rs, mask, acc),
            _ => {}
        }
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn gemm(m: usize, n: usize, k: usize, a: &[f32], a_rs: usize, b: &[f32], b_rs: usize, c: &mut [f32], c_rs: usize, accumulate: bool) {
        const MR: usize = 24;
        let mut i = 0;
        while i < m {
            let mr = (m - i).min(MR);
            let mut j = 0;
            while j < n {
                let nc = (n - j).min(16);
                let mask: u16 = if nc == 16 { 0xFFFF } else { (1u16 << nc) - 1 };
                rows_dispatch(mr, k, a.as_ptr().add(i * a_rs), a_rs, b.as_ptr().add(j), b_rs, c.as_mut_ptr().add(i * c_rs + j), c_rs, mask, accumulate);
                j += 16;
            }
            i += MR;
        }
    }
}

fn gemm_scalar(m: usize, n: usize, k: usize, a: &[f32], a_rs: usize, b: &[f32], b_rs: usize, c: &mut [f32], c_rs: usize, accumulate: bool) {
    for i in 0..m {
        for j in 0..n {
            let mut s = if accumulate { c[i * c_rs + j] } else { 0.0 };
            for l in 0..k {
                s += a[i * a_rs + l] * b[l * b_rs + j];
            }
            c[i * c_rs + j] = s;
        }
    }
}

/// C[m,n] (+)= A[m,k] · B[k,n]; B rows are n-contiguous with stride `b_rs`.
pub fn gemm_bk(m: usize, n: usize, k: usize, a: &[f32], a_rs: usize, b: &[f32], b_rs: usize, c: &mut [f32], c_rs: usize, accumulate: bool) {
    if m == 0 || n == 0 {
        return;
    }
    debug_assert!(a.len() >= (m - 1) * a_rs + k);
    debug_assert!(b.len() >= (k - 1) * b_rs + n);
    debug_assert!(c.len() >= (m - 1) * c_rs + n);
    #[cfg(target_os = "macos")]
    if crate::accel::available() {
        crate::accel::sgemm(m, n, k, a, a_rs, b, b_rs, false, c, c_rs, accumulate);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        unsafe { avx512::gemm(m, n, k, a, a_rs, b, b_rs, c, c_rs, accumulate) };
        return;
    }
    gemm_scalar(m, n, k, a, a_rs, b, b_rs, c, c_rs, accumulate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemm_bk_matches_scalar() {
        for &(m, n, k) in &[(95usize, 95usize, 64usize), (24, 16, 8), (25, 17, 3), (1, 1, 1), (50, 118, 64), (95, 64, 95)] {
            let a: Vec<f32> = (0..m * (k + 3)).map(|i| ((i * 31) % 17) as f32 * 0.1 - 0.8).collect();
            let b: Vec<f32> = (0..k * (n + 5)).map(|i| ((i * 13) % 11) as f32 * 0.2 - 1.0).collect();
            let mut c1 = vec![0.5f32; m * (n + 2)];
            let mut c2 = c1.clone();
            gemm_bk(m, n, k, &a, k + 3, &b, n + 5, &mut c1, n + 2, true);
            gemm_scalar(m, n, k, &a, k + 3, &b, n + 5, &mut c2, n + 2, true);
            for (x, y) in c1.iter().zip(c2.iter()) {
                assert!((x - y).abs() < 1e-3 * (1.0 + y.abs()), "{m}x{n}x{k}: {x} vs {y}");
            }
        }
    }
}
