//! Small f32 GEMM for the attention products (K = 64 or K = T): C[m,n] (+)= A[m,k] · B[k,n]
//! with A row-major (row stride `a_rs`) and B given as [k][n] rows (row stride `b_rs`, n
//! contiguous). On x86-64 it runs on the kernels of the packed linear layers (`f32k`): blocks of
//! up to 24 rows of A against 16 columns of B in registers with AVX-512, 6 rows with AVX2.
//! Exact f32 (no bf16 anywhere).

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
    assert!(a.len() >= (m - 1) * a_rs + k, "A is [m][k] with rows a_rs apart");
    assert!(k == 0 || b.len() >= (k - 1) * b_rs + n, "B is [k][n] with rows b_rs apart");
    assert!(c.len() >= (m - 1) * c_rs + n, "C is [m][n] with rows c_rs apart");
    #[cfg(target_os = "macos")]
    if crate::accel::available() {
        crate::accel::sgemm(m, n, k, a, a_rs, b, b_rs, false, c, c_rs, accumulate);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    match crate::f32k::isa() {
        // (the kernels the packed linear layers run on: one choice for the whole f32 path)
        Some(isa) => {
            // SAFETY: the slices cover what the product reads and writes (asserted above)
            unsafe { crate::f32k::gemm_rows(isa, m, n, k, a.as_ptr(), a_rs, b.as_ptr(), b_rs, c.as_mut_ptr(), c_rs, accumulate) };
            return;
        }
        None if std::arch::is_x86_feature_detected!("avx512f") => {
            // (the packed linear kernels are switched off; the attention products keep theirs)
            unsafe { crate::f32k::gemm_rows(crate::f32k::Isa::Avx512, m, n, k, a.as_ptr(), a_rs, b.as_ptr(), b_rs, c.as_mut_ptr(), c_rs, accumulate) };
            return;
        }
        None => {}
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
            // the AVX2 kernel, on any CPU that has it
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                for acc in [true, false] {
                    let mut got = vec![0.5f32; m * (n + 2)];
                    let mut want = got.clone();
                    unsafe { crate::f32k::gemm_rows(crate::f32k::Isa::Avx2, m, n, k, a.as_ptr(), k + 3, b.as_ptr(), n + 5, got.as_mut_ptr(), n + 2, acc) };
                    gemm_scalar(m, n, k, &a, k + 3, &b, n + 5, &mut want, n + 2, acc);
                    for (x, y) in got.iter().zip(want.iter()) {
                        assert!((x - y).abs() < 1e-3 * (1.0 + y.abs()), "avx2 {m}x{n}x{k} acc {acc}: {x} vs {y}");
                    }
                }
            }
        }
    }
}
