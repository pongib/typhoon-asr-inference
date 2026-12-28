//! Minimal row-major f32 matrix + the handful of primitives the model needs.
//!
//! The only external numeric kernel is the `gemm` crate (pure-Rust, AVX-512/NEON micro-kernels).
//! Everything else (layer norm, activations, softmax, depthwise convs, LSTM, greedy decode)
//! is written here.

use gemm::Parallelism;

#[derive(Clone, Debug)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Mat { rows, cols, data: vec![0.0; rows * cols] }
    }
    /// A matrix whose every element is written before it is read (skips the zero fill).
    pub fn uninit(rows: usize, cols: usize) -> Self {
        let n = rows * cols;
        let mut data = Vec::with_capacity(n);
        // SAFETY: f32 has no invalid bit patterns; callers overwrite every element.
        unsafe { data.set_len(n) };
        Mat { rows, cols, data }
    }
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), rows * cols, "Mat::from_vec shape mismatch");
        Mat { rows, cols, data }
    }
    #[inline]
    pub fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
    #[inline]
    pub fn row_mut(&mut self, i: usize) -> &mut [f32] {
        &mut self.data[i * self.cols..(i + 1) * self.cols]
    }
}

/// Number of threads handed to the gemm crate. 0 = use the rayon global pool size.
pub fn parallelism() -> Parallelism {
    Parallelism::Rayon(0)
}

/// C[m,n] (+)= A[m,k] · B[k,n] with explicit strides (in elements), multi-threaded.
///
/// `accumulate = false` overwrites C, `true` adds to it.
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_rs: usize,
    a_cs: usize,
    b: &[f32],
    b_rs: usize,
    b_cs: usize,
    c: &mut [f32],
    c_rs: usize,
    c_cs: usize,
    accumulate: bool,
) {
    gemm_f32_par(m, n, k, a, a_rs, a_cs, b, b_rs, b_cs, c, c_rs, c_cs, accumulate, parallelism());
}

/// Single-threaded variant (small products inside the decoder loop).
#[allow(clippy::too_many_arguments)]
pub fn gemm_f32_st(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_rs: usize,
    a_cs: usize,
    b: &[f32],
    b_rs: usize,
    b_cs: usize,
    c: &mut [f32],
    c_rs: usize,
    c_cs: usize,
    accumulate: bool,
) {
    gemm_f32_par(m, n, k, a, a_rs, a_cs, b, b_rs, b_cs, c, c_rs, c_cs, accumulate, Parallelism::None);
}

#[allow(clippy::too_many_arguments)]
pub fn gemm_f32_par(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    a_rs: usize,
    a_cs: usize,
    b: &[f32],
    b_rs: usize,
    b_cs: usize,
    c: &mut [f32],
    c_rs: usize,
    c_cs: usize,
    accumulate: bool,
    par: Parallelism,
) {
    if m == 0 || n == 0 {
        return;
    }
    debug_assert!(a.len() >= (m - 1) * a_rs + (k.max(1) - 1) * a_cs + 1);
    debug_assert!(b.len() >= (k.max(1) - 1) * b_rs + (n - 1) * b_cs + 1);
    debug_assert!(c.len() >= (m - 1) * c_rs + (n - 1) * c_cs + 1);
    #[cfg(target_os = "macos")]
    if k > 0 && a_cs == 1 && c_cs == 1 && (b_cs == 1 || b_rs == 1) && crate::accel::available() {
        // row-major A and C; B either [k][n] (b_cs == 1) or a [n][k] weight read transposed (b_rs == 1)
        let _ = par;
        if b_cs == 1 {
            crate::accel::sgemm(m, n, k, a, a_rs, b, b_rs, false, c, c_rs, accumulate);
        } else {
            crate::accel::sgemm(m, n, k, a, a_rs, b, b_cs, true, c, c_rs, accumulate);
        }
        return;
    }
    // SAFETY: bounds checked above (debug) and all strides describe in-bounds views.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            c.as_mut_ptr(),
            c_cs as isize,
            c_rs as isize,
            accumulate,
            a.as_ptr(),
            a_cs as isize,
            a_rs as isize,
            b.as_ptr(),
            b_cs as isize,
            b_rs as isize,
            if accumulate { 1.0 } else { 0.0 },
            1.0,
            false,
            false,
            false,
            par,
        );
    }
}

/// A PyTorch-style linear layer: weight stored as [out_features, in_features].
/// When `packed` is set (AMX-capable CPU, K % 32 == 0) `forward` runs the bf16 tile kernel.
pub struct Linear {
    pub out_f: usize,
    pub in_f: usize,
    pub w: Vec<f32>,
    pub b: Option<Vec<f32>>,
    pub packed: Option<crate::amx::PackedBf16>,
    /// int8 (W8A8) tiles; when set, `forward_act` prefers this over the bf16 tiles
    pub packed_i8: Option<crate::amx::PackedI8>,
    /// bf16 row-major copy for the memory-bound small-M (matvec) path
    pub w_bf16: Option<crate::aligned::AVec<u16>>,
    /// int8 row-major copy (+ per-row scales) for the same path, half the bytes again
    pub w_i8: Option<(Vec<i8>, Vec<f32>)>,
    /// the weight transposed to [in_f][out_f] for the Accelerate path (macOS); when set, `w` has
    /// been released
    pub w_t: Option<crate::aligned::AVec<f32>>,
    /// Accelerate path: this weight is used once per utterance, so it is multiplied from a staged
    /// copy (see `accel::sgemm_staged`); false for the decoder's weights, which stay warm
    pub staged: bool,
    /// the weight in panels for the packed f32 kernels (`f32k`): x86-64 without AMX
    pub packed_f32: Option<crate::f32k::PackedF32>,
    /// the weight in 8 bits for the int8 kernels (`i8k`: VNNI, and the AMX tiles where the CPU
    /// has them); when set, every product of this layer is computed in 8 bits
    pub packed_q8: Option<crate::i8k::PackedQ8>,
}

impl Linear {
    pub fn new(out_f: usize, in_f: usize, w: Vec<f32>, b: Option<Vec<f32>>) -> Self {
        assert_eq!(w.len(), out_f * in_f, "Linear weight shape");
        if let Some(b) = &b {
            assert_eq!(b.len(), out_f, "Linear bias shape");
        }
        Linear { out_f, in_f, w, b, packed: None, packed_i8: None, w_bf16: None, w_i8: None, w_t: None, staged: false, packed_f32: None, packed_q8: None }
    }

    /// Pack a bf16 copy of the weight for the AMX kernel (no-op when AMX is unavailable).
    pub fn enable_amx(&mut self) -> bool {
        if self.packed_q8.is_some() {
            return false; // this layer computes in 8 bits (`enable_int8`)
        }
        if crate::amx::amx_available() {
            self.packed = crate::amx::PackedBf16::pack(&self.w, self.out_f, self.in_f);
        }
        self.packed.is_some()
    }

    /// The f32 fast path of a machine without AMX. Apple Silicon: keep the weight as
    /// B[in_f][out_f], the layout Accelerate multiplies fastest, and release the [out_f][in_f]
    /// original (not with TYPHOON_NO_ACCELERATE=1). x86-64: pack the weight for the f32 kernels
    /// of `f32k` (AVX-512 or AVX2, whichever the CPU has). Elsewhere nothing: the portable product.
    pub fn enable_accelerate(&mut self, staged: bool) -> bool {
        if self.packed_q8.is_some() {
            return false; // this layer computes in 8 bits (`enable_int8`)
        }
        self.staged = staged;
        #[cfg(not(target_os = "macos"))]
        if self.packed_f32.is_none() && !self.w.is_empty() {
            self.packed_f32 = crate::f32k::PackedF32::pack(&self.w, self.out_f, self.in_f);
            return self.packed_f32.is_some();
        }
        #[cfg(target_os = "macos")]
        if crate::accel::available() && self.w_t.is_none() && !self.w.is_empty() {
            let (n, k) = (self.out_f, self.in_f);
            let mut wt = crate::aligned::AVec::<f32>::zeroed(n * k);
            for j in 0..n {
                let row = &self.w[j * k..(j + 1) * k];
                for (l, v) in row.iter().enumerate() {
                    wt[l * n + j] = *v;
                }
            }
            self.w_t = Some(wt);
            self.w = Vec::new();
        }
        self.w_t.is_some()
    }

    /// Quantise and pack the weight for the int8 kernels of `i8k` (no-op on a CPU without VNNI).
    /// A layer packed this way needs none of the other packings.
    pub fn enable_int8(&mut self) -> bool {
        if self.packed_q8.is_none() && !self.w.is_empty() {
            self.packed_q8 = crate::i8k::PackedQ8::pack(&self.w, self.out_f, self.in_f);
        }
        self.packed_q8.is_some()
    }

    /// Pack int8 (W8A8) tiles for the AMX int8 kernel.
    pub fn enable_amx_int8(&mut self) -> bool {
        if crate::amx::amx_available() {
            self.packed_i8 = crate::amx::PackedI8::pack(&self.w, self.out_f, self.in_f);
        }
        self.packed_i8.is_some()
    }

    /// Keep an int8 (per-row scale) copy so 1..4-row products stream a quarter of the bytes.
    pub fn enable_i8_matvec(&mut self) -> bool {
        if self.in_f % 16 == 0 {
            self.w_i8 = Some(crate::amx::quantize_rows_i8(&self.w, self.out_f, self.in_f));
        }
        self.w_i8.is_some()
    }

    /// Keep a bf16 row-major copy so 1..4-row products stream half the bytes.
    pub fn enable_bf16_matvec(&mut self) -> bool {
        if self.in_f % 16 == 0 {
            let mut wb = crate::aligned::AVec::<u16>::zeroed(self.w.len());
            for (o, v) in wb.iter_mut().zip(self.w.iter()) {
                *o = crate::amx::f32_to_bf16(*v);
            }
            self.w_bf16 = Some(wb);
        }
        self.w_bf16.is_some()
    }

    /// y[M, out] = x[M, in] · Wᵀ + b
    pub fn forward(&self, x: &Mat) -> Mat {
        assert_eq!(x.cols, self.in_f, "Linear input dim");
        let mut y = Mat::uninit(x.rows, self.out_f);
        self.forward_into(x, &mut y);
        y
    }

    /// y = act(x · Wᵀ + b), with the activation fused into the AMX epilogue when available.
    pub fn forward_act(&self, x: &Mat, act: crate::amx::Act) -> Mat {
        let mut y = Mat::uninit(x.rows, self.out_f);
        self.forward_act_into(x, act, &mut y);
        y
    }

    /// The packed weight when a product over `rows` rows takes the AMX bf16 tile path (what
    /// `forward_act_into` and `forward_axpy_into` would use), None otherwise.
    #[cfg(target_arch = "x86_64")]
    pub fn amx_bf16(&self, rows: usize) -> Option<&crate::amx::PackedBf16> {
        if self.packed_i8.is_none() && (rows > 4 || self.w_bf16.is_none()) {
            self.packed.as_ref()
        } else {
            None
        }
    }

    /// y += alpha * (x · Wᵀ + b): the residual add of a conformer sub-layer, fused into the AMX
    /// epilogue when available (same operations in the same order as a separate axpy).
    pub fn forward_axpy_into(&self, x: &Mat, alpha: f32, y: &mut Mat) {
        assert_eq!(x.cols, self.in_f);
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, self.out_f);
        if let (Some(p), true) = (&self.packed, self.packed_i8.is_none() && (x.rows > 4 || self.w_bf16.is_none())) {
            crate::amx::linear_bf16_axpy(&x.data, x.rows, p, self.b.as_deref(), alpha, &mut y.data);
            return;
        }
        let h = self.forward(x);
        for (yi, hi) in y.data.iter_mut().zip(h.data.iter()) {
            *yi += alpha * hi;
        }
    }

    /// `forward_act` written straight into a caller-provided [rows * out] slice.
    pub fn forward_act_slice(&self, x: &Mat, act: crate::amx::Act, y: &mut [f32]) {
        assert_eq!(x.cols, self.in_f);
        assert_eq!(y.len(), x.rows * self.out_f);
        if let (Some(p), true) = (&self.packed, self.packed_i8.is_none() && (x.rows > 4 || self.w_bf16.is_none())) {
            crate::amx::linear_bf16_act(&x.data, x.rows, p, self.b.as_deref(), act, y);
            return;
        }
        let o = self.forward_act(x, act);
        y.copy_from_slice(&o.data);
    }

    pub fn forward_act_into(&self, x: &Mat, act: crate::amx::Act, y: &mut Mat) {
        if let Some(p) = &self.packed_q8 {
            assert_eq!(x.cols, self.in_f);
            assert_eq!(y.rows, x.rows);
            assert_eq!(y.cols, self.out_f);
            crate::i8k::linear_q8_act(&x.data, x.rows, p, self.b.as_deref(), act, &mut y.data);
            return;
        }
        if let (Some(p), true) = (&self.packed_i8, x.rows > 4 || self.w_bf16.is_none()) {
            assert_eq!(x.cols, self.in_f);
            assert_eq!(y.rows, x.rows);
            assert_eq!(y.cols, self.out_f);
            crate::amx::linear_i8_act(&x.data, x.rows, p, self.b.as_deref(), act, &mut y.data);
            return;
        }
        if let (Some(p), true) = (&self.packed, x.rows > 4 || self.w_bf16.is_none()) {
            assert_eq!(x.cols, self.in_f);
            assert_eq!(y.rows, x.rows);
            assert_eq!(y.cols, self.out_f);
            crate::amx::linear_bf16_act(&x.data, x.rows, p, self.b.as_deref(), act, &mut y.data);
            return;
        }
        self.forward_into(x, y);
        match act {
            crate::amx::Act::None => {}
            crate::amx::Act::Relu => relu_inplace(&mut y.data),
            crate::amx::Act::Silu => silu_inplace(&mut y.data),
        }
    }

    pub fn forward_into(&self, x: &Mat, y: &mut Mat) {
        assert_eq!(x.cols, self.in_f);
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, self.out_f);
        #[cfg(target_os = "macos")]
        if let Some(wt) = &self.w_t {
            if self.staged {
                crate::accel::sgemm_staged(x.rows, self.out_f, self.in_f, &x.data, self.in_f, wt, &mut y.data, self.out_f);
            } else {
                crate::accel::sgemm(x.rows, self.out_f, self.in_f, &x.data, self.in_f, wt, self.out_f, false, &mut y.data, self.out_f, false);
            }
            if let Some(b) = &self.b {
                for row in y.data.chunks_mut(self.out_f) {
                    for (v, bv) in row.iter_mut().zip(b.iter()) {
                        *v += *bv;
                    }
                }
            }
            return;
        }
        if let Some(p) = &self.packed_q8 {
            crate::i8k::linear_q8(&x.data, x.rows, p, self.b.as_deref(), &mut y.data);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if x.rows >= 2 && x.rows <= 16 && self.in_f % 32 == 0 && self.w_i8.is_none() && crate::amx::avx512bf16_available() {
            if let Some(wb) = &self.w_bf16 {
                // decoder joint blocks (8 frames): AVX512-BF16 rows kernel, weights split statically
                // across the decoder threads like the AMX path
                let (m, k, n) = (x.rows, self.in_f, self.out_f);
                let mut xb = vec![0u16; m * k];
                crate::amx::rows_to_bf16(&x.data, &mut xb);
                let b = self.b.as_deref();
                let dt = crate::pool::dec_threads();
                if dt > 1 && n * k >= (1 << 17) {
                    let ym = crate::pool::SharedMut::new(&mut y.data);
                    crate::pool::run_static_n(dt, |j| {
                        let (n0, n1) = (j * n / dt, (j + 1) * n / dt);
                        let yy = unsafe { ym.slice(0, m * n) };
                        unsafe { crate::amx::small_gemm_bf16_avx512(wb, n0, n1, k, &xb, m, b, yy, n) };
                    });
                } else {
                    unsafe { crate::amx::small_gemm_bf16_avx512(wb, 0, n, k, &xb, m, b, &mut y.data, n) };
                }
                return;
            }
        }
        if x.rows == 1 || (x.rows <= 4 && self.packed.is_none() && self.packed_i8.is_none()) {
            // memory-bound matvec: with a thread pool, stream the weight rows in parallel so every
            // core reads its own slice (the decoder's LSTM / joint weights are 1-3 MB per step)
            let (k, n) = (self.in_f, self.out_f);
            let nthreads = crate::pool::threads();
            let par = nthreads > 1 && n * k >= (1 << 17);
            if let Some((wq, sc)) = &self.w_i8 {
                for r in 0..x.rows {
                    let (xr, b) = (x.row(r), self.b.as_deref());
                    if !par {
                        crate::amx::matvec_i8(wq, sc, n, k, xr, b, y.row_mut(r));
                    } else {
                        let ym = crate::pool::SharedMut::new(y.row_mut(r));
                        let t = crate::pool::dec_threads();
                        crate::pool::run_static_n(t, |j| {
                            let (r0, r1) = (j * n / t, (j + 1) * n / t);
                            let yc = unsafe { ym.slice(r0, r1) };
                            crate::amx::matvec_i8(&wq[r0 * k..r1 * k], &sc[r0..r1], r1 - r0, k, xr, b.map(|b| &b[r0..r1]), yc);
                        });
                    }
                }
                return;
            }
            if let Some(wb) = &self.w_bf16 {
                for r in 0..x.rows {
                    let (xr, b) = (x.row(r), self.b.as_deref());
                    if !par {
                        crate::amx::matvec_bf16(wb, n, k, xr, b, y.row_mut(r));
                    } else {
                        let ym = crate::pool::SharedMut::new(y.row_mut(r));
                        let t = crate::pool::dec_threads();
                        crate::pool::run_static_n(t, |j| {
                            let (r0, r1) = (j * n / t, (j + 1) * n / t);
                            let yc = unsafe { ym.slice(r0, r1) };
                            crate::amx::matvec_bf16(&wb[r0 * k..r1 * k], r1 - r0, k, xr, b.map(|b| &b[r0..r1]), yc);
                        });
                    }
                }
                return;
            }
        }
        if let Some(p) = &self.packed_i8 {
            crate::amx::linear_i8_act(&x.data, x.rows, p, self.b.as_deref(), crate::amx::Act::None, &mut y.data);
            return;
        }
        if let Some(p) = &self.packed {
            crate::amx::linear_bf16(&x.data, x.rows, p, self.b.as_deref(), &mut y.data);
            return;
        }
        if let Some(p) = &self.packed_f32 {
            crate::f32k::linear_f32(&x.data, x.rows, p, self.b.as_deref(), &mut y.data);
            return;
        }
        // B = Wᵀ : element (k, n) lives at w[n * in_f + k]  -> row stride 1, col stride in_f
        gemm_f32(
            x.rows, self.out_f, self.in_f,
            &x.data, x.cols, 1,
            &self.w, 1, self.in_f,
            &mut y.data, y.cols, 1,
            false,
        );
        if let Some(b) = &self.b {
            for r in 0..y.rows {
                let row = y.row_mut(r);
                for (v, bv) in row.iter_mut().zip(b.iter()) {
                    *v += *bv;
                }
            }
        }
    }

    /// Prefetch this layer's packed weights into L2 (no-op without AMX packing).
    pub fn prefetch_weights(&self) {
        if let Some(p) = &self.packed {
            p.prefetch_l2();
        }
    }

    /// Like `forward_into` but never takes the single-row matvec shortcut: the packed (AMX) tile
    /// path is used for any row count, so a 1-row block gets exactly the arithmetic of an 8-row
    /// block (needed for batched decoding to be bit-identical with single-utterance decoding).
    pub fn forward_into_rows(&self, x: &Mat, y: &mut Mat) {
        if let Some(p) = &self.packed {
            if self.packed_i8.is_none() {
                assert_eq!(x.cols, self.in_f);
                assert_eq!(y.rows, x.rows);
                assert_eq!(y.cols, self.out_f);
                crate::amx::linear_bf16(&x.data, x.rows, p, self.b.as_deref(), &mut y.data);
                return;
            }
        }
        self.forward_into(x, y)
    }

    /// ys[b] = W·xs[b] + b for several vectors with one pass over the weights (bit-identical to
    /// `forward_into` on each vector alone); falls back to per-vector products without a bf16 copy.
    pub fn matvec_multi(&self, xs: &[&[f32]], ys: &mut [Vec<f32>]) {
        #[cfg(target_arch = "x86_64")]
        if let Some(wb) = &self.w_bf16 {
            if crate::fastmath::has_avx512() && self.w_i8.is_none() {
                let (k, n) = (self.in_f, self.out_f);
                let t = crate::pool::dec_threads();
                if t > 1 && crate::pool::threads() > 1 && n * k >= (1 << 17) {
                    // every decoder thread streams its own slice of the weight rows, for all vectors
                    let yms: Vec<crate::pool::SharedMut> = ys.iter_mut().map(|v| crate::pool::SharedMut::new(v.as_mut_slice())).collect();
                    let b = self.b.as_deref();
                    crate::pool::run_static_n(t, |j| {
                        let (r0, r1) = (j * n / t, (j + 1) * n / t);
                        let mut yr: Vec<&mut [f32]> = yms.iter().map(|ym| unsafe { ym.slice(r0, r1) }).collect();
                        unsafe { crate::amx::matvec_bf16_multi_avx512(&wb[r0 * k..r1 * k], r1 - r0, k, xs, b.map(|b| &b[r0..r1]), &mut yr) };
                    });
                    return;
                }
                let mut yr: Vec<&mut [f32]> = ys.iter_mut().map(|v| v.as_mut_slice()).collect();
                unsafe { crate::amx::matvec_bf16_multi_avx512(wb, self.out_f, self.in_f, xs, self.b.as_deref(), &mut yr) };
                return;
            }
        }
        for (x, y) in xs.iter().zip(ys.iter_mut()) {
            let xm = Mat::from_vec(1, self.in_f, x.to_vec());
            let mut ym = Mat::zeros(1, self.out_f);
            self.forward_into(&xm, &mut ym);
            y.copy_from_slice(&ym.data);
        }
    }

    /// Single-vector product y[out] = W·x + b (used by the transducer decoder).
    pub fn matvec_into(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_f);
        debug_assert_eq!(y.len(), self.out_f);
        for (o, yo) in y.iter_mut().enumerate() {
            let w = &self.w[o * self.in_f..(o + 1) * self.in_f];
            *yo = dot(w, x) + self.b.as_ref().map_or(0.0, |b| b[o]);
        }
    }
}

/// Dot product with 8 independent accumulators so the compiler can vectorise.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let chunks = n / 8;
    let mut acc = [0.0f32; 8];
    for i in 0..chunks {
        let a8 = &a[i * 8..i * 8 + 8];
        let b8 = &b[i * 8..i * 8 + 8];
        for j in 0..8 {
            acc[j] += a8[j] * b8[j];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for i in chunks * 8..n {
        s += a[i] * b[i];
    }
    s
}

#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(gamma: Vec<f32>, beta: Vec<f32>) -> Self {
        assert_eq!(gamma.len(), beta.len());
        LayerNorm { gamma, beta, eps: 1e-5 }
    }
    pub fn forward(&self, x: &Mat) -> Mat {
        let mut y = Mat::uninit(x.rows, x.cols);
        self.forward_into(x, &mut y);
        y
    }
    /// x = LayerNorm(x) in place
    pub fn forward_inplace(&self, x: &mut Mat) {
        assert_eq!(x.cols, self.gamma.len());
        let (rows, cols) = (x.rows, x.cols);
        let xm = crate::pool::SharedMut::new(&mut x.data);
        let f = |r0: usize, r1: usize| {
            let p = unsafe { xm.slice(r0 * cols, r1 * cols) }.as_mut_ptr();
            // SAFETY: rows r0..r1 belong to this task alone; in == out is allowed
            unsafe { crate::fastmath::layernorm_block(p, p, r1 - r0, cols, &self.gamma, &self.beta, self.eps) };
        };
        if rows >= 16 && crate::pool::threads() > 1 {
            crate::pool::run_chunks(rows, 4, f);
        } else {
            f(0, rows);
        }
    }

    pub fn forward_into(&self, x: &Mat, y: &mut Mat) {
        assert_eq!(x.cols, self.gamma.len());
        assert_eq!(y.rows, x.rows);
        assert_eq!(y.cols, x.cols);
        let (rows, cols) = (x.rows, x.cols);
        let ym = crate::pool::SharedMut::new(&mut y.data);
        let f = |r0: usize, r1: usize| {
            let yc = unsafe { ym.slice(r0 * cols, r1 * cols) };
            // SAFETY: x rows r0..r1 are read, the task's own y rows written; x and y are distinct
            unsafe { crate::fastmath::layernorm_block(x.data.as_ptr().add(r0 * cols), yc.as_mut_ptr(), r1 - r0, cols, &self.gamma, &self.beta, self.eps) };
        };
        if rows >= 16 && crate::pool::threads() > 1 {
            crate::pool::run_chunks(rows, 4, f);
        } else {
            f(0, rows);
        }
    }
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    crate::fastmath::sigmoid(x)
}

#[inline]
pub fn silu(x: f32) -> f32 {
    crate::fastmath::silu(x)
}

pub fn silu_inplace(x: &mut [f32]) {
    crate::fastmath::silu_inplace(x)
}

pub fn relu_inplace(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = v.max(0.0);
    }
}

/// In-place softmax over a slice.
pub fn softmax_inplace(x: &mut [f32]) {
    crate::fastmath::softmax_inplace(x)
}

pub fn argmax(x: &[f32]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 64 && crate::fastmath::has_avx512() {
        return unsafe { argmax_avx512(x) };
    }
    argmax_scalar(x)
}

fn argmax_scalar(x: &[f32]) -> usize {
    let mut best = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best
}

/// First index of the maximum (ties -> lowest index, like the scalar loop and torch.max).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn argmax_avx512(x: &[f32]) -> usize {
    use core::arch::x86_64::*;
    let n = x.len();
    let mut best = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut i = 0;
    while i + 16 <= n {
        best = _mm512_max_ps(best, _mm512_loadu_ps(x.as_ptr().add(i)));
        i += 16;
    }
    let mut m = _mm512_reduce_max_ps(best);
    for &v in &x[i..] {
        if v > m {
            m = v;
        }
    }
    // first position of the maximum
    let mv = _mm512_set1_ps(m);
    let mut i = 0;
    while i + 16 <= n {
        let k = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(_mm512_loadu_ps(x.as_ptr().add(i)), mv);
        if k != 0 {
            return i + k.trailing_zeros() as usize;
        }
        i += 16;
    }
    for j in i..n {
        if x[j] == m {
            return j;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut c = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0;
                for l in 0..k {
                    s += a[i * k + l] * b[l * n + j];
                }
                c[i * n + j] = s;
            }
        }
        c
    }

    #[test]
    fn gemm_matches_naive() {
        let (m, n, k) = (7, 5, 11);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.11).cos()).collect();
        let want = naive(m, n, k, &a, &b);
        let mut c = vec![0.0; m * n];
        gemm_f32(m, n, k, &a, k, 1, &b, n, 1, &mut c, n, 1, false);
        for (x, y) in c.iter().zip(want.iter()) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
        // accumulate
        gemm_f32(m, n, k, &a, k, 1, &b, n, 1, &mut c, n, 1, true);
        for (x, y) in c.iter().zip(want.iter()) {
            assert!((x - 2.0 * y).abs() < 1e-4, "{x} vs {}", 2.0 * y);
        }
    }

    #[test]
    fn linear_matches_naive() {
        let lin = Linear::new(3, 4, vec![1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.], Some(vec![0.5, -0.5, 1.0]));
        let x = Mat::from_vec(2, 4, vec![1., 0., 0., 0., 1., 1., 1., 1.]);
        let y = lin.forward(&x);
        assert_eq!(y.row(0), &[1.5, 4.5, 10.0]);
        assert_eq!(y.row(1), &[10.5, 25.5, 43.0]);
        let mut v = vec![0.0; 3];
        lin.matvec_into(&[1., 1., 1., 1.], &mut v);
        assert_eq!(v, vec![10.5, 25.5, 43.0]);
    }

    #[test]
    fn layernorm_basic() {
        let ln = LayerNorm::new(vec![1.0; 4], vec![0.0; 4]);
        let y = ln.forward(&Mat::from_vec(1, 4, vec![1., 2., 3., 4.]));
        let r = y.row(0);
        assert!((r[0] + 1.3416).abs() < 1e-3 && (r[3] - 1.3416).abs() < 1e-3);
    }
}
