//! Micro-benchmark for the bf16 AMX linear kernel vs the f32 gemm crate.
//!   amxbench [threads]
use std::time::Instant;
use typhoon_asr_edge::amx::{amx_available, linear_bf16, PackedBf16};
use typhoon_asr_edge::tensor::{Linear, Mat};

// every allocation of 1 KB or more on a cache-line boundary (see `aligned`)
#[global_allocator]
static GLOBAL: typhoon_asr_edge::aligned::AlignedAlloc = typhoon_asr_edge::aligned::AlignedAlloc;

fn sgemm_bench() {
    use typhoon_asr_edge::sgemm::gemm_bk;
    use typhoon_asr_edge::tensor::gemm_f32_st;
    for &(m, n, k, b_rs) in &[(95usize, 95usize, 64usize, 95usize), (24, 118, 64, 189), (95, 64, 95, 1536), (192, 192, 64, 192), (192, 64, 192, 1536)] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i * 31) % 17) as f32 * 0.1 - 0.8).collect();
        let bm: Vec<f32> = (0..k * b_rs).map(|i| ((i * 13) % 11) as f32 * 0.2 - 1.0).collect();
        let mut c = vec![0.0f32; m * n];
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        let iters = 2000;
        for _ in 0..50 { gemm_bk(m, n, k, &a, k, &bm, b_rs, &mut c, n, false); }
        let t = Instant::now();
        for _ in 0..iters { gemm_bk(m, n, k, &a, k, &bm, b_rs, &mut c, n, false); }
        let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        // gemm crate, same product (B as [k][n] with row stride b_rs)
        let mut c2 = vec![0.0f32; m * n];
        for _ in 0..50 { gemm_f32_st(m, n, k, &a, k, 1, &bm, b_rs, 1, &mut c2, n, 1, false); }
        let t = Instant::now();
        for _ in 0..iters { gemm_f32_st(m, n, k, &a, k, 1, &bm, b_rs, 1, &mut c2, n, 1, false); }
        let us2 = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let maxd = c.iter().zip(c2.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        println!("sgemm M={m:4} N={n:4} K={k:4}: ours {us:7.1} us {:6.1} GFLOPS | gemm crate {us2:7.1} us {:6.1} GFLOPS | maxdiff {maxd:.2e}", flops / us / 1e3, flops / us2 / 1e3);
    }
}

/// Sequential read bandwidth of one core (64-byte loads): how fast weights can be streamed from
/// L2 / L3 / DRAM with and without software prefetch and transparent huge pages.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn stream_bench() {
    use core::arch::x86_64::*;
    unsafe fn region(len: usize, huge: bool) -> *mut u8 {
        const H: usize = 2 << 20;
        let raw = libc::mmap(std::ptr::null_mut(), len + H, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) as usize;
        let p = (raw + H - 1) & !(H - 1);
        libc::madvise(p as *mut libc::c_void, len, if huge { libc::MADV_HUGEPAGE } else { libc::MADV_NOHUGEPAGE });
        let s = std::slice::from_raw_parts_mut(p as *mut u8, len);
        for (i, b) in s.iter_mut().enumerate() {
            *b = (i * 31 + 7) as u8;
        }
        p as *mut u8
    }
    #[target_feature(enable = "avx512f")]
    unsafe fn sweep(p: *const u8, len: usize, pf: usize, hint: i32) -> u64 {
        let mut acc = _mm512_setzero_si512();
        let mut off = 0;
        while off < len {
            if pf > 0 {
                match hint {
                    0 => _mm_prefetch::<{ _MM_HINT_T0 }>(p.add(off + pf) as *const i8),
                    1 => _mm_prefetch::<{ _MM_HINT_T1 }>(p.add(off + pf) as *const i8),
                    _ => _mm_prefetch::<{ _MM_HINT_T2 }>(p.add(off + pf) as *const i8),
                }
            }
            acc = _mm512_add_epi32(acc, _mm512_load_si512(p.add(off) as *const __m512i));
            off += 64;
        }
        _mm512_reduce_add_epi32(acc) as u64
    }
    for &(len, label) in &[(1usize << 20, "1 MB (L2)"), (6 << 20, "6 MB (L3)"), (40 << 20, "40 MB (L3)"), (256 << 20, "256 MB (DRAM)")] {
        for huge in [false, true] {
            let p = unsafe { region(len, huge) };
            let reps = ((1usize << 31) / len).clamp(4, 2000);
            let mut line = format!("stream {label:14} {}:", if huge { "THP " } else { "4 KB" });
            for &(pf, hint) in &[(0usize, 0), (512, 0), (2048, 0), (2048, 1), (8192, 1), (32768, 1), (8192, 2)] {
                let mut x = 0u64;
                unsafe { x ^= sweep(p, len, pf, hint) };
                let t = Instant::now();
                for _ in 0..reps {
                    unsafe { x ^= sweep(p, len, pf, hint) };
                }
                let gbs = (len * reps) as f64 / t.elapsed().as_secs_f64() / 1e9;
                line += &format!("  pf{}@T{} {:5.1}", pf, hint, gbs + (x & 0) as f64);
            }
            println!("{line}  GB/s");
        }
    }
}

/// One GEMM shape cycled over `w` distinct packed weights (so the weights are read from L2, L3
/// or DRAM depending on the total size): microseconds per GEMM and the weight bytes streamed
/// per second.
#[cfg(target_arch = "x86_64")]
fn gemm_stream_bench() {
    for &(m, k, n) in &[(56usize, 256usize, 1024usize), (56, 1024, 256), (56, 512, 2048), (56, 2048, 512), (8, 640, 2054)] {
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 104729) % 89) as f32 / 89.0 - 0.5).collect();
        let mut y = vec![0f32; m * n];
        let bytes = n.div_ceil(32) * 32 * k * 2;
        let mut line = format!("M={m:3} K={k:4} N={n:4} ({:4} KB):", bytes / 1024);
        let sizes: Vec<usize> = std::env::var("STREAM_MB").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| vec![0, 6, 40, 240]);
        for total_mb in sizes {
            let count = if total_mb == 0 { 1 } else { (total_mb << 20) / bytes };
            let mats: Vec<PackedBf16> = (0..count).map(|_| PackedBf16::pack(&w, n, k).unwrap()).collect();
            let passes = (3000 / count).max(3);
            for wm in mats.iter() {
                linear_bf16(&x, m, wm, None, &mut y);
            }
            // STREAM_SPIN_MS: idle time (no memory traffic) between two passes over the set, to see
            // how long the shared L3 keeps weights that are not being touched
            let spin_ms: f64 = std::env::var("STREAM_SPIN_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            let passes = if spin_ms > 0.0 { passes.min(40) } else { passes };
            let mut busy = 0.0f64;
            let t = Instant::now();
            for _ in 0..passes {
                for wm in mats.iter() {
                    linear_bf16(&x, m, wm, None, &mut y);
                }
                if spin_ms > 0.0 {
                    let s0 = Instant::now();
                    while s0.elapsed().as_secs_f64() * 1e3 < spin_ms {
                        std::hint::spin_loop();
                    }
                    busy += s0.elapsed().as_secs_f64();
                }
            }
            let us = (t.elapsed().as_secs_f64() - busy) * 1e6 / (passes * count) as f64;
            line += &format!("  {:>3} MB: {us:7.1} us {:5.1} GB/s", if total_mb == 0 { bytes >> 20 } else { total_mb }, bytes as f64 / us / 1e3);
        }
        println!("{line}");
    }
}

/// How one linear scales with the number of rows (1, 2, 4, 8 utterances of 46 frames stacked):
/// time per row with the weight hot (one matrix, repeated) and cold (distinct matrices cycled,
/// `ROWS_MB` in total, default 240), and the nanoseconds per k-step of the block kernel.
#[cfg(target_arch = "x86_64")]
fn rows_bench() {
    use typhoon_asr_edge::amx::{linear_bf16_act, Act};
    let total_mb: usize = std::env::var("ROWS_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(240);
    let ms: Vec<usize> = std::env::var("ROWS_M").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or_else(|| vec![46, 92, 184, 368]);
    for &(k, n, act, name) in &[
        (256usize, 1024usize, Act::Silu, "33M ff.lin1"),
        (1024, 256, Act::None, "33M ff.lin2"),
        (256, 768, Act::None, "33M att.qkv"),
        (512, 2048, Act::Silu, "115M ff.lin1"),
        (2048, 512, Act::None, "115M ff.lin2"),
        (512, 1536, Act::None, "115M att.qkv"),
    ] {
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 104729) % 89) as f32 / 89.0 - 0.5).collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        let bytes = n.div_ceil(32) * 32 * k * 2;
        let count = ((total_mb << 20) / bytes).max(2);
        let mats: Vec<PackedBf16> = (0..count).map(|_| PackedBf16::pack(&w, n, k).unwrap()).collect();
        println!("{name}: K={k} N={n}, weight {} KB, cold = {count} matrices ({total_mb} MB)", bytes / 1024);
        for &m in &ms {
            let x: Vec<f32> = (0..m * k).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
            let mut y = vec![0f32; m * n];
            let ksteps = (m.div_ceil(32) * n.div_ceil(32) * (k / 32)) as f64;
            let flops = 2.0 * m as f64 * n as f64 * k as f64;
            let mut line = format!("  M={m:4}");
            for (label, cold) in [("hot", false), ("cold", true)] {
                let iters = if cold { count.max(40) } else { ((3e9 / flops) as usize).clamp(20, 4000) };
                for i in 0..iters.min(count.max(8)) {
                    linear_bf16_act(&x, m, &mats[if cold { i % count } else { 0 }], Some(&bias), act, &mut y);
                }
                let t = Instant::now();
                for i in 0..iters {
                    linear_bf16_act(&x, m, &mats[if cold { i % count } else { 0 }], Some(&bias), act, &mut y);
                }
                let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
                line += &format!("  | {label:4} {us:8.1} us  {:6.3} us/row  {:5.1} ns/k-step  {:6.0} GFLOPS", us / m as f64, us * 1e3 / ksteps, flops / us / 1e3);
            }
            println!("{line}");
        }
    }
}

fn main() {
    typhoon_asr_edge::tune_allocator();
    let threads: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1);
    typhoon_asr_edge::pool::init(threads);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    println!("threads {threads}, amx {}", amx_available());
    #[cfg(target_arch = "x86_64")]
    if amx_available() {
        let tdp = typhoon_asr_edge::amx::tmul_bench(200000);
        let ld = typhoon_asr_edge::amx::tileload_bench(200000);
        let ks = typhoon_asr_edge::amx::kstep_bench(100000);
        let (same, t1) = typhoon_asr_edge::amx::tileload_bench2(200000);
        println!("tmul: {tdp:.1} ns per TDPBF16PS (operands in tiles) = {:.0} GFLOPS; tileloadd: {ld:.1} ns per 1 KB tile from L1 (same dest {same:.1}, tileloaddt1 {t1:.1}); k-step (4 loads + 4 TDPs, L1): {ks:.1} ns", 2.0 * 16.0 * 16.0 * 32.0 / tdp);
        for off in [0usize, 16, 32, 48] {
            let (ld, ks) = typhoon_asr_edge::amx::align_bench(200000, off);
            println!("alignment +{off:2} B: tileloadd {ld:.1} ns, k-step {ks:.1} ns");
        }
        {
            // bf16 matvec (decoder LSTM shape) with the weight at a 64-byte boundary vs 16 B past it
            let (n, k) = (2560usize, 640usize);
            let buf: Vec<u16> = (0..n * k + 64).map(|i| typhoon_asr_edge::amx::f32_to_bf16(((i * 104729) % 89) as f32 / 89.0 - 0.5)).collect();
            let x: Vec<f32> = (0..k).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
            let mut y = vec![0f32; n];
            let base = ((buf.as_ptr() as usize + 63) & !63) - buf.as_ptr() as usize;
            for off in [0usize, 16, 32] {
                let w = &buf[(base + off) / 2..(base + off) / 2 + n * k];
                for rows in [16usize, 2560] {
                    let iters = if rows == 16 { 20000 } else { 300 };
                    for _ in 0..10 { typhoon_asr_edge::amx::matvec_bf16(&w[..rows * k], rows, k, &x, None, &mut y[..rows]); }
                    let t = Instant::now();
                    for _ in 0..iters { typhoon_asr_edge::amx::matvec_bf16(&w[..rows * k], rows, k, &x, None, &mut y[..rows]); }
                    let us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
                    println!("matvec bf16 {rows:4} x {k} weight +{off:2} B: {us:8.2} us  ({:.1} MAC/cycle at 2.7 GHz)", (rows * k) as f64 / (us * 2700.0));
                }
            }
        }
        for k in [256usize, 640, 1024] {
            let ns = typhoon_asr_edge::amx::block_bench(k, 20000);
            println!("block 32x32xK={k}: {ns:.0} ns/block = {:.0} GFLOPS (L1-resident floor)", 2.0 * 32.0 * 32.0 * k as f64 / ns);
        }
    }
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if std::env::args().nth(2).as_deref() == Some("stream") {
        stream_bench();
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::env::args().nth(2).as_deref() == Some("rows") {
        rows_bench();
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if std::env::args().nth(2).as_deref() == Some("gemmstream") {
        gemm_stream_bench();
        return;
    }
    if std::env::args().nth(2).as_deref() == Some("sgemm") {
        sgemm_bench();
        return;
    }
    if std::env::args().nth(2).as_deref() == Some("dec") {
        dec_bench();
        return;
    }
    for &(m, k, n) in &[(56usize, 256usize, 1024usize), (56, 1024, 256), (56, 256, 768), (56, 256, 512), (56, 256, 256), (2400, 256, 256), (600, 256, 256), (56, 2560, 256), (8, 640, 2054), (1, 640, 2560), (1, 640, 640), (375, 256, 1024)] {
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 104729) % 89) as f32 / 89.0 - 0.5).collect();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        // f32 gemm crate
        let lin = Linear::new(n, k, w.clone(), Some(bias.clone()));
        let xm = Mat::from_vec(m, k, x.clone());
        let mut y = Mat::zeros(m, n);
        for _ in 0..3 {
            lin.forward_into(&xm, &mut y);
        }
        let iters = (2e9 / flops).clamp(5.0, 2000.0) as usize;
        let t = Instant::now();
        for _ in 0..iters {
            lin.forward_into(&xm, &mut y);
        }
        let f32_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let mut line = format!("M={m:5} K={k:5} N={n:5}  f32 {f32_us:8.1} us {:7.1} GFLOPS", flops / f32_us / 1e3);
        if amx_available() {
            let packed = PackedBf16::pack(&w, n, k).unwrap();
            let mut yb = vec![0f32; m * n];
            for _ in 0..3 {
                linear_bf16(&x, m, &packed, Some(&bias), &mut yb);
            }
            let t = Instant::now();
            for _ in 0..iters {
                linear_bf16(&x, m, &packed, Some(&bias), &mut yb);
            }
            let bf_us = t.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let mut maxd = 0.0f32;
            for i in 0..m * n {
                maxd = maxd.max((yb[i] - y.data[i]).abs());
            }
            line += &format!("  | amx {bf_us:8.1} us {:7.1} GFLOPS  x{:.1}  maxdiff {maxd:.3}", flops / bf_us / 1e3, f32_us / bf_us);
            if m == 96 && (k, n) == (512, 2048) || (k, n) == (2048, 512) {
                // cold weights: 24 distinct matrices (~96 MB) cycled, like a real forward pass
                let mats: Vec<PackedBf16> = (0..24).map(|s| {
                    let ws: Vec<f32> = w.iter().map(|v| v * (1.0 + s as f32 * 1e-3)).collect();
                    PackedBf16::pack(&ws, n, k).unwrap()
                }).collect();
                let t = Instant::now();
                let it2 = 96;
                for i in 0..it2 {
                    linear_bf16(&x, m, &mats[i % 24], Some(&bias), &mut yb);
                }
                let cold_us = t.elapsed().as_secs_f64() * 1e6 / it2 as f64;
                line += &format!("  | cold {cold_us:8.1} us {:7.1} GFLOPS", flops / cold_us / 1e3);
            }
        }
        println!("{line}");
    }
}

/// The decoder's own calls, as the decoder makes them: the joint output projection for a block
/// of M rows through `forward_into_rows` (packed AMX) and `forward_into` (the AVX-512 rows kernel
/// for 2..16 rows), the prediction-network matvecs (M = 1) and the batched matvec for 2-4 states.
fn dec_bench() {
    let mk = |n: usize, k: usize| {
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 104729) % 89) as f32 / 89.0 - 0.5).collect();
        let mut l = Linear::new(n, k, w, Some((0..n).map(|i| i as f32 * 0.01).collect()));
        let ok = l.enable_amx();
        println!("Linear {n} x {k}: amx {ok}");
        l
    };
    let joint = mk(2054, 640);
    let hh = mk(2560, 640);
    let pred = mk(640, 640);
    let time = |iters: usize, f: &mut dyn FnMut()| {
        for _ in 0..20 { f(); }
        let t = Instant::now();
        for _ in 0..iters { f(); }
        t.elapsed().as_secs_f64() * 1e6 / iters as f64
    };
    println!("dec_threads {}", typhoon_asr_edge::pool::dec_threads());
    for m in [1usize, 4, 8, 12, 16, 20, 24, 32] {
        let x = Mat::from_vec(m, 640, (0..m * 640).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect());
        let mut y = Mat::zeros(m, 2054);
        let a = time(2000, &mut || joint.forward_into_rows(&x, &mut y));
        let b = time(2000, &mut || joint.forward_into(&x, &mut y));
        println!("joint M={m:2}: forward_into_rows {a:7.1} us | forward_into {b:7.1} us");
    }
    {
        let x = Mat::from_vec(1, 640, (0..640).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect());
        let mut y = Mat::zeros(1, 2560);
        let a = time(2000, &mut || hh.forward_into(&x, &mut y));
        let mut y2 = Mat::zeros(1, 640);
        let b = time(2000, &mut || pred.forward_into(&x, &mut y2));
        println!("lstm hh M=1: forward_into {a:7.1} us | joint_pred M=1: {b:7.1} us");
        for n in [2usize, 3, 4] {
            let xs: Vec<Vec<f32>> = (0..n).map(|j| (0..640).map(|i| ((i * 7919 + j) % 97) as f32 / 97.0 - 0.5).collect()).collect();
            let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
            let mut ys: Vec<Vec<f32>> = (0..n).map(|_| vec![0.0f32; 2560]).collect();
            let c = time(1000, &mut || hh.matvec_multi(&refs, &mut ys));
            println!("lstm hh matvec_multi x{n}: {c:7.1} us ({:.1} per state)", c / n as f64);
        }
    }
    // the whole greedy-like round: joint 8 rows + lstm step + pred
    {
        let x = Mat::from_vec(8, 640, (0..8 * 640).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect());
        let mut y = Mat::zeros(8, 2054);
        let x1 = Mat::from_vec(1, 640, (0..640).map(|i| ((i * 7919) % 97) as f32 / 97.0 - 0.5).collect());
        let mut y1 = Mat::zeros(1, 2560);
        let mut y2 = Mat::zeros(1, 640);
        let r = time(1000, &mut || { joint.forward_into_rows(&x, &mut y); hh.forward_into(&x1, &mut y1); pred.forward_into(&x1, &mut y2); });
        println!("round (joint 8 + hh + pred): {r:7.1} us");
    }
}
