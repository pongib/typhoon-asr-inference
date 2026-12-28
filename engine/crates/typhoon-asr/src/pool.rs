//! Minimal fork-join pool with spinning workers.
//!
//! One transcription of this 33M model runs ~200 small parallel regions (a GEMM of 60x256x1024
//! takes ~30 µs on 8 cores). With rayon every region wakes sleeping workers through the kernel:
//! at 8 threads `__schedule` / `sched_yield` / work-stealing were ~40 % of all cycles in perf and
//! 8 threads were only 1.4x faster than one. Here the workers spin on an epoch counter while the
//! engine is busy (a region costs ~1-2 µs of synchronisation) and park after ~1 ms without work, so
//! an idle process burns nothing.
//!
//! `run(n, f)` executes `f(i)` for `i in 0..n` on the calling thread plus the workers (dynamic
//! assignment through one atomic counter) and returns when every task has finished. Regions never
//! nest: a call from inside a worker runs serially. The pool has one job slot, so one thread
//! dispatches at a time: a second thread that asks for a region while one is running (two callers
//! transcribing at once) runs its tasks itself.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle, Thread};
use std::time::Duration;

/// spin iterations (each a `pause`) before a worker parks: ~1 ms
const SPIN_LIMIT: u32 = 20_000;

type Job<'a> = &'a (dyn Fn(usize) + Sync);

struct Shared {
    epoch: AtomicU64,
    n_tasks: AtomicUsize,
    next: AtomicUsize,
    done: AtomicUsize,
    parked: AtomicUsize,
    shutdown: AtomicBool,
    /// 0 = dynamic (tasks pulled from `next`), 1 = static (thread j runs task j only)
    static_mode: AtomicUsize,
    job: UnsafeCell<Option<Job<'static>>>,
}

// SAFETY: `job` is written by the caller of `run` before the epoch is published (Release) and read
// by the workers after they observe the new epoch (Acquire); it is cleared only after `run` has
// waited for every worker to finish, so the reference never dangles.
unsafe impl Sync for Shared {}

struct Pool {
    threads: usize,
    shared: Arc<Shared>,
    handles: Vec<Thread>,
    _joins: Vec<JoinHandle<()>>,
}

static POOL: OnceLock<Pool> = OnceLock::new();

thread_local! {
    static IN_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// set on the calling thread while it runs a region, so a nested call runs serially
    static IN_REGION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `true` while a region is running: the single job slot belongs to one dispatching thread
static DISPATCHING: AtomicBool = AtomicBool::new(false);

struct RegionGuard;
impl Drop for RegionGuard {
    fn drop(&mut self) {
        IN_REGION.with(|c| c.set(false));
        DISPATCHING.store(false, Ordering::Release);
    }
}

/// Pin the calling thread to one vCPU (Linux only; `TYPHOON_PIN=1`).
#[cfg(target_os = "linux")]
fn pin_to(cpu: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}
#[cfg(not(target_os = "linux"))]
fn pin_to(_cpu: usize) {}

/// Apple Silicon has performance and efficiency cores and no thread affinity; a pool thread that
/// lands on an efficiency core makes every fork-join wait for it. The user-interactive QoS class
/// asks the scheduler to keep the thread on the performance cores.
#[cfg(target_os = "macos")]
fn prefer_performance_cores() {
    unsafe {
        libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0);
    }
}
#[cfg(not(target_os = "macos"))]
fn prefer_performance_cores() {}

/// Pin the calling thread to vCPU `cpu` (Linux; no-op elsewhere).
pub fn pin_thread(cpu: usize) {
    pin_to(cpu)
}

fn pinning() -> bool {
    std::env::var("TYPHOON_PIN").is_ok()
}

/// Threads used for the decoder's static slices (`TYPHOON_DEC_THREADS`, default = all): with
/// hyperthreading, 4 threads on 4 distinct cores can keep more of the weights in L2 than 8.
pub fn dec_threads() -> usize {
    use std::sync::OnceLock;
    static D: OnceLock<usize> = OnceLock::new();
    *D.get_or_init(|| {
        let t = threads();
        std::env::var("TYPHOON_DEC_THREADS").ok().and_then(|s| s.parse().ok()).map_or(t, |d: usize| d.clamp(1, t))
    })
}

fn build(threads: usize) -> Pool {
    let threads = threads.max(1);
    if threads > 1 {
        prefer_performance_cores(); // the calling thread takes part in every region
    }
    if pinning() {
        pin_to(0);
    }
    let shared = Arc::new(Shared {
        epoch: AtomicU64::new(0),
        n_tasks: AtomicUsize::new(0),
        next: AtomicUsize::new(0),
        done: AtomicUsize::new(0),
        parked: AtomicUsize::new(0),
        shutdown: AtomicBool::new(false),
        static_mode: AtomicUsize::new(0),
        job: UnsafeCell::new(None),
    });
    let mut handles = Vec::new();
    let mut joins = Vec::new();
    for i in 1..threads {
        let sh = Arc::clone(&shared);
        let pin = pinning();
        let j = thread::Builder::new()
            .name(format!("asr-pool-{i}"))
            .spawn(move || {
                if pin {
                    pin_to(i);
                }
                worker(sh, i)
            })
            .expect("spawn pool worker");
        handles.push(j.thread().clone());
        joins.push(j);
    }
    Pool { threads, shared, handles, _joins: joins }
}

/// Create the pool with `threads` threads (including the caller). Only the first call has an effect;
/// without an explicit call the pool sizes itself to the available parallelism on first use.
pub fn init(threads: usize) -> usize {
    POOL.get_or_init(|| build(threads)).threads
}

/// Threads to use when the caller does not say: every core, except on macOS, where the matrix
/// products run inside Accelerate (one coprocessor per core cluster, not one per core) and the
/// pool only spreads the remaining work - two threads take most of that gain and more mostly
/// spin (M2 Pro) - and except on the f32 path of an x86-64 machine with hyper-threading, which
/// gets one thread a physical core: two threads of one core share its two FMA units, and the
/// second only adds waiting (on four cores with eight hyper-threads, eight threads were up to
/// 13 % slower than four). The AMX path keeps every hyper-thread, as measured for it.
pub fn default_threads() -> usize {
    let n = thread::available_parallelism().map_or(1, |n| n.get());
    if cfg!(target_os = "macos") {
        n.min(2)
    } else if cfg!(target_arch = "x86_64") && !crate::amx::amx_available() {
        physical_cores().map_or(n, |c| c.clamp(1, n))
    } else {
        n
    }
}

/// The physical cores among the CPUs this process may run on (Linux: from the kernel's topology
/// files); None where that cannot be read.
pub fn physical_cores() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: a zeroed cpu_set_t is a valid empty set, and the call fills at most its size
        let cpus: Vec<usize> = unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
                return None;
            }
            (0..libc::CPU_SETSIZE as usize).filter(|c| libc::CPU_ISSET(*c, &set)).collect()
        };
        let mut cores = std::collections::BTreeSet::new();
        for c in cpus {
            let read = |what: &str| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/topology/{what}")).ok().and_then(|s| s.trim().parse::<i64>().ok());
            cores.insert((read("physical_package_id")?, read("core_id")?));
        }
        return (!cores.is_empty()).then_some(cores.len());
    }
    #[allow(unreachable_code)]
    None
}

fn pool() -> &'static Pool {
    POOL.get_or_init(|| build(default_threads()))
}

/// Number of threads that take part in `run` (1 = everything runs on the caller).
pub fn threads() -> usize {
    pool().threads
}

fn worker(sh: Arc<Shared>, idx: usize) {
    IN_WORKER.with(|c| c.set(true));
    prefer_performance_cores();
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        loop {
            let e = sh.epoch.load(Ordering::SeqCst);
            if e != seen {
                seen = e;
                break;
            }
            if sh.shutdown.load(Ordering::Relaxed) {
                return;
            }
            spins += 1;
            if spins < SPIN_LIMIT {
                std::hint::spin_loop();
            } else {
                sh.parked.fetch_add(1, Ordering::SeqCst);
                if sh.epoch.load(Ordering::SeqCst) == seen {
                    thread::park_timeout(Duration::from_millis(20));
                }
                sh.parked.fetch_sub(1, Ordering::SeqCst);
                spins = 0;
            }
        }
        // SAFETY: see `Shared`
        let job = unsafe { (*sh.job.get()).expect("pool job") };
        let n = sh.n_tasks.load(Ordering::Relaxed);
        if sh.static_mode.load(Ordering::Relaxed) == 1 {
            if idx < n {
                job(idx);
            }
        } else {
            loop {
                let i = sh.next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                job(i);
            }
        }
        sh.done.fetch_add(1, Ordering::Release);
    }
}

/// Run `f(0..n)` across the pool; returns when all tasks are done.
pub fn run<F: Fn(usize) + Sync>(n: usize, f: F) {
    dispatch(n, false, f)
}

/// Run `f(j)` on thread `j` for `j in 0..threads()` (the caller is thread 0). Unlike `run`, the
/// assignment is fixed, so a task that always touches the same slice of a weight keeps that slice
/// in its core's private L2 across calls (the decoder's LSTM / joint weights are reused per token).
pub fn run_static<F: Fn(usize) + Sync>(f: F) {
    let t = threads();
    dispatch(t, true, f)
}

/// `run_static` on the first `n` threads only (the others just acknowledge the region).
pub fn run_static_n<F: Fn(usize) + Sync>(n: usize, f: F) {
    let t = threads();
    dispatch(n.clamp(1, t), true, f)
}

fn dispatch<F: Fn(usize) + Sync>(n: usize, static_mode: bool, f: F) {
    let p = pool();
    if p.threads == 1
        || n <= 1
        || IN_WORKER.with(|c| c.get())
        || IN_REGION.with(|c| c.get())
        // last, so that the slot is only taken when the region really runs on the pool: another
        // thread's region is in flight -> this caller does its own tasks
        || DISPATCHING.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err()
    {
        for i in 0..n {
            f(i);
        }
        return;
    }
    IN_REGION.with(|c| c.set(true));
    let _guard = RegionGuard; // releases the slot, also if `f` panics
    let sh = &*p.shared;
    let job: Job<'_> = &f;
    // SAFETY: the reference is only used by workers between the epoch publication below and the
    // `done` wait at the end of this function, after which it is cleared.
    unsafe {
        *sh.job.get() = Some(std::mem::transmute::<Job<'_>, Job<'static>>(job));
    }
    sh.n_tasks.store(n, Ordering::Relaxed);
    sh.next.store(if static_mode { n } else { 0 }, Ordering::Relaxed);
    sh.done.store(0, Ordering::Relaxed);
    sh.static_mode.store(static_mode as usize, Ordering::Relaxed);
    sh.epoch.fetch_add(1, Ordering::SeqCst);
    if sh.parked.load(Ordering::SeqCst) > 0 {
        for h in &p.handles {
            h.unpark();
        }
    }
    if static_mode {
        f(0);
    } else {
        loop {
            let i = sh.next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            f(i);
        }
    }
    let workers = p.threads - 1;
    while sh.done.load(Ordering::Acquire) < workers {
        std::hint::spin_loop();
    }
    unsafe {
        *sh.job.get() = None;
    }
}

/// Split `0..n_items` into contiguous chunks (about two per thread, at least `min_chunk` items)
/// and run `f(lo, hi)` for each.
pub fn run_chunks<F: Fn(usize, usize) + Sync>(n_items: usize, min_chunk: usize, f: F) {
    let t = threads();
    if t == 1 || n_items <= min_chunk {
        if n_items > 0 {
            f(0, n_items);
        }
        return;
    }
    let chunk = n_items.div_ceil(t * 2).max(min_chunk.max(1));
    let n_chunks = n_items.div_ceil(chunk);
    run(n_chunks, |ci| {
        let lo = ci * chunk;
        let hi = (lo + chunk).min(n_items);
        f(lo, hi);
    });
}

/// Mutable access to a buffer from `run` tasks that touch disjoint regions.
#[derive(Clone, Copy)]
pub struct SharedMut(pub *mut f32, pub usize);
unsafe impl Sync for SharedMut {}
unsafe impl Send for SharedMut {}
impl SharedMut {
    pub fn new(v: &mut [f32]) -> Self {
        SharedMut(v.as_mut_ptr(), v.len())
    }
    /// SAFETY: callers must guarantee that concurrently used ranges do not overlap.
    #[inline]
    pub unsafe fn slice(&self, lo: usize, hi: usize) -> &mut [f32] {
        debug_assert!(hi <= self.1);
        std::slice::from_raw_parts_mut(self.0.add(lo), hi - lo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_every_task_once() {
        let n = 1000;
        let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        for _ in 0..50 {
            run(n, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
        }
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 50));
        let mut buf = vec![0.0f32; 777];
        let sm = SharedMut::new(&mut buf);
        run_chunks(777, 10, |lo, hi| {
            let s = unsafe { sm.slice(lo, hi) };
            for (k, v) in s.iter_mut().enumerate() {
                *v = (lo + k) as f32;
            }
        });
        assert!(buf.iter().enumerate().all(|(i, v)| *v == i as f32));
        let t = threads();
        let seen: Vec<AtomicUsize> = (0..t).map(|_| AtomicUsize::new(0)).collect();
        for _ in 0..20 {
            run_static(|j| {
                seen[j].fetch_add(1, Ordering::Relaxed);
            });
        }
        assert!(seen.iter().all(|h| h.load(Ordering::Relaxed) == 20));
    }

    /// Several threads asking for regions at the same time (an application that transcribes on
    /// more than one thread, or these unit tests): every task of every region still runs exactly
    /// once, on the pool for the caller that holds the job slot and serially for the others.
    #[test]
    fn concurrent_callers_each_run_every_task_once() {
        let callers = 4;
        let (n, rounds) = (257, 300);
        thread::scope(|s| {
            for _ in 0..callers {
                s.spawn(|| {
                    let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
                    for _ in 0..rounds {
                        run(n, |i| {
                            hits[i].fetch_add(1, Ordering::Relaxed);
                        });
                    }
                    assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == rounds));
                    let t = threads();
                    let seen: Vec<AtomicUsize> = (0..t).map(|_| AtomicUsize::new(0)).collect();
                    for _ in 0..rounds {
                        run_static(|j| {
                            seen[j].fetch_add(1, Ordering::Relaxed);
                        });
                    }
                    assert!(seen.iter().all(|h| h.load(Ordering::Relaxed) == rounds));
                });
            }
        });
    }
}
