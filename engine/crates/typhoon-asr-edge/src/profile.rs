//! Tiny opt-in profiler: `TYPHOON_PROFILE=1` accumulates wall time per op name.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

static ENABLED: AtomicBool = AtomicBool::new(false);
static INIT: OnceLock<()> = OnceLock::new();
static TABLE: Mutex<BTreeMap<&'static str, (u64, u64)>> = Mutex::new(BTreeMap::new());

#[inline]
pub fn enabled() -> bool {
    INIT.get_or_init(|| {
        ENABLED.store(std::env::var("TYPHOON_PROFILE").is_ok(), Ordering::Relaxed);
    });
    ENABLED.load(Ordering::Relaxed)
}

pub struct Span {
    name: &'static str,
    start: Option<Instant>,
}

#[inline]
pub fn span(name: &'static str) -> Span {
    Span { name, start: if enabled() { Some(Instant::now()) } else { None } }
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(s) = self.start {
            let ns = s.elapsed().as_nanos() as u64;
            let mut t = TABLE.lock().unwrap();
            let e = t.entry(self.name).or_insert((0, 0));
            e.0 += ns;
            e.1 += 1;
        }
    }
}

/// Print and reset the accumulated table (no-op unless enabled).
pub fn report() {
    if !enabled() {
        return;
    }
    let mut t = TABLE.lock().unwrap();
    let total: u64 = t.values().map(|v| v.0).sum();
    eprintln!("--- profile (ms, share of summed op time, calls)");
    let mut rows: Vec<_> = t.iter().map(|(k, v)| (*k, v.0, v.1)).collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1));
    for (k, ns, calls) in rows {
        eprintln!("  {k:16} {:8.2} ms  {:5.1}%  {calls:6}", ns as f64 / 1e6, 100.0 * ns as f64 / total.max(1) as f64);
    }
    t.clear();
}
