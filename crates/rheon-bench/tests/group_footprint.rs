//! What a group of a grouped bank holds once its rows are learned (PLAN
//! 665): the live heap a group adds, counted by a global allocator of the
//! test binary's own over every thread, at 10,000 groups of an `ewridge`
//! with five features, twenty rows a group in chunks of 50,000 rows.
//!
//! Before PLAN 665 a group held 14,318 bytes in 86 allocations here; the
//! `rheon-core` part (the model's cold parts boxed, its solve scratch lent
//! by its thread) and the bank's part (no list of empty spread rings, the
//! row scratch lent by the thread, the cold clocks and the window's ring
//! boxed, the spec's configuration shared by its groups) leave about 8,700
//! in 70. The bound is that, with room for the allocator's rounding of a
//! vector's growth on another platform.
//!
//! One test in this file, so nothing else allocates while it counts.

use polars::prelude::*;
use rheon_polars::{Bank, Spec};
use serde_json::json;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};

struct Counting;

static LIVE: AtomicIsize = AtomicIsize::new(0);
static COUNT: AtomicIsize = AtomicIsize::new(0);

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, and only counts besides.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        COUNT.fetch_add(1, Relaxed);
        // SAFETY: the caller's contract, passed on.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size() as isize, Relaxed);
        COUNT.fetch_add(1, Relaxed);
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Relaxed);
        COUNT.fetch_sub(1, Relaxed);
        // SAFETY: as above.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        LIVE.fetch_add(new_size as isize - layout.size() as isize, Relaxed);
        // SAFETY: as above.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

const GROUPS: usize = 10_000;
const ROWS: usize = 20 * GROUPS;
const CHUNK: usize = 50_000;

/// Rows `from..to` of the stream: each group's rows in turn, five features
/// from a fixed seed and a target linear in them.
fn frame(from: usize, to: usize) -> DataFrame {
    let mut s = 12_345u64 ^ from as u64;
    let mut draw = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let n = to - from;
    let g: Vec<i64> = (from..to).map(|i| (i % GROUPS) as i64).collect();
    let mut xs: Vec<Vec<f64>> = (0..5).map(|_| Vec::with_capacity(n)).collect();
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let mut acc = 0.0;
        for (j, x) in xs.iter_mut().enumerate() {
            let v = draw();
            acc += v * (j as f64 + 1.0);
            x.push(v);
        }
        y.push(acc + 0.1 * draw());
    }
    let mut cols = vec![Column::new("g".into(), g)];
    for (j, x) in xs.into_iter().enumerate() {
        cols.push(Column::new(format!("x{j}").into(), x));
    }
    cols.push(Column::new("y".into(), y));
    DataFrame::new(n, cols).unwrap()
}

#[test]
fn a_group_of_a_grouped_bank_holds_its_state_and_little_else() {
    let spec: Spec = serde_json::from_value(json!({
        "name": "m",
        "model": {"type": "ewridge"},
        "targets": ["y"],
        "features": ["x0", "x1", "x2", "x3", "x4"],
        "half_life": 200.0,
        "group": "g",
    }))
    .unwrap();
    let frames: Vec<DataFrame> = (0..ROWS)
        .step_by(CHUNK)
        .map(|a| frame(a, (a + CHUNK).min(ROWS)))
        .collect();
    rheon_polars::pool().unwrap();
    let mut bank = Bank::new(vec![spec]).unwrap();
    bank.set_threads(Some(1)).unwrap();
    // Counted from the empty bank: what a thread keeps for any number of
    // groups (its pools) counts too, a few KiB over the 10,000.
    let (live, count) = (LIVE.load(Relaxed), COUNT.load(Relaxed));
    for f in &frames {
        drop(bank.fit_predict(f).unwrap());
    }
    let bytes = (LIVE.load(Relaxed) - live) as f64 / GROUPS as f64;
    let allocs = (COUNT.load(Relaxed) - count) as f64 / GROUPS as f64;
    eprintln!("a group holds {bytes:.1} bytes in {allocs:.2} allocations");
    assert!(
        bytes < 9_000.0,
        "a group holds {bytes:.1} bytes (14,318 before PLAN 665)"
    );
    assert!(
        allocs < 72.0,
        "a group holds {allocs:.2} allocations (86 before PLAN 665)"
    );
    assert_eq!(bank.group_counts(), vec![GROUPS]);
}
