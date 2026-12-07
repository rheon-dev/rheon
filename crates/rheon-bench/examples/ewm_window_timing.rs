//! `ewm_moments`' window, timed: nanoseconds a step at windows of 1,000 and
//! 10,000 rows, on rows and on a clock (no zero-weight rows, no gaps), the
//! minimum of three rounds after a warm-up of three windows, with skew and
//! kurtosis of `x` and its correlation with `y`, `x` at a level of `1e3`
//! with a spread of about 1, weights in `[1/4, 5/4)`, a half-life of 25 and
//! the clock stepping `[1/2, 3/2)`.
//!
//!     cargo run --release -p rheon-bench --example ewm_window_timing
//!
//! Prints one line per window. It asserts nothing: a window's reads are held
//! to a fresh fold of its rows by `rheon-core`'s tests
//! (`the_two_stacks_read_the_windows_rows`).
use std::hint::black_box;
use std::time::Instant;

use rheon_polars::rheon_core::{
    Decay, EwmMoments, EwmMomentsCfg, MomentKind, MomentLeg, MomentTerm, OnlineModel,
};

/// Knuth's MMIX LCG, the top 53 bits: the same bits on every platform.
fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn terms() -> Vec<MomentTerm> {
    vec![
        MomentTerm::of_column("s3", 3, MomentKind::Standardized, true),
        MomentTerm::of_column("k4", 4, MomentKind::Standardized, true),
        MomentTerm {
            name: "xy".into(),
            powers: vec![(MomentLeg::of(0), 1), (MomentLeg::of(1), 1)],
            kind: MomentKind::Standardized,
            bias: true,
        },
    ]
}

/// `n` rows of `x` and `y` tied to it and the clock's step, as the
/// `ewm_moments` tests draw them, with no zero-weight row and no gap.
fn rows(seed: u64, n: usize) -> Vec<(f64, f64, f64, f64)> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let (u, v, q, c) = (lcg(&mut s), lcg(&mut s), lcg(&mut s), lcg(&mut s));
            let x = 1e3 + 4.0 * (u - 0.5) * (u - 0.5) * (u - 0.5) + (v - 0.5);
            (x, 0.5 * x + q, 0.25 + q, 0.5 + c)
        })
        .collect()
}

fn main() {
    for w in [1_000usize, 10_000] {
        for clocked in [false, true] {
            let (warm, timed) = (3 * w, 20_000);
            let stream = rows(554 + w as u64, warm + timed);
            let cfg = EwmMomentsCfg {
                max_state_bytes: Some(64 << 20),
                clocked,
                window_rows: (!clocked).then_some(w),
                window_clock: clocked.then_some(w as f64),
                ..EwmMomentsCfg::new(Decay::Halflife(25.0), terms())
            };
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let mut m = EwmMoments::new(cfg.clone()).unwrap();
                for &(x, y, wt, d) in &stream[..warm] {
                    m.step(&[x, y], &[], d, wt);
                }
                let t0 = Instant::now();
                for &(x, y, wt, d) in &stream[warm..] {
                    black_box(m.step(&[x, y], &[], d, wt));
                }
                best = best.min(t0.elapsed().as_nanos() as f64 / timed as f64);
            }
            let on = if clocked { "on a clock" } else { "rows" };
            println!("window {w} {on}: {best:.0} ns a row");
        }
    }
}
