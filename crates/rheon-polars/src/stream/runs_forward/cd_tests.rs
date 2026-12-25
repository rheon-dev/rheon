//! The bound on the time a chunk's clock covers: each row may add a
//! `session_gap`, and a chunk that could reach the end of the doubles is
//! left to the row-by-row checks.

use rheon_core::{ClockCfg, OnClockReset, SessionGap};

use super::super::Stream;
use crate::arrow::ClockCol;
use crate::spec::Spec;

#[test]
fn a_session_gap_a_row_counts_toward_the_far_bound() {
    let spec: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge"}, "features": ["x"],
            "targets": ["y"], "clock": "t", "half_life": 10, "gap_cap": 100}"#,
    )
    .unwrap();
    let stream = Stream::new(&spec).unwrap();
    let clock = ClockCol::F64(vec![1.0, 2.0, 3.0, 4.0]);
    let forward = |gap: f64| {
        let cfg = ClockCfg {
            gap_cap: 10.0,
            session_gap: Some(SessionGap::Gap(gap)),
            on_clock_reset: OnClockReset::Error,
            min_backwards_jump: 0.0,
        };
        stream.clock_runs_forward(&cfg, Some(&clock), 4, 0)
    };
    // Four rows of 1e299 are 4e299, inside the bound of 1e300; four of
    // 3e299 are past it, whichever way the gap points.
    assert!(forward(1e299));
    assert!(!forward(3e299));
    assert!(!forward(-3e299));
}
