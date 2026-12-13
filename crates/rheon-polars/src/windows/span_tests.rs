//! The refusal of a row whose clock runs past the largest double from its
//! group's origin (`Refusal::Span`), taken before the row is: its state is
//! untouched, and each event that starts the group's windows over, a new
//! session or a gap past the cap, lets the row in instead, on the stream's
//! clock and on the group's own. (A step back that resets the clock cannot
//! meet a span past the doubles: a step that long is refused as a step back
//! first.)
use rheon_core::{ClockCfg, OnClockReset};

use super::*;

fn cfg(gap_cap: f64, on_clock_reset: OnClockReset) -> ClockCfg {
    ClockCfg {
        gap_cap,
        on_clock_reset,
        session_gap: None,
        min_backwards_jump: 0.0,
    }
}

fn core(gap_cap: f64, on_clock_reset: OnClockReset) -> Windows {
    let k = KernelDef {
        ties: crate::windows::Ties::Instant,
        direction: Direction::Backward,
        half_life: 10.0,
        window_size: Some(50.0),
        window_ns: None,
        closed: Closed::Right,
        since: None,
    };
    let op = OpDef {
        kernel: 0,
        stat: Stat::Mean,
        input: 0,
        min_samples: 1,
        partial: Partial::Keep,
        bias: false,
        quantile: None,
        max_state_bytes: None,
        interpolation: None,
        rank_method: None,
        quantile_center: QuantileCenter::default(),
    };
    Windows::new(vec![k], vec![op], cfg(gap_cap, on_clock_reset)).unwrap()
}

fn push(
    core: &mut Windows,
    key: Option<&str>,
    t: f64,
    session: Option<u64>,
) -> Result<(), Refusal> {
    let group = core.group(key);
    core.push(&RowIn {
        group,
        clock: Some(ClockValue::F64(t)),
        session,
        values: &[1.0],
        accept: true,
        lists: &[],
    })
}

const FAR: f64 = 1e308;

/// A row refused for its span is refused before it is taken: the state is
/// what it was, the next row has the number it would have had, and the
/// same row is refused again at the same one.
#[test]
fn a_row_past_the_doubles_is_refused_with_the_state_untouched() {
    // Steps of 1e308 each: no gap past a cap of 1e308.
    let mut c = core(FAR, OnClockReset::Error);
    push(&mut c, None, -FAR, None).unwrap();
    push(&mut c, None, 0.0, None).unwrap();
    let before = rmp_serde::to_vec_named(&c).unwrap();
    for _ in 0..2 {
        let err = push(&mut c, None, FAR, None).expect_err("refused");
        assert!(matches!(err, Refusal::Span { seq: 2, .. }), "{err:?}");
        assert_eq!(rmp_serde::to_vec_named(&c).unwrap(), before);
    }
    c.check().unwrap();
    push(&mut c, None, 1.0, None).unwrap();
}

/// A new session starts the windows over: with groups it is the group's own
/// (the stream's clock takes none), without it is the stream's.
#[test]
fn a_new_session_lets_a_span_past_the_doubles_through() {
    for grouped in [false, true] {
        let key = grouped.then_some("a");
        let mut c = core(f64::INFINITY, OnClockReset::Error);
        c.set_grouped(grouped);
        push(&mut c, key, -FAR, Some(1)).unwrap();
        push(&mut c, key, 0.0, Some(1)).unwrap();
        // The same session at the same distance is refused ...
        assert!(
            matches!(push(&mut c, key, FAR, Some(1)), Err(Refusal::Span { .. })),
            "grouped {grouped}"
        );
        // ... and a new one is not.
        push(&mut c, key, FAR, Some(2)).unwrap();
        c.check().unwrap();
    }
}

/// A gap past the cap starts the windows over: a step of `1.1e308` after
/// one of `0.8e308`, under a cap of `0.9e308`, puts the row `1.9e308` from
/// the origin, past the doubles, and it is taken. With a second group in
/// between, whose rows keep the stream's clock in steps under the cap, only
/// the first group's own gap is past it.
#[test]
fn a_gap_past_the_cap_lets_a_span_past_the_doubles_through() {
    let cap = 0.9 * FAR;
    let mut c = core(cap, OnClockReset::Error);
    push(&mut c, None, -FAR, None).unwrap();
    push(&mut c, None, -0.2 * FAR, None).unwrap();
    c.check().unwrap();
    push(&mut c, None, 0.9 * FAR, None).unwrap();
    c.check().unwrap();
    let mut c = core(cap, OnClockReset::Error);
    c.set_grouped(true);
    push(&mut c, Some("a"), -FAR, None).unwrap();
    push(&mut c, Some("a"), -0.2 * FAR, None).unwrap();
    for t in [0.2, 0.7] {
        push(&mut c, Some("b"), t * FAR, None).unwrap();
    }
    push(&mut c, Some("a"), 0.9 * FAR, None).unwrap();
    c.check().unwrap();
}
