//! The clock ring's cap is asked only of a row the sums will fold.

use super::*;

fn value(i: usize) -> f64 {
    ((i * 7) % 11) as f64 / 5.0 - 1.0 + 0.1 * (i % 3) as f64
}

/// Under the horizon's clock ring, held to its cap, a row whose `w v²` the
/// spread cannot hold ages the sums like any such row, and a row the spread
/// can hold is refused whole once the ring is full.
#[test]
fn a_row_past_the_spread_is_not_held_to_the_rings_cap() {
    let width = factor::layout(false).width;
    let cap = crate::ClockKernel::bytes_for(2, width, false);
    let mut full = Breaks::with_clock(1e6, None, cap);
    for i in 0..21 {
        full.hand_clock(1.0, Some(crate::Stamp::from(i as f64)));
        if i < 20 {
            full.update(value(i), 0.9, 1.0, None);
        }
    }
    let before = full.clone();
    // Full: a row the spread holds moves nothing.
    let mut b = full.clone();
    b.update(1.0, 0.5, 1.0, None);
    assert_eq!(b.s1, before.s1, "the ring refuses");
    // `vq · w v²` passes the doubles, `vq + w v²` does not: still refused.
    let mut b = full.clone();
    b.vq = 1e200;
    b.update(1e100, 0.5, 1.0, None);
    assert_eq!(b.s1, before.s1, "the ring refuses");
    // `vq + w v²` passes them: the row ages the sums and nothing else.
    for (vq, v, w) in [(1e308, 1e154, 1.0), (before.vq, 1e150, 1e100)] {
        let mut b = full.clone();
        b.vq = vq;
        b.update(v, 0.99, w, None);
        assert_eq!(b.s1, before.s1 * 0.99, "{vq} {v} {w}: aged");
    }
}
