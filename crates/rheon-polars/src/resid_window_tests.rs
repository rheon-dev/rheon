//! The residual spread's ring as its budget counts it: a snapshot holds a
//! weight, a variance and a row count a slot, `8 + 8 + 8` bytes.

use super::*;
use rheon_core::WindowBudget;

/// A ring that refuses past `bytes`.
fn ring(bytes: usize) -> ResidWindow {
    let mib = bytes as f64 / (1024.0 * 1024.0);
    ResidWindow::new(
        1e6,
        Cadence::of(Some(1.0), None),
        WindowClosed::Right,
        Some(WindowBudget::Refuse(mib)),
    )
    .unwrap()
}

/// `rows` more snapshots of `3 × 24` bytes pass a budget of ten and a half
/// of them at the eleventh.
#[test]
fn a_spread_ring_could_refuse_from_the_row_that_passes_its_budget() {
    let n_slots = 3;
    let r = ring(72 * 10 + 36);
    assert!(!r.could_refuse(n_slots, 0));
    assert!(!r.could_refuse(n_slots, 10));
    assert!(r.could_refuse(n_slots, 11));
    // One slot's snapshot is 24 bytes: 31 rows are 744 of the 756.
    assert!(!r.could_refuse(1, 31));
    assert!(r.could_refuse(1, 32));
}

/// The shadow's snapshot is the spread's own size, so it passes the budget
/// at the row the ring would, the eleventh, and holds no snapshot past it.
#[test]
fn a_shadow_of_the_spread_ring_takes_the_spreads_bytes() {
    let mut shadow = ring(72 * 10 + 36).shadow(3);
    for row in 1..=11 {
        shadow.learn(1.0, None);
        assert_eq!(shadow.bytes(), 72 * row.min(10), "row {row}");
        assert_eq!(shadow.over_budget().is_some(), row > 10, "row {row}");
    }
}
