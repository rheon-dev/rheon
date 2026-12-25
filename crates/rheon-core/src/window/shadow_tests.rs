//! [`WindowShadow`] replays the ring it shadows: a row, a read or a late row
//! does to the shadow what it does to the ring, and the budget's answers are
//! the ring's. Where a refusing budget could be passed, and where a ring
//! could outgrow it, on each side of each condition.

use super::*;

/// Three rows one clock unit apart, each leaving a snapshot of 7 bytes,
/// under a window of `window` and the budget given.
fn ring(window: f64, budget: Option<WindowBudget>) -> (Snapshots<Bytes>, f64) {
    let mut ring = Snapshots::new(window, 1).unwrap();
    let mut clock = 0.0;
    for _ in 0..3 {
        ring.learn(&mut clock, 1.0, || Bytes(7));
    }
    ring.set_budget(budget);
    (ring, clock)
}

/// A refusing budget of `bytes` bytes.
fn refusing(bytes: usize) -> Option<WindowBudget> {
    Some(WindowBudget::Refuse(bytes as f64 / (1024.0 * 1024.0)))
}

fn counts(s: &WindowShadow) -> (usize, usize, usize) {
    (s.snapshots(), s.bytes(), s.counted())
}

#[test]
fn a_shadow_counts_the_rows_it_learns_as_the_ring_would() {
    let (mut r, mut clock) = ring(10.0, None);
    let mut shadow = WindowShadow::new(clock, &r, 9);
    assert_eq!(counts(&shadow), (3, 21, 21));
    for d in [1.0, 4.0, 20.0, 1.0] {
        shadow.learn(d, None);
        r.learn(&mut clock, d, || Bytes(9));
        assert_eq!(counts(&shadow), (r.len(), r.bytes(), r.bytes()), "{d}");
    }
}

/// A row scored past the window drops what has left it there, as the model's
/// read does; a shadow no read moves keeps all it holds.
#[test]
fn a_read_past_the_window_trims_a_shadow_that_settles() {
    let (mut r, clock) = ring(10.0, None);
    let mut shadow = WindowShadow::new(clock, &r, 9);
    let mut kept = WindowShadow::new(clock, &r, 9).unsettled();
    r.settle(Stamp::from(100.0), clock, || Bytes(9));
    shadow.read(Stamp::from(100.0));
    kept.read(Stamp::from(100.0));
    assert_eq!(counts(&shadow), (r.len(), r.bytes(), r.bytes()));
    assert_eq!(counts(&shadow), (1, 9, 9));
    assert_eq!(counts(&kept), (3, 21, 21));
}

#[test]
fn a_grown_shadow_holds_every_snapshot_at_the_size_given() {
    let (r, clock) = ring(10.0, refusing(40));
    let mut shadow = WindowShadow::new(clock, &r, 9).grown(11);
    assert_eq!(counts(&shadow), (3, 33, 33));
    assert_eq!(shadow.over_budget(), None);
    // The next row brings one more of 11, past the 40 the budget allows.
    shadow.learn(1.0, None);
    assert_eq!(shadow.over_budget().map(|(b, _)| b), Some(44));
    // Grown past its budget as it is made, it says so at once.
    let over = WindowShadow::new(clock, &r, 9).grown(14);
    assert_eq!(over.over_budget().map(|(b, _)| b), Some(42));
}

/// Whether two more rows of 9 bytes could pass a refusing budget: 39 bytes
/// hold them, 38 do not.
#[test]
fn a_budget_could_refuse_only_where_the_rows_at_their_largest_pass_it() {
    for (budget, want) in [
        (refusing(39), false),
        (refusing(38), true),
        (Some(WindowBudget::Thin(1e-9)), false),
        (None, false),
    ] {
        let (r, clock) = ring(10.0, budget);
        let shadow = WindowShadow::new(clock, &r, 9);
        assert_eq!(shadow.could_refuse(2), want, "{budget:?}");
        assert_eq!(r.could_refuse(2, 9), want, "{budget:?}");
    }
    // A ring already past its budget refuses whatever is to come.
    let (r, clock) = ring(10.0, refusing(20));
    assert!(r.could_refuse(0, 9));
    assert!(WindowShadow::new(clock, &r, 9).could_refuse(0));
}

/// A ring outgrows where some snapshot is or would be smaller than `most`,
/// and `rows` more at that size would pass the budget.
#[test]
fn a_ring_outgrows_by_its_snapshots_at_their_largest() {
    // Three held: 60 bytes at 20 each, 21 as they are. A row more passes 50
    // bytes only at the largest sizes.
    let (r, _) = ring(10.0, refusing(50));
    assert_eq!(r.could_outgrow(1, 7, 20), Some(20));
    // The next snapshot at its largest already, but those held are not.
    assert_eq!(r.could_outgrow(1, 25, 20), Some(20));
    // Every snapshot, held and to come, at its largest: nothing to grow.
    let (r, _) = ring(10.0, refusing(30));
    assert_eq!(r.could_outgrow(1000, 7, 7), None);
}

/// A late row can double each snapshot it joins and take one of its own, so
/// the ring keeps what it held wherever that could pass a refusing budget:
/// here the five snapshots of two floats come to sixteen floats, which a
/// budget of fifteen refuses, leaving every one as it was.
#[test]
fn a_late_row_that_doubles_the_snapshots_after_it_is_refused_whole() {
    const F: usize = std::mem::size_of::<f64>();
    for (budget, taken, copied) in [(15, false, 1), (16, true, 0), (1000, true, 0)] {
        let mut r = Snapshots::<Vec<f64>>::new(100.0, 1).unwrap();
        let mut clock = 0.0;
        for i in 0..5 {
            let at = 2.0 * f64::from(i);
            r.stamp_next(Stamp::from(at));
            r.learn(&mut clock, if i == 0 { 0.0 } else { 2.0 }, || vec![at; 2]);
        }
        r.set_budget(refusing(budget * F));
        let before: Vec<Vec<f64>> = r.iter().collect();
        r.stamp_next(Stamp::from(5.0));
        assert!(r.next_is_late());
        KEPT.set(0);
        assert_eq!(r.absorb_late(&[], |s, _| s.extend_from_within(..)), taken);
        // Copied only where the row could pass the budget.
        assert_eq!(KEPT.get(), copied, "{budget}");
        assert_eq!(r.over_budget().is_none(), taken, "{budget}");
        assert_eq!(r.iter().collect::<Vec<_>>() == before, !taken, "{budget}");
        assert_eq!(r.limit.held, if taken { 16 * F } else { 10 * F });
    }
}
