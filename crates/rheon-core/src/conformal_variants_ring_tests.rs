//! The [`ConformalPRing`]'s settings and warning latch, what a late or
//! scoreless row leaves in it, the weight a weightless row is read at, and
//! the row window a decay gives by default.

use super::*;

const FIXED: u64 = CONFORMAL_P_FIXED_BYTES;
const ENTRY: u64 = CONFORMAL_P_ENTRY_BYTES;

fn clock_ring(span: f64, cap: u64) -> ConformalPRing {
    ConformalPRing::new(
        ConformalPWindow::Clock {
            span,
            span_ns: None,
        },
        cap,
    )
}

fn scores(ring: &ConformalPRing) -> Vec<f64> {
    ring.entries.iter().map(|e| e.score).collect()
}

/// The default row window is ten half-lives of the decay (`lam` in (0, 1)
/// has the half-life `-1 / log2(lam)`), and the default 1000 rows where the
/// decay gives none: a half-life or `lam` that forgets nothing, or is no
/// decay at all.
#[test]
fn the_default_window_is_ten_half_lives_of_a_decay_that_has_one() {
    let cap = DEFAULT_STATE_BYTES;
    let of = |d: Decay| default_conformal_p_window_rows(Some(d), cap);
    let inf = f64::INFINITY;
    let nan = f64::NAN;
    for none in [
        Decay::Halflife(0.0),
        Decay::Halflife(-5.0),
        Decay::Halflife(inf),
        Decay::Halflife(nan),
        Decay::Lam(0.0),
        Decay::Lam(-0.5),
        Decay::Lam(1.0),
        Decay::Lam(1.5),
        Decay::Lam(inf),
        Decay::Lam(nan),
    ] {
        assert_eq!(of(none), DEFAULT_CONFORMAL_P_WINDOW_ROWS, "{none:?}");
    }
    assert_eq!(of(Decay::Halflife(200.0)), 2000);
    // λ = 1/2 is a half-life of 1 row, λ = 2^(-1/200) of 200.
    assert_eq!(of(Decay::Lam(0.5)), MIN_CONFORMAL_P_WINDOW_ROWS);
    let slow = of(Decay::Lam(0.5f64.powf(1.0 / 200.0)));
    assert!((slow as i64 - 2000).abs() <= 1, "{slow}");
}

/// A cap set on a ring holds it from there on, and is never below the
/// ring's fixed bytes.
#[test]
fn a_cap_set_on_a_ring_holds_it_from_there_on() {
    let mut ring = clock_ring(100.0, DEFAULT_STATE_BYTES);
    ring.set_cap(FIXED + 2 * ENTRY);
    assert_eq!(ring.cap_bytes(), FIXED + 2 * ENTRY);
    for _ in 0..3 {
        ring.push(1.0, 1.0, None, 1.0);
    }
    assert_eq!(ring.len(), 2);
    assert_eq!(
        ring.state_over_cap(),
        Some((FIXED + 3 * ENTRY, FIXED + 2 * ENTRY))
    );
    ring.set_cap(1);
    assert_eq!(ring.cap_bytes(), FIXED);
}

/// Only a clock window is clocked. A new ring has not warned; marking it
/// sets the latch with no warning of its own, and the ring raises none after.
#[test]
fn a_marked_ring_raises_no_warning_of_its_own() {
    assert!(!ConformalPRing::new(ConformalPWindow::Rows(3), DEFAULT_STATE_BYTES).is_clocked());
    let cap = FIXED + 4 * ENTRY;
    let mut ring = clock_ring(100.0, cap);
    assert!(!ring.warned());
    ring.mark_warned();
    assert!(ring.warned());
    assert_eq!(ring.take_state_warning(), None);
    ring.push(1.0, 1.0, None, 1.0);
    ring.push(1.0, 1.0, None, 1.0);
    assert!(2 * ring.state_bytes() > cap);
    assert_eq!(ring.take_state_warning(), None);
}

/// A row that carries no weight is read at the mean weight of the entries,
/// `p = (W_ge + w) / (W + w)`, and at weight 1 where no entry weighs
/// anything.
#[test]
fn a_weightless_row_is_read_at_the_entries_mean_weight() {
    let none = Decay::Halflife(f64::INFINITY);
    let mut ring = ConformalPRing::new(ConformalPWindow::Rows(8), DEFAULT_STATE_BYTES);
    ring.push(1.0, 0.0, None, 2.0);
    ring.push(3.0, 1.0, None, 4.0);
    // Mean weight 3; of the 6 held, 4 are at or above a score of 2.
    let p = ring.p_value_at(2.0, 1.0, None, none, 0.0).unwrap();
    assert!((p - 7.0 / 9.0).abs() < 1e-15, "{p}");
    // Every entry decayed to nothing: own weight 1 over no held weight.
    let gone = Decay::Halflife(1.0);
    let p = ring.p_value_at(2.0, 1e6, None, gone, 0.0);
    assert_eq!(p, Some(1.0));
}

/// A score that is no number at least 0 is not stored.
#[test]
fn a_score_that_is_none_is_not_stored() {
    let mut ring = ConformalPRing::new(ConformalPWindow::Rows(8), DEFAULT_STATE_BYTES);
    for a in [-1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        ring.push(a, 1.0, None, 1.0);
        assert!(ring.is_empty(), "{a}");
    }
}

/// A row learned late is stored among the entries by its own time where the
/// window at the newest row still holds it, and nowhere where it does not.
#[test]
fn a_late_row_outside_the_window_is_stored_nowhere() {
    let mut ring = clock_ring(10.0, DEFAULT_STATE_BYTES);
    ring.push(1.0, 0.0, Some(Stamp::from(100.0)), 1.0);
    ring.push(2.0, 1.0, Some(Stamp::from(50.0)), 1.0);
    assert_eq!(scores(&ring), vec![1.0]);
    ring.push(3.0, 1.0, Some(Stamp::from(95.0)), 1.0);
    assert_eq!(scores(&ring), vec![3.0, 1.0]);
}

/// The cap is held to what a row leaves in the ring: the rows it pushes out
/// make room for it.
#[test]
fn a_row_that_pushes_others_out_fits_the_cap_they_leave() {
    let cap = FIXED + 2 * ENTRY;
    let mut clocked = clock_ring(10.0, cap);
    let mut rows = ConformalPRing::new(ConformalPWindow::Rows(2), cap);
    clocked.push(1.0, 0.0, Some(Stamp::from(0.0)), 1.0);
    clocked.push(2.0, 5.0, Some(Stamp::from(5.0)), 1.0);
    clocked.push(3.0, 95.0, Some(Stamp::from(100.0)), 1.0);
    assert_eq!(scores(&clocked), vec![3.0]);
    assert_eq!(clocked.state_over_cap(), None);
    for a in [1.0, 2.0, 3.0] {
        rows.push(a, 1.0, None, 1.0);
    }
    assert_eq!(scores(&rows), vec![2.0, 3.0]);
    assert_eq!(rows.state_over_cap(), None);
}

/// A slot of no levels is empty.
#[test]
fn a_slot_of_no_levels_is_empty() {
    assert!(ConformalSlot::Symmetric(Vec::new()).is_empty());
    assert!(ConformalSlot::Asymmetric(Vec::new()).is_empty());
}
