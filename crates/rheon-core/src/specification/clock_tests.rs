//! The tests under a horizon on the clock, the state's shape and breaks, and
//! the rows a set ages on without scoring them.

use super::*;

/// A row of `k` features, a prediction and a residual with a spread that
/// grows with the first feature and a curve in the prediction.
fn row(g: &mut crate::SplitMix64, k: usize) -> (Vec<f64>, f64, f64) {
    let x: Vec<f64> = (0..k).map(|_| g.uniform() * 2.0 - 1.0).collect();
    let p = 2.0 * x[0] + 0.5 * (g.uniform() - 0.5);
    let e = (g.uniform() - 0.5) * (1.0 + x[0].abs()) + 0.2 * p * p;
    (x, p, e)
}

/// `set` fed `n` rows a clock unit apart, its sandwiches handed each row's
/// place on the clock.
fn fed(mut set: Specification, k: usize, n: usize) -> Specification {
    let mut g = crate::SplitMix64::new(17);
    for i in 0..n {
        let (x, p, e) = row(&mut g, k);
        let d = if i == 0 { 0.0 } else { 1.0 };
        set.hand_clock(d, Some(crate::Stamp::from(i as f64)));
        set.update(&x, p, e, 0.99, 1.0);
    }
    set
}

/// A set under a horizon on the clock, of bandwidth `bandwidth`, its buckets
/// one clock unit wide.
fn clocked(k: usize, lags: usize, bandwidth: f64) -> Specification {
    Specification::new(k, 0, lags, 0).with_clock(bandwidth, None, 1 << 20, bandwidth as usize)
}

/// On a clock of one unit a row, Bartlett's kernel in time at bandwidth
/// `L + 1` is Newey and West's at `L` lags of rows: Breusch and Pagan's and
/// RESET's statistics are those of the set made at `L` lags.
#[test]
fn a_horizon_on_an_even_clock_is_its_lags_of_rows() {
    for (k, nw) in [(1, 3), (3, 2)] {
        let by_rows = fed(Specification::new(k, 0, 1, nw), k, 300);
        let by_clock = fed(clocked(k, 1, (nw + 1) as f64), k, 300);
        let idx: Vec<usize> = (0..k).collect();
        for (a, b) in [
            (by_rows.breusch_pagan(&idx), by_clock.breusch_pagan(&idx)),
            (by_rows.reset(), by_clock.reset()),
        ] {
            let (a, b) = (a.expect("by rows"), b.expect("by clock"));
            assert!((a - b).abs() <= 1e-8 * a.abs(), "k {k}, nw {nw}: {a} {b}");
        }
        assert!(by_clock.clock_ring().is_some(), "RESET's ring");
        assert!(by_rows.clock_ring().is_none(), "no horizon, no ring");
    }
}

/// RESET's ring on the clock refuses a row that would pass its cap, and then
/// the row is left out whole: no sum, lag or sandwich moves, not even by the
/// decay. The first refusal notes the overrun in the ring, and no later one
/// changes anything saved.
#[test]
fn a_row_past_the_rings_cap_is_refused_whole() {
    let mut set = Specification::new(1, 0, 1, 0).with_clock(100.0, None, 2000, 8);
    let mut g = crate::SplitMix64::new(5);
    let saved = |s: &Specification| rmp_serde::to_vec_named(s).unwrap();
    let (mut counted, mut refused) = (0, 0);
    for i in 0..40 {
        let (x, p, e) = row(&mut g, 1);
        set.hand_clock(
            if i == 0 { 0.0 } else { 1.0 },
            Some(crate::Stamp::from(i as f64)),
        );
        let fits = set.clock_ring_mut().expect("a ring").clone().admits();
        let (before, bytes) = (set.clone(), saved(&set));
        set.update(&x, p, e, 0.9, 1.0);
        if fits {
            counted += 1;
            assert!(set.w != before.w, "row {i}");
            continue;
        }
        refused += 1;
        let sums = |s: &Specification| (s.w, s.w2, s.e1, s.e2, s.e_origin, s.origin);
        assert_eq!(sums(&set), sums(&before), "row {i}");
        assert_eq!(set.pairs, before.pairs, "row {i}");
        assert_eq!(set.ring, before.ring, "row {i}");
        assert!(
            set.het == before.het && set.reset == before.reset,
            "row {i}"
        );
        assert!(set.het_hac == before.het_hac, "row {i}");
        if refused > 1 {
            assert_eq!(saved(&set), bytes, "row {i}");
        }
    }
    assert!(counted >= 1 && refused >= 2, "{counted} {refused}");
}

/// The window beside Bartlett's is the one asked for, of rows or on the
/// clock, and none where none was asked.
#[test]
fn the_window_read_beside_bartletts_is_the_one_asked_for() {
    let kernel = crate::LagKernel {
        kernel: crate::HacKernel::Truncated,
        horizon: 4,
    };
    assert_eq!(Specification::new(1, 0, 1, 3).window(), None);
    assert_eq!(
        Specification::new(1, 0, 1, 3).with_window(kernel).window(),
        Some(kernel)
    );
    assert_eq!(clocked(1, 1, 4.0).window(), None);
    assert_eq!(
        clocked(1, 1, 4.0).with_window(kernel).window(),
        Some(crate::LagKernel {
            kernel: crate::HacKernel::Truncated,
            horizon: 0
        })
    );
}

/// A set under a horizon on the clock is shaped as a fresh one of the same
/// features, lags and bandwidth, and of no other: not one without a
/// sandwich, of other features, lags or bandwidth, or without the clock.
#[test]
fn a_horizons_shape_is_checked_part_by_part() {
    let fresh = || clocked(2, 2, 4.0);
    let held = fed(fresh(), 2, 30);
    assert!(held.has_shape_clock(&fresh()));
    for (what, other) in [
        ("other features", clocked(3, 2, 4.0)),
        ("other lags", clocked(2, 3, 4.0)),
        ("another bandwidth", clocked(2, 2, 5.0)),
        ("no clock", Specification::new(2, 0, 2, 3)),
    ] {
        assert!(!held.has_shape_clock(&other), "{what}");
    }
    type Edit<'a> = (&'a str, &'a dyn Fn(&mut Specification));
    let broken: [Edit; 5] = [
        ("no het sandwich", &|s| s.het_hac = None),
        ("no reset sandwich", &|s| s.reset_hac = None),
        ("het sandwich of rows", &|s| {
            s.het_hac = Some(crate::Sandwich::new(2, true, 3));
        }),
        ("reset sandwich of rows", &|s| {
            s.reset_hac = Some(crate::Sandwich::new(3, true, 3));
        }),
        ("a bad sum", &|s| s.e1 = f64::NAN),
    ];
    for (what, edit) in broken {
        let mut t = held.clone();
        edit(&mut t);
        assert!(!t.has_shape_clock(&fresh()), "{what}");
    }
}

/// A capped gap or a session change under `cut` starts Ljung and Box's lags
/// again and nothing else: the sandwiches go on pairing across it.
#[test]
fn a_cut_starts_the_lags_again_and_keeps_the_sandwiches() {
    let mut set = fed(Specification::new(1, 0, 2, 3), 1, 20);
    let before = set.clone();
    set.cut();
    assert!(set.ring.is_empty() && !before.ring.is_empty());
    let mut want = before;
    want.ring.clear();
    assert_eq!(set.w, want.w);
    assert!(
        set.het_hac == want.het_hac && set.reset_hac == want.reset_hac,
        "the sandwiches"
    );
}

/// A residual origin of 0 is not written, and one that is not is: a saved
/// state reads on to the bit.
#[test]
fn the_residual_origin_is_saved_where_it_is_not_zero() {
    let key = |s: &Specification| {
        let bytes = rmp_serde::to_vec_named(s).unwrap();
        // The key as msgpack writes it: a string of 8 bytes.
        bytes.windows(9).any(|w| w == b"\xa8e_origin".as_slice())
    };
    assert!(
        !key(&Specification::new(1, 0, 1, 0)),
        "none set, none written"
    );
    let set = fed(Specification::new(1, 0, 2, 3), 1, 30);
    assert_ne!(set.e_origin, 0.0);
    assert!(key(&set));
    let bytes = rmp_serde::to_vec_named(&set).unwrap();
    let back: Specification = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(back.e_origin.to_bits(), set.e_origin.to_bits());
    assert_eq!(back.ljung_box(false), set.ljung_box(false));
}

/// A row with a term the sums cannot hold only ages: each sum keeps a term's
/// weighted square, and a sandwich the square of that, so `(w t²)²` must be
/// a double for `t` the cube of the prediction from its origin, the squared
/// residual and each feature. One row in the input bound passes each.
#[test]
fn a_row_with_a_term_past_a_double_only_ages() {
    // The weight the row adds: the first row's is forgotten at `lam = 0`.
    let ran = |x: f64, p: f64, e: f64, w: f64| {
        let mut set = Specification::new(1, 0, 1, 0);
        set.update(&[0.5], 0.0, 0.5, 1.0, 1.0);
        set.update(&[x], p, e, 0.0, w);
        set.w
    };
    assert_eq!(ran(1.0, 0.5, 1.0, 1.0), 1.0, "an ordinary row counts");
    // `q = p − origin` of 1e30: `q³ = 1e90` and `(q³)⁴` passes a double.
    assert_eq!(ran(1.0, 1e30, 1.0, 1.0), 0.0, "the prediction's cube");
    // `e = 1e40`: `e² = 1e80`, and `(e²)⁴ = 1e320`.
    assert_eq!(ran(1.0, 0.5, 1e40, 1.0), 0.0, "the squared residual");
    assert_eq!(ran(1.0, 0.5, 1e50, 1.0), 0.0, "a larger one");
    // At a weight of `1e-100` the same residual's terms are held.
    assert_eq!(ran(1.0, 0.5, 1e63, 1e-100), 1e-100, "a tiny weight");
    // A feature alone past it.
    assert_eq!(ran(1e100, 0.5, 1.0, 1.0), 0.0, "a feature");
}

/// The cube is of the prediction from the set's origin, not of the raw one:
/// rows about a large prediction are scored.
#[test]
fn rows_about_a_far_first_prediction_are_scored() {
    let mut set = Specification::new(1, 0, 1, 0);
    for i in 0..5 {
        set.update(&[f64::from(i)], 1e26, 1.0, 1.0, 1.0);
    }
    assert_eq!(set.w, 5.0, "p - origin is small against the origin");
}

/// The moments of the predictions start again once their mean is more than
/// four of their spreads from the origin, not at exactly four, and only
/// where the set keeps its origins and remembers rows.
#[test]
fn the_origin_moves_past_four_spreads_from_it() {
    // Rows at 0 (weight 1) and `d` (weight `w`): the mean is `d·w/(1+w)`,
    // the variance `d²w/(1+w)²`, so the mean is `√w` spreads from 0.
    let origin_after = |d: f64, w: f64, origins: bool, forgotten: bool| {
        let mut set = Specification::new(1, 0, 1, 0);
        set.origins = origins;
        set.update(&[0.0], 0.0, 1.0, 1.0, 1.0);
        set.update(&[0.0], d, 1.0, 1.0, w);
        if forgotten {
            set.age(0.0);
        }
        set.update(&[0.0], d, 1.0, 1.0, 1.0);
        set.origin.unwrap()
    };
    // `√25 = 5` spreads: past four.
    assert!((origin_after(26.0, 25.0, true, false) - 25.0).abs() < 1e-9);
    // `√16 = 4` spreads exactly, not past it.
    assert_eq!(origin_after(17.0, 16.0, true, false), 0.0);
    // Two spreads, three: `m² = 16, 81` against `16 v = 64, 144`.
    assert_eq!(origin_after(5.0, 4.0, true, false), 0.0);
    assert_eq!(origin_after(10.0, 9.0, true, false), 0.0);
    // A set that keeps no origins (saved before them) never moves it.
    assert_eq!(origin_after(26.0, 25.0, false, false), 0.0);
    // A memory that has forgotten every row has no mean to move to.
    assert_eq!(origin_after(26.0, 25.0, true, true), 0.0);
}
