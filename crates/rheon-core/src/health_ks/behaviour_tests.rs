//! The KS monitor against its definition: the lattice work its exact pass
//! reads, the statistic and p-values, the rings and the clock form's state.

use super::*;

/// The work is the rows of the larger sample times the strip's columns,
/// `floor(2h / (max/g)) + 2` of them and at most the smaller size plus one.
#[test]
fn the_exact_work_is_the_rows_times_the_strips_width() {
    // (n1, n2, h, work), by hand: g = gcd, m and n the larger and smaller.
    for (n1, n2, h, want) in [
        // g = 2, m/g = 5: 2h/5 + 2.
        (10, 4, 3, 11 * 3),
        (4, 10, 3, 11 * 3),
        (10, 4, 7, 11 * 4),
        // Width capped at n + 1 = 5.
        (10, 4, 500, 11 * 5),
        // g = 1, m/g = 7.
        (7, 5, 21, 8 * 6),
        (7, 5, 6, 8 * 3),
        // g = 9, m/g = 1: 2h + 2 = 10 columns, n + 1 = 10.
        (9, 9, 4, 10 * 10),
        (9, 9, 3, 10 * 8),
    ] {
        assert_eq!(exact_unequal_work(n1, n2, h), want, "{n1} {n2} {h}");
    }
}

/// The unequal-size pass keeps its working rows at the smaller sample's size
/// plus one, whichever sample is named first.
#[test]
fn the_exact_pass_keeps_rows_of_the_smaller_size() {
    let (mut row, mut nxt) = (Vec::new(), Vec::new());
    for (n1, n2) in [(3, 9), (9, 3), (40, 25), (25, 40)] {
        exact_unequal_p(n1, n2, 5, &mut row, &mut nxt);
        let small = n1.min(n2) + 1;
        assert_eq!((row.len(), nxt.len()), (small, small), "{n1} {n2}");
    }
}

/// Kolmogorov's survival function `2 Σ_{k≥1} (−1)^{k−1} e^{−2k²z²}`, summed
/// far past where its terms matter at every `z` the test reads.
fn kolmogorov(z: f64) -> f64 {
    let sum: f64 = (1..=2000)
        .map(|k| {
            let k = f64::from(k);
            let term = (-2.0 * k * k * z * z).exp();
            if k % 2.0 == 1.0 { term } else { -term }
        })
        .sum();
    2.0 * sum
}

/// The asymptotic p-value is Kolmogorov's at Stephens' corrected argument
/// `(√n_e + 0.12 + 0.11/√n_e) D`, `n_e = n1 n2/(n1 + n2)`, on both sides of
/// the argument where the two series are swapped, small p-values to their
/// relative size.
#[test]
fn the_asymptotic_p_value_is_kolmogorovs_at_stephens_argument() {
    let mut below = 0;
    let mut above = 0;
    for (n1, n2) in [(7, 5), (40, 25), (1000, 300), (100_000, 100_000)] {
        let (a, b) = (n1 as f64, n2 as f64);
        let root = (a * b / (a + b)).sqrt();
        let factor = root + 0.12 + 0.11 / root;
        for i in 1..=60 {
            let z = 0.08 * f64::from(i);
            let d = z / factor;
            if d >= 1.0 {
                continue;
            }
            if z < 0.7 {
                below += 1;
            } else {
                above += 1;
            }
            let got = asymptotic_two_sided_p(n1, n2, d);
            let want = kolmogorov(factor * d);
            assert!(
                (got - want).abs() <= 1e-12 * want + 2e-15 * f64::from(u8::from(z < 0.7)),
                "{n1} {n2} z {z}: {got} {want}"
            );
        }
    }
    assert!(below > 10 && above > 100, "{below} {above}");
    for (d, p) in [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (2.0, 0.0)] {
        assert_eq!(asymptotic_two_sided_p(40, 25, d), p);
    }
}

/// A span is valid where its length is a finite number above 0, and its
/// nanoseconds, if given, above 0.
#[test]
fn a_span_is_a_positive_finite_length() {
    for (units, ns, ok) in [
        (1.0, None, true),
        (1.0, Some(1), true),
        (0.0, None, false),
        (-1.0, None, false),
        (f64::INFINITY, None, false),
        (f64::NAN, None, false),
        (1.0, Some(0), false),
        (1.0, Some(-1), false),
    ] {
        assert_eq!(KsSpan { units, ns }.is_valid(), ok, "{units} {ns:?}");
    }
}

fn span(units: f64) -> KsSpan {
    KsSpan { units, ns: None }
}

/// The monitor reports its settings: the rows form its window and recent
/// sizes and no clock; the clock form its outer span and cap, and no sizes.
#[test]
fn the_monitor_reports_its_settings() {
    let mut rows = FeatureHealthKs::new(2, 10, 4);
    assert_eq!(
        (rows.window(), rows.recent(), rows.n_features()),
        (10, 4, 2)
    );
    assert!(!rows.is_clocked());
    assert_eq!(
        (rows.clock_span(), rows.cap_bytes(), rows.warned()),
        (None, None, None)
    );
    assert_eq!(rows.state_bytes(), 0);
    rows.set_cap(7);
    rows.mark_warned();
    assert_eq!((rows.cap_bytes(), rows.warned()), (None, None));

    let outer = KsSpan {
        units: 9.0,
        ns: Some(9),
    };
    let mut clock = FeatureHealthKs::new_clock(3, outer, span(2.0), 500);
    assert!(clock.is_clocked());
    assert_eq!(clock.clock_span(), Some((9.0, Some(9))));
    assert_eq!(clock.cap_bytes(), Some(500));
    clock.set_cap(700);
    assert_eq!(clock.cap_bytes(), Some(700));
    assert_eq!(clock.warned(), Some(false));
    clock.mark_warned();
    assert_eq!(clock.warned(), Some(true));
}

/// A held row of the clock form takes its features' `f64`s and its stamp.
#[test]
fn a_clock_row_takes_its_values_and_its_stamp() {
    let stamp = std::mem::size_of::<Stamp>() as u64;
    assert_eq!(feature_ks_clock_row_bytes(3), 24 + stamp);
    assert_eq!(feature_ks_clock_row_bytes(0), stamp);
}

/// A saved clock form is refused where a ring holds another number of rows
/// than there are stamps, or where the row it stopped at was not past its
/// cap.
#[test]
fn a_clock_state_is_held_to_its_rows_and_cap() {
    let mut ks = FeatureHealthKs::new_clock(2, span(5.0), span(2.0), 1_000);
    for t in 1..4 {
        ks.update_at(&[f64::from(t), 1.0], 1.0, 1.0, None);
    }
    let shape = |ks: &FeatureHealthKs| ks.has_shape_clock(2, span(5.0), span(2.0));
    assert!(shape(&ks));
    let mut long = ks.clone();
    long.rings[1].push_back(1.0);
    assert!(!shape(&long));
    for (over, ok) in [(1_001, true), (1_000, false), (999, false)] {
        let mut s = ks.clone();
        s.clock.as_mut().unwrap().over = Some(over);
        assert_eq!(shape(&s), ok, "{over}");
    }
}

/// A row that leaves as a row arrives frees its place: a cap of the rows one
/// span holds is never passed.
#[test]
fn rows_leaving_the_span_make_room_under_the_cap() {
    let cap = 3 * feature_ks_clock_row_bytes(1);
    // A span of 3 on the row clock holds three rows at once: the two before
    // and the one that arrives.
    let mut ks = FeatureHealthKs::new_clock(1, span(3.0), span(1.5), cap);
    for t in 0..20 {
        ks.update_at(&[f64::from(t)], 1.0, 1.0, None);
    }
    assert_eq!(ks.state_over_cap(), None);
    assert_eq!(ks.state_bytes(), cap);
}

/// A p-value is computed once for a pair of sizes and a statistic, and read
/// back until one of them changes.
#[test]
fn a_p_value_is_computed_once_for_its_sizes_and_statistic() {
    let mut ks = FeatureHealthKs::new(1, 6, 3);
    for v in [1.0, 2.0, 3.0, 7.0, 8.0, 9.0] {
        ks.update(&[v], 1.0);
    }
    let count = || P_VALUES.with(|t| t.get());
    let before = count();
    let first = ks.read(0).unwrap();
    assert_eq!(count() - before, 1);
    assert_eq!(ks.read(0), Some(first));
    assert_eq!(count() - before, 1);
    // Another statistic is another p-value.
    ks.update(&[2.5], 1.0);
    let second = ks.read(0).unwrap();
    assert_ne!(second.0, first.0);
    assert_eq!(count() - before, 2);
}

/// Bounds taken before later rows still read their rows; bounds the held rows
/// no longer reach read nothing.
#[test]
fn stale_bounds_read_their_rows_or_nothing() {
    let mut ks = FeatureHealthKs::new_clock(1, span(100.0), span(2.0), u64::MAX);
    for t in 0..6 {
        ks.update_at(&[f64::from(t)], 1.0, 1.0, None);
    }
    let bounds = ks.bounds_at(1.0, None).unwrap();
    let then = ks.read_at(0, bounds).expect("two samples");
    ks.update_at(&[10.0], 1.0, 1.0, None);
    assert_eq!(ks.read_at(0, bounds), Some(then));
    // A gap empties the window: the old bounds reach past what is held.
    ks.update_at(&[11.0], 1.0, 1_000.0, None);
    assert_eq!(ks.read_at(0, bounds), None);
}
