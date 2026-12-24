//! The ring's reads, what each call accepts, the window a coverage needs and
//! the weighted quantile where the weights' sum rounds or overflows.

use super::*;

/// `f` on a thread, failing if it has not returned within ten seconds: a
/// search for the window must end at once.
fn ends<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(f()));
    rx.recv_timeout(std::time::Duration::from_secs(10))
        .expect("did not return")
}

fn ring(entries: &[(f64, f64)]) -> NormalizedConformal {
    let mut c = NormalizedConformal::new(100);
    for &(score, weight) in entries {
        c.push(score, weight);
    }
    c
}

/// Each kind parses back from its name, and no other word does.
#[test]
fn a_kind_is_parsed_from_its_name() {
    for (kind, name) in [
        (LeafIntervalKind::Quantile, "quantile"),
        (LeafIntervalKind::Conformal, "conformal"),
    ] {
        assert_eq!(kind.name(), name);
        assert_eq!(LeafIntervalKind::parse(name), Ok(kind));
    }
    assert!(LeafIntervalKind::parse("conformel").is_err());
}

/// Two scores are equal when both numbers are, and two rings when their
/// windows and their entries are.
#[test]
fn equality_reads_every_number() {
    let s = |score, weight| NormalizedScore { score, weight };
    assert_eq!(s(1.0, 2.0), s(1.0, 2.0));
    assert_ne!(s(1.0, 2.0), s(3.0, 2.0));
    assert_ne!(s(1.0, 2.0), s(1.0, 3.0));
    assert_eq!(NormalizedConformal::new(3), NormalizedConformal::new(3));
    assert_ne!(NormalizedConformal::new(3), NormalizedConformal::new(4));
    let mut a = NormalizedConformal::new(3);
    a.push(1.0, 1.0);
    assert_ne!(a, NormalizedConformal::new(3));
}

/// The ring reports its window, its entries oldest first, and the bytes of a
/// 48-byte header and 16 an entry.
#[test]
fn the_ring_reports_what_it_holds() {
    let mut c = NormalizedConformal::new(7);
    assert_eq!(c.window_rows(), 7);
    assert!(c.is_empty() && c.entries().is_empty());
    assert_eq!(c.bytes(), 48);
    c.push(2.0, 1.0);
    c.push(1.0, 1.0);
    assert!(!c.is_empty());
    let scores: Vec<f64> = c.entries().iter().map(|e| e.score).collect();
    assert_eq!(scores, [2.0, 1.0]);
    assert_eq!(c.bytes(), 80);
    assert_eq!(NormalizedConformal::reserve_bytes(3), 96);
}

/// The window's weights are equal when every one has the first's bits.
#[test]
fn equal_weights_are_every_weight_the_firsts() {
    let q = |w: &[f64]| -> VecDeque<NormalizedScore> {
        w.iter()
            .map(|&weight| NormalizedScore { score: 1.0, weight })
            .collect()
    };
    assert!(all_weights_equal(&q(&[])));
    assert!(all_weights_equal(&q(&[2.0, 2.0, 2.0])));
    assert!(!all_weights_equal(&q(&[2.0, 2.0, 3.0])));
}

/// The sum of weights keeps what each addition rounds away, whichever of the
/// two it adds is the larger.
#[test]
fn the_sum_of_weights_keeps_the_rounding() {
    let sum = |w: &[f64]| {
        let e: Vec<NormalizedScore> = w
            .iter()
            .map(|&weight| NormalizedScore { score: 0.0, weight })
            .collect();
        sum_weights_neumaier(&e)
    };
    assert_eq!(sum(&[1.0, 1e16, 1.0]), 1e16 + 2.0);
    assert_eq!(sum(&[1e16, 1.0, 1.0]), 1e16 + 2.0);
    assert_eq!(sum(&[1.0, 2.0, 3.0]), 6.0);
}

/// The window a coverage needs is the least `w` with
/// `coverage (w + 1) <= w`; no coverage outside `(0, 1)` has one.
#[test]
fn the_window_is_the_least_that_identifies_the_coverage() {
    for bad in [-0.5, 0.0, 1.0, 2.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            NormalizedConformal::min_window_for_coverage(bad),
            None,
            "{bad}"
        );
    }
    let meets = |c: f64, w: usize| c * ((w + 1) as f64) <= w as f64;
    for i in 1..1000 {
        let c = f64::from(i) / 1000.0;
        let want = (1..).find(|&w| meets(c, w)).unwrap();
        let got = ends(move || NormalizedConformal::min_window_for_coverage(c));
        assert_eq!(got, Some(want), "{c}");
    }
}

/// A coverage within `2^-36` of one needs some `2^36` rows, found without
/// counting up or down to them.
#[test]
fn a_window_of_billions_of_rows_is_found_at_once() {
    let c = 1.0 - (-36.0f64).exp2();
    let w = ends(move || NormalizedConformal::min_window_for_coverage(c)).unwrap();
    assert!(w > 1 << 35);
    assert!(c * ((w + 1) as f64) <= w as f64);
    assert!(c * (w as f64) > (w - 1) as f64);
}

/// A score that is not finite and at least 0, or a weight that is not finite
/// and positive, changes nothing, with decay or without.
#[test]
fn what_is_not_a_score_or_a_weight_changes_nothing() {
    let start = ring(&[(1.0, 1.0), (2.0, 1.0)]);
    for (score, weight) in [
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (-1.0, 1.0),
        (1.0, f64::INFINITY),
        (1.0, f64::NAN),
        (1.0, 0.0),
        (1.0, -1.0),
    ] {
        let mut c = start.clone();
        c.push(score, weight);
        assert_eq!(c, start, "push {score} {weight}");
        c.push_decayed(score, weight, 0.5);
        assert_eq!(c, start, "push_decayed {score} {weight}");
    }
    for lam in [0.0, -0.5, 2.0, f64::NAN, f64::INFINITY] {
        let mut c = start.clone();
        c.push_decayed(3.0, 1.0, lam);
        assert_eq!(c, start, "{lam}");
    }
}

/// An entry whose decayed weight falls under the least normal number is
/// dropped, though the weight, `1·10⁻³¹⁰`, is above 0.
#[test]
fn a_weight_decayed_to_nothing_drops_its_entry() {
    let mut c = ring(&[(1.0, 1e-300)]);
    c.push_decayed(2.0, 1.0, 1e-10);
    let held: Vec<f64> = c.entries().iter().map(|e| e.score).collect();
    assert_eq!(held, [2.0]);
}

/// A coverage outside `(0, 1)` has no quantile.
#[test]
fn a_coverage_outside_the_unit_interval_has_no_quantile() {
    let c = ring(&[(1.0, 1.0), (2.0, 2.0), (3.0, 1.0)]);
    for bad in [-0.5, 0.0, 1.0, 2.0, f64::NAN] {
        assert_eq!(c.quantile(bad), None, "{bad}");
    }
    assert!(c.quantile(0.5).is_some());
}

/// The weighted quantile is the first score whose cumulative weight `S_j` has
/// `n S_j >= coverage (n + 1) W`, where the sums round: the weights here are
/// of `2^53` and of units, whose sums lose the units unless they are carried.
#[test]
fn the_weighted_quantile_carries_what_its_sums_round_away() {
    let b = 2.0f64.powi(53);
    for (weights, coverage, want) in [
        (&[1.0, b / 2.0, b][..], 0.25, 2.0),
        (&[b, 3.0, 3.0, 1.0], 0.8, 4.0),
        (&[1.0, b, b], 0.375, 2.0),
        (&[3.0, b, 3.0, 1.0], 0.8, 4.0),
    ] {
        let entries: Vec<(f64, f64)> = weights
            .iter()
            .enumerate()
            .map(|(i, &w)| ((i + 1) as f64, w))
            .collect();
        assert_eq!(ring(&entries).quantile(coverage), Some(want), "{weights:?}");
    }
}

/// Where `n W` overflows, the same quantile is read as `S_j / W` against
/// `coverage (n + 1) / n`.
#[test]
fn the_quantile_of_weights_past_the_largest_products() {
    let c = ring(&[
        (1.0, f64::MAX / 4.0),
        (2.0, f64::MAX / 8.0),
        (3.0, f64::MAX / 8.0),
    ]);
    // Cumulative shares 1/2, 3/4, 1 against 2/3 and against 14/15.
    assert_eq!(c.quantile(0.5), Some(2.0));
    assert_eq!(c.quantile(0.7), Some(3.0));
}

/// Weights whose total overflows have no quantile.
#[test]
fn a_total_weight_past_the_largest_number_has_no_quantile() {
    let tiny = 2.0f64.powi(969);
    let c = ring(&[(1.0, f64::MAX), (2.0, tiny), (3.0, tiny)]);
    assert_eq!(c.quantile(0.5), None);
}

/// The interval is `pred ∓ q s` for a finite prediction and a finite,
/// positive scale, and none otherwise.
#[test]
fn an_interval_needs_a_finite_prediction_and_a_positive_scale() {
    let c = ring(&[(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)]);
    assert_eq!(c.interval(10.0, 2.0, 0.5), Some((6.0, 14.0)));
    for (pred, scale) in [
        (f64::NAN, 1.0),
        (10.0, -1.0),
        (10.0, 0.0),
        (10.0, f64::INFINITY),
    ] {
        assert_eq!(c.interval(pred, scale, 0.5), None, "{pred} {scale}");
    }
}

/// A state is sound only with its window, within it, its sorted mirror of
/// the same length and in order, and every entry a score and a weight.
#[test]
fn an_unsound_state_is_told() {
    let good = ring(&[(1.0, 1.0), (2.0, 1.0)]);
    assert!(good.sound(100));
    assert!(!good.sound(99));

    let mut empty = NormalizedConformal::new(1);
    empty.window_rows = 0;
    assert!(!empty.sound(0));
    let mut over = good.clone();
    over.window_rows = 1;
    assert!(!over.sound(1));
    let mut short = good.clone();
    short.sorted.pop();
    assert!(!short.sound(100));
    let mut unsorted = good.clone();
    unsorted.sorted.reverse();
    assert!(!unsorted.sound(100));

    for (score, weight) in [
        (f64::INFINITY, 1.0),
        (-1.0, 1.0),
        (1.0, f64::INFINITY),
        (1.0, 0.0),
    ] {
        let mut bad = ring(&[(1.0, 1.0)]);
        bad.entries[0] = NormalizedScore { score, weight };
        assert!(!bad.sound(100), "{score} {weight}");
    }
}

/// An interval with an end past any number is none, though the radius is
/// finite: at either end.
#[test]
fn an_interval_with_an_end_past_any_number_is_none() {
    let mut c = NormalizedConformal::new(4);
    c.push(f64::MAX, 1.0);
    assert_eq!(c.quantile(0.5), Some(f64::MAX));
    assert_eq!(c.interval(0.0, 1.0, 0.5), Some((-f64::MAX, f64::MAX)));
    assert_eq!(c.interval(-f64::MAX, 1.0, 0.5), None);
    assert_eq!(c.interval(f64::MAX, 1.0, 0.5), None);
}
