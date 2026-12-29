//! The rule at its thresholds and at the ends of the doubles, and what it
//! guarantees. `tests/test_second_opinion_outlier.py` holds the recursions to
//! exact rationals and the cut to scipy's Student t.

use proptest::prelude::*;

use super::*;

fn c(scales: f64) -> Threshold {
    Threshold::new(scales).unwrap()
}

/// `n` equal rows' scale of mean square `s`, with no majority.
fn scale_of(n: f64, s: f64) -> TargetScale {
    TargetScale {
        w: n,
        q: n,
        s,
        u: 0.0,
        g: 0.0,
    }
}

/// `n` equal rows' range of centre `m` and variance `v`, with no majority.
fn range_of(n: f64, m: f64, v: f64) -> FeatureRange {
    FeatureRange {
        w: n,
        q: n,
        m,
        v,
        u: 0.0,
        g: 0.0,
    }
}

/// Residuals and values of spread about 1, none of them equal.
fn quiet(i: usize) -> f64 {
    let t = (i as f64 * 0.618_033_988_749_894_9).fract();
    2.0 * t - 1.0
}

#[test]
fn the_state_is_forty_and_forty_eight_bytes() {
    assert_eq!(size_of::<TargetScale>(), 40);
    assert_eq!(size_of::<FeatureRange>(), 48);
}

#[test]
fn a_threshold_is_finite_and_above_one() {
    for bad in [1.0, 0.5, 0.0, -5.0, f64::NAN, f64::INFINITY] {
        assert_eq!(Threshold::new(bad), None, "{bad}");
    }
    assert!(Threshold::new(1.0_f64.next_up()).is_some());
}

/// At `ν = 1` the cut squared is `exp(c² (11/9)²) − 1`; it falls to `c²` and
/// rises without bound at the two ends.
#[test]
fn the_cut_at_one_degree_of_freedom_and_at_both_ends() {
    let want = (1.5_f64 * 1.5 * 121.0 / 81.0).exp() - 1.0;
    assert!((c(1.5).cut_squared(1.0) / want - 1.0).abs() < 1e-14);
    assert!((c(5.0).cut_squared(1e15) / 25.0 - 1.0).abs() < 1e-12);
    assert_eq!(c(5.0).cut_squared(1e-3), f64::INFINITY);
    assert_eq!(c(5.0).cut_squared(f64::MIN_POSITIVE), f64::INFINITY);
    assert_eq!(c(1e200).cut_squared(10.0), f64::INFINITY);
}

/// Residuals 1 and 2 of weights 1 and 3 with no decay: `S = (1 + 12)/4`.
/// Then a halving and a residual of 4: `W = 2`, `S = (2·13/4 + 16)/3`.
#[test]
fn a_targets_first_rows_by_hand() {
    let mut t = TargetScale::default();
    assert_eq!(t.learn(c(5.0), 1.0, 0.0, 1.0, 1.0), 1.0);
    assert_eq!(t.learn(c(5.0), 5.0, 3.0, 3.0, 1.0), 1.0);
    assert_eq!((t.w, t.q, t.s, t.u, t.g), (4.0, 10.0, 3.25, 5.0, 2.0));
    assert_eq!(t.learn(c(5.0), 7.0, 3.0, 1.0, 0.5), 1.0);
    assert_eq!((t.w, t.q, t.u, t.g), (3.0, 3.5, 7.0, 0.0));
    assert!((t.s - 7.5).abs() < 1e-14);
}

/// Values 1 and 5 of weights 1 and 3: mean 4, variance 3. Then a halving and
/// an 8: mean 16/3, variance `(2·3 + 2·(4/3)² + (8/3)²)/3 = 50/9`.
#[test]
fn a_features_first_rows_by_hand() {
    let mut f = FeatureRange::default();
    assert_eq!(f.learn(c(5.0), 1.0, 1.0, 1.0), 1.0);
    assert_eq!((f.m, f.v), (1.0, 0.0));
    assert_eq!(f.learn(c(5.0), 5.0, 3.0, 1.0), 1.0);
    assert_eq!((f.w, f.q, f.m, f.v), (4.0, 10.0, 4.0, 3.0));
    assert_eq!((f.u, f.g), (5.0, 2.0));
    assert_eq!(f.learn(c(5.0), 8.0, 1.0, 0.5), 1.0);
    assert!((f.m - 16.0 / 3.0).abs() < 1e-14);
    assert!((f.v - 50.0 / 9.0).abs() < 1e-14);
}

/// A target's limit is `q(c, n)² S` and a feature's `q(c, n − 1)² v (n + 1) /
/// (n − 1)`; a row past it keeps `L²/d²` and enters the sums at the limit.
#[test]
fn a_far_row_keeps_the_ratio_and_enters_at_the_limit() {
    let t = scale_of(9.0, 4.0);
    let l2 = t.limit_squared(c(3.0));
    assert_eq!(l2, c(3.0).cut_squared(9.0) * 4.0);
    let mut after = t;
    let f = after.learn(c(3.0), 1e3, 0.0, 1.0, 1.0);
    assert_eq!(f, l2 / 1e6);
    assert!((after.s - (36.0 + l2) / 10.0).abs() < 1e-13 * after.s);

    let r = range_of(9.0, 2.0, 4.0);
    let l2 = r.limit_squared(c(3.0));
    assert_eq!(l2, c(3.0).cut_squared(8.0) * 4.0 * (10.0 / 8.0));
    for side in [1.0, -1.0] {
        let mut after = r;
        let g = after.learn(c(3.0), 2.0 + side * 1e3, 1.0, 1.0);
        assert_eq!(g, l2 / 1e6);
        assert!((after.m - (2.0 + side * l2.sqrt() / 10.0)).abs() < 1e-14 * l2.sqrt());
        assert!((after.v - 0.9 * (4.0 + 0.1 * l2)).abs() < 1e-13 * after.v);
    }
}

/// The `S` (or `v`) at which `limit` reads exactly 1, searched over the
/// doubles about the quotient; the row count is moved until one exists.
fn at_limit_one(limit: impl Fn(f64, f64) -> f64) -> (f64, f64) {
    for n in 5..60 {
        let n = f64::from(n);
        let mut s = 1.0 / limit(n, 1.0);
        for _ in 0..4 {
            s = s.next_down();
        }
        for _ in 0..9 {
            if limit(n, s) == 1.0 {
                return (n, s);
            }
            s = s.next_up();
        }
    }
    panic!("no such state");
}

#[test]
fn a_row_at_the_limit_is_whole_and_one_step_past_it_is_not() {
    let past = 1.0_f64.next_up();
    let (n, s) = at_limit_one(|n, s| scale_of(n, s).limit_squared(c(5.0)));
    let t = scale_of(n, s);
    assert_eq!({ t }.learn(c(5.0), 1.0, 0.0, 1.0, 1.0), 1.0);
    assert_eq!(
        { t }.learn(c(5.0), past, 0.0, 1.0, 1.0),
        1.0 / (past * past)
    );

    let (n, v) = at_limit_one(|n, v| range_of(n, 0.0, v).limit_squared(c(5.0)));
    let r = range_of(n, 0.0, v);
    assert_eq!({ r }.learn(c(5.0), -1.0, 1.0, 1.0), 1.0);
    assert_eq!({ r }.learn(c(5.0), -past, 1.0, 1.0), 1.0 / (past * past));
}

#[test]
fn no_limit_before_there_is_a_scale() {
    let none = f64::INFINITY;
    assert_eq!(TargetScale::default().limit_squared(c(3.0)), none);
    assert_eq!(FeatureRange::default().limit_squared(c(3.0)), none);
    // S = 0 and v = 0, and the least numbers above.
    assert_eq!(scale_of(20.0, 0.0).limit_squared(c(3.0)), none);
    assert_eq!(range_of(20.0, 0.0, 0.0).limit_squared(c(3.0)), none);
    assert!(scale_of(20.0, 1e-300).limit_squared(c(3.0)) < 1e-298);
    assert!(range_of(20.0, 0.0, 1e-300).limit_squared(c(3.0)) < 1e-298);
    // A target has a limit at one row; a feature, whose centre takes one
    // degree of freedom, has none at n = 1, and one just as wide as its
    // degrees of freedom say above it.
    let one = scale_of(1.0, 1.0).limit_squared(c(1.5));
    assert_eq!(one, c(1.5).cut_squared(1.0));
    assert!(one.is_finite());
    assert_eq!(range_of(1.0, 0.0, 1.0).limit_squared(c(1.5)), none);
    assert_eq!(range_of(1.0 + 1e-9, 0.0, 1.0).limit_squared(c(1.5)), none);
    assert!(range_of(1.05, 0.0, 1.0).limit_squared(c(1.5)).is_finite());
}

#[test]
fn a_column_is_still_past_half_its_weight_and_not_at_it() {
    let (mut t, mut r) = (scale_of(8.0, 1.0), range_of(8.0, 0.0, 1.0));
    (t.g, r.g) = (4.0, 4.0);
    assert!(t.limit_squared(c(3.0)).is_finite());
    assert!(r.limit_squared(c(3.0)).is_finite());
    (t.g, r.g) = (4.0_f64.next_up(), 4.0_f64.next_up());
    assert_eq!(t.limit_squared(c(3.0)), f64::INFINITY);
    assert_eq!(r.limit_squared(c(3.0)), f64::INFINITY);
}

#[test]
fn the_vote_takes_a_new_candidate_at_a_tie() {
    let cast = |x: f64, w: f64| {
        let (mut u, mut g) = (7.0, 2.0);
        vote(&mut u, &mut g, x, w);
        (u, g)
    };
    assert_eq!(cast(7.0, 3.0), (7.0, 5.0));
    assert_eq!(cast(8.0, 1.5), (7.0, 0.5));
    assert_eq!(cast(8.0, 2.0), (8.0, 0.0));
    assert_eq!(cast(8.0, 3.0), (8.0, 1.0));
}

/// An indicator that is 1 on one row in ten, and a target that is 0 on nine
/// rows in ten: every row is learned whole.
#[test]
fn an_indicator_has_no_limit() {
    let (mut t, mut r) = (TargetScale::default(), FeatureRange::default());
    for i in 0..500 {
        let x = f64::from(u8::from(i % 10 == 9));
        assert_eq!(r.learn(c(1.5), x, 1.0, 0.99), 1.0, "row {i}");
        let y = x * (3.0 + quiet(i));
        assert_eq!(t.learn(c(1.5), y, 0.1, 1.0, 0.99), 1.0, "row {i}");
    }
}

/// A residual of 8ε of the larger operand is rounding, one of 9ε is not.
#[test]
fn a_residual_within_the_rounding_is_none() {
    let edge = 1.0 + 8.0 * f64::EPSILON;
    for (y, p, rounding) in [
        (1.0, 1.0 + 7.0 * f64::EPSILON, true),
        (1.0 - 8.0 * f64::EPSILON, 1.0, true),
        (-1.0, -1.0 + 8.0 * f64::EPSILON, true),
        (edge, 1.0, true),
        (1.0, 1.0 + 9.0 * f64::EPSILON, false),
        (1.0 - 9.0 * f64::EPSILON, 1.0, false),
    ] {
        // A scale so small that any residual but 0 is far.
        let mut t = scale_of(50.0, 1e-60);
        let f = t.learn(c(5.0), y, p, 1.0, 1.0);
        assert_eq!(f == 1.0, rounding, "{y:e} {p:e}: {f:e}");
        assert_eq!(t.s < 1e-60, rounding, "{y:e} {p:e}");
    }
}

/// And so is a value that far from its centre.
#[test]
fn a_distance_within_the_rounding_is_none() {
    for (x, m, rounding) in [
        (1.0, 1.0 + 7.0 * f64::EPSILON, true),
        (1.0 - 8.0 * f64::EPSILON, 1.0, true),
        (-1.0, -1.0 + 8.0 * f64::EPSILON, true),
        (1.0 + 8.0 * f64::EPSILON, 1.0, true),
        (1.0, 1.0 + 9.0 * f64::EPSILON, false),
        (1.0 - 9.0 * f64::EPSILON, 1.0, false),
    ] {
        // A spread so small that any distance but 0 is far.
        let mut r = range_of(50.0, m, 1e-60);
        let g = r.learn(c(5.0), x, 1.0, 1.0);
        assert_eq!(g == 1.0, rounding, "{x:e} {m:e}: {g:e}");
        assert_eq!(r.v < 1e-60, rounding, "{x:e} {m:e}");
        assert!(!rounding || r.m == m, "{x:e} {m:e}: {:e}", r.m);
    }
}

/// A column that moved by rounding alone has no spread, so the ordinary
/// values after it open its range as a column's first values do.
#[test]
fn a_column_of_rounding_alone_has_no_scale() {
    let mut r = FeatureRange::default();
    for i in 0..100 {
        let x = 1.0 + ((i * 7) % 4) as f64 * f64::EPSILON;
        assert_eq!(r.learn(c(5.0), x, 1.0, 1.0), 1.0, "row {i}");
        assert_eq!((r.m, r.v), (1.0, 0.0), "row {i}");
    }
    let capped = (0..300)
        .filter(|&i| r.learn(c(5.0), 1.0 + 1e-3 * quiet(i), 1.0, 1.0) < 1.0)
        .count();
    assert!(capped <= 3, "{capped}");
}

#[test]
fn a_row_of_weight_zero_changes_no_bit() {
    let (mut t, mut r) = (TargetScale::default(), FeatureRange::default());
    for i in 0..30 {
        // As the first row of a stream too, whatever decay comes with it.
        for w in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY] {
            let (t0, r0) = (t, r);
            assert_eq!(t.learn(c(3.0), 1e9, 0.0, w, 0.5), 1.0);
            assert_eq!(r.learn(c(3.0), 1e12, w, 0.5), 1.0);
            assert_eq!((t, r), (t0, r0));
        }
        t.learn(c(3.0), quiet(i), 0.0, 1.0, 0.9);
        r.learn(c(3.0), quiet(i), 1.0, 0.9);
    }
}

/// A missing value ages the sums and teaches nothing: the next row's decay
/// then counts both steps, as one step of the two together.
#[test]
fn a_missing_value_only_ages_the_sums() {
    for missing in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let (mut t, mut r) = (TargetScale::default(), FeatureRange::default());
        assert_eq!(t.learn(c(3.0), missing, 0.0, 1.0, 0.5), 1.0);
        assert_eq!(r.learn(c(3.0), missing, 1.0, 0.5), 1.0);
        assert_eq!((t, r), Default::default());
        for i in 0..20 {
            t.learn(c(3.0), quiet(i), 0.0, 1.0, 1.0);
            r.learn(c(3.0), quiet(i), 1.0, 1.0);
        }
        let (mut t1, mut t2, mut r1) = (t, t, r);
        assert_eq!(t1.learn(c(3.0), missing, 0.0, 1.0, 0.5), 1.0);
        assert_eq!(t2.learn(c(3.0), 0.3, missing, 1.0, 0.5), 1.0);
        assert_eq!(r1.learn(c(3.0), missing, 1.0, 0.5), 1.0);
        assert_eq!(t1, t2);
        assert_eq!((t1.w, t1.q, t1.s), (0.5 * t.w, 0.25 * t.q, t.s));
        assert_eq!((r1.w, r1.q, r1.m, r1.v), (0.5 * r.w, 0.25 * r.q, r.m, r.v));
        assert_eq!(
            t1.learn(c(3.0), 9.0, 0.0, 1.0, 0.5),
            t.learn(c(3.0), 9.0, 0.0, 1.0, 0.25)
        );
        assert_eq!(
            r1.learn(c(3.0), 9.0, 1.0, 0.5),
            r.learn(c(3.0), 9.0, 1.0, 0.25)
        );
        assert_eq!((t1, r1), (t, r));
    }
}

/// Weights at both ends of their range: the rows' own unit moves no factor,
/// and a light row after heavy ones is judged by them.
#[test]
fn weights_from_the_floor_to_the_bound() {
    let run = |unit: f64| -> Vec<f64> {
        let (mut t, mut r) = (TargetScale::default(), FeatureRange::default());
        (0..60)
            .flat_map(|i| {
                let x = if i % 20 == 19 { 1e3 } else { quiet(i) };
                [
                    t.learn(c(3.0), x, 0.0, unit, 0.9),
                    r.learn(c(3.0), x, unit, 0.9),
                ]
            })
            .collect()
    };
    let ones = run(1.0);
    assert!(ones.iter().filter(|&&f| f < 1.0).count() >= 6);
    for unit in [1e-100, 1e100] {
        for (a, b) in run(unit).iter().zip(&ones) {
            assert!((a / b - 1.0).abs() < 1e-12, "{unit:e}: {a:e} {b:e}");
        }
    }
    let (mut t, mut r) = (TargetScale::default(), FeatureRange::default());
    for i in 0..20 {
        t.learn(c(3.0), quiet(i), 0.0, 1e100, 1.0);
        r.learn(c(3.0), quiet(i), 1e100, 1.0);
    }
    let (t0, r0) = (t, r);
    assert!(t.learn(c(3.0), 1e3, 0.0, 1e-100, 1.0) < 1e-4);
    assert!(r.learn(c(3.0), 1e3, 1e-100, 1.0) < 1e-4);
    assert_eq!((t.w, t.s, r.w, r.m, r.v), (t0.w, t0.s, r0.w, r0.m, r0.v));
}

/// A decay that takes `W` to 0, `Q` alone to 0 (`λ² = 1e-400`), or `Q` into
/// the subnormals: no limit on the row back, and its own values from there.
#[test]
fn a_gap_past_the_doubles_leaves_an_open_column() {
    for lam in [0.0, 1e-320, 1e-200, 1e-155] {
        let (mut t, mut r) = (TargetScale::default(), FeatureRange::default());
        for i in 0..20 {
            t.learn(c(3.0), quiet(i), 0.0, 1.0, 1.0);
            r.learn(c(3.0), 1e18 * (2.0 + quiet(i)), 1.0, 1.0);
        }
        assert_eq!(t.learn(c(3.0), 1e6, 0.0, 1.0, lam), 1.0, "{lam:e}");
        assert_eq!(r.learn(c(3.0), 7.0, 1.0, lam), 1.0, "{lam:e}");
        assert_eq!((t.w, t.q, t.s, t.u, t.g), (1.0, 1.0, 1e12, 1e6, 1.0));
        assert_eq!((r.w, r.q, r.m, r.u, r.g), (1.0, 1.0, 7.0, 7.0, 1.0));
        assert!(r.v < 1e-100, "{lam:e}");
        for i in 0..40 {
            t.learn(c(3.0), quiet(i), 0.0, 1.0, 0.5);
            r.learn(c(3.0), 7.0 + quiet(i), 1.0, 0.5);
        }
        assert!(t.learn(c(3.0), 1e6, 0.0, 1.0, 1.0) < 1e-6);
        assert!(r.learn(c(3.0), 1e6, 1.0, 1.0) < 1e-6);
    }
}

/// A decay changes no count, so a gap short of that leaves the limit where it
/// was: the first row back is judged by the rows before the gap.
#[test]
fn a_gap_within_the_doubles_keeps_the_limit() {
    let (mut t, mut r) = (scale_of(100.0, 1.0), range_of(100.0, 0.0, 1.0));
    let (lt, lr) = (t.limit_squared(c(5.0)), r.limit_squared(c(5.0)));
    let ft = t.learn(c(5.0), 1e3, 0.0, 1.0, 2.0_f64.powi(-100));
    let fr = r.learn(c(5.0), 1e3, 1.0, 2.0_f64.powi(-100));
    assert_eq!((ft, fr), (lt / 1e6, lr / 1e6));
    // The history is forgotten: the scale is that row's, at its limit.
    assert!((t.s / lt - 1.0).abs() < 1e-14);
    assert!((r.m / lr.sqrt() - 1.0).abs() < 1e-14);
}

/// A centre far away takes the first row after a gap to its last bit, where
/// `m + a·d` would leave it at a rounding of the old centre.
#[test]
fn a_forgotten_far_centre_becomes_the_row() {
    let mut r = range_of(2.0, 1e18, 1e36);
    assert_eq!(r.learn(c(5.0), 1.0, 1.0, 1e-40), 1.0);
    assert!((r.m - 1.0).abs() < 1e-15, "{:e}", r.m);
}

/// Squares at and past the largest double (about `1.34e154` squared).
#[test]
fn a_square_past_the_largest_double_leaves_every_sum_finite() {
    let finite = |t: &TargetScale, r: &FeatureRange| {
        let all = [t.w, t.q, t.s, t.g, r.w, r.q, r.m, r.v, r.g];
        assert!(all.iter().all(|x| x.is_finite()), "{t:?} {r:?}");
    };
    for far in [1e154, 1.35e154, 1e200, 1e300, f64::MAX] {
        // As the first rows, both signs: nothing is capped, and the scale the
        // squares leave fades until a far row is far again.
        let (mut t, mut r) = (TargetScale::default(), FeatureRange::default());
        for x in [far, -far, 0.5 * far] {
            assert_eq!(t.learn(c(5.0), x, -x, 1.0, 0.5), 1.0);
            assert_eq!(r.learn(c(5.0), x, 1.0, 0.5), 1.0);
            finite(&t, &r);
        }
        assert!(t.s > 1e300 && r.v > 1e300);
        for i in 0..2500 {
            t.learn(c(5.0), quiet(i), 0.0, 1.0, 0.5);
            r.learn(c(5.0), quiet(i), 1.0, 0.5);
            finite(&t, &r);
        }
        assert!(t.s < 1.0 && r.v < 1.0 && r.m.abs() < 1.0, "{t:?} {r:?}");
        // As an outlier: the ratio of the distances, squared.
        let (t0, r0) = (scale_of(20.0, 1.0), range_of(20.0, 0.0, 1.0));
        let (mut t, mut r) = (t0, r0);
        let ft = t.learn(c(5.0), far, 0.0, 1.0, 1.0);
        let fr = r.learn(c(5.0), -far, 1.0, 1.0);
        finite(&t, &r);
        assert!(t.s < 20.0 && r.v < 20.0);
        for (f, l2) in [
            (ft, t0.limit_squared(c(5.0))),
            (fr, r0.limit_squared(c(5.0))),
        ] {
            let want = l2.sqrt() / far;
            assert!((f.sqrt() - want).abs() <= 1e-14 * want + 1e-160, "{f:e}");
            assert!(reduced_weight(1.0, f, 1.0) >= WEIGHT_FLOOR);
        }
    }
    // The factor on the two sides of the largest square agrees.
    let below = factor(1.34e154, square(1.34e154), 1e10);
    let above = factor(1.341e154, square(1.341e154), 1e10);
    assert!(square(1.34e154) < f64::MAX && square(1.341e154) == f64::MAX);
    assert!((above / below - (1.34_f64 / 1.341).powi(2)).abs() < 1e-12);
}

/// Steady rows whose square is the largest double stay there: the weighted
/// mean of two equal numbers can round above both.
#[test]
fn a_scale_at_the_largest_double_never_passes_it() {
    let (mut t, mut r) = (TargetScale::default(), FeatureRange::default());
    for i in 0..300 {
        let (side, w) = (
            if i % 2 == 0 { 1e200 } else { -1e200 },
            1.0 + quiet(i).abs(),
        );
        t.learn(c(5.0), side, 0.0, w, 0.9);
        r.learn(c(5.0), side, w, 0.9);
        assert!(t.s.is_finite() && r.v.is_finite() && r.m.abs() <= 1e200);
    }
}

#[test]
fn a_reduced_weight_is_never_zero() {
    assert_eq!(reduced_weight(8.0, 0.5, 0.25), 1.0);
    assert_eq!(reduced_weight(8.0, 1.0, 1.0), 8.0);
    assert_eq!(reduced_weight(1.0, 1e-300, 1e-300), WEIGHT_FLOOR);
    assert_eq!(reduced_weight(1e100, 0.0, 1.0), WEIGHT_FLOOR);
    assert_eq!(reduced_weight(WEIGHT_FLOOR, 1.0, 1.0), WEIGHT_FLOOR);
    assert_eq!(reduced_weight(0.0, 0.5, 0.5), 0.0);
    // A late row's weight, decayed under the floor before it is handed over,
    // is not raised to it.
    for light in [1e-120, f64::MIN_POSITIVE] {
        assert_eq!(reduced_weight(light, 1.0, 1.0), light);
        assert_eq!(reduced_weight(light, 0.5, 1e-9), light);
    }
}

/// 3% of rows far, by turns, is under `1/c²` = 4% and stays capped; 8% is
/// over it and the range opens until none is.
#[test]
fn far_values_are_capped_while_they_are_rare() {
    let capped = |every: usize| {
        let mut t = TargetScale::default();
        let mut last = 0;
        for i in 0..20_000 {
            let e = if i % every == every - 1 {
                1e3
            } else {
                quiet(i)
            };
            let f = t.learn(c(5.0), e, 0.0, 1.0, 0.5_f64.powf(1.0 / 400.0));
            last += usize::from(i >= 16_000 && f < 1.0);
        }
        last
    };
    assert_eq!(capped(32), 4_000 / 32);
    assert_eq!(capped(12), 0);
}

#[test]
fn a_saved_state_continues_to_the_bit() {
    let (mut t, mut r) = (TargetScale::default(), FeatureRange::default());
    for i in 0..60 {
        let x = if i % 13 == 12 { 1e5 } else { quiet(i) / 3.0 };
        let bytes = rmp_serde::to_vec(&(t, r)).unwrap();
        let (mut t2, mut r2): (TargetScale, FeatureRange) = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!((t2, r2), (t, r));
        let on = |t: &mut TargetScale, r: &mut FeatureRange| {
            (
                t.learn(c(3.0), x, 0.1, 1.5, 0.97),
                r.learn(c(3.0), x, 1.5, 0.97),
            )
        };
        assert_eq!(on(&mut t2, &mut r2), on(&mut t, &mut r));
        assert_eq!((t2, r2), (t, r));
    }
}

/// Rows of an arbitrary stream: values with repeats and wild ones, weights
/// over eight decades, decays from none to a gap.
fn rows() -> impl Strategy<Value = Vec<(f64, f64, f64)>> {
    let value = prop_oneof![
        6 => -3.0..3.0_f64,
        2 => Just(1.0),
        2 => prop_oneof![Just(1e6), Just(-1e6), Just(50.0), Just(1e160)],
    ];
    let weight = prop_oneof![4 => Just(1.0), 1 => 1e-4..1e4_f64];
    let decay = prop_oneof![4 => Just(0.95), 2 => Just(1.0), 1 => 1e-3..1.0_f64];
    prop::collection::vec((value, weight, decay), 1..120)
}

proptest! {
    /// The rows of the memory capped at a limit no smaller than today's hold
    /// at most `1/q²` of its weight, on any stream.
    #[test]
    fn the_capped_share_of_the_memory_is_bounded(rows in rows(), scales in 1.2..6.0_f64) {
        let c = c(scales);
        let mut t = TargetScale::default();
        let mut held: Vec<(f64, f64)> = Vec::new(); // (weight at its age, L²; 0 where whole)
        for (e, w, lam) in rows {
            let mut before = t;
            (before.w, before.q, before.g) = (t.w * lam, t.q * lam * lam, t.g * lam);
            let l2 = before.limit_squared(c);
            let f = t.learn(c, e, 0.0, w, lam);
            held.iter_mut().for_each(|h| h.0 *= lam);
            held.push((w, if f < 1.0 { l2 } else { 0.0 }));
            let now = t.limit_squared(c);
            if now.is_finite() && now > 0.0 {
                let share = held.iter().filter(|h| h.1 >= now).map(|h| h.0).sum::<f64>() / t.w;
                let cut = c.cut_squared(kish(t.w, t.q));
                prop_assert!(share <= (1.0 + 1e-9) / cut, "{share} {cut}");
                prop_assert!(cut > scales * scales);
            }
        }
    }

    /// While the vote holds the column still its candidate has over half the
    /// weight, and a value with over three quarters of it always does.
    #[test]
    fn a_still_column_is_mostly_one_value(rows in rows()) {
        let (mut u, mut g, mut held) = (0.0, 0.0, Vec::<(f64, f64)>::new());
        for (x, w, lam) in rows {
            g *= lam;
            held.iter_mut().for_each(|h| h.1 *= lam);
            vote(&mut u, &mut g, x, w);
            held.push((x, w));
            let total: f64 = held.iter().map(|h| h.1).sum();
            let of = |v: f64| held.iter().filter(|h| h.0 == v).map(|h| h.1).sum::<f64>() / total;
            if still(g, total * (1.0 + 1e-9)) {
                prop_assert!(of(u) > 0.5);
            }
            for &(v, _) in &held {
                if of(v) > 0.75 + 1e-9 {
                    prop_assert!(still(g, total) && u == v);
                }
            }
        }
    }

    /// A column times a power of two gives the same factors to the bit, and
    /// so do weights times one.
    #[test]
    fn units_move_no_factor(rows in rows(), k in -60..60_i32, j in -60..60_i32) {
        let (by, wt) = (2.0_f64.powi(k), 2.0_f64.powi(j));
        let (mut t, mut r) = (TargetScale::default(), FeatureRange::default());
        let (mut t2, mut r2) = (t, r);
        for (x, w, lam) in rows {
            // Inside the squares' range in both units.
            let x = x.clamp(-1e9, 1e9);
            prop_assert_eq!(
                t.learn(c(3.0), x, 0.25, w, lam),
                t2.learn(c(3.0), x * by, 0.25 * by, w * wt, lam)
            );
            prop_assert_eq!(
                r.learn(c(3.0), x, w, lam),
                r2.learn(c(3.0), x * by, w * wt, lam)
            );
        }
        prop_assert_eq!(r.m * by, r2.m);
        prop_assert_eq!(t.s * by * by, t2.s);
    }

    /// What a row adds is bounded: `f e² ≤ L²`, a factor is in `[0, 1]`, and
    /// a feature's centre stays among the values.
    #[test]
    fn a_rows_part_is_bounded(rows in rows()) {
        let (mut t, mut r) = (TargetScale::default(), FeatureRange::default());
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (x, w, lam) in rows {
            let mut before = t;
            (before.w, before.q, before.g) = (t.w * lam, t.q * lam * lam, t.g * lam);
            let l2 = before.limit_squared(c(3.0));
            let f = t.learn(c(3.0), x, 0.0, w, lam);
            prop_assert!((0.0..=1.0).contains(&f));
            // A factor under the least normal double has lost its digits.
            if f >= f64::MIN_POSITIVE {
                prop_assert!(f.sqrt() * x.abs() <= l2.sqrt() * (1.0 + 1e-9));
            }
            let g = r.learn(c(3.0), x, w, lam);
            prop_assert!((0.0..=1.0).contains(&g));
            (lo, hi) = (lo.min(x), hi.max(x));
            let slack = 1e-9 * (hi - lo);
            prop_assert!(r.m >= lo - slack && r.m <= hi + slack);
        }
    }
}
