//! The rule at its thresholds and at the ends of the doubles, and what it
//! guarantees. `tests/test_second_opinion_outlier.py` holds the recursions to
//! exact rationals and the cut to scipy's Student t.

use proptest::prelude::*;

use super::*;

fn c(scales: f64) -> Threshold {
    Threshold::new(scales).unwrap()
}

/// `n` equal rows' scale of mean square `s`, with no majority, a weight of 1
/// before the next row, which then counts for its own.
fn scale_of(n: f64, s: f64) -> TargetScale {
    TargetScale {
        given: 1.0,
        weight: n,
        weight_sq: n,
        scale_sq: s,
        majority: 0.0,
        majority_net: 0.0,
    }
}

/// One feature's ranges, flat, so that a test can hold and set each number.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct One {
    w: f64,
    q: f64,
    m: f64,
    v: f64,
    u: f64,
    g: f64,
}

impl One {
    fn ranges(self) -> FeatureRanges {
        FeatureRanges {
            weight: self.w,
            weight_sq: self.q,
            columns: vec![FeatureRange {
                center: self.m,
                variance: self.v,
                majority: self.u,
                majority_net: self.g,
            }],
        }
    }

    fn of(r: &FeatureRanges, at: usize) -> Self {
        let c = r.columns[at];
        One {
            w: r.weight,
            q: r.weight_sq,
            m: c.center,
            v: c.variance,
            u: c.majority,
            g: c.majority_net,
        }
    }

    fn learn(&mut self, c: Threshold, x: f64, w: f64, lam: f64) -> f64 {
        let mut r = self.ranges();
        let g = r.learn(c, &[x], w, lam);
        *self = Self::of(&r, 0);
        g
    }

    fn limit_squared(&self, c: Threshold) -> f64 {
        let r = self.ranges();
        r.columns[0].limit_squared(r.limit_in_variances(c), r.weight)
    }
}

/// `n` equal rows' range of centre `m` and variance `v`, with no majority.
fn range_of(n: f64, m: f64, v: f64) -> One {
    One {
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

/// Normal values of mean 0 and variance 1, the same on every run.
fn normal(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    let mut uniform = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    move || (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos()
}

/// The share of the factors under 1, and the least.
fn capped(factors: &[f64]) -> (f64, f64) {
    let n = factors.iter().filter(|&&f| f < 1.0).count();
    let least = factors.iter().copied().fold(1.0, f64::min);
    (n as f64 / factors.len() as f64, least)
}

/// 48 bytes a target; 16 a row's features and 32 for each, beside the list.
#[test]
fn the_state_is_six_numbers_a_target_and_four_a_feature() {
    assert_eq!(size_of::<TargetScale>(), 48);
    assert_eq!(size_of::<FeatureRange>(), 32);
    assert_eq!(size_of::<FeatureRanges>(), 16 + size_of::<Vec<u8>>());
}

/// The features of a row share its weight and its count and nothing else:
/// each one's range is the one it has alone, and the row's factor is the
/// least of theirs. A value that is not finite takes the row from them all.
#[test]
fn a_features_range_does_not_depend_on_the_others() {
    const K: usize = 4;
    let mut all = FeatureRanges::new(K);
    let mut alone = [One::default(); K];
    let (mut z, mut low) = (normal(3), 0);
    for i in 0..400 {
        let mut xs = [z(), 1e6 + z(), f64::from(u8::from(i % 9 == 0)), 7.0];
        if i % 37 == 30 {
            xs[i % 2] = -1e9;
        }
        let missing = i % 23 == 11;
        if missing {
            xs[i % K] = [f64::NAN, f64::INFINITY][i % 2];
        }
        let (w, lam) = ([1.0, 0.0, 3.5][i % 3], [1.0, 0.97, 0.6][i % 7 % 3]);
        let got = all.learn(c(3.0), &xs, w, lam);
        let mut least = 1.0_f64;
        for (r, x) in alone.iter_mut().zip(xs) {
            least = least.min(r.learn(c(3.0), if missing { f64::NAN } else { x }, w, lam));
        }
        assert_eq!(got, least, "row {i}");
        for (j, r) in alone.iter().enumerate() {
            assert_eq!(One::of(&all, j), *r, "row {i}, feature {j}");
        }
        low += usize::from(got < 1.0);
    }
    assert!(low >= 5, "{low}");
    assert_eq!(all.features(), K);
    all.restart();
    assert_eq!(all, FeatureRanges::new(K));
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

/// Rows of weights 1, 3 and 2 and residuals 1, 2 and 4, with no decay and
/// then a halving. The first counts for nothing, the second for `3·1`, the
/// third for `2·(4/2)`: `S = (1.5·4 + 4·16)/5.5`.
#[test]
fn a_targets_first_rows_by_hand() {
    let mut t = TargetScale::default();
    assert_eq!(t.learn(c(5.0), 1.0, 0.0, 1.0, 1.0), 1.0);
    let first = TargetScale {
        given: 1.0,
        ..TargetScale::default()
    };
    assert_eq!(t, first);
    assert_eq!(t.learn(c(5.0), 5.0, 3.0, 3.0, 1.0), 1.0);
    let second = TargetScale {
        given: 4.0,
        weight: 3.0,
        weight_sq: 9.0,
        scale_sq: 4.0,
        majority: 5.0,
        majority_net: 3.0,
    };
    assert_eq!(t, second);
    assert_eq!(t.learn(c(5.0), 7.0, 3.0, 2.0, 0.5), 1.0);
    let third = TargetScale {
        given: 4.0,
        weight: 5.5,
        weight_sq: 18.25,
        scale_sq: t.scale_sq,
        majority: 7.0,
        majority_net: 2.5,
    };
    assert_eq!(t, third);
    assert!((t.scale_sq - 70.0 / 5.5).abs() < 1e-14 * t.scale_sq);
}

/// A row the model learned without a prediction of it is one the next
/// residual rests on; a row without the target is not.
#[test]
fn the_rows_before_the_first_prediction_count() {
    let mut t = TargetScale::default();
    for i in 0..4 {
        assert_eq!(t.learn(c(3.0), quiet(i), f64::NAN, 2.0, 0.5), 1.0);
        assert_eq!(t.learn(c(3.0), f64::NAN, 0.0, 9.0, 1.0), 1.0);
    }
    assert_eq!((t.given, t.weight), (3.75, 0.0));
    t.learn(c(3.0), 1.0, 0.0, 3.0, 0.5);
    assert_eq!((t.given, t.weight), (4.875, 3.0 * 1.875));
}

/// Values 1 and 5 of weights 1 and 3: mean 4, variance 3. Then a halving and
/// an 8: mean 16/3, variance `(2·3 + 2·(4/3)² + (8/3)²)/3 = 50/9`.
#[test]
fn a_features_first_rows_by_hand() {
    let mut f = One::default();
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
    assert!((after.scale_sq - (36.0 + l2) / 10.0).abs() < 1e-13 * after.scale_sq);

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

/// The `S` (or `v`) at which `limit` reads exactly `at`, searched over the
/// doubles about the quotient; the row count is moved until one exists.
fn at_limit(at: f64, limit: impl Fn(f64, f64) -> f64) -> (f64, f64) {
    for n in 5..60 {
        let n = f64::from(n);
        let mut s = at / limit(n, 1.0);
        for _ in 0..4 {
            s = s.next_down();
        }
        for _ in 0..9 {
            if limit(n, s) == at {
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
    let (n, s) = at_limit(1.0, |n, s| scale_of(n, s).limit_squared(c(5.0)));
    let t = scale_of(n, s);
    assert_eq!({ t }.learn(c(5.0), 1.0, 0.0, 1.0, 1.0), 1.0);
    assert_eq!(
        { t }.learn(c(5.0), past, 0.0, 1.0, 1.0),
        1.0 / (past * past)
    );

    let (n, v) = at_limit(1.0, |n, v| range_of(n, 0.0, v).limit_squared(c(5.0)));
    let r = range_of(n, 0.0, v);
    assert_eq!({ r }.learn(c(5.0), -1.0, 1.0, 1.0), 1.0);
    assert_eq!({ r }.learn(c(5.0), -past, 1.0, 1.0), 1.0 / (past * past));
}

/// A square past the largest double is read as that double, so it is at a
/// squared limit of that size and not past it: the row is whole, though its
/// distance is nearly 1e46 times the limit's root.
#[test]
fn a_square_past_the_doubles_is_not_past_a_limit_at_their_end() {
    let (n, s) = at_limit(f64::MAX, |n, s| scale_of(n, s).limit_squared(c(5.0)));
    assert_eq!({ scale_of(n, s) }.learn(c(5.0), 1e200, 0.0, 1.0, 1.0), 1.0);
    let (n, v) = at_limit(f64::MAX, |n, v| range_of(n, 0.0, v).limit_squared(c(5.0)));
    let mut r = range_of(n, 0.0, v);
    assert_eq!(r.learn(c(5.0), 1e200, 1.0, 1.0), 1.0);
    assert!((r.m / (1e200 / (n + 1.0)) - 1.0).abs() < 1e-14, "{:e}", r.m);
}

#[test]
fn no_limit_before_there_is_a_scale() {
    let none = f64::INFINITY;
    assert_eq!(TargetScale::default().limit_squared(c(3.0)), none);
    assert_eq!(One::default().limit_squared(c(3.0)), none);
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
    (t.majority_net, r.g) = (4.0, 4.0);
    assert!(t.limit_squared(c(3.0)).is_finite());
    assert!(r.limit_squared(c(3.0)).is_finite());
    (t.majority_net, r.g) = (4.0_f64.next_up(), 4.0_f64.next_up());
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
    let (mut t, mut r) = (TargetScale::default(), One::default());
    for i in 0..500 {
        let x = f64::from(u8::from(i % 10 == 9));
        assert_eq!(r.learn(c(1.5), x, 1.0, 0.99), 1.0, "row {i}");
        let y = x * (3.0 + quiet(i));
        assert_eq!(t.learn(c(1.5), y, 0.1, 1.0, 0.99), 1.0, "row {i}");
    }
}

/// A residual of 8ε of the larger operand is never far and one of 9ε is, and
/// the scale takes either.
#[test]
fn a_residual_within_the_rounding_is_never_far() {
    for (y, p, near) in [
        (1.0, 1.0 + 7.0 * f64::EPSILON, true),
        (1.0 - 8.0 * f64::EPSILON, 1.0, true),
        (-1.0, -1.0 + 8.0 * f64::EPSILON, true),
        (1.0 + 8.0 * f64::EPSILON, 1.0, true),
        (1.0, 1.0 + 9.0 * f64::EPSILON, false),
        (1.0 - 9.0 * f64::EPSILON, 1.0, false),
    ] {
        // A scale so small that any residual but 0 is past the limit.
        let mut t = scale_of(50.0, 1e-60);
        let l2 = t.limit_squared(c(5.0));
        let f = t.learn(c(5.0), y, p, 1.0, 1.0);
        assert_eq!(f == 1.0, near, "{y:e} {p:e}: {f:e}");
        let added = if near { (y - p) * (y - p) } else { l2 };
        let want = (50.0 * 1e-60 + added) / 51.0;
        assert!((t.scale_sq / want - 1.0).abs() < 1e-14, "{y:e} {p:e}");
    }
}

/// And so with a value that far from its centre, which moves toward it.
#[test]
fn a_distance_within_the_rounding_is_never_far() {
    for (x, m, near) in [
        (1.0, 1.0 + 7.0 * f64::EPSILON, true),
        (1.0 - 8.0 * f64::EPSILON, 1.0, true),
        (-1.0, -1.0 + 8.0 * f64::EPSILON, true),
        (1.0 + 8.0 * f64::EPSILON, 1.0, true),
        (1.0, 1.0 + 9.0 * f64::EPSILON, false),
        (1.0 - 9.0 * f64::EPSILON, 1.0, false),
    ] {
        let mut r = range_of(4.0, m, 1e-60);
        let l2 = r.limit_squared(c(5.0));
        let g = r.learn(c(5.0), x, 1.0, 1.0);
        assert_eq!(g == 1.0, near, "{x:e} {m:e}: {g:e}");
        let d = x - m;
        let added = if near { d * d } else { l2 };
        let want = 0.8 * (1e-60 + 0.2 * added);
        assert!((r.v / want - 1.0).abs() < 1e-14, "{x:e} {m:e}");
        assert_eq!(r.m, if near { m + 0.2 * d } else { m }, "{x:e} {m:e}");
        assert!(!near || r.m != m);
    }
}

/// A value within 8ε of the candidate is the candidate and one 9ε from it is
/// not; about 0 no other value is that close.
#[test]
fn the_vote_reads_values_within_the_rounding_as_one() {
    let cast = |u: f64, x: f64| {
        let (mut to, mut g) = (u, 2.0);
        vote(&mut to, &mut g, x, 1.0);
        assert_eq!(to, u, "the candidate stands");
        g
    };
    for u in [1.0, -3.0e9, 1e-300] {
        // Within a step of the edge: the products round.
        for k in [7.0, -7.0] {
            assert_eq!(cast(u, u * (1.0 + k * f64::EPSILON)), 3.0, "{u:e} {k}");
        }
        for k in [10.0, -10.0] {
            assert_eq!(cast(u, u * (1.0 + k * f64::EPSILON)), 1.0, "{u:e} {k}");
        }
    }
    assert_eq!(cast(1.0, 1.0 + 8.0 * f64::EPSILON), 3.0);
    assert_eq!(cast(1.0, 1.0 + 9.0 * f64::EPSILON), 1.0);
    assert_eq!(cast(0.0, 0.0), 3.0);
    for x in [f64::MIN_POSITIVE, -1e-200, 1.0] {
        assert_eq!(cast(0.0, x), 1.0, "{x:e}");
    }
}

/// The factors of `after` normal values of spread `sd` about `level`, once a
/// column has held `before(i)` for `n` rows.
fn once_it_moves(
    (n, after): (usize, usize),
    lam: f64,
    before: impl Fn(usize) -> f64,
    (level, sd): (f64, f64),
) -> Vec<f64> {
    let mut r = One::default();
    for i in 0..n {
        assert_eq!(r.learn(c(5.0), before(i), 1.0, lam), 1.0, "row {i}");
    }
    let mut z = normal(976);
    (0..after)
        .map(|_| r.learn(c(5.0), level + sd * z(), 1.0, lam))
        .collect()
}

/// A column constant to its rounding, or exactly, and then of a real spread:
/// the vote holds the range open until the values that moved have a scale.
#[test]
fn a_column_that_starts_to_move_is_not_capped() {
    let decayed = 0.5_f64.powf(1.0 / 300.0);
    for level in [1.0, -3.0e9] {
        for (n, after, lam) in [
            (100, 300, 1.0),
            (10_000, 3_000, 1.0),
            (2_000, 1_000, decayed),
        ] {
            for (what, steps, every) in [("jitter", 4, 1), ("constant", 1, 1), ("pair", 2, 4)] {
                let before =
                    |i: usize| level * (1.0 + ((i * 7) % steps * every) as f64 * f64::EPSILON);
                let to = (level, 1e-3 * level.abs());
                let (share, least) = capped(&once_it_moves((n, after), lam, before, to));
                assert!(
                    share <= 0.005 && least > 0.5,
                    "{what} at {level:e} for {n} rows: {share} capped, {least:e}"
                );
            }
        }
    }
}

/// The edge of that: a jitter wider than 8ε is values that differ, so its
/// scale is believed, and most rows are capped once the column moves.
#[test]
fn a_jitter_past_the_rounding_is_a_spread() {
    let before = |i: usize| 1.0 + ((i * 7) % 13) as f64 * f64::EPSILON;
    let (share, _) = capped(&once_it_moves((10_000, 1_000), 1.0, before, (1.0, 1e-3)));
    assert!(share > 0.5, "{share}");
}

/// A real spread of a few rounding steps is a spread: normal values are not
/// capped however near `8ε|x|` it is, nor integers whose doubles are 2 apart.
#[test]
fn a_spread_of_a_few_rounding_steps_is_kept() {
    let run = |level: f64, sd: f64, half_life: f64| {
        let (mut r, mut z) = (One::default(), normal(17));
        let lam = 0.5_f64.powf(1.0 / half_life);
        let all: Vec<f64> = (0..20_000)
            .map(|_| r.learn(c(5.0), level + sd * z(), 1.0, lam))
            .collect();
        capped(&all)
    };
    let step = 8.0 * f64::EPSILON * 1e9;
    for half_life in [20.0, 200.0, f64::INFINITY] {
        for by in [0.3, 0.4, 0.45, 0.5, 1.0, 8.0] {
            let (share, least) = run(1e9, by * step, half_life);
            assert!(
                share <= 1e-3 && least > 0.5,
                "{by} at {half_life}: {share} capped, {least:e}"
            );
        }
        let (share, least) = run(1e16, 10.0, half_life);
        assert!(
            share <= 1e-3 && least > 0.5,
            "integers at {half_life}: {share}"
        );
    }
}

/// A model that predicts its target to the rounding: the residuals of 0 to
/// 12ε that are left cap nothing.
#[test]
fn an_exact_fit_has_nothing_to_cap() {
    let (mut t, mut z) = (TargetScale::default(), normal(5));
    let all: Vec<f64> = (0..20_000)
        .map(|_| {
            let y = 50.0 + z();
            let p = y * (1.0 + (4.0 * z()).round() * f64::EPSILON);
            t.learn(c(5.0), y, p, 1.0, 0.5_f64.powf(1.0 / 200.0))
        })
        .collect();
    let (share, least) = capped(&all);
    assert!(share <= 1e-3 && least > 0.5, "{share} capped, {least:e}");
}

#[test]
fn a_row_of_weight_zero_changes_no_bit() {
    let (mut t, mut r) = (TargetScale::default(), One::default());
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
        let (mut t, mut r) = (TargetScale::default(), One::default());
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
        // A target that is there is learned, with a prediction or without.
        assert_eq!((t1.given, t2.given), (10.0, 11.0));
        t2.given = t1.given;
        assert_eq!(t1, t2);
        assert_eq!(
            (t1.weight, t1.weight_sq, t1.scale_sq),
            (0.5 * t.weight, 0.25 * t.weight_sq, t.scale_sq)
        );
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

/// The vote ages over such a row as the weight does, so the share its
/// candidate holds, and with it whether the column is still, stays as it was:
/// 4 of 8 is half and has a limit, 5 of 8 is over it and has none.
#[test]
fn a_missing_value_ages_the_vote_with_the_weight() {
    for (net, is_still) in [(4.0, false), (5.0, true)] {
        let (mut t, mut r) = (scale_of(8.0, 1.0), range_of(8.0, 0.0, 1.0));
        (t.majority_net, r.g) = (net, net);
        let (lt, lr) = (t.limit_squared(c(3.0)), r.limit_squared(c(3.0)));
        assert_eq!((lt.is_infinite(), lr.is_infinite()), (is_still, is_still));
        t.learn(c(3.0), f64::NAN, 0.0, 1.0, 0.5);
        r.learn(c(3.0), f64::NAN, 1.0, 0.5);
        assert_eq!((t.majority_net, r.g), (0.5 * net, 0.5 * net));
        assert_eq!((t.weight, r.w), (4.0, 4.0));
        assert_eq!((t.limit_squared(c(3.0)), r.limit_squared(c(3.0))), (lt, lr));
    }
}

/// Kish's count `W²/Q` up to the ends of the normal doubles, and 0 past them:
/// at `Q` the least of them and just under it, and at `W²` the largest square
/// under their end, which `W = 2^512` less a step has, and past it.
#[test]
fn a_count_is_read_from_normal_doubles_alone() {
    let least = f64::MIN_POSITIVE;
    assert_eq!(kish(2.0_f64.powi(-510), least), 4.0);
    assert_eq!(kish(2.0_f64.powi(-510), least.next_down()), 0.0);
    let top = 2.0_f64.powi(512);
    assert_eq!(kish(top.next_down(), 2.0_f64.powi(1020)).round(), 16.0);
    for w in [top, 1e200, f64::MAX] {
        assert_eq!(kish(w, 2.0_f64.powi(1020)), 0.0, "{w:e}");
    }
}

/// Weights at both ends of their range: the rows' own unit moves no factor,
/// and a light row after heavy ones is judged by them. A target's sums hold
/// the squares of a weight squared, so its own ends are nearer.
#[test]
fn weights_from_the_floor_to_the_bound() {
    let wild = |i: usize| if i % 20 == 19 { 1e3 } else { quiet(i) };
    let target = |unit: f64| -> Vec<f64> {
        let mut t = TargetScale::default();
        (0..60)
            .map(|i| t.learn(c(3.0), wild(i), 0.0, unit, 0.9))
            .collect()
    };
    let feature = |unit: f64| -> Vec<f64> {
        let mut r = One::default();
        (0..60)
            .map(|i| r.learn(c(3.0), wild(i), unit, 0.9))
            .collect()
    };
    let same = |a: Vec<f64>, b: Vec<f64>| {
        assert!(b.iter().filter(|&&f| f < 1.0).count() >= 3);
        for (a, b) in a.iter().zip(&b) {
            assert!((a / b - 1.0).abs() < 1e-12, "{a:e} {b:e}");
        }
    };
    for unit in [1e-100, 1e100] {
        same(feature(unit), feature(1.0));
        assert!(target(unit).iter().all(|&f| f == 1.0));
    }
    for unit in [1e-76, 1e75] {
        same(target(unit), target(1.0));
    }
    let (mut t, mut r) = (TargetScale::default(), One::default());
    for i in 0..20 {
        t.learn(c(3.0), quiet(i), 0.0, 1e70, 1.0);
        r.learn(c(3.0), quiet(i), 1e100, 1.0);
    }
    let (t0, r0) = (t, r);
    assert!(t.learn(c(3.0), 1e3, 0.0, 1e-100, 1.0) < 1e-4);
    assert!(r.learn(c(3.0), 1e3, 1e-100, 1.0) < 1e-4);
    assert_eq!(
        (t.weight, t.scale_sq, r.w, r.m, r.v),
        (t0.weight, t0.scale_sq, r0.w, r0.m, r0.v)
    );
}

/// A decay that takes `W` to 0, `Q` alone to 0 (`λ² = 1e-400`), or `Q` into
/// the subnormals: no limit on the row back, and the rows' own from there.
#[test]
fn a_gap_past_the_doubles_leaves_an_open_column() {
    for lam in [0.0, 1e-320, 1e-200, 1e-157] {
        let (mut t, mut r) = (TargetScale::default(), One::default());
        for i in 0..20 {
            t.learn(c(3.0), quiet(i), 0.0, 1.0, 1.0);
            r.learn(c(3.0), 1e18 * (2.0 + quiet(i)), 1.0, 1.0);
        }
        assert_eq!(t.learn(c(3.0), 1e6, 0.0, 1.0, lam), 1.0, "{lam:e}");
        assert_eq!(r.learn(c(3.0), 7.0, 1.0, lam), 1.0, "{lam:e}");
        assert_eq!(t.limit_squared(c(3.0)), f64::INFINITY, "{lam:e}");
        assert!((t.given - 1.0).abs() < 1e-100);
        assert_eq!((r.w, r.q, r.m, r.u, r.g), (1.0, 1.0, 7.0, 7.0, 1.0));
        assert!(r.v < 1e-100, "{lam:e}");
        assert_eq!(t.learn(c(3.0), 1e6, 0.0, 1.0, 1.0), 1.0, "{lam:e}");
        assert_eq!(
            (
                t.weight,
                t.weight_sq,
                t.scale_sq,
                t.majority,
                t.majority_net
            ),
            (1.0, 1.0, 1e12, 1e6, 1.0)
        );
        for i in 0..40 {
            t.learn(c(3.0), quiet(i), 0.0, 1.0, 0.5);
            r.learn(c(3.0), 7.0 + quiet(i), 1.0, 0.5);
        }
        assert!(t.learn(c(3.0), 1e6, 0.0, 1.0, 1.0) < 1e-6);
        assert!(r.learn(c(3.0), 1e6, 1.0, 1.0) < 1e-6);
    }
}

/// A decay changes no count, so a gap short of that leaves the limit where it
/// was: the first row back is judged by the rows before the gap. A target's
/// adds its share to their scale and a feature's replaces their range.
#[test]
fn a_gap_within_the_doubles_keeps_the_limit() {
    let (mut t, mut r) = (scale_of(100.0, 1.0), range_of(100.0, 0.0, 1.0));
    let (lt, lr) = (t.limit_squared(c(5.0)), r.limit_squared(c(5.0)));
    let ft = t.learn(c(5.0), 1e3, 0.0, 1.0, 2.0_f64.powi(-100));
    let fr = r.learn(c(5.0), 1e3, 1.0, 2.0_f64.powi(-100));
    assert_eq!((ft, fr), (lt / 1e6, lr / 1e6));
    assert!((t.scale_sq / ((100.0 + lt) / 101.0) - 1.0).abs() < 1e-14);
    assert!((r.m / lr.sqrt() - 1.0).abs() < 1e-14);
}

/// One step of the clock and the same step in two, a row without the target
/// between them, leave one state.
#[test]
fn a_step_in_parts_is_the_step() {
    let mut whole = TargetScale::default();
    for i in 0..30 {
        whole.learn(c(3.0), quiet(i), 0.0, 1.0, 0.5);
    }
    let mut parts = whole;
    parts.learn(c(3.0), f64::NAN, 0.0, 1.0, 2.0_f64.powi(-20));
    let (a, b) = (0.7, 0.1);
    assert_eq!(
        parts.learn(c(3.0), a, b, 1.0, 2.0_f64.powi(-9)),
        whole.learn(c(3.0), a, b, 1.0, 2.0_f64.powi(-29))
    );
    assert_eq!(parts, whole);
}

/// `Q λ²` of heavy rows is an ordinary double where `λ²` alone is not: the
/// count is still 20 there.
#[test]
fn a_decay_whose_square_is_under_the_doubles_keeps_the_count() {
    for lam in [2.4e-162, 2.0e-162, 1.5e-162, 1e-170] {
        let (mut w, mut q) = (20.0 * 1e50, 20.0 * 1e100);
        age(&mut w, &mut q, lam);
        let n = kish(w, q);
        assert!((n - 20.0).abs() < 1e-12, "{lam:e}: {n}");
    }
}

/// After a gap that leaves a millionth of the memory the first row back meets
/// the whole of the old limit, neither wider nor narrower, whatever the gap;
/// the next meets nearly that, the one after it none, as the row before holds
/// the memory, and the ones after it a limit that narrows as they fill it.
#[test]
fn the_first_row_after_a_gap_is_judged_as_the_last_before_it() {
    let mut old = TargetScale::default();
    let mut z = normal(11);
    for _ in 0..500 {
        old.learn(c(5.0), z(), 0.0, 1.0, 0.99);
    }
    let l2 = old.limit_squared(c(5.0));
    for gap in [0.5, 1e-3, 1e-12] {
        for (e, far) in [(0.999, false), (1.001, true)] {
            let f = { old }.learn(c(5.0), e * l2.sqrt(), 0.0, 1.0, gap);
            assert_eq!(f < 1.0, far, "{gap:e} {e}");
        }
    }
    let mut back = old;
    back.learn(c(5.0), 1.0, 0.0, 1.0, 1e-6);
    assert!((back.limit_squared(c(5.0)) / l2 - 1.0).abs() < 0.05);
    back.learn(c(5.0), 1.1, 0.0, 1.0, 0.99);
    assert_eq!(back.limit_squared(c(5.0)), f64::INFINITY);
    let mut limits = Vec::new();
    for _ in 0..200 {
        back.learn(c(5.0), z(), 0.0, 1.0, 0.99);
        limits.push(back.limit_squared(c(5.0)));
    }
    assert!(limits[3] > 4.0 * l2, "{:e} {l2:e}", limits[3]);
    assert!(limits[199] < 1.5 * l2);
}

/// A centre far away takes the first row after a gap to its last bit, where
/// `m + a·d` would leave it at a rounding of the old centre.
#[test]
fn a_forgotten_far_centre_becomes_the_row() {
    let mut r = range_of(2.0, 1e18, 1e36);
    assert_eq!(r.learn(c(5.0), 1.0, 1.0, 1e-40), 1.0);
    assert!((r.m - 1.0).abs() < 1e-15, "{:e}", r.m);
}

/// On both sides of the share the centre changes form at, `2^-52`: a centre of
/// `2^60`, whose doubles are 256 apart, and a row at 1. Under it the centre is
/// the weighted mean, `1 + (2^60 − 1)/(2^52 + 1)`; at it, `m + a·d`, which has
/// that mean's 257 to a rounding of the old centre.
#[test]
fn a_far_centre_changes_form_under_a_rounding_of_the_rows_share() {
    let (m, step) = (2.0_f64.powi(60), 2.0_f64.powi(52));
    for (w, want) in [(step, 257.0), (step - 1.0, 256.0)] {
        let mut r = range_of(1.0, m, 0.0);
        assert_eq!(r.learn(c(5.0), 1.0, w, 1.0), 1.0);
        assert!((r.m - want).abs() < 1e-12, "{w:e}: {:e}", r.m);
    }
}

/// Squares at and past the largest double (about `1.34e154` squared).
#[test]
fn a_square_past_the_largest_double_leaves_every_sum_finite() {
    let finite = |t: &TargetScale, r: &One| {
        let all = [
            t.weight,
            t.weight_sq,
            t.scale_sq,
            t.majority_net,
            r.w,
            r.q,
            r.m,
            r.v,
            r.g,
        ];
        assert!(all.iter().all(|x| x.is_finite()), "{t:?} {r:?}");
    };
    for far in [1e154, 1.35e154, 1e200, 1e300, f64::MAX] {
        // As the first rows, both signs: nothing is capped, and the scale the
        // squares leave fades until a far row is far again.
        let (mut t, mut r) = (TargetScale::default(), One::default());
        for x in [far, -far, 0.5 * far] {
            assert_eq!(t.learn(c(5.0), x, -x, 1.0, 0.5), 1.0);
            assert_eq!(r.learn(c(5.0), x, 1.0, 0.5), 1.0);
            finite(&t, &r);
        }
        assert!(t.scale_sq > 1e300 && r.v > 1e300);
        for i in 0..2500 {
            t.learn(c(5.0), quiet(i), 0.0, 1.0, 0.5);
            r.learn(c(5.0), quiet(i), 1.0, 0.5);
            finite(&t, &r);
        }
        assert!(
            t.scale_sq < 1.0 && r.v < 1.0 && r.m.abs() < 1.0,
            "{t:?} {r:?}"
        );
        // As an outlier: the ratio of the distances, squared.
        let (t0, r0) = (scale_of(20.0, 1.0), range_of(20.0, 0.0, 1.0));
        let (mut t, mut r) = (t0, r0);
        let ft = t.learn(c(5.0), far, 0.0, 1.0, 1.0);
        let fr = r.learn(c(5.0), -far, 1.0, 1.0);
        finite(&t, &r);
        assert!(t.scale_sq < 20.0 && r.v < 20.0);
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
    let (mut t, mut r) = (TargetScale::default(), One::default());
    for i in 0..300 {
        let (side, w) = (
            if i % 2 == 0 { 1e200 } else { -1e200 },
            1.0 + quiet(i).abs(),
        );
        t.learn(c(5.0), side, 0.0, w, 0.9);
        r.learn(c(5.0), side, w, 0.9);
        assert!(t.scale_sq.is_finite() && r.v.is_finite() && r.m.abs() <= 1e200);
    }
}

#[test]
fn a_reduced_weight_is_never_zero() {
    assert_eq!(reduced_weight(8.0, 0.5, 0.25), 1.0);
    assert_eq!(reduced_weight(8.0, 1.0, 1.0), 8.0);
    assert_eq!(reduced_weight(1.0, 1e-300, 1e-300), WEIGHT_FLOOR);
    assert_eq!(reduced_weight(1e100, 0.0, 1.0), WEIGHT_FLOOR);
    assert_eq!(reduced_weight(WEIGHT_FLOOR, 1.0, 1.0), WEIGHT_FLOOR);
    // What teaches nothing is handed back.
    for w in [0.0, -1.0, f64::INFINITY] {
        assert_eq!(reduced_weight(w, 0.5, 0.5), w);
    }
    assert!(reduced_weight(f64::NAN, 0.5, 0.5).is_nan());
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

/// A saved state read back is told from a damaged one by its numbers: a sum
/// below 0 and any number that is not finite are none a scale or a range can
/// hold, and a centre or a candidate below 0 is one.
#[test]
fn a_loaded_state_is_valid_unless_a_number_is_none_it_can_hold() {
    let (mut t, mut r) = (TargetScale::default(), FeatureRanges::new(2));
    for i in 0..20 {
        t.learn(c(3.0), quiet(i) - 5.0, 0.0, 1.5, 0.9);
        r.learn(c(3.0), &[quiet(i), quiet(i) - 5.0], 1.5, 0.9);
    }
    let held = |t: &TargetScale| {
        let bytes = rmp_serde::to_vec(t).unwrap();
        rmp_serde::from_slice::<TargetScale>(&bytes)
            .unwrap()
            .is_valid()
    };
    let ranges = |r: &FeatureRanges| {
        let bytes = rmp_serde::to_vec(r).unwrap();
        rmp_serde::from_slice::<FeatureRanges>(&bytes)
            .unwrap()
            .is_valid()
    };
    assert!(t.majority < 0.0 && held(&t) && held(&TargetScale::default()));
    assert!(r.columns[1].center < 0.0 && r.columns[1].majority < 0.0 && ranges(&r));
    assert!(ranges(&FeatureRanges::new(0)));
    let sums: [fn(&mut TargetScale) -> &mut f64; 5] = [
        |t| &mut t.given,
        |t| &mut t.weight,
        |t| &mut t.weight_sq,
        |t| &mut t.scale_sq,
        |t| &mut t.majority_net,
    ];
    let shared: [fn(&mut FeatureRanges) -> &mut f64; 4] = [
        |r| &mut r.weight,
        |r| &mut r.weight_sq,
        |r| &mut r.columns[1].variance,
        |r| &mut r.columns[1].majority_net,
    ];
    let signed: [fn(&mut FeatureRanges) -> &mut f64; 2] =
        [|r| &mut r.columns[1].center, |r| &mut r.columns[1].majority];
    for bad in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (i, at) in sums.iter().enumerate() {
            let mut t = t;
            *at(&mut t) = bad;
            assert!(!held(&t), "a target's sum {i}: {bad}");
        }
        for (i, at) in shared.iter().enumerate() {
            let mut r = r.clone();
            *at(&mut r) = bad;
            assert!(!ranges(&r), "a range's sum {i}: {bad}");
        }
        let mut t = t;
        t.majority = bad;
        assert_eq!(held(&t), bad == -1.0, "a target's candidate: {bad}");
        for (i, at) in signed.iter().enumerate() {
            let mut r = r.clone();
            *at(&mut r) = bad;
            assert_eq!(ranges(&r), bad == -1.0, "a range's {i}: {bad}");
        }
    }
}

#[test]
fn a_saved_state_continues_to_the_bit() {
    let (mut t, mut r) = (TargetScale::default(), One::default());
    for i in 0..60 {
        let x = if i % 13 == 12 { 1e5 } else { quiet(i) / 3.0 };
        let bytes = rmp_serde::to_vec(&(t, r)).unwrap();
        let (mut t2, mut r2): (TargetScale, One) = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!((t2, r2), (t, r));
        let on = |t: &mut TargetScale, r: &mut One| {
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
        let mut held: Vec<(f64, f64)> = Vec::new(); // (ω at its age, L²; 0 where whole)
        let mut given = 0.0;
        for (e, w, lam) in rows {
            let mut before = t;
            (before.weight, before.weight_sq, before.majority_net) = (t.weight * lam, t.weight_sq * lam * lam, t.majority_net * lam);
            let l2 = before.limit_squared(c);
            let f = t.learn(c, e, 0.0, w, lam);
            held.iter_mut().for_each(|h| h.0 *= lam);
            held.push((w * given * lam, if f < 1.0 { l2 } else { 0.0 }));
            given = given * lam + w;
            let now = t.limit_squared(c);
            if now.is_finite() && now > 0.0 {
                let share = held.iter().filter(|h| h.1 >= now).map(|h| h.0).sum::<f64>() / t.weight;
                let cut = c.cut_squared(kish(t.weight, t.weight_sq));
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
        let (mut t, mut r) = (TargetScale::default(), One::default());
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
        prop_assert_eq!(t.scale_sq * by * by, t2.scale_sq);
    }

    /// What a row adds is bounded: `f e² ≤ L²`, a factor is in `[0, 1]`, and
    /// a feature's centre stays among the values.
    #[test]
    fn a_rows_part_is_bounded(rows in rows()) {
        let (mut t, mut r) = (TargetScale::default(), One::default());
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for (x, w, lam) in rows {
            let mut before = t;
            (before.weight, before.weight_sq, before.majority_net) = (t.weight * lam, t.weight_sq * lam * lam, t.majority_net * lam);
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
