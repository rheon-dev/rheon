//! What a leaf keeps through its own step, on its private parts.

use super::*;

fn params(loss: SgtLoss, delta: f64) -> SgtTreeParams {
    SgtTreeParams {
        n_features: 1,
        delta,
        grace_period: 200.0,
        init_pred: Some(0.0),
        loss,
        max_depth: DEFAULT_MAX_DEPTH,
        lambda_value: 0.1,
        gamma: 1.0,
        radius: Some(1.0),
        std_prop: 0.25,
        max_bins: 8,
    }
}

/// `(gradient, Hessian, weight)`, no two alike.
fn rows(shift: f64) -> Vec<(f64, f64, f64)> {
    (0..60)
        .map(|i| {
            let t = f64::from(i);
            let h = 0.05 + 0.2 * (0.7 * t).cos().powi(2);
            (shift + (1.3 * t).sin(), h, 0.2 + (2.1 * t).sin().powi(2))
        })
        .collect()
}

fn of<M: BinStats>(rows: &[(f64, f64, f64)]) -> M {
    let mut s = M::default();
    for &(g, h, w) in rows {
        s.take(g, h, w);
    }
    s
}

fn close(a: GradHessStats, b: GradHessStats, tol: f64) {
    for (x, y) in [
        (a.n, b.n),
        (a.w2, b.w2),
        (a.g_mean, b.g_mean),
        (a.h_mean, b.h_mean),
        (a.g_mean2, b.g_mean2),
        (a.h_mean2, b.h_mean2),
        (a.g_var2, b.g_var2),
        (a.h_var2, b.h_var2),
        (a.gh_cov2, b.gh_cov2),
    ] {
        assert!((x - y).abs() <= tol, "{a:?}\n{b:?}");
    }
}

/// The two agree to `ulps` last places of the larger value, in every field.
fn within_ulps(a: GradHessStats, b: GradHessStats, ulps: f64) {
    let apart = |x: f64, y: f64| {
        let top = x.abs().max(y.abs());
        (x - y).abs() / (top.next_up() - top)
    };
    let worst = [
        ("n", apart(a.n, b.n)),
        ("w2", apart(a.w2, b.w2)),
        ("g_mean", apart(a.g_mean, b.g_mean)),
        ("h_mean", apart(a.h_mean, b.h_mean)),
        ("g_mean2", apart(a.g_mean2, b.g_mean2)),
        ("h_mean2", apart(a.h_mean2, b.h_mean2)),
        ("g_var2", apart(a.g_var2, b.g_var2)),
        ("h_var2", apart(a.h_var2, b.h_var2)),
        ("gh_cov2", apart(a.gh_cov2, b.gh_cov2)),
    ];
    assert!(
        worst.iter().all(|(_, off)| *off <= ulps),
        "ulps apart: {worst:?}\n{a:?}\n{b:?}"
    );
}

/// Merged alike, the two take the same operations and agree to the bit.
/// Against the rows folded in one pass the sums run in another order, and
/// round apart: on x86-64 by 5 ulps in the spread, 2 in `Σw²` and 1 in `Σw`.
#[test]
fn a_bin_without_hessians_holds_the_moments_of_one_that_has_them() {
    let one_h: Vec<_> = rows(0.3).iter().map(|r| (r.0, 0.21, r.2)).collect();
    let (l, r) = one_h.split_at(23);
    let small = of::<GradStats>(l).merge(of(r));
    let full = of::<GradHessStats>(l).merge(of(r));
    within_ulps(small.full(0.21), full, 0.0);
    within_ulps(small.full(0.21), of(&one_h), 5.0);
}

#[test]
fn moved_moments_are_those_of_the_moved_rows() {
    let rows = rows(0.3);
    let by = ScoreMove { v: -0.7, g: 0.4 };
    // One Hessian: every gradient by the same amount.
    let shifted: Vec<_> = rows.iter().map(|r| (r.0 + by.g, 0.2, r.2)).collect();
    let mut s = of::<GradStats>(&rows);
    s.moved(by);
    close(s.full(0.2), of(&shifted), 1e-14);
    // Each its own: by `v h`.
    let stepped: Vec<_> = rows.iter().map(|r| (r.0 + by.v * r.1, r.1, r.2)).collect();
    let mut s = of::<GradHessStats>(&rows);
    s.moved(by);
    close(s, of(&stepped), 1e-14);
}

/// Two samples and the larger of scipy's `ttest_ind` p values, the one that
/// decides: of one law (`equal_var=True`) where the fewer rows happen to be
/// nearly alike, where `equal_var=False` gives 0.0138; `equal_var=False` where
/// the fewer rows are the noisier, where `equal_var=True` gives 0.0143.
const ALIKE: (&[f64], &[f64], f64) = (
    &[0.0, 0.25, 0.0, 0.25, 0.0],
    &[
        1.5, -0.5, 2.0, 0.25, 3.0, 1.0, 0.75, -1.0, 2.5, 1.25, 0.5, 2.25,
    ],
    0.08312707369584471,
);
const NOISIER: (&[f64], &[f64], f64) = (
    &[4.0, -1.0, 3.5, 1.0],
    &[
        0.0, 0.25, -0.25, 0.5, 0.0, 0.25, -0.5, 0.25, 0.0, -0.25, 0.5, 0.25,
    ],
    0.220598091494725,
);

fn unit(g: &[f64], w: f64) -> GradHessStats {
    of(&g.iter().map(|&g| (g, 1.0, w)).collect::<Vec<_>>())
}

#[test]
fn a_change_passes_both_of_scipys_two_sample_tests_at_delta() {
    for (a, b, p) in [ALIKE, NOISIER] {
        for w in [1e-6, 1.0, 3.0] {
            let (a, b) = (unit(a, w), unit(b, w));
            assert!(a.differs(&b, p * (1.0 + 1e-9)));
            assert!(!a.differs(&b, p * (1.0 - 1e-9)));
            assert!(b.differs(&a, p * (1.0 + 1e-9)));
        }
    }
    let (a, b) = (ALIKE.0, ALIKE.1);
    // One effective row has no spread; two constants differ or do not.
    assert!(!unit(&a[..1], 1.0).differs(&unit(b, 1.0), 0.5));
    assert!(!unit(a, 1.0).differs(&GradHessStats::default(), 0.5));
    assert!(unit(&[1.0, 1.0], 1.0).differs(&unit(&[2.0, 2.0], 1.0), 1e-9));
    assert!(!unit(&[1.0, 1.0], 1.0).differs(&unit(&[1.0, 1.0], 1.0), 0.5));
}

#[test]
fn a_step_keeps_the_bins_unless_its_rows_changed() {
    let (a, b, change) = ALIKE;
    for loss in [SgtLoss::Squared, SgtLoss::Logistic, SgtLoss::Softmax] {
        for (level, kept) in [
            (change * (1.0 - 1e-9), true),
            (change * (1.0 + 1e-9), false),
        ] {
            let p = params(loss, level);
            let mut leaf = SgtLeaf::new(0.0, 0, vec![1.0], true, loss);
            on_bins!(&mut leaf.observers, o => for (i, &g) in a.iter().chain(b).enumerate() {
                o[0].update((i % 3) as f64, g, 0.25, 1.0, p.max_bins);
            }, ());
            let was = leaf.held(loss);
            let (before, newest) = (unit(a, 1.0), unit(b, 1.0));
            leaf.stats = before.merge(newest);
            leaf.step_to(-0.8, before, newest, p);
            assert_eq!(leaf.prediction, -0.8);
            assert_eq!(leaf.stats, GradHessStats::default());
            assert_eq!(leaf.since, GradHessStats::default());
            let held = leaf.held(loss);
            if kept {
                let moved = match loss {
                    SgtLoss::Squared => -0.8,
                    SgtLoss::Logistic => sigmoid(-0.8) - 0.5,
                    SgtLoss::Softmax => -0.8 * 0.25,
                };
                assert_eq!(held.n, 17.0);
                assert!((held.g_mean - was.g_mean - moved).abs() < 1e-14, "{loss:?}");
                assert!((held.g_var2 - was.g_var2).abs() < 1e-14, "{loss:?}");
            } else {
                assert_eq!(held, GradHessStats::default(), "{loss:?}");
            }
        }
    }
}

#[test]
fn a_bin_is_charged_what_it_holds() {
    use std::mem::size_of;
    assert_eq!(
        size_of::<SgtQoSlot<GradStats>>() as u64,
        SGT_SLOT_FIXED_BYTES + GradStats::BYTES
    );
    assert_eq!(
        size_of::<SgtQoSlot<GradHessStats>>() as u64,
        SGT_SLOT_FIXED_BYTES + GradHessStats::BYTES
    );
}

#[test]
fn the_sides_as_one_law_are_the_two_sample_t_test_of_their_gradients() {
    // scipy's `ttest_ind(equal_var=True).statistic ** 2`, for any step the
    // slope starts at, one Hessian and any unit of the weights.
    for ((a, b, _), t2) in [(ALIKE, 3.4467125347427885), (NOISIER, 7.825272067714632)] {
        for (lambda, off, w) in [(0.0, 0.0, 1.0), (0.1, 0.7, 1e-6), (2.0, -3.0, 5.0)] {
            let rows = |g: &[f64]| {
                of::<GradHessStats>(&g.iter().map(|&g| (g + off, 0.21, w)).collect::<Vec<_>>())
            };
            let (a, b) = (rows(a), rows(b));
            let u = a.merge(b).delta_pred(lambda);
            let sides = [(a, a.delta_pred(lambda)), (b, b.delta_pred(lambda))];
            let (mean, _) = GradHessStats::slope_f(&sides, u).unwrap();
            let (df, f) = GradHessStats::one_law_f(&sides, u, mean);
            assert!((f - t2).abs() < 1e-10 * t2, "{f} {t2}");
            assert!((df - (a.n / w + b.n / w - 2.0)).abs() < 1e-9);
        }
    }
}

#[test]
fn the_scatter_of_one_law_is_the_rows_own() {
    // Rows of uneven weight, each with its own Hessian: about each side's
    // weighted mean, under the squared weights.
    let (all, u) = (rows(0.3), -0.7);
    let sides = all.split_at(23);
    let (mut s2, mut w, mut w2) = (0.0, 0.0, 0.0);
    for side in [sides.0, sides.1] {
        let n: f64 = side.iter().map(|r| r.2).sum();
        let mean = side.iter().map(|r| r.2 * (r.0 + u * r.1)).sum::<f64>() / n;
        s2 += side
            .iter()
            .map(|r| (r.2 * (r.0 + u * r.1 - mean)).powi(2))
            .sum::<f64>();
        w += n;
        w2 += side.iter().map(|r| r.2 * r.2).sum::<f64>();
    }
    let kish = w * w / w2;
    let (n, var) = GradHessStats::one_law_var(&[of(sides.0), of(sides.1)], u);
    assert!((n - kish).abs() < 1e-10);
    let want = s2 / w2 / (1.0 - 2.0 / kish);
    assert!((var - want).abs() < 1e-12 * want, "{var} {want}");
    // Two effective rows leave two sides no variance to be held to.
    let (one, two) = (unit(&[1.0], 1.0), unit(&[2.0], 1.0));
    assert!(GradHessStats::one_law_var(&[one, two], 0.0).1.is_infinite());
}
