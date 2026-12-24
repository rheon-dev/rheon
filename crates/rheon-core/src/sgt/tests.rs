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

#[test]
fn a_bin_without_hessians_holds_the_moments_of_one_that_has_them() {
    let one_h: Vec<_> = rows(0.3).iter().map(|r| (r.0, 0.21, r.2)).collect();
    let (l, r) = one_h.split_at(23);
    let small = of::<GradStats>(l).merge(of(r));
    let full = of::<GradHessStats>(l).merge(of(r));
    close(small.full(0.21), full, 1e-14);
    close(small.full(0.21), of(&one_h), 1e-14);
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

/// scipy's `ttest_ind(A, B, equal_var=False).pvalue`.
const A: [f64; 6] = [0.5, 1.25, -0.75, 2.0, 0.25, 1.5];
const B: [f64; 8] = [3.0, -1.0, 2.5, 4.25, 1.75, 6.0, 0.5, 3.5];
const WELCH_P: f64 = 0.06879057490679877;

fn unit(g: &[f64], w: f64) -> GradHessStats {
    of(&g.iter().map(|&g| (g, 1.0, w)).collect::<Vec<_>>())
}

#[test]
fn a_change_is_scipys_welch_test_at_delta() {
    for w in [1e-6, 1.0, 3.0] {
        let (a, b) = (unit(&A, w), unit(&B, w));
        assert!(a.differs(&b, WELCH_P * (1.0 + 1e-9)));
        assert!(!a.differs(&b, WELCH_P * (1.0 - 1e-9)));
        assert!(b.differs(&a, WELCH_P * (1.0 + 1e-9)));
    }
    // One effective row has no spread; two constants differ or do not.
    assert!(!unit(&A[..1], 1.0).differs(&unit(&B, 1.0), 0.5));
    assert!(!unit(&A, 1.0).differs(&GradHessStats::default(), 0.5));
    assert!(unit(&[1.0, 1.0], 1.0).differs(&unit(&[2.0, 2.0], 1.0), 1e-9));
    assert!(!unit(&[1.0, 1.0], 1.0).differs(&unit(&[1.0, 1.0], 1.0), 0.5));
}

#[test]
fn a_step_keeps_the_bins_unless_its_rows_changed() {
    for loss in [SgtLoss::Squared, SgtLoss::Logistic, SgtLoss::Softmax] {
        for (level, kept) in [
            (WELCH_P * (1.0 - 1e-9), true),
            (WELCH_P * (1.0 + 1e-9), false),
        ] {
            let p = params(loss, level);
            let mut leaf = SgtLeaf::new(0.0, 0, vec![1.0], true, loss);
            on_bins!(&mut leaf.observers, o => for (i, &g) in A.iter().chain(&B).enumerate() {
                o[0].update((i % 3) as f64, g, 0.25, 1.0, p.max_bins);
            }, ());
            let was = leaf.held(loss);
            let (before, newest) = (unit(&A, 1.0), unit(&B, 1.0));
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
                assert_eq!(held.n, 14.0);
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
