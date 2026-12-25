//! The values of the penalty a `Robust` fit reports for its bread, against
//! the definition in `bread_penalty`'s module docs.

use crate::{Decay, HuberNorm, HuberScale, OnlineModel, Robust, RobustCfg, RobustLoss};

const LAM: f64 = 0.9;
const RIDGE: f64 = 0.5;

fn cfg(ridge_scale: bool, standardize: bool, sets: Vec<(String, Vec<usize>)>) -> RobustCfg {
    RobustCfg {
        n_features: 3,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(LAM),
        // A cut no residual reaches: every row is a least-squares row.
        loss: RobustLoss::Huber { delta: 1e12 },
        ridge: RIDGE,
        standardize,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 1e-3,
        huber_scale: HuberScale::Rms,
        huber_scale_decay: None,
        feature_sets: sets,
        ridge_scale,
        emit_scale: false,
        refit_rows: 0,
        min_weight_holds_learning: false,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: HuberNorm::Huber,
    }
}

/// Row `i`: three features of different spreads, a target, and a weight that
/// is 2 or 5, so that the rows' mean weight is far from 1.
fn row(i: u32) -> ([f64; 3], f64, f64) {
    let t = f64::from(i);
    let x = [
        3.0 * (t * 0.7).sin(),
        0.5 * (t * 1.9).cos(),
        7.0 * (t * 0.31).sin(),
    ];
    let y = 1.0 + x[0] - 2.0 * x[1] + 0.25 * x[2] + (t * 2.3).sin();
    (x, y, if i.is_multiple_of(2) { 2.0 } else { 5.0 })
}

const N: u32 = 25;

fn fitted_model(c: RobustCfg) -> Robust {
    let mut m = Robust::new(c).unwrap();
    for i in 0..N {
        let (x, y, w) = row(i);
        m.step(&x, &[Some(y)], 1.0, w);
    }
    m
}

/// Row `i`'s decayed weight at the end of the run: `w_i λ^(N−1−i)`.
fn aged(i: u32) -> f64 {
    row(i).2 * LAM.powi((N - 1 - i) as i32)
}

/// Under `ridge_scale="sum"` the penalty is `p λ m` on every coefficient of
/// the set, the intercept too, and nothing on a feature outside it: `p` the
/// decay the sums have aged by (`λ^N`), `m` the rows' decayed mean weight.
/// The fit is the closed form with that penalty added to `X'WX`, solved by
/// `crate::oracle`.
#[test]
fn a_sum_scale_penalty_is_the_aged_ridge_times_the_mean_weight() {
    let m = fitted_model(cfg(true, false, vec![("a".into(), vec![1, 2])]));
    let mut pen = Vec::new();
    assert!(m.bread_penalty_into(0, 123.0, &mut pen));
    let decayed_rows: f64 = (0..N).map(|i| LAM.powi((N - 1 - i) as i32)).sum();
    let mean_w = (0..N).map(aged).sum::<f64>() / decayed_rows;
    let p = LAM.powi(N as i32) * RIDGE * mean_w;
    assert_eq!(pen.len(), 4);
    for (f, (&got, want)) in pen.iter().zip([p, 0.0, p, p]).enumerate() {
        assert!(
            (got - want).abs() <= 1e-13 * p,
            "coefficient {f}: {got} against {want}"
        );
    }
    // The fit is the closed form with that penalty, on the kept columns.
    let kept = [0usize, 2, 3];
    let (mut a, mut b) = (vec![0.0; 9], vec![0.0; 3]);
    for i in 0..N {
        let (x, y, _) = row(i);
        let z = [1.0, x[0], x[1], x[2]];
        for (p, &kp) in kept.iter().enumerate() {
            for (q, &kq) in kept.iter().enumerate() {
                a[p * 3 + q] += aged(i) * z[kp] * z[kq];
            }
            b[p] += aged(i) * z[kp] * y;
        }
    }
    for (p, &kp) in kept.iter().enumerate() {
        a[p * 3 + p] += pen[kp];
    }
    let want = crate::oracle::solve(&a, &b);
    let got = m.coefficients().expect("a fit")[0].clone();
    assert_eq!(got[1], 0.0);
    for (p, &kp) in kept.iter().enumerate() {
        assert!(
            (got[kp] - want[p]).abs() <= 1e-9,
            "coefficient {kp}: {} against {}",
            got[kp],
            want[p]
        );
    }
}

/// On the mean scale the penalty at a weight sum `w` is `λ w D²` on each
/// slope of the set, `D` the feature's weighted standard deviation under
/// `standardize` and 1 otherwise; the intercept's, and a feature outside the
/// set's, are 0, and a feature of no spread has no scale and so no penalty.
#[test]
fn a_mean_scale_penalty_is_the_ridge_times_the_weight_times_the_scales_square() {
    let w = 10.0;
    let total: f64 = (0..N).map(aged).sum();
    let var = |f: usize| {
        let mean = (0..N).map(|i| aged(i) * row(i).0[f]).sum::<f64>() / total;
        (0..N)
            .map(|i| aged(i) * (row(i).0[f] - mean).powi(2))
            .sum::<f64>()
            / total
    };
    for f in 0..3 {
        assert!((var(f) - 1.0).abs() > 0.1, "feature {f}'s variance");
        assert!((var(f) - 4.0).abs() > 0.1, "feature {f}'s variance");
    }
    for (standardize, d2) in [(false, [1.0, 1.0, 1.0]), (true, [var(0), var(1), var(2)])] {
        let m = fitted_model(cfg(false, standardize, vec![("a".into(), vec![0, 2])]));
        let mut pen = vec![7.0; 1];
        assert!(m.bread_penalty_into(0, w, &mut pen));
        let want = [0.0, RIDGE * w * d2[0], 0.0, RIDGE * w * d2[2]];
        assert_eq!(pen.len(), 4);
        for (f, (&got, want)) in pen.iter().zip(want).enumerate() {
            assert!(
                (got - want).abs() <= 1e-12 * want,
                "standardize {standardize}, coefficient {f}: {got} against {want}"
            );
        }
    }
    // A constant feature has no scale to standardize by.
    let mut m = Robust::new(cfg(false, true, Vec::new())).unwrap();
    for i in 0..N {
        let (x, y, wi) = row(i);
        m.step(&[x[0], 3.0, x[2]], &[Some(y)], 1.0, wi);
    }
    let mut pen = Vec::new();
    assert!(m.bread_penalty_into(0, w, &mut pen));
    assert_eq!(pen[0], 0.0);
    assert_eq!(pen[2], 0.0, "{pen:?}");
    assert!(pen[1] > 0.0 && pen[3] > 0.0, "{pen:?}");
}
