//! `rls`'s prior re-sized where it is due, and where rows a prior hides are
//! told from rows it does not.

use super::*;
use crate::OnlineModel;

/// Two features, no intercept, a prior of `delta` rows and no decay.
fn model(delta: f64) -> Rls {
    Rls::new(RlsCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: false,
        decay: Decay::Halflife(f64::INFINITY),
        delta,
        coef_prior: None,
        min_weight: 0.0,
        constraints: None,
    })
    .unwrap()
}

/// A row at the mean weight re-sizes a prior the factor holds at another
/// size: held at 1 while the mean is 2, the prior of 1 row is re-sized to
/// worth 2 as the row comes, and the fit is the normal equations of the rows
/// under it (`faer`'s LU).
#[test]
fn a_row_at_the_mean_weight_resizes_a_prior_held_at_another_size() {
    let rows = [([1.0, 0.5], 0.7), ([-0.5, 2.0], -1.1), ([2.0, 1.0], 2.0)];
    let mut m = model(1.0);
    for (x, y) in rows {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    m.prior_unit = Some(PriorUnit {
        mean: 2.0,
        sized: 1.0,
    });
    m.step(&[0.3, -1.0], &[Some(0.4)], 1.0, 2.0);
    assert_eq!(m.prior_unit(), (2.0, 2.0));
    let (mut a, mut b) = ([2.0, 0.0, 0.0, 2.0], [0.0; 2]);
    for (x, y, w) in rows
        .iter()
        .map(|&(x, y)| (x, y, 1.0))
        .chain([([0.3, -1.0], 0.4, 2.0)])
    {
        for i in 0..2 {
            for j in 0..2 {
                a[2 * i + j] += w * x[i] * x[j];
            }
            b[i] += w * x[i] * y;
        }
    }
    let want = crate::oracle::solve(&a, &b);
    for (got, want) in m.coefficients()[0].iter().zip(want) {
        assert!((got - want).abs() < 1e-12, "{got} {want}");
    }
}

/// 40 rows of `10⁻¹⁸` folded beside a prior of one row of weight 1, in two
/// directions a row each in turn, the features of sizes `a` and `b`; the
/// state is then read as holding its prior at the weight `sized`, `delta` its
/// inverse (the factor is the same: the prior is worth `delta · sized` = 1).
fn hiding(a: f64, b: f64, sized: f64) -> Rls {
    let w = 1e-18;
    let mut m = model(1.0 / w);
    for i in 0..40 {
        let x = if i % 2 == 0 { [a, 0.0] } else { [0.0, b] };
        m.step(&x, &[Some(1.0)], 1.0, w);
    }
    m.cfg.delta = 1.0 / sized;
    m.prior_unit = Some(PriorUnit { mean: sized, sized });
    m
}

/// Rows of `10⁻¹⁸` are within the rounding of a prior sized at 1/4, or at 1.
/// They are hidden only where no pivot holds more than twice the prior: in
/// each direction the rows' part is `20 · 10⁻¹⁸ · x²`, 0.01 at `x` = 2.2·10⁷
/// and 5 at 5·10⁸, so a pivot's square is 1.01 or 6. Where one is 6, the
/// prior is taken out and the fit goes on; where both are under 2, the fit
/// starts again.
#[test]
fn rows_past_twice_the_prior_in_a_pivot_are_not_hidden() {
    let (small, large) = (2.2e7, 5e8);
    for sized in [0.25, 1.0] {
        for (a, b, again) in [(small, large, false), (small, small, true)] {
            let mut m = hiding(a, b, sized);
            m.step(&[a, 0.0], &[Some(1.0)], 1.0, 1e-18);
            let what = format!("{sized} {a:e} {b:e}");
            assert_eq!(m.take_started_again(), again, "{what}");
            // The prior that stays came down to the rows' size.
            if !again {
                assert!(m.prior_unit().1 < 1e-16, "{what}");
                // The rows are exact, so the fit is one over each column.
                for (c, x) in m.coefficients()[0].iter().zip([a, b]) {
                    assert!((c * x - 1.0).abs() < 1e-9, "{what}: {c}");
                }
            }
        }
    }
}
