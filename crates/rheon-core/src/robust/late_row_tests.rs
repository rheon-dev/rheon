//! A row learned late, behind rows already learned: under the Huber loss the
//! rows' count, which the mean weight is read from, takes it as `age` of a
//! row; a quantile fit's takes it whole.

use super::*;
use crate::OnlineModel;

/// After ten rows of weight 1, a row learned at age 1/4 with a weight of 1/2
/// adds 1/2 to the weight and, under Huber, 1/4 of a row, so the mean weight
/// reads it at its own weight of 2; under a quantile loss it adds one row, as
/// every state saved before does. The age is held for one row.
#[test]
fn a_late_row_is_its_age_of_a_row_under_huber_and_one_row_under_a_quantile() {
    for (loss, rows) in [
        (RobustLoss::Huber { delta: 1.345 }, 0.25),
        (RobustLoss::Quantile { tau: 0.5 }, 1.0),
    ] {
        let mut m = Robust::new(RobustCfg {
            n_features: 1,
            n_targets: 1,
            fit_intercept: true,
            decay: Decay::Halflife(f64::INFINITY),
            loss,
            ridge: 1e-8,
            standardize: false,
            min_weight: 2.0,
            solve_every: 0.0,
            max_rows_between_solves: 1,
            solve_share: None,
            quantile_eps: 1e-3,
            huber_scale: HuberScale::Rms,
            huber_scale_decay: None,
            feature_sets: Vec::new(),
            ridge_scale: false,
            emit_scale: false,
            refit_rows: 0,
            min_weight_holds_learning: false,
            mad_anchor: false,
            refit_clock: None,
            max_state_bytes: None,
            norm: crate::HuberNorm::Huber,
        })
        .unwrap();
        for i in 0..10 {
            let x = f64::from(i).sin();
            m.step(&[x], &[Some(2.0 * x + 0.1 * f64::from(i % 3))], 1.0, 1.0);
        }
        let (w, n) = (m.wobs[0], m.nobs[0]);
        m.hold_row_age(0.25, 5.0);
        m.step(&[0.4], &[Some(1.0)], 1.0, 0.5);
        assert_eq!((m.wobs[0], m.nobs[0]), (w + 0.5, n + rows), "{loss:?}");
        m.step(&[-0.4], &[Some(0.0)], 1.0, 1.0);
        assert_eq!(
            (m.wobs[0], m.nobs[0]),
            (w + 1.5, n + rows + 1.0),
            "{loss:?}"
        );
    }
}
