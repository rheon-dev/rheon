//! The noise gate on the bound (PLAN 763, schema 76): a part of `mod.rs`,
//! kept apart to hold that file under the repository's size cap for a
//! source file. `rls` keeps its form and its start gate; `kalman` keeps a
//! start gate a target, in the covariance form and the square-root one, the
//! covariance a target's own and shared. Each is frozen open, and in a `_start` case
//! closed, saved on a row before it opens and continued past the opening.

use super::*;

/// `m` with its gate on the bound, as a bank sets it.
fn bound<M: OnlineModel>(mut m: M) -> M {
    m.set_inflation_form(rheon_core::InflationForm::Bound);
    m
}

/// The bank's `kalman`: in units of the noise, calibrated, its floor the
/// gate's.
fn bank_kalman() -> KalmanCfg {
    KalmanCfg {
        noise_units: true,
        min_weight_holds_learning: false,
        calibrated_noise: true,
        min_weight: 0.0,
        ..kalman_cfg()
    }
}

fn bank_rls() -> Rls {
    bound(
        Rls::new(RlsCfg {
            n_features: K,
            n_targets: 2,
            fit_intercept: true,
            decay: decay(),
            delta: 1.0,
            coef_prior: None,
            min_weight: 0.0,
            constraints: None,
        })
        .unwrap(),
    )
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        case!(
            "rls_bound",
            "Rls",
            Rls,
            bank_rls(),
            K,
            Targets::Linear(2),
            40
        ),
        case!(
            "rls_bound_start",
            "Rls",
            Rls,
            bank_rls(),
            K,
            Targets::Linear(2),
            6
        ),
        case!(
            "kalman_bound_start",
            "Kalman",
            Kalman,
            bound(Kalman::new(bank_kalman()).unwrap()),
            K,
            Targets::Linear(2),
            6
        ),
        case!(
            "kalman_bound",
            "Kalman",
            Kalman,
            bound(Kalman::new(bank_kalman()).unwrap()),
            K,
            Targets::Linear(2),
            40
        ),
        case!(
            "kalman_bound_root",
            "Kalman",
            Kalman,
            bound(
                Kalman::new(KalmanCfg {
                    revert_half_life: vec![f64::INFINITY],
                    ..bank_kalman()
                })
                .unwrap()
                .with_covariance_form(rheon_core::CovarianceForm::SquareRoot)
                .unwrap()
            ),
            K,
            Targets::Linear(2),
            40
        ),
        case!(
            "kalman_bound_shared",
            "Kalman",
            Kalman,
            bound(
                Kalman::new(KalmanCfg {
                    share_p: true,
                    ..bank_kalman()
                })
                .unwrap()
            ),
            K,
            Targets::Linear(2),
            40
        ),
        case!(
            "kalman_bound_shared_start",
            "Kalman",
            Kalman,
            bound(
                Kalman::new(KalmanCfg {
                    share_p: true,
                    ..bank_kalman()
                })
                .unwrap()
            ),
            K,
            Targets::Linear(2),
            6
        ),
        // One target's gate open, and one closed that joined on row 14.
        case!(
            "kalman_bound_shared_late",
            "Kalman",
            Kalman,
            bound(
                Kalman::new(KalmanCfg {
                    share_p: true,
                    ..bank_kalman()
                })
                .unwrap()
            ),
            K,
            Targets::JoiningFrom(2, 14),
            18
        ),
    ]
}
