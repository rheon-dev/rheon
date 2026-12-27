//! Core state fixture cases for the dynamic factor model (`dynamic_factor`,
//! PLAN 811): an estimate started on a realistic stream of four series of
//! one correlation (a one-factor panel) with a smoother; its start on the
//! first rows, on rows that do not span the series, with a fit on trial, and
//! on four independent series, withheld by its test, short of convergence, on a
//! bound and with a series fitted exactly; given parameters of two factors at order 2 without an
//! intercept; and an estimate under a decay without an intercept. Kept
//! apart from `cases/mod.rs` to hold that file under the repository's
//! source-size cap.

use super::*;

pub(super) fn cfg(n: usize) -> DynamicFactorCfg {
    DynamicFactorCfg {
        n_targets: n,
        n_factors: 1,
        factor_order: 1,
        fit_intercept: true,
        params: None,
        smooth_lag: None,
        decay: Decay::Lam(1.0),
        min_weight: 0.0,
        max_state_bytes: None,
    }
}

/// Two factors of a VAR(2) on four series, statsmodels' order, no
/// intercept: loadings a series at a time, the variances, then each
/// factor's equation (`L1.f1.f1, L1.f2.f1, L2.f1.f1, L2.f2.f1`, ...).
fn given() -> DynamicFactorParams {
    let flat = [
        0.8, 0.1, -0.5, 0.6, 0.3, -0.4, 0.7, 0.2, // loadings
        0.3, 0.4, 0.5, 0.6, // variances
        0.5, 0.1, 0.2, 0.0, // f1's equation
        -0.1, 0.4, 0.0, 0.15, // f2's equation
    ];
    DynamicFactorParams::from_flat(&flat, 4, 2, 2, false).unwrap()
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        // Estimated and started, the fixed-lag smoother's ring full: the
        // filter, the EM statistics, the parameters and every slot.
        case!(
            "dynamic_factor",
            "DynamicFactor",
            DynamicFactor,
            DynamicFactor::new(DynamicFactorCfg {
                smooth_lag: Some(3),
                ..cfg(4)
            })
            .unwrap(),
            0,
            Targets::Correlated(4, false, true),
            400
        ),
        // Saved on the first rows, before the start's first try.
        case!(
            "dynamic_factor_first_rows",
            "DynamicFactor",
            DynamicFactor,
            DynamicFactor::new(cfg(4)).unwrap(),
            0,
            Targets::Correlated(4, false, true),
            2
        ),
        // Saved while the start buffers, its first try on four rows of four
        // series, which span three dimensions about their means: held
        // `not_identified` before its fit.
        case!(
            "dynamic_factor_buffering",
            "DynamicFactor",
            DynamicFactor,
            DynamicFactor::new(DynamicFactorCfg {
                smooth_lag: Some(2),
                ..cfg(4)
            })
            .unwrap(),
            0,
            Targets::Correlated(4, false, true),
            4
        ),
        // Saved while a fit is on trial, the model starting on the rows
        // after the save: the fit's parameters, filter and statistics, the
        // evidence so far, and each series' own sums, under a smoother that
        // holds nothing yet.
        case!(
            "dynamic_factor_on_trial",
            "DynamicFactor",
            DynamicFactor,
            DynamicFactor::new(DynamicFactorCfg {
                smooth_lag: Some(2),
                ..cfg(4)
            })
            .unwrap(),
            0,
            Targets::Correlated(4, false, true),
            10
        ),
        // Four independent series: a fit is on trial, the evidence against
        // independence spent, and the start holds `not_identified`.
        case!(
            "dynamic_factor_independent",
            "DynamicFactor",
            DynamicFactor,
            DynamicFactor::new(cfg(4)).unwrap(),
            0,
            Targets::Separate(4),
            200
        ),
        // Given parameters: no start and no statistics, the state of a
        // VAR(2) of two factors, and a smoother.
        case!(
            "dynamic_factor_given",
            "DynamicFactor",
            DynamicFactor,
            DynamicFactor::new(DynamicFactorCfg {
                n_factors: 2,
                factor_order: 2,
                fit_intercept: false,
                params: Some(given()),
                smooth_lag: Some(2),
                ..cfg(4)
            })
            .unwrap(),
            0,
            Targets::Correlated(4, false, true),
            60
        ),
        // Four series of one correlation on three factors at order 2: the
        // start's fits move past the iterations it allows, and it holds
        // `not_converged`.
        case!(
            "dynamic_factor_not_converged",
            "DynamicFactor",
            DynamicFactor,
            DynamicFactor::new(DynamicFactorCfg {
                n_factors: 3,
                factor_order: 2,
                ..cfg(4)
            })
            .unwrap(),
            0,
            Targets::Correlated(4, false, true),
            40
        ),
        // Four independent series on two factors at order 3, on 12 rows:
        // the start's fit converges with its VAR's roots outside the unit
        // circle, and it holds `on_bound`.
        case!(
            "dynamic_factor_boundary",
            "DynamicFactor",
            DynamicFactor,
            DynamicFactor::new(DynamicFactorCfg {
                n_factors: 2,
                factor_order: 3,
                ..cfg(4)
            })
            .unwrap(),
            0,
            Targets::Separate(4),
            12
        ),
        // One common factor given two: the second is spent on one series,
        // which the start then fits exactly, and it holds
        // `series_fitted_exactly`.
        case!(
            "dynamic_factor_fitted_exactly",
            "DynamicFactor",
            DynamicFactor,
            DynamicFactor::new(DynamicFactorCfg {
                n_factors: 2,
                ..cfg(4)
            })
            .unwrap(),
            0,
            Targets::Correlated(4, false, true),
            40
        ),
        // Estimated under a half-life, without an intercept, at order 2,
        // its last row one of weight 0: the clock's decay is not yet taken.
        case!(
            "dynamic_factor_decayed",
            "DynamicFactor",
            DynamicFactor,
            DynamicFactor::new(DynamicFactorCfg {
                factor_order: 2,
                fit_intercept: false,
                decay: Decay::Halflife(500.0),
                ..cfg(4)
            })
            .unwrap(),
            0,
            Targets::Correlated(4, false, true),
            401
        ),
    ]
}
