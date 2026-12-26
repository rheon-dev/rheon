//! `sarima`'s state-fixture cases: a part of `mod.rs`, kept apart to hold
//! that file under the repository's size cap for a source file.

use super::*;

pub(super) fn cases() -> Vec<Case> {
    vec![
        // A SARIMA(X) at fixed parameters over two targets: each target's
        // ring past its differencing's fill, with slots not observed (nulls,
        // zero weights, the clock's steps of 9) predicted through, and its
        // filter's state and covariance.
        case!(
            "sarima",
            "Sarima",
            Sarima,
            Sarima::new(sarima_cfg()).unwrap(),
            K,
            Targets::Linear(2),
            40
        ),
        // Saved two rows in: the differencing's ring still filling, the
        // filter not yet begun.
        case!(
            "sarima_filling",
            "Sarima",
            Sarima,
            Sarima::new(sarima_cfg()).unwrap(),
            K,
            Targets::Linear(2),
            2
        ),
        // Its parameters estimated, saved 300 rows in: the first target's
        // start accepted from its buffer and the recursion's steps since,
        // its rings and `R`; the second, whose level its regressors leave
        // to the autoregression, still buffering. The stream itself starts
        // elsewhere since PLAN 1133 (`state_fixtures_parts/sarima_level.rs`).
        case!(
            "sarima_estimated",
            "Sarima",
            Sarima,
            Sarima::new(sarima_estimated_cfg()).unwrap(),
            K,
            Targets::Linear(2),
            300
        ),
        // Constrained estimated undecayed SARIMA (PLAN 786): both
        // `enforce_stationarity` and `enforce_invertibility` enabled so the
        // run exercises parameter-coordinate RPEM when transforms are active.
        case!(
            "sarima_estimated_constrained",
            "Sarima",
            Sarima,
            Sarima::new(sarima_estimated_constrained_cfg()).unwrap(),
            K,
            Targets::Linear(2),
            300
        ),
        // The same, saved 40 rows in: both targets buffering their starts
        // (fits tried and withheld), the buffer's slots with gaps among
        // them.
        case!(
            "sarima_buffering",
            "Sarima",
            Sarima,
            Sarima::new(sarima_estimated_cfg()).unwrap(),
            K,
            Targets::Linear(2),
            40
        ),
        // Decayed (PLAN 767), a half-life of 200 rows: the decay in the
        // settings, and saved 40 rows in, both targets buffering at forward
        // weights, each with its own forward scale; saved 1,000 rows in,
        // both targets' runs in the parameters' own coordinates, each `V`
        // and `V2` its decayed sums and its regressors' decayed means and
        // mean squares, and each scale, with no buffer left, back at 1 and
        // not written.
        case!(
            "sarima_decayed_buffering",
            "Sarima",
            Sarima,
            Sarima::new(SarimaCfg {
                decay: Decay::Halflife(200.0),
                ..sarima_estimated_cfg()
            })
            .unwrap(),
            K,
            Targets::Linear(2),
            40
        ),
        case!(
            "sarima_decayed_started",
            "Sarima",
            Sarima,
            Sarima::new(SarimaCfg {
                decay: Decay::Halflife(200.0),
                ..sarima_estimated_cfg()
            })
            .unwrap(),
            K,
            Targets::Linear(2),
            1000
        ),
        // The same stream started by this build's own gate, which holds the
        // level and each coefficient as a prediction reads them (PLAN 1133);
        // `sarima_decayed_started` is schema 75's start saved by this build.
        case!(
            "sarima_decayed_opened",
            "Sarima",
            Sarima,
            Sarima::new(SarimaCfg {
                decay: Decay::Halflife(200.0),
                ..sarima_estimated_cfg()
            })
            .unwrap(),
            K,
            Targets::Linear(2),
            1000
        ),
    ]
}

/// SARIMA(1,1,1)(0,1,1,4) with the case's two features as regressors, each
/// target its own parameters.
fn sarima_cfg() -> SarimaCfg {
    let params = |beta: f64| SarimaParams {
        exog: vec![beta, -0.5],
        ar: vec![0.4],
        ma: vec![0.3],
        seasonal_ar: vec![],
        seasonal_ma: vec![-0.5],
        sigma2: 0.8,
    };
    SarimaCfg {
        n_targets: 2,
        n_features: K,
        order: [1, 1, 1],
        seasonal_order: [0, 1, 1, 4],
        params: vec![params(1.0), params(0.7)],
        spacing: 1.0,
        min_weight: 2.0,
        max_state_bytes: None,
        decay: rheon_core::Decay::Halflife(f64::INFINITY),
        estimate: None,
    }
}

/// ARIMA(1,0,0) with the case's two features as regressors, over two
/// targets, its parameters estimated. The stationarity transform off (a
/// form a fixture freezes, 584 M12-22): the targets' level, with no
/// constant, is read by an AR(1) near 1, which with the transform on is
/// never two standard errors inside the region (M12-6).
fn sarima_estimated_cfg() -> SarimaCfg {
    SarimaCfg {
        order: [1, 0, 0],
        seasonal_order: [0, 0, 0, 0],
        params: vec![],
        min_weight: 0.0,
        decay: rheon_core::Decay::Halflife(f64::INFINITY),
        estimate: Some(SarimaEstimate {
            enforce_stationarity: false,
            ..SarimaEstimate::default()
        }),
        ..sarima_cfg()
    }
}

/// Estimated undecayed SARIMA(1,1,0)x(0,0,1,4) with both stationarity and
/// invertibility transforms active (PLAN 786): differencing removes the
/// targets' level so both AR(1) and SMA(1)_4 sit cleanly inside the unit
/// circle and open a started run with `shape.transforms() == true`.
fn sarima_estimated_constrained_cfg() -> SarimaCfg {
    SarimaCfg {
        order: [1, 1, 0],
        seasonal_order: [0, 0, 1, 4],
        params: vec![],
        min_weight: 0.0,
        decay: rheon_core::Decay::Halflife(f64::INFINITY),
        estimate: Some(SarimaEstimate {
            enforce_stationarity: true,
            enforce_invertibility: true,
            max_se: 1e3,
        }),
        ..sarima_cfg()
    }
}
