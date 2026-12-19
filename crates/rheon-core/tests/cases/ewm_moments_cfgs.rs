//! The `ewm_moments` cases' configurations, a part of `cases` kept apart so
//! `mod.rs` stays under the repository's source cap.

use super::*;

/// `ewm_moments` of the first two features with lags: the first's
/// autocorrelation at 2, a cross term of the first with the second a step
/// back, the second's lagged skew and the first's unbiased fourth
/// cumulant, each standard error; on the clock with `clocked`, under a
/// window of `rows` or of `clock`.
pub(super) fn ewm_moments_lag_cfg(
    clocked: bool,
    rows: Option<usize>,
    clock: Option<f64>,
) -> EwmMomentsCfg {
    let term = |name: &str, powers: Vec<(MomentLeg, u32)>, kind, bias| MomentTerm {
        name: name.to_owned(),
        powers,
        kind,
        bias,
    };
    let terms = vec![
        term(
            "acor2",
            vec![(MomentLeg::of(0), 1), (MomentLeg::lagged(0, 2.0), 1)],
            MomentKind::Standardized,
            true,
        ),
        term(
            "x2y1",
            vec![(MomentLeg::of(0), 2), (MomentLeg::lagged(1, 1.0), 1)],
            MomentKind::Central,
            true,
        ),
        term(
            "sk_y1",
            vec![(MomentLeg::lagged(1, 1.0), 3)],
            MomentKind::Standardized,
            true,
        ),
        term(
            "k4_u",
            vec![(MomentLeg::of(0), 4)],
            MomentKind::Cumulant,
            false,
        ),
    ];
    EwmMomentsCfg {
        min_weight: 2.0,
        clocked,
        lag_tolerance: clocked.then_some(1.0),
        emit_se: true,
        window_rows: rows,
        window_clock: clock,
        ..EwmMomentsCfg::new(decay(), terms)
    }
}

/// `ewm_moments` of the first feature: plug-in central, standardized,
/// cumulant and raw terms to order 6, and with `unbiased` the unbiased
/// central moments, cumulants and skew and kurtosis to order 4.
pub(super) fn ewm_moments_cfg(unbiased: bool) -> EwmMomentsCfg {
    let term = MomentTerm::of_column;
    let mut terms = vec![
        term("var", 2, MomentKind::Central, true),
        term("skew", 3, MomentKind::Standardized, true),
        term("kurt", 4, MomentKind::Standardized, true),
        term("m6", 6, MomentKind::Central, true),
        term("k5", 5, MomentKind::Cumulant, true),
        term("raw3", 3, MomentKind::Raw, true),
    ];
    if unbiased {
        terms.extend([
            term("var_u", 2, MomentKind::Central, false),
            term("skew_u", 3, MomentKind::Standardized, false),
            term("kurt_u", 4, MomentKind::Standardized, false),
            term("k4_u", 4, MomentKind::Cumulant, false),
        ]);
    }
    EwmMomentsCfg {
        min_weight: 2.0,
        ..EwmMomentsCfg::new(decay(), terms)
    }
}
