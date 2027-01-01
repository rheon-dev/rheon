//! A row's robust standard errors, moved out of `stream.rs`, which is held
//! to the size a source file may reach.
//!
//! Each is the sandwich `(B + P)⁻¹ M (B + P)⁻¹` of the fit after the row:
//! `B` the bread its sandwich folds, `M` the meat, and `P` the penalty the
//! fit adds to the matrix it inverts, read from the model at the sandwich's
//! own weight sum ([`rheon_core::OnlineModel::bread_penalty_into`]). Without
//! `P` the bread is not the fit's: at a ridge of 0.03 to 3 the standard
//! errors read 1.3 to 13 times the coefficients' spread (review 1211,
//! LIN-02).

use super::*;

/// One column of standard-error lists, a row's list at its `ri`.
type SeColumn<'a> = Option<&'a mut Vec<Option<Vec<f64>>>>;

/// Write row `ri`'s `se_coef_hc0`, `se_coef_hc2`, `se_coef_cluster` and
/// `se_coef_hac` (`out`, in that order), each where the spec emits it, from
/// the spec's checks and `fit`, the model the row's coefficients are read
/// from.
pub(super) fn robust_se_row(
    (checks, spec, cfg, fit): (Option<&Checks>, &Spec, &CheckCfg, &AnyModel),
    ri: usize,
    out: [SeColumn<'_>; 4],
) {
    let Some(c) = checks else {
        return;
    };
    let pen = |slot: usize, w: f64, p: &mut Vec<f64>| {
        (
            fit.bread_penalty_into(slot, w, p),
            fit.bread_penalty_refined(),
        )
    };
    let [hc0, hc2, cluster, hac] = out;
    if spec.robust_se_types.is_some() {
        if spec.emits_robust_se_type(rheon_core::RobustSeType::Hc0)
            && let Some(dst) = hc0
        {
            dst[ri] = c.robust_se_type(cfg, rheon_core::RobustSeType::Hc0, &pen);
        }
        if let Some(dst) = hc2 {
            dst[ri] = c.robust_se_type(cfg, rheon_core::RobustSeType::Hc2, &pen);
        }
        if let Some(dst) = cluster {
            dst[ri] = c.robust_se_type(cfg, rheon_core::RobustSeType::Cluster, &pen);
        }
    } else {
        // HC0's and the lags' reads share each slot's factor of its bread.
        let both = cfg.hac() && hac.is_some();
        let (plain, lagged) = c.robust_se_both(cfg, both, &pen);
        if let (Some(se), Some(dst)) = (plain, hc0) {
            dst[ri] = Some(se);
        }
        if let Some(dst) = hac.filter(|_| both) {
            dst[ri] = lagged;
        }
        return;
    }
    if cfg.hac()
        && let Some(dst) = hac
    {
        dst[ri] = c.robust_se(cfg, true, &pen);
    }
}
