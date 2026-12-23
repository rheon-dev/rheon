//! Core state fixture cases for `glm`'s offset and exposure (docs/PLAN.md
//! task 803) and its probit and complementary log-log links and negative
//! binomial family (task 805). Kept apart from `cases/mod.rs` to hold that
//! file under the repository's source-size cap.

use super::*;

/// A Gamma `glm` of two targets whose refit fills on its `refit_rows`-th
/// learned row.
pub(super) fn glm_cfg(refit_rows: u32) -> GlmCfg {
    GlmCfg {
        n_features: K,
        n_targets: 2,
        fit_intercept: true,
        decay: decay(),
        family: GlmFamily::Gamma,
        link: GlmLink::Log,
        var_power: 1.5,
        ridge: 1.0,
        min_weight: 3.0,
        refit_rows,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: false,
        standardize: None,
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: 0.95,
        max_se: 1.0,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    }
}

/// The binomial's probit, saved with its refit buffer part full.
pub(super) fn probit() -> Case {
    case!(
        "glm_probit",
        "Glm",
        Glm,
        Glm::new(GlmCfg {
            family: GlmFamily::Binomial,
            link: GlmLink::Probit,
            n_targets: 1,
            ..glm_cfg(60)
        })
        .unwrap(),
        K,
        Targets::Binary,
        40
    )
}

/// The binomial's complementary log-log with no refit, held to the step cap.
pub(super) fn cloglog() -> Case {
    case!(
        "glm_cloglog",
        "Glm",
        Glm,
        Glm::new(GlmCfg {
            family: GlmFamily::Binomial,
            link: GlmLink::CLogLog,
            n_targets: 1,
            refit_rows: 0,
            max_step: 1.0,
            ..glm_cfg(0)
        })
        .unwrap(),
        K,
        Targets::Binary,
        40
    )
}

/// The negative binomial at a given alpha, its alpha in the family's one
/// parameter's slot, with no refit: its levels wait on the overdispersed
/// count's standard error.
pub(super) fn negative_binomial() -> Case {
    case!(
        "glm_negative_binomial",
        "Glm",
        Glm,
        Glm::new(GlmCfg {
            family: GlmFamily::NegativeBinomial,
            var_power: 0.4,
            refit_rows: 0,
            max_step: 1.0,
            ..glm_cfg(0)
        })
        .unwrap(),
        K,
        Targets::Positive(2),
        40
    )
}

/// An offset and an exposure, the row's second and third values after its
/// one feature, saved with each target's refit buffer half full: the
/// buffer's rows keep both as given. A row whose exposure is not above 0 is
/// a row the model cannot read.
pub(super) fn offset() -> Case {
    case!(
        "glm_offset",
        "Glm",
        Glm,
        Glm::new(GlmCfg {
            n_features: K - 1,
            offset: true,
            exposure: true,
            ..glm_cfg(60)
        })
        .unwrap(),
        K + 1,
        Targets::Positive(2),
        40
    )
}

/// An offset with no refit: the levels' sums take each row at its rate, and
/// keep the rows' own weight beside them.
pub(super) fn offset_level() -> Case {
    case!(
        "glm_offset_level",
        "Glm",
        Glm,
        Glm::new(GlmCfg {
            n_features: K - 1,
            offset: true,
            refit_rows: 0,
            refit_clock: None,
            max_step: 1.0,
            ..glm_cfg(0)
        })
        .unwrap(),
        K,
        Targets::GammaDraw(2),
        20
    )
}

/// The Poisson's identity link (`μ = η`, `η > 0`), saved after its refit has
/// committed so the exact proximal step runs on both sides of the save.
pub(super) fn identity() -> Case {
    case!(
        "glm_identity",
        "Glm",
        Glm,
        Glm::new(GlmCfg {
            family: GlmFamily::Poisson,
            link: GlmLink::Identity,
            n_targets: 1,
            ..glm_cfg(15)
        })
        .unwrap(),
        K,
        Targets::Positive(1),
        40
    )
}

/// The Poisson's square-root link (`μ = η²`, `η > 0`), saved after its refit
/// has committed.
pub(super) fn sqrt() -> Case {
    case!(
        "glm_sqrt",
        "Glm",
        Glm,
        Glm::new(GlmCfg {
            family: GlmFamily::Poisson,
            link: GlmLink::Sqrt,
            n_targets: 1,
            ..glm_cfg(15)
        })
        .unwrap(),
        K,
        Targets::Positive(1),
        40
    )
}

/// The adaptive refit sliding at its room (docs/PLAN.md task 815): room for
/// 12 rows a target, below the first check's 16, so the buffer fills it
/// before any check has read a replay and freezes its oldest 3 rows; saved
/// after 24 rows (about 20 learned), the frozen rows' sums beside the rows
/// held, and the check at 32 learned rows met after the save.
pub(super) fn slide() -> Case {
    case!(
        "glm_slide",
        "Glm",
        Glm,
        Glm::new(GlmCfg {
            adaptive_refit: true,
            max_state_bytes: Some(8 * 2 * (K as u64 + 2) * 12),
            ..glm_cfg(0)
        })
        .unwrap(),
        K,
        Targets::Positive(2),
        24
    )
}

/// The binomial's logit judged by its probability's expected error past
/// `max_se`: the setting and the sums it reads, saved where the rows after
/// it hold both some served past the limit and some withheld.
pub(super) fn se_gate() -> Case {
    case!(
        "glm_se_gate",
        "Glm",
        Glm,
        Glm::new(GlmCfg {
            family: GlmFamily::Binomial,
            link: GlmLink::Logit,
            n_targets: 1,
            standardize: Some(true),
            emit_se_eta: true,
            se_gate: GlmSeGate::Probability,
            ..glm_cfg(20)
        })
        .unwrap(),
        K,
        Targets::Binary,
        100
    )
}

/// A target at its start beside one past it (docs/PLAN.md task 900): a
/// Poisson with no refit, its second target null until the last row before
/// the save, whose one count identifies its level. The next row finds one
/// row's history, which only the flag keeps from starting it again.
pub(super) fn starting() -> Case {
    case!(
        "glm_starting",
        "Glm",
        Glm,
        Glm::new(GlmCfg {
            family: GlmFamily::Poisson,
            max_step: 1.0,
            ..glm_cfg(0)
        })
        .unwrap(),
        K,
        Targets::PositiveGap(2, 0, 19),
        20
    )
}
