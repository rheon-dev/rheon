//! State fixture cases for `bocpd` birth-level prior (`REG-01`) and `gmm`
//! (both legacy absolute `reg_covar=1e-6` for v73 conversion and variance-relative
//! `reg_covar="scale"` for `REG-05`), kept in a submodule to hold `cases/mod.rs`
//! under the repository's source-file byte cap.

use super::*;

pub(super) fn cases() -> Vec<Case> {
    vec![
        // Birth-level prior (review 2026-12-11, REG-01; schema 74): each
        // newborn run carries its own birth-level prior mean, with kappa_0=0.01.
        case!(
            "bocpd_birth",
            "Bocpd",
            Bocpd,
            Bocpd::new(BocpdCfg {
                prior_kappa: 0.01,
                prior_scale: None,
                extras: Some(Box::new(rheon_core::BocpdCfgExtras {
                    prior_level: rheon_core::BocpdPriorLevel::Birth,
                    ..Default::default()
                })),
                ..bocpd_cfg()
            })
            .unwrap(),
            K,
            Targets::None,
            40
        ),
        // Runs kept too light for `prune_below` by `max_break_date_error`
        // (PLAN 987; schema 78), at 8 features that step every 12 rows: runs
        // marked as light at the save, and the times one became the likeliest.
        case!(
            "bocpd_spaced",
            "Bocpd",
            Bocpd,
            Bocpd::new(BocpdCfg {
                n_features: 8,
                prior_kappa: 0.001,
                prior_scale: Some(vec![10.0]),
                hazard_on_clock: false,
                extras: Some(Box::new(rheon_core::BocpdCfgExtras {
                    prior_level: rheon_core::BocpdPriorLevel::Birth,
                    max_break_date_error: Some(0.3),
                    ..Default::default()
                })),
                ..bocpd_cfg()
            })
            .unwrap(),
            8,
            Targets::None,
            42
        ),
        // The same under a cap of five runs, fewer than the tolerance asks for:
        // the rows on which the cap took one it would have kept.
        case!(
            "bocpd_spaced_capped",
            "Bocpd",
            Bocpd,
            Bocpd::new(BocpdCfg {
                n_features: 8,
                prior_kappa: 0.001,
                prior_scale: Some(vec![10.0]),
                hazard_on_clock: false,
                extras: Some(Box::new(rheon_core::BocpdCfgExtras {
                    prior_level: rheon_core::BocpdPriorLevel::Birth,
                    max_break_date_error: Some(0.3),
                    max_state_bytes: Some(5 * 8 * (3 + 4 * 8)),
                    ..Default::default()
                })),
                ..bocpd_cfg()
            })
            .unwrap(),
            8,
            Targets::None,
            42
        ),
        // The full prior of `BocpdStart::Shrunk`, made from the first rows and
        // saved with its degrees of freedom (schema 78), and the same model
        // while it still holds them.
        case!(
            "bocpd_start",
            "Bocpd",
            Bocpd,
            Bocpd::new(bocpd_start_cfg()).unwrap(),
            K,
            Targets::None,
            40
        ),
        case!(
            "bocpd_start_warming",
            "Bocpd",
            Bocpd,
            Bocpd::new(bocpd_start_cfg()).unwrap(),
            K,
            Targets::None,
            6
        ),
        // A mixture of one full component, started within the rows: its
        // components' weight, means and co-moments.
        case!(
            "gmm",
            "Gmm",
            Gmm,
            Gmm::new(GmmCfg {
                decay: decay(),
                reg_covar: rheon_core::GmmRegCovar::Absolute(1e-6),
                ..GmmCfg::new(3, 1, GmmCovariance::Full)
            })
            .unwrap(),
            3,
            Targets::None,
            40
        ),
        // Variance-relative `reg_covar="scale"` (review 2026-12-11, REG-05;
        // schema 74): per-feature floor vector fixed at the start for full,
        // and mean-variance floor for spherical.
        case!(
            "gmm_scale",
            "Gmm",
            Gmm,
            Gmm::new(GmmCfg {
                decay: decay(),
                ..GmmCfg::new(3, 1, GmmCovariance::Full)
            })
            .unwrap(),
            3,
            Targets::None,
            40
        ),
        case!(
            "gmm_scale_spherical",
            "Gmm",
            Gmm,
            Gmm::new(GmmCfg {
                decay: decay(),
                ..GmmCfg::new(3, 1, GmmCovariance::Spherical)
            })
            .unwrap(),
            3,
            Targets::None,
            40
        ),
        // One spherical component and one tied, started within the rows:
        // the spherical's `k` variances, and tied's pooled covariance beside
        // each component's weight and mean.
        case!(
            "gmm_spherical",
            "Gmm",
            Gmm,
            Gmm::new(GmmCfg {
                decay: decay(),
                reg_covar: rheon_core::GmmRegCovar::Absolute(1e-6),
                ..GmmCfg::new(3, 1, GmmCovariance::Spherical)
            })
            .unwrap(),
            3,
            Targets::None,
            40
        ),
        case!(
            "gmm_tied",
            "Gmm",
            Gmm,
            Gmm::new(GmmCfg {
                decay: decay(),
                reg_covar: rheon_core::GmmRegCovar::Absolute(1e-6),
                ..GmmCfg::new(3, 1, GmmCovariance::Tied)
            })
            .unwrap(),
            3,
            Targets::None,
            40
        ),
        // Two tied components at a `delta_bic` of 0 over the two blobs the
        // rows' shifts make, started within the rows: the pooled covariance
        // takes both components' steps, each row's at its responsibility
        // (PLAN 641).
        case!(
            "gmm_tied_pair",
            "Gmm",
            Gmm,
            Gmm::new(GmmCfg {
                decay: decay(),
                reg_covar: rheon_core::GmmRegCovar::Absolute(1e-6),
                delta_bic: 0.0,
                ..GmmCfg::new(3, 2, GmmCovariance::Tied)
            })
            .unwrap(),
            3,
            Targets::None,
            200
        ),
        // A buffer of 60 rows, full, of eight components it cannot yet
        // identify: it keeps its newest rows and tries on each renewal, the
        // rows since its last try written (review 584 M19-3).
        case!(
            "gmm_full_buffer",
            "Gmm",
            Gmm,
            Gmm::new({
                let c = GmmCfg {
                    decay: decay(),
                    reg_covar: rheon_core::GmmRegCovar::Absolute(1e-6),
                    ..GmmCfg::new(3, 8, GmmCovariance::Diag)
                };
                GmmCfg {
                    max_state_bytes: c.fixed_bytes() + 60 * 32,
                    ..c
                }
            })
            .unwrap(),
            3,
            Targets::None,
            80
        ),
        // One diagonal component, started within the rows (review 584
        // M19-14: `Comps::Diag` was in no fixture).
        case!(
            "gmm_diag",
            "Gmm",
            Gmm,
            Gmm::new(GmmCfg {
                decay: decay(),
                reg_covar: rheon_core::GmmRegCovar::Absolute(1e-6),
                ..GmmCfg::new(3, 1, GmmCovariance::Diag)
            })
            .unwrap(),
            3,
            Targets::None,
            40
        ),
        // Two diagonal components over 40 rows of one blob: identified at
        // the last try (twenty rows each, past the six parameters each
        // carries) and not separated, so the start's buffer and its last
        // try's two fits. A fit its rows do not identify is not kept
        // (review 584 M19-1), so the buffer's fits are of an identified one.
        case!(
            "gmm_buffer",
            "Gmm",
            Gmm,
            Gmm::new(GmmCfg {
                decay: decay(),
                reg_covar: rheon_core::GmmRegCovar::Absolute(1e-6),
                ..GmmCfg::new(3, 2, GmmCovariance::Diag)
            })
            .unwrap(),
            3,
            Targets::None,
            40
        ),
        // Two diagonal components at a `delta_bic` of 0 over 100 rows of the
        // two blobs the rows' shifts make: a try past BIC and its held-out
        // test that has not yet stopped moving, so the count of held-out
        // tests that spends its evidence is written above 0 (review X1-6).
        case!(
            "gmm_held_out",
            "Gmm",
            Gmm,
            Gmm::new(GmmCfg {
                decay: decay(),
                reg_covar: rheon_core::GmmRegCovar::Absolute(1e-6),
                delta_bic: 0.0,
                ..GmmCfg::new(3, 2, GmmCovariance::Diag)
            })
            .unwrap(),
            3,
            Targets::None,
            100
        ),
    ]
}

/// A full covariance whose prior the first rows set as the specs' defaults
/// have it.
fn bocpd_start_cfg() -> BocpdCfg {
    BocpdCfg {
        emission: BocpdEmission::Gaussian,
        prior_kappa: 0.01,
        prior_nu: None,
        prior_scale: None,
        hazard_on_clock: false,
        extras: Some(Box::new(rheon_core::BocpdCfgExtras {
            prior_level: rheon_core::BocpdPriorLevel::Birth,
            max_break_date_error: Some(0.5),
            warm_outlier_threshold: Some(4.0),
            start: rheon_core::BocpdStart::Shrunk,
            ..Default::default()
        })),
        ..bocpd_cfg()
    }
}
