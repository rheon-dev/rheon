//! `RobustCfg`: the bytes a configuration is saved as hold every field it has
//! set, at every combination of the three that are written only when set; the
//! values `validate` refuses on each side of its bounds; and the two small
//! reads other code takes from it, its `kind` and `first_solve_at`.

use super::*;

fn huber() -> RobustCfg {
    RobustCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        loss: RobustLoss::Huber { delta: 1.5 },
        ridge: 0.5,
        standardize: false,
        min_weight: 3.0,
        solve_every: 0.0,
        max_rows_between_solves: u32::MAX,
        solve_share: None,
        quantile_eps: 1e-3,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

fn quantile(tau: f64) -> RobustCfg {
    RobustCfg {
        loss: RobustLoss::Quantile { tau },
        ..huber()
    }
}

/// Every combination of the three trailing fields reads back as it was saved,
/// from the positional form and from the named one, and the positional form's
/// header counts the fields it holds.
#[test]
fn a_configuration_reads_back_whichever_optional_fields_it_sets() {
    for norm in [crate::HuberNorm::Huber, crate::HuberNorm::Tukey] {
        for max_state_bytes in [None, Some(4096_u64)] {
            for refit_clock in [None, Some(12.5)] {
                let cfg = RobustCfg {
                    norm,
                    max_state_bytes,
                    refit_clock,
                    ..huber()
                };
                let bytes = rmp_serde::to_vec(&cfg).expect("encodes");
                let back: RobustCfg = rmp_serde::from_slice(&bytes).expect("decodes");
                assert_eq!(back, cfg, "{norm:?} {max_state_bytes:?} {refit_clock:?}");

                let named = rmp_serde::to_vec_named(&cfg).expect("encodes by name");
                let back: RobustCfg = rmp_serde::from_slice(&named).expect("decodes by name");
                assert_eq!(back, cfg, "{norm:?} {max_state_bytes:?} {refit_clock:?}");

                // Twenty fields are always written; a later one is written
                // when it is set, or a field after it is.
                let custom = usize::from(!norm.is_huber());
                let cap = usize::from(custom == 1 || max_state_bytes.is_some());
                let clock = usize::from(cap == 1 || refit_clock.is_some());
                let count = 20 + clock + cap + custom;
                // A msgpack array header: fixarray under 16, array16 above.
                assert_eq!(bytes[0], 0xdc, "{count} fields need a two-byte length");
                let held = usize::from(u16::from_be_bytes([bytes[1], bytes[2]]));
                assert_eq!(held, count, "{norm:?} {max_state_bytes:?} {refit_clock:?}");
            }
        }
    }
}

fn refused(cfg: &RobustCfg, word: &str) -> bool {
    match cfg.validate() {
        Err(e) => e.contains(word),
        Ok(()) => false,
    }
}

#[test]
fn a_quantile_is_refused_at_and_past_both_ends() {
    assert_eq!(quantile(0.5).validate(), Ok(()));
    assert_eq!(quantile(1e-9).validate(), Ok(()));
    assert_eq!(quantile(1.0 - 1e-9).validate(), Ok(()));
    for tau in [0.0, 1.0, -0.25, 1.25, f64::NAN] {
        assert!(refused(&quantile(tau), "quantile must be"), "tau = {tau}");
    }
}

#[test]
fn a_ridge_is_finite_and_at_least_zero() {
    let at = |ridge| RobustCfg { ridge, ..huber() };
    assert_eq!(at(0.0).validate(), Ok(()));
    assert_eq!(at(2.0).validate(), Ok(()));
    for ridge in [-1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        assert!(refused(&at(ridge), "ridge must be"), "ridge = {ridge}");
    }
}

#[test]
fn a_band_floor_is_finite_and_above_zero() {
    let at = |quantile_eps| RobustCfg {
        quantile_eps,
        ..quantile(0.5)
    };
    assert_eq!(at(1e-6).validate(), Ok(()));
    assert_eq!(at(0.3).validate(), Ok(()));
    for eps in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(refused(&at(eps), "quantile_eps must be"), "eps = {eps}");
    }
}

#[test]
fn a_loss_is_named_as_a_spec_names_it() {
    assert_eq!(huber().kind(), "huber");
    assert_eq!(quantile(0.5).kind(), "quantile");
}

/// A gate that holds learning back fires the first solve at `min_weight`; one
/// that only holds the output back fires none from the weight.
#[test]
fn the_first_solve_waits_for_min_weight_only_where_it_holds_learning() {
    let mut cfg = huber();
    cfg.min_weight_holds_learning = true;
    assert_eq!(cfg.first_solve_at(), 3.0);
    cfg.min_weight_holds_learning = false;
    assert_eq!(cfg.first_solve_at(), f64::INFINITY);
}
