//! What a wrapper asks of its base learner, whatever its kind.

use super::*;
use crate::ensemble::bagging::{OnlineBaggingRegressor, OnlineBaggingRegressorCfg};
use crate::isotonic::OutOfBounds;
use crate::{
    Decay, EwRidgeCfg, IsotonicCfg, KernelKind, KrlsCfg, LearningRate, SgdCfg, SgdLoss, TargetGaps,
    WindowClosed,
};

fn ewridge(ridge: f64) -> EnsembleBase {
    let m = EwRidge::new(EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        ridge: vec![ridge],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        solve_share: None,
        max_rows_between_solves: 1,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    });
    EnsembleBase::EwRidge(Box::new(m.unwrap()))
}

/// Huber `sgd`, holding its first `refit_rows` rows to refit; 0 is no refit.
fn sgd(refit_rows: u32) -> EnsembleBase {
    let m = Sgd::new(SgdCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        loss: SgdLoss::Huber { delta: 1.345 },
        learning_rate: 0.05,
        schedule: LearningRate::Constant,
        l2: 0.0,
        min_weight: 0.0,
        clip_gradient: 1e12,
        constraint: None,
        standardize: false,
        strict_binary: false,
        huber_scale: crate::HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows,
        min_weight_holds_learning: false,
        target_spread: false,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        l1: 0.0,
        average: false,
        invariant: false,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    });
    EnsembleBase::Sgd(Box::new(m.unwrap()))
}

fn krls(max_atoms: usize) -> Box<Krls> {
    let m = Krls::new(KrlsCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        kernel: KernelKind::Rbf,
        gamma: Some(0.5),
        scale_precision: None,
        scale_drift_factor: None,
        degree: None,
        coef0: None,
        ridge: 0.25,
        max_atoms: Some(max_atoms),
        ald_threshold: Some(1e-3),
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        emit_n_atoms: false,
        max_state_bytes: None,
    });
    Box::new(m.unwrap())
}

fn isotonic() -> EnsembleBase {
    isotonic_under(Decay::Halflife(f64::INFINITY))
}

fn isotonic_under(decay: Decay) -> EnsembleBase {
    let m = Isotonic::new(IsotonicCfg {
        n_targets: 1,
        increasing: true,
        y_min: None,
        y_max: None,
        out_of_bounds: OutOfBounds::Nan,
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay,
        max_state_bytes: None,
    });
    EnsembleBase::Isotonic(Box::new(m.unwrap()))
}

/// An `sgd` base has a refit of its first rows only where it holds rows for
/// one; with none it has no room to be given, as `ewridge` has none.
#[test]
fn an_sgd_base_has_a_refit_room_only_with_a_refit() {
    let share = 1 << 20;
    assert_eq!(sgd(0).refit_room(share), None);
    assert_eq!(ewridge(0.1).refit_room(share), None);
    let room = sgd(50).refit_room(share).unwrap();
    assert!(room > 0 && room < share, "{room}");
}

/// Two bases hold the same settings where they are of one kind and their
/// configurations are equal.
#[test]
fn bases_of_other_settings_or_kinds_are_not_the_same() {
    assert!(ewridge(0.1).same_settings(&ewridge(0.1)));
    assert!(!ewridge(0.1).same_settings(&ewridge(0.2)));
    assert!(sgd(50).same_settings(&sgd(50)));
    assert!(!sgd(50).same_settings(&sgd(0)));
    assert!(!ewridge(0.1).same_settings(&sgd(0)));
    assert!(!sgd(0).same_settings(&ewridge(0.1)));
}

/// A `krls` base says how to fit a share its dictionary does not: the most
/// atoms the share holds, here what a dictionary of 10 reserves. A base
/// whose size no setting bounds says nothing.
#[test]
fn a_krls_base_names_the_atoms_a_share_holds() {
    let share = EnsembleMember::member_reserved_bytes(&*krls(10));
    let base = EnsembleBase::Krls(krls(150));
    assert_eq!(
        base.member_lower(share).as_deref(),
        Some("lower max_atoms in base to at most 10")
    );
    assert_eq!(ewridge(0.1).member_lower(share), None);
}

/// A fresh base has said no warning; one marked warned has, where its kind
/// keeps the mark.
#[test]
fn a_base_is_warned_only_once_marked() {
    for base in [isotonic(), ewridge(0.1), sgd(0)] {
        assert!(!base.member_warned(), "{}", base.kind());
    }
    let mut base = isotonic();
    base.member_mark_warned();
    assert!(base.member_warned());
}

/// A bag's weight is its base's own to the bit, which `isotonic` decays by the
/// power it takes on every platform. The steps all differ, so that some meet a
/// row where the platform's own power is another double: under `lam` on macOS,
/// at the least.
#[test]
fn a_bag_weighs_its_rows_by_its_bases_own_decay() {
    let mut parted = 0;
    for decay in [Decay::Halflife(37.3), Decay::Lam(0.97)] {
        let mut alone = isotonic_under(decay);
        let cfg = OnlineBaggingRegressorCfg {
            n_models: 2,
            decay,
            ..OnlineBaggingRegressorCfg::default()
        };
        let mut bag = OnlineBaggingRegressor::new(cfg, isotonic_under(decay)).unwrap();
        let mut out = Step::default();
        for i in 0..2000 {
            let (x, d) = ([f64::from(i % 7)], 0.3 + f64::from(i) * 0.00137);
            let y = [(i % 5 > 0).then_some(x[0])];
            parted += i32::from(decay.factor(d).to_bits() != decay.portable_factor(d).to_bits());
            alone.member_step_into(&x, &y, d, 1.0, &mut out);
            let want = out.n_eff;
            bag.step_into(&x, &y, d, 1.0, &mut out);
            assert_eq!(out.n_eff.to_bits(), want.to_bits(), "{decay:?} row {i}");
        }
    }
    println!("the two powers part on {parted} steps");
    assert!(parted > 0 || !cfg!(target_os = "macos"));
}
