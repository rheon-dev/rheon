// ---------------------------------------------------------------------------
// fm: the factorization machine, plain and field-aware (PLAN 813)
// ---------------------------------------------------------------------------

/// `fm` with every option that changes the layout off, at its defaults.
fn fm_cfg() -> FmCfg {
    FmCfg {
        n_features: K,
        n_targets: 2,
        decay: decay(),
        n_factors: 3,
        seed: 11,
        min_weight: 3.0,
        ..FmCfg::default()
    }
}

/// The field-aware form at a constant rate: the other layout and the other
/// rate.
fn fm_ffm_cfg() -> FmCfg {
    FmCfg {
        fields: Some(vec![0, 1]),
        schedule: LearningRate::Constant,
        learning_rate: 0.05,
        ..fm_cfg()
    }
}

#[test]
fn fm() {
    for cfg in [fm_cfg(), fm_ffm_cfg()] {
        let r = probe_with(Fm::new(cfg.clone()).unwrap(), 2, Some(&Fm::n_eff));
        check(&r, "fm", 2, 1);
        let r = probe_noisy(Fm::new(cfg).unwrap(), 2, Some(&Fm::n_eff));
        check(&r, "fm", 2, 1);
    }
}

#[test]
fn fm_predict_is_the_step() {
    for cfg in [
        fm_cfg(),
        fm_ffm_cfg(),
        FmCfg {
            schedule: LearningRate::InvScaling { power: 0.5 },
            ..fm_cfg()
        },
        FmCfg {
            loss: FmLoss::Logistic,
            schedule: LearningRate::InvScaling { power: 0.5 },
            ..fm_cfg()
        },
    ] {
        let binary = cfg.loss == FmLoss::Logistic;
        predict_is_the_step_without_the_step(move || Fm::new(cfg.clone()).unwrap(), 2, binary);
    }
}

#[test]
fn fm_recovers_from_bounded_extremes() {
    // Nonconvex: two histories settle on two factorizations, so the twin's
    // answer is no property they share; the fit to a noiseless line is.
    recovers_from_bounded_extremes(|| Fm::new(fm_cfg()).unwrap(), 2, Recovery::Tube(2e-2));
    recovers_from_bounded_extremes(|| Fm::new(fm_ffm_cfg()).unwrap(), 2, Recovery::Tube(2e-2));
}
