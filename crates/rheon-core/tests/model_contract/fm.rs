// ---------------------------------------------------------------------------
// fm: the factorization machine, plain and field-aware (PLAN 813)
// ---------------------------------------------------------------------------

/// `fm` with every option that changes the layout off. The gradient's cap is
/// 1: a row at the bound then moves no parameter by more than the rate, so
/// the latents an extreme row leaves are ones a nice row can bring back
/// (at the default cap of 1e3 one such row moves a latent by 10 rates' worth
/// of a thousand, and a nonconvex step from there need not come back).
fn fm_cfg() -> FmCfg {
    FmCfg {
        n_features: K,
        n_targets: 2,
        decay: decay(),
        n_factors: 3,
        learning_rate: 0.05,
        clip_gradient: 1.0,
        seed: 11,
        min_weight: 3.0,
        ..FmCfg::default()
    }
}

/// The field-aware form under AdaGrad: the other layout and the other sums.
fn fm_ffm_cfg() -> FmCfg {
    FmCfg {
        fields: Some(vec![0, 1]),
        schedule: LearningRate::AdaGrad,
        // AdaGrad's sums decayed at a half-life of 20 rows keep its step
        // near `lr / √29` of a unit gradient's sign: 0.02 leaves a floor
        // the tube below holds.
        learning_rate: 0.02,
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

#[test]
fn fm_zero_weight_rows_under_every_setting() {
    for cfg in [
        fm_cfg(),
        fm_ffm_cfg(),
        FmCfg {
            schedule: LearningRate::InvScaling { power: 0.5 },
            ..fm_cfg()
        },
    ] {
        let build = move || Fm::new(cfg.clone()).unwrap();
        for level in [0.0, 1e3, -1e3] {
            zero_weight_rows_leave_no_nan(&build, 2, false, "fm", level);
        }
        a_zero_weight_row_past_the_underflow_forgets(&build, 2, false, "fm", HALFLIFE);
    }
}
