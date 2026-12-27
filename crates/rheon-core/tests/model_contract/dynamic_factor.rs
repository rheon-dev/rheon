// The dynamic factor model's probes (PLAN 811): the contract on an
// estimated model and one at given parameters, the step against `predict`,
// and the bounded extremes.

fn dynamic_factor_cfg() -> DynamicFactorCfg {
    DynamicFactorCfg {
        n_targets: 3,
        n_factors: 1,
        factor_order: 1,
        fit_intercept: true,
        params: None,
        smooth_lag: Some(2),
        decay: decay(),
        min_weight: 0.0,
        max_state_bytes: None,
    }
}

/// One factor of an AR(1) at 0.5 on three series, statsmodels' order.
fn dynamic_factor_given_cfg() -> DynamicFactorCfg {
    let flat = [1.0, -0.5, 0.8, 0.5, 1.0, 1.5, 0.3, 0.2, 0.4, 0.5];
    DynamicFactorCfg {
        params: Some(DynamicFactorParams::from_flat(&flat, 3, 1, 1, true).unwrap()),
        decay: Decay::Lam(1.0),
        ..dynamic_factor_cfg()
    }
}

#[test]
fn dynamic_factor() {
    // Three series, one factor: a prediction a series, the filtered
    // factor, the smoothed one, and `n_eff` the decayed weight (rule 8).
    let m = DynamicFactor::new(dynamic_factor_cfg()).unwrap();
    assert_eq!(m.n_features(), 0, "dynamic_factor reads no features");
    assert_eq!(m.n_outputs(), 5);
    let r = probe_noisy(m, 3, Some(&DynamicFactor::n_eff));
    // And the noiseless line, on which no start is accepted: its weight
    // takes the gap's decay whole, there being no fit to keep.
    let line = probe_windowed(
        DynamicFactor::new(dynamic_factor_cfg()).unwrap(),
        3,
        Some(&DynamicFactor::n_eff),
    );
    assert!(line.roundtrips);
    let two = 0.5f64.powf(1.0 / HALFLIFE) + 1.0;
    assert_eq!(line.n_eff[..2], [0.0, 1.0]);
    assert!((line.n_eff[2] - two).abs() < 1e-12);
    let want = line.before_gap * 0.5f64.powi(10) + 1.0;
    assert!((line.after_gap - want).abs() < 1e-9);
    assert_eq!(r.kind, "dynamic_factor");
    assert_eq!(r.n_targets, 3);
    assert_eq!(r.pred_len, 5);
    assert!(r.roundtrips);
    // At given parameters nothing is estimated and nothing decays (a decay
    // beside them is refused), so `n_eff` sums the weights: rule 8's
    // undecayed recursion, held here as `NO_DECAY` holds it per kind.
    let m = DynamicFactor::new(dynamic_factor_given_cfg()).unwrap();
    let r = probe_windowed(m, 3, Some(&DynamicFactor::n_eff));
    assert_eq!(r.n_eff, vec![0.0, 1.0, 2.0, 40.0]);
    assert_eq!(r.after_gap, r.before_gap + 1.0);
    assert!(r.roundtrips);
}

#[test]
fn dynamic_factor_predict_is_the_step() {
    // The smoothed slots are a learned row's alone, NaN in `predict`: the
    // parity is read without a smoother.
    predict_is_the_step_without_the_step(
        || {
            DynamicFactor::new(DynamicFactorCfg {
                smooth_lag: None,
                ..dynamic_factor_given_cfg()
            })
            .unwrap()
        },
        3,
        false,
    );
    predict_is_the_step_without_the_step(
        || {
            DynamicFactor::new(DynamicFactorCfg {
                smooth_lag: None,
                ..dynamic_factor_cfg()
            })
            .unwrap()
        },
        3,
        false,
    );
}

#[test]
fn dynamic_factor_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(3), || {
        DynamicFactor::new(dynamic_factor_cfg()).unwrap()
    });
}
