// ---------------------------------------------------------------------------
// tobit: censored regression in Olsen's parametrisation (PLAN 812)
// ---------------------------------------------------------------------------

/// Left censored at 0 under the probes' decay: the probes' targets sit on
/// both sides of the limit, so the start fits a censored likelihood.
fn tobit_cfg() -> TobitCfg {
    TobitCfg {
        n_features: K,
        n_targets: 2,
        decay: decay(),
        left: Some(0.0),
        ..TobitCfg::default()
    }
}

/// Censored at two fixed limits, both inside the probes' targets.
fn tobit_two_cfg() -> TobitCfg {
    TobitCfg {
        left: Some(-1.0),
        right: Some(2.0),
        ..tobit_cfg()
    }
}

#[test]
fn tobit() {
    for cfg in [tobit_cfg(), tobit_two_cfg()] {
        let r = probe_with(Tobit::new(cfg.clone()).unwrap(), 2, Some(&Tobit::n_eff));
        check(&r, "tobit", 2, 1);
        let r = probe_noisy(Tobit::new(cfg).unwrap(), 2, Some(&Tobit::n_eff));
        check(&r, "tobit", 2, 1);
    }
}

#[test]
fn tobit_predict_is_the_step() {
    // A target waits until its rows identify and fit the likelihood: the
    // parity counts a row whose slots wait under a named reason.
    let waits: Waits<'_, Tobit> = &|m, j| (!m.started(j)).then_some("waiting");
    for cfg in [tobit_cfg(), tobit_two_cfg()] {
        predict_is_the_step_naming_waits(
            || Tobit::new(cfg.clone()).unwrap(),
            2,
            false,
            Some(waits),
            None,
            HALFLIFE,
        );
    }
}

#[test]
fn tobit_recovers_from_bounded_extremes() {
    stays_finite_over(&bounded_script(2), || Tobit::new(tobit_cfg()).unwrap());
    stays_finite_over(&bounded_script(2), || {
        Tobit::new(tobit_two_cfg()).unwrap()
    });
}

#[test]
fn tobit_zero_weight_rows_under_every_setting() {
    for cfg in [tobit_cfg(), tobit_two_cfg()] {
        let build = move || Tobit::new(cfg.clone()).unwrap();
        for level in [0.0, 1e3, -1e3] {
            zero_weight_rows_leave_no_nan(&build, 2, false, "tobit", level);
        }
        a_zero_weight_row_past_the_underflow_forgets(&build, 2, false, "tobit", HALFLIFE);
    }
}
