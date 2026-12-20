// ---------------------------------------------------------------------------
// ordinal: cumulative-link regression (PLAN 809)
// ---------------------------------------------------------------------------

/// `ordinal` on this file's streams: two classes (the binary label the
/// probes draw), the half-life of 20 rows, and a start's room of 32 rows.
/// The rows a half-life of 20 holds, a Kish count of about 58, never place
/// a threshold at an even share to a quarter on the log-odds scale (16 / (½
/// · ½) = 64 is needed), so the start commits at its room here, which a
/// small cap brings within the probes' 400 rows.
fn ordinal_cfg() -> OrdinalCfg {
    OrdinalCfg {
        n_features: K,
        n_classes: 2,
        decay: decay(),
        max_state_bytes: Some(8 * (K as u64 + 3) * 32),
        ..OrdinalCfg::default()
    }
}

/// Three classes, the probit, an offset column after the features, and a
/// floor on the weight.
fn ordinal_probit_cfg() -> OrdinalCfg {
    OrdinalCfg {
        n_classes: 3,
        link: OrdinalLink::Probit,
        min_weight: 3.0,
        ..ordinal_cfg()
    }
}

#[test]
fn ordinal() {
    for cfg in [ordinal_cfg(), ordinal_probit_cfg()] {
        let m = Ordinal::new(cfg.clone()).unwrap();
        assert_eq!((m.n_targets(), m.n_features(), m.n_outputs()), (1, K, 1 + cfg.n_classes));
        let r = probe_with(m, 1, Some(&Ordinal::n_eff));
        assert_eq!(r.kind, "ordinal");
        assert_eq!(r.pred_len, 1 + cfg.n_classes);
        assert!(r.roundtrips);
        assert_eq!(r.n_eff[0], 0.0);
        assert_eq!(r.n_eff[1], 1.0);
        assert!((r.after_gap - (r.before_gap * 0.5f64.powi(10) + 1.0)).abs() < 1e-9);
    }
}

#[test]
fn ordinal_predict_is_the_step() {
    for cfg in [ordinal_cfg(), ordinal_probit_cfg()] {
        predict_is_the_step_without_the_step(move || Ordinal::new(cfg.clone()).unwrap(), 1, true);
    }
    let cloglog = OrdinalCfg {
        link: OrdinalLink::Cloglog,
        ..ordinal_cfg()
    };
    predict_is_the_step_without_the_step(move || Ordinal::new(cloglog.clone()).unwrap(), 1, true);
}

/// A row at the bound is a row like any other to a fit of the classes: its
/// probabilities stay numbers, and the fit runs on.
#[test]
fn ordinal_recovers_from_bounded_extremes() {
    let mut rows = bounded_script(1);
    for r in &mut rows {
        r.y = vec![r.y[0].map(|v| f64::from(v > 0.0))];
    }
    stays_finite_over(&rows, || Ordinal::new(ordinal_cfg()).unwrap());
}

#[test]
fn ordinal_zero_weight_rows_under_every_setting() {
    for cfg in [ordinal_cfg(), ordinal_probit_cfg()] {
        let build = move || Ordinal::new(cfg.clone()).unwrap();
        for level in [0.0, 1e3, -1e3] {
            zero_weight_rows_leave_no_nan(&build, 1, true, "ordinal", level);
        }
        a_zero_weight_row_past_the_underflow_forgets(&build, 1, true, "ordinal", HALFLIFE);
    }
}
