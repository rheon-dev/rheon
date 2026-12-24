// ---------------------------------------------------------------------------
// ordinal: cumulative-link regression (PLAN 809)
// ---------------------------------------------------------------------------

/// `ordinal` on this file's streams: two classes (the binary label the
/// probes draw) and the half-life of 20 rows, at the default cap. The rows
/// a half-life of 20 holds, a Kish count of about 58, never place a
/// threshold at an even share to a quarter on the log-odds scale (16 / (½ ·
/// ½) = 64 is needed); the decay's plateau ends the start instead, within
/// the probes' 400 rows.
fn ordinal_cfg() -> OrdinalCfg {
    OrdinalCfg {
        n_features: K,
        n_classes: 2,
        decay: decay(),
        ..OrdinalCfg::default()
    }
}

/// The probit and a floor on the weight. Two classes still: a third the
/// binary label never takes would leave its threshold with no row above
/// it, and every prediction withheld.
fn ordinal_probit_cfg() -> OrdinalCfg {
    OrdinalCfg {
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

/// The parity on a gate that reads every row and withholds none: the
/// probes' binary label all but separates on its features, and the default
/// gate withholds most of such a stream, as `multinomial`'s does. A `max_se`
/// of 1,000 keeps every solve the gate makes, the factor formed from the
/// state included.
#[test]
fn ordinal_predict_is_the_step() {
    let open = |cfg: OrdinalCfg| OrdinalCfg { max_se: 1e3, ..cfg };
    for cfg in [ordinal_cfg(), ordinal_probit_cfg()].map(open) {
        predict_is_the_step_without_the_step(move || Ordinal::new(cfg.clone()).unwrap(), 1, true);
    }
    let cloglog = OrdinalCfg {
        link: OrdinalLink::Cloglog,
        ..open(ordinal_cfg())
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
