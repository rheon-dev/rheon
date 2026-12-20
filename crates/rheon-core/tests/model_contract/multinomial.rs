// ---------------------------------------------------------------------------
// multinomial: softmax logistic regression (PLAN 807)
// ---------------------------------------------------------------------------

/// `multinomial` on this file's streams: two classes (the binary label the
/// probes draw) and the half-life of 20 rows, at the default cap. The rows a
/// half-life of 20 holds, a Kish count of about 58, never place a class's
/// level at an even share to a quarter on the log-odds scale (16 / (½ · ½) =
/// 64 is needed); the decay's plateau ends the start instead, within the
/// probes' 400 rows.
fn multinomial_cfg() -> MultinomialCfg {
    MultinomialCfg {
        n_features: K,
        n_classes: 2,
        decay: decay(),
        ..MultinomialCfg::default()
    }
}

/// No intercept, and a floor on the weight. Two classes still: a third the
/// binary label never takes would leave its share on the prior alone, and
/// every prediction withheld.
fn multinomial_no_intercept_cfg() -> MultinomialCfg {
    MultinomialCfg {
        fit_intercept: false,
        min_weight: 3.0,
        ..multinomial_cfg()
    }
}

/// Three classes the binary label takes two of: every row is withheld,
/// and named, while the third has no row.
fn multinomial_empty_class_cfg() -> MultinomialCfg {
    MultinomialCfg {
        n_classes: 3,
        ..multinomial_cfg()
    }
}

#[test]
fn multinomial() {
    for cfg in [multinomial_cfg(), multinomial_no_intercept_cfg()] {
        let m = Multinomial::new(cfg.clone()).unwrap();
        assert_eq!(
            (m.n_targets(), m.n_features(), m.n_outputs()),
            (1, K, 1 + cfg.n_classes)
        );
        let r = probe_with(m, 1, Some(&Multinomial::n_eff));
        assert_eq!(r.kind, "multinomial");
        assert_eq!(r.pred_len, 1 + cfg.n_classes);
        assert!(r.roundtrips);
        assert_eq!(r.n_eff[0], 0.0);
        assert_eq!(r.n_eff[1], 1.0);
        assert!((r.after_gap - (r.before_gap * 0.5f64.powi(10) + 1.0)).abs() < 1e-9);
    }
}

/// The parity on a gate that reads every row but withholds almost none: the
/// probes' binary label is a slope of 1 over features of ±3 with noise of
/// 0.1, all but separated, so once the start's ridge has faded the decayed
/// likelihood's slopes grow row by row and the default gate withholds the
/// most of the stream, as it should (the test below holds that). A
/// `max_se` of 1,000 keeps every solve the gate makes, the factor formed
/// from the state included.
#[test]
fn multinomial_predict_is_the_step() {
    for cfg in [multinomial_cfg(), multinomial_no_intercept_cfg()] {
        let cfg = MultinomialCfg { max_se: 1e3, ..cfg };
        predict_is_the_step_without_the_step(
            move || Multinomial::new(cfg.clone()).unwrap(),
            1,
            true,
        );
    }
}

/// A row at the bound is a row like any other to a fit of the classes: its
/// probabilities stay numbers, and the fit runs on.
#[test]
fn multinomial_recovers_from_bounded_extremes() {
    let mut rows = bounded_script(1);
    for r in &mut rows {
        r.y = vec![r.y[0].map(|v| f64::from(v > 0.0))];
    }
    stays_finite_over(&rows, || Multinomial::new(multinomial_cfg()).unwrap());
}

#[test]
fn multinomial_zero_weight_rows_under_every_setting() {
    for cfg in [multinomial_cfg(), multinomial_no_intercept_cfg()] {
        let build = move || Multinomial::new(cfg.clone()).unwrap();
        for level in [0.0, 1e3, -1e3] {
            zero_weight_rows_leave_no_nan(&build, 1, true, "multinomial", level);
        }
        a_zero_weight_row_past_the_underflow_forgets(&build, 1, true, "multinomial", HALFLIFE);
    }
}

/// A class listed that no row takes leaves its share on the prior alone:
/// every row is withheld, named as not identified, the model learns on, and
/// the first rows of that class bring the fit back.
#[test]
fn multinomial_an_empty_class_withholds_until_a_row_takes_it() {
    let mut m = Multinomial::new(multinomial_empty_class_cfg()).unwrap();
    let mut s = 7u64;
    let row = |m: &mut Multinomial, s: &mut u64, c: Option<f64>| {
        let x: Vec<f64> = (0..K).map(|_| lcg(s) * 3.0).collect();
        let c = c.unwrap_or(f64::from(x[0] - 0.5 * x[1] > 0.0));
        m.step(&x, &[Some(c)], 1.0, 1.0)
    };
    for _ in 0..400 {
        let st = row(&mut m, &mut s, None);
        assert!(st.pred.iter().all(|v| v.is_nan()));
        assert_eq!(m.own_reason(), Reason::NotIdentified);
    }
    assert!(m.started());
    let mut served = 0;
    for i in 0..400 {
        let c = (i % 3 == 0).then_some(2.0);
        let st = row(&mut m, &mut s, c);
        served += usize::from(st.pred.iter().all(|v| v.is_finite()));
    }
    assert!(m.reports() && served > 100, "{served}");
}

/// The probes' stream at the default gate: served while the start's ridge
/// holds the slopes, then withheld and named as the ridge fades and the
/// nearly separated classes' slopes grow, never a probability of a fit the
/// rows do not place.
#[test]
fn multinomial_a_separated_stream_is_withheld() {
    let mut m = Multinomial::new(multinomial_cfg()).unwrap();
    let mut s = 11u64;
    let (mut early, mut late) = (0, 0);
    for i in 0..600 {
        let x: Vec<f64> = (0..K).map(|_| lcg(&mut s) * 3.0).collect();
        let lin = 0.5 + x[0] - 0.5 * x[1] + 0.1 * lcg(&mut s);
        let st = m.step(&x, &[Some(f64::from(lin > 0.5))], 1.0, 1.0);
        let served = st.pred.iter().all(|v| v.is_finite());
        assert!(served || st.pred.iter().all(|v| v.is_nan()));
        if i < 300 {
            early += usize::from(served);
        } else {
            late += usize::from(served);
        }
    }
    assert!(m.started() && late < early, "{early} {late}");
}
