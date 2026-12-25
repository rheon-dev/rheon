//! What each Granger statistic is, which settings pass and what a state
//! compares equal by.

use super::*;

/// The statistic, p-value and degrees of freedom of each kind, against the
/// closed forms at two restrictions: `sf(x; χ²₂) = e^{−x/2}` and
/// `sf(x; F(2, d)) = (d / (d + 2x))^{d/2}`. `λ = 5`, `df = 7`, `n = 10`,
/// `k = 3`, so no two of the arguments coincide.
#[test]
fn each_causality_kind_is_its_statistic_and_law() {
    let (lambda, q, df, n, k) = (5.0_f64, 2.0_f64, 7.0_f64, 10.0_f64, 3.0_f64);
    let f_sf = |x: f64, d: f64| (d / (d + 2.0 * x)).powf(d / 2.0);
    let chi2_sf = |x: f64| (-x / 2.0_f64).exp();
    let lr = n * (1.0 + lambda / df).ln();
    for (kind, stat, p, d2) in [
        (CausalityKind::F, 2.5, f_sf(2.5, 21.0), 21.0),
        (CausalityKind::Wald, 5.0, chi2_sf(5.0), f64::NAN),
        (CausalityKind::SsrF, 2.5, f_sf(2.5, 7.0), 7.0),
        (
            CausalityKind::SsrChi2,
            50.0 / 7.0,
            chi2_sf(50.0 / 7.0),
            f64::NAN,
        ),
        (CausalityKind::Lr, lr, chi2_sf(lr), f64::NAN),
    ] {
        let got = kind.read(lambda, q, df, n, k);
        assert!((got[0] - stat).abs() < 1e-12, "{kind:?}: {got:?}");
        assert!((got[1] - p).abs() < 1e-12, "{kind:?}: {got:?} vs {p}");
        assert_eq!(got[2], q, "{kind:?}");
        if d2.is_nan() {
            assert!(got[3].is_nan(), "{kind:?}: {got:?}");
        } else {
            assert_eq!(got[3], d2, "{kind:?}");
        }
    }
}

/// `f` and `wald` test a set of caused equations; `ssr_f`, `ssr_chi2` and
/// `lr` take exactly one, and accept it.
#[test]
fn only_the_single_equation_kinds_refuse_a_set_of_caused_series() {
    let test = |caused: Vec<usize>| VectorArTest {
        caused,
        causing: vec![2],
    };
    for (kind, single) in [
        (CausalityKind::F, false),
        (CausalityKind::Wald, false),
        (CausalityKind::SsrF, true),
        (CausalityKind::SsrChi2, true),
        (CausalityKind::Lr, true),
    ] {
        for caused in [vec![0], vec![0, 1]] {
            let many = caused.len() > 1;
            let got = VectorAr::new(VectorArCfg {
                causality: vec![test(caused)],
                causality_kind: kind,
                ..cfg(3, 2, 0, INF)
            });
            assert_eq!(got.is_err(), single && many, "{kind:?} {many}: {got:?}");
        }
    }
}

/// A negative or infinite ridge is refused in the model's own words, before
/// the wrapped fit sees it.
#[test]
fn a_ridge_that_is_not_finite_and_nonnegative_is_refused_by_the_model() {
    for ridge in [-1.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        let e = VectorAr::new(VectorArCfg {
            ridge,
            ..cfg(2, 1, 0, INF)
        })
        .unwrap_err();
        assert!(
            e.contains("for least squares, or to a finite positive value"),
            "{ridge}: {e}"
        );
    }
    for ridge in [0.0, 2.5] {
        assert!(
            VectorAr::new(VectorArCfg {
                ridge,
                ..cfg(2, 1, 0, INF)
            })
            .is_ok()
        );
    }
}

/// A model equals its clone and its restored state: the working space is not
/// part of it.
#[test]
fn a_model_equals_its_clone() {
    let (x, y) = series(20, 101);
    let mut m = VectorAr::new(cfg(2, 2, 1, INF)).unwrap();
    for t in 0..y.len() {
        m.step(&x[t..=t], &row(&y[t], 2), 1.0, 1.0);
    }
    assert_eq!(m.clone(), m);
    assert_eq!(VectorAr::restore(&m.state()).unwrap(), m);
}

/// Under `select`, a model with an order chosen is identified and predicts
/// each target as that order's coefficients times the row's design.
#[test]
fn under_select_the_prediction_is_the_chosen_coefficients_on_the_row() {
    let (x, y) = series(120, 103);
    let mut m = VectorAr::new(VectorArCfg {
        select: Some(VectorArSelect::Bic),
        ..cfg(3, 2, 1, INF)
    })
    .unwrap();
    let mut checked = 0;
    for t in 0..y.len() {
        let before = m.coefficients();
        let s = m.step(&x[t..=t], &row(&y[t], 3), 1.0, 1.0);
        if let Some(c) = before
            && t >= 2
        {
            let z = design(&x, &y, t, 3, 2, 1);
            for j in 0..3 {
                let want: f64 = c[j].iter().zip(&z).map(|(a, b)| a * b).sum();
                assert!(
                    (s.pred[j] - want).abs() <= 1e-12 * want.abs().max(1.0),
                    "row {t} {j}: {} vs {want}",
                    s.pred[j]
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 50, "{checked}");
    assert!(!m.not_identified());
}

/// `ring` holds the last `p` learned rows, oldest first, and `filling` is
/// true from the start until `p` rows are in, and again after a break.
#[test]
fn the_ring_is_the_last_p_learned_rows() {
    let (_, y) = series(10, 107);
    let mut m = VectorAr::new(cfg(2, 3, 0, INF)).unwrap();
    for t in 0..y.len() {
        assert_eq!(m.filling(), t < 3, "row {t}");
        m.step(&[], &row(&y[t], 2), 1.0, 1.0);
        let from = t.saturating_sub(2);
        let want: Vec<f64> = y[from..=t].iter().flat_map(|r| [r[0], r[1]]).collect();
        assert_eq!(
            m.ring().iter().copied().collect::<Vec<_>>(),
            want,
            "row {t}"
        );
    }
    assert!(!m.filling());
    m.clear_lags();
    assert!(m.filling());
}

/// A row carries a statistic and a p-value per test, then the order under
/// `select`, and nothing where the settings ask for neither.
#[test]
fn a_row_carries_its_tests_and_order_and_nothing_else() {
    let t = VectorArTest {
        caused: vec![0],
        causing: vec![1],
    };
    let (_, y) = series(40, 109);
    for (tests, select, want) in [
        (0, None, 0),
        (0, Some(VectorArSelect::Aic), 1),
        (1, None, 2),
        (3, None, 6),
        (3, Some(VectorArSelect::Aic), 7),
    ] {
        let mut m = VectorAr::new(VectorArCfg {
            causality: vec![t.clone(); tests],
            select,
            ..cfg(2, 2, 0, INF)
        })
        .unwrap();
        assert_eq!(m.n_extra(), want, "{tests} {select:?}");
        for yt in &y {
            let s = m.step(&[], &row(yt, 2), 1.0, 1.0);
            let got = match &s.extra {
                Some(Extra::VectorAr { values }) => Some(values.len()),
                _ => None,
            };
            assert_eq!(got, (want > 0).then_some(want), "step {tests} {select:?}");
        }
        let got = match m.predict(&[], 1.0).extra {
            Some(Extra::VectorAr { values }) => Some(values.len()),
            _ => None,
        };
        assert_eq!(
            got,
            (want > 0).then_some(want),
            "predict {tests} {select:?}"
        );
    }
}

/// The row's values are written into the buffer the last row's used.
#[test]
fn a_reused_step_keeps_its_extra_buffer() {
    let (_, y) = series(10, 113);
    let mut m = VectorAr::new(VectorArCfg {
        causality: vec![VectorArTest {
            caused: vec![0],
            causing: vec![1],
        }],
        ..cfg(2, 1, 0, INF)
    })
    .unwrap();
    let mut out = Step::default();
    let mut at = None;
    for (t, yt) in y.iter().enumerate() {
        m.step_row_into(&[], &row(yt, 2), 1.0, 1.0, &mut out);
        let Some(Extra::VectorAr { values }) = &out.extra else {
            panic!("a test's extra")
        };
        let now = values.as_ptr();
        assert_eq!(at.unwrap_or(now), now, "row {t}");
        at = Some(now);
    }
}

/// A test of two caused series' `F` statistic is its Wald statistic over
/// `p · |causing| · |caused|` restrictions, and both laws take that many
/// degrees of freedom: at four, `sf(x; χ²₄) = e^{−x/2} (1 + x/2)`.
#[test]
fn a_set_of_caused_series_counts_every_restriction() {
    let (_, y) = series(200, 127);
    let test = VectorArTest {
        caused: vec![0, 2],
        causing: vec![1],
    };
    let run = |kind| {
        let mut m = VectorAr::new(VectorArCfg {
            causality: vec![test.clone()],
            causality_kind: kind,
            ..cfg(3, 2, 0, INF)
        })
        .unwrap();
        for yt in &y {
            m.step(&[], &row(yt, 3), 1.0, 1.0);
        }
        let Some(Extra::VectorAr { values }) = m.predict(&[], 1.0).extra else {
            panic!("a test's extra")
        };
        (values[0], values[1])
    };
    let (lambda, wald_p) = run(CausalityKind::Wald);
    let (f, _) = run(CausalityKind::F);
    assert!((f - lambda / 4.0).abs() < 1e-12 * f, "{f} against {lambda}");
    let want = (-lambda / 2.0).exp() * (1.0 + lambda / 2.0);
    assert!((wald_p - want).abs() < 1e-12, "{wald_p} against {want}");
}

/// A fit a later solve can no longer identify at order `p`, its lags gone
/// collinear, keeps its coefficients but reads no noise-gate statistic.
#[test]
fn a_fit_that_loses_its_order_reads_no_gate_statistic() {
    let (_, y) = series(20, 131);
    let mut m = VectorAr::new(cfg(2, 1, 0, Decay::Halflife(1.0))).unwrap();
    for yt in &y {
        m.step(&[], &row(yt, 2), 1.0, 1.0);
    }
    let mut infl = Vec::new();
    m.error_inflation_into(&mut infl);
    assert!(infl.iter().all(|v| v.is_finite()), "{infl:?}");
    for t in 0..100 {
        let v = (t % 3) as f64;
        m.step(&[], &[Some(v), Some(2.0 * v)], 1.0, 1.0);
    }
    assert_eq!(m.order(), None);
    assert!(
        m.coefficients().is_some(),
        "outside a window it stays defined"
    );
    m.error_inflation_into(&mut infl);
    assert_eq!(infl.len(), 2);
    assert!(infl.iter().all(|v| v.is_nan()), "{infl:?}");
}

/// A gap that decays the learned weight below the doubles' normal range
/// leaves no weight to read: no order, so no statistic, until rows return.
#[test]
fn a_weight_gone_subnormal_is_no_weight() {
    let (_, y) = series(60, 3);
    let mut m = VectorAr::new(cfg(2, 2, 0, Decay::Halflife(1.0))).unwrap();
    for yt in &y {
        m.step(&[], &row(yt, 2), 1.0, 1.0);
    }
    assert_eq!(m.order(), Some(2));
    let coef = m.coefficients().unwrap();
    // 1023 half-lives leave a normal weight, one more a subnormal one.
    m.step(&[], &[None, None], 1023.0, 1.0);
    assert_eq!(m.order(), Some(2));
    m.step(&[], &[None, None], 1.0, 1.0);
    assert_eq!(m.order(), None);
    // Outside a window the fit stays defined, and keeps its coefficients.
    assert_eq!(m.coefficients(), Some(coef));
}
