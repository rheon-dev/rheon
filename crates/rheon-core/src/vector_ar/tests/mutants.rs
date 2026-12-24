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
        (CausalityKind::SsrChi2, 50.0 / 7.0, chi2_sf(50.0 / 7.0), f64::NAN),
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
        assert!(VectorAr::new(VectorArCfg {
            ridge,
            ..cfg(2, 1, 0, INF)
        })
        .is_ok());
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
