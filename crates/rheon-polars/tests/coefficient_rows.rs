//! `AnyModel::coefficient_row_into` is `AnyModel::coefficients`, a row at a
//! time and with nothing allocated (review 2026-12-05, PERF-04 (1)): a
//! `prior_from` parent's coefficients are read before and after each of its
//! rows, and each read cloned the whole fit. Every kind that can be a parent
//! (`ModelKind::has_linear_feature_coef`), in the forms whose coefficients
//! are computed rather than stored (a scaler warming up, an average, a
//! Kalman state in the anchor's coordinates with a prior beside it, FTRL's
//! proximal weights, an expectile target without a fit), and one kind that
//! is no parent, read row by row against the whole fit at every row of a
//! stream: the same bits, a row the fit lacks and a row of another length
//! refused with the buffer untouched.

use rheon_polars::{AnyModel, Spec, build_models};

const SPECS: &[&str] = &[
    r#"{"type": "ewridge", "ridge": 0.1}"#,
    r#"{"type": "ewridge", "ridge": [0.1, 1.0]}"#,
    r#"{"type": "rls"}"#,
    r#"{"type": "lasso", "penalties": [0.1, 0.01]}"#,
    r#"{"type": "kalman", "coef_half_life": [200.0]}"#,
    r#"{"type": "kalman", "coef_half_life": [200.0], "standardize": true, "coef_prior": [[0.5, 0.1, -0.1], [0.2, 0.0, 0.3]]}"#,
    r#"{"type": "huber", "standardize": false}"#,
    r#"{"type": "quantile", "quantile": 0.5, "standardize": false}"#,
    r#"{"type": "ftrl"}"#,
    r#"{"type": "ftrl", "standardize": true}"#,
    r#"{"type": "sgd", "loss": "squared", "learning_rate": 0.01, "schedule": "constant", "standardize": true}"#,
    r#"{"type": "sgd", "schedule": "optimal", "l2": 0.05, "average": true}"#,
    r#"{"type": "pa", "mode": "pa1"}"#,
    r#"{"type": "pa", "mode": "pa1", "average": true, "standardize": true}"#,
    r#"{"type": "glm", "family": "poisson"}"#,
    r#"{"type": "expectile", "expectile": 0.7}"#,
    r#"{"type": "ew_class", "classes": ["a", "b"], "precision_prior": 1.0}"#,
];

/// A seeded stream of two features and two targets, the second target
/// missing on a stretch so a per-target fit lags.
fn rows(n: usize) -> Vec<([f64; 2], [Option<f64>; 2])> {
    let mut s = 662u64;
    let mut r = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    (0..n)
        .map(|i| {
            let (a, b) = (3.0 + 2.0 * r(), -1.0 + 0.5 * r());
            let y0 = 0.3 + 0.5 * a - 0.8 * b + 0.2 * r();
            let y1 = (!(20..60).contains(&i)).then(|| -0.1 + 0.2 * a + 0.4 * b + 0.1 * r());
            ([a, b], [Some(y0), y1])
        })
        .collect()
}

/// Every row `j` of `model` (one past them too), read in place against
/// the whole fit: equal to the bit where the fit has a row of `k`, and
/// otherwise refused with the buffer as it was. A buffer of another length
/// is refused too.
fn same_rows(what: &str, model: &AnyModel, k: usize, m: usize) {
    let whole = model.coefficients();
    for j in 0..=m + 1 {
        let mut buf = vec![f64::from_bits(0x7ff8_dead_beef_0001); k];
        let want = whole
            .as_ref()
            .and_then(|w| w.get(j))
            .filter(|row| row.len() == k);
        let got = model.coefficient_row_into(j, &mut buf);
        match want {
            Some(row) => {
                assert!(got, "{what}: row {j} not read");
                let (a, b): (Vec<u64>, Vec<u64>) = (
                    buf.iter().map(|v| v.to_bits()).collect(),
                    row.iter().map(|v| v.to_bits()).collect(),
                );
                assert_eq!(a, b, "{what}: row {j}");
            }
            None => {
                assert!(!got, "{what}: row {j} read where the fit has none");
                assert!(
                    buf.iter().all(|v| v.to_bits() == 0x7ff8_dead_beef_0001),
                    "{what}: row {j} wrote into the buffer"
                );
            }
        }
        let mut long = vec![0.0; k + 5];
        assert!(
            !model.coefficient_row_into(j, &mut long),
            "{what}: row {j} read into a buffer of another length"
        );
    }
}

#[test]
fn a_row_read_in_place_is_the_row_of_the_whole_fit() {
    let data = rows(120);
    for model in SPECS {
        let class = model.contains("ew_class");
        let targets = if class { r#"["c"]"# } else { r#"["y0", "y1"]"# };
        let spec: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {model}, "targets": {targets},
                "features": ["x0", "x1"], "half_life": 30.0}}"#
        ))
        .unwrap_or_else(|e| panic!("{model}: {e}"));
        let k = 2 + usize::from(spec.fit_intercept);
        let mut built = build_models(&spec).unwrap_or_else(|e| panic!("{model}: {e}"));
        for (_, m) in &mut built {
            let mut checked = false;
            for (i, (x, y)) in data.iter().enumerate() {
                let n = m.n_targets();
                same_rows(&format!("{model} before row {i}"), m, k, n);
                let y: Vec<Option<f64>> = if class {
                    vec![Some(f64::from(u8::from(y[0].unwrap() > 1.0)))]
                } else if model.contains("poisson") {
                    // A count for the Poisson family.
                    y.iter().map(|v| v.map(|v| v.abs().round())).collect()
                } else {
                    y.to_vec()
                };
                let _ = m.step(x, &y, 1.0, 1.0);
                checked |= m.coefficients().is_some();
            }
            same_rows(&format!("{model} at the end"), m, k, m.n_targets());
            assert!(checked, "{model}: the fit never had coefficients");
        }
    }
}
