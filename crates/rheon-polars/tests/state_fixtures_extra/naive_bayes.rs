//! `ew_class`'s discrete naive Bayes likelihoods in a bank (PLAN 808,
//! schema 76): `bank_naive_bayes` freezes each likelihood's spec words and
//! options -- `likelihood`, `alpha`, `binarize`, `norm`, `n_categories` and
//! a written `max_state_bytes` -- and their classes, learned, beside a
//! window under `categorical`. The codes and counts are columns made from
//! the shared stream's features.
use super::*;

/// The specs of `bank_naive_bayes`.
fn specs() -> Vec<Spec> {
    [
        r#"{"name": "nb_multi", "model": {"type": "ew_class", "classes": ["0", "1"], "covariance_type": "diag", "likelihood": "multinomial", "alpha": 0.5, "priors": [0.3, 0.7]}, "targets": ["lab"], "features": ["k0", "k1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "weight": "w", "min_weight": 0.0, "group": "g"}"#,
        r#"{"name": "nb_bern", "model": {"type": "ew_class", "classes": ["0", "1"], "covariance_type": "diag", "likelihood": "bernoulli", "binarize": 0.1}, "targets": ["lab"], "features": ["x0", "x1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "min_weight": 0.0, "group": "g"}"#,
        r#"{"name": "nb_comp", "model": {"type": "ew_class", "classes": ["0", "1"], "covariance_type": "diag", "likelihood": "complement", "norm": true}, "targets": ["lab"], "features": ["k0", "k1"], "clock": "t", "half_life": 20.0, "gap_cap": 50.0, "min_weight": 0.0, "group": "g"}"#,
        r#"{"name": "nb_cat", "model": {"type": "ew_class", "classes": ["0", "1"], "covariance_type": "diag", "likelihood": "categorical", "n_categories": [3, 3], "window_size": 15.0}, "targets": ["lab"], "features": ["k0", "k1"], "clock": "t", "gap_cap": 50.0, "half_life": "inf", "min_weight": 0.0, "max_state_bytes": 1048576, "group": "g"}"#,
    ]
    .iter()
    .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
    .collect()
}

/// The shared stream with a label (`y`'s sign) and each feature as a code
/// in `0..3` (`⌊2|x|⌋ mod 3`), which is a count too.
fn naive_frame() -> DataFrame {
    let mut df = frame();
    let lab: Vec<&str> = df
        .column("y")
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .map(|v| if v.unwrap_or(0.0) >= 0.0 { "1" } else { "0" })
        .collect();
    let code = |c: &str| -> Vec<Option<f64>> {
        df.column(c)
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .map(|v| v.map(|v| (2.0 * v.abs()).floor() % 3.0))
            .collect()
    };
    let (k0, k1) = (code("x0"), code("x1"));
    df.with_column(Series::new("lab".into(), lab).into())
        .unwrap();
    df.with_column(Series::new("k0".into(), k0).into()).unwrap();
    df.with_column(Series::new("k1".into(), k1).into()).unwrap();
    df
}

pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let df = naive_frame();
    let mut bank = crate::kept_bank(specs()).unwrap();
    bank.fit_predict(&df.slice(0, SPLIT)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(SPLIT as i64, N - SPLIT),
    )
}

pub(crate) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    bank_run_of(&specs(), bytes, input)
}
