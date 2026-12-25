//! What the diagnostics read of a robust fit, and whose value each slot takes.

use polars::prelude::*;
use rheon_core::OnlineModel;

use super::*;
use crate::{AnyModel, Bank};

fn spec(model: &str, targets: &str, extra: &str) -> Spec {
    let mut s: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {model}, "targets": [{targets}], "features": ["x"],
            "half_life": 20.0{extra}}}"#
    ))
    .unwrap();
    s.check().unwrap();
    s
}

/// A model of `spec` that has learned 200 rows of `y = 2x + noise`.
fn learned(spec: &Spec) -> AnyModel {
    let mut m = crate::stream::build_models(spec).unwrap().remove(0).1;
    for i in 0..200 {
        let x = [((i * 37) % 11) as f64 / 11.0 - 0.5];
        let e = ((i * 29) % 13) as f64 / 13.0 - 0.5;
        let y = [Some(2.0 * x[0] + e)];
        let d = if i == 0 { 0.0 } else { 1.0 };
        match &mut m {
            AnyModel::Robust(r) => {
                r.step(&x, &y, d, 1.0);
            }
            AnyModel::EwRidge(r) => {
                r.step(&x, &y, d, 1.0);
            }
            _ => panic!("a robust or a ridge fit"),
        }
    }
    m
}

/// A `huber` fit's cut is read where its robust errors are asked for, a
/// `quantile` fit's band smoothing where its break tests are; a fit of
/// another kind, or one that asks for neither, gives nothing.
#[test]
fn a_robust_fit_is_read_only_where_a_diagnostic_needs_it() {
    let read = |model: &str, extra: &str| {
        let sp = spec(model, r#""y""#, extra);
        let m = learned(&sp);
        let mut out = vec![-1.0];
        let got = read_robust(&sp, &m, &mut out);
        (got, out, m)
    };
    let huber = r#"{"type": "huber"}"#;
    let quantile = r#"{"type": "quantile", "quantile": 0.8}"#;
    let (got, out, m) = read(huber, r#", "emit_robust_se": true"#);
    let AnyModel::Robust(r) = &m else { panic!() };
    assert!(got);
    assert_eq!(out, [r.huber_cut(0).unwrap()]);
    let (got, out, m) = read(quantile, r#", "emit_breaks": true"#);
    let AnyModel::Robust(r) = &m else { panic!() };
    assert!(got);
    assert_eq!(out, [r.band_smoothing(0)]);
    for (model, extra) in [
        (huber, ""),
        (huber, r#", "emit_breaks": true"#),
        (quantile, ""),
        (quantile, r#", "emit_robust_se": true"#),
    ] {
        assert!(!read(model, extra).0, "{model} {extra}");
    }
    let (got, ..) = read(
        r#"{"type": "ewridge"}"#,
        r#", "emit_robust_se": true, "emit_breaks": true"#,
    );
    assert!(!got);
}

fn frame(n: usize) -> DataFrame {
    let x: Vec<f64> = (0..n)
        .map(|i| ((i * 37) % 101) as f64 / 101.0 - 0.5)
        .collect();
    let noise = |i: usize, k: usize| ((i * k) % 97) as f64 / 97.0 - 0.5;
    let y0: Vec<f64> = (0..n).map(|i| 2.0 * x[i] + noise(i, 53)).collect();
    // Seldom present, and heavy-tailed: its band is wider for its rows.
    let y1: Vec<Option<f64>> = (0..n)
        .map(|i| (i % 4 == 0).then(|| x[i] + noise(i, 31).powi(3) * 40.0))
        .collect();
    df!("x" => x, "y0" => y0, "y1" => y1).unwrap()
}

/// The `field` column of `spec`'s output over `df`.
fn run(spec: Spec, df: &DataFrame, field: &str) -> Vec<Option<f64>> {
    let out = Bank::new(vec![spec]).unwrap().fit_predict(df).unwrap();
    let out = DataFrame::new(df.height(), out)
        .unwrap()
        .unnest(["m"], None)
        .unwrap();
    out.column(field)
        .unwrap_or_else(|_| panic!("{field}: {:?}", out.get_column_names()))
        .f64()
        .unwrap()
        .iter()
        .collect()
}

/// Each target's CUSUM of a `quantile` fit is read with that target's own
/// band smoothing: what it reads beside another target is what it reads
/// alone.
#[test]
fn each_quantile_target_reads_its_own_smoothing() {
    let df = frame(600);
    let model = r#"{"type": "quantile", "quantile": 0.8}"#;
    let breaks = r#", "emit_breaks": true"#;
    for (targets, t) in [(r#""y0", "y1""#, "y0"), (r#""y0", "y1""#, "y1")] {
        let both = run(spec(model, targets, breaks), &df, &format!("cusum_{t}"));
        let alone = run(
            spec(model, &format!("\"{t}\""), breaks),
            &df,
            &format!("cusum_{t}"),
        );
        assert!(
            alone.iter().flatten().count() > 100,
            "{t}: {} {:?}",
            alone.iter().flatten().count(),
            &alone[590..]
        );
        for (row, (a, b)) in both.iter().zip(&alone).enumerate() {
            match (a, b) {
                (Some(a), Some(b)) => assert!((a - b).abs() < 1e-9, "{t} row {row}: {a} {b}"),
                _ => assert_eq!(a, b, "{t} row {row}"),
            }
        }
    }
}

/// A `huber` fit's cut is no band smoothing: its CUSUM reads the same with
/// the robust errors beside it as without them, down to an infinite cut,
/// which no share of a null could be made of.
#[test]
fn a_huber_cut_does_not_enter_the_cusum_null() {
    let df = frame(600);
    let with = r#", "emit_breaks": true, "emit_robust_se": true"#;
    for model in [
        r#"{"type": "huber"}"#,
        r#"{"type": "huber", "huber_delta": "inf"}"#,
    ] {
        let plain = run(
            spec(model, r#""y0""#, r#", "emit_breaks": true"#),
            &df,
            "cusum_y0",
        );
        let both = run(spec(model, r#""y0""#, with), &df, "cusum_y0");
        assert!(
            plain.iter().flatten().count() > 100,
            "{model}: {:?}",
            &plain[590..]
        );
        assert_eq!(plain, both, "{model}");
    }
}

/// A `huber` fit's robust errors read each row's residual clipped at the
/// cut, and no bread from a row past it, so one wild row moves them little;
/// read raw, it would be the whole sum.
#[test]
fn one_wild_row_barely_moves_a_huber_fits_robust_errors() {
    let n = 400;
    let x: Vec<f64> = (0..n)
        .map(|i| ((i * 37) % 101) as f64 / 101.0 - 0.5)
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let wild = if i == 300 { 1e6 } else { 0.0 };
            2.0 * x[i] + ((i * 53) % 97) as f64 / 97.0 - 0.5 + wild
        })
        .collect();
    let df = df!("x" => x, "y0" => y).unwrap();
    let sp = spec(
        r#"{"type": "huber"}"#,
        r#""y0""#,
        r#", "emit_robust_se": true, "coef_every": 1"#,
    );
    let out = Bank::new(vec![sp]).unwrap().fit_predict(&df).unwrap();
    let out = DataFrame::new(n, out).unwrap().unnest(["m"], None).unwrap();
    let name = "se_coef_hc0";
    let se = out
        .column(name)
        .unwrap_or_else(|_| panic!("{name}: {:?}", out.get_column_names()))
        .list()
        .unwrap();
    let largest = |row: usize| {
        let s = se.get_as_series(row).expect("an error for the row");
        s.f64().unwrap().iter().flatten().fold(0.0, f64::max)
    };
    let before = largest(299);
    assert!(before > 0.0, "{before}");
    for row in [301, 320, n - 1] {
        assert!(
            largest(row) < 1.5 * before,
            "{row}: {} {before}",
            largest(row)
        );
    }
}

/// A `quantile` fit's CUSUM reads its null's share with what the band's
/// smoothing leaves unabsorbed, `left`: `r = share + left·(1 − share)`. The
/// statistic is `Z1 / sqrt(r·S2)`, so `1/cusum²` is linear in `left`, and a
/// larger `left` reads a smaller one.
#[test]
fn what_the_band_leaves_widens_a_quantile_cusums_null() {
    let sp = spec(
        r#"{"type": "quantile", "quantile": 0.8}"#,
        r#""y""#,
        r#", "emit_breaks": true"#,
    );
    let cfg = CheckCfg::of(&sp, Decay::Halflife(20.0));
    let mut checks = Checks::new(&sp, 1);
    let view = |y: f64, left: &[f64], f: &mut dyn FnMut(&RowView<'_>)| {
        f(&RowView {
            preds: &[0.0],
            resid: &[y],
            of_robust: Some(left),
            inflation: None,
            gram_h: None,
            gram_g_inv_x: None,
            gram_diag: None,
            w: 1.0,
            age: 0.0,
            score_d: 1.0,
            ys: &[Some(y)],
            xs: &[0.5],
            nc: 1,
        });
    };
    // The slot's record: a row's recursive residual and, before it is
    // learned, its studentized form on the sums in hand.
    let record = |checks: &Checks, e: f64| [e, checks.breaks[0].studentized(e).unwrap_or(f64::NAN)];
    for i in 0..100 {
        // One row in three under the prediction, where 0.8 expects four in
        // five: the indicators' sum is far from 0.
        let y = if i % 3 == 0 { -1.0 } else { 1.0 };
        let rec = record(&checks, y);
        view(y, &[0.0], &mut |row| {
            checks.learn(&cfg, 1.0, (None, None), row, &rec, true);
        });
    }
    let rec = record(&checks, 1.0);
    let cusum = |left: f64| {
        let mut out = [f64::NAN; 8];
        view(1.0, &[left], &mut |row| {
            checks.read(&cfg, row, &rec, 1, 1, 0, &mut out);
        });
        out[1]
    };
    let (none, half, whole) = (cusum(0.0), cusum(0.5), cusum(1.0));
    assert!(whole.abs() < none.abs(), "{whole} {none}");
    let inverse = |c: f64| 1.0 / (c * c);
    let mean = (inverse(none) + inverse(whole)) / 2.0;
    assert!(
        (inverse(half) - mean).abs() < 1e-12 * mean,
        "{none} {half} {whole}"
    );
}
