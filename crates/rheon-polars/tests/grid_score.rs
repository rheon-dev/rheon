//! A grid's selection and average ranked on the grid's own score
//! (`selection_half_life`, `src/stream/selection.rs`), held to its
//! definition from the bank's own columns: each slot's EW mean of its raw
//! squared out-of-sample residuals at one memory for the grid,
//! `S ← (λWS + w e²)/(λW + w)`, `W ← λW + w`, `R ← λR + 1`, a row with no
//! residual only ageing `W` and `R`; read before the row. The selection is
//! the argmin among the slots that predict on the row; the average weighs
//! each such slot `exp(−η(S/S_best − 1))`, `η` given or `R_least/2` (the
//! posterior weight under forgetting). The default memory is the geometric
//! mean of the grid's finite half-lives.

use polars::prelude::*;
use rheon_polars::{Bank, Spec};

fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// `n` rows of two features and a noisy target, weights in `[0.5, 1.5)`
/// with one row in seventeen at 0.
fn frame(n: usize) -> DataFrame {
    let mut r = lcg(1211);
    let (mut x0, mut x1, mut y, mut w) = (vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let (a, b) = (r(), r());
        x0.push(a);
        x1.push(b);
        y.push(1.0 + 2.0 * a - b + 1.5 * r());
        w.push(if i % 17 == 9 { 0.0 } else { 1.0 + 0.5 * r() });
    }
    df!("x0" => x0, "x1" => x1, "y" => y, "w" => w).unwrap()
}

fn column(out: &[Column], name: &str) -> Vec<Option<f64>> {
    out[0]
        .struct_()
        .unwrap()
        .field_by_name(name)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .f64()
        .unwrap()
        .iter()
        .collect()
}

const SLOTS: [&str; 3] = ["h5", "h20", "h80"];

#[test]
fn the_grid_ranks_on_its_score_by_its_definition() {
    let n = 400;
    let df = frame(n);
    let w: Vec<f64> = df
        .column("w")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    let y: Vec<f64> = df
        .column("y")
        .unwrap()
        .f64()
        .unwrap()
        .into_no_null_iter()
        .collect();
    // The default memory, the geometric mean of 5, 20 and 80: 20.
    for (eta_text, eta, memory_text, memory) in [
        ("", None, "", 20.0f64),
        (
            r#", "average_eta": 0.7"#,
            Some(0.7),
            r#", "selection_half_life": 12.0"#,
            12.0,
        ),
    ] {
        let spec: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge", "max_rows_between_solves": 1}},
                "targets": ["y"], "features": ["x0", "x1"], "half_life": [5.0, 20.0, 80.0],
                "weight": "w", "max_error_inflation": "inf", "emit_selected": true,
                "emit_averaged": true{eta_text}{memory_text}}}"#
        ))
        .unwrap();
        let out = Bank::new(vec![spec]).unwrap().fit_predict(&df).unwrap();
        let preds: Vec<Vec<Option<f64>>> = SLOTS
            .iter()
            .map(|h| column(&out, &format!("pred_y@{h}")))
            .collect();
        let avg = column(&out, "pred_y__averaged");
        let sel = column(&out, "pred_y__selected");
        let lam = 0.5f64.powf(1.0 / memory);
        // Each slot's (S, W, R).
        let mut score = [(0.0f64, 0.0f64, 0.0f64); 3];
        let mut first = true;
        let (mut checked, mut apart) = (0, 0);
        for i in 0..n {
            let ok: Vec<(f64, f64, f64)> = (0..3)
                .filter_map(|k| {
                    let (s, wk, r) = score[k];
                    preds[k][i]
                        .filter(|p| p.is_finite() && wk > 0.0)
                        .map(|p| (s, r, p))
                })
                .collect();
            if ok.len() == 3 {
                let best = ok.iter().map(|o| o.0).fold(f64::INFINITY, f64::min);
                let least = ok.iter().map(|o| o.1).fold(f64::INFINITY, f64::min);
                let eta = eta.unwrap_or(least / 2.0);
                let wt: Vec<f64> = ok
                    .iter()
                    .map(|o| (-eta * (o.0 / best - 1.0)).exp())
                    .collect();
                let want =
                    wt.iter().zip(&ok).map(|(w, o)| w * o.2).sum::<f64>() / wt.iter().sum::<f64>();
                let got = avg[i].unwrap_or_else(|| panic!("row {i}: no average"));
                assert!(
                    (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                    "{memory} row {i}: {got} vs {want}"
                );
                let pick = ok.iter().find(|o| o.0 == best).unwrap().2;
                assert_eq!(sel[i], Some(pick), "{memory} row {i}: the selection");
                checked += 1;
                if (want - pick).abs() > 1e-6 * want.abs().max(1.0) {
                    apart += 1;
                }
            }
            // A row of weight 0 is in no clock (hard rule 9).
            if w[i] == 0.0 {
                continue;
            }
            let step = if std::mem::replace(&mut first, false) {
                1.0
            } else {
                lam
            };
            for k in 0..3 {
                let (s, wk, r) = score[k];
                score[k] = match preds[k][i].filter(|p| p.is_finite()) {
                    Some(p) => {
                        let e = y[i] - p;
                        let w_new = step * wk + w[i];
                        (
                            (step * wk * s + w[i] * e * e) / w_new,
                            w_new,
                            step * r + 1.0,
                        )
                    }
                    None => (s, step * wk, step * r),
                };
            }
        }
        assert!(checked > 300, "{memory}: {checked} rows");
        assert!(
            apart > 100,
            "{memory}: the average is the selection on all but {apart}"
        );
    }
}
