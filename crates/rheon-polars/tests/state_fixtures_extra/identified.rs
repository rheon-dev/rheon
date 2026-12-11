//! Rule 5's sixty-first exception in the bank's fixtures (PLAN 538 Q6): a
//! windowed `ewridge` saved before the identification rule takes it on
//! load, so its continuation withholds rows the kept schema's frozen
//! continuation served. Kept apart from `state_fixtures.rs`, which is near
//! the size a source file may reach.

use super::*;
use faer::{Mat, Side};

/// The windowed `ewridge` specs of the bank fixtures, and the window,
/// half-life, features and target their specs give (`specs()`).
const IDENTIFIED: &[(&str, &str)] = &[("bank", "spread_window")];
const WINDOW: f64 = 12.0;
const HALF_LIFE: f64 = 20.0;

/// [`split`] on the `fit_predict` frame `name` of a kept fixture, from the
/// fixture's IPC text (`now` this build's continuation, `input` the stream);
/// any other frame is `want` as it is.
pub(crate) fn of(
    fixture: &str,
    name: &str,
    got: &DataFrame,
    want: DataFrame,
    now: &str,
    input: &str,
    what: &str,
) -> DataFrame {
    if name != "fit_predict" {
        return want;
    }
    let what = format!("{what}: {name}");
    split(fixture, got, &want, &from_ipc(now), &from_ipc(input), &what)
}

/// The rows of `got`'s `spec` that the rule newly withholds against the
/// frozen `want`, each checked, and `want` with those rows taken as `got`
/// reports them, for the rest of the checks (`cut_at_read`'s among them).
///
/// A newly withheld row must be withheld by its reason
/// (`above_max_error_inflation` or `not_identified`), by this build's own
/// continuation `now`, and by the reference: not estimable from the
/// window's rows, by faer's self-adjoint eigensolver of their weighted Gram
/// (no Cholesky shared with the model), or of leverage
/// `h(x) = (1 + z' C^+ z) / n_kish` at least 1 or `edf / n_kish` at least 1,
/// read from the same eigenvectors: the definition
/// `tests/reference_leverage.py` writes with numpy and scipy.
pub(crate) fn split(
    fixture: &str,
    got: &DataFrame,
    want: &DataFrame,
    now: &DataFrame,
    input: &DataFrame,
    what: &str,
) -> DataFrame {
    let mut want = want.clone();
    for &(_, col) in IDENTIFIED.iter().filter(|c| c.0 == fixture) {
        let (Ok(g), Ok(w), Ok(n)) = (got.column(col), want.column(col), now.column(col)) else {
            continue;
        };
        let field = |c: &Column, f: &str| {
            c.struct_()
                .unwrap()
                .field_by_name(f)
                .unwrap()
                .cast(&DataType::Float64)
                .unwrap()
        };
        let held = |s: &Series, i: usize| s.f64().unwrap().get(i).is_none_or(f64::is_nan);
        let (gp, wp, np) = (field(g, "pred_y"), field(w, "pred_y"), field(n, "pred_y"));
        let reason = g
            .struct_()
            .unwrap()
            .field_by_name("withheld_reason")
            .unwrap()
            .cast(&DataType::String)
            .unwrap();
        let full = frame();
        let x0 = full.column("x0").unwrap().f64().unwrap().to_vec();
        let x1 = full.column("x1").unwrap().f64().unwrap().to_vec();
        let y = full.column("y").unwrap().f64().unwrap().to_vec();
        let t = full.column("t").unwrap().f64().unwrap().to_vec();
        assert!(
            input.column("t").unwrap().f64().unwrap().to_vec()[..] == t[SPLIT..],
            "{what}: the continuation's input is not the frame's second half"
        );
        let mut newly = vec![false; got.height()];
        for (i, slot) in newly.iter_mut().enumerate() {
            if !held(&gp, i) || held(&wp, i) {
                continue;
            }
            *slot = true;
            let why = reason.str().unwrap().get(i).unwrap_or("");
            assert!(
                why == "above_max_error_inflation" || why == "not_identified",
                "{what}: {col} row {i} newly withheld as {why:?}"
            );
            assert!(
                held(&np, i),
                "{what}: {col} row {i} newly withheld, served by this build's own"
            );
            let s = SPLIT + i;
            let (Some(a), Some(b)) = (x0[s], x1[s]) else {
                panic!("{what}: {col} row {i} has no features to read")
            };
            let rows: Vec<(f64, f64, f64)> = (0..s)
                .filter_map(|r| {
                    let age = t[s].unwrap() - t[r].unwrap();
                    (age < WINDOW && y[r].is_some())
                        .then_some(())
                        .and(x0[r].zip(x1[r]))
                        .map(|(p, q)| (p, q, 0.5f64.powf(age / HALF_LIFE)))
                })
                .collect();
            assert!(
                withheld_by_the_reference(&rows, [1.0, a, b]),
                "{what}: {col} row {i} newly withheld, served by the reference"
            );
        }
        assert!(
            newly.iter().any(|&n| n),
            "{what}: {col} withholds no row its frozen continuation served"
        );
        let keep = BooleanChunked::from_slice(
            "keep".into(),
            &newly.iter().map(|n| !n).collect::<Vec<_>>(),
        );
        // The frozen column's reason has the categories of its schema: the
        // newly withheld rows take this build's reason, so the frozen
        // column is read in this build's type first.
        let taken = w
            .as_materialized_series()
            .cast(g.dtype())
            .unwrap()
            .zip_with(&keep, g.as_materialized_series())
            .unwrap();
        want.replace(col, taken.into_column()).unwrap();
    }
    want
}

/// Whether the rule withholds a row of augmented features `xa` from
/// window rows `(x0, x1, weight)`: not estimable, or `max(h, edf / n_kish)`
/// at least 1.
fn withheld_by_the_reference(rows: &[(f64, f64, f64)], xa: [f64; 3]) -> bool {
    if rows.is_empty() {
        return true;
    }
    let gram = Mat::<f64>::from_fn(3, 3, |p, q| {
        rows.iter()
            .map(|&(a, b, w)| {
                let r = [1.0, a, b];
                w * r[p] * r[q]
            })
            .sum()
    });
    let evd = gram.self_adjoint_eigen(Side::Lower).unwrap();
    let top = (0..3).map(|j| evd.S()[j]).fold(0.0f64, f64::max);
    let scale = xa.iter().fold(1.0f64, |m, v| m.max(v.abs()));
    let (mut quad, mut rank) = (0.0, 0.0);
    for j in 0..3 {
        let along: f64 = (0..3).map(|i| evd.U()[(i, j)] * xa[i]).sum();
        if evd.S()[j] <= 1e-10 * top {
            if along.abs() > 1e-8 * scale {
                return true;
            }
            continue;
        }
        quad += along * along / evd.S()[j];
        rank += 1.0;
    }
    let total: f64 = rows.iter().map(|r| r.2).sum();
    let squares: f64 = rows.iter().map(|r| r.2 * r.2).sum();
    // `[1, x]' G^+ [1, x]` is `(1 + z' C^+ z) / Σw`; `h` is it times
    // `Σw / n_kish`, so `Σw² / Σw` times the form over `Σw`.
    let h = quad * squares / total;
    let n_kish = total * total / squares;
    h.max(rank / n_kish) >= 1.0
}
