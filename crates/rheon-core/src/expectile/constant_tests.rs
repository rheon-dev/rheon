//! A feature constant over the rows an exact fit holds (docs/PLAN.md task
//! 607): it has no spread, takes the unit penalty and, beside the
//! unpenalized intercept, a slope of 0, whatever the rounding of its
//! weighted mean leaves of a two-pass spread (`1e-33` at a level of 0.1,
//! which all but unpenalized a slope the rows cannot tell from the
//! intercept: it took −37). Held on both sides of the row where the feature
//! first varies, against the penalized expectile regression of the rows by
//! `crate::oracle`'s LU.

use super::tests::{cfg_of, stream_of};
use super::*;
use crate::oracle;

/// The penalized expectile regression of rows `(z, y, v)` by its
/// definition: `(Σ v a z z' + r V D) β = Σ v a z y` at the sides the fit
/// puts the rows on, iterated from least squares, `V = Σ v` and `D` each
/// slope's spread about its weighted mean, 1 where it has none (every row
/// alike).
fn lu_penalized(rows: &[(Vec<f64>, f64, f64)], tau: f64, r: f64) -> Vec<f64> {
    let p = rows[0].0.len();
    let v: f64 = rows.iter().map(|k| k.2).sum();
    let mut pen = vec![0.0; p];
    for (i, d) in pen.iter_mut().enumerate().skip(1) {
        let first = rows[0].0[i];
        let spread = if rows.iter().all(|k| k.0[i] == first) {
            0.0
        } else {
            let mean = rows.iter().map(|(z, _, w)| w * z[i]).sum::<f64>() / v;
            rows.iter()
                .map(|(z, _, w)| w * (z[i] - mean).powi(2))
                .sum::<f64>()
                / v
        };
        *d = r * v * if spread > 0.0 { spread } else { 1.0 };
    }
    let solve = |sides: &dyn Fn(&[f64], f64) -> f64| {
        let (mut g, mut b) = (vec![0.0; p * p], vec![0.0; p]);
        for (z, y, w) in rows {
            let c = w * sides(z, *y);
            for i in 0..p {
                for j in 0..p {
                    g[i * p + j] += c * z[i] * z[j];
                }
                b[i] += c * z[i] * y;
            }
        }
        for i in 0..p {
            g[i * p + i] += pen[i];
        }
        oracle::solve(&g, &b)
    };
    let mut beta = solve(&|_, _| 0.5);
    for _ in 0..200 {
        let held = beta.clone();
        let side = |z: &[f64], y: f64| {
            let r: f64 = y - z.iter().zip(&held).map(|(a, b)| a * b).sum::<f64>();
            side_weight(r, tau)
        };
        let next = solve(&side);
        let same = rows.iter().all(|(z, y, _)| {
            let at = |b: &[f64]| y - z.iter().zip(b).map(|(a, c)| a * c).sum::<f64>() > 0.0;
            at(&next) == at(&beta)
        });
        beta = next;
        if same {
            return beta;
        }
    }
    panic!("the penalized fixed point did not settle");
}

/// A window of 30 rows whose second feature sits at 0.1 for its first 50
/// rows and varies from row 51: on row 50, every row it holds alike, the
/// feature's slope is 0 and the fit the LU's; on row 51, one row varied,
/// the slope is the LU's own, not 0. And a refit of the first 50 rows,
/// the feature constant over all of them, gives it 0.
#[test]
fn a_constant_feature_takes_no_slope_and_a_varied_one_its_own() {
    let (tau, r) = (0.8, 0.3);
    let data: Vec<(Vec<f64>, f64)> = stream_of(2, 80, 81)
        .into_iter()
        .enumerate()
        .map(|(t, (x, y))| (vec![x[0], if t < 50 { 0.1 } else { 0.1 + x[1] }], y))
        .collect();
    let z = |x: &[f64]| vec![1.0, x[0], x[1]];
    let mut c = cfg_of(2, tau);
    c.ridge = r;
    c.window_rows = Some(30);
    let mut m = Expectile::new(c).unwrap();
    for (t, (x, y)) in data.iter().enumerate() {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        let row = t + 1;
        if row == 50 || row == 51 {
            let rows: Vec<_> = data[row - 30..row]
                .iter()
                .map(|(x, y)| (z(x), *y, 1.0))
                .collect();
            let want = lu_penalized(&rows, tau, r);
            let got = &m.beta[0];
            let size = want.iter().fold(1.0f64, |a, b| a.max(b.abs()));
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= 1e-9 * size,
                    "row {row}: {got:?} against {want:?}"
                );
            }
            if row == 50 {
                assert!(got[2].abs() <= 1e-12 * size, "row 50: slope {}", got[2]);
            } else {
                assert!(got[2].abs() > 1e-3, "row 51: slope {}", got[2]);
            }
        }
    }
    let mut c = cfg_of(2, tau);
    c.ridge = r;
    c.refit_rows = 50;
    let mut m = Expectile::new(c).unwrap();
    for (x, y) in &data[..50] {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let rows: Vec<_> = data[..50].iter().map(|(x, y)| (z(x), *y, 1.0)).collect();
    let want = lu_penalized(&rows, tau, r);
    let size = want.iter().fold(1.0f64, |a, b| a.max(b.abs()));
    assert!(
        m.beta[0][2].abs() <= 1e-12 * size,
        "refit: slope {}",
        m.beta[0][2]
    );
    for (g, w) in m.beta[0].iter().zip(&want) {
        assert!(
            (g - w).abs() <= 1e-9 * size,
            "refit: {:?} against {want:?}",
            m.beta[0]
        );
    }
}
