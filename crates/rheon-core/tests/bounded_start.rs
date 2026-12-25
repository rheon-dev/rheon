//! A bounded fit is a function of the system it solves, not of the fit
//! before it: where features are collinear, or nearly, `ewridge` reads what
//! a solve of the same Gram from nothing reads, on every path that carries
//! `coef_min`, `coef_max` or `coef_sum`.

use rheon_core::qp::{QpStatus, QpWork, solve_ridge_qp};
use rheon_core::{Constraint, Decay, EwRidge, EwRidgeCfg, OnlineModel, TargetGaps};

struct Draw(u64);

impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// How a path is reached.
#[derive(Clone, Copy, Debug)]
struct Path {
    /// `ridge_scale = "sum"`.
    sum: bool,
    intercept: bool,
    standardize: bool,
    ridge: f64,
    /// The slopes' least, beside a most of 0.1 and 10.
    lo: f64,
    /// A `prior_from` of this weight, at 0.
    prior: Option<f64>,
}

const LAM: f64 = 0.965_936_328_924_845_5; // 0.5^(1/20)

/// 200 rows of `y = 2a`, then 200 of `y = 0.1a`, over `a` and `a + apart * e`,
/// under a most of 0.1 and 10: the model's slopes, and the solve of the
/// decayed Gram summed here from the rows, started from nothing, and that
/// Gram's smallest curvature.
fn both(p: Path, apart: f64) -> ([f64; 2], [f64; 2], f64) {
    let con = Constraint {
        lo: vec![p.lo; 2],
        hi: vec![0.1, 10.0],
        sum: None,
    };
    let mut m = EwRidge::new(EwRidgeCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: p.intercept,
        decay: Decay::Halflife(20.0),
        ridge: vec![p.ridge],
        feature_sets: vec![],
        standardize: p.standardize,
        ridge_scale: p.sum,
        session_shrink: None,
        long_half_life: None,
        coef_prior: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: Some(con.clone()),
        prior_weight: p.prior,
        prior_include_intercept: true,
    })
    .unwrap();
    let zeros = vec![vec![0.0; 2 + usize::from(p.intercept)]];
    let mut r = Draw(0x9E37_79B9_7F4A_7C15);
    let mut rows: Vec<([f64; 2], f64)> = Vec::new();
    for i in 0..400 {
        let a = r.unit() - 0.5;
        let x = [a, a + apart * (r.unit() - 0.5)];
        let y = if i < 200 { 2.0 } else { 0.1 } * a;
        if p.prior.is_some() {
            m.set_dynamic_prior(Some(zeros.clone())).unwrap();
        }
        m.step(&x, &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, 1.0);
        rows.push((x, y));
    }
    // The moments by their definition, about the means where there is an
    // intercept.
    let ws: Vec<f64> = (0..rows.len())
        .map(|i| LAM.powi((rows.len() - 1 - i) as i32))
        .collect();
    let w: f64 = ws.iter().sum();
    let mean = |of: &dyn Fn(usize) -> f64| (0..rows.len()).map(|i| ws[i] * of(i)).sum::<f64>() / w;
    let col = |k: usize, i: usize| if k < 2 { rows[i].0[k] } else { rows[i].1 };
    let centre: Vec<f64> = (0..3)
        .map(|k| {
            if p.intercept {
                mean(&|i| col(k, i))
            } else {
                0.0
            }
        })
        .collect();
    let s = |j: usize, k: usize| mean(&|i| (col(j, i) - centre[j]) * (col(k, i) - centre[k]));
    let a = [s(0, 0), 0.0, s(1, 0), s(1, 1)];
    let raw = [0, 1].map(|j| mean(&|i| col(j, i) * col(j, i)));
    let mut out = [0.0; 2];
    // On the sum scale the ridge is a prior of the first row's, which decays.
    let decayed = LAM.powi(rows.len() as i32 - 1) / w;
    let ridge = p.ridge * if p.sum { decayed } else { 1.0 } + p.prior.unwrap_or(0.0) / w;
    let got = solve_ridge_qp(
        &a,
        &[s(0, 2), s(1, 2)],
        2,
        ridge,
        p.standardize,
        p.intercept.then_some(raw.as_slice()),
        None,
        &con,
        None,
        &mut QpWork::default(),
        &mut out,
    );
    assert_eq!(got.status, QpStatus::Converged);
    // A fit with a prior is solved as it is read, so the slopes are read off
    // the predictions.
    let at = |x: [f64; 2]| m.predict(&x, 0.0).pred[0];
    let zero = at([0.0, 0.0]);
    let rho = a[2] / (a[0] * a[3]).sqrt();
    let least = (1.0 - rho).max(0.0) + ridge / if p.standardize { 1.0 } else { a[0] };
    ([at([1.0, 0.0]) - zero, at([0.0, 1.0]) - zero], out, least)
}

#[test]
fn a_bounded_fit_does_not_depend_on_the_fit_before_it() {
    let mut wrong = Vec::new();
    for sum in [false, true] {
        for intercept in [false, true] {
            for standardize in [false, true] {
                if sum && standardize {
                    continue;
                }
                for ((ridge, prior), lo) in [
                    (0.0, None),
                    (1e-12, None),
                    (1e-9, None),
                    (1e-3, None),
                    (0.0, Some(1e-12)),
                    (0.0, Some(1e-6)),
                    (1e-12, Some(1e-9)),
                ]
                .into_iter()
                .flat_map(|r| [f64::NEG_INFINITY, 0.0].map(|lo| (r, lo)))
                {
                    let p = Path {
                        sum,
                        intercept,
                        standardize,
                        ridge,
                        prior,
                        lo,
                    };
                    for apart in [0.0, 1e-7, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0] {
                        let (model, cold, least) = both(p, apart);
                        let off = (0..2)
                            .map(|k| (model[k] - cold[k]).abs())
                            .fold(0.0, f64::max);
                        // The two Grams differ by rounding, which the
                        // smallest curvature magnifies.
                        let size = 1.0 + cold[0].abs() + cold[1].abs();
                        let tol = if apart == 0.0 {
                            1e-4
                        } else {
                            size * (1e-6 + 64.0 * f64::EPSILON / least)
                        };
                        if off > tol {
                            wrong.push(format!("{p:?} {apart:e}: {model:?} against {cold:?}"));
                        }
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} differ:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
