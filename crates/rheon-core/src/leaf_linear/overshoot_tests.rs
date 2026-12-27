//! The perceptron leaf's step, of itself, never carries its prediction past
//! the row's own target, however far the row moves the spread the step is read
//! in.

use super::*;
use crate::*;

struct Draw(u64);

impl Draw {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        (-2.0 * (1.0 - self.unit()).ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()
    }
}

/// A row: its features, its target and its weight.
type Row = ([f64; 3], f64, f64);

/// The mean and spread of `of` over `rows`, from the rows themselves.
fn spread(rows: &[Row], of: impl Fn(&Row) -> f64) -> (f64, f64) {
    let w: f64 = rows.iter().map(|r| r.2).sum();
    let u = w / rows.len() as f64;
    let m = rows.iter().map(|r| r.2 * of(r)).sum::<f64>() / w;
    let s = rows.iter().map(|r| r.2 * (of(r) - m).powi(2)).sum::<f64>();
    (m, (s / (w - u)).sqrt())
}

/// The leaf's step as it was before the bound: in the units before the row,
/// whatever the row does to them.
fn unbounded(p: &PerceptronLeaf, rows: &[Row], (x, y, w): &Row, lr: f64) -> (f64, Vec<f64>) {
    let sd = |s: f64| (s / (p.w_sum - p.own_size)).sqrt();
    let y_sd = sd(p.y_s);
    assert!(rows.len() > 1 && y_sd > 0.0);
    let z: Vec<f64> = (0..3)
        .map(|j| (x[j] - p.x_mean[j]) / sd(p.x_s[j]))
        .collect();
    let (mut z_hat, mut norm2) = (p.bias, 1.0);
    for (b, z) in p.weights.iter().zip(&z) {
        z_hat += b * z;
        norm2 += z * z;
    }
    let next_u = crate::own_size::after(p.own_size, p.w_sum, *w);
    let ew = 2.0 * lr * (w / next_u);
    let step = ew / (1.0 + ew * norm2) * ((y - p.y_mean) / y_sd - z_hat);
    let weights = p.weights.iter().zip(&z).map(|(b, z)| b + step * z);
    (p.bias + step, weights.collect())
}

/// Over ordinary rows and wild ones, at learning rates small and large and
/// weights 1 and others: the prediction moves toward the row's target by
/// `min((s'/s) a n2, 1)` of the residual, `s` and `s'` read from the rows
/// themselves; and where that is under 1 the step is the unbounded one to
/// the bit.
#[test]
fn a_step_never_passes_the_rows_own_target() {
    let (mut capped, mut free) = (0, 0);
    for seed in 1..=40u64 {
        let mut r = Draw(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for lr in [0.01, 0.3, 5.0] {
            let cfg = LeafLinearCfg {
                learning_rate: lr,
                ..Default::default()
            };
            let mut p = PerceptronLeaf::new(3, true);
            let mut rows: Vec<Row> = Vec::new();
            for i in 0..60 {
                let x = [r.normal(), r.normal(), r.normal()];
                let mut y = 1.0 + 2.0 * x[0] - x[1] + 0.5 * r.normal();
                if i > 5 && r.unit() < 0.1 {
                    y = 10f64.powf(6.0 * r.unit()) * if r.unit() < 0.5 { -1.0 } else { 1.0 };
                }
                let row = (x, y, if seed % 2 == 0 { 1.0 } else { 0.5 + r.unit() });
                if rows.len() < 4 {
                    p.update(&row.0, row.1, row.2, &cfg);
                    rows.push(row);
                    continue;
                }
                let (m, s) = spread(&rows, |r| r.1);
                let z: Vec<f64> = (0..3)
                    .map(|j| {
                        let (m, s) = spread(&rows, |r| r.0[j]);
                        (x[j] - m) / s
                    })
                    .collect();
                let n2 = 1.0 + z.iter().map(|z| z * z).sum::<f64>();
                let at = |p: &PerceptronLeaf| {
                    p.bias + p.weights.iter().zip(&z).map(|(b, z)| b * z).sum::<f64>()
                };
                let before = at(&p);
                let resid = y - (m + s * before);
                let old = unbounded(&p, &rows, &row, lr);
                p.update(&row.0, row.1, row.2, &cfg);
                rows.push(row);
                let (_, s_new) = spread(&rows, |r| r.1);
                let u_new = rows.iter().map(|r| r.2).sum::<f64>() / rows.len() as f64;
                let moved = s_new * (at(&p) - before) / resid;
                let ew = 2.0 * lr * (row.2 / u_new);
                let reach = s_new / s * ew * n2 / (1.0 + ew * n2);
                // The difference of two scores is as good as the scores.
                let tol = 1e-9 * (1.0 + s_new * (before.abs() + 1.0) / resid.abs());
                let want = reach.min(1.0);
                assert!(
                    (moved - want).abs() <= tol,
                    "seed {seed} lr {lr} row {i}: moved {moved} of the residual, not {want}"
                );
                if reach < 1.0 - 1e-9 {
                    free += 1;
                    assert_eq!((p.bias, p.weights.clone()), old, "seed {seed} row {i}");
                } else if reach > 1.0 + 1e-9 {
                    capped += 1;
                    assert_ne!(p.bias, old.0, "seed {seed} lr {lr} row {i}");
                }
            }
        }
    }
    assert!(capped > 200 && free > 200, "{capped} capped, {free} free");
}

/// One target `$wild` off after 200 rows: the worst error over the next 100.
/// A macro, since the bagging wrapper has the models' methods and not their
/// trait.
macro_rules! worst {
    ($model:expr, $wild:expr) => {{
        let mut m = $model;
        let mut r = Draw(0x9E37_79B9_7F4A_7C15);
        let mut worst = 0.0f64;
        for i in 0..300 {
            let x = [r.normal(), r.normal(), r.normal()];
            let truth = 1.0 + 2.0 * x[0] - x[1];
            if i > 200 {
                worst = worst.max((m.predict(&x, 1.0).pred[0] - truth).abs());
            }
            let y = if i == 200 {
                $wild
            } else {
                truth + 0.5 * r.normal()
            };
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        worst
    }};
}

/// Each model that holds the leaf errs by no more than a few times the wild
/// target after it, and in proportion to it: a thousand times the target, a
/// thousand times the error, where the square would give a million.
#[test]
fn every_model_with_the_leaf_errs_in_proportion_to_a_wild_target() {
    let leaf_prediction = RegLeafPrediction::Model;
    let tree = move || {
        HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            n_features: 3,
            n_targets: 1,
            leaf_prediction,
            ..Default::default()
        })
        .unwrap()
    };
    type Run = Box<dyn Fn(f64) -> f64>;
    let models: [(&str, Run); 5] = [
        (
            "hoeffding_tree_regressor",
            Box::new(move |y| worst!(tree(), y)),
        ),
        (
            "hat_regressor",
            Box::new(move |y| {
                let cfg = HatRegressorCfg {
                    n_features: 3,
                    n_targets: 1,
                    leaf_prediction,
                    ..Default::default()
                };
                worst!(HatRegressor::new(cfg).unwrap(), y)
            }),
        ),
        (
            "amrules",
            Box::new(move |y| {
                let cfg = AmRulesCfg {
                    n_features: 3,
                    n_targets: 1,
                    pred_type: leaf_prediction,
                    ..Default::default()
                };
                worst!(AmRules::new(cfg).unwrap(), y)
            }),
        ),
        (
            "online_bagging_regressor",
            Box::new(move |y| {
                let cfg = OnlineBaggingRegressorCfg::adwin(1);
                worst!(OnlineBaggingRegressor::new(cfg, tree()).unwrap(), y)
            }),
        ),
        (
            "arf_regressor",
            Box::new(move |y| {
                let cfg = ArfRegressorCfg {
                    n_features: 3,
                    n_targets: 1,
                    leaf_prediction,
                    ..Default::default()
                };
                worst!(ArfRegressor::new(cfg).unwrap(), y)
            }),
        ),
    ];
    for (name, run) in &models {
        let (a, b) = (run(1e6), run(1e9));
        assert!(a > 1e3, "{name}: the wild row reached no leaf ({a:e})");
        assert!(a < 5e6, "{name}: {a:e} after a target 1e6 off");
        assert!(b / a < 2e3, "{name}: {a:e} at 1e6, {b:e} at 1e9");
    }
}
