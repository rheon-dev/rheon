//! A row's leverage read three ways agrees: `h = x' G⁻¹ x / r`, a quadratic
//! form; `g = G⁻¹ x / r`, a product, whose `x · g` is that `h`; and the
//! diagonal of `G⁻¹ / r`, whose entries are what `g` gives at a row of zeros
//! and at unit rows. Under process noise on rows the clock has moved, where
//! the product adds the noise itself (mutation testing of
//! `row_gram_leverage_into`).

use super::*;
use crate::OnlineModel;

const K: usize = 2;

fn filter(
    noise_units: bool,
    obs_var: Option<f64>,
    revert: f64,
    standardize: bool,
    intercept: bool,
    share_p: bool,
) -> Kalman {
    let k = K + usize::from(intercept);
    Kalman::new(KalmanCfg {
        n_features: K,
        n_targets: 2,
        fit_intercept: intercept,
        decay: Decay::Halflife(60.0),
        half_life: vec![30.0],
        q: Some((0..k).map(|i| 0.05 * (i + 1) as f64).collect()),
        obs_var,
        p0: 1.0,
        share_p,
        min_weight: 3.0,
        revert_half_life: vec![revert],
        standardize,
        min_weight_holds_learning: false,
        noise_units,
        horizons: vec![],
        obs: Default::default(),
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    })
    .unwrap()
}

/// `h`, `g` and the diagonal for the row `x`.
fn read(m: &Kalman, x: &[f64], d: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mut h, mut g, mut diag) = (vec![], vec![], vec![]);
    assert!(m.row_gram_leverage_into(x, d, true, &mut h, &mut g, &mut diag));
    (h, g, diag)
}

fn close(got: f64, want: f64, scale: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-9 * scale,
        "{what}: {got} vs {want}"
    );
}

#[test]
fn the_product_and_the_diagonal_agree_with_the_quadratic_form() {
    let mut checked = 0;
    for (noise_units, obs_var) in [(true, None), (true, Some(0.5)), (false, None)] {
        for revert in [f64::INFINITY, 12.0] {
            for standardize in [false, true] {
                for intercept in [false, true] {
                    for share_p in [false, true] {
                        let what = format!(
                            "{noise_units} {obs_var:?} {revert} {standardize} {intercept} {share_p}"
                        );
                        let mut m = filter(
                            noise_units,
                            obs_var,
                            revert,
                            standardize,
                            intercept,
                            share_p,
                        );
                        for i in 0..30 {
                            let t = f64::from(i);
                            let grow = 1.0 + t / 10.0;
                            let x = [3.0 + grow * (1.3 * t).sin(), -2.0 + (0.7 * t).cos()];
                            let y = [
                                Some(1.0 + x[0] - 0.5 * x[1] + 0.1 * (2.1 * t).sin()),
                                Some(x[1] + 0.2 * (1.9 * t).cos()),
                            ];
                            let d = if i == 0 { 0.0 } else { 1.0 };
                            m.step(&x, &y, d, 1.0);
                            if i < 8 {
                                continue;
                            }
                            for ahead in [0.0, 2.5, 40.0] {
                                for row in [[1.5, -0.5], [-4.0, 3.0]] {
                                    let (h, g, _) = read(&m, &row, ahead);
                                    let k = K + usize::from(intercept);
                                    for j in 0..2 {
                                        let g = &g[j * k..(j + 1) * k];
                                        let z: Vec<f64> = intercept
                                            .then_some(1.0)
                                            .into_iter()
                                            .chain(row)
                                            .collect();
                                        let dot: f64 = z.iter().zip(g).map(|(a, b)| a * b).sum();
                                        let size: f64 =
                                            z.iter().zip(g).map(|(a, b)| (a * b).abs()).sum();
                                        close(dot, h[j], size, &what);
                                        checked += 1;
                                    }
                                }
                                // The diagonal, from the product at rows
                                // of zeros and of units.
                                let k = K + usize::from(intercept);
                                let (_, at_zero, diag) = read(&m, &[0.0; K], ahead);
                                for f in 0..K {
                                    let mut unit = [0.0; K];
                                    unit[f] = 1.0;
                                    let (_, at_unit, _) = read(&m, &unit, ahead);
                                    let slot = f + usize::from(intercept);
                                    for j in 0..2 {
                                        let got = at_unit[j * k + slot] - at_zero[j * k + slot];
                                        let want = diag[j * k + slot];
                                        let size = at_unit[j * k + slot].abs()
                                            + at_zero[j * k + slot].abs();
                                        close(got, want, size.max(want.abs()), &what);
                                    }
                                }
                                if intercept {
                                    for j in 0..2 {
                                        let want = diag[j * k];
                                        close(at_zero[j * k], want, want.abs(), &what);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 10_000, "{checked}");
}
