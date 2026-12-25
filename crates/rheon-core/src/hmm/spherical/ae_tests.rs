//! The isotropic accumulator against its weighted moments summed from the
//! rows, its constructors' bounds and the states a restore refuses.

use super::*;

const K: usize = 3;

fn row(i: usize) -> [f64; K] {
    [
        (i % 7) as f64 / 2.0 - 1.0,
        ((i * 5) % 9) as f64,
        4.0 - (i % 4) as f64,
    ]
}

/// Weight `w_i λ^(n - i)` for row `i` of `n`, a row of weight 0 forgetting
/// with the rest.
fn weights(ws: &[f64], lam: f64) -> Vec<f64> {
    let n = ws.len();
    ws.iter()
        .enumerate()
        .map(|(i, w)| w * lam.powi((n - 1 - i) as i32))
        .collect()
}

fn moments(xs: &[[f64; K]], w: &[f64]) -> (f64, [f64; K], f64) {
    let total: f64 = w.iter().sum();
    let mean: [f64; K] =
        std::array::from_fn(|j| xs.iter().zip(w).map(|(x, w)| w * x[j]).sum::<f64>() / total);
    let var = xs
        .iter()
        .zip(w)
        .map(|(x, w)| w * (0..K).map(|j| (x[j] - mean[j]).powi(2)).sum::<f64>())
        .sum::<f64>()
        / total
        / K as f64;
    (total, mean, var)
}

fn near(a: f64, b: f64, what: &str) {
    assert!((a - b).abs() <= 1e-12 * b.abs().max(1.0), "{what}: {a} {b}");
}

const LAM: f64 = 0.9;
const WS: [f64; 9] = [2.0, 1.0, 0.0, 0.5, 3.0, 1.0, 0.0, 1.0, 0.25];

#[test]
fn the_update_is_the_weighted_mean_and_variance() {
    let mut s = EwCovSpherical::with_precision_prior(K, 0.5).unwrap();
    let mut xs = Vec::new();
    for (i, &w) in WS.iter().enumerate() {
        s.update(&row(i), LAM, w);
        xs.push(row(i));
        let ws = weights(&WS[..=i], LAM);
        let (total, mean, var) = moments(&xs, &ws);
        near(s.n_eff(), total, "weight");
        for (g, want) in s.means().iter().zip(&mean) {
            near(*g, *want, "mean");
        }
        near(s.var(), var, "variance");
        // The ridge's scale: each row's share the history keeps, from the
        // first row with weight.
        near(
            s.precision_scale(),
            LAM.powi(i as i32) * WS[0] / total,
            "scale",
        );
    }
    assert_eq!(s.rows_learned, 7);
    assert_eq!(s.k(), K);
    let x = [1.0, 2.0, 3.0];
    let sq: f64 = (0..K).map(|j| (x[j] - s.means()[j]).powi(2)).sum();
    near(s.sq_dist(&x), sq, "distance");
}

/// Frozen means learn the variance about them; frozen variances learn the
/// mean alone.
#[test]
fn one_part_learns_while_the_other_holds() {
    let mut s = EwCovSpherical::with_precision_prior(K, 0.5).unwrap();
    for i in 0..5 {
        s.update(&row(i), 1.0, 1.0);
    }
    let (mean, var, scale) = (s.means().to_vec(), s.var(), s.precision_scale());
    let (mut cov, mut mu) = (s.clone(), s.clone());
    let mut total = 5.0;
    let mut about = var * 5.0;
    let mut sum: [f64; K] = std::array::from_fn(|j| mean[j] * 5.0);
    for (i, w) in [(5, 2.0), (6, 0.0), (7, 0.5)] {
        cov.update_cov_only(&row(i), LAM, w);
        mu.update_mean_only(&row(i), LAM, w);
        about = about * LAM + w * (0..K).map(|j| (row(i)[j] - mean[j]).powi(2)).sum::<f64>() / 3.0;
        total = total * LAM + w;
        sum = std::array::from_fn(|j| sum[j] * LAM + w * row(i)[j]);
        near(cov.n_eff(), total, "weight");
        near(cov.var(), about / total, "variance about the frozen mean");
        assert_eq!(cov.means(), &mean[..]);
        near(mu.n_eff(), total, "weight");
        for (g, s) in mu.means().iter().zip(&sum) {
            near(*g, s / total, "mean");
        }
        assert_eq!((mu.var(), mu.precision_scale()), (var, scale));
    }
    near(
        cov.precision_scale(),
        scale * 5.0 * LAM.powi(3) / total,
        "scale",
    );
    assert_eq!((cov.rows_learned, mu.rows_learned), (7, 7));
}

/// A row of weight 0 on an empty state ages nothing, and a weight below 0
/// moves nothing.
#[test]
fn a_row_without_weight_moves_no_moment() {
    for f in [
        EwCovSpherical::update,
        EwCovSpherical::update_mean_only,
        EwCovSpherical::update_cov_only,
    ] {
        let mut s = EwCovSpherical::with_precision_prior(K, 0.5).unwrap();
        f(&mut s, &row(0), LAM, 0.0);
        assert_eq!((s.n_eff(), s.var(), s.rows_learned), (0.0, 0.0, 0));
        f(&mut s, &row(0), LAM, 1.0);
        f(&mut s, &row(1), LAM, 1.0);
        let before = s.clone();
        f(&mut s, &row(2), LAM, -1.0);
        assert_eq!(s, before);
        // A decay of 0 and no weight leaves nothing to divide by.
        f(&mut s, &row(2), 0.0, 0.0);
        assert_eq!(s.n_eff(), 0.0);
        assert!(s.means().iter().all(|m| m.is_finite()));
        // A weight that underflows the shares still stands.
        f(&mut s, &row(3), 1.0, 1.0);
        assert_eq!(s.n_eff(), 1.0);
    }
}

#[test]
fn the_constructors_hold_their_bounds() {
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(
            EwCovSpherical::with_precision_prior(K, bad).is_err(),
            "{bad}"
        );
    }
    let from = |w, means: &[f64], var| EwCovSpherical::from_moments(K, w, means, var, 1.0);
    let good = from(0.0, &[1.0, 2.0, 3.0], 0.0).unwrap();
    assert_eq!(good.means(), [1.0, 2.0, 3.0]);
    let full = from(4.0, &[0.0; 3], 2.5).unwrap();
    assert_eq!((full.n_eff(), full.var()), (4.0, 2.5));
    assert!(from(1.0, &[0.0; 2], 1.0).is_err());
    for bad in [-1.0, f64::INFINITY, f64::NAN] {
        assert!(from(bad, &[0.0; 3], 1.0).is_err(), "weight {bad}");
        assert!(from(1.0, &[0.0; 3], bad).is_err(), "variance {bad}");
    }
}

#[test]
fn a_state_of_the_wrong_shape_or_weights_is_told() {
    let s = EwCovSpherical::from_moments(K, 1.0, &[0.0; 3], 1.0, 1.0).unwrap();
    assert!(s.has_shape(K) && s.has_valid_weights());
    assert!(!s.has_shape(2));
    for change in [
        (|s: &mut EwCovSpherical| s.m.push(0.0)) as fn(&mut EwCovSpherical),
        |s| s.m_lo.push(0.0),
        |s| s.k = 2,
    ] {
        let mut bad = s.clone();
        change(&mut bad);
        assert!(!bad.has_shape(K));
    }
    let changes: [fn(&mut EwCovSpherical, f64); 4] = [
        |s, v| s.w_sum = v,
        |s, v| s.var = v,
        |s, v| s.precision_prior = v,
        |s, v| s.precision_scale = v,
    ];
    for (i, change) in changes.into_iter().enumerate() {
        for bad in [-1.0, f64::INFINITY, f64::NAN] {
            let mut t = s.clone();
            change(&mut t, bad);
            assert!(!t.has_valid_weights(), "field {i}, {bad}");
        }
        let mut t = s.clone();
        change(&mut t, 0.0);
        assert!(t.has_valid_weights(), "field {i}, 0");
    }
}
