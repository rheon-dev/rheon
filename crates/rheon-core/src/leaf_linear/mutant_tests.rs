//! The leaf models against their documented updates, the module's saturating
//! steps at their edges, and the checks a restored state passes.

use super::*;
use crate::oracle;

/// A stream of `k` features with a target linear in them, weights in
/// `[0.25, 2.25)`; feature 1 is constant at 4.
fn stream(k: usize, n: usize, seed: u64) -> Vec<(Vec<f64>, f64, f64)> {
    let mut s = seed;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..k)
                .map(|j| {
                    if j == 1 {
                        4.0
                    } else {
                        4.0 * next() - 2.0 + j as f64
                    }
                })
                .collect();
            let y = 1.0
                + x.iter()
                    .enumerate()
                    .map(|(j, v)| (j as f64 - 1.0) * v)
                    .sum::<f64>()
                + next()
                - 0.5;
            (x, y, 0.25 + 2.0 * next())
        })
        .collect()
}

/// The weighted mean and sum of squared deviations of `v`.
fn moments(v: &[(f64, f64)]) -> (f64, f64, f64) {
    let w: f64 = v.iter().map(|p| p.1).sum();
    let m = v.iter().map(|p| p.0 * p.1).sum::<f64>() / w;
    let s = v.iter().map(|p| p.1 * (p.0 - m) * (p.0 - m)).sum();
    (w, m, s)
}

/// `sqrt(S / (W - 1))` where `W > 1` and `S > 0`, else 0.
fn sd_of(s: f64, w: f64) -> f64 {
    if w > 1.0 && s > 0.0 {
        (s / (w - 1.0)).sqrt()
    } else {
        0.0
    }
}

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(1.0)
}

/// The standardized perceptron's documented update, its moments taken afresh
/// from the rows before each one.
#[test]
fn the_standardized_perceptron_takes_the_proximal_step() {
    let (k, lr, l2) = (3, 0.05, 0.01);
    let cfg = LeafLinearCfg {
        learning_rate: lr,
        l2,
        ..LeafLinearCfg::default()
    };
    let rows = stream(k, 60, 5);
    let mut leaf = PerceptronLeaf::new(k, true);
    let (mut bias, mut weights) = (0.0, vec![0.0; k]);
    assert_eq!(leaf.predict(&rows[0].0), None);
    for t in 0..rows.len() {
        let (x, y, w) = &rows[t];
        let past = &rows[..t];
        let z_and_scale = (!past.is_empty()).then(|| {
            let (n, my, sy) = moments(&past.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
            let y_sd = sd_of(sy, n);
            let z: Vec<f64> = (0..k)
                .map(|j| {
                    let col: Vec<_> = past.iter().map(|r| (r.0[j], r.2)).collect();
                    let (n, m, s) = moments(&col);
                    let sd = sd_of(s, n);
                    if sd > 0.0 { (x[j] - m) / sd } else { 0.0 }
                })
                .collect();
            (my, y_sd, z)
        });
        if let Some((my, y_sd, z)) = &z_and_scale {
            let z_hat = bias + weights.iter().zip(z).map(|(a, b)| a * b).sum::<f64>();
            let want = if *y_sd > 0.0 { my + y_sd * z_hat } else { *my };
            let got = leaf.predict(x).unwrap();
            assert!(close(got, want, 1e-9), "{t}: {got} {want}");
            if *y_sd > 0.0 {
                let err = (y - my) / y_sd - z_hat;
                let norm2 = 1.0 + z.iter().map(|v| v * v).sum::<f64>();
                let ew = 2.0 * lr * w;
                let step = ew / (1.0 + ew * norm2) * err;
                bias += step;
                for (wj, zj) in weights.iter_mut().zip(z) {
                    *wj = (*wj + step * zj) / (1.0 + 2.0 * lr * l2);
                }
            }
        }
        leaf.update(x, *y, *w, &cfg);
        assert!(
            close(leaf.bias, bias, 1e-9),
            "{t}: bias {} {bias}",
            leaf.bias
        );
        for j in 0..k {
            assert!(
                close(leaf.weights[j], weights[j], 1e-9),
                "{t}: w{j} {} {}",
                leaf.weights[j],
                weights[j]
            );
        }
    }
    let (w, my, sy) = moments(&rows.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
    assert!(close(leaf.w_sum, w, 1e-12));
    assert!(close(leaf.y_mean, my, 1e-12) && close(leaf.y_s, sy, 1e-9));
    assert!(leaf.sound(k, true));
}

/// A row lighter than the least normal double teaches nothing, and the
/// least normal one does.
#[test]
fn a_row_below_the_normal_weights_teaches_nothing() {
    for standardize in [true, false] {
        let cfg = LeafLinearCfg {
            standardize,
            ..LeafLinearCfg::default()
        };
        let mut leaf = PerceptronLeaf::new(2, standardize);
        leaf.update(&[1.0, 2.0], 3.0, f64::MIN_POSITIVE / 2.0, &cfg);
        assert_eq!(leaf.w_sum, 0.0, "{standardize}");
        leaf.update(&[1.0, 2.0], 3.0, f64::MIN_POSITIVE, &cfg);
        assert_eq!(leaf.w_sum, f64::MIN_POSITIVE, "{standardize}");
    }
    let cfg = LeafLinearCfg {
        kind: LeafLinearKind::Ridge,
        ..LeafLinearCfg::default()
    };
    let mut ridge = RidgeLeaf::new(1);
    ridge.update(&[1.0], 3.0, f64::MIN_POSITIVE / 2.0, &cfg);
    assert_eq!(ridge.w_sum, 0.0);
    ridge.update(&[1.0], 3.0, f64::MIN_POSITIVE, &cfg);
    assert_eq!(ridge.w_sum, f64::MIN_POSITIVE);
}

/// The unstandardized perceptron is river's SGD: `g = 2 (ŷ − y) w` clipped at
/// `±1e12`, `b −= lr·g`, `w_j −= lr·(g x_j + l2 w_j)`.
#[test]
fn the_raw_perceptron_takes_the_sgd_step() {
    let (k, lr, l2) = (3, 0.02, 0.5);
    let cfg = LeafLinearCfg {
        standardize: false,
        learning_rate: lr,
        l2,
        ..LeafLinearCfg::default()
    };
    let mut leaf = PerceptronLeaf::new(k, false);
    let (mut bias, mut weights, mut total) = (0.0f64, vec![0.0f64; k], 0.0);
    for (t, (x, y, w)) in stream(k, 40, 9).into_iter().enumerate() {
        let y_hat = if t == 0 {
            0.0
        } else {
            bias + weights.iter().zip(&x).map(|(a, b)| a * b).sum::<f64>()
        };
        if t > 0 {
            assert!(close(leaf.predict(&x).unwrap(), y_hat, 1e-9), "{t}");
        }
        let g = (2.0 * (y_hat - y) * w).clamp(-1e12, 1e12);
        bias -= lr * g;
        for j in 0..k {
            weights[j] -= lr * (g * x[j] + l2 * weights[j]);
        }
        total += w;
        leaf.update(&x, y, w, &cfg);
        assert!(close(leaf.bias, bias, 1e-9), "{t}: {} {bias}", leaf.bias);
        for j in 0..k {
            assert!(close(leaf.weights[j], weights[j], 1e-9), "{t}: w{j}");
        }
    }
    assert!(close(leaf.w_sum, total, 1e-12));
}

/// A gradient past the doubles is clipped to the side of its error, and a
/// step on features past `1e100` of size is shrunk by `1 + |x|²`.
#[test]
fn the_raw_step_stays_finite_at_the_input_bound() {
    let cfg = LeafLinearCfg {
        standardize: false,
        learning_rate: 0.5,
        ..LeafLinearCfg::default()
    };
    // Gradient past the doubles, either side: `b = ∓lr·1e12`.
    for (y, want) in [(-1e200, -0.5e12), (1e200, 0.5e12)] {
        let mut leaf = PerceptronLeaf::new(1, false);
        leaf.update(&[0.0], y, 1e120, &cfg);
        assert_eq!(leaf.bias, want, "{y}");
    }
    // `y_hat` past the doubles on the other side of `y` is clipped too.
    let mut leaf = PerceptronLeaf::new(1, false);
    leaf.w_sum = 1.0;
    leaf.bias = 0.0;
    leaf.weights[0] = 1.0;
    leaf.update(&[1e150], -1e150, 1e200, &cfg);
    assert_eq!(leaf.bias, -(0.5 / (1.0 + 1e300)) * 1e12);
    // Features at the bound shrink the step; small ones leave it whole.
    for (x, shrunk) in [(1e90, false), (1e150, true)] {
        let mut leaf = PerceptronLeaf::new(1, false);
        leaf.update(&[x], 1.0, 1.0, &cfg);
        // `g = −2`, the step `lr` or `lr / (1 + x²)`.
        let step = if shrunk { 0.5 / (1.0 + x * x) } else { 0.5 };
        assert_eq!(leaf.bias, step * 2.0, "{x}");
        assert_eq!(leaf.weights[0], step * 2.0 * x, "{x}");
    }
    // A square past the doubles reads the norm as `1e200`.
    let mut leaf = PerceptronLeaf::new(1, false);
    leaf.update(&[1e200], 1.0, 1.0, &cfg);
    let step = 0.5 / (1.0 + 1e200);
    assert_eq!(leaf.bias, step * 2.0);
}

/// The standardized deviation and prediction guards: no spread without more
/// than one row of weight, no standardized step on a constant target, and a
/// constant feature moves no weight.
#[test]
fn the_standardizing_guards() {
    assert_eq!(PerceptronLeaf::std_of(2.0, 1.0), 0.0);
    assert_eq!(PerceptronLeaf::std_of(2.0, 0.5), 0.0);
    assert_eq!(PerceptronLeaf::std_of(0.0, 3.0), 0.0);
    assert_eq!(PerceptronLeaf::std_of(-1.0, 3.0), 0.0);
    assert_eq!(PerceptronLeaf::std_of(8.0, 3.0), 2.0);
    assert_eq!(PerceptronLeaf::std_of(f64::INFINITY, 3.0), 0.0);
    assert_eq!(PerceptronLeaf::std_of(f64::MIN_POSITIVE, 1e300), 0.0);
    // A constant target keeps the mean, with no weights moved.
    let cfg = LeafLinearCfg::default();
    let mut leaf = PerceptronLeaf::new(1, true);
    for i in 0..10 {
        leaf.update(&[f64::from(i)], 5.0, 1.0, &cfg);
    }
    assert_eq!(leaf.weights, [0.0]);
    assert_eq!(leaf.bias, 0.0);
    assert_eq!(leaf.predict(&[100.0]), Some(5.0));
}

/// The ridge leaf is the closed-form weighted ridge regression over its rows,
/// in raw or correlation coordinates, a constant feature getting no slope,
/// with up to and past 16 features.
#[test]
fn the_ridge_leaf_is_the_closed_form() {
    for k in [3, 18] {
        for standardize in [false, true] {
            let ridge = 0.7;
            let cfg = LeafLinearCfg {
                kind: LeafLinearKind::Ridge,
                ridge,
                standardize,
                ..LeafLinearCfg::default()
            };
            let rows = stream(k, 50, 3);
            let mut leaf = RidgeLeaf::new(k);
            assert_eq!(leaf.predict(&rows[0].0), None);
            for t in 0..rows.len() {
                let (x, y, w) = &rows[t];
                leaf.update(x, *y, *w, &cfg);
                let (coef, intercept) = closed_ridge(k, &rows[..=t], ridge, standardize, None);
                for j in 0..k {
                    assert!(
                        close(leaf.coef[j], coef[j], 1e-7),
                        "k {k} {standardize} t {t} c{j}: {} {}",
                        leaf.coef[j],
                        coef[j]
                    );
                }
                assert!(close(leaf.intercept, intercept, 1e-7), "{t}");
                let at: Vec<f64> = (0..k).map(|j| j as f64 * 0.25 - 1.0).collect();
                let want = intercept + at.iter().zip(&coef).map(|(a, b)| a * b).sum::<f64>();
                assert!(close(leaf.predict(&at).unwrap(), want, 1e-7), "{t}");
            }
            let w: f64 = rows.iter().map(|r| r.2).sum();
            assert!(close(leaf.w_sum, w, 1e-12));
            assert!(leaf.sound(k));
        }
    }
}

/// The weighted ridge fit of the rows: `(C + (ridge/W)·D) β = c + (ridge/W)·
/// D·β₀`, in correlation coordinates when `standardize` (`D` the diagonal of
/// `C`, a feature of no spread getting `β = 0`).
fn closed_ridge(
    k: usize,
    rows: &[(Vec<f64>, f64, f64)],
    ridge: f64,
    standardize: bool,
    prior: Option<&[f64]>,
) -> (Vec<f64>, f64) {
    let w: f64 = rows.iter().map(|r| r.2).sum();
    let mx: Vec<f64> = (0..k)
        .map(|j| rows.iter().map(|r| r.2 * r.0[j]).sum::<f64>() / w)
        .collect();
    let my = rows.iter().map(|r| r.2 * r.1).sum::<f64>() / w;
    let c: Vec<f64> = (0..k * k)
        .map(|ij| {
            let (i, j) = (ij / k, ij % k);
            rows.iter()
                .map(|r| r.2 * (r.0[i] - mx[i]) * (r.0[j] - mx[j]))
                .sum::<f64>()
                / w
        })
        .collect();
    let cy: Vec<f64> = (0..k)
        .map(|i| {
            rows.iter()
                .map(|r| r.2 * (r.0[i] - mx[i]) * (r.1 - my))
                .sum::<f64>()
                / w
        })
        .collect();
    let pen = ridge / w;
    let spread = |i: usize| standardize && c[i * k + i] > 1e-24;
    let d: Vec<f64> = (0..k)
        .map(|i| {
            if !standardize {
                1.0
            } else if spread(i) {
                c[i * k + i].sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let keep: Vec<usize> = (0..k).filter(|&i| d[i] > 0.0).collect();
    let n = keep.len();
    let a: Vec<f64> = (0..n * n)
        .map(|pq| {
            let (i, j) = (keep[pq / n], keep[pq % n]);
            c[i * k + j] / (d[i] * d[j]) + if i == j { pen } else { 0.0 }
        })
        .collect();
    let b: Vec<f64> = keep
        .iter()
        .map(|&i| cy[i] / d[i] + pen * d[i] * prior.map_or(0.0, |p| p[i]))
        .collect();
    let beta = if n > 0 {
        oracle::solve(&a, &b)
    } else {
        Vec::new()
    };
    let mut coef = vec![0.0; k];
    for (p, &i) in keep.iter().enumerate() {
        coef[i] = beta[p] / d[i];
    }
    let intercept = my - coef.iter().zip(&mx).map(|(a, b)| a * b).sum::<f64>();
    (coef, intercept)
}

/// A child starts from its parent's slopes: its first row is fitted at them,
/// and its fits are ridge regressions toward them.
#[test]
fn a_child_fits_toward_the_parents_slopes() {
    let k = 3;
    for standardize in [false, true] {
        let cfg = LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ridge: 2.0,
            standardize,
            ..LeafLinearCfg::default()
        };
        let rows = stream(k, 30, 17);
        let mut parent = RidgeLeaf::new(k);
        // A parent that has learned nothing hands on no prior.
        assert!(parent.inherit().prior_coef.is_empty());
        for (x, y, w) in &rows[..10] {
            parent.update(x, *y, *w, &cfg);
        }
        let mut child = parent.inherit();
        assert_eq!(child.prior_coef, parent.coef);
        assert_eq!((child.w_sum, child.intercept), (0.0, 0.0));
        assert_eq!(child.coef, vec![0.0; k]);
        assert_eq!(child.c_xx, vec![0.0; 6]);
        let own = &rows[10..];
        for t in 0..own.len() {
            let (x, y, w) = &own[t];
            child.update(x, *y, *w, &cfg);
            if t == 0 {
                assert_eq!(child.coef, parent.coef);
                let ic = y - parent.coef.iter().zip(x).map(|(a, b)| a * b).sum::<f64>();
                assert!(close(child.intercept, ic, 1e-12));
                continue;
            }
            let prior = (parent.coef.len() == k).then_some(parent.coef.as_slice());
            let (coef, ic) = closed_ridge(k, &own[..=t], 2.0, standardize, prior);
            for j in 0..k {
                // Without spread a feature keeps no slope either way.
                if standardize && j == 1 {
                    continue;
                }
                assert!(
                    close(child.coef[j], coef[j], 1e-7),
                    "{standardize} {t} c{j}: {} {}",
                    child.coef[j],
                    coef[j]
                );
            }
            assert!(close(child.intercept, ic, 1e-7), "{standardize} {t}");
        }
    }
    // A prior whose dot with the row is past the doubles is not taken.
    let cfg = LeafLinearCfg {
        kind: LeafLinearKind::Ridge,
        ..LeafLinearCfg::default()
    };
    let mut leaf = RidgeLeaf::new(1);
    leaf.prior_coef = vec![1e200];
    leaf.update(&[1e200], 7.0, 1.0, &cfg);
    assert_eq!((leaf.coef.clone(), leaf.intercept), (vec![0.0], 7.0));
    // A prior of another size is no prior.
    let mut leaf = RidgeLeaf::new(2);
    leaf.prior_coef = vec![3.0];
    leaf.update(&[1.0, 1.0], 7.0, 1.0, &cfg);
    assert_eq!((leaf.coef.clone(), leaf.intercept), (vec![0.0, 0.0], 7.0));
}

/// Features of no spread, a penalty past the doubles and a fit past them
/// leave the mean.
#[test]
fn a_fit_that_cannot_be_made_is_the_mean() {
    let cfg = LeafLinearCfg {
        kind: LeafLinearKind::Ridge,
        ..LeafLinearCfg::default()
    };
    // No features: the mean.
    let mut none = RidgeLeaf::new(0);
    none.update(&[], 2.0, 1.0, &cfg);
    none.update(&[], 4.0, 1.0, &cfg);
    assert_eq!(none.predict(&[]), Some(3.0));
    // A penalty of `ridge / W` past the doubles.
    let tiny = LeafLinearCfg {
        ridge: 1e200,
        ..cfg.clone()
    };
    let mut leaf = RidgeLeaf::new(1);
    leaf.update(&[1.0], 2.0, 1e-200, &tiny);
    leaf.update(&[2.0], 4.0, 1e-200, &tiny);
    assert_eq!(leaf.coef, [0.0]);
    assert_eq!(leaf.intercept, leaf.y_mean);
}

/// The packed solve is the dense solve of the same symmetric matrix; a
/// matrix only semidefinite is solved with the least jitter that factors it,
/// and one that is not positive is refused.
#[test]
fn the_packed_solve_is_the_dense_one() {
    let a = [4.0, 2.0, 5.0, -1.0, 0.5, 3.0];
    let full = [4.0, 2.0, -1.0, 2.0, 5.0, 0.5, -1.0, 0.5, 3.0];
    let b = [1.0, -2.0, 0.5];
    let mut out = [0.0; 3];
    assert!(solve_packed_spd(&a, &b, 3, &mut out));
    for (got, want) in out.iter().zip(oracle::solve(&full, &b)) {
        assert!(close(*got, want, 1e-12), "{got} {want}");
    }
    // Rank one: the first rung that factors it adds `1e-12` of the mean
    // diagonal, and the answer is that matrix's.
    let singular = [1.0, 1.0, 1.0];
    assert!(solve_packed_spd(&singular, &[2.0, 2.0], 2, &mut out[..2]));
    let jitter = 1e-12;
    let want = oracle::solve(&[1.0 + jitter, 1.0, 1.0, 1.0 + jitter], &[2.0, 2.0]);
    assert!(close(out[0], want[0], 1e-3), "{} {}", out[0], want[0]);
    assert!(close(out[0] + out[1], 2.0, 1e-9));
    // Negative and past the doubles: refused.
    assert!(!solve_packed_spd(&[-1.0], &[1.0], 1, &mut out[..1]));
    assert!(!solve_packed_spd(&[f64::NAN], &[1.0], 1, &mut out[..1]));
    assert!(!solve_packed_spd(
        &[f64::INFINITY],
        &[1.0],
        1,
        &mut out[..1]
    ));
    assert!(!solve_packed_spd(
        &[1.0],
        &[f64::INFINITY],
        1,
        &mut out[..1]
    ));
    // A matrix of all zeros is factored at the unit jitter.
    assert!(solve_packed_spd(&[0.0], &[1.0], 1, &mut out[..1]));
    assert!(close(out[0], 1e12, 1e-9), "{}", out[0]);
    // 17 features take the heap paths.
    let k = 17;
    let mut packed = Vec::new();
    let mut dense = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            let v = if i == j { 20.0 + i as f64 } else { 0.5 };
            packed.push(v);
            dense[i * k + j] = v;
            dense[j * k + i] = v;
        }
    }
    let b: Vec<f64> = (0..k).map(|i| i as f64 - 8.0).collect();
    let mut out = vec![0.0; k];
    assert!(solve_packed_spd(&packed, &b, k, &mut out));
    for (got, want) in out.iter().zip(oracle::solve(&dense, &b)) {
        assert!(close(*got, want, 1e-10), "{got} {want}");
    }
}

#[test]
fn the_packed_index_and_length() {
    assert_eq!([tri_len(0), tri_len(1), tri_len(4)], [0, 1, 10]);
    assert_eq!(
        [tri_idx(0, 0), tri_idx(1, 0), tri_idx(1, 1), tri_idx(3, 2)],
        [0, 1, 2, 8]
    );
}

/// The saturating steps stop at the largest double, keeping the sign, and a
/// mean moves by its share of the deviation.
#[test]
fn the_saturating_steps() {
    assert_eq!(sat_add(1.0, 2.0), 3.0);
    assert_eq!(sat_add(f64::MAX, f64::MAX), f64::MAX);
    assert_eq!(sat_add(-f64::MAX, -f64::MAX), -f64::MAX);
    assert_eq!(sat_mul(2.0, 3.0), 6.0);
    assert_eq!(sat_mul(1e200, 1e200), f64::MAX);
    assert_eq!(sat_mul(-1e200, 1e200), -f64::MAX);
    assert_eq!(sq_sat(3.0), 9.0);
    assert_eq!(sq_sat(1e200), f64::MAX);
    assert_eq!(sq_sat(f64::INFINITY), f64::MAX);
    assert_eq!(sq_sat(f64::NEG_INFINITY), f64::MAX);
    assert_eq!(welford_mean(2.0, 6.0, 0.25), 3.0);
    // A difference past the doubles takes the two weighted parts.
    assert_eq!(welford_mean(-f64::MAX, f64::MAX, 0.5), 0.0);
    // `S + w (v − m_old)(v − m_new)`.
    assert_eq!(welford_s(5.0, 1.0, 2.0, 3.0, 4.0), 5.0 + 4.0 * 2.0 * 1.0);
    assert_eq!(welford_s(5.0, 3.0, 2.0, 3.0, 4.0), 5.0);
    assert_eq!(welford_s(5.0, 1.0, 4.0, 3.0, 4.0), 5.0);
    assert_eq!(welford_s(f64::MAX, -1e200, 1e200, 0.0, 1.0), f64::MAX);
    assert_eq!(welford_s(5.0, -1e200, -1e200, 1e200, 1.0), f64::MAX);
    assert_eq!(welford_s(5.0, f64::INFINITY, 0.0, f64::INFINITY, 1.0), 5.0);
}
