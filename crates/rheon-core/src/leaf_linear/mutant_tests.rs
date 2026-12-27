//! The leaf models against their documented updates, the module's saturating
//! steps at their edges, and the checks a restored state passes.

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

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

/// `sqrt(S / (W - u))` where `W > u` and `S > 0`, else 0.
fn sd_of(s: f64, w: f64, u: f64) -> f64 {
    if w > u && s > 0.0 {
        (s / (w - u)).sqrt()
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
            let u = n / past.len() as f64;
            let y_sd = sd_of(sy, n, u);
            let z: Vec<f64> = (0..k)
                .map(|j| {
                    let col: Vec<_> = past.iter().map(|r| (r.0[j], r.2)).collect();
                    let (n, m, s) = moments(&col);
                    let sd = sd_of(s, n, u);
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
                // Cut to the row's own target, read in the spread it leaves.
                let after = &rows[..=t];
                let (n, _, sy) = moments(&after.iter().map(|r| (r.1, r.2)).collect::<Vec<_>>());
                let u_after = n / after.len() as f64;
                let ew = 2.0 * lr * (w / u_after);
                let reach = sd_of(sy, n, u_after) / y_sd * (ew / (1.0 + ew * norm2)) * norm2;
                let step = ew / (1.0 + ew * norm2) / reach.max(1.0) * err;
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
        let u = (total + w) / (t + 1) as f64;
        let g = (2.0 * (y_hat - y) * (w / u)).clamp(-1e12, 1e12);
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
    assert_eq!(PerceptronLeaf::std_of(2.0, 1.0, 1.0), 0.0);
    assert_eq!(PerceptronLeaf::std_of(2.0, 0.5, 1.0), 0.0);
    assert_eq!(PerceptronLeaf::std_of(0.0, 3.0, 1.0), 0.0);
    assert_eq!(PerceptronLeaf::std_of(-1.0, 3.0, 1.0), 0.0);
    assert_eq!(PerceptronLeaf::std_of(8.0, 3.0, 1.0), 2.0);
    let sc = 2f64.powi(-20);
    assert_eq!(PerceptronLeaf::std_of(8.0 * sc, 3.0 * sc, sc), 2.0);
    assert_eq!(PerceptronLeaf::std_of(f64::INFINITY, 3.0, 1.0), 0.0);
    assert_eq!(PerceptronLeaf::std_of(f64::MIN_POSITIVE, 1e300, 1.0), 0.0);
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
    let mean_w = w / rows.len() as f64;
    let pen = ridge / (w / mean_w);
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
    // A penalty of `ridge / (W / own_size)` past the doubles.
    let tiny = LeafLinearCfg {
        ridge: 1e200,
        ..cfg.clone()
    };
    let mut leaf = RidgeLeaf::new(1);
    leaf.update(&[1.0], 2.0, 1.0, &tiny);
    leaf.update(&[2.0], 4.0, 1.0, &tiny);
    leaf.w_sum = 1e-200;
    leaf.own_size = 1.0;
    leaf.solve_fit(&tiny);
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

/// The ladder's jitter is a share of the mean diagonal. A rank-one matrix
/// with mean diagonal 1024 and a right side off its range answers
/// `0.5 / jitter` along the direction the matrix lacks, so the answer reads
/// the jitter back: `1e-12 * 1024`.
#[test]
fn the_jitter_is_a_share_of_the_mean_diagonal() {
    let mut out = [0.0; 2];
    assert!(solve_packed_spd(
        &[1024.0, 1024.0, 1024.0],
        &[1.0, 0.0],
        2,
        &mut out
    ));
    let want = 0.5 / (1e-12 * 1024.0);
    assert!(close(out[0], want, 1e-2), "{} {want}", out[0]);
    assert!(close(out[1], -want, 1e-2), "{} {want}", out[1]);
}

/// A diagonal that the jitter carries past the doubles is no pivot: a matrix
/// that is not positive definite, with one diagonal entry at the largest
/// double, is refused at every rung.
#[test]
fn a_pivot_the_jitter_carries_past_the_doubles_is_refused() {
    let mut out = [0.0; 2];
    assert!(!solve_packed_spd(
        &[f64::MAX, 1.0, 0.0],
        &[1.0, 1.0],
        2,
        &mut out
    ));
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

/// The words of the leaf modes and families parse and read back.
#[test]
fn the_leaf_words() {
    use RegLeafPrediction::{Adaptive, Mean, Model};
    for (mode, word, linear) in [
        (Mean, "mean", false),
        (Model, "model", true),
        (Adaptive, "adaptive", true),
    ] {
        assert_eq!(mode.name(), word);
        assert_eq!(RegLeafPrediction::parse(word), Ok(mode));
        assert_eq!(mode.uses_linear(), linear);
    }
    for (kind, word) in [
        (LeafLinearKind::Perceptron, "perceptron"),
        (LeafLinearKind::Ridge, "ridge"),
    ] {
        assert_eq!(kind.name(), word);
        assert_eq!(LeafLinearKind::parse(word), Ok(kind));
    }
    assert!(RegLeafPrediction::parse("median").is_err());
    assert!(LeafLinearKind::parse("median").is_err());
}

/// The settings are refused at each bound and taken just inside it.
#[test]
fn the_settings_are_checked_at_their_bounds() {
    let good = LeafLinearCfg::default();
    assert!(good.validate("m").is_ok());
    let cases: [(fn(&mut LeafLinearCfg), bool); 16] = [
        (|c| c.learning_rate = 0.0, false),
        (|c| c.learning_rate = -1.0, false),
        (|c| c.learning_rate = f64::INFINITY, false),
        (|c| c.learning_rate = 1e-300, true),
        (|c| c.l2 = -1e-300, false),
        (|c| c.l2 = f64::NAN, false),
        (|c| c.l2 = 0.0, true),
        (|c| c.ridge = 0.0, false),
        (|c| c.ridge = f64::INFINITY, false),
        (|c| c.ridge = 1e-300, true),
        (|c| c.leaf_selector_decay = 0.0, false),
        (|c| c.leaf_selector_decay = 1.0, true),
        (|c| c.leaf_selector_decay = 1.0000001, false),
        (|c| c.leaf_selector_decay = f64::NAN, false),
        (|c| c.leaf_selector_decay = -0.5, false),
        (|c| c.leaf_selector_decay = 1e-300, true),
    ];
    for (i, (change, ok)) in cases.iter().enumerate() {
        let mut c = good.clone();
        change(&mut c);
        assert_eq!(c.validate("m").is_ok(), *ok, "{i}");
    }
    let mut c = good.clone();
    c.ridge = 0.0;
    let said = c.validate_as("tree", "leaf_").unwrap_err();
    assert!(said.contains("tree: leaf_ridge"), "{said}");

    let q = LeafQuantileCfg::default();
    assert!(q.validate("m").is_ok());
    for (accuracy, bins, ok) in [
        (DDSKETCH_MIN_RELATIVE_ACCURACY, 4, true),
        (DDSKETCH_MIN_RELATIVE_ACCURACY / 2.0, 4, false),
        (1.0, 4, false),
        (0.5, 3, false),
        (f64::NAN, 4, false),
    ] {
        let c = LeafQuantileCfg {
            relative_accuracy: accuracy,
            max_bins: bins,
        };
        assert_eq!(c.validate("m").is_ok(), ok, "{accuracy} {bins}");
    }
}

/// The bytes a leaf model and its sketch are counted at.
#[test]
fn the_leaf_bytes() {
    let c = |kind, standardize| LeafLinearCfg {
        kind,
        standardize,
        ..LeafLinearCfg::default()
    };
    use LeafLinearKind::{Perceptron, Ridge};
    assert_eq!(c(Perceptron, true).leaf_bytes(3), 80 + 24 * 3);
    assert_eq!(c(Perceptron, false).leaf_bytes(3), 64 + 8 * 3);
    assert_eq!(c(Ridge, true).leaf_bytes(3), 72 + 32 * 3 + 8 * 6);
    assert_eq!(
        LeafQuantileCfg {
            relative_accuracy: 0.02,
            max_bins: 10
        }
        .leaf_bytes(),
        64 + 20 * 10
    );
    for (kind, standardize) in [(Perceptron, true), (Ridge, true), (Perceptron, false)] {
        let cfg = c(kind, standardize);
        assert_eq!(cfg.most_leaf_bytes(3), cfg.leaf_bytes(3) + 8);
        // The rows' mean weight is counted where it is not 1.
        for (w, bytes) in [
            (0.0, cfg.leaf_bytes(3)),
            (1.0, cfg.leaf_bytes(3)),
            (2.0, cfg.most_leaf_bytes(3)),
            (0.5, cfg.most_leaf_bytes(3)),
        ] {
            let mut leaf = LeafLinear::new(3, &cfg);
            let mode = RegLeafPrediction::Model;
            leaf.update(&[1.0, 2.0, 3.0], 1.0, w, 0.0, false, mode, &cfg);
            assert_eq!(leaf.keeps_own_size(), w != 0.0 && w != 1.0);
            assert_eq!(leaf.bytes(&cfg), bytes, "{kind:?} at {w}");
        }
    }
}

fn model_leaf() -> (LeafLinear, LeafLinearCfg) {
    let cfg = LeafLinearCfg {
        kind: LeafLinearKind::Ridge,
        ridge: 1e-9,
        standardize: false,
        leaf_selector_decay: 0.5,
        ..LeafLinearCfg::default()
    };
    (LeafLinear::new(1, &cfg), cfg)
}

/// The leaf serves its mean or its model by mode, and the adaptive mode the
/// smaller faded squared error, the model on a tie.
#[test]
fn the_served_prediction_follows_the_mode() {
    let (mut leaf, cfg) = model_leaf();
    let x = [2.0];
    for mode in [
        RegLeafPrediction::Mean,
        RegLeafPrediction::Model,
        RegLeafPrediction::Adaptive,
    ] {
        assert_eq!(leaf.predict_leaf(&x, 7.0, mode), 7.0, "no model yet");
    }
    assert!(leaf.prefers_model());
    leaf.update(
        &[1.0],
        3.0,
        1.0,
        0.0,
        false,
        RegLeafPrediction::Adaptive,
        &cfg,
    );
    assert_eq!(leaf.fmse(), (0.0, 0.0));
    let model = leaf.predict_model(&x).unwrap();
    assert_eq!(model, 3.0);
    assert_eq!(leaf.predict_leaf(&x, 7.0, RegLeafPrediction::Mean), 7.0);
    assert_eq!(leaf.predict_leaf(&x, 7.0, RegLeafPrediction::Model), 3.0);
    assert_eq!(leaf.predict_leaf(&x, 7.0, RegLeafPrediction::Adaptive), 3.0);
    leaf.fmse_mean = 1.0;
    leaf.fmse_model = 2.0;
    assert_eq!(leaf.predict_leaf(&x, 7.0, RegLeafPrediction::Adaptive), 7.0);
    assert!(!leaf.prefers_model());
    leaf.fmse_model = 1.0;
    assert_eq!(leaf.predict_leaf(&x, 7.0, RegLeafPrediction::Adaptive), 3.0);
    assert!(leaf.prefers_model());
}

/// Each row's out-of-sample residual from the served prediction, and both
/// squared errors in adaptive mode, `f ← γ f + w e²`; the scale is
/// `sqrt(S / (W − W₂/W))`.
#[test]
fn a_row_is_scored_before_it_is_learned() {
    let (mut leaf, cfg) = model_leaf();
    assert_eq!(leaf.weight(), 0.0);
    assert_eq!(leaf.residual_scale(), None);
    assert_eq!(leaf.residual_scale_or_zero(), None);
    let rows: [(f64, f64, f64); 5] = [
        (1.0, 3.0, 1.0),
        (2.0, 6.5, 2.0),
        (0.0, 1.0, 0.5),
        (4.0, 12.0, 1.5),
        (3.0, 7.0, 1.0),
    ];
    let (mut fm, mut fl) = (0.0, 0.0);
    let mut residuals: Vec<(f64, f64, f64)> = Vec::new();
    let mut total = 0.0;
    let mut sum = 0.0;
    for (t, &(x, y, w)) in rows.iter().enumerate() {
        let mean = if total > 0.0 { sum / total } else { 0.0 };
        let model = leaf.predict_model(&[x]).unwrap_or(mean);
        if t > 0 {
            let served = if fm < fl { mean } else { model };
            residuals.push((y - served, w, w * w));
            fm = 0.5 * fm + w * (y - mean) * (y - mean);
            fl = 0.5 * fl + w * (y - model) * (y - model);
        }
        leaf.update(&[x], y, w, mean, t > 0, RegLeafPrediction::Adaptive, &cfg);
        total += w;
        sum += w * y;
        assert!(
            close(leaf.fmse().0, fm, 1e-9),
            "{t}: {:?} {fm}",
            leaf.fmse()
        );
        assert!(
            close(leaf.fmse().1, fl, 1e-9),
            "{t}: {:?} {fl}",
            leaf.fmse()
        );
        assert!(close(leaf.weight(), total, 1e-12));
        let n: f64 = residuals.iter().map(|r| r.1).sum();
        let w2: f64 = residuals.iter().map(|r| r.2).sum();
        let s = if n > 0.0 {
            moments(&residuals.iter().map(|r| (r.0, r.1)).collect::<Vec<_>>()).2
        } else {
            0.0
        };
        if residuals.len() < 2 {
            assert_eq!(leaf.residual_scale(), None, "{t}");
            assert_eq!(leaf.residual_scale_or_zero(), None, "{t}");
            continue;
        }
        let want = (s / (n - w2 / n)).sqrt();
        assert!(close(leaf.residual_scale().unwrap(), want, 1e-9), "{t}");
        assert!(
            close(leaf.residual_scale_or_zero().unwrap(), want, 1e-9),
            "{t}"
        );
    }
    // A child keeps the errors and the model, not the residual spread.
    let child = leaf.inherit();
    assert_eq!(child.fmse(), leaf.fmse());
    assert_eq!(child.residual_scale_or_zero(), None);
    assert_eq!(child.resid_w2, 0.0);
    // The mean mode keeps no squared errors; a light row nothing at all.
    let mut mean = leaf.clone();
    let before = mean.fmse();
    mean.update(&[1.0], 2.0, 1.0, 1.0, true, RegLeafPrediction::Mean, &cfg);
    assert_eq!(mean.fmse(), before);
    let still = leaf.clone();
    leaf.update(
        &[1.0],
        2.0,
        f64::MIN_POSITIVE / 2.0,
        1.0,
        true,
        RegLeafPrediction::Adaptive,
        &cfg,
    );
    assert_eq!(leaf, still);
    // The least normal weight is a row, and a residual past the doubles none.
    let (mut fresh, _) = model_leaf();
    fresh.update(
        &[1.0],
        2.0,
        f64::MIN_POSITIVE,
        1.0,
        true,
        RegLeafPrediction::Mean,
        &cfg,
    );
    assert_eq!(fresh.resid_w2, 0.0);
    assert_eq!(fresh.weight(), f64::MIN_POSITIVE);
    let (mut far, _) = model_leaf();
    far.update(
        &[1.0],
        f64::MAX,
        1.0,
        -f64::MAX,
        true,
        RegLeafPrediction::Mean,
        &cfg,
    );
    assert_eq!(far.resid_w2, 0.0);
    let (mut huge, _) = model_leaf();
    huge.update_w2(
        &[1.0],
        2.0,
        1.0,
        f64::MAX,
        0.0,
        true,
        RegLeafPrediction::Mean,
        &cfg,
    );
    huge.update_w2(
        &[1.0],
        2.0,
        1.0,
        f64::MAX,
        0.0,
        true,
        RegLeafPrediction::Mean,
        &cfg,
    );
    assert_eq!(huge.resid_w2, f64::MAX);
}

/// A constant residual's scale is 0, and none where the two forms' weight is
/// within a rounding of one row.
#[test]
fn the_scale_of_no_spread() {
    let (mut leaf, _) = model_leaf();
    for _ in 0..3 {
        leaf.resid_stats.update(0.0, 1.0);
        leaf.resid_w2 += 1.0;
    }
    assert_eq!(leaf.residual_scale(), None);
    assert_eq!(leaf.residual_scale_or_zero(), Some(0.0));
    leaf.resid_w2 = 9.0 * (1.0 - 1e-17);
    assert_eq!(leaf.residual_scale_or_zero(), None);
    leaf.seed_resid_w2();
    assert_eq!(leaf.resid_w2, 3.0);
}

/// A restored leaf is sound only with finite, non-negative errors and
/// residual statistics that agree, a model of its settings' family and size,
/// and finite numbers of the right shape.
#[test]
fn a_restored_leaf_is_checked() {
    for (kind, standardize) in [
        (LeafLinearKind::Perceptron, true),
        (LeafLinearKind::Perceptron, false),
        (LeafLinearKind::Ridge, false),
    ] {
        let cfg = LeafLinearCfg {
            kind,
            standardize,
            ..LeafLinearCfg::default()
        };
        let mut good = LeafLinear::new(2, &cfg);
        for (i, (x, y, w)) in stream(2, 6, 1).into_iter().enumerate() {
            good.update(&x, y, w, 0.5, i > 0, RegLeafPrediction::Adaptive, &cfg);
        }
        assert!(good.sound(2, &cfg), "{kind:?}");
        assert!(!good.sound(3, &cfg));
        let fresh = LeafLinear::new(2, &cfg);
        assert!(fresh.sound(2, &cfg));
        let common: [fn(&mut LeafLinear); 9] = [
            |l| l.fmse_mean = -1.0,
            |l| l.fmse_mean = f64::INFINITY,
            |l| l.fmse_model = -1.0,
            |l| l.fmse_model = f64::NAN,
            |l| l.resid_stats.n = -1.0,
            |l| l.resid_stats.s = -1.0,
            |l| l.resid_w2 = f64::INFINITY,
            |l| l.resid_w2 = 0.0,
            |l| l.resid_stats.n = 0.0,
        ];
        for (i, change) in common.iter().enumerate() {
            let mut bad = good.clone();
            change(&mut bad);
            assert!(!bad.sound(2, &cfg), "{kind:?} {i}");
        }
        let other = LeafLinearCfg {
            kind: match kind {
                LeafLinearKind::Perceptron => LeafLinearKind::Ridge,
                LeafLinearKind::Ridge => LeafLinearKind::Perceptron,
            },
            ..cfg.clone()
        };
        assert!(!good.sound(2, &other));
        let inner: Vec<fn(&mut LeafLinearInner)> = match kind {
            LeafLinearKind::Perceptron => vec![
                |m| perceptron(m).w_sum = -1.0,
                |m| perceptron(m).w_sum = f64::NAN,
                |m| perceptron(m).bias = f64::INFINITY,
                |m| perceptron(m).y_mean = f64::NAN,
                |m| perceptron(m).y_s = -1.0,
                |m| perceptron(m).y_s = f64::INFINITY,
                |m| perceptron(m).weights.push(0.0),
                |m| perceptron(m).weights[0] = f64::NAN,
                |m| perceptron(m).x_mean.push(0.0),
                |m| perceptron(m).x_s.push(0.0),
            ],
            LeafLinearKind::Ridge => vec![
                |m| ridge(m).w_sum = -1.0,
                |m| ridge(m).w_sum = f64::INFINITY,
                |m| ridge(m).y_mean = f64::NAN,
                |m| ridge(m).intercept = f64::NAN,
                |m| ridge(m).x_mean.push(0.0),
                |m| ridge(m).c_xy.push(0.0),
                |m| ridge(m).coef.push(0.0),
                |m| ridge(m).c_xx.push(0.0),
                |m| ridge(m).x_mean[0] = f64::NAN,
                |m| ridge(m).c_xy[1] = f64::INFINITY,
                |m| ridge(m).coef[1] = f64::NAN,
                |m| ridge(m).c_xx[1] = f64::NAN,
                |m| ridge(m).c_xx[2] = -1.0,
                |m| ridge(m).prior_coef = vec![1.0],
                |m| ridge(m).prior_coef = vec![1.0, f64::NAN],
            ],
        };
        for (i, change) in inner.iter().enumerate() {
            let mut bad = good.clone();
            change(&mut bad.inner);
            assert!(!bad.sound(2, &cfg), "{kind:?} inner {i}");
        }
        if kind == LeafLinearKind::Perceptron {
            let mut bad = good.clone();
            if let LeafLinearInner::Perceptron(p) = &mut bad.inner {
                if standardize {
                    p.x_mean[0] = f64::NAN;
                    assert!(!bad.sound(2, &cfg));
                    let LeafLinearInner::Perceptron(p) = &mut bad.inner else {
                        unreachable!()
                    };
                    p.x_mean[0] = 0.0;
                    p.x_s[1] = -1.0;
                    assert!(!bad.sound(2, &cfg));
                } else {
                    p.x_s = vec![0.0; 2];
                    assert!(!bad.sound(2, &cfg));
                }
            }
        } else {
            let mut ok = good.clone();
            ridge(&mut ok.inner).prior_coef = vec![1.0, 2.0];
            assert!(ok.sound(2, &cfg));
        }
    }
}

fn perceptron(m: &mut LeafLinearInner) -> &mut PerceptronLeaf {
    match m {
        LeafLinearInner::Perceptron(p) => p,
        LeafLinearInner::Ridge(_) => unreachable!(),
    }
}

fn ridge(m: &mut LeafLinearInner) -> &mut RidgeLeaf {
    match m {
        LeafLinearInner::Ridge(r) => r,
        LeafLinearInner::Perceptron(_) => unreachable!(),
    }
}

/// A sketch of residuals keeps at most `max_bins` buckets and reads its
/// quantiles, and its interval about a prediction is the two outer ones.
#[test]
fn the_residual_sketch() {
    let map = DdSketchMapping::new(0.01).unwrap();
    let mut q = LeafQuantiles::default();
    assert_eq!(q.quantile(0.5), None);
    assert_eq!(q.interval(1.0, 0.9), None);
    assert!(q.sound(8));
    for (r, w) in [
        (f64::NAN, 1.0),
        (1.0, f64::MIN_POSITIVE / 2.0),
        (1.0, f64::INFINITY),
    ] {
        q.update(r, w, &map, 8);
        assert_eq!(q.quantile(0.5), None, "{r} {w}");
    }
    q.update(1.0, f64::MIN_POSITIVE, &map, 8);
    assert!(q.quantile(0.5).is_some());
    let mut q = LeafQuantiles::default();
    let empty = q.bytes();
    assert_eq!(empty, 64);
    for i in 1..=200 {
        q.update(f64::from(i) * 0.5, 1.0, &map, 500);
    }
    assert!(q.bytes() > empty);
    for (p, want) in [(0.5, 50.0), (0.05, 5.0), (0.95, 95.0)] {
        let got = q.quantile(p).unwrap();
        assert!((got - want).abs() <= 0.02 * want + 0.5, "{p}: {got}");
    }
    for p in [0.0, 1.0, -0.1, f64::NAN] {
        assert_eq!(q.quantile(p), None, "{p}");
    }
    let (lo, hi) = q.interval(10.0, 0.9).unwrap();
    assert_eq!(lo, 10.0 + q.quantile(0.05).unwrap());
    assert_eq!(hi, 10.0 + q.quantile(0.95).unwrap());
    for (pred, c) in [
        (f64::NAN, 0.9),
        (1.0, 0.0),
        (1.0, 1.0),
        (1.0, f64::NAN),
        (f64::MAX, 0.9),
    ] {
        if pred == f64::MAX {
            let mut far = LeafQuantiles::default();
            far.update(f64::MAX, 1.0, &map, 8);
            assert_eq!(far.interval(f64::MAX, c), None);
        } else {
            assert_eq!(q.interval(pred, c), None, "{pred} {c}");
        }
    }
    assert!(q.sound(q.sketch.buckets_len()));
    assert!(!q.sound(q.sketch.buckets_len() - 1));
    let mut refilled = q.clone();
    refilled.refill(&map);
    assert_eq!(refilled, q);
    // Capped, the sketch keeps at most its buckets, with a band or without.
    for levels in [&[][..], &[0.5, 0.9]] {
        let mut capped = LeafQuantiles::default();
        for i in 1..=200 {
            capped.update_band(f64::from(i) * 0.5, 1.0, &map, 40, levels);
            assert!(capped.sketch.buckets_len() <= 40, "{levels:?} {i}");
        }
        assert_eq!(capped.sketch.buckets_len(), 40, "{levels:?}");
        assert!(capped.sound(40));
        // Without a band the lowest buckets are collapsed first and the upper
        // reads stay; with one the band's lower edge stays readable.
        if levels.is_empty() {
            assert_eq!(capped.quantile(0.05), None);
            let got = capped.quantile(0.95).unwrap();
            assert!((got - 95.0).abs() <= 4.0, "{got}");
        } else {
            let got = capped.quantile(0.05).unwrap();
            assert!((got - 5.0).abs() <= 1.0, "{got}");
        }
    }
}

/// The local conformal tracker reads one interval a level from its own
/// tracker's offsets and scores each row before learning it.
#[test]
fn the_local_conformal_tracker() {
    assert!(LocalConformalInterval::new(0, &[0.9], 0.05, true).is_err());
    assert!(LocalConformalInterval::new(1, &[], 0.05, true).is_err());
    assert!(LocalConformalInterval::new(1, &[0.9, 0.9], 0.05, true).is_err());
    for symmetric in [true, false] {
        let mut t = LocalConformalInterval::new(2, &[0.9, 0.5], 0.05, symmetric).unwrap();
        assert_eq!(t.levels(), [0.5, 0.9]);
        assert!(t.sound());
        let mut slot = ConformalSlot::new(&[0.5, 0.9], 0.05, symmetric).unwrap();
        for i in 0..200 {
            let pred = f64::from(i % 7);
            let y = pred + f64::from((i * 37) % 11) - 5.0;
            let sigma = 1.0 + f64::from(i % 3) * 0.5;
            let (mut lo, mut hi) = (Vec::new(), Vec::new());
            slot.raw_offsets(sigma, &mut lo, &mut hi);
            sort_offsets_non_crossing(&mut lo, &mut hi);
            let want: Vec<(f64, f64)> = lo
                .iter()
                .zip(&hi)
                .map(|(&l, &h)| {
                    if l.is_finite() && h.is_finite() {
                        (pred - l, pred + h)
                    } else {
                        (f64::NAN, f64::NAN)
                    }
                })
                .collect();
            assert_eq!(bits(&t.intervals(1, pred, sigma)), bits(&want), "{i}");
            let got = t.step_target(1, pred, sigma, Some(y), 1.0, 0.99);
            assert_eq!(bits(&got), bits(&want), "{i}");
            slot.update_against(y - pred, sigma, 0.99, 1.0, None, Some((&lo, &hi)), 0);
        }
        assert!(t.coverage(1, 0).is_some());
        assert_eq!(t.coverage(1, 1), slot.coverage(1));
        assert_eq!(t.coverage(0, 0), None);
        assert_eq!(t.coverage(2, 0), None);
        // A row read but not learned: no scale, no prediction, no target or
        // no weight.
        let before = t.clone();
        for (pred, sigma) in [
            (f64::NAN, 1.0),
            (1.0, 0.0),
            (1.0, -1.0),
            (1.0, f64::INFINITY),
            (f64::INFINITY, 1.0),
        ] {
            let got = t.step_target(1, pred, sigma, None, 1.0, 1.0);
            assert!(got.iter().all(|(a, b)| a.is_nan() && b.is_nan()));
            assert!(t.intervals(1, pred, sigma).iter().all(|(a, _)| a.is_nan()));
        }
        for (y, w) in [
            (None, 1.0),
            (Some(f64::NAN), 1.0),
            (Some(2.0), f64::MIN_POSITIVE / 2.0),
            (Some(2.0), f64::INFINITY),
        ] {
            t.step_target(1, 1.0, 1.0, y, w, 1.0);
            assert_eq!(t, before, "{y:?} {w}");
        }
        t.step_target(1, f64::NAN, 1.0, Some(2.0), 1.0, 1.0);
        assert_eq!(t, before);
    }
}

/// A level whose one offset is past the doubles has no interval, though its
/// other offset is a number: a skewed tracker at a scale near the largest
/// double.
#[test]
fn an_offset_past_the_doubles_withholds_the_interval() {
    let mut t = LocalConformalInterval::new(1, &[0.9], 0.05, false).unwrap();
    for i in 0..2000 {
        let resid = if i % 4 == 0 {
            -0.25
        } else {
            f64::from(i % 7) + 2.0
        };
        t.step_target(0, 0.0, 1.0, Some(resid), 1.0, 1.0);
    }
    let (lo, hi) = t.intervals(0, 0.0, 1.0)[0];
    assert!(lo.abs() < 1.5 && hi > 2.0, "{lo} {hi}");
    let sigma = 1e308;
    let (a, b) = t.intervals(0, 0.0, sigma)[0];
    assert!(a.is_nan() && b.is_nan(), "{a} {b}");
    let (a, b) = t.step_target(0, 0.0, sigma, None, 1.0, 1.0)[0];
    assert!(a.is_nan() && b.is_nan(), "{a} {b}");
}

/// A sketch's interval whose end is past the doubles is withheld.
#[test]
fn a_sketch_interval_past_the_doubles_is_withheld() {
    let map = DdSketchMapping::new(0.01).unwrap();
    let mut q = LeafQuantiles::default();
    for i in 0..100 {
        let r = if i % 2 == 0 { 1e300 } else { -1e300 };
        q.update(r, 1.0, &map, 64);
    }
    assert!(q.interval(0.0, 0.9).is_some());
    assert_eq!(q.interval(f64::MAX, 0.9), None);
    assert_eq!(q.interval(-f64::MAX, 0.9), None);
}

fn bits(v: &[(f64, f64)]) -> Vec<(u64, u64)> {
    v.iter().map(|(a, b)| (a.to_bits(), b.to_bits())).collect()
}

/// A restored tracker is sound only with levels in `(0, 1)`, strictly
/// increasing, and a tracker a target of their shape.
#[test]
fn a_restored_tracker_is_checked() {
    let good = LocalConformalInterval::new(2, &[0.5, 0.9], 0.05, true).unwrap();
    assert!(good.sound());
    let bad: [fn(&mut LocalConformalInterval); 7] = [
        |t| t.levels.clear(),
        |t| t.slots.clear(),
        |t| t.levels[0] = 0.0,
        |t| t.levels[1] = 1.0,
        |t| t.levels[0] = f64::NAN,
        |t| t.levels = vec![0.9, 0.5],
        |t| t.levels = vec![0.5, 0.5],
    ];
    for (i, change) in bad.iter().enumerate() {
        let mut t = good.clone();
        change(&mut t);
        assert!(!t.sound(), "{i}");
    }
    let mut other = good.clone();
    other.symmetric = false;
    assert!(!other.sound());
}

/// The raw step is shrunk only past `lr·|g|·sqrt(1 + |x|²) = 1e100`, by
/// `1 + |x|²`: at the bound it is whole, and each factor counts.
#[test]
fn the_raw_step_is_shrunk_past_its_bound_alone() {
    let cfg = |lr: f64| LeafLinearCfg {
        standardize: false,
        learning_rate: lr,
        ..LeafLinearCfg::default()
    };
    // `g = 1` at `x = 0`: `lr` is the bound's product.
    for (lr, shrunk) in [(1e100, false), (1.0000000001e100, true), (1e200, true)] {
        let mut leaf = PerceptronLeaf::new(1, false);
        leaf.update(&[0.0], -0.5, 1.0, &cfg(lr));
        let step = if shrunk { lr / 2.0 } else { lr };
        assert_eq!(leaf.bias, -step, "{lr}");
    }
    // `|x|² = 1` halves as `1 + 1` does.
    let mut leaf = PerceptronLeaf::new(1, false);
    leaf.update(&[1.0], -0.5, 1.0, &cfg(1e200));
    assert_eq!(leaf.bias, -1e200 / 3.0);
    // A gradient at the clip with a small norm, past the bound only as a
    // product of the three.
    let lr = 1e60;
    let mut leaf = PerceptronLeaf::new(1, false);
    leaf.update(&[1e35], -1e13, 1.0, &cfg(lr));
    let step = lr / (1.0 + 1e35 * 1e35);
    assert_eq!(leaf.bias, -(step * 1e12));
    // Every feature counts in the norm.
    let mut leaf = PerceptronLeaf::new(2, false);
    leaf.update(&[1e60, 1e60], -1e50, 1.0, &cfg(1e30));
    let step = 1e30 / (1.0 + 1e60 * 1e60 + 1e60 * 1e60);
    assert_eq!(leaf.bias, -(step * 1e12));
}

/// Where the weight times the norm is past the doubles the proximal step is
/// its limit, `alpha = 1 / (1 + |z|²)`.
#[test]
fn a_row_of_enormous_weight_takes_the_limit_step() {
    let cfg = LeafLinearCfg {
        learning_rate: 1.0,
        ..LeafLinearCfg::default()
    };
    let mut leaf = PerceptronLeaf::new(1, true);
    for (x, y) in [(0.0, 1.0), (1.0, 2.0), (2.0, 2.5), (3.0, 5.0)] {
        leaf.update(&[x], y, 1.0, &cfg);
    }
    let (w_sum, x_mean, x_s) = (leaf.w_sum, leaf.x_mean[0], leaf.x_s[0]);
    let (y_mean, y_s) = (leaf.y_mean, leaf.y_s);
    let (bias, weight) = (leaf.bias, leaf.weights[0]);
    let (x, y) = (1e150, 30.0);
    leaf.update(&[x], y, 1e300, &cfg);
    let z = (x - x_mean) / sd_of(x_s, w_sum, 1.0);
    let norm2 = 1.0 + z * z;
    let err = (y - y_mean) / sd_of(y_s, w_sum, 1.0) - (bias + weight * z);
    let step = err / norm2;
    assert!(close(leaf.bias, bias + step, 1e-12), "{}", leaf.bias);
    assert!(
        close(leaf.weights[0], weight + step * z, 1e-9),
        "{}",
        leaf.weights[0]
    );
}

/// A feature that has held one value takes no part in the step when it moves,
/// having no spread to standardize by.
#[test]
fn a_feature_of_no_spread_takes_no_step_when_it_moves() {
    let cfg = LeafLinearCfg {
        learning_rate: 0.5,
        ..LeafLinearCfg::default()
    };
    let mut leaf = PerceptronLeaf::new(2, true);
    for (x, y) in [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0)] {
        leaf.update(&[x, 4.0], y, 1.0, &cfg);
    }
    assert_eq!(leaf.weights[1], 0.0);
    let (bias, w0) = (leaf.bias, leaf.weights[0]);
    let (w_sum, x_mean, x_s) = (leaf.w_sum, leaf.x_mean[0], leaf.x_s[0]);
    let (y_mean, y_s) = (leaf.y_mean, leaf.y_s);
    let (x, y) = (5.0, 6.0);
    leaf.update(&[x, 9.0], y, 1.0, &cfg);
    let z = (x - x_mean) / sd_of(x_s, w_sum, 1.0);
    let err = (y - y_mean) / sd_of(y_s, w_sum, 1.0) - (bias + w0 * z);
    // The row widens the spread by more than its step leaves of the residual,
    // so the step is cut to the row's own target.
    let step = sd_of(y_s, w_sum, 1.0) / sd_of(leaf.y_s, leaf.w_sum, 1.0) / (1.0 + z * z) * err;
    assert!(step.abs() < err.abs() / (2.0 + z * z));
    assert!(close(leaf.bias, bias + step, 1e-12), "{}", leaf.bias);
    assert!(close(leaf.weights[0], w0 + step * z, 1e-12));
    assert_eq!(leaf.weights[1], 0.0);
}

/// A child takes a prior only from a parent that has a slope: all of them
/// non-zero, or any one; a parent of rows but no slope hands on none.
#[test]
fn only_a_slope_is_handed_to_a_child() {
    let cfg = LeafLinearCfg {
        kind: LeafLinearKind::Ridge,
        ..LeafLinearCfg::default()
    };
    let parent = |target: fn(f64) -> f64| {
        let mut p = RidgeLeaf::new(1);
        for i in 0..5 {
            p.update(&[f64::from(i)], target(f64::from(i)), 1.0, &cfg);
        }
        p
    };
    let sloped = parent(|x| 2.0 * x);
    assert!(sloped.coef.iter().all(|&c| c != 0.0));
    assert_eq!(sloped.inherit().prior_coef, sloped.coef);
    let flat = parent(|_| 3.0);
    assert_eq!(flat.coef, [0.0]);
    assert!(flat.inherit().prior_coef.is_empty());
}

/// A feature of no spread further along the features is left out of the fit,
/// the others' exact to their last digits, also where the penalty is below
/// the doubles.
#[test]
fn a_constant_feature_anywhere_leaves_the_others_fit() {
    for (ridge, weight) in [(0.7, 1.0), (1e-300, 1e30)] {
        let cfg = LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ridge,
            ..LeafLinearCfg::default()
        };
        let rows: Vec<(Vec<f64>, f64, f64)> = stream(4, 30, 23)
            .into_iter()
            .map(|(mut x, y, _)| {
                x[1] = x[3] * x[3];
                x[2] = 2.0;
                (x, y, weight)
            })
            .collect();
        let mut leaf = RidgeLeaf::new(4);
        for (x, y, w) in &rows {
            leaf.update(x, *y, *w, &cfg);
        }
        let (coef, intercept) = closed_ridge(4, &rows, ridge, true, None);
        assert_eq!(leaf.coef[2], 0.0, "{ridge}");
        for j in [0, 1, 3] {
            assert!(
                close(leaf.coef[j], coef[j], 1e-13),
                "{ridge} c{j}: {:e}",
                leaf.coef[j] - coef[j]
            );
        }
        assert!(close(leaf.intercept, intercept, 1e-12), "{ridge}");
    }
}

/// A co-moment past the doubles is kept as the largest double on the
/// diagonal and dropped off it, and the fit stays finite.
#[test]
fn a_co_moment_past_the_doubles_stays_finite() {
    let cfg = LeafLinearCfg {
        kind: LeafLinearKind::Ridge,
        ..LeafLinearCfg::default()
    };
    let mut leaf = RidgeLeaf::new(2);
    leaf.update(&[1e200, 1e200], 1.0, 1.0, &cfg);
    leaf.update(&[-1e200, -1e200], 2.0, 1.0, &cfg);
    assert_eq!(leaf.c_xx, [f64::MAX, 0.0, f64::MAX]);
    assert!(leaf.sound(2));
    assert!(leaf.intercept.is_finite());
}
