//! The predictive densities against their definition, from the rows
//! themselves: each class's moments from explicit weights, its determinant
//! from faer's eigenvalues and its quadratic form from its LU, and the t's
//! constant as a difference of two log gammas. No arithmetic is shared with
//! the model, which keeps running moments and a Cholesky factor.
//! `tests/test_ew_class_predictive.py` holds the same scores to scipy's
//! `multivariate_t`.

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

struct Row {
    x: Vec<f64>,
    label: Option<usize>,
    w: f64,
    d: f64,
}

/// Three classes, the third first at row 60 and the second last at row 140;
/// rows of weight 0, rows with no label, uneven weights, and gaps.
fn rows(k: usize) -> Vec<Row> {
    let mut s = 908;
    (0..220)
        .map(|i| {
            let class = (lcg(&mut s) * 3.0) as usize;
            let class = match class {
                2 if i < 60 => 0,
                1 if i > 140 => 0,
                c => c,
            };
            let common = lcg(&mut s) - 0.5;
            Row {
                x: (0..k)
                    .map(|j| (class * (j + 1)) as f64 * 0.4 + common + 2.0 * (lcg(&mut s) - 0.5))
                    .collect(),
                label: (i % 9 != 4).then_some(class),
                w: if i % 11 == 6 {
                    0.0
                } else {
                    0.25 + 2.0 * lcg(&mut s)
                },
                d: if i == 0 {
                    0.0
                } else if i % 50 == 49 {
                    12.0
                } else {
                    1.0
                },
            }
        })
        .collect()
}

fn cfg(k: usize, covariance: Covariance, half_life: f64, window: Option<f64>) -> EwClassCfg {
    EwClassCfg {
        n_features: k,
        n_classes: 3,
        decay: Decay::Halflife(half_life),
        min_weight: 0.0,
        covariance,
        precision_prior: 0.1,
        window,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

/// The log density of a `k`-variate t of `nu` degrees of freedom at `d` from
/// its centre, of scale matrix `a` (row-major).
pub(super) fn log_t(d: &[f64], a: &[f64], nu: f64) -> f64 {
    let (k, g) = (d.len() as f64, crate::special::ln_gamma);
    g(0.5 * (nu + k))
        - g(0.5 * nu)
        - 0.5 * k * (nu * std::f64::consts::PI).ln()
        - 0.5 * crate::oracle::log_det(a)
        - 0.5 * (nu + k) * (1.0 + crate::oracle::quad_form(a, d) / nu).ln()
}

/// `[p_0, p_1, p_2]` at `x` after `rows`, by the definition; `None` before a
/// labelled row of weight above 0.
fn definition(rows: &[Row], x: &[f64], cfg: &EwClassCfg) -> Option<Vec<f64>> {
    let k = cfg.n_features;
    // Each class's rows with their weights decayed to the last row, and the
    // share of its first row in its weight, the ridge's scale.
    let mut held: Vec<Vec<(f64, &[f64])>> = vec![Vec::new(); 3];
    for (i, r) in rows.iter().enumerate() {
        let age: f64 = rows[i + 1..].iter().map(|r| r.d).sum();
        if let Some(c) = r.label.filter(|_| r.w > 0.0) {
            held[c].push((r.w * cfg.decay.factor(age), &r.x));
        }
    }
    let weight = |c: usize| held[c].iter().map(|r| r.0).sum::<f64>();
    let total: f64 = (0..3).map(weight).sum();
    if total <= 0.0 {
        return None;
    }
    let seen: Vec<usize> = (0..3).filter(|&c| weight(c) > 0.0).collect();
    let squares = |c: usize| held[c].iter().map(|r| r.0 * r.0).sum::<f64>();
    let n = |c: usize| match held[c].is_empty() {
        true => 0.0,
        false => weight(c).powi(2) / squares(c),
    };
    let n_all = total * total / seen.iter().map(|&c| squares(c)).sum::<f64>();
    let mean = |c: usize, i: usize| -> f64 {
        held[c].iter().map(|r| r.0 * r.1[i]).sum::<f64>() / weight(c)
    };
    let bare = |c: usize, i: usize, j: usize| -> f64 {
        let (a, b) = (mean(c, i), mean(c, j));
        let rows = held[c].iter().map(|r| r.0 * (r.1[i] - a) * (r.1[j] - b));
        rows.sum::<f64>() / weight(c)
    };
    let own = |c: usize, i: usize, j: usize| match i == j {
        true => bare(c, i, i) + cfg.precision_prior * held[c][0].0 / weight(c),
        false => bare(c, i, j),
    };
    let whole =
        |i: usize, j: usize| seen.iter().map(|&c| weight(c) * own(c, i, j)).sum::<f64>() / total;
    let diagonal = cfg.covariance == Covariance::Diagonal;
    let h = if diagonal { 3.0 } else { k as f64 + 2.0 };
    let pooled = |i: usize, j: usize| match i == j {
        true => whole(i, i),
        false => whole(i, j) * n_all / (n_all + h),
    };
    // A class's mean variance over the pool's, the ridges left out.
    let size = |c: usize| {
        let ratios: Vec<f64> = (0..k)
            .filter_map(|i| {
                let all = seen.iter().map(|&c| weight(c) * bare(c, i, i));
                let v = all.sum::<f64>() / total;
                (v > 1e-14).then(|| bare(c, i, i) / v)
            })
            .collect();
        match ratios.len() {
            0 => 1.0,
            m => (n(c) * ratios.iter().sum::<f64>() / m as f64 + 3.0) / (n(c) + 2.0),
        }
    };
    let share = |c: usize| (n_all * weight(c) / total + 1.0 / 3.0) / (n_all + 1.0);
    let means: f64 = (seen.iter())
        .map(|&c| weight(c) / total * n_all / n(c))
        .sum();
    let tied = cfg.covariance == Covariance::Shared;
    let ell: Vec<f64> = (0..3)
        .map(|c| {
            if held[c].is_empty() {
                return f64::NEG_INFINITY;
            }
            let nc = n(c);
            let d: Vec<f64> = (0..k).map(|i| x[i] - mean(c, i)).collect();
            let nu = if tied { n_all - means + 3.0 } else { nc + 2.0 };
            let size = size(c);
            let entry = |i: usize, j: usize| {
                let scatter = match tied {
                    true => (n_all + h) * pooled(i, j),
                    false => nc * own(c, i, j) + h * size * pooled(i, j),
                };
                scatter / nu * (1.0 + 1.0 / nc)
            };
            let density: f64 = if diagonal {
                (0..k).map(|i| log_t(&d[i..=i], &[entry(i, i)], nu)).sum()
            } else {
                let a: Vec<f64> = (0..k * k).map(|ij| entry(ij / k, ij % k)).collect();
                log_t(&d, &a, nu)
            };
            share(c).ln() + density
        })
        .collect();
    // A class not seen has its share; the seen ones divide the rest.
    let top = ell.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = ell.iter().map(|l| (l - top).exp()).sum();
    let rest: f64 = seen.iter().map(|&c| share(c)).sum();
    let p = |c: usize| match held[c].is_empty() {
        true => share(c),
        false => rest * (ell[c] - top).exp() / z,
    };
    Some((0..3).map(p).collect())
}

#[test]
fn every_posterior_is_the_definitions() {
    let mut worst = 0.0_f64;
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        for (k, half_life) in [(1, 15.0), (3, f64::INFINITY), (4, 15.0)] {
            let c = cfg(k, covariance, half_life, None);
            let mut m = EwClass::new(c.clone()).unwrap();
            let data = rows(k);
            for (i, r) in data.iter().enumerate() {
                let aged: Vec<Row> = data[..i]
                    .iter()
                    .map(|r| Row {
                        x: r.x.clone(),
                        ..*r
                    })
                    .collect();
                let out = m.step(&r.x, &[r.label.map(|c| c as f64)], r.d, r.w).pred;
                let Some(want) = definition(&aged, &r.x, &c) else {
                    assert!(out.iter().all(|v| v.is_nan()), "row {i}: {out:?}");
                    continue;
                };
                for (a, b) in out[1..].iter().zip(&want) {
                    worst = worst.max((a - b).abs() / b);
                    assert!(
                        (a - b).abs() <= 1e-9 * b,
                        "{covariance:?} k={k} half_life={half_life} row {i}: {out:?} {want:?}"
                    );
                }
            }
        }
    }
    assert!(worst > 0.0);
}

/// The constant is the two log gammas' difference where that keeps digits,
/// for an even and an odd `k`; goes to the Gaussian's 0 as `k (k - 2) / 4ν`;
/// and does not overflow at many features.
#[test]
fn the_constant_is_the_gammas_and_goes_to_the_gaussians() {
    let g = crate::special::ln_gamma;
    for k in [1, 2, 3, 4, 7, 20, 41, 900] {
        for nu in [3.0, 3.7, 12.0, 150.5] {
            let kf = k as f64;
            let want = g(0.5 * (nu + kf)) - g(0.5 * nu) - 0.5 * kf * (0.5 * nu).ln();
            let got = t_constant_of(nu, k);
            assert!(
                (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
                "k={k} nu={nu}: {got} against {want}"
            );
        }
        if k <= 41 {
            let (kf, nu) = (k as f64, 1e10);
            let want = 0.25 * kf * (kf - 2.0) / nu;
            let got = t_constant_of(nu, k);
            assert!((got - want).abs() < 1e-14, "k={k}: {got} against {want}");
        }
    }
}

fn t_constant_of(nu: f64, k: usize) -> f64 {
    predictive::t_constant(nu, k)
}

/// At many rows the posterior is the plug-in Gaussians': the part between
/// them falls as one over the rows.
#[test]
fn the_posterior_goes_to_the_gaussians() {
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        let c = cfg(2, covariance, f64::INFINITY, None);
        let plug = match covariance {
            Covariance::Diagonal => EwClassOpts {
                var_smoothing: Some(0.0),
                ..Default::default()
            },
            _ => EwClassOpts {
                reg_param: Some(0.0),
                ..Default::default()
            },
        };
        let mut t = EwClass::new(c.clone()).unwrap();
        let mut gauss = EwClass::with_opts(c, plug).unwrap();
        let (mut s, mut apart) = (7, Vec::new());
        for i in 0..40_000_usize {
            let class = (lcg(&mut s) * 3.0) as usize;
            let x: Vec<f64> = (0..2)
                .map(|_| class as f64 * 0.5 + lcg(&mut s) + lcg(&mut s))
                .collect();
            let y = [Some(class as f64)];
            let (a, b) = (
                t.step(&x, &y, 1.0, 1.0).pred,
                gauss.step(&x, &y, 1.0, 1.0).pred,
            );
            if (400..500).contains(&i) || i >= 39_900 {
                apart.push(
                    a[1..]
                        .iter()
                        .zip(&b[1..])
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f64>(),
                );
            }
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let (early, late) = (mean(&apart[..100]), mean(&apart[100..]));
        assert!(late < early / 20.0, "{covariance:?}: {early} then {late}");
        assert!(late < 1e-3, "{covariance:?}: {late}");
    }
}

/// `predict` is the step, a state goes on to the bit, and a window's rows
/// leave its classes: one whose rows have all left is scored as one not seen.
#[test]
fn a_windowed_class_whose_rows_have_left_keeps_a_share() {
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        let mut m = EwClass::new(cfg(2, covariance, 30.0, Some(25.0))).unwrap();
        let mut empty = 0;
        for (i, r) in rows(2).iter().enumerate() {
            let y = [r.label.map(|c| c as f64)];
            let ahead = m.predict(&r.x, r.d).pred;
            let mut copy = EwClass::restore(&m.state()).unwrap();
            let out = m.step(&r.x, &y, r.d, r.w).pred;
            let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&out), bits(&ahead), "{covariance:?} row {i}");
            let other = copy.step(&r.x, &y, r.d, r.w).pred;
            assert_eq!(bits(&out), bits(&other), "{covariance:?} row {i}");
            if i > 175 && out[0].is_finite() {
                assert!(
                    out[2] > 1e-6 && out[2] < 0.5,
                    "{covariance:?} row {i}: {out:?}"
                );
                empty += usize::from(m.class_weights()[1] == 0.0);
            }
        }
        assert!(empty > 20, "{covariance:?}: {empty}");
    }
}

/// A feature that never varies leaves every row a number, held at 0.1, whose
/// running mean rounds, while the ridge fades through the least doubles and
/// long after; and `tied`, where every class reads one matrix, barely sees it.
#[test]
fn a_constant_feature_leaves_every_row_a_number() {
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        let mut without = EwClass::new(cfg(2, covariance, 5.0, None)).unwrap();
        let mut with = EwClass::new(cfg(3, covariance, 5.0, None)).unwrap();
        let mut s = 11;
        for i in 0..9_000 {
            let class = (lcg(&mut s) * 3.0) as usize;
            let x: Vec<f64> = (0..2).map(|_| class as f64 + 2.0 * lcg(&mut s)).collect();
            let y = [Some(class as f64)];
            let a = without.step(&x, &y, 1.0, 1.0).pred;
            let b = with.step(&[x[0], x[1], 0.1], &y, 1.0, 1.0).pred;
            if i == 0 {
                continue;
            }
            let at = format!("{covariance:?} row {i}: {a:?} {b:?}");
            assert!(b.iter().all(|v| v.is_finite()), "{at}");
            if i > 100 && covariance == Covariance::Shared {
                assert!(
                    a[1..].iter().zip(&b[1..]).all(|(a, b)| (a - b).abs() < 0.1),
                    "{at}"
                );
            }
        }
        assert_eq!(with.solve_failures, 0);
    }
}

/// Independent features' density is the sum of their own, in any units: the
/// products behind its two logs do not leave the doubles.
#[test]
fn the_diagonal_density_is_the_features_own_in_any_units() {
    for unit in [1e-150, 1e-60, 1.0, 1e60, 1e150] {
        for (k, far) in [(1, 1.0), (7, 1.0), (40, 1.0), (40, 1e6)] {
            let mut s = 5;
            let var: Vec<f64> = (0..k).map(|_| unit * (0.1 + lcg(&mut s))).collect();
            let d: Vec<f64> = var.iter().map(|v| far * v.sqrt() * lcg(&mut s)).collect();
            for (nu, scale) in [(3.0, 2.0), (1e7, 1.0)] {
                let got = predictive::features_log_density(&d, |i| var[i], scale, nu).unwrap();
                let want: f64 = (0..k)
                    .map(|i| {
                        predictive::t_constant(nu, 1)
                            - 0.5 * scale.ln()
                            - 0.5 * var[i].ln()
                            - 0.5 * (nu + 1.0) * (d[i] * d[i] / var[i] / (scale * nu)).ln_1p()
                    })
                    .sum();
                assert!(
                    (got - want).abs() <= 1e-11 * (1.0 + want.abs()),
                    "unit {unit} k={k} far={far} nu={nu}: {got} {want}"
                );
            }
        }
    }
}
