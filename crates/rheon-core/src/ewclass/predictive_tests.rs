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

/// A class's size on its log prior, by halving: the root in `u` of
/// `n t e^-u - (n - 1) - 3 u`, which falls in `u`.
pub(super) fn size_by_halving(n: f64, t: f64) -> f64 {
    let left = |u: f64| n * t * (-u).exp() - (n - 1.0) - 3.0 * u;
    let (mut lo, mut hi) = (-(n - 1.0) / 3.0 - 1.0, (n * t).max(1.0).ln() + 1.0);
    assert!(left(lo) > 0.0 && left(hi) < 0.0, "n={n} t={t}");
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if left(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (0.5 * (lo + hi)).exp()
}

/// `[p_0, p_1, p_2]` at `x`, a step `d` after `rows`, by the definition; `None` before a
/// labelled row of weight above 0.
fn definition(rows: &[Row], (x, d): (&[f64], f64), cfg: &EwClassCfg) -> Option<Vec<f64>> {
    let k = cfg.n_features;
    // Each class's rows with their weights decayed to the last row, and the
    // share of its first row in its weight, the ridge's scale.
    let mut held: Vec<Vec<(f64, &[f64])>> = vec![Vec::new(); 3];
    for (i, r) in rows.iter().enumerate() {
        let age: f64 = rows[i + 1..].iter().map(|r| r.d).sum();
        let inside = cfg.window.is_none_or(|span| age + d < span);
        if let Some(c) = r.label.filter(|_| r.w > 0.0 && inside) {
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
    // About the class's first row, so that rows all alike have none.
    let bare = |c: usize, i: usize, j: usize| -> f64 {
        let first = held[c][0].1;
        let sum = |f: &dyn Fn(&[f64]) -> f64| {
            held[c].iter().map(|r| r.0 * f(r.1)).sum::<f64>() / weight(c)
        };
        let (a, b) = (sum(&|r| r[i] - first[i]), sum(&|r| r[j] - first[j]));
        sum(&|r| (r[i] - first[i] - a) * (r[j] - first[j] - b))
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
                (v > 0.0).then(|| bare(c, i, i) / v)
            })
            .collect();
        match ratios.len() {
            0 => 1.0,
            m => size_by_halving(n(c), ratios.iter().sum::<f64>() / m as f64),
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

/// Every row of [`rows`] in every shape, with decay and without, over every
/// row before it and over a window of the clock.
#[test]
fn every_posterior_is_the_definitions() {
    let mut scored = 0;
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        for (k, half_life, window) in [
            (1, 15.0, None),
            (3, f64::INFINITY, None),
            (4, 15.0, None),
            (3, 15.0, Some(12.0)),
            (2, f64::INFINITY, Some(25.0)),
        ] {
            let c = cfg(k, covariance, half_life, window);
            let mut m = EwClass::new(c.clone()).unwrap();
            let data = rows(k);
            for (i, r) in data.iter().enumerate() {
                let out = m.step(&r.x, &[r.label.map(|c| c as f64)], r.d, r.w).pred;
                let at = format!("{covariance:?} k={k} half_life={half_life} {window:?} row {i}");
                let Some(want) = definition(&data[..i], (&r.x, r.d), &c) else {
                    assert!(out.iter().all(|v| v.is_nan()), "{at}: {out:?}");
                    continue;
                };
                for (a, b) in out[1..].iter().zip(&want) {
                    assert!((a - b).abs() <= 1e-9 * b, "{at}: {out:?} {want:?}");
                }
                scored += 1;
            }
        }
    }
    assert!(scored > 3000, "{scored}");
}

/// A class's size solves its equation for few rows and many, and for a class
/// all alike, next to so, as wide as the pool and far wider: 1 at one row that
/// shows no spread, `e^(-(n - 1)/3)` at rows all alike, and its own size at
/// many rows.
#[test]
fn a_classs_size_is_the_root_of_its_equation() {
    let size = predictive::centre_scale;
    assert_eq!(size(1.0, 0.0), 1.0);
    for n in [1.0, 1.0 + 1e-12, 1.5, 2.0, 19.0, 400.0] {
        let alike = (-(n - 1.0) / 3.0_f64).exp();
        assert!((size(n, 0.0) / alike - 1.0).abs() < 1e-12, "n={n}");
        for t in [1e-300, 1e-30, 1e-3, 0.03, 0.5, 1.0, 1.7, 30.0, 1e6, 1e300] {
            let (got, want) = (size(n, t), size_by_halving(n, t));
            assert!(
                (got / want - 1.0).abs() < 1e-12,
                "n={n} t={t}: {got} {want}"
            );
        }
    }
    for t in [1e-6, 0.03, 1.0, 40.0] {
        assert!(
            (size(1e12, t) / t - 1.0).abs() < 1e-3,
            "t={t}: {}",
            size(1e12, t)
        );
        let many = size(1e15, t);
        assert!(many.is_finite() && many > 0.0, "t={t}: {many}");
    }
    assert_eq!(size(1e6, 0.0), 0.0);
    for t in [f64::MAX, f64::INFINITY] {
        assert!(size(3.0, t).is_finite(), "t={t}");
    }
}

/// What `f` gives, or a failure where it has not returned in 20 seconds.
fn returned<T: Send + 'static>(at: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(f()));
    rx.recv_timeout(std::time::Duration::from_secs(20))
        .unwrap_or_else(|_| panic!("{at}: no return in 20 seconds"))
}

/// Sizes among the smallest doubles, where the root itself would have a few
/// bits or none, are solved, and so is one on each side of the level under
/// which the root is taken as its limit: of ordinary doubles, and (from 2,080
/// rows alike but for the rounding) of the smallest.
#[test]
fn a_classs_size_is_solved_down_to_the_smallest_double() {
    let edge = |by: f64| 3.0 * (-37.0_f64 + by).exp();
    let mut cases = vec![
        (1.0, edge(-1e-3)),
        (1.0, edge(1e-3)),
        (2_080.0, 1e-320),
        (2_100.0, 1e-320),
    ];
    for n in [1.2, 2.0, 6.0, 19.0] {
        cases.extend([5e-324, 1e-320, 1e-310].map(|t| (n, t)));
    }
    for (n, t) in cases {
        let at = format!("n={n} t={t:e}");
        let (got, want) = (
            returned(&at, move || predictive::centre_scale(n, t)),
            size_by_halving(n, t),
        );
        assert!((got / want - 1.0).abs() < 1e-12, "{at}: {got} {want}");
    }
    // What is no size gives a NaN, or some number, and returns.
    for (n, t) in [(f64::NAN, 1.0), (2.0, f64::NAN), (f64::INFINITY, 1.0)] {
        returned(&format!("n={n} t={t}"), move || {
            predictive::centre_scale(n, t)
        });
    }
}

/// A class whose rows are all alike, from its first two on and long after the
/// ridge has faded, beside classes that vary: every probability is a number,
/// and a row at the class's own point is called it.
#[test]
fn a_class_whose_rows_are_all_alike_is_scored() {
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        for half_life in [f64::INFINITY, 5.0] {
            let mut m = EwClass::new(cfg(2, covariance, half_life, None)).unwrap();
            let mut s = 21;
            for i in 0..9_000 {
                let class = i % 3;
                let x = match class {
                    0 => vec![0.3, 0.1],
                    c => vec![c as f64 + lcg(&mut s), 2.0 * lcg(&mut s)],
                };
                let out = m.step(&x, &[Some(class as f64)], 1.0, 1.0).pred;
                if i > 0 {
                    let at = format!("{covariance:?} half_life={half_life} row {i}: {out:?}");
                    assert!(out.iter().all(|v| v.is_finite()), "{at}");
                    if i > 30 && class == 0 && covariance != Covariance::Shared {
                        assert_eq!(out[0], 0.0, "{at}");
                    }
                }
            }
            assert_eq!(m.solve_failures, 0);
        }
    }
}

/// One wild value: the rows after it are the definition's to its rounding
/// while it is held, at any size that has a square; past one, the wild row
/// alone is withheld, and every row after it is a number.
#[test]
fn a_wild_row_leaves_numbers_behind_it() {
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        for wild in [1e2, 1e4, 1e100, 1e160] {
            let c = cfg(2, covariance, 15.0, None);
            let mut m = EwClass::new(c.clone()).unwrap();
            let mut data = rows(2);
            data[90].x[0] = wild;
            data[90].label = Some(0);
            data[90].w = 1.0;
            for (i, r) in data.iter().enumerate() {
                let out = m.step(&r.x, &[r.label.map(|c| c as f64)], r.d, r.w).pred;
                let at = format!("{covariance:?} wild={wild:e} row {i}: {out:?}");
                if i > 90 {
                    assert!(out.iter().all(|v| v.is_finite()), "{at}");
                    assert!((out[1..].iter().sum::<f64>() - 1.0).abs() < 1e-12, "{at}");
                }
                if (91..130).contains(&i) && wild == 1e2 {
                    let want = definition(&data[..i], (&r.x, r.d), &c).unwrap();
                    for (a, b) in out[1..].iter().zip(&want) {
                        assert!((a - b).abs() <= 1e-8 * b, "{at} {want:?}");
                    }
                }
            }
        }
    }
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
