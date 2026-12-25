//! The reads of a fit: its fields against weighted least squares, the
//! responses' standard errors against the delta method with numerical
//! gradients, and the companion's roots against the characteristic
//! polynomial.

use super::*;

/// A VAR(2) of `k` series, one feature, fed `n` rows at uneven weights and a
/// half-life of 60, with each row's decayed weight.
fn fitted(k: usize, n: usize) -> (VectorAr, Vec<f64>, Vec<[f64; 3]>, Vec<f64>) {
    let (x, y) = series(n, 191);
    let h = 60.0;
    let mut s = 7;
    let ws: Vec<f64> = (0..n).map(|_| 0.5 + lcg(&mut s)).collect();
    let mut m = VectorAr::new(cfg(k, 2, 1, Decay::Halflife(h))).unwrap();
    for t in 0..n {
        m.step(&x[t..=t], &row(&y[t], k), 1.0, ws[t]);
    }
    let decayed = (0..n)
        .map(|t| ws[t] * (-((n - 1 - t) as f64) / h).exp2())
        .collect();
    (m, x, y, decayed)
}

/// `Σ_u`, `Σ_mle`, Kish's count, the degrees of freedom and the constant and
/// lag matrices are weighted least squares' on the same rows.
#[test]
fn the_fit_as_read_is_weighted_least_squares() {
    for k in [2, 3] {
        let (m, x, y, w) = fitted(k, 200);
        let fit = m.fit_now().unwrap();
        let rows: Vec<usize> = (2..200).collect();
        let b = wls(&x, &y, &rows, &w, k, 2, 1);
        let resid: Vec<Vec<f64>> = rows
            .iter()
            .map(|&t| {
                let z = design(&x, &y, t, k, 2, 1);
                (0..k)
                    .map(|s| y[t][s] - b[s].iter().zip(&z).map(|(c, v)| c * v).sum::<f64>())
                    .collect()
            })
            .collect();
        let total: f64 = rows.iter().map(|&t| w[t]).sum();
        let n = total * total / rows.iter().map(|&t| w[t] * w[t]).sum::<f64>();
        let df = n - (2 * k + 2) as f64;
        assert!((fit.n_kish - n).abs() < 1e-8 * n, "{} {n}", fit.n_kish);
        assert!((fit.df - df).abs() < 1e-8 * df);
        assert_eq!((fit.k, fit.e, fit.order, fit.max_order), (k, 1, 2, 2));
        for i in 0..k {
            assert!((fit.intercept[i] - b[i][0]).abs() < 1e-9, "{i}");
            for l in 0..2 {
                for j in 0..k {
                    let want = b[i][2 + l * k + j];
                    let got = fit.coefs[(l * k + i) * k + j];
                    assert!((got - want).abs() < 1e-9, "{l} {i} {j}: {got} {want}");
                }
            }
            for j in 0..k {
                let sse = rows
                    .iter()
                    .zip(&resid)
                    .map(|(&t, r)| w[t] * r[i] * r[j])
                    .sum::<f64>()
                    / total;
                let mle = fit.sigma_u_mle[i * k + j];
                assert!((mle - sse).abs() < 1e-9, "mle {i} {j}: {mle} {sse}");
                let su = fit.sigma_u[i * k + j];
                assert!((su - sse * n / df).abs() < 1e-9, "sigma {i} {j}");
            }
        }
    }
}

/// The lag columns' inverse second moments about their means, over the
/// weight: `(S⁻¹)_lags` from the oracle's inverse of the whole design's
/// centred moments.
fn lag_inverse(x: &[f64], y: &[[f64; 3]], w: &[f64], k: usize, p: usize) -> Vec<f64> {
    let rows: Vec<usize> = (p..y.len()).collect();
    let zs: Vec<Vec<f64>> = rows
        .iter()
        .map(|&t| design(x, y, t, k, p, 1)[1..].to_vec())
        .collect();
    let d = zs[0].len();
    let total: f64 = rows.iter().map(|&t| w[t]).sum();
    let mean: Vec<f64> = (0..d)
        .map(|i| zs.iter().zip(&rows).map(|(z, &t)| w[t] * z[i]).sum::<f64>() / total)
        .collect();
    let mut s = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            s[i * d + j] = zs
                .iter()
                .zip(&rows)
                .map(|(z, &t)| w[t] * (z[i] - mean[i]) * (z[j] - mean[j]))
                .sum::<f64>()
                / total;
        }
    }
    let inv = oracle::inverse(&s);
    let lags = k * p;
    let mut out = vec![0.0; lags * lags];
    for a in 0..lags {
        for b in 0..lags {
            out[a * lags + b] = inv[(1 + a) * d + 1 + b];
        }
    }
    out
}

/// `Φ_h` from the lag matrices `a` (`q` of `k × k`), by the recursion.
fn phi(a: &[f64], k: usize, q: usize, h: usize) -> Vec<Vec<f64>> {
    let mut all = vec![vec![0.0; k * k]; h + 1];
    for i in 0..k {
        all[0][i * k + i] = 1.0;
    }
    for t in 1..=h {
        for j in 1..=t.min(q) {
            let al = &a[(j - 1) * k * k..j * k * k];
            for r in 0..k {
                for c in 0..k {
                    let v: f64 = (0..k).map(|m| all[t - j][r * k + m] * al[m * k + c]).sum();
                    all[t][r * k + c] += v;
                }
            }
        }
    }
    all
}

/// The lower Cholesky factor of `s`, `k × k`.
fn chol(s: &[f64], k: usize) -> Vec<f64> {
    let mut c = s.to_vec();
    assert!(fit::cholesky(&mut c, k));
    c
}

/// `Θ_h` (`orth`) or `Φ_h` at the given lag matrices and `Σ_u`.
fn response(a: &[f64], sig: &[f64], k: usize, q: usize, h: usize, orth: bool) -> Vec<f64> {
    let ph = phi(a, k, q, h).pop().unwrap();
    if !orth {
        return ph;
    }
    let p = chol(sig, k);
    let mut out = vec![0.0; k * k];
    for r in 0..k {
        for c in 0..k {
            out[r * k + c] = (0..k).map(|m| ph[r * k + m] * p[m * k + c]).sum();
        }
    }
    out
}

/// The standard error of every response, to period 4, is the delta method's:
/// `Cov(vec A) = (S⁻¹)_lags ⊗ Σ_u / n`, `Cov(vech Σ_u)` with entries
/// `(σ_ik σ_jl + σ_il σ_jk) / n` (orthogonalized only), and gradients by
/// central differences of the recursion and of the Cholesky factor.
#[test]
fn the_response_errors_are_the_delta_methods() {
    for k in [2, 3] {
        let (m, x, y, w) = fitted(k, 200);
        let fit = m.fit_now().unwrap();
        let q = 2;
        let inv = lag_inverse(&x, &y, &w, k, q);
        let (a, sig, n) = (fit.coefs.clone(), fit.sigma_u.clone(), fit.n_kish);
        let lags = k * q;
        // `α` in `a`'s order, `(l k + i) k + j`; its covariance.
        let split = |v: usize| (v / (k * k), v % (k * k) / k, v % k);
        let cov_a = |u: usize, v: usize| {
            let ((l1, i1, j1), (l2, i2, j2)) = (split(u), split(v));
            inv[(l1 * k + j1) * lags + l2 * k + j2] * sig[i1 * k + i2] / n
        };
        let vech: Vec<(usize, usize)> = (0..k).flat_map(|c| (c..k).map(move |r| (r, c))).collect();
        let cov_s = |a: (usize, usize), b: (usize, usize)| {
            let ((i, j), (k2, l)) = (a, b);
            (sig[i * k + k2] * sig[j * k + l] + sig[i * k + l] * sig[j * k + k2]) / n
        };
        for orth in [false, true] {
            let got = fit.irf_stderr(4, orth);
            assert_eq!(got.len(), 5 * k * k);
            for h in 0..=4 {
                let step = 1e-5;
                let ga: Vec<Vec<f64>> = (0..q * k * k)
                    .map(|v| {
                        let (mut up, mut dn) = (a.clone(), a.clone());
                        up[v] += step;
                        dn[v] -= step;
                        response(&up, &sig, k, q, h, orth)
                            .iter()
                            .zip(response(&dn, &sig, k, q, h, orth))
                            .map(|(u, d)| (u - d) / (2.0 * step))
                            .collect()
                    })
                    .collect();
                let gs: Vec<Vec<f64>> = vech
                    .iter()
                    .map(|&(r, c)| {
                        let (mut up, mut dn) = (sig.clone(), sig.clone());
                        up[r * k + c] += step;
                        dn[r * k + c] -= step;
                        if r != c {
                            up[c * k + r] += step;
                            dn[c * k + r] -= step;
                        }
                        response(&a, &up, k, q, h, orth)
                            .iter()
                            .zip(response(&a, &dn, k, q, h, orth))
                            .map(|(u, d)| (u - d) / (2.0 * step))
                            .collect()
                    })
                    .collect();
                for e in 0..k * k {
                    let mut var = 0.0;
                    for u in 0..ga.len() {
                        for v in 0..ga.len() {
                            var += ga[u][e] * cov_a(u, v) * ga[v][e];
                        }
                    }
                    for (u, &eu) in vech.iter().enumerate() {
                        for (v, &ev) in vech.iter().enumerate() {
                            var += gs[u][e] * cov_s(eu, ev) * gs[v][e];
                        }
                    }
                    let want = var.max(0.0).sqrt();
                    let g = got[h * k * k + e];
                    assert!(
                        (g - want).abs() <= 1e-5 * want + 1e-9,
                        "k {k} orth {orth} h {h} e {e}: {g} vs {want}"
                    );
                }
            }
        }
    }
}

/// The impulse responses, past the order, and the orthogonalized ones are the
/// recursion's; each variance share is the squared orthogonal responses to
/// that shock summed over the periods before the horizon, over the forecast
/// error's variance `Σ_i Φ_i Σ_u Φ_iᵀ`.
#[test]
fn the_variance_shares_are_the_definitions() {
    let k = 3;
    let (m, _, _, _) = fitted(k, 200);
    let fit = m.fit_now().unwrap();
    let h = 5;
    let got_phi = fit.ma_rep(h);
    let want_phi = phi(&fit.coefs, k, 2, h);
    let got_theta = fit.orth_ma_rep(h);
    for t in 0..=h {
        let th = response(&fit.coefs, &fit.sigma_u, k, 2, t, true);
        for i in 0..k * k {
            assert!((got_phi[t * k * k + i] - want_phi[t][i]).abs() < 1e-12);
            assert!((got_theta[t * k * k + i] - th[i]).abs() < 1e-12);
        }
    }
    let fevd = fit.fevd(h);
    for e in 0..k {
        for hor in 0..h {
            let mse: f64 = (0..=hor)
                .map(|i| {
                    let ph = &want_phi[i];
                    (0..k)
                        .flat_map(|a| (0..k).map(move |b| (a, b)))
                        .map(|(a, b)| ph[e * k + a] * fit.sigma_u[a * k + b] * ph[e * k + b])
                        .sum::<f64>()
                })
                .sum();
            for j in 0..k {
                let share: f64 = (0..=hor)
                    .map(|i| got_theta[i * k * k + e * k + j].powi(2))
                    .sum::<f64>()
                    / mse;
                let got = fevd[(e * h + hor) * k + j];
                assert!((got - share).abs() < 1e-12, "{e} {hor} {j}");
            }
        }
    }
}

/// Every companion eigenvalue `λ` of a VAR(2) solves
/// `det(λ² I − λ A_1 − A_2) = 0`, `2k` of them, largest modulus first, and
/// the mean solves `(I − A_1 − A_2) μ = c`.
#[test]
fn the_companions_roots_solve_the_characteristic_polynomial() {
    let (_, y) = series(600, 193);
    let k = 2;
    let mut m = VectorAr::new(cfg(k, 2, 0, INF)).unwrap();
    for yt in &y {
        m.step(&[], &row(yt, k), 1.0, 1.0);
    }
    let fit = m.fit_now().unwrap();
    let ev = fit.eigenvalues().unwrap();
    assert_eq!(ev.len(), 4);
    assert!(
        ev.windows(2)
            .all(|w| w[0].0.hypot(w[0].1) >= w[1].0.hypot(w[1].1))
    );
    let a = |l: usize, i: usize, j: usize| fit.coefs[(l * k + i) * k + j];
    type C = (f64, f64);
    let mul = |x: C, y: C| (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
    for &l in &ev {
        let l2 = mul(l, l);
        let entry = |i: usize, j: usize| {
            let diag = if i == j { 1.0 } else { 0.0 };
            (
                diag * l2.0 - a(0, i, j) * l.0 - a(1, i, j),
                diag * l2.1 - a(0, i, j) * l.1,
            )
        };
        let p = mul(entry(0, 0), entry(1, 1));
        let q = mul(entry(0, 1), entry(1, 0));
        assert!((p.0 - q.0).hypot(p.1 - q.1) < 1e-10, "{l:?}");
    }
    let mu = fit.mean().unwrap();
    for i in 0..k {
        let lhs = mu[i]
            - (0..k)
                .map(|j| (a(0, i, j) + a(1, i, j)) * mu[j])
                .sum::<f64>();
        assert!((lhs - fit.intercept[i]).abs() < 1e-12);
    }
}

/// A mean is not read with features, nor where `I − Σ A_j` is singular, and
/// no root is read of coefficients that are not finite.
#[test]
fn a_mean_and_roots_need_a_fit_they_can_be_read_from() {
    let (m, _, _, _) = fitted(2, 100);
    let fit = m.fit_now().unwrap();
    assert_eq!(fit.mean(), None);
    let mut no_features = fit.clone();
    no_features.e = 0;
    let mut unit = no_features.clone();
    unit.coefs = vec![0.0; 8];
    unit.coefs[0] = 1.0;
    unit.coefs[3] = 1.0;
    assert_eq!(unit.mean(), None);
    assert!(no_features.mean().is_some());
    let mut bad = fit;
    bad.coefs[0] = f64::NAN;
    assert!(bad.eigenvalues().unwrap_err().contains("not finite"));
}

/// The mean of a VAR(1) whose `I − A` has a zero first pivot is still solved:
/// the elimination swaps rows, and reads a singular matrix as none.
#[test]
fn the_mean_solves_a_system_that_needs_pivoting() {
    let (m, _, _, _) = fitted(3, 100);
    let mut fit = m.fit_now().unwrap();
    fit.e = 0;
    fit.order = 1;
    // `I − A = [[0, 2, 1], [1, 1, 0], [3, 0, 1]]`.
    fit.coefs = vec![1.0, -2.0, -1.0, -1.0, 0.0, 0.0, -3.0, 0.0, 0.0];
    fit.intercept = vec![1.0, 2.0, 3.0];
    let a = [0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, 1.0];
    let want = oracle::solve(&a, &fit.intercept);
    for (g, w) in fit.mean().unwrap().iter().zip(want) {
        assert!((g - w).abs() < 1e-12, "{g} {w}");
    }
    // `I − A = [[1, 2], [2, 4]]` twice over: singular.
    fit.k = 2;
    fit.coefs = vec![0.0, -2.0, -2.0, -3.0];
    fit.intercept = vec![1.0, 2.0];
    assert_eq!(fit.mean(), None);
}

/// Each table has its own name, which parses back to it.
#[test]
fn each_table_parses_from_its_name() {
    for t in [
        VectorArTable::Irf,
        VectorArTable::OrthIrf,
        VectorArTable::Fevd,
        VectorArTable::Stability,
        VectorArTable::Mean,
        VectorArTable::Order,
        VectorArTable::Causality,
    ] {
        assert_eq!(VectorArTable::parse(t.name()), Ok(t));
    }
    assert!(VectorArTable::parse("irfs").unwrap_err().contains("irfs"));
}

/// A test asked after the fact is the statistic the rows carry, at the same
/// degrees of freedom; at order 0, or with none left, there is none.
#[test]
fn a_test_asked_after_the_fact_is_the_rows() {
    let (_, y) = series(200, 197);
    let test = VectorArTest {
        caused: vec![0, 2],
        causing: vec![1],
    };
    let mut m = VectorAr::new(VectorArCfg {
        causality: vec![test.clone()],
        ..cfg(3, 3, 0, INF)
    })
    .unwrap();
    for yt in &y {
        m.step(&[], &row(yt, 3), 1.0, 1.0);
    }
    let Some(Extra::VectorAr { values }) = m.predict(&[], 1.0).extra else {
        panic!("a test's extra")
    };
    let got = m
        .fit_now()
        .unwrap()
        .test(&test.caused, &test.causing, CausalityKind::F);
    // Three lags of one causing series in two equations: 6 restrictions, on
    // `k (n − 10)` degrees of freedom.
    assert_eq!(got[2], 6.0);
    assert_eq!(got[3], 3.0 * (197.0 - 10.0));
    assert!((got[0] - values[0]).abs() < 1e-12 * values[0]);
    assert!((got[1] - values[1]).abs() < 1e-12);
}

/// The order the fit reads is the largest identified one without `select`;
/// with a stream that never identifies it, the reason says which order.
#[test]
fn an_unidentified_fit_refuses_its_reads_with_the_reason() {
    let mut m = VectorAr::new(cfg(2, 3, 0, INF)).unwrap();
    assert!(m.fit_now().unwrap_err().contains("learned no row"));
    for t in 0..10 {
        let v = (t % 3) as f64;
        m.step(&[], &[Some(v), Some(2.0 * v)], 1.0, 1.0);
    }
    assert!(m.fit_now().unwrap_err().contains("order 3"));
    let mut s = VectorAr::new(VectorArCfg {
        select: Some(VectorArSelect::Aic),
        ..cfg(2, 3, 0, INF)
    })
    .unwrap();
    for t in 0..10 {
        let v = (t % 3) as f64;
        s.step(&[], &[Some(v), Some(2.0 * v)], 1.0, 1.0);
    }
    assert!(s.fit_now().unwrap_err().contains("order 1"));
}

/// Under a ridge, the fit as read solves `(S + ridge I) B = S_zy` on the
/// centred moments, the constant left unpenalized.
#[test]
fn the_fit_as_read_under_a_ridge_penalizes_the_diagonal() {
    let (x, y) = series(200, 199);
    let ridge = 0.7;
    let mut m = VectorAr::new(VectorArCfg {
        ridge,
        ..cfg(2, 1, 1, INF)
    })
    .unwrap();
    for t in 0..y.len() {
        m.step(&x[t..=t], &row(&y[t], 2), 1.0, 1.0);
    }
    let fit = m.fit_now().unwrap();
    let rows: Vec<usize> = (1..y.len()).collect();
    let zs: Vec<Vec<f64>> = rows
        .iter()
        .map(|&t| design(&x, &y, t, 2, 1, 1)[1..].to_vec())
        .collect();
    let (d, n) = (zs[0].len(), rows.len() as f64);
    let mean: Vec<f64> = (0..d)
        .map(|i| zs.iter().map(|z| z[i]).sum::<f64>() / n)
        .collect();
    let mut s = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            s[i * d + j] = zs
                .iter()
                .map(|z| (z[i] - mean[i]) * (z[j] - mean[j]))
                .sum::<f64>()
                / n;
        }
        s[i * d + i] += ridge;
    }
    for e in 0..2 {
        let ybar = rows.iter().map(|&t| y[t][e]).sum::<f64>() / n;
        let szy: Vec<f64> = (0..d)
            .map(|i| {
                zs.iter()
                    .zip(&rows)
                    .map(|(z, &t)| (z[i] - mean[i]) * (y[t][e] - ybar))
                    .sum::<f64>()
                    / n
            })
            .collect();
        let b = oracle::solve(&s, &szy);
        for j in 0..2 {
            let got = fit.coefs[e * 2 + j];
            assert!(
                (got - b[1 + j]).abs() < 1e-10,
                "{e} {j}: {got} {}",
                b[1 + j]
            );
        }
        let c = ybar - (0..d).map(|i| b[i] * mean[i]).sum::<f64>();
        assert!((fit.intercept[e] - c).abs() < 1e-10, "{e}");
    }
}

/// Identification is relative to each regressor's own spread: series in small
/// units are identified as the same series in unit ones are.
#[test]
fn a_fit_in_small_units_is_identified() {
    let (_, y) = series(100, 211);
    let fit = |scale: f64| {
        let mut m = VectorAr::new(cfg(2, 2, 0, INF)).unwrap();
        for v in &y {
            m.step(&[], &[Some(scale * v[0]), Some(scale * v[1])], 1.0, 1.0);
        }
        m.fit_now().unwrap().coefs
    };
    let (unit, small) = (fit(1.0), fit(1e-5));
    for (a, b) in unit.iter().zip(&small) {
        assert!((a - b).abs() < 1e-9, "{unit:?} {small:?}");
    }
}

/// The factor is refused where a pivot is not positive, zero, negative or
/// NaN, and is the factor `L Lᵀ = a` where it is.
#[test]
fn a_cholesky_factor_needs_positive_pivots() {
    for (a, n) in [
        (vec![0.0], 1),
        (vec![-1.0], 1),
        (vec![f64::NAN], 1),
        (vec![1.0, 1.0, 1.0, 1.0], 2),
        (vec![1.0, 2.0, 2.0, 1.0], 2),
    ] {
        assert!(!fit::cholesky(&mut a.clone(), n), "{a:?}");
    }
    let a = [4.0, 2.0, 2.0, 3.0];
    let mut l = a.to_vec();
    assert!(fit::cholesky(&mut l, 2));
    for i in 0..2 {
        for j in 0..2 {
            let got: f64 = (0..2).map(|q| l[i * 2 + q] * l[j * 2 + q]).sum();
            assert!((got - a[i * 2 + j]).abs() < 1e-15, "{l:?}");
        }
    }
}

/// `chol_solve` solves `a X = B` for every column of `B`, here against the
/// oracle's solve column by column.
#[test]
fn a_cholesky_solve_takes_every_column() {
    let n = 4;
    let mut s = 29;
    let g: Vec<f64> = (0..n * n).map(|_| normal(&mut s)).collect();
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = (0..n).map(|q| g[i * n + q] * g[j * n + q]).sum::<f64>()
                + if i == j { 1.0 } else { 0.0 };
        }
    }
    let mut l = a.clone();
    assert!(fit::cholesky(&mut l, n));
    for t in [1, 2, 3] {
        let b: Vec<f64> = (0..n * t).map(|_| normal(&mut s)).collect();
        let mut x = b.clone();
        fit::chol_solve(&l, n, &mut x, t);
        for c in 0..t {
            let col: Vec<f64> = (0..n).map(|i| b[i * t + c]).collect();
            for (i, w) in oracle::solve(&a, &col).into_iter().enumerate() {
                let got = x[i * t + c];
                assert!((got - w).abs() < 1e-10, "t {t} c {c} row {i}: {got} {w}");
            }
        }
    }
}

/// Moments of orthonormal regressors and unit residuals at `n` rows: `S = I`,
/// `S_zy = 0` and `S_yy = I`, so `ln det SSE` is 0 at every order and a
/// criterion is its penalty alone.
fn unit_moments(d: usize, k: usize, n: f64) -> (Moments, Factor) {
    let eye = |m: usize| -> Vec<f64> {
        (0..m * m)
            .map(|i| if i % (m + 1) == 0 { 1.0 } else { 0.0 })
            .collect()
    };
    let mom = Moments {
        d,
        k,
        s: eye(d),
        szy: vec![0.0; d * k],
        syy: eye(k),
        zbar: vec![0.0; d],
        ybar: vec![0.0; k],
        w: n,
        n_kish: n,
        intercept: true,
    };
    let mut f = Factor::default();
    f.of(&mom, 0.0);
    (mom, f)
}

/// Each criterion's penalty at `k = 2`, two features and an intercept, at the
/// counts of rows either side of every order's eligibility: `df >= k`, the
/// AICc denominator above 0.
#[test]
fn each_criterion_is_its_penalty_where_the_order_is_eligible() {
    let sh = Shape {
        e: 2,
        k: 2,
        p: 2,
        intercept: true,
    };
    let mut s = Scratch::default();
    for n in 1..40 {
        let n = f64::from(n);
        let (mom, f) = unit_moments(6, 2, n);
        for q in 0..=2 {
            let k = 2.0;
            let m = (2 + 2 * q + 1) as f64;
            let free = (q * 4 + 2 * (2 + 1)) as f64;
            let total = free + 0.5 * k * (k + 1.0);
            let ok = n - m >= k;
            let aicc_ok = ok && n - m - k - 1.0 > 0.0;
            for (ic, want) in [
                (VectorArSelect::Aic, ok.then_some(2.0 * free / n)),
                (
                    VectorArSelect::Aicc,
                    aicc_ok.then_some({
                        2.0 * free / n + 2.0 * total * (m + k + 1.0) / (n * (n - m - k - 1.0))
                    }),
                ),
                (VectorArSelect::Bic, ok.then(|| n.ln() * free / n)),
                (
                    VectorArSelect::Hqic,
                    ok.then(|| 2.0 * n.ln().ln() * free / n),
                ),
                (
                    VectorArSelect::Fpe,
                    ok.then(|| k * ((n + m) / (n - m)).ln()),
                ),
            ] {
                let got = fit::criterion(ic, &sh, &f, &mom, q, &mut s);
                match (got, want) {
                    (Some(g), Some(w)) => {
                        assert!((g - w).abs() <= 1e-12 * w.abs(), "{ic:?} {n} {q}: {g} {w}");
                    }
                    (g, w) => assert_eq!(g, w, "{ic:?} {n} {q}"),
                }
            }
        }
    }
    let (mom, f) = unit_moments(6, 2, f64::INFINITY);
    assert_eq!(
        fit::criterion(VectorArSelect::Aic, &sh, &f, &mom, 0, &mut s),
        None
    );
}

/// Of orders with equal criterion, here two that both fit exactly, the first
/// is chosen.
#[test]
fn the_first_of_equal_orders_is_chosen() {
    let sh = Shape {
        e: 1,
        k: 1,
        p: 1,
        intercept: true,
    };
    let (mut mom, _) = unit_moments(2, 1, 100.0);
    mom.szy = vec![1.0, 0.0];
    let mut f = Factor::default();
    f.of(&mom, 0.0);
    let mut s = Scratch::default();
    for q in 0..=1 {
        let v = fit::criterion(VectorArSelect::Aic, &sh, &f, &mom, q, &mut s);
        assert_eq!(v, Some(f64::NEG_INFINITY));
    }
    assert_eq!(
        fit::choose(VectorArSelect::Aic, &sh, &f, &mom, 1, &mut s),
        Some(0)
    );
}

/// The Wald statistic of several caused and several causing series is
/// `df · tr(E_u⁻¹ (E_r − E_u))`, `E_u` and `E_r` the caused series' residual
/// cross-products with and without the causing series' lags, each from its own
/// least-squares fit.
#[test]
fn a_wald_statistic_of_sets_is_the_restricted_fits_extra_residual() {
    let (x, y) = series(200, 223);
    let (k, p) = (3, 2);
    let mut m = VectorAr::new(cfg(k, p, 1, INF)).unwrap();
    for t in 0..y.len() {
        m.step(&x[t..=t], &row(&y[t], k), 1.0, 1.0);
    }
    let fit = m.fit_now().unwrap();
    let rows: Vec<usize> = (p..y.len()).collect();
    let df = (rows.len() - (k * p + 2)) as f64;
    for (caused, causing) in [
        (vec![0, 2], vec![1]),
        (vec![0], vec![1, 2]),
        (vec![2, 1], vec![0]),
    ] {
        let ne = caused.len();
        let cross = |drop: &[usize]| -> Vec<f64> {
            let zs: Vec<Vec<f64>> = rows
                .iter()
                .map(|&t| {
                    let mut z = vec![1.0, x[t]];
                    for l in 1..=p {
                        for j in (0..k).filter(|j| !drop.contains(j)) {
                            z.push(y[t - l][j]);
                        }
                    }
                    z
                })
                .collect();
            let n = zs[0].len();
            let mut a = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] = oracle::sum(zs.iter().map(|z| z[i] * z[j]));
                }
            }
            let resid: Vec<Vec<f64>> = caused
                .iter()
                .map(|&e| {
                    let b: Vec<f64> = (0..n)
                        .map(|i| oracle::sum(zs.iter().zip(&rows).map(|(z, &t)| z[i] * y[t][e])))
                        .collect();
                    let beta = oracle::solve(&a, &b);
                    zs.iter()
                        .zip(&rows)
                        .map(|(z, &t)| {
                            y[t][e] - z.iter().zip(&beta).map(|(v, c)| v * c).sum::<f64>()
                        })
                        .collect()
                })
                .collect();
            (0..ne * ne)
                .map(|i| oracle::sum(resid[i / ne].iter().zip(&resid[i % ne]).map(|(a, b)| a * b)))
                .collect()
        };
        let (eu, er) = (cross(&[]), cross(&causing));
        let inv = oracle::inverse(&eu);
        let trace: f64 = (0..ne)
            .flat_map(|i| (0..ne).map(move |j| (i, j)))
            .map(|(i, j)| inv[i * ne + j] * (er[j * ne + i] - eu[j * ne + i]))
            .sum();
        let want = df * trace;
        let got = fit.test(&caused, &causing, CausalityKind::Wald)[0];
        assert!(
            (got - want).abs() <= 1e-8 * want,
            "{caused:?} {causing:?}: {got} vs {want}"
        );
    }
}

/// No statistic at order 0 or with no residual degrees of freedom, and no
/// coefficient variance with none.
#[test]
fn no_statistic_without_an_order_or_degrees_of_freedom() {
    let sh = Shape {
        e: 0,
        k: 2,
        p: 1,
        intercept: true,
    };
    let mut s = Scratch::default();
    let (mom, f) = unit_moments(2, 2, 100.0);
    assert!(fit::wald(&sh, &f, &mom, 0, &[0], &[1], &mut s).is_nan());
    assert!(fit::wald(&sh, &f, &mom, 1, &[0], &[1], &mut s).is_finite());
    // Order 1 estimates 3 coefficients an equation.
    for n in [2.0, 3.0] {
        let (mom, f) = unit_moments(2, 2, n);
        assert!(
            fit::wald(&sh, &f, &mom, 1, &[0], &[1], &mut s).is_nan(),
            "{n}"
        );
        let mut out = Vec::new();
        fit::coef_variances(&sh, &f, &mom, 1, &mut s, &mut out);
        assert_eq!(out.len(), 6);
        assert!(out.iter().all(|v| v.is_nan()), "{n}: {out:?}");
    }
}

/// The statistic on moments of four series at order 3, three caused by one,
/// from its definition with the oracle: `β = (S⁻¹ S_zy)[R, E]`,
/// `G = (S⁻¹)[R, R]`, `E_u = (S_yy − S_zyᵀ S⁻¹ S_zy)[E, E]` and
/// `λ = df · tr(E_u⁻¹ βᵀ G⁻¹ β)`.
#[test]
fn a_wald_statistic_of_three_caused_series_is_its_definition() {
    let sh = Shape {
        e: 1,
        k: 4,
        p: 3,
        intercept: true,
    };
    let (d, k) = (13, 4);
    let mut seed = 227;
    let total = d + k;
    let g: Vec<f64> = (0..total * total).map(|_| normal(&mut seed)).collect();
    let mut all = vec![0.0; total * total];
    for i in 0..total {
        for j in 0..total {
            all[i * total + j] = (0..total)
                .map(|q| g[i * total + q] * g[j * total + q])
                .sum::<f64>()
                / total as f64
                + if i == j { 0.5 } else { 0.0 };
        }
    }
    let block = |r: usize, c: usize, nr: usize, nc: usize| -> Vec<f64> {
        (0..nr * nc)
            .map(|i| all[(r + i / nc) * total + c + i % nc])
            .collect()
    };
    let mom = Moments {
        d,
        k,
        s: block(0, 0, d, d),
        szy: block(0, d, d, k),
        syy: block(d, d, k, k),
        zbar: vec![0.0; d],
        ybar: vec![0.0; k],
        w: 50.0,
        n_kish: 50.0,
        intercept: true,
    };
    let mut f = Factor::default();
    f.of(&mom, 0.0);
    assert_eq!(f.pass, d);
    let sinv = oracle::inverse(&mom.s);
    let b: Vec<f64> = (0..d * k)
        .map(|i| {
            (0..d)
                .map(|q| sinv[(i / k) * d + q] * mom.szy[q * k + i % k])
                .sum()
        })
        .collect();
    let caused = [0, 1, 3];
    // The lags of series 2, at columns `e + l k + 2`.
    let rows: Vec<usize> = (0..3).map(|l| 1 + l * k + 2).collect();
    let (nr, ne) = (rows.len(), caused.len());
    let g_rr: Vec<f64> = (0..nr * nr)
        .map(|i| sinv[rows[i / nr] * d + rows[i % nr]])
        .collect();
    let ginv = oracle::inverse(&g_rr);
    let eu: Vec<f64> = (0..ne * ne)
        .map(|i| {
            let (e1, e2) = (caused[i / ne], caused[i % ne]);
            mom.syy[e1 * k + e2]
                - (0..d)
                    .map(|q| mom.szy[q * k + e1] * b[q * k + e2])
                    .sum::<f64>()
        })
        .collect();
    let euinv = oracle::inverse(&eu);
    let mut trace = 0.0;
    for x in 0..ne {
        for y in 0..ne {
            let m: f64 = (0..nr)
                .flat_map(|a| (0..nr).map(move |c| (a, c)))
                .map(|(a, c)| {
                    b[rows[a] * k + caused[y]] * ginv[a * nr + c] * b[rows[c] * k + caused[x]]
                })
                .sum();
            trace += euinv[x * ne + y] * m;
        }
    }
    let df = 50.0 - (1 + d) as f64;
    let mut s = Scratch::default();
    let got = fit::wald(&sh, &f, &mom, 3, &caused, &[2], &mut s);
    assert!(
        (got - df * trace).abs() <= 1e-9 * got,
        "{got} vs {}",
        df * trace
    );
}

/// The mean of a VAR(1) whose `I − A` is any scaled permutation of four
/// series: each column has one entry, which the elimination has to find.
#[test]
fn the_mean_finds_each_columns_pivot() {
    let (m, _, _, _) = fitted(2, 100);
    let mut fit = m.fit_now().unwrap();
    (fit.k, fit.e, fit.order) = (4, 0, 1);
    fit.intercept = vec![1.0, -2.0, 3.0, 5.0];
    let scale = [2.0, -3.0, 0.5, 7.0];
    let mut seen = 0;
    for code in 0..256 {
        let at = [code % 4, code / 4 % 4, code / 16 % 4, code / 64];
        if (0..4).any(|i| (0..i).any(|j| at[i] == at[j])) {
            continue;
        }
        // Row `i` holds `scale[i]` in column `at[i]`.
        fit.coefs = (0..16)
            .map(|c| {
                let (r, col) = (c / 4, c % 4);
                let p = if at[r] == col { scale[r] } else { 0.0 };
                if r == col { 1.0 - p } else { -p }
            })
            .collect();
        let mu = fit.mean().unwrap_or_else(|| panic!("{at:?}"));
        for r in 0..4 {
            let want = fit.intercept[r] / scale[r];
            assert!((mu[at[r]] - want).abs() < 1e-12, "{at:?}: {mu:?}");
        }
        seen += 1;
    }
    assert_eq!(seen, 24);
}

/// A mean whose system holds a NaN at any column's pivot is not read.
#[test]
fn a_mean_of_nan_coefficients_is_not_read() {
    let (m, _, _, _) = fitted(2, 100);
    let mut fit = m.fit_now().unwrap();
    fit.e = 0;
    fit.order = 1;
    for at in 0..4 {
        fit.coefs = vec![0.0; 4];
        fit.coefs[at] = f64::NAN;
        assert_eq!(fit.mean(), None, "{at}");
    }
}

/// The read refuses a weight gone below the doubles' normal range, as the
/// solve does.
#[test]
fn a_read_of_a_subnormal_weight_refuses() {
    let (_, y) = series(60, 3);
    let mut m = VectorAr::new(cfg(2, 2, 0, Decay::Halflife(1.0))).unwrap();
    for yt in &y {
        m.step(&[], &row(yt, 2), 1.0, 1.0);
    }
    m.step(&[], &[None, None], 1023.0, 1.0);
    assert!(m.fit_now().is_ok());
    m.step(&[], &[None, None], 1.0, 1.0);
    assert!(m.fit_now().unwrap_err().contains("learned no row"));
}

/// A select model once identified whose lags have since gone collinear still
/// reads order 0, the order its last solve chose.
#[test]
fn a_select_fit_that_loses_its_lags_reads_order_zero() {
    let (_, y) = series(20, 229);
    let mut m = VectorAr::new(VectorArCfg {
        select: Some(VectorArSelect::Aic),
        ..cfg(2, 1, 0, Decay::Halflife(1.0))
    })
    .unwrap();
    for yt in &y {
        m.step(&[], &row(yt, 2), 1.0, 1.0);
    }
    for t in 0..100 {
        let v = (t % 3) as f64;
        m.step(&[], &[Some(v), Some(2.0 * v)], 1.0, 1.0);
    }
    assert_eq!(m.order(), Some(0));
    assert_eq!(m.fit_now().unwrap().order, 0);
}

/// With as many learned rows as an equation has coefficients, the fit passes
/// through them and no degree of freedom is left: `Σ_u` is NaN.
#[test]
fn a_fit_with_no_degree_of_freedom_has_no_residual_covariance() {
    for seed in [233, 239, 241, 251] {
        let (_, y) = series(4, seed);
        let mut m = VectorAr::new(cfg(2, 1, 0, INF)).unwrap();
        for yt in &y {
            m.step(&[], &row(yt, 2), 1.0, 1.0);
        }
        let fit = m.fit_now().unwrap();
        assert_eq!(fit.df, 0.0);
        assert!(fit.sigma_u.iter().all(|v| v.is_nan()), "{:?}", fit.sigma_u);
        assert!(fit.sigma_u_mle.iter().all(|v| v.abs() < 1e-9));
    }
}

/// At four series the factor's derivative is still the factor's: the
/// orthogonalized responses' errors at period 0 are `H Σ_σ Hᵀ / n` with `H`
/// by central differences of the Cholesky factor.
#[test]
fn the_factors_derivative_holds_at_four_series() {
    let k = 4;
    let (_, y) = series(300, 257);
    let mut seed = 263;
    let mut m = VectorAr::new(cfg(k, 1, 0, INF)).unwrap();
    for yt in &y {
        let extra = normal(&mut seed) + 0.5 * yt[0];
        let v = [yt[0], yt[1], yt[2], extra];
        m.step(&[], &v.map(Some), 1.0, 1.0);
    }
    let fit = m.fit_now().unwrap();
    let (sig, n) = (fit.sigma_u.clone(), fit.n_kish);
    let se = fit.irf_stderr(0, true);
    let vech: Vec<(usize, usize)> = (0..k).flat_map(|c| (c..k).map(move |r| (r, c))).collect();
    let step = 1e-6;
    let jac: Vec<Vec<f64>> = vech
        .iter()
        .map(|&(r, c)| {
            let (mut up, mut dn) = (sig.clone(), sig.clone());
            up[r * k + c] += step;
            dn[r * k + c] -= step;
            if r != c {
                up[c * k + r] += step;
                dn[c * k + r] -= step;
            }
            chol(&up, k)
                .iter()
                .zip(chol(&dn, k))
                .map(|(u, d)| (u - d) / (2.0 * step))
                .collect()
        })
        .collect();
    for e in 0..k * k {
        let mut var = 0.0;
        for (u, &(i, j)) in vech.iter().enumerate() {
            for (v, &(k2, l)) in vech.iter().enumerate() {
                let cov = sig[i * k + k2] * sig[j * k + l] + sig[i * k + l] * sig[j * k + k2];
                var += jac[u][e] * cov * jac[v][e];
            }
        }
        let want = (var / n).max(0.0).sqrt();
        assert!(
            (se[e] - want).abs() <= 1e-5 * want + 1e-9,
            "{e}: {} vs {want}",
            se[e]
        );
    }
}

/// A pivot at exactly [`fit::DEFINITE`] of its diagonal is refused, and one a
/// few ulps above it passes: `S = [[1, b], [b, c]]` with `c − b² = 2.5 =
/// 1e-10 c` to the bit.
#[test]
fn a_pivot_at_the_identification_share_is_refused() {
    let (b, c) = (158113.88300051328_f64, 2.5e10_f64);
    assert_eq!((c - b * b).to_bits(), (fit::DEFINITE * c).to_bits());
    for (s11, pass) in [(c, 1), (c.next_up(), 2)] {
        let (mut mom, _) = unit_moments(2, 1, 10.0);
        mom.s = vec![1.0, b, b, s11];
        let mut f = Factor::default();
        f.of(&mom, 0.0);
        assert_eq!(f.pass, pass, "{s11}");
    }
}
