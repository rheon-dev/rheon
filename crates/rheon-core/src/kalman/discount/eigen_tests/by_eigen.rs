//! The step under unequal half-lives against the eigen-decomposition its
//! definition names, faer's ([`crate::oracle::sym_eigen`]): the step itself
//! turns the rows of a factor by plane rotations and calls no eigensolver
//! there. The gaps are short enough for one to resolve every eigenvalue, and
//! any number of slots never forget.

use super::*;
use crate::oracle::{congruence, sym_eigen};

/// `P' = S P Sᵀ` in current coordinates: `S` takes a slot that never forgets
/// by its `phi`, and the others by `Q diag(sqrt(ν/μ)) Qᵀ F`, where `F P_FF F =
/// Q diag(μ) Qᵀ` and `ν = μ` up to the cap, `min(μ, max(cap, qᵀ P_FF q))` past
/// it. Also the eigenvalues `μ` cut.
fn by_eigen(cur: &Matrix, half: &[f64], phi: &[f64], gap: f64, cap: f64) -> (Matrix, usize) {
    let k = half.len();
    let fin: Vec<usize> = (0..k).filter(|&i| half[i].is_finite()).collect();
    let n = fin.len();
    let f: Vec<f64> = fin
        .iter()
        .map(|&i| (gap / (2.0 * half[i])).exp2())
        .collect();
    let mut s = diagonal(phi);
    let mut cut = 0;
    if n > 0 {
        let mut grown = zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                grown[i][j] = f[i] * f[j] * cur[fin[i]][fin[j]];
            }
        }
        let (mu, q) = sym_eigen(&grown.concat());
        for i in 0..n {
            s[fin[i]][fin[i]] = 0.0;
        }
        for (m, q) in mu.iter().zip(&q) {
            let mut held = 0.0;
            for i in 0..n {
                for j in 0..n {
                    held += q[i] * cur[fin[i]][fin[j]] * q[j];
                }
            }
            let to = if *m <= cap { *m } else { m.min(held.max(cap)) };
            cut += usize::from(to < *m);
            for i in 0..n {
                for j in 0..n {
                    s[fin[i]][fin[j]] += q[i] * (to / m).sqrt() * q[j] * f[j];
                }
            }
        }
    }
    let new = congruence(&tr(&s).concat(), &cur.concat());
    (new.chunks(k).map(<[f64]>::to_vec).collect(), cut)
}

/// One to eight slots of unequal half-lives, from none to all but one of them
/// never forgetting, with an intercept and the features standardized on every
/// other round, and the cap from under every eigenvalue to past them all: the
/// step [`Kalman::apply_discount_in`] plans is the definition, on the
/// covariance and on its factor.
#[test]
fn a_step_under_unequal_half_lives_is_its_eigen_decomposition() {
    let mut rng = Rng(41);
    let mut seen = [0usize; 4];
    for round in 0..640 {
        let k = 1 + round % 8;
        let pins = rng.range(0.0, k as f64) as usize;
        let mut half: Vec<f64> = (0..k).map(|_| rng.range(2.0, 20.0)).collect();
        while half.iter().filter(|h| h.is_infinite()).count() < pins {
            half[rng.range(0.0, k as f64) as usize] = f64::INFINITY;
        }
        let phi: Vec<f64> = (0..k).map(|_| rng.range(0.3, 1.0)).collect();
        // `D (U Uᵀ + I/4) D`, well away from singular, its variances spread
        // over a decade and a half.
        let u: Matrix = (0..k)
            .map(|_| (0..k).map(|_| rng.range(-0.7, 0.7)).collect())
            .collect();
        let sd: Vec<f64> = (0..k).map(|_| 10f64.powf(rng.range(-0.4, 0.4))).collect();
        let uu = mul(&u, &tr(&u));
        let mut cur = zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                let add = if i == j { 0.25 } else { 0.0 };
                cur[i][j] = sd[i] * sd[j] * (uu[i][j] + add);
            }
        }
        let gap = rng.range(1.0, 12.0);
        let most = (0..k).map(|i| cur[i][i]).fold(0.0, f64::max);
        let cap = most * 10f64.powf(rng.range(-1.5, 1.5));

        // `P = T⁻¹ P_cur T⁻ᵀ`: a feature's coefficient over its scale, the
        // intercept less the features' means.
        let standardize = round / 8 % 2 == 1 && k > 1;
        let (mut a, mut c, mut back) = (vec![1.0; k], vec![0.0; k], eye(k));
        if standardize {
            for i in 1..k {
                (a[i], c[i]) = (rng.range(0.4, 2.5), rng.range(-1.5, 1.5));
                back[i][i] = 1.0 / a[i];
                back[0][i] = -c[i] / a[i];
            }
        }
        let to_own = |m: &Matrix| mul(&mul(&back, m), &tr(&back));
        let (new, cut) = by_eigen(&cur, &half, &phi, gap, cap);
        let (p, want) = (to_own(&cur), to_own(&new));

        let mut cfg = plain(half.clone(), p.clone(), gap, cap).cfg;
        if standardize {
            (cfg.n_features, cfg.fit_intercept, cfg.standardize) = (k - 1, true, true);
        }
        let kalman = Kalman::new(cfg).unwrap();
        let size = |i: usize| want[i][i].sqrt();
        for factor in [false, true] {
            let mut buf = if factor { factor_of(&p) } else { p.concat() };
            let mut w = vec![vec![0.0; k]; 4];
            let [diag, scale, g, v] = &mut w[..] else {
                unreachable!()
            };
            let got = if factor {
                kalman
                    .apply_discount_in::<true>(&mut buf, gap, cap, &a, &c, &phi, diag, scale, g, v);
                crate::kalman::forms::factor_product(&buf, k)
            } else {
                kalman.apply_discount_in::<false>(
                    &mut buf, gap, cap, &a, &c, &phi, diag, scale, g, v,
                );
                buf
            };
            for i in 0..k {
                for j in 0..k {
                    let e = (got[i * k + j] - want[i][j]).abs() / (size(i) * size(j));
                    assert!(
                        e <= 1e-11,
                        "round {round} k {k} factor {factor} half {half:?} cap {cap} \
                         [{i}][{j}]: {e:e}"
                    );
                }
            }
        }
        let n = k - pins;
        seen[0] += usize::from(cut == 0);
        seen[1] += usize::from(cut > 0 && cut < n);
        seen[2] += usize::from(cut == n);
        seen[3] += usize::from(cut > 0 && n > 2 && pins > 1);
    }
    // No direction cut, some, all, and some with three slots or more that
    // forget beside two or more that do not.
    assert!(seen.iter().all(|&s| s > 20), "{seen:?}");
}
