//! The step under unequal half-lives against the eigen-decomposition its
//! definition names, faer's ([`crate::oracle::sym_eigen`]): the step itself
//! turns the rows of a factor by plane rotations and calls no eigensolver
//! there. The gaps are short enough for one to resolve every eigenvalue, and
//! any number of slots never forget.

use super::*;
use crate::oracle::{self, congruence, sym_eigen};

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

/// The bound by which a step skips its rotations is what it is said to be, and
/// never under the eigenvalue it stands for. With `F` the factors of the slots
/// that forget, it is the largest row sum of `|F P_FF F|` on the covariance,
/// and on the factor the root of the sum of the squares of `F C_F`: at least
/// the largest eigenvalue of `F P_FF F`, and its root, by faer's solver. A
/// step reads it against the cap less 2 parts in 10¹², over 100 times what
/// either comes under by its own rounding. Over covariances of every rank up to
/// their order, factors with zeros where a triangle has them, any of the slots
/// pinned, and variances from 10⁻²⁰⁰ to 10²⁰⁰.
#[test]
fn the_bound_on_a_step_is_never_under_its_largest_eigenvalue() {
    let mut rng = Rng(53);
    let mut w = DiscWork::default();
    let (mut tight, mut pinned) = (0, 0);
    for round in 0..900 {
        let r = 1 + round % 8;
        let k = r + round % 3;
        let rank = 1 + rng.range(0.0, r as f64) as usize;
        let size = 10f64.powf([0.0, -100.0, 100.0][round / 8 % 3]);
        let triangle = round % 2 == 0;
        let c: Matrix = (0..r)
            .map(|i| {
                let own = size * 10f64.powf(rng.range(-2.0, 2.0));
                (0..k)
                    .map(|j| {
                        let v = own * rng.range(-1.0, 1.0);
                        if j >= rank || (triangle && j > i) {
                            0.0
                        } else {
                            v
                        }
                    })
                    .collect()
            })
            .collect();
        let mut fin: Vec<usize> = (0..r).filter(|_| rng.unit() < 0.7).collect();
        if fin.is_empty() {
            fin.push(r - 1);
        }
        pinned += usize::from(fin.len() < r);
        let f: Vec<f64> = fin.iter().map(|_| rng.range(0.0, 6.0).exp2()).collect();

        w.active = (0..r).collect();
        w.finite_pos = fin.clone();
        w.f_vec = f.clone();
        w.c_cur = c.concat();
        w.p_cur = mul(&c, &tr(&c)).concat();
        let on_factor = w.slot_rate_bound::<true>() / size;
        let on_covariance = w.slot_rate_bound::<false>() / size / size;

        // Both by their words, on the rows in units of `size`.
        let fc: Matrix = fin
            .iter()
            .zip(&f)
            .map(|(&i, f)| c[i].iter().map(|v| f * (v / size)).collect())
            .collect();
        let square = oracle::dot(fc.iter().flatten().map(|v| (*v, *v)));
        let grown = mul(&fc, &tr(&fc));
        let sums = grown
            .iter()
            .map(|row| oracle::sum(row.iter().map(|v| v.abs())));
        let what = format!("round {round}: {on_factor:e} {on_covariance:e}");
        let near = |got: f64, want: f64| (got / want - 1.0).abs() <= 2e-14;
        assert!(near(on_factor, square.sqrt()), "{what} {square:e}");
        assert!(near(on_covariance, sums.fold(0.0, f64::max)), "{what}");

        let (values, _) = sym_eigen(&grown.concat());
        let most = values[values.len() - 1];
        assert!(
            on_factor * on_factor >= most * (1.0 - 2e-14),
            "{what} {most:e}"
        );
        assert!(on_covariance >= most * (1.0 - 2e-14), "{what} {most:e}");
        // One direction is all there is of a matrix of rank 1, and the
        // factor's bound is then the eigenvalue itself.
        tight += usize::from(on_factor * on_factor <= most * (1.0 + 2e-14));
    }
    assert!(tight > 100 && pinned > 100, "{tight} {pinned}");
}

/// The covariance of the active slots goes back to the filter's own
/// coordinates as `S P Sᵀ`, `S` the inverse of the map: a slope's column by
/// `1/a`, and the intercept less `c/a` of it. An entry the doubles hold comes
/// back as itself up to the largest of them: a variance is not summed with its
/// own mirror, which would pass them from half of it on.
#[test]
fn a_covariance_comes_back_whole_up_to_the_largest_double() {
    let shape = Shape {
        k: 2,
        intercept: true,
        standardize: true,
        open: false,
        pinned: vec![],
        empty: vec![],
        distinct: false,
    };
    let kalman = Kalman::new(build(&mut Rng(1), &shape, 0.0, 1.0).cfg).unwrap();
    for per in [2.0, 1e154] {
        let mut w = DiscWork {
            active: vec![0, 1],
            p_cur_new: vec![1.0, 0.5, 0.5, 1.5],
            p_act: vec![0.0; 4],
            ..DiscWork::default()
        };
        let mut p = [0.0; 4];
        // `1/a = per` and `c/a = 2`.
        kalman.cov_from_current(&mut w, &mut p, &[1.0, 1.0 / per], &[0.0, 2.0 / per], true);
        let own = [5.0, -2.5 * per, -2.5 * per, 1.5 * per * per];
        assert!(own[3] < f64::MAX && (per < 1e100 || own[3] > f64::MAX / 2.0));
        for (got, want) in p.iter().zip(own) {
            assert!((got / want - 1.0).abs() <= 1e-14, "{p:?} {own:?}");
        }
    }
}
