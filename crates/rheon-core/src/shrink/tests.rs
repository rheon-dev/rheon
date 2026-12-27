//! The shrinkage arithmetic against definitions written from the papers
//! and from scikit-learn's source, two-pass over the rows.

use super::*;
use crate::EwCov;

fn normal(g: &mut crate::SplitMix64) -> f64 {
    let u = 1.0 - g.uniform();
    let v = g.uniform();
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// `n` rows of `p` correlated, unequally scaled features about `offset`:
/// `x_i = offset + scale_i (z_i + 0.6 z_{i-1})`.
fn rows(seed: u64, n: usize, p: usize, offset: f64) -> Vec<Vec<f64>> {
    let mut g = crate::SplitMix64::new(seed);
    (0..n)
        .map(|_| {
            let z: Vec<f64> = (0..p).map(|_| normal(&mut g)).collect();
            (0..p)
                .map(|i| {
                    let prev = if i > 0 { z[i - 1] } else { 0.0 };
                    offset + (1.0 + i as f64 * 0.5) * (z[i] + 0.6 * prev)
                })
                .collect()
        })
        .collect()
}

/// The accumulator and the fourth moments after `xs` under decay `lam` and
/// weights `w`, stepped as the model steps them.
fn learn(xs: &[Vec<f64>], lam: f64, w: &[f64]) -> (EwCov, Fourth, Option<f64>) {
    let p = xs[0].len();
    let mut cov = EwCov::new(p);
    let mut fourth = Fourth::new(p);
    let mut kish = None;
    let mut cu = Vec::new();
    for (x, &wi) in xs.iter().zip(w) {
        if let Some((a, b)) = cov.mixing(lam, wi) {
            let d: Vec<f64> = (0..p).map(|i| cov.deviation(i, x[i])).collect();
            fourth.learn(cov.comoments().packed(), &d, a, b, &mut cu);
        }
        cov.update(x, lam, wi);
        if wi > 0.0 {
            kish = cov.n_kish();
        }
    }
    (cov, fourth, kish)
}

/// The weighted moments two-pass: the normalised weights `ω_k = w_k
/// λ^{age_k} / Σ`, the mean, `S`, `T = Σ ω |z|² z`, `F = Σ ω |z|⁴` and
/// Kish's `(Σ w λ^age)² / Σ (w λ^age)²`.
struct TwoPass {
    omega: Vec<f64>,
    z: Vec<Vec<f64>>,
    s: Vec<f64>,
    t: Vec<f64>,
    f: f64,
    kish: f64,
}

fn two_pass(xs: &[Vec<f64>], lam: f64, w: &[f64]) -> TwoPass {
    let n = xs.len();
    let p = xs[0].len();
    let raw: Vec<f64> = (0..n)
        .map(|k| w[k] * lam.powi((n - 1 - k) as i32))
        .collect();
    let total: f64 = raw.iter().sum();
    let sq: f64 = raw.iter().map(|v| v * v).sum();
    let omega: Vec<f64> = raw.iter().map(|v| v / total).collect();
    let m: Vec<f64> = (0..p)
        .map(|i| (0..n).map(|k| omega[k] * xs[k][i]).sum())
        .collect();
    let z: Vec<Vec<f64>> = xs
        .iter()
        .map(|x| x.iter().zip(&m).map(|(a, b)| a - b).collect())
        .collect();
    let mut s = vec![0.0; p * p];
    let mut t = vec![0.0; p];
    let mut f = 0.0;
    for k in 0..n {
        let zz: f64 = z[k].iter().map(|v| v * v).sum();
        for i in 0..p {
            t[i] += omega[k] * zz * z[k][i];
            for j in 0..p {
                s[i * p + j] += omega[k] * z[k][i] * z[k][j];
            }
        }
        f += omega[k] * zz * zz;
    }
    TwoPass {
        omega,
        z,
        s,
        t,
        f,
        kish: total * total / sq,
    }
}

fn packed(full: &[f64], p: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(row_at(p));
    for i in 0..p {
        for j in 0..=i {
            out.push(full[i * p + j]);
        }
    }
    out
}

/// Ledoit and Wolf (2004), §3.3, with the paper's norm `‖A‖² = tr(AAᵀ)/p`,
/// weighted: `m = ⟨S, I⟩`, `d² = ‖S − mI‖²`, `b̄² = (1/n) Σ ω_k ‖z_k z_kᵀ −
/// S‖²` (the paper's `(1/n²) Σ_k` at `ω_k = 1/n`), `b² = min(b̄², d²)`,
/// `s = b² / d²`.
fn paper_lw(tp: &TwoPass, p: usize, n: f64) -> f64 {
    let pf = p as f64;
    let norm2 = |a: &[f64]| a.iter().map(|v| v * v).sum::<f64>() / pf;
    let m: f64 = (0..p).map(|i| tp.s[i * p + i]).sum::<f64>() / pf;
    let mut sm = tp.s.clone();
    for i in 0..p {
        sm[i * p + i] -= m;
    }
    let d2 = norm2(&sm);
    let mut b_bar2 = 0.0;
    for (k, z) in tp.z.iter().enumerate() {
        let dev: Vec<f64> = (0..p * p)
            .map(|ij| z[ij / p] * z[ij % p] - tp.s[ij])
            .collect();
        b_bar2 += tp.omega[k] * norm2(&dev);
    }
    b_bar2 /= n;
    b_bar2.min(d2) / d2
}

/// Chen, Wiesel, Eldar and Hero (2010), Eq. 23: `min(((1 − 2/p) tr S² +
/// tr² S) / ((n + 1 − 2/p)(tr S² − tr² S / p)), 1)`.
fn paper_oas(s: &[f64], p: usize, n: f64) -> f64 {
    let tr: f64 = (0..p).map(|i| s[i * p + i]).sum();
    let tr_s2: f64 = s.iter().map(|v| v * v).sum();
    let two_p = 2.0 / p as f64;
    let den = (n + 1.0 - two_p) * (tr_s2 - tr * tr / p as f64);
    if den == 0.0 {
        1.0
    } else {
        (((1.0 - two_p) * tr_s2 + tr * tr) / den).min(1.0)
    }
}

/// The paper's iteration (Eqs. 21 and 22), `Σ_j = (1 − ρ_j) S + ρ_j F`,
/// `F = (tr S / p) I`, `ρ_{j+1} = ((1 − 2/p) tr(Σ_j S) + tr² Σ_j) / ((n + 1 −
/// 2/p) tr(Σ_j S) + (1 − n/p) tr² Σ_j)`, run from `ρ = 0` to its fixed point
/// on the full matrices: no arithmetic shared with Eq. 23's closed form.
fn oas_iteration(s: &[f64], p: usize, n: f64) -> f64 {
    let pf = p as f64;
    let tr: f64 = (0..p).map(|i| s[i * p + i]).sum();
    let mut rho = 0.0f64;
    for _ in 0..100_000 {
        let sig: Vec<f64> = (0..p * p)
            .map(|ij| {
                let f = if ij / p == ij % p { tr / pf } else { 0.0 };
                (1.0 - rho) * s[ij] + rho * f
            })
            .collect();
        let tr_sig_s: f64 = (0..p)
            .map(|i| (0..p).map(|k| sig[i * p + k] * s[k * p + i]).sum::<f64>())
            .sum();
        let tr_sig: f64 = (0..p).map(|i| sig[i * p + i]).sum();
        let next = ((1.0 - 2.0 / pf) * tr_sig_s + tr_sig * tr_sig)
            / ((n + 1.0 - 2.0 / pf) * tr_sig_s + (1.0 - n / pf) * tr_sig * tr_sig);
        let next = next.min(1.0);
        if (next - rho).abs() <= 1e-15 {
            return next;
        }
        rho = next;
    }
    rho
}

/// PLAN 584 (M10-8): **OAS is the paper's estimator**, the limit of its
/// iteration, on matrices of 2, 3, 5 and 20 features, and not
/// scikit-learn's form, which drops the `2/p` terms and at two features
/// shrinks far more.
#[test]
fn oas_is_the_limit_of_the_papers_iteration() {
    let mut s = 17u64;
    for p in [2usize, 3, 5, 20] {
        let n = 10.0 * p as f64 + 20.0;
        // A covariance with unequal variances and correlated neighbours.
        let a: Vec<f64> = (0..p * p).map(|_| lcg_u(&mut s) - 0.5).collect();
        let m: Vec<f64> = (0..p * p)
            .map(|ij| {
                let (i, j) = (ij / p, ij % p);
                (0..p).map(|k| a[i * p + k] * a[j * p + k]).sum::<f64>()
                    + if i == j { (i + 1) as f64 } else { 0.0 }
            })
            .collect();
        let tr: f64 = (0..p).map(|i| m[i * p + i]).sum();
        let frob2: f64 = m.iter().map(|v| v * v).sum();
        let got = oas(p, tr, frob2, Some(n));
        let want = oas_iteration(&m, p, n);
        assert!((got - want).abs() <= 1e-9, "p {p}: {got} vs {want}");
        let sklearn = {
            let alpha = frob2 / (p * p) as f64;
            let mu2 = (tr / p as f64).powi(2);
            ((alpha + mu2) / ((n + 1.0) * (alpha - mu2 / p as f64))).min(1.0)
        };
        if p == 2 {
            assert!(sklearn > got, "{sklearn} vs {got}");
        }
    }
}

fn lcg_u(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
}

/// The recursion against the two-pass moments, under decay, unequal
/// weights, a zero-weight first row, zero-weight rows between, and an
/// offset of 1e3. Measured here, the worst over the cases below (seeds
/// 1-3, `p` 2, 5 and 20, both offsets): `F` 4.8e-14 relative, `T` 2.9e-13
/// of `√(F tr S)`, Kish 3.8e-15 relative; each bound is ten times its worst.
#[test]
fn the_fourth_moments_follow_the_two_pass_definition() {
    let mut worst = [0.0_f64; 3];
    for seed in 1..=3 {
        for p in [2, 5, 20] {
            for offset in [0.0, 1e3] {
                let xs = rows(seed, 300, p, offset);
                let mut g = crate::SplitMix64::new(seed + 100);
                let w: Vec<f64> = (0..xs.len())
                    .map(|k| {
                        if k == 0 || k % 7 == 3 {
                            0.0
                        } else {
                            0.2 + 2.0 * g.uniform()
                        }
                    })
                    .collect();
                let lam = 0.5f64.powf(1.0 / 40.0);
                let (cov, fourth, kish) = learn(&xs, lam, &w);
                let tp = two_pass(&xs, lam, &w);
                let tr: f64 = (0..p).map(|i| tp.s[i * p + i]).sum();
                let scale = (tp.f * tr).sqrt();
                worst[0] = worst[0].max(rel(fourth.f(), tp.f));
                for (a, b) in fourth.t().iter().zip(&tp.t) {
                    worst[1] = worst[1].max((a - b).abs() / scale);
                }
                worst[2] = worst[2].max(rel(kish.unwrap(), tp.kish));
                // The co-moments the intensity reads, for scale.
                let s = packed(&tp.s, p);
                for (a, b) in cov.comoments().packed().iter().zip(&s) {
                    assert!((a - b).abs() <= 1e-10 * tr, "{a} {b}");
                }
            }
        }
    }
    assert!(worst[0] < 5e-13, "F {}", worst[0]);
    assert!(worst[1] < 3e-12, "T {}", worst[1]);
    assert!(worst[2] < 4e-14, "Kish {}", worst[2]);
}

/// A row of weight 0 leaves the fourth moments to the bit, and so does the
/// first row (one row has no spread: both are 0 after it).
#[test]
fn a_zero_weight_row_moves_nothing_and_one_row_has_no_spread() {
    let xs = rows(4, 30, 4, 5.0);
    let lam = 0.9;
    let mut cov = EwCov::new(4);
    let mut fourth = Fourth::new(4);
    let mut cu = Vec::new();
    for (r, x) in xs.iter().enumerate() {
        for w in [1.0, 0.0] {
            let before = fourth.clone();
            if let Some((a, b)) = cov.mixing(lam, w) {
                let d: Vec<f64> = (0..4).map(|i| cov.deviation(i, x[i])).collect();
                fourth.learn(cov.comoments().packed(), &d, a, b, &mut cu);
            }
            cov.update(x, lam, w);
            if w == 0.0 {
                assert_eq!(fourth, before, "row {r}");
            }
            if r == 0 && w == 1.0 {
                assert_eq!(fourth.f(), 0.0);
                assert!(fourth.t().iter().all(|v| *v == 0.0));
            }
        }
    }
    assert!(fourth.f() > 0.0);
    // A zero-weight first row: no step at all.
    let cov = EwCov::new(3);
    assert_eq!(cov.mixing(lam, 0.0), None);
}

/// At unit weights and no decay both intensities are scikit-learn's, whose
/// arithmetic `ledoit_wolf_shrinkage` and `_oas` are written out here from
/// its source (scikit-learn 1.9.1, `sklearn/covariance/_shrunk_covariance.py`):
/// `emp_cov = Xcᵀ Xc / n`, `μ = tr / p`, `β = (Σ_k |x_k|⁴ / n − ‖S‖²) / (p n)`,
/// `δ = (‖S‖² − 2 μ tr + p μ²) / p`, `min(β, δ) / δ`; and OAS's `α =
/// mean(S²)`. The paper's definitions agree. Bound 1e-13 absolute: the
/// worst measured here is 1.0e-15 (two orders of summation of the same
/// sums), and the bound is a hundred times it.
#[test]
fn unit_weights_give_scikit_learns_intensities() {
    for seed in 5..=8 {
        for (p, n) in [(2, 40), (5, 12), (5, 200), (20, 30), (20, 400)] {
            let xs = rows(seed, n, p, 3.0);
            let w = vec![1.0; n];
            let (cov, fourth, kish) = learn(&xs, 1.0, &w);
            assert!((kish.unwrap() - n as f64).abs() < 1e-9);
            let c = cov.comoments().packed();
            let (tr, frob2) = trace_and_frobenius(c, p);
            let lw = ledoit_wolf(p, tr, frob2, fourth.f(), kish);
            let oa = oas(p, tr, frob2, kish);
            // scikit-learn's arithmetic, two-pass from the rows.
            let nf = n as f64;
            let pf = p as f64;
            let m: Vec<f64> = (0..p)
                .map(|i| xs.iter().map(|x| x[i]).sum::<f64>() / nf)
                .collect();
            let xc: Vec<Vec<f64>> = xs
                .iter()
                .map(|x| x.iter().zip(&m).map(|(a, b)| a - b).collect())
                .collect();
            let mut emp = vec![0.0; p * p];
            for x in &xc {
                for i in 0..p {
                    for j in 0..p {
                        emp[i * p + j] += x[i] * x[j] / nf;
                    }
                }
            }
            let emp_tr: f64 = (0..p).map(|i| emp[i * p + i]).sum();
            let mu = emp_tr / pf;
            let delta_: f64 = emp.iter().map(|v| v * v).sum();
            let beta_: f64 = xc
                .iter()
                .map(|x| {
                    let q: f64 = x.iter().map(|v| v * v).sum();
                    q * q
                })
                .sum();
            let beta = 1.0 / (pf * nf) * (beta_ / nf - delta_);
            let delta = (delta_ - 2.0 * mu * emp_tr + pf * mu * mu) / pf;
            let beta = beta.min(delta);
            let sk_lw = if beta == 0.0 { 0.0 } else { beta / delta };
            // OAS: scikit-learn's form with the paper's `2/p` terms, which
            // its `OAS` drops (the module docs).
            let alpha = delta_ / (pf * pf);
            let num = (1.0 - 2.0 / pf) * alpha + mu * mu;
            let den = (nf + 1.0 - 2.0 / pf) * (alpha - mu * mu / pf);
            let sk_oas = if den == 0.0 {
                1.0
            } else {
                (num / den).min(1.0)
            };
            assert!((lw - sk_lw).abs() < 1e-13, "lw {lw} {sk_lw} p={p} n={n}");
            assert!((oa - sk_oas).abs() < 1e-13, "oas {oa} {sk_oas} p={p} n={n}");
            // And the papers'.
            let tp = two_pass(&xs, 1.0, &w);
            assert!((lw - paper_lw(&tp, p, nf)).abs() < 1e-13);
            assert!((oa - paper_oas(&tp.s, p, nf)).abs() < 1e-13);
            assert!(lw > 0.0 && lw < 1.0 && oa > 0.0 && oa <= 1.0);
        }
    }
}

/// Under decay and unequal weights the intensities are the papers'
/// definitions at Kish's size, written two-pass above. Bound 1e-13
/// absolute, a hundred times the worst measured here (4.2e-16).
#[test]
fn weighted_rows_give_the_papers_intensities_at_kishs_size() {
    for seed in 9..=11 {
        for p in [2, 5, 20] {
            let xs = rows(seed, 250, p, -7.0);
            let mut g = crate::SplitMix64::new(seed);
            let w: Vec<f64> = (0..xs.len()).map(|_| 0.1 + 3.0 * g.uniform()).collect();
            let lam = 0.5f64.powf(1.0 / 25.0);
            let (cov, fourth, kish) = learn(&xs, lam, &w);
            let tp = two_pass(&xs, lam, &w);
            let c = cov.comoments().packed();
            let (tr, frob2) = trace_and_frobenius(c, p);
            let lw = ledoit_wolf(p, tr, frob2, fourth.f(), kish);
            let oa = oas(p, tr, frob2, kish);
            assert!((lw - paper_lw(&tp, p, tp.kish)).abs() < 1e-13, "{lw}");
            assert!((oa - paper_oas(&tp.s, p, tp.kish)).abs() < 1e-13, "{oa}");
        }
    }
}

/// Each side of every threshold of the two intensities.
#[test]
fn every_threshold_is_held_on_both_sides() {
    // p = 1: 0 whatever the moments.
    assert_eq!(ledoit_wolf(1, 2.0, 4.0, 100.0, Some(3.0)), 0.0);
    assert_eq!(oas(1, 2.0, 4.0, Some(3.0)), 0.0);
    // n unknown: NaN, from p = 2.
    assert!(ledoit_wolf(2, 2.0, 3.0, 9.0, None).is_nan());
    assert!(oas(2, 2.0, 3.0, None).is_nan());
    assert!(oas(2, 2.0, 3.0, Some(0.0)).is_nan());
    // S = μI (p = 2, μ = 1: tr 2, ‖S‖² 2): δ = 0, LW 0 and OAS 1.
    assert_eq!(ledoit_wolf(2, 2.0, 2.0, 9.0, Some(10.0)), 0.0);
    assert_eq!(oas(2, 2.0, 2.0, Some(10.0)), 1.0);
    // δ just above 0: p = 2, tr 2, ‖S‖² 2 + 2e-12, δ = 1e-12.
    let frob2 = 2.0 + 2e-12;
    let delta = (frob2 - 2.0) / 2.0;
    // β = (F − ‖S‖²) / (p n) above δ: the clip, s = 1 exactly.
    let f_above = frob2 + 2.0 * 10.0 * (delta * 1.5);
    assert_eq!(ledoit_wolf(2, 2.0, frob2, f_above, Some(10.0)), 1.0);
    // Below δ: the ratio, below 1.
    let f_below = frob2 + 2.0 * 10.0 * (delta * 0.5);
    let s = ledoit_wolf(2, 2.0, frob2, f_below, Some(10.0));
    assert!(s > 0.4 && s < 0.6, "{s}");
    // β at 0 (F = ‖S‖²) and below it by rounding: 0, never negative.
    assert_eq!(ledoit_wolf(2, 2.0, 3.0, 3.0, Some(10.0)), 0.0);
    assert_eq!(ledoit_wolf(2, 2.0, 3.0, 3.0 - 1e-15, Some(10.0)), 0.0);
    // Just above 0: a small positive intensity.
    let s = ledoit_wolf(2, 2.0, 3.0, 3.0 + 1e-9, Some(10.0));
    assert!(s > 0.0 && s < 1e-8, "{s}");
    // OAS's clip at 1: a ratio above 1 (n small, S near μI) and below it.
    // tr 2, ‖S‖² 2.02, p = 2: α = 0.505, μ² = 1, num (1 − 1) α + 1 = 1,
    // den (n + 1 − 1)·0.005.
    assert_eq!(oas(2, 2.0, 2.02, Some(10.0)), 1.0);
    let s = oas(2, 2.0, 2.02, Some(400.0));
    assert!((s - 1.0 / (400.0 * 0.005)).abs() < 1e-12 && s < 1.0, "{s}");
}

#[test]
fn the_shrunk_matrix_is_the_mixture() {
    // [[4, 1, 0], [1, 2, -1], [0, -1, 3]]: μ = 3.
    let c = [4.0, 1.0, 2.0, 0.0, -1.0, 3.0];
    let mut out = [0.0; 6];
    shrink_into(&c, 3, 0.25, TargetKind::Identity, &mut out);
    let want = [
        0.75 * 4.0 + 0.75,
        0.75,
        0.75 * 2.0 + 0.75,
        0.0,
        -0.75,
        0.75 * 3.0 + 0.75,
    ];
    assert_eq!(out, want);
    // Diagonal target keeps diagonal entries untouched and scales off-diagonals by 1 - s.
    shrink_into(&c, 3, 0.25, TargetKind::Diagonal, &mut out);
    assert_eq!(out, [4.0, 0.75, 2.0, 0.0, -0.75, 3.0]);
    let t = [1.0, 0.5, 1.0, 0.0, 0.0, 2.0];
    shrink_into(&c, 3, 0.5, TargetKind::Matrix(&t), &mut out);
    assert_eq!(out, [2.5, 0.75, 1.5, 0.0, -0.5, 2.5]);
    // s = 0 and s = 1 are the moments and the target.
    shrink_into(&c, 3, 0.0, TargetKind::Identity, &mut out);
    assert_eq!(out, c);
    shrink_into(&c, 3, 1.0, TargetKind::Matrix(&t), &mut out);
    assert_eq!(out, t);
    shrink_into(&c, 3, 1.0, TargetKind::Diagonal, &mut out);
    assert_eq!(out, [4.0, 0.0, 2.0, 0.0, 0.0, 3.0]);
    // NaN intensity yields NaN throughout under Diagonal target too.
    shrink_into(&c, 3, f64::NAN, TargetKind::Diagonal, &mut out);
    assert!(out.iter().all(|v| v.is_nan()));
}

#[test]
fn a_fixed_intensity_and_target_are_checked() {
    let ok = |s: Shrinkage, k| s.validate("ew_cov", k);
    for good in [0.0, 0.3, 1.0] {
        assert!(
            ok(
                Shrinkage::Fixed {
                    intensity: good,
                    target: None
                },
                2
            )
            .is_ok()
        );
    }
    for bad in [-1e-12, 1.0 + 1e-12, f64::NAN, f64::INFINITY] {
        let e = ok(
            Shrinkage::Fixed {
                intensity: bad,
                target: None,
            },
            2,
        )
        .unwrap_err();
        assert!(e.contains("at least 0 and at most 1"), "{e}");
    }
    let fixed = |t: Vec<f64>| Shrinkage::Fixed {
        intensity: 0.5,
        target: Some(t),
    };
    // Wrong length.
    let e = ok(fixed(vec![1.0, 0.0]), 2).unwrap_err();
    assert!(e.contains("3 numbers, but it holds 2"), "{e}");
    // Not finite.
    let e = ok(fixed(vec![1.0, f64::NAN, 1.0]), 2).unwrap_err();
    assert!(e.contains("finite"), "{e}");
    // [[1, 2], [2, 1]]: eigenvalues 3 and -1.
    let e = ok(fixed(vec![1.0, 2.0, 1.0]), 2).unwrap_err();
    assert!(e.contains("positive semidefinite"), "{e}");
    // [[1, 1], [1, 1]]: singular, semidefinite, taken; and just past it,
    // [[1, 1 + 1e-9], ...], refused.
    assert!(ok(fixed(vec![1.0, 1.0, 1.0]), 2).is_ok());
    assert!(ok(fixed(vec![1.0, 1.0 + 1e-9, 1.0]), 2).is_err());
    // The estimators take no setting to check.
    assert!(ok(Shrinkage::LedoitWolf, 1).is_ok());
    assert!(ok(Shrinkage::Oas, 3).is_ok());
    assert!(ok(Shrinkage::LedoitWolfDiag, 1).is_ok());
    assert!(ok(Shrinkage::OasDiag, 3).is_ok());
    assert!(ok(Shrinkage::FixedDiag { intensity: 0.4 }, 2).is_ok());
    assert!(ok(Shrinkage::FixedDiag { intensity: 1.5 }, 2).is_err());
}

#[test]
fn the_intensity_reads_what_each_estimator_needs() {
    let c = [4.0, 1.0, 2.0];
    let fixed = Shrinkage::Fixed {
        intensity: 0.3,
        target: None,
    };
    assert_eq!(intensity(&fixed, &c, 2, None, None, None), 0.3);
    assert_eq!(
        intensity(
            &Shrinkage::FixedDiag { intensity: 0.3 },
            &c,
            2,
            None,
            None,
            None
        ),
        0.3
    );
    assert!(intensity(&Shrinkage::LedoitWolf, &c, 2, Some(5.0), None, None).is_nan());
    assert!(intensity(&Shrinkage::LedoitWolfDiag, &c, 2, Some(5.0), None, None).is_nan());
    let (tr, f2) = trace_and_frobenius(&c, 2);
    assert_eq!((tr, f2), (6.0, 16.0 + 4.0 + 2.0));
    assert_eq!(
        intensity(&Shrinkage::Oas, &c, 2, Some(5.0), None, None),
        oas(2, tr, f2, Some(5.0))
    );
    assert_eq!(
        intensity(
            &Shrinkage::LedoitWolf,
            &c,
            2,
            Some(5.0),
            Some((30.0, 0)),
            None
        ),
        ledoit_wolf(2, tr, f2, 30.0, Some(5.0))
    );
    let (q, off_rf2) = corr_off_frobenius(&c, 2);
    assert_eq!(q, 2);
    assert!((off_rf2 - 2.0 * (1.0 / 8.0)).abs() < 1e-15);
    assert_eq!(
        intensity(&Shrinkage::OasDiag, &c, 2, Some(5.0), None, None),
        oas_diag(2, off_rf2, Some(5.0))
    );
    assert!(Shrinkage::LedoitWolf.needs_fourth());
    assert!(Shrinkage::LedoitWolfDiag.needs_fourth());
    assert!(!Shrinkage::Oas.needs_fourth());
    assert!(!Shrinkage::OasDiag.needs_fourth());
    let st = ShrinkState::new(&Shrinkage::LedoitWolf, 3);
    assert!(st.fits(&Shrinkage::LedoitWolf, 3));
    assert!(!st.fits(&Shrinkage::LedoitWolfDiag, 3));
    assert!(!st.fits(&Shrinkage::LedoitWolf, 2));
    assert!(!st.fits(&Shrinkage::Oas, 3));
    let dst = ShrinkState::new(&Shrinkage::LedoitWolfDiag, 3);
    assert!(dst.fits(&Shrinkage::LedoitWolfDiag, 3));
    assert!(!dst.fits(&Shrinkage::LedoitWolf, 3));
    assert!(!dst.fits(&Shrinkage::LedoitWolfDiag, 2));
    assert!(ShrinkState::new(&Shrinkage::Oas, 3).fits(&Shrinkage::Oas, 3));
    assert!(ShrinkState::new(&Shrinkage::OasDiag, 3).fits(&Shrinkage::OasDiag, 3));
}

/// Rows `2^e` times `base`, every one exactly.
fn scaled_rows(base: &[Vec<f64>], e: i64) -> Vec<Vec<f64>> {
    base.iter()
        .map(|r| r.iter().map(|v| crate::sqsum::ldexp(*v, e)).collect())
        .collect()
}

/// The fourth moments at a power of two (review 2026-12-05, THY-14): rows
/// `2^e` times others are the same stream in other units, so every number
/// kept is the other's times an exact power of two and the intensity is the
/// same, to the bit. Both sides of the plain step's bounds: at `2^120`
/// (`|d|²` near `2^240`, `f` near `2^480`) the scale stays 0; at `2^160`
/// (`|d|²` past `2^300`) and `2^260` (fourth powers past the largest
/// double, which left `f` infinite or not a number for good) it moves.
#[test]
fn the_fourth_moments_are_the_same_stream_at_every_scale() {
    let base = rows(5, 80, 3, 2.0);
    let w: Vec<f64> = (0..80).map(|k| 0.5 + 0.25 * (k % 3) as f64).collect();
    let lam = 0.93;
    let (c1, f1, n1) = learn(&base, lam, &w);
    for (e, moved) in [(120, false), (160, true), (260, true)] {
        let (c2, f2, n2) = learn(&scaled_rows(&base, e), lam, &w);
        assert_eq!(f2.s != 0, moved, "2^{e}: scale {}", f2.s);
        let s = i64::from(f2.s);
        assert_eq!(
            f2.f.to_bits(),
            crate::sqsum::ldexp(f1.f, 4 * (e - s)).to_bits(),
            "2^{e}"
        );
        for (a, b) in f2.t.iter().zip(&f1.t) {
            assert_eq!(a.to_bits(), crate::sqsum::ldexp(*b, 3 * (e - s)).to_bits());
        }
        assert_eq!(n1, n2);
        let read = |c: &EwCov, f: &Fourth, n| {
            intensity(
                &Shrinkage::LedoitWolf,
                c.comoments().packed(),
                3,
                n,
                Some(f.scaled()),
                None,
            )
        };
        let (s1, s2) = (read(&c1, &f1, n1), read(&c2, &f2, n2));
        assert!(s1 > 0.0 && s1 < 1.0, "{s1}");
        assert_eq!(s1.to_bits(), s2.to_bits(), "2^{e}");
    }
}

/// Rows past the doubles' fourth powers among ordinary ones: the scale
/// moves for them and comes back to 0 once their share has decayed, and the
/// moments are then the two-pass definition's over the ordinary rows (the
/// large ones' weight `16^-300` times `1e320`, nothing beside them). A
/// state written before the scale was kept, its `f` past the doubles,
/// starts its fourth moments again from the next row, finite.
#[test]
fn a_scale_moved_by_large_rows_comes_back_to_zero() {
    let mut xs = rows(6, 10, 2, 1.0);
    xs.push(vec![1e80, -0.5e80]);
    xs.push(vec![-1e80, 0.5e80]);
    let tail = rows(7, 300, 2, 1.0);
    xs.extend(tail.iter().cloned());
    let lam = 1.0 / 16.0;
    let w = vec![1.0; xs.len()];
    let (_, f, _) = learn(&xs[..13], lam, &w);
    assert!(
        f.s > 0 && f.f.is_finite() && f.f() == f64::INFINITY,
        "{f:?}"
    );
    let (_, f, _) = learn(&xs, lam, &w);
    assert_eq!(f.s, 0);
    let tp = two_pass(&tail, lam, &w[..tail.len()]);
    assert!(rel(f.f, tp.f) < 1e-12, "{} against {}", f.f, tp.f);
    // A state whose `f` left the doubles.
    let mut old = Fourth::new(2);
    old.f = f64::NAN;
    old.t = vec![f64::INFINITY, 1.0];
    let mut cu = Vec::new();
    let c = [1.0, 0.0, 1.0];
    old.learn(&c, &[0.5, -0.5], 0.9, 0.1, &mut cu);
    assert!(old.f.is_finite() && old.t.iter().all(|v| v.is_finite()) && old.s == 0);
}

/// The plain step's bounds are the powers of two it names.
#[test]
fn the_plain_steps_bounds_are_two_to_the_300_and_two_to_the_700() {
    assert_eq!(PLAIN_SQ, crate::sqsum::ldexp(1.0, 300));
    assert_eq!(PLAIN_F, crate::sqsum::ldexp(1.0, 700));
}

/// The plain step is taken where `|d|²`, `tr C` and `f` are each at most
/// their bound, the bound itself included, and writes nothing past it.
#[test]
fn the_plain_step_is_taken_inside_its_bounds_and_only_there() {
    let bound = PLAIN_SQ;
    let at = |dd_root: f64, tr: f64, f: f64| {
        let mut m = Fourth {
            t: vec![0.0],
            f,
            s: 0,
        };
        let before = m.clone();
        let took = m.learn_plain(&[tr], &[dd_root], 0.9, 0.1, &mut Vec::new());
        (took, m == before)
    };
    let edge = crate::sqsum::ldexp(1.0, 150);
    assert_eq!(at(1.0, 1.0, 1.0), (true, false));
    assert_eq!(at(edge, 1.0, 1.0), (true, false), "|d|² at its bound");
    assert_eq!(at(edge.next_up(), 1.0, 1.0), (false, true), "|d|² past it");
    assert_eq!(at(1.0, bound, 1.0), (true, false), "tr C at its bound");
    assert_eq!(at(1.0, bound.next_up(), 1.0), (false, true));
    assert_eq!(at(1.0, 1.0, PLAIN_F), (true, false), "f at its bound");
    assert_eq!(at(1.0, 1.0, PLAIN_F.next_up()), (false, true));
    assert_eq!(at(1.0, f64::NAN, 1.0), (false, true), "a NaN is not inside");
}

/// Moments that are not finite are restarted at 0 from the row, whichever
/// of them is not; the scale moves to where the row and the moments fit.
#[test]
fn the_scaled_step_restarts_moments_that_left_the_doubles_and_moves_the_scale() {
    let learn = |t: f64, f: f64, s: i32| {
        let mut m = Fourth { t: vec![t], f, s };
        m.learn_scaled(&[1.0], &[1.0], 0.9, 0.1, &mut Vec::new());
        m
    };
    // A moment that is not finite, with the other finite: both restart.
    for (t, f) in [(f64::INFINITY, 1.0), (1.0, f64::NAN), (f64::NAN, 1.0)] {
        let m = learn(t, f, 2);
        assert!(
            m.f.is_finite() && m.t.iter().all(|v| v.is_finite()),
            "{t} {f}"
        );
        assert!(m.s <= 2, "{}", m.s);
        // The one row, from 0: `d = 1`, `b = 0.1` at scale 0.
        assert_eq!(m.s, 0);
        // `a (4 u C u + |u|⁴ + 2 |u|² tr C) + b (1 − b)⁴ |d|⁴`, `u = b d`.
        let want = 0.9 * (4.0 * 0.01 + 1e-4 + 2.0 * 0.01) + 0.1 * 0.9f64.powi(4);
        assert!((m.f - want).abs() <= 1e-15, "{} against {want}", m.f);
    }
    // The scale to the fourth moment: `f = 2^760` has exponent 761 by
    // `frexp`, which needs `4 n` more past 700: `n = 16`, held 3 more, so
    // `s = 19`; and to the third: `|t| = 2^600`, exponent 601, needs `3 n`
    // past 525, `n = 26`, so `s = 29`.
    let by_f = learn(0.0, crate::sqsum::ldexp(1.0, 760), 3);
    assert_eq!(by_f.s, 19);
    let by_t = learn(crate::sqsum::ldexp(1.0, 600), 1.0, 3);
    assert_eq!(by_t.s, 29);
}

#[test]
fn diag_fourth_matches_two_pass_and_is_equivariant_across_per_feature_scales() {
    let base = rows(9, 80, 4, 2.0);
    let w: Vec<f64> = (0..80).map(|i| 0.5 + 0.3 * (i % 4) as f64).collect();
    let lam = 0.94;
    let run_diag = |xs: &[Vec<f64>]| {
        let k = xs[0].len();
        let mut cov = EwCov::new(k);
        let mut df = DiagFourth::new(k);
        let mut cu = Vec::new();
        let mut dev = Vec::new();
        for (x, &wi) in xs.iter().zip(&w) {
            if let Some((a, b)) = cov.mixing(lam, wi) {
                dev.clear();
                dev.extend(x.iter().enumerate().map(|(i, &xi)| cov.deviation(i, xi)));
                df.learn(cov.comoments().packed(), &dev, a, b, &mut cu);
            }
            cov.update(x, lam, wi);
        }
        let n = cov.n_kish();
        let s_lw = intensity(
            &Shrinkage::LedoitWolfDiag,
            cov.comoments().packed(),
            k,
            n,
            None,
            Some((df.m(), df.scales())),
        );
        let s_oas = intensity(
            &Shrinkage::OasDiag,
            cov.comoments().packed(),
            k,
            n,
            None,
            None,
        );
        (cov, df, s_lw, s_oas)
    };
    let (c0, df0, lw0, oas0) = run_diag(&base);
    assert!(df0.scales().is_empty());
    assert!(lw0 > 0.0 && lw0 < 1.0, "{lw0}");
    assert!(oas0 > 0.0 && oas0 < 1.0, "{oas0}");

    // Rescale each feature by a wildly different power of two (including 2^260 and 2^-260).
    let exps = [0i64, 260, -260, 40];
    let scaled: Vec<Vec<f64>> = base
        .iter()
        .map(|r| {
            r.iter()
                .zip(exps)
                .map(|(&v, e)| crate::sqsum::ldexp(v, e))
                .collect()
        })
        .collect();
    let (_c1, df1, lw1, oas1) = run_diag(&scaled);
    assert!(!df1.scales().is_empty());
    assert!(df1.has_shape(4));
    assert!((lw1 - lw0).abs() < 1e-13, "{lw0} vs {lw1}");
    assert!((oas1 - oas0).abs() < 1e-13, "{oas0} vs {oas1}");

    // Zero-weight row leaves DiagFourth unchanged to the bit.
    let mut df_zw = df0.clone();
    df_zw.learn(
        c0.comoments().packed(),
        &[1.0, 2.0, 3.0, 4.0],
        1.0,
        0.0,
        &mut Vec::new(),
    );
    assert_eq!(df_zw, df0);

    // Zero-variance feature excluded cleanly without NaN.
    let with_const: Vec<Vec<f64>> = base
        .iter()
        .map(|r| {
            let mut v = r.clone();
            v.push(7.5);
            v
        })
        .collect();
    let (_cc, _dfc, lwc, oasc) = run_diag(&with_const);
    assert!((lwc - lw0).abs() < 1e-13, "{lw0} vs {lwc}");
    assert!((oasc - oas0).abs() < 1e-13, "{oas0} vs {oasc}");
}

/// SHR-01: diagonal-target Ledoit-Wolf and OAS exclude the diagonal entries
/// (which `diag(S)` never shrinks): `LedoitWolfDiag` matches
/// `clamp(sum_{i!=j} (E_w[z_i^2 z_j^2] - r_ij^2) / (n * sum_{i!=j} r_ij^2), 0, 1)`
/// and `OasDiag` matches `min((q(q-1) + sum_{i!=j} r_ij^2) / ((n+1) * sum_{i!=j} r_ij^2), 1)`.
#[test]
fn diag_shrinkage_excludes_diagonal_variance_terms() {
    let xs = rows(19, 100, 5, 2.0);
    let w: Vec<f64> = (0..xs.len()).map(|i| 0.4 + 0.5 * (i % 3) as f64).collect();
    let lam = 0.96;
    let k = xs[0].len();
    let mut cov = EwCov::new(k);
    let mut df = DiagFourth::new(k);
    let mut cu = Vec::new();
    let mut dev = Vec::new();
    for (x, &wi) in xs.iter().zip(&w) {
        if let Some((a, b)) = cov.mixing(lam, wi) {
            dev.clear();
            dev.extend(x.iter().enumerate().map(|(i, &xi)| cov.deviation(i, xi)));
            df.learn(cov.comoments().packed(), &dev, a, b, &mut cu);
        }
        cov.update(x, lam, wi);
    }
    let n = cov.n_kish().unwrap();
    let packed = cov.comoments().packed();
    let sd: Vec<f64> = (0..k).map(|i| packed[row_at(i) + i].sqrt()).collect();
    let m = df.m();
    let mut off_r2 = 0.0;
    let mut off_f = 0.0;
    let mut diag_f = 0.0;
    for i in 0..k {
        let vi = packed[row_at(i) + i];
        diag_f += m[row_at(i) + i] / (vi * vi);
        for j in 0..i {
            let vj = packed[row_at(j) + j];
            let r = packed[row_at(i) + j] / (sd[i] * sd[j]);
            off_r2 += 2.0 * r * r;
            off_f += 2.0 * m[row_at(i) + j] / (vi * vj);
        }
    }
    let want_lw = ((off_f - off_r2) / (n * off_r2)).clamp(0.0, 1.0);
    let old_lw = ((diag_f + off_f - (k as f64 + off_r2)) / (n * off_r2)).clamp(0.0, 1.0);
    let got_lw = intensity(
        &Shrinkage::LedoitWolfDiag,
        packed,
        k,
        Some(n),
        None,
        Some((df.m(), df.scales())),
    );
    assert!(
        (got_lw - want_lw).abs() < 1e-13,
        "LedoitWolfDiag: got {got_lw}, want {want_lw}"
    );
    // Excluding diagonal kurtosis strictly reduces over-shrinkage here.
    assert!(
        got_lw < old_lw - 1e-3,
        "expected lower intensity without diagonal kurtosis: {got_lw} vs {old_lw}"
    );

    let qf = k as f64;
    let want_oas = ((qf * (qf - 1.0) + off_r2) / ((n + 1.0) * off_r2)).min(1.0);
    let got_oas = intensity(&Shrinkage::OasDiag, packed, k, Some(n), None, None);
    assert!(
        (got_oas - want_oas).abs() < 1e-13,
        "OasDiag: got {got_oas}, want {want_oas}"
    );
}

/// A target is read entry by entry from its packed lower rows, and the
/// allowance for rounding is `64 ε` times its largest eigenvalue's size: a
/// relative bound, so beside 1e10 an eigenvalue of -1e-6 is rounding (the
/// bound is -1.4e-4), and beside 1e-10 one of -1e-13 is not (-1.4e-24).
#[test]
fn a_target_is_semidefinite_to_sixty_four_eps_of_its_largest_eigenvalue() {
    // diag(1, -1): the second diagonal entry is the third packed number.
    assert!(!is_psd(&[1.0, 0.0, -1.0], 2));
    assert!(is_psd(&[1e10, 0.0, -1e-6], 2));
    assert!(!is_psd(&[1e-10, 0.0, -1e-13], 2));
}

/// Each of the four estimators reads its size `n` as known only where it is a
/// finite number above 0: at 0, below 0, infinite or NaN it gives NaN, even
/// though the moments would give an intensity.
#[test]
fn every_estimator_wants_a_finite_size_above_zero() {
    type Estimate<'a> = &'a dyn Fn(Option<f64>) -> f64;
    let estimators: [(&str, Estimate<'_>); 4] = [
        ("ledoit_wolf", &|n| ledoit_wolf(2, 2.0, 3.0, 9.0, n)),
        ("oas", &|n| oas(2, 2.0, 3.0, n)),
        ("ledoit_wolf_diag", &|n| ledoit_wolf_diag(2, 0.5, 3.0, n)),
        ("oas_diag", &|n| oas_diag(2, 0.5, n)),
    ];
    for (name, estimate) in estimators {
        assert!(estimate(Some(8.0)).is_finite(), "{name}");
        for n in [0.0, -1.0, f64::INFINITY, f64::NAN] {
            assert!(estimate(Some(n)).is_nan(), "{name} at n = {n}");
        }
        assert!(estimate(None).is_nan(), "{name}");
    }
}

/// Toward `μ I`, `μ` is the mean of the diagonal entries as packed: unequal
/// ones, so that no other read of the lower rows gives the same sum.
#[test]
fn the_identity_target_reads_the_packed_diagonal() {
    let c = [5.0, 1.0, 2.0, 0.0, -1.0, 3.0];
    let mut out = [0.0; 6];
    shrink_into(&c, 3, 0.3, TargetKind::Identity, &mut out);
    let toward = 0.3 * (10.0 / 3.0);
    for (i, at) in [(0, 0), (1, 2), (2, 5)] {
        assert!(
            (out[at] - (0.7 * c[at] + toward)).abs() < 1e-15,
            "{i}: {out:?}"
        );
    }
}

/// Past 64 features, as under: the correlation's off-diagonal square sum is
/// `Σ_{i≠j} r_ij²`, here the two entries of the one correlated pair.
#[test]
fn the_correlation_norm_holds_past_sixty_four_features() {
    let k = 70;
    let mut c = vec![0.0; row_at(k)];
    for i in 0..k {
        c[row_at(i) + i] = 4.0;
    }
    c[row_at(69)] = 2.0;
    let (q, off) = corr_off_frobenius(&c, k);
    assert_eq!(q, k);
    assert!((off - 2.0 * 0.25).abs() < 1e-15, "{off}");
}

/// A feature counts toward `q` only with a finite variance above 0: a zero,
/// negative, infinite or NaN one is not a feature, down to none at all.
#[test]
fn only_a_finite_variance_above_zero_is_a_feature() {
    for v in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert_eq!(corr_off_frobenius(&[v], 1), (0, 0.0), "variance {v}");
    }
    assert_eq!(corr_off_frobenius(&[1.0], 1), (1, 0.0));
    // [[1, 0, 0.5], [0, v, 0], [0.5, 0, 1]]: two features, r² = 0.25 twice.
    for v in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let (q, off) = corr_off_frobenius(&[1.0, 0.0, v, 0.5, 0.0, 1.0], 3);
        assert_eq!(q, 2, "variance {v}");
        assert!((off - 0.5).abs() < 1e-15, "variance {v}: {off}");
    }
}

/// A `k`-feature covariance with unequal variances and correlated
/// neighbours, and positive fourth cross-moments beside it.
fn moments_of(k: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut s = seed;
    let a: Vec<f64> = (0..k * k).map(|_| lcg_u(&mut s) - 0.5).collect();
    let full: Vec<f64> = (0..k * k)
        .map(|ij| {
            let (i, j) = (ij / k, ij % k);
            (0..k).map(|t| a[i * k + t] * a[j * k + t]).sum::<f64>()
                + if i == j { 0.5 + (i % 3) as f64 } else { 0.0 }
        })
        .collect();
    let m: Vec<f64> = (0..row_at(k)).map(|_| 0.1 + 4.0 * lcg_u(&mut s)).collect();
    (packed(&full, k), m)
}

/// `Σ_{i≠j} r_ij²` and `Σ_{i≠j} m_ij / (C̃_ii C̃_jj)` by their definitions,
/// `r_ij = c_ij / √(c_ii c_jj)` and `C̃_ii = c_ii · 4^(−s_i)`.
fn off_sums(c: &[f64], m: &[f64], s: &[i32], k: usize) -> (f64, f64) {
    let v = |i: usize| c[row_at(i) + i];
    let tilde = |i: usize| v(i) * 4.0_f64.powi(-s.get(i).copied().unwrap_or(0));
    let (mut r2, mut f) = (0.0, 0.0);
    for i in 0..k {
        for j in 0..k {
            if i == j {
                continue;
            }
            let at = row_at(i.max(j)) + i.min(j);
            r2 += c[at] * c[at] / (v(i) * v(j));
            f += m[at] / (tilde(i) * tilde(j));
        }
    }
    (r2, f)
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-12 * want.abs().max(1.0),
        "{what}: {got} vs {want}"
    );
}

/// The fused correlation and fourth-moment sums are their definitions for
/// every number of features, past the lanes' widths and their tails, with
/// and without per-feature exponents, and `√c_ii` is written where asked.
#[test]
fn the_fused_sums_are_their_definitions_at_every_width() {
    for k in 2..=19usize {
        let (c, m) = moments_of(k, 31 + k as u64);
        let exps: Vec<i32> = (0..k).map(|i| (i % 5) as i32 - 2).collect();
        for scales in [&[][..], &exps[..]] {
            let (r2, f) = off_sums(&c, &m, scales, k);
            for want_sd in [false, true] {
                let mut scratch = Vec::new();
                let mut sd = Vec::new();
                let (q, off_r2, off_f, fast) = corr_frob2_and_fourth_in(
                    &c,
                    &m,
                    scales,
                    k,
                    &mut scratch,
                    want_sd.then_some(&mut sd),
                );
                let what = format!("k {k} scales {} sd {want_sd}", scales.len());
                assert_eq!((q, fast), (k, true), "{what}");
                close(off_r2, r2, &what);
                close(off_f, f, &what);
                if want_sd {
                    assert_eq!(sd.len(), k, "{what}");
                    for (i, v) in sd.iter().enumerate() {
                        close(*v, c[row_at(i) + i].sqrt(), &what);
                    }
                }
            }
        }
    }
}

/// The correlation pass reads the same bits at one, two and four lanes (four
/// where the processor has them), each width taking the rows it can: a row of
/// `i` entries below the diagonal has whole lanes of `L` from `i = L`.
#[cfg(target_arch = "x86_64")]
#[test]
fn every_lane_width_reads_the_same_sums_over_the_rows_it_can() {
    let two = pulp::x86::V2::try_new().expect("an x86-64 test machine has SSE4.2");
    // Absent before AVX2 and FMA, where the pass never takes four lanes.
    let four = pulp::x86::V3::try_new();
    for k in [1usize, 2, 3, 4, 5, 6, 8, 9, 12, 17] {
        let (c, m) = moments_of(k, 71 + k as u64);
        let isd: Vec<f64> = (0..k).map(|i| 1.0 / c[row_at(i) + i].sqrt()).collect();
        let ivc: Vec<f64> = isd.iter().map(|v| v * v).collect();
        let (r2, f) = off_sums(&c, &m, &[], k);
        let lanes = || CorrFrobFourthLanes {
            c: &c,
            m: &m,
            inv_sd: &isd,
            inv_vc: &ivc,
            k,
        };
        let mut read = Vec::new();
        for (width, lanes_taken) in [(2, 1usize), (1, 2), (0, 4)] {
            LANE_ROWS.with(|x| x.set([0; 3]));
            let got = match lanes_taken {
                1 => pulp::Simd::vectorize(pulp::Scalar::new(), lanes()),
                2 => pulp::Simd::vectorize(two, lanes()),
                _ => match four {
                    Some(four) => pulp::Simd::vectorize(four, lanes()),
                    None => continue,
                },
            };
            close(2.0 * got.0, r2, &format!("k {k} r² at {lanes_taken}"));
            close(2.0 * got.1, f, &format!("k {k} fourth at {lanes_taken}"));
            let mut want = [0; 3];
            want[width] = k.saturating_sub(lanes_taken);
            assert_eq!(
                LANE_ROWS.with(|x| x.get()),
                want,
                "k {k} at {lanes_taken} lanes"
            );
            read.push((got.0.to_bits(), got.1.to_bits()));
        }
        assert_eq!(read.len(), 2 + usize::from(four.is_some()), "k {k}");
        assert!(read.iter().all(|r| *r == read[0]), "k {k}");
    }
}

/// The decay-factor cache returns `f(d)` for every step, calls `f` only for
/// a step it does not hold, holds the last four distinct finite ones (the
/// oldest goes first), and never holds a step that is not finite. Caches are
/// equal whatever they hold.
#[test]
fn the_step_cache_holds_the_last_four_finite_steps() {
    let calls = std::cell::Cell::new(0usize);
    let mut cache = ExpCache::default();
    let mut get = |d: f64| {
        cache.get_or(d, |d| {
            calls.set(calls.get() + 1);
            // Distinct bits in every byte, so a mix of two slots shows.
            d * 0.7 + d / 3.0
        })
    };
    let f = |d: f64| d * 0.7 + d / 3.0;
    for d in [1.0, 2.0, 3.0, 4.0] {
        assert_eq!(get(d), f(d));
    }
    assert_eq!(calls.get(), 4);
    for d in [4.0, 1.0, 3.0, 2.0, 1.0] {
        assert_eq!(get(d), f(d), "held step {d}");
    }
    assert_eq!(calls.get(), 4);
    // A fifth distinct step replaces the oldest (1), then 6 replaces 2.
    assert_eq!(get(5.0), f(5.0));
    for d in [2.0, 3.0, 4.0, 5.0] {
        assert_eq!(get(d), f(d));
    }
    assert_eq!(calls.get(), 5);
    assert_eq!(get(1.0), f(1.0));
    assert_eq!(calls.get(), 6);
    for d in [3.0, 4.0, 5.0, 1.0] {
        assert_eq!(get(d), f(d));
    }
    assert_eq!(calls.get(), 6);
    // Not finite: read, never held, and nothing is thrown out for it.
    for d in [f64::INFINITY, f64::INFINITY, f64::NAN, f64::NAN] {
        let (got, want) = (get(d), f(d));
        assert_eq!(got.is_nan(), want.is_nan(), "{d}");
        assert!(got.is_nan() || got == want, "{d}: {got} {want}");
    }
    assert_eq!(calls.get(), 10);
    for d in [3.0, 4.0, 5.0, 1.0] {
        assert_eq!(get(d), f(d));
    }
    assert_eq!(calls.get(), 10);
    let mut other = ExpCache::default();
    other.get_or(9.0, |d| d);
    assert!(cache == other);
    assert!(other == ExpCache::default());
}

/// `M_ij = E_w[z_i² z_j²]`, `E_w[z_i z_j²]` for `j ≤ i` and `E_w[z_j z_i²]`
/// for `j < i`, two-pass over the rows about their weighted mean.
fn two_pass_diag(xs: &[Vec<f64>], lam: f64, w: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let tp = two_pass(xs, lam, w);
    let k = xs[0].len();
    let e = |f: &dyn Fn(&[f64]) -> f64| -> f64 {
        tp.z.iter().zip(&tp.omega).map(|(z, om)| om * f(z)).sum()
    };
    let (mut m, mut lo, mut up) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..k {
        for j in 0..=i {
            m.push(e(&|z| z[i] * z[i] * z[j] * z[j]));
            lo.push(e(&|z| z[i] * z[j] * z[j]));
        }
        for j in 0..i {
            up.push(e(&|z| z[j] * z[i] * z[i]));
        }
    }
    (m, lo, up)
}

/// `DiagFourth` after the rows of `xs`, stepped as the model steps it.
fn learn_diag(xs: &[Vec<f64>], lam: f64, w: &[f64]) -> DiagFourth {
    let k = xs[0].len();
    let mut cov = EwCov::new(k);
    let mut df = DiagFourth::new(k);
    let mut scratch = Vec::new();
    for (x, &wi) in xs.iter().zip(w) {
        if let Some((a, b)) = cov.mixing(lam, wi) {
            let d: Vec<f64> = (0..k).map(|i| cov.deviation(i, x[i])).collect();
            df.learn(cov.comoments().packed(), &d, a, b, &mut scratch);
        }
        cov.update(x, lam, wi);
    }
    df
}

/// The per-feature cross-moments are their two-pass definitions at every
/// number of features, past the lanes' widths and their tails; and where
/// features are far out of the plain range, each moment is the plain one
/// times the powers of two its features' exponents name,
/// `z̃_i = (x_i − m_i) · 2^(−s_i)`.
#[test]
fn the_cross_moments_are_their_definitions_at_every_width_and_scale() {
    for k in 1..=13usize {
        let base = rows(41 + k as u64, 40, k, 1.5);
        let w: Vec<f64> = (0..base.len())
            .map(|i| 0.4 + 0.3 * (i % 4) as f64)
            .collect();
        let lam = 0.93;
        let (m, lo, up) = two_pass_diag(&base, lam, &w);
        // Every third feature 2^260 times itself, the next 2^-260.
        let exps: Vec<i64> = (0..k).map(|i| [0, 260, -260][i % 3]).collect();
        let far: Vec<Vec<f64>> = base
            .iter()
            .map(|r| {
                r.iter()
                    .zip(&exps)
                    .map(|(v, e)| crate::sqsum::ldexp(*v, *e))
                    .collect()
            })
            .collect();
        for (xs, far_exps) in [(&base, false), (&far, true)] {
            let df = learn_diag(xs, lam, &w);
            assert!(df.has_shape(k), "k {k}");
            assert_eq!(!df.s.is_empty(), far_exps && k > 1, "k {k}: {:?}", df.s);
            // `z̃_i = z_base_i · 2^(e_i − s_i)`.
            let at = |i: usize| {
                if far_exps {
                    exps[i] - i64::from(df.scale_of(i))
                } else {
                    0
                }
            };
            let scale = 1.0 + base_scale(&base);
            let mut n = 0;
            let mut ns = 0;
            for i in 0..k {
                for j in 0..=i {
                    let want_m = crate::sqsum::ldexp(m[n], 2 * (at(i) + at(j)));
                    let want_lo = crate::sqsum::ldexp(lo[n], at(i) + 2 * at(j));
                    let unit = |p: i64| crate::sqsum::ldexp(scale, p);
                    assert!(
                        (df.m[n] - want_m).abs()
                            <= 1e-9 * want_m.abs().max(unit(2 * (at(i) + at(j)))),
                        "k {k} m {i},{j}: {} vs {want_m}",
                        df.m[n]
                    );
                    assert!(
                        (df.t_lo[n] - want_lo).abs()
                            <= 1e-9 * want_lo.abs().max(unit(at(i) + 2 * at(j))),
                        "k {k} lo {i},{j}: {} vs {want_lo}",
                        df.t_lo[n]
                    );
                    n += 1;
                }
                for j in 0..i {
                    let want = crate::sqsum::ldexp(up[ns], at(j) + 2 * at(i));
                    assert!(
                        (df.t_up[ns] - want).abs()
                            <= 1e-9
                                * want
                                    .abs()
                                    .max(crate::sqsum::ldexp(scale, at(j) + 2 * at(i))),
                        "k {k} up {i},{j}: {} vs {want}",
                        df.t_up[ns]
                    );
                    ns += 1;
                }
            }
        }
    }
}

/// A size for the moments of rows of this spread, for a tolerance.
fn base_scale(xs: &[Vec<f64>]) -> f64 {
    let n = xs.len() as f64;
    xs.iter()
        .map(|r| r.iter().map(|v| v * v).sum::<f64>())
        .sum::<f64>()
        / n
}

/// One scratch buffer serves calls of growing width, and each call takes the
/// path its shape names: inline for 2..=7 features with no exponents and
/// normal variances, the fused SIMD pass from 8, the general one with
/// exponents or at one feature.
#[test]
fn the_fused_sums_reuse_their_scratch_and_take_the_path_for_their_shape() {
    let mut scratch = Vec::new();
    for k in 1..=10usize {
        let (c, m) = moments_of(k, 91 + k as u64);
        for scales in [vec![], vec![1; k]] {
            PASSES.with(|x| x.set([0; 3]));
            let (q, off_r2, off_f, fast) =
                corr_frob2_and_fourth_in(&c, &m, &scales, k, &mut scratch, None);
            assert_eq!(q, k, "k {k}");
            let mut want = [0; 3];
            want[if !scales.is_empty() || k < 2 {
                2
            } else if k < 8 {
                0
            } else {
                1
            }] = 1;
            assert_eq!(PASSES.with(|x| x.get()), want, "k {k} {}", scales.len());
            assert_eq!(fast, k >= 2, "k {k}");
            if k >= 2 {
                let (r2, f) = off_sums(&c, &m, &scales, k);
                close(off_r2, r2, &format!("k {k}"));
                close(off_f, f, &format!("k {k}"));
            }
        }
    }
}

/// A subnormal variance is a variance: the sums are the definitions' through
/// the fused pass where `1/v` is finite (`2^-1023`), and through the checked
/// one where it is not (`2^-1040`), for a pair of correlation 1/2 and fourth
/// cross-moment `3v/4`.
#[test]
fn a_subnormal_variance_keeps_the_sums_definitions() {
    for e in [-1023i64, -1040] {
        let v = crate::sqsum::ldexp(1.0, e);
        let c = [v, 0.5 * v.sqrt(), 1.0];
        let m = [1.0, 0.75 * v, 1.0];
        let (q, r2, f, _) = corr_frob2_and_fourth_in(&c, &m, &[], 2, &mut Vec::new(), None);
        assert_eq!(q, 2, "2^{e}");
        close(r2, 0.5, &format!("r² at 2^{e}"));
        close(f, 1.5, &format!("fourth at 2^{e}"));
    }
}

/// A feature without a finite variance above 0 takes no part in the sums,
/// and each other pair's are its definitions, `C̃_ii = c_ii · 4^(−s_i)`: here
/// features 0 and 2 (variances 1 and 4, correlation 1/2, fourth cross-moment
/// 3), with feature 1 out, at no exponents and at `s = (1, 0, −2)`.
#[test]
fn the_fused_sums_skip_a_feature_without_a_variance() {
    let m = [1.0, 1.0, 1.0, 3.0, 1.0, 1.0];
    for v in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let c = [1.0, 0.0, v, 1.0, 0.0, 4.0];
        for (scales, fourth) in [
            (&[][..], 2.0 * 3.0 / 4.0),
            (&[1, 0, -2][..], 2.0 * 3.0 / (0.25 * 64.0)),
            (&[0, 0, 1][..], 2.0 * 3.0 / 1.0),
        ] {
            let (q, r2, f, fast) =
                corr_frob2_and_fourth_in(&c, &m, scales, 3, &mut Vec::new(), None);
            let what = format!("variance {v}, scales {scales:?}");
            assert_eq!((q, fast), (2, false), "{what}");
            close(r2, 0.5, &what);
            close(f, fourth, &what);
        }
    }
}

/// `DiagFourth`'s plain step is taken where each `|d_i|` is 0 or in
/// `[2^-128, 2^150]`, each `c_ii` 0 or in `[2^-256, 2^300]` and each
/// `m_ii` at most `2^700`, the bounds included, and writes nothing past them.
#[test]
fn the_diag_plain_step_is_taken_inside_its_bounds_and_only_there() {
    let two = |e: i64| crate::sqsum::ldexp(1.0, e);
    assert_eq!(PLAIN_LO_D, two(-128));
    assert_eq!(PLAIN_HI_D, two(150));
    assert_eq!(PLAIN_LO_SQ, two(-256));
    let took = |d: f64, c: f64, m: f64| {
        let mut df = DiagFourth::new(1);
        df.m[0] = m;
        let before = df.clone();
        let took = df.learn_plain(&[c], &[d], 0.9, 0.1, &mut Vec::new());
        // Compared as bytes of the debug form: a NaN moment is unchanged too.
        assert_eq!(
            format!("{df:?}") == format!("{before:?}"),
            !took,
            "d {d}, c {c}, m {m}"
        );
        took
    };
    for d in [1.0, -1.0, 0.0, two(-128), -two(-128), two(150), -two(150)] {
        assert!(took(d, 1.0, 1.0), "d {d}");
    }
    for d in [
        two(-128).next_down(),
        two(150).next_up(),
        -two(150).next_up(),
        f64::INFINITY,
        f64::NAN,
    ] {
        assert!(!took(d, 1.0, 1.0), "d {d}");
    }
    for c in [0.0, two(-256), two(300)] {
        assert!(took(1.0, c, 1.0), "c {c}");
    }
    for c in [two(-256).next_down(), two(300).next_up(), f64::NAN, -1.0] {
        assert!(!took(1.0, c, 1.0), "c {c}");
    }
    assert!(took(1.0, 1.0, two(700)));
    for m in [two(700).next_up(), f64::INFINITY, f64::NAN] {
        assert!(!took(1.0, 1.0, m), "m {m}");
    }
}

/// A row of weight 0 (`a = 1`, `b = 0`) moves neither the moments nor the
/// scale they are kept at, even where a row of weight above 0 would take the
/// scale back to 0.
#[test]
fn a_zero_weight_row_leaves_a_scaled_state_as_it_was() {
    let c = [1.0];
    let mut f = Fourth {
        t: vec![0.25],
        f: 0.5,
        s: 2,
    };
    let before = f.clone();
    f.learn(&c, &[1.0], 1.0, 0.0, &mut Vec::new());
    assert_eq!(f, before);
    let mut df = DiagFourth {
        m: vec![0.5],
        t_lo: vec![0.25],
        t_up: vec![],
        s: vec![3],
    };
    let before = df.clone();
    df.learn(&c, &[1.0], 1.0, 0.0, &mut Vec::new());
    assert_eq!(df, before);
}

/// A restored `DiagFourth` fits `k` features only with all three triangles of
/// their sizes, and exponents either absent or one per feature, each within
/// ±1200.
#[test]
fn a_diag_fourth_of_the_wrong_shape_does_not_fit() {
    let good = DiagFourth::new(3);
    assert!(good.has_shape(3));
    assert!(!good.has_shape(2) && !good.has_shape(4));
    let with = |edit: fn(&mut DiagFourth)| {
        let mut d = DiagFourth::new(3);
        edit(&mut d);
        d.has_shape(3)
    };
    assert!(!with(|d| d.m.push(0.0)), "m");
    assert!(!with(|d| d.t_lo.push(0.0)), "t_lo");
    assert!(!with(|d| d.t_up.push(0.0)), "t_up");
    assert!(!with(|d| d.s = vec![0, 0]), "too few exponents");
    assert!(!with(|d| d.s = vec![0; 4]), "too many exponents");
    assert!(with(|d| d.s = vec![-1200, 0, 1200]), "bounds");
    assert!(!with(|d| d.s = vec![-1201, 0, 0]), "below");
    assert!(!with(|d| d.s = vec![0, 1201, 0]), "above");
}

/// A restored `ShrinkState` fits only where each accumulator it holds is of
/// the shape.
#[test]
fn a_shrink_state_holding_a_wrong_shape_does_not_fit() {
    let mut st = ShrinkState::new(&Shrinkage::LedoitWolf, 3);
    st.fourth = Some(Fourth::new(2));
    assert!(!st.fits(&Shrinkage::LedoitWolf, 3));
    let mut st = ShrinkState::new(&Shrinkage::LedoitWolfDiag, 3);
    st.diag_fourth = Some(DiagFourth::new(2));
    assert!(!st.fits(&Shrinkage::LedoitWolfDiag, 3));
}

/// The scale a `Fourth` is kept at is in `0..=1200` and its length the
/// features'.
#[test]
fn a_fourth_of_the_wrong_shape_does_not_fit() {
    let at = |s: i32| Fourth {
        t: vec![0.0; 2],
        f: 0.0,
        s,
    };
    assert!(at(0).has_shape(2) && at(1200).has_shape(2));
    assert!(!at(-1).has_shape(2) && !at(1201).has_shape(2));
    assert!(!at(0).has_shape(3) && !at(0).has_shape(1));
}

/// One scratch buffer serves `DiagFourth` updates of growing width, each
/// taking the inline triangle to 5 features and the fused one from 6, with the
/// moments of one row from none: `b (1 − b)⁴ d_i² d_j²`.
#[test]
fn the_diag_update_reuses_its_scratch_and_takes_the_path_for_its_width() {
    let mut scratch = Vec::new();
    let (a, b) = (0.75, 0.25);
    for k in 1..=9usize {
        let c = vec![0.0; row_at(k)];
        let d: Vec<f64> = (0..k).map(|i| 1.0 + i as f64 * 0.5).collect();
        let mut df = DiagFourth::new(k);
        DIAG_PASSES.with(|x| x.set([0; 2]));
        df.learn(&c, &d, a, b, &mut scratch);
        assert_eq!(
            DIAG_PASSES.with(|x| x.get()),
            if k < 6 { [1, 0] } else { [0, 1] },
            "k {k}"
        );
        let (ni, mut n) = (b * (1.0f64 - b).powi(4), 0);
        for i in 0..k {
            for j in 0..=i {
                let ui = b * d[i];
                let uj = b * d[j];
                // From zero moments and co-moments: `a (u_i² u_j²) + b (1−b)⁴ d²d²`.
                let want = a * ui * ui * uj * uj + ni * d[i] * d[i] * d[j] * d[j];
                assert!(
                    (df.m[n] - want).abs() <= 1e-14 * want,
                    "k {k} {i},{j}: {} vs {want}",
                    df.m[n]
                );
                n += 1;
            }
        }
    }
}

/// A row whose weight is too small beside the total to move `a` off 1 is
/// still learned.
#[test]
fn a_row_too_light_to_move_a_off_one_is_learned() {
    let mut df = DiagFourth::new(1);
    df.learn(&[0.0], &[1.0], 1.0, 1e-20, &mut Vec::new());
    assert!((df.m[0] - 1e-20).abs() <= 1e-32, "{}", df.m[0]);
}

/// The exponent a feature is kept at after a row: the least that holds `|d|`
/// to `2^128`, `c` to `2^256`, `m` to `2^700` and `|t|` to `2^525` where any
/// of them passes it; below 0 only where `d` and `√c` are both under
/// `2^-128`, then the least that holds them to 1; 0 otherwise. Each
/// threshold on both sides.
#[test]
fn the_diag_exponent_is_the_least_that_holds_the_row_and_the_moments() {
    let two = |e: i64| crate::sqsum::ldexp(1.0, e);
    let after = |d: f64, c: f64, m: f64, t: f64, held: i32| {
        let mut df = DiagFourth {
            m: vec![m],
            t_lo: vec![t],
            t_up: vec![],
            s: if held == 0 { vec![] } else { vec![held] },
        };
        df.learn_scaled(&[c], &[d], 0.9, 0.1, &mut Vec::new());
        df.scale_of(0)
    };
    // `|d|`: `2^127` is under `2^128`, `2^128` is past it by `frexp`'s bit.
    assert_eq!(after(two(127), 1.0, 0.0, 0.0, 0), 0);
    assert_eq!(after(two(128), 1.0, 0.0, 0.0, 0), 1);
    assert_eq!(after(two(200), 1.0, 0.0, 0.0, 0), 73);
    // `c`: 2^255 holds, 2^256 is past it by `frexp`'s bit, 2^400 needs 73
    // doublings of 4.
    assert_eq!(after(1.0, two(255), 0.0, 0.0, 0), 0);
    assert_eq!(after(1.0, two(256), 0.0, 0.0, 0), 1);
    // `m` and `t` the same way at 2^700 and 2^525.
    assert_eq!(after(1.0, 1.0, two(699), 0.0, 0), 0);
    assert_eq!(after(1.0, 1.0, two(700), 0.0, 0), 1);
    assert_eq!(after(1.0, 1.0, 0.0, two(524), 0), 0);
    assert_eq!(after(1.0, 1.0, 0.0, two(525), 0), 1);
    assert_eq!(after(1.0, two(400), 0.0, 0.0, 0), 73);
    // `m` and `t`, at the held exponent: 2^800 needs 26 more, 2^600 too.
    assert_eq!(after(1.0, 1.0, two(800), 0.0, 5), 31);
    assert_eq!(after(1.0, 1.0, 0.0, two(600), 5), 31);
    assert_eq!(after(1.0, 1.0, 0.0, -two(600), 5), 31);
    // Small: 0 down to where `d` and `√c` are both under 2^-128.
    assert_eq!(after(two(-100), two(-200), 0.0, 0.0, 3), 0);
    assert_eq!(after(two(-200), two(-400), 0.0, 0.0, 0), -199);
    assert_eq!(after(two(-129), two(-300), 0.0, 0.0, 0), 0);
    assert_eq!(after(two(-130), two(-300), 0.0, 0.0, 0), -129);
    // Neither a zero `d` nor a zero `c` takes a part.
    assert_eq!(after(0.0, two(-400), 0.0, 0.0, 0), -199);
    assert_eq!(after(two(-200), 0.0, 0.0, 0.0, 0), -199);
    assert_eq!(after(0.0, 0.0, 0.0, 0.0, 7), 0);
    // Below 0 the moments bound how far: `m` to `2^700` and no further,
    // `16^174 = 2^696` for a moment of 1, `16^24 = 2^96` for one of `2^600`.
    assert_eq!(after(0.0, 0.0, 1.0, 0.0, 0), -174);
    assert_eq!(after(two(-200), two(-400), two(600), 0.0, 0), -24);

    // Held within ±1200.
    assert_eq!(after(1.0, 1.0, two(1000), 0.0, 1190), 1200);
}

/// Moments kept at one exponent or another are the same moments: the row
/// moves both to the same exponent and the same stored numbers, to the bit,
/// whichever it started from.
#[test]
fn a_row_moves_moments_held_at_any_exponent_to_the_same_bits() {
    let k = 3;
    let held = [3i64, -2, 5];
    let mut s = 8u64;
    let mut draw = || lcg_u(&mut s) - 0.4;
    let m: Vec<f64> = (0..row_at(k)).map(|_| draw()).collect();
    let lo: Vec<f64> = (0..row_at(k)).map(|_| draw()).collect();
    let up: Vec<f64> = (0..strict_row_at(k)).map(|_| draw()).collect();
    let at_zero = DiagFourth {
        m: m.clone(),
        t_lo: lo.clone(),
        t_up: up.clone(),
        s: vec![],
    };
    let shift = |x: f64, e: i64| crate::sqsum::ldexp(x, -e);
    let mut elsewhere = DiagFourth {
        m,
        t_lo: lo,
        t_up: up,
        s: held.iter().map(|&h| h as i32).collect(),
    };
    for i in 0..k {
        for j in 0..=i {
            let at = row_at(i) + j;
            elsewhere.m[at] = shift(elsewhere.m[at], 2 * (held[i] + held[j]));
            elsewhere.t_lo[at] = shift(elsewhere.t_lo[at], held[i] + 2 * held[j]);
        }
        for j in 0..i {
            let at = strict_row_at(i) + j;
            elsewhere.t_up[at] = shift(elsewhere.t_up[at], held[j] + 2 * held[i]);
        }
    }
    // A row whose second feature needs an exponent of its own.
    let c = [1.0, 0.2, 2.0, 0.1, 0.3, 1.5];
    let d = [0.5, crate::sqsum::ldexp(1.0, 200), -0.7];
    let mut a = at_zero;
    a.learn_scaled(&c, &d, 0.9, 0.1, &mut Vec::new());
    elsewhere.learn_scaled(&c, &d, 0.9, 0.1, &mut Vec::new());
    assert_eq!(a.s, elsewhere.s);
    assert_eq!(a.s, vec![0, 73, 0]);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.m), bits(&elsewhere.m));
    assert_eq!(bits(&a.t_lo), bits(&elsewhere.t_lo));
    assert_eq!(bits(&a.t_up), bits(&elsewhere.t_up));
}

/// Cross-moments that left the doubles restart from 0 at this row, whichever
/// of the three triangles it was, with the others finite.
#[test]
fn any_cross_moment_that_left_the_doubles_restarts_them_all() {
    for bad in [f64::INFINITY, f64::NAN] {
        for which in 0..3 {
            let mut df = DiagFourth::new(2);
            df.m.copy_from_slice(&[1.0, 2.0, 3.0]);
            df.t_lo.copy_from_slice(&[0.5, 0.25, 0.125]);
            df.t_up[0] = 0.75;
            match which {
                0 => df.m[1] = bad,
                1 => df.t_lo[1] = bad,
                _ => df.t_up[0] = bad,
            }
            df.learn_scaled(&[1.0, 0.0, 1.0], &[1.0, 1.0], 0.9, 0.1, &mut Vec::new());
            let mut fresh = DiagFourth::new(2);
            fresh.learn_scaled(&[1.0, 0.0, 1.0], &[1.0, 1.0], 0.9, 0.1, &mut Vec::new());
            assert_eq!(df, fresh, "{which} {bad}");
        }
    }
}

/// The diagonal target's intensity is 0 at one feature whatever the size,
/// NaN where the size is not a finite number above 0 or the fourth moments
/// are missing, and both reads of it agree, the second saying whether `√c_ii`
/// was written.
#[test]
fn the_diagonal_intensities_guard_their_width_and_size() {
    let diag = Shrinkage::LedoitWolfDiag;
    let oas = Shrinkage::OasDiag;
    for n in [None, Some(0.0), Some(-1.0), Some(f64::INFINITY)] {
        assert_eq!(intensity(&diag, &[1.0], 1, n, None, None), 0.0);
        assert_eq!(intensity(&oas, &[1.0], 1, n, None, None), 0.0);
        let mut sc = Vec::new();
        assert_eq!(
            intensity_in(&diag, &[1.0], 1, n, None, None, &mut sc, None),
            (0.0, false)
        );
    }
    let c = [1.0, 0.5, 1.0];
    let m = [1.0, 0.6, 1.0];
    let s: &[i32] = &[];
    for n in [
        None,
        Some(0.0),
        Some(-1.0),
        Some(f64::INFINITY),
        Some(f64::NAN),
    ] {
        assert!(
            intensity(&diag, &c, 2, n, None, Some((&m, s))).is_nan(),
            "{n:?}"
        );
        assert!(intensity(&oas, &c, 2, n, None, None).is_nan(), "{n:?}");
        let mut sc = Vec::new();
        let (v, ready) = intensity_in(&diag, &c, 2, n, None, Some((&m, s)), &mut sc, None);
        assert!(v.is_nan() && !ready, "{n:?}");
    }
    assert!(intensity(&diag, &c, 2, Some(5.0), None, None).is_nan());
    let mut sc = Vec::new();
    let (v, ready) = intensity_in(&diag, &c, 2, Some(5.0), None, None, &mut sc, None);
    assert!(v.is_nan() && !ready);
    // The same intensity either way, `√c_ii` written where asked.
    let want = intensity(&diag, &c, 2, Some(5.0), None, Some((&m, s)));
    let mut sd = Vec::new();
    let (v, ready) = intensity_in(
        &diag,
        &c,
        2,
        Some(5.0),
        None,
        Some((&m, s)),
        &mut sc,
        Some(&mut sd),
    );
    assert_eq!((v, ready), (want, true));
    assert_eq!(sd, vec![1.0, 1.0]);
    // Elsewhere `intensity_in` is `intensity`, with nothing written.
    let oas_in = intensity_in(&oas, &c, 2, Some(5.0), None, None, &mut sc, None);
    assert_eq!(
        oas_in,
        (intensity(&oas, &c, 2, Some(5.0), None, None), false)
    );
}

/// Which accumulator a state holds follows its shrinkage, and `learn` steps
/// it; a state holding neither tracks nothing.
#[test]
fn a_state_steps_whichever_accumulator_it_holds() {
    let c = [1.0, 0.5, 2.0];
    for (shrink, tracks) in [
        (Shrinkage::LedoitWolf, true),
        (Shrinkage::LedoitWolfDiag, true),
        (Shrinkage::Oas, false),
        (Shrinkage::OasDiag, false),
    ] {
        let mut st = ShrinkState::new(&shrink, 2);
        assert_eq!(st.tracks_fourth(), tracks, "{shrink:?}");
        let before = st.clone();
        st.learn(&c, &[1.0, -1.0], 0.9, 0.1, &mut Vec::new());
        assert_eq!(st != before, tracks, "{shrink:?}");
    }
}

/// With one feature of positive variance there is nothing off the diagonal,
/// so the intensity is 0 at a known size and NaN at one that is not a finite
/// number above 0.
#[test]
fn a_size_that_is_not_known_gives_no_diagonal_intensity_even_with_one_feature() {
    let c = [1.0, 0.0, 0.0];
    let m = [1.0, 0.0, 0.0];
    let s: &[i32] = &[];
    let read = |shrink: &Shrinkage, n| intensity(shrink, &c, 2, n, None, Some((&m, s)));
    for shrink in [Shrinkage::OasDiag, Shrinkage::LedoitWolfDiag] {
        assert_eq!(read(&shrink, Some(4.0)), 0.0, "{shrink:?}");
        for n in [
            None,
            Some(0.0),
            Some(-1.0),
            Some(f64::INFINITY),
            Some(f64::NAN),
        ] {
            assert!(read(&shrink, n).is_nan(), "{shrink:?} {n:?}");
        }
    }
}

/// A state reads back the size and the accumulators it holds.
#[test]
fn a_state_reads_back_what_it_holds() {
    let mut st = ShrinkState::new(&Shrinkage::LedoitWolf, 2);
    assert_eq!(st.kish(), None);
    assert_eq!(st.fourth(), Some(&Fourth::new(2)));
    assert_eq!(st.diag_fourth(), None);
    st.kish = Some(7.5);
    assert_eq!(st.kish(), Some(7.5));
    let st = ShrinkState::new(&Shrinkage::LedoitWolfDiag, 2);
    assert_eq!(st.fourth(), None);
    assert_eq!(st.diag_fourth(), Some(&DiagFourth::new(2)));
}
