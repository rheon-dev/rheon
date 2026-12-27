//! `ew_class` with shrinkage (docs/PLAN.md task 511): each class's
//! covariance shrunk at its own intensity before the ridge, the `tied`
//! shape pooling the shrunk matrices, against a from-scratch definition.

use super::*;
use crate::Shrinkage;

fn cfg(k: usize, nc: usize, covariance: Covariance, sh: Option<Shrinkage>) -> EwClassCfg {
    EwClassCfg {
        n_features: k,
        n_classes: nc,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        covariance,
        precision_prior: 1e-3,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: sh,
    }
}

/// `n` labelled rows, three classes about three centres, correlated
/// features.
fn rows(n: usize, k: usize, seed: u64) -> Vec<(Vec<f64>, usize)> {
    let mut g = crate::SplitMix64::new(seed);
    (0..n)
        .map(|r| {
            let c = r % 3;
            let z: Vec<f64> = (0..k).map(|_| g.uniform() * 2.0 - 1.0).collect();
            let x = (0..k)
                .map(|i| c as f64 * (1.0 + i as f64) * 0.7 + z[i] + 0.5 * z[(i + 1) % k])
                .collect();
            (x, c)
        })
        .collect()
}

/// The posteriors by definition: per class the biased covariance of its
/// rows, shrunk at the estimator's intensity on those rows (under `tied` the
/// classes' covariances pooled by the priors first and the pooled matrix
/// shrunk once, at the pooled rows' size), the ridge `prior · s_c` added
/// (`s_c` the class's scale, `1/n_c` at unit weights and no decay); then the
/// predictive densities through `crate::oracle`'s LU and a softmax.
fn definition(
    seen: &[(Vec<f64>, usize)],
    x: &[f64],
    k: usize,
    nc: usize,
    covariance: Covariance,
    sh: &Shrinkage,
    prior: f64,
) -> Vec<f64> {
    let intensity = |s: &[f64], f: f64, n: f64| {
        let tr: f64 = (0..k).map(|i| s[i * k + i]).sum();
        let frob2: f64 = s.iter().map(|v| v * v).sum();
        let sc = match sh {
            Shrinkage::LedoitWolf => crate::shrink::ledoit_wolf(k, tr, frob2, f, Some(n)),
            Shrinkage::Oas => crate::shrink::oas(k, tr, frob2, Some(n)),
            Shrinkage::Fixed { intensity, .. } | Shrinkage::FixedDiag { intensity } => *intensity,
            Shrinkage::LedoitWolfDiag | Shrinkage::OasDiag => unreachable!(),
        };
        let mut shrunk: Vec<f64> = s.iter().map(|v| (1.0 - sc) * v).collect();
        for i in 0..k {
            shrunk[i * k + i] += sc * tr / k as f64;
        }
        shrunk
    };
    let (mut raw, mut fourths, mut means, mut counts) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for c in 0..nc {
        let xs: Vec<&Vec<f64>> = seen
            .iter()
            .filter(|(_, l)| *l == c)
            .map(|(x, _)| x)
            .collect();
        let n = xs.len() as f64;
        let m: Vec<f64> = (0..k)
            .map(|i| xs.iter().map(|x| x[i]).sum::<f64>() / n)
            .collect();
        let mut s = vec![0.0; k * k];
        let mut f = 0.0;
        for x in &xs {
            let z: Vec<f64> = x.iter().zip(&m).map(|(a, b)| a - b).collect();
            let zz: f64 = z.iter().map(|v| v * v).sum();
            f += zz * zz / n;
            for i in 0..k {
                for j in 0..k {
                    s[i * k + j] += z[i] * z[j] / n;
                }
            }
        }
        raw.push(s);
        fourths.push(f);
        means.push(m);
        counts.push(n);
    }
    let total: f64 = counts.iter().sum();
    // `full`: each class shrunk at its own size; `tied`: the pooled
    // co-moments shrunk once at the pooled size (here `Σ n_c`) and the pooled
    // fourth moment (review 584, M11-3); each with its ridge `prior / n_c`.
    let mats: Vec<Vec<f64>> = (0..nc)
        .map(|c| {
            let mut m = intensity(&raw[c], fourths[c], counts[c]);
            for i in 0..k {
                m[i * k + i] += prior / counts[c];
            }
            m
        })
        .collect();
    let pooled: Vec<f64> = {
        let s: Vec<f64> = (0..k * k)
            .map(|ij| (0..nc).map(|c| counts[c] / total * raw[c][ij]).sum())
            .collect();
        let f: f64 = (0..nc).map(|c| counts[c] / total * fourths[c]).sum();
        let mut m = intensity(&s, f, total);
        for n_c in &counts {
            for i in 0..k {
                m[i * k + i] += n_c / total * prior / n_c;
            }
        }
        m
    };
    // The predictive density's prior: `k + 1` effective rows (`ν₀ = 2k + 2`)
    // of the debiased pooled matrix under `full`, and `k + 2` (`ν₀ = k + 2`)
    // under `tied`, taken toward its diagonal.
    let tied = matches!(covariance, Covariance::Shared);
    let h = if tied { k as f64 + 2.0 } else { k as f64 + 1.0 };
    let debias = if tied {
        1.0
    } else {
        total / (total - nc as f64).max(1.0)
    };
    let base: Vec<f64> = (0..k * k)
        .map(|ij| {
            let diagonal = ij / k == ij % k;
            let ridge = if diagonal {
                nc as f64 * prior / total
            } else {
                0.0
            };
            let raw = (0..nc)
                .map(|c| counts[c] / total * (raw[c][ij] * debias))
                .sum::<f64>()
                + ridge;
            let v = if tied { pooled[ij] } else { raw };
            if diagonal { v } else { v * total / (total + h) }
        })
        .collect();
    let ell: Vec<f64> = (0..nc)
        .map(|c| {
            let n = counts[c];
            // The class's mean variance over the pool's, neither shrunk.
            let size: f64 = (0..k)
                .map(|i| {
                    let at = i * k + i;
                    let v: f64 = (0..nc).map(|c| counts[c] / total * raw[c][at]).sum();
                    raw[c][at] / v / k as f64
                })
                .sum();
            let tau = super::predictive_tests::size_by_halving(n, size);
            let nu = if tied {
                (total - nc as f64 + 3.0).max(3.0)
            } else {
                (n + k as f64 + 2.0).max(k as f64 + 3.0)
            };
            let s = (1.0 + 1.0 / n) / nu;
            let a: Vec<f64> = (0..k * k)
                .map(|ij| match tied {
                    true => (total + h) * base[ij] * s,
                    false => (n * mats[c][ij] + h * tau * base[ij]) * s,
                })
                .collect();
            let d: Vec<f64> = (0..k).map(|i| x[i] - means[c][i]).collect();
            let share = (n + 1.0 / nc as f64) / (total + 1.0);
            share.ln() + super::predictive_tests::log_t(&d, &a, nu)
        })
        .collect();
    let top = ell.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = ell.iter().map(|l| (l - top).exp()).sum();
    ell.iter().map(|l| (l - top).exp() / z).collect()
}

/// Each estimator, in the `full` and `tied` shapes, against the
/// definition. Measured, the posteriors agree to 3.1e-15 at worst (the
/// `full` shape under Ledoit and Wolf's); the bound is about fifteen times
/// that, the definition's LU against the model's Cholesky.
#[test]
fn full_shrinks_each_class_and_tied_the_pooled_matrix() {
    let (k, nc) = (4, 3);
    let data = rows(150, k, 7);
    let fixed = Shrinkage::Fixed {
        intensity: 0.4,
        target: None,
    };
    for covariance in [Covariance::Full, Covariance::Shared] {
        for sh in [Shrinkage::LedoitWolf, Shrinkage::Oas, fixed.clone()] {
            let mut m = EwClass::new(cfg(k, nc, covariance, Some(sh.clone()))).unwrap();
            let mut worst = 0.0_f64;
            for (r, (x, c)) in data.iter().enumerate() {
                let out = m.step(x, &[Some(*c as f64)], 1.0, 1.0).pred;
                if r >= 3 * 5 {
                    let want = definition(&data[..r], x, k, nc, covariance, &sh, 1e-3);
                    for (a, b) in out[1..].iter().zip(&want) {
                        worst = worst.max((a - b).abs());
                    }
                }
            }
            assert!(worst < 5e-14, "{covariance:?} {sh:?}: {worst}");
        }
    }
}

/// A class that does not learn a row keeps its intensity and its factor:
/// the `full` shape's cache, emptied before every row, gives every output
/// to the bit, under decay and rows of weight 0.
#[test]
fn a_class_that_learns_nothing_keeps_its_factor() {
    let (k, nc) = (3, 3);
    for sh in [Shrinkage::LedoitWolf, Shrinkage::Oas] {
        let mut c = cfg(k, nc, Covariance::Full, Some(sh));
        c.decay = Decay::Halflife(9.0);
        let mut m = EwClass::new(c).unwrap();
        for (r, (x, l)) in rows(200, k, 8).iter().enumerate() {
            let mut cold = m.clone();
            cold.factors = Factors::default();
            let w = if r % 7 == 3 { 0.0 } else { 1.0 };
            let y = [Some(*l as f64)];
            let a = m.step(x, &y, 1.0 + (r % 3) as f64, w);
            let b = cold.step(x, &y, 1.0 + (r % 3) as f64, w);
            let bits = |v: &[f64]| v.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&a.pred), bits(&b.pred), "row {r}");
        }
    }
}

#[test]
fn the_state_goes_on_to_the_bit() {
    let (k, nc) = (3, 3);
    for covariance in [Covariance::Full, Covariance::Shared] {
        let mut a = EwClass::new(cfg(k, nc, covariance, Some(Shrinkage::LedoitWolf))).unwrap();
        let data = rows(90, k, 9);
        for (x, c) in &data[..45] {
            a.step(x, &[Some(*c as f64)], 1.0, 1.0);
        }
        let bytes = rmp_serde::to_vec_named(&a.state()).unwrap();
        let mut b = EwClass::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
        for (x, c) in &data[45..] {
            let p = a.step(x, &[Some(*c as f64)], 1.0, 1.0).pred;
            let q = b.step(x, &[Some(*c as f64)], 1.0, 1.0).pred;
            assert_eq!(
                p.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                q.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn shrinkage_is_refused_where_there_is_no_matrix() {
    let e = EwClass::new(cfg(2, 2, Covariance::Diagonal, Some(Shrinkage::Oas))).unwrap_err();
    assert!(e.contains("covariance_type \"full\" or \"tied\""), "{e}");
    let mut c = cfg(2, 2, Covariance::Full, Some(Shrinkage::LedoitWolf));
    c.window = Some(10.0);
    assert!(
        EwClass::new(c)
            .unwrap_err()
            .contains("window_size and shrinkage")
    );
    // A state whose shrinkage parts do not fit is refused.
    let m = EwClass::new(cfg(2, 2, Covariance::Full, Some(Shrinkage::Oas))).unwrap();
    let mut s = m.state();
    if let ModelState::EwClass(b) = &mut s.model {
        b.shrink.as_mut().unwrap().pop();
    }
    assert!(EwClass::restore(&s).is_err());
}

/// The pooled fourth moment is each class's, taken to the largest power of
/// two any class keeps them at: a class whose spread is `1e50` (its fourth
/// moment kept at a power of two of its own) beside classes of unit spread
/// has the unit ones' weigh nothing, and the pooled matrix is shrunk at the
/// intensity the plain sum of the fourth moments gives, which is held in
/// doubles here (`1e200`).
#[test]
fn the_pooled_fourth_moment_is_taken_at_the_largest_scale() {
    let (k, nc) = (2, 3);
    let mut m = EwClass::new(cfg(k, nc, Covariance::Shared, Some(Shrinkage::LedoitWolf))).unwrap();
    let data: Vec<(Vec<f64>, usize)> = rows(240, k, 3)
        .into_iter()
        .map(|(x, c)| {
            let big = if c == 2 { 1e50 } else { 1.0 };
            (x.iter().map(|v| v * big).collect(), c)
        })
        .collect();
    for (x, c) in &data {
        m.step(x, &[Some(*c as f64)], 1.0, 1.0);
    }
    let scales: Vec<i32> = (0..nc)
        .map(|c| m.shrink.as_ref().unwrap()[c].fourth().unwrap().scaled().1)
        .collect();
    assert!(scales[2] > 0 && scales[0] == 0, "{scales:?}");
    // The definition: pooled biased covariances, pooled fourth moments about
    // each class's own mean, one intensity at the pooled Kish size.
    let counts: Vec<f64> = (0..nc)
        .map(|c| data.iter().filter(|(_, l)| *l == c).count() as f64)
        .collect();
    let total: f64 = counts.iter().sum();
    let mut pooled = vec![0.0; k * k];
    let mut fourth = 0.0;
    #[allow(clippy::needless_range_loop)]
    for c in 0..nc {
        let xs: Vec<&Vec<f64>> = data
            .iter()
            .filter(|(_, l)| *l == c)
            .map(|(x, _)| x)
            .collect();
        let mean: Vec<f64> = (0..k)
            .map(|i| xs.iter().map(|x| x[i]).sum::<f64>() / counts[c])
            .collect();
        for x in &xs {
            let z: Vec<f64> = x.iter().zip(&mean).map(|(a, b)| a - b).collect();
            let zz: f64 = z.iter().map(|v| v * v).sum();
            fourth += counts[c] / total * zz * zz / counts[c];
            for i in 0..k {
                for j in 0..k {
                    pooled[i * k + j] += counts[c] / total * z[i] * z[j] / counts[c];
                }
            }
        }
    }
    let tr: f64 = (0..k).map(|i| pooled[i * k + i]).sum();
    let frob2: f64 = pooled.iter().map(|v| v * v).sum();
    let s = crate::shrink::ledoit_wolf(k, tr, frob2, fourth, Some(total));
    assert!(
        s > 1e-3 && s < 0.999,
        "an intensity that is not at a clamp: {s}"
    );
    let (mut at, mut w) = (Vec::new(), Vec::new());
    for (c, class) in m.classes.iter().enumerate().take(nc) {
        at.push(c);
        w.push(class.n_eff());
    }
    let mut mat = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..=i {
            mat[i * k + j] = pooled[i * k + j];
        }
    }
    let mut out = Vec::new();
    m.shrink_pooled(&mut mat, &at, &w, w.iter().sum(), &m.classes, &mut out);
    for i in 0..k {
        for j in 0..=i {
            let want = (1.0 - s) * pooled[i * k + j] + if i == j { s * tr / k as f64 } else { 0.0 };
            let got = mat[i * k + j];
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1e-300),
                "({i},{j}): {got:e} against {want:e}, intensity {s}"
            );
        }
    }
}
