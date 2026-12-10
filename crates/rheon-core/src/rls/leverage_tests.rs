//! The Gram leverage Cook's distance and DFBETAS read, over more than one
//! target, and the model's equality (PLAN 546, mutants of 919dd7486).

use super::*;
use crate::OnlineModel;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn cfg(k: usize, m: usize, constraints: Option<LinearConstraints>) -> RlsCfg {
    RlsCfg {
        n_features: k,
        n_targets: m,
        fit_intercept: true,
        decay: Decay::Halflife(40.0),
        delta: 1.0,
        coef_prior: None,
        min_weight: 0.0,
        constraints,
    }
}

/// The targets of an `rls` share one Gram, so every target's slot of the
/// vectors holds the same numbers, `G⁻¹ x` and `diag(G⁻¹)` of the one fit,
/// whether or not equality constraints project it: slot `t` is written at
/// `t * k`. Each slot also keeps `h = x̃' G⁻¹ x̃`, `x̃ = [1, x]`, the form
/// the row's vector reproduces.
#[test]
fn every_target_slot_holds_the_one_fits_vectors() {
    let k = 3;
    let lc = LinearConstraints {
        matrix: vec![vec![1.0, 1.0, 0.0], vec![0.0, 1.0, -1.0]],
        rhs: vec![1.0, 0.0],
    };
    for constraints in [None, Some(lc)] {
        for m_targets in [1, 2, 3] {
            let mut m = Rls::new(cfg(k, m_targets, constraints.clone())).unwrap();
            let mut s = 11u64;
            for _ in 0..80 {
                let x: Vec<f64> = (0..k).map(|_| 2.0 * lcg(&mut s) - 1.0).collect();
                let y = 0.5 + x[0] - 0.5 * x[1] + 0.1 * lcg(&mut s);
                let ys: Vec<Option<f64>> = (0..m_targets).map(|t| Some(y + t as f64)).collect();
                m.step(&x, &ys, 1.0, 1.0);
            }
            let x = [0.4, -0.7, 1.3];
            let (mut h, mut g, mut d) = (Vec::new(), Vec::new(), Vec::new());
            let what = format!(
                "constrained {} targets {m_targets}",
                m.cfg.constraints.is_some()
            );
            assert!(m.row_gram_leverage_into(&x, 2.0, true, &mut h, &mut g, &mut d));
            assert_eq!(g.len(), m_targets * (k + 1), "{what}");
            assert_eq!(d.len(), m_targets * (k + 1), "{what}");
            assert!(
                g.iter().chain(&d).all(|v| v.is_finite()),
                "{what}: {g:?} {d:?}"
            );
            let z = [1.0, x[0], x[1], x[2]];
            for t in 0..m_targets {
                let (gt, dt) = (
                    &g[t * (k + 1)..(t + 1) * (k + 1)],
                    &d[t * (k + 1)..(t + 1) * (k + 1)],
                );
                assert_eq!(gt, &g[..k + 1], "{what}: G⁻¹x of slot {t}");
                assert_eq!(dt, &d[..k + 1], "{what}: diag of slot {t}");
                let form: f64 = z.iter().zip(gt).map(|(a, b)| a * b).sum();
                assert!(
                    (form - h[t]).abs() <= 1e-9 * h[t].abs(),
                    "{what}: slot {t} form {form} vs h {}",
                    h[t]
                );
            }
        }
    }
}

/// A model is equal to its clone: the constraints' projection a solve keeps
/// is a cache, and two models are equal whatever they cache.
#[test]
fn a_model_equals_its_clone_whatever_it_caches() {
    let lc = LinearConstraints {
        matrix: vec![vec![1.0, 1.0]],
        rhs: vec![1.0],
    };
    for constraints in [None, Some(lc)] {
        let mut m = Rls::new(cfg(2, 1, constraints)).unwrap();
        assert!(m == m.clone(), "before a row");
        let mut s = 3u64;
        for i in 0..30 {
            let x = [lcg(&mut s), lcg(&mut s)];
            m.step(&x, &[Some(x[0] - x[1])], 1.0, 1.0);
            // The clone starts with no projection, the model with its own.
            assert!(m == m.clone(), "after row {i}");
        }
    }
}
