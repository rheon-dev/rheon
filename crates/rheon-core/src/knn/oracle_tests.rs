//! The neighbour-only RBF against its system built from the definition and
//! solved by faer's partial-pivot LU (`crate::oracle`), which shares no
//! arithmetic with the model's elimination.

use super::rbf::solve;
use super::*;
use crate::model::{OnlineModel, Reason};

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

#[test]
fn the_elimination_solves_what_faer_solves() {
    let mut s = 3;
    for n in [1, 2, 5, 12, 30] {
        let a: Vec<f64> = (0..n * n).map(|_| lcg(&mut s) - 0.5).collect();
        let b: Vec<f64> = (0..n).map(|_| lcg(&mut s)).collect();
        let want = crate::oracle::solve(&a, &b);
        let (mut a2, mut b2) = (a.clone(), b.clone());
        assert!(solve(&mut a2, &mut b2, n));
        let err = crate::oracle::solve_error(&a, &b, &b2);
        for ((g, w), e) in b2.iter().zip(&want).zip(&err) {
            assert!((g - w).abs() <= 4.0 * e + 1e-14 * w.abs(), "{g} {w} {e}");
        }
    }
    // Two equal rows: singular at the rounding, refused.
    let mut a = vec![1.0, 2.0, 1.0, 2.0];
    assert!(!solve(&mut a, &mut [1.0, 1.0], 2));
}

/// The interpolant's value at `zq` through `z` (`k × p`) at `y`, from the
/// definition: the kernel and monomial blocks, faer's solve, the read.
fn by_definition(cfg: &RbfCfg, p: usize, z: &[f64], y: &[f64], lam: &[f64], zq: &[f64]) -> f64 {
    let k = y.len();
    let mut pw = Vec::new();
    cfg.powers(p, &mut pw);
    let m = pw.len() / p;
    let n = k + m;
    let e = cfg.epsilon();
    let lo: Vec<f64> = (0..p)
        .map(|d| (0..k).map(|i| z[i * p + d]).fold(f64::INFINITY, f64::min))
        .collect();
    let hi: Vec<f64> = (0..p)
        .map(|d| {
            (0..k)
                .map(|i| z[i * p + d])
                .fold(f64::NEG_INFINITY, f64::max)
        })
        .collect();
    let mono = |l: usize, v: &[f64]| -> f64 {
        (0..p)
            .map(|d| {
                let h = if hi[d] == lo[d] {
                    1.0
                } else {
                    (hi[d] - lo[d]) / 2.0
                };
                ((v[d] - (hi[d] + lo[d]) / 2.0) / h).powi(pw[l * p + d] as i32)
            })
            .product()
    };
    let r = |a: &[f64], b: &[f64]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(u, v)| (e * u - e * v).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let mut a = vec![0.0; n * n];
    for i in 0..k {
        for j in 0..k {
            a[i * n + j] = cfg.kernel.phi(r(&z[i * p..][..p], &z[j * p..][..p]));
        }
        a[i * n + i] += lam[i];
        for l in 0..m {
            let v = mono(l, &z[i * p..][..p]);
            a[i * n + k + l] = v;
            a[(k + l) * n + i] = v;
        }
    }
    let mut b = y.to_vec();
    b.resize(n, 0.0);
    let c = crate::oracle::solve(&a, &b);
    (0..k)
        .map(|i| c[i] * cfg.kernel.phi(r(zq, &z[i * p..][..p])))
        .sum::<f64>()
        + (0..m).map(|l| c[k + l] * mono(l, zq)).sum::<f64>()
}

#[test]
fn the_rbf_is_its_system_for_every_kernel() {
    let p = 2;
    for kernel in RbfKernel::ALL {
        for smoothing in [0.0, 0.3] {
            let rbf = RbfCfg {
                kernel,
                epsilon: (!kernel.scale_invariant()).then_some(1.3),
                degree: None,
                smoothing,
            };
            let knn = KnnCfg {
                n_features: p,
                n_neighbors: 8,
                scale: Some(vec![1.0, 1.0]),
                window_rows: Some(20),
                decay: Decay::Halflife(6.0),
                ..KnnCfg::default()
            };
            let mut m = KnnRegressor::new(KnnRegressorCfg {
                knn: knn.clone(),
                n_targets: 1,
                aggregation: KnnAggregation::Rbf(rbf.clone()),
            })
            .unwrap();
            let mut s = 17;
            let mut rows: Vec<(Vec<f64>, f64, f64, f64)> = Vec::new();
            let mut now = 0.0;
            let mut checked = 0;
            for _ in 0..60 {
                let x = vec![lcg(&mut s) * 2.0 - 1.0, lcg(&mut s) * 2.0 - 1.0];
                let y = (2.0 * x[0]).sin() + x[1] * x[1];
                let w = 0.5 + lcg(&mut s);
                now += 1.0;
                let got = m.step(&x, &[Some(y)], 1.0, w).pred[0];
                let win = &rows[rows.len().saturating_sub(20)..];
                if win.len() < 8 {
                    assert!(got.is_nan());
                } else {
                    let mut c: Vec<(usize, f64)> = win
                        .iter()
                        .enumerate()
                        .map(|(i, r)| (i, (r.0[0] - x[0]).powi(2) + (r.0[1] - x[1]).powi(2)))
                        .collect();
                    c.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                    c.truncate(8);
                    let om: Vec<f64> = c
                        .iter()
                        .map(|&(i, _)| win[i].2 * knn.decay.factor(now - win[i].3))
                        .collect();
                    let mean = om.iter().sum::<f64>() / 8.0;
                    let lam: Vec<f64> = om.iter().map(|o| smoothing * mean / o).collect();
                    let z: Vec<f64> = c.iter().flat_map(|&(i, _)| win[i].0.clone()).collect();
                    let ys: Vec<f64> = c.iter().map(|&(i, _)| win[i].1).collect();
                    let want = by_definition(&rbf, p, &z, &ys, &lam, &x);
                    assert!(
                        (got - want).abs() <= 1e-9 * (1.0 + want.abs()),
                        "{kernel:?} {smoothing}: {got} {want}"
                    );
                    checked += 1;
                }
                rows.push((x, y, w, now));
            }
            assert!(checked > 40);
        }
    }
}

#[test]
fn neighbours_at_one_point_without_smoothing_are_not_identified() {
    let mut m = KnnRegressor::new(KnnRegressorCfg {
        knn: KnnCfg {
            n_features: 1,
            n_neighbors: 3,
            scale: Some(vec![1.0]),
            window_rows: Some(10),
            ..KnnCfg::default()
        },
        n_targets: 1,
        aggregation: KnnAggregation::Rbf(RbfCfg {
            kernel: RbfKernel::Cubic,
            ..RbfCfg::default()
        }),
    })
    .unwrap();
    for (x, y) in [(1.0, 1.0), (1.0, 2.0), (2.0, 0.0), (9.0, 9.0)] {
        m.step(&[x], &[Some(y)], 1.0, 1.0);
    }
    let s = m.step(&[1.2], &[Some(1.0)], 1.0, 1.0);
    assert!(s.pred[0].is_nan());
    assert_eq!(s.withheld, Reason::NotIdentified);
}
