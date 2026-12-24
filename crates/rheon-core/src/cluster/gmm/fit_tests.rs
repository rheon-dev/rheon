//! The batch fit and the start, against the definitions they run: the start's
//! floor and seeding scale, the M-step, EM's stopping rule, the ranking of
//! fits, the order and form a start takes, and the buffer's edges.

use super::*;
use crate::oracle;

use GmmCovariance::{Diag, Full, Spherical, Tied};

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 1e-10 * (1.0 + b.abs()),
        "{a} is not {b}, off by {}",
        a - b
    );
}

fn floor_of(cov: GmmCovariance, k: usize, ws: &[f64], xs: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    let cfg = GmmCfg::new(k, 2, cov);
    let (floor, sd) = buffer_floor_and_sd(&cfg, xs, ws)?;
    Some((floor, sd.expect("the scaled floor keeps a scale")))
}

/// Feature `i`'s weighted variance about its weighted mean.
fn variance(xs: &[f64], ws: &[f64], k: usize, i: usize) -> f64 {
    let w: f64 = ws.iter().sum();
    let m: f64 = ws
        .iter()
        .enumerate()
        .map(|(r, &w)| w * xs[r * k + i])
        .sum::<f64>()
        / w;
    ws.iter()
        .enumerate()
        .map(|(r, &w)| w * (xs[r * k + i] - m).powi(2))
        .sum::<f64>()
        / w
}

/// The floor is `1e-6` times each feature's weighted variance, its seeding
/// scale that feature's standard deviation; spherical takes the mean variance
/// for every feature.
#[test]
fn the_floor_is_a_millionth_of_each_features_variance() {
    let ws = [1.0, 2.5, 0.5, 3.0, 1.0];
    // The first feature's weighted mean is exactly 0.
    let xs = [-3.0, 7.0, 1.0, 9.0, 3.0, 4.0, -1.0, 8.0, 2.0, 2.0];
    let w: f64 = ws.iter().sum();
    assert_eq!(
        ws.iter()
            .enumerate()
            .map(|(r, &w)| w * xs[2 * r])
            .sum::<f64>()
            / w,
        0.0
    );
    let var = [variance(&xs, &ws, 2, 0), variance(&xs, &ws, 2, 1)];
    for cov in [Full, Diag, Tied] {
        let (floor, sd) = floor_of(cov, 2, &ws, &xs).expect("two features vary");
        for i in 0..2 {
            close(floor[i] / 1e-6, var[i]);
            close(sd[i], var[i].sqrt());
        }
    }
    let (floor, sd) = floor_of(Spherical, 2, &ws, &xs).expect("two features vary");
    let mean = 0.5 * (var[0] + var[1]);
    for i in 0..2 {
        close(floor[i] / 1e-6, mean);
        close(sd[i], mean.sqrt());
    }
}

/// A feature that does not vary leaves nothing to floor by, except under
/// spherical, whose mean variance the others still give.
#[test]
fn a_constant_feature_is_refused_except_under_spherical() {
    let ws = [1.0; 3];
    let xs = [5.0, 1.0, 5.0, 2.0, 5.0, 4.0];
    for cov in [Full, Diag, Tied] {
        assert!(floor_of(cov, 2, &ws, &xs).is_none(), "{cov:?}");
    }
    let (floor, _) = floor_of(Spherical, 2, &ws, &xs).expect("one feature varies");
    close(floor[0] / 1e-6, variance(&xs, &ws, 2, 1) / 2.0);
}

/// A spread so small that its floor rounds to 0 is refused, though its
/// standard deviation is above 0.
#[test]
fn a_spread_whose_floor_rounds_to_0_is_refused() {
    let ws = [1.0; 2];
    let xs = [0.0, 2e-160];
    assert!(variance(&xs, &ws, 1, 0) > 0.0);
    for cov in [Full, Diag, Spherical, Tied] {
        assert!(floor_of(cov, 1, &ws, &xs).is_none(), "{cov:?}");
    }
}

/// Weights of no sum give no mean log-likelihood.
#[test]
fn no_weight_has_no_likelihood() {
    let cfg = GmmCfg::new(1, 1, Diag);
    let fit = Fit {
        weights: vec![1.0],
        means: vec![0.0],
        covs: vec![1.0],
        mass: vec![1.0],
        eff: vec![1.0],
    };
    let got = mean_loglik(&cfg, &[0.0], &fit, &[1.0, 2.0], &[0.0, 0.0]);
    assert_eq!(got, f64::NEG_INFINITY);
}

/// A component's row weights, mass, mean and comoment matrix.
type Part = (Vec<f64>, f64, Vec<f64>, Vec<f64>);

/// The M-step: each component's mass, mean and covariance about that mean,
/// weighted by `w r`, its Kish count `(Σ w r)² / Σ (w r)²`, and spherical's
/// mean variance and tied's pooled matrix.
#[test]
fn the_m_step_is_the_weighted_moments_of_the_responsibilities() {
    let k = 3;
    let xs = [
        1.0, 2.0, 0.5, -1.0, 0.0, 2.0, 3.0, -2.0, 1.0, 0.0, 1.0, -1.0, 2.0, 3.0, 0.5,
    ];
    let ws = [1.0, 2.0, 0.5, 1.5, 3.0];
    let resp = [0.9, 0.1, 0.3, 0.7, 0.5, 0.5, 0.2, 0.8, 0.6, 0.4];
    // Each component's weights, mass, mean and comoment matrix.
    let parts: Vec<Part> = (0..2)
        .map(|j| {
            let v: Vec<f64> = (0..5).map(|r| ws[r] * resp[2 * r + j]).collect();
            let mass: f64 = v.iter().sum();
            let mean: Vec<f64> = (0..k)
                .map(|i| (0..5).map(|r| v[r] * xs[r * k + i]).sum::<f64>() / mass)
                .collect();
            let mut c = vec![0.0; k * k];
            for a in 0..k {
                for b in 0..k {
                    c[a * k + b] = (0..5)
                        .map(|r| v[r] * (xs[r * k + a] - mean[a]) * (xs[r * k + b] - mean[b]))
                        .sum();
                }
            }
            (v, mass, mean, c)
        })
        .collect();
    let total = parts[0].1 + parts[1].1;
    for cov in [Full, Diag, Spherical, Tied] {
        let fit = m_step(&GmmCfg::new(k, 2, cov), &xs, &ws, &resp, 2).expect("fits");
        let want: Vec<f64> = match cov {
            Full => parts
                .iter()
                .flat_map(|(_, m, _, c)| c.iter().map(move |v| v / m))
                .collect(),
            Diag => parts
                .iter()
                .flat_map(|(_, m, _, c)| (0..k).map(move |a| c[a * k + a] / m))
                .collect(),
            Spherical => parts
                .iter()
                .map(|(_, m, _, c)| (0..k).map(|a| c[a * k + a]).sum::<f64>() / (k as f64 * m))
                .collect(),
            Tied => (0..k * k)
                .map(|i| (parts[0].3[i] + parts[1].3[i]) / total)
                .collect(),
        };
        assert_eq!(fit.covs.len(), want.len(), "{cov:?}");
        for (a, b) in fit.covs.iter().zip(&want) {
            close(*a, *b);
        }
        for (j, (v, mass, mean, _)) in parts.iter().enumerate() {
            close(fit.mass[j], *mass);
            close(fit.weights[j], mass / total);
            for (i, &m) in mean.iter().enumerate() {
                close(fit.means[j * k + i], m);
            }
            close(
                fit.eff[j],
                mass * mass / v.iter().map(|x| x * x).sum::<f64>(),
            );
        }
    }
}

/// Rows of two overlapping clusters in one feature, their weights far apart.
fn overlapping() -> (Vec<f64>, Vec<f64>) {
    let mut rng = SplitMix64::new(11);
    let mut xs = Vec::new();
    let mut ws = Vec::new();
    for t in 0..60 {
        let j = t % 2;
        let (u, v) = (rng.uniform().max(1e-300), rng.uniform());
        let z = (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
        xs.push(2.0 * j as f64 + z);
        ws.push(if t % 7 == 0 { 40.0 } else { 0.05 });
    }
    (xs, ws)
}

/// EM stops at the first iteration whose mean log-likelihood, weighted, moved
/// by less than `tol`: it has converged within `max_iter` steps exactly
/// there, and not one step before.
#[test]
fn em_stops_where_the_weighted_likelihood_moves_less_than_tol() {
    let (xs, ws) = overlapping();
    let floor = [1e-9];
    let start = Fit {
        weights: vec![0.5, 0.5],
        means: vec![-2.0, 4.0],
        covs: vec![4.0, 4.0],
        mass: vec![1.0, 1.0],
        eff: vec![1.0, 1.0],
    };
    let mut cfg = GmmCfg::new(1, 2, Diag);
    cfg.max_iter = 1;
    let mut fits = vec![start.clone()];
    for _ in 0..40 {
        let last = fits.last().unwrap().clone();
        let (next, converged) = em(&cfg, &floor, &xs, &ws, last).expect("a step");
        assert!(!converged, "one step has nothing to compare with");
        fits.push(next);
    }
    let ll: Vec<f64> = fits
        .iter()
        .map(|f| mean_loglik(&cfg, &floor, f, &xs, &ws))
        .collect();
    // Iteration `i` (from 1) reads `ll[i − 1]`, the fit it started from.
    let moved = |i: usize| (ll[i - 1] - ll[i - 2]).abs();
    let steps = |tol: f64| (2..40).find(|&i| moved(i) < tol).expect("converges");
    for i in [3, 5, 8, 12] {
        for tol in [moved(i), moved(i) * 1.001, moved(i) * 0.999] {
            let want = steps(tol);
            for (max_iter, converged) in [(want, true), (want - 1, false)] {
                cfg.tol = tol;
                cfg.max_iter = max_iter;
                let (got, done) = em(&cfg, &floor, &xs, &ws, start.clone()).expect("a fit");
                assert_eq!(done, converged, "tol {tol} after {max_iter}");
                assert_eq!(got, fits[max_iter]);
            }
        }
    }
}

/// Two clusters concentric at 0, one of spread 0.1 and one of 10: a hard
/// split of the rows by position is far from the likeliest fit.
fn concentric() -> (Vec<f64>, Vec<f64>) {
    let mut rng = SplitMix64::new(4);
    let xs: Vec<f64> = (0..200)
        .map(|t| {
            let (u, v) = (rng.uniform().max(1e-300), rng.uniform());
            let z = (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
            z * if t % 2 == 0 { 0.1 } else { 10.0 }
        })
        .collect();
    (xs, vec![1.0; 200])
}

fn two_of_one_feature(means: [f64; 2], covs: [f64; 2]) -> Fit {
    Fit {
        weights: vec![0.5; 2],
        means: means.to_vec(),
        covs: covs.to_vec(),
        mass: vec![100.0; 2],
        eff: vec![100.0; 2],
    }
}

/// Of the warm start's fit and the seeded one, both identified, the likelier
/// is kept, whichever is tried first.
#[test]
fn the_likelier_of_two_identified_fits_is_kept() {
    let (xs, ws) = concentric();
    let floor = [1e-6];
    let mut cfg = GmmCfg::new(1, 2, Diag);
    cfg.max_iter = 1;
    let seeded = best_fit(&cfg, &floor, None, &xs, &ws, 2, None)
        .expect("seeded")
        .0;
    let ll = |f: &Fit| mean_loglik(&cfg, &floor, f, &xs, &ws);

    let good = two_of_one_feature([0.0, 0.0], [0.01, 100.0]);
    let from_good = em(&cfg, &floor, &xs, &ws, good.clone()).unwrap().0;
    assert!(identified(&cfg, &floor, &from_good) && identified(&cfg, &floor, &seeded));
    assert!(ll(&from_good) > ll(&seeded) + 0.1);
    let got = best_fit(&cfg, &floor, None, &xs, &ws, 2, Some(&good))
        .unwrap()
        .0;
    assert_eq!(got, from_good);

    let poor = two_of_one_feature([-30.0, 30.0], [100.0, 100.0]);
    let from_poor = em(&cfg, &floor, &xs, &ws, poor.clone()).unwrap().0;
    assert!(identified(&cfg, &floor, &from_poor));
    assert!(ll(&seeded) > ll(&from_poor) + 0.03);
    let got = best_fit(&cfg, &floor, None, &xs, &ws, 2, Some(&poor))
        .unwrap()
        .0;
    assert_eq!(got, seeded);
}

/// An identified fit is kept over a likelier one that is not: a component on
/// repeated rows has no spread of its own to identify.
#[test]
fn an_identified_fit_beats_a_likelier_unidentified_one() {
    let mut rng = SplitMix64::new(8);
    let mut xs = vec![0.0; 10];
    xs.extend((0..30).map(|_| 5.0 + 4.0 * rng.uniform()));
    let ws = vec![1.0; 40];
    let floor = [1e-6];
    let mut cfg = GmmCfg::new(1, 2, Diag);
    cfg.max_iter = 1;
    let broad = two_of_one_feature([4.0, 6.0], [50.0, 50.0]);
    let from_broad = em(&cfg, &floor, &xs, &ws, broad.clone()).unwrap().0;
    let seeded = best_fit(&cfg, &floor, None, &xs, &ws, 2, None)
        .expect("seeded")
        .0;
    assert!(identified(&cfg, &floor, &from_broad));
    assert!(!identified(&cfg, &floor, &seeded));
    let ll = |f: &Fit| mean_loglik(&cfg, &floor, f, &xs, &ws);
    assert!(ll(&seeded) > ll(&from_broad));
    let got = best_fit(&cfg, &floor, None, &xs, &ws, 2, Some(&broad))
        .unwrap()
        .0;
    assert_eq!(got, from_broad);
}

/// Without a scale the seeds are apart by plain Euclidean distance, so two
/// far clusters are each one seed's, whatever the draws.
#[test]
fn the_seeds_of_two_far_clusters_split_the_rows() {
    let xs = [
        0.0, 0.0, 0.5, 0.2, 0.2, 0.4, 0.3, 0.1, 0.1, 0.3, //
        0.2, 90.0, 0.4, 90.4, 0.1, 90.2, 0.3, 90.1, 0.0, 90.3,
    ];
    let ws = [1.0; 10];
    let cfg = GmmCfg::new(2, 2, Diag);
    for seed in 0..40 {
        let mut rng = SplitMix64::new(seed);
        let fit = kmeanspp(&cfg, &xs, &ws, 2, &mut rng, None).expect("seeds");
        let mut high = [fit.means[1], fit.means[3]];
        high.sort_by(f64::total_cmp);
        close(high[0], 0.2);
        close(high[1], 90.2);
    }
}

/// A component is identified where its Kish count is past `k` plus its share
/// of the covariance parameters, and no earlier.
#[test]
fn a_component_needs_more_rows_than_its_share_of_the_parameters() {
    let (k, kk) = (3, 2);
    let floor = [0.5; 3];
    let eye: Vec<f64> = (0..9).map(|i| f64::from(u8::from(i % 4 == 0))).collect();
    for (cov, need, covs) in [
        (Full, 9.0, [eye.clone(), eye.clone()].concat()),
        (Diag, 6.0, vec![1.0; 6]),
        (Spherical, 4.0, vec![1.0; 2]),
        (Tied, 6.0, eye.clone()),
    ] {
        let cfg = GmmCfg::new(k, kk, cov);
        let fit = |eff: f64| Fit {
            weights: vec![0.5; kk],
            means: vec![0.0; kk * k],
            covs: covs.clone(),
            mass: vec![eff; kk],
            eff: vec![eff; kk],
        };
        assert!(!identified(&cfg, &floor, &fit(need)), "{cov:?}");
        assert!(identified(&cfg, &floor, &fit(need + 0.5)), "{cov:?}");
    }
}

/// A covariance is identified only past its floor: a variance at the floor,
/// or a matrix that is not positive definite less `diag(floor)`, is not.
#[test]
fn a_covariance_at_its_floor_is_not_identified() {
    let (k, kk) = (3, 1);
    let floor = [0.5, 0.25, 0.125];
    let fit = |covs: Vec<f64>| Fit {
        weights: vec![1.0],
        means: vec![0.0; k],
        covs,
        mass: vec![100.0],
        eff: vec![100.0],
    };
    let matrix = |d: [f64; 3]| {
        let mut m = vec![0.0; 9];
        for i in 0..3 {
            m[i * 3 + i] = d[i];
        }
        m
    };
    for cov in [Full, Tied] {
        let cfg = GmmCfg::new(k, kk, cov);
        assert!(identified(&cfg, &floor, &fit(matrix([1.0, 0.5, 0.25]))));
        for i in 0..3 {
            let mut d = [1.0, 0.5, 0.25];
            d[i] = floor[i] * 0.5;
            assert!(!identified(&cfg, &floor, &fit(matrix(d))), "{cov:?} {i}");
        }
        // Positive definite whole, but not less the floor.
        let near = [1.0, 0.0, 0.9, 0.0, 1.0, 0.0, 0.9, 0.0, 1.0];
        assert!(oracle::sym_eigen(&near).0[0] > 0.0);
        assert!(!identified(&cfg, &[0.2; 3], &fit(near.to_vec())), "{cov:?}");
    }
    let diag = GmmCfg::new(k, kk, Diag);
    assert!(identified(&diag, &floor, &fit(vec![1.0, 0.5, 0.25])));
    assert!(!identified(&diag, &floor, &fit(vec![1.0, 0.25, 0.25])));
    let ball = GmmCfg::new(k, kk, Spherical);
    assert!(identified(&ball, &[0.5; 3], &fit(vec![0.75])));
    assert!(!identified(&ball, &[0.5; 3], &fit(vec![0.5])));
}

/// A start orders components of equal weight by their first mean coordinate.
#[test]
fn a_start_orders_equal_weights_by_the_first_coordinate() {
    let (k, kk) = (2, 3);
    let fit = Fit {
        weights: vec![1.0 / 3.0; kk],
        means: vec![5.0, 9.0, 1.0, -4.0, 3.0, 7.0],
        covs: vec![1.0; kk * k],
        mass: vec![10.0; kk],
        eff: vec![10.0; kk],
    };
    let mut g = Gmm::new(GmmCfg::new(k, kk, Diag)).unwrap();
    g.start(&fit, vec![1e-6; k]);
    let got = g.parameters().unwrap();
    assert_eq!(got.means, [1.0, -4.0, 3.0, 7.0, 5.0, 9.0]);
}

/// A tied start enters each component with the shared matrix's diagonal, and
/// the shared matrix itself.
#[test]
fn a_tied_start_enters_the_shared_covariances_diagonal() {
    let k = 3;
    let covs = vec![4.0, 0.5, 0.25, 0.5, 6.0, 0.125, 0.25, 0.125, 9.0];
    let fit = Fit {
        weights: vec![0.5; 2],
        means: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        covs: covs.clone(),
        mass: vec![10.0; 2],
        eff: vec![10.0; 2],
    };
    let mut g = Gmm::new(GmmCfg::new(k, 2, Tied)).unwrap();
    g.start(&fit, vec![1e-6; k]);
    let Some(Comps::Tied { comps, pooled, .. }) = &g.comps else {
        unreachable!()
    };
    for e in comps {
        assert_eq!(
            [e.comoment(0), e.comoment(1), e.comoment(2)],
            [4.0, 6.0, 9.0]
        );
    }
    assert_eq!(pooled, &[4.0, 0.5, 6.0, 0.25, 0.125, 9.0]);
}

/// The buffer holds as many rows as the cap has room for past the fixed
/// part, and no more, whether or not the room is a whole number of rows.
#[test]
fn the_buffer_holds_the_rows_the_cap_has_room_for() {
    let base = GmmCfg::new(1, 2, Diag);
    for extra in [0, 8] {
        let mut cfg = base.clone();
        cfg.max_state_bytes = cfg.fixed_bytes() + 6 * cfg.row_bytes() + extra;
        let mut g = Gmm::new(cfg).unwrap();
        for t in 0..30 {
            g.learn(&[f64::from(t % 5)], 1.0, 1.0);
            assert!(g.buf_w.len() <= 6, "{} rows, extra {extra}", g.buf_w.len());
        }
        assert_eq!(g.buf_w.len(), 6, "extra {extra}");
    }
}

/// A gap that decays the history to nothing forgets it, buffered or started.
#[test]
fn a_gap_that_leaves_nothing_starts_the_history_again() {
    let mut g = Gmm::new(GmmCfg::new(1, 2, Diag)).unwrap();
    for t in 0..5 {
        g.learn(&[f64::from(t)], 1.0, 1.0);
    }
    assert_eq!(g.buf_w.len(), 5);
    g.learn(&[9.0], 1.0, 0.0);
    assert_eq!(g.buf_w.len(), 1);
    assert_eq!(g.n, 1.0);

    let fit = two_of_one_feature([0.0, 5.0], [1.0, 1.0]);
    let mut g = Gmm::new(GmmCfg::new(1, 2, Diag)).unwrap();
    g.start(&fit, vec![1e-6]);
    g.n = 200.0;
    g.learn(&[1.0], 1.0, 0.0);
    assert!(!g.started());
    assert_eq!(g.buf_w.len(), 1);
}

/// A singular matrix is not positive definite, whether its pivot reaches 0
/// last or first.
#[test]
fn a_singular_matrix_is_not_positive_definite() {
    assert!(!strictly_pd(&[1.0, 1.0, 1.0, 1.0], 2));
    assert!(!strictly_pd(&[0.0, 0.0, 0.0, 1.0], 2));
    assert!(strictly_pd(&[1.0, 0.5, 0.5, 1.0], 2));
}

/// A row as near to two seeds goes to the first of them.
#[test]
fn a_row_between_two_seeds_goes_to_the_first() {
    let cfg = GmmCfg::new(1, 2, Diag);
    let xs = [-1.0, 0.0, 1.0];
    // The middle row weighs too little to be drawn as a seed, so the seeds
    // are the ends and it lies between them.
    let ws = [1.0, 1e-6, 1.0];
    for seed in 0..60 {
        let mut rng = SplitMix64::new(seed);
        let fit = kmeanspp(&cfg, &xs, &ws, 2, &mut rng, None).expect("two seeds");
        let sizes = [fit.means[0].abs(), fit.means[1].abs()];
        assert!(
            sizes[0] < sizes[1] && sizes[1] == 1.0,
            "seed {seed}: {sizes:?}"
        );
    }
}

/// Of two fits exactly as likely as each other, the warm start's, tried first,
/// is kept.
#[test]
fn of_two_equally_likely_fits_the_first_is_kept() {
    let (xs, ws) = overlapping();
    let cfg = GmmCfg::new(1, 2, Diag);
    let floor = [1e-6];
    let mut rng = SplitMix64::new(cfg.seed);
    let mut start = kmeanspp(&cfg, &xs, &ws, 2, &mut rng, None).expect("seeds");
    let seeded = em(&cfg, &floor, &xs, &ws, start.clone()).unwrap().0;
    // The same start with its two components the other way about.
    start.weights.reverse();
    start.means.reverse();
    start.covs.reverse();
    let other = em(&cfg, &floor, &xs, &ws, start.clone()).unwrap().0;
    let ll = |f: &Fit| mean_loglik(&cfg, &floor, f, &xs, &ws);
    assert_eq!(ll(&other), ll(&seeded));
    assert!(identified(&cfg, &floor, &seeded));
    assert_ne!(other, seeded);
    let got = best_fit(&cfg, &floor, None, &xs, &ws, 2, Some(&start))
        .unwrap()
        .0;
    assert_eq!(got, other);
}
