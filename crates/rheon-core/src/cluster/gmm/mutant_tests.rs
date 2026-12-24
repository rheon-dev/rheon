//! The free parameters the penalty counts, the start's two thresholds, the
//! pooled covariance's guards, the read of a mixture, the EM's refusals and
//! the shape a state must have.

use super::*;
use crate::oracle;
use crate::{EwCov, EwCovDiag};

/// An accumulator of one feature holding `w` rows at mean `m`.
fn held(m: f64, w: f64) -> EwCovDiag {
    EwCovDiag::at_moments(1, w, &[m], &[0.0])
}

/// Numbers in `(0, 1)`, a fixed stream, and normal draws from them.
struct Draws(SplitMix64);

impl Draws {
    fn normal(&mut self) -> f64 {
        let (u, v) = (self.0.uniform().max(1e-300), self.0.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

/// `n` rows of `k` features from `kk` unit Gaussians `apart` apart.
fn blobs(n: usize, k: usize, kk: usize, apart: f64, seed: u64) -> Vec<f64> {
    let mut d = Draws(SplitMix64::new(seed));
    (0..n)
        .flat_map(|t| {
            let j = t % kk;
            (0..k)
                .map(|_| apart * j as f64 + d.normal())
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The free parameters: full `K k(k+1)/2`, diagonal `K k`, spherical `K`,
/// tied `k(k+1)/2`; the mixture's `(K − 1) + K k` more; a buffered row is
/// `8 (k + 1)` bytes.
#[test]
fn the_parameters_counted_are_the_mixtures() {
    use GmmCovariance::{Diag, Full, Spherical, Tied};
    for (cov, want) in [(Full, 12), (Diag, 6), (Spherical, 2), (Tied, 6)] {
        assert_eq!(cov.params(3, 2), want, "{cov:?}");
        let cfg = GmmCfg::new(3, 2, cov);
        assert_eq!(cfg.params(), 1 + 6 + want, "{cov:?}");
        assert_eq!(cfg.row_bytes(), 32);
    }
}

/// Kish's size of weights is `(Σw)²/Σw²`, and of responsibilities equal
/// throughout the count.
#[test]
fn kishs_size_and_the_most_responsible() {
    assert_eq!(kish(&[1.0, 1.0, 1.0]), 3.0);
    assert_eq!(kish(&[2.0, 0.0]), 1.0);
    assert_eq!(kish(&[0.0]), 0.0);
    assert_eq!(argmax(&[0.5, 0.5]), 0);
    assert_eq!(argmax(&[0.2, 0.5, 0.3]), 1);
}

/// A symmetric matrix is positive definite exactly where every eigenvalue is
/// positive.
#[test]
fn positive_definiteness_is_every_eigenvalue_positive() {
    let k = 4;
    let mut d = Draws(SplitMix64::new(3));
    let mut told = [0, 0];
    for _ in 0..400 {
        let g: Vec<f64> = (0..k * k).map(|_| d.normal()).collect();
        let shift = 0.5 * d.0.uniform();
        let mut a = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                let s: f64 = (0..k).map(|p| g[i * k + p] * g[j * k + p]).sum();
                a[i * k + j] = s - shift * f64::from(i == j);
            }
        }
        let low = oracle::sym_eigen(&a)
            .0
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        if low.abs() < 1e-6 {
            continue;
        }
        assert_eq!(strictly_pd(&a, k), low > 0.0, "{a:?}: {low}");
        told[usize::from(low > 0.0)] += 1;
    }
    assert!(told[0] > 40 && told[1] > 40, "{told:?}");
}

/// The M-step refuses a component that holds no weight.
#[test]
fn a_component_of_no_weight_has_no_fit() {
    let cfg = GmmCfg::new(1, 2, GmmCovariance::Diag);
    let xs = [0.0, 1.0, 2.0];
    let resp = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    assert!(m_step(&cfg, &xs, &[1.0; 3], &resp, 2).is_none());
}

/// The fit of `K` components takes `K` rows and no fewer; seeding stops
/// where every row already stands on a centre.
#[test]
fn a_fit_takes_as_many_rows_as_components() {
    let cfg = GmmCfg::new(1, 2, GmmCovariance::Diag);
    let floor = [0.25];
    assert!(best_fit(&cfg, &floor, None, &[0.0, 5.0], &[1.0, 1.0], 2, None).is_some());
    assert!(best_fit(&cfg, &floor, None, &[0.0], &[1.0], 2, None).is_none());
    let mut rng = SplitMix64::new(1);
    assert!(kmeanspp(&cfg, &[3.0, 3.0, 3.0], &[1.0; 3], 2, &mut rng, None).is_none());
}

/// The pooled covariance passes over a component of no weight and no row:
/// with 4 held at weight 3 and a row at weight 1, a deviation of 1 from the
/// other component's mean, it is `3/4 · 4 + 3/16 · 1`; a row no component
/// takes leaves it there.
#[test]
fn a_component_holding_nothing_leaves_the_pooled_covariance() {
    let comps = [held(0.0, 0.0), held(2.0, 3.0)];
    let mut c = vec![4.0];
    let mut d = Vec::new();
    pool(&mut c, &mut d, &comps, &[1.0], 1.0, |j| {
        if j == 0 { 0.0 } else { 1.0 }
    });
    assert_eq!(c, [3.1875]);
    pool(&mut c, &mut d, &comps, &[1.0], 1.0, |_| 0.0);
    assert_eq!(c, [3.1875]);
}

/// A tied state of schema 72, its components holding nothing: the pooled
/// matrix is the total's covariance. One holding both forms is left for the
/// shape check to refuse.
#[test]
fn the_older_total_becomes_the_pooled_covariance() {
    let mut total = EwCov::new(1);
    total.update(&[1.0], 1.0, 1.0);
    total.update(&[3.0], 1.0, 1.0);
    let tied = |pooled: Vec<f64>| {
        let mut g = Gmm::new(GmmCfg::new(1, 2, GmmCovariance::Tied)).unwrap();
        g.comps = Some(Comps::Tied {
            comps: vec![held(0.0, 0.0); 2],
            pooled,
            total: Some(Box::new(total.clone())),
            dev: Default::default(),
        });
        g.pool_total();
        g
    };
    let g = tied(Vec::new());
    let Some(Comps::Tied { pooled, total, .. }) = &g.comps else {
        unreachable!()
    };
    assert_eq!(pooled, &vec![1.0]);
    assert!(total.is_none());
    let g = tied(vec![7.0]);
    let Some(Comps::Tied { pooled, total, .. }) = &g.comps else {
        unreachable!()
    };
    assert_eq!(pooled, &vec![7.0]);
    assert!(total.is_some());
    assert!(!g.has_shape());
}

/// A mixture whose components hold no weight reads weights of 0, not of
/// `0/0`.
#[test]
fn a_mixture_of_no_weight_has_zero_weights() {
    let mut g = Gmm::new(GmmCfg::new(1, 2, GmmCovariance::Diag)).unwrap();
    g.comps = Some(Comps::Diag(vec![held(0.0, 0.0); 2]));
    let p = g.parameters().unwrap();
    assert_eq!(p.weights, [0.0, 0.0]);
}

/// Feeding one blob, `K = 2` is refused by the BIC on every try it reaches:
/// the model never waits on convergence or a held-out test for it. One
/// component is not tested against zero, and starts.
#[test]
fn one_blob_starts_one_component_and_never_two() {
    let xs = blobs(512, 2, 1, 0.0, 5);
    let mut two = Gmm::new(GmmCfg::new(2, 2, GmmCovariance::Diag)).unwrap();
    let mut waits = Vec::new();
    for x in xs.chunks(2) {
        two.learn(x, 1.0, 1.0);
        waits.push(two.wait().expect("never started"));
    }
    assert!(!waits.contains(&GmmWait::Moving), "{waits:?}");
    assert_eq!(*waits.last().unwrap(), GmmWait::NotSeparated);
    let mut one = Gmm::new(GmmCfg::new(2, 1, GmmCovariance::Diag)).unwrap();
    for x in xs.chunks(2) {
        one.learn(x, 1.0, 1.0);
    }
    assert!(one.started());
}

/// A mixture that has tried once on `xs` (the start's buffer), with its two
/// fits of `K` and `K − 1`.
fn tried(cfg: GmmCfg, xs: &[f64]) -> (Gmm, Fit, Fit, Vec<f64>) {
    let k = cfg.n_features;
    let mut g = Gmm::new(cfg).unwrap();
    g.buf_x = xs.to_vec();
    g.buf_w = vec![1.0; xs.len() / k];
    g.try_start();
    let (floor, _) = buffer_floor_and_sd(&g.cfg, &g.buf_x, &g.buf_w).unwrap();
    let fit = g.last_fit.clone().expect("identified").0;
    let fewer = g.last_fewer.clone().expect("a K − 1 fit");
    (g, fit, fewer, floor)
}

/// The mean log-density of the rows of `xs` under a diagonal mixture, each
/// variance raised by the floor: `ln Σ_j π_j Π_i N(x_i; μ_ji, c_ji + f_i)`.
fn mixture_loglik(fit: &Fit, floor: &[f64], xs: &[f64]) -> f64 {
    let k = floor.len();
    let total: f64 = xs
        .chunks(k)
        .map(|x| {
            fit.weights
                .iter()
                .enumerate()
                .map(|(j, &pi)| {
                    pi * (0..k)
                        .map(|i| {
                            let v = fit.covs[j * k + i] + floor[i];
                            let d = x[i] - fit.means[j * k + i];
                            (-0.5 * d * d / v).exp() / (std::f64::consts::TAU * v).sqrt()
                        })
                        .product::<f64>()
                })
                .sum::<f64>()
                .ln()
        })
        .sum();
    total / (xs.len() / k) as f64
}

/// The start weighs `K` against `K − 1` by the BIC, `−2 n ℓ + p ln n` with
/// `n` Kish's size and `p = (K − 1) + K k + p_cov(K)`, and waits where the
/// gain is under `delta_bic`.
#[test]
fn the_start_weighs_the_two_fits_by_the_bic() {
    let (k, kk) = (3, 2);
    let xs = blobs(200, k, kk, 3.0, 7);
    let mut base = GmmCfg::new(k, kk, GmmCovariance::Diag);
    base.delta_bic = 0.0;
    let (_, fit, fewer, floor) = tried(base.clone(), &xs);
    let n = 200.0f64;
    // A diagonal covariance has `c k` parameters.
    let bic = |f: &Fit, c: usize| {
        let p = (c - 1) + c * k + c * k;
        -2.0 * n * mixture_loglik(f, &floor, &xs) + p as f64 * n.ln()
    };
    let gain = bic(&fewer, kk - 1) - bic(&fit, kk);
    for (delta_bic, want) in [
        (gain - 0.5, GmmWait::Moving),
        (gain + 0.5, GmmWait::NotSeparated),
    ] {
        let mut cfg = base.clone();
        cfg.delta_bic = delta_bic;
        let (g, ..) = tried(cfg, &xs);
        assert_eq!(g.wait(), Some(want), "{delta_bic} against {gain}");
    }
}

/// Past the BIC and the held-out test the start waits while the new fit
/// gains more than `3 p / n` of log-likelihood a row on the rows the last
/// try did not see, and starts where it gains less.
#[test]
fn the_start_waits_while_the_fit_still_moves() {
    let (k, kk) = (2, 2);
    let n = 200;
    let xs = blobs(n, k, kk, 8.0, 9);
    let cfg = GmmCfg::new(k, kk, GmmCovariance::Diag);
    let (g, fit, fewer, floor) = tried(cfg.clone(), &xs);
    let top = mixture_loglik(&fit, &floor, &xs);
    let bound = 3.0 * cfg.params() as f64 / n as f64;
    // The last try's fit, its means moved by `shift`: the new fit gains
    // `top − ℓ(moved)` on rows none of which it saw.
    let moved = |shift: f64| {
        let mut f = fit.clone();
        f.means.iter_mut().for_each(|m| *m += shift);
        f
    };
    let gain = |shift: f64| top - mixture_loglik(&moved(shift), &floor, &xs);
    let shift_for = |want: f64| {
        let (mut lo, mut hi) = (0.0, 4.0);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if gain(mid) < want { lo = mid } else { hi = mid }
        }
        lo
    };
    // Gains below and above the bound, and above `(3 + p)/n`, which a
    // start that waits at all is past.
    let lower = (3.0 + cfg.params() as f64) / n as f64;
    assert!(lower < 0.7 * bound, "{lower} {bound}");
    for (want, starts) in [(0.7 * bound, true), (1.4 * bound, false)] {
        let mut h = g.clone();
        h.last_fit = Some((moved(shift_for(want)), 0));
        h.last_fewer = Some(fewer.clone());
        h.try_start();
        assert_eq!(h.started(), starts, "{want} {bound}: {:?}", h.wait());
        if !starts {
            assert_eq!(h.wait(), Some(GmmWait::Moving));
        }
    }
}

/// While the start waits, the state holds the fixed part and the buffer as
/// it stands.
#[test]
fn the_bytes_held_grow_with_the_buffer() {
    use crate::OnlineModel;
    let cfg = GmmCfg::new(2, 2, GmmCovariance::Full);
    let mut g = Gmm::new(cfg.clone()).unwrap();
    let fixed = cfg.fixed_bytes();
    for t in 0..5 {
        g.learn(&[f64::from(t), 0.0], 1.0, 1.0);
        assert_eq!(g.grown_bytes(), Some(fixed + 24 * (t as u64 + 1)));
    }
}

/// A state is refused where its components, its pooled matrix or the last
/// try's fits do not match its configuration.
#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    use GmmCovariance::{Diag, Full, Tied};
    let diag = || {
        let e = EwCovDiag::at_moments(3, 0.0, &[0.0; 3], &[0.0; 3]);
        Some(Comps::Diag(vec![e; 2]))
    };
    let full = || Some(Comps::Full(vec![EwCov::new(3); 2]));
    let new = |cov, kk| Gmm::new(GmmCfg::new(3, kk, cov)).unwrap();
    let with = |cov, comps: Option<Comps>| {
        let mut g = new(cov, 2);
        g.comps = comps;
        g.reg_floor = vec![1.0; 3];
        g
    };
    assert!(with(Diag, diag()).has_shape());
    assert!(with(Full, full()).has_shape());
    assert!(!with(Full, diag()).has_shape());
    assert!(!with(Full, Some(Comps::Full(vec![EwCov::new(3); 1]))).has_shape());
    assert!(!with(Full, Some(Comps::Full(vec![EwCov::new(2); 2]))).has_shape());

    // The last try's fits, of the tied covariance's `k × k`.
    let fit = |c: usize| Fit {
        weights: vec![0.5; c],
        means: vec![0.0; c * 3],
        covs: vec![0.0; 9],
        mass: vec![1.0; c],
        eff: vec![1.0; c],
    };
    let mut g = new(Tied, 2);
    g.buf_x = vec![0.0; 6];
    g.buf_w = vec![1.0; 2];
    g.last_fit = Some((fit(2), 2));
    g.last_fewer = Some(fit(1));
    assert!(g.has_shape());
    let breaks: [fn(&mut Gmm); 3] = [
        |g| g.last_fit.as_mut().unwrap().0.covs.truncate(6),
        |g| g.last_fit.as_mut().unwrap().1 = 3,
        |g| g.last_fewer.as_mut().unwrap().covs.push(0.0),
    ];
    for (i, change) in breaks.iter().enumerate() {
        let mut bad = g.clone();
        change(&mut bad);
        assert!(!bad.has_shape(), "{i}");
    }
    // One component has no fit of fewer.
    let mut one = new(Tied, 1);
    one.last_fewer = Some(fit(0));
    assert!(!one.has_shape());
}

/// Rows whose weighted squared distances all underflow to 0 give no start,
/// whichever row is drawn first: no second centre is drawn from weights that
/// are all 0.
#[test]
fn rows_whose_distances_underflow_give_no_start() {
    let mut cfg = GmmCfg::new(1, 2, GmmCovariance::Full);
    cfg.reg_covar = GmmRegCovar::Absolute(1e-6);
    let xs = [0.0, 0.0, 0.0, 1e-160];
    let ws = [1e-5; 4];
    for seed in 0..64 {
        let got = kmeanspp(&cfg, &xs, &ws, 2, &mut SplitMix64::new(seed), None);
        assert!(got.is_none(), "seed {seed}");
    }
}
