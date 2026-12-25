//! A mixture's parameters, reads and scores against the Gaussian mixture's
//! own definition (`crate::oracle`), at three features and two components,
//! and the refusals and sizes of its settings.

use super::*;
use crate::oracle;
use crate::{EwCov, EwCovDiag};

use GmmCovariance::{Diag, Full, Spherical, Tied};

const K: usize = 3;
const FLOOR: [f64; K] = [0.1, 0.2, 0.3];
const WEIGHT: [f64; 2] = [5.0, 3.0];
const MEANS: [[f64; K]; 2] = [[0.5, -1.0, 2.0], [-2.0, 1.5, 0.0]];
const FULL: [[f64; K * K]; 2] = [
    [2.0, 0.5, 0.3, 0.5, 1.5, -0.2, 0.3, -0.2, 1.0],
    [1.0, -0.3, 0.1, -0.3, 2.0, 0.4, 0.1, 0.4, 3.0],
];
const VARS: [[f64; K]; 2] = [[2.0, 0.5, 1.0], [0.7, 3.0, 1.3]];

/// The floor each covariance type reads: spherical holds one scalar.
fn floor_of(cov: GmmCovariance) -> [f64; K] {
    if cov == Spherical {
        [FLOOR[0]; K]
    } else {
        FLOOR
    }
}

/// Component `j`'s whole covariance matrix, floor included.
fn matrix(cov: GmmCovariance, j: usize) -> Vec<f64> {
    let floor = floor_of(cov);
    let mut m = vec![0.0; K * K];
    for a in 0..K {
        for b in 0..K {
            m[a * K + b] = match cov {
                Full => FULL[j][a * K + b],
                Tied => FULL[0][a * K + b],
                Diag if a == b => VARS[j][a],
                Spherical if a == b => VARS[j].iter().sum::<f64>() / K as f64,
                _ => 0.0,
            };
        }
        m[a * K + a] += floor[a];
    }
    m
}

/// A started mixture holding the moments above.
fn started(cov: GmmCovariance) -> Gmm {
    let comps = match cov {
        Full => Comps::Full(
            (0..2)
                .map(|j| EwCov::at_moments(K, WEIGHT[j], &MEANS[j], &FULL[j]))
                .collect(),
        ),
        Diag => Comps::Diag(
            (0..2)
                .map(|j| EwCovDiag::at_moments(K, WEIGHT[j], &MEANS[j], &VARS[j]))
                .collect(),
        ),
        Spherical => Comps::Spherical(
            (0..2)
                .map(|j| EwCovDiag::at_moments(K, WEIGHT[j], &MEANS[j], &VARS[j]))
                .collect(),
        ),
        Tied => Comps::Tied {
            comps: (0..2)
                .map(|j| EwCovDiag::at_moments(K, WEIGHT[j], &MEANS[j], &VARS[j]))
                .collect(),
            pooled: (0..K)
                .flat_map(|i| (0..=i).map(move |j| FULL[0][i * K + j]))
                .collect(),
            total: None,
            dev: Default::default(),
        },
    };
    let mut g = Gmm::new(GmmCfg::new(K, 2, cov)).unwrap();
    g.comps = Some(comps);
    g.reg_floor = floor_of(cov).to_vec();
    g
}

fn close(a: f64, b: f64) {
    assert!(
        (a - b).abs() <= 1e-10 * (1.0 + b.abs()),
        "{a} is not {b}, off by {}",
        a - b
    );
}

/// The covariance numbers of a type's [`Fit`] layout, floor included or not.
fn covs(cov: GmmCovariance, floored: bool) -> Vec<f64> {
    let floor = floor_of(cov);
    let at = |j: usize, a: usize, b: usize| {
        matrix(cov, j)[a * K + b] - if floored || a != b { 0.0 } else { floor[a] }
    };
    match cov {
        Full => (0..2)
            .flat_map(|j| (0..K * K).map(move |i| (j, i)))
            .map(|(j, i)| at(j, i / K, i % K))
            .collect(),
        Diag => (0..2)
            .flat_map(|j| (0..K).map(move |a| (j, a)))
            .map(|(j, a)| at(j, a, a))
            .collect(),
        Spherical => (0..2).map(|j| at(j, 0, 0)).collect(),
        Tied => (0..K * K).map(|i| at(0, i / K, i % K)).collect(),
    }
}

/// `parameters` reports each component's own covariance with the floor on its
/// diagonal (tied: the one shared matrix), its weight's share and its mean.
#[test]
fn parameters_add_the_floor_to_each_components_own_covariance() {
    for cov in [Full, Diag, Spherical, Tied] {
        let fit = started(cov).parameters().expect("started");
        let total: f64 = WEIGHT.iter().sum();
        for (got, w) in fit.weights.iter().zip(WEIGHT) {
            close(*got, w / total);
        }
        assert_eq!(fit.means, MEANS.concat(), "{cov:?}");
        let want = covs(cov, true);
        assert_eq!(fit.covs.len(), want.len(), "{cov:?}");
        for (got, want) in fit.covs.iter().zip(&want) {
            close(*got, *want);
        }
    }
}

/// The mixture's log-density of `x` and the responsibilities, from the
/// definition: `ln Σ_j π_j N(x; μ_j, Σ_j)`.
fn mixture(cov: GmmCovariance, x: &[f64]) -> (Vec<f64>, f64) {
    let total: f64 = WEIGHT.iter().sum();
    let terms: Vec<f64> = (0..2)
        .map(|j| {
            let d: Vec<f64> = x.iter().zip(MEANS[j]).map(|(x, m)| x - m).collect();
            (WEIGHT[j] / total).ln() + oracle::gaussian_log_density(&matrix(cov, j), &d)
        })
        .collect();
    let sum: f64 = terms.iter().map(|t| t.exp()).sum();
    (terms.iter().map(|t| t.exp() / sum).collect(), sum.ln())
}

const ROWS: [[f64; K]; 4] = [
    [0.4, -0.8, 1.5],
    [-1.6, 1.0, 0.4],
    [0.0, 0.0, 0.0],
    [2.0, 2.0, -1.0],
];

/// A row's read is the mixture's density, responsibilities and the
/// Mahalanobis distance to the most responsible component.
#[test]
fn the_read_of_a_row_is_the_mixtures_definition() {
    for cov in [Full, Diag, Spherical, Tied] {
        let g = started(cov);
        for x in ROWS {
            let got = g.read(&x).expect("read");
            let (resp, ll) = mixture(cov, &x);
            close(got.log_density, ll);
            for (a, b) in got.resp.iter().zip(&resp) {
                close(*a, *b);
            }
            let j = got.cluster;
            assert_eq!(resp[j], resp.iter().copied().fold(0.0, f64::max), "{cov:?}");
            let d: Vec<f64> = x.iter().zip(MEANS[j]).map(|(x, m)| x - m).collect();
            close(got.dist, oracle::quad_form(&matrix(cov, j), &d).sqrt());
        }
    }
}

/// The mean log-density of weighted rows under a fit, floor added to its
/// covariances, is the weighted mean of the mixture's log-densities.
#[test]
fn the_mean_log_likelihood_is_the_weighted_mean_of_the_mixture_densities() {
    let total: f64 = WEIGHT.iter().sum();
    let ws = [1.0, 2.0, 0.5, 3.0];
    let xs: Vec<f64> = ROWS.concat();
    for cov in [Full, Diag, Spherical, Tied] {
        let fit = Fit {
            weights: WEIGHT.iter().map(|w| w / total).collect(),
            means: MEANS.concat(),
            covs: covs(cov, false),
            mass: WEIGHT.to_vec(),
            eff: WEIGHT.to_vec(),
        };
        let cfg = GmmCfg::new(K, 2, cov);
        let got = mean_loglik(&cfg, &floor_of(cov), &fit, &xs, &ws);
        let want: f64 = ROWS
            .iter()
            .zip(ws)
            .map(|(x, w)| w * mixture(cov, x).1)
            .sum::<f64>()
            / ws.iter().sum::<f64>();
        close(got, want);
    }
}

/// A component of no weight is never factorized: one whose covariance could
/// not be does not fail the others' scorers.
#[test]
fn a_component_of_no_weight_is_not_factorized() {
    let cfg = GmmCfg::new(2, 2, Full);
    let covs = [1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, -1.0];
    assert!(Scorer::all(&cfg, &[0.0; 2], &covs, &[1.0, 0.0]).is_some());
    assert!(Scorer::all(&cfg, &[0.0; 2], &covs, &[1.0, 1.0]).is_none());
}

/// The refusals of the settings, on both sides of each limit.
#[test]
fn a_setting_out_of_range_is_refused() {
    let ok = |change: fn(&mut GmmCfg)| {
        let mut cfg = GmmCfg::new(2, 2, Diag);
        change(&mut cfg);
        cfg.check().is_ok()
    };
    assert!(ok(|_| {}));
    assert!(!ok(|c| c.n_init = 0));
    assert!(!ok(|c| c.max_iter = 0));
    assert!(!ok(|c| c.min_weight = -1.0));
    assert!(!ok(|c| c.min_weight = f64::INFINITY));
    assert!(!ok(|c| c.min_weight = f64::NAN));
    assert!(ok(|c| c.min_weight = 0.0));
    assert!(!ok(|c| c.tol = 0.0));
    assert!(!ok(|c| c.tol = -1.0));
    assert!(!ok(|c| c.tol = f64::INFINITY));
    assert!(!ok(|c| c.tol = f64::NAN));
}

/// The shape sizes `3 K + K k + p_cov` numbers, held three times; a cap of
/// the fixed part and one row passes the first refusal and fails for the
/// rows the start needs, and one byte less fails the first.
#[test]
fn the_cap_holds_the_fixed_part_and_a_row() {
    let mut cfg = GmmCfg::new(3, 2, Diag);
    assert_eq!(cfg.fixed_bytes(), 3 * 8 * (3 * 2 + 2 * 3 + 2 * 3));
    let (fixed, row) = (cfg.fixed_bytes(), cfg.row_bytes());
    cfg.max_state_bytes = fixed + row - 1;
    let under = cfg.check().unwrap_err();
    assert!(under.contains("in their parameters"), "{under}");
    cfg.max_state_bytes = fixed + row;
    let at = cfg.check().unwrap_err();
    assert!(at.contains("buffer holds 1 rows"), "{at}");
}

/// A `reg_covar` of the wrong type says what it takes.
#[test]
fn a_reg_covar_of_the_wrong_type_says_what_it_takes() {
    let bytes = rmp_serde::to_vec(&true).unwrap();
    let err = rmp_serde::from_slice::<GmmRegCovar>(&bytes)
        .unwrap_err()
        .to_string();
    assert!(err.contains("a number, or \"scale\""), "{err}");
}
