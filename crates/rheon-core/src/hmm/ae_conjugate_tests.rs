//! A state's density under a conjugate covariance prior, from its stored
//! statistics: `v = (prior + W S) / max(offset + G, 1e-5)`, the offset the
//! prior's weight past its shape's own count, with `W` and `G` aged before the
//! read. The full and tied matrices' densities are computed by `faer`'s LU and
//! eigensolver.

use super::*;
use crate::OnlineModel;
use crate::hmm::options::HmmCfgExtras;
use crate::oracle;

const D: usize = 2;
const K: usize = 2;

fn cfg(covariance: HmmCovariance, prior: Option<Vec<f64>>, weight: Option<f64>) -> HmmCfg {
    let spherical = covariance == HmmCovariance::Spherical;
    HmmCfg {
        n_features: D,
        k: K,
        decay: Decay::Halflife(f64::INFINITY),
        covariance,
        precision_prior: 0.3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: Some(vec![-1.0, -0.5, 1.0, 0.5]),
        covs: Some(if spherical {
            vec![1.5, 2.5]
        } else {
            vec![1.5, 0.2, 0.2, 1.0, 2.0, -0.3, -0.3, 1.2]
        }),
        warm_rows: 4,
        seed_rule: SeedRule::First,
        seed: 1,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: Some(Box::new(HmmCfgExtras {
            covariance_prior: prior,
            covariance_weight: weight,
            // A prior is only read where covariances are learned.
            params: Some("tmc".into()),
            ..Default::default()
        })),
    }
}

fn row(i: usize) -> [f64; D] {
    [
        ((i * 7) % 11) as f64 / 4.0 - 1.2,
        ((i * 5) % 9) as f64 / 3.0 - 1.1,
    ]
}

fn fed(c: HmmCfg, rows: usize) -> Hmm {
    let mut m = Hmm::new(c).unwrap();
    for i in 0..rows {
        m.step(&row(i), &[], 1.0, [1.0, 0.5, 2.0][i % 3]);
    }
    m
}

/// State `s`'s weight and co-moments, whole matrix for the full shapes.
fn stats(m: &Hmm, s: usize) -> (f64, Vec<f64>) {
    if let Some(c) = m.states.get(s) {
        return (c.n_eff(), c.comoments().to_full());
    }
    if let Some(c) = m.diag_states.get(s) {
        return (c.n_eff(), (0..D).map(|i| c.var(i)).collect());
    }
    let c = &m.spherical_states()[s];
    (c.n_eff(), vec![c.var()])
}

fn means(m: &Hmm, s: usize) -> Vec<f64> {
    if m.spherical_states().is_empty() {
        m.state_means(s).to_vec()
    } else {
        (0..D)
            .map(|i| -m.spherical_states()[s].deviation(i, 0.0))
            .collect()
    }
}

/// The prior's entry: what is given, or `precision_prior` on the diagonal.
fn prior_at(prior: &Option<Vec<f64>>, s: usize, i: usize, j: usize, shape: HmmCovariance) -> f64 {
    let Some(v) = prior else {
        return if i == j { 0.3 } else { 0.0 };
    };
    match shape {
        HmmCovariance::Spherical => v[if v.len() == 1 { 0 } else { s }],
        HmmCovariance::Diagonal => match v.len() {
            1 => v[0],
            n if n == D => v[i],
            _ => v[s * D + i],
        },
        _ => match v.len() {
            1 if i == j => v[0],
            1 => 0.0,
            n if n == D * D => v[i * D + j],
            _ => v[s * D * D + i * D + j],
        },
    }
}

/// The log density of `x` under each state, from the definition.
fn want(m: &Hmm, c: &HmmCfg, x: &[f64], age: f64) -> Vec<f64> {
    let shape = c.covariance;
    let ex = c.extras.as_deref().unwrap();
    let (prior, weight) = (&ex.covariance_prior, ex.covariance_weight);
    let own = match shape {
        HmmCovariance::Spherical | HmmCovariance::Diagonal => 1.0,
        _ => D as f64,
    };
    let offset = (weight.unwrap_or(own) - own).max(0.0);
    let pre_first = m.n_eff == 0.0;
    let covs = c.covs.as_ref().unwrap();
    let g: Vec<f64> = m.data_w().iter().map(|g| age * g).collect();
    let base = -0.5 * D as f64 * std::f64::consts::TAU.ln();
    let tied: Vec<f64> = if shape != HmmCovariance::Shared {
        Vec::new()
    } else {
        let total: f64 = g.iter().sum();
        let mut a = vec![0.0; D * D];
        for i in 0..D {
            for j in 0..D {
                a[i * D + j] = if pre_first {
                    (0..K).map(|s| covs[s * D * D + i * D + j]).sum::<f64>() / K as f64
                } else {
                    let mut num = prior_at(prior, 0, i, j, shape);
                    for s in 0..m.states.len() {
                        let (w, cm) = stats(m, s);
                        num += age * w * cm[i * D + j];
                    }
                    num / (offset + total).max(1e-5)
                };
            }
        }
        a
    };
    (0..K)
        .map(|s| {
            let (w, cm) = stats(m, s);
            let (w, denom) = (age * w, (offset + g[s]).max(1e-5));
            let dv: Vec<f64> = x.iter().zip(means(m, s)).map(|(x, mu)| x - mu).collect();
            let positive = |num: f64, fallback: f64| {
                if num > 0.0 { num / denom } else { fallback }
            };
            match shape {
                HmmCovariance::Spherical => {
                    let v = if pre_first {
                        covs[s]
                    } else {
                        positive(prior_at(prior, s, 0, 0, shape) + w * cm[0], covs[s])
                    };
                    let q: f64 = dv.iter().map(|d| d * d / v).sum();
                    base - 0.5 * D as f64 * v.ln() - 0.5 * q
                }
                HmmCovariance::Diagonal => {
                    let mut out = base;
                    for i in 0..D {
                        let given = covs[s * D * D + i * D + i];
                        let v = if pre_first {
                            given
                        } else {
                            positive(prior_at(prior, s, i, i, shape) + w * cm[i], given)
                        };
                        out -= 0.5 * (v.ln() + dv[i] * dv[i] / v);
                    }
                    out
                }
                _ => {
                    let mut a = vec![0.0; D * D];
                    for i in 0..D {
                        for j in 0..D {
                            a[i * D + j] = if pre_first {
                                covs[s * D * D + i * D + j]
                            } else {
                                (prior_at(prior, s, i, j, shape) + w * cm[i * D + j]) / denom
                            };
                        }
                    }
                    if !pre_first && (0..D).all(|i| a[i * D + i] <= 0.0) {
                        for i in 0..D {
                            a[i * D + i] = covs[s * D * D + i * D + i];
                        }
                    }
                    if shape == HmmCovariance::Shared {
                        a.clone_from(&tied);
                    }
                    let log_det: f64 = oracle::sym_eigen(&a).0.iter().map(|e| e.ln()).sum();
                    base - 0.5 * log_det - 0.5 * oracle::quad_form(&a, &dv)
                }
            }
        })
        .collect()
}

fn check(m: &Hmm, c: &HmmCfg, x: &[f64], age: f64, what: &str) {
    let mut work = RowWork::default();
    assert!(m.conjugate_log_densities_into(x, age, &mut work), "{what}");
    for (s, (got, want)) in work.logf.iter().zip(want(m, c, x, age)).enumerate() {
        let near = 1e-9 * want.abs().max(1.0);
        assert!(
            (got - want).abs() <= near,
            "{what}, state {s}: {got} {want}"
        );
    }
}

fn priors(shape: HmmCovariance) -> Vec<Option<Vec<f64>>> {
    let block = |a: f64| vec![a, 0.1, 0.1, a + 0.2];
    let mut out = vec![None, Some(vec![0.7])];
    match shape {
        HmmCovariance::Spherical => out.push(Some(vec![0.4, 0.9])),
        HmmCovariance::Diagonal => {
            out.push(Some(vec![0.4, 0.9]));
            out.push(Some(vec![0.4, 0.9, 1.3, 0.2]));
        }
        HmmCovariance::Full => {
            out.push(Some(block(0.5)));
            out.push(Some([block(0.5), block(1.5)].concat()));
        }
        HmmCovariance::Shared => out.push(Some(block(0.5))),
    }
    out
}

const SHAPES: [HmmCovariance; 4] = [
    HmmCovariance::Spherical,
    HmmCovariance::Diagonal,
    HmmCovariance::Full,
    HmmCovariance::Shared,
];

/// Before the first row the given covariances are read; after it, the prior
/// with each state's statistics, at every form of the prior and weight.
#[test]
fn every_prior_reads_its_state_s_statistics() {
    for shape in SHAPES {
        for prior in priors(shape) {
            for weight in [None, Some(0.5), Some(5.5)] {
                // Neither given: the states learn under the usual ridge.
                if prior.is_none() && weight.is_none() {
                    continue;
                }
                let c = cfg(shape, prior.clone(), weight);
                for rows in [0, 1, 9] {
                    let m = fed(c.clone(), rows);
                    let what = format!("{shape:?} {prior:?} {weight:?} {rows}");
                    check(&m, &c, &[0.4, -0.3], 1.0, &what);
                    check(&m, &c, &[-1.6, 1.1], 0.25, &what);
                }
            }
        }
    }
}

/// A numerator of 0, from a prior of 0 and no spread, reads the given
/// covariance; weights aged to 0 hold the denominator at `1e-5`.
#[test]
fn a_prior_of_zero_and_a_weight_of_zero_are_held() {
    for shape in SHAPES {
        let zero = match shape {
            HmmCovariance::Spherical | HmmCovariance::Diagonal => vec![0.0],
            _ => vec![0.0; D * D],
        };
        let c = cfg(shape, Some(zero), None);
        // One row: no state has any spread yet.
        let m = fed(c.clone(), 1);
        if shape != HmmCovariance::Shared {
            check(&m, &c, &[0.4, -0.3], 0.0, "no spread");
        }
        let c = cfg(shape, Some(vec![0.7]), None);
        let m = fed(c.clone(), 6);
        check(&m, &c, &[0.4, -0.3], 0.0, "aged to nothing");
    }
}

/// Under stabilized forgetting a spherical state's variance is its own and the
/// prior's, `(W s + P₀ ψ₀ g) / (W + P₀)`, `g` the state's shape where unequal
/// covariances were given.
#[test]
fn a_stabilized_sphere_blends_its_variance_with_the_prior_s() {
    for covs in [None, Some(vec![1.0, 4.0])] {
        let mut c = cfg(HmmCovariance::Spherical, None, None);
        c.extras = None;
        if covs.is_none() {
            (c.means, c.warm_rows) = (None, 6);
        }
        let shaped = covs.is_some();
        c.covs = covs;
        c.decay = Decay::Halflife(30.0);
        let m = fed(c, 25);
        let st = m.stabilized().expect("a learning sphere is stabilized");
        assert_eq!(st.shape().is_some(), shaped);
        let x = [0.4, -0.3];
        let got = m.log_densities(&x).unwrap();
        for (s, &got_s) in got.iter().enumerate() {
            let sp = &m.spherical_states()[s];
            let (w, p0) = (sp.n_eff(), st.prior_rows);
            let g = st.shape().map_or(1.0, |sh| sh.diag(s)[0]);
            let v = (w * sp.var() + p0 * st.psi()[0] * g) / (w + p0);
            let sq: f64 = (0..D).map(|i| sp.deviation(i, x[i]).powi(2)).sum();
            let want = -std::f64::consts::TAU.ln() - v.ln() - 0.5 * sq / v;
            assert!((got_s - want).abs() < 1e-12, "{shaped} {s}: {got_s} {want}");
        }
    }
}

/// Over three features the full and tied matrices are the prior's and the
/// state's co-moments entry by entry, and their densities the Gaussian's.
#[test]
fn a_matrix_over_three_features_is_read_entry_by_entry() {
    for shape in [HmmCovariance::Full, HmmCovariance::Shared] {
        let mut c = cfg(shape, Some(vec![0.7]), None);
        c.n_features = 3;
        c.means = Some(vec![-1.0, -0.5, 0.0, 1.0, 0.5, 0.2]);
        let block = [1.5, 0.2, 0.1, 0.2, 1.0, 0.0, 0.1, 0.0, 2.0];
        c.covs = Some([block, block].concat());
        let mut m = Hmm::new(c).unwrap();
        for i in 0..11 {
            let x = [row(i)[0], row(i)[1], ((i * 3) % 7) as f64 / 3.0 - 1.0];
            m.step(&x, &[], 1.0, 1.0);
        }
        let x = [0.4, -0.3, 0.2];
        let got = m.log_densities(&x).unwrap();
        let moments: Vec<(f64, Vec<f64>)> = (0..K).map(|s| stats(&m, s)).collect();
        for (s, &got_s) in got.iter().enumerate() {
            let shared = shape == HmmCovariance::Shared;
            let of: Vec<usize> = if shared { (0..K).collect() } else { vec![s] };
            let total: f64 = of.iter().map(|&s| m.data_w()[s]).sum();
            let mut a = vec![0.0; 9];
            for (ij, v) in a.iter_mut().enumerate() {
                let prior = if ij % 4 == 0 { 0.7 } else { 0.0 };
                let sum: f64 = of.iter().map(|&s| moments[s].0 * moments[s].1[ij]).sum();
                *v = (prior + sum) / total.max(1e-5);
            }
            let dv: Vec<f64> = x.iter().zip(means(&m, s)).map(|(x, mu)| x - mu).collect();
            let log_det: f64 = oracle::sym_eigen(&a).0.iter().map(|e| e.ln()).sum();
            let want = -1.5 * std::f64::consts::TAU.ln()
                - 0.5 * log_det
                - 0.5 * oracle::quad_form(&a, &dv);
            assert!((got_s - want).abs() < 1e-9, "{shape:?} {s}: {got_s} {want}");
        }
    }
}

/// A matrix per state is read for its own state, entry by entry, over three
/// features.
#[test]
fn a_prior_matrix_per_state_is_each_state_s_own() {
    let blocks: Vec<f64> = (0..18).map(|i| i as f64 + 100.0).collect();
    let mut c = cfg(HmmCovariance::Full, Some(blocks.clone()), None);
    c.n_features = 3;
    for s in 0..K {
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(
                    c.covariance_prior_matrix(s, i, j),
                    blocks[s * 9 + i * 3 + j]
                );
            }
        }
    }
    // One matrix for every state, one value on the diagonal, and none.
    c.extras.as_deref_mut().unwrap().covariance_prior = Some(blocks[..9].to_vec());
    assert_eq!(c.covariance_prior_matrix(1, 1, 2), blocks[5]);
    c.extras.as_deref_mut().unwrap().covariance_prior = Some(vec![2.0]);
    assert_eq!(
        (
            c.covariance_prior_matrix(1, 2, 2),
            c.covariance_prior_matrix(1, 1, 2)
        ),
        (2.0, 0.0)
    );
    c.extras = None;
    assert_eq!(
        (
            c.covariance_prior_matrix(1, 2, 2),
            c.covariance_prior_matrix(1, 1, 2)
        ),
        (0.3, 0.0)
    );
}
