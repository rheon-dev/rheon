//! The transition counts' joint on rows whose likeliest state the chain
//! cannot reach (a transition of exactly 0), against the forward recursion
//! written from its definition in logarithms ([`forward`]).

use super::*;
use crate::OnlineModel;

const MEANS: [f64; 3] = [0.0, 1.0, 1000.0];

/// Three unit-variance states at `means`, on one feature.
fn cfg(means: [f64; 3], transition: Vec<f64>, params: &str, half_life: f64) -> HmmCfg {
    HmmCfg {
        n_features: 1,
        k: 3,
        decay: Decay::Halflife(half_life),
        covariance: HmmCovariance::Full,
        precision_prior: 1e-300,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: Some(transition),
        means: Some(means.to_vec()),
        covs: Some(vec![1.0; 3]),
        warm_rows: 20,
        seed_rule: SeedRule::First,
        seed: 0,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: Some(Box::new(HmmCfgExtras {
            params: Some(params.into()),
            ..Default::default()
        })),
    }
}

/// `ln Σ exp v`, `-inf` for no mass.
fn log_sum(v: impl IntoIterator<Item = f64>) -> f64 {
    let v: Vec<f64> = v.into_iter().collect();
    let top = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if top == f64::NEG_INFINITY {
        return top;
    }
    top + v.iter().map(|x| (x - top).exp()).sum::<f64>().ln()
}

/// The recursion's definition, every probability a logarithm: from the
/// uniform start, `ξ(i, j) ∝ p(i) Πᵢⱼ fⱼ(x)`, `p(j) = Σᵢ ξ(i, j)`, the counts
/// `N ← λN + wξ` and `Πᵢⱼ ∝ λNᵢⱼ + τ K Π₀ᵢⱼ` at `τ = 1`. The counts and the
/// filter after the rows.
fn forward(rows: &[(f64, f64)], means: [f64; 3], prior: &[f64], lam: f64) -> (Vec<f64>, Vec<f64>) {
    let mut n = vec![0.0f64; 9];
    let mut p = vec![-(3.0f64.ln()); 3];
    for &(x, w) in rows {
        n.iter_mut().for_each(|v| *v *= lam);
        let xi: Vec<f64> = (0..9)
            .map(|c| {
                let (i, j) = (c / 3, c % 3);
                let row: f64 = (0..3).map(|l| n[3 * i + l] + 3.0 * prior[3 * i + l]).sum();
                let pi = (n[c] + 3.0 * prior[c]) / row;
                // `ln fⱼ(x) − ln N(x | 0, 1)`: what is left out cancels.
                p[i] + pi.ln() + means[j] * (x - 0.5 * means[j])
            })
            .collect();
        let z = log_sum(xi.iter().cloned());
        for (n, v) in n.iter_mut().zip(&xi) {
            *n += w * (v - z).exp();
        }
        p = (0..3)
            .map(|j| log_sum((0..3).map(|i| xi[3 * i + j])) - z)
            .collect();
    }
    (n, p.iter().map(|v| v.exp()).collect())
}

/// To `1e-11`, a few rows of the reference's logarithms of size 800.
fn close(got: &[f64], want: &[f64], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-11 * (1.0 + w),
            "{what}, {i}: {g} for {w}"
        );
    }
}

/// No state leads to the third.
fn closed() -> Vec<f64> {
    [0.5, 0.5, 0.0].repeat(3)
}

/// The row at the third state's mean is 499,000 nats likelier there than in
/// the second, which is where the chain is: the row's weight goes to the
/// transitions into the second, and the next prediction reads them.
#[test]
fn a_row_likeliest_where_the_chain_cannot_go_still_counts() {
    for params in ["t", "tmc"] {
        let c = cfg(MEANS, closed(), params, f64::INFINITY);
        let mut m = Hmm::new(c).unwrap();
        assert_eq!(m.stabilized().is_some(), params == "tmc");
        let out = m.step(&[1000.0], &[], 1.0, 1.0);
        assert_eq!(&out.pred[3..6], &[0.5, 0.5, 0.0], "{params}");
        assert_eq!(m.filtered(), &[0.0, 1.0, 0.0], "{params}");
        let (n, _) = forward(&[(1000.0, 1.0)], MEANS, &closed(), 1.0);
        close(&m.a, &n, params);
        close(&n, &[0.0, 1.0 / 3.0, 0.0].repeat(3), "by hand");
    }
}

/// Streams that visit the third state's mean, a mean the chain can and
/// cannot reach, at depths about where a double ends: 745 nats, and 708
/// where one loses digits.
#[test]
fn the_counts_are_the_forward_recursions() {
    // From the third state only the third, and no way in.
    let shut = vec![0.5, 0.5, 0.0, 0.3, 0.7, 0.0, 0.0, 0.0, 1.0];
    // The third is reached from the second alone.
    let left_right = vec![0.6, 0.4, 0.0, 0.0, 0.6, 0.4, 0.0, 0.0, 1.0];
    for (what, prior) in [
        ("closed", closed()),
        ("shut", shut),
        ("left-right", left_right),
    ] {
        for third in [38.5, 39.0, 39.6, 40.0, 1000.0] {
            let means = [0.0, 1.0, third];
            let mut rows = vec![(0.0, 1.0), (0.4, 2.0), (third, 0.5), (1.0, 1.0)];
            if what == "left-right" {
                // Its filter leaves the first two for good at the third's mean:
                // a row back at theirs is weighed by a probability of e^-745,
                // which the filter's doubles do not hold.
                rows.truncate(3);
            }
            rows.push((third - 0.3, 1.5));
            if what != "left-right" {
                rows.extend([(0.7, 1.0), (0.5 * third, 1.0)]);
            }
            for half_life in [f64::INFINITY, 5.0] {
                let c = cfg(means, prior.clone(), "t", half_life);
                let lam = c.decay.factor(1.0);
                let mut m = Hmm::new(c).unwrap();
                for t in 0..rows.len() {
                    m.step(&[rows[t].0], &[], 1.0, rows[t].1);
                    let (n, p) = forward(&rows[..=t], means, &prior, lam);
                    let at = format!("{what}, third {third}, half-life {half_life}, row {t}");
                    close(&m.a, &n, &at);
                    close(m.filtered(), &p, &at);
                    let learned: f64 = m.a.iter().sum();
                    assert!((learned - m.n_eff()).abs() < 1e-12, "{at}: {learned}");
                }
            }
        }
    }
}

/// A row whose joint, about the largest density of all, is a normal double
/// keeps the bits of that reading, the likeliest state reachable or not.
#[test]
fn a_joint_in_the_doubles_keeps_its_bits() {
    for third in [2.0, 20.0, 38.4] {
        for prior in [closed(), vec![1.0 / 3.0; 9]] {
            let mut m = Hmm::new(cfg([0.0, 1.0, third], prior, "t", 7.0)).unwrap();
            for x in [0.3, third, 1.0] {
                let lam = m.cfg.decay.factor(1.0);
                let aged: Vec<f64> = m.a.iter().map(|v| v * lam).collect();
                let mut read = m.clone();
                read.a.clone_from(&aged);
                let pi = read.transition();
                let logf = m.log_densities(&[x]).unwrap();
                let top = logf.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let joint: Vec<f64> = (0..9)
                    .map(|c| m.p[c / 3] * pi[c] * (logf[c % 3] - top).exp())
                    .collect();
                let z = joint.iter().fold(0.0, |z, v| z + v);
                assert!(z >= f64::MIN_POSITIVE, "{third} {x}: {z:e}");
                m.step(&[x], &[], 1.0, 0.7);
                for ((a, j), got) in aged.iter().zip(&joint).zip(&m.a) {
                    assert_eq!(got.to_bits(), (a + 0.7 * j / z).to_bits(), "{third} {x}");
                }
            }
        }
    }
}
