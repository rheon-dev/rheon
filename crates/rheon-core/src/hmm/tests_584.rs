//! Review 584's `hmm` findings (M2), each test written before its fix: it
//! failed on the build before it, for the review's reason.

use super::*;
use crate::OnlineModel;

fn cfg(d: usize) -> HmmCfg {
    HmmCfg {
        n_features: d,
        k: 2,
        decay: Decay::Halflife(50.0),
        covariance: Covariance::Full,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: None,
        covs: None,
        warm_rows: 10,
        seed_rule: SeedRule::First,
        seed: 7,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    }
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64)
}

/// M2-4: at `means_weight = 0` the given means weigh nothing, so the
/// first learned row's step has `a = 0, b = 1` and every state with any
/// posterior took that row as its mean: after one row all the means were
/// equal. A weight of 0 is refused, by name and with the reason, in every
/// shape; the default weight keeps the states apart.
#[test]
fn a_means_weight_of_zero_is_refused() {
    for covariance in [
        Covariance::Full,
        Covariance::Diagonal,
        Covariance::Spherical,
    ] {
        let with = |mw: Option<f64>| HmmCfg {
            covariance,
            means: Some(vec![-1.0, 1.0]),
            covs: Some(vec![1.0, 1.0]),
            extras: mw.map(|mw| {
                Box::new(HmmCfgExtras {
                    means_weight: Some(mw),
                    ..Default::default()
                })
            }),
            ..cfg(1)
        };
        let e = Hmm::new(with(Some(0.0))).unwrap_err();
        assert!(e.contains("means_weight must be finite and above 0"), "{e}");
        let mut m = Hmm::new(with(None)).unwrap();
        m.step(&[0.3], &[], 1.0, 1.0);
        let (a, b) = (m.state_means(0)[0], m.state_means(1)[0]);
        assert!((a - b).abs() > 0.5, "{covariance:?}: {a} {b}");
    }
}

/// M2-5: `warm_rows` sized a buffer nothing held, where `kmeans` holds
/// its own to [`crate::KMeans::WARM_BUDGET_MIB`] when the spec is built. A
/// `warm_rows` past it is refused in `kmeans`' words; the largest that fits
/// is taken.
#[test]
fn warm_rows_past_the_warm_up_budget_is_refused() {
    let d = 50;
    let row = crate::KMeans::warm_mib(1, d);
    let most = (crate::KMeans::WARM_BUDGET_MIB / row).floor() as usize;
    let e = Hmm::new(HmmCfg {
        warm_rows: 1_000_000_000,
        ..cfg(d)
    })
    .unwrap_err();
    assert!(e.contains("which seed the states, would take"), "{e}");
    assert!(
        e.contains(&format!("Set warm_rows to {most} or below")),
        "{e}"
    );
    assert!(
        Hmm::new(HmmCfg {
            warm_rows: most + 1,
            ..cfg(d)
        })
        .is_err()
    );
    assert!(
        Hmm::new(HmmCfg {
            warm_rows: most,
            ..cfg(d)
        })
        .is_ok()
    );
    // A warm-up over a span is held as the rows come, not here.
    assert!(
        Hmm::new(HmmCfg {
            warm_rows: 1_000_000_000,
            warm_clock: Some(5.0),
            ..cfg(d)
        })
        .is_ok()
    );
}

/// Batch forward-backward over `f` (each row's state densities) with each
/// row's own matrix `pis[s]`, from a uniform start, as the filter starts:
/// `γ_{s|t}` for every `s <= t`. The definition, written out.
fn forward_backward(f: &[Vec<f64>], pis: &[Vec<f64>], k: usize) -> Vec<Vec<f64>> {
    let n = f.len();
    let norm = |v: &mut Vec<f64>| {
        let s: f64 = v.iter().sum();
        v.iter_mut().for_each(|x| *x /= s);
    };
    let mut alpha: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut prev = vec![1.0 / k as f64; k];
    for s in 0..n {
        let mut a: Vec<f64> = (0..k)
            .map(|l| (0..k).map(|i| prev[i] * pis[s][i * k + l]).sum::<f64>() * f[s][l])
            .collect();
        norm(&mut a);
        prev = a.clone();
        alpha.push(a);
    }
    let mut beta = vec![vec![1.0; k]; n];
    for s in (1..n).rev() {
        let mut b: Vec<f64> = (0..k)
            .map(|i| {
                (0..k)
                    .map(|j| pis[s][i * k + j] * f[s][j] * beta[s][j])
                    .sum()
            })
            .collect();
        norm(&mut b);
        beta[s - 1] = b;
    }
    (0..n)
        .map(|s| {
            let mut g: Vec<f64> = (0..k).map(|i| alpha[s][i] * beta[s][i]).collect();
            norm(&mut g);
            g
        })
        .collect()
}

/// M2-1: under `tvtp` each row's matrix is `softmax(A + B·z_t)`, so the
/// smoothed posterior of row `t − L` reads `Π(z_{t−L+1}) .. Π(z_t)` in its
/// backward pass; the smoother read row `t`'s for every step. Held to
/// batch forward-backward with each row's own matrix, at fixed parameters
/// (the review's stream: two states, `B = [[3, −3], [−3, 3]]`, `z = ±1`, lag
/// 3, 40 rows; the build before was off by up to 0.9997).
#[test]
fn the_smoother_reads_each_lagged_row_through_its_own_tvtp_matrix() {
    let (k, lag) = (2usize, 3usize);
    let (a, b) = (vec![0.0; 4], vec![3.0, -3.0, -3.0, 3.0]);
    let ridge = 1e-3;
    let mut m = Hmm::new(HmmCfg {
        learn: false,
        means: Some(vec![-1.0, 1.0]),
        covs: Some(vec![1.0, 1.0]),
        tvtp: Some((a.clone(), b.clone())),
        extras: Some(Box::new(HmmCfgExtras {
            smooth_lag: Some(lag),
            ..Default::default()
        })),
        ..cfg(1)
    })
    .unwrap();
    let mut rng = 11u64;
    let (mut f, mut pis) = (Vec::new(), Vec::new());
    let mut worst: f64 = 0.0;
    for t in 0..40 {
        let z = if lcg(&mut rng) < 0.5 { -1.0 } else { 1.0 };
        let x = 2.0 * lcg(&mut rng) - 1.0;
        pis.push(
            (0..k * k)
                .map(|rc| {
                    let r = rc / k;
                    let den: f64 = (0..k)
                        .map(|c| (a[r * k + c] + b[r * k + c] * z).exp())
                        .sum();
                    (a[rc] + b[rc] * z).exp() / den
                })
                .collect::<Vec<f64>>(),
        );
        f.push(
            [-1.0, 1.0]
                .iter()
                .map(|mu: &f64| (-0.5 * (x - mu).powi(2) / (1.0 + ridge)).exp())
                .collect::<Vec<f64>>(),
        );
        let out = m.step(&[x], &[Some(z)], 1.0, 1.0).pred;
        let sm = &out[out.len() - k..];
        if t < lag {
            assert!(sm.iter().all(|v| v.is_nan()), "row {t}");
            continue;
        }
        let want = &forward_backward(&f, &pis, k)[t - lag];
        for c in 0..k {
            worst = worst.max((sm[c] - want[c]).abs());
        }
    }
    assert!(worst < 1e-12, "worst {worst}");
}

/// M2-8: the ring kept likelihoods scaled about the row's largest density,
/// so a row 1,250 nats nearer a state the chain cannot reach left every
/// reachable state's 0: the anchor's step failed, kept a stale anchor, and
/// the smoother reported a label beside a null posterior. Three states,
/// left to right with no way back, the chain in the last: the row near the
/// first is still read, in the last state, and every label reported has a
/// posterior.
#[test]
fn a_row_near_a_state_the_chain_cannot_reach_is_smoothed() {
    let lag = 2;
    let mut m = Hmm::new(HmmCfg {
        k: 3,
        learn: false,
        transition_prior: 0.0,
        transition: Some(vec![0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 1.0]),
        means: Some(vec![0.0, 25.0, 50.0]),
        covs: Some(vec![1.0, 1.0, 1.0]),
        extras: Some(Box::new(HmmCfgExtras {
            smooth_lag: Some(lag),
            ..Default::default()
        })),
        ..cfg(1)
    })
    .unwrap();
    let mut smoothed = crate::Smoothed::default();
    let mut emitted = 0;
    for (t, x) in [50.0, 50.0, 50.0, 0.0, 50.0, 50.0, 50.0]
        .into_iter()
        .enumerate()
    {
        let out = m.step(&[x], &[], 1.0, 1.0).pred;
        let sm = &out[out.len() - 3..];
        assert!(m.smoothed_into(&mut smoothed));
        assert_eq!(
            smoothed.emitted[0],
            sm.iter().all(|v| v.is_finite()),
            "row {t}"
        );
        if t >= lag {
            assert!(
                sm[0] == 0.0 && sm[1] < 1e-100 && sm[2] == 1.0,
                "row {t}: {sm:?}"
            );
            emitted += 1;
        }
    }
    assert_eq!(emitted, 5);
}

/// M2-9: one `max_state_bytes` capped both the smoother (256 KB by default)
/// and a warm-up over a span (256 MiB by default, above the option's 64 MiB
/// ceiling), so a cap sized for a smoother cut the warm-up a
/// thousandfold. It caps the smoother alone; the warm-up is held to
/// `kmeans`' budget, as `kmeans` holds its own, and a cap without a
/// smoother is refused, saying so.
#[test]
fn max_state_bytes_caps_the_smoother_and_not_the_warm_up() {
    let with = |lag: Option<usize>| HmmCfg {
        warm_clock: Some(86_400.0),
        extras: Some(Box::new(HmmCfgExtras {
            smooth_lag: lag,
            max_state_bytes: Some(1_000_000),
            ..Default::default()
        })),
        ..cfg(20)
    };
    let m = Hmm::new(with(Some(5000))).unwrap();
    assert_eq!(m.warm_cap(), 256 * 1024 * 1024);
    let e = Hmm::new(with(None)).unwrap_err();
    assert!(
        e.contains("max_state_bytes caps the fixed-lag smoother's bytes"),
        "{e}"
    );
    // The smoother is still held to it.
    let e = Hmm::new(with(Some(100_000))).unwrap_err();
    assert!(e.contains("past max_state_bytes of 1000000"), "{e}");
}
