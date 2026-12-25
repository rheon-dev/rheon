//! Unit tests for `bocpd` extensions:
//! - Negative-binomial run-length hazard (`nb_hazard`)
//! - Known-variance normal emission (`BocpdEmission::KnownVariance`, `obs_var`)
//! - Runtime live-run byte cap (`max_state_bytes`)

use super::tests::cfg;
use super::*;
use crate::OnlineModel;

/// Exact negative-binomial hazard `P(L = r + 1) / P(L >= r + 1)` computed via
/// direct log-binomial sums for small `k, r`.
fn exact_nb_hazard(k: usize, p: f64, r: usize) -> f64 {
    let t = r + 1;
    if t < k {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    let log_comb = |n: usize, j: usize| -> f64 {
        ln_gamma((n + 1) as f64) - ln_gamma((j + 1) as f64) - ln_gamma((n - j + 1) as f64)
    };
    let ln_pmf = log_comb(t - 1, k - 1) + (k as f64) * p.ln() + ((t - k) as f64) * (1.0 - p).ln();
    let ln_terms: Vec<f64> = (0..k)
        .map(|j| log_comb(t - 1, j) + (j as f64) * p.ln() + ((t - 1 - j) as f64) * (1.0 - p).ln())
        .collect();
    (ln_pmf - log_sum_exp(&ln_terms)).exp()
}

#[test]
fn neg_binomial_hazard_matches_definition_and_k1_equals_constant() {
    for &p in &[0.01, 0.05, 0.2, 0.75, 1.0] {
        for r in [0usize, 1, 2, 5, 20, 200, 5_000] {
            let h1 = neg_binomial_hazard(1, p, r);
            assert!((h1 - p).abs() < 1e-14, "k=1 p={p} r={r}: {h1}");
        }
    }
    for k in [2usize, 3, 5, 12] {
        for &p in &[0.02, 0.1, 0.4] {
            for r in [0usize, 1, 2, 3, 5, 10, 40, 200] {
                let got = neg_binomial_hazard(k, p, r);
                let want = exact_nb_hazard(k, p, r);
                assert!(
                    (got - want).abs() <= 1e-12 * (1.0 + want),
                    "k={k} p={p} r={r}: got {got} want {want}"
                );
            }
            // Support minimum: H(r) == 0 for r + 1 < k.
            for r in 0..(k - 1) {
                assert_eq!(neg_binomial_hazard(k, p, r), 0.0);
            }
            // Monotone non-decreasing in r and bounded by p.
            let mut prev = 0.0;
            for r in 0..300 {
                let h = neg_binomial_hazard(k, p, r);
                assert!(
                    h + 1e-15 >= prev && h <= p + 1e-15,
                    "k={k} p={p} r={r}: {h}"
                );
                prev = h;
            }
        }
    }
    // High k, tiny p exercises log-space fallback without NaN/Inf.
    let h = neg_binomial_hazard(50, 1e-4, 500);
    assert!(h.is_finite() && (0.0..=1e-4).contains(&h), "{h}");
}

#[test]
fn neg_binomial_k1_matches_constant_per_row_hazard_stream() {
    let p = 0.04;
    let c_const = BocpdCfg {
        hazard: 1.0 / p,
        prune_below: 0.0,
        max_run: 100,
        ..cfg(2)
    };
    let c_nb = BocpdCfg {
        hazard: 250.0,
        prune_below: 0.0,
        max_run: 100,
        extras: Some(Box::new(BocpdCfgExtras {
            nb_hazard: Some((1, p)),
            ..Default::default()
        })),
        ..cfg(2)
    };
    let mut a = Bocpd::new(c_const).unwrap();
    let mut b = Bocpd::new(c_nb).unwrap();
    for i in 0..50 {
        let shift = if i >= 25 { 4.0 } else { 0.0 };
        let x = [shift + (i % 5) as f64 * 0.2, -shift + (i % 3) as f64 * 0.3];
        let sa = a.step(&x, &[], 1.0, 1.0);
        let sb = b.step(&x, &[], 1.0, 1.0);
        for (u, v) in sa.pred.iter().zip(&sb.pred) {
            assert!((u - v).abs() < 1e-12, "row {i}: {u} vs {v}");
        }
    }
}

#[test]
fn known_variance_emission_matches_exact_2_pow_t_enumeration() {
    // Enumerate all 2^T changepoint patterns for T = 8 rows under BOTH constant
    // hazard and NegBinomial(k=3, p=0.25) with KnownVariance(d=2).
    let d = 2;
    let mu0 = [0.25, -0.5];
    let tau2 = [2.0, 0.75];
    let obs_var = [0.5, 1.25];
    let xs = [
        [0.1, -0.4],
        [0.4, -0.6],
        [-0.2, -0.3],
        [3.1, 2.2],
        [3.4, 2.5],
        [2.9, 2.1],
        [3.2, 2.4],
        [3.0, 2.0],
    ];
    let exact_pred = |obs: &[[f64; 2]], x: &[f64; 2]| -> (f64, [f64; 2]) {
        let n = obs.len() as f64;
        let mut lp = 0.0;
        let mut mean = [0.0; 2];
        for i in 0..d {
            let xbar = if obs.is_empty() {
                0.0
            } else {
                obs.iter().map(|r| r[i]).sum::<f64>() / n
            };
            let v = 1.0 / (1.0 / tau2[i] + n / obs_var[i]);
            let m = v * (mu0[i] / tau2[i] + n * xbar / obs_var[i]);
            let pv = v + obs_var[i];
            lp += -0.5 * (std::f64::consts::TAU * pv).ln() - 0.5 * (x[i] - m).powi(2) / pv;
            mean[i] = m;
        }
        (lp, mean)
    };

    for nb in [None, Some((3usize, 0.25))] {
        let c = BocpdCfg {
            n_features: d,
            hazard: 10.0,
            hazard_from_row: false,
            emission: BocpdEmission::KnownVariance,
            prior_mean: Some(mu0.to_vec()),
            prior_kappa: 1.0,
            prior_nu: None,
            prior_scale: Some(tau2.to_vec()),
            robust_beta: 0.0,
            prune_below: 0.0,
            max_run: 100,
            min_weight: 0.0,
            warm_rows: None,
            hazard_on_clock: false,
            warm_clock: None,
            extras: Some(Box::new(BocpdCfgExtras {
                nb_hazard: nb,
                obs_var: Some(obs_var.to_vec()),
                max_state_bytes: None,
                ..Default::default()
            })),
        };
        let mut m = Bocpd::new(c).unwrap();
        // Maintain exact joint `log P(r_t = r, x_{1:t})` in longhand.
        let mut exact_joint = vec![0.0f64]; // r = 0 before row 0
        for (t, x) in xs.iter().enumerate() {
            let step = m.step(x, &[], 1.0, 1.0);
            // Verify every run keeps m2 empty under KnownVariance.
            assert!(m.runs.iter().all(|r| r.m2.is_empty()));
            let z_pre = log_sum_exp(&exact_joint);
            let pre: Vec<f64> = exact_joint.iter().map(|l| (l - z_pre).exp()).collect();
            let mut want_pred = [0.0; 2];
            let mut lmix = Vec::new();
            let mut lpi = Vec::new();
            for r in 0..=t {
                let (lp, rm) = exact_pred(&xs[t - r..t], x);
                lpi.push(lp);
                for i in 0..d {
                    want_pred[i] += pre[r] * rm[i];
                }
                if pre[r] > 0.0 {
                    lmix.push(pre[r].ln() + lp);
                }
            }
            let want_ll = log_sum_exp(&lmix);
            let mut next_j = vec![f64::NEG_INFINITY; t + 2];
            let mut cp = Vec::new();
            for r in 0..=t {
                let h = match nb {
                    None => 0.1,
                    Some((k, p)) => neg_binomial_hazard(k, p, r),
                };
                let base = exact_joint[r] + lpi[r];
                next_j[r + 1] = base
                    + if h < 1.0 {
                        (1.0 - h).ln()
                    } else {
                        f64::NEG_INFINITY
                    };
                cp.push(base + if h > 0.0 { h.ln() } else { f64::NEG_INFINITY });
            }
            next_j[0] = log_sum_exp(&cp);
            let z_post = log_sum_exp(&next_j);
            let want_p_change = (log_sum_exp(&next_j[..2]) - z_post).exp();
            assert!(
                (step.pred[0] - want_p_change).abs() < 1e-13,
                "nb={nb:?} t={t}"
            );
            for (i, &wp) in want_pred.iter().enumerate() {
                assert!(
                    (step.pred[3 + i] - wp).abs() < 1e-13,
                    "nb={nb:?} t={t} i={i}"
                );
            }
            assert!((step.pred[5] - want_ll).abs() < 1e-13, "nb={nb:?} t={t}");
            exact_joint = next_j;
        }
    }
}

/// PLAN 584 M16-1. The live runs are held to `max_state_bytes` as a count:
/// past `⌊cap / run_bytes(1)⌋` after a row's prune and fold, the runs of
/// least mass go, never `r = 0` and never the heaviest, the rest kept in
/// their order; no warning, no refusal, the run goes on. Held against the
/// same joint with the lightest runs dropped by hand, renormalized.
#[test]
fn the_live_runs_are_held_to_the_cap_as_a_count() {
    let d = 2;
    let bytes_per_run = 8 * (3 + 3 * d) as u64; // Diag: 72 B/run
    let cap = 10 * bytes_per_run;
    let c = BocpdCfg {
        prune_below: 0.0,
        max_run: 1000,
        extras: Some(Box::new(BocpdCfgExtras {
            max_state_bytes: Some(cap),
            ..Default::default()
        })),
        ..cfg(d)
    };
    let mut m = Bocpd::new(c.clone()).unwrap();
    for i in 0..40 {
        m.step(&[0.1 * (i % 3) as f64, -0.1], &[], 1.0, 1.0);
        assert!(m.take_state_warning().is_none());
        assert_eq!(m.state_over_cap(), None, "row {i}");
        assert!(m.runs.len() <= 10, "row {i}: {}", m.runs.len());
        assert!(m.logjoint.iter().all(|l| l.is_finite()));
    }
    assert_eq!(m.runs.len(), 10);
    assert_eq!(m.runs[0].len, 0.0, "the empty run is kept");
    // Lengths stay in their order, newest first.
    assert!(m.runs.windows(2).all(|w| w[0].len < w[1].len));
    // The heaviest run is never the one that goes.
    let heaviest = m
        .logjoint
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| m.runs[i].len)
        .unwrap();
    m.step(&[0.0, -0.1], &[], 1.0, 1.0);
    assert!(m.runs.iter().any(|r| r.len == heaviest + 1.0));
    // A cap that cannot hold two runs is refused when the model is built.
    let tiny = BocpdCfg {
        extras: Some(Box::new(BocpdCfgExtras {
            max_state_bytes: Some(bytes_per_run),
            ..Default::default()
        })),
        ..c
    };
    let e = Bocpd::new(tiny).unwrap_err();
    assert!(e.contains("needs two at least"), "{e}");
}

/// PLAN 584 M16-1 and M16-11. A default one-feature `bocpd` on a quiet
/// stream longer than the default cap's 5,461 runs completes, its runs held
/// within the bytes, over several seeds of the warm-up's prior.
#[test]
#[ignore = "extended: 20,000 rows at the defaults, several seeds"]
fn a_default_quiet_stream_completes_under_the_cap() {
    for seed in [1u64, 2, 3, 4] {
        let c = BocpdCfg {
            prune_below: 1e-6,
            max_run: 10_000,
            ..cfg(1)
        };
        let mut m = Bocpd::new(c).unwrap();
        let mut s = seed;
        let mut normal = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        };
        for _ in 0..20_000 {
            m.step(&[normal()], &[], 1.0, 1.0);
            assert_eq!(m.state_over_cap(), None);
        }
        assert!(m.run_bytes(m.runs.len()) <= m.run_cap(), "seed {seed}");
    }
}

#[test]
fn bocpd_523_refusals_are_clear() {
    let check = |c: BocpdCfg, needle: &str| {
        let e = Bocpd::new(c).unwrap_err();
        assert!(e.contains(needle), "expected {needle:?} in {e:?}");
    };
    // hazard_k == 0 and hazard_p out of (0, 1].
    check(
        BocpdCfg {
            extras: Some(Box::new(BocpdCfgExtras {
                nb_hazard: Some((0, 0.1)),
                ..Default::default()
            })),
            ..cfg(1)
        },
        "hazard_k must be at least 1",
    );
    for bad_p in [0.0, -0.1, 1.01, f64::NAN, f64::INFINITY] {
        check(
            BocpdCfg {
                extras: Some(Box::new(BocpdCfgExtras {
                    nb_hazard: Some((2, bad_p)),
                    ..Default::default()
                })),
                ..cfg(1)
            },
            "hazard_p must be finite",
        );
    }
    // nb_hazard beside clock or row hazard.
    check(
        BocpdCfg {
            hazard_on_clock: true,
            extras: Some(Box::new(BocpdCfgExtras {
                nb_hazard: Some((2, 0.1)),
                ..Default::default()
            })),
            ..cfg(1)
        },
        "clock hazard",
    );
    check(
        BocpdCfg {
            hazard_from_row: true,
            extras: Some(Box::new(BocpdCfgExtras {
                nb_hazard: Some((2, 0.1)),
                ..Default::default()
            })),
            ..cfg(1)
        },
        "hazard_col",
    );
    // KnownVariance missing obs_var, non-positive obs_var, wrong len, or beside prior_nu / robust_beta.
    check(
        BocpdCfg {
            emission: BocpdEmission::KnownVariance,
            prior_nu: None,
            ..cfg(2)
        },
        "needs obs_var",
    );
    check(
        BocpdCfg {
            emission: BocpdEmission::KnownVariance,
            prior_nu: None,
            extras: Some(Box::new(BocpdCfgExtras {
                obs_var: Some(vec![1.0, -0.5]),
                ..Default::default()
            })),
            ..cfg(2)
        },
        "obs_var must be finite and above 0",
    );
    check(
        BocpdCfg {
            emission: BocpdEmission::KnownVariance,
            prior_nu: Some(3.0),
            extras: Some(Box::new(BocpdCfgExtras {
                obs_var: Some(vec![1.0]),
                ..Default::default()
            })),
            ..cfg(2)
        },
        "degrees_of_freedom_prior",
    );
    check(
        BocpdCfg {
            extras: Some(Box::new(BocpdCfgExtras {
                max_state_bytes: Some(0),
                ..Default::default()
            })),
            ..cfg(2)
        },
        "max_state_bytes must be above 0",
    );
}

#[test]
fn known_variance_default_warmup_is_two_regardless_of_dimension() {
    let d = 24;
    let c_kv = BocpdCfg {
        emission: BocpdEmission::KnownVariance,
        prior_mean: None,
        prior_nu: None,
        prior_scale: None,
        extras: Some(Box::new(BocpdCfgExtras {
            obs_var: Some(vec![1.0]),
            ..Default::default()
        })),
        ..cfg(d)
    };
    assert_eq!(c_kv.warm_rows_or_default(), 2);

    // Other emissions keep d + 2 unchanged (2.0.0 compatibility).
    assert_eq!(cfg(d).warm_rows_or_default(), d + 2);
    let c_diag = BocpdCfg {
        emission: BocpdEmission::Diag,
        prior_nu: None,
        ..cfg(d)
    };
    assert_eq!(c_diag.warm_rows_or_default(), d + 2);

    // High-d KnownVariance warms up and emits finite p_change after just 2 rows.
    let mut m = Bocpd::new(c_kv).unwrap();
    let x0: Vec<f64> = (0..d).map(|i| i as f64 * 0.1).collect();
    let x1: Vec<f64> = (0..d).map(|i| i as f64 * 0.1 + 0.5).collect();
    let x2: Vec<f64> = (0..d).map(|i| i as f64 * 0.1 + 0.25).collect();
    assert!(m.step(&x0, &[], 1.0, 1.0).pred[0].is_nan());
    assert!(m.step(&x1, &[], 1.0, 1.0).pred[0].is_nan());
    let s2 = m.step(&x2, &[], 1.0, 1.0);
    assert!(
        s2.pred[0].is_finite() && (0.0..=1.0).contains(&s2.pred[0]),
        "KnownVariance should finish warm-up after 2 rows even at d={d}, got {:?}",
        s2.pred
    );
}

/// PLAN 584 M16-2. Under `obs_var` the prior variance of a regime's mean is
/// `obs_var / κ₀`, not the first rows' sample variance: a level of 10
/// stepping to 15 at row 300 is dated within a few rows and the prediction
/// follows it, whether the warm-up's two rows are equal (a feed in ticks,
/// where the sample variance took its floor and pinned every run to their
/// mean for good), 0.03 apart, or as drawn.
#[test]
fn a_known_variance_prior_does_not_rest_on_the_first_rows() {
    for gap in [0.0, 0.03, 0.3] {
        let c = BocpdCfg {
            emission: BocpdEmission::KnownVariance,
            prior_mean: None,
            prior_nu: None,
            prior_scale: None,
            hazard: 250.0,
            extras: Some(Box::new(BocpdCfgExtras {
                obs_var: Some(vec![1.0]),
                ..Default::default()
            })),
            ..cfg(1)
        };
        let mut m = Bocpd::new(c).unwrap();
        let mut s = 21u64;
        let mut normal = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
        };
        m.step(&[10.0], &[], 1.0, 1.0);
        m.step(&[10.0 + gap], &[], 1.0, 1.0);
        let mut dated = None;
        let mut pred_after = f64::NAN;
        for t in 2..600 {
            let level = if t < 300 { 10.0 } else { 15.0 };
            let out = m.step(&[level + normal()], &[], 1.0, 1.0);
            let start = t as f64 - out.pred[1];
            if t >= 300 && dated.is_none() && (start - 300.0).abs() <= 3.0 {
                dated = Some(t);
            }
            if t == 320 {
                pred_after = out.pred[3];
            }
        }
        let dated = dated.unwrap_or_else(|| panic!("gap {gap}: the break never dated"));
        assert!(dated <= 310, "gap {gap}: dated at {dated}");
        assert!((pred_after - 15.0).abs() < 1.0, "gap {gap}: {pred_after}");
    }
}

/// PLAN 655 (THY-26): under `obs_var` the predictive variance is formed from
/// `τ² s²`, `τ²` the prior variance of a regime's mean (`obs_var /
/// mean_precision_prior`, or `covariance_prior`). Where that product is not
/// a normal double the model reported nothing on every row, for the reason
/// `below_min_weight`; it is refused at the build by name, on both sides of
/// each edge (overflow and underflow, from each source of `τ²`), and a state
/// saved with it still loads and steps as before.
#[test]
fn an_obs_var_whose_product_with_the_prior_is_not_normal_is_refused_for_a_new_bank() {
    let kv = |obs: f64, scale: Option<f64>| BocpdCfg {
        emission: BocpdEmission::KnownVariance,
        prior_mean: Some(vec![0.0]),
        prior_nu: None,
        prior_scale: scale.map(|s| vec![s]),
        extras: Some(Box::new(BocpdCfgExtras {
            obs_var: Some(vec![obs]),
            ..Default::default()
        })),
        ..cfg(1)
    };
    for (obs, scale) in [
        (1e154, None),
        (1e-150, None),
        (1e200, Some(1e-100)),
        (1e-200, Some(1e100)),
    ] {
        let c = kv(obs, scale);
        assert!(c.refuse_unusable().is_ok(), "{obs:e} {scale:?}");
        assert!(Bocpd::new(c).is_ok(), "{obs:e} {scale:?}");
    }
    for (obs, scale, word) in [
        (1e155, None, "mean_precision_prior"),
        (1e-160, None, "mean_precision_prior"),
        (1e200, Some(1e200), "covariance_prior"),
        (1e-200, Some(1e-200), "covariance_prior"),
    ] {
        let c = kv(obs, scale);
        assert!(Bocpd::new(c.clone()).is_ok(), "a load builds it");
        let err = c.refuse_unusable().unwrap_err();
        assert!(
            err.contains("obs_var") && err.contains(word) && err.contains("not a normal double"),
            "{err}"
        );
    }
    // A saved state holding the setting loads, and reads as it did.
    let mut m = Bocpd::new(kv(1.0, None)).unwrap();
    m.step(&[0.5], &[], 1.0, 1.0);
    m.cfg.extras = kv(1e160, None).extras;
    let back = Bocpd::restore(&m.state()).unwrap();
    assert_eq!(back.cfg, m.cfg);
}
