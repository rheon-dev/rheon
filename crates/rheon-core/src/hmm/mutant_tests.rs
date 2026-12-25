//! Behaviour the hidden Markov model's other tests leave free, each held to
//! its definition.

use super::switching::SwitchingCfg;
use super::{Hmm, HmmCfg, HmmCfgExtras, HmmCovariance, RowWork};
use crate::{Decay, OnlineModel, SeedRule, Smoothed};

const COVARIANCES: [HmmCovariance; 4] = [
    HmmCovariance::Full,
    HmmCovariance::Diagonal,
    HmmCovariance::Spherical,
    HmmCovariance::Shared,
];

fn cfg(d: usize, k: usize, covariance: HmmCovariance) -> HmmCfg {
    HmmCfg {
        n_features: d,
        k,
        decay: Decay::Halflife(f64::INFINITY),
        covariance,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: None,
        covs: None,
        warm_rows: 6,
        seed_rule: SeedRule::First,
        seed: 7,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    }
}

fn extras(mut c: HmmCfg, e: HmmCfgExtras) -> HmmCfg {
    c.extras = Some(Box::new(e));
    c
}

/// A row near one of `k` well-separated points, visited in short runs.
fn row(i: usize, d: usize, k: usize) -> Vec<f64> {
    let s = (i / 2) % k;
    (0..d)
        .map(|j| 4.0 * s as f64 + 0.3 * (((i * 7 + j * 3) % 11) as f64 / 11.0 - 0.5))
        .collect()
}

/// `k` states with means `4 s` in every feature and unit variances, in the
/// shape `covariance` takes them.
fn given(d: usize, k: usize, covariance: HmmCovariance) -> HmmCfg {
    let mut c = cfg(d, k, covariance);
    c.means = Some((0..k).flat_map(|s| vec![4.0 * s as f64; d]).collect());
    c.covs = Some(match covariance {
        HmmCovariance::Spherical => vec![1.0; k],
        _ => (0..k)
            .flat_map(|_| (0..d * d).map(move |i| f64::from(u8::from(i % (d + 1) == 0))))
            .collect(),
    });
    c
}

/// A state's prior is pulled toward the pooled covariance only where the
/// covariances are full and no shape for them is given.
#[test]
fn only_full_covariances_with_no_given_shape_take_the_pooled_target() {
    for covariance in COVARIANCES {
        assert_eq!(
            cfg(2, 2, covariance).takes_pooled_target(),
            covariance == HmmCovariance::Full,
            "{covariance:?}"
        );
    }
}

/// The published byte counts: a chain holds `k²` transition cells of 24 bytes
/// and, a state, `d (d + 1) / 2 + 2 d` doubles. A regression's statistics are
/// `K²` blocks of `m (m + 1) / 2 + m + 2` doubles where the emissions learn
/// and `K³` where the transitions do. A smoother holds `2 lag + 2` doubles a
/// state, two stamps a lagged row and, under `tvtp`, a matrix a lagged row.
#[test]
fn the_published_byte_counts() {
    assert_eq!(Hmm::checked_chain_bytes(3, 4), Some(24 * 9 + 8 * 3 * 18));
    assert_eq!(Hmm::checked_chain_bytes(2, 3), Some(24 * 4 + 8 * 2 * 12));
    let own = 24 * 9 + 8 * 3;
    let fixed = 2 * 3 * 2 + 2 * 3 + 1 + 1;
    assert_eq!(
        Hmm::regression_bytes(3, 2, 1, false, false),
        own + 8 * fixed
    );
    assert_eq!(
        Hmm::regression_bytes(3, 2, 1, true, false),
        own + 8 * (fixed + 9 * 7)
    );
    assert_eq!(
        Hmm::regression_bytes(3, 2, 1, true, true),
        own + 8 * (fixed + 9 * 7 + 27)
    );
    assert_eq!(Hmm::smoother_bytes(3, 5, false), 8 * 3 * 12 + 16 * 5);
    assert_eq!(
        Hmm::smoother_bytes(3, 5, true),
        8 * 3 * 12 + 16 * 5 + 8 * 9 * 5
    );
}

/// A regression on an intercept and one lag of the target, three regimes.
fn switching(coefs: bool) -> SwitchingCfg {
    SwitchingCfg {
        intercept: true,
        order: 1,
        switching: vec![true, true],
        switching_variance: true,
        coefs: coefs.then(|| vec![0.0, 0.1, 1.0, 0.1, 2.0, 0.1]),
        variances: coefs.then(|| vec![1.0; 3]),
    }
}

fn regression(coefs: bool) -> HmmCfg {
    extras(
        cfg(0, 3, HmmCovariance::Full),
        HmmCfgExtras {
            switching: Some(Box::new(switching(coefs))),
            ..Default::default()
        },
    )
}

fn capped(mut c: HmmCfg, cap: u64) -> Result<(), String> {
    c.extras.as_mut().unwrap().max_state_bytes = Some(cap);
    c.validate()
}

/// A regression is held to the cap at the bytes of what it learns: its
/// transitions are learned only where it learns and no `tvtp` gives them.
#[test]
fn a_regression_is_held_to_the_bytes_of_what_it_learns() {
    let tvtp = |mut c: HmmCfg| {
        c.tvtp = Some((vec![0.0; 9], vec![0.0; 9]));
        c
    };
    let mut fixed = regression(true);
    fixed.learn = false;
    for (c, learn, learn_t) in [
        (regression(false), true, true),
        (tvtp(regression(false)), true, false),
        (fixed, false, false),
    ] {
        let need = Hmm::regression_bytes(3, 2, 1, learn, learn_t);
        capped(c.clone(), need).unwrap();
        let err = capped(c, need - 1).unwrap_err();
        assert!(err.contains("holds"), "{err}");
    }
}

/// Given coefficients take no warm-up, so no `warm_span`; a regression
/// without them is seeded from its first rows and held to the warm-up's
/// rules; and a Gaussian state's `means` and `covs` are refused as such,
/// their shapes left unread.
#[test]
fn a_regressions_settings_are_checked_as_its_own() {
    let mut c = regression(true);
    c.warm_clock = Some(5.0);
    let err = c.validate().unwrap_err();
    assert!(err.contains("warm_span does not apply"), "{err}");

    let mut c = regression(false);
    c.warm_rows = 2;
    let err = c.validate().unwrap_err();
    assert!(err.contains("warm_rows must be at least"), "{err}");
    c.warm_rows = 3;
    c.validate().unwrap();

    let mut c = regression(false);
    c.means = Some(vec![0.0; 1]);
    c.covs = Some(vec![0.0; 1]);
    let err = c.validate().unwrap_err();
    assert!(err.contains("a Gaussian state's"), "{err}");
    assert!(!err.contains("means must hold"), "{err}");
}

/// The rows that seed the states are held to `max_state_bytes` (past the
/// 256 MiB allowed without one): each takes its vector's 24 bytes, and 8 for
/// each regressor, the `tvtp` driver's value and the weight. Exactly the cap
/// is within it.
#[test]
fn the_warm_up_rows_are_held_to_the_cap_exactly() {
    for (tvtp, width) in [(false, 2_u64), (true, 3)] {
        let mut c = regression(false);
        if tvtp {
            c.tvtp = Some((vec![0.0; 9], vec![0.0; 9]));
        }
        let rows = 8_000_000_u64;
        c.warm_rows = rows as usize;
        let need = rows * (24 + 8 * (width + 1));
        assert!(need > 256 << 20);
        capped(c.clone(), need).unwrap();
        let err = capped(c.clone(), need - 1).unwrap_err();
        assert!(err.contains("which seed the states"), "{err}");

        // What a model notes it holds while warming, at the same size a row.
        c.warm_rows = 6;
        let m = Hmm::new(c).unwrap();
        assert_eq!(m.warm_bytes(10), 10 * (24 + 8 * (width + 1)));
    }
    let m = Hmm::new(cfg(4, 2, HmmCovariance::Full)).unwrap();
    assert_eq!(m.warm_bytes(10), 10 * (24 + 8 * 5));
}

/// A row is reported smoothed only when its read gave a posterior: not while
/// `min_weight` withholds it, on a row of weight 0 or any other.
#[test]
fn no_row_is_reported_smoothed_while_the_read_is_withheld() {
    for min_weight in [1e9, 0.0] {
        let mut c = extras(
            given(1, 2, HmmCovariance::Diagonal),
            HmmCfgExtras {
                smooth_lag: Some(1),
                ..Default::default()
            },
        );
        c.min_weight = min_weight;
        c.learn = false;
        let mut m = Hmm::new(c).unwrap();
        let mut out = Smoothed::default();
        for i in 0..8 {
            let weight = if i % 3 == 2 { 0.0 } else { 1.0 };
            let step = m.step(&row(i, 1, 2), &[], 1.0, weight);
            out.emitted.clear();
            assert!(m.smoothed_into(&mut out));
            if min_weight > 0.0 {
                assert!(step.pred.iter().all(|v| v.is_nan()), "row {i}");
                assert_eq!(out.emitted, [false], "row {i}");
            } else if i > 2 {
                assert_eq!(out.emitted, [true], "row {i}");
            }
        }
    }
}

/// A model reports each state's accumulator in the shape its covariances
/// take.
#[test]
fn spherical_states_are_read_back_only_from_a_spherical_model() {
    for covariance in COVARIANCES {
        let m = Hmm::new(given(2, 2, covariance)).unwrap();
        let spherical = covariance == HmmCovariance::Spherical;
        assert_eq!(m.state_spherical(1).is_some(), spherical, "{covariance:?}");
        assert!(m.state_spherical(2).is_none());
    }
}

/// The output's names, in its order.
#[test]
fn the_outputs_are_named_in_their_order() {
    assert_eq!(
        Hmm::labels_full(2, true, true),
        [
            "filtered_state0",
            "filtered_state1",
            "predicted_state0",
            "predicted_state1",
            "state",
            "loglik",
            "pred",
            "smoothed_state0",
            "smoothed_state1",
        ]
    );
    assert_eq!(Hmm::labels_full(2, false, false).len(), 6);
}

/// A spherical state's density is that of `N(μ, (σ² + r) I)`, `r` the
/// precision prior at the state's scale.
#[test]
fn a_spherical_rows_likelihood_adds_the_ridge_to_the_variance() {
    let mut c = given(2, 2, HmmCovariance::Spherical);
    c.precision_prior = 1.0;
    let c = extras(
        c,
        HmmCfgExtras {
            params: Some("t".into()),
            ..Default::default()
        },
    );
    let mut m = Hmm::new(c).unwrap();
    let ridge = m.state_spherical(0).unwrap().precision_scale();
    assert!(ridge > 0.01, "the ridge is large enough to matter: {ridge}");
    let x = [1.0, 2.5];
    let out = m.step(&x, &[], 1.0, 1.0);
    let v = 1.0 + ridge;
    let mut total = 0.0;
    for s in 0..2 {
        let mean = 4.0 * s as f64;
        let sq: f64 = x.iter().map(|a| (a - mean).powi(2)).sum();
        total += out.pred[2 + s] * (-sq / (2.0 * v)).exp() / (std::f64::consts::TAU * v);
    }
    assert!(
        (out.pred[5] - total.ln()).abs() < 1e-9,
        "{} against {}",
        out.pred[5],
        total.ln()
    );
}

/// Under `params` a state learns only what it names, at the row's weight times
/// the state's posterior: a mean moves to the mean of what it held and the
/// row, a variance to that of the squares about the mean that stays. A
/// covariance alone is learned here under a covariance prior.
#[test]
fn a_partial_update_gives_each_state_its_share_of_the_row() {
    for covariance in [
        HmmCovariance::Full,
        HmmCovariance::Diagonal,
        HmmCovariance::Spherical,
    ] {
        for params in ["m", "c"] {
            let c = extras(
                given(1, 2, covariance),
                HmmCfgExtras {
                    params: Some(params.into()),
                    covariance_prior: (params == "c").then(|| {
                        vec![
                            1.0;
                            if covariance == HmmCovariance::Spherical {
                                2
                            } else {
                                1
                            }
                        ]
                    }),
                    covariance_weight: (params == "c").then_some(3.0),
                    ..Default::default()
                },
            );
            let mut m = Hmm::new(c).unwrap();
            // Each state's weight, mean and variance.
            let read = |m: &Hmm, s: usize| -> (f64, f64, f64) {
                match covariance {
                    HmmCovariance::Full => {
                        let c = m.state_cov(s).unwrap();
                        (c.n_eff(), c.mean(0), c.comoments().packed()[0])
                    }
                    HmmCovariance::Diagonal => {
                        let c = m.state_diag(s).unwrap();
                        (c.n_eff(), c.mean(0), c.var(0))
                    }
                    _ => {
                        let c = m.state_spherical(s).unwrap();
                        (c.n_eff(), c.means()[0], c.var())
                    }
                }
            };
            // Two rows: the second moves states that hold the first.
            for (x, weight) in [(1.5, 2.0), (2.7, 0.5)] {
                let before = [read(&m, 0), read(&m, 1)];
                m.step(&[x], &[], 1.0, weight);
                let post = m.filtered().to_vec();
                for s in 0..2 {
                    let what = format!("{covariance:?} {params} {x} state {s}");
                    let (w, mean, var) = before[s];
                    let share = weight * post[s];
                    assert!(share > 1e-3, "{what}: both states take a share");
                    let got = read(&m, s);
                    let (want_mean, want_var) = if params == "m" {
                        ((w * mean + share * x) / (w + share), var)
                    } else {
                        (mean, (w * var + share * (x - mean).powi(2)) / (w + share))
                    };
                    assert!((got.0 - (w + share)).abs() < 1e-12, "{what}: {}", got.0);
                    assert!((got.1 - want_mean).abs() < 1e-12, "{what}: {}", got.1);
                    if params == "c" {
                        assert!(
                            (got.2 - want_var).abs() < 1e-12,
                            "{what}: {} {want_var}",
                            got.2
                        );
                    }
                }
            }
        }
    }
}

/// The transition counts gain, a row, its weight times the posterior of each
/// pair of states, `p_k π_kl f_l` over its sum.
#[test]
fn the_transition_counts_gain_each_pairs_posterior() {
    let t = [0.5, 0.3, 0.2, 0.1, 0.8, 0.1, 0.25, 0.25, 0.5];
    let mut c = given(1, 3, HmmCovariance::Diagonal);
    c.transition = Some(t.to_vec());
    // No ridge: each density is the given variance's, 1.
    c.precision_prior = 1e-300;
    c = extras(
        c,
        HmmCfgExtras {
            params: Some("t".into()),
            ..Default::default()
        },
    );
    let m = Hmm::new(c).unwrap();
    // A row among the states, and one so far below them all that every
    // density underflows until it is read against the largest.
    for x in [2.5, -60.0] {
        let mut m = m.clone();
        let before = m.p.clone();
        m.step(&[x], &[], 1.0, 2.0);
        let log_f: Vec<f64> = (0..3)
            .map(|s| -0.5 * (x - 4.0 * s as f64).powi(2))
            .collect();
        let top = log_f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let joint: Vec<f64> = (0..9)
            .map(|i| before[i / 3] * t[i] * (log_f[i % 3] - top).exp())
            .collect();
        let z: f64 = joint.iter().sum();
        for (i, j) in joint.iter().enumerate() {
            let want = 2.0 * j / z;
            assert!(
                (m.a[i] - want).abs() < 1e-9,
                "x {x} cell {i}: {} against {want}",
                m.a[i]
            );
        }
    }
}

/// A row no pair of states can have produced, its best state unreachable and
/// the others too far to have a density, leaves the counts as they were.
#[test]
fn a_row_no_pair_of_states_explains_adds_no_transition() {
    let mut c = given(1, 3, HmmCovariance::Diagonal);
    c.means = Some(vec![0.0, 1.0, 1000.0]);
    c.transition = Some([0.5, 0.5, 0.0].repeat(3));
    c.transition_prior = 0.0;
    let c = extras(
        c,
        HmmCfgExtras {
            params: Some("t".into()),
            ..Default::default()
        },
    );
    let mut m = Hmm::new(c).unwrap();
    m.p = vec![0.5, 0.5, 0.0];
    let out = m.step(&[1000.0], &[], 1.0, 1.0);
    assert!(out.pred[7].is_finite(), "the row is read");
    assert_eq!(m.a, [0.0; 9]);
}

/// Under a covariance prior each state's data weight gains the row's weight
/// times its posterior.
#[test]
fn a_priors_data_weight_gains_each_states_posterior() {
    let c = extras(
        given(1, 2, HmmCovariance::Diagonal),
        HmmCfgExtras {
            covariance_prior: Some(vec![1.0]),
            covariance_weight: Some(3.0),
            ..Default::default()
        },
    );
    let mut m = Hmm::new(c).unwrap();
    let mut want = [0.0, 0.0];
    for (x, weight) in [(1.0, 2.0), (3.0, 0.5), (2.2, 1.0)] {
        m.step(&[x], &[], 1.0, weight);
        for (s, (want, p)) in want.iter_mut().zip(m.filtered()).enumerate() {
            *want += weight * p;
            assert!((m.data_w()[s] - *want).abs() < 1e-12, "{x} state {s}");
        }
    }
    assert!(want[0] > 0.5 && want[1] > 0.5, "both states took a share");
}

/// A row with no density under any state ages the states' weights once, by
/// its own gap, with a covariance prior or without.
#[test]
fn a_row_no_state_can_read_ages_each_state_once() {
    for prior in [false, true] {
        let mut c = given(1, 2, HmmCovariance::Diagonal);
        c.decay = Decay::Halflife(1.0);
        c.covs = Some(vec![1e-200, 1e-200]);
        c.precision_prior = 1e-300;
        if prior {
            c = extras(
                c,
                HmmCfgExtras {
                    covariance_prior: Some(vec![1.0]),
                    covariance_weight: Some(3.0),
                    ..Default::default()
                },
            );
        }
        let mut m = Hmm::new(c).unwrap();
        let before = m.state_diag(0).unwrap().n_eff();
        let (mut out, mut work) = (crate::Step::default(), RowWork::default());
        m.step_in(&[1e90], &[], 2.0, 1.0, &mut out, &mut work);
        assert_eq!(m.solve_failures, 1, "{prior}: the row was not read");
        let after = m.state_diag(0).unwrap().n_eff();
        assert!(
            (after - 0.25 * before).abs() < 1e-12,
            "{prior}: {after} of {before}"
        );
    }
}

/// Only a full covariance keeps a factor of each state between rows.
#[test]
fn a_shared_covariance_keeps_no_factor_a_state() {
    let c = extras(
        given(2, 2, HmmCovariance::Shared),
        HmmCfgExtras {
            params: Some("m".into()),
            ..Default::default()
        },
    );
    let mut m = Hmm::new(c).unwrap();
    for i in 0..3 {
        m.step(&row(i, 2, 2), &[], 1.0, 1.0);
    }
    assert!(m.factors.peek(0).is_none() && m.factors.peek(1).is_none());
}
