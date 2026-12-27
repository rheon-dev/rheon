//! Behaviour the hidden Markov model's other tests leave free, each held to
//! its definition.

use super::switching::SwitchingCfg;
use super::{EwCovSpherical, EwFactor, Hmm, HmmCfg, HmmCfgExtras, HmmCovariance, RowWork};
use crate::solve::SpdFactor;
use crate::{ClockValue, Decay, EwCov, EwCovDiag, OnlineModel, SeedRule, Smoothed};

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
/// `K²` blocks of `m (m + 1) / 2 + m + 2` doubles, `K` counts of their
/// rounding and `m` origins, where the emissions learn, and `K³` where the transitions do. A smoother holds `2 lag + 2` doubles a
/// state, two stamps a lagged row and, under `tvtp`, a matrix a lagged row.
#[test]
fn the_published_byte_counts() {
    assert_eq!(Hmm::checked_chain_bytes(3, 4), Some(24 * 9 + 8 * 3 * 18));
    assert_eq!(Hmm::checked_chain_bytes(2, 3), Some(24 * 4 + 8 * 2 * 12));
    let own = 24 * 9 + 8 * 3;
    let fixed = 2 * 3 * 2 + 2 * 3 + 1 + 2;
    assert_eq!(
        Hmm::regression_bytes(3, 2, 1, false, false),
        own + 8 * fixed
    );
    assert_eq!(
        Hmm::regression_bytes(3, 2, 1, true, false),
        own + 8 * (fixed + 9 * 7 + 3 + 2)
    );
    assert_eq!(
        Hmm::regression_bytes(3, 2, 1, true, true),
        own + 8 * (fixed + 9 * 7 + 3 + 2 + 27)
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
    c.validate().and_then(|()| c.refuse_warm_rows())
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
    for (min_weight, learn) in [(1e9, false), (0.0, false), (1e9, true), (0.0, true)] {
        let mut c = extras(
            given(1, 2, HmmCovariance::Diagonal),
            HmmCfgExtras {
                smooth_lag: Some(1),
                ..Default::default()
            },
        );
        c.min_weight = min_weight;
        c.learn = learn;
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

/// The words of `covariance_type`, and the older three-way setting, name the
/// shapes.
#[test]
fn each_covariance_word_names_its_shape() {
    for (word, covariance) in ["full", "tied", "diag", "spherical"].into_iter().zip([
        HmmCovariance::Full,
        HmmCovariance::Shared,
        HmmCovariance::Diagonal,
        HmmCovariance::Spherical,
    ]) {
        assert_eq!(HmmCovariance::parse(word), Ok(covariance));
    }
    for (old, covariance) in [
        (crate::Covariance::Full, HmmCovariance::Full),
        (crate::Covariance::Shared, HmmCovariance::Shared),
        (crate::Covariance::Diagonal, HmmCovariance::Diagonal),
    ] {
        assert_eq!(HmmCovariance::from(old), covariance);
    }
}

/// A `covariance_prior` of one `d` by `d` matrix is every state's.
#[test]
fn one_matrix_of_covariance_prior_is_every_states() {
    let matrix = vec![2.0, 0.5, 0.0, 0.5, 3.0, 0.25, 0.0, 0.25, 4.0];
    let c = extras(
        cfg(3, 2, HmmCovariance::Full),
        HmmCfgExtras {
            covariance_prior: Some(matrix.clone()),
            ..Default::default()
        },
    );
    c.validate().unwrap();
    for s in 0..2 {
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(c.covariance_prior_matrix(s, i, j), matrix[i * 3 + j]);
            }
        }
    }
}

/// A tied covariance under a prior is read with fewer states than features.
#[test]
fn a_tied_prior_reads_three_features_under_two_states() {
    let c = extras(
        given(3, 2, HmmCovariance::Shared),
        HmmCfgExtras {
            covariance_prior: Some(vec![1.0]),
            covariance_weight: Some(5.0),
            ..Default::default()
        },
    );
    let mut m = Hmm::new(c).unwrap();
    for i in 0..6 {
        let s = (i / 2) % 2;
        let out = m.step(&row(i, 3, 2), &[], 1.0, 1.0);
        assert!(out.pred.iter().all(|v| v.is_finite()), "row {i}");
        assert!(m.filtered()[s] > 0.99, "row {i}: {:?}", m.filtered());
    }
}

/// A factor's means are the weighted means of its rows, to the digits they
/// have: where a row outweighs all before it, taken from the row back, and
/// where the history is heavy, each light row kept.
#[test]
fn a_factors_means_are_the_weighted_means_of_its_rows() {
    use super::EwFactor;
    use crate::EwCov;
    use crate::solve::SpdFactor;
    let start = |mean: f64, weight: f64| {
        let mut cov = EwCov::with_precision_prior(2, 1.0).unwrap();
        cov.update(&[mean, mean], 1.0, weight);
        EwFactor::take_up_stabilized(&cov, SpdFactor::scaled_identity(2, 1.0).unwrap())
    };
    let mut v = Vec::new();
    // Each way of updating: under stabilized forgetting, and under none.
    for stabilized in [true, false] {
        let mut learn = |f: &mut EwFactor, x: f64, w: f64| {
            if stabilized {
                assert!(f.update_stabilized(&[x, x], w, 2.0, (&[1.0, 1.0], None), &mut v));
            } else {
                assert!(f.update(&[x, x], 1.0, w, 1e-3, &mut v));
            }
        };
        let mean = |f: &EwFactor| -f.deviation(0, 0.0);

        let mut f = start(1e10, 1.0);
        learn(&mut f, 1.0, 1e20);
        let want = 1.0 + (1e10 - 1.0) / (1.0 + 1e20);
        assert!(
            (mean(&f) - want).abs() < 1e-14,
            "{stabilized}: {:?} against {want:?}",
            mean(&f)
        );

        let mut f = start(0.0, 1e20);
        for _ in 0..100 {
            learn(&mut f, 1e18, 1.0);
        }
        let want = 100.0 * 1e18 / (1e20 + 100.0);
        assert!(
            (mean(&f) - want).abs() < 1e-9,
            "{stabilized}: {} against {want}",
            mean(&f)
        );
    }
}

/// A stabilized spherical state's density is that of `N(μ, v I)`,
/// `v = (W s + P₀ ψ g) / (W + P₀)`: its own variance shrunk toward the
/// prior's.
#[test]
fn a_stabilized_spherical_rows_likelihood_is_the_shrunk_variances() {
    for shaped in [false, true] {
        let mut c = cfg(3, 2, HmmCovariance::Spherical);
        if shaped {
            c = given(3, 2, HmmCovariance::Spherical);
            c.covs = Some(vec![0.5, 8.0]);
        }
        let mut m = Hmm::new(c).unwrap();
        for i in 0..11 {
            m.step(&row(i, 3, 2), &[], 1.0, 1.0);
        }
        let st = m.stabilized.as_deref().unwrap().clone();
        let states = m.spherical_states().to_vec();
        let x = [1.0, 2.5, 0.5];
        let out = m.step(&x, &[], 1.0, 1.0);
        let mut total = 0.0;
        for (s, state) in states.iter().enumerate() {
            let g = st.shape().map_or(1.0, |sh| sh.diag(s)[0]);
            assert!(!shaped || g != 1.0, "a shape that moves the variance");
            let (w, p0) = (state.n_eff(), st.prior_rows);
            let v = (w * state.var() + p0 * st.psi()[0] * g) / (w + p0);
            let sq: f64 = x
                .iter()
                .zip(state.means())
                .map(|(a, b)| (a - b).powi(2))
                .sum();
            total +=
                out.pred[2 + s] * (-sq / (2.0 * v)).exp() / (std::f64::consts::TAU * v).powf(1.5);
        }
        assert!(
            (out.pred[5] - total.ln()).abs() < 1e-9,
            "{shaped}: {} against {}",
            out.pred[5],
            total.ln()
        );
    }
}

/// The squares a row gives the tracked scale are its deviations from each
/// state's mean as it stood, at the state's posterior and over its shape;
/// a spherical state's are averaged over the features and each held to
/// `c ψ`, once there is a scale to hold them to.
#[test]
fn a_rows_scatter_is_its_deviations_from_the_states_it_found() {
    let cap_of = super::stabilized::CAP;
    for (covariance, shaped) in [
        (HmmCovariance::Spherical, false),
        (HmmCovariance::Spherical, true),
        (HmmCovariance::Diagonal, false),
        (HmmCovariance::Diagonal, true),
    ] {
        let spherical = covariance == HmmCovariance::Spherical;
        let mut c = cfg(3, 2, covariance);
        if shaped {
            c = given(3, 2, covariance);
            c.covs = Some(if spherical {
                vec![0.5, 8.0]
            } else {
                let diag = |a: f64, b: f64, c: f64| vec![a, 0.0, 0.0, 0.0, b, 0.0, 0.0, 0.0, c];
                [diag(0.5, 1.0, 2.0), diag(4.0, 0.25, 1.0)].concat()
            });
        }
        c.decay = Decay::Halflife(50.0);
        // A row among the states, one far from both, and a far row after the
        // scale has aged away: there is none to hold it to then.
        for (x, aged_away) in [
            ([0.4, 0.1, 3.0], false),
            ([60.0, -40.0, 4.0], false),
            ([60.0, -40.0, 4.0], true),
        ] {
            let mut m = Hmm::new(c.clone()).unwrap();
            for i in 0..11 {
                m.step(&row(i, 3, 2), &[], 1.0, 1.0);
            }
            if aged_away {
                m.step(&row(11, 3, 2), &[], 1e9, 0.0);
            }
            let what = format!("{covariance:?} {shaped} {x:?} {aged_away}");
            let before = m.clone();
            m.step(&x, &[], 1.0, 1.0);
            let st = before.stabilized.as_deref().unwrap();
            let post = m.filtered();
            let mut e = [0.0; 3];
            for (s, &p) in post.iter().enumerate() {
                for i in 0..3 {
                    let (mean, g) = if spherical {
                        let g = st.shape().map_or(1.0, |sh| sh.diag(s)[0]);
                        (before.spherical_states()[s].means()[i], g)
                    } else {
                        let g = st.shape().map_or(1.0, |sh| sh.diag(s)[i]);
                        (before.state_diag(s).unwrap().mean(i), g)
                    };
                    e[i] += p * (x[i] - mean).powi(2) / g;
                }
            }
            let got = &m.stabilized.as_deref().unwrap().e;
            let want = if spherical {
                let cap = cap_of * st.psi()[0];
                let held = !aged_away;
                assert_eq!(st.scale().1 > 0.0, held, "{what}");
                if x[0] > 50.0 {
                    assert!(e[0] > cap && e[1] > cap, "{what}: the cap is in play");
                }
                let sum: f64 = e.iter().map(|&v| if held { v.min(cap) } else { v }).sum();
                vec![sum / 3.0]
            } else {
                e.to_vec()
            };
            assert_eq!(got.len(), want.len(), "{what}");
            for (got, want) in got.iter().zip(&want) {
                assert!(
                    (got - want).abs() <= 1e-9 * want,
                    "{what}: {got} against {want}"
                );
            }
        }
    }
}

/// The tracked scale starts at the states' own, pooled by weight: each
/// coordinate's variance over its shape, and under the pooled target their
/// covariances.
#[test]
fn the_scale_starts_at_the_states_variances_pooled_by_weight() {
    for (covariance, shaped) in [
        (HmmCovariance::Full, false),
        (HmmCovariance::Diagonal, false),
        (HmmCovariance::Spherical, false),
        (HmmCovariance::Spherical, true),
    ] {
        let spherical = covariance == HmmCovariance::Spherical;
        let mut c = cfg(3, 2, covariance);
        c.warm_rows = 9;
        if shaped {
            c = given(3, 2, covariance);
            c.covs = Some(vec![0.5, 8.0]);
        }
        let mut m = Hmm::new(c).unwrap();
        // Rows whose coordinates move together, two states of unlike size.
        for i in 0..if shaped { 0 } else { 9 } {
            let s = usize::from(i >= 6);
            let t = (i % 5) as f64 - 2.0;
            let x = [
                9.0 * s as f64 + t,
                9.0 * s as f64 + 0.5 * t + 0.1 * (i % 2) as f64,
                9.0 * s as f64 - t * (1.0 + s as f64),
            ];
            m.step(&x, &[], 1.0, 1.0);
        }
        assert!(m.seeded(), "{covariance:?}");
        let st = m.stabilized.as_deref().unwrap();
        let n = if spherical { 1 } else { 3 };
        let (mut top, mut cross, mut total) = (vec![0.0; n], [0.0; 3], 0.0);
        for s in 0..2 {
            let w = match covariance {
                HmmCovariance::Full => {
                    let c = m.state_cov(s).unwrap();
                    for (i, t) in top.iter_mut().enumerate() {
                        *t += c.n_eff() * c.var(i);
                    }
                    let packed = c.comoments().packed();
                    // (1,0), (2,0) and (2,1) of the packed lower triangle.
                    for (o, at) in cross.iter_mut().zip([1, 3, 4]) {
                        *o += c.n_eff() * packed[at];
                    }
                    c.n_eff()
                }
                HmmCovariance::Diagonal => {
                    let c = m.state_diag(s).unwrap();
                    for (i, t) in top.iter_mut().enumerate() {
                        *t += c.n_eff() * c.var(i);
                    }
                    c.n_eff()
                }
                _ => {
                    let c = m.state_spherical(s).unwrap();
                    let g = st.shape().map_or(1.0, |sh| sh.diag(s)[0]);
                    top[0] += c.n_eff() * c.var() / g;
                    c.n_eff()
                }
            };
            total += w;
        }
        let what = format!("{covariance:?} {shaped}");
        let (scale, weight) = st.scale();
        assert!((weight - total).abs() < 1e-12, "{what}: {weight} {total}");
        for (got, sum) in scale.iter().zip(&top) {
            let want = sum / total;
            assert!((got - want).abs() <= 1e-9 * want, "{what}: {got} {want}");
        }
        if covariance == HmmCovariance::Full {
            for (got, sum) in st.cross().iter().zip(cross) {
                let want = sum / total;
                assert!(want.abs() > 0.1, "{what}: the features move together");
                assert!((got - want).abs() <= 1e-9, "{what}: {got} {want}");
            }
        }
    }
}

/// A state saved before stabilized forgetting loads under the pooled target
/// only where its covariances are full and no shape was given.
#[test]
fn an_older_state_takes_the_pooled_target_only_under_full_covariances() {
    for covariance in [
        HmmCovariance::Full,
        HmmCovariance::Diagonal,
        HmmCovariance::Spherical,
    ] {
        let mut m = Hmm::new(cfg(2, 2, covariance)).unwrap();
        m.stabilize_loaded(2.0);
        assert_eq!(
            m.stabilized.as_deref().unwrap().pooled(),
            covariance == HmmCovariance::Full,
            "{covariance:?}"
        );
    }
}

/// A smoother on the clock closes a row once the span less the label's delay
/// has passed it, and closes rows by the temporal span it was handed.
#[test]
fn a_span_closes_a_row_by_its_length_less_the_delay() {
    use crate::{OnlineModel, Stamp};
    let spanned = || {
        let c = extras(
            given(1, 2, HmmCovariance::Diagonal),
            HmmCfgExtras {
                smooth_span: Some(3.0),
                ..Default::default()
            },
        );
        Hmm::new(c).unwrap()
    };
    let closed = |m: &mut Hmm| {
        let mut rows = Vec::new();
        m.take_span_smoothed(&mut rows);
        rows.len()
    };
    let mut m = spanned();
    m.stamp_next(Stamp::from(0.0));
    m.step(&row(0, 1, 2), &[], 0.0, 1.0);
    m.smooth_close(Stamp::from(1.9), 1.0);
    assert_eq!(closed(&mut m), 0);
    m.smooth_close(Stamp::from(2.0), 1.0);
    assert_eq!(closed(&mut m), 1);
    for (ns, want) in [(Some(500_000_000), 1), (None, 0)] {
        let mut m = spanned();
        m.span_set_ns(ns);
        m.stamp_next(Stamp::Ns(0));
        m.step(&row(0, 1, 2), &[], 0.0, 1.0);
        m.stamp_next(Stamp::Ns(600_000_000));
        m.step(&row(1, 1, 2), &[], 0.6, 1.0);
        assert_eq!(closed(&mut m), want, "{ns:?}");
    }
}

/// What a warm-up and a smoother on the clock report of the state they hold:
/// why nothing is read yet, what the next row adds, the span their rows are
/// kept over, and whether the warning was given.
#[test]
fn a_models_own_reports_follow_its_warm_up_and_span() {
    use crate::{OnlineModel, Reason};
    for warm_clock in [None, Some(100.0)] {
        for spanned in [false, true] {
            let mut c = cfg(2, 2, HmmCovariance::Diagonal);
            c.warm_clock = warm_clock;
            if spanned {
                c = extras(
                    c,
                    HmmCfgExtras {
                        smooth_span: Some(3.0),
                        ..Default::default()
                    },
                );
            }
            let what = format!("{warm_clock:?} {spanned}");
            let mut m = Hmm::new(c).unwrap();
            let span = |m: &Hmm| m.state_clock_span().map(|b| b.span);
            let kept = spanned.then_some(3.0);
            assert_eq!(m.own_reason(), Reason::WarmRows, "{what}");
            // A warm-up over the clock holds rows until the span is out.
            assert_eq!(span(&m), kept.filter(|_| warm_clock.is_none()), "{what}");
            let warm = |m: &Hmm| match warm_clock {
                Some(_) => m.warm_bytes(m.buffer.len()),
                None => 0,
            };
            for i in 0..3 {
                m.step(&row(i, 2, 2), &[], 1.0, 1.0);
            }
            if warm_clock.is_some() {
                // Two features and their rows' bytes.
                let per = 24 + 8 * 3;
                assert_eq!(warm(&m), 3 * per, "{what}");
                let ring = if spanned {
                    m.state_row_bytes().unwrap().max(per)
                } else {
                    per
                };
                assert_eq!(m.state_row_bytes(), Some(ring), "{what}");
                assert!(!m.seeded(), "{what}");
            }
            for i in 3..120 {
                m.step(&row(i, 2, 2), &[], 1.0, 1.0);
            }
            assert!(m.seeded(), "{what}");
            assert_eq!(m.own_reason(), Reason::None, "{what}");
            assert_eq!(span(&m), kept, "{what}");
            assert!(!m.state_warned(), "{what}");
            m.mark_state_warned();
            assert!(m.state_warned(), "{what}");
        }
    }
}

/// A warm-up over a span of the clock adds a row's bytes with each row.
#[test]
fn a_warm_up_over_the_clock_adds_one_rows_bytes() {
    use crate::OnlineModel;
    let mut c = cfg(2, 2, HmmCovariance::Diagonal);
    c.warm_clock = Some(100.0);
    let mut m = Hmm::new(c).unwrap();
    for i in 0..3 {
        assert_eq!(m.state_row_bytes(), Some(48), "row {i}");
        m.step(&row(i, 2, 2), &[], 1.0, 1.0);
        assert_eq!(m.held_state().map(|h| h.0), Some(48 * (i as u64 + 1)));
    }
}

/// A saved state holds its states in the one form its settings take: one in
/// any other is refused, as is a count of prior data weights that is not one
/// finite weight a state.
#[test]
fn a_saved_state_of_two_forms_is_refused() {
    let run = |c: HmmCfg| {
        let d = c.n_features;
        let mut m = Hmm::new(c).unwrap();
        for i in 0..40 {
            m.step(&row(i, d, 2), &[], 1.0, 1.0);
        }
        m
    };
    let loads = |m: &Hmm| Hmm::restore(&m.state()).is_ok();
    let full = run(cfg(2, 2, HmmCovariance::Full));
    let diag = run(cfg(2, 2, HmmCovariance::Diagonal));
    let spherical = run(cfg(2, 2, HmmCovariance::Spherical));
    let factored = run(cfg(13, 2, HmmCovariance::Full));
    assert!(factored.factored());
    for (name, base) in [
        ("full", &full),
        ("diag", &diag),
        ("spherical", &spherical),
        ("factored", &factored),
    ] {
        assert!(loads(base), "{name}");
        let d = base.cfg.n_features;
        let wide = crate::EwCov::with_precision_prior(d, 1.0).unwrap();
        if name != "full" {
            let mut m = base.clone();
            m.states.push(wide.clone());
            assert!(!loads(&m), "{name}: states");
        }
        if name != "diag" {
            let mut m = base.clone();
            m.diag_states.push(super::EwCovDiag::of(&wide));
            assert!(!loads(&m), "{name}: diagonal states");
        }
        if name != "factored" {
            let mut m = base.clone();
            m.factor_states.push(factored.factor_states[0].clone());
            assert!(!loads(&m), "{name}: factors");
        }
        if name != "spherical" {
            let mut m = base.clone();
            m.extras
                .get_or_insert_default()
                .spherical_states
                .push(spherical.spherical_states()[0].clone());
            assert!(!loads(&m), "{name}: spherical states");
        }
    }
    let conjugate = run(extras(
        cfg(2, 2, HmmCovariance::Full),
        HmmCfgExtras {
            covariance_prior: Some(vec![1.0]),
            covariance_weight: Some(2.0),
            ..Default::default()
        },
    ));
    assert!(loads(&conjugate));
    for bad in [vec![1.0], vec![1.0, 1.0, 1.0], vec![-1.0, 1.0]] {
        let mut m = conjugate.clone();
        m.extras.as_mut().unwrap().data_w = bad.clone();
        assert!(!loads(&m), "{bad:?}");
    }
    let lagged = run(extras(
        cfg(2, 2, HmmCovariance::Full),
        HmmCfgExtras {
            smooth_lag: Some(2),
            ..Default::default()
        },
    ));
    assert!(loads(&lagged));
}

/// A spherical accumulator takes a finite ridge above 0, and a finite weight
/// and variance of 0 or more.
#[test]
fn a_spherical_accumulators_numbers_are_checked_on_both_sides() {
    use super::EwCovSpherical;
    assert!(EwCovSpherical::with_precision_prior(3, 1e-300).is_ok());
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            EwCovSpherical::with_precision_prior(3, bad).is_err(),
            "{bad}"
        );
    }
    let of = |w: f64, var: f64| EwCovSpherical::from_moments(3, w, &[1.0, 2.0, 3.0], var, 1.0);
    let held = of(0.0, 0.0).unwrap();
    assert_eq!((held.k(), held.n_eff(), held.var()), (3, 0.0, 0.0));
    assert_eq!(of(2.0, 0.5).unwrap().means(), [1.0, 2.0, 3.0]);
    for bad in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(of(bad, 0.5).is_err(), "weight {bad}");
        assert!(of(2.0, bad).is_err(), "variance {bad}");
    }
}

/// Each matrix of `covariance_prior` is symmetric to 1e-12 of its entries'
/// size and positive semidefinite, and the number of values says how many
/// there are.
#[test]
fn each_matrix_of_covariance_prior_is_checked() {
    let check = |covariance, values: Vec<f64>| {
        extras(
            cfg(3, 2, covariance),
            HmmCfgExtras {
                covariance_prior: Some(values),
                ..Default::default()
            },
        )
        .validate()
    };
    let diag = |a: f64, b: f64, c: f64| vec![a, 0.0, 0.0, 0.0, b, 0.0, 0.0, 0.0, c];
    let good = diag(1.0, 2.0, 3.0);
    // Indefinite, its first row 0 and the other diagonal entries not.
    let indefinite = vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    let other = vec![1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    for covariance in [HmmCovariance::Full, HmmCovariance::Shared] {
        check(covariance, good.clone()).unwrap();
        check(covariance, vec![0.0; 9]).unwrap();
        for bad in [&indefinite, &other] {
            let e = check(covariance, bad.clone()).unwrap_err();
            assert!(e.contains("positive semidefinite"), "{covariance:?}: {e}");
        }
        // Asymmetric by less than the tolerance, which is relative above 1
        // and absolute below it.
        // The second value is at the tolerance to the bit.
        for by in [1e-13, 1.000000000001e-12] {
            let mut close = good.clone();
            close[1] = by;
            check(covariance, close).unwrap();
        }
        let mut apart = good.clone();
        apart[1] = 1e-11;
        let e = check(covariance, apart).unwrap_err();
        assert!(e.contains("symmetric"), "{covariance:?}: {e}");
    }
    // One matrix a state.
    check(HmmCovariance::Full, [good.clone(), good.clone()].concat()).unwrap();
    let e = check(HmmCovariance::Full, [good.clone(), other.clone()].concat()).unwrap_err();
    assert!(e.contains("state 1"), "{e}");
}

/// Rows as `(x, λ, w)`: a zero-weight first row, rows of weight under decay,
/// a negative weight, a row that forgets everything with and without a row to
/// put in its place.
fn spherical_rows() -> Vec<([f64; 3], f64, f64)> {
    let x = |i: u32| {
        let t = f64::from(i);
        [1.5 * t - 4.0, 10.0 - t * t / 8.0, f64::from(i % 3) - 1.0]
    };
    [
        (0.5, 0.0),
        (1.0, 1.0),
        (0.5, 2.0),
        (1.0, 0.0),
        (0.25, 0.0),
        (0.9, 3.0),
        (0.5, -1.0),
        (0.5, 0.0),
        (0.0, 0.0),
        (0.5, 0.0),
        (1.0, 1.0),
        (0.75, 0.5),
        (0.0, 2.0),
        (1.0, 1.0),
    ]
    .into_iter()
    .zip(0..)
    .map(|((lam, w), i)| (x(i), lam, w))
    .collect()
}

/// A spherical accumulator's mean, isotropic variance and weight are those of
/// its rows under their decayed weights: the variance the mean over the
/// features of the weighted squared deviations. Its ridge keeps the share
/// `λW / (λW + w)` at each row, and starts again where no history is left.
#[test]
fn a_spherical_accumulator_holds_its_rows_weighted_moments() {
    use super::EwCovSpherical;
    let mut full = EwCovSpherical::with_precision_prior(3, 1.0).unwrap();
    let mut mean_only = full.clone();
    let mut held: Vec<([f64; 3], f64)> = Vec::new();
    let (mut mean, mut var, mut scale, mut learned) = ([0.0; 3], 0.0, 1.0, 0);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * (1.0 + b.abs());
    for (t, (x, lam, w)) in spherical_rows().into_iter().enumerate() {
        full.update(&x, lam, w);
        mean_only.update_mean_only(&x, lam, w);
        if w >= 0.0 {
            let before: f64 = lam * held.iter().map(|r| r.1).sum::<f64>();
            held.iter_mut().for_each(|r| r.1 *= lam);
            if w > 0.0 {
                held.push((x, w));
                learned += 1;
                let a = before / (before + w);
                scale = if a > 0.0 { scale * a } else { 1.0 };
            }
        }
        let weight: f64 = held.iter().map(|r| r.1).sum();
        if weight > 0.0 {
            for (i, m) in mean.iter_mut().enumerate() {
                *m = held.iter().map(|r| r.1 * r.0[i]).sum::<f64>() / weight;
            }
            var = held
                .iter()
                .map(|r| r.1 * (0..3).map(|i| (r.0[i] - mean[i]).powi(2)).sum::<f64>())
                .sum::<f64>()
                / (3.0 * weight);
        }
        for (name, acc) in [("full", &full), ("mean only", &mean_only)] {
            let what = format!("{name}, row {t}");
            assert!(
                close(acc.n_eff(), weight),
                "{what}: {} {weight}",
                acc.n_eff()
            );
            for (&got, want) in acc.means().iter().zip(mean) {
                assert!(close(got, want), "{what}: mean {got} {want}");
            }
            let rows = serde_json::to_value(acc).unwrap()["rows_learned"].clone();
            assert_eq!(rows, serde_json::json!(learned), "{what}");
        }
        assert!(close(full.var(), var), "row {t}: {} {var}", full.var());
        let got = full.precision_scale();
        assert!(close(got, scale), "row {t}: scale {got} {scale}");
        assert_eq!((mean_only.var(), mean_only.precision_scale()), (0.0, 1.0));
    }
}

/// A restored spherical accumulator has its shape only where every length is
/// its width's, and valid numbers only where none is below 0.
#[test]
fn a_spherical_accumulator_of_another_shape_or_sign_is_told() {
    use super::EwCovSpherical;
    let acc = EwCovSpherical::from_moments(2, 3.0, &[1.0, 2.0], 0.5, 1.0).unwrap();
    assert!(acc.has_shape(2) && acc.has_valid_weights());
    assert!(!acc.has_shape(3));
    let edited = |field: &str, value: serde_json::Value| {
        let mut v = serde_json::to_value(&acc).unwrap();
        v[field] = value;
        serde_json::from_value::<EwCovSpherical>(v).unwrap()
    };
    for (field, value) in [
        ("k", serde_json::json!(3)),
        ("m", serde_json::json!([1.0])),
        ("m_lo", serde_json::json!([0.0])),
    ] {
        assert!(!edited(field, value).has_shape(2), "{field}");
    }
    for field in ["w_sum", "var", "precision_prior", "precision_scale"] {
        assert!(
            !edited(field, serde_json::json!(-1.0)).has_valid_weights(),
            "{field}"
        );
    }
}

/// A row that outweighs all before it takes the mean to itself, to the digits
/// it has; and a weight decayed below the smallest double is no weight.
#[test]
fn a_spherical_mean_keeps_its_digits_and_a_weight_decays_to_nothing() {
    use super::EwCovSpherical;
    let of = |w: f64, mean: f64| EwCovSpherical::from_moments(1, w, &[mean], 0.5, 1.0).unwrap();
    let mut acc = of(4.0, 1e10);
    acc.update_mean_only(&[1.0], 1.0, 1e20);
    let want = 1.0 + 4.0 * (1e10 - 1.0) / (4.0 + 1e20);
    assert!((acc.means()[0] - want).abs() < 1e-14, "{}", acc.means()[0]);
    for method in [
        EwCovSpherical::update,
        EwCovSpherical::update_mean_only,
        EwCovSpherical::update_cov_only,
    ] {
        let mut acc = of(1e-200, 1.0);
        method(&mut acc, &[2.0], 1e-200, 0.0);
        assert_eq!(acc.n_eff(), 0.0);
    }
}

/// A row whose target is missing has no likelihood and is still smoothed: the
/// row two before it is reported.
#[test]
fn a_row_without_a_target_is_still_reported_smoothed() {
    let sc = SwitchingCfg {
        intercept: true,
        order: 0,
        switching: vec![true],
        switching_variance: true,
        coefs: Some(vec![0.0, 4.0]),
        variances: Some(vec![1.0; 2]),
    };
    let c = extras(
        cfg(0, 2, HmmCovariance::Full),
        HmmCfgExtras {
            switching: Some(Box::new(sc)),
            smooth_lag: Some(2),
            ..Default::default()
        },
    );
    let mut m = Hmm::new(c).unwrap();
    let mut out = Smoothed::default();
    for i in 0..7_u32 {
        let y = (i != 4).then(|| 4.0 * f64::from(i % 2) + 0.1);
        m.label_next(ClockValue::F64(f64::from(i)));
        let step = m.step(&[], &[y], 1.0, 1.0);
        assert!(m.smoothed_into(&mut out));
        if i >= 2 {
            assert_eq!(step.pred[5].is_nan(), i == 4, "the likelihood, row {i}");
            assert!(step.pred[7..9].iter().all(|v| v.is_finite()), "row {i}");
            assert_eq!(out.emitted, [true], "row {i}");
            let label = Some(ClockValue::F64(f64::from(i - 2)));
            assert_eq!(out.label, [label], "row {i}");
        }
    }
}

/// A row of weight 0 leaves a spherical state's means to the bit, also where
/// their two parts would round to another first part if added again.
#[test]
fn a_row_of_no_weight_leaves_a_spherical_mean_to_the_bit() {
    let mut ew = EwCovSpherical::with_precision_prior(1, 1e-3).unwrap();
    ew.update(&[-4.1], 1.0, 1.0);
    ew.update(&[-47.2], 1.0, 1.0);
    let saved = serde_json::to_value(&ew).unwrap();
    let (hi, lo) = (ew.means()[0], saved["m_lo"][0].as_f64().unwrap());
    assert_ne!((hi + lo).to_bits(), hi.to_bits(), "{hi} {lo}");
    for update in [EwCovSpherical::update, EwCovSpherical::update_mean_only] {
        let mut after = ew.clone();
        update(&mut after, &[7.0], 1.0, 0.0);
        assert_eq!(after.means()[0].to_bits(), hi.to_bits());
        assert_eq!(serde_json::to_value(&after).unwrap(), saved);
    }
}

/// A state saved before the pooled scale was kept is seeded from the states
/// that have weight: one whose weight is gone adds nothing, though its
/// variance over its given one is past the largest double.
#[test]
fn a_state_of_no_weight_adds_nothing_to_a_loaded_states_scale() {
    let tiny = 1e-150;
    for (covariance, d) in [
        (HmmCovariance::Full, 2),
        (HmmCovariance::Diagonal, 2),
        (HmmCovariance::Full, Hmm::FACTOR_FROM),
    ] {
        let what = format!("{covariance:?} {d}");
        let diag = |v: f64| -> Vec<f64> {
            (0..d * d)
                .map(|i| if i % (d + 1) == 0 { v } else { 0.0 })
                .collect()
        };
        let mut c = cfg(d, 2, covariance);
        c.means = Some(vec![0.0; 2 * d]);
        c.covs = Some([diag(tiny), diag(1.0)].concat());
        let mut m = Hmm::new(c).unwrap();
        let prior = m.cfg.precision_prior;
        let means = vec![0.0; d];
        // State 0: a variance of 1e200 over a given one of 1e-150, at weight
        // 0. State 1: a variance of 2 over a given one of 1, at weight 3.
        for (s, (w, v)) in [(0.0, 1e200), (3.0, 2.0)].into_iter().enumerate() {
            let cov = EwCov::from_moments(d, w, &means, &diag(v), prior).unwrap();
            if covariance == HmmCovariance::Diagonal {
                m.diag_states[s] =
                    EwCovDiag::from_moments(d, w, &means, &vec![v; d], prior).unwrap();
            } else if d < Hmm::FACTOR_FROM {
                m.states[s] = cov;
            } else {
                if s == 0 {
                    m.states.clear();
                    m.factor_states.clear();
                }
                let ridged = diag(v + prior);
                let l = SpdFactor::of(&ridged, d).unwrap();
                m.factor_states.push(EwFactor::take_up(&cov, l));
            }
        }
        m.stabilize_loaded(2.0);
        let (scale, w) = m.stabilized.as_deref().unwrap().scale();
        assert_eq!(w, 3.0, "{what}");
        assert_eq!(scale.len(), d, "{what}");
        for &v in scale {
            assert!((v - 2.0).abs() <= 1e-12, "{what}: {v}");
        }
    }
}
