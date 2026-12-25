//! Every refusal of an HMM's settings, on both sides of its bound: the chain's
//! and the smoother's bytes, the warm-up's buffer, given states, the priors,
//! the parameters that learn, and a switching model's.

use super::*;
use crate::hmm::options::{HmmCfgExtras, HmmParams};
use crate::hmm::switching::SwitchingCfg;

fn cfg(k: usize, d: usize, covariance: HmmCovariance) -> HmmCfg {
    HmmCfg {
        n_features: d,
        k,
        decay: Decay::Halflife(100.0),
        covariance,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: None,
        covs: None,
        warm_rows: 40,
        seed_rule: SeedRule::First,
        seed: 7,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    }
}

fn full(k: usize, d: usize) -> HmmCfg {
    cfg(k, d, HmmCovariance::Full)
}

fn with(mut c: HmmCfg, set: impl FnOnce(&mut HmmCfgExtras)) -> HmmCfg {
    set(c.extras.get_or_insert_with(Box::default));
    c
}

/// What a new bank checks: a load leaves the warm-up's size out.
fn checked(c: &HmmCfg) -> Result<(), String> {
    c.validate().and_then(|()| c.refuse_warm_rows())
}

fn ok(c: &HmmCfg) {
    if let Err(e) = checked(c) {
        panic!("{e}");
    }
}

fn refuses(c: &HmmCfg, says: &str) {
    let why = checked(c).expect_err(says);
    assert!(why.contains(says), "{says}: {why}");
}

/// Identity matrices for `k` states of `d` features, and means apart.
fn given(mut c: HmmCfg) -> HmmCfg {
    let (k, d) = (c.k, c.n_features);
    c.means = Some((0..k * d).map(|i| i as f64).collect());
    c.covs = Some(match c.covariance {
        HmmCovariance::Spherical => vec![1.0; k],
        _ => (0..k * d * d)
            .map(|i| f64::from(u8::from((i % (d * d)) % (d + 1) == 0)))
            .collect(),
    });
    c
}

#[test]
fn only_full_without_a_shape_takes_the_pooled_target() {
    use HmmCovariance::{Diagonal, Full, Shared, Spherical};
    for (covariance, pooled) in [
        (Full, true),
        (Diagonal, false),
        (Spherical, false),
        (Shared, false),
    ] {
        assert_eq!(cfg(2, 3, covariance).takes_pooled_target(), pooled);
    }
    // Given states of different shapes are their own target.
    let mut shaped = given(full(2, 2));
    shaped.covs = Some(vec![2.0, 0.5, 0.5, 1.0, 1.0, 0.0, 0.0, 3.0]);
    assert!(!shaped.takes_pooled_target());
}

#[test]
fn the_parameters_that_learn_are_read_from_their_letters() {
    let none = HmmParams::NONE;
    assert!(!none.any());
    for one in [
        HmmParams { t: true, ..none },
        HmmParams { m: true, ..none },
        HmmParams { c: true, ..none },
    ] {
        assert!(one.any(), "{one:?}");
    }
    assert_eq!(HmmParams::parse("tmc").unwrap(), HmmParams::ALL);
    assert_eq!(HmmParams::parse("").unwrap(), none);
    assert_eq!(
        HmmParams::parse("mt").unwrap(),
        HmmParams {
            t: true,
            m: true,
            c: false
        }
    );
    for bad in ["s", "tt", "mm", "cc", "x"] {
        assert!(HmmParams::parse(bad).is_err(), "{bad}");
    }
    // What learns: everything, or what the letters name, or nothing; under
    // tvtp no transition is counted.
    assert_eq!(full(2, 1).effective_params(), HmmParams::ALL);
    let mut off = full(2, 1);
    off.learn = false;
    assert_eq!(off.effective_params(), none);
    let mut tvtp = full(2, 1);
    tvtp.tvtp = Some((vec![0.0; 4], vec![0.0; 4]));
    assert_eq!(
        tvtp.effective_params(),
        HmmParams {
            t: false,
            ..HmmParams::ALL
        }
    );
    let named = with(tvtp, |e| e.params = Some("tm".into()));
    assert_eq!(
        named.effective_params(),
        HmmParams {
            t: false,
            m: true,
            c: false
        }
    );
}

/// The transition matrices and states' moments may take the cap and no more.
#[test]
fn the_chain_may_take_the_cap_and_no_more() {
    let c = given(full(10, 1));
    let chain = Hmm::checked_chain_bytes(10, 1).unwrap();
    ok(&with(c.clone(), |e| e.max_state_bytes = Some(chain)));
    refuses(
        &with(c, |e| e.max_state_bytes = Some(chain - 1)),
        &format!("holds {chain} bytes a group in its transition matrices"),
    );
}

/// Rows of the warm-up buffer may take the budget and no more, whatever the
/// message says of the most that fit.
#[test]
fn the_warm_up_buffer_may_take_its_budget_and_no_more() {
    // A row of four features takes 64 bytes: 2^22 of them are the 256 MiB.
    let mut c = full(2, 4);
    c.warm_rows = 1 << 22;
    ok(&c);
    c.warm_rows += 1;
    refuses(
        &c,
        "Set warm_rows to 4194304 or below, and at least n_components",
    );
    // A span's rows are held as they come.
    c.warm_clock = Some(100.0);
    ok(&c);
    // Where even `k` rows are past it, the count goes down with `n_components`.
    let d = 1 << 17;
    let row = crate::KMeans::warm_mib(1, d);
    let most = (256.0 / row).floor();
    let mut wide = cfg(most as usize + 1, d, HmmCovariance::Diagonal);
    wide.extras = None;
    wide.warm_rows = wide.k;
    let why = wide.refuse_warm_rows().unwrap_err();
    assert!(why.contains("lower n_components and warm_rows to"), "{why}");
    assert!(why.contains(&format!("to {most} or below")), "{why}");
}

/// A switching model holding the regressors, the target and the exogenous
/// value of each warm-up row is held to the budget by their width.
#[test]
fn a_switching_warm_up_is_held_by_its_row_s_width() {
    // Two features and an intercept: three regressors, the target and the
    // exogenous value.
    let mut c = switching(2, 2, sc(true, 0, 3));
    c.tvtp = Some((vec![0.0; 4], vec![0.0; 4]));
    let width = 4;
    let rows = (256.0 / crate::KMeans::warm_mib(1, width)).floor() as usize;
    c.warm_rows = rows;
    ok(&c);
    c.warm_rows = rows + 1;
    refuses(&c, "which seed the states, would take");
}

#[test]
fn each_setting_holds_its_bound() {
    let mut c = full(2, 1);
    c.min_weight = 0.0;
    ok(&c);
    c.transition_prior = 0.0;
    ok(&c);
    let mut none = full(2, 0);
    refuses(&none, "needs at least one feature");
    none.n_features = 1;
    ok(&none);
    refuses(&full(1, 1), "n_components must be at least 2");
    let mut c = full(3, 2);
    c.warm_rows = 3;
    ok(&c);
    c.warm_rows = 2;
    refuses(&c, "warm_rows must be at least n_components (3)");
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        let mut c = full(2, 1);
        c.precision_prior = bad;
        refuses(&c, "precision_prior must be finite");
        let mut c = full(2, 1);
        c.prior_rows = Some(bad);
        refuses(&c, "prior_rows must be finite");
        let c = |d: f64| {
            let mut c = full(2, 1);
            c.warm_clock = Some(d);
            c
        };
        refuses(&c(bad), "warm_span must be a finite");
        ok(&c(1.0));
    }
    let mut c = full(2, 1);
    c.prior_rows = Some(2.0);
    ok(&c);
}

/// A transition matrix is `K x K`, each row a distribution to within 1e-9.
#[test]
fn a_transition_matrix_is_square_and_stochastic() {
    let at = |p: Vec<f64>| {
        let mut c = full(2, 1);
        c.transition = Some(p);
        c
    };
    ok(&at(vec![0.9, 0.1, 0.2, 0.8]));
    ok(&at(vec![1.0, 0.0, 0.0, 1.0]));
    refuses(&at(vec![0.5; 3]), "must be a 2 by 2 matrix");
    refuses(
        &at(vec![0.9, 0.1, 0.2, 0.7]),
        "row 1 (counting from 0) does not",
    );
    refuses(
        &at(vec![1.1, -0.1, 0.2, 0.8]),
        "row 0 (counting from 0) does not",
    );
    refuses(
        &at(vec![0.5, 0.4, 0.2, 0.7]),
        "rows 0, 1 (counting from 0) do not",
    );
}

/// Given means and covariances hold one row of each state, finite, each
/// covariance symmetric and positive definite.
#[test]
fn given_states_hold_every_state_s_values() {
    let good = given(full(3, 2));
    ok(&good);
    let mut c = good.clone();
    c.means = Some(vec![0.0; 5]);
    refuses(
        &c,
        "means must hold one row of 2 values for each of the 3 states",
    );
    let mut c = good.clone();
    c.covs = Some(vec![1.0; 7]);
    refuses(
        &c,
        "covs must hold a 2 by 2 matrix for each of the 3 states",
    );
    for (state, i, v, says) in [
        (1, 1, 0.5, "state 1 (counting from 0) must be symmetric"),
        (
            2,
            3,
            -1.0,
            "state 2 (counting from 0) must be positive definite",
        ),
    ] {
        let mut c = good.clone();
        let covs = c.covs.as_mut().unwrap();
        covs[state * 4 + i] = v;
        refuses(&c, says);
    }
    for (name, bad) in [("means", f64::NAN), ("covs", f64::INFINITY)] {
        let mut c = good.clone();
        let target = if name == "means" {
            &mut c.means
        } else {
            &mut c.covs
        };
        target.as_mut().unwrap()[0] = bad;
        refuses(&c, &format!("{name} must be finite"));
    }
    // A variance for each state under spherical, above 0.
    let good = given(cfg(3, 2, HmmCovariance::Spherical));
    ok(&good);
    let mut c = good.clone();
    c.covs = Some(vec![1.0; 2]);
    refuses(&c, "one positive variance for each of the 3 states");
    let mut c = good.clone();
    c.covs = Some(vec![1.0, 0.0, 1.0]);
    refuses(&c, "state 1 (counting from 0) must be above 0");
}

/// Means and covariances are symmetric to within a relative tolerance of
/// 1e-12, at any size.
#[test]
fn a_given_covariance_is_symmetric_to_a_relative_1e_12() {
    let at = |a: f64, b: f64| {
        let mut c = given(full(2, 2));
        let big = 2.0 * a.abs().max(b.abs()).max(1.0);
        c.covs = Some(vec![big, a, b, big, 1.0, 0.0, 0.0, 1.0]);
        c.validate()
    };
    // At the size of 1e6, within 1e-6 is symmetric.
    at(1e6, 1e6 + 5e-7).unwrap();
    assert!(at(1e6, 1e6 + 5e-6).is_err());
    // Near 0, within 1e-12 is.
    at(0.0, 5e-13).unwrap();
    assert!(at(0.0, 5e-12).is_err());
    assert!(at(-3.0, 3.0).is_err());
    // Exactly the tolerance is within it.
    let a = 1e-12 * (1.0 + 1e-12);
    assert_eq!((a - 0.0f64).abs(), 1e-12 * (1.0 + a));
    at(a, 0.0).unwrap();
}

#[test]
fn a_model_that_learns_nothing_needs_its_states() {
    let mut c = full(2, 1);
    c.learn = false;
    refuses(&c, "with learn off, the model needs means and covs");
    ok(&given(c));
    let none = with(full(2, 1), |e| e.params = Some(String::new()));
    refuses(&none, "needs means and covs");
    let mut off = full(2, 1);
    off.learn = false;
    ok(&with(given(off), |e| e.params = Some(String::new())));
    ok(&full(2, 1));
    let mut c = full(2, 1);
    c.means = Some(vec![0.0, 1.0]);
    refuses(&c, "only means is");
}

#[test]
fn params_agree_with_learn_and_tvtp() {
    let named = |learn, params: &str| {
        let mut c = given(full(2, 1));
        c.learn = learn;
        with(c, |e| e.params = Some(params.into()))
    };
    ok(&named(true, "tm"));
    refuses(&named(false, "t"), "learn=False conflicts with params");
    refuses(&named(true, ""), "learn=True conflicts with params");
    let mut t = named(true, "t");
    t.tvtp = Some((vec![0.0; 4], vec![0.0; 4]));
    refuses(&t, "does not apply under tvtp_coef");
    let mut m = named(true, "m");
    m.tvtp = t.tvtp.clone();
    ok(&m);
}

#[test]
fn a_smoother_has_a_lag_or_a_span_above_0() {
    let lag = |l| with(full(2, 1), |e| e.smooth_lag = Some(l));
    ok(&lag(1));
    refuses(&lag(0), "smooth_lag must be at least 1 row");
    let span = |s| with(full(2, 1), |e| e.smooth_span = Some(s));
    ok(&span(1.0));
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        refuses(&span(bad), "smooth_span must be a positive number");
    }
    refuses(
        &with(lag(2), |e| e.smooth_span = Some(1.0)),
        "two smoothers",
    );
    refuses(
        &with(full(2, 1), |e| e.max_state_bytes = Some(0)),
        "max_state_bytes must be above 0",
    );
}

/// A lag's rows may take the cap and no more; a lag of 0 names its own fault
/// alone.
#[test]
fn a_smoother_may_take_the_cap_and_no_more() {
    let c = given(full(2, 1));
    let bytes = crate::hmm::smooth::HmmSmoother::bytes(2, 200, false);
    let at = |cap| {
        with(c.clone(), |e| {
            e.smooth_lag = Some(200);
            e.max_state_bytes = Some(cap);
        })
    };
    ok(&at(bytes));
    refuses(
        &at(bytes - 1),
        "smooth_lag = 200 with n_components = 2 holds",
    );
    let tiny = with(c.clone(), |e| {
        e.smooth_lag = Some(0);
        e.max_state_bytes = Some(1);
    });
    let why = tiny.validate().unwrap_err();
    assert!(!why.contains("smooth_lag = 0 with"), "{why}");
}

#[test]
fn means_weight_is_a_positive_count_of_rows_for_given_means() {
    let at = |w| with(given(full(2, 1)), |e| e.means_weight = Some(w));
    ok(&at(1e-3));
    ok(&at(5.0));
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        refuses(&at(bad), "means_weight must be finite and above 0");
    }
    refuses(
        &with(full(2, 1), |e| e.means_weight = Some(1.0)),
        "means_weight requires given means and covs",
    );
    for half in [true, false] {
        let mut c = with(full(2, 1), |e| e.means_weight = Some(1.0));
        if half {
            c.means = Some(vec![0.0, 1.0]);
        } else {
            c.covs = Some(vec![1.0, 1.0]);
        }
        refuses(&c, "means_weight requires given means and covs");
    }
    refuses(
        &with(at(1.0), |e| e.params = Some("c".into())),
        "means_weight does not apply when means are not learned",
    );
    ok(&with(at(1.0), |e| e.params = Some("m".into())));
}

#[test]
fn a_covariance_prior_is_the_only_prior_of_learned_covariances() {
    let weight = |w| with(full(2, 1), |e| e.covariance_weight = Some(w));
    ok(&weight(0.0));
    ok(&weight(3.0));
    for bad in [-1.0, f64::INFINITY, f64::NAN] {
        refuses(
            &weight(bad),
            "covariance_weight must be finite and at least 0",
        );
    }
    let prior = with(full(2, 1), |e| e.covariance_prior = Some(vec![1.0]));
    ok(&prior);
    for c in [prior.clone(), weight(1.0)] {
        let mut both = c.clone();
        both.prior_rows = Some(2.0);
        refuses(&both, "cannot be used beside prior_rows");
        refuses(
            &with(c, |e| e.params = Some("m".into())),
            "do not apply when covariances are not learned",
        );
    }
    let bad = with(full(2, 1), |e| e.covariance_prior = Some(vec![f64::NAN]));
    refuses(&bad, "covariance_prior must be finite");
}

fn prior(covariance: HmmCovariance, values: Vec<f64>) -> HmmCfg {
    with(cfg(3, 2, covariance), |e| e.covariance_prior = Some(values))
}

/// The prior takes one value, one per state or per feature, or a matrix, as
/// the covariance does, each at least 0.
#[test]
fn a_prior_has_the_covariance_s_own_shapes() {
    use HmmCovariance::{Diagonal, Full, Shared, Spherical};
    let identity = |n: usize| -> Vec<f64> { (0..n).flat_map(|_| [1.0, 0.0, 0.0, 1.0]).collect() };
    for (covariance, fit, unfit) in [
        (Spherical, vec![1, 3], vec![2, 4]),
        (Diagonal, vec![1, 2, 6], vec![3, 4, 5]),
    ] {
        for n in fit {
            ok(&prior(covariance, vec![1.0; n]));
            let mut zero = vec![1.0; n];
            zero[n - 1] = 0.0;
            ok(&prior(covariance, zero));
            let mut negative = vec![1.0; n];
            negative[n - 1] = -1.0;
            refuses(&prior(covariance, negative), "must be at least 0");
        }
        for n in unfit {
            refuses(
                &prior(covariance, vec![1.0; n]),
                "covariance_prior must hold 1",
            );
        }
    }
    for (covariance, fit, unfit) in [
        (Full, vec![4, 12], vec![2, 3, 8, 16]),
        (Shared, vec![4], vec![2, 8, 12]),
    ] {
        ok(&prior(covariance, vec![0.0]));
        ok(&prior(covariance, vec![2.0]));
        refuses(&prior(covariance, vec![-1.0]), "Give a non-negative scalar");
        for n in fit {
            ok(&prior(covariance, identity(n / 4)));
            let mut indefinite = identity(n / 4);
            indefinite[n - 3] = 2.0;
            indefinite[n - 2] = 2.0;
            let why = prior(covariance, indefinite).validate().unwrap_err();
            assert!(why.contains("positive semidefinite"), "{why}");
            // A matrix for each state is named by its state.
            let named = why.contains(&format!("for state {} ", n / 4 - 1));
            assert_eq!(named, n > 4, "{why}");
        }
        for n in unfit {
            refuses(
                &prior(covariance, vec![1.0; n]),
                "covariance_prior must hold 1",
            );
        }
    }
}

/// A matrix of a prior is symmetric and positive semidefinite; a singular one
/// is one too, whatever its size.
#[test]
fn a_prior_matrix_is_symmetric_and_semidefinite() {
    let at = |m: [f64; 9]| {
        let c = with(cfg(2, 3, HmmCovariance::Full), |e| {
            e.covariance_prior = Some(m.to_vec())
        });
        c.validate()
    };
    let says = |m: [f64; 9], s: &str| {
        let why = at(m).unwrap_err();
        assert!(why.contains(s), "{s}: {why}");
    };
    at([0.0; 9]).unwrap();
    at([2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0]).unwrap();
    // Singular, at a large size and a small one.
    at([1e6; 9]).unwrap();
    at([1e-6; 9]).unwrap();
    // A zero on the diagonal of a semidefinite matrix.
    at([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
    for (i, j) in [(0, 1), (0, 2), (1, 2)] {
        let mut m = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0];
        m[i * 3 + j] = 0.5;
        says(m, &format!("entry ({i}, {j}) is 0.5 and ({j}, {i}) is 0"));
    }
    // Symmetric to a relative 1e-12.
    let mut m = [1e6, 0.0, 0.0, 0.0, 1e6, 0.0, 0.0, 0.0, 1e6];
    m[1] = 1.0;
    m[3] = 1.0 + 5e-13;
    at(m).unwrap();
    m[3] = 1.0 + 5e-12;
    says(m, "must be symmetric");
    for i in 0..3 {
        let mut m = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0];
        m[i * 3 + i] = -1.0;
        says(m, "a diagonal entry is negative");
    }
    // Indefinite, with a positive diagonal, and with no zero in it.
    says(
        [1.0, 2.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "but it is not",
    );
    says(
        [1.0, 2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0, 1.0],
        "but it is not",
    );
}

// ------------------------------------------------------- switching models

fn sc(intercept: bool, order: usize, terms: usize) -> SwitchingCfg {
    SwitchingCfg {
        intercept,
        order,
        switching: vec![true; terms],
        switching_variance: true,
        coefs: None,
        variances: None,
    }
}

fn switching(k: usize, d: usize, s: SwitchingCfg) -> HmmCfg {
    with(cfg(k, d, HmmCovariance::Full), |e| {
        e.switching = Some(Box::new(s))
    })
}

fn told(k: usize, coefs: Vec<f64>, variances: Vec<f64>) -> HmmCfg {
    let mut s = sc(true, 0, 2);
    (s.coefs, s.variances) = (Some(coefs), Some(variances));
    switching(k, 1, s)
}

#[test]
fn a_switching_model_refuses_a_gaussian_s_settings() {
    let c = switching(2, 1, sc(true, 0, 2));
    ok(&c);
    let mut bad = c.clone();
    bad.means = Some(vec![0.0, 1.0]);
    refuses(&bad, "regimes of a regression instead");
    let mut bad = c.clone();
    bad.covs = Some(vec![1.0, 1.0]);
    refuses(&bad, "regimes of a regression instead");
    for bad in [
        with(c.clone(), |e| e.params = Some("tm".into())),
        with(c.clone(), |e| e.means_weight = Some(1.0)),
        with(c.clone(), |e| e.covariance_prior = Some(vec![1.0])),
        with(c.clone(), |e| e.covariance_weight = Some(1.0)),
    ] {
        refuses(&bad, "is a Gaussian state's parameter");
    }
}

#[test]
fn given_regimes_are_filtered_from_the_first_row() {
    let c = told(2, vec![0.0, 1.0, 1.0, 2.0], vec![1.0, 2.0]);
    ok(&c);
    let mut span = c.clone();
    span.warm_clock = Some(5.0);
    refuses(
        &span,
        "warm_span does not apply when coefs and variances are given",
    );
    // A span for regimes to fit is one to learn from.
    let mut fit = switching(2, 1, sc(true, 0, 2));
    fit.warm_clock = Some(5.0);
    ok(&fit);
    let mut off = switching(2, 1, sc(true, 0, 2));
    off.learn = false;
    refuses(&off, "a target's regimes need coefs and variances");
    let mut given = c.clone();
    given.learn = false;
    ok(&given);
}

#[test]
fn given_coefficients_are_shaped_finite_and_switch_as_said() {
    let good = vec![0.0, 1.0, 1.0, 2.0];
    refuses(
        &told(2, vec![0.0; 3], vec![1.0, 1.0]),
        "coefs must hold one row of 2 coefficients",
    );
    refuses(
        &told(2, good.clone(), vec![1.0]),
        "variances must hold one variance for each of the 2 regimes",
    );
    refuses(
        &told(2, vec![f64::NAN, 1.0, 1.0, 2.0], vec![1.0, 1.0]),
        "coefs must be finite",
    );
    for bad in [0.0, -1.0, f64::INFINITY] {
        refuses(
            &told(2, good.clone(), vec![1.0, bad]),
            "each of variances must be finite and above 0",
        );
    }
    // A term that does not switch has one value, and so does the variance.
    let held = |coefs: Vec<f64>, variances: Vec<f64>, fixed: usize, one_variance: bool| {
        let mut s = sc(true, 0, 2);
        s.switching[fixed] = false;
        s.switching_variance = !one_variance;
        (s.coefs, s.variances) = (Some(coefs), Some(variances));
        switching(3, 1, s)
    };
    let same = vec![5.0, 1.0, 5.0, 2.0, 5.0, 3.0];
    ok(&held(same.clone(), vec![1.0; 3], 0, true));
    ok(&held(
        vec![1.0, 7.0, 2.0, 7.0, 3.0, 7.0],
        vec![1.0; 3],
        1,
        true,
    ));
    for at in [2, 4] {
        let mut differs = same.clone();
        differs[at] = 6.0;
        refuses(
            &held(differs, vec![1.0; 3], 0, true),
            "term 0 (counting from 0)",
        );
    }
    refuses(
        &held(same, vec![1.0, 1.0, 2.0], 0, true),
        "the variance does not switch",
    );
    let mut s = sc(true, 0, 2);
    s.coefs = Some(good);
    refuses(&switching(2, 1, s), "only coefs is");
    let mut s = sc(true, 0, 2);
    s.variances = Some(vec![1.0, 1.0]);
    refuses(&switching(2, 1, s), "only variances is");
    refuses(
        &switching(2, 0, sc(false, 0, 0)),
        "at least one term to regress on",
    );
    refuses(
        &switching(2, 1, sc(true, 0, 3)),
        "one value for each of the 2 terms",
    );
}

/// Under tvtp the matrices are both `K x K` and finite, and no transition
/// prior is read.
#[test]
fn tvtp_takes_two_finite_square_matrices() {
    let at = |a: Vec<f64>, b: Vec<f64>| {
        let mut c = full(3, 1);
        c.tvtp = Some((a, b));
        c
    };
    ok(&at(vec![0.0; 9], vec![0.0; 9]));
    for (a, b) in [(9, 8), (8, 9), (6, 6), (3, 3)] {
        refuses(&at(vec![0.0; a], vec![0.0; b]), "two 3 by 3 matrices");
    }
    let mut nan = vec![0.0; 9];
    nan[4] = f64::NAN;
    refuses(&at(vec![0.0; 9], nan.clone()), "tvtp_coef must be finite");
    refuses(&at(nan, vec![0.0; 9]), "tvtp_coef must be finite");
    let mut c = at(vec![0.0; 9], vec![0.0; 9]);
    c.transition = Some(vec![1.0 / 3.0; 9]);
    refuses(&c, "transition does not apply under tvtp_coef");
}

/// Over three features a prior matrix is nine values, one or one per state,
/// and nothing else.
#[test]
fn a_prior_matrix_over_three_features_is_nine_values() {
    use HmmCovariance::{Full, Shared};
    let identity = |n: usize| -> Vec<f64> {
        (0..n * 9)
            .map(|i| f64::from(u8::from((i % 9) % 4 == 0)))
            .collect()
    };
    let at = |covariance, values: Vec<f64>| {
        with(cfg(2, 3, covariance), |e| e.covariance_prior = Some(values))
    };
    ok(&at(Full, identity(1)));
    ok(&at(Full, identity(2)));
    ok(&at(Shared, identity(1)));
    for n in [6, 8, 10, 12, 16, 17, 19] {
        refuses(&at(Full, vec![1.0; n]), "covariance_prior must hold 1");
        refuses(&at(Shared, vec![1.0; n]), "covariance_prior must hold 1");
    }
    refuses(&at(Shared, identity(2)), "covariance_prior must hold 1");
    // A state's own matrix is checked, the second's too.
    let mut bad = identity(2);
    bad[9 + 1] = 0.5;
    refuses(
        &at(Full, bad),
        "for state 1 (counting from 0) must be symmetric",
    );
}

/// A prior matrix is checked over its own entries: its tolerance is a relative
/// 1e-12 inclusive, and its scale is its diagonal.
#[test]
fn a_prior_matrix_is_checked_over_its_own_entries() {
    let at = |m: Vec<f64>| {
        let d = if m.len() == 4 { 2 } else { 3 };
        with(cfg(2, d, HmmCovariance::Full), |e| {
            e.covariance_prior = Some(m)
        })
        .validate()
    };
    // Exactly the tolerance apart, and near 0.
    let a = 1e-12 * (1.0 + 1e-12);
    assert_eq!(a, 1e-12 * (1.0 + a));
    at(vec![1.0, a, 0.0, 1.0]).unwrap();
    at(vec![1.0, 0.0, 5e-13, 1.0]).unwrap();
    assert!(at(vec![1.0, 0.0, 5e-12, 1.0]).is_err());
    // Indefinite, and its diagonal is 0 everywhere but the last entry.
    let why = at(vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0, 1.0]).unwrap_err();
    assert!(why.contains("but it is not"), "{why}");
}
