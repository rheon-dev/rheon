//! The mixture given to a class no row has carried, and the jitter of
//! independent features' variances: their definitions where an output of the
//! model cannot reach them, and the work they save where one cannot show it.

use super::*;
use crate::{Decay, OnlineModel};

/// A mixture is formed only for a row scored while a class is unseen: none
/// once every class has a row.
#[test]
fn a_mixture_is_formed_only_while_a_class_is_unseen() {
    let formed = || MIXTURES.with(std::cell::Cell::get);
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        let mut m = EwClass::new(EwClassCfg {
            n_features: 1,
            n_classes: 2,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: 0.0,
            covariance,
            precision_prior: 0.1,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            shrinkage: None,
        })
        .unwrap();
        m.step(&[0.0], &[Some(0.0)], 0.0, 1.0);
        let before = formed();
        // Class 1 has no row yet: this row is scored with a mixture.
        m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
        assert_eq!(formed(), before + 1, "{covariance:?}");
        m.step(&[0.5], &[Some(1.0)], 1.0, 1.0);
        assert_eq!(formed(), before + 1, "{covariance:?}");
    }
}

/// The mixture is `ln(Σ_seen e^ell) − ln(Σ_seen share)` added to each
/// unseen class's log share, about the largest of the seen: one far below it,
/// read last, is no base.
#[test]
fn an_unseen_class_takes_the_mixture_of_the_seen() {
    let (a, b) = (-5.0_f64, -1005.0_f64);
    let mut ell = [a, 0.1_f64.ln(), b];
    share_unseen(&[1.0, 0.0, 1.0], None, &mut ell);
    let want = 0.1_f64.ln() + a.exp().ln() - (1.0 - 0.1_f64).ln();
    assert!((ell[1] - want).abs() < 1e-12, "{} {want}", ell[1]);
    assert_eq!([ell[0], ell[2]], [a, b]);
}

/// Variances all 0 take the jitter `full` takes, and are scored as
/// univariate t densities at it; positive ones climb no ladder.
#[test]
fn variances_of_0_take_the_jitter_and_positive_ones_none() {
    let climbed = || LADDERS.with(std::cell::Cell::get);
    let before = climbed();
    features_log_density(&[0.5, 1.0], |_| 2.0, 1.5, 4.0).unwrap();
    assert_eq!(climbed(), before);
    let got = features_log_density(&[0.5, 1.0], |_| 0.0, 1.5, 4.0).unwrap();
    assert_eq!(climbed(), before + 1);
    let jitter = crate::solve::diagonal_jitter(2, |_| 0.0).unwrap();
    assert!(jitter > 0.0);
    let want: f64 = [0.5, 1.0_f64]
        .iter()
        .map(|d| {
            t_constant(4.0, 1)
                - 0.5 * 1.5_f64.ln()
                - 0.5 * jitter.ln()
                - 0.5 * 5.0 * (d * d / jitter / (1.5 * 4.0)).ln_1p()
        })
        .sum();
    assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} {want}");
    // A variance that is not a number has no rung.
    assert_eq!(features_log_density(&[0.5], |_| f64::NAN, 1.0, 4.0), None);
}

/// One variance of 0 after positive ones takes the jitter too, and the
/// features before it are read again with it: nothing of the pass without
/// jitter is kept.
#[test]
fn a_late_variance_of_0_jitters_every_feature() {
    let (d, vars) = ([0.5, 1.0, -2.0], [2.0, 3.0, 0.0_f64]);
    let got = features_log_density(&d, |i| vars[i], 1.5, 4.0).unwrap();
    let jitter = crate::solve::diagonal_jitter(3, |i| vars[i]).unwrap();
    assert!(jitter > 0.0);
    let want: f64 = d
        .iter()
        .zip(vars)
        .map(|(d, v)| {
            t_constant(4.0, 1)
                - 0.5 * 1.5_f64.ln()
                - 0.5 * (v + jitter).ln()
                - 0.5 * 5.0 * (d * d / (v + jitter) / (1.5 * 4.0)).ln_1p()
        })
        .sum();
    assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} {want}");
}

/// The logs `features_log_density` takes before its two products could leave
/// the doubles, counted: of the variances, `(products, tails)`, over `vars`
/// and the deviations `d` at scale `1/4` (`s = 1`, `nu = 4`), with the
/// density beside the sum of the features' own.
fn logs_taken(d: &[f64], vars: &[f64]) -> (usize, usize) {
    let counts = || {
        (
            PRODUCTS.with(std::cell::Cell::get),
            TAILS.with(std::cell::Cell::get),
        )
    };
    let before = counts();
    let got = features_log_density(d, |i| vars[i], 1.0, 4.0).unwrap();
    let after = counts();
    let want: f64 = d
        .iter()
        .zip(vars)
        .map(|(d, v)| t_constant(4.0, 1) - 0.5 * v.ln() - 2.5 * (d * (d / v) / 4.0).ln_1p())
        .sum();
    assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} {want}");
    (after.0 - before.0, after.1 - before.1)
}

/// Two logs of a product are taken only where the next factor would carry it
/// past `1e100` (or under `1e-100`), or a term is past `1e100`.
#[test]
fn a_log_is_taken_only_where_a_product_would_leave_the_doubles() {
    // Nothing out of range.
    assert_eq!(logs_taken(&[0.5, 1.0, 2.0], &[2.0, 3.0, 0.5]), (0, 0));
    // The second variance would carry the product to 1e120.
    assert_eq!(logs_taken(&[1.0, 1.0], &[1e60, 1e60]), (1, 0));
    // Terms of 2.5e199 each are folded in as they come.
    assert_eq!(logs_taken(&[1e100, 1e100], &[1.0, 1.0]), (0, 2));
    // A term of exactly 1e100 is not past it, alone or before a small one.
    let at = 1.0 / (4.0 * 1e100);
    assert_eq!(1.0 * (1.0 / at) * 0.25, 1e100);
    assert_eq!(logs_taken(&[1.0], &[at]).1, 0);
    assert_eq!(logs_taken(&[1.0, 1.0], &[at, 1.0]).1, 0);
}

/// Fixed `priors` valid within `1e-6` of 1, or with a tiny seen class share
/// (`1e-17`), must never cancel `1 - unseen` to `<= 0` (`NaN`/`-inf`) or
/// distort the seen mass; every unseen class keeps its exact normalized prior.
#[test]
fn fixed_priors_with_unseen_classes_avoid_cancellation_and_nan() {
    let cases = [
        // Sum = 1.0000005 (passes validation): `1 - unseen = -4e-7` previously gave NaN.
        [1e-7, 0.5, 0.500_000_4],
        // Sum = 1.0: `1 - 1.0 = 0.0` previously gave `-inf` -> NaN.
        [1e-17, 0.5, 0.5],
        // Sum = 0.9999995: `1 - unseen = 6e-7` previously distorted class 0 by 6x.
        [1e-7, 0.5, 0.499_999_4],
    ];
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        for priors in cases {
            let sum: f64 = priors.iter().sum();
            let mut m = EwClass::with_opts(
                EwClassCfg {
                    n_features: 2,
                    n_classes: 3,
                    decay: Decay::Halflife(f64::INFINITY),
                    min_weight: 0.0,
                    covariance,
                    precision_prior: 0.1,
                    window: None,
                    window_every: None,
                    max_rows_between_snapshots: None,
                    shrinkage: None,
                },
                EwClassOpts {
                    priors: Some(priors.to_vec()),
                    ..EwClassOpts::default()
                },
            )
            .unwrap();
            // Teach only class 0, leaving classes 1 and 2 unseen.
            m.step(&[1.0, -1.0], &[Some(0.0)], 0.0, 1.0);
            m.step(&[1.5, -0.5], &[Some(0.0)], 1.0, 1.0);
            let out = m.predict(&[1.2, -0.8], 1.0);
            assert_eq!(
                out.withheld,
                crate::Reason::None,
                "{covariance:?} {priors:?}"
            );
            assert!(
                out.pred.iter().all(|v| v.is_finite()),
                "{covariance:?} {priors:?}: {:?}",
                out.pred
            );
            for c in 0..3 {
                let want = priors[c] / sum;
                let got = out.pred[1 + c];
                assert!(
                    (got - want).abs() <= 1e-12 * want,
                    "{covariance:?} {priors:?} c={c}: got={got:e} want={want:e}"
                );
            }
        }
    }
    // Two seen classes + one unseen class with tiny seen share: unseen keeps its prior,
    // seen classes split the remaining mass by their predictive densities.
    let priors = [1e-7, 1e-7, 0.999_999_8];
    let mut m = EwClass::with_opts(
        EwClassCfg {
            n_features: 1,
            n_classes: 3,
            decay: Decay::Halflife(f64::INFINITY),
            min_weight: 0.0,
            covariance: Covariance::Full,
            precision_prior: 0.1,
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            shrinkage: None,
        },
        EwClassOpts {
            priors: Some(priors.to_vec()),
            ..EwClassOpts::default()
        },
    )
    .unwrap();
    for x in [-5.0, -4.5, -5.5] {
        m.step(&[x], &[Some(0.0)], 1.0, 1.0);
    }
    for x in [5.0, 4.5, 5.5] {
        m.step(&[x], &[Some(1.0)], 1.0, 1.0);
    }
    let out = m.predict(&[-5.0], 1.0);
    assert_eq!(out.withheld, crate::Reason::None);
    assert!((out.pred[3] - priors[2]).abs() < 1e-12, "{:?}", out.pred);
    assert!(out.pred[1] > out.pred[2] && (out.pred[1] + out.pred[2] - 2e-7).abs() < 1e-15);
}
