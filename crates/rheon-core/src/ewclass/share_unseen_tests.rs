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

/// The mixture is `ln(Σ_seen e^ell) − ln(1 − Σ_unseen share)` added to each
/// unseen class's log share, about the largest of the seen: one far below it,
/// read last, is no base.
#[test]
fn an_unseen_class_takes_the_mixture_of_the_seen() {
    let (a, b) = (-5.0_f64, -1005.0_f64);
    let mut ell = [a, 0.1_f64.ln(), b];
    share_unseen(&[1.0, 0.0, 1.0], &mut ell);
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
