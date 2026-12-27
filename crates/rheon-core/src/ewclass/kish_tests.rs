//! The window's snapshot of a classifier and the Kish size of its labelled
//! rows: the bytes the model says its next snapshot will take are the ones
//! the ring then holds, and `(Σw)² / Σw²` of the rows however far their
//! squares have decayed.

use super::*;
use crate::model::OnlineModel;

fn cfg(covariance: Covariance, half_life: f64) -> EwClassCfg {
    EwClassCfg {
        n_features: 2,
        n_classes: 2,
        decay: Decay::Halflife(half_life),
        min_weight: 0.0,
        covariance,
        precision_prior: 0.1,
        window: Some(1e9),
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

/// What a shadow of the ring says the next row will hold, from the model's
/// own `next_bytes`, is what the ring then holds: on the first row, which a
/// window without decay gives its low parts, and after it.
#[test]
fn the_next_snapshot_is_the_size_the_model_says() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        for half_life in [f64::INFINITY, 50.0] {
            let mut m = EwClass::new(cfg(covariance, half_life)).unwrap();
            for (i, c) in [0.0, 1.0, 0.0, 1.0, 1.0].into_iter().enumerate() {
                let mut shadow = m.window_shadow().unwrap();
                shadow.learn(1.0, None);
                m.step(&[i as f64, 1.0 - i as f64], &[Some(c)], 1.0, 1.0);
                assert_eq!(
                    m.window_shadow().unwrap().bytes(),
                    shadow.bytes(),
                    "{covariance:?} {half_life} row {i}"
                );
            }
        }
    }
}

/// Rows of weights 1, 2 and 3 in two classes, then 600 half-lives of an
/// unlabelled row: their squares are below the doubles, and their Kish size
/// is still `6² / 14`. No row has left the window.
#[test]
fn the_labelled_rows_keep_their_kish_size_under_a_deep_decay() {
    let mut m = EwClass::new(cfg(Covariance::Full, 1.0)).unwrap();
    for (c, w) in [(0.0, 1.0), (1.0, 2.0), (0.0, 3.0)] {
        m.step(&[w, 1.0], &[Some(c)], 0.0, w);
    }
    let want = 36.0 / 14.0;
    assert!((m.label_kish() - want).abs() < 1e-12, "{}", m.label_kish());
    m.step(&[1.0, 1.0], &[None], 600.0, 1.0);
    assert!((m.label_kish() - want).abs() < 1e-12, "{}", m.label_kish());
}

/// [`EwCovDiag`] keeps a scaled [`crate::sqsum::KishSum`] just like [`EwCov`],
/// so under `diagonal` the Kish size is preserved across 600 half-lives of
/// decay (past the 537-half-life threshold where unscaled squares underflow).
#[test]
fn a_diagonal_classifiers_size_survives_deep_decay() {
    let mut m = EwClass::new(cfg(Covariance::Diagonal, 1.0)).unwrap();
    assert_eq!(m.label_kish(), 0.0);
    for (c, w) in [(0.0, 1.0), (1.0, 2.0), (0.0, 3.0)] {
        m.step(&[w, 1.0], &[Some(c)], 0.0, w);
    }
    let want = 36.0 / 14.0;
    assert!((m.label_kish() - want).abs() < 1e-12);
    m.step(&[1.0, 1.0], &[None], 600.0, 1.0);
    assert!(
        (m.label_kish() - want).abs() < 1e-12,
        "got {}, want {want}",
        m.label_kish()
    );
}

/// The size is read down to the smallest normal weight, one row's size 1
/// there, and is 0 below it, where the weight has no digits to read
/// ([`crate::sqsum::count`]).
#[test]
fn the_size_is_read_while_the_weight_is_a_normal_double() {
    for (half_lives, want) in [(1022.0, 1.0), (1030.0, 0.0)] {
        let mut m = EwClass::new(cfg(Covariance::Full, 1.0)).unwrap();
        m.step(&[1.0, 1.0], &[Some(0.0)], 0.0, 1.0);
        m.step(&[1.0, 1.0], &[None], half_lives, 1.0);
        assert_eq!(m.classes[0].n_eff(), 0.5f64.powf(half_lives));
        assert_eq!(m.label_kish(), want, "{half_lives}");
    }
}
