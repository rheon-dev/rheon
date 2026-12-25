//! The labelled rows' Kish size where their squares have faded below the
//! doubles, and the size a window's next snapshot takes.

use super::*;
use crate::OnlineModel;

fn cfg(covariance: Covariance, half_life: f64, window: Option<f64>) -> EwClassCfg {
    EwClassCfg {
        n_features: 2,
        n_classes: 2,
        decay: Decay::Halflife(half_life),
        min_weight: 0.0,
        covariance,
        precision_prior: 1.0,
        window,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

/// A row of class 0 at weight `w`, `d` clock units after the one before; no
/// label where `class` is `None`.
fn row(m: &mut EwClass, class: Option<usize>, d: f64, w: f64) {
    m.step(&[1.0, -2.0], &[class.map(|c| c as f64)], d, w);
}

/// Kish's size of weights `1` and `4`: `(1 + 4)² / (1 + 16)`.
const TWO: f64 = 25.0 / 17.0;

/// `(Σw)² / Σw²` whatever the weights have decayed to, one class alone or
/// two, down to where the weight is past the normal doubles, and 0 there.
#[test]
fn the_kish_size_is_of_the_weights_however_far_they_have_decayed() {
    let mut m = EwClass::new(cfg(Covariance::Full, 1.0, None)).unwrap();
    row(&mut m, Some(0), 0.0, 1.0);
    row(&mut m, Some(0), 0.0, 4.0);
    assert!((m.label_kish() - TWO).abs() < 1e-12);
    // Unlabelled rows age the weights until their squares are below the
    // doubles; class 1 has no row at all.
    for half_lives in [300.0, 300.0] {
        row(&mut m, None, half_lives, 1.0);
        let kish = m.label_kish();
        assert!((kish - TWO).abs() < 1e-12, "{kish}");
    }
    // One row, aged to the least normal double: still a row's size.
    let mut m = EwClass::new(cfg(Covariance::Full, 1.0, None)).unwrap();
    row(&mut m, Some(0), 0.0, 1.0);
    row(&mut m, None, 1022.0, 1.0);
    assert_eq!(m.label_kish(), 1.0);
    // Past it, none.
    row(&mut m, None, 1.0, 1.0);
    assert_eq!(m.label_kish(), 0.0);
}

/// The snapshot a window's ring would take of a model as it stands is as
/// large before the model's first row, where the classes have no low parts
/// yet, as after it.
#[test]
fn the_next_snapshot_is_sized_with_the_low_parts_it_will_hold() {
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        for half_life in [f64::INFINITY, 10.0] {
            let mut m = EwClass::new(cfg(covariance, half_life, Some(5.0))).unwrap();
            let before = m.next_bytes();
            row(&mut m, Some(0), 1.0, 1.0);
            row(&mut m, Some(1), 1.0, 1.0);
            assert_eq!(before, m.next_bytes(), "{covariance:?} {half_life}");
        }
    }
}
