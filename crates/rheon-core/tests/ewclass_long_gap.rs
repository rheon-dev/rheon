//! `ew_class`'s default floor after a long stretch with no label. Kish's size
//! of the labelled rows, `(Σw)² / Σw²`, is the same at every scale of the
//! weights, so a decay alone moves neither it nor the probabilities, though
//! the squares pass below the doubles after some 537 half-lives.

use rheon_core::{Covariance, Decay, EwClass, EwClassCfg, OnlineModel};

/// Twelve labelled rows of two classes at unequal weights times `scale`.
fn taught(covariance: Covariance, window: Option<f64>, floor: f64, scale: f64) -> EwClass {
    let mut m = EwClass::new(EwClassCfg {
        n_features: 2,
        n_classes: 2,
        decay: Decay::Halflife(1.0),
        min_weight: floor,
        covariance,
        precision_prior: 0.1,
        window,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    })
    .unwrap();
    m.set_min_weight_kish(true);
    for i in 0..12 {
        let c = f64::from(i % 2);
        let x = [c + 0.3 * f64::from(i % 5), 0.2 * f64::from(i % 3) - c];
        m.step(&x, &[Some(c)], 0.1, scale * (1.0 + 0.1 * f64::from(i % 4)));
    }
    m
}

fn kish(m: &EwClass) -> f64 {
    let mut out = Vec::new();
    assert!(m.target_kish_into(&mut out));
    out[0]
}

/// The size and the probabilities, `gap` half-lives on with no label.
fn after(m: &EwClass, gap: f64) -> (f64, Vec<f64>) {
    let mut m = EwClass::restore(&m.state()).unwrap();
    m.set_min_weight_kish(true);
    m.step(&[0.1, 0.1], &[None], gap, 1.0);
    let n = kish(&m);
    (n, m.step(&[0.4, -0.2], &[None], 0.0, 1.0).pred.to_vec())
}

fn near(a: f64, b: f64) -> bool {
    (a / b - 1.0).abs() < 1e-10
}

/// The size stands still over the gap, on each side of where the squares are
/// ordinary doubles (511 half-lives), few-bit ones and none (537), and the
/// default floor of 5 rows goes on being met.
#[test]
fn a_gap_with_no_label_moves_neither_the_size_nor_the_probabilities() {
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        for window in [None, Some(3_000.0)] {
            for scale in [1.0, 1e-90, 1e90] {
                let m = taught(covariance, window, 5.0, scale);
                let (n0, p0) = after(&m, 1.0);
                assert!(n0 > 5.0 && p0.iter().all(|p| p.is_finite()), "{n0} {p0:?}");
                for gap in [200.0, 505.0, 515.0, 535.0, 545.0, 700.0] {
                    let (n, p) = after(&m, gap);
                    let at = format!("{covariance:?} {window:?} scale={scale:e} gap={gap}");
                    assert!(near(n, n0), "{at}: {n} {n0}");
                    assert_eq!(p[0], p0[0], "{at}");
                    for (a, b) in p[1..].iter().zip(&p0[1..]) {
                        assert!(near(*a, *b), "{at}: {p:?} {p0:?}");
                    }
                }
            }
        }
    }
}

/// The floor still holds back a size under it, before the gap and after.
#[test]
fn a_size_under_the_floor_is_withheld_after_a_gap_too() {
    let n = kish(&taught(Covariance::Full, None, 5.0, 1.0));
    for gap in [1.0, 545.0] {
        for (floor, served) in [(n * (1.0 - 1e-6), true), (n * (1.0 + 1e-6), false)] {
            let (_, p) = after(&taught(Covariance::Full, None, floor, 1.0), gap);
            assert_eq!(
                p.iter().all(|p| p.is_finite()),
                served,
                "{gap} {floor}: {p:?}"
            );
        }
    }
}

/// A weight past the normal doubles has lost its digits and counts as none,
/// as [`rheon_core::EwCov::n_kish`] has it: on each side of 1,022 half-lives.
#[test]
fn a_weight_past_the_normal_doubles_counts_as_no_rows() {
    let m = taught(Covariance::Full, None, 5.0, 1.0);
    let (n0, _) = after(&m, 1.0);
    let (n, _) = after(&m, 1_010.0);
    assert!(near(n, n0), "{n} {n0}");
    let (n, p) = after(&m, 1_040.0);
    assert_eq!(n, 0.0);
    assert!(p.iter().all(|p| p.is_nan()), "{p:?}");
}

/// Classes whose squares stand at different scales: one with no label for
/// hundreds of half-lives beside one just taught reads as the taught one
/// alone, and two last taught ten half-lives apart read, after a gap, as they
/// did before it.
#[test]
fn classes_at_different_scales_are_counted_together() {
    let mut m = taught(Covariance::Full, None, 0.0, 1.0);
    m.step(&[0.0, 0.0], &[None], 600.0, 1.0);
    for i in 0..4 {
        m.step(&[f64::from(i), 0.5], &[Some(1.0)], 0.0, 1.0);
    }
    assert!(near(kish(&m), 4.0), "{}", kish(&m));

    let mut m = taught(Covariance::Full, None, 0.0, 1.0);
    for i in 0..4 {
        m.step(
            &[f64::from(i), 0.5],
            &[Some(1.0)],
            if i == 0 { 2.0 } else { 0.0 },
            0.5,
        );
    }
    let (n0, _) = after(&m, 1.0);
    for gap in [530.0, 538.0, 560.0, 900.0] {
        let (n, _) = after(&m, gap);
        assert!(near(n, n0), "{gap}: {n} {n0}");
    }
}
