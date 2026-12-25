//! What a state will grow by with the first rows.

use super::*;
use crate::OnlineModel;

fn cfg(standardize: bool) -> FtrlCfg {
    FtrlCfg {
        n_features: 40,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(20.0),
        alpha: 0.1,
        beta: 1.0,
        l1: 0.0,
        l2: 1.0,
        min_weight: 0.0,
        strict_binary: false,
        loss: FtrlLoss::Squared,
        standardize,
        max_step: None,
    }
}

fn len(m: &Ftrl) -> u64 {
    rmp_serde::to_vec_named(&m.state()).unwrap().len() as u64
}

/// The bytes a fresh standardising model says its first rows add to its state
/// are enough for them: its scaler is written from the first row. A model
/// that does not standardise has no scaler to write, and counts less.
#[test]
fn a_fresh_standardising_model_counts_its_scaler() {
    let mut m = Ftrl::new(cfg(true)).unwrap();
    let fresh = len(&m);
    let grows = m.unsolved_fit_bytes();
    let mut most = 0;
    for i in 0..30 {
        let x: Vec<f64> = (0..40).map(|j| ((i * 7 + j) % 11) as f64 - 4.5).collect();
        m.step(&x, &[Some(0.5 + x[0]), Some(x[1] - x[2])], 1.0, 3.0);
        most = most.max(len(&m));
    }
    assert!(
        most <= fresh + grows,
        "{most} bytes after {fresh} fresh and {grows} to come"
    );
    let raw = Ftrl::new(cfg(false)).unwrap().unsolved_fit_bytes();
    assert!(raw < grows, "{raw} {grows}");
}
