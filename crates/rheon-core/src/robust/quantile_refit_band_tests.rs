//! The band a refit draws.

use super::*;
use crate::{Decay, HuberScale, RobustCfg, RobustLoss};

fn cfg(refit_rows: u32) -> RobustCfg {
    RobustCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(60.0),
        loss: RobustLoss::Quantile { tau: 0.8 },
        ridge: 1e-3,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 0.2,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

/// A refit draws the stream's band: under the MAD the band's own at those
/// rows; in a state on the RMS, none under three rows a coefficient, nine
/// here, and from there the width `max(eps, min(1, ((k + ln n)/n)^0.4))` at
/// `τ`.
#[test]
fn a_refit_draws_the_band_its_scale_draws() {
    let mut c = cfg(0);
    let m = Robust::new(c.clone()).unwrap();
    for n in [20.0, 200.0, 5_000.0] {
        assert_eq!(m.refit_band(0.8, n), m.band(0.8).drawn_at(n), "{n}");
    }
    c.huber_scale = HuberScale::Rms;
    let m = Robust::new(c).unwrap();
    for n in [0.0, 3.0, 6.0, 8.9] {
        assert_eq!(m.refit_band(0.8, n), None, "{n}");
    }
    for n in [9.0_f64, 40.0, 1e7] {
        let got = m.refit_band(0.8, n).expect("a band");
        let width = ((3.0 + n.ln()) / n).powf(0.4).min(1.0).max(0.2);
        assert!((got.width - width).abs() < 1e-15, "{n}: {}", got.width);
        assert_eq!(got.tau, 0.8);
    }
}
