//! What a windowed marginal says its next snapshot takes is what its ring
//! then counts for it.

use super::*;
use crate::*;

fn cfg(decay: Decay, lags: Vec<usize>) -> MarginalCfg {
    MarginalCfg {
        n_features: 3,
        n_targets: 2,
        decay,
        min_weight: vec![0.0; 2],
        lags,
        serial_rule: None,
        cross_lags: None,
        bins: None,
        feature_moments: FeatureMomentLayout::PerTarget,
        window: Some(1000.0),
        window_every: None,
        max_rows_between_snapshots: None,
    }
}

/// One snapshot a row, of one size: the ring grows each row by what the
/// model said, under a decay (no low parts) and with none (one a target),
/// with lags (sums about the origin) and without. The first row too, where
/// the model holds nothing yet.
#[test]
fn the_next_snapshot_is_what_the_ring_counts() {
    for decay in [Decay::Halflife(30.0), Decay::Halflife(f64::INFINITY)] {
        for lags in [vec![], vec![1, 3]] {
            let mut m = Marginal::new(cfg(decay, lags.clone())).unwrap();
            for i in 0..6 {
                let said = m.next_bytes();
                let before = m.window_bytes();
                let t = f64::from(i);
                let x = [t.sin(), t.cos(), 0.5 * t];
                m.step(&x, &[Some(t), Some(-t)], 1.0, 1.0);
                assert_eq!(
                    m.window_bytes() - before,
                    said as u64,
                    "{decay:?} lags {lags:?} row {i}"
                );
            }
        }
    }
}
