//! What a windowed `ew_cov` says its next snapshot takes is what its ring
//! then counts for it.

use super::*;
use crate::*;

/// One snapshot a row, of one size: under a decay (no low parts) and with
/// none, where the low parts are kept from the first row, which the model
/// does not hold yet before it.
#[test]
fn the_next_snapshot_is_what_the_ring_counts() {
    for h in [30.0, f64::INFINITY] {
        let cfg = EwCovCfg {
            bias: false,
            n_features: 3,
            decay: Decay::Halflife(h),
            stats: vec![EwCovStat::Cov],
            min_weight: 0.0,
            precision_prior: None,
            mahal_quantiles: Vec::new(),
            pca: 0,
            pca_every: 0.0,
            max_rows_between_pca: u32::MAX,
            lags: Vec::new(),
            window: Some(1000.0),
            window_every: None,
            max_rows_between_snapshots: None,
            shrinkage: None,
        };
        let mut m = EwCovModel::new(cfg).unwrap();
        for i in 0..6 {
            let said = m.next_bytes();
            let before = m.window_bytes();
            let t = f64::from(i);
            m.step(&[t.sin(), t.cos(), 0.5 * t], &[], 1.0, 1.0);
            assert_eq!(m.window_bytes() - before, said as u64, "{h} row {i}");
        }
    }
}
