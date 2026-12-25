//! An AR's ring says how far its snapshots can grow by asking its fits.

use super::*;
use crate::*;

/// Each fit has one target and keeps no size of its own, so every snapshot is
/// one size: under a budget the ring could pass, none can outgrow it, weighted
/// rows and rows with no target among them.
#[test]
fn no_snapshot_of_an_ars_fits_can_grow() {
    for h in [30.0, f64::INFINITY] {
        let mut m = Ar::new(ArCfg {
            n_targets: 1,
            n_features: 1,
            lags: vec![1],
            fit_intercept: true,
            decay: Decay::Halflife(h),
            ridge: 1e-6,
            min_weight: 0.0,
            max_state_bytes: None,
            select: None,
            window: Some(1000.0),
            window_every: None,
            max_rows_between_snapshots: None,
            spacing: None,
        })
        .unwrap();
        m.set_window_budget(Some(WindowBudget::Refuse(0.01)));
        let parts = WindowGrowth {
            parts: true,
            weighs: true,
        };
        for i in 0..8 {
            let t = f64::from(i);
            let y = (i != 5).then_some(t.sin());
            m.step(&[t.cos()], &[y], 1.0, if i > 3 { 0.5 } else { 1.0 });
            assert_eq!(m.window_could_outgrow(1 << 40, parts), None, "{h} {i}");
        }
    }
}
