//! A vector AR's ring says how far its snapshots can grow by asking its fit.

use super::*;
use crate::*;

/// Under a budget the ring could pass, the most a snapshot can reach is at
/// least what the next one takes.
#[test]
fn the_fit_says_how_far_a_snapshot_grows() {
    let mut m = VectorAr::new(VectorArCfg {
        n_targets: 2,
        n_features: 0,
        lags: 1,
        fit_intercept: true,
        decay: Decay::Halflife(30.0),
        ridge: 1e-6,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        max_state_bytes: None,
        select: None,
        causality: vec![],
        causality_kind: CausalityKind::F,
        window: Some(1000.0),
        window_every: None,
        max_rows_between_snapshots: None,
    })
    .unwrap();
    m.set_window_budget(Some(WindowBudget::Refuse(0.01)));
    for i in 0..5 {
        let t = f64::from(i);
        m.step(&[], &[Some(t.sin()), Some(t.cos())], 1.0, 1.0);
    }
    let before = m.window_bytes();
    m.step(&[], &[Some(0.25), Some(0.5)], 1.0, 1.0);
    let taken = m.window_bytes() - before;
    let parts = WindowGrowth {
        parts: true,
        weighs: true,
    };
    let most = m.window_could_outgrow(1 << 40, parts).unwrap();
    assert!(most as u64 >= taken && taken > 1, "{most} {taken}");
}
