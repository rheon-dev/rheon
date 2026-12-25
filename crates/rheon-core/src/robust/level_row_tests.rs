//! What a row tells its target's level, the residuals kept for the read of
//! it, and what a state loaded again keeps of the rows' squared weights.

use super::*;
use crate::OnlineModel;

fn cfg(refit_rows: u32) -> RobustCfg {
    RobustCfg {
        n_features: 2,
        n_targets: 1,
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

/// `n` rows of `y = 1 + 2x₀ − x₁` plus a skewed noise at unequal weights, and
/// what was fed.
fn learned(refit_rows: u32, n: usize) -> (Robust, Vec<([f64; 2], f64)>) {
    let mut m = Robust::new(cfg(refit_rows)).unwrap();
    let mut s = 11u64;
    let mut u = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut fed = Vec::new();
    for _ in 0..n {
        let x = [2.0 * u() - 1.0, 3.0 * u()];
        let y = 1.0 + 2.0 * x[0] - x[1] - u().ln();
        m.step(&x, &[Some(y)], 1.0, 0.25 + 2.0 * u());
        fed.push((x, y));
    }
    (m, fed)
}

/// A row whose residual is the level it was served at is no evidence against
/// that level: the rows held stay, each of its weight. Rows all 5 over it are
/// evidence, and rows before them are let go.
#[test]
fn rows_on_the_level_served_keep_the_rows_and_rows_over_it_let_them_go() {
    let (m, _) = learned(0, 300);
    let at = |resid: f64| {
        let mut m = m.clone();
        let before = m.level[0].held();
        for _ in 0..200 {
            m.level_learns(0, (resid, 1.0), 1.0, Some(&Serving::Level(5.0)));
        }
        (m.level[0].held() - before, before)
    };
    let (kept, _) = at(5.0);
    assert!((kept - 200.0).abs() < 1e-9, "{kept}");
    let (left, before) = at(10.0);
    assert!(left < 200.0 - 0.5 * before, "{left} of {before}");
}

/// The residuals kept for the next read are those of the rows the refit holds,
/// at the fit that stands: `y − b₀ − b₁x₀ − b₂x₁`.
#[test]
fn the_residuals_of_the_rows_held_are_kept() {
    let (mut m, fed) = learned(100_000, 120);
    m.scratch.residuals.clear();
    m.hold_residuals();
    let b = m.beta.as_ref().expect("a fit")[0].clone();
    let rows = m.refit[0].rows(2);
    let held = m.scratch.residuals[0].of(&rows, &b).expect("kept");
    assert_eq!(held.len(), fed.len());
    for (r, (x, y)) in held.iter().zip(&fed) {
        let want = y - b[0] - b[1] * x[0] - b[2] * x[1];
        assert!((r - want).abs() < 1e-12, "{r} against {want}");
    }
}

/// A state saved and loaded keeps the squared weights it saved, to the bit:
/// they are not worked out again from the sums an older state has.
#[test]
fn a_loaded_state_keeps_its_squared_weights() {
    let (m, _) = learned(0, 300);
    let loaded = Robust::restore(&m.state()).unwrap();
    assert_eq!(loaded.vsq[0].to_bits(), m.vsq[0].to_bits());
}

/// A state saved before the squared weights were counted has neither sum, and
/// loads with neither: its rows are read by their count.
#[test]
fn a_state_without_squared_weights_loads_and_counts_its_rows() {
    let (m, _) = learned(0, 100);
    let mut st = m.state();
    let crate::ModelState::Robust(r) = &mut st.model else {
        unreachable!()
    };
    r.mad = mad_sketches(HuberScale::Mad, r.cfg.mad_anchor, r.cfg.n_targets);
    r.iqr.clear();
    r.level.clear();
    r.wsq.clear();
    r.vsq.clear();
    r.wband.clear();
    st.schema_version = 72;
    let old = Robust::restore(&st).unwrap();
    assert!(old.wsq.is_empty() && old.vsq.is_empty());
    let (counted, kish) = old.counts(0, 1.0);
    assert_eq!((counted, kish), (old.nobs[0], old.nobs[0]));
}
