//! What a member that refits its first rows reserves: its sums, then the
//! larger of the buffer of rows and the sketches that take its place, and a
//! header a target.

use super::*;
use crate::{Decay, GlmCfg, GlmFamily, LearningRate, SgdCfg, SgdLoss};

/// Huber `sgd` at a MAD scale, holding its first `refit_rows` rows; the
/// squared loss keeps no sketch.
fn sgd(loss: SgdLoss, n_targets: usize, refit_rows: u32) -> Sgd {
    let huber_scale = match loss {
        SgdLoss::Huber { .. } => HuberScale::Mad,
        _ => HuberScale::Rms,
    };
    Sgd::new(SgdCfg {
        n_features: 2,
        n_targets,
        fit_intercept: true,
        decay: Decay::Halflife(40.0),
        loss,
        learning_rate: 0.05,
        schedule: LearningRate::AdaGrad,
        l2: 0.0,
        min_weight: 0.0,
        clip_gradient: 1e3,
        constraint: None,
        standardize: true,
        strict_binary: false,
        huber_scale,
        huber_scale_decay: None,
        refit_rows,
        min_weight_holds_learning: false,
        target_spread: true,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    })
    .unwrap()
}

/// Poisson `glm` on two features and an intercept, two targets, refitting
/// its first 100 rows: each row holds `k + 2 = 4` numbers a target.
fn glm() -> Glm {
    Glm::new(GlmCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        family: GlmFamily::Poisson,
        link: GlmFamily::Poisson.default_link(),
        var_power: 1.5,
        ridge: 1.0,
        min_weight: 0.0,
        refit_rows: 100,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: false,
        standardize: None,
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: 0.95,
        max_se: 1.0,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    })
    .unwrap()
}

/// The sums' bytes are those of a copy with its refit given up: no fewer
/// than the bytes it is written in, and none of them the buffer's rows.
#[test]
fn the_sums_are_a_copy_with_nothing_buffered() {
    let m = glm();
    let mut bare = m.clone();
    bare.give_up();
    let written = rmp_serde::to_vec(&bare).unwrap().len() as u64;
    let f = sums_bytes(&m);
    assert!(f >= written && written > 1, "{f} {written}");
    assert!(f < 8 * 2 * 100 * 4, "{f}");
}

/// `F + max(9/8 B, sketches) + 256 n`, `B` the buffer at 8 a number: 100 rows
/// of 4 numbers for each of 2 targets, with no sketch.
#[test]
fn a_member_with_a_refit_is_counted_with_its_buffer() {
    let m = glm();
    let b = 8 * 2 * 100 * 4;
    assert_eq!(m.room_bytes(), b);
    let want = sums_bytes(&m) + b + b / 8 + 2 * 256;
    assert_eq!(refit_bytes(&m), want);
}

/// With the refit off a Huber member at a MAD scale keeps a sketch of `|e|`
/// a target, which holds 64 buckets to the octave across 8 octaves either
/// side of its median's and that one, 9 bytes each.
#[test]
fn a_member_with_no_refit_is_counted_with_its_sketches() {
    let m = sgd(SgdLoss::Huber { delta: 1.345 }, 3, 0);
    let buckets = 2 * 64 * 8 + 1;
    let sketches = 3 * buckets * 9;
    assert_eq!(m.after_bytes(), sketches);
    assert_eq!(refit_bytes(&m), sums_bytes(&m) + sketches + 3 * 256);
}

/// A model with neither a buffer nor a sketch has its size from its
/// settings and reserves nothing.
#[test]
fn a_member_with_neither_reserves_nothing() {
    let m = sgd(SgdLoss::Squared, 3, 0);
    assert_eq!(refit_bytes(&m), 0);
}
