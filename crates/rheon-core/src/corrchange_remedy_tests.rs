//! What a refusal tells the caller to set, followed.

use super::*;
use crate::Decay;

fn window(alpha: f64, n_perm: usize) -> CorrChangeCfg {
    CorrChangeCfg {
        n_features: 2,
        kind: CorrChangeKind::Window,
        span_rows: 200,
        alpha,
        alpha_adjust: "bonferroni".into(),
        bandwidth: None,
        scalar: false,
        decay: Decay::Halflife(f64::INFINITY),
        crit: None,
        n_perm,
        permute_every_rows: 25,
        perm_block: 1,
        norm: ChangeNorm::L1,
        seed: 3,
        reset: false,
        monitor_rows: 0,
        boundary_gamma: 0.0,
        permute_every: None,
        span_clock: None,
        monitor_clock: None,
        max_state_bytes: None,
        emit_n_flagged: false,
    }
}

/// Under `1/(MAX_PERM + 1)`, `9.5367e-7`, no number of draws can flag, and
/// the refusal names that least `alpha`, rounded up to three figures, with
/// the most draws; a model so set is taken.
#[test]
fn an_alpha_no_draws_reach_is_told_the_least_that_can_be() {
    let e = window(1e-9, 50).refuse_unusable().unwrap_err();
    let want = format!("Set alpha to 9.54e-7 or more and n_perm to {MAX_PERM},");
    assert!(e.contains(&want), "{e}");
    assert_eq!(window(9.54e-7, MAX_PERM).refuse_unusable(), Ok(()));
}
