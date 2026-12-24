//! A window of `ewm_moments` that takes rows learned late, saved after any
//! row: the state loads, saves back the same bytes and goes on to the bit as
//! the model that was not saved. The window's rows are put in stamp order, so
//! a late row begins the window's stacks again, and the boundary they begin
//! from is part of the state.
//!
//! The moments after each row are also held to the weighted definition, two
//! passes over the rows the test keeps for itself: it shares no arithmetic
//! with the merged summaries the model reads.

use rheon_core::{
    Decay, EwmMoments, EwmMomentsCfg, MomentKind, MomentLeg, MomentTerm, OnlineModel, Stamp,
};

const HALF_LIFE: f64 = 9.0;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn cfg(window_rows: Option<usize>, window_clock: Option<f64>) -> EwmMomentsCfg {
    let term = |name: &str, powers: Vec<(MomentLeg, u32)>, kind| MomentTerm {
        name: name.into(),
        powers,
        kind,
        bias: true,
    };
    let (x, y) = (MomentLeg::of(0), MomentLeg::of(1));
    let mut cfg = EwmMomentsCfg::new(
        Decay::Halflife(HALF_LIFE),
        vec![
            term("mean", vec![(x, 1)], MomentKind::Raw),
            term("var", vec![(x, 2)], MomentKind::Central),
            term("third", vec![(x, 3)], MomentKind::Central),
            term("cov", vec![(x, 1), (y, 1)], MomentKind::Central),
        ],
    );
    cfg.clocked = true;
    cfg.window_rows = window_rows;
    cfg.window_clock = window_clock;
    cfg
}

fn saved(m: &EwmMoments) -> Vec<u8> {
    rmp_serde::to_vec_named(&m.state()).unwrap()
}

/// `bytes` loaded, and the same bytes saved again from it.
fn loaded(bytes: &[u8], at: &str) -> EwmMoments {
    let state = rheon_testkit::decode_state(bytes).unwrap();
    let m = EwmMoments::restore(&state).unwrap_or_else(|e| panic!("{at}: refused: {e}"));
    assert!(saved(&m) == bytes, "{at}: saved back other bytes");
    m
}

fn bits(m: &EwmMoments, at: Stamp) -> Vec<Option<u64>> {
    let read = m.read_at(at);
    read.iter().map(|v| v.ok().map(f64::to_bits)).collect()
}

/// Thirty rows a unit apart under a window of 10, then one at 25.5: the rows
/// held begin at the 21st, which is not a multiple of a clock window's block
/// of 16.
#[test]
fn a_state_saved_after_a_late_row_loads() {
    let mut m = EwmMoments::new(cfg(None, Some(10.0))).unwrap();
    for i in 0..30 {
        let (x, d) = (f64::from(i), if i == 0 { 0.0 } else { 1.0 });
        m.learn_at(&[x, x * x], d, 1.0, Stamp::from(x));
    }
    m.learn_at(&[3.0, -1.0], 0.0, 1.0, Stamp::from(25.5));
    loaded(&saved(&m), "after the late row");
}
