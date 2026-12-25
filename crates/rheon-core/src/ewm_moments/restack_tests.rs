//! The block boundary a window's front stack begins from.

use super::*;
use crate::model::OnlineModel;

const ROWS: usize = 16;
/// `isqrt(ROWS)`.
const BLOCK: u64 = 4;

fn model() -> EwmMoments {
    let cfg = EwmMomentsCfg {
        decay: Decay::Halflife(8.0),
        terms: vec![MomentTerm::of_column("m", 2, MomentKind::Central, true)],
        min_weight: 0.0,
        max_state_bytes: None,
        clocked: false,
        lag_tolerance: None,
        emit_se: false,
        window_rows: Some(ROWS),
        window_clock: None,
    };
    let mut m = EwmMoments::new(cfg).unwrap();
    // So many rows that the oldest one held is between boundaries, and past
    // the square of the block.
    for i in 0..38u32 {
        let x = f64::from(i * i % 17);
        m.step(&[x], &[], 1.0, 1.0);
    }
    m
}

/// Release 2.2.0 could leave the front's boundary `F` at the oldest row held,
/// off a block's boundary. Such a state is taken with `F` set to the last
/// boundary at or before that row, from which every read starts the stacks
/// again, and it goes on reading what it read.
#[test]
fn a_saved_front_off_a_boundary_is_moved_back_to_the_last_one() {
    let mut m = model();
    let first = m.ring.as_ref().unwrap().first;
    assert!(
        !first.is_multiple_of(BLOCK) && first >= BLOCK * BLOCK,
        "{first}"
    );
    let mut old = m.clone();
    old.ring.as_mut().unwrap().flip = first;
    let mut back = old.checked().expect("a state of 2.2.0");
    let flip = back.ring.as_ref().unwrap().flip;
    assert!(
        flip.is_multiple_of(BLOCK) && flip <= first && first - flip < BLOCK,
        "{flip} for an oldest row of {first}"
    );
    for i in 0..3 * ROWS as u32 {
        let x = f64::from(i * 7 % 11);
        let (a, b) = (
            m.step(&[x], &[], 1.0, 1.0).pred,
            back.step(&[x], &[], 1.0, 1.0).pred,
        );
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() <= 1e-9 * a.abs().max(1.0), "{i}: {a} vs {b}");
        }
    }
}
