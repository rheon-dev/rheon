//! A restart on load whose moment needs a larger power of two than the one the
//! state holds its moments at.

use super::*;
use crate::{Decay, OnlineModel};

/// A state of 2.2.0 or before, of four columns and three kept directions at
/// hand-set variances and moments, Kish's size 16.
fn saved(vals: [f64; 3], fourth: [f64; 3], fourth_scale: i32) -> State {
    let mut m = StreamPca::new(StreamPcaCfg {
        n_features: 4,
        n_components: 2,
        method: PcaMethod::Svd,
        decay: Decay::Lam(1.0),
        min_weight: 0.0,
        learning_rate: None,
        max_state_bytes: None,
    })
    .unwrap();
    for i in 0..16 {
        let t = f64::from(i);
        let x = [t.sin(), (1.3 * t).cos(), (2.1 * t).sin(), (0.7 * t).cos()];
        m.step(&x, &[], 1.0, 1.0);
    }
    assert_eq!(m.n_kish(), 16.0);
    m.vals = vals.to_vec();
    m.fourth = fourth.to_vec();
    m.fourth_scale = fourth_scale;
    State {
        schema_version: 75,
        ..m.state()
    }
}

/// The moments are kept at `16^-s`, `s` the scale held, here 40. A moment that
/// starts at `N l² = 2^1404` needs `s = 127`, so every moment moves down by
/// `16^(127 - 40)`: by the difference, not by the scale it moves to.
#[test]
fn a_restart_past_the_scale_held_moves_every_moment_by_the_difference() {
    let at = |v: f64, n: i64| crate::sqsum::ldexp(v, n);
    let s = saved([at(1.0, 700), 2.0, 1.0], [1.0, 12.0, 3.0], 40);
    let back = StreamPca::restore(&s).unwrap();
    assert_eq!(back.fourth_scale, 127);
    assert_eq!(back.fourth, [at(1.0, 896), at(12.0, -348), at(3.0, -348)]);
}
