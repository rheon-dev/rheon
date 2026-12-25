//! A row learned late, at a decay `age` it has already taken: the slower
//! memory k-means floors its metric by discounts that age at its own decay,
//! eight half-lives, the eighth root of the model's.

use super::*;
use crate::{Decay, OnlineModel};

const HALF_LIFE: f64 = 20.0;

fn model() -> KMeans {
    KMeans::new(KMeansCfg {
        n_features: 1,
        k: 2,
        decay: Decay::Halflife(HALF_LIFE),
        min_weight: 0.0,
        warm_rows: 4,
        seed_rule: SeedRule::First,
        seed: 0,
        update_every_rows: 1,
        split_merge: 0.0,
        split_merge_every_rows: 1,
        dead_frac: 0.0,
        standardize: false,
        scale_floor: 0.0,
        warm_clock: None,
        update_every: None,
        split_merge_every: None,
        centers: None,
        learn: true,
        emit_distances: false,
        emit_inertia: false,
        emit_radius: false,
        max_state_bytes: None,
    })
    .unwrap()
}

/// Ten rows of weight 1, then one of the row's own weight 2 learned late at
/// an age of 1/4, so at weight 1/2: the slow memory takes it at
/// `2 · (1/4)^(1/8)` and moves its mean by that share.
#[test]
fn a_late_row_ages_at_the_slow_memorys_decay() {
    let mut m = model();
    for i in 0..10 {
        m.step(&[f64::from(i % 3)], &[], 1.0, 1.0);
    }
    let (w, mean) = (m.moments.w_long[0], m.moments.mean_long[0]);
    let (own, age) = (2.0, 0.25f64);
    m.hold_row_age(age, 2.0 * HALF_LIFE);
    m.step(&[5.0], &[], 0.0, own * age);
    let took = own * age.sqrt().sqrt().sqrt();
    let got = m.moments.w_long[0];
    assert!(
        (got - (w + took)).abs() <= 1e-12 * got,
        "{got} {}",
        w + took
    );
    let want = mean + (5.0 - mean) * took / (w + took);
    let got = m.moments.mean_long[0];
    assert!((got - want).abs() <= 1e-12 * want, "{got} {want}");
}
