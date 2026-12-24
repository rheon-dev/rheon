//! The `lloyd` seeding on the built library, whose pass cap a unit test
//! lowers on its own thread and so cannot see.

use rheon_core::{Decay, KMeans, KMeansCfg, OnlineModel, SeedRule};

/// Lloyd's iterations converge on separated groups well within the cap, so
/// the seeding counts no run stopped short.
#[test]
fn a_lloyd_seeding_on_separated_groups_converges() {
    let cfg = KMeansCfg {
        n_features: 1,
        k: 3,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        warm_rows: 30,
        seed_rule: SeedRule::Lloyd,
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
    };
    let mut m = KMeans::new(cfg).unwrap();
    for i in 0..30 {
        let x = 10.0 * f64::from(i % 3) + 0.1 * f64::from(i / 3);
        m.step(&[x], &[], 1.0, 1.0);
    }
    assert!(m.coefficients().is_some());
    assert_eq!(m.solve_failures, 0);
}
