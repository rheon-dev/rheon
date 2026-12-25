//! The settings refused and not, the search for a feature by weight, the
//! bounds of a feature of one value, a warm-up replayed from a sample, the
//! bounds learned, and out-of-range markers no stream writes.

use super::*;
use crate::model::OnlineModel;

fn cfg() -> HalfSpaceTreesCfg {
    HalfSpaceTreesCfg {
        n_features: 2,
        n_trees: 3,
        height: 3,
        window_rows: Some(8),
        limits: vec![Some((0.0, 1.0)), None],
        min_weight: 0.0,
        seed: 9,
        group_hash: 3,
        slot: 1,
        max_state_bytes: None,
        window_clock: None,
    }
}

fn refusal(c: HalfSpaceTreesCfg) -> String {
    c.validate().err().unwrap_or_default()
}

#[test]
fn the_height_runs_from_one_to_the_bound() {
    for height in [0, HST_MAX_HEIGHT + 1] {
        let e = refusal(HalfSpaceTreesCfg { height, ..cfg() });
        assert!(e.contains("height must be from 1"), "{height}: {e}");
    }
    let tall = HalfSpaceTreesCfg {
        height: HST_MAX_HEIGHT,
        ..cfg()
    };
    assert!(!refusal(tall).contains("height must be from 1"));
}

/// The bytes are checked only for a tree shape that is one: a refused shape
/// is refused for that alone.
#[test]
fn the_state_is_sized_only_for_a_shape_that_is_one() {
    let tiny = HalfSpaceTreesCfg {
        max_state_bytes: Some(1),
        ..cfg()
    };
    assert!(refusal(tiny.clone()).contains("state holds"));
    for (n_trees, height) in [(0, 3), (3, 0), (3, HST_MAX_HEIGHT + 1)] {
        let e = refusal(HalfSpaceTreesCfg {
            n_trees,
            height,
            ..tiny.clone()
        });
        assert!(!e.contains("state holds"), "{n_trees} {height}: {e}");
        assert!(!e.contains("overflows"), "{n_trees} {height}: {e}");
    }
}

#[test]
fn a_feature_is_drawn_from_the_cumulative_weights() {
    let cum = [1.0, 3.0, 6.0, 10.0];
    for (target, want) in [
        (0.0, 0),
        (0.9, 0),
        (1.0, 1),
        (2.5, 1),
        (3.0, 2),
        (5.9, 2),
        (6.0, 3),
        (20.0, 3),
    ] {
        assert_eq!(bisect_right(&cum, target), want, "{target}");
    }
}

#[test]
fn a_feature_of_one_value_gets_bounds_about_it() {
    assert_eq!(nondegenerate_bounds(f64::NAN, f64::NAN), (-0.5, 0.5));
    assert_eq!(
        nondegenerate_bounds(-f64::MAX, -f64::MAX),
        (-f64::MAX, 0.5 * -f64::MAX)
    );
    assert_eq!(
        nondegenerate_bounds(f64::MAX, f64::MAX),
        (0.5 * f64::MAX, f64::MAX)
    );
}

/// A warm-up buffer that holds fewer rows than were learned stands for all
/// of them: their weights are scaled to the learned weight.
#[test]
fn a_sampled_warm_up_carries_the_learned_weight() {
    let c = HalfSpaceTreesCfg {
        n_trees: 1,
        height: 1,
        n_features: 1,
        limits: vec![None],
        ..cfg()
    };
    let (feature, split) = ([0u32], [0.5]);
    let root = |buf: &[f64], n_learned: u64, w_sum: f64| {
        let mut r = vec![0.0; c.n_nodes()];
        replay_warm_buf(&c, &feature, &split, buf, n_learned, w_sum, &mut r);
        r
    };
    assert_eq!(root(&[0.2, 1.0, 0.7, 3.0], 4, 10.0), [10.0, 2.5, 7.5]);
    assert_eq!(root(&[0.2, 1.0, 0.7, 3.0], 2, 10.0), [4.0, 1.0, 3.0]);
    assert_eq!(root(&[0.2, 0.0, 0.7, 0.0], 4, 10.0), [0.0, 0.0, 0.0]);
}

#[test]
fn the_bounds_are_learned_from_the_first_row_on() {
    let mut m = HalfSpaceTrees::new(cfg()).unwrap();
    assert_eq!(m.learned_limits(), None);
    for i in 0..10 {
        m.step(&[0.1 * i as f64, 2.0 + i as f64], &[], 1.0, 1.0);
    }
    assert!(m.learned_limits().is_some());
}

#[test]
fn markers_no_stream_writes_are_refused() {
    let mut m = HalfSpaceTrees::new(cfg()).unwrap();
    m.step(&[0.5, 2.0], &[], 1.0, 1.0);
    let good = ExplicitOob {
        feat: 0,
        below: Some(-1.0),
        above: None,
        oob_weight: 1.0,
    };
    let refused = |e: ExplicitOob| {
        let mut s = m.state();
        let crate::ModelState::HalfSpaceTrees(b) = &mut s.model else {
            panic!("a half_space_trees state")
        };
        b.explicit_oob.push(e);
        HalfSpaceTrees::restore(&s).is_err()
    };
    assert!(!refused(good.clone()));
    for bad in [
        ExplicitOob {
            feat: 2,
            ..good.clone()
        },
        ExplicitOob {
            feat: 1,
            ..good.clone()
        },
        ExplicitOob {
            below: None,
            ..good.clone()
        },
        ExplicitOob {
            below: Some(f64::NAN),
            ..good.clone()
        },
        ExplicitOob {
            above: Some(f64::INFINITY),
            ..good.clone()
        },
        ExplicitOob {
            oob_weight: -1.0,
            ..good.clone()
        },
    ] {
        assert!(refused(bad.clone()), "{bad:?}");
    }
}
