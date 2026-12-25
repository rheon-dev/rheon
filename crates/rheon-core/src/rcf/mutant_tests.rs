//! The settings the size check runs on, and a cut at the end of its span.

use super::*;
use crate::philox::{DrawStream, LANE_RCF_CUT};

/// The smallest forest there is, under a cap it cannot keep.
fn smallest() -> RandomCutForestCfg {
    RandomCutForestCfg {
        n_features: 1,
        n_trees: 1,
        tree_size: 2,
        shingle_size: 1,
        min_weight: 0.0,
        seed: 3,
        group_hash: 0,
        slot: 0,
        max_state_bytes: Some(1),
    }
}

/// The smallest of every setting is accepted, and its bytes are held to the
/// cap written.
#[test]
fn the_smallest_forest_is_held_to_its_cap() {
    let ok = RandomCutForestCfg {
        max_state_bytes: None,
        ..smallest()
    };
    assert_eq!(ok.validate(), Ok(()));
    let why = smallest().validate().unwrap_err();
    assert!(why.contains("state holds"), "{why}");
}

/// The size is read only off settings that make a forest, and only against a
/// cap that could be kept: a setting refused is refused alone.
#[test]
fn a_setting_refused_is_not_also_sized() {
    let bad = [
        RandomCutForestCfg {
            n_features: 0,
            ..smallest()
        },
        RandomCutForestCfg {
            n_trees: 0,
            ..smallest()
        },
        RandomCutForestCfg {
            tree_size: 1,
            ..smallest()
        },
        RandomCutForestCfg {
            shingle_size: 0,
            ..smallest()
        },
        RandomCutForestCfg {
            max_state_bytes: Some(0),
            ..smallest()
        },
    ];
    for c in bad {
        let why = c.validate().unwrap_err();
        assert!(!why.contains("state holds"), "{why}");
        assert!(why.contains("must be") || why.contains("needs"), "{why}");
    }
}

/// A cut lies in `[lo, hi)`, where the box's span is the last bit of its
/// ends and the draw rounds up to `hi`.
#[test]
fn a_cut_of_a_span_of_one_bit_is_below_its_upper_end() {
    let (lo, hi) = (-1.0f64.next_up(), -1.0);
    assert!(lo < hi);
    let stream = DrawStream::new(3, 0, 0);
    for n in 0..64 {
        let mut reader = stream.reader(LANE_RCF_CUT, n, 0);
        let (q, c) = draw_cut(&[lo], &[hi], &[hi], &mut reader);
        assert_eq!(q, 0);
        assert_eq!(c, lo, "draw {n}");
    }
}
