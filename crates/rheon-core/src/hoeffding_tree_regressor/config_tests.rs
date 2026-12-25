//! What a configuration says of itself, and what it is refused for.

use super::*;

/// A radius left out is the observers' own to adapt, and one given is not.
#[test]
fn a_radius_left_out_is_adaptive() {
    let mut cfg = HoeffdingTreeRegressorCfg {
        n_features: 2,
        ..Default::default()
    };
    cfg.radius = None;
    assert!(cfg.uses_adaptive_radius());
    cfg.radius = Some(0.5);
    assert!(!cfg.uses_adaptive_radius());
}

/// A saved configuration leaves `leaf_prediction` out where it is the mean,
/// which a missing field reads as, and writes every other choice.
#[test]
fn a_saved_configuration_leaves_the_mean_leaf_out() {
    for (leaf, written) in [
        (RegLeafPrediction::Mean, false),
        (RegLeafPrediction::Model, true),
    ] {
        let cfg = HoeffdingTreeRegressorCfg {
            n_features: 2,
            leaf_prediction: leaf,
            ..Default::default()
        };
        let bytes = rmp_serde::to_vec_named(&cfg).unwrap();
        let has = bytes
            .windows(b"leaf_prediction".len())
            .any(|w| w == b"leaf_prediction");
        assert_eq!(has, written, "{leaf:?}");
        let back: HoeffdingTreeRegressorCfg = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(back.leaf_prediction, leaf);
    }
}

/// A setting that leaves no tree to size is refused for itself alone: the
/// memory a leaf needs is not read against a cap then, whatever the cap.
#[test]
fn a_broken_setting_is_not_also_refused_for_its_memory() {
    let base = HoeffdingTreeRegressorCfg {
        n_features: 2,
        n_targets: 1,
        max_state_bytes: Some(1),
        ..Default::default()
    };
    let err = base.validate().unwrap_err();
    assert!(err.contains("one active leaf per target"), "{err}");
    type Break = fn(&mut HoeffdingTreeRegressorCfg);
    let breaks: [(&str, Break); 4] = [
        ("no features", |c| c.n_features = 0),
        ("no targets", |c| c.n_targets = 0),
        ("one slot", |c| c.max_slots = 1),
        ("no bytes", |c| c.max_state_bytes = Some(0)),
    ];
    for (what, broken) in breaks {
        let mut cfg = base.clone();
        broken(&mut cfg);
        let err = cfg.validate().unwrap_err();
        assert!(!err.contains("one active leaf per target"), "{what}: {err}");
    }
}
