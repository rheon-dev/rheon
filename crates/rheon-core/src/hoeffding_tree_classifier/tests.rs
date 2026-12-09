use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn default_cfg(k: usize, c: usize) -> HoeffdingTreeClassifierCfg {
    HoeffdingTreeClassifierCfg {
        n_features: k,
        n_classes: c,
        ..Default::default()
    }
}

/// Pure-Rust `libm` only: no platform `f64::{ln, log2, exp, ...}` calls in
/// the classifier's library code, so every split and state fixture is
/// bit-identical across macOS, Linux and Windows.
#[test]
fn no_platform_math_library_is_called() {
    let files = [
        (
            "hoeffding_tree_classifier.rs",
            include_str!("../hoeffding_tree_classifier.rs"),
        ),
        ("observer.rs", include_str!("observer.rs")),
    ];
    let platform = [
        ".ln(", ".ln_1p(", ".log(", ".log2(", ".log10(", ".exp(", ".exp2(", ".exp_m1(", ".powf(",
        ".powi(", ".sin(", ".cos(", ".tan(", ".sinh(", ".cosh(", ".tanh(", ".asin(", ".acos(",
        ".atan(", ".atan2(", ".cbrt(", ".hypot(", "f64::ln", "f64::exp", "f64::pow",
    ];
    for (name, src) in files {
        let code = src.split("#[cfg(test)]").next().unwrap();
        for call in platform {
            assert!(
                !code.contains(call),
                "{name} calls `{call}`: route it through `libm`"
            );
        }
    }
}

#[test]
fn validation_refuses_bad_settings() {
    assert!(HoeffdingTreeClassifier::new(default_cfg(0, 2)).is_err());
    assert!(HoeffdingTreeClassifier::new(default_cfg(2, 1)).is_err());
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            split_criterion: SplitCriterion::Hellinger,
            n_classes: 3,
            ..default_cfg(2, 3)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            grace_period: 0.0,
            ..default_cfg(2, 2)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            delta: 1.0,
            ..default_cfg(2, 2)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            delta: 0.0,
            ..default_cfg(2, 2)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            tau: -0.01,
            ..default_cfg(2, 2)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            nb_threshold: -1.0,
            ..default_cfg(2, 2)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_splits: 0,
            ..default_cfg(2, 2)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            min_branch_fraction: 0.5,
            ..default_cfg(2, 2)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            max_share_to_split: 0.0,
            ..default_cfg(2, 2)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            max_state_bytes: Some(0),
            ..default_cfg(2, 2)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            max_state_bytes: Some(crate::clock_span::STATE_BYTES_CEILING + 1),
            ..default_cfg(2, 2)
        })
        .is_err()
    );
    // Below one active leaf's packed bytes: refused.
    let min_b = default_cfg(2, 2).min_state_bytes();
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            max_state_bytes: Some(min_b - 1),
            ..default_cfg(2, 2)
        })
        .is_err()
    );
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            max_state_bytes: Some(min_b),
            ..default_cfg(2, 2)
        })
        .is_ok()
    );
}

#[test]
fn learns_axis_aligned_split_for_every_criterion_and_predictor() {
    for criterion in [
        SplitCriterion::InfoGain,
        SplitCriterion::Gini,
        SplitCriterion::Hellinger,
    ] {
        for pred_kind in [
            LeafPrediction::MajorityClass,
            LeafPrediction::NaiveBayes,
            LeafPrediction::NaiveBayesAdaptive,
        ] {
            let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
                n_features: 3,
                n_classes: 2,
                grace_period: 50.0,
                split_criterion: criterion,
                leaf_prediction: pred_kind,
                ..Default::default()
            })
            .unwrap();
            let mut seed = 101u64;
            let mut correct = 0usize;
            let mut total = 0usize;
            for i in 0..2000 {
                let x = [lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)];
                let y = if x[0] > 0.1 { 1.0 } else { 0.0 };
                let s = m.step(&x, &[Some(y)], 1.0, 1.0);
                if i == 0 {
                    assert!(s.pred.iter().all(|v| v.is_nan()));
                } else {
                    assert!(s.pred.iter().all(|v| v.is_finite()));
                    let sum_p = s.pred[1] + s.pred[2];
                    assert!((sum_p - 1.0).abs() < 1e-12, "sum_p={sum_p}");
                    if i >= 1000 {
                        total += 1;
                        if s.pred[0] == y {
                            correct += 1;
                        }
                    }
                }
            }
            assert!(
                m.n_leaves() >= 2,
                "{criterion:?}/{pred_kind:?} did not split"
            );
            let acc = correct as f64 / total as f64;
            assert!(
                acc > 0.90,
                "{criterion:?}/{pred_kind:?} accuracy too low: {acc}"
            );
        }
    }
}

#[test]
fn null_split_merit_zero_prevents_spurious_single_feature_noise_splits() {
    // Study 503 §3.4: on 1 feature with 45% label noise, null_merit = 0.0
    // avoids river's 60 spurious splits.
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 1,
        n_classes: 2,
        grace_period: 50.0,
        merit_preprune: true,
        ..Default::default()
    })
    .unwrap();
    let mut seed = 503u64;
    for _ in 0..4000 {
        let x = [lcg(&mut seed)];
        let pure = lcg(&mut seed) > 0.0;
        let y = if pure { 1.0 } else { 0.0 };
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(
        m.n_leaves() <= 5,
        "pure noise with 1 feature should barely split under null_merit=0.0, got {} leaves",
        m.n_leaves()
    );
}

#[test]
fn zero_weight_rows_leave_state_identical_to_the_byte() {
    let cfg = HoeffdingTreeClassifierCfg {
        n_features: 4,
        n_classes: 3,
        grace_period: 40.0,
        ..Default::default()
    };
    let mut plain = HoeffdingTreeClassifier::new(cfg.clone()).unwrap();
    let mut spliced = HoeffdingTreeClassifier::new(cfg).unwrap();
    let mut seed = 777u64;
    // Zero-weight first row with wild features.
    let s0 = spliced.step(&[1e5, -1e5, 50.0, -50.0], &[Some(2.0)], 0.0, 0.0);
    assert!(s0.pred.iter().all(|v| v.is_nan()));
    assert_eq!(s0.n_eff, 0.0);
    for i in 0..1000 {
        if i % 7 == 0 {
            let wild = [
                lcg(&mut seed) * 100.0,
                lcg(&mut seed) * 100.0,
                lcg(&mut seed) * 100.0,
                lcg(&mut seed) * 100.0,
            ];
            let p_before = spliced.predict(&wild, 1.0);
            let s_zero = spliced.step(&wild, &[Some((i % 3) as f64)], 1.0, 0.0);
            assert_eq!(
                p_before
                    .pred
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                s_zero.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
        let x = [
            lcg(&mut seed),
            lcg(&mut seed),
            lcg(&mut seed),
            lcg(&mut seed),
        ];
        let c = if x[0] > 0.3 {
            2.0
        } else if x[1] < -0.2 {
            1.0
        } else {
            0.0
        };
        let a = plain.step(&x, &[Some(c)], 1.0, 1.0);
        let b = spliced.step(&x, &[Some(c)], 1.0, 1.0);
        assert_eq!(
            a.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(a.n_eff.to_bits(), b.n_eff.to_bits());
    }
    assert_eq!(
        rmp_serde::to_vec(&plain.state()).unwrap(),
        rmp_serde::to_vec(&spliced.state()).unwrap()
    );
}

#[test]
fn memory_cap_never_exceeded_and_resumes_to_the_byte() {
    let cap = 1_500u64; // tiny cap: forces leaf deactivation and reactivation
    let cfg = HoeffdingTreeClassifierCfg {
        n_features: 5,
        n_classes: 2,
        grace_period: 30.0,
        tau: 0.1,
        max_state_bytes: Some(cap),
        ..Default::default()
    };
    let mut whole = HoeffdingTreeClassifier::new(cfg.clone()).unwrap();
    let mut resumed = HoeffdingTreeClassifier::new(cfg).unwrap();
    let mut seed = 909u64;
    let mut saw_capped = false;
    for i in 0..3500 {
        let x: Vec<f64> = (0..5).map(|_| lcg(&mut seed)).collect();
        let y = if (x[0] > 0.0) ^ (x[1] > 0.0) ^ (x[2] > 0.2) {
            1.0
        } else {
            0.0
        };
        let a = whole.step(&x, &[Some(y)], 1.0, 1.0);
        let b = resumed.step(&x, &[Some(y)], 1.0, 1.0);
        assert_eq!(
            a.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(
            whole.state_bytes() <= cap && whole.reserved_bytes() <= cap,
            "row {i}: bytes={} reserved={} cap={cap}",
            whole.state_bytes(),
            whole.reserved_bytes()
        );
        if whole.leaves.iter().any(|l| l.capped) {
            saw_capped = true;
        }
        if i % 333 == 0 {
            let bytes = rmp_serde::to_vec(&resumed.state()).unwrap();
            let decoded: State = rmp_serde::from_slice(&bytes).unwrap();
            resumed = HoeffdingTreeClassifier::restore(&decoded).unwrap();
        }
    }
    assert!(saw_capped, "cap should have deactivated some leaves");
    assert_eq!(
        rmp_serde::to_vec(&whole.state()).unwrap(),
        rmp_serde::to_vec(&resumed.state()).unwrap()
    );
}

#[test]
fn max_depth_is_honored() {
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 4,
        n_classes: 2,
        grace_period: 25.0,
        tau: 0.1,
        max_depth: Some(2),
        ..Default::default()
    })
    .unwrap();
    let mut seed = 42u64;
    for _ in 0..3000 {
        let x: Vec<f64> = (0..4).map(|_| lcg(&mut seed)).collect();
        let y = if (x[0] > 0.0) ^ (x[1] > 0.0) {
            1.0
        } else {
            0.0
        };
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.n_leaves() >= 2);
    assert!(m.leaves.iter().all(|l| l.depth <= 2));
}

#[test]
fn a_state_of_the_wrong_shape_is_refused() {
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 3,
        n_classes: 2,
        grace_period: 25.0,
        ..Default::default()
    })
    .unwrap();
    let mut seed = 11u64;
    for _ in 0..400 {
        let x = [lcg(&mut seed), lcg(&mut seed), lcg(&mut seed)];
        let y = if x[0] > 0.0 { 1.0 } else { 0.0 };
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.n_leaves() >= 2);
    let check_refused = |bad: HoeffdingTreeClassifier| {
        let err = HoeffdingTreeClassifier::restore(&bad.state()).unwrap_err();
        assert!(matches!(err, StateError::Invalid(_)), "{err:?}");
    };

    // Wrong counts length.
    let mut bad = m.clone();
    bad.leaves[0].counts.pop();
    check_refused(bad);

    // Out-of-bounds branch feature.
    let mut bad = m.clone();
    bad.branches[0].feature = 99;
    check_refused(bad);

    // Cycle in tree topology.
    let mut bad = m.clone();
    bad.branches[0].left = NodeRef::Branch(0);
    check_refused(bad);

    // Active and capped simultaneously.
    let mut bad = m.clone();
    bad.leaves[0].active = true;
    bad.leaves[0].capped = true;
    check_refused(bad);

    // Observer present on inactive leaf.
    let mut bad = m.clone();
    bad.leaves[0].active = false;
    bad.leaves[0].obs = Some(vec![GaussianObs::default(); 6]);
    check_refused(bad);

    // Wrong observer vector length.
    let mut bad = m.clone();
    bad.leaves[0].active = true;
    bad.leaves[0].capped = false;
    bad.leaves[0].obs = Some(vec![GaussianObs::default(); 2]);
    check_refused(bad);

    // Negative weight in state.
    let mut bad = m.clone();
    bad.w_sum = -1.0;
    check_refused(bad);

    // Reserved bytes past cap.
    let mut bad = m.clone();
    bad.cfg.max_state_bytes = Some(bad.cfg.min_state_bytes());
    // Force two active leaves while cap fits only one.
    for lf in &mut bad.leaves {
        lf.active = true;
        lf.capped = false;
    }
    check_refused(bad);
}

#[test]
fn adaptive_recheck_skips_when_uncapped_and_scales_when_capped() {
    let cfg = HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 2,
        grace_period: 30.0,
        delta: 0.05,
        ..Default::default()
    };
    let m = HoeffdingTreeClassifier::new(cfg).unwrap();
    assert_eq!(m.recheck_interval(), 30);

    // With tight cap so leaves become capped, cadence scales with ceil(grace_period) * active.
    let cap = 1_500u64;
    let tight = HoeffdingTreeClassifierCfg {
        n_features: 5,
        n_classes: 2,
        grace_period: 30.2,
        tau: 0.1,
        max_state_bytes: Some(cap),
        ..Default::default()
    };
    let mut whole = HoeffdingTreeClassifier::new(tight.clone()).unwrap();
    let mut split_m = HoeffdingTreeClassifier::new(tight).unwrap();
    let mut seed = 909u64;
    let mut saw_capped = false;
    for i in 0..20_000 {
        let x: Vec<f64> = (0..5).map(|_| lcg(&mut seed)).collect();
        // A target every feature tells something of: an XOR of three has no
        // single feature's gain at the root, and since a tie with not
        // splitting no longer splits (review 584 M20-6) it grows no tree.
        let lab = if x[0] + 0.5 * x[1] - 0.25 * x[2] > 0.0 {
            1.0
        } else {
            0.0
        };
        whole.step(&x, &[Some(lab)], 1.0, 1.0);
        if i == 1_234 {
            let bytes = rmp_serde::to_vec_named(&split_m.state()).unwrap();
            let st: State = rmp_serde::from_slice(&bytes).unwrap();
            split_m = HoeffdingTreeClassifier::restore(&st).unwrap();
        }
        split_m.step(&x, &[Some(lab)], 1.0, 1.0);
        if whole.leaves.iter().any(|l| l.capped) {
            saw_capped = true;
            let active = whole.leaves.iter().filter(|l| l.active).count().max(1) as u64;
            assert_eq!(whole.recheck_interval(), 31 * active);
        }
    }
    assert!(saw_capped, "expected at least one capped leaf");
    assert_eq!(
        whole, split_m,
        "save/load across adaptive recheck must stay bit-identical"
    );
}

fn grow(
    cfg: HoeffdingTreeClassifierCfg,
    rows: impl Iterator<Item = (Vec<f64>, f64)>,
) -> HoeffdingTreeClassifier {
    let mut m = HoeffdingTreeClassifier::new(cfg).unwrap();
    for (x, lab) in rows {
        m.step(&x, &[Some(lab)], 1.0, 1.0);
    }
    m
}

/// No leaf is deactivated for good: a capped leaf reactivated gathers a
/// grace period before its test, and a test that finds nothing skips
/// (review 584 M20-1, M20-2, M20-3).
#[test]
fn no_leaf_dies_for_good() {
    let cfg = HoeffdingTreeClassifierCfg {
        max_state_bytes: Some(1_500),
        grace_period: 30.0,
        tau: 0.1,
        ..default_cfg(5, 2)
    };
    let mut seed = 5u64;
    let m = grow(
        cfg,
        (0..20_000).map(|_| {
            let x: Vec<f64> = (0..5).map(|_| lcg(&mut seed)).collect();
            let lab = f64::from(u8::from(x[0] + 0.5 * x[1] > 0.0));
            (x, lab)
        }),
    );
    assert!(m.leaves.iter().any(|l| l.capped));
    assert!(m.leaves.iter().all(|l| l.active || l.capped), "a dead leaf");
}

/// A feature constant over the first grace period, then a separable signal:
/// the root waits and then splits, where it was deactivated at row 200
/// (review 584 M20-2; river grows the same stream).
#[test]
fn a_constant_start_then_a_signal_grows_a_tree() {
    let mut seed = 6u64;
    let m = grow(
        default_cfg(1, 2),
        (0..20_000).map(|i| {
            let u = lcg(&mut seed);
            if i < 200 {
                (vec![0.0], f64::from(u8::from(u > 0.0)))
            } else {
                (vec![u], f64::from(u8::from(u > 0.0)))
            }
        }),
    );
    assert!(m.leaves.len() > 1, "{}", m.leaves.len());
}

/// A separable class of 0.5% under Hellinger, the criterion for imbalanced
/// data, and the default share cap: the root skips its attempts while the
/// share is past 0.99 and is never killed (review 584 M20-3).
#[test]
fn a_rare_class_keeps_its_root_alive() {
    let mut dead = 0;
    for s in 1..=10u64 {
        let mut seed = s;
        let m = grow(
            HoeffdingTreeClassifierCfg {
                split_criterion: SplitCriterion::Hellinger,
                ..default_cfg(1, 2)
            },
            (0..20_000).map(|_| {
                let u = lcg(&mut seed);
                (vec![u], f64::from(u8::from(u > 0.99)))
            }),
        );
        dead += usize::from(!m.leaves[0].active && !m.leaves[0].capped && m.leaves.len() == 1);
    }
    assert_eq!(dead, 0);
}

/// One feature independent of the labels splits on neither criterion with
/// the null split: under `"gini"` the merit is the impurity's reduction, so
/// the null's 0 is not splitting (review 584 M20-4), and past `eps < tau`
/// a tie with the null is no evidence (M20-6).
#[test]
fn noise_splits_on_no_criterion() {
    for crit in [SplitCriterion::Gini, SplitCriterion::InfoGain] {
        let mut seed = 8u64;
        let m = grow(
            HoeffdingTreeClassifierCfg {
                split_criterion: crit,
                ..default_cfg(1, 2)
            },
            (0..10_000).map(|_| {
                let x = lcg(&mut seed);
                (vec![x], f64::from(u8::from(lcg(&mut seed) > 0.0)))
            }),
        );
        assert_eq!(m.leaves.len(), 1, "{crit:?}");
    }
}

/// The naive Bayes score of a class with one row (no variance) is not its
/// prior alone against the others' sums of densities (review 584 M20-10):
/// read at the large class's mean, the large class wins at any count of
/// features.
#[test]
fn a_class_without_variance_does_not_win_on_its_prior_alone() {
    let k = 10;
    let cfg = HoeffdingTreeClassifierCfg {
        leaf_prediction: LeafPrediction::NaiveBayes,
        ..default_cfg(k, 2)
    };
    let mut m = HoeffdingTreeClassifier::new(cfg).unwrap();
    let mut seed = 9u64;
    for _ in 0..100 {
        let x: Vec<f64> = (0..k).map(|_| lcg(&mut seed)).collect();
        m.step(&x, &[Some(1.0)], 1.0, 1.0);
    }
    m.step(&vec![5.0; k], &[Some(0.0)], 1.0, 1.0);
    let p = m.predict(&vec![0.0; k], 1.0);
    assert_eq!(p.pred[0], 1.0, "{:?}", p.pred);
}

/// The bytes the model's state holds now, as its own accountant counts them
/// ([`OnlineModel::grown_bytes`]): the whole of it, not none, and not a byte.
#[test]
fn grown_bytes_is_the_trees_reserve() {
    use crate::OnlineModel;
    let m = HoeffdingTreeClassifier::new(default_cfg(2, 2)).unwrap();
    let b = m.grown_bytes().expect("held");
    assert!(b > 1);
    assert_eq!(b, m.reserved_bytes());
}
