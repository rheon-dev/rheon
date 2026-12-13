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
        ("nb_prior.rs", include_str!("nb_prior.rs")),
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
            max_state_bytes: Some((64 << 20) + 1),
            ..default_cfg(2, 2)
        })
        .is_ok()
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
        rmp_serde::to_vec_named(&plain.state()).unwrap(),
        rmp_serde::to_vec_named(&spliced.state()).unwrap()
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
        let y = if x[0] > 0.2 {
            if x[1] > 0.0 {
                if x[3] > 0.0 { 1.0 } else { 0.0 }
            } else {
                0.0
            }
        } else if x[2] > 0.1 || x[4] > 0.2 {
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
            let bytes = rmp_serde::to_vec_named(&resumed.state()).unwrap();
            let decoded: State = rmp_serde::from_slice(&bytes).unwrap();
            resumed = HoeffdingTreeClassifier::restore(&decoded).unwrap();
        }
    }
    assert!(saw_capped, "cap should have deactivated some leaves");
    assert_eq!(
        rmp_serde::to_vec_named(&whole.state()).unwrap(),
        rmp_serde::to_vec_named(&resumed.state()).unwrap()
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
        let y = if (x[0] > 0.35) ^ (x[1] > 0.35) {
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

/// A sparse feature whose variance is tiny enough that a spike overflows
/// `log_pdf` to `-inf` for every class must not wipe out the remaining
/// informative features or emit `NaN`, while a one-sided `-inf` overflow
/// keeps the finite class winning and cross-feature `-inf` falls back to
/// the leaf's majority shares (testing every side of the overflow cut).
#[test]
fn nb_overflow_skips_all_inf_features_and_never_emits_nan() {
    // The sparse features' resting value: tiny and nonzero, so they never
    // mix a zero with a nonzero value (which the hurdle scores instead) and
    // the plain Gaussian, whose overflow this is, scores them.
    const TINY: f64 = 1e-300;
    // 1. All-class `-inf` on sparse feature `x1` while `x0` is informative:
    //    probabilities must match an identical tree trained on `x0` alone.
    let cfg2 = HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 2,
        grace_period: 500.0,
        ..default_cfg(2, 2)
    };
    let cfg1 = HoeffdingTreeClassifierCfg {
        n_features: 1,
        n_classes: 2,
        grace_period: 500.0,
        ..default_cfg(1, 2)
    };
    let mut m2 = HoeffdingTreeClassifier::new(cfg2).unwrap();
    let mut m1 = HoeffdingTreeClassifier::new(cfg1).unwrap();
    let mut seed = 608u64;
    let mut saw_c0 = 0usize;
    let mut saw_c1 = 0usize;
    for _ in 0..120 {
        let x0 = lcg(&mut seed) * 2.0;
        let c = if x0 > 0.3 { 1.0 } else { 0.0 };
        let x1 = if c == 0.0 {
            saw_c0 += 1;
            if saw_c0 == 2 { 1e-145 } else { TINY }
        } else {
            saw_c1 += 1;
            if saw_c1 == 2 { 1e-145 } else { TINY }
        };
        m2.step(&[x0, x1], &[Some(c)], 1.0, 1.0);
        m1.step(&[x0], &[Some(c)], 1.0, 1.0);
    }
    // Below overflow: tiny spike `1e-145` keeps `log_pdf` finite on `x1`.
    let below = m2.predict(&[1.2, 1e-145], 1.0);
    assert!(below.pred.iter().all(|v| v.is_finite()), "{:?}", below.pred);
    // Past overflow on all classes for `x1` (`(1e10)^2 / (2 * ~1e-291) = inf`):
    // must skip `x1` and match `m1` (`x0` alone), with `predict == step` to the bit.
    let want = m1.predict(&[1.2], 1.0);
    let got_p = m2.predict(&[1.2, 1e10], 1.0);
    assert!(
        got_p.pred.iter().all(|v| v.is_finite()),
        "got NaN on all-class -inf feature: {:?}",
        got_p.pred
    );
    assert_eq!(got_p.pred[0], want.pred[0]);
    for i in 1..=2 {
        assert!(
            (got_p.pred[i] - want.pred[i]).abs() < 1e-12,
            "class {}: got {} want {}",
            i - 1,
            got_p.pred[i],
            want.pred[i]
        );
    }
    let got_s = m2.step(&[1.2, 1e10], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(
        got_p.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        got_s.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // 2. One-sided `-inf` (`c0` overflows on `x1`, `c1` has variance ~1 on `x1`):
    //    `x1` is NOT skipped; finite class `c1` wins with probability 1.0.
    let mut one_sided = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 2,
        grace_period: 500.0,
        leaf_prediction: LeafPrediction::NaiveBayes,
        ..default_cfg(2, 2)
    })
    .unwrap();
    let mut s2 = 6081u64;
    for i in 0..80 {
        let x0 = lcg(&mut s2);
        let c = if i % 2 == 0 { 0.0 } else { 1.0 };
        let x1 = if c == 0.0 {
            if i == 2 { 1e-145 } else { TINY }
        } else {
            lcg(&mut s2) * 2.0
        };
        one_sided.step(&[x0, x1], &[Some(c)], 1.0, 1.0);
    }
    let p_one = one_sided.predict(&[0.0, 1e10], 1.0);
    assert!(p_one.pred.iter().all(|v| v.is_finite()), "{:?}", p_one.pred);
    assert_eq!(p_one.pred[0], 1.0);
    assert_eq!(p_one.pred[1], 0.0);
    assert_eq!(p_one.pred[2], 1.0);

    // 3. Cross-feature `-inf` (`c0` overflows on `x1` while `c1` is finite;
    //    `c1` overflows on `x2` while `c0` is finite): neither feature is
    //    all-`-inf`, yet every class totals `-inf`. Must fall back to majority
    //    class shares with zero NaNs and not credit `nb_correct`.
    let mut cross = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 3,
        n_classes: 2,
        grace_period: 500.0,
        leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
        ..default_cfg(3, 2)
    })
    .unwrap();
    let mut s3 = 6082u64;
    for i in 0..100 {
        let c = if i % 4 == 0 { 1.0 } else { 0.0 };
        let x0 = if c == 1.0 {
            2.0 + 0.3 * lcg(&mut s3)
        } else {
            -2.0 + 0.3 * lcg(&mut s3)
        };
        let x1 = if c == 0.0 {
            if i == 1 { 1e-145 } else { TINY }
        } else {
            lcg(&mut s3)
        };
        let x2 = if c == 1.0 {
            if i == 4 { 1e-145 } else { TINY }
        } else {
            lcg(&mut s3)
        };
        cross.step(&[x0, x1, x2], &[Some(c)], 1.0, 1.0);
    }
    // The evidence leans the leaf toward naive Bayes, so the read is its.
    assert!(cross.nb_lean(&cross.leaves[0]) > 0.0);
    let cov_before = cross.leaves[0].mix_cov;
    let var_before = cross.leaves[0].mix_var;
    let p_cross = cross.predict(&[0.0, 1e10, 1e10], 1.0);
    assert!(
        p_cross.pred.iter().all(|v| v.is_finite()),
        "cross-feature -inf emitted NaN: {:?}",
        p_cross.pred
    );
    assert_eq!(p_cross.pred[0], 0.0);
    assert!((p_cross.pred[1] - 0.75).abs() < 1e-12, "{:?}", p_cross.pred);
    assert!((p_cross.pred[2] - 0.25).abs() < 1e-12, "{:?}", p_cross.pred);
    let s_cross = cross.step(&[0.0, 1e10, 1e10], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(
        p_cross.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        s_cross.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // Naive Bayes fell back to the shares (0.75, 0.25): `b - s = 0`, so
    // the row adds nothing to the lean's sums.
    assert_eq!(cross.leaves[0].mix_cov, cov_before);
    assert_eq!(cross.leaves[0].mix_var, var_before);

    // 4. `use_nb == false` path and `k = 70 > 64` (`nb_scored == None`):
    //    when the evidence leans the leaf to its shares, `step` still scores naive
    //    Bayes (through `nb_class_finite_terms`'s fallback) and puts the
    //    read, the shares, back.
    let k_wide = 70usize;
    let mut wide = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: k_wide,
        n_classes: 2,
        grace_period: 500.0,
        leaf_prediction: LeafPrediction::NaiveBayesAdaptive,
        ..default_cfg(k_wide, 2)
    })
    .unwrap();
    let mut s4 = 6083u64;
    let mut c0_seen = 0usize;
    let mut c1_seen = 0usize;
    for _ in 0..80 {
        let mut x = vec![TINY; k_wide];
        x[0] = lcg(&mut s4) * 2.0;
        let c = if x[0] > 0.6 { 1.0 } else { 0.0 };
        if c == 0.0 {
            c0_seen += 1;
            if c0_seen == 2 {
                x[69] = 1e-145;
            }
        } else {
            c1_seen += 1;
            if c1_seen == 2 {
                x[69] = 1e-145;
            }
        }
        wide.step(&x, &[Some(c)], 1.0, 1.0);
    }
    // Force `mc_correct > nb_correct` so `score_into` uses majority while
    // `step_row_into` invokes `nb_class` directly on the overflow row.
    wide.leaves[0].mix_cov = -50.0;
    wide.leaves[0].mix_var = 100.0;
    let mut x_spike = vec![TINY; k_wide];
    x_spike[0] = 1.5; // clearly class 1
    x_spike[69] = 1e10; // overflows `-inf` on all classes
    assert_eq!(wide.nb_class(&wide.leaves[0], &x_spike), Some(1));
    let (cov_before_wide, var_before_wide) = (wide.leaves[0].mix_cov, wide.leaves[0].mix_var);
    let shares = wide.predict(&x_spike, 1.0);
    let st_wide = wide.step(&x_spike, &[Some(1.0)], 1.0, 1.0);
    assert!(st_wide.pred.iter().all(|v| v.is_finite()));
    assert_eq!(
        shares.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        st_wide.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // Naive Bayes read class 1, the row's, with more weight than the
    // shares gave it: the row leans the leaf toward it, `<b - s, e_y - s>`
    // above 0, and `B` gains `|b - s|^2 = 2 (b_1 - s_1)^2`.
    let s1 = wide.leaves[0].counts[1] / wide.leaves[0].total();
    let gained_cov = wide.leaves[0].mix_cov - cov_before_wide;
    let gained_var = wide.leaves[0].mix_var - var_before_wide;
    assert!(
        gained_cov > 0.0 && gained_var > 0.0,
        "{gained_cov} {gained_var}"
    );
    assert!(gained_var <= 2.0 * (1.0 - s1) * (1.0 - s1) * (1.0 + 1e-12) + 1e-300);
}

/// Every observer of one class at a leaf holds the same weight, to the bit:
/// a row of class `c` updates `obs[f * nc + c]` for every feature `f` with
/// the same weight, and a leaf's observers are allocated and dropped as one.
/// So a squared-weight sum for Kish's `W² / W2` is one number per leaf and
/// class, not one per observer. It is not the leaf's `counts` either: a
/// child inherits counts it never observed, and a capped leaf that comes
/// back starts its observers afresh.
#[test]
fn each_class_has_one_observed_weight_across_its_observers() {
    let (k, nc) = (4, 3);
    let cfg = HoeffdingTreeClassifierCfg {
        n_features: k,
        n_classes: nc,
        grace_period: 30.0,
        tau: 0.1,
        // Tight: leaves are deactivated and come back.
        max_state_bytes: Some(3_000),
        ..Default::default()
    };
    let mut m = HoeffdingTreeClassifier::new(cfg).unwrap();
    let mut seed = 606u64;
    let (mut checked, mut differs_from_counts, mut saw_capped) = (0usize, false, false);
    for i in 0..6000 {
        let x: Vec<f64> = (0..k).map(|_| lcg(&mut seed)).collect();
        let c = if x[0] > 0.3 {
            2.0
        } else if (x[1] > 0.35) ^ (x[2] > 0.35) {
            1.0
        } else {
            0.0
        };
        // Weights from 0.05 to 5, so no weight sum is a row count.
        let w = 0.05 + 4.95 * (lcg(&mut seed) + 1.0) / 2.0;
        m.step(&x, &[Some(c)], 1.0, w);
        saw_capped |= m.leaves.iter().any(|l| l.capped);
        if i % 50 != 0 {
            continue;
        }
        for leaf in &m.leaves {
            let Some(obs) = leaf.obs.as_deref() else {
                continue;
            };
            assert_eq!(leaf.w2.len(), nc, "row {i}: one w2 per class");
            for cc in 0..nc {
                let w0 = obs[cc].n;
                for f in 1..k {
                    assert_eq!(obs[f * nc + cc].n.to_bits(), w0.to_bits(), "row {i}");
                }
                differs_from_counts |= w0 != leaf.counts[cc];
                checked += 1;
            }
        }
    }
    assert!(saw_capped, "the cap should have deactivated a leaf");
    assert!(m.leaves.len() > 3, "the tree should have split");
    assert!(
        differs_from_counts,
        "every leaf's observers saw all its counts"
    );
    assert!(checked > 100);
}

// ---------------------------------------------------------------------------
// PLAN 606: Kish's effective sample size in the split, and the
// reliability-weights variance.

/// The rows of each class at a root that never splits, with weights from
/// 0.05 to 5: the leaf's `w2` per class is the rows' `sum w^2`, each
/// observer's variance is the reliability-weights form `sum w (x - m)^2 /
/// (W - W2 / W)` computed in two passes from the rows (numpy's
/// `cov(aweights=...)`), and naive Bayes's probabilities are those of the
/// definition, `softmax(ln(W_c / W) + sum_f ln N(x_f; m_cf, v_cf))`.
#[test]
fn a_leafs_w2_and_variances_are_its_rows_own() {
    let (k, nc) = (2, 3);
    let cfg = HoeffdingTreeClassifierCfg {
        n_features: k,
        n_classes: nc,
        grace_period: 1e12,
        leaf_prediction: LeafPrediction::NaiveBayes,
        ..Default::default()
    };
    let mut m = HoeffdingTreeClassifier::new(cfg).unwrap();
    let mut s = 606u64;
    let mut rows: Vec<Vec<(Vec<f64>, f64)>> = vec![Vec::new(); nc];
    for _ in 0..900 {
        let c = ((lcg(&mut s) + 1.0) * 1.5).min(2.0) as usize;
        let x: Vec<f64> = (0..k)
            .map(|f| lcg(&mut s) + (c * (f + 1)) as f64 * 0.3)
            .collect();
        let w = 0.05 + 4.95 * (lcg(&mut s) + 1.0) / 2.0;
        m.step(&x, &[Some(c as f64)], 1.0, w);
        rows[c].push((x, w));
    }
    let leaf = &m.leaves[0];
    let obs = leaf.obs.as_deref().unwrap();
    let rel = |a: f64, b: f64| (a - b).abs() / b.abs();
    let mut def = vec![(0.0, vec![(0.0, 0.0); k]); nc];
    for c in 0..nc {
        let w: f64 = rows[c].iter().map(|r| r.1).sum();
        let w2: f64 = rows[c].iter().map(|r| r.1 * r.1).sum();
        assert!(rel(leaf.w2[c], w2) < 1e-12, "class {c}");
        def[c].0 = w;
        for f in 0..k {
            let mean = rows[c].iter().map(|r| r.1 * r.0[f]).sum::<f64>() / w;
            let ss: f64 = rows[c].iter().map(|r| r.1 * (r.0[f] - mean).powi(2)).sum();
            let var = ss / (w - w2 / w);
            let o = &obs[f * nc + c];
            assert!(
                rel(o.var_w2(leaf.w2[c]), var) < 1e-10,
                "class {c} feature {f}"
            );
            // River's frequency form is another number here.
            assert!(rel(o.var(), var) > 1e-4, "class {c} feature {f}");
            def[c].1[f] = (mean, var);
        }
    }
    let probe = [0.4, 0.9];
    let tot: f64 = def.iter().map(|d| d.0).sum();
    let log: Vec<f64> = def
        .iter()
        .map(|(w, fs)| {
            (w / tot).ln()
                + fs.iter()
                    .zip(probe)
                    .map(|(&(mu, v), x)| {
                        -0.5 * (2.0 * std::f64::consts::PI * v).ln() - (x - mu).powi(2) / (2.0 * v)
                    })
                    .sum::<f64>()
        })
        .collect();
    let mx = log.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let norm: f64 = log.iter().map(|l| (l - mx).exp()).sum();
    let got = m.predict(&probe, 1.0);
    for (c, l) in log.iter().enumerate() {
        let want = (l - mx).exp() / norm;
        assert!(
            (got.pred[1 + c] - want).abs() < 1e-12,
            "p_{c}: {} against {want}",
            got.pred[1 + c]
        );
    }
}

/// At unit weights each class's `w2` is its weight to the bit, and so every
/// Kish form is its frequency form: `n = W (W / W2) = W`, `s / (n - w2 / n)
/// = s / (n - 1)`.
#[test]
fn kish_reads_unit_weights_as_counts_to_the_bit() {
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        grace_period: 1e12,
        ..default_cfg(3, 2)
    })
    .unwrap();
    let mut s = 3u64;
    for _ in 0..777 {
        let x: Vec<f64> = (0..3).map(|_| lcg(&mut s)).collect();
        let c = f64::from(u8::from(x[0] + 0.3 * lcg(&mut s) > 0.0));
        m.step(&x, &[Some(c)], 1.0, 1.0);
    }
    let leaf = &m.leaves[0];
    let obs = leaf.obs.as_deref().unwrap();
    for c in 0..2 {
        assert_eq!(leaf.w2[c].to_bits(), obs[c].n.to_bits());
        let w = obs[c].n;
        assert_eq!(
            crate::hoeffding_tree_regressor::qo::kish_n(w, leaf.w2[c]).to_bits(),
            w.to_bits()
        );
        for f in 0..3 {
            let o = &obs[f * 2 + c];
            assert_eq!(o.var_w2(leaf.w2[c]).to_bits(), o.var().to_bits());
            assert_eq!(o.cdf_w2(0.1, leaf.w2[c]).to_bits(), o.cdf(0.1).to_bits());
            assert_eq!(
                o.log_pdf_w2(0.1, leaf.w2[c]).to_bits(),
                o.log_pdf(0.1).to_bits()
            );
        }
    }
}

/// Pure noise at weight 100 (`grace_period` 50): river's frequency weights
/// (`merit_preprune = false`) read each row as 100 and split; Kish's `n`
/// splits none. And a weight's scale is no evidence: weights times 64 with
/// `grace_period` unchanged grow the exact same tree as at 1 under the
/// pre-prune.
#[test]
fn heavy_weights_split_no_noise_under_kish() {
    let grow = |seed: u64, w: f64, gp: f64, preprune: bool, signal: bool| {
        let cfg = HoeffdingTreeClassifierCfg {
            grace_period: gp,
            delta: 1e-4,
            merit_preprune: preprune,
            ..default_cfg(4, 2)
        };
        let mut m = HoeffdingTreeClassifier::new(cfg).unwrap();
        let mut s = seed;
        let mut classes = Vec::new();
        for _ in 0..1500 {
            let x: Vec<f64> = (0..4).map(|_| lcg(&mut s)).collect();
            let noise = lcg(&mut s);
            let c = if signal {
                x[0] + 0.5 * noise > 0.0
            } else {
                noise > 0.0
            };
            let out = m.step(&x, &[Some(f64::from(u8::from(c)))], 1.0, w);
            classes.push(out.pred[0].to_bits());
        }
        (m.n_leaves(), classes)
    };
    let mut river_split = 0;
    for seed in 1..=5 {
        assert_eq!(grow(seed, 100.0, 50.0, true, false).0, 1, "seed {seed}");
        river_split += usize::from(grow(seed, 100.0, 50.0, false, false).0 > 1);
    }
    assert!(
        river_split >= 4,
        "frequency weights split noise: {river_split} of 5"
    );
    let (l1, c1) = grow(9, 1.0, 50.0, true, true);
    let (l64, c64) = grow(9, 64.0, 50.0, true, true);
    assert!(l1 > 1, "the signal splits");
    assert_eq!(l1, l64);
    assert_eq!(c1, c64);
}

/// A state of schema 72 keeps no squared weights: each leaf with observers
/// loads with `w2 = W` for each class, a leaf without them is unchanged,
/// and a state of 73 without them is refused.
#[test]
fn a_schema_72_state_loads_with_its_w2_seeded() {
    let (k, nc) = (3, 2);
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        grace_period: 40.0,
        ..default_cfg(k, nc)
    })
    .unwrap();
    let mut s = 11u64;
    for _ in 0..2000 {
        let x: Vec<f64> = (0..k).map(|_| lcg(&mut s)).collect();
        let c = f64::from(u8::from(x[0] > 0.1));
        m.step(&x, &[Some(c)], 1.0, 2.5);
    }
    assert!(m.leaves.len() > 1);
    let mut old = m.clone();
    for lf in &mut old.leaves {
        lf.w2 = Vec::new();
    }
    let as_73 = old.state();
    assert!(
        HoeffdingTreeClassifier::restore(&as_73).is_err(),
        "73 without w2"
    );
    let as_72 = State {
        schema_version: 72,
        model: as_73.model,
    };
    let back = HoeffdingTreeClassifier::restore(&as_72).unwrap();
    let mut seen = 0;
    for lf in &back.leaves {
        match lf.obs.as_deref() {
            Some(obs) => {
                let want: Vec<u64> = obs[..nc].iter().map(|o| o.n.to_bits()).collect();
                assert_eq!(lf.w2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);
                seen += 1;
            }
            None => assert!(lf.w2.is_empty()),
        }
    }
    assert!(seen > 0);
    // A leaf without observers writes no `w2`: the old form.
    let bytes = rmp_serde::to_vec_named(
        &HoeffdingTreeClassifier::new(default_cfg(k, nc))
            .unwrap()
            .state(),
    )
    .unwrap();
    assert!(
        !bytes.windows(3).any(|w| w == b"\xa2w2"),
        "an unlearned root writes no w2"
    );
}

/// Each class's `w2` is 8 bytes of an active leaf's reserve, `40 k C + 8 C`:
/// a cap that held one leaf's observers without them holds none now, and
/// one that holds them is never passed.
#[test]
fn the_cap_charges_each_classes_w2() {
    let (k, nc) = (4, 3);
    assert_eq!(clf_obs_reserve(k, nc), (40 * k * nc + 8 * nc) as u64);
    let without = clf_struct_bytes(nc, 1, 0) + (40 * k * nc) as u64;
    assert!(
        HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            max_state_bytes: Some(without),
            ..default_cfg(k, nc)
        })
        .is_err()
    );
    let cfg = HoeffdingTreeClassifierCfg {
        max_state_bytes: Some(without + (8 * nc) as u64),
        ..default_cfg(k, nc)
    };
    assert_eq!(cfg.min_state_bytes(), without + (8 * nc) as u64);
    assert!(HoeffdingTreeClassifier::new(cfg).is_ok());
}

/// An ensemble's resampling count `k` is a frequency: `k` copies of a row
/// at weight `w` add `k w` and `k w^2` (Kish's `n` counts `k` rows), the
/// state `k` single steps make, where one row at weight `k w` adds `(k
/// w)^2` and counts one.
#[test]
fn a_resampling_count_is_k_rows_to_kish() {
    let cfg = HoeffdingTreeClassifierCfg {
        grace_period: 1e12,
        ..default_cfg(2, 2)
    };
    let (mut once, mut each, mut heavy) = (
        HoeffdingTreeClassifier::new(cfg.clone()).unwrap(),
        HoeffdingTreeClassifier::new(cfg.clone()).unwrap(),
        HoeffdingTreeClassifier::new(cfg).unwrap(),
    );
    let mut s = 1u64;
    let mut out = Step::default();
    for _ in 0..200 {
        let x = [lcg(&mut s), lcg(&mut s)];
        let y = [Some(f64::from(u8::from(x[0] > 0.0)))];
        once.step_repeated_into(&x, &y, 1.0, 1.0, 3, &mut out);
        for _ in 0..3 {
            each.step(&x, &y, 1.0, 1.0);
        }
        heavy.step(&x, &y, 1.0, 3.0);
    }
    assert_eq!(once.leaves[0].w2, each.leaves[0].w2);
    assert_eq!(once.leaves[0].counts, each.leaves[0].counts);
    let w2_heavy: Vec<f64> = heavy.leaves[0].w2.clone();
    assert_eq!(
        w2_heavy
            .iter()
            .zip(&once.leaves[0].w2)
            .map(|(a, b)| a / b)
            .collect::<Vec<_>>(),
        vec![3.0, 3.0]
    );
    assert!(once.pending_w2.is_none());
    assert_eq!(repeated_weights(2.0, 5), (10.0, 20.0));
    // The bound's weight at a boosting rate's largest count stays finite.
    let (w, w2) = repeated_weights(1e100, 10_000);
    assert!(w == 1e104 && w2.is_finite() && w2 > 0.0);
}

/// A sparse stream: feature `f` of a row is `0.0` with probability `zero[f]`
/// (the test of each side of the hurdle), else a draw around its class's
/// mean; the class from `x0`'s sign half the time.
fn sparse_row(seed: &mut u64, zero: &[f64]) -> (Vec<f64>, f64) {
    let c = if lcg(seed) > 0.4 { 1.0 } else { 0.0 };
    let x = zero
        .iter()
        .map(|&pz| {
            let u = 0.5 * (lcg(seed) + 1.0);
            if u < pz {
                0.0
            } else {
                2.0 * c + lcg(seed) + 3.0
            }
        })
        .collect();
    (x, c)
}

/// The nonzero statistics are allocated at a feature's first mixed row and
/// derived there from the observers (PLAN 608): they equal, to the bit,
/// statistics kept of every nonzero row from the leaf's first, at non-unit
/// weights, for features that mix at the first rows, late, or never (all
/// nonzero, all zero).
#[test]
fn lazy_nonzero_statistics_equal_eager_ones_to_the_bit() {
    let k = 6;
    let nc = 3;
    let cfg = HoeffdingTreeClassifierCfg {
        leaf_prediction: LeafPrediction::NaiveBayes,
        grace_period: 1e12,
        ..default_cfg(k, nc)
    };
    let mut m = HoeffdingTreeClassifier::new(cfg).unwrap();
    let mut eager = vec![NzObs::default(); k * nc];
    let mut seed = 6080u64;
    for i in 0..3000 {
        let c = (0.5 * (lcg(&mut seed) + 1.0) * nc as f64) as usize % nc;
        let w = 0.2 + 2.8 * 0.5 * (lcg(&mut seed) + 1.0);
        let mut x: Vec<f64> = (0..k).map(|_| 2.0 + 1.5 * lcg(&mut seed)).collect();
        // 0 dense; 1 all zero for 1000 rows, then sparse; 2 dense for 1500
        // rows, then sparse; 3 and 4 sparse; 5 all zero.
        let u = 0.5 * (lcg(&mut seed) + 1.0);
        if i < 1000 || u < 0.8 {
            x[1] = 0.0;
        }
        if i >= 1500 && u < 0.7 {
            x[2] = 0.0;
        }
        if u < 0.9 {
            x[3] = 0.0;
        }
        if u > 0.2 {
            x[4] = 0.0;
        }
        x[5] = 0.0;
        for f in 0..k {
            if x[f] != 0.0 {
                eager[f * nc + c].update(x[f], w);
            }
        }
        m.step(&x, &[Some(c as f64)], 1.0, w);
    }
    let leaf = &m.leaves[0];
    assert_eq!(leaf.mixed, vec![1, 2, 3, 4]);
    for (j, &f) in leaf.mixed.iter().enumerate() {
        for c in 0..nc {
            let (a, b) = (leaf.nz[j * nc + c], eager[f as usize * nc + c]);
            assert_eq!(
                [a.n.to_bits(), a.mean.to_bits(), a.s.to_bits()],
                [b.n.to_bits(), b.mean.to_bits(), b.s.to_bits()],
                "feature {f} class {c}"
            );
        }
    }
    // The bytes: the observers' reserve and 24 C + 4 a mixed feature.
    assert_eq!(
        m.state_bytes(),
        clf_struct_bytes(nc, 1, 0) + clf_obs_reserve(k, nc) + 4 * hurdle_feature_bytes(nc)
    );
}

/// On a stream with no exact zero nothing mixes: the leaf holds no nonzero
/// statistics and its naive Bayes is the plain Gaussian's, so its bytes are
/// those of a tree without the hurdle and every probability is the one the
/// Gaussian observers give (PLAN 608: bit-identical on dense streams).
#[test]
fn a_dense_stream_keeps_the_plain_gaussian_to_the_bit() {
    let k = 4;
    let cfg = HoeffdingTreeClassifierCfg {
        leaf_prediction: LeafPrediction::NaiveBayes,
        grace_period: 50.0,
        tau: 0.1,
        ..default_cfg(k, 2)
    };
    let mut m = HoeffdingTreeClassifier::new(cfg).unwrap();
    let mut seed = 77u64;
    for _ in 0..2000 {
        let x: Vec<f64> = (0..k).map(|_| lcg(&mut seed)).collect();
        let y = if x[0] + 0.3 * x[1] > 0.0 { 1.0 } else { 0.0 };
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    // The plain Gaussian, read longhand from the observers.
    assert!(m.n_leaves() > 1, "the tree split");
    assert!(
        m.leaves
            .iter()
            .all(|l| l.mixed.is_empty() && l.nz.is_empty())
    );
    let x = [0.3, -0.2, 0.1, 0.4];
    let leaf = &m.leaves[m.leaf_of(&x)];
    let obs = leaf.obs.as_deref().unwrap();
    let tot = leaf.total();
    let mut lp = [0.0; 2];
    for (c, l) in lp.iter_mut().enumerate() {
        *l = libm::log(leaf.counts[c] / tot);
        for (f, &xf) in x.iter().enumerate() {
            if (0..2).all(|cc| obs[f * 2 + cc].var_w2(leaf.w2[cc]) > 0.0) {
                *l += obs[f * 2 + c].log_pdf_w2(xf, leaf.w2[c]);
            }
        }
    }
    let mx = lp[0].max(lp[1]);
    let norm = libm::exp(lp[0] - mx) + libm::exp(lp[1] - mx);
    let p = m.predict(&x, 1.0);
    for (c, &l) in lp.iter().enumerate() {
        assert_eq!(
            p.pred[1 + c].to_bits(),
            (libm::exp(l - mx) / norm).to_bits()
        );
    }
}

/// The hurdle's factor read longhand at unit weights: Laplace's rate
/// `(n+ + 1) / (n + 2)` for a zero or nonzero value, and, for a nonzero
/// one, the Gaussian of the class's nonzero values with 5 rows of the
/// pooled nonzero variance added; a 0/1 indicator has the rate alone.
#[test]
fn the_hurdle_factor_is_laplaces_rate_times_a_shrunk_gaussian() {
    let cfg = HoeffdingTreeClassifierCfg {
        leaf_prediction: LeafPrediction::NaiveBayes,
        grace_period: 1e12,
        ..default_cfg(2, 2)
    };
    let mut m = HoeffdingTreeClassifier::new(cfg).unwrap();
    // Feature 0: class 0 nonzero {1, 2, 4} of 5 rows, class 1 nonzero {7, 9}
    // of 4 rows. Feature 1: a 0/1 indicator.
    let rows: [([f64; 2], f64); 9] = [
        ([1.0, 1.0], 0.0),
        ([0.0, 0.0], 0.0),
        ([2.0, 1.0], 0.0),
        ([4.0, 0.0], 0.0),
        ([0.0, 0.0], 0.0),
        ([7.0, 1.0], 1.0),
        ([0.0, 1.0], 1.0),
        ([9.0, 1.0], 1.0),
        ([0.0, 0.0], 1.0),
    ];
    for (x, y) in rows {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    let leaf = &m.leaves[0];
    assert_eq!(leaf.mixed, vec![0, 1]);
    let all = [1.0f64, 2.0, 4.0, 7.0, 9.0];
    let pm = all.iter().sum::<f64>() / 5.0;
    let vbar = all.iter().map(|v| (v - pm) * (v - pm)).sum::<f64>() / 4.0;
    let class = |vals: &[f64]| {
        let n = vals.len() as f64;
        let mean = vals.iter().sum::<f64>() / n;
        let s = vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>();
        (n, mean, (s + 5.0 * vbar) / (n - 1.0 + 5.0))
    };
    let stats = [class(&[1.0, 2.0, 4.0]), class(&[7.0, 9.0])];
    let rows_c = [5.0, 4.0];
    let ind = [2.0, 3.0]; // the indicator's ones per class
    let gauss = |x: f64, mean: f64, v: f64| {
        -(x - mean) * (x - mean) / (2.0 * v) - 0.5 * libm::log(2.0 * std::f64::consts::PI * v)
    };
    for x in [[3.0, 1.0], [0.0, 0.0], [8.0, 0.0], [0.0, 1.0]] {
        let mut lp = [0.0; 2];
        for c in 0..2 {
            let (nz, mean, v) = stats[c];
            let n = rows_c[c];
            lp[c] = libm::log(n / 9.0);
            lp[c] += if x[0] == 0.0 {
                libm::log((n - nz + 1.0) / (n + 2.0))
            } else {
                libm::log((nz + 1.0) / (n + 2.0)) + gauss(x[0], mean, v)
            };
            let p1 = (ind[c] + 1.0) / (n + 2.0);
            lp[c] += libm::log(if x[1] == 0.0 { 1.0 - p1 } else { p1 });
        }
        let mx = lp[0].max(lp[1]);
        let norm = libm::exp(lp[0] - mx) + libm::exp(lp[1] - mx);
        let p = m.predict(&x, 1.0);
        for (c, &l) in lp.iter().enumerate() {
            let want = libm::exp(l - mx) / norm;
            assert!(
                (p.pred[1 + c] - want).abs() < 1e-14,
                "x {x:?} class {c}: {} against {want}",
                p.pred[1 + c]
            );
        }
    }
}

/// Multiplying every weight by a constant moves no probability beyond
/// rounding: the hurdle's prior strengths count rows of the class's mean
/// weight.
#[test]
fn the_hurdle_reads_weights_at_any_scale_alike() {
    let zero = [0.0, 0.7, 0.95, 0.5];
    let run = |scale: f64| {
        let cfg = HoeffdingTreeClassifierCfg {
            leaf_prediction: LeafPrediction::NaiveBayes,
            grace_period: 1e12,
            ..default_cfg(4, 2)
        };
        let mut m = HoeffdingTreeClassifier::new(cfg).unwrap();
        let mut seed = 41u64;
        let mut out = Vec::new();
        for _ in 0..600 {
            let (x, y) = sparse_row(&mut seed, &zero);
            let w = scale * (0.5 + 0.5 * (lcg(&mut seed) + 1.0));
            out.push(m.step(&x, &[Some(y)], 1.0, w).pred);
        }
        out
    };
    let (a, b) = (run(1.0), run(1e6));
    for (ra, rb) in a.iter().zip(&b).skip(10) {
        for (va, vb) in ra.iter().zip(rb) {
            assert!((va - vb).abs() < 1e-9, "{ra:?} against {rb:?}");
        }
    }
}

/// The cap is checked at each feature's first mixed row: the leaf grows by
/// its nonzero statistics there, and the packed bytes never pass the cap;
/// a save and load anywhere resumes to the bit (named msgpack).
#[test]
fn a_mixed_feature_grows_the_leaf_within_the_cap() {
    let k = 6;
    // Room for three active leaves' observers and some of their features.
    let cap = clf_struct_bytes(2, 9, 8) + 3 * clf_obs_reserve(k, 2) + 4 * hurdle_feature_bytes(2);
    let cfg = HoeffdingTreeClassifierCfg {
        grace_period: 30.0,
        tau: 0.1,
        max_state_bytes: Some(cap),
        ..default_cfg(k, 2)
    };
    let mut whole = HoeffdingTreeClassifier::new(cfg.clone()).unwrap();
    let mut resumed = HoeffdingTreeClassifier::new(cfg).unwrap();
    let zero = [0.0, 0.3, 0.6, 0.8, 0.9, 0.97];
    let mut seed = 6088u64;
    let (mut saw_mixed, mut saw_capped) = (false, false);
    for i in 0..6000 {
        let (x, y) = sparse_row(&mut seed, &zero);
        let a = whole.step(&x, &[Some(y)], 1.0, 1.0);
        let b = resumed.step(&x, &[Some(y)], 1.0, 1.0);
        assert_eq!(
            a.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.pred.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert!(
            whole.state_bytes() <= whole.reserved_bytes() && whole.reserved_bytes() <= cap,
            "row {i}: bytes={} reserved={} cap={cap}",
            whole.state_bytes(),
            whole.reserved_bytes()
        );
        assert!(whole.has_shape(), "row {i}");
        saw_mixed |= whole.leaves.iter().any(|l| !l.mixed.is_empty());
        saw_capped |= whole.leaves.iter().any(|l| l.capped);
        if i % 271 == 0 {
            let bytes = rmp_serde::to_vec_named(&resumed.state()).unwrap();
            let decoded: State = rmp_serde::from_slice(&bytes).unwrap();
            resumed = HoeffdingTreeClassifier::restore(&decoded).unwrap();
        }
    }
    assert!(
        saw_mixed && saw_capped,
        "mixed {saw_mixed}, capped {saw_capped}"
    );
    assert_eq!(
        rmp_serde::to_vec_named(&whole.state()).unwrap(),
        rmp_serde::to_vec_named(&resumed.state()).unwrap()
    );
}

/// The adaptive leaf under the pre-prune (PLAN 608 follow-up, Fable's Q5):
/// it reads `s + a (b - s)`, `s` the shares and `b` naive Bayes, with `a`
/// the least-squares lean through the origin of `e_y - s` on `b - s` over
/// the leaf's earlier rows, clamped to `[0, 1]` (0 with no evidence), its
/// class the argmax. The oracle sums the stacked vectors with the oracle's
/// compensated dot product, not the leaf's running sums. Without the
/// pre-prune it is river's correct-weight rule.
#[test]
fn the_adaptive_leaf_mixes_by_the_brier_optimal_lean() {
    let k = 2;
    for (case, sigma) in [(0, 0.0), (1, 0.6), (2, 3.0)] {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            grace_period: 1e12,
            ..default_cfg(k, 3)
        })
        .unwrap();
        let mut seed = 5u64 + case;
        // Each row's `sqrt(w) (b - s)` and `sqrt(w) (e_y - s)`, stacked.
        let (mut ds, mut rs) = (Vec::new(), Vec::new());
        let (mut leaned, mut whole, mut none) = (0, 0, 0);
        for i in 0..400 {
            let u = lcg(&mut seed);
            let y = if u > 0.3 {
                2usize
            } else if u > -0.4 {
                1
            } else {
                0
            };
            // Class means apart by 1, read through noise of `sigma`: naive
            // Bayes sharp at 0, near the shares at 3.
            let x: Vec<f64> = (0..k)
                .map(|f| y as f64 * (1.0 - f as f64) + sigma * lcg(&mut seed))
                .collect();
            let w = 0.5 + 1.5 * (lcg(&mut seed) * 0.5 + 0.5);
            let leaf = &m.leaves[0];
            let tot = leaf.total();
            let mut shares = Step::default();
            let mut nb = Step::default();
            if tot > 0.0 {
                shares.pred = vec![0.0; 4];
                nb.pred = vec![0.0; 4];
                HoeffdingTreeClassifier::write_majority_into(leaf, 3, tot, &mut shares);
                let _ = m.write_nb_into(leaf, &x, tot, &mut nb);
            }
            let num = crate::oracle::dot(ds.iter().copied().zip(rs.iter().copied()));
            let den = crate::oracle::dot(ds.iter().map(|&d| (d, d)));
            let a = if den > 0.0 {
                (num / den).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let got = m.step(&x, &[Some(y as f64)], 1.0, w);
            if tot > 0.0 {
                let want: Vec<f64> = (1..4)
                    .map(|c| shares.pred[c] + a * (nb.pred[c] - shares.pred[c]))
                    .collect();
                for c in 0..3 {
                    assert!(
                        (got.pred[1 + c] - want[c]).abs() <= 1e-12,
                        "case {case} row {i}: {:?} against {want:?} (a {a})",
                        got.pred
                    );
                }
                if a == 0.0 {
                    none += 1;
                    assert_eq!(got.pred, shares.pred, "case {case} row {i}");
                } else if a == 1.0 {
                    whole += 1;
                    assert_eq!(got.pred, nb.pred, "case {case} row {i}");
                } else {
                    leaned += 1;
                }
                let best = (0..3).fold(0, |b, c| {
                    if got.pred[1 + c] > got.pred[1 + b] {
                        c
                    } else {
                        b
                    }
                });
                assert_eq!(got.pred[0], best as f64, "case {case} row {i}");
                for c in 0..3 {
                    let s = shares.pred[1 + c];
                    ds.push(w.sqrt() * (nb.pred[1 + c] - s));
                    rs.push(w.sqrt() * (f64::from(c == y) - s));
                }
            } else {
                assert!(got.pred.iter().all(|v| v.is_nan()));
            }
            let leaf = &m.leaves[0];
            let num = crate::oracle::dot(ds.iter().copied().zip(rs.iter().copied()));
            let den = crate::oracle::dot(ds.iter().map(|&d| (d, d)));
            assert!((leaf.mix_cov - num).abs() <= 1e-12 * (1.0 + den), "row {i}");
            assert!((leaf.mix_var - den).abs() <= 1e-12 * (1.0 + den), "row {i}");
            assert_eq!((leaf.mc_correct, leaf.nb_correct), (0.0, 0.0));
        }
        // The cases reach every arm: no evidence first, then a sharp naive
        // Bayes wholly, and a noisy one by a part.
        assert!(none >= 1, "case {case}: {none} {leaned} {whole}");
        if case == 0 {
            assert!(whole >= 1, "case 0 leans wholly to naive Bayes");
        } else {
            assert!(leaned >= 1, "case {case} leans by a part");
        }
    }
    // River's rule keeps the correct weights.
    let mut seed = 5u64;
    let mut r = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        merit_preprune: false,
        grace_period: 1e12,
        ..default_cfg(k, 2)
    })
    .unwrap();
    for _ in 0..100 {
        let x: Vec<f64> = (0..k).map(|_| lcg(&mut seed)).collect();
        r.step(&x, &[Some(f64::from(u8::from(x[0] > 0.0)))], 1.0, 1.0);
    }
    let leaf = &r.leaves[0];
    assert!(leaf.nb_correct > 0.0 && leaf.mc_correct > 0.0);
    assert_eq!((leaf.mix_cov, leaf.mix_var), (0.0, 0.0));
    assert!(leaf.mixed.is_empty());
}

/// The mixture's prequential Brier score is no worse than the better of
/// the shares' and naive Bayes', up to the regret of following the leader
/// on a quadratic loss: with `f_t(a) = w_t |r_t - a d_t|^2` (`d = b - s`,
/// `r = e_y - s`), `a_{t+1}` the minimiser over `[0, 1]` of `f_1 + .. + f_t`
/// (curvature `2 B_t`), the be-the-leader lemma gives
/// `regret <= sum_t f_t'(a_t)^2 / (2 B_t)`, and `|f_t'| <= 2 w_t |d_t|
/// |r_t - a_t d_t| <= 2 sqrt(2) w_t |d_t|` (two probability vectors are at
/// most `sqrt 2` apart), so
/// `regret <= 4 w_max sum_t (w_t |d_t|^2) / B_t <= 4 w_max (1 + ln(B_T / B_1))`.
/// The two fixed forecasts are `a = 0` and `a = 1`, inside the comparator's
/// set, so the bound holds against each. One leaf (no split) over streams
/// where naive Bayes is sharp, miscalibrated, and noise, at unit and
/// unequal weights.
#[test]
fn the_mixture_is_no_worse_than_the_better_forecast_up_to_its_regret() {
    for (case, sigma, unequal) in [
        (0u64, 0.3, false),
        (1, 1.0, true),
        (2, 4.0, false),
        (3, 1e3, true),
    ] {
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            grace_period: 1e12,
            ..default_cfg(3, 2)
        })
        .unwrap();
        let mut seed = 608 + case;
        let (mut mix, mut sh, mut nbs, mut w_max) = (0.0, 0.0, 0.0, 0.0f64);
        let mut b_first = 0.0;
        for _ in 0..3000 {
            let y = usize::from(lcg(&mut seed) > 0.4);
            // A checkerboard's sign feature (naive Bayes sees no main effect)
            // beside a class mean read through noise: naive Bayes' argmax
            // gains while its probabilities overreach.
            let (u, v) = (lcg(&mut seed), lcg(&mut seed));
            let x = [
                u,
                if (u > 0.0) ^ (y == 1) {
                    -v.abs()
                } else {
                    v.abs()
                },
                y as f64 + sigma * lcg(&mut seed),
            ];
            let w = if unequal {
                0.25 + 1.75 * (0.5 + 0.5 * lcg(&mut seed))
            } else {
                1.0
            };
            let leaf = &m.leaves[0];
            let tot = leaf.total();
            let (mut s, mut nb) = (Step::default(), Step::default());
            if tot > 0.0 {
                s.pred = vec![0.0; 3];
                nb.pred = vec![0.0; 3];
                HoeffdingTreeClassifier::write_majority_into(leaf, 2, tot, &mut s);
                let _ = m.write_nb_into(leaf, &x, tot, &mut nb);
            }
            let var_before = m.leaves[0].mix_var;
            let got = m.step(&x, &[Some(y as f64)], 1.0, w);
            if tot > 0.0 {
                let brier = |p: &[f64]| {
                    (0..2)
                        .map(|c| (p[1 + c] - f64::from(c == y)).powi(2))
                        .sum::<f64>()
                };
                mix += w * brier(&got.pred);
                sh += w * brier(&s.pred);
                nbs += w * brier(&nb.pred);
                w_max = w_max.max(w);
                if var_before == 0.0 && m.leaves[0].mix_var > 0.0 {
                    b_first = m.leaves[0].mix_var;
                }
            }
        }
        let b_t = m.leaves[0].mix_var;
        assert!(b_first > 0.0 && b_t >= b_first, "case {case}");
        let regret = 4.0 * w_max * (1.0 + (b_t / b_first).ln());
        let better = sh.min(nbs);
        assert!(
            mix <= better + regret,
            "case {case}: mixture {mix} against shares {sh}, naive Bayes {nbs}, regret {regret}"
        );
    }
}

/// A state of schema 72 (PLAN 608, rule 5's fifty-ninth exception): under
/// the pre-prune its leaves' correct weights are not read again and their
/// lean's sums start at 0 (`a = 0`, the shares); a leaf whose observers cannot say whether a
/// feature's rows mixed zeros and nonzeros keeps the plain Gaussian (until
/// its observers start again), and one whose every feature was all zero or
/// all of one sign takes the hurdle.
#[test]
fn a_schema_72_state_loads_under_the_new_switch() {
    let cfg = HoeffdingTreeClassifierCfg {
        grace_period: 1e12,
        ..default_cfg(2, 2)
    };
    let train = |x1: &dyn Fn(f64) -> f64| {
        let mut m = HoeffdingTreeClassifier::new(cfg.clone()).unwrap();
        let mut seed = 72u64;
        for _ in 0..200 {
            let u = lcg(&mut seed);
            m.step(&[u, x1(u)], &[Some(f64::from(u8::from(u > 0.0)))], 1.0, 1.0);
        }
        m
    };
    // Spans zero on feature 1 (signed values): ambiguous.
    let signed = train(&|u| u * 3.0 - 1.0);
    // Positive throughout: unambiguous.
    let positive = train(&|u| u + 2.0);
    for (m, plain) in [(signed, true), (positive, false)] {
        let mut old = m.clone();
        // As schema 72 kept it: correct weights, no lean sums, no `w2`.
        old.leaves[0].mc_correct = 120.0;
        old.leaves[0].nb_correct = 150.0;
        old.leaves[0].mix_cov = 0.0;
        old.leaves[0].mix_var = 0.0;
        old.leaves[0].w2 = Vec::new();
        let mut st = old.state();
        st.schema_version = 72;
        let bytes = rmp_serde::to_vec_named(&st).unwrap();
        let back: State = rmp_serde::from_slice(&bytes).unwrap();
        let mut r = HoeffdingTreeClassifier::restore(&back).unwrap();
        let leaf = &r.leaves[0];
        assert_eq!(leaf.plain_nb, plain);
        assert_eq!((leaf.mc_correct, leaf.nb_correct), (0.0, 0.0));
        assert_eq!((leaf.mix_cov, leaf.mix_var), (0.0, 0.0));
        // No evidence yet: the shares.
        let x = [0.5, 0.0];
        let p = r.predict(&x, 1.0);
        assert_eq!(p.pred[1], leaf.counts[0] / leaf.total());
        // A zero now mixes feature 1 only where the leaf takes the hurdle.
        r.step(&x, &[Some(1.0)], 1.0, 1.0);
        assert_eq!(r.leaves[0].mixed.is_empty(), plain);
        // It re-saves bytes that load back the same.
        let again = rmp_serde::to_vec_named(&r.state()).unwrap();
        let st2: State = rmp_serde::from_slice(&again).unwrap();
        let r2 = HoeffdingTreeClassifier::restore(&st2).unwrap();
        assert_eq!(rmp_serde::to_vec_named(&r2.state()).unwrap(), again);
    }
}
