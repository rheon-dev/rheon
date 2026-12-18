//! Unit tests for `hoeffding_tree_classifier::split` (review 2026-12-11,
//! TREE-01, TREE-04, TREE-05).

use super::observer::GaussianObs;
use super::split::{anova_passes, class_means_f_stat, cut_bounds, should_split, split_range};
use super::{HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg, SplitCriterion, SplitTest};
use crate::OnlineModel;

fn next_u64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn next_u01(state: &mut u64) -> f64 {
    ((next_u64(state) >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
}

fn next_norm(state: &mut u64) -> f64 {
    let u1 = next_u01(state);
    let u2 = next_u01(state);
    (-2.0 * libm::log(u1)).sqrt() * libm::cos(2.0 * std::f64::consts::PI * u2)
}

fn next_t3(state: &mut u64) -> f64 {
    let z = next_norm(state);
    let g1 = next_norm(state);
    let g2 = next_norm(state);
    let g3 = next_norm(state);
    let chi2_3 = g1 * g1 + g2 * g2 + g3 * g3;
    z / (chi2_3 / 3.0).sqrt()
}

/// `class_means_f_stat` matches the direct two-pass ANOVA F-statistic on unit
/// weights and is invariant to scaling all weights by any positive constant.
#[test]
fn class_means_f_stat_matches_definition_and_is_weight_scale_invariant() {
    let groups: [&[f64]; 3] = [
        &[1.0, 2.0, 1.5, 2.5, 1.8],
        &[3.0, 3.5, 2.8, 4.1, 3.2, 3.6],
        &[0.5, 0.9, 1.2, 0.7],
    ];
    let n_tot: f64 = groups.iter().map(|g| g.len() as f64).sum();
    let grand: f64 = groups.iter().flat_map(|g| g.iter()).sum::<f64>() / n_tot;
    let mut ss_b = 0.0;
    let mut ss_w = 0.0;
    let mut obs = Vec::new();
    let mut w2 = Vec::new();
    for g in groups {
        let m = g.iter().sum::<f64>() / g.len() as f64;
        ss_b += (g.len() as f64) * (m - grand).powi(2);
        ss_w += g.iter().map(|&x| (x - m).powi(2)).sum::<f64>();
        let mut o = GaussianObs::default();
        for &x in g {
            o.update(x, 1.0);
        }
        obs.push(o);
        w2.push(g.len() as f64);
    }
    let expected_f = (ss_b / 2.0) / (ss_w / (n_tot - 3.0));
    let (f_stat, d1, d2) = class_means_f_stat(&obs, &w2).expect("valid ANOVA");
    assert_eq!(d1, 2.0);
    assert_eq!(d2, n_tot - 3.0);
    assert!(
        (f_stat - expected_f).abs() <= 1e-12 * expected_f,
        "f_stat={f_stat} expected={expected_f}"
    );

    // Rescale weights by non-power-of-two constants: F, d1, d2 stay identical.
    for scale in [0.03, 7.3, 1e-6, 1e6] {
        let mut obs_s = Vec::new();
        let mut w2_s = Vec::new();
        for (gi, g) in groups.iter().enumerate() {
            let mut o = GaussianObs::default();
            let mut s2 = 0.0;
            for (i, &x) in g.iter().enumerate() {
                let w = scale * (1.0 + 0.3 * ((gi + i) % 4) as f64);
                o.update(x, w);
                s2 += w * w;
            }
            obs_s.push(o);
            w2_s.push(s2);
        }
        let (fs, d1s, d2s) = class_means_f_stat(&obs_s, &w2_s).unwrap();
        let mut obs_1 = Vec::new();
        let mut w2_1 = Vec::new();
        for (gi, g) in groups.iter().enumerate() {
            let mut o = GaussianObs::default();
            let mut s2 = 0.0;
            for (i, &x) in g.iter().enumerate() {
                let w = 1.0 + 0.3 * ((gi + i) % 4) as f64;
                o.update(x, w);
                s2 += w * w;
            }
            obs_1.push(o);
            w2_1.push(s2);
        }
        let (f1, d1_1, d2_1) = class_means_f_stat(&obs_1, &w2_1).unwrap();
        assert_eq!(d1s, d1_1);
        assert!((d2s - d2_1).abs() <= 1e-12 * d2_1);
        assert!(
            (fs - f1).abs() <= 1e-12 * f1,
            "scale {scale}: fs={fs} vs f1={f1}"
        );
    }
}

/// Edge cases of `class_means_f_stat`: single-row classes give `None` (no
/// 1-ULP spurious `d2 > 0`), zero within-spread with distinct means gives
/// `+inf`, and identical constant classes give `0`.
#[test]
fn class_means_f_stat_edge_cases() {
    // 1 row per class with non-dyadic weights: d2 must be 0 -> None.
    let mut o0 = GaussianObs::default();
    let mut o1 = GaussianObs::default();
    let w = 1.0 / 49.0;
    o0.update(0.0, w);
    o1.update(10.0, w);
    assert!(class_means_f_stat(&[o0, o1], &[w * w, w * w]).is_none());

    // Constant per class with distinct means and > 1 row: F = +inf.
    o0.update(0.0, w);
    let (f_inf, d1, d2) = class_means_f_stat(&[o0, o1], &[2.0 * w * w, w * w]).unwrap();
    assert!(f_inf.is_infinite() && f_inf.is_sign_positive());
    assert_eq!(d1, 1.0);
    assert!((d2 - 1.0).abs() <= 1e-12);
    assert!(anova_passes(&[o0, o1], &[2.0 * w * w, w * w], 1e-7, 5));

    // Constant identical value across classes: F = 0 -> does not pass.
    let mut c0 = GaussianObs::default();
    let mut c1 = GaussianObs::default();
    for _ in 0..10 {
        c0.update(5.0, 1.0);
        c1.update(5.0, 1.0);
    }
    let (f0, _, _) = class_means_f_stat(&[c0, c1], &[10.0, 10.0]).unwrap();
    assert_eq!(f0, 0.0);
    assert!(!anova_passes(&[c0, c1], &[10.0, 10.0], 0.5, 1));
}

/// TREE-01 & TREE-04: pure noise streams (1, 2, 5 features; normal and t(3);
/// 20,000 rows) produce zero false splits even past `eps < tau`.
#[test]
fn pure_noise_never_splits_for_1_2_5_features_normal_and_t3() {
    for &heavy in &[false, true] {
        for &k in &[1usize, 2, 5] {
            let mut rng = 7000 + (k as u64) * 31 + u64::from(heavy) * 997;
            let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
                n_features: k,
                n_classes: 2,
                grace_period: 200.0,
                delta: 1e-7,
                tau: 0.05,
                ..Default::default()
            })
            .unwrap();
            let mut x = vec![0.0; k];
            for _ in 0..20_000 {
                for xi in &mut x {
                    *xi = if heavy {
                        next_t3(&mut rng)
                    } else {
                        next_norm(&mut rng)
                    };
                }
                let y = (next_u64(&mut rng) & 1) as f64;
                m.step(&x, &[Some(y)], 1.0, 1.0);
            }
            assert_eq!(
                m.n_leaves(),
                1,
                "noise split on heavy={heavy} k={k}: {} leaves",
                m.n_leaves()
            );
        }
    }
}

/// Class-skewed weights (class 1 weighted 10x class 0) still hold the null on
/// pure noise under per-class Kish ANOVA.
#[test]
fn class_skewed_weights_hold_null_on_noise() {
    let mut rng = 8123u64;
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 2,
        grace_period: 200.0,
        delta: 1e-7,
        tau: 0.05,
        ..Default::default()
    })
    .unwrap();
    for _ in 0..10_000 {
        let x = [next_norm(&mut rng), next_norm(&mut rng)];
        let cls = next_u64(&mut rng) & 1;
        let w = if cls == 1 { 10.0 } else { 1.0 };
        m.step(&x, &[Some(cls as f64)], 1.0, w);
    }
    assert_eq!(m.n_leaves(), 1, "class-skewed noise split");
}

/// TREE-04 power: a 0.032-bit location split (`N(0,1)` vs `N(0.53,1)`) is
/// found by 1,000 rows under `SplitTest::ClassMeans`, whereas
/// `SplitTest::Hoeffding` has not split by 1,000 rows (both sides).
#[test]
fn weak_location_split_found_under_class_means_and_not_yet_under_hoeffding() {
    let mut rng = 4242u64;
    let mut cm = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 1,
        n_classes: 2,
        grace_period: 100.0,
        delta: 1e-7,
        split_test: SplitTest::ClassMeans,
        ..Default::default()
    })
    .unwrap();
    let mut hf = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 1,
        n_classes: 2,
        grace_period: 100.0,
        delta: 1e-7,
        split_test: SplitTest::Hoeffding,
        ..Default::default()
    })
    .unwrap();
    let mut cm_first = None;
    for i in 1..=1_000 {
        let cls = next_u64(&mut rng) & 1;
        let x = [next_norm(&mut rng) + if cls == 1 { 0.53 } else { 0.0 }];
        cm.step(&x, &[Some(cls as f64)], 1.0, 1.0);
        hf.step(&x, &[Some(cls as f64)], 1.0, 1.0);
        if cm_first.is_none() && cm.n_leaves() > 1 {
            cm_first = Some(i);
        }
    }
    assert!(
        cm_first.is_some(),
        "ClassMeans should split 0.032-bit location signal by 1,000 rows"
    );
    assert_eq!(
        hf.n_leaves(),
        1,
        "Hoeffding alone should not split 0.032-bit signal by 1,000 rows"
    );
}

/// TREE-04 fallback: a spread-only split (identical means `0.0`, sd `1` vs
/// `3`) is still found via the Hoeffding fallback.
#[test]
fn spread_only_split_is_found_via_hoeffding_fallback() {
    let mut rng = 5555u64;
    let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 1,
        n_classes: 2,
        grace_period: 200.0,
        delta: 1e-7,
        split_test: SplitTest::ClassMeans,
        ..Default::default()
    })
    .unwrap();
    for _ in 0..4_000 {
        let cls = next_u64(&mut rng) & 1;
        let sd = if cls == 1 { 3.0 } else { 1.0 };
        let x = [next_norm(&mut rng) * sd];
        m.step(&x, &[Some(cls as f64)], 1.0, 1.0);
    }
    assert!(
        m.n_leaves() >= 2,
        "spread-only split must still fire via Hoeffding fallback"
    );
}

/// TREE-04 Gini range: under `merit_preprune`, Gini's range is `1 - 1/C`
/// (0.5 for binary, 2/3 for 3-class); river mode keeps `1.0`.
#[test]
fn gini_range_is_one_minus_inv_c_under_merit_preprune_and_one_in_river_mode() {
    assert_eq!(split_range(SplitCriterion::Gini, 2, false, false), 0.5);
    assert!((split_range(SplitCriterion::Gini, 3, false, false) - 2.0 / 3.0).abs() < 1e-15);
    assert_eq!(split_range(SplitCriterion::Gini, 2, true, false), 1.0);
    assert_eq!(split_range(SplitCriterion::Gini, 3, true, false), 1.0);
    // Legacy 2.1.0 pin restores Gini range 1.0 while keeping Hellinger sqrt(2).
    assert_eq!(split_range(SplitCriterion::Gini, 2, false, true), 1.0);
    assert_eq!(split_range(SplitCriterion::Gini, 3, false, true), 1.0);
    assert_eq!(
        split_range(SplitCriterion::Hellinger, 2, false, true),
        std::f64::consts::SQRT_2
    );
    assert_eq!(
        split_range(SplitCriterion::Hellinger, 2, false, false),
        std::f64::consts::SQRT_2
    );
    assert_eq!(split_range(SplitCriterion::Hellinger, 2, true, false), 1.0);
}

/// TREE-01 both sides of `tau`: tied informative features split when
/// `eps < tau` and wait when `tau == 0`; tied noise features never split
/// even when `eps < tau`.
#[test]
fn should_split_respects_both_sides_of_tau_and_beats_null() {
    // Noise tie past eps < tau: must NOT split under merit_preprune.
    assert!(!should_split(
        0.002,
        Some(0.001),
        0.04,
        0.05,
        true,
        false,
        false,
        false
    ));
    // Legacy 2.1.0 pin restores the tie-arm bypass when second > 0.
    assert!(should_split(
        0.002,
        Some(0.001),
        0.04,
        0.05,
        true,
        true,
        false,
        false
    ));
    // Legacy 2.1.0 pin still blocks single-feature / zero-runner-up noise.
    assert!(!should_split(
        0.002, None, 0.04, 0.05, true, true, false, false
    ));
    assert!(!should_split(
        0.002,
        Some(0.0),
        0.04,
        0.05,
        true,
        true,
        false,
        false
    ));
    // River mode splits the same tie.
    assert!(should_split(
        0.002,
        Some(0.001),
        0.04,
        0.05,
        false,
        false,
        false,
        false
    ));
    // Signal tie (both best and runner-up pass ANOVA): splits when tau > eps, waits when tau < eps.
    assert!(should_split(
        0.03,
        Some(0.029),
        0.04,
        0.05,
        true,
        false,
        true,
        true
    ));
    assert!(!should_split(
        0.03,
        Some(0.029),
        0.04,
        0.02,
        true,
        false,
        true,
        true
    ));
    // SPL-03: informative feature against noise runner-up (!second_beats_null)
    // splits immediately without waiting for eps < tau.
    assert!(should_split(
        0.03,
        Some(0.001),
        0.04,
        0.02,
        true,
        false,
        true,
        false
    ));
    // Zero-merit cut never splits even if ANOVA passed.
    assert!(!should_split(
        0.0, None, 0.04, 0.05, true, false, true, false
    ));
}

/// TREE-05: under `merit_preprune`, `cut_bounds` restricts candidate thresholds
/// to pooled `mean ± 3 sd` clipped to `[min, max]`, preserving usable cuts
/// after an outlier, while river mode keeps raw `[min, max]`.
#[test]
fn cut_bounds_clips_outlier_under_merit_preprune_and_keeps_minmax_in_river_mode() {
    let mut rng = 9001u64;
    let mut obs = [GaussianObs::default(), GaussianObs::default()];
    let mut w2 = [0.0, 0.0];
    for i in 0..1_000 {
        let c = i % 2;
        let x = next_norm(&mut rng) + if c == 1 { 0.8 } else { 0.0 };
        obs[c].update(x, 1.0);
        w2[c] += 1.0;
    }
    // Inject a 50-sd outlier.
    obs[1].update(50.0, 1.0);
    w2[1] += 1.0;
    let lo = obs[0].min.min(obs[1].min);
    let hi = obs[0].max.max(obs[1].max);
    assert_eq!(hi, 50.0);

    let (r_lo, r_hi) = cut_bounds(&obs, &w2, lo, hi, false);
    assert_eq!((r_lo, r_hi), (lo, hi));

    let (p_lo, p_hi) = cut_bounds(&obs, &w2, lo, hi, true);
    assert!(
        p_lo >= lo && p_hi <= hi && p_hi < 10.0,
        "p=({p_lo}, {p_hi})"
    );
    // Count cuts inside the bulk [-2, 3]: min-max has almost none, mean±3sd has >= 4.
    let count_bulk = |a: f64, b: f64| {
        (1..=10)
            .map(|i| a + (b - a) * (i as f64) / 11.0)
            .filter(|&t| (-2.0..=3.0).contains(&t))
            .count()
    };
    assert!(
        count_bulk(p_lo, p_hi) >= 4,
        "pooled mean ± 3 sd should leave >= 4 cuts in bulk, got {}",
        count_bulk(p_lo, p_hi)
    );
    assert!(
        count_bulk(r_lo, r_hi) <= 1,
        "min-max should have <= 1 cut in bulk, got {}",
        count_bulk(r_lo, r_hi)
    );
}

/// SPL-01: causal observer clipping prevents a single gross outlier (`M=200`
/// or `M=1000`) or heavy-tailed `t(2)` noise from inflating one class's
/// variance and tripping false splits, while river mode (`merit_preprune=false`)
/// leaves raw observations untouched.
#[test]
fn spl01_outlier_and_heavy_tail_noise_do_not_cause_false_splits() {
    for criterion in [SplitCriterion::InfoGain, SplitCriterion::Gini] {
        let mut splits = 0usize;
        for s in 0..20u64 {
            let mut rng = 5100 + s * 97 + 1;
            let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
                n_features: 3,
                n_classes: 2,
                split_criterion: criterion,
                ..Default::default()
            })
            .unwrap();
            for i in 0..6_000 {
                let mut x = [
                    next_norm(&mut rng),
                    next_norm(&mut rng),
                    next_norm(&mut rng),
                ];
                if i == 100 {
                    x[0] = 200.0;
                } else if i == 300 {
                    x[1] = 1000.0;
                }
                let cls = (next_u64(&mut rng) & 1) as f64;
                m.step(&x, &[Some(cls)], 1.0, 1.0);
            }
            if m.n_leaves() > 1 {
                splits += 1;
            }
        }
        assert_eq!(
            splits, 0,
            "criterion {criterion:?}: expected 0/20 false splits under gross outliers, got {splits}"
        );
    }

    // Heavy-tailed t(2) noise (Z / sqrt(chi2_2 / 2)): clipped observers hold
    // false splits near zero across 15 streams of 12,000 rows (vs ~80% before).
    let mut t2_splits = 0usize;
    for s in 0..15u64 {
        let mut rng = 8200 + s * 131 + 1;
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 3,
            n_classes: 2,
            ..Default::default()
        })
        .unwrap();
        for _ in 0..12_000 {
            let mut x = [0.0; 3];
            for v in &mut x {
                let z = next_norm(&mut rng);
                let g1 = next_norm(&mut rng);
                let g2 = next_norm(&mut rng);
                let denom = (0.5 * (g1 * g1 + g2 * g2)).sqrt().max(1e-6);
                *v = (z / denom).clamp(-1e6, 1e6);
            }
            let cls = (next_u64(&mut rng) & 1) as f64;
            m.step(&x, &[Some(cls)], 1.0, 1.0);
        }
        if m.n_leaves() > 1 {
            t2_splits += 1;
        }
    }
    assert!(
        t2_splits <= 1,
        "expected <= 1/15 false splits on t(2) noise, got {t2_splits}"
    );

    // River mode (`merit_preprune = false`) must never clip observer values.
    let mut river = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 1,
        n_classes: 2,
        grace_period: 1e9,
        merit_preprune: false,
        ..Default::default()
    })
    .unwrap();
    let mut rng = 777u64;
    for i in 0..50 {
        let x = if i == 40 { 200.0 } else { next_norm(&mut rng) };
        river.step(&[x], &[Some((i % 2) as f64)], 1.0, 1.0);
    }
    let obs = river.leaves[0].obs.as_deref().unwrap();
    assert_eq!(obs[0].max, 200.0, "river mode must preserve raw max");
}

/// SPL-03: with one weak informative feature alongside noise features, the
/// winner splits as soon as ANOVA rejects without waiting for `eps < tau`
/// against noise runners-up; two equally informative features still wait
/// when `tau == 0`.
#[test]
fn spl03_multi_feature_weak_signal_splits_without_waiting_for_tau() {
    let mut first_splits = Vec::new();
    for s in 0..5u64 {
        let mut rng = 9300 + s * 73 + 1;
        let mut m = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
            n_features: 5,
            n_classes: 2,
            grace_period: 100.0,
            tau: 0.0,
            ..Default::default()
        })
        .unwrap();
        let mut split_at = None;
        for i in 1..=2_500 {
            let cls = (next_u64(&mut rng) & 1) as usize;
            let x = [
                next_norm(&mut rng) + if cls == 1 { 0.53 } else { 0.0 },
                next_norm(&mut rng),
                next_norm(&mut rng),
                next_norm(&mut rng),
                next_norm(&mut rng),
            ];
            m.step(&x, &[Some(cls as f64)], 1.0, 1.0);
            if split_at.is_none() && m.n_leaves() > 1 {
                split_at = Some(i);
                break;
            }
        }
        first_splits.push(split_at.expect("weak signal with 4 noise features must split"));
    }
    let max_wait = *first_splits.iter().max().unwrap();
    assert!(
        max_wait <= 1_500,
        "SPL-03: expected multi-feature split well below 3,300 rows (tau=0), got {first_splits:?}"
    );

    // Two identical informative features with tau=0 still wait because both beat the null.
    let mut rng = 9401u64;
    let mut tied = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 2,
        grace_period: 100.0,
        tau: 0.0,
        ..Default::default()
    })
    .unwrap();
    for _ in 0..1_200 {
        let cls = (next_u64(&mut rng) & 1) as usize;
        let v = next_norm(&mut rng) + if cls == 1 { 0.53 } else { 0.0 };
        tied.step(&[v, v], &[Some(cls as f64)], 1.0, 1.0);
    }
    assert_eq!(
        tied.n_leaves(),
        1,
        "two identical informative features with tau=0 must still wait"
    );
}

/// STC-01: loading a schema <= 73 `merit_preprune = true` classifier restores
/// all four `2.1.0` split rules together (Hoeffding test, tie-arm bypass, Gini
/// range 1.0, unclipped cuts and unclipped observers) and preserves them across
/// save/load round-trips, while fresh schema-74 trees keep the new rules.
#[test]
fn stc01_schema_72_restore_pins_all_four_v210_split_rules_consistently() {
    let mut fresh = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 2,
        grace_period: 50.0,
        delta: 1e-7,
        tau: 0.05,
        split_criterion: SplitCriterion::Gini,
        ..Default::default()
    })
    .unwrap();
    assert!(!fresh.is_legacy_v210_split_rules());

    let mut rng = 5501u64;
    for i in 0..40 {
        let c = i % 2;
        let x = [next_norm(&mut rng), next_norm(&mut rng)];
        fresh.step(&x, &[Some(c as f64)], 1.0, 1.0);
    }

    // Stamp the saved state as schema 72 (v2.1.0) and restore.
    let mut st = fresh.state();
    st.schema_version = 72;
    let mut legacy = HoeffdingTreeClassifier::restore(&st).unwrap();
    assert!(legacy.is_legacy_v210_split_rules());
    assert_eq!(legacy.cfg().split_test, SplitTest::Hoeffding);

    // Round-tripping the restored legacy state at schema 74 keeps the pin.
    let resaved = legacy.state();
    assert_eq!(resaved.schema_version, crate::SCHEMA_VERSION);
    let legacy_rt = HoeffdingTreeClassifier::restore(&resaved).unwrap();
    assert!(legacy_rt.is_legacy_v210_split_rules());
    assert_eq!(legacy_rt.cfg().split_test, SplitTest::Hoeffding);

    // Fresh schema-74 tree round-trips with the pin OFF.
    let fresh_rt = HoeffdingTreeClassifier::restore(&fresh.state()).unwrap();
    assert!(!fresh_rt.is_legacy_v210_split_rules());

    // 1. Observer clipping is OFF under the 2.1.0 pin (outlier 200.0 is kept raw),
    //    while fresh schema-74 clips it.
    fresh.step(&[200.0, 0.0], &[Some(0.0)], 1.0, 1.0);
    legacy.step(&[200.0, 0.0], &[Some(0.0)], 1.0, 1.0);
    let fresh_max = fresh.leaves[0].obs.as_deref().unwrap()[0].max;
    let legacy_max = legacy.leaves[0].obs.as_deref().unwrap()[0].max;
    assert!(
        fresh_max < 25.0,
        "fresh tree should clip 200.0, got {fresh_max}"
    );
    assert_eq!(
        legacy_max, 200.0,
        "legacy 2.1.0 tree must keep raw max 200.0"
    );

    // 2. Tie-arm bypass on pure noise with 2 features: legacy 2.1.0 splits once
    //    eps < tau (~3,300 rows under Gini range 1.0), whereas fresh schema-74
    //    never splits pure noise.
    let mut noise_fresh = HoeffdingTreeClassifier::new(HoeffdingTreeClassifierCfg {
        n_features: 2,
        n_classes: 2,
        grace_period: 200.0,
        delta: 1e-7,
        tau: 0.05,
        split_criterion: SplitCriterion::Gini,
        ..Default::default()
    })
    .unwrap();
    let mut st_n = noise_fresh.state();
    st_n.schema_version = 72;
    let mut noise_legacy = HoeffdingTreeClassifier::restore(&st_n).unwrap();
    let mut rng2 = 5502u64;
    for _ in 0..4_500 {
        let c = (next_u64(&mut rng2) & 1) as f64;
        let x = [next_norm(&mut rng2), next_norm(&mut rng2)];
        noise_fresh.step(&x, &[Some(c)], 1.0, 1.0);
        noise_legacy.step(&x, &[Some(c)], 1.0, 1.0);
    }
    assert_eq!(
        noise_fresh.n_leaves(),
        1,
        "fresh schema-74 tree must not split pure noise"
    );
    assert!(
        noise_legacy.n_leaves() > 1,
        "legacy 2.1.0 restored tree must retain 2.1.0 tie-arm split behavior"
    );
}
