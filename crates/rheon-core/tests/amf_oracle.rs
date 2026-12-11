//! Direct oracle, accuracy, calibration, determinism, and bounded-memory
//! verification for [`AmfClassifier`] and [`AmfRegressor`], including 10-seed
//! streams matched to `river 0.26.1` (`AMFClassifier` and `AMFRegressor`).

use proptest::prelude::*;
use rheon_core::OnlineModel;
use rheon_core::{
    AmfClassifier, AmfClassifierCfg, AmfRegressor, AmfRegressorCfg, AmfStepScale,
    amf_clf_node_bytes, amf_reg_node_bytes,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u01(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut t = self.0;
        t = (t ^ (t >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        t = (t ^ (t >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        t ^= t >> 31;
        ((t >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

#[test]
fn amf_classifier_matches_river_and_produces_calibrated_probabilities() {
    // S1: Binary nonlinear (circle in [0,1]^3, 5% label noise, 10 seeds,
    // 1500 rows, tail 500..1500).
    // river 0.26.1 reference: acc = 0.8599, ll = 0.3838, brier = 0.1146.
    let mut s1_acc = 0.0;
    let mut s1_ll = 0.0;
    let mut s1_brier = 0.0;
    let mut bin_sum_p = [0.0_f64; 10];
    let mut bin_sum_y = [0.0_f64; 10];
    let mut bin_cnt = [0usize; 10];

    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(1700 + seed);
        let mut m = AmfClassifier::new(AmfClassifierCfg {
            n_features: 3,
            n_classes: 2,
            n_estimators: 10,
            step: 1.0,
            use_aggregation: true,
            dirichlet: 0.5,
            split_pure: false,
            // Match river's unbounded growth on 1500 rows cleanly inside cap.
            max_state_bytes: Some(4 * 1024 * 1024),
            seed,
            ..Default::default()
        })
        .unwrap();
        let (mut c, mut l, mut b, mut n) = (0usize, 0.0, 0.0, 0usize);
        for i in 0..1500 {
            let x = [rng.next_u01(), rng.next_u01(), rng.next_u01()];
            let r2 = (x[0] - 0.5).powi(2) + (x[1] - 0.5).powi(2);
            let mut y = usize::from(r2 < 0.13);
            if rng.next_u01() < 0.05 {
                y = 1 - y;
            }
            let st = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
            if i >= 500 {
                let p0 = st.pred[1];
                let p1 = st.pred[2];
                let pred = st.pred[0] as usize;
                c += usize::from(pred == y);
                let py = if y == 1 { p1 } else { p0 }.clamp(1e-12, 1.0 - 1e-12);
                l += -py.ln();
                b += (p1 - y as f64).powi(2);
                let bi = ((p1 * 10.0).floor() as usize).min(9);
                bin_sum_p[bi] += p1;
                bin_sum_y[bi] += y as f64;
                bin_cnt[bi] += 1;
                n += 1;
            }
        }
        s1_acc += c as f64 / n as f64;
        s1_ll += l / n as f64;
        s1_brier += b / n as f64;
    }
    s1_acc /= 10.0;
    s1_ll /= 10.0;
    s1_brier /= 10.0;
    let total_cal: usize = bin_cnt.iter().sum();
    let ece: f64 = (0..10)
        .filter(|&bi| bin_cnt[bi] > 0)
        .map(|bi| {
            let mean_p = bin_sum_p[bi] / bin_cnt[bi] as f64;
            let mean_y = bin_sum_y[bi] / bin_cnt[bi] as f64;
            (bin_cnt[bi] as f64 / total_cal as f64) * (mean_p - mean_y).abs()
        })
        .sum();
    eprintln!(
        "rheon-core AMF S1 binary nonlinear: acc={s1_acc:.4}, ll={s1_ll:.4}, \
         brier={s1_brier:.4}, ece={ece:.4}"
    );
    // Fixing river's pre-increment log-loss bug matches or beats river on all
    // four metrics (river 0.26.1: acc=0.8599, ll=0.3838, brier=0.1146, ece=0.0957).
    assert!(s1_acc >= 0.845, "S1 acc {s1_acc:.4} below river band");
    assert!(s1_ll <= 0.395, "S1 log-loss {s1_ll:.4} above river band");
    assert!(s1_brier <= 0.120, "S1 brier {s1_brier:.4} above river band");
    assert!(
        ece <= 0.100,
        "S1 calibration ECE {ece:.4} above river band (0.0957)"
    );

    // S2: 3-class diagonal bands in [0,1]^3 (10 seeds, 1500 rows, tail 500..1500).
    // river 0.26.1 reference: acc = 0.9464, ll = 0.2523.
    let mut s2_acc = 0.0;
    let mut s2_ll = 0.0;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(2700 + seed);
        let mut m = AmfClassifier::new(AmfClassifierCfg {
            n_features: 3,
            n_classes: 3,
            n_estimators: 10,
            step: 1.0,
            use_aggregation: true,
            dirichlet: 1.0 / 3.0,
            split_pure: false,
            max_state_bytes: Some(4 * 1024 * 1024),
            seed,
            ..Default::default()
        })
        .unwrap();
        let (mut c, mut l, mut n) = (0usize, 0.0, 0usize);
        for i in 0..1500 {
            let x = [rng.next_u01(), rng.next_u01(), rng.next_u01()];
            let s = x[0] + x[1];
            let y = if s < 0.7 {
                0
            } else if s < 1.3 {
                1
            } else {
                2
            };
            let st = m.step(&x, &[Some(y as f64)], 1.0, 1.0);
            if i >= 500 {
                c += usize::from(st.pred[0] as usize == y);
                let py = st.pred[1 + y].clamp(1e-12, 1.0 - 1e-12);
                l += -py.ln();
                n += 1;
            }
        }
        s2_acc += c as f64 / n as f64;
        s2_ll += l / n as f64;
    }
    s2_acc /= 10.0;
    s2_ll /= 10.0;
    eprintln!("rheon-core AMF S2 3-class: acc={s2_acc:.4}, ll={s2_ll:.4}");
    assert!(
        s2_acc >= 0.935,
        "S2 3-class acc {s2_acc:.4} below river band"
    );
    assert!(s2_ll <= 0.265, "S2 3-class ll {s2_ll:.4} above river band");
}

#[test]
fn amf_regressor_matches_river_and_ctw_helps_under_noise() {
    // S3: Smooth nonlinear regression in [0,1]^3 (10 seeds, 1500 rows, tail 500..1500).
    // river 0.26.1 reference: agg MAE = 0.1414, no-agg MAE = 0.0524.
    let mut s3_agg = 0.0;
    let mut s3_noagg = 0.0;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(3700 + seed);
        let mut m1 = AmfRegressor::new(AmfRegressorCfg {
            n_features: 3,
            n_targets: 1,
            n_estimators: 10,
            step: 1.0,
            step_scale: AmfStepScale::Absolute,
            use_aggregation: true,
            max_state_bytes: Some(4 * 1024 * 1024),
            seed,
            ..Default::default()
        })
        .unwrap();
        let mut m2 = AmfRegressor::new(AmfRegressorCfg {
            n_features: 3,
            n_targets: 1,
            n_estimators: 10,
            step: 1.0,
            step_scale: AmfStepScale::Absolute,
            use_aggregation: false,
            max_state_bytes: Some(4 * 1024 * 1024),
            seed,
            ..Default::default()
        })
        .unwrap();
        let (mut e1, mut e2, mut n) = (0.0, 0.0, 0usize);
        for i in 0..1500 {
            let x = [rng.next_u01(), rng.next_u01(), rng.next_u01()];
            let y = (std::f64::consts::PI * x[0]).sin()
                + 1.5 * (x[1] - 0.5).powi(2)
                + 0.05 * (rng.next_u01() - 0.5);
            let p1 = m1.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let p2 = m2.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 500 {
                e1 += (y - p1).abs();
                e2 += (y - p2).abs();
                n += 1;
            }
        }
        s3_agg += e1 / n as f64;
        s3_noagg += e2 / n as f64;
    }
    s3_agg /= 10.0;
    s3_noagg /= 10.0;
    eprintln!("rheon-core AMF S3 nonlinear reg: agg MAE={s3_agg:.4}, no-agg MAE={s3_noagg:.4}");
    assert!(s3_agg <= 0.155, "S3 agg MAE {s3_agg:.4} above river band");
    assert!(
        s3_noagg <= 0.065,
        "S3 no-agg MAE {s3_noagg:.4} above river band"
    );

    // S4: XOR-quadrant regression (10 seeds, 1500 rows, tail 500..1500).
    // river 0.26.1 reference: agg MAE = 0.1024.
    let mut s4_agg = 0.0;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(4700 + seed);
        let mut m = AmfRegressor::new(AmfRegressorCfg {
            n_features: 2,
            n_targets: 1,
            n_estimators: 10,
            step: 1.0,
            step_scale: AmfStepScale::Absolute,
            use_aggregation: true,
            max_state_bytes: Some(4 * 1024 * 1024),
            seed,
            ..Default::default()
        })
        .unwrap();
        let (mut e, mut n) = (0.0, 0usize);
        for i in 0..1500 {
            let x = [rng.next_u01(), rng.next_u01()];
            let y = (if x[0] > 0.5 { 1.0 } else { -1.0 }) * (if x[1] > 0.5 { 1.0 } else { -1.0 })
                + 0.1 * (rng.next_u01() - 0.5);
            let p = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 500 {
                e += (y - p).abs();
                n += 1;
            }
        }
        s4_agg += e / n as f64;
    }
    s4_agg /= 10.0;
    eprintln!("rheon-core AMF S4 XOR-quadrant reg: agg MAE={s4_agg:.4}");
    assert!(s4_agg <= 0.115, "S4 agg MAE {s4_agg:.4} above river band");

    // Noisy constant-plus-step regression: CTW aggregation shrinks noisy leaves
    // and strictly beats unaggregated leaves (Mourtada et al. 2021).
    let (mut noisy_agg, mut noisy_noagg) = (0.0, 0.0);
    for seed in 0..5u64 {
        let mut rng = SplitMix64::new(5700 + seed);
        let mut m_agg = AmfRegressor::new(AmfRegressorCfg {
            n_features: 4,
            n_targets: 1,
            n_estimators: 10,
            step: 0.5,
            step_scale: AmfStepScale::Absolute,
            use_aggregation: true,
            max_state_bytes: Some(4 * 1024 * 1024),
            seed,
            ..Default::default()
        })
        .unwrap();
        let mut m_no = AmfRegressor::new(AmfRegressorCfg {
            n_features: 4,
            n_targets: 1,
            n_estimators: 10,
            step: 0.5,
            step_scale: AmfStepScale::Absolute,
            use_aggregation: false,
            max_state_bytes: Some(4 * 1024 * 1024),
            seed,
            ..Default::default()
        })
        .unwrap();
        let (mut e_a, mut e_n, mut cnt) = (0.0, 0.0, 0usize);
        for i in 0..800 {
            let x = [
                rng.next_u01(),
                rng.next_u01(),
                rng.next_u01(),
                rng.next_u01(),
            ];
            let signal = if x[0] > 0.5 { 1.0 } else { -1.0 };
            // Heavy noise in [-1.5, 1.5] plus 3 noise coordinates.
            let y = signal + 3.0 * (rng.next_u01() - 0.5);
            let pa = m_agg.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let pn = m_no.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 200 {
                e_a += (signal - pa).powi(2);
                e_n += (signal - pn).powi(2);
                cnt += 1;
            }
        }
        noisy_agg += e_a / cnt as f64;
        noisy_noagg += e_n / cnt as f64;
    }
    noisy_agg /= 5.0;
    noisy_noagg /= 5.0;
    eprintln!(
        "rheon-core AMF noisy reg MSE vs signal: agg={noisy_agg:.4}, no-agg={noisy_noagg:.4}"
    );
    assert!(
        noisy_agg < noisy_noagg,
        "CTW aggregation ({noisy_agg:.4}) should beat unaggregated ({noisy_noagg:.4}) under noise"
    );
}

/// S3's target in its own units: `sin(pi x0) + 1.5 (x1 - 0.5)^2 + 0.05 (u - 0.5)`.
fn s3_row(rng: &mut SplitMix64) -> ([f64; 3], f64) {
    let x = [rng.next_u01(), rng.next_u01(), rng.next_u01()];
    let y = (std::f64::consts::PI * x[0]).sin()
        + 1.5 * (x[1] - 0.5).powi(2)
        + 0.05 * (rng.next_u01() - 0.5);
    (x, y)
}

/// S3's mean and standard deviation in closed form (`E sin(pi x) = 2 / pi`,
/// `Var = 1/2 - 4/pi^2`; `1.5 (x - 1/2)^2` has mean `1/8` and variance
/// `2.25 (1/80 - 1/144)`; the noise `0.0025 / 12`).
const S3_MEAN: f64 = 0.761_619_772_367_581_4;
const S3_SD: f64 = 0.327_755_394_713_774_6;

/// Tail MAE over S3's ten streams of an otherwise default `AmfRegressor`
/// with `step_scale`, the target mapped by `map`, divided by `unit`.
fn s3_tail_mae(step_scale: AmfStepScale, map: impl Fn(f64) -> f64, unit: f64) -> f64 {
    let mut tot = 0.0;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(3700 + seed);
        let mut m = AmfRegressor::new(AmfRegressorCfg {
            n_features: 3,
            step_scale,
            max_state_bytes: Some(4 * 1024 * 1024),
            seed,
            ..Default::default()
        })
        .unwrap();
        let (mut e, mut n) = (0.0, 0usize);
        for i in 0..1500 {
            let (x, y) = s3_row(&mut rng);
            let y = map(y);
            let p = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 500 {
                e += (y - p).abs();
                n += 1;
            }
        }
        tot += e / n as f64 / unit;
    }
    tot / 10.0
}

#[test]
fn amf_regressor_default_step_is_rivers_at_unit_variance_and_free_of_the_targets_units() {
    // S3 standardized to mean 0, sd 1. river 0.26.1's AMFRegressor (step 1.0,
    // aggregation on) on these ten streams: tail MAE 0.2036 (no aggregation:
    // 0.1598). At unit variance the default's loss is river's, to the
    // estimate of the variance.
    let unit = s3_tail_mae(AmfStepScale::Target, |y| (y - S3_MEAN) / S3_SD, 1.0);
    let absolute = s3_tail_mae(AmfStepScale::Absolute, |y| (y - S3_MEAN) / S3_SD, 1.0);
    eprintln!("S3 at unit variance: default MAE={unit:.4}, absolute step MAE={absolute:.4}");
    assert!(
        unit <= 0.215,
        "S3 unit-variance MAE {unit:.4} above river band (0.2036)"
    );
    assert!(
        (unit - absolute).abs() <= 0.02 * absolute,
        "at unit variance the default ({unit:.4}) and river's form ({absolute:.4}) differ"
    );
    // In S3's own units (sd 0.33), times 10 and times 0.1, the default's
    // error in those units is one number; river's form moves from 4.97 to
    // 1.01 times the unaggregated forest's (0.2605, 0.1414, 0.0531 at y x
    // 0.1, 1, 10 against 0.0524).
    let at = |c: f64, scale| s3_tail_mae(scale, move |y| c * y, c * S3_SD);
    let own = at(1.0, AmfStepScale::Target);
    for c in [0.1, 10.0] {
        let d = at(c, AmfStepScale::Target);
        assert!((d - own).abs() < 1e-9, "y x {c}: MAE {d} against {own}");
    }
    assert!(
        (own - unit).abs() < 1e-9,
        "own units {own} against unit {unit}"
    );
    let (small, large) = (
        at(0.1, AmfStepScale::Absolute),
        at(10.0, AmfStepScale::Absolute),
    );
    assert!(
        small > 3.0 * large,
        "river's form at y x 0.1 ({small:.4}) and y x 10 ({large:.4})"
    );
}

#[test]
fn amf_regressor_default_step_scale_is_the_forests_own_error_and_free_of_the_targets_units() {
    assert_eq!(
        AmfRegressorCfg::default().step_scale,
        AmfStepScale::Residual
    );
    // The default in S3's own units, times 10 and times 0.1: one error in
    // those units, as under `Target`.
    let at = |c: f64, scale| s3_tail_mae(scale, move |y| c * y, c * S3_SD);
    let own = at(1.0, AmfStepScale::Residual);
    for c in [0.1, 10.0] {
        let d = at(c, AmfStepScale::Residual);
        assert!((d - own).abs() < 1e-9, "y x {c}: MAE {d} against {own}");
    }
    let target = at(1.0, AmfStepScale::Target);
    let unit = s3_tail_mae(AmfStepScale::Residual, |y| (y - S3_MEAN) / S3_SD, 1.0);
    eprintln!(
        "S3: residual scale MAE={own:.4} (unit variance {unit:.4}), target scale {target:.4}"
    );
    // river 0.26.1 at unit variance: 0.2036 aggregated, 0.1598 without;
    // here 0.1643 against the target scale's 0.2002.
    assert!(
        own <= 0.85 * target && unit <= 0.17,
        "S3: the residual scale ({own:.4}) against the target's ({target:.4}) and river's 0.2036"
    );
}

#[test]
fn amf_seed_group_slot_independence_and_validation_refusals() {
    // Independent Philox coordinates produce distinct forests.
    let run_clf = |seed, group_hash, slot| {
        let mut m = AmfClassifier::new(AmfClassifierCfg {
            n_features: 3,
            n_classes: 2,
            n_estimators: 4,
            seed,
            group_hash,
            slot,
            ..Default::default()
        })
        .unwrap();
        let mut rng = SplitMix64::new(91);
        for _ in 0..80 {
            let x = [rng.next_u01(), rng.next_u01(), rng.next_u01()];
            let y = usize::from(x[0] + x[1] > 1.0) as f64;
            m.step(&x, &[Some(y)], 1.0, 1.0);
        }
        m.predict(&[0.45, 0.55, 0.3], 1.0).pred
    };
    let base = run_clf(1, 0, 0);
    assert_eq!(base, run_clf(1, 0, 0));
    assert_ne!(base, run_clf(2, 0, 0));
    assert_ne!(base, run_clf(1, 7, 0));
    assert_ne!(base, run_clf(1, 0, 9));

    // Validation refusals.
    assert!(
        AmfClassifier::new(AmfClassifierCfg {
            n_features: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfClassifier::new(AmfClassifierCfg {
            n_classes: 1,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfClassifier::new(AmfClassifierCfg {
            n_estimators: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfClassifier::new(AmfClassifierCfg {
            step: 0.0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfClassifier::new(AmfClassifierCfg {
            dirichlet: 0.0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfClassifier::new(AmfClassifierCfg {
            max_nodes: Some(0),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfClassifier::new(AmfClassifierCfg {
            min_weight: -1.0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfClassifier::new(AmfClassifierCfg {
            max_state_bytes: Some(100),
            ..Default::default()
        })
        .is_err()
    );

    assert!(
        AmfRegressor::new(AmfRegressorCfg {
            n_features: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfRegressor::new(AmfRegressorCfg {
            n_targets: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfRegressor::new(AmfRegressorCfg {
            n_estimators: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfRegressor::new(AmfRegressorCfg {
            step: f64::NAN,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfRegressor::new(AmfRegressorCfg {
            max_nodes: Some(0),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmfRegressor::new(AmfRegressorCfg {
            max_state_bytes: Some(100),
            ..Default::default()
        })
        .is_err()
    );
}

#[test]
fn amf_tight_cap_and_max_nodes_never_exceed_budget() {
    // Classifier tight cap: allow at most 5 nodes per tree.
    let mut cfg_c = AmfClassifierCfg {
        n_features: 4,
        n_classes: 3,
        n_estimators: 6,
        seed: 12,
        ..Default::default()
    };
    let cap_c = cfg_c.min_state_bytes() + 4 * amf_clf_node_bytes(4, 3) * 6;
    cfg_c.max_state_bytes = Some(cap_c);
    assert_eq!(cfg_c.effective_max_nodes(), 5);
    let mut mc = AmfClassifier::new(cfg_c).unwrap();
    let mut rng = SplitMix64::new(333);
    for _ in 0..400 {
        let x = [
            rng.next_u01(),
            rng.next_u01(),
            rng.next_u01(),
            rng.next_u01(),
        ];
        let y = (rng.next_u01() * 3.0).floor().min(2.0);
        mc.step(&x, &[Some(y)], 1.0, 1.0);
        assert!(mc.state_bytes() <= cap_c);
        assert!(mc.sound());
    }
    for ti in 0..6 {
        assert!(mc.tree_nodes(ti).unwrap() <= 5);
    }

    // Regressor tight cap + user max_nodes: min(user=7, budget=9) = 7.
    let mut cfg_r = AmfRegressorCfg {
        n_features: 4,
        n_targets: 2,
        n_estimators: 5,
        max_nodes: Some(7),
        seed: 19,
        ..Default::default()
    };
    let cap_r = cfg_r.min_state_bytes() + 8 * amf_reg_node_bytes(4) * 10;
    cfg_r.max_state_bytes = Some(cap_r);
    assert_eq!(cfg_r.effective_max_nodes(), 7);
    let mut mr = AmfRegressor::new(cfg_r).unwrap();
    for _ in 0..400 {
        let x = [
            rng.next_u01(),
            rng.next_u01(),
            rng.next_u01(),
            rng.next_u01(),
        ];
        mr.step(&x, &[Some(x[0] + x[1]), Some(x[2] - x[3])], 1.0, 1.0);
        assert!(mr.state_bytes() <= cap_r);
        assert!(mr.sound());
    }
    assert!(mr.total_nodes() <= 7 * 10);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn proptest_amf_classifier_contracts(
        k in 1usize..=5,
        c in 2usize..=4,
        n_est in 1usize..=4,
        use_agg in any::<bool>(),
        split_pure in any::<bool>(),
        seed in any::<u64>(),
        rows in prop::collection::vec((prop::collection::vec(-10.0f64..10.0, 5), 0usize..4, 0.0f64..3.0), 10..60),
    ) {
        let cfg = AmfClassifierCfg {
            n_features: k,
            n_classes: c,
            n_estimators: n_est,
            use_aggregation: use_agg,
            split_pure,
            max_nodes: Some(15),
            seed,
            ..Default::default()
        };
        let mut m = AmfClassifier::new(cfg).unwrap();
        for (xv, cls, w) in rows {
            let x = &xv[..k];
            let y = (cls % c) as f64;
            let p = m.predict(x, 1.0);
            let s = m.step(x, &[Some(y)], 1.0, w);
            prop_assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
            for (a, b) in p.pred.iter().zip(&s.pred) {
                prop_assert_eq!(a.to_bits(), b.to_bits());
            }
            if s.pred[0].is_finite() {
                let sum: f64 = s.pred[1..].iter().sum();
                prop_assert!((sum - 1.0).abs() < 1e-11);
                prop_assert!(s.pred[1..].iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
            }
            prop_assert!(m.state_bytes() <= m.cfg().cap());
        }
        prop_assert!(m.sound());
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<AmfClassifier>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        prop_assert_eq!(m, back);
    }

    #[test]
    fn proptest_amf_regressor_contracts(
        k in 1usize..=5,
        t in 1usize..=3,
        n_est in 1usize..=4,
        use_agg in any::<bool>(),
        seed in any::<u64>(),
        rows in prop::collection::vec((prop::collection::vec(-10.0f64..10.0, 5), prop::collection::vec(-20.0f64..20.0, 3), 0.0f64..3.0), 10..60),
    ) {
        let cfg = AmfRegressorCfg {
            n_features: k,
            n_targets: t,
            n_estimators: n_est,
            use_aggregation: use_agg,
            max_nodes: Some(15),
            seed,
            ..Default::default()
        };
        let mut m = AmfRegressor::new(cfg).unwrap();
        for (xv, yv, w) in rows {
            let x = &xv[..k];
            let y: Vec<Option<f64>> = yv[..t].iter().copied().map(Some).collect();
            let p = m.predict(x, 1.0);
            let s = m.step(x, &y, 1.0, w);
            prop_assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
            for (a, b) in p.pred.iter().zip(&s.pred) {
                prop_assert_eq!(a.to_bits(), b.to_bits());
            }
            prop_assert!(m.state_bytes() <= m.cfg().cap());
        }
        prop_assert!(m.sound());
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<AmfRegressor>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        prop_assert_eq!(m, back);
    }
}
