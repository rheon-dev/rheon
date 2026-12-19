use super::qo::{
    QoAdaptive, QoObserver, QoSlot, pow2_ceil, pow2_floor, pow2_nearest, safe_radius_floor,
    slots_x_scale,
};
use super::*;
use crate::amrules::{AmRules, AmRulesCfg};
use crate::arf::{ArfMaxFeatures, ArfRegressor, ArfRegressorCfg};
use crate::hat::{HatRegressor, HatRegressorCfg};
use crate::sgt::{SgtClassifier, SgtClassifierCfg, SgtRegressor, SgtRegressorCfg};

fn obs_radius(obs: &QoObserver) -> f64 {
    obs.adaptive.map_or(0.0, |a| a.radius)
}

struct SplitMix(u64);

impl SplitMix {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn next_signed(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }
}

#[test]
fn pow2_helpers_scale_exactly_under_powers_of_two() {
    let vals = [
        1e-200,
        1e-100,
        1e-12,
        0.123_456_789,
        1.0,
        std::f64::consts::SQRT_2 - 1e-7,
        std::f64::consts::SQRT_2 + 1e-7,
        2.0,
        3.5,
        1e12,
        1e100,
        1e200,
    ];
    let scales = [
        2.0_f64.powi(-14),
        2.0_f64.powi(-7),
        2.0_f64.powi(7),
        2.0_f64.powi(14),
    ];
    for &v in &vals {
        let fl = pow2_floor(v);
        let ce = pow2_ceil(v);
        let ne = pow2_nearest(v);
        assert!(fl <= v && v < 2.0 * fl, "pow2_floor({v}) = {fl}");
        assert!(ce >= v && ce <= 2.0 * v, "pow2_ceil({v}) = {ce}");
        assert!(ne == fl || ne == ce, "pow2_nearest({v}) = {ne}");
        for &s in &scales {
            assert_eq!(pow2_floor(s * v).to_bits(), (s * fl).to_bits());
            assert_eq!(pow2_ceil(s * v).to_bits(), (s * ce).to_bits());
            assert_eq!(pow2_nearest(s * v).to_bits(), (s * ne).to_bits());
            assert_eq!(
                safe_radius_floor(s * v).to_bits(),
                (s * safe_radius_floor(v)).to_bits()
            );
        }
    }
    // Subnormal values never panic or return 0/non-finite.
    let sub = f64::MIN_POSITIVE * 0.25;
    assert!(pow2_floor(sub) > 0.0 && pow2_floor(sub) <= sub);
    assert!(pow2_ceil(sub) >= sub && pow2_ceil(sub).is_finite());
    assert!(pow2_nearest(sub) > 0.0 && pow2_nearest(sub).is_finite());
}

#[test]
fn qo_adaptive_provisional_dyadic_freeze_and_child_inheritance() {
    let max_slots = 8;
    // Constant feature stays provisional after freeze and never divides by zero.
    let mut const_obs = QoObserver::new_adaptive_provisional();
    for i in 0..40 {
        const_obs.update_adaptive(5.0, i as f64, 1.0, 1.0, max_slots);
    }
    assert_eq!(const_obs.slots.len(), 1);
    assert!(const_obs.is_provisional());
    assert!(!const_obs.freeze_if_provisional(max_slots));
    assert!(const_obs.is_provisional());
    assert_eq!(obs_radius(&const_obs), 0.0);
    assert_eq!(const_obs.child_radius(max_slots), 0.0);
    // Late variation switches out of constant cleanly on next freeze.
    const_obs.update_adaptive(5.001, 10.0, 1.0, 1.0, max_slots);
    assert_eq!(const_obs.slots.len(), 2);
    assert!(const_obs.freeze_if_provisional(max_slots));
    assert!(!const_obs.is_provisional());
    assert!(obs_radius(&const_obs) > 0.0);

    // Overflow beyond max_slots in provisional phase triggers dyadic coarsening.
    let mut obs = QoObserver::new_adaptive_provisional();
    let mut obs_scaled = QoObserver::new_adaptive_provisional();
    let scale = 2.0_f64.powi(-14);
    let mut rng = SplitMix::new(42);
    for _ in 0..80 {
        let x = rng.next_signed() * 3.0;
        let y = if x > 0.0 { 2.0 } else { -2.0 };
        obs.update_adaptive(x, y, 1.0, 1.0, max_slots);
        obs_scaled.update_adaptive(x * scale, y, 1.0, 1.0, max_slots);
        assert!(obs.slots.len() <= max_slots);
        assert!(obs_scaled.slots.len() <= max_slots);
    }
    assert!(obs.is_provisional());
    assert!(obs_radius(&obs) > 0.0);
    assert_eq!(
        obs_radius(&obs_scaled).to_bits(),
        (obs_radius(&obs) * scale).to_bits()
    );
    assert!(obs.freeze_if_provisional(max_slots));
    assert!(obs_scaled.freeze_if_provisional(max_slots));
    assert!(!obs.is_provisional());
    assert_eq!(
        obs_radius(&obs_scaled).to_bits(),
        (obs_radius(&obs) * scale).to_bits()
    );

    let r_frozen = obs_radius(&obs);
    obs.update_adaptive(1e6, 1.0, 1.0, 1.0, max_slots);
    obs_scaled.update_adaptive(1e6 * scale, 1.0, 1.0, 1.0, max_slots);
    assert_eq!(obs_radius(&obs).to_bits(), r_frozen.to_bits());
    assert_eq!(
        obs_radius(&obs_scaled).to_bits(),
        (r_frozen * scale).to_bits()
    );

    let c1 = obs.best_split(5.0, true).expect("split");
    let c2 = obs_scaled.best_split(5.0, true).expect("split");
    assert_eq!(c1.split_pos, c2.split_pos);
    assert_eq!(c2.threshold.to_bits(), (c1.threshold * scale).to_bits());
    let (rl1, rr1) = obs.child_radii_split(c1.split_pos, max_slots);
    let (rl2, rr2) = obs_scaled.child_radii_split(c2.split_pos, max_slots);
    assert!(rl1 > 0.0 && rr1 > 0.0);
    assert_eq!(rl2.to_bits(), (rl1 * scale).to_bits());
    assert_eq!(rr2.to_bits(), (rr1 * scale).to_bits());

    // Extreme magnitude slots_x_scale never overflows or underflows.
    let s_big = [
        QoSlot {
            idx: 0,
            x_mean: -1e200,
            y_var: TargetVar {
                n: 10.0,
                mean: 0.0,
                s: 0.0,
            },
            w2: 10.0,
        },
        QoSlot {
            idx: 1,
            x_mean: 1e200,
            y_var: TargetVar {
                n: 10.0,
                mean: 1.0,
                s: 0.0,
            },
            w2: 10.0,
        },
    ];
    let scale_big = slots_x_scale(&s_big).expect("big scale");
    assert!(scale_big.is_finite() && (scale_big - 1e200).abs() / 1e200 < 1e-12);
    let s_tiny = [
        QoSlot {
            idx: 0,
            x_mean: -1e-200,
            ..s_big[0]
        },
        QoSlot {
            idx: 1,
            x_mean: 1e-200,
            ..s_big[1]
        },
    ];
    let scale_tiny = slots_x_scale(&s_tiny).expect("tiny scale");
    assert!(scale_tiny.is_finite() && (scale_tiny - 1e-200).abs() / 1e-200 < 1e-12);

    // Mode validation rejects mismatches and corrupted adaptive metadata.
    assert!(obs.is_valid_mode(max_slots, true));
    assert!(!obs.is_valid_mode(max_slots, false));
    let mut bad = obs.clone();
    bad.adaptive = Some(QoAdaptive {
        radius: 0.0,
        provisional: false,
    });
    assert!(!bad.is_valid_mode(max_slots, true));
    bad.adaptive = Some(QoAdaptive {
        radius: -1.0,
        provisional: false,
    });
    assert!(!bad.is_valid_mode(max_slots, true));
    bad.adaptive = Some(QoAdaptive {
        radius: f64::NAN,
        provisional: true,
    });
    assert!(!bad.is_valid_mode(max_slots, true));
}

#[test]
fn hoeffding_tree_regressor_pow2_bit_identical_and_extreme_scales() {
    let mut rng = SplitMix::new(1211);
    let rows: Vec<([f64; 2], f64)> = (0..1200)
        .map(|_| {
            let u0 = rng.next_signed() * 2.0;
            let u1 = rng.next_signed() * 2.0;
            let y = u0.abs() + if u1 > 0.3 { 1.5 } else { -0.5 } + 0.05 * rng.next_signed();
            ([u0, u1], y)
        })
        .collect();

    let run_tree = |sx: [f64; 2], pred_type: RegLeafPrediction| -> (Vec<u64>, usize, f64) {
        let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            n_features: 2,
            n_targets: 1,
            grace_period: 25.0,
            delta: 1e-3,
            max_slots: 16,
            leaf_prediction: pred_type,
            ..Default::default()
        })
        .unwrap();
        let mut bits = Vec::with_capacity(rows.len());
        let mut tail_err = 0.0;
        let mut tail_n = 0usize;
        for (i, &(u, y)) in rows.iter().enumerate() {
            let x = [u[0] * sx[0], u[1] * sx[1]];
            let p = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            bits.push(p.to_bits());
            if i >= 900 {
                tail_err += (y - p).abs();
                tail_n += 1;
            }
        }
        (bits, m.n_leaves(0), tail_err / tail_n as f64)
    };

    // Mean leaves: bit-identical across powers of two (uniform and mixed per feature).
    let (base_bits, base_leaves, base_mae) = run_tree([1.0, 1.0], RegLeafPrediction::Mean);
    assert!(
        base_leaves >= 4,
        "expected splits at unit scale, got {base_leaves}"
    );
    for sx in [
        [2.0_f64.powi(-14), 2.0_f64.powi(-14)],
        [2.0_f64.powi(-7), 2.0_f64.powi(-7)],
        [2.0_f64.powi(7), 2.0_f64.powi(7)],
        [2.0_f64.powi(14), 2.0_f64.powi(14)],
        [2.0_f64.powi(-14), 2.0_f64.powi(14)],
        [2.0_f64.powi(14), 2.0_f64.powi(-14)],
    ] {
        let (bits, leaves, _) = run_tree(sx, RegLeafPrediction::Mean);
        assert_eq!(leaves, base_leaves, "leaf count moved at scale {sx:?}");
        assert_eq!(bits, base_bits, "predictions moved at pow2 scale {sx:?}");
    }

    // Decimal extreme scales split and match unit-scale accuracy closely.
    for sx in [[1e-4, 1e-4], [1e4, 1e4], [1e-4, 1e4]] {
        let (_, leaves, mae) = run_tree(sx, RegLeafPrediction::Mean);
        assert!(leaves >= 4, "failed to split at scale {sx:?}: {leaves}");
        assert!(
            (mae - base_mae).abs() < 0.08,
            "MAE drifted at scale {sx:?}: {mae:.4} vs {base_mae:.4}"
        );
    }

    // Adaptive leaves also split cleanly and match accuracy across extreme scales.
    let (_, a_leaves, a_mae) = run_tree([1.0, 1.0], RegLeafPrediction::Adaptive);
    assert!(a_leaves >= 4);
    for sx in [[2.0_f64.powi(-14), 2.0_f64.powi(14)], [1e-4, 1e4]] {
        let (_, leaves, mae) = run_tree(sx, RegLeafPrediction::Adaptive);
        assert!(leaves >= 4, "adaptive leaves failed to split at {sx:?}");
        assert!(
            (mae - a_mae).abs() < 0.08,
            "adaptive MAE drifted at {sx:?}: {mae:.4} vs {a_mae:.4}"
        );
    }
}

#[test]
fn amrules_arf_hat_sgt_pow2_bit_identical_and_extreme_scales() {
    let mut rng = SplitMix::new(2026_1211);
    let rows: Vec<([f64; 2], f64, usize)> = (0..1000)
        .map(|_| {
            let u0 = rng.next_signed() * 2.0;
            let u1 = rng.next_signed() * 2.0;
            let y = if u0 > 0.0 { 2.0 } else { -2.0 }
                + if u1 > 0.2 { 1.0 } else { -1.0 }
                + 0.05 * rng.next_signed();
            let cls = usize::from(u0 + 0.5 * u1 > 0.0);
            ([u0, u1], y, cls)
        })
        .collect();

    let pow2_scales = [
        [2.0_f64.powi(-14), 2.0_f64.powi(-14)],
        [2.0_f64.powi(14), 2.0_f64.powi(14)],
        [2.0_f64.powi(-14), 2.0_f64.powi(14)],
    ];

    // 1. AMRules (Mean consequent)
    let run_amrules = |sx: [f64; 2]| -> (Vec<u64>, usize) {
        let mut m = AmRules::new(AmRulesCfg {
            n_features: 2,
            n_targets: 1,
            n_min: 30.0,
            delta: 1e-2,
            max_slots: 16,
            pred_type: RegLeafPrediction::Mean,
            adwin_delta: None,
            ..Default::default()
        })
        .unwrap();
        let bits = rows
            .iter()
            .map(|&(u, y, _)| {
                m.step(&[u[0] * sx[0], u[1] * sx[1]], &[Some(y)], 1.0, 1.0)
                    .pred[0]
                    .to_bits()
            })
            .collect();
        (bits, m.n_rules(0).unwrap())
    };
    let (base_bits, base_rules) = run_amrules([1.0, 1.0]);
    assert!(base_rules >= 1, "AMRules should expand at unit scale");
    for sx in pow2_scales {
        let (bits, rules) = run_amrules(sx);
        assert_eq!(rules, base_rules, "AMRules rule count moved at {sx:?}");
        assert_eq!(bits, base_bits, "AMRules predictions moved at {sx:?}");
    }
    assert!(
        run_amrules([1e-4, 1e4]).1 >= 1,
        "AMRules failed at 1e-4/1e4"
    );

    // 2. ArfRegressor (Mean leaves)
    let run_arf = |sx: [f64; 2]| -> (Vec<u64>, usize) {
        let mut m = ArfRegressor::new(ArfRegressorCfg {
            n_features: 2,
            n_targets: 1,
            n_models: 3,
            max_features: ArfMaxFeatures::Count(2),
            grace_period: 25.0,
            delta: 1e-2,
            max_slots: 16,
            leaf_prediction: RegLeafPrediction::Mean,
            seed: 7,
            ..Default::default()
        })
        .unwrap();
        let bits = rows
            .iter()
            .map(|&(u, y, _)| {
                m.step(&[u[0] * sx[0], u[1] * sx[1]], &[Some(y)], 1.0, 1.0)
                    .pred[0]
                    .to_bits()
            })
            .collect();
        (bits, m.total_leaves())
    };
    let (base_bits, base_leaves) = run_arf([1.0, 1.0]);
    assert!(base_leaves > 3, "ArfRegressor should split at unit scale");
    for sx in pow2_scales {
        let (bits, leaves) = run_arf(sx);
        assert_eq!(leaves, base_leaves, "ArfRegressor leaves moved at {sx:?}");
        assert_eq!(bits, base_bits, "ArfRegressor predictions moved at {sx:?}");
    }
    assert!(
        run_arf([1e-4, 1e4]).1 > 3,
        "ArfRegressor failed at 1e-4/1e4"
    );

    // 3. HatRegressor (Mean leaves)
    let run_hat = |sx: [f64; 2]| -> (Vec<u64>, usize) {
        let mut m = HatRegressor::new(HatRegressorCfg {
            n_features: 2,
            n_targets: 1,
            grace_period: 25.0,
            delta: 1e-2,
            max_slots: 16,
            leaf_prediction: RegLeafPrediction::Mean,
            seed: 9,
            ..Default::default()
        })
        .unwrap();
        let bits = rows
            .iter()
            .map(|&(u, y, _)| {
                m.step(&[u[0] * sx[0], u[1] * sx[1]], &[Some(y)], 1.0, 1.0)
                    .pred[0]
                    .to_bits()
            })
            .collect();
        (bits, m.total_leaves())
    };
    let (base_bits, base_leaves) = run_hat([1.0, 1.0]);
    assert!(base_leaves >= 2, "HatRegressor should split at unit scale");
    for sx in pow2_scales {
        let (bits, leaves) = run_hat(sx);
        assert_eq!(leaves, base_leaves, "HatRegressor leaves moved at {sx:?}");
        assert_eq!(bits, base_bits, "HatRegressor predictions moved at {sx:?}");
    }
    assert!(
        run_hat([1e-4, 1e4]).1 >= 2,
        "HatRegressor failed at 1e-4/1e4"
    );

    // 4. SgtRegressor
    let run_sgtr = |sx: [f64; 2]| -> (Vec<u64>, usize) {
        let mut m = SgtRegressor::new(SgtRegressorCfg {
            n_features: 2,
            n_targets: 1,
            grace_period: 25.0,
            delta: 1e-2,
            ..Default::default()
        })
        .unwrap();
        let bits = rows
            .iter()
            .map(|&(u, y, _)| {
                m.step(&[u[0] * sx[0], u[1] * sx[1]], &[Some(y)], 1.0, 1.0)
                    .pred[0]
                    .to_bits()
            })
            .collect();
        (bits, m.total_leaves())
    };
    let (base_bits, base_leaves) = run_sgtr([1.0, 1.0]);
    assert!(base_leaves >= 2, "SgtRegressor should split at unit scale");
    for sx in pow2_scales {
        let (bits, leaves) = run_sgtr(sx);
        assert_eq!(leaves, base_leaves, "SgtRegressor leaves moved at {sx:?}");
        assert_eq!(bits, base_bits, "SgtRegressor predictions moved at {sx:?}");
    }
    assert!(
        run_sgtr([1e-4, 1e4]).1 >= 2,
        "SgtRegressor failed at 1e-4/1e4"
    );

    // 5. SgtClassifier
    let run_sgtc = |sx: [f64; 2]| -> (Vec<u64>, usize) {
        let mut m = SgtClassifier::new(SgtClassifierCfg {
            n_features: 2,
            n_classes: 2,
            grace_period: 25.0,
            delta: 1e-2,
            ..Default::default()
        })
        .unwrap();
        let bits = rows
            .iter()
            .map(|&(u, _, cls)| {
                m.step(&[u[0] * sx[0], u[1] * sx[1]], &[Some(cls as f64)], 1.0, 1.0)
                    .pred[1]
                    .to_bits()
            })
            .collect();
        (bits, m.total_leaves())
    };
    let (base_bits, base_leaves) = run_sgtc([1.0, 1.0]);
    assert!(base_leaves >= 2, "SgtClassifier should split at unit scale");
    for sx in pow2_scales {
        let (bits, leaves) = run_sgtc(sx);
        assert_eq!(leaves, base_leaves, "SgtClassifier leaves moved at {sx:?}");
        assert_eq!(bits, base_bits, "SgtClassifier predictions moved at {sx:?}");
    }
    assert!(
        run_sgtc([1e-4, 1e4]).1 >= 2,
        "SgtClassifier failed at 1e-4/1e4"
    );
}

#[test]
fn spl02_early_gross_outlier_preserves_splitting_and_tail_rmse() {
    // Reproduce lead_trees6.py: y = sin(2 * u0) + 0.1 * e, x0 = 5.0 + u0,
    // with one gross value M = 1000.0 at row 50 (inside the first grace period).
    // Under the quantile-scale adaptive radius the root keeps a bulk-resolution
    // grid and achieves low tail RMSE instead of collapsing into a 1-leaf stump.
    let next_norm = |rng: &mut SplitMix| -> f64 {
        let u1 = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let u2 = rng.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };

    for seed in [701u64, 702, 703] {
        let mut rng = SplitMix::new(seed);
        let n = 20_000usize;
        let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            n_features: 1,
            n_targets: 1,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..Default::default()
        })
        .unwrap();
        let mut sq_err = 0.0;
        let mut tail_n = 0usize;
        for i in 0..n {
            let u0 = next_norm(&mut rng);
            let e = next_norm(&mut rng);
            let y = (2.0 * u0).sin() + 0.1 * e;
            let x0 = if i == 50 { 1000.0 } else { 5.0 + u0 };
            let pred = m.step(&[x0], &[Some(y)], 1.0, 1.0).pred[0];
            if i >= n - 4_000 && pred.is_finite() {
                let r = y - pred;
                sq_err += r * r;
                tail_n += 1;
            }
        }
        let rmse = (sq_err / tail_n as f64).sqrt();
        assert!(
            m.n_leaves(0) >= 10,
            "seed {seed}: expected multi-leaf tree after early outlier, got {} leaves",
            m.n_leaves(0)
        );
        assert!(
            rmse < 0.25,
            "seed {seed}: tail RMSE {rmse:.4} too high (leaves={})",
            m.n_leaves(0)
        );
    }

    // SGT's adaptive observer shares the same quantile-scale rule.
    let mut rng = SplitMix::new(704);
    let mut sgt = SgtRegressor::new(SgtRegressorCfg {
        n_features: 1,
        n_targets: 1,
        grace_period: 50.0,
        delta: 1e-2,
        ..Default::default()
    })
    .unwrap();
    for i in 0..4_000 {
        let u0 = next_norm(&mut rng);
        let y = (2.0 * u0).sin() + 0.1 * next_norm(&mut rng);
        let x0 = if i == 20 { 1000.0 } else { 5.0 + u0 };
        sgt.step(&[x0], &[Some(y)], 1.0, 1.0);
    }
    assert!(
        sgt.total_leaves() >= 3,
        "SgtRegressor should split after early gross outlier, got {} leaves",
        sgt.total_leaves()
    );
}

#[test]
fn spl05_ordinal_levels_within_max_slots_stay_distinct_at_freeze() {
    // SPL-05: 20-level ordinal feature x0 in 0..20 (within max_slots = 32):
    // freezing the exact-points observer must keep all 20 levels in distinct
    // buckets (radius <= 1.0) rather than merging adjacent pairs at ~0.25 sd,
    // preserving exact cuts like 3|4 and power-of-two scale equivariance.
    let mut ob = QoObserver::new_adaptive_provisional();
    for i in 0..200 {
        let x0 = (i % 20) as f64;
        let y = if x0 > 3.5 { 1.0 } else { 0.0 };
        ob.update_adaptive(x0, y, 1.0, 1.0, 32);
    }
    assert_eq!(ob.slots.len(), 20);
    assert!(ob.freeze_if_provisional(32));
    assert_eq!(
        ob.slots.len(),
        20,
        "all 20 ordinal levels must remain distinct after freeze"
    );
    assert!(
        ob.adaptive.unwrap().radius <= 1.0,
        "frozen radius must be <= min_gap (1.0), got {:?}",
        ob.adaptive
    );
    let cand = ob
        .best_split(5.0, true)
        .expect("step at 3.5 must be found exactly");
    assert!(
        cand.threshold > 3.0 && cand.threshold < 4.0,
        "expected cut between 3 and 4, got {}",
        cand.threshold
    );

    // End-to-end tree on y = 1{x0 > 3.5} + 0.1 * e, x0 uniform on 0..20:
    // matches exact fixed radius=0.25 RMSE and stays bit-identical under * 16.0.
    let next_norm = |rng: &mut SplitMix| -> f64 {
        let u1 = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
        let u2 = rng.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };
    let run = |radius: Option<f64>, scale: f64| -> (f64, Vec<u64>) {
        let mut rng = SplitMix::new(8055);
        let mut m = HoeffdingTreeRegressor::new(HoeffdingTreeRegressorCfg {
            n_features: 1,
            n_targets: 1,
            radius,
            leaf_prediction: crate::RegLeafPrediction::Mean,
            ..Default::default()
        })
        .unwrap();
        let mut sq = 0.0;
        let mut cnt = 0usize;
        let mut bits = Vec::with_capacity(2_000);
        for i in 0..2_000 {
            let lvl = (rng.next_u64() % 20) as f64;
            let y = if lvl > 3.5 { 1.0 } else { 0.0 } + 0.1 * next_norm(&mut rng);
            let p = m.step(&[lvl * scale], &[Some(y)], 1.0, 1.0).pred[0];
            bits.push(p.to_bits());
            if i >= 200 && p.is_finite() {
                sq += (y - p) * (y - p);
                cnt += 1;
            }
        }
        ((sq / cnt as f64).sqrt(), bits)
    };
    let (rmse_auto, bits_1) = run(None, 1.0);
    let (rmse_fixed, _) = run(Some(0.25), 1.0);
    let (_, bits_16) = run(None, 16.0);
    assert_eq!(
        bits_1, bits_16,
        "ordinal freeze must stay bit-identical under power-of-two feature scaling"
    );
    assert!(
        rmse_auto <= rmse_fixed + 0.015,
        "adaptive ordinal RMSE {rmse_auto:.4} should match exact-cut fixed RMSE {rmse_fixed:.4}"
    );
}
