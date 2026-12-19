//! Direct oracle, accuracy, anomaly-filtering, drift-pruning, and
//! bounded-memory verification for [`AmRules`], including 10-seed streams
//! compared against `river 0.26.1` (`rules.AMRules`).

use proptest::prelude::*;
use rheon_core::{
    AmRules, AmRulesCfg, LeafLinearCfg, LeafLinearKind, OnlineModel, RegLeafPrediction,
    amrules_splitter_reserve,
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
fn amrules_beats_river_on_piecewise_linear_and_abrupt_drift_streams() {
    // S1: Stationary piecewise-linear (4 features, 2000 rows, tail 600..2000, 10 seeds).
    // river 0.26.1 reference: ord=0.5512, unord=0.9036, mean=0.8889.
    let (mut mae_ord, mut mae_ridge, mut mae_unord, mut mae_mean) = (0.0, 0.0, 0.0, 0.0);
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(2000 + seed);
        let mut m_ord = AmRules::new(AmRulesCfg {
            n_features: 4,
            n_targets: 1,
            n_min: 50.0,
            delta: 0.01,
            pred_type: RegLeafPrediction::Adaptive,
            ordered_rule_set: true,
            ..Default::default()
        })
        .unwrap();
        let mut m_ridge = AmRules::new(AmRulesCfg {
            n_features: 4,
            n_targets: 1,
            n_min: 50.0,
            delta: 0.01,
            pred_type: RegLeafPrediction::Adaptive,
            pred_model: LeafLinearCfg {
                kind: LeafLinearKind::Ridge,
                ..Default::default()
            },
            ordered_rule_set: true,
            ..Default::default()
        })
        .unwrap();
        let mut m_uno = AmRules::new(AmRulesCfg {
            n_features: 4,
            n_targets: 1,
            n_min: 50.0,
            delta: 0.01,
            pred_type: RegLeafPrediction::Adaptive,
            ordered_rule_set: false,
            ..Default::default()
        })
        .unwrap();
        let mut m_mn = AmRules::new(AmRulesCfg {
            n_features: 4,
            n_targets: 1,
            n_min: 50.0,
            delta: 0.01,
            pred_type: RegLeafPrediction::Mean,
            ordered_rule_set: true,
            ..Default::default()
        })
        .unwrap();
        let (mut e1, mut e2, mut e3, mut e4, mut n) = (0.0, 0.0, 0.0, 0.0, 0usize);
        for i in 0..2000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let y = if x[0] > 0.0 {
                2.0 * x[1] - x[2] + 1.5
            } else {
                -1.5 * x[1] + 0.5 * x[2] - 1.5
            } + 0.1 * (rng.next_u01() - 0.5);
            let p1 = m_ord.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let p2 = m_ridge.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let p3 = m_uno.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let p4 = m_mn.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 600 {
                e1 += (y - p1).abs();
                e2 += (y - p2).abs();
                e3 += (y - p3).abs();
                e4 += (y - p4).abs();
                n += 1;
            }
        }
        mae_ord += e1 / n as f64;
        mae_ridge += e2 / n as f64;
        mae_unord += e3 / n as f64;
        mae_mean += e4 / n as f64;
    }
    mae_ord /= 10.0;
    mae_ridge /= 10.0;
    mae_unord /= 10.0;
    mae_mean /= 10.0;
    eprintln!(
        "rheon-core AMRules S1 piecewise-linear: ord(Perceptron)={mae_ord:.4}, \
         ord(Ridge)={mae_ridge:.4}, unord={mae_unord:.4}, mean={mae_mean:.4}"
    );
    assert!(
        mae_ord <= 0.450,
        "ordered Perceptron AMRules MAE {mae_ord:.4} should beat river (0.5512)"
    );
    assert!(
        mae_ridge <= 0.350,
        "ordered Ridge AMRules MAE {mae_ridge:.4} should strongly beat river (0.5512)"
    );
    assert!(
        mae_unord <= 0.650,
        "unordered AMRules MAE {mae_unord:.4} should beat river (0.9036)"
    );
    assert!(
        mae_mean <= 0.900,
        "mean AMRules MAE {mae_mean:.4} above river band (0.8889)"
    );

    // S2: Abrupt concept drift at row 1500 (3000 rows, tail 1900..3000, 10 seeds).
    // river 0.26.1 reference: MAE = 0.7347, drifts = 33.
    let mut mae_drift = 0.0;
    let mut mae_nodrift = 0.0;
    let mut total_drifts = 0u64;
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(3000 + seed);
        let mut m_adwin = AmRules::new(AmRulesCfg {
            n_features: 3,
            n_targets: 1,
            n_min: 50.0,
            delta: 0.01,
            pred_type: RegLeafPrediction::Adaptive,
            pred_model: LeafLinearCfg {
                kind: LeafLinearKind::Ridge,
                ..Default::default()
            },
            adwin_delta: Some(0.002),
            ordered_rule_set: true,
            ..Default::default()
        })
        .unwrap();
        let mut m_static = AmRules::new(AmRulesCfg {
            n_features: 3,
            n_targets: 1,
            n_min: 50.0,
            delta: 0.01,
            pred_type: RegLeafPrediction::Adaptive,
            pred_model: LeafLinearCfg {
                kind: LeafLinearKind::Ridge,
                ..Default::default()
            },
            adwin_delta: None,
            ordered_rule_set: true,
            ..Default::default()
        })
        .unwrap();
        let (mut ea, mut es, mut n) = (0.0, 0.0, 0usize);
        for i in 0..3000 {
            let x = [
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
                rng.next_u01() * 2.0 - 1.0,
            ];
            let base = if x[0] > 0.0 {
                2.0 * x[1] + 2.0
            } else {
                -2.0 * x[1] - 2.0
            };
            let y = if i >= 1500 { -base } else { base } + 0.1 * (rng.next_u01() - 0.5);
            let pa = m_adwin.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            let ps = m_static.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
            if i >= 1900 {
                ea += (y - pa).abs();
                es += (y - ps).abs();
                n += 1;
            }
        }
        mae_drift += ea / n as f64;
        mae_nodrift += es / n as f64;
        total_drifts += m_adwin.n_drifts_detected();
    }
    mae_drift /= 10.0;
    mae_nodrift /= 10.0;
    eprintln!(
        "rheon-core AMRules S2 abrupt drift: ADWIN MAE={mae_drift:.4} (drifts={total_drifts}), \
         static MAE={mae_nodrift:.4}"
    );
    assert!(
        mae_drift <= 0.715,
        "ADWIN AMRules drift MAE {mae_drift:.4} should beat river (0.7347)"
    );
    assert!(
        mae_drift < mae_nodrift,
        "ADWIN drift pruning ({mae_drift:.4}) must beat no-drift ({mae_nodrift:.4})"
    );
    assert!(total_drifts >= 5, "expected rule drift prunings");
}

#[test]
fn amrules_anomaly_filtering_protects_consequents_from_feature_target_spikes() {
    let mut rng = SplitMix64::new(620_007);
    let base_cfg = |anomaly_threshold: Option<f64>| AmRulesCfg {
        n_features: 3,
        n_targets: 1,
        n_min: 100.0,
        delta: 1e-4,
        pred_type: RegLeafPrediction::Model,
        pred_model: LeafLinearCfg {
            kind: LeafLinearKind::Ridge,
            ridge: 0.01,
            ..Default::default()
        },
        anomaly_threshold,
        m_min: 30.0,
        adwin_delta: None,
        ..Default::default()
    };
    let mut guarded = AmRules::new(base_cfg(Some(-0.75))).unwrap();
    let mut unguarded = AmRules::new(base_cfg(None)).unwrap();
    let mut clean_ref = AmRules::new(base_cfg(Some(-0.75))).unwrap();

    // Continuous piecewise-linear V-function in x[0] (clean linear consequents
    // on each side, no artificial jump cliff), then inject extreme corrupted
    // (x[2], y) spikes on rows covered by established rules.
    let (mut eg, mut eu, mut ec, mut n, mut n_spikes) = (0.0, 0.0, 0.0, 0usize, 0usize);
    for i in 0..1500 {
        let x_clean = [
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
        ];
        let mut x = x_clean;
        let clean_y = if x[0] > 0.0 {
            4.0 * x[0] + x[1]
        } else {
            -4.0 * x[0] - x[1]
        };
        let covered = guarded
            .anomaly_score(0, &x)
            .is_some_and(|(_, _, sup)| sup > 0.0);
        let is_spike = i >= 500 && i % 20 == 0 && covered;
        let y = if is_spike {
            n_spikes += 1;
            x[2] = 30.0;
            -500.0
        } else {
            clean_y
        };
        let pg = guarded.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        let pu = unguarded.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        let pc = clean_ref.step(&x_clean, &[Some(clean_y)], 1.0, 1.0).pred[0];
        if i >= 700 && !is_spike && covered {
            eg += (clean_y - pg).abs();
            eu += (clean_y - pu).abs();
            ec += (clean_y - pc).abs();
            n += 1;
        }
    }
    eg /= n as f64;
    eu /= n as f64;
    ec /= n as f64;
    eprintln!(
        "rheon-core AMRules anomaly test: clean_ref MAE={ec:.4} (skipped={}), guarded MAE={eg:.4} (rules={}, spikes={n_spikes}, skipped={}), unguarded MAE={eu:.4} (rules={})",
        clean_ref.n_anomalies_skipped(),
        guarded.n_rules(0).unwrap(),
        guarded.n_anomalies_skipped(),
        unguarded.n_rules(0).unwrap()
    );
    assert!(n_spikes >= 20 && guarded.n_anomalies_skipped() >= n_spikes as u64);
    assert!(
        eg <= ec + 0.05 && ec < 0.25 && eg < 0.25 && eg < eu * 0.15,
        "anomaly-guarded MAE ({eg:.4}) should match clean_ref ({ec:.4}) and crush unguarded ({eu:.4})"
    );
}

#[test]
fn amrules_validation_and_tight_memory_cap_and_shrink() {
    assert!(
        AmRules::new(AmRulesCfg {
            n_features: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            n_targets: 0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            n_min: 0.0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            delta: 0.0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            tau: -0.1,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            min_samples_split: 0.5,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            radius: Some(0.0),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            max_slots: 1,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            adwin_delta: Some(1.0),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            adwin_max_width: 8,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            anomaly_threshold: Some(f64::NAN),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            m_min: -1.0,
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            max_rules: Some(0),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        AmRules::new(AmRulesCfg {
            max_state_bytes: Some(100),
            ..Default::default()
        })
        .is_err()
    );

    let mut cfg = AmRulesCfg {
        n_features: 4,
        n_targets: 1,
        n_min: 25.0,
        delta: 0.05,
        max_slots: 16,
        max_rules: Some(5),
        ..Default::default()
    };
    let cap = cfg.min_state_bytes() + amrules_splitter_reserve(4, 16) + 8192;
    cfg.max_state_bytes = Some(cap);
    let mut m = AmRules::new(cfg).unwrap();
    let mut rng = SplitMix64::new(620_999);
    for _ in 0..800 {
        let x = [
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
            rng.next_u01() * 2.0 - 1.0,
        ];
        let y = if x[0] > 0.0 {
            3.0 * x[1] + 2.0
        } else {
            -2.0 * x[2] - 2.0
        };
        m.step(&x, &[Some(y)], 1.0, 1.0);
        assert!(m.state_bytes() <= m.reserved_bytes());
        assert!(m.reserved_bytes() <= cap);
        assert!(m.n_rules(0).unwrap() <= 5);
        assert!(m.sound());
    }
    assert!(m.total_rules() > 0);
    // Shrink cap dynamically to minimum: must reclaim splitters/rules cleanly.
    let min_cap = m.cfg().min_state_bytes();
    m.try_set_state_cap(Some(min_cap)).unwrap();
    assert!(m.reserved_bytes() <= min_cap);
    assert!(m.sound());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn proptest_amrules_contracts(
        k in 1usize..=4,
        t in 1usize..=2,
        ordered in any::<bool>(),
        ridge in any::<bool>(),
        rows in prop::collection::vec((prop::collection::vec(-5.0f64..5.0, 4), prop::collection::vec(-20.0f64..20.0, 2), 0.0f64..3.0), 15..70),
    ) {
        let cfg = AmRulesCfg {
            n_features: k,
            n_targets: t,
            n_min: 20.0,
            delta: 0.05,
            pred_model: LeafLinearCfg {
                kind: if ridge { LeafLinearKind::Ridge } else { LeafLinearKind::Perceptron },
                ..Default::default()
            },
            max_slots: 16,
            ordered_rule_set: ordered,
            ..Default::default()
        };
        let mut m = AmRules::new(cfg).unwrap();
        for (xv, yv, w) in rows {
            let x = &xv[..k];
            let y: Vec<Option<f64>> = yv[..t].iter().copied().map(Some).collect();
            let p = m.predict(x, 1.0);
            let s = m.step(x, &y, 1.0, w);
            prop_assert_eq!(p.n_eff.to_bits(), s.n_eff.to_bits());
            for (a, b) in p.pred.iter().zip(&s.pred) {
                prop_assert_eq!(a.to_bits(), b.to_bits());
            }
            prop_assert!(m.state_bytes() <= m.reserved_bytes());
            prop_assert!(m.reserved_bytes() <= m.cfg().cap());
        }
        prop_assert!(m.sound());
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let back = rmp_serde::from_slice::<AmRules>(&bytes)
            .unwrap()
            .validate_restored()
            .unwrap();
        prop_assert_eq!(m, back);
    }
}
