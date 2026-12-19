//! Core state fixture cases for adaptive model rules (`amrules`, PLAN 620):
//! adaptive consequents with drift detectors and the anomaly filter, each
//! target its own rule set; the mean consequent, unordered, with neither
//! detector nor filter, a fixed bin width and a rule cap; the ridge model
//! under a state cap the rules reach. Kept apart from `cases/mod.rs` to
//! hold that file under the repository's source-size cap.

use super::*;

pub(super) fn cfg() -> AmRulesCfg {
    AmRulesCfg {
        n_features: K,
        n_targets: 2,
        n_min: 25.0,
        delta: 1e-2,
        m_min: 10.0,
        max_slots: 8,
        min_weight: 2.0,
        ..Default::default()
    }
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        // Adaptive consequents, a drift detector and the anomaly filter on
        // every rule, bins sized by each feature's spread.
        case!(
            "amrules",
            "AmRules",
            AmRules,
            AmRules::new(cfg()).unwrap(),
            K,
            Targets::Linear(2),
            1000
        ),
        // The mean consequent, every matching rule averaged, no detector
        // and no filter, a fixed bin width and at most three rules.
        case!(
            "amrules_mean_unordered",
            "AmRules",
            AmRules,
            AmRules::new(AmRulesCfg {
                pred_type: RegLeafPrediction::Mean,
                ordered_rule_set: false,
                adwin_delta: None,
                anomaly_threshold: None,
                radius: Some(0.25),
                max_rules: Some(3),
                emit_n_dropped: true,
                ..cfg()
            })
            .unwrap(),
            K,
            Targets::Linear(2),
            1000
        ),
        // The ridge model under a cap the rules reach: rules without bins.
        case!(
            "amrules_ridge_capped",
            "AmRules",
            AmRules,
            {
                let cfg = AmRulesCfg {
                    pred_type: RegLeafPrediction::Model,
                    pred_model: LeafLinearCfg {
                        kind: LeafLinearKind::Ridge,
                        ..LeafLinearCfg::default()
                    },
                    ..cfg()
                };
                let cap = cfg.min_state_bytes() + 16_000;
                AmRules::new(AmRulesCfg {
                    max_state_bytes: Some(cap),
                    ..cfg
                })
                .unwrap()
            },
            K,
            Targets::Linear(2),
            1000
        ),
    ]
}
