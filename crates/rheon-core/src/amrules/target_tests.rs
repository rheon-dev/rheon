//! One target's rule set: what it predicts and scores, what it gives up to
//! its byte budget, and what one row teaches it.

use super::*;

fn lit(feature: u32, threshold: f64, upper_bound: bool) -> RuleLiteral {
    RuleLiteral {
        feature,
        threshold,
        upper_bound,
    }
}

/// A rule under `literals` that has learned `values` on every feature.
fn rule_with(cfg: &AmRulesCfg, literals: Vec<RuleLiteral>, values: &[f64]) -> AmRule {
    let mut rule = AmRule::new(cfg, true, true);
    rule.literals = literals;
    for &v in values {
        rule.learn(&vec![v; cfg.n_features], v, 1.0, cfg);
    }
    rule
}

#[test]
fn a_fresh_target_predicts_nothing_and_scores_nothing() {
    let cfg = AmRulesCfg::default();
    let target = AmRulesTarget::new(&cfg);
    assert_eq!(target.predict(&[1.0], &cfg), None);
    assert_eq!(target.anomaly_score(&[1.0], &cfg), (0.0, 0.0, 0.0));
}

/// Unordered rules report the mean and the sample sd of the covering rules'
/// scores, and the share of the rules that cover the row.
#[test]
fn a_targets_score_is_the_mean_and_sd_over_the_covering_rules() {
    let cfg = AmRulesCfg {
        ordered_rule_set: false,
        ..Default::default()
    };
    let mut target = AmRulesTarget::new(&cfg);
    target.rules = vec![
        rule_with(&cfg, vec![lit(0, 100.0, true)], &[-2.0, 0.0, 2.0]),
        rule_with(&cfg, vec![lit(0, 200.0, true)], &[-4.0, 0.0, 4.0]),
        rule_with(&cfg, vec![lit(0, 500.0, false)], &[-1.0, 1.0]),
    ];
    let x = [10.0];
    let (a, b) = (
        target.rules[0].anomaly_score(&x),
        target.rules[1].anomaly_score(&x),
    );
    assert!(a < b && b < 0.0);
    let (mean, sd, support) = target.anomaly_score(&x, &cfg);
    assert!((mean - (a + b) / 2.0).abs() < 1e-12, "mean {mean}");
    assert!((sd - (b - a) / 2.0_f64.sqrt()).abs() < 1e-12, "sd {sd}");
    assert_eq!(support, 2.0 / 3.0);

    // Ordered: the first covering rule alone, which has no spread.
    let ordered = AmRulesCfg::default();
    assert_eq!(target.anomaly_score(&x, &ordered), (a, 0.0, 1.0 / 3.0));
    // A row no rule covers.
    assert_eq!(target.anomaly_score(&[300.0], &cfg), (0.0, 0.0, 0.0));
}

/// Two rules with active splitters: the first with two literals, the second
/// with one.
fn two_rules(cfg: &AmRulesCfg) -> AmRulesTarget {
    let mut target = AmRulesTarget::new(cfg);
    target.rules = vec![
        rule_with(cfg, vec![lit(0, 1.0, true), lit(0, -1.0, false)], &[0.0]),
        rule_with(cfg, vec![lit(0, 2.0, true)], &[0.0]),
    ];
    target
}

fn active(target: &AmRulesTarget) -> Vec<bool> {
    target.rules.iter().map(|r| r.active_splitter).collect()
}

#[test]
fn a_targets_bytes_are_its_header_and_its_rules() {
    let cfg = AmRulesCfg {
        pred_type: RegLeafPrediction::Mean,
        radius: Some(0.5),
        adwin_delta: None,
        ..Default::default()
    };
    // 40 header bytes, and a default rule of 64 + 32 and one empty observer.
    assert_eq!(AmRulesTarget::new(&cfg).state_bytes(&cfg), 40 + 96 + 2);
}

#[test]
fn a_cap_is_met_by_splitters_first_and_only_where_it_is_passed() {
    let cfg = AmRulesCfg::default();
    let held = two_rules(&cfg).reserved_bytes(&cfg);
    for budget in [held, held + 1000] {
        let mut target = two_rules(&cfg);
        target.enforce_cap(&cfg, budget);
        assert_eq!(active(&target), [true, true], "budget {budget}");
        assert_eq!(target.rules.len(), 2);
    }
    // One byte over: the rule with the most literals stops expanding.
    let mut target = two_rules(&cfg);
    target.enforce_cap(&cfg, held - 1);
    assert_eq!(active(&target), [false, true]);
    assert_eq!(target.rules.len(), 2);

    // With no splitter left to give up, rules go, and only past the cap.
    for r in &mut target.rules {
        r.deactivate_splitter();
    }
    let bare = target.reserved_bytes(&cfg);
    target.enforce_cap(&cfg, bare);
    assert_eq!(target.rules.len(), 2);
    target.enforce_cap(&cfg, bare - 1);
    assert_eq!(target.rules.len(), 1);
}

#[test]
fn room_is_made_only_where_the_extra_bytes_pass_the_budget() {
    let cfg = AmRulesCfg::default();
    let mut bare = two_rules(&cfg);
    for r in &mut bare.rules {
        r.deactivate_splitter();
    }
    let held = bare.reserved_bytes(&cfg);
    assert!(bare.make_room(&cfg, held + 16, 16));
    assert!(!bare.make_room(&cfg, held + 16, 17));

    let mut target = two_rules(&cfg);
    let held = target.reserved_bytes(&cfg);
    assert!(target.make_room(&cfg, held, 16));
    assert_eq!(active(&target), [false, true]);
}

#[test]
fn a_weight_sum_that_would_overflow_stays_where_it_was() {
    let cfg = AmRulesCfg::default();
    let mut target = AmRulesTarget::new(&cfg);
    target.labeled_weight = f64::MAX;
    target.fallback_weight = f64::MAX;
    target.fallback_mean = 1.0;
    target.learn(&[0.0], 5.0, f64::MAX, &cfg, cfg.per_target_budget());
    assert_eq!(target.labeled_weight, f64::MAX);
    assert_eq!(target.fallback_weight, f64::MAX);
    assert_eq!(target.fallback_mean, 1.0);
}

#[test]
fn the_fallback_is_the_weighted_mean_of_the_rows() {
    let cfg = AmRulesCfg::default();
    let mut target = AmRulesTarget::new(&cfg);
    for (y, w) in [(1.0, 1.0), (5.0, 3.0), (-1.0, 4.0)] {
        target.learn(&[0.0], y, w, &cfg, cfg.per_target_budget());
    }
    assert_eq!(target.fallback_weight, 8.0);
    assert_eq!(target.fallback_mean, (1.0 + 15.0 - 4.0) / 8.0);
}

/// The default rule's detector sees the absolute error of the prediction made
/// before the row, and a rise in it restarts the rule and counts one drift.
#[test]
fn the_default_rules_detector_is_fed_the_absolute_error() {
    let cfg = AmRulesCfg {
        n_min: 1e9,
        pred_type: RegLeafPrediction::Mean,
        ..Default::default()
    };
    let mut target = AmRulesTarget::new(&cfg);
    let mut detector = cfg.new_adwin().expect("a detector");
    let mut drifts = 0;
    for i in 0..600 {
        let wiggle = f64::from(i % 7) / 16.0;
        let y = if i < 300 { 5.0 } else { -5.0 } + wiggle;
        if let Some(pred) = target.default_rule.predict(&[0.0], &cfg)
            && error_rose(&mut detector, (y - pred).abs())
        {
            drifts += 1;
            detector = cfg.new_adwin().expect("a detector");
        }
        target.learn(&[0.0], y, 1.0, &cfg, cfg.per_target_budget());
        assert_eq!(target.n_drifts, drifts, "row {i}");
        assert_eq!(
            target.default_rule.drift_detector.as_ref(),
            Some(&detector),
            "row {i}"
        );
    }
    assert!(drifts >= 1, "no drift was ever seen");
}

/// A row scoring exactly at the threshold is learned; only a lower score is
/// skipped.
#[test]
fn a_row_at_the_anomaly_threshold_is_learned() {
    let mut cfg = AmRulesCfg {
        n_min: 1e9,
        m_min: 2.0,
        ..Default::default()
    };
    let mut target = AmRulesTarget::new(&cfg);
    target.rules = vec![rule_with(
        &cfg,
        vec![lit(0, 100.0, true)],
        &[-2.0, 0.0, 2.0],
    )];
    let score = target.rules[0].anomaly_score_with_min(&[9.0], cfg.m_min);
    assert!(score < 0.0);
    for (threshold, skipped) in [(score, 0), (score.next_up(), 1)] {
        cfg.anomaly_threshold = Some(threshold);
        let mut t = target.clone();
        t.learn(&[9.0], 0.0, 1.0, &cfg, cfg.per_target_budget());
        assert_eq!(t.n_anomalies, skipped);
        let learned = 1.0 - skipped as f64;
        assert_eq!(t.rules[0].total_weight, 3.0 + learned);
    }
}

fn expanding_cfg() -> AmRulesCfg {
    AmRulesCfg {
        n_features: 2,
        n_min: 10.0,
        delta: 0.01,
        tau: 0.0,
        radius: Some(0.001),
        pred_type: RegLeafPrediction::Mean,
        adwin_delta: None,
        anomaly_threshold: None,
        ..Default::default()
    }
}

/// Feature 0 from -0.9 to 0.9 with `y` a step at 0; every other feature
/// constant.
fn step_row(cfg: &AmRulesCfg, i: u32) -> (Vec<f64>, f64) {
    let mut x = vec![0.5; cfg.n_features];
    x[0] = -0.9 + 0.2 * f64::from(i);
    let y = if x[0] < 0.0 { -1.0 } else { 1.0 };
    (x, y)
}

/// A rule under `literal` one row short of its expansion, beside a rule with
/// one literal whose targets do not vary, which is first to give up its
/// splitter.
fn about_to_expand(cfg: &AmRulesCfg, literal: RuleLiteral) -> AmRulesTarget {
    let mut target = AmRulesTarget::new(cfg);
    let mut first = rule_with(cfg, vec![literal], &[]);
    for i in 0..9 {
        let (x, y) = step_row(cfg, i);
        first.learn(&x, y, 1.0, cfg);
    }
    target.rules = vec![first, rule_with(cfg, vec![lit(0, -50.0, true)], &[])];
    target
}

fn last_row(cfg: &AmRulesCfg, target: &mut AmRulesTarget, room: u64) {
    let budget = target.reserved_bytes(cfg) + room;
    let (x, y) = step_row(cfg, 9);
    target.learn(&x, y, 1.0, cfg, budget);
}

/// Tightening a literal the rule already has takes no bytes, so no splitter
/// is given up for it.
#[test]
fn a_tightened_literal_needs_no_room() {
    let cfg = expanding_cfg();
    let mut target = about_to_expand(&cfg, lit(0, 10.0, true));
    last_row(&cfg, &mut target, 0);
    assert_eq!(target.rules[0].literals.len(), 1);
    assert!(target.rules[0].literals[0].threshold.abs() < 1e-12);
    assert_eq!(active(&target), [true, true]);
}

/// A new literal takes bytes: where the budget has none to spare, a splitter
/// is given up first, the one ranked before the literal is added.
#[test]
fn a_new_literal_makes_its_room_before_it_is_added() {
    let cfg = expanding_cfg();
    for room in [0, AMRULES_LITERAL_BYTES] {
        let mut target = about_to_expand(&cfg, lit(1, 10.0, true));
        last_row(&cfg, &mut target, room);
        assert_eq!(target.rules[0].literals.len(), 2, "room {room}");
        let want = [true, room > 0];
        assert_eq!(active(&target), want, "room {room}");
    }
}

/// The child's observers start at the radius its side of the cut had.
#[test]
fn an_expanded_rules_observers_are_seeded() {
    let cfg = AmRulesCfg {
        n_features: 1,
        radius: None,
        ..expanding_cfg()
    };
    let mut target = about_to_expand(&cfg, lit(0, 10.0, true));
    last_row(&cfg, &mut target, 0);
    assert!(target.rules[0].literals[0].threshold.abs() < 1e-12);
    assert!(!target.rules[0].splitters[0].is_provisional());
}

#[test]
fn a_spawned_rule_and_the_new_default_are_seeded_and_expanding() {
    let cfg = AmRulesCfg {
        n_features: 1,
        radius: None,
        ..expanding_cfg()
    };
    let mut target = AmRulesTarget::new(&cfg);
    for i in 0..10 {
        let (x, y) = step_row(&cfg, i);
        target.learn(&x, y, 1.0, &cfg, cfg.per_target_budget());
    }
    assert_eq!(target.rules.len(), 1);
    assert!(target.rules[0].active_splitter);
    assert!(!target.rules[0].splitters[0].is_provisional());
    assert!(!target.default_rule.splitters[0].is_provisional());
}

#[test]
fn max_rules_is_the_most_rules_a_target_holds() {
    for (max_rules, want) in [(None, 2), (Some(2), 2), (Some(1), 1)] {
        let cfg = AmRulesCfg {
            n_features: 1,
            max_rules,
            ..expanding_cfg()
        };
        let mut target = AmRulesTarget::new(&cfg);
        for i in 0..10 {
            let (x, y) = step_row(&cfg, i);
            target.learn(&x, y, 1.0, &cfg, cfg.per_target_budget());
        }
        // Rows the first rule does not cover, with a step of their own.
        for i in 0..40 {
            let x = [1.0 + 0.1 * f64::from(i % 10)];
            let y = if i % 10 < 5 { 1.0 } else { 3.0 };
            target.learn(&x, y, 1.0, &cfg, cfg.per_target_budget());
        }
        assert_eq!(target.rules.len(), want, "max_rules {max_rules:?}");
    }
}

#[test]
fn every_damaged_part_of_a_target_makes_it_unsound() {
    let cfg = AmRulesCfg {
        max_rules: Some(1),
        ..Default::default()
    };
    let good = AmRulesTarget::new(&cfg);
    assert!(good.sound(&cfg));
    let damage: [fn(&mut AmRulesTarget); 5] = [
        |t| t.labeled_weight = -1.0,
        |t| t.labeled_weight = f64::INFINITY,
        |t| t.fallback_weight = -1.0,
        |t| t.fallback_weight = f64::INFINITY,
        |t| t.fallback_mean = f64::INFINITY,
    ];
    for (i, hurt) in damage.into_iter().enumerate() {
        let mut bad = good.clone();
        hurt(&mut bad);
        assert!(!bad.sound(&cfg), "damage {i} passed");
    }
    let rule = rule_with(&cfg, vec![lit(0, 0.0, true)], &[1.0]);
    let mut full = good.clone();
    full.rules = vec![rule.clone()];
    assert!(full.sound(&cfg));
    full.rules.push(rule);
    assert!(!full.sound(&cfg));
}
