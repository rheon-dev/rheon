//! One rule: its literals, its byte counts, its anomaly score, its
//! soundness check and its expansion decision, each against its definition.

use super::*;

fn lit(feature: u32, threshold: f64, upper_bound: bool) -> RuleLiteral {
    RuleLiteral {
        feature,
        threshold,
        upper_bound,
    }
}

#[test]
fn a_literal_holds_on_its_side_of_the_threshold_and_the_threshold_goes_low() {
    let le = lit(1, 2.0, true);
    assert!(le.matches(&[9.0, 1.0]));
    assert!(le.matches(&[9.0, 2.0]));
    assert!(!le.matches(&[9.0, 2.0_f64.next_up()]));
    let gt = lit(1, 2.0, false);
    assert!(gt.matches(&[0.0, 3.0]));
    assert!(gt.matches(&[0.0, 2.0_f64.next_up()]));
    assert!(!gt.matches(&[0.0, 2.0]));
    assert!(!gt.matches(&[0.0, 1.0]));
}

#[test]
fn a_rule_covers_a_row_only_where_every_literal_holds() {
    let cfg = AmRulesCfg {
        n_features: 2,
        ..Default::default()
    };
    let mut rule = AmRule::new(&cfg, false, false);
    rule.literals = vec![lit(0, 0.0, true), lit(1, 0.0, false)];
    assert!(rule.covers(&[-1.0, 1.0]));
    assert!(!rule.covers(&[1.0, 1.0]));
    assert!(!rule.covers(&[-1.0, -1.0]));
}

#[test]
fn the_default_anomaly_threshold_is_rivers_log_odds_read_as_a_log_probability() {
    // -ln(1 + e^0.75).
    let want = -0.75_f64.exp().ln_1p();
    assert!((DEFAULT_AMRULES_ANOMALY_THRESHOLD - want).abs() < 1e-15);
}

#[test]
fn a_rule_holds_the_packed_bytes_of_its_parts() {
    // 2 header bytes and 48 a slot, a feature.
    assert_eq!(amrules_splitter_reserve(3, 8), 3 * (2 + 48 * 8));
    // 64 fixed, 16 a literal, 32 a feature, and the detector's.
    let lm = LeafLinearCfg::default();
    let mean = RegLeafPrediction::Mean;
    assert_eq!(
        amrules_rule_base_bytes(3, 2, mean, &lm, 5),
        64 + 32 + 96 + 5
    );

    let cfg = AmRulesCfg {
        n_features: 3,
        pred_type: mean,
        radius: Some(0.5),
        adwin_delta: None,
        max_slots: 8,
        ..Default::default()
    };
    assert!(!cfg.uses_adaptive_radius());
    assert_eq!(cfg.splitter_reserve(), 3 * (2 + 48 * 8));
    let mut rule = AmRule::new(&cfg, true, true);
    assert_eq!(rule.base_bytes(&cfg), 160);
    assert_eq!(rule.state_bytes(&cfg), 160 + 3 * 2);
    assert_eq!(rule.reserved_bytes(&cfg), 160 + 3 * (2 + 48 * 8));
    // One row fills one bucket a feature.
    rule.learn(&[1.0, 2.0, 3.0], 1.0, 1.0, &cfg);
    assert_eq!(rule.state_bytes(&cfg), 160 + 3 * (2 + 48));
    assert!(
        AmRulesCfg {
            radius: None,
            ..cfg
        }
        .uses_adaptive_radius()
    );
}

#[test]
fn a_fixed_radius_has_plain_observers_and_an_adaptive_one_takes_a_seed_a_feature() {
    let fixed = AmRulesCfg {
        n_features: 2,
        radius: Some(0.5),
        ..Default::default()
    };
    let plain = vec![QoObserver::default(); 2];
    assert_eq!(AmRule::new_splitters(&fixed, Some(&[0.25, 0.5])), plain);

    let adaptive = AmRulesCfg {
        n_features: 2,
        ..Default::default()
    };
    let waiting = vec![QoObserver::new_adaptive_provisional(); 2];
    assert_eq!(AmRule::new_splitters(&adaptive, None), waiting);
    // A seed list of the wrong length seeds nothing.
    assert_eq!(AmRule::new_splitters(&adaptive, Some(&[0.25])), waiting);
    assert_eq!(
        AmRule::new_splitters(&adaptive, Some(&[0.25, 0.5])),
        vec![
            QoObserver::new_adaptive_seeded(0.25),
            QoObserver::new_adaptive_seeded(0.5)
        ]
    );
}

#[test]
fn a_rule_predicts_nothing_before_a_row_and_its_mean_after() {
    let cfg = AmRulesCfg {
        pred_type: RegLeafPrediction::Mean,
        ..Default::default()
    };
    let mut rule = AmRule::new(&cfg, false, false);
    assert_eq!(rule.predict(&[0.0], &cfg), None);
    rule.learn(&[0.0], 2.0, 1.0, &cfg);
    rule.learn(&[0.0], 4.0, 1.0, &cfg);
    assert_eq!(rule.predict(&[0.0], &cfg), Some(3.0));
}

/// The consequent's error statistics are out-of-sample: the first row has no
/// prediction before it, so it leaves no error behind.
#[test]
fn a_rules_first_row_leaves_no_error_behind() {
    let cfg = AmRulesCfg::default();
    let mut rule = AmRule::new(&cfg, false, false);
    rule.learn(&[1.0], 5.0, 1.0, &cfg);
    assert_eq!(rule.linear.as_ref().unwrap().fmse(), (0.0, 0.0));
    rule.learn(&[2.0], 9.0, 1.0, &cfg);
    assert!(rule.linear.as_ref().unwrap().fmse().0 > 0.0);
}

/// Each feature reads -2, 0, 2: mean 0 and variance 4, exactly.
fn rule_of_variance_four() -> AmRule {
    let cfg = AmRulesCfg {
        n_features: 2,
        ..Default::default()
    };
    let mut rule = AmRule::new(&cfg, false, false);
    for v in [-2.0, 0.0, 2.0] {
        rule.learn(&[v, v], v, 1.0, &cfg);
    }
    rule
}

/// Cantelli's bound `ln(2 v / (v + d²))` at `v = 4`.
fn ln_p(d: f64) -> f64 {
    (8.0 / (4.0 + d * d)).ln()
}

#[test]
fn a_score_is_the_mean_of_cantellis_log_bound_beyond_one_sd() {
    let rule = rule_of_variance_four();
    let close = |got: f64, want: f64| assert!((got - want).abs() < 1e-12, "{got} is not {want}");
    close(
        rule.anomaly_score(&[6.0, 8.0]),
        0.5 * (ln_p(6.0) + ln_p(8.0)),
    );
    // Exactly one sd is within it, and counts in neither the sum nor the
    // divisor.
    close(rule.anomaly_score(&[2.0, 6.0]), ln_p(6.0));
    assert_eq!(rule.anomaly_score(&[2.0, -2.0]), 0.0);
    // A deviation whose square overflows scores -700, and counts.
    close(
        rule.anomaly_score(&[1e200, 6.0]),
        0.5 * (-700.0 + ln_p(6.0)),
    );
    assert_eq!(rule.anomaly_score(&[1e200, 0.0]), -700.0);
}

#[test]
fn a_feature_without_spread_says_nothing_about_a_row() {
    let cfg = AmRulesCfg::default();
    let mut rule = AmRule::new(&cfg, false, false);
    rule.learn(&[5.0], 1.0, 1.0, &cfg);
    rule.learn(&[5.0], 2.0, 1.0, &cfg);
    assert_eq!(rule.anomaly_score(&[9.0]), 0.0);
}

#[test]
fn a_literal_appends_or_tightens_and_never_loosens() {
    let cfg = AmRulesCfg {
        n_features: 2,
        ..Default::default()
    };
    let mut rule = AmRule::new(&cfg, false, false);
    assert!(rule.apply_literal(lit(0, 5.0, true)));
    assert!(rule.apply_literal(lit(0, 3.0, true)));
    assert!(!rule.apply_literal(lit(0, 4.0, true)));
    assert!(!rule.apply_literal(lit(0, 3.0, true)));
    assert_eq!(rule.literals, vec![lit(0, 3.0, true)]);
    // The other direction on the same feature is a second literal.
    assert!(rule.apply_literal(lit(0, 1.0, false)));
    assert!(rule.apply_literal(lit(0, 2.0, false)));
    assert!(!rule.apply_literal(lit(0, 0.0, false)));
    assert!(!rule.apply_literal(lit(0, 2.0, false)));
    assert!(rule.apply_literal(lit(1, 9.0, true)));
    assert_eq!(
        rule.literals,
        vec![lit(0, 3.0, true), lit(0, 2.0, false), lit(1, 9.0, true)]
    );
}

/// A rule's damage, by name.
type Damage = (&'static str, fn(&mut AmRule));

#[test]
fn every_damaged_part_of_a_rule_makes_it_unsound() {
    let cfg = AmRulesCfg {
        n_features: 2,
        ..Default::default()
    };
    assert!(AmRule::new(&cfg, true, true).sound(&cfg, true));

    let mut good = AmRule::new(&cfg, true, true);
    good.literals = vec![lit(1, 0.5, true)];
    for v in [-1.0, 0.0, 1.0] {
        good.learn(&[v, v], v, 1.0, &cfg);
    }
    assert!(good.sound(&cfg, false));

    let damage: [Damage; 20] = [
        ("infinite weight", |r| r.total_weight = f64::INFINITY),
        ("negative weight", |r| {
            r.total_weight = -1.0;
            r.total_w2 = 0.0;
        }),
        ("infinite w2", |r| r.total_w2 = f64::INFINITY),
        ("weight without w2", |r| r.total_w2 = 0.0),
        ("w2 without weight", |r| r.total_weight = 0.0),
        ("infinite mark", |r| r.last_expansion_at = f64::INFINITY),
        ("negative mark", |r| r.last_expansion_at = -1.0),
        ("infinite w2 mark", |r| r.last_expansion_w2 = f64::INFINITY),
        ("negative w2 mark", |r| r.last_expansion_w2 = -1.0),
        ("target spread below 0", |r| r.target_stats.s = -1.0),
        ("a feature short", |r| {
            r.feat_stats.pop();
        }),
        ("a w2 short", |r| {
            r.feat_w2.pop();
        }),
        ("feature spread below 0", |r| r.feat_stats[0].s = -1.0),
        ("infinite feature w2", |r| r.feat_w2[0] = f64::INFINITY),
        ("feature weight without w2", |r| r.feat_w2[0] = 0.0),
        ("feature w2 without weight", |r| {
            r.feat_stats[0] = TargetVar::default();
        }),
        ("a literal past the features", |r| r.literals[0].feature = 2),
        ("a literal at no number", |r| {
            r.literals[0].threshold = f64::INFINITY;
        }),
        ("an observer short", |r| {
            r.splitters.pop();
        }),
        ("an observer of the wrong kind", |r| {
            r.splitters[0] = QoObserver::default();
        }),
    ];
    for (what, hurt) in damage {
        let mut bad = good.clone();
        hurt(&mut bad);
        assert!(!bad.sound(&cfg, false), "{what} passed");
    }
}

/// An expansion is tried once `n_min` of Kish size has arrived since the last
/// attempt, less the schedule's relative slack; at that size exactly it is
/// tried.
#[test]
fn an_attempt_is_due_at_exactly_n_min_less_the_slack() {
    let cfg = AmRulesCfg {
        n_min: 10.0,
        ..Default::default()
    };
    let due = cfg.n_min * KISH_SCHEDULE_SLACK;
    for (size, tried) in [(due, true), (due.next_down(), false)] {
        let mut rule = AmRule::new(&cfg, false, true);
        // With W2 = W the Kish size W²/W2 is W to the bit.
        rule.total_weight = size;
        rule.total_w2 = size;
        assert!(rule.find_expansion_literal(&cfg).is_none());
        let mark = if tried { size } else { 0.0 };
        assert_eq!(rule.last_expansion_at, mark, "size {size}");
        assert_eq!(rule.last_expansion_w2, mark, "size {size}");
    }
}

/// A restored state may hold a mark above the weight it marks: the mark comes
/// back down to it, so the schedule runs from there.
#[test]
fn a_mark_above_the_weight_comes_down_to_it() {
    let cfg = AmRulesCfg::default();
    let mut rule = AmRule::new(&cfg, false, true);
    rule.total_weight = 20.0;
    rule.total_w2 = 30.0;
    rule.last_expansion_at = 50.0;
    rule.last_expansion_w2 = 60.0;
    assert!(rule.find_expansion_literal(&cfg).is_none());
    assert_eq!(
        (rule.last_expansion_at, rule.last_expansion_w2),
        (20.0, 30.0)
    );
}

fn split_cfg(n_features: usize, delta: f64, tau: f64) -> AmRulesCfg {
    AmRulesCfg {
        n_features,
        n_min: 10.0,
        delta,
        tau,
        radius: Some(0.001),
        pred_type: RegLeafPrediction::Mean,
        adwin_delta: None,
        ..Default::default()
    }
}

fn literal_after(cfg: &AmRulesCfg, rows: &[(Vec<f64>, f64)]) -> Option<RuleLiteral> {
    let mut rule = AmRule::new(cfg, false, true);
    for (x, y) in rows {
        rule.learn(x, *y, 1.0, cfg);
    }
    rule.find_expansion_literal(cfg).map(|e| e.literal)
}

/// Ten rows, `x` from -0.9 to 0.9, `y` a step of `±a` at 0.
fn step_rows(a: f64) -> Vec<(Vec<f64>, f64)> {
    (0..10)
        .map(|i| {
            let x = -0.9 + 0.2 * f64::from(i);
            (vec![x], if x < 0.0 { -a } else { a })
        })
        .collect()
}

/// The merit is a share of the variance before the cut, so a clean cut scores
/// 1 whatever the targets' scale.
#[test]
fn a_clean_cut_expands_at_any_target_scale() {
    for a in [0.01, 1.0, 100.0] {
        let got = literal_after(&split_cfg(1, 0.01, 0.0), &step_rows(a)).expect("a clean cut");
        assert_eq!((got.feature, got.upper_bound), (0, true), "a = {a}");
        assert!(got.threshold.abs() < 1e-12, "threshold {}", got.threshold);
    }
}

#[test]
fn a_constant_target_never_expands() {
    let rows: Vec<_> = step_rows(1.0).into_iter().map(|(x, _)| (x, 3.0)).collect();
    assert_eq!(literal_after(&split_cfg(1, 0.01, 1.0), &rows), None);
}

/// The bound is `sqrt(ln(1/delta) / (2 n))`: at `n = 10` and `delta = e^-16`
/// it is 0.894, below a clean cut's gain of 1.
#[test]
fn the_bound_divides_by_twice_the_kish_size() {
    let cfg = split_cfg(1, (-16.0_f64).exp(), 0.0);
    assert!(literal_after(&cfg, &step_rows(1.0)).is_some());
}

/// A `delta` whose bound over 10 rows is exactly 1: `ln(1/delta) = 20`.
fn delta_of_bound_one() -> f64 {
    let mut d = (-20.0_f64).exp();
    for _ in 0..64 {
        d = d.next_down();
    }
    for _ in 0..128 {
        if libm::log(1.0 / d) == 20.0 {
            return d;
        }
        d = d.next_up();
    }
    panic!("no delta has ln(1/delta) == 20");
}

/// Five rows at -1 with `y = -1` and five at +1 with `y = 1`: one cut, whose
/// gain is 1 with no rounding.
fn two_point_rows(n_features: usize) -> Vec<(Vec<f64>, f64)> {
    (0..10)
        .map(|i| {
            let v = if i < 5 { -1.0 } else { 1.0 };
            (vec![v; n_features], v)
        })
        .collect()
}

#[test]
fn a_gain_equal_to_the_bound_does_not_expand() {
    let delta = delta_of_bound_one();
    let rows = two_point_rows(1);
    assert_eq!(literal_after(&split_cfg(1, delta, 0.0), &rows), None);
    // A wider delta narrows the bound below the gain.
    assert!(literal_after(&split_cfg(1, 2.0 * delta, 0.0), &rows).is_some());
}

/// Two copies of one feature tie, so neither leads by the bound: only the
/// tie threshold lets the rule expand, and only strictly below it.
#[test]
fn a_tie_expands_only_where_the_bound_is_below_tau() {
    let delta = delta_of_bound_one();
    let rows = two_point_rows(2);
    assert_eq!(literal_after(&split_cfg(2, 0.01, 0.0), &rows), None);
    assert_eq!(literal_after(&split_cfg(2, delta, 1.0), &rows), None);
    assert!(literal_after(&split_cfg(2, delta, 1.0_f64.next_up()), &rows).is_some());
}

#[test]
fn equal_gains_go_to_the_first_feature() {
    let got = literal_after(&split_cfg(2, 0.01, 1.0), &two_point_rows(2)).unwrap();
    assert_eq!(got.feature, 0);
}

#[test]
fn the_feature_with_the_larger_gain_is_the_one_cut() {
    // Feature 0 alternates and tells nothing of the step on feature 1.
    let rows: Vec<_> = step_rows(1.0)
        .into_iter()
        .enumerate()
        .map(|(i, (x, y))| (vec![if i % 2 == 0 { -1.0 } else { 1.0 }, x[0]], y))
        .collect();
    let got = literal_after(&split_cfg(2, 0.01, 0.0), &rows).expect("a clean cut");
    assert_eq!(got.feature, 1);
}
