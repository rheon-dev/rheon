//! The model: its configuration's bounds, what it reports of its own state,
//! its byte cap and the rows it refuses.

use super::*;

fn lit(feature: u32, threshold: f64, upper_bound: bool) -> RuleLiteral {
    RuleLiteral {
        feature,
        threshold,
        upper_bound,
    }
}

fn refusal(change: impl FnOnce(&mut AmRulesCfg)) -> Option<String> {
    let mut cfg = AmRulesCfg::default();
    change(&mut cfg);
    cfg.validate().err()
}

/// One change to a configuration.
type Change = fn(&mut AmRulesCfg);

#[test]
fn each_setting_is_taken_inside_its_bounds_and_refused_outside() {
    let refused: [(&str, Change); 17] = [
        ("delta", |c| c.delta = -0.5),
        ("delta", |c| c.delta = 0.0),
        ("delta", |c| c.delta = 1.0),
        ("delta", |c| c.delta = 2.0),
        ("tau", |c| c.tau = -1.0),
        ("tau", |c| c.tau = f64::INFINITY),
        ("radius", |c| c.radius = Some(0.0)),
        ("radius", |c| c.radius = Some(-1.0)),
        ("radius", |c| c.radius = Some(f64::INFINITY)),
        ("adwin_delta", |c| c.adwin_delta = Some(0.0)),
        ("adwin_delta", |c| c.adwin_delta = Some(1.0)),
        ("adwin_max_width", |c| c.adwin_max_width = 31),
        ("adwin_max_width", |c| c.adwin_max_width = 0),
        ("m_min", |c| c.m_min = -1.0),
        ("m_min", |c| c.m_min = f64::INFINITY),
        ("max_rules", |c| c.max_rules = Some(0)),
        ("max_slots", |c| c.max_slots = 1),
    ];
    for (i, (name, change)) in refused.into_iter().enumerate() {
        let said = refusal(change).unwrap_or_else(|| panic!("case {i} ({name}) was taken"));
        assert!(said.contains(name), "case {i}: {said}");
    }
    let taken: [Change; 8] = [
        |c| c.delta = 0.5,
        |c| c.tau = 0.0,
        |c| c.radius = Some(1.0),
        |c| c.max_slots = 2,
        |c| c.adwin_delta = Some(0.5),
        |c| c.adwin_max_width = MIN_AMRULES_ADWIN_MAX_WIDTH,
        |c| c.m_min = 0.0,
        |c| c.max_rules = Some(3),
    ];
    for (i, change) in taken.into_iter().enumerate() {
        assert_eq!(refusal(change), None, "case {i}");
    }
}

/// The cap is judged only for a model that has a feature, a target and a
/// bucket to count.
#[test]
fn a_model_without_a_shape_is_not_told_its_cap_is_small() {
    let needs = "default rule a target needs";
    let shaped = refusal(|c| c.max_state_bytes = Some(1)).unwrap();
    assert!(shaped.contains(needs), "{shaped}");
    for change in [(|c| c.n_features = 0) as fn(&mut AmRulesCfg), |c| {
        c.n_targets = 0
    }] {
        let said = refusal(|c| {
            c.max_state_bytes = Some(1);
            change(c);
        })
        .unwrap();
        assert!(!said.contains(needs), "{said}");
    }
}

fn shape_cfg() -> AmRulesCfg {
    AmRulesCfg {
        n_features: 3,
        n_targets: 2,
        pred_type: RegLeafPrediction::Mean,
        radius: Some(0.5),
        adwin_delta: None,
        ..Default::default()
    }
}

#[test]
fn a_model_reports_its_shape_and_its_weights() {
    let cfg = shape_cfg();
    let mut m = AmRules::new(cfg.clone()).unwrap();
    assert_eq!(m.cfg(), &cfg);
    assert_eq!((m.n_features(), m.n_targets(), m.n_outputs()), (3, 2, 2));
    assert_eq!(OnlineModel::n_features(&m), 3);
    assert_eq!(OnlineModel::n_targets(&m), 2);
    assert_eq!(OnlineModel::n_outputs(&m), 2);
    let x = [0.0; 3];
    m.step(&x, &[Some(1.0), None], 1.0, 2.0);
    m.step(&x, &[Some(1.0), Some(2.0)], 1.0, 2.0);
    m.step(&x, &[Some(1.0), None], 1.0, 2.0);
    assert_eq!(m.n_eff(), 6.0);
    let mut out = vec![9.0];
    assert!(m.target_n_eff_into(&mut out));
    assert_eq!(out, [6.0, 2.0]);
    let mut out = vec![9.0];
    assert!(OnlineModel::target_n_eff_into(&m, &mut out));
    assert_eq!(out, [6.0, 2.0]);
}

#[test]
fn a_model_reports_the_rules_it_holds_and_the_drifts_it_saw() {
    let cfg = AmRulesCfg {
        emit_n_dropped: true,
        ..shape_cfg()
    };
    let mut m = AmRules::new(cfg.clone()).unwrap();
    let rule = |t: f64| {
        let mut r = AmRule::new(&cfg, false, false);
        r.literals = vec![lit(0, t, true)];
        r
    };
    m.targets[0].rules = vec![rule(1.0), rule(2.0)];
    m.targets[1].rules = vec![rule(3.0)];
    m.targets[0].n_drifts = 2;
    m.targets[1].n_drifts = 3;
    assert_eq!(m.total_rules(), 3);
    assert_eq!(m.n_rules(0), Some(2));
    assert_eq!(m.n_rules(1), Some(1));
    assert_eq!(m.n_rules(2), None);
    let want: Vec<&[RuleLiteral]> = m.targets[0].rules.iter().map(|r| &r.literals[..]).collect();
    assert_eq!(m.rule_literals(0), Some(want));
    assert_eq!(m.rule_literals(2), None);
    assert_eq!(m.n_drifts_detected(), 5);
    let step = m.predict(&[0.0; 3], 1.0);
    let Some(Extra::Counts { counts }) = step.extra else {
        panic!("no counts");
    };
    assert_eq!(counts, [2.0, 3.0]);
}

#[test]
fn an_anomaly_score_is_given_for_a_usable_row_of_the_right_width() {
    let cfg = AmRulesCfg::default();
    let mut m = AmRules::new(cfg.clone()).unwrap();
    let mut rule = AmRule::new(&cfg, false, false);
    rule.literals = vec![lit(0, 100.0, true)];
    for v in [-2.0, 0.0, 2.0] {
        rule.learn(&[v], v, 1.0, &cfg);
    }
    m.targets[0].rules = vec![rule];
    let (mean, sd, support) = m.anomaly_score(0, &[6.0]).unwrap();
    assert!((mean - 0.2_f64.ln()).abs() < 1e-12, "mean {mean}");
    assert_eq!((sd, support), (0.0, 1.0));
    assert_eq!(m.anomaly_score(1, &[6.0]), None);
    assert_eq!(m.anomaly_score(0, &[f64::NAN]), None);
    assert_eq!(m.anomaly_score(0, &[6.0, 6.0]), None);
}

/// The bytes counted, held and reserved, and the least cap: a fresh model of
/// this shape has a header, and per target a header and one default rule.
#[test]
fn a_models_bytes_and_least_cap_are_its_structure() {
    let mut m = AmRules::new(shape_cfg()).unwrap();
    let held = 64 + 2 * (40 + 160 + 3 * 2);
    let reserved = 64 + 2 * (40 + 160 + 3 * (2 + 48 * 32));
    assert_eq!(m.state_bytes(), held);
    assert_eq!(m.reserved_bytes(), reserved);
    assert_eq!(m.grown_bytes(), Some(reserved));
    assert_eq!(m.held_state(), Some((reserved, m.cfg().cap())));
    assert_eq!(m.min_cap_now(), reserved);

    let before = m.clone();
    assert!(m.try_set_state_cap(Some(reserved - 1)).is_err());
    assert_eq!(m, before);
    m.try_set_state_cap(Some(reserved)).unwrap();
    assert_eq!(m.cfg().max_state_bytes, Some(reserved));
    m.set_state_cap(Some(reserved + 5));
    assert_eq!(m.held_state(), Some((reserved, reserved + 5)));
    // A cap the structure cannot meet is set as it stands, for the load to
    // refuse.
    m.set_state_cap(Some(1));
    assert_eq!(m.held_state(), Some((reserved, 1)));
}

#[test]
fn a_weight_sum_that_is_no_weight_is_unsound() {
    let mut m = AmRules::new(AmRulesCfg::default()).unwrap();
    assert!(m.sound());
    for w in [-1.0, f64::INFINITY, f64::NAN] {
        m.w_sum = w;
        assert!(!m.sound(), "w_sum {w}");
    }
}

/// Two targets; only the first has been labelled, twice.
fn trained() -> AmRules {
    let mut m = AmRules::new(AmRulesCfg {
        n_targets: 2,
        ..Default::default()
    })
    .unwrap();
    for _ in 0..2 {
        m.step(&[1.0], &[Some(3.0), None], 1.0, 1.0);
    }
    m
}

#[test]
fn a_target_is_predicted_once_its_weight_reaches_min_weight() {
    let mut m = AmRules::new(AmRulesCfg {
        min_weight: 2.0,
        ..Default::default()
    })
    .unwrap();
    for i in 0..3 {
        let step = m.step(&[1.0], &[Some(3.0)], 1.0, 1.0);
        assert_eq!(step.pred[0].is_nan(), i < 2, "row {i}");
    }
}

#[test]
fn a_floor_replaces_min_weight_for_one_prediction() {
    let mut m = trained();
    let at = m.predict_with_floor(&[1.0], &[None, None], 1.0, 2.0);
    assert_eq!(at.pred[0], 3.0);
    let over = m.predict_with_floor(&[1.0], &[None, None], 1.0, 3.0);
    assert!(over.pred[0].is_nan());
    assert_eq!(m.cfg().min_weight, 0.0);
}

#[test]
fn a_null_is_warm_up_before_any_row_and_unidentified_after() {
    let mut fresh = AmRules::new(AmRulesCfg::default()).unwrap();
    let first = fresh.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(first.withheld, Reason::WarmRows);
    let after = trained().predict(&[1.0], 1.0);
    assert_eq!(after.withheld, Reason::NotIdentified);

    let m = trained();
    for (n_eff, want) in [(0.0, Reason::WarmRows), (5.0, Reason::NotIdentified)] {
        let mut out = Step {
            pred: vec![f64::NAN],
            n_eff,
            ..Default::default()
        };
        m.name_nulls(&mut out);
        assert_eq!(out.withheld, want, "n_eff {n_eff}");
    }
}

fn assert_refused(out: &Step, m: &AmRules, what: &str) {
    assert_eq!(out.pred.len(), 2, "{what}");
    assert!(
        out.pred.iter().all(|p| p.is_nan()),
        "{what}: {:?}",
        out.pred
    );
    assert_eq!(out.n_eff, m.n_eff(), "{what}");
    assert_eq!(out.target_n_eff, [2.0, 0.0], "{what}");
}

fn stale() -> Step {
    Step {
        pred: vec![7.0],
        n_eff: -1.0,
        target_n_eff: vec![8.0; 3],
        ..Default::default()
    }
}

#[test]
fn a_prediction_is_refused_for_each_unusable_argument() {
    let m = trained();
    let cases: [(&str, &[f64], f64); 4] = [
        ("a wider row", &[1.0, 1.0], 1.0),
        ("a feature that is no number", &[f64::NAN], 1.0),
        ("a clock step that is no number", &[1.0], f64::NAN),
        ("a step back", &[1.0], -1.0),
    ];
    for (what, x, d) in cases {
        let mut out = stale();
        m.predict_into(x, d, &mut out);
        assert_refused(&out, &m, what);
    }
    let mut out = stale();
    m.predict_into(&[1.0], 0.0, &mut out);
    assert_eq!(out.pred[0], 3.0);
}

/// A refused call of `learn_into`: its name, features, targets, clock step and
/// weight.
type Call<'a> = (&'a str, &'a [f64], &'a [Option<f64>], f64, f64);

#[test]
fn a_row_is_refused_for_each_unusable_argument_and_teaches_nothing() {
    let m = trained();
    let two = [Some(1.0), Some(1.0)];
    let three = [Some(1.0); 3];
    let cases: [Call<'_>; 7] = [
        ("a wider row", &[1.0, 1.0], &two, 1.0, 1.0),
        ("a target too many", &[1.0], &three, 1.0, 1.0),
        ("a feature that is no number", &[f64::NAN], &two, 1.0, 1.0),
        (
            "a clock step that is no number",
            &[1.0],
            &two,
            f64::NAN,
            1.0,
        ),
        ("a step back", &[1.0], &two, -1.0, 1.0),
        ("a weight past the bound", &[1.0], &two, 1.0, 1e200),
        ("a negative weight", &[1.0], &two, 1.0, -1.0),
    ];
    for (what, x, y, d, w) in cases {
        let mut t = m.clone();
        let mut out = stale();
        t.learn_into(x, y, d, w, &mut out);
        assert_refused(&out, &m, what);
        assert_eq!(t, m, "{what}");
    }
    // No clock step and no weight are both usable: the row is predicted.
    for (d, w) in [(0.0, 1.0), (1.0, 0.0)] {
        let mut t = m.clone();
        let mut out = stale();
        t.learn_into(&[1.0], &two, d, w, &mut out);
        assert_eq!(out.pred[0], 3.0, "d {d}, w {w}");
        assert_eq!(t.n_eff(), 2.0 + w);
    }
}

#[test]
fn the_smallest_normal_weight_is_a_weight() {
    let mut m = AmRules::new(AmRulesCfg::default()).unwrap();
    let mut out = Step::default();
    m.learn_into(&[1.0], &[Some(1.0)], 1.0, f64::MIN_POSITIVE, &mut out);
    assert_eq!(m.n_eff(), f64::MIN_POSITIVE);
}
