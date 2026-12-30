use super::*;

fn spec(model: serde_json::Value, rest: serde_json::Value) -> Spec {
    let mut v = serde_json::json!({
        "name": "m",
        "model": model,
        "targets": ["y"],
        "features": ["a", "b"],
        "half_life": 50.0,
    });
    for (k, x) in rest.as_object().unwrap() {
        v[k] = x.clone();
    }
    serde_json::from_value(v).unwrap()
}

fn on(model: serde_json::Value, rest: serde_json::Value) -> Spec {
    let mut s = spec(model, rest);
    s.outlier_threshold.get_or_insert(5.0);
    s
}

/// The spec's refusal, "" where it is taken.
fn said(mut s: Spec) -> String {
    s.check().err().unwrap_or_default()
}

fn ewridge() -> serde_json::Value {
    serde_json::json!({"type": "ewridge"})
}

fn huber() -> serde_json::Value {
    serde_json::json!({"type": "huber"})
}

fn none() -> serde_json::Value {
    serde_json::json!({})
}

#[test]
fn off_by_default_and_then_written_nowhere() {
    let s = spec(ewridge(), none());
    assert_eq!((s.outlier_threshold, s.outlier_features), (None, true));
    assert_eq!(s.outlier_rule(), None);
    let v = serde_json::to_value(&s).unwrap();
    assert!(v.get("outlier_threshold").is_none() && v.get("outlier_features").is_none());
    let s = on(ewridge(), serde_json::json!({"outlier_features": false}));
    let v = serde_json::to_value(&s).unwrap();
    assert_eq!(
        (&v["outlier_threshold"], &v["outlier_features"]),
        (&5.0.into(), &false.into())
    );
}

#[test]
fn a_threshold_is_finite_and_above_one() {
    for bad in [1.0, 0.0, -3.0, f64::INFINITY, f64::NAN] {
        let mut s = spec(ewridge(), none());
        s.outlier_threshold = Some(bad);
        let e = said(s);
        assert!(
            e.contains(r#"spec "m": outlier_threshold must be a finite number above 1"#),
            "{bad}: {e}"
        );
    }
    for good in [1.0f64.next_up(), 3.0, 1e6] {
        let mut s = spec(ewridge(), none());
        s.outlier_threshold = Some(good);
        assert_eq!(said(s), "", "{good}");
    }
}

/// Each part a spec takes is the part its rule applies; `outlier_features`
/// off leaves the target, and is refused where there is none.
#[test]
fn the_rule_applies_the_parts_the_spec_takes() {
    let rule = |s: Spec| {
        assert_eq!(said(s.clone()), "");
        s.outlier_rule().map(|r| (r.features, r.target))
    };
    let off = serde_json::json!({"outlier_features": false});
    assert_eq!(rule(on(ewridge(), none())), Some((true, true)));
    assert_eq!(rule(on(ewridge(), off.clone())), Some((false, true)));
    assert_eq!(rule(on(huber(), none())), Some((true, false)));
    let e = said(on(huber(), off.clone()));
    assert!(
        e.contains("since its loss already bounds what a far target adds"),
        "{e}"
    );
    let holt = on(
        serde_json::json!({"type": "holt"}),
        serde_json::json!({"features": []}),
    );
    assert_eq!(rule(holt), Some((false, true)));
}

#[test]
fn the_switch_is_refused_without_the_threshold() {
    let e = said(spec(
        ewridge(),
        serde_json::json!({"outlier_features": false}),
    ));
    assert!(
        e.contains("outlier_features applies only when outlier_threshold is set"),
        "{e}"
    );
}

/// `fm`'s features wait on its light rows: it judges the target alone.
#[test]
fn an_fm_judges_its_target_alone() {
    let fm = || serde_json::json!({"type": "fm"});
    let e = said(on(fm(), none()));
    assert!(
        e.contains("Set outlier_features to False to judge the target alone"),
        "{e}"
    );
    let s = on(fm(), serde_json::json!({"outlier_features": false}));
    assert_eq!(said(s.clone()), "");
    let r = s.outlier_rule().unwrap();
    assert_eq!((r.features, r.target), (false, true));
    let logistic = serde_json::json!({"type": "fm", "loss": "logistic"});
    let e = said(on(logistic, none()));
    assert!(e.contains("outlier_threshold does not apply to fm"), "{e}");
}

/// Each target of a grid is judged, whatever the grid is of.
#[test]
fn a_grid_judges_its_targets_too() {
    let parts = |s: Spec| {
        assert_eq!(said(s.clone()), "");
        s.outlier_rule().map(|r| (r.features, r.target))
    };
    let ridges = || serde_json::json!({"type": "ewridge", "ridge": [0.1, 1.0]});
    let path = || serde_json::json!({"type": "lasso", "penalties": [0.1, 0.01]});
    let off = serde_json::json!({"outlier_features": false});
    for model in [ridges(), path()] {
        assert_eq!(parts(on(model.clone(), none())), Some((true, true)));
        assert_eq!(parts(on(model, off.clone())), Some((false, true)));
    }
}

/// The words of a loss or a family pick the part.
#[test]
fn a_loss_or_a_family_picks_the_parts() {
    let parts = |m: serde_json::Value| spec(m, none()).model.outlier_parts();
    let of = |kind: &str, key: &str, word: &str| {
        let mut m = serde_json::json!({"type": kind});
        m[key] = word.into();
        parts(m)
    };
    assert_eq!(
        parts(serde_json::json!({"type": "sgd"})),
        OutlierParts::Both
    );
    assert_eq!(of("sgd", "loss", "squared"), OutlierParts::Both);
    assert_eq!(of("sgd", "loss", "logistic"), OutlierParts::Features(CLASS));
    assert_eq!(of("sgd", "loss", "poisson"), OutlierParts::Features(COUNTS));
    assert_eq!(
        of("sgd", "loss", "quantile"),
        OutlierParts::Features(BOUNDED)
    );
    assert_eq!(of("ftrl", "loss", "squared"), OutlierParts::Both);
    assert_eq!(
        parts(serde_json::json!({"type": "ftrl"})),
        OutlierParts::Features(CLASS)
    );
    assert_eq!(
        of("glm", "family", "binomial"),
        OutlierParts::Features(CLASS)
    );
    assert_eq!(
        of("glm", "family", "negative_binomial"),
        OutlierParts::Features(COUNTS)
    );
    assert_eq!(
        parts(serde_json::json!({"type": "kalman"})),
        OutlierParts::Both
    );
    assert_eq!(of("kalman", "family", "gaussian"), OutlierParts::Both);
    assert_eq!(
        of("kalman", "family", "binomial"),
        OutlierParts::Features(CLASS)
    );
}

/// The families and links whose score a far feature moves faster than its
/// weight falls are refused, each under its own name and reason.
#[test]
fn a_family_or_a_link_a_far_feature_runs_away_with_is_refused() {
    let form = |m: serde_json::Value| match spec(m.clone(), none()).model.outlier_parts() {
        OutlierParts::Form(f) => (f.key, f.value, f.why),
        other => panic!("{m}: {other:?}"),
    };
    let glm = |family: &str, link: Option<&str>| {
        let mut m = serde_json::json!({"type": "glm", "family": family});
        if let Some(l) = link {
            m["link"] = l.into();
        }
        m
    };
    assert_eq!(
        form(serde_json::json!({"type": "glm"})),
        ("family", "poisson", EXPONENTIAL)
    );
    for family in ["poisson", "gamma", "tweedie", "inverse_gaussian"] {
        assert_eq!(form(glm(family, None)), ("family", family, EXPONENTIAL));
        assert_eq!(
            form(glm(family, Some("log"))),
            ("family", family, EXPONENTIAL)
        );
        assert_eq!(
            form(glm(family, Some("identity"))),
            ("family", family, EDGE)
        );
    }
    for family in ["binomial", "negative_binomial"] {
        assert_eq!(
            form(glm(family, Some("identity"))),
            ("link", "identity", EDGE)
        );
    }
    let glm_parts = |f, l| spec(glm(f, Some(l)), none()).model.outlier_parts();
    for link in ["logit", "probit", "cloglog"] {
        assert_eq!(glm_parts("binomial", link), OutlierParts::Features(CLASS));
    }
    assert_eq!(
        glm_parts("negative_binomial", "log"),
        OutlierParts::Features(COUNTS)
    );
    for family in ["poisson", "gamma", "tweedie"] {
        let m = serde_json::json!({"type": "kalman", "family": family});
        assert_eq!(form(m), ("family", family, EXPONENTIAL));
    }
    let m = serde_json::json!({"type": "kalman", "family": "gamma", "link": "inverse"});
    assert_eq!(form(m), ("family", "gamma", EDGE));
    let ordinal = |link: &str| serde_json::json!({"type": "ordinal", "classes": ["a", "b", "c"], "link": link});
    assert_eq!(
        form(ordinal("cloglog")),
        ("link", "cloglog", EXPONENTIAL_SCORE)
    );
    for link in ["logit", "probit"] {
        let parts = spec(ordinal(link), none()).model.outlier_parts();
        assert_eq!(parts, OutlierParts::Features(CLASS));
    }
    // The rule is none, as for a kind that takes neither part.
    assert_eq!(on(glm("poisson", None), none()).outlier_rule(), None);
}

/// The message names the form and the ones that take the option; a wrapper's
/// names its base.
#[test]
fn a_refused_form_is_named() {
    let glm = serde_json::json!({"type": "glm"});
    let takes = "set a family that takes it: \"binomial\" or \"negative_binomial\".";
    let e = said(on(glm.clone(), none()));
    let named = "outlier_threshold does not apply to glm with family=\"poisson\", since a far";
    assert!(e.contains(named) && e.contains(takes), "{e}");
    let bag = serde_json::json!({"type": "online_bagging_regressor", "base": glm, "n_models": 2});
    let e = said(on(bag, none()));
    let named = "does not apply to online_bagging_regressor of glm with family=\"poisson\"";
    assert!(e.contains(named) && e.contains(takes), "{e}");
}

/// A wrapper takes what its base does, and its members judge nothing again.
#[test]
fn a_wrapper_takes_its_bases_parts() {
    let bag = |base: serde_json::Value| serde_json::json!({"type": "online_bagging_regressor", "base": base, "n_models": 2});
    let parts = |b| spec(bag(b), none()).model.outlier_parts();
    assert_eq!(parts(ewridge()), OutlierParts::Both);
    assert_eq!(parts(huber()), OutlierParts::Features(BOUNDED));
    assert_eq!(said(on(bag(ewridge()), none())), "");
}

/// The ranges age as the fit does: at the instance's decay, or by a window
/// at the half-life of its Kish size, and by the row where a clock's window
/// counts rows.
#[test]
fn the_ranges_age_as_the_fit_does() {
    let d = Decay::Halflife(50.0);
    let plain = on(ewridge(), none());
    assert_eq!(plain.outlier_decay(d), RangeDecay::Clock(d));
    let clocked = |model: serde_json::Value| {
        on(
            model,
            serde_json::json!({"half_life": "inf", "clock": "t", "gap_cap": 9.0}),
        )
    };
    let never = Decay::Halflife(f64::INFINITY);
    let span = clocked(serde_json::json!({"type": "ewridge", "window_size": 30.0}));
    let RangeDecay::Clock(Decay::Halflife(h)) = span.outlier_decay(never) else {
        panic!("{:?}", span.outlier_decay(never))
    };
    // Kish's size of the weights `2^(-u/h)` over all time is `2h/ln 2`; the
    // window's is its length.
    assert!(
        (h - 30.0 * std::f64::consts::LN_2 / 2.0).abs() < 1e-9,
        "{h}"
    );
    let rows = clocked(serde_json::json!({
        "type": "expectile", "expectile": 0.5, "window_rows": 21
    }));
    assert_eq!(rows.outlier_decay(never), RangeDecay::PerRow(20.0 / 22.0));
}
