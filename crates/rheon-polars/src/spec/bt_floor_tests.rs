//! A spec's default floor (`min_weight`), the words a refused `fm` key gets,
//! and which specs read the noise gate as a bound, each against its rule.

use super::pinned::Era;
use super::{Num, Spec, name_renamed};

/// A spec of `features` features with `model` (the body of its `model`
/// table) and `extra` keys, pinned as a new spec is.
fn spec(model: &str, features: usize, extra: &str) -> Spec {
    let names: Vec<String> = (0..features).map(|j| format!("\"x{j}\"")).collect();
    let mut s: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{{model}}}, "targets": ["y"],
            "features": [{}], "half_life": 50{extra}}}"#,
        names.join(", ")
    ))
    .unwrap();
    s.pin(Era::Current);
    s
}

/// The default floor is a count of rows: a model without an intercept
/// counts one row more than its features, whether `fit_intercept` is on or
/// off, so turning the flag does not move its first reported row.
#[test]
fn a_model_without_an_intercept_floors_at_a_row_more_than_its_features() {
    for model in [
        r#""type": "ew_cov""#,
        r#""type": "kmeans", "n_clusters": 2"#,
        r#""type": "micro", "eps": 0.3"#,
        r#""type": "ew_class", "label": "y", "classes": ["a", "b"], "precision_prior": 1.0"#,
        r#""type": "holt""#,
    ] {
        for extra in ["", r#", "fit_intercept": false"#] {
            let s = spec(model, 3, extra);
            assert_eq!(s.default_min_periods(), 4.0, "{model}{extra}");
        }
    }
}

/// `kalman`'s noise estimate is not at its coefficients' memory, so where
/// its start gate is on, with a finite limit, the gate is the only floor.
/// With the gate off, or on the per-row form, which is no start gate, the
/// floor is a row a coefficient.
#[test]
fn a_kalman_floor_gives_way_to_its_start_gate_alone() {
    const KALMAN: &str = r#""type": "kalman", "coef_half_life": 20"#;
    let gated = spec(KALMAN, 3, "");
    assert!(gated.start_gate() && gated.max_error_inflation_or_default().is_finite());
    assert_eq!(gated.default_min_periods(), 0.0);

    let mut off = spec(KALMAN, 3, "");
    off.max_error_inflation = Some(Num(f64::INFINITY));
    assert!(off.start_gate());
    assert_eq!(off.default_min_periods(), 4.0);

    let per_row = spec(KALMAN, 3, r#", "error_inflation_form": "per_row""#);
    assert!(!per_row.start_gate());
    assert_eq!(per_row.default_min_periods(), 4.0);
    // A finite limit on the per-row form is still no start gate.
    let mut finite = spec(KALMAN, 3, r#", "error_inflation_form": "per_row""#);
    finite.max_error_inflation = Some(Num(1.5));
    assert!(!finite.start_gate());
    assert_eq!(finite.default_min_periods(), 4.0);
}

/// A start gate is the bound read on a model whose memory does not reach
/// the noise: `rls` and a Gaussian `kalman`. The four that read the bound
/// against their own memory, and a model that takes no form at all, have
/// none, whatever form is in force.
#[test]
fn only_rls_and_a_gaussian_kalman_gate_the_start() {
    assert!(spec(r#""type": "rls""#, 3, "").start_gate());
    assert!(spec(r#""type": "kalman", "coef_half_life": 20"#, 3, "").start_gate());
    for model in [
        r#""type": "ewridge""#,
        r#""type": "sgd""#,
        r#""type": "holt""#,
    ] {
        assert!(!spec(model, 3, "").start_gate(), "{model}");
    }
    assert!(
        !spec(
            r#""type": "rls""#,
            3,
            r#", "error_inflation_form": "in_sample""#
        )
        .start_gate()
    );
}

/// The notice projects the bound only for a fit whose gate reads it at the
/// stream's own `bound_warmup`: the four reading their own memory, without a
/// dynamic prior.
#[test]
fn the_bound_is_projected_only_where_a_gate_reads_it() {
    let ridge = spec(r#""type": "ewridge""#, 3, "");
    assert!(ridge.gate_reads_bound(true));
    assert!(!ridge.gate_reads_bound(false));
    let prior = spec(
        r#""type": "ewridge", "prior_from": "parent", "prior_weight": 2.0"#,
        3,
        "",
    );
    assert!(prior.model.has_dynamic_prior());
    assert!(!prior.gate_reads_bound(true));
    assert!(!prior.gate_reads_bound(false));
    let rls = spec(r#""type": "rls""#, 3, "");
    assert!(!rls.gate_reads_bound(true));
    assert!(!rls.gate_reads_bound(false));
}

/// `fm`'s two dropped keys are answered with what does their work now, on an
/// `fm` alone: the same key on another model, or another unknown key on an
/// `fm`, is told nothing of them.
#[test]
fn a_key_fm_dropped_is_explained_on_fm_alone() {
    let refusal = |model: &str| {
        let json = format!(
            r#"{{"name": "m", "model": {{{model}}}, "targets": ["y"], "features": ["x"],
                "half_life": 10}}"#
        );
        let err = serde_json::from_str::<Spec>(&json).unwrap_err().to_string();
        name_renamed(&err)
    };
    let dropped = "fm takes ";
    let clip = refusal(r#""type": "fm", "clip_gradient": 1.0"#);
    assert!(clip.contains("fm takes no clip_gradient"), "{clip}");
    let init = refusal(r#""type": "fm", "init_std": 1.0"#);
    assert!(
        init.contains("fm takes init_scale in place of init_std"),
        "{init}"
    );
    for other in [
        r#""type": "rls", "clip_gradient": 1.0"#,
        r#""type": "rls", "init_std": 1.0"#,
        r#""type": "fm", "rigde": 1.0"#,
    ] {
        let msg = refusal(other);
        assert!(
            msg.contains("unknown field") && !msg.contains(dropped),
            "{msg}"
        );
    }
}

/// Each builder's configuration reads the spec: its own keys, the features
/// and the targets.
#[test]
fn a_configuration_holds_what_the_spec_says() {
    let decay = rheon_core::Decay::Halflife(50.0);
    let s = spec(
        r#""type": "fm", "n_factors": 5, "learning_rate": 0.5, "seed": 9, "l2": 0.25"#,
        3,
        "",
    );
    let fm = super::fm_cfg(&s, decay, 77, 2).unwrap();
    assert_eq!((fm.n_features, fm.n_targets, fm.n_factors), (3, 1, 5));
    assert_eq!((fm.learning_rate, fm.l2, fm.seed), (0.5, 0.25, 9));
    assert_eq!((fm.group_hash, fm.slot), (77, 2));

    let s = spec(
        r#""type": "multinomial", "classes": ["a", "b", "c"], "ridge": 0.5, "se_gate": "probability""#,
        2,
        "",
    );
    let m = super::multinomial_cfg(&s, decay).unwrap();
    assert_eq!((m.n_features, m.n_classes, m.ridge), (2, 3, 0.5));
    assert_eq!(m.se_gate, rheon_core::ClassSeGate::Probability);

    let s = spec(
        r#""type": "ordinal", "classes": ["a", "b", "c", "d"], "ridge": 0.5"#,
        2,
        "",
    );
    let o = super::ordinal_cfg(&s, decay).unwrap();
    assert_eq!((o.n_features, o.n_classes, o.ridge), (2, 4, 0.5));

    let s = spec(
        r#""type": "sgt_regressor", "delta": 0.25, "grace_period": 30.0"#,
        3,
        "",
    );
    let t = super::sgt_regressor_cfg(&s).unwrap();
    assert_eq!((t.n_features, t.n_targets), (3, 1));
    assert_eq!((t.delta, t.grace_period), (0.25, 30.0));
}

/// A classifier's `se_gate` takes `glm`'s two words, the first when absent,
/// and refuses any other.
#[test]
fn a_classifier_gate_word_is_one_of_two() {
    use rheon_core::ClassSeGate;
    let gate = |w: Option<&str>| super::multinomial::class_se_gate("multinomial", w);
    assert_eq!(gate(None), Ok(ClassSeGate::LogOdds));
    assert_eq!(gate(Some("log_odds")), Ok(ClassSeGate::LogOdds));
    assert_eq!(gate(Some("probability")), Ok(ClassSeGate::Probability));
    assert!(gate(Some("odds")).unwrap_err().contains("se_gate"));
}

/// `power` is the `inv_scaling` schedule's: taken with it, or with no
/// schedule named, which is it, and refused beside another. Another
/// schedule without a `power` is taken.
#[test]
fn a_power_is_the_inv_scaling_schedules_alone() {
    let fm = |extra: &str| {
        let s = spec(&format!(r#""type": "fm"{extra}"#), 2, "");
        super::fm_cfg(&s, rheon_core::Decay::Halflife(50.0), 0, 0)
    };
    for ok in [
        "",
        r#", "schedule": "constant""#,
        r#", "schedule": "inv_scaling""#,
        r#", "schedule": "inv_scaling", "power": 0.5"#,
        r#", "power": 0.5"#,
    ] {
        assert!(fm(ok).is_ok(), "{ok}: {:?}", fm(ok).err());
    }
    let err = fm(r#", "schedule": "constant", "power": 0.5"#).unwrap_err();
    assert!(err.contains("power is inv_scaling's"), "{err}");
}
