//! `sgd`'s spec keys, kept in a file of their own: with task 225's
//! `gram_threads`, `spec.rs` passed the repository's 250 KB cap for a
//! source file (`tests/test_repo_hygiene.py`).

use super::Spec;

fn sgd(model: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "sgd"{model}}}, "targets": ["y"],
            "features": ["x"], "half_life": 10}}"#
    ))
    .unwrap()
}

/// Task 160, YA8b: a parameter of a loss or a schedule the spec does not
/// use was taken and ignored by every door; the builder refuses it now,
/// and so does the validation every spec meets, a dict's or a TOML
/// file's, naming the parameter and what reads it. A null is the
/// default, not a value given.
#[test]
fn a_parameter_its_loss_or_schedule_does_not_read_is_refused() {
    for (model, want) in [
        (
            r#", "huber_delta": 0.5"#,
            r#"huber_delta applies only under loss="huber", but loss is "squared", which does not use it"#,
        ),
        (
            r#", "quantile": 0.3"#,
            r#"quantile applies only under loss="quantile", but loss is "squared", which does not use it"#,
        ),
        (
            r#", "loss": "huber", "eps": 0.2"#,
            r#"eps applies only under loss="epsilon_insensitive", but loss is "huber", which does not use it"#,
        ),
        (
            r#", "loss": "quantile", "quantile": 0.3, "eps_outlier_threshold": "inf""#,
            r#"eps_outlier_threshold applies only under loss="epsilon_insensitive", but loss is "quantile", which does not use it"#,
        ),
        (
            r#", "learning_rate": 0.01, "power": 0.9"#,
            r#"power applies only under schedule="inv_scaling", but schedule is "constant", which does not use it"#,
        ),
        (
            r#", "schedule": "constant", "power": 0.9"#,
            r#"power applies only under schedule="inv_scaling", but schedule is "constant", which does not use it"#,
        ),
        (
            r#", "schedule": "adagrad", "power": 0.9"#,
            r#"power applies only under schedule="inv_scaling", but schedule is "adagrad", which does not use it"#,
        ),
    ] {
        let err = sgd(model).check().unwrap_err();
        assert!(
            err.contains(&format!("spec \"m\": {want}")),
            "{model}: {err}"
        );
    }
    // Under `half_life: "inf"` with no schedule or rate, default schedule is
    // `"constant"`, so `power` is refused there too.
    let mut inf_power: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "sgd", "power": 0.9}, "targets": ["y"],
            "features": ["x"], "half_life": "inf"}"#,
    )
    .unwrap();
    let err = inf_power.check().unwrap_err();
    assert!(
        err.contains(
            r#"power applies only under schedule="inv_scaling", but schedule is "constant""#
        ),
        "{err}"
    );
    // Each beside what reads it (including `power` under finite half-life
    // where schedule defaults to `"inv_scaling"`), and every one null, is a spec.
    for model in [
        r#", "loss": "huber", "huber_delta": 0.5"#,
        r#", "loss": "quantile", "quantile": 0.3"#,
        r#", "loss": "epsilon_insensitive", "eps": 0.2"#,
        r#", "loss": "epsilon_insensitive", "eps_outlier_threshold": 0.5"#,
        r#", "loss": "epsilon_insensitive", "eps_outlier_threshold": "inf""#,
        r#", "power": 0.9"#,
        r#", "schedule": "inv_scaling", "power": 0.9"#,
        r#", "huber_delta": null, "quantile": null, "eps": null, "power": null"#,
    ] {
        assert!(sgd(model).check().is_ok(), "{model}");
    }
    // An unknown loss is named as unknown, not as the wrong owner.
    let err = sgd(r#", "loss": "nope", "eps": 0.2"#).check().unwrap_err();
    assert!(err.contains("loss must be \"squared\", "), "{err}");
    assert!(
        err.ends_with("but it is \"nope\". Use one of those words."),
        "{err}"
    );
}

/// `eps_outlier_threshold` of `sgd` and of `pa` is above 0, `inf` among them.
/// A null is refused as no number, where it might be read as "off", which is
/// `inf`.
#[test]
fn the_tubes_threshold_is_above_0() {
    let spec = |model: &str, t: &str| {
        serde_json::from_str::<Spec>(&format!(
            r#"{{"name": "m", "model": {{{model}, "eps_outlier_threshold": {t}}},
                "targets": ["y"], "features": ["x"], "half_life": 10}}"#
        ))
    };
    for model in [
        r#""type": "pa""#,
        r#""type": "sgd", "loss": "epsilon_insensitive""#,
    ] {
        for good in ["1e-3", "4.8", "100", r#""inf""#] {
            spec(model, good).unwrap().check().unwrap();
        }
        for (bad, said) in [("0", "0"), ("-1.5", "-1.5"), (r#""nan""#, "NaN")] {
            let err = spec(model, bad).unwrap().check().unwrap_err();
            let want = format!("eps_outlier_threshold must be above 0, but it is {said}. ");
            assert!(err.contains(&want), "{err}");
        }
        let err = spec(model, "null").unwrap_err().to_string();
        assert!(
            err.contains("invalid type: null, expected a number"),
            "{err}"
        );
    }
}

/// `start_outlier_threshold` is read by two losses, so its refusal beside any
/// other names both; it is refused without the intercept it starts, and where
/// it is not above 0. A null is refused as no number, where it might be read
/// as "off", which is `inf`.
#[test]
fn the_start_cut_is_taken_only_where_an_intercept_starts_from_it() {
    for model in [
        r#", "loss": "quantile", "quantile": 0.3, "start_outlier_threshold": 4"#,
        r#", "loss": "epsilon_insensitive", "start_outlier_threshold": 0.5"#,
        r#", "loss": "quantile", "quantile": 0.3, "start_outlier_threshold": "inf""#,
        r#", "loss": "quantile", "quantile": 0.3"#,
    ] {
        sgd(model).check().unwrap();
    }
    for loss in ["squared", "huber", "poisson", "logistic"] {
        let model = format!(r#", "loss": "{loss}", "start_outlier_threshold": 4"#);
        let err = sgd(&model).check().unwrap_err();
        let want = format!(
            r#"start_outlier_threshold applies only under loss="quantile" or loss="epsilon_insensitive", but loss is "{loss}", which does not use it"#
        );
        assert!(err.contains(&want), "{err}");
    }
    // An unknown loss is named as unknown alone.
    let err = sgd(r#", "loss": "nope", "start_outlier_threshold": 4"#)
        .check()
        .unwrap_err();
    assert!(!err.contains("applies only"), "{err}");
    let mut flat = sgd(r#", "loss": "epsilon_insensitive", "start_outlier_threshold": 4"#);
    flat.fit_intercept = false;
    let err = flat.check().unwrap_err();
    assert!(err.contains("but fit_intercept is False"), "{err}");
    for (bad, said) in [("0", "0"), ("-1.5", "-1.5"), (r#""nan""#, "NaN")] {
        let model = format!(r#", "loss": "epsilon_insensitive", "start_outlier_threshold": {bad}"#);
        let err = sgd(&model).check().unwrap_err();
        let want = format!("start_outlier_threshold must be above 0, but it is {said}");
        assert!(err.contains(&want), "{err}");
    }
    let null = serde_json::from_str::<Spec>(
        r#"{"name": "m", "model": {"type": "sgd", "loss": "epsilon_insensitive",
            "start_outlier_threshold": null}, "targets": ["y"], "features": ["x"],
            "half_life": 10}"#,
    );
    let err = null.unwrap_err().to_string();
    assert!(
        err.contains("invalid type: null, expected a number"),
        "{err}"
    );
}
