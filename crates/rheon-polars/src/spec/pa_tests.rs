//! `pa`'s spec keys, kept in a file of their own beside `sgd_tests.rs`:
//! `spec.rs` stands near the repository's 250 KB cap for a source file
//! (`tests/test_repo_hygiene.py`).

use super::Spec;

fn pa(model: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "pa"{model}}}, "targets": ["y"],
            "features": ["x"], "half_life": 10}}"#
    ))
    .unwrap()
}

/// `c` is the cap of `"pa1"` and the damping of `"pa2"`; `"pa"` reads
/// neither, and took a `c` without a word. A parameter whose switch is off
/// is refused, as `sgd` refuses `power` beside a schedule that does not
/// read it: by every door, a builder's, a dict's or a TOML file's, naming
/// the parameter and the modes that read it. A null is the default, not a
/// value given.
#[test]
fn a_c_under_the_mode_that_reads_none_is_refused() {
    for model in [
        r#", "mode": "pa", "c": 0.5"#,
        r#", "mode": "pa", "c": "inf""#,
    ] {
        let err = pa(model).check().unwrap_err();
        assert!(
            err.contains(
                r#"spec "m": c caps the step under mode="pa1" and damps it under mode="pa2", but mode is "pa", which reads neither. Leave c out, or set mode="pa1" or "pa2"."#
            ),
            "{model}: {err}"
        );
    }
    for model in [
        r#", "mode": "pa""#,
        r#", "mode": "pa", "c": null"#,
        r#", "mode": "pa1", "c": 0.5"#,
        r#", "mode": "pa2", "c": 0.5"#,
        r#", "c": 0.5"#,
    ] {
        assert!(pa(model).check().is_ok(), "{model}");
    }
    // A `c` out of range is named for its range first, and an unknown mode
    // as unknown.
    let err = pa(r#", "mode": "pa", "c": 0.0"#).check().unwrap_err();
    assert!(err.contains("c must be above 0, but it is 0."), "{err}");
    let err = pa(r#", "mode": "pa3", "c": 0.5"#).check().unwrap_err();
    assert!(
        err.contains("mode must be \"pa\", \"pa1\" or \"pa2\", but it is \"pa3\"."),
        "{err}"
    );
}

/// A tube's `eps_outlier_threshold` that is not above 0 is refused in `pa`
/// and in `sgd` by one message: the spec, the setting, the value given and
/// what to set instead. One above 0 is taken, `inf` with it.
#[test]
fn an_outlier_threshold_not_above_0_is_refused_with_what_to_set() {
    let sgd = |model: &str| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "sgd", "loss": "epsilon_insensitive"{model}}},
                "targets": ["y"], "features": ["x"], "half_life": 10}}"#
        ))
        .unwrap()
    };
    for of in [&pa as &dyn Fn(&str) -> Spec, &sgd] {
        for (bad, said) in [("0", "0"), ("-1.5", "-1.5"), (r#""nan""#, "NaN")] {
            let err = of(&format!(r#", "eps_outlier_threshold": {bad}"#))
                .check()
                .unwrap_err();
            let want = format!(
                r#"spec "m": eps_outlier_threshold must be above 0, but it is {said}. Set eps_outlier_threshold to a positive number of standard deviations, such as 10, or to inf to hold no target."#
            );
            assert!(err.contains(&want), "{err}");
        }
        for good in ["0.5", "10", r#""inf""#] {
            let mut spec = of(&format!(r#", "eps_outlier_threshold": {good}"#));
            assert_eq!(spec.check(), Ok(()), "{good}");
        }
    }
}
