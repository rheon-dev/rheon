//! Diagonal-target shrinkage forms (schema 74): a part of `state_fixtures.rs`,
//! kept apart to hold that file under the repository's size cap.

use super::*;

#[test]
fn the_diagonal_shrinkage_forms_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    let tag_of = |sh: &rmpv::Value| -> Option<String> {
        match sh {
            rmpv::Value::String(s) => s.as_str().map(str::to_string),
            rmpv::Value::Map(kv) => kv.first().and_then(|(k, _)| k.as_str()).map(str::to_string),
            _ => None,
        }
    };
    for (name, estimator, has_diag_fourth) in [
        ("ew_cov_lw_diag", "ledoit_wolf_diag", true),
        ("ew_cov_lw_diag_far", "ledoit_wolf_diag", true),
        ("ew_cov_oas_diag", "oas_diag", false),
        ("ew_cov_fixed_diag", "fixed_diag", false),
    ] {
        let v = decoded(name);
        let m = at(&v, &["model", "EwCovModel"]).unwrap_or_else(|| panic!("{name}"));
        let sh = at(m, &["cfg", "shrinkage"]).unwrap_or_else(|| panic!("{name}: no shrinkage"));
        assert_eq!(tag_of(sh).as_deref(), Some(estimator), "{name}");
        if estimator == "fixed_diag" {
            let intensity = at(sh, &["fixed_diag", "intensity"]).and_then(rmpv::Value::as_f64);
            assert!(intensity.is_some_and(|s| s > 0.0 && s < 1.0), "{name}");
        }
        let st = at(m, &["shrink"]).unwrap_or_else(|| panic!("{name}: no shrink state"));
        let kish = at(st, &["kish"]).and_then(rmpv::Value::as_f64);
        assert!(kish.is_some_and(|n| n > 1.0), "{name}: kish {kish:?}");
        let f = at(st, &["fourth"]).unwrap_or_else(|| panic!("{name}: no fourth"));
        assert!(
            f.is_nil(),
            "{name}: diagonal shrinkage should not keep identity fourth"
        );
        let df = at(st, &["diag_fourth"]);
        if has_diag_fourth {
            let df = df.unwrap_or_else(|| panic!("{name}: missing diag_fourth"));
            assert!(held(df) >= 2, "{name}: diag_fourth is empty");
        } else {
            assert!(df.is_none(), "{name}: unexpected diag_fourth");
        }
    }
    // `ew_cov_lw_diag_far` writes per-feature exponents `s` with s[0] > 0;
    // ordinary `ew_cov_lw_diag` omits `s`.
    let far = decoded("ew_cov_lw_diag_far");
    let far_s = at(&far, &["model", "EwCovModel", "shrink", "diag_fourth", "s"])
        .and_then(rmpv::Value::as_array)
        .expect("ew_cov_lw_diag_far: missing diag_fourth.s");
    assert!(
        far_s
            .first()
            .and_then(rmpv::Value::as_i64)
            .is_some_and(|s| s > 0),
        "ew_cov_lw_diag_far: expected positive exponent for feature 0, got {far_s:?}"
    );
    let plain = decoded("ew_cov_lw_diag");
    assert!(
        at(
            &plain,
            &["model", "EwCovModel", "shrink", "diag_fourth", "s"]
        )
        .is_none(),
        "ew_cov_lw_diag: ordinary values should omit diag_fourth.s"
    );

    // Classifier diagonal shrinkage forms.
    for (name, estimator, has_diag_fourth) in [
        ("ew_class_tied_lw_diag", "ledoit_wolf_diag", true),
        ("ew_class_full_oas_diag", "oas_diag", false),
    ] {
        let v = decoded(name);
        let m = at(&v, &["model", "EwClass"]).unwrap_or_else(|| panic!("{name}"));
        let sh = at(m, &["cfg", "shrinkage"]).unwrap_or_else(|| panic!("{name}: no shrinkage"));
        assert_eq!(tag_of(sh).as_deref(), Some(estimator), "{name}");
        let states = at(m, &["shrink"])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: no shrink states"));
        assert_eq!(states.len(), 3, "{name}");
        for st in states {
            let kish = at(st, &["kish"]).and_then(rmpv::Value::as_f64);
            assert!(kish.is_some_and(|n| n > 1.0), "{name}: kish {kish:?}");
            let f = at(st, &["fourth"]).unwrap_or_else(|| panic!("{name}: no fourth"));
            assert!(f.is_nil(), "{name}");
            let df = at(st, &["diag_fourth"]);
            if has_diag_fourth {
                let df = df.unwrap_or_else(|| panic!("{name}: missing diag_fourth"));
                assert!(held(df) >= 2, "{name}: diag_fourth is empty");
            } else {
                assert!(df.is_none(), "{name}: unexpected diag_fourth");
            }
        }
    }
}
