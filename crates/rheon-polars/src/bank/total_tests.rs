//! The bank's total: the bytes a fresh group is counted at, and the cap's
//! accessor.
use super::*;

fn spec(extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "t", "model": {{"type": "ewridge", "ridge": 0.5}},
            "targets": ["y"], "features": ["x0", "x1"],
            "half_life": 4.0, "group": "g", "embargo": 3.0{extra}}}"#
    ))
    .unwrap()
}

/// A fresh group is counted at its stream's bytes and the parts its settings
/// size, but not the rows `max_held_rows` holds, which are counted as they
/// are held: two specs apart only in that setting are counted alike, and a
/// setting that sizes a part adds to it.
#[test]
fn a_fresh_group_is_counted_without_the_held_rows_part() {
    let few = fresh_group_bytes(&spec(r#", "max_held_rows": 6"#));
    let many = fresh_group_bytes(&spec(r#", "max_held_rows": 600"#));
    assert_eq!(few, many);
    let parts = spec(r#", "max_held_rows": 6, "emit_robust_se": true"#).settings_parts();
    let held = parts.iter().find(|p| p.0 == "max_held_rows").unwrap().1;
    let other: u64 = parts
        .iter()
        .filter(|p| p.0 != "max_held_rows")
        .map(|p| p.1)
        .sum();
    assert!(held > 0 && other > 0, "{parts:?}");
    let with = fresh_group_bytes(&spec(r#", "max_held_rows": 6, "emit_robust_se": true"#));
    assert!(with >= few + other, "{with} {few} {other}");
    assert!(with < few + other + held, "{with} {few} {other} {held}");
}

/// The cap as the caller set it: none by default, then the number given.
#[test]
fn the_total_cap_reads_back_as_set() {
    let mut bank = Bank::new(vec![spec("")]).unwrap();
    assert_eq!(bank.max_total_bytes(), None);
    bank.set_max_total_bytes(Some(123_456.0)).unwrap();
    assert_eq!(bank.max_total_bytes(), Some(123_456.0));
    bank.set_max_total_bytes(None).unwrap();
    assert_eq!(bank.max_total_bytes(), None);
}

/// The kinds whose new model holds large arrays are counted from their
/// settings, an instance each: the model's own figure, and none for another
/// kind.
#[test]
fn a_large_models_bytes_are_read_from_its_settings() {
    use rheon_core::Hmm;
    let of = |model: &str, targets: &str, half_life: &str| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "t", "model": {model}, "targets": {targets},
                "features": ["x0", "x1"], "half_life": {half_life}}}"#
        ))
        .unwrap()
    };
    let hmm = |more: &str| {
        format!(r#"{{"type": "hmm", "n_components": 3, "precision_prior": 0.1{more}}}"#)
    };
    let hst = r#"{"type": "half_space_trees"}"#;
    let lam = rheon_core::Decay::Lam(1.0);
    let ar = of(r#"{"type": "ar", "lags": 5}"#, r#"["y"]"#, "4.0");
    let var = of(
        r#"{"type": "vector_ar", "lags": 2}"#,
        r#"["y", "z"]"#,
        "4.0",
    );
    let trees = of(hst, "[]", "4.0");
    let cases = [
        (of(&hmm(""), "[]", "4.0"), Hmm::chain_bytes(3, 2)),
        (
            of(&hmm(r#", "smooth_lag": 7"#), "[]", "4.0"),
            Hmm::chain_bytes(3, 2) + Hmm::smoother_bytes(3, 7, false),
        ),
        // The intercept, two features and two lags.
        (
            of(
                &hmm(r#", "targets": ["y"], "order": 2, "smooth_lag": 7"#),
                "[]",
                "4.0",
            ),
            Hmm::regression_bytes(3, 5, 2, true, true) + Hmm::smoother_bytes(3, 7, false),
        ),
        (
            ar.clone(),
            rheon_core::Ar::state_bytes(&crate::stream::ar_cfg(&ar, lam).unwrap()),
        ),
        (
            var.clone(),
            rheon_core::VectorAr::state_bytes(&crate::spec::vector_ar_cfg(&var, lam).unwrap()),
        ),
        (
            trees.clone(),
            crate::spec::half_space_trees_cfg(&trees, 0, 0)
                .unwrap()
                .state_bytes(),
        ),
    ];
    for (s, bytes) in cases {
        assert!(bytes > 1);
        assert_eq!(analytic_large_model_bytes(&s), Some(bytes), "{:?}", s.model);
    }
    let two = of(&hmm(""), "[]", "[4.0, 8.0]");
    let both = Some(2 * Hmm::chain_bytes(3, 2));
    assert_eq!(analytic_large_model_bytes(&two), both);
    assert_eq!(analytic_large_model_bytes(&spec("")), None);
}

/// A fresh group whose model is past a MiB is counted at that figure, and
/// one under it at its state's encoded bytes, each with the parts the
/// settings size.
#[test]
fn a_fresh_groups_large_model_is_counted_from_its_settings() {
    let of = |lag: u64| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "t", "model": {{"type": "hmm", "n_components": 3,
                "precision_prior": 0.1, "smooth_lag": {lag}}},
                "features": ["x0", "x1"], "half_life": 4.0}}"#
        ))
        .unwrap()
    };
    let parts = |s: &Spec| s.settings_parts().iter().map(|p| p.1).sum::<u64>();
    let large = of(100_000);
    let model =
        rheon_core::Hmm::chain_bytes(3, 2) + rheon_core::Hmm::smoother_bytes(3, 100_000, false);
    assert!(model > 1 << 20);
    assert_eq!(fresh_group_bytes(&large), model + parts(&large));
    let small = of(2);
    let state = Stream::new_for(&small, 0).unwrap().save();
    let encoded = rmp_serde::to_vec(&state).unwrap().len() as u64;
    assert_eq!(fresh_group_bytes(&small), encoded + parts(&small));
}
