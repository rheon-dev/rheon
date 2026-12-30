//! What a new bank refuses and a loaded state is spared (task 625 (3) and
//! (4); review 2026-12-05, IMP-02, THY-01): each refusal names
//! the setting and the way out, and a state 2.1.0 saved with one still
//! loads, re-saves byte for byte, and is told by a notice (rule 5, tier (a)).
use crate::spec::ModelKind;
use crate::{Bank, Span, Spec};

fn spec(json: &str) -> Spec {
    serde_json::from_str(json).unwrap()
}

/// `ewridge` over `x` with a column prior `pc` and `extra`.
fn column_prior(extra: &str) -> Spec {
    spec(&format!(
        r#"{{"name": "d", "model": {{"type": "ewridge", "coef_prior": "pc", "prior_weight": 5.0}},
            "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 100,
            "half_life": 50{extra}}}"#
    ))
}

/// A forward window's formula target, as the Python builder writes it.
const FWD: &str = r#"{"name": "fwd", "formula": ["-", ["rewm_mean", ["col", "mid"], {"closed": "right", "half_life": 2.0, "min_samples": 1, "window_size": 5.0}], ["col", "mid"]]}"#;

fn refused(specs: Vec<Spec>) -> String {
    let e = Bank::new(specs)
        .map(|_| ())
        .expect_err("refused for a new bank");
    e.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Task 626 lifted 625 (1)'s refusal: each held row keeps its own column
/// value, so a column prior goes beside every delay.
#[test]
fn a_column_prior_beside_a_delay_is_taken() {
    Bank::new(vec![column_prior("")]).expect("no delay");
    Bank::new(vec![column_prior(r#", "embargo": 5"#)]).expect("an embargo");
    Bank::new(vec![column_prior(r#", "label_clock": "lt""#)]).expect("label_clock");
    Bank::new(vec![spec(&format!(
        r#"{{"name": "d", "model": {{"type": "ewridge", "coef_prior": "pc", "prior_weight": 5.0}},
            "targets": [{FWD}], "features": ["x"], "clock": "t", "gap_cap": 100,
            "half_life": 50}}"#
    ))])
    .expect("a formula target");
}

/// A side over the forward target, and the test comparing two of them.
fn side(name: &str, half_life: f64) -> Spec {
    spec(&format!(
        r#"{{"name": "{name}", "model": {{"type": "ewridge"}}, "targets": [{FWD}],
            "features": ["x"], "clock": "t", "gap_cap": 100, "half_life": {half_life},
            "embargo": 5}}"#
    ))
}

#[test]
fn a_seqtest_whose_side_has_a_formula_target_is_refused() {
    let test = spec(
        r#"{"name": "c", "model": {"type": "seqtest", "a": "fast", "b": "slow"},
            "targets": ["fwd"], "features": [], "clock": "t", "gap_cap": 100, "embargo": 10}"#,
    );
    let e = refused(vec![side("fast", 5.0), side("slow", 50.0), test]);
    assert!(
        e.starts_with(
            r#"spec "c": seqtest a = "fast" has the formula target "fwd", which is known only once its window closes"#
        ),
        "{e}"
    );
    assert!(
        e.contains(
            "the test would count nothing on any row. Compare sides whose target is a column"
        ),
        "{e}"
    );
    assert!(e.contains("rheon.polars.stream.with_windows"), "{e}");
}

/// A parent and its child over the forward target, with `parent` and
/// `child` added to each.
fn pair(parent: &str, child: &str) -> Vec<Spec> {
    let one = |name: &str, model: &str, extra: &str| {
        let gap_cap = if extra.contains("gap_cap") {
            ""
        } else {
            r#", "gap_cap": 100"#
        };
        spec(&format!(
            r#"{{"name": "{name}", "model": {{"type": "ewridge"{model}}}, "targets": [{FWD}],
                "features": ["x"], "clock": "t", "half_life": 50, "embargo": 5{gap_cap}{extra}}}"#
        ))
    };
    vec![
        one("p", "", parent),
        one("c", r#", "prior_from": "p", "prior_weight": 5.0"#, child),
    ]
}

#[test]
fn a_prior_from_pair_with_windowed_targets_needs_one_clock_policy() {
    // The same policy: the same quantity, accepted.
    Bank::new(pair(r#", "group": "g""#, r#", "group": "g""#)).expect("same groups");
    // A pooled parent resolves the window across the groups.
    let e = refused(pair("", r#", "group": "g""#));
    assert!(
        e.starts_with(
            r#"spec "c": prior_from="p" shares the formula target "fwd", over a window operator"#
        ),
        "{e}"
    );
    assert!(
        e.contains(r#"the two differ: group is none on "p" and "g" on "c"."#),
        "{e}"
    );
    assert!(
        e.ends_with(
            r#"Give "p" the same group, clock, gap_cap, session, session_gap, restart_after_step_back and on_step_back as "c"."#
        ),
        "{e}"
    );
    // Every difference is named.
    let e = refused(pair(
        r#", "gap_cap": 50, "on_step_back": "skip""#,
        r#", "session": "s", "session_gap": "reset""#,
    ));
    assert!(
        e.contains(
            r#"gap_cap is 50 on "p" and 100 on "c"; session is none on "p" and "s" on "c"; session_gap is none on "p" and "reset" on "c"; on_step_back is "skip" on "p" and none on "c""#
        ),
        "{e}"
    );
}

#[test]
fn a_state_saved_with_a_refused_combination_loads_resaves_and_is_told() {
    // Built as 2.1.0 built it, without the refusals a load spares.
    let specs = pair("", r#", "group": "g""#);
    let saved = Bank::resuming(specs)
        .expect("2.1.0 took it")
        .save_bytes()
        .unwrap();
    let mut loaded = Bank::load_bytes(&saved, None).expect("a saved state loads");
    assert_eq!(
        loaded.save_bytes().unwrap(),
        saved,
        "and re-saves as it was"
    );
    let notices = loaded.take_notices();
    let said = |start: &str| {
        notices.iter().any(|n| {
            let n = n.split_whitespace().collect::<Vec<_>>().join(" ");
            n.starts_with(start)
                && n.ends_with("A state saved with it still loads; a new bank refuses it.")
        })
    };
    assert!(
        said(r#"spec "c": prior_from="p" shares the formula target"#),
        "{notices:?}"
    );
    // A new bank over the same specs is refused.
    assert!(Bank::new(loaded.specs().to_vec()).is_err());
}

/// A `merwe` `kalman` over `x` with `ukf_beta` given.
fn merwe(beta: f64) -> Vec<Spec> {
    vec![spec(&format!(
        r#"{{"name": "m", "model": {{"type": "kalman", "family": "binomial", "filter": "ukf",
            "ukf_rule": "merwe", "ukf_beta": {beta}, "q": [0.0001, 0.0001]}},
            "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 100,
            "half_life": 50}}"#
    ))]
}

/// Task 634 (review 2026-12-05, THY-06): `ukf_beta` below 0 can leave the
/// unscented update's posterior indefinite at any `ukf_alpha`, so a new bank
/// refuses it; 0 and above are taken. A state saved with one still loads,
/// re-saves as it was and is told, as 2.1.0 took it.
#[test]
fn a_negative_ukf_beta_is_refused_for_a_new_bank_and_spared_on_load() {
    Bank::new(merwe(0.0)).expect("ukf_beta = 0");
    Bank::new(merwe(2.0)).expect("ukf_beta = 2");
    let e = refused(merwe(-1.0));
    assert!(
        e.starts_with(r#"spec "m": ukf_beta is -1, below 0."#)
            && e.contains("Set ukf_beta to 0 or above"),
        "{e}"
    );
    let saved = Bank::resuming(merwe(-1.0))
        .expect("2.1.0 took it")
        .save_bytes()
        .unwrap();
    let mut loaded = Bank::load_bytes(&saved, None).expect("a saved state loads");
    assert_eq!(
        loaded.save_bytes().unwrap(),
        saved,
        "and re-saves as it was"
    );
    let notices = loaded.take_notices();
    assert!(
        notices.iter().any(|n| {
            let n = n.split_whitespace().collect::<Vec<_>>().join(" ");
            n.starts_with(r#"spec "m": ukf_beta is -1, below 0."#)
                && n.ends_with("A state saved with it still loads; a new bank refuses it.")
        }),
        "{notices:?}"
    );
}

/// `hmm` over two features under a `covariance_prior`.
fn regimes(prior: &str) -> Vec<Spec> {
    vec![spec(&format!(
        r#"{{"name": "h", "model": {{"type": "hmm", "n_components": 2, "precision_prior": 0.01,
            "means": [-2, -2, 2, 2], "covs": [1, 0, 0, 1, 1, 0, 0, 1],
            "covariance_prior": {prior}, "covariance_weight": 3}},
            "targets": [], "features": ["a", "b"], "half_life": 100}}"#
    ))]
}

/// A `covariance_prior` with a covariance where a variance is 0 is no
/// covariance: 2.2.0 took it and served no density. A new bank refuses it;
/// a state saved with one loads, re-saves as it was and is told.
#[test]
fn an_indefinite_covariance_prior_is_refused_for_a_new_bank_and_spared_on_load() {
    Bank::new(regimes("[0, 0, 0, 0]")).expect("no prior scatter");
    Bank::new(regimes("[1, 0, 0, 0]")).expect("one feature's alone");
    let why = r#"spec "h": the matrix in covariance_prior must be positive semidefinite, but entry (0, 1) is 1"#;
    let e = refused(regimes("[0, 1, 1, 0]"));
    assert!(e.starts_with(why), "{e}");
    let saved = Bank::resuming(regimes("[0, 1, 1, 0]"))
        .expect("2.2.0 took it")
        .save_bytes()
        .unwrap();
    let mut loaded = Bank::load_bytes(&saved, None).expect("a saved state loads");
    assert_eq!(loaded.save_bytes().unwrap(), saved);
    let notices = loaded.take_notices();
    assert!(
        notices.iter().any(|n| n.starts_with(why)
            && n.ends_with("A state saved with it still loads; a new bank refuses it.")),
        "{notices:?}"
    );
}

/// One spec `s` over `x` (and `z` where the model reads two features), with
/// `model`'s fields and the spec's own `extra`.
fn over(features: &str, targets: &str, model: &str, extra: &str) -> Spec {
    spec(&format!(
        r#"{{"name": "s", "model": {{{model}}}, "targets": {targets},
            "features": {features}{extra}}}"#
    ))
}

/// Each setting a release took, saved and went on under, and a later one
/// refuses: the nearest setting a new bank takes, the one it refuses, and
/// the words. The saved bank of the second loads, re-saves as it was and is
/// told.
#[test]
fn a_setting_a_release_saved_is_refused_for_a_new_bank_and_spared_on_load() {
    let ridge = |extra: &str| {
        over(
            r#"["x"]"#,
            r#"["y"]"#,
            r#""type": "ewridge", "window_size": 30"#,
            &format!(r#", "clock": "t", "gap_cap": 100, "half_life": "inf"{extra}"#),
        )
    };
    let logistic = |extra: &str| {
        over(
            r#"["x"]"#,
            r#"["y"]"#,
            r#""type": "ftrl", "loss": "logistic""#,
            &format!(r#", "half_life": 50{extra}"#),
        )
    };
    let corr = |model: &str| {
        over(
            r#"["x", "z"]"#,
            "[]",
            &format!(r#""type": "corrchange", {model}"#),
            "",
        )
    };
    let regimes = |rows: u64| {
        over(
            r#"["x", "z"]"#,
            "[]",
            &format!(
                r#""type": "hmm", "n_components": 2, "precision_prior": 0.01,
                    "warm_rows": {rows}"#
            ),
            r#", "half_life": 100"#,
        )
    };
    let kernel = |iv: u64| {
        over(
            r#"["x"]"#,
            "[]",
            &format!(
                r#""type": "rcov", "kind": "kernel", "block_rows": 100, "noise_stride": 4, "iv_stride": {iv}"#
            ),
            r#", "group": "g", "group_close": "monotone""#,
        )
    };
    let shape = |levels: &str| {
        over(
            "[]",
            r#"["y"]"#,
            &format!(r#""type": "dist_fit", {levels}"#),
            r#", "half_life": 50"#,
        )
    };
    let runs = |obs: &str| {
        over(
            r#"["x"]"#,
            "[]",
            &format!(
                r#""type": "bocpd", "obs_var": [{obs}], "covariance_prior": [1e-150], "mean_prior": [0.0]"#
            ),
            "",
        )
    };
    let cases = [
        (
            ridge(r#", "embargo": 29"#),
            ridge(r#", "embargo": 30"#),
            "window_size is 30, no longer than embargo 30",
        ),
        (
            logistic(r#", "emit_calibration": true"#),
            logistic(r#", "emit_specification": true"#),
            "emit_specification",
        ),
        (
            logistic(""),
            logistic(r#", "emit_tails": true"#),
            "emit_tails",
        ),
        (
            corr(r#""kind": "monitor", "window_rows": 1000"#),
            corr(r#""kind": "monitor", "window_rows": 100000000"#),
            "64 MiB",
        ),
        (
            corr(r#""kind": "window", "window_rows": 20, "n_perm": 19"#),
            corr(r#""kind": "window", "window_rows": 20, "n_perm": 18"#),
            "n_perm = 18 draws are too few",
        ),
        (
            corr(r#""kind": "sequential", "window_rows": 20, "monitor_rows": 4"#),
            corr(r#""kind": "sequential", "window_rows": 20, "monitor_rows": 3"#),
            "monitor_rows of at least 4",
        ),
        (regimes(200), regimes(1_000_000_000), "seed the states"),
        (kernel(5), kernel(4), "iv_stride must be greater"),
        (
            shape(r#""quantiles": [1e-300, 0.5]"#),
            shape(r#""quantiles": [1e-320, 0.5]"#),
            "each of quantiles must be a level",
        ),
        (
            shape(r#""quantiles": [0.5], "es_levels": [1e-300]"#),
            shape(r#""quantiles": [0.5], "es_levels": [1e-320]"#),
            "each of es_levels must be a level",
        ),
        (runs("1e-150"), runs("1e-160"), "not a normal double"),
    ];
    for (taken, refuse, why) in cases {
        if let Err(e) = Bank::new(vec![taken]) {
            panic!("{why}: the neighbour is taken: {e}");
        }
        let e = refused(vec![refuse.clone()]);
        assert!(e.starts_with(r#"spec "s":"#) && e.contains(why), "{e}");
        let saved = Bank::resuming(vec![refuse])
            .unwrap_or_else(|e| panic!("{why}: a release took it: {e}"))
            .save_bytes()
            .unwrap();
        let mut loaded = Bank::load_bytes(&saved, None)
            .unwrap_or_else(|e| panic!("{why}: a saved state loads: {e}"));
        assert_eq!(loaded.save_bytes().unwrap(), saved, "{why}");
        let notices = loaded.take_notices();
        assert!(
            notices.iter().any(|n| {
                let n = n.split_whitespace().collect::<Vec<_>>().join(" ");
                n.contains(why)
                    && n.ends_with("A state saved with it still loads; a new bank refuses it.")
            }),
            "{why}: {notices:?}"
        );
    }
}

/// The kinds that take `outlier_threshold` and keep a `window_size`, each
/// with what else it needs of its own.
const WINDOWED: [(&str, &str); 10] = [
    ("ewridge", ""),
    ("lasso", r#", "penalties": [0.1]"#),
    (
        "ew_class",
        r#", "classes": ["a", "b"], "precision_prior": 1.0"#,
    ),
    ("expectile", r#", "expectile": 0.5"#),
    ("ar", r#", "lags": 2"#),
    ("isotonic", ""),
    ("vector_ar", r#", "lags": 1"#),
    ("krls", ""),
    ("knn_regressor", ""),
    ("knn_classifier", r#", "classes": ["a", "b"]"#),
];

/// A `window_size` of a spec's model, where it has the key.
fn window_of(m: &mut ModelKind) -> Option<&mut Option<Span>> {
    match m {
        ModelKind::EwRidge { window_size, .. }
        | ModelKind::Lasso { window_size, .. }
        | ModelKind::EwClass { window_size, .. }
        | ModelKind::Expectile { window_size, .. }
        | ModelKind::Ar { window_size, .. }
        | ModelKind::Isotonic { window_size, .. } => Some(window_size),
        ModelKind::VectorAr(v) => Some(&mut v.window_size),
        ModelKind::Krls(k) => Some(&mut k.window_size),
        ModelKind::KnnRegressor(k) => Some(&mut k.window_size),
        ModelKind::KnnClassifier(k) => Some(&mut k.window_size),
        _ => None,
    }
}

/// No kind that judges its rows (`outlier_threshold`) is taken with a window
/// of no length, of a negative one, without end or not a number, nor with
/// one of no rows: not by the spec's check, a new bank, a stream built past
/// both, or a load of a state that holds one. So the ranges such a kind
/// keeps never read one (`Spec::outlier_decay`).
#[test]
fn a_window_of_no_finite_length_is_refused_at_every_door() {
    let made = |kind: &str, more: &str| -> Spec {
        let (features, targets) = match kind {
            "ar" => ("[]", r#"["y"]"#),
            "vector_ar" => ("[]", r#"["y", "z"]"#),
            _ => (r#"["x"]"#, r#"["y"]"#),
        };
        spec(&format!(
            r#"{{"name": "w", "model": {{"type": "{kind}"{more}}}, "targets": {targets},
                "features": {features}, "clock": "t", "gap_cap": 9, "half_life": "inf",
                "outlier_threshold": 5.0}}"#
        ))
    };
    let refused_everywhere = |bad: &Spec, good: &Spec, key: &str| {
        let what = format!("{:?}", bad.model);
        let words = |e: String| assert!(e.contains(key), "{what}: {e}");
        words(bad.clone().check().expect_err(&what));
        words(refused(vec![bad.clone()]));
        assert!(crate::Stream::new(bad).is_err(), "{what}");
        let mut saved = Bank::new(vec![good.clone()]).unwrap();
        saved.specs[0] = bad.clone();
        let bytes = saved.save_bytes().unwrap();
        words(Bank::load_bytes(&bytes, None).map(|_| ()).expect_err(&what));
        // Asked for by the caller too; a NaN is then no spec's equal.
        let asked = std::slice::from_ref(bad);
        assert!(Bank::load_bytes(&bytes, Some(asked)).is_err(), "{what}");
    };
    for (kind, more) in WINDOWED {
        let good = made(kind, &format!(r#"{more}, "window_size": 5.0"#));
        good.clone()
            .check()
            .unwrap_or_else(|e| panic!("{kind}: {e}"));
        for length in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.0, -0.0, -5.0] {
            let mut bad = good.clone();
            *window_of(&mut bad.model).unwrap() = Some(Span::Units(length));
            refused_everywhere(&bad, &good, "window_size");
        }
        // The kinds that count a window in rows too, on a row clock, where
        // a row is a unit.
        let rows = |n: usize| {
            let model = format!(r#"{{"type": "{kind}"{more}, "window_rows": {n}}}"#);
            serde_json::from_str::<ModelKind>(&model).map(|model| Spec {
                model,
                clock: None,
                gap_cap: None,
                ..good.clone()
            })
        };
        match (rows(5), rows(0)) {
            (Ok(good), Ok(bad)) => {
                good.clone()
                    .check()
                    .unwrap_or_else(|e| panic!("{kind}: {e}"));
                refused_everywhere(&bad, &good, "window_rows");
            }
            (Err(e), _) | (_, Err(e)) => {
                assert!(e.to_string().contains("unknown field `window_rows`"), "{e}")
            }
        }
    }
    // A run's TOML, which writes each of them plainly, before a new bank and
    // before one it loads.
    for length in ["inf", "-inf", "nan", "0", "0.0", "-5.0"] {
        for state in ["", r#"load_state = "none.state""#] {
            let text = format!(
                r#"
                input = "in.parquet"
                output = "out.parquet"
                {state}
                [[specs]]
                name = "w"
                targets = ["y"]
                features = ["x"]
                half_life = 50.0
                outlier_threshold = 5.0
                model = {{ type = "ewridge", window_size = {length} }}
                "#
            );
            let run: crate::RunConfig = toml::from_str(&text).unwrap();
            let e = run.validate().expect_err(length);
            assert!(e.contains("window_size must be"), "{length} {state}: {e}");
        }
    }
    // The list holds every such kind: any other with the key judges no row.
    for kind in ModelKind::KINDS {
        let needs = match *kind {
            "power_variation" => r#", "terms": [["v", [1.0, 1.0]]]"#,
            "ddsketch" => r#", "quantiles": [0.5]"#,
            "ewm_moments" => r#", "terms": {"m": {"x": 1}}"#,
            "spectral" => r#", "periods": [8.0]"#,
            _ => "",
        };
        let more = WINDOWED
            .iter()
            .find(|w| w.0 == *kind)
            .map_or(needs, |w| w.1);
        let text = format!(r#"{{"type": "{kind}"{more}, "window_size": 5.0}}"#);
        match serde_json::from_str::<ModelKind>(&text) {
            Ok(m) => assert_eq!(
                WINDOWED.iter().any(|w| w.0 == *kind),
                !format!("{:?}", m.outlier_parts()).starts_with("Neither"),
                "{kind}"
            ),
            Err(e) => assert!(
                e.to_string().contains("unknown field `window_size`"),
                "{kind}: {e}"
            ),
        }
    }
}
