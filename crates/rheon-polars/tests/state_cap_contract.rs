//! `max_state_bytes`, one key a group's state is held to (review 584, CC4
//! and P5-1), held over `ModelKind::KINDS` rather than lists kept by hand: a
//! kind takes the key exactly where its spec says the model does, the cap
//! reaches every part of the model the data sizes, a cap given for a
//! diagnostic is never handed to a model that refuses it, and a cap is a
//! setting of the run -- a state saved under one goes on under another, one
//! past the caller's is refused at the load in the cap's own words, and a
//! chunk that would pass it is refused whole with the bank as it was. And the
//! bank's total, `max_total_bytes` (P5-4).

use polars::prelude::*;
use rheon_codec::BankFiles;
use rheon_core::Hawkes;
use rheon_polars::{Bank, ModelKind, Spec, Stream};

/// A model block for every kind, each a spec that builds on two features
/// `x0`, `x1` (or none, for the kinds that read the target alone) and a
/// target `y`.
const KINDS: &[&str] = &[
    r#"{"type": "ewridge", "ridge": 1e-6}"#,
    r#"{"type": "lasso", "penalties": [0.1]}"#,
    r#"{"type": "kalman", "coef_half_life": 100.0}"#,
    r#"{"type": "huber"}"#,
    r#"{"type": "quantile", "quantile": 0.5}"#,
    r#"{"type": "ftrl"}"#,
    r#"{"type": "sgd", "learning_rate": 0.01}"#,
    r#"{"type": "fm"}"#,
    r#"{"type": "pa"}"#,
    r#"{"type": "holt"}"#,
    r#"{"type": "rls"}"#,
    r#"{"type": "ew_cov", "stats": ["mean"]}"#,
    r#"{"type": "kmeans", "n_clusters": 2}"#,
    r#"{"type": "gmm", "n_components": 2}"#,
    r#"{"type": "micro", "eps": 1.0}"#,
    r#"{"type": "ew_class", "classes": ["a", "b"], "precision_prior": 1.0}"#,
    r#"{"type": "seqtest"}"#,
    r#"{"type": "marginal"}"#,
    r#"{"type": "deco"}"#,
    r#"{"type": "rcov", "block_rows": 100}"#,
    r#"{"type": "hmm", "n_components": 2, "precision_prior": 0.1}"#,
    r#"{"type": "corrchange", "window_rows": 20}"#,
    r#"{"type": "bocpd"}"#,
    r#"{"type": "audit"}"#,
    r#"{"type": "glm"}"#,
    r#"{"type": "hawkes", "kernel_decays": [1.0, 5.0]}"#,
    r#"{"type": "expectile", "expectile": 0.9}"#,
    r#"{"type": "garch"}"#,
    r#"{"type": "dist_fit", "quantiles": [0.1, 0.9], "es_levels": [0.05]}"#,
    r#"{"type": "dcc"}"#,
    r#"{"type": "realized"}"#,
    r#"{"type": "pca"}"#,
    r#"{"type": "power_variation", "terms": [{"name": "rv", "powers": [2.0]}]}"#,
    r#"{"type": "tdigest", "quantiles": [0.25]}"#,
    r#"{"type": "ddsketch", "quantiles": [0.25]}"#,
    r#"{"type": "ewm_moments", "terms": {"m2": {"x0": 2}}}"#,
    r#"{"type": "ar", "lags": 2}"#,
    r#"{"type": "spectral", "periods": [8.0]}"#,
    r#"{"type": "isotonic"}"#,
    r#"{"type": "vector_ar", "lags": 1}"#,
    r#"{"type": "krls"}"#,
    r#"{"type": "dependence"}"#,
    r#"{"type": "hoeffding_tree_classifier", "classes": ["a", "b"]}"#,
    r#"{"type": "hoeffding_tree_regressor"}"#,
    r#"{"type": "amf_classifier", "classes": ["a", "b"]}"#,
    r#"{"type": "amf_regressor"}"#,
    r#"{"type": "hat_classifier", "classes": ["a", "b"]}"#,
    r#"{"type": "hat_regressor"}"#,
    r#"{"type": "sgt_classifier", "classes": ["a", "b"]}"#,
    r#"{"type": "sgt_regressor"}"#,
    r#"{"type": "amrules"}"#,
    r#"{"type": "arf_classifier", "classes": ["a", "b"]}"#,
    r#"{"type": "arf_regressor"}"#,
    r#"{"type": "online_bagging_classifier", "classes": ["a", "b"], "base": {"type": "hoeffding_tree_classifier"}}"#,
    r#"{"type": "online_bagging_regressor", "base": {"type": "hoeffding_tree_regressor"}}"#,
    r#"{"type": "online_boosting_classifier", "classes": ["a", "b"], "base": {"type": "hoeffding_tree_classifier"}}"#,
    r#"{"type": "knn_regressor", "window_rows": 20}"#,
    r#"{"type": "knn_classifier", "classes": ["a", "b"], "window_rows": 20}"#,
    r#"{"type": "multinomial", "classes": ["a", "b", "c"]}"#,
    r#"{"type": "ordinal", "classes": ["a", "b", "c"]}"#,
    r#"{"type": "bandit", "arms": ["a", "b"]}"#,
    r#"{"type": "half_space_trees"}"#,
    r#"{"type": "random_cut_forest"}"#,
    r#"{"type": "sarima", "order": [1, 0, 0]}"#,
    r#"{"type": "dynamic_factor", "n_factors": 1}"#,
    r#"{"type": "tobit", "left": 0.0}"#,
];

/// The spec of `model` with the further top-level keys `extra`: two
/// features `x0`, `x1` and a target `y`, or what the kind reads in their
/// place, at a half-life where the kind decays.
fn spec(model: &str, extra: &str) -> Result<Spec, String> {
    let is = |k: &str| model.contains(&format!("\"{k}\""));
    let features = if [
        "holt",
        "hawkes",
        "garch",
        "dist_fit",
        "dcc",
        "realized",
        "power_variation",
        "tdigest",
        "ddsketch",
        "spectral",
        "seqtest",
        "dynamic_factor",
    ]
    .iter()
    .any(|k| is(k))
    {
        "[]"
    } else if is("isotonic") {
        r#"["x0"]"#
    } else {
        r#"["x0", "x1"]"#
    };
    let targets = if is("bandit") {
        r#"["y", "arm"]"#
    } else if is("dcc") || is("dynamic_factor") {
        r#"["y", "z"]"#
    } else {
        r#"["y"]"#
    };
    let undecayed = [
        "sarima",
        "dynamic_factor",
        "bocpd",
        "audit",
        "garch",
        "tdigest",
        "hoeffding_tree_classifier",
        "hoeffding_tree_regressor",
        "amf_classifier",
        "amf_regressor",
        "hat_classifier",
        "hat_regressor",
        "sgt_classifier",
        "sgt_regressor",
        "amrules",
        "arf_classifier",
        "arf_regressor",
        "online_bagging_classifier",
        "online_bagging_regressor",
        "online_boosting_classifier",
        "half_space_trees",
        "random_cut_forest",
        "corrchange",
        "seqtest",
        "rcov",
    ];
    let decay = if undecayed.iter().any(|k| is(k)) {
        ""
    } else {
        r#""half_life": 50.0, "#
    };
    let close = if is("rcov") {
        r#""group": "g", "group_close": "monotone", "#
    } else {
        ""
    };
    serde_json::from_str(&format!(
        r#"{{"name": "s", "model": {model}, "targets": {targets}, "features": {features},
            {decay}{close}{extra}"lam": null}}"#
    ))
    .map_err(|e| format!("{model}: {e}"))
}

/// Every kind takes `max_state_bytes` exactly where its spec says its model
/// does (`takes_model_max_state_bytes` and `model_state_cap`, the one
/// resolver), and a model that takes it holds every part of its state the
/// data sizes to that cap; a kind whose spec builds without the key is
/// refused it, naming it, where its model takes none.
#[test]
fn every_kind_takes_the_cap_exactly_where_its_spec_says() {
    let cap: u64 = 3 << 20;
    let mut seen = Vec::new();
    for model in KINDS {
        let plain = spec(model, "").unwrap();
        seen.push(plain.model.kind_name());
        if let Err(e) = Bank::new(vec![plain]) {
            panic!("{model}: the minimal spec does not build: {e}");
        }
        let given = spec(model, &format!(r#""max_state_bytes": {cap}, "#)).unwrap();
        let takes = given.model.takes_model_max_state_bytes() && given.model_state_cap().is_some();
        // A spec whose settings size a part of its state takes the cap for
        // that part, its model taking none (`lasso`'s penalties: review
        // 2026-12-05, IMP-05).
        let parts = !given.settings_parts().is_empty();
        let built = Bank::new(vec![given.clone()]);
        match &built {
            Ok(_) => assert!(
                takes || parts,
                "{model}: took a cap its spec says it does not"
            ),
            Err(e) => {
                assert!(
                    !takes && !parts,
                    "{model}: refused a cap its spec says it takes: {e}"
                );
                assert!(e.contains("max_state_bytes"), "{model}: {e}");
            }
        }
        if takes {
            let stream = Stream::new_for(&given, 0).unwrap();
            for (_, m) in &stream.models {
                if let Some((_, c)) = m.held_state() {
                    assert!(
                        m.may_warn_state_cap(),
                        "{model}: held_state without may_warn_state_cap"
                    );
                    assert_eq!(c, cap, "{model}: the model holds its state to {c}");
                }
            }
        }
    }
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), ModelKind::KINDS.len(), "{seen:?}");
}

/// Each kind's form whose state the data sizes, on a clock: the cap given
/// on the spec is the one its model holds that state to, as it is built and
/// as a load sets it again (`OnlineModel::set_state_cap`).
const DATA_SIZED: &[&str] = &[
    r#"{"type": "hawkes", "kernel_decays": [1.0, 5.0], "window_size": 10.0}"#,
    r#"{"type": "expectile", "expectile": 0.9, "window_size": 10.0}"#,
    r#"{"type": "realized", "window_size": 10.0}"#,
    r#"{"type": "power_variation", "terms": [{"name": "rv", "powers": [2.0]}], "window_size": 10.0}"#,
    r#"{"type": "ewm_moments", "terms": {"m2": {"x0": 2}}, "window_size": 10.0}"#,
    r#"{"type": "isotonic"}"#,
    r#"{"type": "ddsketch", "quantiles": [0.25]}"#,
    r#"{"type": "krls", "window_size": 10.0}"#,
    r#"{"type": "knn_regressor", "window_size": 10.0}"#,
    r#"{"type": "knn_classifier", "classes": ["a", "b"], "window_size": 10.0}"#,
    r#"{"type": "dependence", "window_size": 10.0}"#,
    r#"{"type": "glm", "refit_span": 10.0}"#,
    r#"{"type": "huber", "huber_refit_span": 10.0}"#,
    r#"{"type": "quantile", "quantile": 0.5, "quantile_refit_span": 10.0}"#,
    r#"{"type": "garch", "warm_span": 10.0}"#,
    r#"{"type": "kmeans", "n_clusters": 2, "warm_span": 10.0}"#,
    r#"{"type": "hmm", "n_components": 2, "precision_prior": 0.1, "warm_span": 10.0}"#,
    r#"{"type": "bocpd", "warm_span": 10.0}"#,
    r#"{"type": "corrchange", "window_size": 10.0}"#,
];

#[test]
fn every_data_sized_state_is_held_to_the_spec_s_cap() {
    let cap: u64 = 3 << 20;
    for model in DATA_SIZED {
        let mut given = spec(
            model,
            &format!(r#""clock": "t", "gap_cap": 1e9, "max_state_bytes": {cap}, "#),
        )
        .unwrap();
        if model.contains("window_size") && !model.contains("corrchange") {
            // A window forgets by its edge alone.
            given.half_life = serde_json::from_str(r#""inf""#).unwrap();
        }
        Bank::new(vec![given.clone()]).unwrap_or_else(|e| panic!("{model}: {e}"));
        let mut stream = Stream::new_for(&given, 0).unwrap();
        let mut held = 0;
        for (_, m) in &mut stream.models {
            let (_, c) = m
                .held_state()
                .unwrap_or_else(|| panic!("{model}: no state the data sizes"));
            assert!(
                m.may_warn_state_cap(),
                "{model}: held_state without may_warn_state_cap"
            );
            assert_eq!(c, cap, "{model}");
            // A load sets the caller's cap again.
            m.set_state_cap(Some(cap / 2));
            assert_eq!(m.held_state().unwrap().1, cap / 2, "{model}");
            held += 1;
        }
        assert!(held > 0, "{model}");
    }
}

/// A cap given for a diagnostic -- here the clocked calibration's rings and
/// the feature KS -- is the diagnostic's, and a kind whose model takes no
/// cap of its own is never handed it (review 584, P3-4: `sgd` under its
/// default loss was told to raise `max_state_bytes` and then refused it).
#[test]
fn a_cap_for_a_diagnostic_never_reaches_a_model_that_takes_none() {
    for loss in ["squared", "epsilon_insensitive", "poisson", "logistic"] {
        let extra = r#""feature_ks_window_rows": 20, "feature_ks_recent_rows": 10,
            "max_state_bytes": 4194304, "#;
        let s = spec(
            &format!(r#"{{"type": "sgd", "learning_rate": 0.01, "loss": "{loss}"}}"#),
            extra,
        )
        .unwrap();
        assert_eq!(s.model_state_cap(), None, "{loss}");
        let built = Bank::new(vec![s]);
        assert!(built.is_ok(), "{loss}: {:?}", built.err());
    }
}

/// A `hmm` half-life grid's smoothers are held to the cap the spec gives,
/// on both sides of it (review 584, P3-5: the model block's key alone was
/// read, so no cap on the spec moved the grid's).
#[test]
fn a_hmm_grid_s_smoothers_are_held_to_the_spec_s_cap() {
    // Two instances of `8·4·5002 + 16·5000` bytes each: 480,128 in all.
    let grid = |cap: u64| {
        spec(
            r#"{"type": "hmm", "n_components": 4, "precision_prior": 0.1, "smooth_lag": 5000}"#,
            &format!(r#""max_state_bytes": {cap}, "#),
        )
        .map(|mut s| {
            s.half_life = None;
            s
        })
        .unwrap()
    };
    let with_grid = |cap: u64| {
        let mut s = grid(cap);
        s.half_life = serde_json::from_str("[50.0, 200.0]").unwrap();
        s
    };
    assert!(Bank::new(vec![with_grid(1 << 20)]).is_ok());
    let e = Bank::new(vec![with_grid(400_000)]).err().unwrap();
    assert!(e.contains("past max_state_bytes of 400000"), "{e}");
}

fn burst(name: &str, from: usize, n: usize) -> DataFrame {
    let t: Vec<f64> = (from..from + n).map(|i| i as f64 * 0.01).collect();
    df!(
        "g" => vec![name; n],
        "t" => t,
        "e" => vec![1.0; n],
        "f" => vec![1.0; n]
    )
    .unwrap()
}

fn hawkes(cap: u64) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "h", "model": {{"type": "hawkes", "kernel_decays": [0.8, 4.0],
            "window_size": 1000.0}}, "targets": ["e", "f"], "features": [], "clock": "t",
            "group": "g", "half_life": "inf", "gap_cap": 1e9, "max_state_bytes": {cap},
            "min_weight": 0.0, "max_error_inflation": "inf"}}"#
    ))
    .unwrap()
}

/// A cap is a setting of the run, not of the fit (review 584, P5-1). A
/// chunk whose rows a clock window would take past the cap is refused whole,
/// found on a copy before any row is learned, so the bank is as it was and
/// saves; the state loads under a larger cap and takes the chunk, giving
/// what a bank built with that cap gives; and under a cap below what it
/// holds it is refused at the load in the cap's words, not as damage.
#[test]
fn a_bank_at_its_cap_saves_and_goes_on_under_a_larger_one() {
    let cap = Hawkes::clock_state_bytes(2, 2, 150);
    let mut bank = Bank::new(vec![hawkes(cap)]).unwrap();
    bank.fit_predict(&burst("a", 0, 100)).unwrap();
    let before = bank.save_bytes().unwrap();
    let e = bank
        .fit_predict(&burst("a", 100, 100))
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("refused the chunk and learned none of it"),
        "{e}"
    );
    assert!(e.contains(&format!("max_state_bytes of {cap}")), "{e}");
    // As it was: the same bytes, and a save.
    assert_eq!(bank.save_bytes().unwrap(), before);
    // Under a larger cap the state goes on, as a bank built with it does.
    let larger = Hawkes::clock_state_bytes(2, 2, 400);
    let mut resumed = Bank::load_bytes(&before, Some(&[hawkes(larger)])).unwrap();
    let got = resumed.fit_predict(&burst("a", 100, 100)).unwrap();
    let mut fresh = Bank::new(vec![hawkes(larger)]).unwrap();
    fresh.fit_predict(&burst("a", 0, 100)).unwrap();
    let want = fresh.fit_predict(&burst("a", 100, 100)).unwrap();
    assert_eq!(got, want);
    // Under a cap below what it holds: refused in the cap's words.
    let small = Hawkes::clock_state_bytes(2, 2, 50);
    let e = Bank::load_bytes(&before, Some(&[hawkes(small)]))
        .err()
        .unwrap();
    assert!(
        e.contains(&format!("above max_state_bytes of {small}")),
        "{e}"
    );
    assert!(!e.contains("damaged"), "{e}");
    // And the model itself reads the caller's cap after the load.
    let held = Hawkes::clock_state_bytes(2, 2, 100);
    assert!(Bank::load_bytes(&before, Some(&[hawkes(held)])).is_ok());
}

/// The bank's total over its groups (review 584, P5-4): a `max_total_bytes`
/// set refuses the chunk that would open groups past it, whole, the bank
/// left as it was; at its default it only notices; and it is a setting of
/// the run, not saved, so a load takes the caller's.
#[test]
fn the_bank_s_total_refuses_new_groups_past_a_cap_set_and_notices_at_its_default() {
    let s: Spec = serde_json::from_str(
        r#"{"name": "r", "model": {"type": "ewridge", "ridge": 1e-6}, "targets": ["y"],
            "features": ["x"], "group": "g", "half_life": 50.0, "min_weight": 2.0}"#,
    )
    .unwrap();
    let frame = |from: usize, n: usize| {
        let g: Vec<String> = (from..from + n).map(|i| format!("k{i}")).collect();
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
        df!("g" => g, "x" => x, "y" => y).unwrap()
    };
    let mut probe = Bank::new(vec![s.clone()]).unwrap();
    probe.fit_predict(&frame(0, 10)).unwrap();
    let ten = probe.total_bytes();
    assert!(ten > 0);
    // Room for about fifteen groups.
    let cap = ten as f64 * 1.5;
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    bank.set_max_total_bytes(Some(cap)).unwrap();
    bank.fit_predict(&frame(0, 10)).unwrap();
    let before = bank.save_bytes().unwrap();
    let e = bank.fit_predict(&frame(10, 10)).unwrap_err().to_string();
    assert!(e.contains("max_total_bytes"), "{e}");
    assert!(e.contains("learned none of it"), "{e}");
    assert_eq!(bank.save_bytes().unwrap(), before, "the bank is as it was");
    assert_eq!(bank.groups()[0].len(), 10);
    // Under no bound the same chunk runs; a load takes the caller's cap.
    let mut free = Bank::load_bytes(&before, None).unwrap();
    free.set_max_total_bytes(Some(f64::INFINITY)).unwrap();
    free.fit_predict(&frame(10, 10)).unwrap();
    // At the default, a bank past half of it says so once, and runs.
    let mut quiet = Bank::new(vec![s]).unwrap();
    quiet.fit_predict(&frame(0, 10)).unwrap();
    assert!(
        quiet
            .take_notices()
            .iter()
            .all(|n| !n.contains("max_total_bytes")),
        "a small bank says nothing of its total"
    );
    assert!(bank.set_max_total_bytes(Some(0.0)).is_err());
    assert!(bank.set_max_total_bytes(Some(f64::NAN)).is_err());
}

/// The rows a group holds until their labels are known (review 584,
/// P4a-8): held to a `max_state_bytes` the spec gives, the chunk that would
/// pass it refused whole, the bank as it was, at any chunking; with none
/// given they are said past a group's default, and run, as 2.0.0 ran them.
#[test]
fn rows_held_for_their_labels_are_held_to_the_spec_s_cap() {
    let make = |extra: &str| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "e", "model": {{"type": "ewridge", "ridge": 1e-6}}, "targets": ["y"],
                "features": ["x"], "clock": "t", "gap_cap": 1e9, "half_life": 50.0,
                "embargo": 5000.0, {extra}"min_weight": 2.0}}"#
        ))
        .unwrap()
    };
    let frame = |from: usize, n: usize| {
        let t: Vec<f64> = (from..from + n).map(|i| i as f64).collect();
        let x: Vec<f64> = t.iter().map(|v| (v * 0.37).sin()).collect();
        let y: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
        df!("t" => t, "x" => x, "y" => y).unwrap()
    };
    // Room for about a hundred held rows.
    let probe = Stream::new_for(&make(""), 0).unwrap();
    let cap = 100 * probe.held_row_bound(&make(""));
    let s = make(&format!(r#""max_state_bytes": {cap}, "#));
    for chunk in [7, 60, 500] {
        let mut bank = Bank::new(vec![s.clone()]).unwrap();
        let mut at = 0;
        let refused = loop {
            match bank.fit_predict(&frame(at, chunk)) {
                Ok(_) => at += chunk,
                Err(e) => break e.to_string(),
            }
            assert!(at < 2000, "never refused");
        };
        assert!(
            refused.contains("until their labels are known"),
            "{refused}"
        );
        assert!(refused.contains("learned none of it"), "{refused}");
        // The held rows never passed the cap.
        assert!(bank.save_bytes().is_ok());
    }
    // With no cap given: said once, and run.
    let mut bank = Bank::new(vec![make("")]).unwrap();
    let mut said = Vec::new();
    for at in (0..20_000).step_by(2_000) {
        bank.fit_predict(&frame(at, 2_000)).unwrap();
        said.extend(bank.take_notices());
    }
    let held: Vec<_> = said
        .iter()
        .filter(|n| n.contains("until their labels are known"))
        .collect();
    assert_eq!(held.len(), 1, "{said:#?}");
}

/// `window_budget` and `refit_budget` are settings of the run, not of the
/// fit (review 584, CC-A2), as `max_state_bytes` is: a state saved under one
/// loads under another and goes on as a bank built with it does, and a ring
/// past the caller's refusing budget is refused at the load in the budget's
/// words, not as damage.
#[test]
fn the_window_and_refit_budgets_are_settings_of_the_run() {
    let windowed = |mib: f64| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "w", "model": {{"type": "ewridge", "ridge": 1e-6, "window_size": 400.0,
                "window_budget": {{"refuse": {mib}}}}}, "targets": ["y"], "features": ["x"],
                "half_life": 50.0, "min_weight": 2.0}}"#
        ))
        .unwrap()
    };
    let frame = |from: usize, n: usize| {
        let x: Vec<f64> = (from..from + n).map(|i| (i as f64 * 0.37).sin()).collect();
        let y: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
        df!("x" => x, "y" => y).unwrap()
    };
    let mut bank = Bank::new(vec![windowed(1.0)]).unwrap();
    bank.fit_predict(&frame(0, 200)).unwrap();
    let saved = bank.save_bytes().unwrap();
    let mut resumed = Bank::load_bytes(&saved, Some(&[windowed(2.0)])).unwrap();
    let got = resumed.fit_predict(&frame(200, 100)).unwrap();
    let want = bank.fit_predict(&frame(200, 100)).unwrap();
    assert_eq!(got, want);
    let e = Bank::load_bytes(&saved, Some(&[windowed(1e-4)]))
        .err()
        .unwrap();
    assert!(e.contains("above the 0.0001 MiB it is loaded under"), "{e}");
    assert!(!e.contains("damaged"), "{e}");
    let huber = |mib: f64| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "h", "model": {{"type": "huber", "huber_refit_rows": 50,
                "refit_budget": {mib}}}, "targets": ["y"], "features": ["x"],
                "half_life": 50.0, "min_weight": 2.0}}"#
        ))
        .unwrap()
    };
    let mut bank = Bank::new(vec![huber(64.0)]).unwrap();
    bank.fit_predict(&frame(0, 20)).unwrap();
    let saved = bank.save_bytes().unwrap();
    let mut resumed = Bank::load_bytes(&saved, Some(&[huber(128.0)])).unwrap();
    assert_eq!(
        resumed.fit_predict(&frame(20, 60)).unwrap(),
        bank.fit_predict(&frame(20, 60)).unwrap()
    );
}

/// A spec that closes its groups on a session change is replayed span by
/// span on the pre-pass (review 584, CC-A2): a chunk whose second session
/// would take the fresh stream past its cap is refused whole, the bank as it
/// was, and the same rows in two chunks refuse at the same row.
#[test]
fn a_session_close_is_held_to_the_cap_on_the_pre_pass() {
    let cap = Hawkes::clock_state_bytes(2, 2, 150);
    let mut s = hawkes(cap);
    s.session = Some("s".into());
    s.group_close = Some("session".into());
    let frame = |sess: &str, from: usize, n: usize| {
        let mut f = burst("a", from, n);
        f.with_column(Column::new("s".into(), vec![sess; n]))
            .unwrap();
        f
    };
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    bank.fit_predict(&frame("d1", 0, 100)).unwrap();
    let before = bank.save_bytes().unwrap();
    // The first session closes at the second's first row; the second holds
    // more than the cap.
    let mut chunk = frame("d1", 100, 20);
    chunk.vstack_mut(&frame("d2", 120, 200)).unwrap();
    let e = bank.fit_predict(&chunk).unwrap_err().to_string();
    assert!(e.contains("learned none of it"), "{e}");
    assert_eq!(bank.save_bytes().unwrap(), before, "the bank is as it was");
}

/// A group's cap is the group's in all (review 584, X3-2): a grid of
/// half-lives shares it, as do the conformal p-value rings, the
/// calibration's clock rings and the rows held for their labels, after the
/// parts the settings size; each was held to the whole cap, so a grid of
/// eight held eight times it.
#[test]
fn a_group_s_parts_share_its_cap() {
    let cap = 1u64 << 20;
    let grid: Spec = serde_json::from_str(&format!(
        r#"{{"name": "h", "model": {{"type": "huber", "huber_refit_span": 50.0}},
            "targets": ["y"], "features": ["x"], "clock": "t",
            "half_life": [10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0],
            "max_state_bytes": {cap}}}"#
    ))
    .unwrap();
    assert_eq!(grid.model_state_cap(), Some(cap / 8));
    let mut with_p = grid.clone();
    with_p.emit_conformal_p = true;
    // The refit buffers over a span and the rings over a span refuse at
    // the cap, so they share one counter (task 611): each instance is
    // built within what is left beside the empty rings, over the instances
    // alone, and every part is held to the counter's line at run time.
    let rings = 8 * rheon_core::CONFORMAL_P_FIXED_BYTES;
    assert_eq!(with_p.model_state_cap(), Some((cap - rings) / 8));
    assert_eq!(with_p.model_run_cap(), Some(cap));
    assert_eq!(with_p.conformal_p_per_ring_cap(), cap);
    let words = with_p.cap_share_words().unwrap();
    assert!(
        words.contains("the 8 model instances' rows and the conformal p-value rings hold the rest"),
        "{words}"
    );
    // One part alone holds the whole cap, and no cap given shares nothing.
    let mut one = grid.clone();
    one.half_life = serde_json::from_str("10.0").unwrap();
    assert_eq!(one.model_state_cap(), Some(cap));
    assert!(one.cap_share_words().is_none());
    let mut free = grid;
    free.max_state_bytes = None;
    assert_eq!(free.model_state_cap(), None);
    // The feature KS rings are held by every instance.
    let ks: Spec = serde_json::from_str(
        r#"{"name": "k", "model": {"type": "ewridge"}, "targets": ["y"],
            "features": ["x0", "x1"], "half_life": [10.0, 20.0, 40.0, 80.0],
            "feature_ks_window_rows": 5000, "feature_ks_recent_rows": 100}"#,
    )
    .unwrap();
    let mut ks = ks;
    let e = ks.check().unwrap_err();
    assert!(e.contains("feature_ks_window_rows (5000)"), "{e}");
    ks.half_life = serde_json::from_str("10.0").unwrap();
    assert!(ks.check().is_ok());
}

/// A byte check that wraps (review 584, X3-4): settings whose bytes pass
/// `u64` once multiplied out were taken as a few bytes, and the state then
/// grew with no check, or the build asked for a vector of 2^62 and panicked.
/// Each is refused at the call, by name, and none panics.
#[test]
fn a_setting_past_the_byte_range_is_refused_not_wrapped() {
    let cases = [
        (
            r#"{"type": "isotonic", "window_rows": 288230376151711744}"#,
            r#"["x0"]"#,
        ),
        (
            r#"{"type": "realized", "window_rows": 2305843009213693952}"#,
            "[]",
        ),
        (
            r#"{"type": "power_variation", "terms": [{"name": "rv", "powers": [2.0]}],
                "window_rows": 1152921504606846976}"#,
            "[]",
        ),
        (
            r#"{"type": "garch", "warm_rows": 1152921504606846976}"#,
            "[]",
        ),
        (
            r#"{"type": "expectile", "expectile": 0.9, "window_rows": 737869762948382065}"#,
            r#"["x0"]"#,
        ),
        (
            r#"{"type": "holt", "seasonal_periods": 4611686018427387904, "seasonal": "add"}"#,
            "[]",
        ),
    ];
    for (model, features) in cases {
        let json = format!(
            r#"{{"name": "s", "model": {model}, "targets": ["y"], "features": {features},
                "half_life": "inf", "min_weight": 2.0}}"#
        );
        let Ok(mut s) = serde_json::from_str::<Spec>(&json) else {
            continue;
        };
        let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.check()));
        let mut e = got
            .unwrap_or_else(|_| panic!("panicked: {model}"))
            .expect_err(model);
        if e.contains("half_life") {
            s.half_life = None;
            e = s.check().expect_err(model);
        }
        assert!(
            e.contains("max_state_bytes") || e.contains("at most"),
            "{model}: {e}"
        );
    }
}

/// Settings that sized the state against a count ceiling alone (review
/// 584, X3-3): `hmm`'s states, held to the bytes they take, and
/// `ewm_moments`' cap, held to the ceiling every kind's is.
#[test]
fn a_count_ceiling_is_not_the_only_bound() {
    let hmm = |k: usize| -> Result<(), String> {
        let features: Vec<String> = (0..50).map(|i| format!("\"x{i}\"")).collect();
        let mut s: Spec = serde_json::from_str(&format!(
            r#"{{"name": "h", "model": {{"type": "hmm", "n_components": {k},
                "precision_prior": 0.1}}, "features": [{}], "half_life": 50.0}}"#,
            features.join(", ")
        ))
        .unwrap();
        s.check()
    };
    let e = hmm(1024).unwrap_err();
    assert!(e.contains("transition matrices"), "{e}");
    assert!(hmm(4).is_ok());
    let mut s: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewm_moments", "terms": {"m2": {"x0": 2}},
            "max_state_bytes": 1099511627776}, "features": ["x0"], "half_life": 10.0}"#,
    )
    .unwrap();
    // A byte cap has no ceiling of its own: the bank's total bounds it.
    s.check().unwrap();
    let mut bank = Bank::new(vec![s]).unwrap();
    let e = bank.set_max_total_bytes(None).unwrap_err();
    assert!(e.contains("Raise max_total_bytes"), "{e}");
}

/// A `prior_from` child that would exceed its state cap (via held rows or a
/// clocked conformal p-value ring) is caught by `cap_prepass` before any
/// layer learns, leaving both parent and child unmutated and `!bank.is_broken()`.
#[test]
fn prior_from_child_past_cap_is_refused_before_learning_and_not_broken() {
    let df = |start: usize, n: usize| {
        let t: Vec<f64> = (start..start + n).map(|i| i as f64).collect();
        let x: Vec<f64> = (start..start + n)
            .map(|i| (i as f64 * 0.17).sin())
            .collect();
        let y: Vec<f64> = x.iter().map(|&v| 1.0 + 2.0 * v).collect();
        let g: Vec<&str> = (start..start + n)
            .map(|i| if i % 2 == 0 { "a" } else { "b" })
            .collect();
        df! { "t" => t, "x" => x, "y" => y, "g" => g }.unwrap()
    };

    // Case 1: 3-layer chain (grandparent -> parent -> child) where the child's
    // embargo held-rows exceed its cap.
    let specs_held = |child_cap: u64| -> Vec<Spec> {
        vec![
            serde_json::from_str(
                r#"{"name": "gp", "model": {"type": "ewridge", "ridge": 0.1},
                    "targets": ["y"], "features": ["x"], "clock": "t",
                    "half_life": 50.0, "gap_cap": 1000.0, "embargo": 5000.0}"#,
            )
            .unwrap(),
            serde_json::from_str(
                r#"{"name": "parent", "model": {"type": "ewridge", "ridge": 0.1,
                    "prior_from": "gp", "prior_weight": 5.0},
                    "targets": ["y"], "features": ["x"], "clock": "t",
                    "half_life": 50.0, "gap_cap": 1000.0, "embargo": 5000.0}"#,
            )
            .unwrap(),
            serde_json::from_str(&format!(
                r#"{{"name": "child", "model": {{"type": "ewridge", "ridge": 0.1,
                    "prior_from": "parent", "prior_weight": 5.0}},
                    "targets": ["y"], "features": ["x"], "group": "g", "clock": "t",
                    "half_life": 50.0, "gap_cap": 1000.0, "embargo": 5000.0,
                    "max_state_bytes": {child_cap}}}"#
            ))
            .unwrap(),
        ]
    };
    let mut bank = Bank::new(specs_held(4_096)).unwrap();
    assert!(!bank.is_broken());
    bank.fit_predict(&df(0, 6)).unwrap();
    assert!(!bank.is_broken());
    let before = bank.save_bytes().unwrap();

    let err = bank.fit_predict(&df(6, 80)).unwrap_err().to_string();
    assert!(err.contains("child"), "{err}");
    assert!(err.contains("learned none of it"), "{err}");
    assert!(
        !bank.is_broken(),
        "pre-pass refusal must not mark bank broken"
    );
    assert_eq!(
        bank.save_bytes().unwrap(),
        before,
        "neither parent nor child may mutate on pre-pass refusal"
    );
    // Raising the cap on load lets the saved bank consume the same chunk.
    let mut raised = Bank::load_bytes(&before, Some(&specs_held(1 << 20))).unwrap();
    assert!(!raised.is_broken());
    raised.fit_predict(&df(6, 80)).unwrap();

    // Case 2: `prior_from` child with a clocked `emit_conformal_p` ring past cap.
    let specs_conf = |child_cap: u64| -> Vec<Spec> {
        vec![
            serde_json::from_str(
                r#"{"name": "parent", "model": {"type": "ewridge", "ridge": 0.1},
                    "targets": ["y"], "features": ["x"], "clock": "t",
                    "half_life": 50.0, "gap_cap": 1000.0}"#,
            )
            .unwrap(),
            serde_json::from_str(&format!(
                r#"{{"name": "child", "model": {{"type": "ewridge", "ridge": 0.1,
                    "prior_from": "parent", "prior_weight": 5.0}},
                    "targets": ["y"], "features": ["x"], "group": "g", "clock": "t",
                    "half_life": 50.0, "gap_cap": 1000.0,
                    "emit_conformal_p": true, "conformal_p_window_size": 5000.0,
                    "max_state_bytes": {child_cap}}}"#
            ))
            .unwrap(),
        ]
    };
    let mut bank2 = Bank::new(specs_conf(4_096)).unwrap();
    bank2.fit_predict(&df(0, 8)).unwrap();
    let before2 = bank2.save_bytes().unwrap();
    let err2 = bank2.fit_predict(&df(8, 600)).unwrap_err().to_string();
    assert!(err2.contains("child"), "{err2}");
    assert!(err2.contains("learned none of it"), "{err2}");
    assert!(!bank2.is_broken());
    assert_eq!(bank2.save_bytes().unwrap(), before2);
    let mut raised2 = Bank::load_bytes(&before2, Some(&specs_conf(1 << 20))).unwrap();
    raised2.fit_predict(&df(8, 600)).unwrap();
}

/// `Bank::is_broken()` transitions `false -> true` when an in-chunk refusal
/// latches `broken` (including the `AsRowsGoIn` `held_rows_over` guard when
/// pre-pass is disabled), matching `refuse_if_broken()`.
#[test]
fn is_broken_latches_on_mid_chunk_refusal_including_held_rows_fallback() {
    let spec: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge", "ridge": 0.1},
            "targets": ["y"], "features": ["x"], "clock": "t",
            "half_life": 50.0, "gap_cap": 1000.0, "embargo": 5000.0,
            "max_state_bytes": 4096}"#,
    )
    .unwrap();
    let mut bank = Bank::new(vec![spec]).unwrap();
    bank.set_window_prepass(false);
    assert!(!bank.is_broken());
    assert!(bank.refuse_if_broken().is_ok());

    let n = 80usize;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.2).sin()).collect();
    let y: Vec<f64> = x.iter().map(|&v| 1.0 + v).collect();
    let df = df! { "t" => t, "x" => x, "y" => y }.unwrap();

    let err = bank.fit_predict(&df).unwrap_err().to_string();
    assert!(err.contains("after learning part of the chunk"), "{err}");
    assert!(bank.is_broken());
    assert!(bank.refuse_if_broken().is_err());
    assert!(bank.save_bytes().is_err());
}

/// Two chunks of the `prior_from` chain below: a clock `t`, one feature,
/// a target linear in it, two groups and, where `sessions` is given, a
/// session column that changes every `sessions` rows.
fn chain_frame(start: usize, n: usize, sessions: Option<usize>) -> DataFrame {
    let t: Vec<f64> = (start..start + n).map(|i| i as f64).collect();
    let x: Vec<f64> = (start..start + n)
        .map(|i| (i as f64 * 0.17).sin())
        .collect();
    let y: Vec<f64> = x.iter().map(|&v| 1.0 + 2.0 * v).collect();
    let g: Vec<&str> = (start..start + n)
        .map(|i| if i % 2 == 0 { "a" } else { "b" })
        .collect();
    let mut df = df! { "t" => t, "x" => x, "y" => y, "g" => g }.unwrap();
    if let Some(every) = sessions {
        let s: Vec<i64> = (start..start + n).map(|i| (i / every) as i64).collect();
        df.with_column(Column::new("s".into(), s)).unwrap();
    }
    df
}

/// A grandparent, a parent that takes its prior from it and a grouped child
/// that takes its prior from the parent, all three under an embargo that
/// holds every row of the chunks, the child alone given `max_state_bytes`.
/// Where `session_close` is set, the parent instead closes its groups on a
/// session change; a group that closes cannot hold rows for an embargo, and
/// a child cannot hold rows longer than its parent, so there the parent and
/// the child learn each row as it comes, and the child's state at risk is a
/// clocked conformal p-value ring.
fn chain_specs(child_cap: u64, session_close: bool) -> Vec<Spec> {
    let (parent_close, child_holds) = if session_close {
        (
            r#", "group": "g", "session": "s", "group_close": "session""#,
            r#""emit_conformal_p": true, "conformal_p_window_size": 5000.0"#,
        )
    } else {
        (r#", "embargo": 5000.0"#, r#""embargo": 5000.0"#)
    };
    vec![
        serde_json::from_str(
            r#"{"name": "gp", "model": {"type": "ewridge", "ridge": 0.1},
                "targets": ["y"], "features": ["x"], "clock": "t",
                "half_life": 50.0, "gap_cap": 1000.0, "embargo": 5000.0}"#,
        )
        .unwrap(),
        serde_json::from_str(&format!(
            r#"{{"name": "parent", "model": {{"type": "ewridge", "ridge": 0.1,
                "prior_from": "gp", "prior_weight": 5.0}},
                "targets": ["y"], "features": ["x"], "clock": "t",
                "half_life": 50.0, "gap_cap": 1000.0{parent_close}}}"#
        ))
        .unwrap(),
        serde_json::from_str(&format!(
            r#"{{"name": "child", "model": {{"type": "ewridge", "ridge": 0.1,
                "prior_from": "parent", "prior_weight": 5.0}},
                "targets": ["y"], "features": ["x"], "group": "g", "clock": "t",
                "half_life": 50.0, "gap_cap": 1000.0, {child_holds},
                "max_state_bytes": {child_cap}}}"#
        ))
        .unwrap(),
    ]
}

/// A bank of the chain under `cap` that has taken `first`, the pre-pass on
/// or off.
fn chain_bank(cap: u64, session_close: bool, prepass: bool, first: &DataFrame) -> Bank {
    let mut bank = Bank::new(chain_specs(cap, session_close)).unwrap();
    bank.set_window_prepass(prepass);
    bank.fit_predict(first).unwrap();
    bank
}

/// The least child cap under which the chain, the pre-pass on, takes
/// `second` after `first`, found by bisection between a cap the chunk passes
/// and one it does not.
fn least_cap_taken(session_close: bool, first: &DataFrame, second: &DataFrame) -> u64 {
    let taken = |cap: u64| {
        chain_bank(cap, session_close, true, first)
            .fit_predict(second)
            .is_ok()
    };
    let (mut lo, mut hi) = (4_096_u64, 1_u64 << 20);
    assert!(!taken(lo) && taken(hi), "the bracket holds the threshold");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if taken(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

fn outputs_equal(a: &[Column], b: &[Column]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.name() == y.name()
                && x.as_materialized_series()
                    .equals_missing(y.as_materialized_series())
        })
}

/// Both sides of the held-row threshold of a `prior_from` child, located by
/// the run itself. At the least cap the chunk is taken, the ancestors'
/// replay on copies disturbs nothing: the bank with the pre-pass gives the
/// outputs and the saved bytes of the bank without it, so the priors the
/// child's copy saw are the run's. One byte below, the pre-pass refuses the
/// chunk with nothing learned and the bank as it was, while without it the
/// run's own guard refuses it after the ancestors learned, and the bank is
/// broken.
#[test]
fn a_prior_from_childs_cap_is_held_on_both_sides_of_its_threshold() {
    let (first, second) = (chain_frame(0, 6, None), chain_frame(6, 80, None));
    let cap = least_cap_taken(false, &first, &second);
    eprintln!("held rows: the chain takes the chunk from a child cap of {cap}");

    let mut on = chain_bank(cap, false, true, &first);
    let mut off = chain_bank(cap, false, false, &first);
    let (out_on, out_off) = (
        on.fit_predict(&second).unwrap(),
        off.fit_predict(&second).unwrap(),
    );
    assert!(outputs_equal(&out_on, &out_off), "cap {cap}");
    assert_eq!(on.save_bytes().unwrap(), off.save_bytes().unwrap());

    let mut on = chain_bank(cap - 1, false, true, &first);
    let before = on.save_bytes().unwrap();
    let e = on.fit_predict(&second).unwrap_err().to_string();
    assert!(e.contains("learned none of it"), "cap {}: {e}", cap - 1);
    assert!(!on.is_broken());
    assert_eq!(on.save_bytes().unwrap(), before);

    let mut off = chain_bank(cap - 1, false, false, &first);
    let e = off.fit_predict(&second).unwrap_err().to_string();
    assert!(e.contains("after learning part of the chunk"), "{e}");
    assert!(off.is_broken());
}

/// The ancestors' replay splits a parent's copy at a session close inside
/// the chunk as the run splits the parent: with the child at its threshold,
/// the pre-pass on and off give the same outputs and the same saved bytes.
#[test]
fn a_parents_session_close_inside_the_chunk_replays_as_the_run() {
    let (first, second) = (chain_frame(0, 8, Some(200)), chain_frame(8, 600, Some(200)));
    let cap = least_cap_taken(true, &first, &second);
    eprintln!("session close: the chain takes the chunk from a child cap of {cap}");
    let mut on = chain_bank(cap, true, true, &first);
    let mut off = chain_bank(cap, true, false, &first);
    let (out_on, out_off) = (
        on.fit_predict(&second).unwrap(),
        off.fit_predict(&second).unwrap(),
    );
    assert!(outputs_equal(&out_on, &out_off), "cap {cap}");
    assert_eq!(on.save_bytes().unwrap(), off.save_bytes().unwrap());
    assert!(
        on.closed_groups(Some(1), false).unwrap().height() > 0,
        "the parent closed a group inside the chunk"
    );
    let e = chain_bank(cap - 1, true, true, &first)
        .fit_predict(&second)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("learned none of it"),
        "the child is at risk: {e}"
    );
}

/// A frame of `n` rows on a clock `t`, a feature `x` and a target `y`, with
/// a label time `avail` far after each row.
fn held_frame(n: usize) -> DataFrame {
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let avail: Vec<f64> = t.iter().map(|&v| v + 5000.0).collect();
    let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.13).sin()).collect();
    let y: Vec<f64> = x.iter().map(|&v| 1.0 + 2.0 * v).collect();
    df! { "t" => t, "avail" => avail, "x" => x, "y" => y }.unwrap()
}

/// The refusal of a spec whose held rows pass `max_state_bytes` of 2,048,
/// the spec written as JSON with `holds` naming what holds the rows.
fn held_refusal(holds: &str, target: &str) -> String {
    let s: Spec = serde_json::from_str(&format!(
        r#"{{"name": "m", "model": {{"type": "ewridge", "ridge": 0.1}},
            "targets": [{target}], "features": ["x"], "clock": "t",
            "half_life": 30.0, "gap_cap": 100.0, {holds}"max_state_bytes": 2048}}"#
    ))
    .unwrap();
    // A formula target with no embargo runs only learning, its rows
    // learned once their windows close.
    Bank::new(vec![s])
        .unwrap()
        .fit_predict_from_with(&held_frame(80), 0, holds.is_empty())
        .unwrap_err()
        .to_string()
}

/// A held-row refusal names a remedy the spec takes, whatever holds its
/// rows: the embargo, a formula target's look-ahead, both, or a
/// `label_clock`. Every setting the remedy names that the spec does not
/// already give is added to it, and the spec still checks; `max_held_rows`,
/// which a delay takes (`embargo` or `label_clock`), is not named for a
/// formula target alone; and a `label_clock` is printed by its column, not
/// as Rust writes the enum.
#[test]
fn a_held_row_refusal_names_only_what_the_spec_takes() {
    let formula = r#"{"name": "fy", "formula": ["rrolling_max", ["col", "y"],
        {"window_size": 50.0}]}"#;
    // The value of each setting a remedy can name, to add it with.
    let settings = [
        ("max_held_rows", "1"),
        ("held_overflow", r#""drop_oldest""#),
        ("embargo", "10.0"),
        ("label_clock", r#""avail""#),
        ("horizon_rows", "10"),
    ];
    for (holds, target, remedy) in [
        (
            r#""embargo": 5000.0, "#,
            r#""y""#,
            "Shorten the embargo, or give max_held_rows, which sizes the held rows' part",
        ),
        (
            r#""embargo": 50.0, "#,
            formula,
            "Shorten the embargo or the formula targets' look-ahead, or give max_held_rows",
        ),
        (
            r#""label_clock": "avail", "#,
            r#""y""#,
            "Give label times nearer their rows, or give max_held_rows with \
             held_overflow=\"drop_oldest\"",
        ),
        ("", formula, "Shorten the formula targets' look-ahead"),
    ] {
        let e = held_refusal(holds, target);
        assert!(e.contains(remedy), "{holds}{target}: {e}");
        assert!(!e.contains("One("), "{e}");
        if holds.contains("label_clock") {
            assert!(e.contains(r#"label_clock = "avail""#), "{e}");
        } else if holds.is_empty() {
            assert!(!e.contains("max_held_rows"), "{e}");
        }
        // The remedy is what follows the bytes and the cap.
        let advice = &e[e.find("Shorten").or_else(|| e.find("Give")).unwrap()..];
        let added: String = settings
            .iter()
            .filter(|(k, _)| advice.contains(k) && !holds.contains(k))
            .map(|(k, v)| format!(r#""{k}": {v}, "#))
            .collect();
        let mut with: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge", "ridge": 0.1}},
                "targets": [{target}], "features": ["x"], "clock": "t",
                "half_life": 30.0, "gap_cap": 100.0, {holds}{added}"max_state_bytes": 2048}}"#
        ))
        .unwrap();
        with.check()
            .unwrap_or_else(|c| panic!("{e}\nnames what the spec refuses: {c}"));
    }
}

/// Divided `part_cap` floor errors must never misname the divided share as
/// `max_state_bytes` and must report the true total group `max_state_bytes`
/// needed so setting `max_state_bytes` to the prescribed number actually
/// passes validation and construction across `hoeffding_tree_regressor`,
/// `hoeffding_tree_classifier`, `isotonic`, `gmm`, `emit_conformal_p`, and
/// `AtLoad`.
#[test]
fn shared_cap_floor_errors_prescribe_true_total_max_state_bytes() {
    let extract_at_least = |err: &str| -> u64 {
        for needle in [
            "Raise max_state_bytes to at least ",
            "raise max_state_bytes to at least ",
            "Load it with max_state_bytes of at least ",
        ] {
            if let Some(pos) = err.find(needle) {
                let tail = &err[pos + needle.len()..];
                let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
                if !digits.is_empty() {
                    return digits.parse::<u64>().unwrap();
                }
            }
        }
        panic!("expected an actionable floor hint in: {err}");
    };

    // 1. HoeffdingTreeRegressor (58 features + embargo -> 2 shares)
    let f58: Vec<String> = (0..58).map(|i| format!("\"x{i}\"")).collect();
    let htr_json = |cap: u64| {
        format!(
            r#"{{"name": "htr", "model": {{"type": "hoeffding_tree_regressor"}},
                "targets": ["y"], "features": [{}], "clock": "t",
                "gap_cap": 1000.0, "embargo": 40.0, "max_state_bytes": {cap}}}"#,
            f58.join(", ")
        )
    };
    let mut s: Spec = serde_json::from_str(&htr_json(26_214)).unwrap();
    let err = s.check().unwrap_err();
    assert!(err.contains("its share of 13107 bytes"), "{err}");
    assert!(!err.contains("max_state_bytes (13107)"), "{err}");
    assert!(err.contains("max_state_bytes of 26214"), "{err}");
    let need = extract_at_least(&err);
    assert!(
        need >= 38_790,
        "expected doubled total floor, got {need}: {err}"
    );
    let mut ok: Spec = serde_json::from_str(&htr_json(need)).unwrap();
    ok.check().unwrap();
    Bank::new(vec![ok]).unwrap();
    let mut too_small: Spec = serde_json::from_str(&htr_json(need - 1)).unwrap();
    assert!(too_small.check().is_err());

    // 2. HoeffdingTreeClassifier (20 features + embargo -> 2 shares)
    let f20: Vec<String> = (0..20).map(|i| format!("\"x{i}\"")).collect();
    let htc_json = |cap: u64| {
        format!(
            r#"{{"name": "htc", "model": {{"type": "hoeffding_tree_classifier",
                "classes": ["a", "b"]}}, "targets": ["y"], "features": [{}],
                "clock": "t", "gap_cap": 1000.0, "embargo": 40.0,
                "max_state_bytes": {cap}}}"#,
            f20.join(", ")
        )
    };
    let mut s: Spec = serde_json::from_str(&htc_json(1_000)).unwrap();
    let err = s.check().unwrap_err();
    assert!(err.contains("its share of 500 bytes"), "{err}");
    assert!(!err.contains("max_state_bytes (500)"), "{err}");
    let need = extract_at_least(&err);
    let mut ok: Spec = serde_json::from_str(&htc_json(need)).unwrap();
    ok.check().unwrap();
    Bank::new(vec![ok]).unwrap();
    let mut too_small: Spec = serde_json::from_str(&htc_json(need - 1)).unwrap();
    assert!(too_small.check().is_err());

    // 3. Isotonic (window_rows = 200 + embargo -> 2 shares)
    let iso_json = |cap: u64| {
        format!(
            r#"{{"name": "iso", "model": {{"type": "isotonic", "window_rows": 200}},
                "targets": ["y"], "features": ["x0"], "clock": "t",
                "gap_cap": 1000.0, "embargo": 40.0, "max_state_bytes": {cap}}}"#
        )
    };
    let mut s: Spec = serde_json::from_str(&iso_json(4_000)).unwrap();
    let err = s.check().unwrap_err();
    assert!(err.contains("its share of 2000 bytes"), "{err}");
    assert!(!err.contains("max_state_bytes 2000"), "{err}");
    let need = extract_at_least(&err);
    let mut ok: Spec = serde_json::from_str(&iso_json(need)).unwrap();
    ok.check().unwrap();
    Bank::new(vec![ok]).unwrap();
    let mut too_small: Spec = serde_json::from_str(&iso_json(need - 1)).unwrap();
    assert!(too_small.check().is_err());

    // 4. GMM (2 half-lives -> 2 shares), both the fixed-bytes and rows-to-identify floors
    let gmm_json = |cap: u64| {
        format!(
            r#"{{"name": "g", "model": {{"type": "gmm", "n_components": 3}},
                "targets": [], "features": ["x0", "x1", "x2"], "clock": "t",
                "half_life": [10.0, 20.0], "gap_cap": 1000.0, "max_state_bytes": {cap}}}"#
        )
    };
    for start_cap in [400u64, 2_400u64] {
        let mut s: Spec = serde_json::from_str(&gmm_json(start_cap)).unwrap();
        let err = s.check().unwrap_err();
        let part = start_cap / 2;
        assert!(err.contains(&format!("its share of {part} bytes")), "{err}");
        assert!(
            !err.contains(&format!("max_state_bytes of {part}")),
            "{err}"
        );
        let need = extract_at_least(&err);
        let mut ok: Spec = serde_json::from_str(&gmm_json(need)).unwrap();
        ok.check().unwrap();
        Bank::new(vec![ok]).unwrap();
        let mut too_small: Spec = serde_json::from_str(&gmm_json(need - 1)).unwrap();
        assert!(too_small.check().is_err());
    }

    // 5. `emit_conformal_p` under embargo (2 shares)
    let conf_json = |cap: u64| {
        format!(
            r#"{{"name": "c", "model": {{"type": "ewridge"}},
                "targets": ["y"], "features": ["x0"], "clock": "t",
                "half_life": 30.0, "gap_cap": 1000.0, "embargo": 10.0,
                "emit_conformal_p": true, "conformal_p_window_rows": 500,
                "max_state_bytes": {cap}}}"#
        )
    };
    let mut s: Spec = serde_json::from_str(&conf_json(4_000)).unwrap();
    let err = s.check().unwrap_err();
    assert!(err.contains("its share of 2000 bytes"), "{err}");
    let need = extract_at_least(&err);
    let mut ok: Spec = serde_json::from_str(&conf_json(need)).unwrap();
    ok.check().unwrap();
    Bank::new(vec![ok]).unwrap();

    // 6. Past the 64 MiB a cap was once held to, the raise is still named
    // (PLAN 700: the bank's total bounds a group's cap, and the caller sets
    // it).
    let huge_iso: Spec = serde_json::from_str(
        r#"{"name": "big", "model": {"type": "isotonic", "window_rows": 700000},
            "targets": ["y"], "features": ["x0"], "clock": "t",
            "gap_cap": 1000.0, "embargo": 10.0, "max_state_bytes": 67108864}"#,
    )
    .unwrap();
    let mut huge_iso = huge_iso;
    let herr = huge_iso.check().unwrap_err();
    let need = extract_at_least(&herr);
    assert!(need > 64 << 20, "{herr}");
    assert!(!herr.contains("64 MiB"), "{herr}");

    // 7. `CapFound::AtLoad` under shared cap prescribes total `max_state_bytes`.
    let load_spec = |cap: u64| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge", "ridge": 0.1}},
                "targets": ["y"], "features": ["x0"], "clock": "t",
                "half_life": 50.0, "gap_cap": 1000.0, "embargo": 10.0,
                "emit_conformal_p": true, "conformal_p_window_size": 5000.0,
                "max_state_bytes": {cap}}}"#
        ))
        .unwrap()
    };
    let n = 400usize;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x0: Vec<f64> = (0..n).map(|i| (i as f64 * 0.2).sin()).collect();
    let y: Vec<f64> = x0.iter().map(|&v| 1.0 + 2.0 * v).collect();
    let df = df! { "t" => t, "x0" => x0, "y" => y }.unwrap();
    let mut bank = Bank::new(vec![load_spec(1 << 20)]).unwrap();
    bank.fit_predict(&df).unwrap();
    let saved = bank.save_bytes().unwrap();
    let load_err = Bank::load_bytes(&saved, Some(&[load_spec(4_096)]))
        .err()
        .expect("expected AtLoad refusal");
    let need = extract_at_least(&load_err);
    assert!(
        Bank::load_bytes(&saved, Some(&[load_spec(need)])).is_ok(),
        "reloading with prescribed AtLoad total {need} failed: {load_err}"
    );
}

/// The numbers a refusal prescribes for `max_state_bytes`: each that follows
/// "max_state_bytes to", "max_state_bytes to at least" or "max_state_bytes
/// of at least".
fn prescribed_caps(e: &str) -> Vec<u64> {
    let mut out = Vec::new();
    for needle in [
        "max_state_bytes to at least ",
        "max_state_bytes of at least ",
        "max_state_bytes to ",
    ] {
        for (at, _) in e.match_indices(needle) {
            let digits: String = e[at + needle.len()..]
                .chars()
                .take_while(char::is_ascii_digit)
                .collect();
            if let Ok(n) = digits.parse() {
                out.push(n);
            }
        }
    }
    out
}

/// Under a cap shared between parts, every kind's refusal speaks of the
/// group's `max_state_bytes`: outside the share's own words it never calls
/// the share `max_state_bytes`, and every number it prescribes is a total
/// that clears the problem when followed -- each larger than the cap it
/// was refused under, and naming `max_total_bytes` where it is past the
/// default total (no ceiling bounds a group's cap but the total) -- with one byte below
/// the last refused. Two shares come from a half-life grid where the kind
/// decays, else from `emit_conformal_p` or an `embargo`, whichever it takes.
#[test]
fn every_kind_s_refusal_under_a_shared_cap_prescribes_a_total() {
    let mut followed = Vec::new();
    let mut silent = Vec::new();
    let mut unshared = Vec::new();
    let mut fits = Vec::new();
    for model in KINDS {
        let plain = spec(model, r#""max_state_bytes": 3145728, "#).unwrap();
        if !(plain.model.takes_model_max_state_bytes() && plain.model_state_cap().is_some()) {
            continue;
        }
        let grid = |extra: &str, cap: u64| {
            let mut s = spec(model, &format!(r#"{extra}"max_state_bytes": {cap}, "#)).unwrap();
            if extra.is_empty() {
                s.half_life = serde_json::from_str("[50.0, 200.0]").unwrap();
            }
            s
        };
        let two = [
            "",
            r#""clock": "t", "gap_cap": 1e9, "emit_conformal_p": true, "conformal_p_window_rows": 50, "#,
            r#""clock": "t", "gap_cap": 1e9, "embargo": 10.0, "#,
        ]
        .into_iter()
        .filter(|extra| !extra.is_empty() || plain.half_life.is_some())
        .find(|extra| {
            let s = grid(extra, 3 << 20);
            s.cap_share_words().is_some() && Bank::new(vec![s]).is_ok()
        });
        let Some(extra) = two else {
            unshared.push(model.to_string());
            continue;
        };
        let mut cap = 64_u64;
        let mut last = None;
        if Bank::new(vec![grid(extra, cap)]).is_ok() {
            fits.push(model.to_string());
            continue;
        }
        for _ in 0..6 {
            let s = grid(extra, cap);
            let part = s.part_cap().unwrap();
            let Err(e) = Bank::new(vec![s.clone()]) else {
                break;
            };
            let words = s.cap_share_words().unwrap();
            for line in e.lines().filter(|l| !l.contains(&words)) {
                for named in [
                    format!("max_state_bytes of {part}"),
                    format!("max_state_bytes ({part})"),
                    format!("max_state_bytes {part}"),
                ] {
                    let at = line.find(&named);
                    let next = at.and_then(|a| line[a + named.len()..].chars().next());
                    assert!(
                        at.is_none() || next.is_some_and(|c| c.is_ascii_digit()),
                        "{model}: names the share as max_state_bytes: {line}"
                    );
                }
            }
            let Some(&want) = prescribed_caps(&e).iter().max() else {
                break;
            };
            assert!(want > cap, "{model}: prescribes {want} under {cap}: {e}");
            assert!(
                want <= rheon_core::DEFAULT_TOTAL_BYTES || e.contains("max_total_bytes"),
                "{model}: prescribes {want} past the default total: {e}"
            );
            last = Some(want);
            cap = want;
        }
        match last {
            Some(n) => {
                assert!(
                    Bank::new(vec![grid(extra, n)]).is_ok(),
                    "{model}: {n} as prescribed still refused"
                );
                assert!(
                    Bank::new(vec![grid(extra, n - 1)]).is_err(),
                    "{model}: {} passes, below the {n} prescribed",
                    n - 1
                );
                followed.push(model.to_string());
            }
            None => silent.push(model.to_string()),
        }
    }
    eprintln!(
        "followed to acceptance: {followed:?}\nrefused with no number: {silent:?}\n\
         no form with two shares: {unshared:?}\nheld in 64 bytes: {fits:?}"
    );
    assert!(!followed.is_empty());
}

/// The writer words a cap as the share only where the number is the
/// share: under a share of 13 bytes, a line that also names a cap of
/// 131072, 1300 or 12 keeps those numbers.
#[test]
fn a_share_words_only_the_cap_that_is_the_share() {
    use rheon_core::cap_words::{cap_bare, cap_of};
    let s: Spec = serde_json::from_str(
        r#"{"name": "s", "model": {"type": "isotonic", "window_rows": 1}, "targets": ["y"],
            "features": ["x0"], "clock": "t", "gap_cap": 1000.0, "embargo": 10.0,
            "max_state_bytes": 26}"#,
    )
    .unwrap();
    assert_eq!(s.part_cap(), Some(13));
    let share = s.cap_share().expect("a cap shared by two parts");
    let got = share.finish(&format!(
        "m: holds 20 bytes, past {}; a group like it holds {}, {} and {}.",
        cap_of(13),
        cap_of(131_072),
        cap_bare(13),
        cap_bare(1300)
    ));
    assert!(got.contains("past its share of 13 bytes;"), "{got}");
    assert!(got.contains("max_state_bytes of 131072"), "{got}");
    assert!(got.contains("its share of 13 bytes and"), "{got}");
    assert!(got.contains("max_state_bytes 1300"), "{got}");
    assert!(got.contains("shared by"), "{got}");
    assert!(!got.contains('\u{E000}'), "{got}");
}

/// A refusal names the raise of `max_state_bytes` on both sides of the
/// 64 MiB a group's cap was once held to (PLAN 700), and past the default
/// total names `max_total_bytes` with it. Unshared, so nothing rewrites the
/// text.
#[test]
fn a_refusal_names_the_raise_on_both_sides_of_64_mib() {
    let ceiling: u64 = 64 << 20;
    let gmm_features = |d: usize| {
        let f: Vec<String> = (0..d).map(|i| format!("\"x{i}\"")).collect();
        format!(
            r#"{{"name": "g", "model": {{"type": "gmm", "n_components": 3}}, "targets": [],
                "features": [{}], "half_life": 50.0, "max_state_bytes": 400}}"#,
            f.join(", ")
        )
    };
    let cases = [
        (
            "isotonic",
            r#"{"name": "i", "model": {"type": "isotonic", "window_rows": 200}, "targets": ["y"],
                "features": ["x0"], "half_life": 50.0, "max_state_bytes": 4096}"#
                .to_string(),
            r#"{"name": "i", "model": {"type": "isotonic", "window_rows": 20000000},
                "targets": ["y"], "features": ["x0"], "half_life": 50.0,
                "max_state_bytes": 4096}"#
                .to_string(),
        ),
        ("gmm", gmm_features(3), gmm_features(1000)),
        (
            "emit_conformal_p",
            r#"{"name": "c", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0"],
                "half_life": 50.0, "emit_conformal_p": true, "conformal_p_window_rows": 500,
                "max_state_bytes": 4096}"#
                .to_string(),
            r#"{"name": "c", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0"],
                "half_life": 50.0, "emit_conformal_p": true,
                "conformal_p_window_rows": 20000000, "max_state_bytes": 4096}"#
                .to_string(),
        ),
    ];
    for (what, below, above) in cases {
        let mut s: Spec = serde_json::from_str(&below).unwrap();
        assert!(s.cap_share_words().is_none(), "{what}");
        let e = s.check().expect_err(what);
        let named = prescribed_caps(&e);
        assert!(
            !named.is_empty() && named.iter().all(|&n| n > 400 && n <= ceiling),
            "{what}: {e}"
        );
        let mut s: Spec = serde_json::from_str(&above).unwrap();
        let e = s.check().unwrap_err();
        let named = prescribed_caps(&e);
        assert!(
            !named.is_empty() && named.iter().all(|&n| n > ceiling),
            "{what}: {e}"
        );
        if named.iter().any(|&n| n > rheon_core::DEFAULT_TOTAL_BYTES) {
            assert!(e.contains("max_total_bytes at least"), "{what}: {e}");
        }
        assert!(!e.contains("64 MiB"), "{what}: {e}");
    }
}

// --- task H: the rows held for their labels as a part of the cap of their own ---

/// A frame of `n` rows from `from` on a clock `t` that every kind of
/// [`KINDS`] reads: features `x0`, `x1`, targets `y`, `z` and `arm`.
fn kinds_frame(from: usize, n: usize) -> DataFrame {
    let t: Vec<f64> = (from..from + n).map(|i| i as f64).collect();
    let x0: Vec<f64> = t.iter().map(|v| (v * 0.37).sin()).collect();
    let x1: Vec<f64> = t.iter().map(|v| (v * 0.11).cos()).collect();
    let y: Vec<f64> = x0
        .iter()
        .zip(&x1)
        .zip(&t)
        .map(|((a, b), v)| 1.0 + 2.0 * a - b + 0.3 * (v * 1.7).sin())
        .collect();
    let z: Vec<f64> = y.iter().zip(&x0).map(|(a, b)| 0.5 * a + b).collect();
    let arm: Vec<&str> = (from..from + n)
        .map(|i| if i % 2 == 0 { "a" } else { "b" })
        .collect();
    let g: Vec<&str> = vec!["a"; n];
    df! { "t" => t, "x0" => x0, "x1" => x1, "y" => y, "z" => z, "arm" => arm, "g" => g }.unwrap()
}

/// [`kinds_frame`] with the target `y` as `model` reads it: a class
/// label for a classifier, a count for `glm`'s Poisson family.
fn kind_frame(model: &str, from: usize, n: usize) -> DataFrame {
    let mut df = kinds_frame(from, n);
    if model.contains("class") {
        let y: Vec<&str> = (from..from + n)
            .map(|i| if (i / 3) % 2 == 0 { "a" } else { "b" })
            .collect();
        df.replace("y", Series::new("y".into(), y).into()).unwrap();
    } else if model.contains("glm") {
        let y: Vec<f64> = (from..from + n).map(|i| (i % 5) as f64).collect();
        df.replace("y", Series::new("y".into(), y).into()).unwrap();
    }
    df
}

/// The diagnostics that lengthen a held row's record, alone and together.
const RECORD_PARTS: &[&str] = &[
    "",
    r#""conformal": 0.9, "#,
    r#""conformal": [0.8, 0.9], "#,
    r#""conformal": 0.9, "conformal_symmetric": false, "#,
    r#""emit_conformal_p": true, "#,
    r#""emit_error_inflation": true, "#,
    r#""emit_drift": true, "#,
    r#""conformal": [0.8, 0.9], "emit_conformal_p": true, "emit_error_inflation": true, "emit_drift": true, "#,
];

/// `Spec::held_row_bytes_bound`, the most bytes a row held for its label
/// takes from the spec alone, is an upper bound of what each held row does
/// take, over every kind that holds rows under an `embargo` and every
/// diagnostic that lengthens the record kept with it, on one instance and a
/// grid of two; and it is near, within two doubles of the bytes, since it
/// counts the parts the spec turns on and the width a model built for the
/// spec predicts. A kind refused an `embargo` by its spec is named there.
#[test]
fn a_held_row_never_takes_more_than_its_bound() {
    let mut swept = std::collections::BTreeSet::new();
    let mut parts_swept = 0;
    for model in KINDS {
        for extra in RECORD_PARTS {
            for grid in [false, true] {
                let mut s = spec(
                    model,
                    &format!(r#""clock": "t", "gap_cap": 1e9, "embargo": 40.0, {extra}"#),
                )
                .unwrap();
                if grid {
                    if s.half_life.is_none() {
                        continue;
                    }
                    s.half_life = serde_json::from_str("[20.0, 50.0]").unwrap();
                }
                if s.check().is_err() {
                    // A kind the embargo or the diagnostic does not apply to.
                    continue;
                }
                let bound = s.held_row_bytes_bound();
                let mut bank = Bank::new(vec![s]).unwrap();
                bank.fit_predict(&kind_frame(model, 0, 120))
                    .unwrap_or_else(|e| panic!("{model} {extra} {grid}: {e}"));
                for (rows, bytes) in bank.held_rows_by_group(0) {
                    // Forty rows inside the embargo, a hundred and twenty fed.
                    assert_eq!(rows, 40, "{model} {extra} {grid}");
                    let per = bytes / rows as u64;
                    assert_eq!(bytes % rows as u64, 0, "{model} {extra} {grid}");
                    assert!(
                        per <= bound && bound - per <= 16,
                        "{model} {extra} {grid}: {per} bytes a held row, bound {bound}"
                    );
                }
                swept.insert(*model);
                parts_swept += 1;
            }
        }
    }
    // Every kind but the six whose prediction reads the newest values
    // learned as lags or a filter's state, `audit`, which has no target to
    // wait for, and `rcov`, whose spec here closes its groups, which cannot
    // release rows.
    let not = [
        "ar",
        "vector_ar",
        "sarima",
        "garch",
        "dcc",
        "dynamic_factor",
        "audit",
        "rcov",
    ];
    for model in KINDS {
        let named = not.iter().any(|k| model.contains(&format!("\"{k}\"")));
        let why = spec(model, r#""clock": "t", "gap_cap": 1e9, "embargo": 40.0, "#)
            .unwrap()
            .check()
            .err();
        assert_eq!(swept.contains(model), !named, "{model}: {why:?}");
    }
    assert!(parts_swept > 150, "{parts_swept}");
}

/// Under a column `coef_prior` a held row keeps its own prior after its
/// features, `8 x width` bytes, `width` the spec's targets times its
/// features and intercept (task 626), and `Spec::held_row_bytes_bound`,
/// with `held_row_bound` and the part `max_held_rows` sizes, counts them:
/// each held row takes exactly that many bytes more than without the
/// prior, and its bound as many more, under an `embargo` and `label_clock`,
/// one target and two, one instance and a grid of two.
#[test]
fn a_held_row_s_own_column_prior_is_counted_in_its_bound() {
    for delay in [r#""embargo": 40.0"#, r#""label_clock": "lt""#] {
        for targets in [r#"["y"]"#, r#"["y", "z"]"#] {
            for half_life in ["50.0", "[20.0, 50.0]"] {
                let make = |prior: &str| -> Spec {
                    serde_json::from_str(&format!(
                        r#"{{"name": "s", "model": {{"type": "ewridge"{prior}}},
                            "targets": {targets}, "features": ["x0", "x1"], "clock": "t",
                            "gap_cap": 1e9, "half_life": {half_life}, {delay}}}"#
                    ))
                    .unwrap()
                };
                let with = make(r#", "coef_prior": "pc", "prior_weight": 5.0"#);
                let width = with.held_prior_width();
                assert_eq!(width, with.m() * 3, "{delay} {targets}");
                let mut df = kinds_frame(0, 120);
                let lt: Vec<f64> = (0..120).map(|i| i as f64 + 40.0).collect();
                let pc: Vec<Series> = (0..120)
                    .map(|i| {
                        let v: Vec<f64> =
                            (0..width).map(|j| (i * width + j) as f64 * 0.01).collect();
                        Series::new("".into(), v)
                    })
                    .collect();
                df.with_column(Series::new("lt".into(), lt).into()).unwrap();
                df.with_column(Series::new("pc".into(), pc).into()).unwrap();
                let per_row = |s: Spec| {
                    let bound = s.held_row_bytes_bound();
                    let mut bank = Bank::new(vec![s]).unwrap();
                    bank.fit_predict(&df).unwrap();
                    let held = bank.held_rows_by_group(0);
                    assert_eq!(held.len(), 1);
                    let (rows, bytes) = held[0];
                    assert_eq!(rows, 40, "{delay} {targets} {half_life}");
                    assert_eq!(bytes % rows as u64, 0);
                    (bytes / rows as u64, bound)
                };
                let (plain, plain_bound) = per_row(make(""));
                let (own, bound) = per_row(with.clone());
                assert_eq!(
                    own - plain,
                    8 * width as u64,
                    "{delay} {targets} {half_life}"
                );
                assert_eq!(bound - plain_bound, 8 * width as u64);
                // The bound's slack is the spec's without the prior.
                assert!(
                    own <= bound && bound - own == plain_bound - plain,
                    "{delay} {targets} {half_life}: {own} bytes a held row, bound {bound}"
                );
                let probe = Stream::new_for(&with, 0).unwrap();
                assert!(probe.held_row_bound(&with) >= own);
            }
        }
    }
}

/// A stream of 400 rows on a clock `t`, one a clock unit but for two
/// bursts, of thirty rows at a tenth of a unit apart and thirty at a
/// twentieth, so the rows held under an embargo of twenty units rise from
/// about twenty to their peak inside the second burst and fall back. With
/// `zeros`, every third row of each burst has weight 0. Rows from `from`.
fn burst_rows(zeros: bool, from: usize, to: usize) -> DataFrame {
    let mut t = Vec::new();
    let mut at = 0.0;
    for i in 0..400 {
        at += match i {
            100..130 => 0.1,
            250..280 => 0.05,
            _ => 1.0,
        };
        t.push(at);
    }
    let w: Vec<f64> = (0..400)
        .map(|i| {
            let burst = (100..130).contains(&i) || (250..280).contains(&i);
            if zeros && burst && i % 3 == 0 {
                0.0
            } else {
                1.0
            }
        })
        .collect();
    let x: Vec<f64> = (0..400).map(|i| (i as f64 * 0.37).sin()).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, v)| 1.0 + 2.0 * v + 0.1 * (i as f64 * 1.3).cos())
        .collect();
    df! { "t" => &t[from..to], "w" => &w[from..to], "x" => &x[from..to], "y" => &y[from..to] }
        .unwrap()
}

/// An `ewridge` on `x` and `y` under an embargo of twenty clock units, with
/// the further keys `extra`.
fn held_spec(extra: &str) -> Spec {
    serde_json::from_str(&format!(
        r#"{{"name": "e", "model": {{"type": "ewridge", "ridge": 1e-6}}, "targets": ["y"],
            "features": ["x"], "clock": "t", "gap_cap": 1e9, "half_life": 50.0,
            "weight": "w", "embargo": 20.0, {extra}"min_weight": 2.0}}"#
    ))
    .unwrap()
}

/// What a bank of `spec` gives over the rows fed in chunks of `chunk`: its
/// outputs, each column the chunks' in one, and its saved bytes; or the
/// first row of the chunk it refused, the refusal, and what it gave before.
type Fed = Result<(Vec<Series>, Vec<u8>), (usize, String, Vec<Series>, Vec<u8>)>;

fn feed(spec: &Spec, zeros: bool, chunk: usize, prepass: bool) -> Fed {
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    bank.set_window_prepass(prepass);
    let mut out: Vec<Series> = Vec::new();
    let mut at = 0;
    while at < 400 {
        let to = (at + chunk).min(400);
        match bank.fit_predict(&burst_rows(zeros, at, to)) {
            Ok(cols) => {
                if out.is_empty() {
                    out = cols
                        .iter()
                        .map(|c| c.as_materialized_series().clone())
                        .collect();
                } else {
                    for (o, c) in out.iter_mut().zip(&cols) {
                        o.append(c.as_materialized_series()).unwrap();
                    }
                }
            }
            Err(e) => {
                assert_eq!(bank.is_broken(), !prepass, "{e}");
                let bytes = if prepass {
                    bank.save_bytes().unwrap()
                } else {
                    Vec::new()
                };
                return Err((at, e.to_string(), out, bytes));
            }
        }
        at = to;
    }
    Ok((out, bank.save_bytes().unwrap()))
}

/// The most rows the stream holds at once, read after each row fed alone.
fn peak_held(spec: &Spec, zeros: bool) -> (usize, usize) {
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    let (mut peak, mut at) = (0, 0);
    for i in 0..400 {
        bank.fit_predict(&burst_rows(zeros, i, i + 1)).unwrap();
        let held = bank.held_rows_by_group(0).first().map_or(0, |g| g.0);
        if held > peak {
            (peak, at) = (held, i);
        }
    }
    (peak, at)
}

/// `max_held_rows` under `embargo` (review 584, task H), on both sides of
/// the peak the stream itself reaches, read row by row. At the peak it
/// changes nothing: every chunking gives the outputs and the saved state of
/// the stream with no bound, and the rows mature -- the model learns them
/// and predicts. One below it, every chunking refuses the chunk that holds
/// the row that would pass it, learning none of it, the bank as it was:
/// what it gave before is the unbounded stream's first rows, and it saves.
/// Without the pre-pass the run's own guard stops the bank there, broken.
/// A row of weight 0 is held for nothing (hard rule 9), so the bursts'
/// rows of weight 0 take no room: the peak is the one the stream without
/// them reaches, and the bound at it holds.
#[test]
fn max_held_rows_under_an_embargo_on_both_sides_of_the_peak() {
    let free = held_spec("");
    let (peak, at) = peak_held(&free, true);
    let mut dropped = burst_rows(false, 0, 400);
    let keep: Vec<bool> = (0..400)
        .map(|i| {
            let burst = (100..130).contains(&i) || (250..280).contains(&i);
            !(burst && i % 3 == 0)
        })
        .collect();
    dropped = dropped
        .filter(&BooleanChunked::from_slice("k".into(), &keep))
        .unwrap();
    let mut alone = Bank::new(vec![free.clone()]).unwrap();
    let mut peak_without = 0;
    for i in 0..dropped.height() {
        alone.fit_predict(&dropped.slice(i as i64, 1)).unwrap();
        peak_without = peak_without.max(alone.held_rows_by_group(0)[0].0);
    }
    assert_eq!(peak, peak_without, "a row of weight 0 took room");
    assert!((250..280).contains(&at) && peak > 30, "peak {peak} at {at}");

    let (whole, bytes) = feed(&free, true, 400, true).unwrap();
    let pred = whole[0].struct_().unwrap().field_by_name("pred_y").unwrap();
    let pred = pred.f64().unwrap();
    assert!(
        pred.len() - pred.null_count() > 300,
        "nothing learned: {pred:?}"
    );

    let at_peak = held_spec(&format!(r#""max_held_rows": {peak}, "#));
    let below = held_spec(&format!(r#""max_held_rows": {}, "#, peak - 1));
    for chunk in [1, 7, 60, 400] {
        // `coef` rides on each chunk's last row, so a chunking is compared
        // with the same chunking unbounded, and every other field with the
        // whole stream.
        let (free_got, _) = feed(&free, true, chunk, true).unwrap();
        let (got, saved) = feed(&at_peak, true, chunk, true).unwrap();
        assert!(
            got.iter().zip(&free_got).all(|(a, b)| a.equals_missing(b)),
            "chunk {chunk}: the bound at the peak moved an output"
        );
        let fields = |s: &Series| s.struct_().unwrap().fields_as_series();
        for (a, b) in fields(&got[0]).iter().zip(fields(&whole[0]).iter()) {
            if !a.name().contains("coef") {
                assert!(a.equals_missing(b), "chunk {chunk}: {} moved", a.name());
            }
        }
        // A row bound is a setting of the run: the state saved under it
        // loads with none and is the unbounded stream's, to the byte.
        let loaded = Bank::load_bytes(&saved, Some(std::slice::from_ref(&free))).unwrap();
        assert_eq!(loaded.save_bytes().unwrap(), bytes, "chunk {chunk}");
        let (from, e, before, saved) = feed(&below, true, chunk, true).unwrap_err();
        assert!(
            from <= at && at < from + chunk,
            "chunk {chunk}: refused from {from}: {e}"
        );
        assert!(
            e.contains(&format!("above max_held_rows = {}", peak - 1)),
            "{e}"
        );
        assert!(e.contains("learned none of it"), "{e}");
        assert!(!e.contains("drop"), "{e}");
        assert!(
            before
                .iter()
                .zip(&free_got)
                .all(|(a, b)| from == 0 || a.equals_missing(&b.slice(0, from))),
            "chunk {chunk}"
        );
        assert!(!saved.is_empty());
    }
    // Without the pre-pass, the run's guard.
    let (_, e, _, _) = feed(&below, true, 400, false).unwrap_err();
    assert!(
        e.contains("stopped after learning part of the chunk"),
        "{e}"
    );
}

/// `max_held_rows` is a part of the group's cap its setting sizes (review
/// 584, task H), not a share: beside a model it takes the rows times the
/// most a row takes, the model keeps the rest, and the cap is the group's
/// in all. Without it the two split what the settings leave. Refused at the
/// call with its bytes where the part does not fit: under `embargo`, where
/// the setting is new, against the default cap too; under `label_clock`,
/// where rheon 2.0.0 took it with no byte cap, only against a cap given.
#[test]
fn max_held_rows_is_a_part_of_the_cap_its_setting_sizes() {
    let cap: u64 = 1 << 20;
    // A model whose own state reads the cap, beside the held rows.
    let iso = |extra: &str| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "i", "model": {{"type": "isotonic", "window_rows": 200}},
                "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 1e9,
                "half_life": 50.0, "embargo": 20.0, {extra}"min_weight": 2.0}}"#
        ))
        .unwrap()
    };
    let bound = iso("").held_row_bytes_bound();
    let split = iso(&format!(r#""max_state_bytes": {cap}, "#));
    assert_eq!(split.model_state_cap(), Some(cap / 2));
    let n = 3000u64;
    let sized = iso(&format!(
        r#""max_state_bytes": {cap}, "max_held_rows": {n}, "#
    ));
    assert_eq!(sized.settings_parts(), vec![("max_held_rows", n * bound)]);
    assert!(
        sized
            .shared_parts()
            .iter()
            .all(|(what, _)| !what.contains("held"))
    );
    assert_eq!(sized.model_state_cap(), Some(cap - n * bound));
    let words = sized.cap_share_words().unwrap();
    assert!(
        words.contains(&format!("max_held_rows's {} bytes", n * bound)),
        "{words}"
    );
    let mut ok = sized.clone();
    ok.check().unwrap();

    // Past the cap given, both sides of it.
    let bound = held_spec("").held_row_bytes_bound();
    let fits = cap / bound;
    let mut at = held_spec(&format!(
        r#""max_state_bytes": {cap}, "max_held_rows": {fits}, "#
    ));
    at.check().unwrap();
    let mut over = held_spec(&format!(
        r#""max_state_bytes": {cap}, "max_held_rows": {}, "#,
        fits + 1
    ));
    let e = over.check().unwrap_err();
    assert!(
        e.contains(&format!(
            "max_held_rows = {} holds up to {} bytes",
            fits + 1,
            (fits + 1) * bound
        )),
        "{e}"
    );
    assert!(e.contains(&format!("past max_state_bytes of {cap}")), "{e}");
    // Under `embargo` with no cap given, the default holds it.
    let default = rheon_core::DEFAULT_STATE_BYTES;
    let mut free = held_spec(&format!(r#""max_held_rows": {}, "#, default / bound));
    free.check().unwrap();
    let mut free = held_spec(&format!(r#""max_held_rows": {}, "#, default / bound + 1));
    let e = free.check().unwrap_err();
    assert!(e.contains("the default max_state_bytes of 262144"), "{e}");
    // Under `label_clock` only a cap given does.
    let label = |extra: &str| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "l", "model": {{"type": "ewridge", "ridge": 1e-6}}, "targets": ["y"],
                "features": ["x"], "clock": "t", "gap_cap": 1e9, "half_life": 50.0,
                "label_clock": "avail", "max_held_rows": 1000000, {extra}"min_weight": 2.0}}"#
        ))
        .unwrap()
    };
    label("").check().unwrap();
    let e = label(&format!(r#""max_state_bytes": {cap}, "#))
        .check()
        .unwrap_err();
    assert!(e.contains("max_held_rows = 1000000 holds up to"), "{e}");
    // `drop_oldest` under `embargo` is refused, why named; `"refuse"` is
    // the default said aloud; neither applies with no delay.
    let e = held_spec(r#""max_held_rows": 10, "held_overflow": "drop_oldest", "#)
        .check()
        .unwrap_err();
    assert!(e.contains("does not work beside embargo"), "{e}");
    held_spec(r#""max_held_rows": 10, "held_overflow": "refuse", "#)
        .check()
        .unwrap();
    let mut none: Spec = serde_json::from_str(
        r#"{"name": "n", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x"],
            "max_held_rows": 10}"#,
    )
    .unwrap();
    let e = none.check().unwrap_err();
    assert!(
        e.contains("under label_clock or embargo, but neither is set"),
        "{e}"
    );
}

/// The model of the bus stream the bound was asked for, scaled down: its
/// state needs more than the default cap, `isotonic` over a window of rows,
/// and beside it the rows held under the embargo take more than half the
/// group's `max_state_bytes`. Without `max_held_rows` it cannot be
/// configured: with no cap given the model is refused its default, and
/// with one the held rows get half of it and are refused as they reach it.
/// With `max_held_rows` the held rows are given their part, the model keeps
/// the rest, and the stream runs to the end, learning.
fn bus_case(cap: u64, window: u64, embargo: u64, rows: usize, chunk: usize) {
    let make = |extra: &str| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "bus", "model": {{"type": "isotonic", "window_rows": {window}}},
                "targets": ["y"], "features": ["x"], "clock": "t", "gap_cap": 1e9,
                "half_life": "inf", "embargo": {embargo}.0, {extra}"min_weight": 2.0}}"#
        ))
        .unwrap()
    };
    let frame = |from: usize, n: usize| {
        let t: Vec<f64> = (from..from + n).map(|i| i as f64).collect();
        let x: Vec<f64> = t
            .iter()
            .map(|v| ((v * 0.37).sin() * 1000.0).round())
            .collect();
        let y: Vec<f64> = x.iter().map(|v| v / 500.0 + 1.0).collect();
        df!("t" => t, "x" => x, "y" => y).unwrap()
    };
    // The model alone needs more than the default.
    let e = make("").check().unwrap_err();
    assert!(e.contains("max_state_bytes"), "{e}");
    let bound = make("").held_row_bytes_bound();
    let held = (embargo + 1) * bound;
    assert!(
        2 * held > cap,
        "the held rows need {held}, not past half of {cap}"
    );
    // With a cap, the held rows' half refuses them.
    let mut bank = Bank::new(vec![make(&format!(r#""max_state_bytes": {cap}, "#))]).unwrap();
    let mut at = 0;
    let refused = loop {
        match bank.fit_predict(&frame(at, chunk)) {
            Ok(_) => at += chunk,
            Err(e) => break e.to_string(),
        }
        assert!(at < rows, "never refused");
    };
    assert!(
        refused.contains("until their labels are known"),
        "{refused}"
    );
    assert!(refused.contains("give max_held_rows"), "{refused}");
    // With `max_held_rows`, it runs.
    let s = make(&format!(
        r#""max_state_bytes": {cap}, "max_held_rows": {}, "#,
        embargo + 1
    ));
    let model = s.model_state_cap().unwrap();
    assert!(
        model > rheon_core::DEFAULT_STATE_BYTES && model + held <= cap,
        "{model}"
    );
    let mut bank = Bank::new(vec![s]).unwrap();
    let mut learned = 0;
    for at in (0..rows).step_by(chunk) {
        let out = bank.fit_predict(&frame(at, chunk)).unwrap();
        let pred = out[0].struct_().unwrap().field_by_name("pred_y").unwrap();
        learned += pred.len() - pred.null_count();
    }
    let (n_held, bytes) = bank.held_rows_by_group(0)[0];
    assert_eq!(n_held as u64, embargo, "{n_held}");
    assert!(2 * bytes > cap, "held {bytes} of {cap}");
    assert!(learned > rows - embargo as usize - chunk, "{learned}");
    assert!(
        bank.take_notices()
            .iter()
            .all(|n| !n.contains("labels are known"))
    );
}

#[test]
fn a_model_past_its_default_beside_held_rows_past_half_the_cap_runs() {
    bus_case(2 << 20, 8000, 5000, 12_000, 1000);
}

/// The field case at full size: a group's whole 64 MiB, the rows held
/// under the embargo above 32 MiB of it.
#[test]
#[ignore = "extended: 170,000 rows, about 40 MiB held (7.8 s)"]
fn the_bus_stream_at_full_size_runs() {
    bus_case(64 << 20, 40_000, 150_000, 170_000, 10_000);
}

/// The bank's total counts every kind's group at no less than a third of
/// what the group's rows add to the state file (PLAN 624): a model whose
/// rows grow its state within its settings or its cap -- trees, a forest, a
/// sketch's centroids or buckets, live runs, atoms, a start's buffer, a
/// refit's rows -- counts at its own figure, where 2.1.0 counted it at a
/// fresh group's bytes, 40 to 730 times below its file, and a
/// `max_total_bytes` of 1 MB let ten groups save 24.6 MB. The file writes
/// each field's name beside its number, so it runs up to 2.5 times the
/// numbers' bytes the total counts (`random_cut_forest`'s 2.52 the most).
#[test]
fn the_total_counts_every_kind_near_what_its_rows_add_to_the_file() {
    let more = [
        r#"{"type": "sgd", "loss": "huber", "learning_rate": 0.01}"#,
        r#"{"type": "bocpd", "max_run": 4000, "prune_below": 0.0}"#,
    ];
    for model in KINDS.iter().chain(&more) {
        let s = spec(model, r#""clock": "t", "gap_cap": 1e9, "#).unwrap();
        let mut bank = Bank::new(vec![s]).unwrap();
        bank.fit_predict(&kind_frame(model, 0, 1)).unwrap();
        let first = bank.save_bytes().unwrap().len() as u64;
        for c in 0..6 {
            bank.fit_predict(&kind_frame(model, 1 + c * 1000, 1000))
                .unwrap_or_else(|e| panic!("{model}: {e}"));
        }
        let grown = (bank.save_bytes().unwrap().len() as u64).saturating_sub(first);
        let total = bank.total_bytes();
        assert!(
            grown <= 3 * total,
            "{model}: its rows added {grown} bytes to the file, the total counts {total}"
        );
    }
}

/// Ten groups of `random_cut_forest` under `max_total_bytes` of 1 MB: a
/// fresh group counts 57 KB, so the first chunk opens all ten, and a
/// group's forest fills to 800 KB as its points come, so the chunk after
/// it is refused whole, the bank as it was (PLAN 624: 2.1.0 counted each
/// group at its fresh bytes and learned on to 24.6 MB). Under a cap just
/// above what the ten hold, the same chunk runs.
#[test]
fn a_bank_of_grown_forests_is_held_to_its_total() {
    let model = r#"{"type": "random_cut_forest"}"#;
    let s = spec(model, r#""clock": "t", "gap_cap": 1e9, "group": "g", "#).unwrap();
    let ten = |from: usize, n: usize| {
        let mut f = kind_frame(model, from, n);
        let g: Vec<String> = (from..from + n).map(|i| format!("k{}", i % 10)).collect();
        f.replace("g", Series::new("g".into(), g).into()).unwrap();
        f
    };
    let mut bank = Bank::new(vec![s.clone()]).unwrap();
    bank.set_max_total_bytes(Some(1e6)).unwrap();
    bank.fit_predict(&ten(0, 6000)).unwrap();
    let held = bank.total_bytes();
    assert!(held > 5_000_000, "{held}");
    let before = bank.save_bytes().unwrap();
    let e = bank.fit_predict(&ten(6000, 100)).unwrap_err().to_string();
    assert!(e.contains("above max_total_bytes of 1000000"), "{e}");
    assert_eq!(bank.save_bytes().unwrap(), before, "the bank is as it was");
    // Just above what the groups hold, the chunk runs; just below, it is
    // refused (the forests are full, so the chunk adds no point).
    let mut room = Bank::load_bytes(&before, None).unwrap();
    let loaded = room.total_bytes();
    assert!(loaded > 5_000_000, "{loaded}");
    room.set_max_total_bytes(Some(loaded as f64)).unwrap();
    room.fit_predict(&ten(6000, 100)).unwrap();
    let mut short = Bank::load_bytes(&before, None).unwrap();
    short
        .set_max_total_bytes(Some(loaded as f64 - 1.0))
        .unwrap();
    assert!(short.fit_predict(&ten(6000, 100)).is_err());
}

/// Ten groups of `tobit` whose every row is at the left limit: no fit is
/// identified, so each start buffers its rows toward its room, and the
/// bank's total counts the buffers as they fill. Without decay, the chunk
/// after they hold 240 KB is refused under `max_total_bytes` of 100 KB, the
/// bank as it was (the first build counted a group at its fixed bytes, 500,
/// and learned on past the total; PLAN 812's review, D4). Under a half-life
/// of 50 (`d_clock = 10` per group row), PLAN 851 evicts negligible-weight
/// buffered rows so the ten groups stabilize near ~113 KB (`< 150 KB`) while
/// remaining counted against `max_total_bytes`.
#[test]
fn a_bank_of_tobit_starts_is_held_to_its_total() {
    let model = r#"{"type": "tobit", "left": 0.0}"#;
    let ten = |from: usize, n: usize| {
        let mut f = kind_frame(model, from, n);
        let g: Vec<String> = (from..from + n).map(|i| format!("k{}", i % 10)).collect();
        f.replace("g", Series::new("g".into(), g).into()).unwrap();
        f.replace("y", Series::new("y".into(), vec![-1.0; n]).into())
            .unwrap();
        f
    };

    // Undecayed: all 6,000 rows buffer (> 200 KB) and exceed max_total_bytes.
    let s_inf: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "tobit", "left": 0.0},
            "targets": ["y"], "features": ["x0", "x1"],
            "clock": "t", "gap_cap": 1e9, "group": "g", "half_life": "inf"}"#,
    )
    .unwrap();
    let mut bank_inf = Bank::new(vec![s_inf]).unwrap();
    bank_inf.set_max_total_bytes(Some(1e5)).unwrap();
    bank_inf.fit_predict(&ten(0, 6000)).unwrap();
    let held_inf = bank_inf.total_bytes();
    assert!(held_inf > 200_000, "{held_inf}");
    let before_inf = bank_inf.save_bytes().unwrap();
    let e_inf = bank_inf
        .fit_predict(&ten(6000, 100))
        .unwrap_err()
        .to_string();
    assert!(e_inf.contains("above max_total_bytes of 100000"), "{e_inf}");
    assert_eq!(
        bank_inf.save_bytes().unwrap(),
        before_inf,
        "the bank is as it was"
    );

    // Decayed (half_life = 50): PLAN 851 evicts negligible-weight rows so the
    // ten groups stay well below the undecayed 240 KB (~113 KB), yet are still
    // counted in `total_bytes()` and refused past `max_total_bytes` of 100 KB.
    let s_dec = spec(model, r#""clock": "t", "gap_cap": 1e9, "group": "g", "#).unwrap();
    let mut bank = Bank::new(vec![s_dec]).unwrap();
    bank.set_max_total_bytes(Some(1e5)).unwrap();
    bank.fit_predict(&ten(0, 6000)).unwrap();
    let held = bank.total_bytes();
    assert!(
        held > 100_000 && held < 150_000,
        "decayed eviction should keep held near ~113 KB, got {held}"
    );
    let before = bank.save_bytes().unwrap();
    let e = bank.fit_predict(&ten(6000, 100)).unwrap_err().to_string();
    assert!(e.contains("above max_total_bytes of 100000"), "{e}");
    assert_eq!(bank.save_bytes().unwrap(), before, "the bank is as it was");
}

/// A formula target's window core holds the rows its look-ahead has not
/// closed, beside the rows the group holds for their labels: the bank's
/// total counts it (review 2026-12-05, IMP-18 (2): 2.1.0 counted the held
/// rows and not the core). A look-ahead of 2,000 clock units holds 2,000
/// rows of four columns in the core, about 64 KB.
#[test]
fn the_total_counts_a_formula_target_s_core() {
    let s: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
            "targets": [{"name": "fwd", "formula":
              ["-", ["rewm_mean", ["col", "mid"], {"half_life": 50.0, "window_size": 2000.0}],
               ["col", "mid"]]}],
            "features": ["x"], "clock": "t", "gap_cap": 100.0, "half_life": 50.0,
            "embargo": 2000.0}"#,
    )
    .unwrap();
    let n = 5000;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x: Vec<f64> = t.iter().map(|v| (v * 0.37).sin()).collect();
    let mid: Vec<f64> = t.iter().map(|v| 100.0 + (v * 0.01).sin()).collect();
    let g: Vec<&str> = vec!["a"; n];
    let frame = df!("t" => t, "x" => x, "mid" => mid, "g" => g).unwrap();
    let mut bank = Bank::new(vec![s]).unwrap();
    bank.fit_predict(&frame).unwrap();
    let rows: u64 = bank.held_rows_by_group(0).iter().map(|&(_, b)| b).sum();
    let total = bank.total_bytes();
    assert!(
        total.saturating_sub(rows) > 50_000,
        "total {total}, of which the held rows {rows}"
    );
    // A load counts the core as the run did, from its saved bytes until its
    // group's next chunk resumes it.
    let loaded = Bank::load_bytes(&bank.save_bytes().unwrap(), None).unwrap();
    assert!(loaded.total_bytes().saturating_sub(rows) > 50_000);
}

/// The total's refusal names the spec that holds the most: its groups'
/// fixed bytes and the parts the data sizes together (review 2026-12-05,
/// IMP-18 (3)). One group holding 5,000 rows for their labels holds more
/// than fifty fresh groups of another spec, and 2.1.0 named the fifty.
#[test]
fn the_total_s_refusal_names_the_spec_that_holds_the_most() {
    let many: Spec = serde_json::from_str(
        r#"{"name": "many", "model": {"type": "ewridge", "ridge": 1e-6}, "targets": ["y"],
            "features": ["x"], "group": "g", "half_life": 50.0}"#,
    )
    .unwrap();
    let held: Spec = serde_json::from_str(
        r#"{"name": "held", "model": {"type": "ewridge", "ridge": 1e-6}, "targets": ["y"],
            "features": ["x"], "clock": "t", "gap_cap": 1e9, "half_life": 50.0,
            "embargo": 5000.0}"#,
    )
    .unwrap();
    let frame = |from: usize, n: usize| {
        let t: Vec<f64> = (from..from + n).map(|i| i as f64).collect();
        let x: Vec<f64> = t.iter().map(|v| (v * 0.37).sin()).collect();
        let y: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
        let g: Vec<String> = (from..from + n).map(|i| format!("k{}", i % 50)).collect();
        df!("t" => t, "x" => x, "y" => y, "g" => g).unwrap()
    };
    let mut bank = Bank::new(vec![many, held]).unwrap();
    bank.fit_predict(&frame(0, 6000)).unwrap();
    bank.set_max_total_bytes(Some(1e5)).unwrap();
    let e = bank.fit_predict(&frame(6000, 10)).unwrap_err().to_string();
    assert!(
        e.contains(r#"The spec with the most is "held", with 1 groups"#),
        "{e}"
    );
}

/// The held rows' bound reads its width from a model built at the ceiling
/// itself (review 2026-12-05, IMP-03). Built at the group's share of it,
/// half beside the held rows, a `ddsketch` whose window ring was past half
/// the ceiling refused there, and the bound fell back to one slot where the
/// model predicts eighteen, so the group could hold its rows past the cap.
/// A ring just under half the ceiling built there too; both sides now read
/// eighteen.
#[test]
fn the_held_row_bound_reads_a_model_built_at_the_ceiling() {
    let ceiling: u64 = 64 << 20;
    let levels = r#"[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]"#;
    for rows in [2_000_000u64, 4_000_000] {
        let mut s = spec(
            &format!(r#"{{"type": "ddsketch", "quantiles": {levels}, "window_rows": {rows}}}"#),
            &format!(r#""embargo": 40.0, "max_held_rows": 100, "max_state_bytes": {ceiling}, "#),
        )
        .unwrap();
        s.half_life = None;
        s.check().unwrap();
        assert_eq!(s.held_row_bytes_bound(), s.held_row_bytes_for(18), "{rows}");
        let mut bank = Bank::new(vec![s.clone()]).unwrap();
        bank.fit_predict(&kind_frame("ddsketch", 0, 120)).unwrap();
        for (held, bytes) in bank.held_rows_by_group(0) {
            assert_eq!(held, 40);
            assert!(bytes <= 40 * s.held_row_bytes_bound(), "{rows}: {bytes}");
        }
    }
}

/// The settings rheon 2.0.0 held to a count are parts of the group's cap
/// (review 2026-12-05, IMP-05): a spec of no other part takes
/// `max_state_bytes` for them, as their notice says to give it, and is
/// refused just under their bytes; and beside another settings-sized part
/// they are summed against the cap, where 2.1.0 held the other part alone.
#[test]
fn a_count_held_setting_takes_the_cap_and_is_summed_with_the_parts() {
    // `ew_cov`'s lags: 2.1.0 refused the key ("a fixed size for its
    // parameters") while the notice told the caller to give it.
    let lags = |cap: Option<u64>| {
        let cap = cap.map_or(String::new(), |c| format!(r#""max_state_bytes": {c}, "#));
        spec(
            r#"{"type": "ew_cov", "stats": ["mean"], "lags": [100000]}"#,
            &cap,
        )
        .unwrap()
    };
    let notice = lags(None).count_cap_notices();
    assert!(
        notice.iter().any(|n| n.contains("give max_state_bytes")),
        "{notice:?}"
    );
    let bytes: u64 = lags(None).settings_parts().iter().map(|&(_, b)| b).sum();
    assert!(bytes > rheon_core::DEFAULT_STATE_BYTES, "{bytes}");
    Bank::new(vec![lags(Some(bytes))]).unwrap();
    let e = Bank::new(vec![lags(Some(bytes - 1))]).err().unwrap();
    assert!(e.contains("lags sizes"), "{e}");
    // A ridge grid's systems beside the robust standard errors.
    let grid = |cap: u64| {
        spec(
            r#"{"type": "ewridge", "ridge": [1e-6, 1e-3, 1.0, 10.0]}"#,
            &format!(r#""emit_robust_se": true, "max_state_bytes": {cap}, "#),
        )
        .unwrap()
    };
    let parts = grid(1 << 20).settings_parts();
    assert!(
        parts.iter().any(|&(w, _)| w == "ridge and feature_sets")
            && parts.iter().any(|&(w, _)| w == "emit_robust_se"),
        "{parts:?}"
    );
    let sum: u64 = parts.iter().map(|&(_, b)| b).sum();
    Bank::new(vec![grid(sum)]).unwrap();
    let e = Bank::new(vec![grid(sum - 1)]).err().unwrap();
    assert!(e.contains("ridge and feature_sets"), "{e}");
}

/// `dist_fit`'s starts buffer rows up to the group's cap (review
/// 2026-12-05, IMP-06): the spec takes `max_state_bytes`, which 2.1.0
/// refused as "a fixed size" while its own refusal said to raise it; each
/// half-life of a grid holds its share, where each read the whole cap
/// beside the held rows; and a load holds the buffers to the caller's cap,
/// where the cap a state was built with was kept.
#[test]
fn dist_fit_s_starts_are_held_to_the_spec_s_cap() {
    let t = r#"{"type": "dist_fit", "family": "t"}"#;
    let one = spec(t, r#""max_state_bytes": 524288, "#).unwrap();
    let stream = Stream::new_for(&one, 0).unwrap();
    assert_eq!(stream.models[0].1.held_state().map(|h| h.1), Some(524288));
    // A grid of two half-lives beside the held rows: three shares.
    let mut grid = spec(t, r#""embargo": 5.0, "max_state_bytes": 524288, "#).unwrap();
    grid.half_life = serde_json::from_str("[20.0, 50.0]").unwrap();
    let share = grid.part_cap().unwrap();
    assert_eq!(share, 524288 / 3);
    let stream = Stream::new_for(&grid, 0).unwrap();
    for (_, m) in &stream.models {
        assert_eq!(m.held_state().map(|h| h.1), Some(share));
    }
    // A state whose starts hold more rows than a smaller cap's share
    // loads under it, each buffer held to its new bound at once. Johnson's
    // SU on near-normal values does not start, so its buffer fills.
    let jsu = r#"{"type": "dist_fit", "family": "johnsonsu"}"#;
    let n = 3000;
    let mut s = 1u64;
    let y: Vec<f64> = (0..n)
        .map(|_| {
            (0..12)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (s >> 11) as f64 / (1u64 << 53) as f64
                })
                .sum::<f64>()
                - 6.0
        })
        .collect();
    let frame = df!("y" => y).unwrap();
    let at = |cap: u64| {
        let mut s = spec(jsu, &format!(r#""max_state_bytes": {cap}, "#)).unwrap();
        s.half_life = serde_json::from_str("\"inf\"").unwrap();
        s
    };
    let mut bank = Bank::new(vec![at(524288)]).unwrap();
    bank.fit_predict(&frame).unwrap();
    let saved = bank.save_bytes().unwrap();
    let full = bank.total_bytes();
    assert!(full > 40_000, "the buffer holds the 3,000 rows: {full}");
    // Under a cap that holds every row the load keeps them; under 4 KiB
    // its share holds about 250, and the rest leave at the load.
    let kept = Bank::load_bytes(&saved, Some(&[at(65536)])).unwrap();
    assert_eq!(kept.total_bytes(), full);
    let held = Bank::load_bytes(&saved, Some(&[at(4096)])).unwrap();
    assert!(held.total_bytes() < full - 40_000, "{}", held.total_bytes());
}

/// A load holds the rows held for their labels to the caller's
/// `max_held_rows` and `max_state_bytes`, as it holds every other part of
/// the state (review 2026-12-05, IMP-04): 2.1.0 loaded a state past them
/// and then refused every chunk, a one-row chunk with no label included.
/// On both sides of each: fifty rows held load under `max_held_rows` 50 and
/// are refused under 49, in the setting's words; and `held_overflow =
/// "refuse"`, the default written out, loads a state saved without it.
#[test]
fn a_load_holds_the_held_rows_to_the_caller_s_caps() {
    let at = |extra: &str| {
        spec(
            r#"{"type": "ewridge", "ridge": 1e-6}"#,
            &format!(r#""clock": "t", "gap_cap": 1e9, "embargo": 50.0, {extra}"#),
        )
        .unwrap()
    };
    let mut bank = Bank::new(vec![at("")]).unwrap();
    bank.fit_predict(&kinds_frame(0, 200)).unwrap();
    assert_eq!(bank.held_rows_by_group(0)[0].0, 50);
    let saved = bank.save_bytes().unwrap();
    let load = |extra: &str| Bank::load_bytes(&saved, Some(&[at(extra)]));
    let mut fifty = load(r#""max_held_rows": 50, "#).unwrap_or_else(|e| panic!("{e}"));
    fifty.fit_predict(&kinds_frame(200, 1)).unwrap();
    let e = load(r#""max_held_rows": 49, "#).err().unwrap();
    assert!(
        e.contains("holds 50 rows whose targets") && e.contains("max_held_rows = 49"),
        "{e}"
    );
    // The bytes: under a cap whose share holds them the state loads; under
    // a share below them it is refused, naming the bytes in the file.
    let bytes = bank.held_rows_by_group(0)[0].1;
    load(r#""max_state_bytes": 4194304, "#).unwrap_or_else(|e| panic!("{e}"));
    let e = load(r#""max_state_bytes": 4096, "#).err().unwrap();
    assert!(
        e.contains(&format!("holds {bytes} bytes in the state file")),
        "{e}"
    );
    load(r#""held_overflow": "refuse", "#).unwrap_or_else(|e| panic!("{e}"));
}

/// Two groups' copies pass `max_held_rows` at different rows of the
/// input: the group that passes first is named, whichever group is longer
/// and so replayed first, and a cut between the two crossings names the same
/// group (review 2026-12-05, IMP-19 (2); hard rule 3). Group `b`'s burst of
/// forty rows a tenth of a unit apart comes early, `a`'s late, and `a` has
/// six times the rows. The window ring's pre-pass the same, its budget
/// between the steady twenty units' snapshots and a burst's.
#[test]
fn the_pre_passes_name_the_first_row_s_group_at_any_chunking() {
    let mut rows: Vec<(f64, &str)> = Vec::new();
    let mut put = |g: &'static str, n: usize, burst: f64| {
        let mut t = 0.0;
        for _ in 0..n {
            rows.push((t, g));
            t += if t >= burst && t < burst + 4.0 {
                0.1
            } else {
                1.0
            };
        }
    };
    put("a", 600, 450.0);
    put("b", 100, 30.0);
    rows.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(y.1)));
    let t: Vec<f64> = rows.iter().map(|r| r.0).collect();
    let g: Vec<&str> = rows.iter().map(|r| r.1).collect();
    let x0: Vec<f64> = t.iter().map(|v| (v * 0.37).sin()).collect();
    let x1: Vec<f64> = t.iter().map(|v| (v * 0.11).cos()).collect();
    let y: Vec<f64> = x0.iter().zip(&x1).map(|(a, b)| a - b).collect();
    let frame = df!("t" => t, "g" => g, "x0" => x0, "x1" => x1, "y" => y).unwrap();
    // The held rows' pre-pass, and the window ring's: a ring of twenty
    // units' snapshots holds about twenty, and the bursts sixty.
    let held = spec(
        r#"{"type": "ewridge", "ridge": 1e-6}"#,
        r#""clock": "t", "gap_cap": 1e9, "group": "g", "embargo": 20.0, "max_held_rows": 30, "#,
    )
    .unwrap();
    let ring = spec(
        r#"{"type": "ewridge", "ridge": 1e-6, "window_size": 20.0, "snapshot_every": 0.01,
            "window_budget": {"refuse": 0.01}}"#,
        r#""clock": "t", "gap_cap": 1e9, "group": "g", "#,
    )
    .unwrap();
    for s in [held, ring] {
        let whole = Bank::new(vec![s.clone()])
            .unwrap()
            .fit_predict(&frame)
            .unwrap_err()
            .to_string();
        assert!(whole.contains(r#"group "b""#), "{whole}");
        // A cut after `b`'s crossing, before `a`'s.
        let mut cut = Bank::new(vec![s]).unwrap();
        let e = cut
            .fit_predict(&frame.slice(0, 300))
            .unwrap_err()
            .to_string();
        assert_eq!(e, whole);
    }
}

/// The chain of [`chain_specs`] with a refitting parent under a
/// `refit_budget` that holds one group's reservation of the four: the
/// others' refits wait for it to run and return its reservation, in waves
/// the run makes and the pre-pass's replay of the parent does not (review
/// 2026-12-05, IMP-19 (1)). The child's held rows are sized by its rows and
/// its clock, not by the parent's coefficients, so the replay holds the
/// child's cap where the run does: at the least cap the chunk is taken the
/// pre-pass on and off give the same outputs and bytes, and one byte below
/// the pre-pass refuses it with the bank as it was.
#[test]
fn a_reservation_starved_refitting_parent_gives_its_child_the_run_s_bytes() {
    let specs = |cap: u64| -> Vec<Spec> {
        vec![
            serde_json::from_str(
                r#"{"name": "parent", "model": {"type": "huber", "huber_refit_rows": 12,
                    "refit_budget": 0.0004},
                    "targets": ["y"], "features": ["x"], "group": "g", "clock": "t",
                    "half_life": 50.0, "gap_cap": 1000.0, "embargo": 40.0}"#,
            )
            .unwrap(),
            serde_json::from_str(&format!(
                r#"{{"name": "child", "model": {{"type": "ewridge", "ridge": 0.1,
                    "prior_from": "parent", "prior_weight": 5.0}},
                    "targets": ["y"], "features": ["x"], "group": "g", "clock": "t",
                    "half_life": 50.0, "gap_cap": 1000.0, "embargo": 40.0,
                    "max_state_bytes": {cap}}}"#
            ))
            .unwrap(),
        ]
    };
    let frame = |start: usize, n: usize| {
        let t: Vec<f64> = (start..start + n).map(|i| i as f64).collect();
        let x: Vec<f64> = t.iter().map(|v| (v * 0.17).sin()).collect();
        let y: Vec<f64> = x
            .iter()
            .zip(&t)
            .map(|(v, s)| 1.0 + 2.0 * v + if (*s as usize) % 7 == 3 { 9.0 } else { 0.0 })
            .collect();
        let g: Vec<String> = (start..start + n).map(|i| format!("k{}", i % 4)).collect();
        df! { "t" => t, "x" => x, "y" => y, "g" => g }.unwrap()
    };
    let (first, second) = (frame(0, 1), frame(1, 160));
    let bank = |cap: u64, prepass: bool| {
        let mut b = Bank::new(specs(cap)).unwrap();
        b.set_window_prepass(prepass);
        b.fit_predict(&first).unwrap();
        b
    };
    let taken = |cap: u64| bank(cap, true).fit_predict(&second).is_ok();
    let (mut lo, mut hi) = (300_u64, 1_u64 << 20);
    assert!(!taken(lo) && taken(hi), "the bracket holds the threshold");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if taken(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let mut on = bank(hi, true);
    let mut off = bank(hi, false);
    let (a, b) = (
        on.fit_predict(&second).unwrap(),
        off.fit_predict(&second).unwrap(),
    );
    assert!(outputs_equal(&a, &b), "cap {hi}");
    assert_eq!(on.save_bytes().unwrap(), off.save_bytes().unwrap());
    let starved = on.take_notices().iter().any(|n| n.contains("refit_budget"));
    assert!(starved, "the parent's refits were starved of their budget");
    let mut on = bank(lo, true);
    let before = on.save_bytes().unwrap();
    let e = on.fit_predict(&second).unwrap_err().to_string();
    assert!(e.contains("learned none of it"), "cap {lo}: {e}");
    assert_eq!(on.save_bytes().unwrap(), before);
}

/// The notice that a group's held rows pass the default cap, where no cap
/// is given, names what holds them: under an embargo beside a formula
/// target, the embargo or the look-ahead; under an embargo alone, the
/// embargo (CI mutants of 143eb1f23, `total.rs`'s formula guard).
#[test]
fn the_held_rows_notice_names_the_look_ahead_only_beside_a_formula_target() {
    let n = 1600;
    let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x: Vec<f64> = t.iter().map(|v| (v * 0.37).sin()).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
    let mid: Vec<f64> = t.iter().map(|v| 100.0 + (v * 0.01).sin()).collect();
    let frame = df!("t" => t, "x" => x, "y" => y, "mid" => mid).unwrap();
    let notice = |targets: &str| {
        let s: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge", "ridge": 1e-6}}, "targets": {targets},
                "features": ["x"], "clock": "t", "gap_cap": 100.0, "half_life": 50.0,
                "embargo": 1200.0}}"#
        ))
        .unwrap();
        let mut bank = Bank::new(vec![s]).unwrap();
        bank.fit_predict(&frame).unwrap();
        bank.take_notices()
            .into_iter()
            .find(|n| n.contains("until their labels are known"))
            .unwrap_or_else(|| panic!("{targets}: no notice"))
    };
    let formula = notice(
        r#"[{"name": "fwd", "formula": ["-", ["rewm_mean", ["col", "mid"],
            {"half_life": 5.0, "window_size": 10.0}], ["col", "mid"]]}]"#,
    );
    assert!(
        formula.contains("shorten the embargo or the look-ahead"),
        "{formula}"
    );
    let plain = notice(r#"["y"]"#);
    assert!(
        plain.contains("shorten the embargo") && !plain.contains("look-ahead"),
        "{plain}"
    );
}

/// `emit_conformal_p` on a clock holds a fixed 64 bytes a ring before its
/// first row: a share of the cap below them is refused at the call, and one
/// of exactly them is not (CI mutants of 143eb1f23, `conformal.rs` `>` to
/// `==`).
#[test]
fn a_clocked_conformal_ring_s_fixed_bytes_are_held_to_the_share() {
    let at = |cap: u64| {
        spec(
            r#"{"type": "ewridge", "ridge": 1e-6}"#,
            &format!(
                r#""clock": "t", "gap_cap": 1e9, "emit_conformal_p": true,
                   "conformal_p_window_size": 10.0, "max_state_bytes": {cap}, "#
            ),
        )
        .unwrap()
    };
    let fixed = rheon_core::CONFORMAL_P_FIXED_BYTES;
    assert_eq!(at(fixed).conformal_p_cap_bytes(), fixed);
    let said = |cap: u64| {
        Bank::new(vec![at(cap)])
            .err()
            .is_some_and(|e| e.contains("fixed bytes a group"))
    };
    assert!(
        !said(fixed),
        "a share of exactly the fixed bytes holds them"
    );
    assert!(said(fixed - 1), "a share below them is refused");
}

/// The rows of a comparison bank: a clock `t`, two features, a target, a
/// group `h` that takes three rows of every four (`"big"`) and the fourth
/// (`"small"`), and a session column `s` that changes every `sessions`
/// rows.
fn compare_frame(start: usize, n: usize, sessions: usize) -> DataFrame {
    let mut df = kinds_frame(start, n);
    let h: Vec<&str> = (start..start + n)
        .map(|i| if i % 4 == 3 { "small" } else { "big" })
        .collect();
    let s: Vec<i64> = (start..start + n).map(|i| (i / sessions) as i64).collect();
    df.with_column(Column::new("h".into(), h)).unwrap();
    df.with_column(Column::new("s".into(), s)).unwrap();
    df
}

/// Two ridges `a` and `b` grouped by `h`, and a comparison `c` of them
/// grouped by `h` too, which holds its rows under an embargo and alone is
/// given `max_state_bytes`. Its inputs are the two sides' residuals, which
/// the run makes only as the sides learn. Where `session_close` is set, the
/// sides close their groups on a session change; a group that closes holds
/// no rows for an embargo, so there the sides learn each row as it comes,
/// and a fresh side predicts nothing until it has learned enough, so the
/// rows `c` holds follow where the sides' spans start.
fn compare_specs(cap: u64, session_close: bool) -> Vec<Spec> {
    let close = if session_close {
        r#", "session": "s", "group_close": "session", "min_weight": 3"#
    } else {
        r#", "embargo": 40.0"#
    };
    let side = |name: &str| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "{name}", "model": {{"type": "ewridge", "ridge": 1e-6}},
                "targets": ["y"], "features": ["x0", "x1"], "group": "h", "clock": "t",
                "gap_cap": 1e9, "half_life": 50.0{close}}}"#
        ))
        .unwrap()
    };
    let cmp: Spec = serde_json::from_str(&format!(
        r#"{{"name": "c", "model": {{"type": "seqtest", "a": "a", "b": "b"}},
            "targets": ["y"], "features": [], "group": "h", "clock": "t", "gap_cap": 1e9,
            "embargo": 40.0, "max_state_bytes": {cap}, "min_weight": 0}}"#
    ))
    .unwrap();
    vec![side("a"), side("b"), cmp]
}

/// A bank of [`compare_specs`] under `cap` on a pool of `threads`, the
/// pre-pass on or off, that has taken `first`.
fn compare_bank(
    cap: u64,
    session_close: bool,
    prepass: bool,
    threads: usize,
    first: &DataFrame,
) -> Bank {
    let mut bank = Bank::new(compare_specs(cap, session_close)).unwrap();
    bank.set_threads(Some(threads)).unwrap();
    bank.set_window_prepass(prepass);
    bank.fit_predict(first).unwrap();
    bank
}

/// Both sides of a comparison's held-row threshold, located by the run
/// itself, the sides' residuals made on copies by the pre-pass. At the
/// least cap the chunk is taken, the pre-pass on and off give the same
/// outputs and saved bytes; one byte below, the pre-pass refuses the chunk
/// with nothing learned and the bank as it was, while without it the run's
/// own check refuses it after the sides learned, and the bank is broken.
fn compare_threshold(session_close: bool, threads: usize, first: &DataFrame, second: &DataFrame) {
    let taken = |cap: u64| {
        compare_bank(cap, session_close, true, threads, first)
            .fit_predict(second)
            .is_ok()
    };
    let (mut lo, mut hi) = (2_048_u64, 1_u64 << 20);
    assert!(!taken(lo) && taken(hi), "the bracket holds the threshold");
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if taken(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    eprintln!(
        "compare (session close {session_close}, {threads} threads, {} rows): taken from a cap \
         of {hi}",
        second.height()
    );
    let mut on = compare_bank(hi, session_close, true, threads, first);
    let mut off = compare_bank(hi, session_close, false, threads, first);
    let (out_on, out_off) = (
        on.fit_predict(second).unwrap(),
        off.fit_predict(second).unwrap(),
    );
    assert!(outputs_equal(&out_on, &out_off), "cap {hi}");
    assert_eq!(on.save_bytes().unwrap(), off.save_bytes().unwrap());

    let mut on = compare_bank(lo, session_close, true, threads, first);
    let before = on.save_bytes().unwrap();
    let e = on.fit_predict(second).unwrap_err().to_string();
    assert!(e.contains(r#"spec "c""#), "{e}");
    assert!(e.contains("learned none of it"), "cap {lo}: {e}");
    assert!(!on.is_broken());
    assert_eq!(on.save_bytes().unwrap(), before);

    let mut off = compare_bank(lo, session_close, false, threads, first);
    let e = off.fit_predict(second).unwrap_err().to_string();
    assert!(
        e.contains("stopped after learning part of the chunk"),
        "{e}"
    );
    assert!(off.is_broken());
}

/// A `compare` (`seqtest`) spec is held to its cap on the pre-pass: its
/// inputs, the compared specs' residuals, are made on copies of the sides,
/// replayed by the run's own steps over the groups the comparison reads.
/// Both sides of the located threshold, on a pool of four threads with a
/// chunk the bank hands to it, and on the calling thread with one small
/// enough to run inline (the bank's work cut, `INLINE_MAX_WORK`: about 19
/// units a row here, so 80 rows go to the pool and 60 do not).
#[test]
fn a_compare_spec_s_cap_is_held_on_both_sides_of_its_threshold() {
    let first = compare_frame(0, 6, 1_000_000);
    for (rows, threads) in [(80, 4), (60, 1)] {
        compare_threshold(false, threads, &first, &compare_frame(6, rows, 1_000_000));
    }
}

/// The sides' replay splits a side's copy at a session close inside the
/// chunk as the run splits the side: the comparison's threshold is the
/// same with the pre-pass on and off, and below it the pre-pass refuses
/// with the bank as it was.
#[test]
fn a_compared_side_s_session_close_inside_the_chunk_replays_as_the_run() {
    let (first, second) = (compare_frame(0, 8, 50), compare_frame(8, 160, 50));
    compare_threshold(true, 4, &first, &second);
    let mut bank = compare_bank(1 << 20, true, true, 4, &first);
    bank.fit_predict(&second).unwrap();
    assert!(
        bank.closed_groups(Some(1), false).unwrap().height() > 0,
        "a side closed a group inside the chunk"
    );
}

/// `Spec::held_row_bytes_bound` is exact where a held row keeps every part
/// it counts: under an error-inflation gate that withholds every row, a held
/// row keeps the prediction before the gate beside the parts each
/// diagnostic turns on, so each part of the bound is a part of the row (CI
/// mutants of 143eb1f23, `held_row_bytes_for`'s sum, which the upper bound
/// of [`a_held_row_never_takes_more_than_its_bound`] left room for).
#[test]
fn the_held_row_bound_is_exact_where_every_part_is_held() {
    let mut swept = 0;
    for extra in RECORD_PARTS {
        for grid in [false, true] {
            let mut s = spec(
                r#"{"type": "ewridge", "ridge": 1e-6}"#,
                &format!(
                    r#""clock": "t", "gap_cap": 1e9, "embargo": 40.0,
                       "max_error_inflation": 1.0000001, {extra}"#
                ),
            )
            .unwrap();
            if grid {
                s.half_life = serde_json::from_str("[20.0, 50.0]").unwrap();
            }
            if s.check().is_err() {
                continue;
            }
            let bound = s.held_row_bytes_bound();
            let mut bank = Bank::new(vec![s]).unwrap();
            bank.fit_predict(&kind_frame("ewridge", 0, 120)).unwrap();
            let (rows, bytes) = bank.held_rows_by_group(0)[0];
            assert_eq!(bytes, rows as u64 * bound, "{extra} {grid}");
            swept += 1;
        }
    }
    assert!(swept >= 12, "{swept}");
}

/// The bytes the held rows take are a count kept as rows are held and
/// released (task 600), never walked on a read: after every chunk, at
/// chunkings of one row to sixty, it equals the walk of every held row and
/// record over every diagnostic that lengthens the record, on one instance
/// and a grid of two, under an `embargo`, under `label_clock` with label
/// times out of arrival order, and under `label_clock` with a full buffer
/// dropping its oldest; and a state saved mid-stream loads at the same
/// count and goes on to the same bytes as the bank that saved it.
#[test]
fn the_held_rows_count_is_the_walk_of_them() {
    let delays = [
        r#""embargo": 40.0, "#,
        r#""label_clock": "lt", "#,
        r#""label_clock": "lt", "max_held_rows": 25, "held_overflow": "drop_oldest", "#,
    ];
    let frame = |from: usize, n: usize| {
        let mut df = kinds_frame(from, n);
        // Delays of 20 to 42 units, so a row is placed among those held.
        let lt: Vec<f64> = (from..from + n)
            .map(|i| i as f64 + 20.0 + ((i * 7) % 23) as f64)
            .collect();
        df.with_column(Series::new("lt".into(), lt).into()).unwrap();
        df
    };
    let check = |bank: &Bank, what: &str| {
        let counted: Vec<u64> = bank.held_rows_by_group(0).iter().map(|g| g.1).collect();
        assert_eq!(counted, bank.held_rows_walked_by_group(0), "{what}");
        counted
    };
    let mut swept = 0;
    for delay in delays {
        for extra in RECORD_PARTS {
            for grid in [false, true] {
                let mut s = spec(
                    r#"{"type": "ewridge", "ridge": 1e-6}"#,
                    &format!(r#""clock": "t", "gap_cap": 1e9, {delay}{extra}"#),
                )
                .unwrap();
                if grid {
                    s.half_life = serde_json::from_str("[20.0, 50.0]").unwrap();
                }
                if s.check().is_err() {
                    continue;
                }
                let what = format!("{delay}{extra}{grid}");
                let mut bank = Bank::new(vec![s.clone()]).unwrap();
                let mut whole = Bank::new(vec![s]).unwrap();
                whole.fit_predict(&frame(0, 240)).unwrap();
                let (mut at, mut size, mut saved) = (0, 1, None);
                while at < 240 {
                    let n = size.min(240 - at);
                    bank.fit_predict(&frame(at, n)).unwrap();
                    let counted = check(&bank, &what);
                    assert!(counted.iter().all(|&b| b > 0), "{what}: rows are held");
                    at += n;
                    size = (size * 3) % 61 + 1;
                    if saved.is_none() && at >= 100 {
                        saved = Some((at, bank.save_bytes().unwrap(), counted));
                    }
                }
                assert_eq!(check(&bank, &what), check(&whole, &what), "{what}");
                let (from, bytes, counted) = saved.expect("saved");
                let mut resumed = Bank::load_bytes(&bytes, None).unwrap();
                assert_eq!(check(&resumed, &what), counted, "{what}: loaded");
                resumed.fit_predict(&frame(from, 240 - from)).unwrap();
                check(&resumed, &what);
                assert_eq!(resumed.save_bytes().unwrap(), bank.save_bytes().unwrap());
                swept += 1;
            }
        }
    }
    assert!(swept >= 36, "{swept}");
}

/// A spec that closes its groups on a session change is replayed on the
/// pre-pass with a fresh stream at each close, as the run starts one: two
/// sessions each within the cap, whose events together would pass it, are
/// taken in one chunk (CI mutants of 143eb1f23, the session arm of the
/// pre-pass's replay).
#[test]
fn two_sessions_each_within_the_cap_are_taken_in_one_chunk() {
    let cap = Hawkes::clock_state_bytes(2, 2, 150);
    let mut s = hawkes(cap);
    s.session = Some("s".into());
    s.group_close = Some("session".into());
    let frame = |sess: &str, from: usize, n: usize| {
        let mut f = burst("a", from, n);
        f.with_column(Column::new("s".into(), vec![sess; n]))
            .unwrap();
        f
    };
    let mut chunk = frame("d1", 0, 100);
    chunk.vstack_mut(&frame("d2", 100, 100)).unwrap();
    Bank::new(vec![s.clone()])
        .unwrap()
        .fit_predict(&chunk)
        .unwrap();
    // The same two hundred events in one session pass it.
    let one = frame("d1", 0, 200);
    let e = Bank::new(vec![s])
        .unwrap()
        .fit_predict(&one)
        .unwrap_err()
        .to_string();
    assert!(e.contains("learned none of it"), "{e}");
}

/// HSP-02: Every exact clock ring width (width 3 calibration/non-quantile
/// breaks, width 4 RESET, width 5 quantile breaks), both without and with a
/// group counter, must be refused whole before any row is learned when a
/// chunk exceeds the cap by exactly one row -- at chunk sizes on both sides
/// of the 64-vs-72 threshold (`m < 8` and `m >= 8`) -- leaving `save_bytes()`
/// byte-identical to before the refused call.
#[test]
fn clock_rings_refuse_whole_at_every_width_with_and_without_counter() {
    let make_frame = |from: usize, n: usize| {
        let t: Vec<f64> = (from..from + n).map(|i| i as f64).collect();
        let x0: Vec<f64> = t.iter().map(|&v| (v * 0.13 + 0.1).sin()).collect();
        let x1: Vec<f64> = t.iter().map(|&v| (v * 0.29 - 0.3).cos()).collect();
        let y: Vec<f64> = x0
            .iter()
            .zip(&x1)
            .enumerate()
            .map(|(i, (&a, &b))| 0.5 + 1.2 * a - 0.7 * b + 0.2 * ((i + from) as f64 * 0.71).sin())
            .collect();
        df!("t" => t, "x0" => x0, "x1" => x1, "y" => y).unwrap()
    };

    let cases: &[(&str, &str, &str, bool)] = &[
        // Width 3 (non-quantile breaks, 56 B/row) and calibration (48 B/row), no counter
        (
            "width3_breaks_no_counter",
            r#"{"type": "ewridge", "ridge": 1e-6}"#,
            r#""emit_breaks": true, "max_state_bytes": 12000"#,
            false,
        ),
        (
            "width3_cal_no_counter",
            r#"{"type": "ewridge", "ridge": 1e-6}"#,
            r#""emit_calibration": true, "max_state_bytes": 12000"#,
            false,
        ),
        // Width 3 with group counter (breaks + held rows, and calibration + breaks)
        (
            "width3_breaks_with_counter_embargo",
            r#"{"type": "ewridge", "ridge": 1e-6}"#,
            r#""embargo": 5.0, "emit_breaks": true, "max_state_bytes": 16000"#,
            true,
        ),
        (
            "width3_cal_breaks_with_counter",
            r#"{"type": "ewridge", "ridge": 1e-6}"#,
            r#""emit_calibration": true, "emit_breaks": true, "max_state_bytes": 18000"#,
            true,
        ),
        // Width 4 (RESET / emit_specification, 64 B/row), no counter and with counter
        (
            "width4_reset_no_counter",
            r#"{"type": "ewridge", "ridge": 1e-6}"#,
            r#""emit_specification": true, "max_state_bytes": 24000"#,
            false,
        ),
        (
            "width4_reset_with_counter_embargo",
            r#"{"type": "ewridge", "ridge": 1e-6}"#,
            r#""embargo": 5.0, "emit_specification": true, "max_state_bytes": 28000"#,
            true,
        ),
        (
            "width4_breaks_spec_with_counter",
            r#"{"type": "ewridge", "ridge": 1e-6}"#,
            r#""emit_breaks": true, "emit_specification": true, "max_state_bytes": 30000"#,
            true,
        ),
        // Width 5 (quantile + emit_breaks, 72 B/row), no counter (explicit & default cap) and with counter
        (
            "width5_quantile_breaks_no_counter",
            r#"{"type": "quantile", "quantile": 0.5}"#,
            r#""emit_breaks": true, "max_state_bytes": 16000"#,
            false,
        ),
        (
            "width5_quantile_breaks_default_cap",
            r#"{"type": "quantile", "quantile": 0.5}"#,
            r#""emit_breaks": true"#,
            false,
        ),
        (
            "width5_quantile_breaks_with_counter_embargo",
            r#"{"type": "quantile", "quantile": 0.5}"#,
            r#""embargo": 5.0, "emit_breaks": true, "max_state_bytes": 20000"#,
            true,
        ),
        (
            "width5_quantile_cal_breaks_with_counter",
            r#"{"type": "quantile", "quantile": 0.5}"#,
            r#""emit_calibration": true, "emit_breaks": true, "max_state_bytes": 22000"#,
            true,
        ),
    ];

    for &(label, model, extra, expect_counter) in cases {
        let mut s: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "gap_cap": 1e9, "half_life": "inf", "min_weight": 2.0,
                "horizon_span": 1e6, {extra}}}"#
        ))
        .unwrap_or_else(|e| panic!("{label}: parse spec: {e}"));
        s.check()
            .unwrap_or_else(|e| panic!("{label}: spec check: {e}"));
        assert_eq!(
            s.counter().is_some(),
            expect_counter,
            "{label}: unexpected counter presence"
        );

        // Find the exact row count `limit` that fits before refusal (0..limit fits,
        // 0..limit+1 refuses).
        let mut lo = 1usize;
        let mut hi = 64usize;
        loop {
            let mut b = Bank::new(vec![s.clone()]).unwrap();
            if b.fit_predict(&make_frame(0, hi)).is_err() {
                break;
            }
            lo = hi;
            hi *= 2;
            assert!(hi <= 16_384, "{label}: never hit cap within 16384 rows");
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let mut b = Bank::new(vec![s.clone()]).unwrap();
            if b.fit_predict(&make_frame(0, mid)).is_ok() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let limit = lo;
        assert!(limit >= 30, "{label}: limit too small ({limit})");

        // Test chunk sizes m + 1 for m = 0 (1-row live feed), m < 8 (3, 7),
        // and m >= 8 (8, 12, 25) hitting the cap by exact +1 row.
        for &m in &[0usize, 3, 7, 8, 12, 25] {
            let prefix = limit - m;
            let mut bank = Bank::new(vec![s.clone()]).unwrap();
            bank.fit_predict(&make_frame(0, prefix))
                .unwrap_or_else(|e| panic!("{label} m={m}: prefix {prefix} failed: {e}"));
            let before = bank.save_bytes().unwrap();

            let err = bank
                .fit_predict(&make_frame(prefix, m + 1))
                .expect_err(&format!(
                    "{label} m={m}: chunk of {} rows past limit {limit} should refuse",
                    m + 1
                ))
                .to_string();
            assert!(
                err.contains("learned none of it"),
                "{label} m={m}: expected atomic refusal before learning, got: {err}"
            );
            let after = bank
                .save_bytes()
                .unwrap_or_else(|e| panic!("{label} m={m}: bank lost after refusal ({err}): {e}"));
            assert_eq!(
                after, before,
                "{label} m={m}: state bytes mutated on refused chunk"
            );
        }
    }
}

/// INV-02: The clock-ring half-cap notice must report bytes > cap / 2 against
/// the true cap (`262144` by default) and fire once per group even with 2 or 3
/// rings of differing widths; and refusals must report the true cap (`262144`
/// or the user's `max_state_bytes`, never floor-truncated `262143` or `99999`).
#[test]
fn clock_ring_notices_and_refusals_report_group_bytes_and_true_cap() {
    let make_frame = |n: usize| {
        let t: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let x0: Vec<f64> = t.iter().map(|&v| (v * 0.13 + 0.1).sin()).collect();
        let x1: Vec<f64> = t.iter().map(|&v| (v * 0.29 - 0.3).cos()).collect();
        let y: Vec<f64> = x0
            .iter()
            .zip(&x1)
            .enumerate()
            .map(|(i, (&a, &b))| 0.5 + 1.2 * a - 0.7 * b + 0.2 * (i as f64 * 0.71).sin())
            .collect();
        df!("t" => t, "x0" => x0, "x1" => x1, "y" => y).unwrap()
    };

    // 1. Notices at embargo = 400 (3 rings), 600 (2 rings), 1600 (1 ring)
    let notice_cases: &[(&str, f64, &str, usize)] = &[
        (
            "3_rings_embargo_400",
            400.0,
            r#""emit_calibration": true, "emit_breaks": true, "emit_specification": true"#,
            2_500,
        ),
        (
            "2_rings_embargo_600",
            600.0,
            r#""emit_calibration": true, "emit_breaks": true"#,
            3_000,
        ),
        (
            "1_ring_embargo_1600",
            1600.0,
            r#""emit_breaks": true"#,
            6_500,
        ),
    ];

    for &(label, embargo, extra, n) in notice_cases {
        let mut s: Spec = serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge", "ridge": 1e-6}},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "gap_cap": 1e9, "half_life": "inf", "min_weight": 2.0,
                "embargo": {embargo}, {extra}}}"#
        ))
        .unwrap();
        s.check().unwrap();
        let mut bank = Bank::new(vec![s]).unwrap();
        bank.fit_predict(&make_frame(n)).unwrap();
        let notices: Vec<String> = bank
            .take_notices()
            .into_iter()
            .filter(|msg| msg.contains("past half of max_state_bytes"))
            .collect();
        assert_eq!(
            notices.len(),
            1,
            "{label}: expected exactly one half-cap notice, got {notices:#?}"
        );
        let msg = &notices[0];
        assert!(
            msg.contains("past half of max_state_bytes (262144)"),
            "{label}: expected cap 262144 in notice, got: {msg}"
        );
        // Extract `<bytes>` right before `" bytes, past half of max_state_bytes"`
        let before_suffix = msg
            .split(" bytes, past half of max_state_bytes")
            .next()
            .unwrap_or_else(|| panic!("{label}: unexpected notice format: {msg}"));
        let bytes: u64 = before_suffix
            .split_whitespace()
            .last()
            .and_then(|tok| tok.parse().ok())
            .unwrap_or_else(|| panic!("{label}: could not parse bytes from: {msg}"));
        assert!(
            bytes > 262_144 / 2,
            "{label}: printed bytes ({bytes}) must exceed cap / 2 (131072): {msg}"
        );
    }

    // 2. Default-cap refusal at embargo = 800 (3 rings): must name 262144, NOT 262143
    let mut s_def: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
            "targets": ["y"], "features": ["x0", "x1"],
            "clock": "t", "gap_cap": 1e9, "half_life": "inf", "min_weight": 2.0,
            "embargo": 800.0,
            "emit_calibration": true, "emit_breaks": true, "emit_specification": true}"#,
    )
    .unwrap();
    s_def.check().unwrap();
    let mut bank_def = Bank::new(vec![s_def.clone()]).unwrap();
    let err_def = bank_def
        .fit_predict(&make_frame(3_500))
        .expect_err("embargo=800 with 3 rings must refuse at default cap")
        .to_string();
    assert!(
        err_def.contains("262144") && !err_def.contains("262143"),
        "default-cap 3-ring refusal must name 262144 (not 262143), got: {err_def}"
    );

    // 3. Reloading a state above default cap (3 rings) must also name 262144, NOT 262143
    let mut s_big = s_def.clone();
    s_big.max_state_bytes = Some(1_000_000);
    s_big.check().unwrap();
    let mut bank_big = Bank::new(vec![s_big]).unwrap();
    bank_big.fit_predict(&make_frame(3_500)).unwrap();
    let saved = bank_big.save_bytes().unwrap();
    let err_load = Bank::load_bytes(&saved, Some(&[s_def]))
        .err()
        .expect("reloading 3-ring state under default cap must refuse")
        .to_string();
    assert!(
        err_load.contains("262144") && !err_load.contains("262143"),
        "load 3-ring refusal must name 262144 (not 262143), got: {err_load}"
    );

    // 4. Custom max_state_bytes = 100000 (3 rings): must name 100000, NOT 99999
    let mut s_custom: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
            "targets": ["y"], "features": ["x0", "x1"],
            "clock": "t", "gap_cap": 1e9, "half_life": "inf", "min_weight": 2.0,
            "embargo": 800.0, "max_state_bytes": 100000,
            "emit_calibration": true, "emit_breaks": true, "emit_specification": true}"#,
    )
    .unwrap();
    s_custom.check().unwrap();
    let mut bank_custom = Bank::new(vec![s_custom]).unwrap();
    let err_custom = bank_custom
        .fit_predict(&make_frame(2_500))
        .expect_err("embargo=800 with 3 rings must refuse at max_state_bytes=100000")
        .to_string();
    assert!(
        err_custom.contains("100000") && !err_custom.contains("99999"),
        "custom cap 3-ring refusal must name 100000 (not 99999), got: {err_custom}"
    );
}

/// HSP-05 / SSP-06 / Tier 1: The sound O(n) clock-stamp shadow pre-filter
/// skips the state-clone pre-pass (`at_risk == false`) on large 40k-row chunks
/// for clocked embargo+breaks+spec, `kalman`/`hmm` `smooth_span`, `FeatureKs`,
/// and `ConformalPRing` (both default cap and with group counter), while still
/// returning `at_risk == true` and refusing whole with byte-identical
/// `save_bytes()` whenever a burst hits the cap by exact `+1` row (with or
/// without zero-weight and embargo-held rows) or on conservative fallback
/// conditions (step-backs, non-finite clocks, `label_clock`, `span > gap_cap`).
#[test]
fn clock_shadow_skips_safe_40k_chunks_and_catches_exact_plus_one_bursts() {
    use rheon_polars::ClockCol;

    let n_big = 40_000usize;
    let t_big: Vec<f64> = (0..n_big).map(|i| i as f64).collect();
    let clock_big = ClockCol::F64(t_big.clone());

    // 1. 40k-row chunks skip pre-pass (`at_risk == false`) across every ring family.
    let skip_specs: &[(&str, &str)] = &[
        // HSP-05: default cap (no counter), 3 clock rings (cal + breaks + spec)
        (
            "hsp05_default_cap",
            r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "gap_cap": 100.0, "half_life": 50.0, "embargo": 5.0,
                "emit_calibration": true, "emit_breaks": true, "emit_specification": true}"#,
        ),
        // HSP-05 with explicit 8 MiB cap (group counter active, held rows + 3 rings)
        (
            "hsp05_8mib_counter",
            r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "gap_cap": 100.0, "half_life": 50.0, "embargo": 5.0,
                "max_state_bytes": 8388608,
                "emit_calibration": true, "emit_breaks": true, "emit_specification": true}"#,
        ),
        // HSP-05 with B > gap_cap (clears_on_gap = true so still tight!)
        (
            "hsp05_bw_over_gap_cap",
            r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "gap_cap": 5.0, "half_life": 50.0, "embargo": 5.0,
                "emit_calibration": true, "emit_breaks": true, "emit_specification": true}"#,
        ),
        // SSP-06 / Tier 1: kalman smooth_span at default 256 KiB cap (no SE and with SE)
        (
            "kalman_smooth_span_default",
            r#"{"name": "m", "model": {"type": "kalman", "coef_half_life": 50.0,
                    "smooth_span": 10.0, "emit_smoothed_se": true},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "gap_cap": 100.0, "half_life": 50.0}"#,
        ),
        // SSP-06 / Tier 1: hmm smooth_span at default 256 KiB cap
        (
            "hmm_smooth_span_default",
            r#"{"name": "m", "model": {"type": "hmm", "n_components": 3,
                    "precision_prior": 0.1, "smooth_span": 10.0},
                "targets": [], "features": ["x0", "x1"],
                "clock": "t", "gap_cap": 100.0, "half_life": 50.0}"#,
        ),
        // FeatureKs clocked rings at default 256 KiB cap
        (
            "feature_ks_clock_default",
            r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "gap_cap": 100.0, "half_life": 50.0,
                "feature_ks_window_size": 20.0, "feature_ks_recent_span": 5.0}"#,
        ),
        // ConformalPRing clocked rings at default 256 KiB cap
        (
            "conformal_p_clock_default",
            r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "gap_cap": 100.0, "half_life": 50.0,
                "emit_conformal_p": true, "conformal_p_window_size": 20.0}"#,
        ),
    ];

    let make_df = |ts: &[f64], weights: Option<&[f64]>| {
        let n = ts.len();
        let x0: Vec<f64> = (0..n).map(|i| (i as f64 * 0.13 + 0.1).sin()).collect();
        let x1: Vec<f64> = (0..n).map(|i| (i as f64 * 0.29 - 0.3).cos()).collect();
        let y: Vec<f64> = x0
            .iter()
            .zip(&x1)
            .enumerate()
            .map(|(i, (&a, &b))| 0.5 + 1.2 * a - 0.7 * b + 0.2 * (i as f64 * 0.71).sin())
            .collect();
        let mut df = df!("t" => ts.to_vec(), "x0" => x0, "x1" => x1, "y" => y).unwrap();
        if let Some(w) = weights {
            df.with_column(Column::new("w".into(), w.to_vec())).unwrap();
        }
        df
    };

    for &(label, spec_json) in skip_specs {
        let mut s: Spec = serde_json::from_str(spec_json).unwrap();
        s.check().unwrap();
        let mut bank = Bank::new(vec![s.clone()]).unwrap();
        // Fresh bank: naive bound would trip on 40k rows, shadow proves safe!
        assert!(
            !bank.cap_prepass_at_risk(0, Some(&clock_big), None, n_big),
            "{label}: fresh 40k-row chunk should skip pre-pass"
        );
        // Warm up with 200 rows, then verify next 40k-row chunk ALSO skips pre-pass!
        let warm_t: Vec<f64> = (0..200).map(|i| i as f64).collect();
        bank.fit_predict(&make_df(&warm_t, None)).unwrap();
        let next_t: Vec<f64> = (200..200 + n_big).map(|i| i as f64).collect();
        let next_clock = ClockCol::F64(next_t);
        assert!(
            !bank.cap_prepass_at_risk(0, Some(&next_clock), None, n_big),
            "{label}: warmed 40k-row chunk should skip pre-pass"
        );
        // Conservative fallbacks: step-back or non-finite clock must trigger at_risk == true
        let mut back_t: Vec<f64> = (200..200 + n_big).map(|i| i as f64).collect();
        back_t[10] = 199.0;
        assert!(
            bank.cap_prepass_at_risk(0, Some(&ClockCol::F64(back_t)), None, n_big),
            "{label}: step-back in clock must conservatively trigger at_risk"
        );
        let mut nan_t: Vec<f64> = (200..200 + n_big).map(|i| i as f64).collect();
        nan_t[10] = f64::NAN;
        assert!(
            bank.cap_prepass_at_risk(0, Some(&ClockCol::F64(nan_t)), None, n_big),
            "{label}: non-finite clock must conservatively trigger at_risk"
        );
    }

    // CLK-03: non-clearing ring with span > gap_cap scans exact capped stamps
    // so a uniform safe chunk skips the pre-pass (single pass!), while a
    // capped-gap burst that packs rows within the capped span IS caught.
    let mut s_ks_big: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
            "targets": ["y"], "features": ["x0", "x1"],
            "clock": "t", "gap_cap": 10.0, "half_life": 50.0,
            "feature_ks_window_size": 20.0, "feature_ks_recent_span": 5.0}"#,
    )
    .unwrap();
    s_ks_big.check().unwrap();
    let bank_ks_big = Bank::new(vec![s_ks_big]).unwrap();
    assert!(
        !bank_ks_big.cap_prepass_at_risk(0, Some(&clock_big), None, n_big),
        "FeatureKs with span > gap_cap on uniform spacing should stay single-pass (CLK-03)"
    );
    let mut s_ks_tight: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
            "targets": ["y"], "features": ["x0", "x1"],
            "clock": "t", "gap_cap": 10.0, "half_life": 50.0,
            "feature_ks_window_size": 20.0, "feature_ks_recent_span": 5.0,
            "max_state_bytes": 1500}"#,
    )
    .unwrap();
    s_ks_tight.check().unwrap();
    let bank_ks_tight = Bank::new(vec![s_ks_tight]).unwrap();
    // 100 rows spaced by 100.0, each capped to 10.0, with 15 rows sharing
    // stamps: packed within capped span 20.0, well above 1500 bytes.
    let capped_burst: Vec<f64> = (0..100).map(|i| ((i / 25) * 100) as f64).collect();
    assert!(
        bank_ks_tight.cap_prepass_at_risk(0, Some(&ClockCol::F64(capped_burst)), None, 100),
        "FeatureKs with span > gap_cap must still catch capped-gap bursts"
    );

    // 2. Burst hitting cap by exact +1 row on EVERY ring type (with and without
    //    zero-weight and embargo-held rows) must trigger at_risk == true, refuse
    //    whole, and leave save_bytes() byte-identical!
    let burst_specs: &[(&str, &str, bool)] = &[
        // Checks exact clock rings (breaks + spec), plain and with embargo + zero-weight
        (
            "burst_checks_plain",
            r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "gap_cap": 100.0, "half_life": "inf", "min_weight": 2.0,
                "horizon_span": 5.0, "max_state_bytes": 16000,
                "emit_breaks": true, "emit_specification": true}"#,
            false,
        ),
        (
            "burst_checks_embargo_weight",
            r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "weight": "w", "gap_cap": 100.0, "half_life": "inf",
                "min_weight": 2.0, "embargo": 5.0, "max_state_bytes": 24000,
                "emit_calibration": true, "emit_breaks": true, "emit_specification": true}"#,
            true,
        ),
        // FeatureKs clocked rings
        (
            "burst_feature_ks",
            r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "weight": "w", "gap_cap": 100.0, "half_life": 50.0,
                "feature_ks_window_size": 10.0, "feature_ks_recent_span": 2.0,
                "max_state_bytes": 4000}"#,
            true,
        ),
        // ConformalPRing clocked rings
        (
            "burst_conformal_p",
            r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "weight": "w", "gap_cap": 100.0, "half_life": "inf",
                "min_weight": 2.0, "emit_conformal_p": true,
                "conformal_p_window_size": 10.0, "max_state_bytes": 4000}"#,
            true,
        ),
        // Kalman smooth_span (with embargo & zero-weight)
        (
            "burst_kalman_smooth_span",
            r#"{"name": "m", "model": {"type": "kalman", "coef_half_life": 50.0,
                    "smooth_span": 10.0, "emit_smoothed_se": true},
                "targets": ["y"], "features": ["x0", "x1"],
                "clock": "t", "weight": "w", "gap_cap": 100.0, "half_life": 50.0,
                "embargo": 2.0, "max_state_bytes": 20000}"#,
            true,
        ),
        // HMM smooth_span (with zero-weight)
        (
            "burst_hmm_smooth_span",
            r#"{"name": "m", "model": {"type": "hmm", "n_components": 3,
                    "precision_prior": 0.1, "smooth_span": 10.0},
                "targets": [], "features": ["x0", "x1"],
                "clock": "t", "weight": "w", "gap_cap": 100.0, "half_life": 50.0,
                "max_state_bytes": 8000}"#,
            true,
        ),
    ];

    for &(label, spec_json, has_weight) in burst_specs {
        let mut s: Spec = serde_json::from_str(spec_json).unwrap();
        s.check().unwrap();
        // Warm up with sparse unit-clock rows (t = 0, 1, ..., 199), then build a
        // dense burst starting at t = 300.0 spaced by 0.001 (so all burst rows fall
        // inside one span!), plus interleaved zero-weight rows when `has_weight`.
        let warm_t: Vec<f64> = (0..200).map(|i| i as f64).collect();
        let warm_w: Vec<f64> = (0..200)
            .map(|i| if i % 7 == 3 { 0.0 } else { 1.0 })
            .collect();
        let warm_df = make_df(&warm_t, has_weight.then_some(&warm_w));

        let build_burst = |k: usize| -> (DataFrame, ClockCol) {
            // If embargo is set, append 10 tail rows at t = 320..330 to flush embargo
            // rows into the rings while keeping burst rows within the ring span, or
            // simply place rows at 300 + i*0.001 and a flush at 300.5 + embargo.
            let mut ts: Vec<f64> = (0..k).map(|i| 300.0 + i as f64 * 0.001).collect();
            if let Some(emb) = &s.embargo {
                // Flush the burst through embargo while keeping burst stamps within 2*embargo
                // (or smooth_span): advance by emb + 0.5 once after the burst.
                let flush_t = 300.0 + k as f64 * 0.001 + emb.value() + 0.1;
                ts.push(flush_t);
            }
            let ws: Vec<f64> = (0..ts.len())
                .map(|i| {
                    if has_weight && i % 5 == 2 && i + 1 < ts.len() {
                        0.0
                    } else {
                        1.0
                    }
                })
                .collect();
            let col = ClockCol::F64(ts.clone());
            (make_df(&ts, has_weight.then_some(&ws)), col)
        };

        // Binary-search exact burst length `limit` where `limit` fits and `limit + 1` refuses.
        let mut lo = 1usize;
        let mut hi = 64usize;
        loop {
            let mut b = Bank::new(vec![s.clone()]).unwrap();
            b.fit_predict(&warm_df).unwrap();
            let (bdf, _) = build_burst(hi);
            if b.fit_predict(&bdf).is_err() {
                break;
            }
            lo = hi;
            hi *= 2;
            assert!(hi <= 4_096, "{label}: burst never hit cap within 4096 rows");
        }
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            let mut b = Bank::new(vec![s.clone()]).unwrap();
            b.fit_predict(&warm_df).unwrap();
            let (bdf, _) = build_burst(mid);
            if b.fit_predict(&bdf).is_ok() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let limit = lo;
        let mut bank = Bank::new(vec![s.clone()]).unwrap();
        bank.fit_predict(&warm_df).unwrap();
        let before = bank.save_bytes().unwrap();

        let (burst_df, burst_clock) = build_burst(limit + 1);
        assert!(
            bank.cap_prepass_at_risk(0, Some(&burst_clock), None, burst_df.height()),
            "{label}: exact +1 burst (k={}) must trigger at_risk == true",
            limit + 1
        );
        let err = bank
            .fit_predict(&burst_df)
            .expect_err(&format!("{label}: exact +1 burst must refuse"))
            .to_string();
        assert!(
            err.contains("learned none of it"),
            "{label}: exact +1 burst must be refused whole before learning, got: {err}"
        );
        let after = bank
            .save_bytes()
            .unwrap_or_else(|e| panic!("{label}: bank lost after refusal ({err}): {e}"));
        assert_eq!(
            after, before,
            "{label}: save_bytes() mutated on refused burst"
        );
    }

    // 3. Bit-identity check: 4k-row HSP-05, kalman smooth_span, & hmm smooth_span
    //    with pre-pass skipped produce byte-identical state & bit-identical outputs
    //    vs both `window_prepass = false` and 500-row chunking.
    for &(label, spec_json) in &[skip_specs[0], skip_specs[3], skip_specs[4]] {
        let mut s: Spec = serde_json::from_str(spec_json).unwrap();
        if s.coef_every.is_none() {
            s.coef_every = Some(serde_json::from_str("1").unwrap());
        }
        s.check().unwrap();
        let ts: Vec<f64> = (0..4_000).map(|i| i as f64).collect();
        let df = make_df(&ts, None);
        let mut b_whole = Bank::new(vec![s.clone()]).unwrap();
        let out_whole = b_whole.fit_predict(&df).unwrap();
        let mut b_chunked = Bank::new(vec![s]).unwrap();
        let mut parts = Vec::new();
        for start in (0..4_000).step_by(500) {
            parts.push(b_chunked.fit_predict(&df.slice(start as i64, 500)).unwrap());
        }
        assert_eq!(
            b_whole.save_bytes().unwrap(),
            b_chunked.save_bytes().unwrap(),
            "{label}: state bytes differ between whole-chunk (shadow skip) and 500-row chunks"
        );
        let whole_df = DataFrame::new_infer_height(out_whole).unwrap();
        let mut cat_df = DataFrame::new_infer_height(parts.remove(0)).unwrap();
        for p in parts {
            cat_df
                .vstack_mut(&DataFrame::new_infer_height(p).unwrap())
                .unwrap();
        }
        cat_df.rechunk_mut_par();
        let whole_s = whole_df.column("m").unwrap().struct_().unwrap();
        let cat_s = cat_df.column("m").unwrap().struct_().unwrap();
        for (a, b) in whole_s
            .fields_as_series()
            .iter()
            .zip(cat_s.fields_as_series())
        {
            assert!(
                a.equals_missing(&b),
                "{label}: field {} differs between whole-chunk and 500-row chunks",
                a.name()
            );
        }
    }
}

/// CLK-02 & CLK-03: `ClockShadow` uses the stream's capped-step recurrence so
/// (a) `smooth_span == gap_cap` catches bursting groups on the pre-pass and
/// refuses whole without breaking the bank, and (b) `smooth_span > gap_cap`
/// stays single-pass on safe chunks while still catching capped-gap bursts.
#[test]
fn clk02_and_clk03_kalman_smoother_capped_clock_shadow() {
    let make_df = |ts: &[f64]| {
        let n = ts.len();
        let x0: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
        let y: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * x0[i]).collect();
        DataFrame::new_infer_height(vec![
            Column::new("t".into(), ts),
            Column::new("x0".into(), x0),
            Column::new("y".into(), y),
        ])
        .unwrap()
    };

    // CLK-02 repro: smooth_span == gap_cap == 0.1, step 1.0, max_state_bytes = 40_000.
    // 5-row warm chunk, then 500-row chunk with 100 rows sharing each stamp.
    let mut s_eq: Spec = serde_json::from_str(
        r#"{"name": "k", "model": {"type": "kalman", "q": [1e-4, 1e-4], "smooth_span": 0.1},
            "targets": ["y"], "features": ["x0"], "clock": "t", "gap_cap": 0.1,
            "half_life": "inf", "max_state_bytes": 40000}"#,
    )
    .unwrap();
    s_eq.check().unwrap();
    let mut bank = Bank::new(vec![s_eq]).unwrap();
    let warm = make_df(&[0.0, 1.0, 2.0, 3.0, 4.0]);
    bank.fit_predict(&warm).unwrap();
    let before = bank.save_bytes().unwrap();

    let burst_ts: Vec<f64> = (0..500).map(|i| 10.0 + (i / 100) as f64).collect();
    let burst_df = make_df(&burst_ts);
    let err = bank.fit_predict(&burst_df).unwrap_err().to_string();
    assert!(
        err.contains("refused the chunk") && err.contains("40000"),
        "expected whole-chunk refusal, got: {err}"
    );
    assert!(
        !bank.is_broken(),
        "bank must stay unbroken after pre-pass refusal (CLK-02)"
    );
    assert_eq!(
        bank.save_bytes().unwrap(),
        before,
        "saved state must be byte-identical after whole-chunk refusal"
    );

    // CLK-03 repro: smooth_span = 10.0 > gap_cap = 5.0 stays single-pass on
    // uniform spacing and still catches capped-gap bursts.
    let mut s_gt: Spec = serde_json::from_str(
        r#"{"name": "k", "model": {"type": "kalman", "q": [1e-4, 1e-4], "smooth_span": 10.0},
            "targets": ["y"], "features": ["x0"], "clock": "t", "gap_cap": 5.0,
            "half_life": "inf", "max_state_bytes": 40000}"#,
    )
    .unwrap();
    s_gt.check().unwrap();
    let bank_gt = Bank::new(vec![s_gt]).unwrap();
    let safe_ts: Vec<f64> = (0..1_000).map(|i| i as f64).collect();
    assert!(
        !bank_gt.cap_prepass_at_risk(0, Some(&rheon_polars::ClockCol::F64(safe_ts)), None, 1_000),
        "kalman smooth_span=10 > gap_cap=5 on safe spacing must be single-pass (CLK-03)"
    );
    let capped_ts: Vec<f64> = (0..500).map(|i| (i / 100) as f64 * 100.0).collect();
    assert!(
        bank_gt.cap_prepass_at_risk(0, Some(&rheon_polars::ClockCol::F64(capped_ts)), None, 500),
        "kalman smooth_span=10 > gap_cap=5 must still flag capped-gap bursts"
    );
}

/// CLK-05: counter refusal on a spec with `emit_breaks` + `emit_specification`
/// (and NO `emit_calibration`) says "the diagnostics' clock rings", never
/// "the calibration's clock rings".
#[test]
fn clk05_counter_refusal_uses_specs_clock_rings_words() {
    let mut s: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
            "targets": ["y"], "features": ["x0"],
            "clock": "t", "gap_cap": 100.0, "half_life": "inf",
            "horizon_span": 10.0, "emit_breaks": true, "emit_specification": true,
            "max_state_bytes": 6000}"#,
    )
    .unwrap();
    s.check().unwrap();
    let mut bank = Bank::new(vec![s]).unwrap();
    let n = 400usize;
    let ts: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01).collect();
    let x0: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin()).collect();
    let y: Vec<f64> = (0..n).map(|i| 2.0 * x0[i] + 0.1).collect();
    let df = DataFrame::new_infer_height(vec![
        Column::new("t".into(), ts),
        Column::new("x0".into(), x0),
        Column::new("y".into(), y),
    ])
    .unwrap();
    let err = bank.fit_predict(&df).unwrap_err().to_string();
    assert!(
        err.contains("the diagnostics' clock rings"),
        "expected \"the diagnostics' clock rings\", got: {err}"
    );
    assert!(
        !err.contains("the calibration's clock rings"),
        "must not say calibration when emit_calibration is false: {err}"
    );
}

/// LIM-02: row-counted `conformal_p_window_rows` rings are counted in
/// `total_bytes()` and enforced by `max_total_bytes`.
#[test]
fn lim02_row_counted_conformal_p_rings_counted_in_total_bytes() {
    let mut s: Spec = serde_json::from_str(
        r#"{"name": "m", "model": {"type": "ewridge", "ridge": 1e-6},
            "targets": ["y"], "features": ["x0"], "group": "g",
            "half_life": 50.0, "emit_conformal_p": true,
            "conformal_p_window_rows": 4000}"#,
    )
    .unwrap();
    s.check().unwrap();

    // 20 groups x 250 rows each: each row-counted conformal-p ring holds
    // ~250 * 24 = 6,000 B (or up to 4000 * 24 = 96,000 B); across 20 groups
    // that exceeds 100,000 B!
    let n_groups = 20usize;
    let per_group = 400usize;
    let n = n_groups * per_group;
    let gs: Vec<String> = (0..n).map(|i| format!("g{}", i % n_groups)).collect();
    let x0: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).sin()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 1.5 * x0[i] + ((i % 7) as f64) * 0.1)
        .collect();
    let df = DataFrame::new_infer_height(vec![
        Column::new("g".into(), gs),
        Column::new("x0".into(), x0),
        Column::new("y".into(), y),
    ])
    .unwrap();

    let mut uncapped = Bank::new(vec![s.clone()]).unwrap();
    uncapped.fit_predict(&df).unwrap();
    let total = uncapped.total_bytes();
    assert!(
        total > 150_000,
        "expected row-counted conformal-p rings across 20 groups to contribute >150 KB, got {total}"
    );

    let mut capped = Bank::new_with_total(vec![s], Some(100_000.0)).unwrap();
    // Chunk 1 fills the 20 row-counted conformal-p rings past 100 KB.
    capped.fit_predict(&df).unwrap();
    assert!(capped.total_bytes() > 150_000, "{}", capped.total_bytes());
    let before = capped.save_bytes().unwrap();
    // Chunk 2 is refused whole under max_total_bytes = 100_000.
    let err = capped
        .fit_predict(&df.slice(0, 40))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("max_total_bytes") && err.contains("100000"),
        "expected max_total_bytes refusal, got: {err}"
    );
    assert_eq!(capped.save_bytes().unwrap(), before);
    // Loading the saved bank preserves the counted ring bytes in total_bytes().
    capped.take_notices();
    let loaded = Bank::load_bytes(&before, None).unwrap();
    assert_eq!(loaded.total_bytes(), capped.total_bytes());
}

/// CAP-01: `Bank::new_with_total` and `Bank::load_bytes_with_total` check
/// specs' `max_state_bytes` against `max_total_bytes` BEFORE constructing or
/// allocating models.
#[test]
fn cap01_new_and_load_check_caps_against_total_before_allocating() {
    let mut big_hst: Spec = serde_json::from_str(
        r#"{"name": "h", "model": {"type": "half_space_trees", "n_trees": 1, "height": 22, "window_rows": 10},
            "features": ["x0"], "max_state_bytes": 135266304}"#,
    )
    .unwrap();
    big_hst.check().unwrap();
    let err = Bank::new_with_total(vec![big_hst.clone()], Some((64u64 << 20) as f64))
        .err()
        .unwrap();
    assert!(
        err.contains("max_total_bytes") && err.contains("max_state_bytes"),
        "{err}"
    );

    // Save a small bank, then load it with a smaller max_total_bytes than its
    // spec's max_state_bytes: refused upfront before restoring models.
    let mut small: Spec = serde_json::from_str(
        r#"{"name": "r", "model": {"type": "ewridge", "ridge": 1e-6},
            "targets": ["y"], "features": ["x0"], "half_life": 20.0,
            "emit_robust_se": true, "max_state_bytes": 524288}"#,
    )
    .unwrap();
    small.check().unwrap();
    let bank = Bank::new(vec![small.clone()]).unwrap();
    let saved = bank.save_bytes().unwrap();
    let err = Bank::load_bytes_with_total(&saved, Some(&[small]), Some(262_144.0))
        .err()
        .unwrap();
    assert!(
        err.contains("max_total_bytes") && err.contains("max_state_bytes"),
        "{err}"
    );
}

/// CAP-05 (a): `corrchange` with `window_rows` above the 64 MiB default cap
/// can be raised via `max_state_bytes > 64 MiB`, while a cap below 64 MiB
/// alongside `window_rows` remains refused.
#[test]
fn cap05_corrchange_row_window_accepts_raised_cap() {
    let mut over_default: Spec = serde_json::from_str(
        r#"{"name": "cc", "model": {"type": "corrchange", "window_rows": 4194305},
            "features": ["x0", "x1"]}"#,
    )
    .unwrap();
    // A saved bank's spec passes; a new bank is refused.
    over_default.check().unwrap();
    let err = Bank::new(vec![over_default]).map(|_| ()).unwrap_err();
    assert!(err.contains("max_state_bytes"), "{err}");

    // Raising max_state_bytes past 64 MiB succeeds at spec validation.
    let mut raised: Spec = serde_json::from_str(
        r#"{"name": "cc", "model": {"type": "corrchange", "window_rows": 4194305},
            "features": ["x0", "x1"], "max_state_bytes": 67108880}"#,
    )
    .unwrap();
    raised.check().unwrap();

    // A cap below 64 MiB beside window_rows stays refused.
    let too_low: Spec = serde_json::from_str(
        r#"{"name": "cc", "model": {"type": "corrchange", "window_rows": 50},
            "features": ["x0", "x1"], "max_state_bytes": 10000}"#,
    )
    .unwrap();
    let err = Bank::new(vec![too_low]).map(|_| ()).unwrap_err();
    assert!(err.contains("window_rows"), "{err}");
}

/// PIN-04: JSON/TOML specs accept `limits = "learned"`, `limits = {"x0": "learned"}`,
/// and `radius = "auto"`, resolving identically to omitted defaults.
#[test]
fn pin04_spec_json_accepts_limits_learned_and_radius_auto() {
    let h_none: Spec = serde_json::from_str(
        r#"{"name": "h", "model": {"type": "half_space_trees", "n_trees": 3, "height": 3, "window_rows": 10, "seed": 7},
            "features": ["x0", "x1"]}"#,
    )
    .unwrap();
    let h_str: Spec = serde_json::from_str(
        r#"{"name": "h", "model": {"type": "half_space_trees", "n_trees": 3, "height": 3, "window_rows": 10, "seed": 7, "limits": "learned"},
            "features": ["x0", "x1"]}"#,
    )
    .unwrap();
    let h_map: Spec = serde_json::from_str(
        r#"{"name": "h", "model": {"type": "half_space_trees", "n_trees": 3, "height": 3, "window_rows": 10, "seed": 7, "limits": {"x0": "learned", "x1": "learned"}},
            "features": ["x0", "x1"]}"#,
    )
    .unwrap();
    let mut b1 = Bank::new(vec![h_none]).unwrap();
    let mut b2 = Bank::new(vec![h_str]).unwrap();
    let mut b3 = Bank::new(vec![h_map]).unwrap();
    let df = DataFrame::new_infer_height(vec![
        Column::new(
            "x0".into(),
            (0..30).map(|i| (i as f64) * 0.1).collect::<Vec<_>>(),
        ),
        Column::new(
            "x1".into(),
            (0..30).map(|i| -(i as f64) * 0.2).collect::<Vec<_>>(),
        ),
    ])
    .unwrap();
    let o1 = b1.fit_predict(&df).unwrap();
    let o2 = b2.fit_predict(&df).unwrap();
    let o3 = b3.fit_predict(&df).unwrap();
    assert!(o1[0].equals_missing(&o2[0]));
    assert!(o1[0].equals_missing(&o3[0]));

    let t_none: Spec = serde_json::from_str(
        r#"{"name": "t", "model": {"type": "hoeffding_tree_regressor", "grace_period": 20.0},
            "targets": ["y"], "features": ["x0"]}"#,
    )
    .unwrap();
    let t_auto: Spec = serde_json::from_str(
        r#"{"name": "t", "model": {"type": "hoeffding_tree_regressor", "grace_period": 20.0, "radius": "auto"},
            "targets": ["y"], "features": ["x0"]}"#,
    )
    .unwrap();
    assert_eq!(t_none, t_auto);
}

/// AMF-01: Mondrian forest cap notice and load refusal honestly note that
/// raising `max_state_bytes` on a saturated forest allows new splits only in
/// newly reached regions outside already-stretched boxes.
#[test]
fn amf01_honest_cap_notice_and_load_refusal() {
    let mut s: Spec = serde_json::from_str(
        r#"{"name": "f", "model": {"type": "amf_regressor", "n_estimators": 2, "seed": 7},
            "targets": ["y"], "features": ["x0", "x1"], "max_state_bytes": 1024}"#,
    )
    .unwrap();
    s.check().unwrap();
    let mut bank = Bank::new(vec![s]).unwrap();
    let n = 40usize;
    let x0: Vec<f64> = (0..n).map(|i| (i as f64) * 0.31).collect();
    let x1: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.73).sin()).collect();
    let y: Vec<f64> = (0..n).map(|i| x0[i] + x1[i]).collect();
    let df = DataFrame::new_infer_height(vec![
        Column::new("x0".into(), x0),
        Column::new("x1".into(), x1),
        Column::new("y".into(), y),
    ])
    .unwrap();
    bank.fit_predict(&df).unwrap();
    let notices = bank.take_notices();
    assert!(
        notices.iter().any(|n| n.contains("reached its node budget")
            && n.contains("stops cutting")
            && n.contains("newly reached regions outside already-stretched")),
        "{notices:#?}"
    );
    let saved = bank.save_bytes().unwrap();
    let mut tighter: Spec = serde_json::from_str(
        r#"{"name": "f", "model": {"type": "amf_regressor", "n_estimators": 2, "seed": 7},
            "targets": ["y"], "features": ["x0", "x1"], "max_state_bytes": 384}"#,
    )
    .unwrap();
    tighter.check().unwrap();
    let err = Bank::load_bytes(&saved, Some(&[tighter])).err().unwrap();
    assert!(
        err.contains("already-stretched leaf boxes") && err.contains("rebuild"),
        "{err}"
    );
}
