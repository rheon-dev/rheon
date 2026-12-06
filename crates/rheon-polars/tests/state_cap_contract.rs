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
    r#"{"type": "bandit", "arms": ["a", "b"]}"#,
    r#"{"type": "half_space_trees"}"#,
    r#"{"type": "random_cut_forest"}"#,
    r#"{"type": "sarima", "order": [1, 0, 0]}"#,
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
    } else if is("dcc") {
        r#"["y", "z"]"#
    } else {
        r#"["y"]"#
    };
    let undecayed = [
        "sarima",
        "bocpd",
        "audit",
        "garch",
        "tdigest",
        "hoeffding_tree_classifier",
        "hoeffding_tree_regressor",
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
        let built = Bank::new(vec![given.clone()]);
        match &built {
            Ok(_) => assert!(takes, "{model}: took a cap its spec says it does not"),
            Err(e) => {
                assert!(!takes, "{model}: refused a cap its spec says it takes: {e}");
                assert!(e.contains("max_state_bytes"), "{model}: {e}");
            }
        }
        if takes {
            let stream = Stream::new_for(&given, 0).unwrap();
            for (_, m) in &stream.models {
                if let Some((_, c)) = m.held_state() {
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
    assert_eq!(with_p.model_state_cap(), Some(cap / 9));
    assert_eq!(with_p.conformal_p_cap_bytes(), cap / 9);
    let words = with_p.cap_share_words().unwrap();
    assert!(
        words.contains("8 model instances and the conformal p-value rings"),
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
    let e = s.check().unwrap_err();
    assert!(e.contains("at most"), "{e}");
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

    // 6. Ceiling overflow never prescribes an illegal value above 64 MiB.
    let huge_iso: Spec = serde_json::from_str(
        r#"{"name": "big", "model": {"type": "isotonic", "window_rows": 700000},
            "targets": ["y"], "features": ["x0"], "clock": "t",
            "gap_cap": 1000.0, "embargo": 10.0, "max_state_bytes": 67108864}"#,
    )
    .unwrap();
    let mut huge_iso = huge_iso;
    let herr = huge_iso.check().unwrap_err();
    assert!(herr.contains("above the 67108864 (64 MiB) limit"), "{herr}");
    assert!(!herr.contains("to at least"), "{herr}");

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
/// was refused under, never above the 64 MiB ceiling -- with one byte below
/// the last refused. Two shares come from a half-life grid where the kind
/// decays, else from `emit_conformal_p` or an `embargo`, whichever it takes.
#[test]
fn every_kind_s_refusal_under_a_shared_cap_prescribes_a_total() {
    let ceiling = rheon_core::STATE_BYTES_CEILING;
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
            assert!(want <= ceiling, "{model}: prescribes {want}: {e}");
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

/// A share's number is rewritten only where it ends: under a share of 13
/// bytes, a line that also names a cap of 131072 keeps that number.
#[test]
fn a_share_is_not_rewritten_inside_a_longer_number() {
    let s: Spec = serde_json::from_str(
        r#"{"name": "s", "model": {"type": "isotonic"}, "targets": ["y"], "features": ["x0"],
            "clock": "t", "gap_cap": 1000.0, "embargo": 10.0, "max_state_bytes": 26}"#,
    )
    .unwrap();
    assert_eq!(s.part_cap(), Some(13));
    let got = s.rewrite_part_cap_refusal(
        "m: holds 20 bytes, past max_state_bytes of 13; a group like it holds \
         max_state_bytes of 131072, max_state_bytes 13 and max_state_bytes 1300."
            .to_string(),
    );
    assert!(got.contains("past its share of 13 bytes;"), "{got}");
    assert!(got.contains("max_state_bytes of 131072"), "{got}");
    assert!(got.contains("its share of 13 bytes and"), "{got}");
    assert!(got.contains("max_state_bytes 1300"), "{got}");
}

/// A refusal never prescribes a `max_state_bytes` above the 64 MiB
/// ceiling, an illegal value: below it the raise is named with its number,
/// above it the raise is left out. Unshared, so nothing rewrites the text.
#[test]
fn a_refusal_names_a_raise_only_below_the_ceiling() {
    let ceiling = rheon_core::STATE_BYTES_CEILING;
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
        assert!(e.contains("max_state_bytes"), "{what}: {e}");
        assert!(prescribed_caps(&e).is_empty(), "{what}: {e}");
        assert!(!e.contains("at most 64 MiB"), "{what}: {e}");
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
    // Every kind but the five whose prediction reads the newest values
    // learned as lags, `audit`, which has no target to wait for, and
    // `rcov`, whose spec here closes its groups, which cannot release rows.
    let not = ["ar", "vector_ar", "sarima", "garch", "dcc", "audit", "rcov"];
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
