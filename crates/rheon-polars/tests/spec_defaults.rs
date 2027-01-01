//! The clock's settings as task 120 decided them (the user, 2026-09-28).
//! `gap_cap` is a cap on a step and nothing else: finite and above 0.
//! `restart_after_step_back` has no default derived from it -- the caller
//! says what a late row is: unset, the default, every step back is refused
//! and no minimum is read; given, what is given is what the clock reads, `0`
//! included (one name since task 144). `session_gap` is finite or `"reset"`.

use rheon_core::OnClockReset;
use rheon_polars::Spec;
use serde_json::{Value, json};

fn cfg(top: &str) -> Result<rheon_core::ClockCfg, String> {
    let text = format!(
        "name = \"m\"\ntargets = [\"y\"]\nfeatures = [\"x0\"]\n{top}\n[model]\ntype = \"ewridge\"\n"
    );
    let spec: Spec = toml::from_str(&text).unwrap_or_else(|e| panic!("did not parse: {e}\n{text}"));
    spec.clock_cfg()
}

const CLOCK: &str = "half_life = 10.0\nclock = \"t\"\ngap_cap = 100.0\n";

#[test]
fn unset_refuses_a_step_back_and_reads_no_minimum() {
    let c = cfg(CLOCK).unwrap();
    assert_eq!(c.on_clock_reset, OnClockReset::Error);
    assert_eq!(c.min_backwards_jump, 0.0);
}

#[test]
fn a_restart_threshold_reads_as_given() {
    // The cap plays no part: a minimum above it is the caller's to give.
    for v in [0.0, 5.0, 500.0] {
        let c = cfg(&format!("{CLOCK}restart_after_step_back = {v:?}")).unwrap();
        assert_eq!(c.min_backwards_jump, v);
        assert_eq!(c.on_clock_reset, OnClockReset::ResetState);
    }
    let err = cfg(&format!("{CLOCK}restart_after_step_back = -1.0")).unwrap_err();
    assert!(
        err.contains("restart_after_step_back must be finite and at least 0 clock units, but it is -1. Set restart_after_step_back to 0 to reset the model at every step back, or to a finite positive value."),
        "{err}"
    );
}

#[test]
fn max_dclock_is_finite_and_above_zero() {
    let with = |v: &str| cfg(&format!("half_life = 10.0\nclock = \"t\"\ngap_cap = {v}"));
    let err = with("0.0").unwrap_err();
    assert!(
        err.contains("must be above 0") && err.contains("set half_life to inf"),
        "{err}"
    );
    let err = with("inf").unwrap_err();
    assert!(err.contains("must be finite"), "{err}");
    assert!(
        with("-5.0")
            .unwrap_err()
            .contains("must be finite and above 0, but it is -5")
    );
    assert_eq!(with("1e-9").unwrap().gap_cap, 1e-9);
}

#[test]
fn session_gap_is_finite_or_reset() {
    let with = |v: &str| cfg(&format!("{CLOCK}session = \"s\"\nsession_gap = {v}"));
    let err = with("inf").unwrap_err();
    assert!(
        err.contains("must be finite") && err.contains("\"reset\""),
        "{err}"
    );
    assert!(with("0.0").is_ok() && with("\"reset\"").is_ok());
}

/// The two readiness gates (docs/WARMUP-AND-CONVERGENCE.md §2), resolved:
/// `min_settled_frac` is off, `max_error_inflation` is `sqrt(2)` -- the
/// estimation variance equal to the noise -- and `ewridge`, which that gate
/// serves, no longer takes the `k + 1` floor `min_weight` gave it, where
/// every model without a noise statistic keeps its own default.
fn parsed(top: &str, model: &str) -> Spec {
    let text = format!(
        "name = \"m\"\ntargets = [\"y\"]\nfeatures = [\"x0\", \"x1\"]\nhalf_life = 10.0\n{top}\n[model]\n{model}\n"
    );
    toml::from_str(&text).unwrap_or_else(|e| panic!("did not parse: {e}\n{text}"))
}

#[test]
fn the_settled_gate_is_off_and_the_noise_gate_is_root_two() {
    let spec = parsed("", "type = \"ewridge\"");
    assert_eq!(spec.min_settled_frac_or_default(), 0.0);
    assert_eq!(spec.max_error_inflation_or_default(), 2f64.sqrt());
    let spec = parsed(
        "min_settled_frac = 0.5\nmax_error_inflation = 1.1",
        "type = \"ewridge\"",
    );
    assert_eq!(spec.min_settled_frac_or_default(), 0.5);
    assert_eq!(spec.max_error_inflation_or_default(), 1.1);
}

#[test]
fn ewridge_drops_the_count_floor_and_the_others_keep_theirs() {
    assert_eq!(
        parsed("", "type = \"ewridge\"").min_periods_per_target(),
        vec![0.0]
    );
    assert_eq!(
        parsed("", "type = \"lasso\"\npenalties = [0.1]").min_periods_per_target(),
        vec![3.0]
    );
    // `rls` and `kalman` have a start gate by default. `rls` keeps the floor
    // of a row a coefficient beside it, for the rows after a gap; `kalman`'s
    // reads the noise's memory and not the fit's, so its gate stands in for
    // it. With the gate off, or on another form, both have it (PLAN 901).
    assert_eq!(
        parsed("", "type = \"rls\"").min_periods_per_target(),
        vec![3.0]
    );
    assert_eq!(
        parsed("", "type = \"kalman\"\ncoef_half_life = 20.0").min_periods_per_target(),
        vec![0.0]
    );
    assert_eq!(
        parsed("max_error_inflation = inf", "type = \"rls\"").min_periods_per_target(),
        vec![3.0]
    );
    assert_eq!(
        parsed(
            "error_inflation_form = \"per_row\"",
            "type = \"kalman\"\ncoef_half_life = 20.0"
        )
        .min_periods_per_target(),
        vec![3.0]
    );
    assert_eq!(
        parsed("min_weight = 7.0", "type = \"ewridge\"").min_periods_per_target(),
        vec![7.0]
    );
}

// The defaults a spec leaves to this side, read the way the API snapshot
// reads them (`rheon_polars::resolved_defaults`, `tests/api_surface.txt`'s
// `[resolved defaults]`). Each expected value is the one the documentation
// states -- the README, the spec's and the models' doc comments, the paper a
// rule comes from -- not one read back from the code (review 2026-10-06,
// AP1, DB4).

/// What a spec written in TOML, as the CLI reads one, resolves to.
fn resolved(text: &str) -> Value {
    let spec: Spec = toml::from_str(text).unwrap_or_else(|e| panic!("did not parse: {e}\n{text}"));
    rheon_codec::resolved_defaults(&spec).unwrap_or_else(|e| panic!("{e}\n{text}"))
}

/// A spec over two features and one target with a half-life of 10, `top`
/// beside it, and `model` as its `[model]` table.
fn resolved_with(top: &str, model: &str) -> Value {
    resolved(&format!(
        "name = \"m\"\ntargets = [\"y\"]\nfeatures = [\"x0\", \"x1\"]\nhalf_life = 10.0\n{top}\n\
         [model]\n{model}\n"
    ))
}

/// The two defaults the stability table said nothing pinned (DB4):
/// `emit_averaged`'s sharpness `average_eta = 1` and `sgd`'s gradient clip
/// `clip_gradient = 1e3`.
#[test]
fn average_eta_is_one_and_the_sgd_clip_a_thousand() {
    let r = resolved_with("", "type = \"sgd\"");
    assert_eq!(r["stream"]["average_eta"], 1.0);
    assert_eq!(r["model"]["clip_gradient"], 1e3);
    let r = resolved_with("", "type = \"sgd\"\nclip_gradient = 5.0");
    assert_eq!(r["model"]["clip_gradient"], 5.0);
}

/// `pa`'s and `sgd`'s insensitivity band defaults to 0.01 of the target's
/// own spread, as their docs state: errors under 1% of the spread do not
/// move the fit (docs/PLAN.md task 203; task 207 measured the band against
/// the residual's spread capped by the target's, and kept it). A given
/// `eps` is taken.
#[test]
fn the_insensitivity_band_is_a_hundredth_of_the_targets_spread() {
    let r = resolved_with("", "type = \"pa\"");
    assert_eq!(r["model"]["eps"], 0.01);
    let r = resolved_with("", "type = \"pa\"\neps = 0.1");
    assert_eq!(r["model"]["eps"], 0.1);
    let r = resolved_with("", "type = \"sgd\"\nloss = \"epsilon_insensitive\"");
    assert_eq!(
        r["model"]["loss"],
        json!({"epsilon_insensitive": {"eps": 0.01}})
    );
    let r = resolved_with(
        "",
        "type = \"sgd\"\nloss = \"epsilon_insensitive\"\neps = 0.1",
    );
    assert_eq!(
        r["model"]["loss"],
        json!({"epsilon_insensitive": {"eps": 0.1}})
    );
}

/// `pa`'s and `sgd`'s `eps_outlier_threshold` defaults to the root of the
/// count at which a normal variance is known to 0.3, `sqrt(1 + 2 / 0.3²)`, as
/// their docs state, and the model's configuration says so only where it is
/// another. A given one is taken.
#[test]
fn the_tubes_threshold_is_the_root_of_a_known_variances_count() {
    let default = rheon_core::EPS_OUTLIER_THRESHOLD;
    assert_eq!(default, (1.0 + 2.0 / (0.3f64 * 0.3)).sqrt());
    for model in [
        "type = \"pa\"",
        "type = \"sgd\"\nloss = \"epsilon_insensitive\"",
    ] {
        let of = |more: &str| resolved_with("", &format!("{model}{more}"))["model"].clone();
        let key = "eps_outlier_threshold";
        assert_eq!(of("")[key], Value::Null);
        assert_eq!(of(&format!("\n{key} = {default:?}"))[key], Value::Null);
        assert_eq!(of(&format!("\n{key} = 10.5"))[key], 10.5);
        assert_eq!(of(&format!("\n{key} = inf"))[key], "inf");
    }
}

/// `sgd`'s `start_outlier_threshold` defaults to 2 robust scales, as its docs
/// state, and the model's configuration says so only where it is another. A
/// given one is taken.
#[test]
fn the_start_cut_is_two_scales() {
    assert_eq!(rheon_core::SGD_START_OUTLIER_THRESHOLD, 2.0);
    let model = "type = \"sgd\"\nloss = \"epsilon_insensitive\"";
    let r = resolved_with("", model);
    assert_eq!(r["model"]["start_outlier_threshold"], Value::Null);
    let r = resolved_with("", &format!("{model}\nstart_outlier_threshold = 4.5"));
    assert_eq!(r["model"]["start_outlier_threshold"], 4.5);
    let r = resolved_with("", &format!("{model}\nstart_outlier_threshold = inf"));
    assert_eq!(r["model"]["start_outlier_threshold"], "inf");
}

/// `pa`'s `c` defaults to 1, in the target's units under PA-I, as its docs
/// state (review round 5, G5). A given `c` is taken.
#[test]
fn pas_c_is_one() {
    let r = resolved_with("", "type = \"pa\"");
    assert_eq!(r["model"]["c"], 1.0);
    let r = resolved_with("", "type = \"pa\"\nc = 0.1");
    assert_eq!(r["model"]["c"], 0.1);
}

/// The diagnostics' defaults as `Spec`'s fields document them, the readiness
/// gates as the README's *Warm-up* table does, and each given value taken.
#[test]
fn the_stream_settings_resolve_as_documented() {
    let r = resolved_with("", "type = \"ewridge\"");
    let s = &r["stream"];
    assert_eq!(s["drift_action"], "flag");
    assert_eq!(s["drift_delta"], 0.5);
    assert_eq!(s["drift_threshold"], 8.0);
    assert_eq!(s["drift_cap"], 4.0);
    // Absent is the fixed step a spec saved before `"auto"` has; the Python
    // builders write `"auto"` (tests/test_label_clock.py holds both sides).
    assert_eq!(s["conformal_rate"], 0.05);
    assert_eq!(s["resid_autocorr_lag"], 1);
    assert_eq!(s["average_eta"], 1.0);
    assert_eq!(s["min_settled_frac"], 0.0);
    assert_eq!(s["max_error_inflation"], 2f64.sqrt());
    assert_eq!(s["window_budget"], Value::Null);
    assert!(s.get("shards").is_none(), "{s}");
    let r = resolved_with(
        "emit_drift = true\ndrift_action = \"reset\"\ndrift_delta = 0.25\n\
         drift_threshold = 5.0\nconformal = 0.9\nconformal_rate = 0.1\nemit_autocorr = true\n\
         resid_autocorr_lag = 3\nemit_averaged = true\naverage_eta = 2.0\n\
         min_settled_frac = 0.5\nmax_error_inflation = \"inf\"",
        "type = \"ewridge\"\nridge = [0.1, 1.0]",
    );
    let s = &r["stream"];
    assert_eq!(s["drift_action"], "reset");
    assert_eq!(s["drift_delta"], 0.25);
    assert_eq!(s["drift_threshold"], 5.0);
    assert_eq!(s["conformal_rate"], 0.1);
    assert_eq!(s["resid_autocorr_lag"], 3);
    assert_eq!(s["average_eta"], 2.0);
    assert_eq!(s["min_settled_frac"], 0.5);
    assert_eq!(s["max_error_inflation"], "inf");
    // The delay-aware step resolves as the word it was given (task 342b).
    let r = resolved_with(
        "conformal = 0.9\nconformal_rate = \"auto\"",
        "type = \"ewridge\"",
    );
    assert_eq!(r["stream"]["conformal_rate"], "auto");
}

/// `ewridge`'s gate is its noise statistic, so its `min_weight` resolves
/// to 0 (the README's last row), in the model too: the floor of its first
/// solve is Kish's size of a row per unknown, not a weight (under
/// `error_inflation_form = "in_sample"`, the form a kept state goes on
/// under, the model keeps a weight of a row per unknown). `rls` and a
/// linear-Gaussian `kalman` read the bound at their start alone: `rls`
/// keeps the floor beside it, as every other regression does, and `kalman`
/// has none.
#[test]
fn the_ridge_keeps_its_count_floor_in_the_model_and_gates_at_zero() {
    let r = resolved_with("", "type = \"ewridge\"");
    assert_eq!(r["stream"]["min_weight"], json!([0.0]));
    assert_eq!(r["model"]["min_weight"], 0.0);
    let r = resolved_with("error_inflation_form = \"in_sample\"", "type = \"ewridge\"");
    assert_eq!(r["stream"]["min_weight"], json!([0.0]));
    assert_eq!(r["model"]["min_weight"], 3.0);
    let r = resolved_with("", "type = \"rls\"");
    assert_eq!(r["stream"]["min_weight"], json!([3.0]));
    assert_eq!(r["model"]["min_weight"], 3.0);
    assert_eq!(r["stream"]["error_inflation_form"], "bound");
    let r = resolved_with("max_error_inflation = inf", "type = \"rls\"");
    assert_eq!(r["stream"]["min_weight"], json!([3.0]));
    assert_eq!(r["model"]["min_weight"], 3.0);
}

/// The clock policy as task 120 decided it: without a clock, a row is one
/// step with no cap and every step back is refused; given, each setting is
/// what the spec says, under the name the spec spells it by --
/// `restart_after_step_back`, null unset, since task 144 folded the core's
/// `on_clock_reset` and `min_backwards_jump` into it (review round 5, C5:
/// the snapshot pinned the two core names, which no spec takes).
#[test]
fn the_clock_policy_resolves_as_task_120_decided() {
    let r = resolved_with("", "type = \"ewridge\"");
    assert_eq!(
        r["clock"],
        json!({"gap_cap": "inf", "on_step_back": "error", "restart_after_step_back": null, "session_gap": null})
    );
    let clocked = "clock = \"t\"\ngap_cap = 5.0\nrestart_after_step_back = 2.0\nsession = \"s\"";
    let r = resolved_with(
        &format!("{clocked}\nsession_gap = 3.0"),
        "type = \"ewridge\"",
    );
    assert_eq!(
        r["clock"],
        json!({"gap_cap": 5.0, "on_step_back": "error", "restart_after_step_back": 2.0, "session_gap": 3.0})
    );
    let r = resolved_with(
        "clock = \"t\"\ngap_cap = 5.0\non_step_back = \"skip\"",
        "type = \"ewridge\"",
    );
    assert_eq!(
        r["clock"],
        json!({"gap_cap": 5.0, "on_step_back": "skip", "restart_after_step_back": null, "session_gap": null})
    );
    let r = resolved_with(
        "clock = \"t\"\ngap_cap = 5.0\non_step_back = \"skip\"\nrestart_after_step_back = 2.0",
        "type = \"ewridge\"",
    );
    assert_eq!(
        r["clock"],
        json!({"gap_cap": 5.0, "on_step_back": "skip", "restart_after_step_back": 2.0, "session_gap": null})
    );
    let r = resolved_with(
        &format!("{clocked}\nsession_gap = \"reset\""),
        "type = \"ewridge\"",
    );
    assert_eq!(r["clock"]["session_gap"], "reset");
    // 0 restarts at every step back, and reads as the 0 it is, not as unset.
    let r = resolved_with(
        "clock = \"t\"\ngap_cap = 5.0\nrestart_after_step_back = 0.0",
        "type = \"ewridge\"",
    );
    assert_eq!(r["clock"]["restart_after_step_back"], 0.0);
}

/// A window refuses past 256 MiB where its spec names no budget
/// (`ModelKind::window_budget`), and runs under the one it names.
#[test]
fn a_window_runs_under_a_256_mib_refusing_budget_unless_told() {
    let r = resolved_with("", "type = \"ewridge\"\nwindow_size = 100.0");
    assert_eq!(r["stream"]["window_budget"], json!({"refuse": 256.0}));
    let r = resolved_with(
        "",
        "type = \"ewridge\"\nwindow_size = 100.0\nwindow_budget = { thin = \"inf\" }",
    );
    assert_eq!(r["stream"]["window_budget"], json!({"thin": "inf"}));
}

/// The values a model derives from a field left unset, by its documented
/// rule: `bocpd`'s `nu0` (3 under `diag`, `d + 1` and `(d + 1)/2` rows more under `gaussian`) and the
/// first rows' mean and scale (held until the scale's relative standard
/// error is 1/2, or `warm_rows = d + 2` for the mean alone), which no build of a spec
/// can show and read "data" (`BocpdCfg`; docs/PLAN.md task 195, U4 and U5);
/// `rcov`'s pre-averaging window `ceil(theta * n^0.6)` (CKP
/// Eq. 16, `theta` 1) and ring `ceil(c* * n^0.6)` with BNHLS's Parzen
/// `c* = 3.5134`; `marginal`'s bin budget of 256 MiB; and a single shard.
#[test]
fn the_models_derive_what_their_spec_leaves_unset() {
    let bocpd = |extra: &str| {
        resolved(&format!(
            "name = \"m\"\nfeatures = [\"x0\", \"x1\"]\n[model]\ntype = \"bocpd\"\n{extra}\n"
        ))
    };
    assert_eq!(
        bocpd("")["derived"],
        json!({"mean_prior": "data", "degrees_of_freedom_prior": 3.0, "covariance_prior": "data", "warm_rows": "scale_rel_se_0.5"})
    );
    // Only the mean from the rows: `d + 2` of them (PLAN 584 M16-6 holds
    // the scale's warm-up to its precision instead, the line above).
    assert_eq!(
        bocpd("covariance_prior = [2.0]")["derived"]["warm_rows"],
        json!(4)
    );
    assert_eq!(
        bocpd("covariance_type = \"full\"\nwarm_rows = 9")["derived"],
        json!({"mean_prior": "data", "degrees_of_freedom_prior": 4.5, "covariance_prior": "data", "warm_rows": 9})
    );
    let given =
        bocpd("degrees_of_freedom_prior = 7.0\ncovariance_prior = [2.0]\nmean_prior = [1.0, -1.0]");
    assert_eq!(
        given["derived"],
        json!({"mean_prior": [1.0, -1.0], "degrees_of_freedom_prior": 7.0, "covariance_prior": [2.0, 0.0, 0.0, 2.0], "warm_rows": null})
    );
    let rcov = resolved(
        "name = \"m\"\nfeatures = [\"x0\", \"x1\"]\ngroup = \"g\"\ngroup_close = \"monotone\"\n\
         [model]\ntype = \"rcov\"\nblock_rows = 100\n",
    );
    let n06 = 100f64.powf(0.6);
    assert_eq!(rcov["derived"]["preavg_rows"], n06.ceil() as u64);
    assert_eq!(
        rcov["derived"]["max_bandwidth"],
        (3.5134 * n06).ceil() as u64
    );
    // A block's defaults only where a block runs, and the kind the reading
    // takes from it.
    let spot = |model: &str| {
        resolved(&format!(
            "name = \"m\"\nfeatures = [\"x0\", \"x1\"]\n[model]\ntype = \"rcov\"\n\
             spot_bandwidth = 5.0\n{model}"
        ))["derived"]
            .clone()
    };
    assert_eq!(spot(""), json!({"spot_kind": "lag1"}));
    assert_eq!(spot("kind = \"preavg\""), json!({"spot_kind": "lag1"}));
    assert_eq!(spot("kind = \"plain\""), json!({"spot_kind": "plain"}));
    assert_eq!(
        spot("kind = \"plain\"\nspot_kind = \"lag1\""),
        json!({"spot_kind": "lag1"})
    );
    let marginal = resolved_with("", "type = \"marginal\"\nbins = 4");
    assert_eq!(marginal["derived"], json!({"bin_budget": 256.0}));
    assert_eq!(marginal["stream"]["shards"], 1);
    let marginal = resolved_with(
        "",
        "type = \"marginal\"\nbins = 4\nbin_budget = 64.0\nshards = 3",
    );
    assert_eq!(marginal["derived"], json!({"bin_budget": 64.0}));
    assert_eq!(marginal["stream"]["shards"], 3);
    assert!(
        resolved_with("", "type = \"marginal\"")
            .get("derived")
            .is_none()
    );
    assert_eq!(
        resolved_with("", "type = \"ewridge\"")["derived"],
        json!({"ridge_relative": true})
    );
    assert_eq!(
        resolved_with("", "type = \"ewridge\"\nridge = 1e-6")["derived"],
        json!({"ridge_relative": false})
    );
    assert!(resolved_with("", "type = \"rls\"").get("derived").is_none());
}

/// A spec the bank refuses is refused here, with the bank's words.
#[test]
fn a_spec_the_bank_refuses_resolves_to_its_refusal() {
    let spec: Spec = toml::from_str(
        "name = \"m\"\ntargets = [\"y\"]\nfeatures = [\"x0\"]\n[model]\ntype = \"ewridge\"\n",
    )
    .unwrap();
    let err = rheon_codec::resolved_defaults(&spec).unwrap_err();
    assert_eq!(
        err,
        "spec \"m\": this model needs a half_life, and none is given. Set half_life to a value \
         in clock units, or to \"inf\" (in Python, float(\"inf\")) for no decay."
    );
}

/// A window with no half-life names the flat window, the usual intent: a
/// `half_life` of "inf" weighs every row in the window alike.
#[test]
fn a_window_with_no_half_life_is_told_to_use_inf_for_a_flat_window() {
    let spec: Spec = toml::from_str(
        "name = \"w\"\ntargets = [\"y\"]\nfeatures = [\"x0\"]\n[model]\ntype = \"ewridge\"\n\
         window_size = 100.0\n",
    )
    .unwrap();
    let err = rheon_codec::resolved_defaults(&spec).unwrap_err();
    assert_eq!(
        err,
        "spec \"w\": a hard window (window_size) needs half_life, but half_life is not set. Set \
         half_life to \"inf\" (in Python, float(\"inf\")) to weigh every row in the hard window \
         alike, or to a finite value to decay the older rows within it."
    );
    // The flat window it names is accepted, written as TOML writes it.
    let flat: Spec = toml::from_str(
        "name = \"w\"\ntargets = [\"y\"]\nfeatures = [\"x0\"]\nhalf_life = \"inf\"\n\
         [model]\ntype = \"ewridge\"\nwindow_size = 100.0\n",
    )
    .unwrap();
    rheon_codec::resolved_defaults(&flat).unwrap();
}

/// `emit_conformal_p`'s default window is never what refuses a spec (review
/// 584 M18-9): on a clock column with a grid of finite half-lives it is a
/// clock window of ten of the longest, and with no decay a row window shrunk
/// to fit the cap.
#[test]
fn the_conformal_p_values_default_window_fits_any_grid() {
    let spec = |extra: &str| -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "m", "model": {{"type": "ewridge", "ridge": [0.1, 1.0, 10.0, 100.0]}},
                "targets": ["y"], "features": ["x"], "emit_conformal_p": true{extra}}}"#
        ))
        .unwrap()
    };
    let clocked =
        spec(r#", "clock": "t", "gap_cap": 1e6, "half_life": [3600.0, 14400.0, 86400.0]"#);
    clocked.validate().unwrap();
    assert_eq!(clocked.conformal_p_default_span(), Some(864_000.0));
    assert!(matches!(
        clocked.conformal_p_window(),
        Some(rheon_core::ConformalPWindow::Clock { span, .. }) if span == 864_000.0
    ));
    let flat = spec(r#", "clock": "t", "gap_cap": 1e6, "half_life": [3600.0, 14400.0, "inf"]"#);
    flat.validate().unwrap();
    assert_eq!(flat.conformal_p_default_span(), None);
    let w = flat.conformal_p_window_rows_or_default();
    assert!((1..1000).contains(&w), "{w}");
    // A window the caller gives is still held to the cap, by name.
    let given = spec(
        r#", "clock": "t", "gap_cap": 1e6, "half_life": [3600.0, 14400.0, 86400.0], "conformal_p_window_rows": 1000"#,
    );
    assert!(
        given
            .validate()
            .unwrap_err()
            .contains("conformal_p_window_rows")
    );
}

/// Core `*Cfg::default()` values agree with what `resolved_defaults` builds
/// from minimal specs (review 584, X5-7), with the few bank-level defaults
/// (`holt`'s `min_weight = 1.0`, `dependence`'s `bins` shrunk under finite
/// decay) pinned explicitly.
#[test]
fn core_default_configs_align_with_resolved_spec_defaults() {
    use rheon_core::{
        DependenceCfg, EvidenceCfg, HoeffdingTreeClassifierCfg, HoeffdingTreeRegressorCfg, HoltCfg,
    };

    // Dependence at half_life = inf matches DependenceCfg::default() field for field.
    let dep = resolved(
        "name = \"m\"\ntargets = [\"y\"]\nfeatures = [\"x0\"]\nhalf_life = \"inf\"\n\
         [model]\ntype = \"dependence\"\n",
    );
    let dep_cfg: DependenceCfg = serde_json::from_value(dep["model"].clone()).unwrap();
    assert_eq!(dep_cfg, DependenceCfg::default());

    // HoeffdingTreeClassifier matches HoeffdingTreeClassifierCfg::default().
    let htc = resolved(
        "name = \"m\"\ntargets = [\"y\"]\nfeatures = [\"x0\"]\n\
         [model]\ntype = \"hoeffding_tree_classifier\"\nclasses = [\"a\", \"b\"]\n",
    );
    let htc_cfg: HoeffdingTreeClassifierCfg = serde_json::from_value(htc["model"].clone()).unwrap();
    assert_eq!(htc_cfg, HoeffdingTreeClassifierCfg::default());

    // HoeffdingTreeRegressor matches HoeffdingTreeRegressorCfg::default().
    let htr = resolved(
        "name = \"m\"\ntargets = [\"y\"]\nfeatures = [\"x0\"]\n\
         [model]\ntype = \"hoeffding_tree_regressor\"\n",
    );
    let htr_cfg: HoeffdingTreeRegressorCfg = serde_json::from_value(htr["model"].clone()).unwrap();
    assert_eq!(htr_cfg, HoeffdingTreeRegressorCfg::default());

    // Holt at half_life = inf matches HoltCfg::default() except min_weight = 1.0.
    let holt = resolved(
        "name = \"m\"\ntargets = [\"y\"]\nfeatures = []\nhalf_life = \"inf\"\n\
         [model]\ntype = \"holt\"\n",
    );
    let holt_cfg: HoltCfg = serde_json::from_value(holt["model"].clone()).unwrap();
    assert_eq!(
        holt_cfg,
        HoltCfg {
            min_weight: 1.0,
            ..HoltCfg::default()
        }
    );

    // EwRidge evidence prior resolves to EvidenceCfg::default().
    let ev = resolved(
        "name = \"m\"\ntargets = [\"y\"]\nfeatures = [\"x0\"]\nhalf_life = 50.0\n\
         [model]\ntype = \"ewridge\"\nevidence = true\n",
    );
    let ev_cfg: EvidenceCfg = serde_json::from_value(ev["model"]["evidence"].clone()).unwrap();
    assert_eq!(ev_cfg, EvidenceCfg::default());
}

/// A config that leaves `leaf_prediction` out gets the adaptive leaves the
/// Python builder writes and the docs name the default (the user,
/// 2026-12-19: "Adaptive everywhere"). It got mean leaves, so a TOML config,
/// and a raw table as a wrapper's base, fit a different tree from the same
/// spec built in Python.
#[test]
fn a_tree_regression_config_without_leaf_prediction_gets_adaptive_leaves() {
    // A tree takes no half-life, so the spec is written out whole.
    let tree = |model: &str| {
        resolved(&format!(
            "name = \"m\"\ntargets = [\"y\"]\nfeatures = [\"x0\", \"x1\"]\n\n[model]\n\
             type = \"hoeffding_tree_regressor\"\n{model}"
        ))
    };
    let r = tree("");
    assert_eq!(r["model"]["leaf_prediction"], "adaptive", "{r}");
    let cfg: rheon_core::HoeffdingTreeRegressorCfg =
        serde_json::from_value(r["model"].clone()).unwrap();
    assert_eq!(cfg.leaf_prediction, rheon_core::RegLeafPrediction::Adaptive);
    assert_eq!(
        rheon_core::HoeffdingTreeRegressorCfg::default().leaf_prediction,
        rheon_core::RegLeafPrediction::Adaptive
    );
    // A word given is kept.
    let mean = tree("leaf_prediction = \"mean\"");
    let cfg: rheon_core::HoeffdingTreeRegressorCfg =
        serde_json::from_value(mean["model"].clone()).unwrap();
    assert_eq!(cfg.leaf_prediction, rheon_core::RegLeafPrediction::Mean);
}

/// Review 2026-12-11, GAP2-01: `resolved_defaults` must succeed for every
/// model kind with every optional bound combination (none / one-sided lo /
/// one-sided hi / mixed / both / sum alone / simplex) and every infinite
/// model parameter rather than failing `faithful_json` on `±inf`.
#[test]
fn resolved_defaults_succeeds_for_every_optional_bound_and_infinite_setting() {
    let bound_variants = [
        "",
        "coef_min = 0.0\n",
        "coef_max = 1.0\n",
        "coef_min = 0.0\ncoef_max = 1.0\n",
        "coef_min = [\"-inf\", 0.0]\ncoef_max = [1.0, \"inf\"]\n",
        "coef_sum = 1.0\n",
        "coef_min = 0.0\ncoef_sum = 1.0\n",
    ];
    for kind in ["ewridge", "sgd", "pa"] {
        for bounds in bound_variants {
            let r = resolved_with("", &format!("type = \"{kind}\"\n{bounds}"));
            assert!(r["model"].is_object(), "{kind} / {bounds}");
        }
    }

    // Every other model-level parameter that accepts `inf`.
    for (top, model) in [
        (
            "",
            "type = \"sgd\"\nloss = \"huber\"\nhuber_delta = \"inf\"",
        ),
        ("", "type = \"huber\"\nhuber_delta = \"inf\""),
        ("", "type = \"pa\"\nc = \"inf\""),
        (
            "clock = \"t\"\ngap_cap = 10.0\nsession = \"s\"\nsession_gap = 1.0",
            "type = \"ewridge\"\nsession_shrink = 0.5\nlong_half_life = \"inf\"",
        ),
        (
            "",
            "type = \"lasso\"\npenalties = [0.1, 0.01]\nselect_half_life = \"inf\"",
        ),
        (
            "",
            "type = \"marginal\"\nbins = 4\nbin_stat = \"huber\"\nbin_huber_delta = \"inf\"",
        ),
        ("", "type = \"marginal\"\nbins = 4\nbin_budget = \"inf\""),
    ] {
        let r = resolved_with(top, model);
        assert!(r["model"].is_object(), "{model}");
    }
}

/// `bocpd` defaults to `prior_level = "birth"` (and `"fixed"` when `mean_prior`
/// is explicit) with `mean_precision_prior = 0.01`, and `gmm` defaults to
/// `reg_covar = "scale"` while explicit numeric values keep their absolute
/// variance meaning (review 2026-12-11, REG-01 & REG-05).
#[test]
fn bocpd_birth_and_gmm_scale_defaults_resolve_as_documented() {
    let bocpd = |extra: &str| {
        resolved(&format!(
            "name = \"m\"\nfeatures = [\"x0\", \"x1\"]\n[model]\ntype = \"bocpd\"\n{extra}\n"
        ))
    };
    let d = bocpd("");
    assert_eq!(d["model"]["prior_kappa"], 0.01);
    assert_eq!(d["model"]["extras"]["prior_level"], "birth");
    assert_eq!(d["model"]["extras"]["max_break_date_error"], 0.5);
    let finer = bocpd("max_break_date_error = 0.1");
    assert_eq!(finer["model"]["extras"]["max_break_date_error"], 0.1);
    let off = bocpd("max_break_date_error = inf");
    assert!(off["model"]["extras"].get("max_break_date_error").is_none());
    // The threshold on the first rows, where they set the spread, and the
    // full covariance's start, where the prior is not given whole.
    let of = |extra: &str| {
        let e = bocpd(extra)["model"]["extras"].clone();
        (
            e["warm_outlier_threshold"].as_f64(),
            e["start"].as_str().map(str::to_owned),
        )
    };
    let (full, prior, nu) = (
        "covariance_type = \"full\"\n",
        "covariance_prior = [1.0]\n",
        "degrees_of_freedom_prior = 4.0\n",
    );
    let shrunk = || Some("shrunk".to_owned());
    assert_eq!(of(""), (Some(4.0), None));
    assert_eq!(of("warm_outlier_threshold = 3.0"), (Some(3.0), None));
    assert_eq!(of("warm_outlier_threshold = inf"), (None, None));
    assert_eq!(of(prior), (None, None));
    assert_eq!(of("obs_var = 1.0"), (None, None));
    assert_eq!(of(full), (Some(4.0), shrunk()));
    assert_eq!(of(&format!("{full}{nu}")), (Some(4.0), shrunk()));
    assert_eq!(of(&format!("{full}{prior}")), (None, shrunk()));
    assert_eq!(of(&format!("{full}{prior}{nu}")), (None, None));
    let given_mean = bocpd("mean_prior = [0.0, 0.0]");
    assert_eq!(given_mean["model"]["prior_kappa"], 0.01);
    assert!(
        given_mean["model"].get("extras").is_none()
            || given_mean["model"]["extras"].get("prior_level").is_none()
    );
    let fixed = bocpd("prior_level = \"fixed\"\nmean_precision_prior = 1.0");
    assert_eq!(fixed["model"]["prior_kappa"], 1.0);
    assert!(
        fixed["model"].get("extras").is_none()
            || fixed["model"]["extras"].get("prior_level").is_none()
    );

    let gmm = |extra: &str| {
        resolved(&format!(
            "name = \"m\"\nfeatures = [\"x0\", \"x1\"]\nhalf_life = 100.0\n[model]\ntype = \"gmm\"\nn_components = 2\n{extra}\n"
        ))
    };
    assert_eq!(gmm("")["model"]["reg_covar"], "scale");
    assert_eq!(gmm("reg_covar = 1e-6")["model"]["reg_covar"], 1e-6);
}
