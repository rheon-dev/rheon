//! The refusals of a chunk the bank cannot learn, in the shape every
//! message takes (WRITING §11): a hard window over its budget, a step back
//! of the clock, a step past the largest double, and a clock amount as the
//! spec gives it. Split from bank.rs, which `tests/test_repo_hygiene.py`
//! holds under 250 KB.
use super::*;

/// The error for a window past a refusing `window_budget` (review
/// 2026-09-12, P4; the user's decision of 2026-09-15): names the spec, the
/// group, the ring's size and the ways out. It is found as the rows go in --
/// after the run of rows in which the ring stopped at the budget -- so the
/// bank that raises it has learned part of the chunk, and marks itself
/// `broken`.
pub(super) fn over_budget(
    spec: &Spec,
    key: &GroupKey,
    bytes: usize,
    cadence: rheon_core::Cadence,
    refused_at: Option<usize>,
) -> PolarsError {
    polars_err!(ComputeError: "{}", over_budget_message(spec, key, bytes, cadence, refused_at))
}

/// The error for a state the data sizes (`hawkes`' window of clock units)
/// that a row would have taken past `max_state_bytes`: names the spec, the
/// group and the bytes, and the ways out. Found as the rows go in, so the
/// bank that raises it has learned part of the chunk, learning no event
/// after the one before the cap, and marks itself `broken`.
pub(super) fn over_state_cap(
    spec: &Spec,
    key: &GroupKey,
    bytes: u64,
    cap: u64,
    owner: crate::stream::StateCapOwner,
) -> PolarsError {
    let group = super::group_label(spec, key);
    let text = over_state_cap_message(spec, &group, bytes, cap, owner, CapFound::AsRowsGoIn);
    polars_err!(ComputeError: "{}", text)
}

/// The refusal of a group whose parts on its counter would pass the line
/// its cap leaves them (task 611): the cap, what the settings and the
/// allotments take, the parts' sum at the row and each part, largest first,
/// and the least `max_state_bytes` that takes the row.
pub(crate) fn over_counter_message(
    spec: &Spec,
    group: &str,
    over: &crate::stream::CounterOver,
    found: CapFound,
) -> String {
    let name = &spec.name;
    let cap = spec.state_cap_given().unwrap_or(over.cap);
    let (settings, allotments) = spec
        .counter()
        .map_or((0, 0), |c| (c.settings, c.allotments));
    let top = settings.saturating_add(allotments);
    let parts = over
        .parts
        .iter()
        .map(|(what, b)| format!("{what} {b}"))
        .collect::<Vec<_>>()
        .join(", ");
    let parts = if parts.is_empty() {
        String::new()
    } else {
        format!(" ({parts})")
    };
    let need = top.saturating_add(over.bytes);
    let raise = format!(
        "raise max_state_bytes to at least {need}{}, which takes this row",
        rheon_core::total_too(need)
    );
    let held = format!(
        "its parts that refuse at the cap would hold {} bytes together{parts}, past the {} \
         bytes max_state_bytes of {cap} leaves them beside {top} bytes of the parts its \
         settings size",
        over.bytes, over.cap
    );
    let shorten = "Shorten the windows those parts hold, the embargo or the half-life list, or";
    match found {
        CapFound::AsRowsGoIn => format!(
            "spec {name:?}{group}: {held}, so the bank stopped after learning part of the \
             chunk, and learned none of the rows from the one that would have passed it. \
             {shorten} {raise}: the cap is a setting of the run, not of the fit, so the state \
             saved before this chunk loads under a larger one and goes on from there; feed it \
             this chunk again."
        ),
        CapFound::BeforeLearning => format!(
            "spec {name:?}{group}: {held}, so the bank refused the chunk and learned none of \
             it. {shorten} {raise}: the cap is a setting of the run, not of the fit, so the \
             bank saved now loads under a larger one and takes the chunk."
        ),
        CapFound::AtLoad => format!(
            "its parts that refuse at the cap hold {} bytes together in the state file\
             {parts}, past the {} bytes max_state_bytes of {cap} leaves them. Load it with \
             max_state_bytes of at least {need}{}: the cap is a setting of the run, not of the \
             fit, so the state goes on under it.",
            over.bytes,
            over.cap,
            rheon_core::total_too(need)
        ),
    }
}

/// [`over_counter_message`] as the error of a run that learned part of the
/// chunk, or of a chunk refused before any row was learned.
pub(super) fn over_counter(
    spec: &Spec,
    key: &GroupKey,
    over: &crate::stream::CounterOver,
    found: CapFound,
) -> PolarsError {
    let group = super::group_label(spec, key);
    let text = over_counter_message(spec, &group, over, found);
    polars_err!(ComputeError: "{}", text)
}

/// [`over_state_cap`] for a chunk refused before any row was learned.
pub(super) fn over_state_cap_before(
    spec: &Spec,
    key: &GroupKey,
    bytes: u64,
    cap: u64,
    owner: crate::stream::StateCapOwner,
) -> PolarsError {
    let group = super::group_label(spec, key);
    let text = over_state_cap_message(spec, &group, bytes, cap, owner, CapFound::BeforeLearning);
    polars_err!(ComputeError: "{}", text)
}

/// The error for a group that would hold more rows for their labels than
/// `max_held_rows` under `embargo` (review 584, task H): the rows past the
/// setting are refused, never dropped, since every row waits the same delay
/// and the row that arrived first is the next to be learned. `before`: found
/// on the pre-pass's copy, the bank as it was; else as the rows went in.
pub(super) fn over_held_rows(
    spec: &Spec,
    key: &GroupKey,
    held: u64,
    max: u64,
    before: bool,
) -> PolarsError {
    let group = super::group_label(spec, key);
    let why = spec.embargo.as_ref().map_or_else(
        || "its formula targets' look-ahead".to_string(),
        |e| format!("embargo = {e}"),
    );
    let name = &spec.name;
    let text = if before {
        format!(
            "spec {name:?}{group}: it would hold {held} rows until their labels are known \
             ({why}), above max_held_rows = {max}, so the bank refused the chunk and learned none \
             of it. Shorten the embargo, or raise max_held_rows with max_state_bytes to hold its \
             rows beside the model's state: both are settings of the run, so the bank saved now \
             loads under larger ones and takes the chunk."
        )
    } else {
        format!(
            "spec {name:?}{group}: it would hold {held} rows until their labels are known \
             ({why}), above max_held_rows = {max}, so the bank stopped after learning part of the \
             chunk, and learned none of the rows from the one that would have passed it. Shorten \
             the embargo, or raise max_held_rows with max_state_bytes to hold its rows beside the \
             model's state: both are settings of the run, so the state saved before this chunk \
             loads under larger ones; feed it this chunk again."
        )
    };
    polars_err!(ComputeError: "{}", text)
}

/// Where a state past `max_state_bytes` was found, which decides what the
/// bank did and the way back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CapFound {
    /// As the rows went in: the bank learned part of the chunk.
    AsRowsGoIn,
    /// On a copy of the group's state before any row was learned: the bank
    /// is as it was.
    BeforeLearning,
    /// In a state file loaded under the caller's cap.
    AtLoad,
}

/// The column or columns a `label_clock` reads, as the caller wrote them.
fn label_columns(l: &crate::spec::LabelClock) -> String {
    match l {
        crate::spec::LabelClock::One(c) => format!("{c:?}"),
        crate::spec::LabelClock::PerTarget(cs) => format!("{cs:?}"),
    }
}

/// The words of [`over_state_cap`], wherever the state was found past its
/// cap. A cap is a setting of the run, not of the fit (review 584, P5-1), so
/// every way back keeps the fit: a state saved before the chunk loads under
/// a larger cap and goes on.
pub(crate) fn over_state_cap_message(
    spec: &Spec,
    group: &str,
    bytes: u64,
    cap: u64,
    owner: crate::stream::StateCapOwner,
    found: CapFound,
) -> String {
    let cap = match owner {
        crate::stream::StateCapOwner::CalibrationClock => {
            cap.max(spec.calibration_clock_cap_bytes())
        }
        crate::stream::StateCapOwner::ConformalP => cap.max(spec.conformal_p_cap_bytes()),
        crate::stream::StateCapOwner::FeatureKs => cap.max(spec.feature_ks_clock_group_cap()),
        _ => cap,
    };
    let fixed = (owner == crate::stream::StateCapOwner::Model)
        .then(|| crate::stream::fixed_span(spec))
        .flatten();
    let given = if let Some(w) = spec.cap_share_words() {
        format!("its share of {cap} bytes ({w})")
    } else if spec.state_cap_given().is_some() {
        format!("max_state_bytes of {cap}")
    } else {
        format!("the default max_state_bytes of {cap}, which a spec gets when it sets none")
    };
    let (window, shorten) = if owner == crate::stream::StateCapOwner::HeldRows {
        // The remedy is the one this spec accepts. Under `label_clock`
        // only `drop_oldest` keeps a byte cap from refusing (a plain row
        // bound refuses sooner); under `embargo`, `max_held_rows` sizes the
        // held rows' part of the cap, so the model keeps the rest (task H).
        let (why, shorten) = match (&spec.embargo, &spec.label_clock) {
            (Some(e), _) if spec.targets.any_formula() => (
                format!("embargo = {e}"),
                "Shorten the embargo or the formula targets' look-ahead, or give max_held_rows, \
                 which sizes the held rows' part of the cap apart from the model's",
            ),
            (Some(e), _) => (
                format!("embargo = {e}"),
                "Shorten the embargo, or give max_held_rows, which sizes the held rows' part of \
                 the cap apart from the model's",
            ),
            (None, Some(l)) => (
                format!("label_clock = {}", label_columns(l)),
                "Give label times nearer their rows, or give max_held_rows with \
                 held_overflow=\"drop_oldest\", which drops the row that arrived first",
            ),
            (None, None) => (
                "its formula targets' look-ahead".to_string(),
                "Shorten the formula targets' look-ahead",
            ),
        };
        (
            format!("the rows it holds until their labels are known ({why})"),
            shorten,
        )
    } else if owner == crate::stream::StateCapOwner::CalibrationClock
        && spec.diagnostic_clock_ring_count() > 0
    {
        let h = spec
            .clock_horizon()
            .map_or_else(String::new, |h| format!(" ({h})"));
        (
            format!("the diagnostics' residuals inside twice the horizon on the clock{h}"),
            "Give horizon_rows, or a shorter horizon_span",
        )
    } else if owner == crate::stream::StateCapOwner::CalibrationClock {
        let emb = spec
            .embargo
            .as_ref()
            .map_or_else(|| "embargo".to_string(), |e| format!("embargo = {e}"));
        (
            format!("the calibration residuals inside 2 * embargo ({emb})"),
            "Give horizon_rows, or shorten embargo",
        )
    } else if owner == crate::stream::StateCapOwner::FeatureKs {
        (
            format!(
                "the feature KS rings' rows inside {}",
                crate::stream::feature_ks_words(spec)
            ),
            "Shorten feature_ks_window_size, or give feature_ks_window_rows and \
             feature_ks_recent_rows",
        )
    } else if let Some(f) = fixed {
        (format!("the {} inside {}", f.holds, f.span), f.shorten)
    } else if owner == crate::stream::StateCapOwner::ConformalP
        && let Some(w) = &spec.conformal_p_window_size
    {
        (
            format!("the rows inside conformal_p_window_size = {w}"),
            "Shorten conformal_p_window_size, or give conformal_p_window_rows",
        )
    } else if owner == crate::stream::StateCapOwner::ConformalP
        && let Some(span) = spec.conformal_p_default_span()
    {
        (
            format!(
                "the rows inside the default conformal p-value window of ten half-lives \
                 ({span} clock units)"
            ),
            "Give conformal_p_window_size or conformal_p_window_rows",
        )
    } else {
        match &spec.model {
            ModelKind::Hawkes {
                window_size: Some(w),
                ..
            } => (
                format!("the events inside window_size = {w}"),
                "Shorten window_size",
            ),
            ModelKind::Expectile {
                window_size: Some(w),
                ..
            }
            | ModelKind::Realized {
                window_size: Some(w),
                ..
            }
            | ModelKind::PowerVariation {
                window_size: Some(w),
                ..
            }
            | ModelKind::EwmMoments {
                window_size: Some(w),
                ..
            } => (
                format!("the rows inside window_size = {w}"),
                "Shorten window_size",
            ),
            ModelKind::CorrChange {
                window_size: Some(w),
                ..
            } => (
                format!("the rows inside window_size = {w}"),
                "Shorten window_size, or give window_rows",
            ),
            ModelKind::Garch {
                warm_span: Some(s), ..
            }
            | ModelKind::Dcc {
                warm_span: Some(s), ..
            } => (
                format!("the rows of its start inside warm_span = {s}"),
                "Shorten warm_span",
            ),
            ModelKind::Dcc {
                margin_warm_span: Some(s),
                ..
            } => (
                format!("the rows of its margins' start inside margin_warm_span = {s}"),
                "Shorten margin_warm_span",
            ),
            ModelKind::Expectile {
                refit_span: Some(s),
                ..
            }
            | ModelKind::Glm {
                refit_span: Some(s),
                ..
            } => (
                format!("the rows of its refit inside refit_span = {s}"),
                "Shorten refit_span, or give refit_rows",
            ),
            ModelKind::Marginal {
                bin_warm_span: Some(s),
                ..
            } => (
                format!("the rows of its bins' warm-up inside bin_warm_span = {s}"),
                "Shorten bin_warm_span, or give bin_warm_rows",
            ),
            ModelKind::Marginal {
                bin_refit_span: Some(s),
                ..
            } => (
                format!("the rows of its bins' refit inside bin_refit_span = {s}"),
                "Shorten bin_refit_span, or give bin_refit_rows",
            ),
            ModelKind::Huber {
                huber_refit_span: Some(s),
                ..
            }
            | ModelKind::Sgd {
                huber_refit_span: Some(s),
                ..
            } => (
                format!("the rows of its refit inside huber_refit_span = {s}"),
                "Shorten huber_refit_span, or give huber_refit_rows",
            ),
            ModelKind::Quantile {
                quantile_refit_span: Some(s),
                ..
            } => (
                format!("the rows of its refit inside quantile_refit_span = {s}"),
                "Shorten quantile_refit_span, or give quantile_refit_rows",
            ),
            ModelKind::DdSketch {
                window_size: Some(w),
                ..
            } => (
                format!("the rows and buckets inside window_size = {w}"),
                "Shorten window_size, or raise relative_accuracy",
            ),
            ModelKind::DdSketch { .. } => (
                "the buckets the range of its values spans".to_string(),
                "Raise relative_accuracy",
            ),
            ModelKind::Isotonic {
                window_size: Some(w),
                ..
            }
            | ModelKind::Krls(crate::spec::KrlsSpec {
                window_size: Some(w),
                ..
            })
            | ModelKind::KnnRegressor(crate::spec::KnnRegressorSpec {
                window_size: Some(w),
                ..
            })
            | ModelKind::KnnClassifier(crate::spec::KnnClassifierSpec {
                window_size: Some(w),
                ..
            }) => (
                format!("the rows inside window_size = {w}"),
                "Shorten window_size",
            ),
            ModelKind::Isotonic { .. } => (
                "the distinct values of its feature".to_string(),
                "Round the feature to fewer values in the query, or give window_rows",
            ),
            ModelKind::Audit {
                distinct_window_size: Some(w),
                ..
            } => (
                format!("the distinct-sketch entries inside distinct_window_size = {w}"),
                "Shorten distinct_window_size or lower distinct_precision",
            ),
            ModelKind::Audit {
                distinct_window_rows: Some(n),
                ..
            } => (
                format!("the distinct-sketch entries inside distinct_window_rows = {n}"),
                "Shorten distinct_window_rows or lower distinct_precision",
            ),
            ModelKind::Dependence(d) if d.window_size.is_some() => (
                format!(
                    "the rows inside window_size = {}",
                    d.window_size.as_ref().expect("checked is_some")
                ),
                "Shorten window_size, or give window_rows",
            ),
            ModelKind::Dependence(d) if d.bin_warm_span.is_some() => (
                format!(
                    "the rows of its warm-up inside bin_warm_span = {}",
                    d.bin_warm_span.as_ref().expect("checked is_some")
                ),
                "Shorten bin_warm_span, or give bin_warm_rows",
            ),
            // No window on the clock: the lag buffers are what the data sizes.
            ModelKind::EwmMoments { .. } => (
                "the rows its lags on the clock hold".to_string(),
                "Shorten the lags or lag_tolerance",
            ),
            ModelKind::Kalman {
                smooth_span: Some(s),
                ..
            }
            | ModelKind::Hmm {
                smooth_span: Some(s),
                ..
            } => (
                format!("the observations its smoother holds inside smooth_span = {s}"),
                "Shorten smooth_span, or give smooth_lag",
            ),
            ModelKind::AmfClassifier(_) | ModelKind::AmfRegressor(_) => (
                "its forest".to_string(),
                "Reduce n_estimators or set max_nodes",
            ),
            ModelKind::ArfClassifier(_) | ModelKind::ArfRegressor(_) => {
                ("its forest".to_string(), "Reduce n_models or set max_depth")
            }
            ModelKind::HatClassifier(_)
            | ModelKind::HatRegressor(_)
            | ModelKind::SgtClassifier(_)
            | ModelKind::SgtRegressor(_) => ("its tree".to_string(), "Set max_depth"),
            ModelKind::AmRules(_) => ("its rules".to_string(), "Set max_rules"),
            ModelKind::OnlineBaggingClassifier(_)
            | ModelKind::OnlineBaggingRegressor(_)
            | ModelKind::OnlineBoostingClassifier(_) => {
                ("its members".to_string(), "Reduce n_models")
            }
            ModelKind::Fm(_) => (
                "its weights and latents".to_string(),
                "Lower n_factors or the fields' count",
            ),
            _ => ("its window".to_string(), "Shorten the window"),
        }
    };
    let (_, raise) = crate::stream::cap_words(spec);
    // Only `hawkes` reads events; every other kind reads rows (review 584,
    // P5-15).
    let what = if matches!(spec.model, ModelKind::Hawkes { .. }) {
        "events"
    } else {
        "rows"
    };
    let name = &spec.name;
    match found {
        CapFound::AsRowsGoIn => format!(
            "spec {name:?}{group}: {window} would take its state to {bytes} bytes, above {given}, \
             so the bank stopped after learning part of the chunk, and learned none of the {what} \
             from the one that would have passed it. {shorten}{raise}: the cap is a setting of \
             the run, not of the fit, so the state saved before this chunk loads under a larger \
             one and goes on from there; feed it this chunk again."
        ),
        CapFound::BeforeLearning => format!(
            "spec {name:?}{group}: {window} would take its state to {bytes} bytes, \
             above {given}, so the bank refused the chunk and learned none of it. \
             {shorten}{raise}: the cap is a setting of the run, not of the fit, so the bank \
             saved now loads under a larger one and takes the chunk."
        ),
        // The load prefixes the spec and the group.
        CapFound::AtLoad => {
            let need = spec.total_cap_for_part(bytes);
            if matches!(owner, crate::stream::StateCapOwner::Model)
                && matches!(
                    spec.model,
                    ModelKind::AmfClassifier(_) | ModelKind::AmfRegressor(_)
                )
            {
                format!(
                    "{window} holds {bytes} bytes in the state file, above {given}. Load it \
                     with max_state_bytes of at least {need}{}, or rebuild under a larger cap \
                     if it stood at its cap for long, since raising max_state_bytes on a \
                     saturated forest allows new splits only in newly reached regions outside \
                     already-stretched leaf boxes.",
                    rheon_core::total_too(need)
                )
            } else {
                format!(
                    "{window} holds {bytes} bytes in the state file, above {given}. Load it with \
                     max_state_bytes of at least {need}{}: the cap is a setting of the run, not of \
                     the fit, so the state goes on under it.",
                    rheon_core::total_too(need)
                )
            }
        }
    }
}

/// A clock spacing as the spec writes `snapshot_every`: its own text where the
/// ring runs at it, otherwise in the same form -- a duration on a temporal
/// spec, a number of clock units on any other.
fn spacing_label(spec: &Spec, spacing: f64) -> String {
    match spec.model.window_cadence().and_then(|(every, _)| every) {
        Some(every) if every.value() == spacing => every.label(),
        Some(crate::span::Span::Duration(_)) => {
            crate::span::format_duration((spacing * 1e9).round() as i128)
        }
        _ => crate::spec::num_label(spacing),
    }
}

/// How the refusal says to keep fewer snapshots, from the cadence the ring
/// ran at (docs/PLAN.md task 162): raise what is in force -- the clock
/// spacing, the row cap, or both, since whichever comes first takes a
/// snapshot -- and at every row, give either one.
fn sparser_ring(spec: &Spec, cadence: rheon_core::Cadence) -> String {
    match (cadence.clock(), cadence.row_cap()) {
        (Some(spacing), Some(rows)) => format!(
            "increase snapshot_every ({} now) and max_rows_between_snapshots ({rows} now) \
             together, since whichever comes first takes a snapshot",
            spacing_label(spec, spacing)
        ),
        (Some(spacing), None) => {
            format!(
                "increase snapshot_every ({} now)",
                spacing_label(spec, spacing)
            )
        }
        (None, Some(1)) => "set snapshot_every or max_rows_between_snapshots (a snapshot every \
                            row now)"
            .to_string(),
        (None, Some(rows)) => format!(
            "increase max_rows_between_snapshots ({rows} now) or give snapshot_every in its place"
        ),
        (None, None) => "set snapshot_every or max_rows_between_snapshots".to_string(),
    }
}

/// The words of [`over_budget`]: how far past which budget, and each way
/// out spelled as the spec writes it -- a larger budget (the user,
/// 2026-09-28: "on failure it should explain how to raise it"), a sparser
/// ring, or thinning in place of refusing. A spec that sets no budget is
/// told it ran under the default, which it never wrote. `learned`: the
/// ring passed the budget as the rows went in, so the bank learned part of
/// the chunk and cannot go on, and the way out starts from a saved state.
pub(super) fn over_budget_message(
    spec: &Spec,
    key: &GroupKey,
    bytes: usize,
    cadence: rheon_core::Cadence,
    refused_at: Option<usize>,
) -> String {
    let mib = spec.model.window_budget().map_or(0.0, |b| b.mib());
    let group = super::group_label(spec, key);
    let named = spec.model.window_parts().and_then(|(_, b)| b).is_some();
    let which = if named {
        format!("window_budget = {{\"refuse\": {mib}}}")
    } else {
        format!("the default window_budget of {mib} MiB, which a spec gets when it sets none")
    };
    // Rounded up: the figure then stays above the budget it is said to pass.
    let held =
        crate::figures::three_figures(bytes as f64 / (1024.0 * 1024.0), crate::figures::Round::Up);
    // Past the budget mid-chunk, the bank learned part of it: the setting
    // is the spec's, which a load compares, so the way out is a new bank
    // fitted from the start.
    // Refused before any row was learned, the row that would take it past
    // is named, counted from 0 in the chunk, and the bank is as it was.
    let (hold, did, then) = match refused_at {
        None => (
            format!("hold {held} MiB"),
            "the bank stopped after learning part of the chunk".to_string(),
            ", then build the bank again and fit it from the start of its input",
        ),
        Some(row) => (
            format!("would hold {held} MiB at the chunk's row {row}, counted from 0"),
            "the bank refused the chunk and learned none of it".to_string(),
            "",
        ),
    };
    format!(
        "spec {:?}{group}: the snapshots its hard window keeps {hold}, above {which}, \
         so {did}. Set window_budget = {{\"refuse\": MiB}} to a larger number of MiB (inf, or \
         float(\"inf\") in Python, for no bound), {} to keep fewer snapshots, or set \
         window_budget = {{\"thin\": MiB}} to thin the snapshots in place of refusing{then}.",
        spec.name,
        sparser_ring(spec, cadence)
    )
}

/// Where a step-back error sends its reader: the how-to that says how to
/// put rows in clock order, at the section on a refused chunk. A message
/// link is never changed once shipped, so that heading stays.
pub(crate) const CLOCK_ORDER_HOW_TO: &str = "https://github.com/rheon-dev/rheon/blob/main/\
    docs/how-to/put-rows-in-clock-order.md#fix-a-chunk-the-bank-refused";

/// The error for a refused backwards clock, in the parts every message
/// takes (WRITING §11): where (the spec), what is wrong and the value (the
/// clock column, the size of the step back and the row, counted from 0),
/// what the bank did, and what to do (the ways out, and the how-to that
/// chooses among them). With `restart_after_step_back` unset, the default
/// (`disorder` is `None`), or given and no smaller than the step, the ways
/// out are a sort, skipping what a resumed state has learned, or a setting
/// below the step. Either way the bank was not updated. A step on a number
/// clock is printed to three significant figures, and the setting to stay
/// below it, rounded down, so the remedy holds; a step in integers or
/// nanoseconds is exact.
pub(super) fn backwards_clock(
    spec: &Spec,
    refusal: ClockRefusal,
    rows: &crate::arrow::InputRows,
) -> PolarsError {
    use crate::figures::{Round, three_figures};
    let column = spec.clock.as_deref().unwrap_or("<row count>");
    let row = rows.at(refusal.row);
    // The step exactly: in integer nanoseconds on a temporal clock, where the
    // double of seconds resolves more than a nanosecond above about 104 days;
    // in integers on an integer clock (task 200).
    let (step, below) = match (refusal.back_ns, refusal.back_int) {
        (Some(ns), _) => {
            let s = crate::span::format_duration(ns);
            (s.clone(), s)
        }
        (None, Some(back)) => (back.to_string(), back.to_string()),
        (None, None)
            if spec
                .gap_cap
                .as_ref()
                .is_some_and(crate::span::Span::is_duration) =>
        {
            let s = clock_amount(spec, -refusal.raw);
            (s.clone(), s)
        }
        // Rounded down both times: the step printed is then never above a
        // setting it is "no more than", and the setting to stay below holds.
        (None, None) => {
            let s = three_figures(-refusal.raw, Round::Down);
            (s.clone(), s)
        }
    };
    // Each form written whole, so a reading of the message finds its where
    // and its remedy in one string (WRITING §13).
    match refusal.disorder {
        None => polars_err!(ComputeError:
            "spec {:?}: clock column {column:?} steps back by {step} at row {row} (counting \
             from 0), and restart_after_step_back is not set, so the bank refused the chunk and \
             learned none of it. Sort the rows by the clock, skip the rows a saved state has \
             learned with ModelBank.skip_learned (or --skip-learned), or set \
             restart_after_step_back below {below} to reset the model at such a step back (0 \
             resets it at every one). See {CLOCK_ORDER_HOW_TO} for which to choose.",
            spec.name
        ),
        Some(Disorder {
            min_backwards_jump, ..
        }) => polars_err!(ComputeError:
            "spec {:?}: clock column {column:?} steps back by {step} at row {row} (counting \
             from 0), no more than restart_after_step_back = {}, so the bank refused the chunk \
             and learned none of it. Sort the rows by the clock, skip the rows a saved state has \
             learned with ModelBank.skip_learned (or --skip-learned), or set \
             restart_after_step_back below {below} to reset the model at such a step back (0 \
             resets it at every one). See {CLOCK_ORDER_HOW_TO} for which to choose.",
            spec.name,
            // As the spec wrote it: a duration's text is exact.
            spec.restart_after_step_back
                .as_ref()
                .map_or_else(|| clock_amount(spec, min_backwards_jump), ToString::to_string)
        ),
    }
}

/// The error for a clock step that is not a number of clock units: two
/// values of a number clock whose difference is past the largest double
/// (review 2026-10-06, PB7). Names the spec, the column, the two values and
/// the row; the bank was not updated.
pub(super) fn non_finite_step(
    spec: &Spec,
    refusal: StepRefusal,
    rows: &crate::arrow::InputRows,
) -> PolarsError {
    if refusal.removed {
        return polars_err!(ComputeError:
            "spec {:?}: clock column {:?} steps from {} to {} at row {} (counting from 0), \
             and the time its gap_cap and session steps take out of the clock since its first \
             row would pass the largest float, so the bank refused the chunk. Shift or rescale \
             the clock column so that its values span less than the largest float.",
            spec.name,
            spec.clock.as_deref().unwrap_or("<row count>"),
            crate::spec::num_label(refusal.prev),
            crate::spec::num_label(refusal.now),
            rows.at(refusal.row)
        );
    }
    polars_err!(ComputeError:
        "spec {:?}: clock column {:?} steps from {} to {} at row {} (counting from 0), a \
         difference too large for a float, so the bank refused the chunk. Shift or rescale the \
         clock column so that the step between two of its values is finite.",
        spec.name,
        spec.clock.as_deref().unwrap_or("<row count>"),
        crate::spec::num_label(refusal.prev),
        crate::spec::num_label(refusal.now),
        rows.at(refusal.row)
    )
}

/// A clock amount as the spec measures it: on a temporal clock a duration
/// (`1d`, not `86400`), whose every clock parameter is one, `gap_cap`
/// among them (task 120: a `Date` clock's refusal said `86400`); a number of
/// the column's units otherwise.
pub(crate) fn clock_amount(spec: &Spec, v: f64) -> String {
    if spec
        .gap_cap
        .as_ref()
        .is_some_and(crate::span::Span::is_duration)
    {
        crate::span::format_duration((v * 1e9).round() as i128)
    } else {
        crate::spec::num_label(v)
    }
}

/// The first target value of `v` outside the support of `spec`'s model, why,
/// and the setting that would change it: a negative count under `sgd(loss="poisson")`, as
/// scikit-learn's `PoissonRegressor` refuses one and as `strict_binary`
/// refuses a label (the user, 2026-10-08; docs/PLAN.md task 209 (e)), taken
/// as it stood `p - y` drove the prediction to the link's clamp; and under
/// `glm` a value its family does not take (task 500), as glum refuses one,
/// where the model would learn nothing from it with nothing said. `-0.0`
/// is the count 0.
pub(crate) fn outside_support(spec: &Spec, v: &[f64]) -> Option<(usize, String, &'static str)> {
    match &spec.model {
        ModelKind::Sgd { loss, .. } if loss.as_deref() == Some("poisson") => {
            let j = v.iter().position(|&f| usable(f) && f < 0.0)?;
            Some((
                j,
                "loss=\"poisson\" takes a count, which is never negative".into(),
                "loss",
            ))
        }
        ModelKind::Glm { .. } => {
            let fam = crate::stream::glm_cfg(spec).ok()?.family();
            let j = v.iter().position(|&f| usable(f) && !fam.takes(f))?;
            Some((
                j,
                format!("family={:?} takes {}", fam.family.name(), fam.support()),
                "family",
            ))
        }
        ModelKind::Kalman { .. } => {
            let fam = spec.kalman_glm_family()?;
            let j = v.iter().position(|&f| usable(f) && !fam.takes(f))?;
            Some((
                j,
                format!("family={:?} takes {}", fam.family.name(), fam.support()),
                "family",
            ))
        }
        _ => None,
    }
}

/// Positive-family support check for `dist_fit` column targets on learning
/// rows (`!scoring`): refuses usable `y <= floc` without `resolution`, or
/// usable `y < floc` with `resolution`, on rows with positive usable weight.
/// A row of weight 0 (or unusable weight) is scored without learning and is
/// never refused. Checked before any stream steps so the bank stays untouched.
pub(super) fn check_dist_fit_support(
    spec: &Spec,
    targets: &[Vec<f64>],
    weight: Option<&[f64]>,
    chunk: &ArrowChunk,
    layout: Layout<'_>,
) -> PolarsResult<()> {
    let ModelKind::DistFit {
        family,
        floc,
        resolution,
        ..
    } = &spec.model
    else {
        return Ok(());
    };
    let name = family.as_deref().unwrap_or("normal");
    let Some(fam) = rheon_core::DistFamily::from_name(name) else {
        return Ok(());
    };
    if !fam.is_positive() {
        return Ok(());
    }
    let lo = floc.unwrap_or(0.0);
    let res = *resolution;
    let outside = |y: f64| match res {
        Some(_) => y < lo,
        None => y <= lo,
    };
    let mut first: Option<(usize, &str, f64)> = None;
    for (def, col) in spec.targets.defs().iter().zip(targets) {
        if def.is_formula() {
            continue;
        }
        for (j, &y) in col.iter().enumerate() {
            if !usable(y) || !outside(y) {
                continue;
            }
            if let Some(ws) = weight
                && !(usable_weight(ws[j]) && ws[j] > 0.0)
            {
                continue;
            }
            let src = source_row(layout, j);
            if first.is_none_or(|(best, _, _)| src < best) {
                first = Some((src, def.column.as_str(), y));
            }
        }
    }
    if let Some((src, col, val)) = first {
        let row = chunk.rows().at(src);
        let lo_s = crate::spec::num_label(lo);
        match res {
            None => polars_bail!(ComputeError:
                "spec {:?}: target column {:?} has the value {} at row {} (counting from 0), \
                 but family={:?} with floc={} takes values above {}. Set floc below the data, \
                 give the row weight 0 (or set the target to null) so the model scores without \
                 learning, or choose another family.",
                spec.name, col, val, row, fam.name(), lo_s, lo_s
            ),
            Some(h) => {
                let h_s = crate::spec::num_label(h);
                polars_bail!(ComputeError:
                    "spec {:?}: target column {:?} has the value {} at row {} (counting from 0), \
                     but family={:?} with floc={} and resolution={} takes values at least {}. \
                     Set floc at or below the data, give the row weight 0 (or set the target to \
                     null) so the model scores without learning, or choose another family.",
                    spec.name, col, val, row, fam.name(), lo_s, h_s, lo_s
                );
            }
        }
    }
    Ok(())
}

/// Positive-family support check for `dist_fit` formula targets on resolved
/// positive-weight rows (zero-weight rows are excluded before formula
/// resolution).
pub(crate) fn check_dist_fit_formula_support(
    spec: &Spec,
    row: &[f64],
    names: &[&str],
    seq: u64,
) -> PolarsResult<()> {
    let ModelKind::DistFit {
        family,
        floc,
        resolution,
        ..
    } = &spec.model
    else {
        return Ok(());
    };
    let name = family.as_deref().unwrap_or("normal");
    let Some(fam) = rheon_core::DistFamily::from_name(name) else {
        return Ok(());
    };
    if !fam.is_positive() {
        return Ok(());
    }
    let lo = floc.unwrap_or(0.0);
    let res = *resolution;
    let outside = |y: f64| match res {
        Some(_) => y < lo,
        None => y <= lo,
    };
    if let Some(j) = row.iter().position(|&y| usable(y) && outside(y)) {
        let lo_s = crate::spec::num_label(lo);
        match res {
            None => polars_bail!(ComputeError:
                "spec {:?}: formula target {:?} resolved to {} for row {} of the stream \
                 (counting from 0), but family={:?} with floc={} takes values above {}. Set floc \
                 below the data, give the row weight 0, write the formula so that it stays in \
                 the family's support, or choose another family.",
                spec.name, names[j], row[j], seq, fam.name(), lo_s, lo_s
            ),
            Some(h) => {
                let h_s = crate::spec::num_label(h);
                polars_bail!(ComputeError:
                    "spec {:?}: formula target {:?} resolved to {} for row {} of the stream \
                     (counting from 0), but family={:?} with floc={} and resolution={} takes \
                     values at least {}. Set floc at or below the data, give the row weight 0, \
                     write the formula so that it stays in the family's support, or choose \
                     another family.",
                    spec.name, names[j], row[j], seq, fam.name(), lo_s, h_s, lo_s
                );
            }
        }
    }
    Ok(())
}
