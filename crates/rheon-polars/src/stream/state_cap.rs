//! The words for a state the data sizes (`hawkes`' and `realized`'s windows
//! of clock units, `garch`'s start over a span of the clock),
//! which the settings cannot bound at the call: the notice that it is past
//! half of its cap, and what the bank says when a row would pass the cap.

use super::*;

/// A warm-up over a span of the clock (docs/PLAN.md task 538): the
/// parameter as the spec writes it, what it holds and the way to hold fewer.
/// Held to `max_state_bytes` as every other part of the group's state is
/// (review 584, X3 rule 2; it was a fixed 256 MiB a group no setting moved).
pub(crate) struct FixedSpan {
    pub span: String,
    pub holds: &'static str,
    pub shorten: &'static str,
}

/// The [`FixedSpan`] of a spec, if it has one.
pub(crate) fn fixed_span(spec: &Spec) -> Option<FixedSpan> {
    let warm = |s: &crate::span::Span| {
        Some(FixedSpan {
            span: format!("warm_span = {s}"),
            holds: "rows of its warm-up",
            shorten: "Shorten warm_span, or give warm_rows",
        })
    };
    match &spec.model {
        ModelKind::KMeans {
            warm_span: Some(s), ..
        }
        | ModelKind::Bocpd {
            warm_span: Some(s), ..
        }
        | ModelKind::Hmm {
            warm_span: Some(s), ..
        } => warm(s),
        _ => None,
    }
}

/// What a spec's window is, in its own words, and the ways to hold fewer
/// events: `window_size = 5m`, shortened.
fn window_words(spec: &Spec) -> (String, &'static str, &'static str) {
    if let Some(f) = fixed_span(spec) {
        return (f.span, f.shorten, "rows");
    }
    if let Some(w) = &spec.conformal_p_window_size {
        return (
            format!("conformal_p_window_size = {w}"),
            "Shorten conformal_p_window_size, or give conformal_p_window_rows",
            "rows",
        );
    }
    if let Some(span) = spec.conformal_p_default_span() {
        return (
            format!("the default conformal p-value window of ten half-lives ({span} clock units)"),
            "Give conformal_p_window_size or conformal_p_window_rows",
            "rows",
        );
    }
    match &spec.model {
        ModelKind::Hawkes {
            window_size: Some(w),
            ..
        } => (
            format!("window_size = {w}"),
            "Shorten window_size",
            "events",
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
        } => (format!("window_size = {w}"), "Shorten window_size", "rows"),
        ModelKind::CorrChange {
            window_size: Some(w),
            monitor_span,
            ..
        } => (
            match monitor_span {
                Some(m) => format!("window_size = {w} and monitor_span = {m}"),
                None => format!("window_size = {w}"),
            },
            "Shorten window_size, or give window_rows",
            "rows",
        ),
        ModelKind::Garch {
            warm_span: Some(s), ..
        }
        | ModelKind::Dcc {
            warm_span: Some(s), ..
        } => (format!("warm_span = {s}"), "Shorten warm_span", "rows"),
        ModelKind::Dcc {
            margin_warm_span: Some(s),
            ..
        } => (
            format!("margin_warm_span = {s}"),
            "Shorten margin_warm_span",
            "rows",
        ),
        ModelKind::DdSketch {
            window_size: Some(w),
            ..
        } => (
            format!("window_size = {w}"),
            "Shorten window_size, or raise relative_accuracy",
            "rows and buckets",
        ),
        ModelKind::DdSketch { .. } => (
            "the range of its values".to_string(),
            "Raise relative_accuracy",
            "buckets",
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
        }) => (format!("window_size = {w}"), "Shorten window_size", "rows"),
        ModelKind::Isotonic { .. } => (
            "the feature column".to_string(),
            "Round the feature to fewer values in the query, or give window_rows",
            "distinct values",
        ),
        ModelKind::Dependence(d) if d.window_size.is_some() => (
            format!(
                "window_size = {}",
                d.window_size.as_ref().expect("checked is_some")
            ),
            "Shorten window_size, or give window_rows",
            "rows",
        ),
        ModelKind::Dependence(d) if d.bin_warm_span.is_some() => (
            format!(
                "bin_warm_span = {}",
                d.bin_warm_span.as_ref().expect("checked is_some")
            ),
            "Shorten bin_warm_span, or give bin_warm_rows",
            "rows",
        ),
        ModelKind::Marginal {
            bin_warm_span: Some(s),
            ..
        } => (
            format!("bin_warm_span = {s}"),
            "Shorten bin_warm_span, or give bin_warm_rows",
            "rows",
        ),
        ModelKind::Marginal {
            bin_refit_span: Some(s),
            ..
        } => (
            format!("bin_refit_span = {s}"),
            "Shorten bin_refit_span, or give bin_refit_rows",
            "rows",
        ),
        ModelKind::Expectile {
            refit_span: Some(s),
            ..
        }
        | ModelKind::Glm {
            refit_span: Some(s),
            ..
        } => (
            format!("refit_span = {s}"),
            "Shorten refit_span, or give refit_rows",
            "rows",
        ),
        ModelKind::Huber {
            huber_refit_span: Some(s),
            ..
        }
        | ModelKind::Sgd {
            huber_refit_span: Some(s),
            ..
        } => (
            format!("huber_refit_span = {s}"),
            "Shorten huber_refit_span, or give huber_refit_rows",
            "rows",
        ),
        ModelKind::Quantile {
            quantile_refit_span: Some(s),
            ..
        } => (
            format!("quantile_refit_span = {s}"),
            "Shorten quantile_refit_span, or give quantile_refit_rows",
            "rows",
        ),
        // No window on the clock: the lag buffers are what the data sizes.
        ModelKind::EwmMoments { .. } => (
            "the reach of its lags".to_string(),
            "Shorten the lags or lag_tolerance",
            "rows",
        ),
        ModelKind::Audit {
            distinct_window_size: Some(w),
            ..
        } => (
            format!("distinct_window_size = {w}"),
            "Shorten distinct_window_size or lower distinct_precision",
            "distinct-sketch entries",
        ),
        ModelKind::Audit {
            distinct_window_rows: Some(n),
            ..
        } => (
            format!("distinct_window_rows = {n}"),
            "Shorten distinct_window_rows or lower distinct_precision",
            "distinct-sketch entries",
        ),
        ModelKind::Bocpd { .. } => (
            "its live runs".to_string(),
            "Raise prune_below or lower max_run",
            "live runs",
        ),
        ModelKind::Kalman {
            smooth_span: Some(s),
            ..
        }
        | ModelKind::Hmm {
            smooth_span: Some(s),
            ..
        } => (
            format!("smooth_span = {s}"),
            "Shorten smooth_span, or give smooth_lag",
            "observations",
        ),
        ModelKind::Hmm {
            warm_span: Some(s), ..
        } => (
            format!("warm_span = {s}"),
            "Shorten warm_span, or give warm_rows",
            "rows",
        ),
        _ => ("its window".to_string(), "Shorten the window", "events"),
    }
}

/// What a spec's cap is called, and the way out by raising it:
/// `max_state_bytes`, the one key every part of a group's state reads.
pub(crate) fn cap_words(_spec: &Spec) -> (&'static str, &'static str) {
    ("max_state_bytes", ", or raise max_state_bytes")
}

/// A group's state is past half of `max_state_bytes`: the model holds `bytes`
/// of events, and more arrive. Raised once a group by the first row to pass
/// it; the bank prefixes the spec and the group.
pub(super) fn state_cap_notice(spec: &Spec, bytes: u64, cap: u64) -> String {
    let (window, shorten, what) = window_words(spec);
    let (called, raise) = cap_words(spec);
    // A sketch's buckets are a summary: at the cap they collapse, and only
    // a clock window's rows are refused.
    if let ModelKind::DdSketch {
        window_size: None, ..
    } = &spec.model
    {
        return format!(
            "the state holds {bytes} bytes, past half of {called} ({cap}), and it grows with the \
             {what} inside {window}. At {cap} bytes the sketch collapses its buckets of \
             smallest magnitude, and a level read from them is null as level_collapsed. \
             {shorten}{raise}, to keep every level."
        );
    }
    // A forest is not refused at its cap: a tree at its node budget stops
    // cutting and goes on learning in the nodes it has (PLAN 694). The
    // notice is raised once, when the first tree reaches its budget.
    if matches!(
        spec.model,
        ModelKind::AmfClassifier(_) | ModelKind::AmfRegressor(_)
    ) {
        return format!(
            "a tree of the forest reached its node budget, with the forest at {bytes} of the \
             {cap} bytes {called} allows, and stops cutting: it goes on learning in the nodes \
             it has, stretching their leaf boxes while growing no deeper. Raising {called} on a \
             saturated forest allows new splits only in newly reached regions outside \
             already-stretched boxes, so start under a larger {called} (or lower n_estimators) \
             when the forest needs to deepen over a long stream."
        );
    }
    format!(
        "the state holds {bytes} bytes, past half of {called} ({cap}), and it grows with the \
         {what} inside {window}. At {cap} bytes the bank stops and refuses the run. \
         {shorten}{raise}, to stay clear of it."
    )
}

/// The group's parts on its counter hold `bytes`, past half of the `line`
/// its cap leaves them: said once a group, at the first row past it, naming
/// the largest part.
pub(super) fn counter_notice(
    spec: &Spec,
    bytes: u64,
    line: u64,
    parts: &[(String, u64)],
) -> String {
    let cap = spec.state_cap_given().unwrap_or(line);
    let largest = parts.first().map_or_else(String::new, |(what, b)| {
        format!(", the largest {what} with {b} bytes")
    });
    format!(
        "the group's state holds {bytes} bytes in the parts that refuse at its cap{largest}, \
         past half of the {line} bytes max_state_bytes of {cap} leaves them beside the parts \
         its settings size. At {line} bytes the bank stops and refuses the run. Shorten the \
         windows those parts hold, or raise max_state_bytes, to stay clear of it."
    )
}

/// The spans of the clock-form feature KS check, as the spec writes them.
pub(crate) fn feature_ks_words(spec: &Spec) -> String {
    let show =
        |s: &Option<crate::span::Span>| s.as_ref().map_or_else(String::new, |s| s.to_string());
    format!(
        "feature_ks_window_size = {}, feature_ks_recent_span = {}",
        show(&spec.feature_ks_window_size),
        show(&spec.feature_ks_recent_span)
    )
}

/// The clock-form feature KS rings are past half of `max_state_bytes`.
pub(super) fn feature_ks_cap_notice(spec: &Spec, bytes: u64, cap: u64) -> String {
    format!(
        "the feature KS rings hold {bytes} bytes, past half of their {cap} bytes of \
         max_state_bytes, and they grow with the rows inside {}. At {cap} bytes the bank stops \
         and refuses the run. Shorten feature_ks_window_size, give feature_ks_window_rows, or \
         raise max_state_bytes, to stay clear of it.",
        feature_ks_words(spec)
    )
}

/// Clocked-embargo `emit_calibration` HAC ring is past half of `max_state_bytes`.
pub(super) fn calibration_cap_notice(spec: &Spec, bytes: u64, cap: u64) -> String {
    if spec.diagnostic_clock_ring_count() > 0 {
        let h = spec
            .clock_horizon()
            .map_or_else(String::new, |h| format!(" ({h})"));
        return format!(
            "the diagnostics' clock rings hold {bytes} bytes, past half of max_state_bytes \
             ({cap}), and they grow with the residuals inside twice the horizon on the \
             clock{h}. At {cap} bytes the bank stops and refuses the run. Give horizon_rows, \
             a shorter horizon_span, or raise max_state_bytes, to stay clear of it."
        );
    }
    let emb = spec
        .embargo
        .as_ref()
        .map_or_else(|| "embargo".to_string(), |e| format!("embargo = {e}"));
    format!(
        "emit_calibration holds {bytes} bytes, past half of max_state_bytes ({cap}), and it \
         grows with the residuals inside 2 * embargo ({emb}). At {cap} bytes the bank stops and \
         refuses the run. Give horizon_rows, shorten embargo, or raise max_state_bytes, to stay \
         clear of it."
    )
}

impl Stream {
    /// The first of this stream's models or diagnostics whose state a row would
    /// have taken past its cap: `(bytes, cap, owner)`.
    pub fn state_over_cap(&self, spec: &Spec) -> Option<(u64, u64, StateCapOwner)> {
        self.models
            .iter()
            .find_map(|(_, m)| m.state_over_cap())
            .map(|(b, c)| (b, c, StateCapOwner::Model))
            .or_else(|| {
                let n_rings = (self
                    .persisted
                    .conformal_p
                    .iter()
                    .map(Vec::len)
                    .sum::<usize>() as u64)
                    .max(1);
                self.persisted
                    .conformal_p
                    .iter()
                    .flatten()
                    .find_map(ConformalPRing::state_over_cap)
                    .map(|(b, c)| {
                        (
                            b.saturating_mul(n_rings),
                            c.saturating_mul(n_rings).max(spec.conformal_p_cap_bytes()),
                            StateCapOwner::ConformalP,
                        )
                    })
            })
            .or_else(|| {
                let n_slots = (self
                    .persisted
                    .checks
                    .iter()
                    .map(Checks::clock_ring_count)
                    .sum::<usize>() as u64)
                    .max(1);
                self.persisted
                    .checks
                    .iter()
                    .find_map(Checks::calibration_over_cap)
                    .map(|(b, c)| {
                        (
                            b.saturating_mul(n_slots),
                            c.saturating_mul(n_slots)
                                .max(spec.calibration_clock_cap_bytes()),
                            StateCapOwner::CalibrationClock,
                        )
                    })
            })
            .or_else(|| {
                // Each instance holds its own rings, at its share.
                let n = (self.persisted.checks.len() as u64).max(1);
                self.persisted
                    .checks
                    .iter()
                    .find_map(Checks::ks_over_cap)
                    .map(|(b, c)| {
                        (
                            b.saturating_mul(n),
                            c.saturating_mul(n).max(spec.feature_ks_clock_group_cap()),
                            StateCapOwner::FeatureKs,
                        )
                    })
            })
    }

    /// Whether `rows` rows of a chunk could take a state the data sizes past
    /// its cap -- a model's, a clocked conformal p-value ring's or the
    /// calibration's clock ring's -- by the most a learned row adds to each,
    /// the rows `embargo` holds counted, as they are learned in the chunk at
    /// the most. The bank then runs the group's rows on a copy before any
    /// stream learns, and refuses the chunk whole where the copy passes the
    /// cap (review 584, P5-1). A model with no bound on a row's bytes (a
    /// sketch whose buckets the values place) is not asked: there the run's
    /// own refusal stops it.
    pub fn could_pass_state_cap(&self, rows: usize) -> bool {
        let rows = (rows + self.persisted.pending.len()) as u64;
        let pass =
            |held: u64, row: u64, cap: u64| held.saturating_add(row.saturating_mul(rows)) > cap;
        self.models.iter().any(|(_, m)| {
            matches!((m.held_state(), m.state_row_bytes()),
                (Some((held, cap)), Some(row)) if pass(held, row, cap))
        }) || self.persisted.conformal_p.iter().flatten().any(|r| {
            r.is_clocked()
                && pass(
                    r.state_bytes(),
                    ConformalPRing::bytes_for(1) - ConformalPRing::bytes_for(0),
                    r.cap_bytes(),
                )
        }) || self
            .persisted
            .checks
            .iter()
            .any(|c| c.clock_could_pass(rows) || c.ks_could_pass(rows))
    }

    /// The bytes this group holds in the parts of its state the data sizes,
    /// as each part's own check counts them: what the bank's total adds up
    /// over the groups (review 584, P5-4). A model whose rows grow its state
    /// within its settings or its cap -- trees, a forest, a sketch, live
    /// runs, a start's buffer, a refit's rows -- is counted at its own
    /// figure ([`AnyModel::counted_bytes`]), not at a fresh group's bytes
    /// (task 624).
    pub fn held_bytes(&self) -> u64 {
        let models = self.models.iter().map(|(_, m)| m.counted_bytes());
        // Count both clocked and row-counted conformal p-value rings so a
        // row-counted window growing up to the group's cap is always accounted
        // for in `total_bytes()` and enforced by `max_total_bytes`.
        let rings = self
            .persisted
            .conformal_p
            .iter()
            .flatten()
            .map(ConformalPRing::state_bytes);
        let clock = self.persisted.checks.iter().map(Checks::clock_bytes);
        let ks = self.persisted.checks.iter().map(Checks::ks_bytes);
        models
            .chain(rings)
            .chain(clock)
            .chain(ks)
            .fold(self.held_row_bytes(), u64::saturating_add)
    }
}

/// A restored state refused for its bytes: the refusal, and the group's
/// `max_state_bytes` that takes it, where one does.
pub(super) struct PastCap {
    why: String,
    need: Option<u64>,
}

impl PastCap {
    pub(super) fn new(why: String, need: u64) -> Self {
        let need = Some(need);
        Self { why, need }
    }

    /// The refusal, its cap told in `need`.
    pub(super) fn told(self, need: &mut Option<u64>) -> String {
        *need = self.need;
        self.why
    }
}

/// A restored state already past the caller's cap: refused at the load in
/// the cap's own words, never as damage (review 584, P5-1). The load
/// prefixes the spec and the group.
fn at_load(spec: &Spec, held: u64, cap: u64, owner: StateCapOwner) -> PastCap {
    let why = crate::bank::refusals::over_state_cap_message(
        spec,
        "",
        held,
        cap,
        owner,
        crate::bank::refusals::CapFound::AtLoad,
    );
    PastCap::new(why, spec.total_cap_for_part(held))
}

/// A restored stream's models at the caller's cap: a cap is a setting of
/// the run, not of the fit, so a state saved under one goes on under the
/// caller's, and one already past it is refused here in the cap's own words
/// (review 584, P5-1). A cap given at the call was a part of the spec a load
/// compared, and a bank stopped by it could only be fitted again from the
/// start of its input.
pub(super) fn hold_models_to_cap(
    spec: &Spec,
    models: &mut [(String, AnyModel)],
) -> Result<(), PastCap> {
    let model_cap = spec.model_run_cap();
    let span_ns = spec.smooth_span_ns();
    for (_, m) in models.iter_mut() {
        m.set_state_cap(model_cap);
        m.span_set_ns(span_ns);
        if let Some((held, cap)) = m.held_state().filter(|&(held, cap)| held > cap) {
            return Err(at_load(spec, held, cap, StateCapOwner::Model));
        }
    }
    Ok(())
}

/// A restored stream's rows held for their labels at the caller's
/// `max_held_rows` and `max_state_bytes`, as [`hold_models_to_cap`]: both
/// are settings of the run, so a state saved under larger ones loads under
/// them and goes on, and one already past them is refused at the load in
/// their own words (review 2026-12-05, IMP-04).
pub(super) fn hold_held_rows_to_cap(spec: &Spec, stream: &Stream) -> Result<(), PastCap> {
    let past_rows = |held: u64, max: u64| PastCap {
        why: format!(
            "it holds {held} rows whose targets are not yet known in the state file, above \
             max_held_rows = {max}. Load it with max_held_rows of at least {held}, and a \
             max_state_bytes that holds them: both are settings of the run, not of the fit, so \
             the state goes on under them."
        ),
        need: None,
    };
    if let Some((held, max)) = stream.held_rows_past_bound(spec) {
        return Err(past_rows(held, max));
    }
    if let Some((held, cap)) = stream.held_rows_over(spec) {
        // `max_held_rows` sizes this part, so where the rows are past the
        // count no `max_state_bytes` is the cure. `held_rows_past_bound`
        // leaves the count to the chunk's schedule under `label_clock`.
        let rows = stream.persisted.pending.len() as u64;
        if let Some(max) = spec.max_held_rows.filter(|&max| rows > max) {
            return Err(past_rows(rows, max));
        }
        return Err(at_load(spec, held, cap, StateCapOwner::HeldRows));
    }
    Ok(())
}

/// A restored stream's conformal p-value rings, each at the caller's share
/// of the cap, as [`hold_models_to_cap`].
pub(super) fn hold_rings_to_cap(
    spec: &Spec,
    rings: &mut [Vec<ConformalPRing>],
    fresh: &[Vec<ConformalPRing>],
) -> Result<(), PastCap> {
    let n_rings = fresh.iter().map(Vec::len).sum::<usize>().max(1) as u64;
    for (ring, fresh) in rings.iter_mut().flatten().zip(fresh.iter().flatten()) {
        ring.set_cap(fresh.cap_bytes());
        if ring.state_bytes() > ring.cap_bytes() {
            return Err(at_load(
                spec,
                ring.state_bytes().saturating_mul(n_rings),
                ring.cap_bytes()
                    .saturating_mul(n_rings)
                    .max(spec.conformal_p_cap_bytes()),
                StateCapOwner::ConformalP,
            ));
        }
    }
    Ok(())
}

/// A restored stream's calibration clock rings, each at the caller's share
/// of the cap, as [`hold_models_to_cap`].
pub(super) fn hold_checks_to_cap(spec: &Spec, checks: &mut [Checks]) -> Result<(), PastCap> {
    let per_slot = spec.calibration_clock_per_slot_cap();
    let slots = checks
        .iter()
        .map(Checks::clock_ring_count)
        .sum::<usize>()
        .max(1) as u64;
    if let Some((held, cap)) = checks
        .iter_mut()
        .filter_map(|ch| ch.set_clock_caps(per_slot))
        .next()
    {
        return Err(at_load(
            spec,
            held.saturating_mul(slots),
            cap.saturating_mul(slots)
                .max(spec.calibration_clock_cap_bytes()),
            StateCapOwner::CalibrationClock,
        ));
    }
    let ks_cap = spec.feature_ks_clock_cap();
    let n = (checks.len() as u64).max(1);
    if let Some((held, cap)) = checks
        .iter_mut()
        .filter_map(|ch| ch.set_ks_cap(ks_cap))
        .next()
    {
        return Err(at_load(
            spec,
            held.saturating_mul(n),
            cap.saturating_mul(n).max(spec.feature_ks_clock_group_cap()),
            StateCapOwner::FeatureKs,
        ));
    }
    Ok(())
}

impl Stream {
    /// The bytes the rows held for their labels take, with the prediction
    /// each instance scored them with: a part of the group's state the data
    /// sizes, a window whose length the rows' labels set (review 584,
    /// P4a-8).
    pub fn held_row_bytes(&self) -> u64 {
        // Kept beside the rows as they come and go, not walked (task 600):
        // the cap's checks read it several times a chunk a group.
        let held = self
            .persisted
            .score_pred
            .iter()
            .map(HeldPreds::bytes)
            .fold(self.persisted.pending.bytes(), u64::saturating_add);
        debug_assert_eq!(held, self.held_row_bytes_walked(), "the held rows' count");
        held
    }

    /// [`Self::held_row_bytes`] by a walk of every held row and record:
    /// what the running count is held to.
    pub fn held_row_bytes_walked(&self) -> u64 {
        self.persisted
            .score_pred
            .iter()
            .map(HeldPreds::walked_bytes)
            .fold(self.persisted.pending.walked_bytes(), u64::saturating_add)
    }

    /// The most one held row adds to [`Self::held_row_bytes`] under `spec`:
    /// [`Spec::held_row_bytes_bound`] at this stream's models' width, or
    /// the record it holds at its front where that is longer.
    pub fn held_row_bound(&self, spec: &Spec) -> u64 {
        let slots = self
            .persisted
            .score_pred
            .iter()
            .map(|q| q.front().map_or(0, Vec::len))
            .sum::<usize>();
        let per_instance = std::mem::size_of::<Vec<f64>>() * self.models.len();
        let seen = (std::mem::size_of::<PendingRow>()
            + 8 * (spec.k() + spec.held_prior_width())
            + 16 * spec.m()
            + per_instance
            + 8 * slots) as u64;
        seen.max(spec.held_row_bytes_for(self.n_slots().saturating_sub(spec.forecast_slots())))
    }

    /// What the rows held for their labels are held to, in bytes, where
    /// the spec gives `max_state_bytes`: their own part where
    /// `max_held_rows` sizes it ([`Spec::held_rows_part`], read here at this
    /// stream's own models, so a chunk builds no model to read it), else
    /// their share. `None` with no cap given: rheon 2.0.0 held these rows
    /// with no cap, so the default only notices (`bank::total`).
    pub(super) fn held_rows_cap(&self, spec: &Spec) -> Option<u64> {
        spec.state_cap_given()?;
        match spec.max_held_rows.filter(|_| spec.holds_rows()) {
            Some(n) => Some(n.saturating_mul(
                spec.held_row_bytes_for(self.n_slots().saturating_sub(spec.forecast_slots())),
            )),
            // On the group's counter the rows are held, with the other
            // parts, to its line.
            None => match self.counter {
                Some(c) => Some(c.cap),
                None => spec.part_cap(),
            },
        }
    }

    /// Whether `rows` more rows held could take the held rows past the cap
    /// the spec gives, or past `max_held_rows` where the pre-pass holds it
    /// ([`Spec::held_rows_bound`]). With neither given, false: 2.0.0 held
    /// these rows with no cap, so the default only notices (`bank::total`).
    pub fn held_rows_could_pass(&self, spec: &Spec, rows: usize) -> bool {
        let by_rows = spec.held_rows_bound().is_some_and(|max| {
            (self.persisted.pending.len() as u64).saturating_add(rows as u64) > max
        });
        by_rows || self.held_bytes_could_pass(spec, rows)
    }

    /// The byte half of [`Self::held_rows_could_pass`], which the pre-pass
    /// reads after each row, since the rows held rise and fall within a run.
    /// False under `max_held_rows`: the rows are then held to that many, and
    /// their bytes to that many times the most a row takes, which is the
    /// part of the cap they were given.
    pub fn held_bytes_could_pass(&self, spec: &Spec, rows: usize) -> bool {
        spec.holds_rows()
            && spec.max_held_rows.is_none()
            && self.held_rows_cap(spec).is_some_and(|cap| {
                self.held_row_bytes()
                    .saturating_add(self.held_row_bound(spec).saturating_mul(rows as u64))
                    > cap
            })
    }

    /// The rows held past `max_held_rows` at any point of the last run,
    /// where the pre-pass holds it: `(held, max)`.
    pub fn held_rows_past_bound(&self, spec: &Spec) -> Option<(u64, u64)> {
        let max = spec.held_rows_bound()?;
        let held = self.held_peak.max(self.persisted.pending.len()) as u64;
        (held > max).then_some((held, max))
    }

    /// The held rows past the cap the spec gives: `(held, cap)`.
    pub fn held_rows_over(&self, spec: &Spec) -> Option<(u64, u64)> {
        let cap = self.held_rows_cap(spec).filter(|_| spec.holds_rows())?;
        // Under `max_held_rows` the count bounds the bytes, with no walk.
        if spec.max_held_rows.is_some()
            && (self.persisted.pending.len() as u64).saturating_mul(self.held_row_bound(spec))
                <= cap
        {
            return None;
        }
        let held = self.held_row_bytes();
        (held > cap).then_some((held, cap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(model_extra: &str, features: &str, targets: &str) -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "s", "model": {{"type": "ewridge"{model_extra}}},
                "targets": {targets}, "features": {features}, "clock": "t",
                "half_life": 20.0, "gap_cap": 50.0, "embargo": 3.0}}"#
        ))
        .unwrap()
    }

    /// The most a held row adds is the spec's bound at the stream's width, or
    /// where the record at the front of a stream's queue is longer, what
    /// that record, the row's values, its own prior and its targets take:
    /// each term counted once, over features and targets of several widths
    /// and with and without a column prior.
    #[test]
    fn a_held_rows_bound_follows_the_longest_record_it_holds() {
        let cases = [
            (r#""#, r#"["x0", "x1"]"#, r#"["y"]"#),
            (
                r#", "coef_prior": "pc", "prior_weight": 3.0"#,
                r#"["x0", "x1"]"#,
                r#"["y"]"#,
            ),
            (
                r#", "coef_prior": "pc", "prior_weight": 3.0"#,
                r#"["x0", "x1", "x2"]"#,
                r#"["y", "z"]"#,
            ),
        ];
        for (extra, features, targets) in cases {
            let spec = spec(extra, features, targets);
            let mut stream = Stream::new_for(&spec, 0).unwrap();
            let models = stream.n_models();
            let (k, m) = (spec.k(), spec.m());
            let prior = spec.held_prior_width();
            assert_eq!(prior > 0, extra.contains("coef_prior"), "{extra}");
            let fixed = std::mem::size_of::<PendingRow>()
                + 8 * (k + prior)
                + 16 * m
                + std::mem::size_of::<Vec<f64>>() * models;
            let floor =
                spec.held_row_bytes_for(stream.n_slots().saturating_sub(spec.forecast_slots()));
            // Nothing held: the walk over the settings' width.
            let empty = (fixed + 8 * (models * m)) as u64;
            assert_eq!(stream.held_row_bound(&spec), empty.max(floor));
            // A record far longer than the spec's bound.
            let slots = 5_000;
            stream.persisted.score_pred[0].push_back(vec![0.0; slots]);
            let want = (fixed + 8 * slots.max(models * m)) as u64;
            assert!(want > floor, "{want} {floor}");
            assert_eq!(stream.held_row_bound(&spec), want, "{extra} {features}");
        }
    }
}
