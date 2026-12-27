//! A spec's clock: the parameters measured in clock units, the scale they
//! are written in, and the clock policy a spec or `with_windows` asks for.
//! Split from `spec.rs` to keep it under the repository's file-size cap.

use rheon_core::{ClockCfg, OnClockReset, SessionGap};

use super::{ModelKind, SessionGapSpec, Spec, non_negative, positive};
use crate::span::{Span, SpanList};

/// Every parameter measured in clock units, by where it sits: `"*"` for the
/// spec's own, otherwise the model's `type`. Each is a [`Span`] or a
/// [`SpanList`], so each takes a duration under a temporal clock
/// (docs/PLAN.md task 88), and [`Spec::clock_spans`] reads them from here,
/// so a field listed here is one the spec's consistency checks see.
///
/// `clock_fields_are_exactly_the_fields_that_take_a_duration` walks every
/// field serde knows and holds this table to the types: a clock-unit field
/// left off it, or a field on it that refuses a duration, fails the test.
pub const CLOCK_FIELDS: &[(&str, &[&str])] = &[
    (
        "*",
        &[
            "half_life",
            "gap_cap",
            "restart_after_step_back",
            "session_gap",
            "embargo",
            "group_idle",
            "drift_threshold",
            "coef_every",
            "calibration_half_life",
            "breaks_half_life",
            "robust_se_half_life",
            "specification_half_life",
            "tails_half_life",
            "influence_half_life",
            "feature_health_half_life",
            "conformal_p_window_size",
            "feature_ks_window_size",
            "feature_ks_recent_span",
            "horizon_span",
            "robust_se_span",
            "selection_half_life",
        ],
    ),
    (
        "ewridge",
        &[
            "long_half_life",
            "solve_every",
            "window_size",
            "snapshot_every",
        ],
    ),
    (
        "lasso",
        &[
            "select_half_life",
            "solve_every",
            "window_size",
            "snapshot_every",
        ],
    ),
    (
        "kalman",
        &[
            "coef_half_life",
            "revert_half_life",
            "forecast_spans",
            "smooth_span",
        ],
    ),
    (
        "huber",
        &["solve_every", "huber_scale_half_life", "huber_refit_span"],
    ),
    ("quantile", &["solve_every", "quantile_refit_span"]),
    ("ew_cov", &["pca_every", "window_size", "snapshot_every"]),
    (
        "holt",
        &[
            "trend_half_life",
            "forecast_spans",
            "period",
            "seasonal_half_life",
            "damping_half_life",
        ],
    ),
    ("sgd", &["huber_scale_half_life", "huber_refit_span"]),
    ("micro", &["prune_every"]),
    (
        "kmeans",
        &["warm_span", "update_every", "split_merge_every"],
    ),
    ("hmm", &["warm_span", "smooth_span"]),
    ("bocpd", &["hazard", "warm_span"]),
    (
        "corrchange",
        &["permute_every", "window_size", "monitor_span"],
    ),
    ("ew_class", &["window_size", "snapshot_every"]),
    (
        "marginal",
        &[
            "window_size",
            "snapshot_every",
            "bin_warm_span",
            "bin_refit_span",
        ],
    ),
    ("hawkes", &["window_size", "kernel_half_lives"]),
    ("audit", &["distinct_window_size"]),
    ("rcov", &["spot_bandwidth"]),
    ("expectile", &["window_size", "refit_span", "solve_every"]),
    ("glm", &["refit_span", "solve_every"]),
    ("garch", &["warm_span"]),
    ("dcc", &["warm_span", "margin_warm_span"]),
    ("realized", &["window_size"]),
    ("power_variation", &["window_size"]),
    ("ddsketch", &["window_size"]),
    ("isotonic", &["window_size"]),
    ("knn_regressor", &["window_size"]),
    ("knn_classifier", &["window_size"]),
    ("ewm_moments", &["lag_tolerance", "window_size"]),
    ("ar", &["window_size", "snapshot_every", "spacing"]),
    (
        "vector_ar",
        &["solve_every", "window_size", "snapshot_every"],
    ),
    (
        "spectral",
        &["periods", "spacing", "window_size", "snapshot_every"],
    ),
    ("krls", &["window_size"]),
    (
        "dependence",
        &["window_size", "bin_warm_span", "rank_every"],
    ),
    ("sarima", &["spacing"]),
    ("half_space_trees", &["window_size"]),
];

/// The parameters that are a rate *per* clock unit: a decay factor per unit
/// (`lam`) and a variance per unit (`kalman`'s `q`). A rate has no duration
/// form, so a temporal clock refuses one; the half-life it stands in for
/// takes a duration instead.
pub const CLOCK_RATES: &[(&str, &[&str])] = &[
    ("*", &["lam"]),
    ("kalman", &["q"]),
    ("hawkes", &["kernel_decays"]),
];

/// What a spec's clock-unit parameters are written in, which decides the
/// clock column it can read (docs/PLAN.md task 88).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockScale {
    /// No parameter is tied to a unit: each is `0`, `inf` or left out. A
    /// numeric clock and a temporal one both read the spec.
    Free,
    /// Plain numbers of clock units, which only a numeric clock (or none)
    /// can give a meaning. Names the first such parameter.
    Numbers(&'static str),
    /// Durations, which only a temporal clock can measure. Names the first.
    Durations(&'static str),
}

/// Whether an `on_step_back` field holds its default (`None` or `Some("error")`),
/// so default configs serialize zero extra bytes.
pub(crate) fn is_default_step_back(v: &Option<String>) -> bool {
    matches!(v.as_deref(), None | Some("error"))
}

/// Validate an `on_step_back` string value (`"error"` or `"skip"`), returning
/// `true` when it is `"skip"`. Refuses unknown values and `"skip"` without a
/// clock when `needs_clock` is true.
pub(crate) fn parse_step_back(
    who: &str,
    value: Option<&str>,
    has_clock: bool,
) -> Result<bool, String> {
    match value {
        None | Some("error") => Ok(false),
        Some("skip") if has_clock => Ok(true),
        Some("skip") => Err(format!(
            "{who}: on_step_back=\"skip\" applies only with a clock, but clock is not set. \
             Set clock, or leave out on_step_back."
        )),
        Some(other) => Err(format!(
            "{who}: on_step_back must be \"error\" or \"skip\", but it is {other:?}. \
             Use one of those words."
        )),
    }
}

/// A clock policy in a caller's own words: a spec's, or `rp.stream.with_windows`'
/// (docs/PLAN.md task 78: one set of clock rules, stated once).
pub(crate) struct ClockPolicy<'a> {
    /// How a message names the caller: `spec "name"`, or `windows`.
    pub who: &'a str,
    pub clock: Option<&'a str>,
    pub gap_cap: Option<&'a Span>,
    pub restart_after_step_back: Option<&'a Span>,
    pub on_step_back: Option<&'a str>,
    pub session: Option<&'a str>,
    pub session_gap: Option<&'a SessionGapSpec>,
    /// For a spec, whether it closes its groups on a session change, which
    /// stands in for `session_gap`; `None` for a caller with no model, whose
    /// messages speak of its windows.
    pub spec_closes_on_session: Option<bool>,
    /// The group column: each group's windows close on its own clock.
    pub group: Option<&'a str>,
    /// Whether a window looks ahead: a `with_windows` formula's forward
    /// operator, or a spec's formula target, which always holds one.
    pub looks_ahead: bool,
}

/// The [`ClockCfg`] a clock policy asks for, or why it cannot run.
pub(crate) fn clock_cfg_of(p: &ClockPolicy<'_>) -> Result<ClockCfg, String> {
    let who = p.who;
    let model = p.spec_closes_on_session.is_some();
    // Every problem is reported at once; none of these checks reads what
    // another refuses.
    let mut no = rheon_core::Refusals::new();
    if p.clock.is_some() && p.gap_cap.is_none() {
        no.refuse(if model {
            format!(
                "{who}: gap_cap is required when clock is given, but it is not set. Set gap_cap \
                 to the longest clock step the model should decay across in full."
            )
        } else {
            format!(
                "{who}: gap_cap is required when clock is given, but it is not set. Set gap_cap \
                 to the longest clock step a window should span."
            )
        });
    }
    // The cap is on the clock's step. Without a clock every row is one step,
    // and a cap was taken and applied to it: `gap_cap = 0.5` halved every
    // decay step, marked every row capped and cleared every lag at every row
    // (task 160, PB2). Refused, as `restart_after_step_back` is.
    if p.clock.is_none() && p.gap_cap.is_some() {
        no.refuse(format!(
            "{who}: gap_cap needs clock, but clock is not set: without a clock every row is \
             one step, with nothing to cap. Set clock, or leave gap_cap out."
        ));
    }
    // A window looking ahead closes when a row past its far edge arrives on
    // its group's clock, and on a clock a group silent past `gap_cap` is cut.
    // Without a clock column a group's clock counts only its own rows and
    // there is no cap, so a silent group left its windows open, and
    // `with_windows`, which returns rows in input order, held every later
    // row of every group behind them to the end of the input: 500,001 rows
    // and 117 MiB more over 2M rows, where the docs promise about one
    // window (task 173, PC1). Refused, by `with_windows` and by a spec with
    // a window target alike, the user's call: one rule, one message.
    if p.looks_ahead && p.group.is_some() && p.clock.is_none() {
        no.refuse(if model {
            format!(
                "{who}: a formula target under group needs clock, but clock is not set: \
                 without one, a group that falls silent holds the rows its formula target \
                 waits on until that group's next row. Set clock and gap_cap, or leave group \
                 out."
            )
        } else {
            format!(
                "{who}: a window looking ahead under group needs clock, but clock is not set: \
                 without one, a group that falls silent keeps its windows open, and every later \
                 row waits behind them. Set clock and gap_cap, or leave group out."
            )
        });
    }
    // The cap is a cap on a step and nothing else (task 120, decided
    // 2026-09-28). A negative one clipped every delta to it, so the decay
    // *grew* (`n_eff` ran to 6e7 on 50 rows with `gap_cap = -5`); NaN
    // poisons the clock. Zero froze the clock, and every positive gap
    // then read as a break, so `embargo` released each held label on
    // the next row (since task 153 a break releases nothing early): no
    // decay is `half_life = "inf"`, or no clock. Infinity
    // took the break away, and handed a model an infinite step at a
    // session change.
    if let Some(m) = p.gap_cap {
        let v = m.value();
        if v == 0.0 {
            no.refuse(if model {
                format!(
                    "{who}: gap_cap must be above 0, but it is 0, which stops the clock. Set \
                     gap_cap to a positive number of clock units, or set half_life to inf for \
                     no decay."
                )
            } else {
                format!(
                    "{who}: gap_cap must be above 0, but it is 0, which stops the clock. Set \
                     gap_cap to a positive number of clock units."
                )
            });
        } else if v == f64::INFINITY {
            no.refuse(if model {
                format!(
                    "{who}: gap_cap must be finite, but it is inf: it is the longest step the \
                     model decays across, and a longer step is a clock break. Set gap_cap above \
                     every gap the model should decay across in full."
                )
            } else {
                format!(
                    "{who}: gap_cap must be finite, but it is inf: it is the longest step a \
                     window spans, and a longer step ends every window open across it. Set \
                     gap_cap above every gap a window should span."
                )
            });
        } else if !(v.is_finite() && positive(v)) {
            no.refuse(format!(
                "{who}: gap_cap must be finite and above 0, but it is {m}. Set gap_cap to a \
                 positive number of clock units."
            ));
        }
    }
    let session_gap =
        match p.session_gap {
            None => None,
            Some(SessionGapSpec::Gap(g)) if g.value() == f64::INFINITY => {
                no.refuse(format!(
                "{who}: session_gap must be finite, but it is inf. Set session_gap to the clock \
                 step to take at a session change, or to \"reset\" to reset {} there.",
                if model { "the model" } else { "every group's windows" }
            ));
                None
            }
            Some(SessionGapSpec::Gap(g)) if !(g.value().is_finite() && non_negative(g.value())) => {
                no.refuse(format!(
                    "{who}: session_gap must be at least 0 or \"reset\", but it is {g}. Set \
                 session_gap to a step of 0 or more clock units, or to \"reset\"."
                ));
                None
            }
            Some(SessionGapSpec::Gap(g)) => Some(SessionGap::Gap(g.value())),
            Some(SessionGapSpec::Word(w)) if w == "reset" => Some(SessionGap::Reset),
            Some(SessionGapSpec::Word(w)) => {
                no.refuse(format!(
                    "{who}: session_gap must be a number, a duration or \"reset\", but it is \
                 {w:?}. Set session_gap to a number of clock units, a duration such as \"5m\", \
                 or \"reset\"."
                ));
                None
            }
        };
    let session_gap = match session_gap {
        None if !model && p.session.is_some() => Some(SessionGap::Gap(0.0)),
        given => given,
    };
    if p.session.is_some()
        && p.session_gap.is_none()
        && session_gap.is_none()
        && p.spec_closes_on_session != Some(true)
    {
        no.refuse(format!(
            "{who}: session needs session_gap, but session_gap is not set. Set session_gap to \
             the clock step to take at a session change or to \"reset\", or set \
             group_close=\"session\" to close the group there."
        ));
    }
    if let Some(v) = p
        .restart_after_step_back
        .filter(|v| !(v.value().is_finite() && non_negative(v.value())))
    {
        no.refuse(super::checks::at_least_zero(
            who,
            "restart_after_step_back",
            " clock units",
            &super::checks::Got::One(v.to_string()),
            Some(if model {
                "to reset the model at every step back"
            } else {
                "to reset every group's windows at every step back"
            }),
            None,
        ));
    }
    let skip_step_back = match parse_step_back(who, p.on_step_back, p.clock.is_some()) {
        Ok(skip) => skip,
        Err(msg) => {
            no.refuse(msg);
            false
        }
    };
    no.finish()?;
    Ok(ClockCfg {
        // A row-count clock steps by one row and has no cap.
        gap_cap: p.gap_cap.map_or(f64::INFINITY, Span::value),
        on_clock_reset: match (skip_step_back, p.restart_after_step_back.is_some()) {
            (false, false) => OnClockReset::Error,
            (false, true) => OnClockReset::ResetState,
            (true, false) => OnClockReset::Skip,
            (true, true) => OnClockReset::SkipOrReset,
        },
        session_gap,
        min_backwards_jump: p.restart_after_step_back.map_or(0.0, Span::value),
    })
}

impl Spec {
    /// Every clock-unit value this spec sets, with its parameter's name, in
    /// [`CLOCK_FIELDS`] order. A `half_life` grid gives one entry per value.
    /// `every_clock_field_is_walked` holds this to the table.
    pub fn clock_spans(&self) -> Vec<(&'static str, Span)> {
        fn put(out: &mut Vec<(&'static str, Span)>, name: &'static str, s: Option<&Span>) {
            out.extend(s.map(|s| (name, s.clone())));
        }
        fn put_list(out: &mut Vec<(&'static str, Span)>, name: &'static str, l: Option<&SpanList>) {
            if let Some(l) = l {
                out.extend(l.spans().iter().map(|s| (name, s.clone())));
            }
        }
        let mut out = Vec::new();
        put_list(&mut out, "half_life", self.half_life.as_ref());
        put(&mut out, "gap_cap", self.gap_cap.as_ref());
        put(
            &mut out,
            "restart_after_step_back",
            self.restart_after_step_back.as_ref(),
        );
        if let Some(SessionGapSpec::Gap(g)) = &self.session_gap {
            put(&mut out, "session_gap", Some(g));
        }
        put(&mut out, "embargo", self.embargo.as_ref());
        put(&mut out, "group_idle", self.group_idle.as_ref());
        put(&mut out, "horizon_span", self.horizon_span.as_ref());
        put(&mut out, "robust_se_span", self.robust_se_span.as_ref());
        put(
            &mut out,
            "selection_half_life",
            self.selection_half_life
                .as_ref()
                .and_then(super::warmup_rules::SelectionMemory::span),
        );
        put(
            &mut out,
            "conformal_p_window_size",
            self.conformal_p_window_size.as_ref(),
        );
        put(
            &mut out,
            "feature_ks_window_size",
            self.feature_ks_window_size.as_ref(),
        );
        put(
            &mut out,
            "feature_ks_recent_span",
            self.feature_ks_recent_span.as_ref(),
        );
        put(&mut out, "drift_threshold", self.drift_threshold.as_ref());
        put(&mut out, "coef_every", self.coef_every.as_ref());
        // The diagnostics' own memories (task 221).
        for (key, _, _, memory) in self.diagnostic_memories() {
            put(&mut out, key, memory);
        }
        // A formula target's operators measure in the same clock (review
        // R1, D7): with them here a number beside durations is refused at
        // the spec, and the embargo check compares like units.
        for t in self.targets.defs() {
            if let Some(tree) = &t.formula {
                for op in tree.operators() {
                    put(&mut out, "half_life", op.half_life.as_ref());
                    put(&mut out, "window_size", op.window_size.as_ref());
                }
            }
        }
        match &self.model {
            ModelKind::EwRidge {
                long_half_life,
                solve_every,
                window_size: window,
                snapshot_every,
                ..
            } => {
                put(&mut out, "long_half_life", long_half_life.as_ref());
                put(&mut out, "solve_every", solve_every.as_ref());
                put(&mut out, "window_size", window.as_ref());
                put(&mut out, "snapshot_every", snapshot_every.as_ref());
            }
            ModelKind::Lasso {
                select_half_life,
                solve_every,
                window_size: window,
                snapshot_every,
                ..
            } => {
                put(&mut out, "select_half_life", select_half_life.as_ref());
                put(&mut out, "solve_every", solve_every.as_ref());
                put(&mut out, "window_size", window.as_ref());
                put(&mut out, "snapshot_every", snapshot_every.as_ref());
            }
            ModelKind::Kalman {
                coef_half_life,
                revert_half_life,
                horizons,
                smooth_span,
                ..
            } => {
                put(&mut out, "smooth_span", smooth_span.as_ref());
                put_list(&mut out, "coef_half_life", coef_half_life.as_ref());
                put_list(&mut out, "revert_half_life", revert_half_life.as_ref());
                for h in horizons.iter().flatten() {
                    put(&mut out, "forecast_spans", Some(h.span()));
                }
            }
            ModelKind::Huber {
                solve_every,
                huber_scale_half_life,
                huber_refit_span,
                ..
            } => {
                put(&mut out, "solve_every", solve_every.as_ref());
                put(
                    &mut out,
                    "huber_scale_half_life",
                    huber_scale_half_life.as_ref(),
                );
                put(&mut out, "huber_refit_span", huber_refit_span.as_ref());
            }
            ModelKind::Quantile {
                solve_every,
                quantile_refit_span,
                ..
            } => {
                put(&mut out, "solve_every", solve_every.as_ref());
                put(
                    &mut out,
                    "quantile_refit_span",
                    quantile_refit_span.as_ref(),
                );
            }
            ModelKind::Sgd {
                huber_scale_half_life,
                huber_refit_span,
                ..
            } => {
                put(
                    &mut out,
                    "huber_scale_half_life",
                    huber_scale_half_life.as_ref(),
                );
                put(&mut out, "huber_refit_span", huber_refit_span.as_ref());
            }
            ModelKind::EwCov {
                pca_every,
                window_size: window,
                snapshot_every,
                ..
            } => {
                put(&mut out, "pca_every", pca_every.as_ref());
                put(&mut out, "window_size", window.as_ref());
                put(&mut out, "snapshot_every", snapshot_every.as_ref());
            }
            ModelKind::EwClass {
                window_size: window,
                snapshot_every,
                ..
            } => {
                put(&mut out, "window_size", window.as_ref());
                put(&mut out, "snapshot_every", snapshot_every.as_ref());
            }
            ModelKind::Marginal {
                window_size: window,
                snapshot_every,
                bin_warm_span,
                bin_refit_span,
                ..
            } => {
                put(&mut out, "window_size", window.as_ref());
                put(&mut out, "snapshot_every", snapshot_every.as_ref());
                put(&mut out, "bin_warm_span", bin_warm_span.as_ref());
                put(&mut out, "bin_refit_span", bin_refit_span.as_ref());
            }
            ModelKind::Holt {
                trend_half_life,
                horizons,
                period,
                seasonal_half_life,
                damping_half_life,
                ..
            } => {
                put(&mut out, "trend_half_life", trend_half_life.as_ref());
                for h in horizons.iter().flatten() {
                    put(&mut out, "forecast_spans", Some(h.span()));
                }
                put(&mut out, "period", period.as_ref());
                put(&mut out, "seasonal_half_life", seasonal_half_life.as_ref());
                put(&mut out, "damping_half_life", damping_half_life.as_ref());
            }
            ModelKind::Hawkes {
                window_size,
                kernel_half_lives,
                ..
            } => {
                put(&mut out, "window_size", window_size.as_ref());
                put_list(&mut out, "kernel_half_lives", kernel_half_lives.as_ref());
            }
            ModelKind::Expectile {
                window_size,
                refit_span,
                solve_every,
                ..
            } => {
                put(&mut out, "window_size", window_size.as_ref());
                put(&mut out, "refit_span", refit_span.as_ref());
                put(&mut out, "solve_every", solve_every.as_ref());
            }
            ModelKind::Glm {
                refit_span,
                solve_every,
                ..
            } => {
                put(&mut out, "refit_span", refit_span.as_ref());
                put(&mut out, "solve_every", solve_every.as_ref());
            }
            ModelKind::Realized { window_size, .. }
            | ModelKind::PowerVariation { window_size, .. } => {
                put(&mut out, "window_size", window_size.as_ref());
            }
            ModelKind::Micro { prune_every, .. } => {
                put(&mut out, "prune_every", prune_every.as_ref());
            }
            ModelKind::CorrChange {
                permute_every,
                window_size,
                monitor_span,
                ..
            } => {
                put(&mut out, "permute_every", permute_every.as_ref());
                put(&mut out, "window_size", window_size.as_ref());
                put(&mut out, "monitor_span", monitor_span.as_ref());
            }
            ModelKind::Hmm {
                warm_span,
                smooth_span,
                ..
            } => {
                put(&mut out, "warm_span", warm_span.as_ref());
                put(&mut out, "smooth_span", smooth_span.as_ref());
            }
            ModelKind::KMeans {
                warm_span,
                update_every,
                split_merge_every,
                ..
            } => {
                put(&mut out, "warm_span", warm_span.as_ref());
                put(&mut out, "update_every", update_every.as_ref());
                put(&mut out, "split_merge_every", split_merge_every.as_ref());
            }
            ModelKind::Spectral(s) => {
                out.extend(s.periods.spans().iter().map(|p| ("periods", p.clone())));
                put(&mut out, "spacing", s.spacing.as_ref());
                put(&mut out, "window_size", s.window_size.as_ref());
                put(&mut out, "snapshot_every", s.snapshot_every.as_ref());
            }
            ModelKind::Sarima { spacing, .. } => {
                put(&mut out, "spacing", spacing.as_ref());
            }
            ModelKind::Ar {
                window_size,
                snapshot_every,
                spacing,
                ..
            } => {
                put(&mut out, "window_size", window_size.as_ref());
                put(&mut out, "snapshot_every", snapshot_every.as_ref());
                put(&mut out, "spacing", spacing.as_ref());
            }
            ModelKind::VectorAr(v) => {
                put(&mut out, "solve_every", v.solve_every.as_ref());
                put(&mut out, "window_size", v.window_size.as_ref());
                put(&mut out, "snapshot_every", v.snapshot_every.as_ref());
            }
            ModelKind::Garch { warm_span, .. } => {
                put(&mut out, "warm_span", warm_span.as_ref());
            }
            ModelKind::Dcc {
                warm_span,
                margin_warm_span,
                ..
            } => {
                put(&mut out, "warm_span", warm_span.as_ref());
                put(&mut out, "margin_warm_span", margin_warm_span.as_ref());
            }
            ModelKind::DdSketch { window_size, .. }
            | ModelKind::Isotonic { window_size, .. }
            | ModelKind::Krls(super::KrlsSpec { window_size, .. })
            | ModelKind::KnnRegressor(super::KnnRegressorSpec { window_size, .. })
            | ModelKind::KnnClassifier(super::KnnClassifierSpec { window_size, .. }) => {
                put(&mut out, "window_size", window_size.as_ref());
            }
            ModelKind::HalfSpaceTrees(h) => {
                put(&mut out, "window_size", h.window_size.as_ref());
            }
            ModelKind::Dependence(d) => {
                put(&mut out, "window_size", d.window_size.as_ref());
                put(&mut out, "bin_warm_span", d.bin_warm_span.as_ref());
                put(&mut out, "rank_every", d.rank_every.as_ref());
            }
            // A lag written on a term's leg (`x@5m`) is a span of the clock
            // too, named by the table it is written in.
            ModelKind::EwmMoments {
                lag_tolerance,
                window_size,
                ..
            } => {
                put(&mut out, "lag_tolerance", lag_tolerance.as_ref());
                put(&mut out, "window_size", window_size.as_ref());
                for lag in self.model.moment_lags(&self.features) {
                    put(&mut out, "terms", Some(&lag));
                }
            }
            // A number is clock units, rows without a clock, as every other
            // span's (task 547); the count of rows is `hazard_rows`.
            ModelKind::Bocpd {
                hazard, warm_span, ..
            } => {
                put(&mut out, "hazard", hazard.as_ref());
                put(&mut out, "warm_span", warm_span.as_ref());
            }
            ModelKind::Audit {
                distinct_window_size,
                ..
            } => {
                put(
                    &mut out,
                    "distinct_window_size",
                    distinct_window_size.as_ref(),
                );
            }
            ModelKind::Rcov { spot_bandwidth, .. } => {
                put(&mut out, "spot_bandwidth", spot_bandwidth.as_ref());
            }
            _ => {}
        }
        out
    }

    /// The first rate per clock unit the spec sets to something a unit
    /// changes: `lam` other than 1, or a nonzero `q`.
    fn clock_rate(&self) -> Option<&'static str> {
        if self.lam.is_some_and(|l| l != 1.0) {
            return Some("lam");
        }
        match &self.model {
            ModelKind::Kalman { q: Some(q), .. } if q.iter().any(|v| v.0 != 0.0) => Some("q"),
            ModelKind::Hawkes {
                kernel_decays: Some(_),
                ..
            } => Some("kernel_decays"),
            _ => None,
        }
    }

    /// Whether the spec's clock parameters are numbers, durations or neither,
    /// refusing a spec that mixes the two: a half-life of `"10m"` beside a
    /// `gap_cap` of `300` says nothing about what the `300` is in.
    pub fn clock_scale(&self) -> Result<ClockScale, String> {
        let spans = self.clock_spans();
        let duration = spans.iter().find(|(_, s)| s.is_duration()).map(|(f, _)| *f);
        // A rate first: it has no duration form, and its message names the
        // parameter to give instead. With a finite cap required beside it
        // (task 120), the cap would otherwise always be the number named.
        let number = self.clock_rate().or_else(|| {
            spans
                .iter()
                .find(|(_, s)| s.is_unit_bound_number())
                .map(|(f, _)| *f)
        });
        match (duration, number) {
            (Some("half_life"), Some("lam")) => Err(format!(
                "spec {:?}: half_life is a duration, but lam is set too, and lam is a decay over \
                 one clock unit, which a duration cannot give. Leave lam out.",
                self.name
            )),
            (Some(d), Some("lam")) if self.clock.is_none() => Err(format!(
                "spec {:?}: {d} is a duration, but the spec has no clock to measure it, and lam \
                 is a decay over one row. Set clock to a column of times (Datetime, Date or \
                 Duration) and give half_life as a duration in place of lam, or {}.",
                self.name,
                without_clock(d)
            )),
            (Some(d), Some("lam")) => Err(format!(
                "spec {:?}: {d} is a duration, but lam is a decay over one clock unit, which a \
                 duration cannot give. Give half_life as a duration in place of lam, with a \
                 Datetime, Date or Duration clock.",
                self.name
            )),
            (Some(d), Some("kernel_decays")) => Err(format!(
                "spec {:?}: {d} is a duration, but kernel_decays are rates per clock unit, which \
                 a duration cannot give. Give the kernels as kernel_half_lives, in durations \
                 (a decay is ln 2 / half-life), and leave kernel_decays out.",
                self.name
            )),
            (Some(d), Some("q")) => Err(format!(
                "spec {:?}: {d} is a duration, but q is the noise over one clock unit, which a \
                 duration cannot give. Leave q out and give coef_half_life as a duration, from \
                 which q is derived.",
                self.name
            )),
            (Some(d), Some(n)) if d == n => Err(format!(
                "spec {:?}: {d} mixes durations and plain numbers, but a plain number has no \
                 unit to read beside a duration. Give every value the same way: durations for \
                 a Datetime, Date or Duration clock, numbers for a numeric one.",
                self.name
            )),
            (Some(d), Some(n)) => Err(format!(
                "spec {:?}: {d} is a duration but {n} is a plain number, which has no unit to \
                 read beside it. Give every clock parameter the same way: durations for a \
                 Datetime, Date or Duration clock, numbers for a numeric one.",
                self.name
            )),
            // `gap_cap` caps a clock's step, and has no number-of-rows form:
            // without a clock it is refused whatever it is.
            (Some("gap_cap"), None) if self.clock.is_none() => Err(format!(
                "spec {:?}: gap_cap is a duration, but the spec has no clock to measure it. Set \
                 clock to a column of times (Datetime, Date or Duration), or leave gap_cap out.",
                self.name
            )),
            (Some(d), None) if self.clock.is_none() => Err(format!(
                "spec {:?}: {d} is a duration, but the spec has no clock to measure it, and \
                 without one each row is one clock unit. Set clock to a column of times \
                 (Datetime, Date or Duration), or {}.",
                self.name,
                without_clock(d)
            )),
            (Some(d), None) => Ok(ClockScale::Durations(d)),
            (None, Some(n)) => Ok(ClockScale::Numbers(n)),
            (None, None) => Ok(ClockScale::Free),
        }
    }
    /// Whether any instance of this spec has a non-decaying `prior_weight`
    /// beside a finite decay (`half_life` finite or `lam < 1`), so reads must
    /// carry their stamp and settle `W` at the row predicted.
    pub fn prior_decays_at_read(&self) -> bool {
        if !self.model.has_dynamic_prior() {
            return false;
        }
        self.lam.is_some_and(|l| l < 1.0)
            || self
                .half_life
                .as_ref()
                .is_some_and(|hl| hl.spans().iter().any(|s| s.value().is_finite()))
    }

    /// Whether this spec defers solves or cuts a window at each read.
    pub fn cuts_at_reads(&self) -> bool {
        self.model.cuts_at_reads() || self.prior_decays_at_read()
    }

    /// Whether a read of this spec decides a window's edge or a decaying
    /// prior's data weight on the clock (either its model or a standalone
    /// conformal p-value ring), so scored, weightless, and delayed rows carry
    /// their exact [`Stamp`].
    pub fn reads_at_stamp(&self) -> bool {
        self.model.reads_at_stamp() || self.prior_decays_at_read() || self.emit_conformal_p
    }
}

/// The way out without a clock for a clock parameter given as a duration:
/// a number of rows, but for the two that read a clock's step, which mean
/// nothing without one.
fn without_clock(d: &str) -> String {
    match d {
        "gap_cap" | "restart_after_step_back" => format!("leave {d} out"),
        _ => format!("give {d} as a number of rows"),
    }
}

impl ModelKind {
    /// Whether the model cuts a window from snapshots of its running sums
    /// at each read (PLAN 688): the eight running-sum models under a
    /// `window_size`.
    pub fn cuts_at_reads(&self) -> bool {
        self.window_parts().is_some_and(|(w, _)| w.is_some())
    }

    /// Whether a read of the model decides a window's edge on the clock,
    /// so scored and ungated reads read at the row's stamp
    /// ([`crate::AnyModel::predict_at_into`]).
    pub fn reads_at_stamp(&self) -> bool {
        self.cuts_at_reads()
            || matches!(
                self,
                ModelKind::EwmMoments {
                    window_size: Some(_),
                    ..
                } | ModelKind::Hawkes {
                    window_size: Some(_),
                    ..
                } | ModelKind::Expectile {
                    window_size: Some(_),
                    ..
                } | ModelKind::Isotonic {
                    window_size: Some(_),
                    ..
                } | ModelKind::DdSketch {
                    window_size: Some(_),
                    ..
                } | ModelKind::CorrChange {
                    window_size: Some(_),
                    ..
                } | ModelKind::Audit {
                    distinct_window_size: Some(_),
                    ..
                } | ModelKind::Krls(super::KrlsSpec {
                    window_size: Some(_),
                    ..
                }) | ModelKind::KnnRegressor(super::KnnRegressorSpec {
                    window_size: Some(_),
                    ..
                }) | ModelKind::KnnClassifier(super::KnnClassifierSpec {
                    window_size: Some(_),
                    ..
                }) | ModelKind::HalfSpaceTrees(super::HalfSpaceTreesSpec {
                    window_size: Some(_),
                    ..
                }) | ModelKind::Dependence(super::DependenceSpec {
                    window_size: Some(_),
                    ..
                }) | ModelKind::Realized {
                    window_size: Some(_),
                    ..
                } | ModelKind::PowerVariation {
                    window_size: Some(_),
                    ..
                }
            )
    }

    /// True for the models that learn from no target column, the kinds the
    /// match below names, the list `_spec.py`'s `UNSUPERVISED` keeps too. Their `targets` mirror
    /// `features[0]` for plumbing, so a target that is also a feature is not
    /// a leak for them -- except the column [`Self::targets_slot_column`]
    /// names, which is read as a target is.
    pub fn is_unsupervised(&self) -> bool {
        matches!(
            self,
            ModelKind::EwCov { .. }
                | ModelKind::KMeans { .. }
                | ModelKind::Gmm(_)
                | ModelKind::Micro { .. }
                | ModelKind::Deco { .. }
                | ModelKind::Rcov { .. }
                | ModelKind::Hmm { targets: None, .. }
                | ModelKind::CorrChange { .. }
                | ModelKind::Bocpd { .. }
                | ModelKind::Audit { .. }
                | ModelKind::Pca { .. }
                | ModelKind::EwmMoments { .. }
                | ModelKind::HalfSpaceTrees(_)
                | ModelKind::RandomCutForest(_)
        )
    }
}
