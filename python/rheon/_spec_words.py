"""The words a builder's parameter takes, read off its ``Literal``
annotation, and the one refusal of a word outside them; the parameters
where infinity means something; and the model keys a builder writes only
when they are given: a part of
:mod:`rheon._spec` moved to a file of its own, keeping that one
under ``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
"""

from __future__ import annotations

import json
import types
import typing
from collections.abc import Mapping, Sequence
from typing import Any, Literal


def quoted(x: Any) -> str:
    """A name or a word as a message quotes it: in double quotes, as JSON
    writes it, with any letter outside ASCII kept as it is, as the Rust side
    (``{:?}``) keeps it."""
    return json.dumps(x, ensure_ascii=False)


def _listed(items: Sequence[str]) -> str:
    """``a``, ``a or b``, ``a, b or c``: how a refusal lists what a
    parameter takes."""
    *rest, last = items
    return f"{', '.join(rest)} or {last}" if rest else last


def _one_of(words: Sequence[str]) -> str:
    """``"a"``, ``"a" or "b"``, ``"a", "b" or "c"``: how every refusal
    names the words a parameter takes, here and on the Rust side
    (``rheon_polars::words_listed``)."""
    return _listed([quoted(w) for w in words])


def _bad_word(v: Any, hint: Any) -> tuple[str, tuple[str, ...]] | None:
    """The word ``v`` gives outside the words ``hint`` takes, and those
    words, where ``v`` has the shape the hint asks for but a word it does
    not take: a str for a ``Literal``, an entry of a list of them, or a key
    of a dict keyed by them. ``None`` where the shape itself is wrong, which
    is a ``TypeError``, not a word outside a list."""
    origin = typing.get_origin(hint)
    if origin in (types.UnionType, typing.Union):
        for a in typing.get_args(hint):
            if (found := _bad_word(v, a)) is not None:
                return found
        return None
    if origin is Literal:
        words = typing.get_args(hint)
        if isinstance(v, str) and v not in words:
            return v, words
        return None
    if origin in (list, Sequence) and isinstance(v, (list, tuple)):
        (inner,) = typing.get_args(hint)
        if typing.get_origin(inner) is Literal and all(isinstance(x, str) for x in v):
            words = typing.get_args(inner)
            return next(((x, words) for x in v if x not in words), None)
        return None
    if origin in (dict, Mapping) and isinstance(v, Mapping):
        key, _ = typing.get_args(hint)
        if typing.get_origin(key) is Literal and all(isinstance(k, str) for k in v):
            words = typing.get_args(key)
            return next(((k, words) for k in v if k not in words), None)
    return None


#: The words renamed, refused naming the new one: ``ew_cov``'s statistic,
#: and the words of ``init`` and ``covariance_type`` that scikit-learn's
#: spellings replaced, the twin of the Rust side's ``RENAMED_VALUES`` (whose
#: other entry is a model ``type``, which no builder takes).
_RENAMED_WORDS = {
    "lagcorr": "lag_corr",
    "kmeanspp": "k-means++",
    "shared": "tied",
    "diagonal": "diag",
}

#: The refusal of a word for a parameter that takes one word alone, where
#: its model says why, as the Rust side words it (``rheon_core::RcovCfg``).
_WORD_REASONS = {
    ("rcov", "kernel"): (
        'kernel must be "parzen", the one kernel this model takes, but it is {got}. '
        'Set kernel to "parzen".'
    ),
}


#: The words a parameter refuses for a reason of its own, said beside the
#: words it takes: a model's ``closed`` takes two of Polars' four, and the
#: Rust side says why the other two cannot be.
_CLOSED_OUT = (
    "which leaves out the current row: a hard window ends at the last row the model learned, "
    "so that row is always inside it"
)
_REFUSED_FOR_A_REASON = {("closed", "left"): _CLOSED_OUT, ("closed", "none"): _CLOSED_OUT}


def word_reason(who: str, key: str, got: str) -> str | None:
    """The refusal of ``got`` for ``key`` where it has a reason of its own,
    as the Rust side words it; ``None`` for any other word."""
    why = _REFUSED_FOR_A_REASON.get((key, got))
    if why is None:
        return None
    return (
        f'{who}: {key} must be "right" or "both", but it is {quoted(got)}, {why}. '
        "Use one of those words."
    )


def words_refusal(who: str, key: str, got: str, words: Sequence[str], hint: Any = None) -> str:
    """The one refusal of a word outside the words a parameter takes
    (task 244, P-4), in the shape every message takes:
    ``spec "m": <key> must be "a", "b" or "c", but it is "x". Use one of
    those words.``, the shape the Rust side gives a spec dict and a TOML
    file too (``rheon_polars::words_body``). A parameter that also takes
    something other than a word (``hint``, its annotation) names that
    first: ``an int or "auto"``."""
    others = [a for a in typing.get_args(hint) if a in (int, float)]
    kinds = [{int: "an int", float: "a number"}[a] for a in others]
    taken = _listed(kinds + [quoted(w) for w in words])
    # A word renamed before 1.0 is told its new name, as the Rust side
    # tells it (`rheon_polars::RENAMED_VALUES`).
    new = _RENAMED_WORDS.get(got)
    if new is not None and new in words:
        return (
            f"{who}: {key} must be {taken}, but it is {quoted(got)}, the old name of "
            f"{quoted(new)}. Use {quoted(new)}."
        )
    if kinds:
        remedy = "Use one of those."
    elif len(words) == 1:
        remedy = f"Use {quoted(words[0])}."
    else:
        remedy = "Use one of those words."
    return f"{who}: {key} must be {taken}, but it is {quoted(got)}. {remedy}"


def refusal(who: str, problems: Sequence[Exception]) -> Exception:
    """Every problem a builder's check found, as one exception to raise,
    in the shape the Rust side gives a spec's (``render_refusal``): one
    problem is its own message, and several are listed one to a line under
    ``spec "m": N problems.``, the spec named once. A ``TypeError`` if any
    problem is one, since a value of the wrong kind is the first to fix,
    and a ``ValueError`` otherwise."""
    prefix = f"{who}: "
    lines: list[str] = []
    for p in problems:
        line = str(p).removeprefix(prefix)
        if line not in lines:
            lines.append(line)
    if len(lines) == 1:
        return problems[0]
    kind = TypeError if any(isinstance(p, TypeError) for p in problems) else ValueError
    listed = "".join(f"\n- {line}" for line in lines)
    return kind(f"{prefix}{len(lines)} problems.{listed}")


# The parameters where ``inf`` means something: no decay, no ceiling, a
# pinned coefficient, no clip, least squares (``huber_delta``), a step nothing
# caps (``pa``'s ``c``), the argmin (``average_eta``). Rust parses these as
# ``Num`` and ``validate`` takes them at ``inf``; everywhere else ``validate``
# says ``finite``, and an infinity is refused here by name first, because
# once it is inside the model's tagged union serde can only say `expected
# f64`. The table was the fields whose Rust *type* admits ``inf``, which named
# ``ridge`` and ``q``, both refused by ``validate``, and missed six that mean
# something (review 2026-09-12, S27). Keyed by builder, since one name can be
# a limit for one builder and no setting for another; ``"*"`` is the shared
# parameters. tests/test_error_messages.py checks this table against the
# Rust side.
#: Where ``inf`` meant something until task 120 (2026-09-28), and the Rust
#: side now refuses it with a message that names what to write instead:
#: ``half_life = "inf"`` or a finite cap, and ``"reset"``. The builder passes
#: these to it rather than say only "must be finite". ``min_weight`` joined
#: them in task 278 (the user, 2026-10-25): a floor at ``inf`` withheld every
#: row for good, and the Rust side's refusal says why.
_INF_REFUSED_BY_RUST = frozenset({"gap_cap", "session_gap", "min_weight"})

#: ``holt``'s keys written only when given, as the Rust spec skips them
#: when absent: the trend switch and the seasonal forms' settings.
_HOLT_OPTIONAL = frozenset(
    {
        "trend",
        "forecast_spans",
        "seasonal",
        "seasonal_periods",
        "period",
        "seasonal_half_life",
        "damping_half_life",
        "start",
        "initial_level",
        "initial_trend",
        "initial_seasonal",
        "max_state_bytes",
    }
)

_INF_OK: dict[str, frozenset[str]] = {
    "*": frozenset(
        {
            "half_life",
            "average_eta",
            # The selection score's memory at `inf` forgets nothing.
            "selection_half_life",
            # The noise gate at `inf` is off: no ratio is above it.
            "max_error_inflation",
            # A window budget at `inf` is no bound (`{"thin": inf}`).
            "window_budget",
            # Page-Hinkley's `cap` takes `inf` for the uncapped form; every
            # other key of `drift_options` is checked finite individually.
            "drift_options",
            # A solve cadence at `inf` never comes due: the sums are
            # collected and nothing is solved (task 278).
            "solve_every",
            # A diagnostic's memory at `inf` is the run-once form (task 221).
            "calibration_half_life",
            "breaks_half_life",
            "robust_se_half_life",
            "specification_half_life",
            "tails_half_life",
            "influence_half_life",
            "feature_health_half_life",
        }
    ),
    "ewridge": frozenset({"long_half_life", "coef_min", "coef_max"}),
    # No score is below -inf: the anomaly filter that skips nothing.
    "amrules": frozenset({"anomaly_threshold"}),
    "lasso": frozenset({"select_half_life"}),
    "kalman": frozenset({"coef_half_life", "revert_half_life"}),
    # A refit budget at `inf` is no bound (task 277).
    "huber": frozenset({"huber_delta", "huber_scale_half_life", "refit_budget"}),
    "sgd": frozenset(
        {
            "clip_gradient",
            "coef_min",
            "coef_max",
            "huber_delta",
            "huber_scale_half_life",
            "refit_budget",
            # No target is far enough to be held.
            "eps_outlier_threshold",
            # No row of the start is far: it is their mean.
            "start_outlier_threshold",
        }
    ),
    "quantile": frozenset({"refit_budget"}),
    "pa": frozenset({"c", "coef_min", "coef_max", "eps_outlier_threshold"}),
    "ftrl": frozenset({"max_step"}),
    "holt": frozenset({"trend_half_life", "seasonal_half_life", "damping_half_life"}),
    # No cap on a row's step; no bound on the refit buffers.
    "glm": frozenset({"max_step", "refit_budget", "max_se"}),
    # The serving gate at `inf` is off: every fit the start installed is served.
    "multinomial": frozenset({"max_se"}),
    # No limit on the standard error at which a threshold's level is placed.
    "ordinal": frozenset({"max_se"}),
    # No bound on the refit buffers.
    "expectile": frozenset({"refit_budget"}),
    # No bound on the bins' memory (docs/PLAN.md task 131).
    "marginal": frozenset({"bin_budget", "bin_huber_delta", "refit_budget"}),
    # A cadence on the clock at `inf` never comes due by the clock: its count
    # alone fires it (task 538).
    "kmeans": frozenset({"update_every", "split_merge_every"}),
    "corrchange": frozenset({"permute_every"}),
    "krls": frozenset({"scale_drift_factor"}),
    # No run is kept for its place: `prune_below` alone drops. No value of the
    # first rows is left out of the prior.
    "bocpd": frozenset({"max_break_date_error", "warm_outlier_threshold"}),
}


#: The model keys the Rust spec skips when they are absent
#: (``skip_serializing_if`` in ``crates/rheon-polars/src/spec.rs``): a key
#: written as null there would move every spec's bytes and cost a schema
#: bump. A builder writes each of these only when it is given, so the bank
#: reports back the dict it made: a ``None`` the bank never writes made
#: ``ModelBank([s]).specs[0] != s`` for every ``marginal`` (review
#: 2026-10-05, the TB5 leg). ``holt``'s ``trend`` is written only when off,
#: and its seasonal forms' settings only when given.
_SKIPPED_WHEN_ABSENT: dict[str, frozenset[str]] = {
    "dist_fit": frozenset({"family", "quantiles", "es_levels", "floc", "resolution"}),
    "*": frozenset(
        {
            "label_clock",
            "group_idle",
            "group_close_on",
            "max_held_rows",
            "held_overflow",
            "drift_kind",
            "drift_options",
            "emit_target_weight",
            "outlier_threshold",
            "outlier_features",
            "metric_quantiles",
            "conformal_symmetric",
            "emit_conformal_p",
            "conformal_p_window_rows",
            "conformal_p_window_size",
            "horizon_span",
            "robust_se_span",
            "hac_kernel",
            "error_inflation_form",
            "selection_half_life",
            "feature_ks_window_size",
            "feature_ks_recent_span",
            "max_state_bytes",
        }
    ),
    "holt": _HOLT_OPTIONAL,
    "hawkes": frozenset(
        {"kernel_half_lives", "window_events", "window_size", "closed", "max_state_bytes"}
    ),
    "garch": frozenset(
        {
            "vol",
            "dist",
            "truncation",
            "variance_targeting",
            "warm_rows",
            "warm_span",
            "forecast_rows",
            "max_forecast_work",
            "max_state_bytes",
        }
    ),
    "ewridge": frozenset(
        {
            "ridge_factor",
            "gram_threads",
            "constraints",
            "evidence",
            "evidence_prior",
            "coef_min",
            "coef_max",
            "coef_sum",
            "prior_from",
            "prior_weight",
            "prior_include_intercept",
        }
    ),
    "rcov": frozenset({"spot_bandwidth", "spot_kind"}),
    "rls": frozenset({"constraints"}),
    "lasso": frozenset({"positive"}),
    "pa": frozenset({"average", "eps_outlier_threshold"}),
    "ftrl": frozenset({"max_step"}),
    "ar": frozenset({"ridge", "max_state_bytes", "select", "spacing"}),
    "vector_ar": frozenset(
        {
            "ridge",
            "max_state_bytes",
            "select",
            "causality",
            "causality_kind",
            "solve_every",
            "max_rows_between_solves",
        }
    ),
    "sarima": frozenset({"seasonal_order", "spacing", "params"}),
    "dynamic_factor": frozenset({"factor_order", "smooth_lag", "params"}),
    "gmm": frozenset({"reg_covar", "delta_bic", "n_init", "seed", "max_iter", "tol"}),
    "pca": frozenset({"n_components", "learning_rate", "max_state_bytes"}),
    "tdigest": frozenset({"compression", "max_state_bytes"}),
    "ddsketch": frozenset(
        {"relative_accuracy", "window_rows", "window_size", "closed", "max_state_bytes"}
    ),
    "isotonic": frozenset(
        {
            "increasing",
            "y_min",
            "y_max",
            "out_of_bounds",
            "window_rows",
            "window_size",
            "closed",
            "max_state_bytes",
        }
    ),
    "krls": frozenset(
        {
            "kernel",
            "gamma",
            "scale_precision",
            "scale_drift_factor",
            "degree",
            "coef0",
            "ridge",
            "max_atoms",
            "ald_threshold",
            "window_rows",
            "window_size",
            "closed",
            "emit_n_atoms",
            "max_state_bytes",
        }
    ),
    "dependence": frozenset(
        {
            "measures",
            "bins",
            "target_bins",
            "bin_rule",
            "bin_warm_rows",
            "bin_warm_span",
            "bin_edges",
            "target_bin_edges",
            "window_rows",
            "window_size",
            "closed",
            "rank_every",
            "rank_every_rows",
            "max_state_bytes",
        }
    ),
    "expectile": frozenset(
        {
            "ridge",
            "refit_rows",
            "refit_span",
            "window_rows",
            "window_size",
            "closed",
            "max_state_bytes",
            "refit_budget",
            "solve_every",
            "max_rows_between_solves",
            "standardize",
        }
    ),
    "huber": frozenset(
        {
            "ridge_factor",
            "huber_scale",
            "huber_scale_half_life",
            "feature_sets",
            "ridge_scale",
            "emit_huber_scale",
            "huber_refit_rows",
            "huber_refit_span",
            "max_state_bytes",
            "refit_budget",
            "norm",
        }
    ),
    "sgd": frozenset(
        {
            "huber_scale",
            "huber_scale_half_life",
            "huber_refit_rows",
            "huber_refit_span",
            "max_state_bytes",
            "refit_budget",
            "l1",
            "average",
            "invariant",
            "eps_outlier_threshold",
            "start_outlier_threshold",
        }
    ),
    "quantile": frozenset(
        {
            "ridge_factor",
            "quantile_refit_rows",
            "quantile_refit_span",
            "max_state_bytes",
            "refit_budget",
        }
    ),
    "ew_cov": frozenset({"gram_threads", "shrinkage", "shrinkage_target"}),
    "marginal": frozenset(
        {
            "lags",
            "serial_rule",
            "cross_lags",
            "bins",
            "bin_rule",
            "bin_warm_rows",
            "bin_edges",
            "bin_budget",
            "bin_stat",
            "bin_huber_delta",
            "bin_refit_rows",
            "refit_budget",
            "shards",
            "window_lags",
            "feature_moments",
            "bin_warm_span",
            "bin_refit_span",
        }
    ),
    "audit": frozenset(
        {
            "pairs",
            "distinct_cap",
            "distinct_precision",
            "distinct_window_rows",
            "distinct_window_size",
            "closed",
            "max_state_bytes",
        }
    ),
    "kalman": frozenset(
        {
            "covariance_form",
            "forecast_spans",
            "smooth_lag",
            "smooth_span",
            "emit_smoothed_se",
            "max_state_bytes",
            "family",
            "link",
            "var_power",
            "dispersion",
            "filter",
            "ukf_rule",
            "ukf_alpha",
            "ukf_beta",
            "ukf_kappa",
            "ukf_noise",
            "coef_prior",
            "emit_loglik",
            "emit_mahal",
        }
    ),
    "glm": frozenset(
        {
            "refit_span",
            "max_state_bytes",
            "standardize",
            "solve_every",
            "max_rows_between_solves",
            "max_se",
            "se_gate",
            "dispersion_confidence",
            "emit_se_eta",
            "offset",
            "exposure",
            "alpha",
        }
    ),
    "kmeans": frozenset(
        {
            "warm_span",
            "update_every",
            "split_merge_every",
            "centers",
            "learn",
            "emit_distances",
            "emit_inertia",
            "emit_radius",
        }
    ),
    "ew_class": frozenset(
        {
            "priors",
            "reg_param",
            "var_smoothing",
            "shrinkage",
            "shrinkage_target",
            "likelihood",
            "alpha",
            "binarize",
            "norm",
            "n_categories",
        }
    ),
    "hmm": frozenset(
        {
            "warm_span",
            "smooth_lag",
            "smooth_span",
            "max_state_bytes",
            "params",
            "means_weight",
            "covariance_prior",
            "covariance_weight",
            "init_metric",
            "order",
            "switching_trend",
            "switching_exog",
            "switching_ar",
            "switching_variance",
            "coefs",
            "variances",
        }
    ),
    "bocpd": frozenset(
        {
            "prior_level",
            "warm_span",
            "hazard_rows",
            "hazard_kind",
            "hazard_k",
            "hazard_p",
            "obs_var",
            "max_state_bytes",
            "max_break_date_error",
            "warm_outlier_threshold",
        }
    ),
    "corrchange": frozenset(
        {"permute_every", "window_size", "monitor_span", "max_state_bytes", "emit_n_flagged"}
    ),
    "realized": frozenset(
        {
            "window_rows",
            "window_size",
            "closed",
            "lm_window_rows",
            "lm_alpha",
            "max_state_bytes",
        }
    ),
    "power_variation": frozenset({"window_rows", "window_size", "closed", "max_state_bytes"}),
    "bandit": frozenset(
        {"policy", "alpha", "confidence", "epsilon", "ridge", "seed", "max_state_bytes"}
    ),
    "half_space_trees": frozenset(
        {"n_trees", "height", "window_rows", "window_size", "limits", "seed", "max_state_bytes"}
    ),
    "random_cut_forest": frozenset(
        {"n_trees", "tree_size", "shingle_size", "seed", "max_state_bytes"}
    ),
}
