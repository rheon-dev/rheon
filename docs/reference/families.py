"""API reference families placing every public object once.

Each module page (``rheon.html``, ``spec.html``, ``eval.html``, and the rest)
keeps its module URL and docstring while grouping its objects by family, with
each object linking to its own page generated under ``api/`` by ``conf.py``.
Every module page also emits legacy HTML anchors (such as
``spec.html#rheon.spec.ewridge``) beside each entry so external README and
guide links remain valid (verified by ``tests/test_reference_pages.py``).
``conf.py`` fails the Sphinx build if any public object is missing or placed
more than once.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Family:
    """One family of the reference: its slug (the ``.. entries::`` argument),
    the module page that lists it, and its objects by dotted name. A class in
    ``paged`` gets a page for each public method and property, linked from
    its own page; any other class is documented whole on one page."""

    slug: str
    page: str
    entries: tuple[str, ...]
    paged: frozenset[str] = field(default_factory=frozenset)


_PO = "rheon"
_RP = "rheon.polars"
_SPEC = "rheon.spec"
_FRAME = "rheon.polars._frame"

FAMILIES: tuple[Family, ...] = (
    Family(
        "bank",
        "rheon",
        (
            f"{_RP}.ModelBank",
            f"{_RP}.fit_predict",
            f"{_RP}.predict",
            f"{_RP}.unnest",
            f"{_PO}.target",
            f"{_PO}.Target",
            f"{_PO}.FormulaTarget",
            f"{_PO}.BracketTarget",
            f"{_PO}.ArrowStruct",
            f"{_PO}.thread_pool_size",
            f"{_PO}.native_version",
            f"{_PO}.schema_version",
        ),
        paged=frozenset({f"{_RP}.ModelBank"}),
    ),
    Family(
        "errors",
        "rheon",
        (
            f"{_PO}.ColumnNotFoundError",
            f"{_PO}.OutputColumnNotFoundError",
            f"{_PO}.WrongTypeError",
            f"{_PO}.RefusedValueError",
        ),
    ),
    Family(
        "warnings",
        "rheon",
        (
            f"{_PO}.RheonWarning",
            f"{_PO}.ReadinessWarning",
            f"{_RP}.OrderNotGuaranteedWarning",
            f"{_RP}.ConsumedSourceWarning",
            f"{_PO}.RheonDeprecationWarning",
            f"{_PO}.UnstableWarning",
        ),
    ),
    Family(
        "namespaces",
        "namespaces",
        (f"{_FRAME}.LazyFrameRheonNamespace", f"{_FRAME}.DataFrameRheonNamespace"),
        paged=frozenset({f"{_FRAME}.LazyFrameRheonNamespace", f"{_FRAME}.DataFrameRheonNamespace"}),
    ),
    Family(
        "regression",
        "spec",
        tuple(
            f"{_SPEC}.{m}"
            for m in (
                "ewridge",
                "rls",
                "lasso",
                "kalman",
                "huber",
                "quantile",
                "expectile",
                "sgd",
                "pa",
                "ftrl",
                "fm",
                "glm",
                "tobit",
                "isotonic",
            )
        ),
    ),
    Family(
        "forecasting-trees",
        "spec",
        tuple(
            f"{_SPEC}.{m}"
            for m in (
                "holt",
                "ar",
                "sarima",
                "vector_ar",
                "krls",
                "hoeffding_tree_regressor",
                "amf_regressor",
                "hat_regressor",
                "sgt_regressor",
                "amrules",
                "arf_regressor",
                "dynamic_factor",
                "knn_regressor",
                "online_bagging_regressor",
                "online_bagging",
            )
        ),
    ),
    Family(
        "covariance-moments",
        "spec",
        tuple(
            f"{_SPEC}.{m}"
            for m in (
                "ew_cov",
                "pca",
                "ewm_moments",
                "marginal",
                "deco",
                "rcov",
                "audit",
                "spectral",
                "dependence",
            )
        ),
    ),
    Family(
        "volatility-distributions",
        "spec",
        tuple(
            f"{_SPEC}.{m}"
            for m in (
                "garch",
                "dcc",
                "realized",
                "power_variation",
                "dist_fit",
                "tdigest",
                "ddsketch",
            )
        ),
    ),
    Family(
        "clustering-classification",
        "spec",
        tuple(
            f"{_SPEC}.{m}"
            for m in (
                "kmeans",
                "gmm",
                "micro",
                "ew_class",
                "hoeffding_tree_classifier",
                "amf_classifier",
                "hat_classifier",
                "sgt_classifier",
                "arf_classifier",
                "knn_classifier",
                "multinomial",
                "ordinal",
                "online_bagging_classifier",
                "online_boosting_classifier",
                "online_boosting",
            )
        ),
    ),
    Family(
        "sequential-regimes",
        "spec",
        tuple(f"{_SPEC}.{m}" for m in ("seqtest", "corrchange", "bocpd", "hmm", "hawkes")),
    ),
    Family(
        "bandits-anomaly",
        "spec",
        tuple(f"{_SPEC}.{m}" for m in ("bandit", "half_space_trees", "random_cut_forest")),
    ),
    Family(
        "fields",
        "spec",
        tuple(
            f"{_SPEC}.{m}" for m in ("output_fields", "output_index", "coef_fields", "coef_index")
        ),
    ),
    Family("json", "spec", (f"{_SPEC}.to_json",)),
    Family(
        "stream",
        "stream",
        tuple(
            f"{_RP}.stream.{m}"
            for m in ("with_windows", "embargo", "refresh_time", "merge", "bars")
        ),
    ),
    Family(
        "stream-checkpoint",
        "stream",
        tuple(f"{_RP}.stream.{m}" for m in ("save_checkpoint", "load_checkpoint")),
    ),
    Family(
        "ops",
        "ops",
        tuple(
            f"{_RP}.ops.{m}"
            for m in (
                "ewm_mean",
                "ewm_sum",
                "ewm_var",
                "ewm_std",
                "ewm_moments",
                "ewm_quantile",
                "ewm_profile",
                "ewm_rate",
                "rolling_max",
                "rolling_min",
                "rolling_quantile",
                "rolling_rank",
                "increment",
                "cross_mean",
                "cross_std",
                "cross_rank",
                "cross_quantile",
                "cross_ref",
                "cross_min",
                "cross_max",
                "tick_sign",
                "run_length",
                "clock_lag",
                "clock_drift",
                "clock_step",
            )
        ),
    ),
    Family("ops-solve", "ops", (f"{_RP}.ops.invert", f"{_RP}.ops.unknown", f"{_RP}.ops.norm_cdf")),
    Family(
        "ops-seasonal",
        "ops",
        tuple(f"{_RP}.ops.{m}" for m in ("fourier", "calendar_fourier", "stl", "mstl")),
    ),
    Family(
        "ops-calendar",
        "ops",
        (f"{_RP}.ops.active_time", f"{_RP}.ops.in_periods"),
    ),
    Family(
        "ops-basis",
        "ops",
        tuple(f"{_RP}.ops.{m}" for m in ("bspline", "natural_spline", "hinge", "interactions")),
    ),
    Family(
        "eval-scores",
        "eval",
        tuple(
            f"{_RP}.eval.{m}"
            for m in (
                "unpack",
                "metrics",
                "window_metrics",
                "interval_metrics",
                "classification_metrics",
                "reliability_bins",
                "sums",
                "merge_sums",
                "from_sums",
            )
        ),
    ),
    Family(
        "eval-compare",
        "eval",
        tuple(
            f"{_RP}.eval.{m}"
            for m in (
                "compare_specs",
                "grid_search",
                "diebold_mariano",
                "clark_west",
                "giacomini_white",
                "seqtest",
                "mean_seqtest",
            )
        ),
    ),
    Family(
        "gram-pool",
        "gram",
        tuple(f"{_PO}.gram.{m}" for m in ("Gram", "merge", "from_row", "subset", "correlation")),
    ),
    Family(
        "gram-solve",
        "gram",
        tuple(
            f"{_PO}.gram.{m}"
            for m in (
                "solve",
                "lasso_path",
                "lars_path",
                "lars_paths",
                "solve_subsets",
                "coef_stats",
                "vif",
                "condition",
            )
        ),
    ),
    Family(
        "corr-matrix",
        "corr",
        tuple(f"{_PO}.corr.{m}" for m in ("nearest", "shrink", "to_z", "from_z", "fisher_se")),
    ),
    Family(
        "corr-structure",
        "corr",
        tuple(
            f"{_PO}.corr.{m}"
            for m in (
                "equicorr",
                "equicorr_row",
                "equicorr_loglik",
                "absorption",
                "absorption_shift",
                "spectral",
                "from_spectral",
                "block_means",
                "from_blocks",
            )
        ),
    ),
    Family(
        "corr-noise",
        "corr",
        tuple(
            f"{_PO}.corr.{m}"
            for m in ("mp_edge", "mp_density", "signal_share", "loss", "epps_invert")
        ),
    ),
    Family("sim", "sim", (f"{_RP}.sim.regimes",)),
)

#: The module pages, in the reader's order, each the old address of the
#: objects its families list.
PAGES: tuple[str, ...] = (
    "rheon",
    "spec",
    "namespaces",
    "stream",
    "ops",
    "eval",
    "gram",
    "corr",
    "sim",
)


def title(name: str) -> str:
    """An entry's page title: its dotted name as a reader calls it, with the
    private module of the frame namespaces read as the namespace."""
    for cls, spelled in (
        ("LazyFrameRheonNamespace", "LazyFrame.rheon"),
        ("DataFrameRheonNamespace", "DataFrame.rheon"),
    ):
        if name.startswith(f"{_FRAME}.{cls}"):
            return spelled + name[len(f"{_FRAME}.{cls}") :]
    return name


def page_name(name: str, kind: str) -> str:
    """The file an entry's page is written to, which is its URL. Two names
    that differ only in case, such as ``rheon.Target`` and
    ``rheon.target``, would be one file on macOS and Windows, so a
    class whose name has a twin of another case takes ``-class`` after it."""
    lowered = [n.lower() for f in FAMILIES for n in f.entries]
    if kind == "class" and lowered.count(name.lower()) > 1:
        return f"{name}-class"
    return name


def family(slug: str) -> Family:
    for f in FAMILIES:
        if f.slug == slug:
            return f
    raise KeyError(slug)
