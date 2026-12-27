"""Every model is wired through every layer, or a test here names the layer.

docs/EXTENDING.md lists the places a new model touches. Most of them have a
check that fails when one is skipped -- the compiler for the Rust match arms,
the API snapshot for the Python surface -- but the per-model sweeps in this
directory are plain lists, and a model left out of a list is simply never
swept. The registry is ``ModelKind::KINDS`` on the Rust side (held to the
enum by a unit test); these tests hold the builders, the sweeps, the README,
the release comparison's workload and ``_spec.UNSUPERVISED`` to it.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import typing
from pathlib import Path

import polars as pl

import test_api_surface
import test_budgets_memory
import test_edge_cases
import test_golden_pipeline
import test_kwargs_typing
import test_portability
import test_semantics_all_models
from kinds import CLASSIFIERS
from rheon import _rheon as _native
from rheon import _spec
from rheon import polars as rp

TIER = "essential"

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
CORE_GOLDEN = ROOT / "crates" / "rheon-core" / "tests" / "golden.rs"

#: Builder -> the least it needs beyond targets/features/half-life to be
#: constructible; ``None`` drops that argument. A new builder goes here first,
#: and then wherever the tests below say.
MINIMAL: dict[str, dict[str, object]] = {
    "ewridge": {},
    "rls": {},
    "lasso": {"penalties": [0.1, 0.0]},
    "kalman": {"coef_half_life": 50.0},
    "huber": {},
    "quantile": {"quantile": 0.5},
    "ftrl": {},
    "ew_cov": {"targets": None, "features": ["x0", "x1"]},
    "sgd": {"learning_rate": 0.01},
    "fm": {"n_factors": 3},
    "tobit": {},
    "pa": {},
    "glm": {},
    "expectile": {"expectile": 0.8},
    "holt": {"features": None},
    "kmeans": {"targets": None, "features": ["x0", "x1"], "n_clusters": 2},
    "gmm": {"targets": None, "features": ["x0", "x1"], "n_components": 2},
    "micro": {"targets": None, "features": ["x0", "x1"], "eps": 0.3},
    "ew_class": {"targets": None, "label": "y", "classes": ["a", "b"], "precision_prior": 1.0},
    "seqtest": {"features": None, "half_life": None},
    "marginal": {},
    "deco": {"targets": None, "features": ["x0", "x1"]},
    "corrchange": {
        "targets": None,
        "features": ["x0", "x1"],
        "half_life": None,
        "window_rows": 20,
    },
    "bocpd": {"targets": None, "features": ["x0", "x1"], "half_life": None},
    "hmm": {
        "targets": None,
        "features": ["x0", "x1"],
        "n_components": 2,
        "precision_prior": 0.1,
    },
    "rcov": {
        "targets": None,
        "features": ["x0", "x1"],
        "half_life": None,
        "group": "g",
        "group_close": "monotone",
        "block_rows": 100,
    },
    "audit": {"targets": None, "features": None, "half_life": None, "columns": ["x0", "x1"]},
    "hawkes": {"features": None, "kernel_decays": [1.0, 5.0]},
    # Undecayed: a half-life of the sweeps' length never identifies a GARCH
    # fit, which withholds `not_identified` for good below about 100 rows.
    "garch": {"features": None, "half_life": None, "warm_rows": 50, "forecast_rows": [5]},
    "dist_fit": {"features": None},
    # The parameters given and no margins: these frames hold no correlation
    # dynamics or variance process for a start to identify, and a learned
    # start would withhold every row (`not_identified`).
    "dcc": {
        "features": None,
        "targets": ["y", "x0"],
        "margins": "none",
        "alpha": 0.05,
        "beta": 0.9,
        "warm_rows": 50,
    },
    "realized": {"features": None, "lm_window_rows": 30},
    "pca": {"targets": None, "features": ["x0", "y"], "n_components": 1},
    "power_variation": {
        "features": None,
        "terms": {"rv": {"powers": [2]}, "lrv": {"kernel": "parzen", "bandwidth": 3}},
    },
    # Its decayed form, under the half-life every sweep gives.
    "tdigest": {"features": None, "quantiles": [0.05, 0.25, 0.95]},
    # Its decayed form, under the half-life every sweep gives.
    "ddsketch": {"features": None, "quantiles": [0.05, 0.25, 0.95]},
    "ewm_moments": {"targets": None, "terms": {"var": {"x0": 2}}},
    "ar": {"lags": 2},
    "spectral": {"features": None, "periods": [8.0, 3.0]},
    # One feature, the score it is monotone in.
    "isotonic": {"features": ["x0"]},
    "krls": {},
    "vector_ar": {"lags": 1},
    "dependence": {"bins": 6, "bin_warm_rows": 12},
    "hoeffding_tree_classifier": {
        "targets": None,
        "half_life": None,
        "label": "y",
        "classes": ["a", "b"],
    },
    "hoeffding_tree_regressor": {"half_life": None},
    "amf_classifier": {
        "targets": None,
        "half_life": None,
        "label": "y",
        "classes": ["a", "b"],
    },
    "amf_regressor": {"half_life": None},
    "hat_classifier": {
        "targets": None,
        "half_life": None,
        "label": "y",
        "classes": ["a", "b"],
    },
    "hat_regressor": {"half_life": None},
    "sgt_classifier": {
        "targets": None,
        "half_life": None,
        "label": "y",
        "classes": ["a", "b"],
    },
    "sgt_regressor": {"half_life": None},
    "amrules": {"half_life": None},
    "arf_classifier": {
        "targets": None,
        "half_life": None,
        "label": "y",
        "classes": ["a", "b"],
    },
    "arf_regressor": {"half_life": None},
    # A tree base: it decays nothing and takes no setting of its own.
    "online_bagging_classifier": {
        "targets": None,
        "half_life": None,
        "label": "y",
        "classes": ["a", "b"],
        "base": {"type": "hoeffding_tree_classifier"},
        "n_models": 3,
    },
    "online_bagging_regressor": {
        "half_life": None,
        "base": {"type": "hoeffding_tree_regressor"},
        "n_models": 3,
    },
    "online_boosting_classifier": {
        "targets": None,
        "half_life": None,
        "label": "y",
        "classes": ["a", "b"],
        "base": {"type": "hoeffding_tree_classifier"},
        "n_models": 3,
    },
    # A window is required: it bounds the rows searched.
    "knn_regressor": {"window_rows": 50},
    "knn_classifier": {
        "targets": None,
        "label": "y",
        "classes": ["a", "b"],
        "window_rows": 50,
    },
    "multinomial": {"targets": None, "label": "y", "classes": ["a", "b"]},
    "ordinal": {"targets": None, "label": "y", "classes": ["a", "b"]},
    "bandit": {
        "targets": None,
        "features": ["x0"],
        "arm": "arm",
        "arms": ["a", "b"],
        "reward": "y",
    },
    "half_space_trees": {"targets": None, "half_life": None},
    "random_cut_forest": {"targets": None, "half_life": None},
    # No decay: its estimate weighs every row it has learned.
    "sarima": {"order": (1, 0, 0), "half_life": None},
    # No decay: its estimate weighs every row it has learned, as sarima's.
    "dynamic_factor": {
        "targets": ["y", "x0", "x1"],
        "features": None,
        "n_factors": 1,
        "half_life": None,
    },
}


def decays(kind: str) -> bool:
    """Whether ``kind`` takes a decay: the capability the sweeps that
    presume one read. A kind that decays nothing gives ``half_life=None`` in
    ``MINIMAL``, with its reason beside that entry (``sarima``'s estimate
    weighs every row it has learned)."""
    return MINIMAL[kind].get("half_life", 1.0) is not None


#: The sweeps fit a numeric target, so the models that predict none --
#: ``ew_cov`` (moments), ``kmeans`` and ``micro`` (assignments, no target),
#: ``ew_class`` (a label), ``seqtest`` (evidence), ``marginal`` (pairwise
#: moments, read from the state), ``deco`` (an equicorrelation), ``rcov``
#: (a block's realised covariance, read at the group's close), ``hmm`` (a
#: hidden state), ``corrchange`` (a test statistic), ``bocpd`` (a posterior
#: over run lengths), ``audit`` (counts, read from the state), ``hawkes`` (an
#: intensity of events, not a target's value), ``garch`` (a target's
#: variance, not its value), ``dcc`` (the targets' correlations), ``realized``
#: and ``power_variation`` (measures of a target's variation, not its value),
#: ``pca`` (components, no target), ``tdigest`` and ``ddsketch`` (a target's
#: quantiles, read from the rows before it), ``ewm_moments`` (moments of
#: the columns), ``spectral`` (a target's power at chosen periods) and
#: ``gmm`` (a mixture's components, no target) -- sit them out. So does
#: ``dynamic_factor``, which predicts its targets' values but only as a
#: panel of two or more series sharing factors, with no features: the
#: sweeps' one target on two features is no panel. Its own file holds it
#: to the same contracts (out-of-sample, chunks, a save mid-stream).
REGRESSIONS = frozenset(MINIMAL) - {
    "ew_cov",
    "kmeans",
    "micro",
    "ew_class",
    "hoeffding_tree_classifier",
    "amf_classifier",
    "hat_classifier",
    "sgt_classifier",
    "arf_classifier",
    "online_bagging_classifier",
    "online_boosting_classifier",
    "knn_classifier",
    "multinomial",
    "ordinal",
    "seqtest",
    "marginal",
    "deco",
    "rcov",
    "hmm",
    "corrchange",
    "bocpd",
    "audit",
    "hawkes",
    "garch",
    "dist_fit",
    "dcc",
    "realized",
    "pca",
    "power_variation",
    "tdigest",
    "ddsketch",
    "ewm_moments",
    "spectral",
    "dependence",
    "bandit",
    "half_space_trees",
    "random_cut_forest",
    "gmm",
    "dynamic_factor",
}


def _build(name: str) -> dict:
    kw: dict[str, object] = {"targets": ["y"], "features": ["x0"], "half_life": 50.0}
    kw.update(MINIMAL[name])
    return getattr(rp.spec, name)("m", **{k: v for k, v in kw.items() if v is not None})


#: Every switch a spec's output can grow by, offered to each kind in turn by
#: :func:`fullest`: the grids first, so ``emit_selected`` and
#: ``emit_averaged`` find one to choose across, then every ``emit_*`` of the
#: common parameters, then the intervals and the quantiles.
_GROWTH: list[dict[str, object]] = [
    {"ridge": [1e-6, 0.5]},
    {"feature_sets": {"a": ["x0"], "b": ["x0", "x1"]}},
    {
        "stats": ["mean", "var", "std", "cov", "corr", "partial_corr", "mahal", "lag_corr"],
        "precision_prior": 1e-6,
        "lags": [1, 3],
    },
    {"mahal_quantiles": [0.5, 0.99]},
    {"pca": 2},
    {"lags": [1, 2]},
    {"bins": 4},
    *(
        {name: True}
        for name in (
            "emit_error_inflation",
            "emit_se_coef",
            "emit_clocks",
            "emit_target_weight",
            "emit_sigma",
            "emit_zscore",
            "emit_selected",
            "emit_averaged",
            "emit_metrics",
            "emit_autocorr",
            "emit_drift",
            "emit_calibration",
            "emit_breaks",
            "emit_robust_se",
            "emit_specification",
            "emit_tails",
            "emit_influence",
            "emit_feature_health",
        )
    ),
    {"conformal": 0.9},
    {"resid_quantiles": [0.05, 0.95]},
]


def fullest(name: str) -> dict:
    """Kind ``name`` at its fullest: two targets where it takes any, two
    features, a half-life grid where it decays, and every switch of
    ``_GROWTH`` a new bank of it takes. A switch is offered only where the
    builder has the keyword, and one the kind refuses (a ``ValueError``
    naming it, or a ``TypeError`` for a value of another type, as
    ``huber``'s scalar ``ridge``) is left out."""
    kw: dict[str, object] = {"targets": ["y", "z"], "features": ["x0", "x1"], "half_life": 50.0}
    kw.update(MINIMAL[name])
    kw = {k: v for k, v in kw.items() if v is not None}
    builder = getattr(rp.spec, name)
    takes = set(inspect.signature(builder).parameters) | set(
        inspect.signature(_spec._common).parameters
    )
    growth = ([{"half_life": [50.0, 200.0]}] if "half_life" in kw else []) + _GROWTH
    for more in growth:
        if any(k in MINIMAL[name] for k in more) or not set(more) <= takes:
            continue
        try:
            spec = builder("m", **{**kw, **more})
            rp.ModelBank([spec], threads=1)
        except (TypeError, ValueError):
            continue
        kw = {**kw, **more}
    return builder("m", **kw)


#: What ``rheon.spec`` exports besides builders.
#: The functions of `rheon.spec` that build no kind of their own: the field
#: helpers, and `online_bagging` and `online_boosting`, which wrap a finished
#: spec in a wrapper kind's spec.
HELPERS = {
    "output_fields",
    "coef_fields",
    "coef_index",
    "output_index",
    "to_json",
    "online_bagging",
    "online_boosting",
}


def _builders() -> set[str]:
    return set(rp.spec.__all__) - HELPERS


def test_minimal_names_every_builder():
    assert set(MINIMAL) == _builders()


def test_coef_index_and_coef_fields_agree_for_every_kind():
    """``coef_index`` refused three of the kinds with no ``coef`` by name and
    the others with whatever polars raises on an empty series (review
    2026-09-12, S26), then every one by name while ``coef_fields`` gave the
    empty frame. Both give the same layout now: the first instance's rows
    of ``coef_fields``, empty for a kind with no named coefficient."""
    for name in sorted(MINIMAL):
        spec = _build(name)
        index, fields = rp.spec.coef_index(spec), rp.spec.coef_fields(spec)
        assert index["position"].to_list() == list(range(index.height)), name
        first = (
            fields.filter(pl.col("field") == fields["field"].first()) if fields.height else fields
        )
        assert first.select(index.columns).equals(index), name


def test_a_feature_named_intercept_is_refused_exactly_where_coef_names_one():
    """Review 2026-11-23, SPEC-6: a feature named ``intercept`` is refused
    beside ``fit_intercept`` exactly by the kinds whose ``coef`` names a term
    ``intercept`` of its own (``ModelKind::names_its_intercept``); six kinds
    with none refused it."""
    checked = 0
    for name in sorted(MINIMAL):
        kw: dict[str, object] = {"targets": ["y"], "features": ["x0"], "half_life": 50.0}
        kw.update(MINIMAL[name])
        features = kw.get("features")
        if not isinstance(features, list) or "x0" not in features:
            continue
        kw = {k: v for k, v in kw.items() if v is not None}
        names_one = "intercept" in rp.spec.coef_index(getattr(rp.spec, name)("m", **kw))["term"]
        kw["features"] = ["intercept" if f == "x0" else f for f in features]
        try:
            rp.ModelBank([getattr(rp.spec, name)("m", **kw)])
            refused = False
        except ValueError as e:
            if 'features lists "intercept"' not in str(e):
                # A kind that names `x0` elsewhere too (`ewm_moments`' legs):
                # renamed here alone, it is refused for that, not tested.
                assert '"x0"' in str(e), (name, e)
                continue
            refused = True
        assert refused == names_one, name
        checked += 1
    assert checked >= 20, checked


def test_coef_every_is_taken_exactly_where_there_is_a_coef():
    """``coef_every`` schedules the ``coef`` field, so a kind whose output has
    none has nothing for it to do, and refuses it; the rule is held to the
    renderer of the fields rather than to a list (review 2026-09-12, S22)."""
    for name in sorted(MINIMAL):
        spec = _build(name)
        has_coef = any(f.startswith("coef") for f in rp.spec.output_fields(spec))
        kw: dict[str, object] = {"targets": ["y"], "features": ["x0"], "half_life": 50.0}
        kw.update(MINIMAL[name])
        kw = {k: v for k, v in kw.items() if v is not None}
        builder = getattr(rp.spec, name)
        if has_coef:
            builder("m", coef_every=5, **kw)
        else:
            try:
                builder("m", coef_every=5, **kw)
            except ValueError as e:
                assert "coef_every" in str(e), (name, str(e))
            else:
                raise AssertionError(f"{name} has no coef and took coef_every")


#: The per-model readings each builder takes, by the predicates on `Spec`
#: that decide them (docs/EXTENDING.md, "What a model reads for the
#: diagnostics"): `has_error_inflation`'s `max_error_inflation`,
#: `has_row_error_inflation`'s `emit_error_inflation` and `emit_influence`,
#: `has_se_coef`'s `emit_se_coef`, `has_robust_se`'s `emit_robust_se`, and
#: `has_support_coef`'s `support_coef` field. Each predicate is a list of
#: models that no match makes exhaustive, so a new model is refused all of
#: them until someone decides; a builder missing here fails the test below.
_LEAST_SQUARES = {
    "max_error_inflation",
    "emit_error_inflation",
    "emit_influence",
    "emit_se_coef",
    "emit_robust_se",
}
DIAGNOSTIC_READS: dict[str, set[str]] = {
    "ewridge": _LEAST_SQUARES | {"support_coef"},
    "rls": _LEAST_SQUARES,
    "kalman": _LEAST_SQUARES - {"emit_robust_se"},
    "lasso": {"max_error_inflation"},
    "huber": {"support_coef", "emit_robust_se"},
    "quantile": {"support_coef", "emit_robust_se"},
    # Its fits are ewridge's: their standard errors and their noise gate,
    # `sqrt(1 + edf / n_kish)` at the order it predicts from (no one row's
    # leverage: a row's design is partly the model's own lags).
    "ar": {"emit_se_coef", "max_error_inflation"},
    # statsmodels' standard errors of its least squares and the noise gate
    # over them.
    "vector_ar": {"emit_se_coef", "max_error_inflation"},
    # Its fit is a least-squares solve: the gate is its parameters a node
    # over the count of the node's events (PLAN 584 M16-8).
    "hawkes": {"max_error_inflation"},
    # Per-row leverage on the working response (`sqrt(1 + W(eta) rho q)`) and
    # stream-average `sqrt(1 + edf / n_kish)` in `summary()` (PLAN 693).
    "glm": {"max_error_inflation", "emit_error_inflation"},
    # Its noise gate, `sqrt(1 + max(q / (n_e - q - 1), u a'I^-1 a))` over the
    # exact rows' Kish count and its sums' information. Its information is of
    # Olsen's (gamma, theta), not of the reported (beta, sigma), and its
    # leverages are the refit's own: no reading of the least-squares
    # diagnostics applies (PLAN 812); `emit_error_inflation` writes the
    # gate's row form.
    "tobit": {"max_error_inflation", "emit_error_inflation"},
    **{
        name: set()
        for name in (
            "ftrl",
            "ew_cov",
            "sgd",
            "fm",
            "pa",
            "expectile",
            "holt",
            "kmeans",
            "gmm",
            "micro",
            "ew_class",
            "seqtest",
            "marginal",
            "deco",
            "corrchange",
            "bocpd",
            "hmm",
            "rcov",
            "audit",
            "garch",
            "dist_fit",
            "dcc",
            "realized",
            "pca",
            "power_variation",
            "tdigest",
            "ddsketch",
            "ewm_moments",
            "spectral",
            "isotonic",
            "krls",
            "dependence",
            "hoeffding_tree_classifier",
            "hoeffding_tree_regressor",
            "amf_classifier",
            "amf_regressor",
            "hat_classifier",
            "sgt_classifier",
            "hat_regressor",
            "sgt_regressor",
            "amrules",
            "dynamic_factor",
            "arf_classifier",
            "arf_regressor",
            "online_bagging_classifier",
            "online_bagging_regressor",
            "online_boosting_classifier",
            "knn_regressor",
            "knn_classifier",
            "multinomial",
            "ordinal",
            "bandit",
            "half_space_trees",
            "random_cut_forest",
            # Its regressors' coefficients are estimated with its lag
            # polynomials by recursive prediction error: no least-squares
            # leverage, and its information is kept in the coordinates it
            # steps in, not as the reported coefficients' covariance.
            "sarima",
        )
    },
}


def test_each_kind_takes_the_per_model_readings_its_predicates_say():
    """A new model is decided for each per-model reading of task 221 and the
    readiness statistics, not left refused by default (review round 6,
    F-12)."""
    switches = {
        "max_error_inflation": 2.0,
        "emit_error_inflation": True,
        "emit_influence": True,
        "emit_se_coef": True,
        "emit_robust_se": True,
    }
    for name in sorted(MINIMAL):
        assert name in DIAGNOSTIC_READS, f"{name}: add it to DIAGNOSTIC_READS"
        want = DIAGNOSTIC_READS[name]
        kw: dict[str, object] = {"targets": ["y"], "features": ["x0"], "half_life": 50.0}
        kw.update(MINIMAL[name])
        kw = {k: v for k, v in kw.items() if v is not None}
        builder = getattr(rp.spec, name)
        for switch, value in switches.items():
            try:
                rp.ModelBank([builder("m", **kw, **{switch: value})], threads=1)
            except ValueError:
                took = False
            else:
                took = True
            assert took == (switch in want), (name, switch, took)
        has_support = any(f.startswith("support_coef") for f in rp.spec.output_fields(_build(name)))
        assert has_support == ("support_coef" in want), (name, has_support)


def _float_leaves(hint: object) -> set[object]:
    leaves = {hint, *typing.get_args(hint)}
    for _ in range(2):
        leaves |= {a for h in list(leaves) for a in typing.get_args(h)}
    return leaves


def test_every_float_parameter_survives_a_state_file():
    """A float parameter comes back from a state file as the float it was --
    ``inf`` included -- only if ``_NUMERIC_KEYS`` names it, and that listed
    sixteen builders of twenty-one (review 2026-09-12, D8)."""
    for name in sorted(_builders()):
        fn = getattr(rp.spec, name)
        hints = typing.get_type_hints(getattr(fn, "__wrapped__", fn))
        floats = {k for k, h in hints.items() if float in _float_leaves(h)}
        missing = floats - _spec._NUMERIC_KEYS
        assert not missing, (name, sorted(missing))


#: ``marginal`` specs that give every key its builder writes only when it is
#: given, the ones the Rust spec skips when absent; three, as ``bin_edges``
#: is refused beside the learned bins, ``window_lags`` without a window, and
#: bins beside a window.
MARGINAL_GIVEN = [
    dict(
        lags=[1, 2],
        cross_lags=[2],
        serial_rule="bartlett",
        bins=4,
        bin_rule="fixed",
        bin_warm_rows=50,
        bin_budget=float("inf"),
        shards="auto",
        feature_moments="shared",
    ),
    dict(lags=[1], window_size=100.0, window_lags=True, shards=2),
    dict(bin_edges=[[-0.5, 0.5]], bin_budget=64.0),
]


def test_every_kind_reports_back_the_dict_its_builder_made():
    """A bank's ``specs`` are the dicts that built it, for every kind. The
    ``marginal`` builder wrote eleven optional keys as ``None``, which the
    Rust spec skips when absent, on purpose: a key written as null moves
    every spec's bytes (``crates/rheon-polars/src/spec.rs``, above
    ``lags``). So ``ModelBank([s]).specs[0] != s``, and a state saved and
    loaded compared unequal to its own spec (review 2026-10-05, the TB5
    leg in ``tests/test_properties_temporal.py``)."""
    specs = {name: _build(name) for name in MINIMAL}
    for i, given in enumerate(MARGINAL_GIVEN):
        specs[f"marginal, given {i}"] = rp.spec.marginal(
            "m", targets=["y"], features=["x0"], half_life=50.0, **given
        )
    differ = {name: s for name, s in specs.items() if rp.ModelBank([s]).specs[0] != s}
    assert not differ, sorted(differ)
    for given in MARGINAL_GIVEN:
        model = rp.spec.marginal("m", targets=["y"], features=["x0"], half_life=50.0, **given)[
            "model"
        ]
        assert set(given) <= set(model), "each key given is written"


def test_every_rust_kind_has_exactly_one_builder():
    """A `ModelKind` variant nobody can construct from Python is dead code;
    two builders for one kind would be a `huber`/`quantile` style split that
    the README and the sweeps then have to know about."""
    kinds = _native.model_kinds()
    assert len(kinds) == len(set(kinds))
    built = {name: _build(name)["model"]["type"] for name in MINIMAL}
    assert sorted(built.values()) == sorted(kinds), built


def test_the_builder_list_covers_every_builder():
    """`test_kwargs_typing` parametrises its typed-dict checks on its own list
    of builders; this holds that list to what `rheon.spec` exports, so a model
    added to one cannot be missed by the other."""
    assert set(test_kwargs_typing.BUILDERS) == _builders()


def test_the_api_snapshot_pins_every_models_output_fields():
    """Output field names are API -- docs/VERSIONS.md's *What is stable*
    lists them as stable and says `tests/test_api_surface.py` holds the
    stable parts to a snapshot, and docs/how-to/find-an-output-field.md,
    where the README's *Output field names* moved (task 338 stage 8), links
    that promise -- and the snapshot is where they are pinned, one
    `<model> minimal:` block each. The quotes are checked too: the one here
    before named a sentence the README no longer had."""
    versions = " ".join((ROOT / "docs" / "VERSIONS.md").read_text(encoding="utf-8").split())
    assert "the [output field names](how-to/find-an-output-field.md)" in versions
    assert "`tests/test_api_surface.py` compares the stable parts with a snapshot" in versions
    page = (ROOT / "docs" / "how-to" / "find-an-output-field.md").read_text(encoding="utf-8")
    assert "](../VERSIONS.md#what-is-stable)" in page
    surface = test_api_surface.describe_api()
    pinned = set(re.findall(r"^  ([a-z_]+) minimal:$", surface, flags=re.MULTILINE))
    assert pinned == set(MINIMAL), "tests/test_api_surface.py pins no output fields for a model"


def test_the_sweeps_cover_every_regression_model():
    # Here and not at the top: `test_properties` builds its lists from this
    # module's `MINIMAL` and `REGRESSIONS`, so importing it at the top made a
    # cycle that failed whenever this module was imported first.
    import test_properties

    sweeps = {
        "test_semantics_all_models.MODELS": test_semantics_all_models.MODELS,
        "test_properties.MODELS": test_properties.MODELS,
        "test_edge_cases.MODELS": test_edge_cases.MODELS,
        "test_portability.TestOutputSchemaStability._ALL_MODELS": (
            test_portability.TestOutputSchemaStability._ALL_MODELS
        ),
    }
    for where, models in sweeps.items():
        names = [m for m, _ in models]
        assert len(names) == len(set(names)), f"{where} lists a model twice"
        assert set(names) == REGRESSIONS, f"{where} is missing a model"


def test_the_golden_pipeline_pins_every_model():
    """The cross-platform golden numbers are only a guarantee for the models
    they include. This check found `ftrl` missing from them on its first run:
    nine models were pinned on three operating systems and the tenth was
    not, and nothing said so."""
    specs = test_golden_pipeline.specs()
    # One bank per kind, plus variants named `<kind>_<variant>` that pin a
    # feature of that kind (`sgd_simplex`, `pa_box`: the constrained path
    # of task 28, which the base banks never take).
    base = [s["model"]["type"] for s in specs if not _is_variant(s)]
    assert len(base) == len(set(base)), "a model is pinned twice; one bank per kind"
    assert set(base) == set(_native.model_kinds()), "the golden bank is missing a model"
    for s in specs:
        if _is_variant(s):
            kind = s["model"]["type"]
            assert kind in base, f"variant bank {s['name']!r} has no base bank for {kind!r}"


def _is_variant(spec) -> bool:
    return spec["name"].startswith(spec["model"]["type"] + "_")


#: Builders whose per-model file is named for the Rust kind, not the builder.
PER_MODEL_FILE = {
    "huber": "robust",
    "quantile": "robust",
    "knn_regressor": "knn",
    "knn_classifier": "knn",
}


def test_every_builder_has_a_per_model_test_file():
    """`tests/test_<model>.py` is where a model's *arithmetic* is held to an
    oracle (docs/EXTENDING.md step 11); the sweeps hold every model to the
    shared invariants and cannot see a wrong coefficient. The file has to
    build the model itself -- a file that only imports it proves nothing.
    Before this check, `ewridge` and `rls` had theirs inside `test_bank.py`,
    where nothing said which model a test belonged to."""
    for builder in MINIMAL:
        path = ROOT / "tests" / f"test_{PER_MODEL_FILE.get(builder, builder)}.py"
        assert path.exists(), f"{builder} has no per-model test file {path.name}"
        assert f"rp.spec.{builder}(" in path.read_text(encoding="utf-8"), (
            f"{path.name} never builds rp.spec.{builder}(...)"
        )


def test_the_core_golden_file_pins_every_model():
    """`crates/rheon-core/tests/golden.rs` pins the core arithmetic of a
    model with a `fn <kind>_golden()`, so that a divergence the pipeline
    check above reports can be placed in the core or above it. It went four
    models without one (`sgd`, `pa`, `holt`, `ew_cov`) before this check."""
    text = CORE_GOLDEN.read_text(encoding="utf-8")
    pinned = set(re.findall(r"^fn ([a-z_]+)_golden\(\)", text, flags=re.MULTILINE))
    missing = set(_native.model_kinds()) - pinned
    assert not missing, f"{CORE_GOLDEN.name} has no fn <kind>_golden() for {sorted(missing)}"


def test_the_cross_os_hand_off_holds_every_kind():
    """`crates/rheon-polars/tests/state_portability.rs` writes the state
    `release.yml` hands from macOS to Windows and Linux, and hard rule 5
    promises every kind's state loads on both. Its bank held one `ewridge`
    spec (review 2026-10-06, TA2); it holds each builder's kind by name
    now, each spec named after its builder, and this keeps it so."""
    text = (ROOT / "crates" / "rheon-polars" / "tests" / "state_portability.rs").read_text(
        encoding="utf-8"
    )
    table = text.split("const SPECS", 1)[1].split("];", 1)[0]
    named = set(re.findall(r'\(\s*"([a-z_]+)",', table))
    missing = set(MINIMAL) - named
    assert not missing, f"the hand-off bank has no spec for {sorted(missing)}"


def test_the_models_page_documents_every_model():
    """Every builder gets a `### \\`name\\`` heading on its family page under
    `docs/models/`; `docs/MODELS.md`'s at-a-glance table links to each one."""
    pages = sorted((ROOT / "docs" / "models").glob("*.md"))
    assert pages, "no family pages found under docs/models/"
    documented = {
        m
        for page in pages
        for m in re.findall(
            r"^### `([a-z_]+)`", page.read_text(encoding="utf-8"), flags=re.MULTILINE
        )
    }
    assert documented == set(MINIMAL)


def test_the_release_workload_builds_every_model():
    """`scripts/release_probe.py`'s `WORKLOAD` is what `compare_release.py`
    holds a build to, bit for bit, and what the released-state and
    weight-scale checks run. A builder missing from it is compared by none
    of them, and until task 154 nothing said so."""
    spec = importlib.util.spec_from_file_location(
        "release_probe", ROOT / "scripts" / "release_probe.py"
    )
    assert spec and spec.loader
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    assert {builder for _, builder, _, _ in probe.WORKLOAD} == _builders()


def test_the_memory_budgets_hold_every_model():
    """`tests/test_budgets_memory.py`'s `WORKLOAD` is every model at its
    fullest, whose output fields' bytes per row `budgets.toml` holds. A
    builder missing from it has no memory budget, so a field of it could
    turn dense unseen."""
    assert {builder for _, builder, _, _ in test_budgets_memory.WORKLOAD} == _builders()


def test_unsupervised_is_the_models_the_bank_fills_a_target_for():
    """`_spec.UNSUPERVISED` names the models with no target column. The
    Rust side's list is `ModelKind::is_unsupervised`, which Python cannot
    call; what it does can be seen, though: a spec of such a model given no
    `targets` is filled from `features[0]` (E53), and any other is refused.
    The two lists were kept in step by a comment alone until task 154."""
    filled = set()
    for name in MINIMAL:
        spec = dict(_build(name), targets=[])
        try:
            rp.ModelBank([spec])
        except ValueError:
            continue
        filled.add(name)
    assert filled == _spec.UNSUPERVISED


def test_output_index_names_every_dtype_it_declares():
    """Task 159 (P3): the ``dtype`` column's vocabulary over every model's
    minimal spec, and one with the clock fields on, is the one
    `output_index`'s docstring lists; it listed four of the eight."""
    seen: set[str] = set()
    for name in MINIMAL:
        seen |= set(rp.spec.output_index(_build(name))["dtype"].to_list())
    clocks = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0"],
        half_life=50.0,
        clock="t",
        gap_cap=1.0,
        emit_clocks=True,
    )
    seen |= set(rp.spec.output_index(clocks)["dtype"].to_list())
    documented = {"f64", "bool", "list[f64]", "enum", "cat", "i64", "clock"}
    assert seen == documented, seen ^ documented
    doc = rp.spec.output_index.__doc__ or ""
    assert all(f"``{d}``" in doc for d in documented)


def _literal_templates(text: str) -> list[str]:
    """Each ``literal`` of ``text`` as a pattern a field name matches: a
    ``<placeholder>`` or a ``{placeholder}`` stands for any run of characters,
    and so does a ``*``. A literal counts only if it begins with text of its
    own: ``<stat>_<column>`` matched every field with an underscore in it,
    which made the test below vacuous for ``ew_cov`` (review 2026-10-06,
    YA10)."""
    patterns = []
    for lit in re.findall(r"``([^`]+)``", text):
        parts = [p for p in re.split(r"(<[^>]*>|\{[^}]*\}|\*)", lit) if p]
        if not parts or parts[0][0] in "<{*":
            continue
        patterns.append("".join(".+" if p[0] in "<{*" else re.escape(p) for p in parts))
    return patterns


def _rubric(doc: str, title: str) -> str:
    # `cleandoc` first: CPython 3.13+ dedents a docstring at compile time
    # and 3.12 does not, and the rubric's directive is matched at a line's
    # start either way.
    text = inspect.cleandoc(doc)
    found = re.search(rf"^\.\. rubric:: {title}\n(.*?)(?=^\.\. rubric::|\Z)", text, re.S | re.M)
    assert found, f"no {title} rubric"
    return found.group(1)


def test_every_builders_output_rubric_names_the_fields_its_plainest_spec_writes():
    """Review 2026-10-05 (YA10): every model writes ``settled_frac`` and
    ``withheld_reason``, and ``ewridge`` ``support_coef`` beside ``coef``, and
    no builder's Output rubric said so. Each field of the plainest spec is
    named in the rubric, literally or by a template such as ``pred_<t>``."""
    gaps = {}
    for name in MINIMAL:
        rubric = _rubric(getattr(rp.spec, name).__doc__ or "", "Output")
        patterns = _literal_templates(rubric)
        fields = rp.spec.output_fields(_build(name))
        missing = [f for f in fields if not any(re.fullmatch(p, f) for p in patterns)]
        if missing:
            gaps[name] = missing
    assert not gaps, gaps


def test_the_field_grammar_names_every_field_a_grid_writes():
    """Review 2026-10-05 (YA10): the grammar block of
    :mod:`rheon.spec` left out the per-instance ``settled_frac``,
    ``withheld_reason`` and ``support_coef`` a half-life grid writes. And
    review 2026-10-06 (YA7): it left out what a lasso path and a selection
    write, ``penalty_selected_<t>`` and ``selected_<t>``, so the grid below
    holds a lasso path with both switches on, beside the ridge grid."""
    from rheon import spec as spec_module

    block = re.search(
        r"^A grid writes one set of fields per instance.*?code-block:: text\n\n(.*?)\n\n",
        inspect.cleandoc(spec_module.__doc__ or ""),
        re.S | re.M,
    )
    assert block, "no grammar block"
    names = [line.split()[0] for line in block.group(1).splitlines() if line.strip()]
    patterns = [
        "".join(".*" if p.startswith("{") else re.escape(p) for p in re.split(r"(\{[^}]*\})", n))
        for n in names
        if not n.startswith("|")
    ]
    grid = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        ridge=[1e-6, 0.5],
        feature_sets={"a": ["x0"], "b": ["x0", "x1"]},
        half_life=[10.0, 100.0],
        emit_sigma=True,
    )
    path = rp.spec.lasso(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        penalties=[0.1, 0.0],
        half_life=[10.0, 100.0],
        emit_selected=True,
        emit_averaged=True,
    )
    fields = rp.spec.output_fields(grid) + rp.spec.output_fields(path)
    assert "penalty_selected_y@h10" in fields and "selected_y" in fields, fields
    missing = [f for f in fields if not any(re.fullmatch(p, f) for p in patterns)]
    assert not missing, (missing, names)


def test_a_field_name_has_one_dtype_across_the_registry():
    """Task 238 (follow-up 1): a field two models both write is read the same
    way from either. ``kmeans`` wrote ``cluster`` as ``i32`` and ``micro`` as
    ``i64``, so code reading the column from one model broke on the other's.
    Each field of every model's plainest spec, its instance suffix
    (``@h50``) dropped, has one dtype over the whole registry. Every integer
    output is ``i64`` since: ``test_output_index_names_every_dtype_it_declares``
    refuses an ``i32``."""
    dtypes: dict[str, dict[str, set[str]]] = {}
    for name in MINIMAL:
        index = rp.spec.output_index(_build(name))
        for field, dtype in zip(index["field"], index["dtype"], strict=True):
            dtypes.setdefault(field.split("@")[0], {}).setdefault(dtype, set()).add(name)
    split = {field: by for field, by in dtypes.items() if len(by) > 1}
    assert not split, split


def test_every_models_realized_dtypes_are_the_ones_output_index_declares():
    """What ``fit_predict`` materializes is what ``output_index`` promised,
    for every model, not only ``micro`` (``test_portability`` holds that one
    by hand). The declared dtype comes from ``FieldMeta::dtype`` and the
    materialized one from the matching ``assemble`` branch, two tables that
    can drift apart: an integer output declared ``i64`` and built as
    ``i32`` would pass every per-field test and fail a reader's join."""
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(0)
    n = 200
    frame = pl.DataFrame(
        {
            "x0": rng.standard_normal(n),
            "x1": rng.standard_normal(n),
            "y": rng.standard_normal(n),
            "g": ["a"] * (n // 2) + ["b"] * (n // 2),  # monotone, for a closing spec
            "t": np.arange(n, dtype=float),
        }
    )
    names = {
        pl.Float64: "f64",
        pl.Int64: "i64",
        pl.Boolean: "bool",
        pl.String: "str",
        pl.List(pl.Float64): "list[f64]",
    }
    mismatched = {}
    for name in sorted(MINIMAL):
        spec = _build(name)
        df = frame
        if name in CLASSIFIERS:
            df = frame.with_columns(pl.Series("y", ["a", "b"] * (n // 2)))
        if name == "bandit":
            df = frame.with_columns(pl.Series("arm", ["a", "b"] * (n // 2)))
        if name == "glm":
            # The default Poisson family takes counts.
            df = frame.with_columns(pl.col("y").abs().round())
        out = rp.ModelBank([spec]).fit_predict(df)["m"]
        declared = dict(
            zip(*(rp.spec.output_index(spec)[c].to_list() for c in ("field", "dtype")), strict=True)
        )
        for field in out.dtype.fields:
            realized = (
                "enum"
                if isinstance(field.dtype, pl.Enum)
                else "cat"
                if field.dtype == pl.Categorical
                else names.get(field.dtype)
            )
            if realized != declared[field.name]:
                mismatched[f"{name}.{field.name}"] = (declared[field.name], str(field.dtype))
    assert not mismatched, mismatched
