"""Every kind, at its defaults, in other units of the data (docs/PLAN.md
task 906).

A default is a number the user did not choose, so it may not depend on the
units the data came in: metres or millimetres, dollars or cents, weights that
sum to one or to a million. Each kind the registry holds is fitted at its
minimal spec with every default left alone, on one stream and on the same
stream in other units, and what it reports must be the same up to the units.
``tests/test_convergence_equivariance.py`` holds the arithmetic of an
*explicit* parameter, mapped with the data; nothing there would see a default
that is a constant in the target's units, since the map moves it along. Here
no parameter is mapped.

**The changes** (``CHANGES``), each against the same base stream: the target
times ``2^10`` and ``2^-10``; the target plus a level of about ``2^10`` of its
standard deviations; every feature times ``2^10`` and ``2^-10``; one feature
times ``2^10`` and another times ``2^-10``, which finds a constant that a
common factor cancels out of; the weights times ``2^10`` and ``2^-10``, with
no ``min_weight`` given. A change a kind has nothing of (a target, a second
feature, a weight) is not made, and ``changes`` reads which from the spec.

**What is held.** A power of two is exact in floating point, so a computation
with no constant in the data's units returns the same bits, scaled
(``tests/test_convergence_equivariance.py`` has the argument). Every output
field but the coefficient lists is held: the bits after its units' map
(``UNITS``), or, for a kind that passes a ratio of the data through the math
library or a sum the units reorder, the bound its line of ``ROUNDING`` states;
a level is not exact, and is held to ``LEVEL_BOUND``. The rows served, field by
field, and ``withheld_reason`` are the same.

**The ledger.** ``UNIT_EXCEPTIONS`` names each (case, change) that moves, with
the reason. The set that moves is the ledger's, exactly: a kind that is fixed
fails here until its line is deleted, and a new one that moves fails until it
is fixed or entered. A line is debt unless its reason says "by design": there
the unit is part of what the kind models (a count, an event, a return about
zero) or of a parameter that has no default. A kind the registry gains is swept
the day it is registered, on the regression stream unless ``frame`` gives it
one of its own.
"""

from __future__ import annotations

import functools
import inspect
import math
import re
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
import polars as pl
import pytest

from data import one_factor
from kinds import CLASSIFIERS
from rheon import polars as rp
from test_model_registry import MINIMAL

TIER = "essential"

pytestmark = pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")

UP = 2.0**10
U = 2.0**-53
ROWS = 600
#: The kinds whose default start waits for more rows than ``ROWS``.
LONGER = {"dcc": 3000, "garch": 3000, "hmm": 1500, "kmeans": 1200}

CHANGES = (
    "target_up",
    "target_down",
    "target_level",
    "features_up",
    "features_down",
    "mixed_units",
    "weights_up",
    "weights_down",
)


class Case(NamedTuple):
    """A builder, and what is set beside its minimal spec."""

    kind: str
    extra: dict[str, object]


#: Every kind of the registry; three choices of ``sgd``'s that read its default
#: rate in other units than its default loss does; and the three ensembles over
#: a base with a default ``min_weight``, which a tree base has none of. ``dcc``
#: learns its parameters, as at its defaults; at the sweeps' half-life its
#: margins' start never identifies a fit and it would serve no row.
CASES: dict[str, Case] = {name: Case(name, {}) for name in MINIMAL} | {
    "dcc": Case("dcc", {"alpha": None, "beta": None, "half_life": math.inf}),
    "hmm_spread": Case("hmm", {"init_metric": "spread"}),
    "sgd_quantile": Case("sgd", {"loss": "quantile", "quantile": 0.7}),
    "sgd_epsilon_insensitive": Case("sgd", {"loss": "epsilon_insensitive"}),
    "sgd_adagrad": Case("sgd", {"schedule": "adagrad"}),
    "online_bagging_classifier_ftrl": Case(
        "online_bagging_classifier", {"base": {"type": "ftrl"}, "half_life": 50.0}
    ),
    "online_bagging_regressor_sgd": Case(
        "online_bagging_regressor", {"base": {"type": "sgd"}, "half_life": 50.0}
    ),
    "online_boosting_classifier_ftrl": Case(
        "online_boosting_classifier", {"base": {"type": "ftrl"}, "half_life": 50.0}
    ),
}

#: The kinds that refuse a weight of 1024, or any: ``audit`` and ``seqtest``
#: count rows, ``rcov`` sums returns and ``random_cut_forest`` holds whole
#: points. They run unweighted, and no weight's unit is there to change.
UNWEIGHTED = {"audit", "seqtest", "rcov", "random_cut_forest"}

#: The kinds whose target is a class: 0 and 1 for ``ftrl``'s default loss, a
#: label for a classifier. A class has no unit.
LABELLED = CLASSIFIERS | {"ftrl"}


@functools.cache
def arguments(case: str) -> dict[str, Any]:
    """``MINIMAL``'s arguments on two features, less every one that has a
    default and that the builder can be called without: ``MINIMAL`` gives
    ``sgd`` a ``learning_rate``, whose default is what is tested here."""
    kind, extra = CASES[case]
    builder = getattr(rp.spec, kind)
    kw: dict[str, Any] = {"targets": ["y"], "features": ["x0", "x1"], "half_life": 50.0}
    kw |= {k: v for k, v in MINIMAL[kind].items() if not (k == "features" and v == ["x0"])}
    if kind == "isotonic":  # monotone in one score
        kw["features"] = ["x0"]
    kw |= extra
    kw = {k: v for k, v in kw.items() if v is not None}
    if kind not in UNWEIGHTED:
        kw["weight"] = "w"
    parameters = inspect.signature(builder).parameters
    for k in MINIMAL[kind]:
        p = parameters.get(k)
        if k in ("targets", "features") or k in extra or k not in kw:
            continue
        if p is None or p.default is inspect.Parameter.empty:
            continue
        less = {a: b for a, b in kw.items() if a != k}
        try:
            builder("m", **less)
        except ValueError:
            continue
        kw = less
    return kw


def returns(rng: np.random.Generator, n: int) -> np.ndarray:
    """Two series of returns, each a GARCH(1,1) at (0.05, 0.3, 0.6), whose
    innovations' correlation is a DCC(1,1) at (0.2, 0.7) about 0.5."""
    target = np.array([[1.0, 0.5], [0.5, 1.0]])
    q, e = target.copy(), np.zeros(2)
    var, last, out = np.full(2, 0.5), np.zeros(2), np.empty((n, 2))
    for i in range(n):
        q = 0.1 * target + 0.2 * np.outer(e, e) + 0.7 * q
        d = np.sqrt(np.diag(q))
        e = np.linalg.cholesky(q / np.outer(d, d)) @ rng.standard_normal(2)
        var = 0.05 + 0.3 * last**2 + 0.6 * var
        last = np.sqrt(var) * e
        out[i] = last
    return out


@functools.cache
def frame(kind: str, seed: int = 906) -> pl.DataFrame:
    """The base stream. A regression on two features at different levels and
    scales, with an intercept and heavy-tailed noise, and unequal weights; the
    kinds that would withhold every row of it, or whose target is an event, a
    count or a class, get the columns they model.

    Every number is a multiple of ``2^-20``, so that adding a level is exact
    and moves no row by a rounding of its own."""
    n = LONGER.get(kind, ROWS)
    rng = np.random.default_rng([seed, n])
    z = rng.normal(size=(n, 2))
    if kind == "corrchange":
        # The features' correlation turns from 0.9 to -0.9 every 150 rows.
        rho = np.where((np.arange(n) // 150) % 2 == 0, 0.9, -0.9)
        z[:, 1] = rho * z[:, 0] + np.sqrt(1.0 - rho**2) * z[:, 1]
    if kind in ("hmm", "gmm", "kmeans", "micro", "bocpd"):
        # Two regimes, 40 rows at a time, six standard deviations apart on
        # the second feature alone, which ``mixed_units`` makes the small one:
        # a distance taken in the raw units is then all of the first, which
        # tells nothing apart.
        z[:, 1] += np.where((np.arange(n) // 40) % 2 == 0, 3.0, -3.0)
    x0, x1 = 0.5 + z[:, 0], -2.0 + 3.0 * z[:, 1]
    signal = 1.5 * z[:, 0] - 1.2 * z[:, 1]
    y = 0.8 + signal + 0.5 * rng.standard_t(5, n)
    label = signal + rng.logistic(size=n) > 0.0
    if kind in ("garch", "dcc", "realized", "power_variation"):
        y, x0 = returns(rng, n).T
    if kind == "sarima":
        for i in range(1, n):
            y[i] += 0.6 * y[i - 1]
    if kind == "hawkes":
        y = (rng.random(n) < 0.3).astype(float)
    if kind == "glm":
        y = rng.poisson(np.exp(0.4 * signal)).astype(float)
    df = pl.DataFrame(
        {
            "x0": x0,
            "x1": x1,
            "y": y,
            "g": np.arange(n) // 60,
            "w": rng.uniform(0.5, 1.5, n),
            "arm": np.where(rng.random(n) < 0.5, "a", "b"),
        }
    )
    if kind == "dynamic_factor":
        df = one_factor(df)
    df = df.with_columns((pl.col("x0", "x1", "y") * 2.0**20).round() * 2.0**-20)
    if kind == "ftrl":
        return df.with_columns(y=pl.Series(label.astype(float)))
    if kind in CLASSIFIERS:
        return df.with_columns(y=pl.Series(np.where(label, "a", "b")))
    return df


class Change(NamedTuple):
    """Each column's factor, each column's shift, and the weights' factor."""

    times: dict[str, float]
    plus: dict[str, float]
    weights: float


def changes(case: str) -> dict[str, Change]:
    """The changes of ``CHANGES`` that ``case``'s spec has the columns for."""
    kind, kw = CASES[case].kind, arguments(case)
    targets = kw.get("targets") or ([kw["reward"]] if "reward" in kw else [])
    if kind in LABELLED:
        targets = []
    features = kw.get("features") or kw.get("columns") or []
    out: dict[str, Change] = {}
    if targets:
        out["target_up"] = Change(dict.fromkeys(targets, UP), {}, 1.0)
        out["target_down"] = Change(dict.fromkeys(targets, 1.0 / UP), {}, 1.0)
        # The power of two nearest 2^10 standard deviations of the first.
        level = 2.0 ** round(math.log2(UP * float(np.std(frame(kind)[targets[0]].to_numpy()))))
        out["target_level"] = Change({}, dict.fromkeys(targets, level), 1.0)
    if features:
        out["features_up"] = Change(dict.fromkeys(features, UP), {}, 1.0)
        out["features_down"] = Change(dict.fromkeys(features, 1.0 / UP), {}, 1.0)
    # Two features, or two targets modelled together.
    pair = next((c for c in (features, targets) if len(c) > 1), None)
    if pair:
        out["mixed_units"] = Change({pair[0]: UP, pair[-1]: 1.0 / UP}, {}, 1.0)
    if kind not in UNWEIGHTED:
        out["weights_up"] = Change({}, {}, UP)
        out["weights_down"] = Change({}, {}, 1.0 / UP)
    return out


def applied(df: pl.DataFrame, change: Change) -> pl.DataFrame:
    return df.with_columns(
        *(pl.col(c) * by for c, by in change.times.items()),
        *(pl.col(c) + by for c, by in change.plus.items()),
        pl.col("w") * change.weights,
    )


# --- what a field is measured in -------------------------------------------


class Unit(NamedTuple):
    """The power of each column's unit a field is in, the column whose level it
    carries, the power of the weights', and whether it is the logarithm of a
    number in those units, which adds a constant where the number is scaled."""

    powers: dict[str, int]
    level: str | None = None
    weights: int = 0
    log: bool = False


Rule = tuple[str, Callable[[re.Match[str]], Unit]]


def _of(
    power: int, *, level: bool = False, weights: int = 0, log: bool = False
) -> Callable[[re.Match[str]], Unit]:
    return lambda m: Unit({m["c"]: power}, m["c"] if level else None, weights, log)


#: The units of the fields every kind writes under one name, ``c`` the column
#: they are of. A field no rule names is a number with no unit: a share, a
#: probability, a statistic, a distance in standard deviations, a count.
UNITS: tuple[Rule, ...] = (
    (r"(pred|loc|latent_mean|mean|q[\d.]+|es[\d.]+)_(?P<c>\w+?)(__.*)?", _of(1, level=True)),
    (r"(resid|scale|std|intensity)_(?P<c>\w+?)(__.*)?", _of(1)),
    (r"(var|var_h\d+|var_sum_h\d+|power_p\d+)_(?P<c>\w+)", _of(2)),
    (r"log_score_(?P<c>\w+)", _of(-1, log=True)),
    # Sums of the returns at their weights, not means (their builders say so).
    (r"(rv|bv|tv|lrv)_(?P<c>\w+)", _of(2, weights=1)),
    (r"tq_(?P<c>\w+)", _of(4, weights=2)),
    (r"weight_sum", lambda m: Unit({}, weights=1)),
)

_DENSITY: Rule = (r"loglik", lambda m: Unit({"x0": -1, "x1": -1}, log=True))
_REWARD: Rule = (r"score(_\w+)?", lambda m: Unit({"y": 1}, "y"))
#: What a kind writes under a name of its own, read before ``UNITS``. A
#: table's field is named ``<column of the table>@<column of the data>``.
UNITS_OF: dict[str, tuple[Rule, ...]] = {
    "bandit": (_REWARD,),
    "bocpd": (_DENSITY,),
    "gmm": (_DENSITY,),
    "hmm": (_DENSITY,),
    "ewm_moments": ((r"var", lambda m: Unit({"x0": 2})),),
    # Components of the covariance, in the unit the columns share.
    "pca": (
        (r"pc\d+_var", lambda m: Unit({"x0": 2})),
        (r"pc\d+_score", lambda m: Unit({"x0": 1})),
    ),
    "marginal": (
        (r"mean_x@(?P<c>\w+)", _of(1, level=True)),
        (r"var_x@(?P<c>\w+)", _of(2)),
        (r"mean_y@\w+", lambda m: Unit({"y": 1}, "y")),
        (r"var_y@\w+", lambda m: Unit({"y": 2})),
        (r"cov@(?P<c>\w+)", lambda m: Unit({m["c"]: 1, "y": 1})),
        (r"beta@(?P<c>\w+)", lambda m: Unit({m["c"]: -1, "y": 1})),
        (r"weight_sum@\w+", lambda m: Unit({}, weights=1)),
    ),
    "audit": (
        (r"(mean|min|max|median|top_value)@(?P<c>\w+)", _of(1, level=True)),
        (r"(std|mad|min_change)@(?P<c>\w+)", _of(1)),
    ),
    "rcov": (
        (r"rcov@(?P<c>\w+)", _of(2)),
        (r"rcov@(?P<c>\w+)\*(?P<d>\w+)", lambda m: Unit({m["c"]: 1, m["d"]: 1})),
        (r"(rcov_omega2|rcov_iv_sparse)@(?P<c>\w+)", _of(2)),
        (r"rcov_iq@(?P<c>\w+)", _of(4)),
    ),
}


def unit(kind: str, field: str) -> Unit:
    for pattern, of in (*UNITS_OF.get(kind, ()), *UNITS):
        if m := re.fullmatch(pattern, field):
            return of(m)
    return Unit({})


def mapped(kind: str, field: str, values: np.ndarray, change: Change) -> np.ndarray:
    """``values`` of the base stream, in the changed stream's units."""
    u = unit(kind, field)
    factor = change.weights**u.weights
    for c, power in u.powers.items():
        factor *= change.times.get(c, 1.0) ** power
    if u.log:
        return values + math.log(factor)
    return values * factor + (change.plus.get(u.level, 0.0) if u.level else 0.0)


# --- a run, and how far another is from it ----------------------------------

Fields = dict[str, np.ndarray]


def tables(kind: str, bank: rp.ModelBank) -> Fields:
    """What a kind reports outside its rows, one field a column of the data:
    ``marginal`` and ``audit`` write no field of their own on a row, and
    ``rcov`` writes at each group's close."""
    if kind in ("marginal", "audit"):
        t = bank.marginal("m") if kind == "marginal" else bank.audit("m")
        by = t["feature" if kind == "marginal" else "column"].to_list()
        return {
            f"{s.name}@{c}": s[i : i + 1].cast(pl.Float64).fill_null(np.nan).to_numpy()
            for s in t.get_columns()
            if s.dtype.is_numeric()
            for i, c in enumerate(by)
        }
    if kind == "rcov":
        t = bank.closed_groups("m", drop=False)
        out = {}
        for name, columns in {
            "rcov": ("x0", "x0*x1", "x1"),
            "rcorr": ("x0", "x0*x1", "x1"),
            "rcov_omega2": ("x0", "x1"),
            "rcov_iv_sparse": ("x0", "x1"),
            "rcov_iq": ("x0", "x1"),
        }.items():
            assert t[name].list.len().unique().to_list() == [len(columns)], name
            for i, c in enumerate(columns):
                out[f"{name}@{c}"] = t[name].list.get(i).to_numpy()
        for name in ("rcov_n", "rcov_bandwidth_used", "rcov_psd_repaired"):
            out[name] = t[name].cast(pl.Float64).to_numpy()
        return out
    return {}


def run(case: str, df: pl.DataFrame) -> tuple[Fields, dict[str, pl.Series]]:
    """Each numeric field with its nulls as NaN, and each text field."""
    kind = CASES[case].kind
    bank = rp.ModelBank([getattr(rp.spec, kind)("m", **arguments(case))], threads=1)
    out = bank.fit_predict(df)["m"].struct.unnest()
    numbers, words = tables(kind, bank), {}
    for s in out.get_columns():
        if s.dtype.is_numeric() or s.dtype == pl.Boolean:
            numbers[s.name] = s.cast(pl.Float64).fill_null(np.nan).to_numpy()
        elif not s.dtype.is_nested():  # `coef` and `support_coef` are lists
            words[s.name] = s.cast(pl.String)
    return numbers, words


@functools.cache
def base(case: str) -> tuple[Fields, dict[str, pl.Series]]:
    return run(case, frame(CASES[case].kind))


def deviations(case: str, name: str) -> dict[str, float]:
    """How far each field moves under a change, in units of the field's own
    range over the base stream (1 for a constant), 0 for the same bits after
    its units' map; infinite where a row is served in one run alone, or a
    ``withheld_reason`` or a label differs."""
    kind, change = CASES[case].kind, changes(case)[name]
    (a, words_a), (b, words_b) = base(case), run(case, applied(frame(kind), change))
    assert a.keys() == b.keys() and words_a.keys() == words_b.keys()
    out = {}
    for f in words_a:
        out[f] = 0.0 if words_a[f].equals(words_b[f], null_equal=True) else math.inf
    for f in a:
        want, got = mapped(kind, f, a[f], change), b[f]
        if not np.array_equal(np.isnan(want), np.isnan(got)):
            out[f] = math.inf
            continue
        ok = ~np.isnan(want)
        off = np.abs(got[ok] - want[ok])
        scale = float(np.ptp(want[ok])) if ok.any() else 0.0
        out[f] = float(off.max(initial=0.0)) / (scale or 1.0)
    return out


# --- what moves ------------------------------------------------------------

_SGD_RATE = (
    "the default `learning_rate` is a number in the target's units, since the step's gradient "
    "is a sign or is divided by its own size: the fit crawls to a target in large units and "
    "jitters about one in small units"
)
_PA_CAP = "the default `c` = 1 of `pa1` caps the step in the target's units"
_PENALTY = "by design: `penalties` has no default and is in the target's units"
_RIDGE = (
    "`precision_prior`, which has no default but must be given, is a ridge in squared feature "
    "units, one number for every feature"
)
_MONDRIAN = (
    "a cut falls on a feature in proportion to its raw range, so the feature in small units is "
    "never cut"
)
_COUNT_LOSS = (
    "a node's log-weight sums weight times loss, so heavier rows trust deep nodes sooner, "
    "and a classifier's class counts meet a prior of fixed mass"
)
_PSEUDO = "the transition counts, sums of the rows' weights, meet a Dirichlet prior of fixed mass"
_RETURNS = "by design: it models returns about zero, and a level is a move on every row"
_COUNTS = "by design: the default family is the Poisson, whose target is a count"
_BUCKETS = (
    "by design: a quantile is read off fixed buckets on a log scale, at most "
    "`relative_accuracy` from the exact one; the two runs' differ by 1% at most"
)

#: Each (case, change) that moves, and why. The set is exact: see the module
#: docstring.
UNIT_EXCEPTIONS: dict[tuple[str, str], str] = {
    ("amf_classifier", "mixed_units"): _MONDRIAN,
    ("amf_classifier", "weights_up"): _COUNT_LOSS,
    ("amf_classifier", "weights_down"): _COUNT_LOSS,
    ("amf_regressor", "mixed_units"): _MONDRIAN,
    ("amf_regressor", "weights_up"): _COUNT_LOSS,
    ("amf_regressor", "weights_down"): _COUNT_LOSS,
    ("bandit", "target_level"): "by design: before the first reward every arm scores 0, at any "
    "level; the first row alone moves",
    ("dcc", "target_level"): _RETURNS,
    ("dcc", "weights_down"): "the start's search for the correlations' parameters stops on a gain "
    "of `1e-12 * (1 + |f|)`, `f` the log likelihood at the rows' weights: the 1 is a constant in "
    "the weights' units, so light rows stop a step early (5e-7 of a correlation's range here, "
    "2e-6 at most over 30 streams)",
    ("ddsketch", "target_up"): _BUCKETS,
    ("ddsketch", "target_down"): _BUCKETS,
    ("ddsketch", "target_level"): "by design: `relative_accuracy` is a share of the value, "
    "and the value holds the level",
    ("ew_class", "features_up"): _RIDGE,
    ("ew_class", "features_down"): _RIDGE,
    ("ew_class", "mixed_units"): _RIDGE,
    ("garch", "target_level"): _RETURNS,
    ("glm", "target_up"): _COUNTS,
    ("glm", "target_down"): _COUNTS,
    ("glm", "target_level"): _COUNTS,
    ("hawkes", "target_level"): "by design: a positive target is an event, so a level makes "
    "every row one",
    ("hmm", "mixed_units"): "the states are seeded by k-means on the raw features, so the "
    'regimes of the feature in small units are not seen; `init_metric="spread"` sees them '
    "(`hmm_spread`), and does worse than the default on features already in one unit",
    ("hmm", "weights_up"): _PSEUDO,
    ("hmm", "weights_down"): _PSEUDO,
    ("hmm_spread", "weights_up"): _PSEUDO,
    ("hmm_spread", "weights_down"): _PSEUDO,
    ("lasso", "target_up"): _PENALTY,
    ("lasso", "target_down"): _PENALTY,
    ("micro", "features_down"): "until a feature has a variance its distances are divided by 1, "
    "a number in its units: the second row of a stream in small units joins the first's summary",
    ("pa", "target_up"): _PA_CAP,
    ("pa", "target_down"): _PA_CAP,
    ("pa", "target_level"): _PA_CAP + ", so the intercept climbs to a level one capped step a row",
    ("pca", "mixed_units"): "by design: components of the covariance, not of the correlation, "
    "follow the feature in the largest units",
    ("power_variation", "target_level"): _RETURNS,
    ("random_cut_forest", "mixed_units"): _MONDRIAN,
    ("realized", "target_level"): _RETURNS,
    ("sarima", "target_level"): "by design: it has no mean unless one is given as a feature, so "
    "a level reads as a unit root and the start is withheld",
    ("seqtest", "target_level"): "by design: it tests the target's sign",
    ("sgd_adagrad", "target_up"): _SGD_RATE,
    ("sgd_adagrad", "target_down"): _SGD_RATE,
    ("sgd_epsilon_insensitive", "target_up"): _SGD_RATE,
    ("sgd_epsilon_insensitive", "target_down"): _SGD_RATE,
    ("sgd_quantile", "target_up"): _SGD_RATE,
    ("sgd_quantile", "target_down"): _SGD_RATE,
    ("tobit", "target_level"): "by design: the default lower limit is 0 in the target's units, "
    "and a level lifts every row off it",
}

_LOG_DENSITY = "a log density adds the logarithm of a scale to a sum, in another place"

#: The cases that no power of two moves by more than rounding, but whose bits
#: it does not keep: the most a field may move, in its own range, and why. The
#: bounds are three times or more the largest of 40 streams' (15 for the trees).
ROUNDING: dict[str, tuple[float, str]] = {
    "arf_classifier": (1e-14, _LOG_DENSITY),
    "bocpd": (1e-11, _LOG_DENSITY + ", and the run lengths' shares are read off it"),
    "dcc": (1e-13, "the margins' and the correlations' searches take logarithms of variances"),
    "dist_fit": (1e-14, _LOG_DENSITY),
    "garch": (1e-14, "the search takes logarithms of variances"),
    "glm": (1e-12, "3.5e-14 on one of 40 streams and the same bits on most; not traced"),
    "gmm": (1e-11, _LOG_DENSITY),
    "hat_classifier": (1e-14, _LOG_DENSITY),
    "hmm": (1e-14, _LOG_DENSITY),
    "hmm_spread": (1e-14, _LOG_DENSITY),
    "hoeffding_tree_classifier": (1e-14, _LOG_DENSITY),
    "multinomial": (1e-14, "the start is the logarithm of each class's weight"),
    "online_bagging_classifier": (1e-14, _LOG_DENSITY),
    "online_boosting_classifier": (1e-14, _LOG_DENSITY),
    "realized": (1e-14, "`tq` is a product of the returns' powers of 4/3"),
    "sarima": (1e-14, "3.4e-16 on half of 40 streams and the same bits on the rest; not traced"),
}

#: What a level may move a field by, in the field's range. A number `2^10`
#: standard deviations from 0 is held to `2^10 u` of one, and a fit may take a
#: thousand of those. The largest measured on 40 streams is `huber`'s 5.6e-11.
#: `expectile` passed it on 2 of 30 other streams (3e-8 of its range, one row
#: at a refit); this stream is not one of them, at 2e-13.
LEVEL_BOUND = UP * U * 1024.0

#: The least a line of the ledger moves by, well clear of both bounds.
CLEAR = 1e-7


def bound(case: str, change: str) -> float:
    most = ROUNDING[case][0] if case in ROUNDING else 0.0
    return max(most, LEVEL_BOUND) if change == "target_level" else most


@pytest.mark.parametrize("case", sorted(CASES))
def test_what_moves_is_the_ledger(case):
    moved = {}
    for name in changes(case):
        off = deviations(case, name)
        field = max(off, key=lambda f: off[f])
        if off[field] > bound(case, name):
            moved[name] = (field, off[field])
    listed = {change for c, change in UNIT_EXCEPTIONS if c == case}
    assert moved.keys() == listed, (
        f"{case} moves under {moved}; the ledger lists {sorted(listed)}. Delete the line of a "
        "change that no longer moves; make a default that moves relative to the data, or enter "
        "it with its reason."
    )
    assert all(off > CLEAR for _, off in moved.values()), moved


def test_the_ledger_and_the_bounds_name_what_is_swept():
    swept = {(case, change) for case in CASES for change in changes(case)}
    assert UNIT_EXCEPTIONS.keys() <= swept
    assert ROUNDING.keys() <= CASES.keys()
    assert {change for _, change in swept} == set(CHANGES)
    assert {CASES[c].kind for c in CASES} == set(MINIMAL)


#: The kinds that write on a few rows by design: at a span's close, at each
#: refit of the components, at a group's close.
FEW = {"corrchange", "pca", "rcov"}


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_base_stream_is_served(case):
    """A kind that withholds every row would pass every change."""
    fields, _ = base(case)
    varying = {
        f: int(np.isfinite(v).sum())
        for f, v in fields.items()
        if f not in ("weight_sum", "settled_frac") and np.unique(v[np.isfinite(v)]).size > 1
    }
    if CASES[case].kind in ("marginal", "audit"):
        # A table, one number a column; a statistic its options did not ask
        # for is null.
        assert sum(int(np.isfinite(v).sum()) for v in fields.values()) >= 20, fields
        return
    assert max(varying.values(), default=0) >= (9 if case in FEW else 300), varying
    # The kinds with no linear fit have no share of it settled.
    empty = [f for f, v in fields.items() if f != "settled_frac" and not np.isfinite(v).any()]
    assert not empty, f"never served: {empty}"


@pytest.mark.parametrize("kind", sorted(UNWEIGHTED))
def test_an_unweighted_kind_refuses_a_weight_of_1024(kind):
    """What keeps these four out of the weights' changes is their refusal."""
    df = frame(kind).with_columns(w=pl.lit(UP))
    with pytest.raises((TypeError, ValueError)):
        spec = getattr(rp.spec, kind)("m", weight="w", **arguments(kind))
        rp.ModelBank([spec]).fit_predict(df)


#: Factors no power of two: a weight times one of them rounds, and so does a
#: ratio of sums that holds it.
ODD_FACTORS = (3.0, 0.1, 1e-3, 123.456)

#: The regressors that grow trees or rules, at their defaults and with linear
#: leaves.
GROWN: dict[str, tuple[str, dict[str, object]]] = {
    "hoeffding_tree_regressor": ("hoeffding_tree_regressor", {}),
    "hoeffding_tree_regressor_ridge": (
        "hoeffding_tree_regressor",
        {"leaf_prediction": "model", "leaf_model": "ridge", "grace_period": 50.0},
    ),
    "hat_regressor": ("hat_regressor", {}),
    "hat_regressor_perceptron": (
        "hat_regressor",
        {"leaf_prediction": "model", "leaf_model": "perceptron", "grace_period": 50.0},
    ),
    "arf_regressor": ("arf_regressor", {}),
    "arf_regressor_ridge": (
        "arf_regressor",
        {"leaf_prediction": "model", "leaf_model": "ridge"},
    ),
    "amrules": ("amrules", {}),
    "amrules_ridge": ("amrules", {"n_min": 50.0, "pred_type": "model", "pred_model": "ridge"}),
    "online_bagging_regressor": (
        "online_bagging_regressor",
        {"base": {"type": "hoeffding_tree_regressor", "leaf_prediction": "model"}},
    ),
    "online_bagging_regressor_leveraging": (
        "online_bagging_regressor",
        {
            "method": "leveraging",
            "base": {
                "type": "hoeffding_tree_regressor",
                "leaf_prediction": "model",
                "grace_period": 50.0,
            },
        },
    ),
}


@functools.cache
def _grown_frame() -> pl.DataFrame:
    """Two linear pieces of a feature's sign, under log-normal weights."""
    n = 1_500
    rng = np.random.default_rng(11)
    x0, x1 = rng.normal(size=n), 1.0 + 2.0 * rng.normal(size=n)
    y = np.where(x0 > 0, 1.0 + 2.0 * x0 - x1, -2.0 + 0.5 * x1) + 0.3 * rng.normal(size=n)
    return pl.DataFrame({"x0": x0, "x1": x1, "y": y, "w": np.exp(rng.normal(size=n))})


@pytest.mark.parametrize("case", GROWN)
def test_weights_in_any_unit_grow_the_same_trees(case: str) -> None:
    """Every weight times a factor that is no power of two: the same
    predictions to rounding, so the same splits at the same rows.

    A resampler's row drawn five times is five rows by Kish's count, which is
    the default ``min_child_weight`` exactly, and at such a factor the count is
    computed a last bit to either side of it. Read without an allowance for
    that rounding, the floor let a split through at one factor and not at
    another, and forests parted by up to half the target's deviation."""
    kind, extra = GROWN[case]
    df = _grown_frame()
    spec = getattr(rp.spec, kind)("m", targets=["y"], features=["x0", "x1"], weight="w", **extra)

    def pred(by: float) -> np.ndarray:
        out = rp.ModelBank([spec]).fit_predict(df.with_columns(pl.col("w") * by))
        return out["m"].struct.field("pred_y").to_numpy()

    base = pred(1.0)
    assert np.isfinite(base).sum() > 1_000
    assert np.unique(np.round(base[-500:], 6)).size > 4, "nothing was grown"
    for by in ODD_FACTORS:
        np.testing.assert_allclose(pred(by), base, rtol=0.0, atol=1e-9, err_msg=f"times {by}")


#: The same learners at a ``max_state_bytes`` that binds within the rows of
#: ``_full_frame``: each splits and sleeps by its cap there. An ensemble's
#: share of the default cap binds of itself.
FULL: dict[str, tuple[str, dict[str, object]]] = {
    "hoeffding_tree_regressor_ridge": (
        "hoeffding_tree_regressor",
        {
            "leaf_prediction": "model",
            "leaf_model": "ridge",
            "grace_period": 50.0,
            "max_state_bytes": 13_000,
        },
    ),
    "hoeffding_tree_regressor_perceptron": (
        "hoeffding_tree_regressor",
        {"leaf_prediction": "model", "grace_period": 50.0, "max_state_bytes": 16_000},
    ),
    "hat_regressor": (
        "hat_regressor",
        {"leaf_prediction": "model", "grace_period": 50.0, "max_state_bytes": 30_000},
    ),
    "arf_regressor": (
        "arf_regressor",
        {"leaf_prediction": "model", "grace_period": 50.0, "max_state_bytes": 100_000},
    ),
    "amrules": (
        "amrules",
        {"n_min": 50.0, "pred_type": "model", "max_state_bytes": 16_000},
    ),
    "online_bagging_regressor_leveraging": GROWN["online_bagging_regressor_leveraging"],
}


@functools.cache
def _full_frame() -> pl.DataFrame:
    """The stream of ``_grown_frame``, longer, on weights of exactly 1."""
    n = 8_000
    rng = np.random.default_rng(11)
    x0, x1 = rng.normal(size=n), 1.0 + 2.0 * rng.normal(size=n)
    y = np.where(x0 > 0, 1.0 + 2.0 * x0 - x1, -2.0 + 0.5 * x1) + 0.3 * rng.normal(size=n)
    return pl.DataFrame({"x0": x0, "x1": x1, "y": y, "w": np.ones(n)})


@pytest.mark.parametrize("case", FULL)
def test_weights_in_any_unit_fill_a_cap_alike(case: str) -> None:
    """A learner at its cap: rows of weight 1 and the same rows of weight 3,
    0.1 or 1e-3 give the same predictions to rounding.

    A linear leaf keeps its rows' mean weight, which a saved state writes only
    where it is not 1. Counted against the cap where it is written, eight
    bytes a leaf, it put other leaves to sleep on weights of 1 than on the same
    stream in any other unit, and the trees and the ensemble here parted by up
    to 1.8 on a target of standard deviation 2.4."""
    kind, extra = FULL[case]
    df = _full_frame()

    def pred(by: float, **over: object) -> np.ndarray:
        spec = getattr(rp.spec, kind)(
            "m", targets=["y"], features=["x0", "x1"], weight="w", **(extra | over)
        )
        out = rp.ModelBank([spec]).fit_predict(df.with_columns(pl.col("w") * by))
        return out["m"].struct.field("pred_y").to_numpy()

    base = pred(1.0)
    assert not np.array_equal(base, pred(1.0, max_state_bytes=1 << 20), equal_nan=True), (
        "the cap does not bind"
    )
    for by in (3.0, 0.1, 1e-3):
        np.testing.assert_allclose(pred(by), base, rtol=0.0, atol=1e-9, err_msg=f"times {by}")


#: The trees that grow alternates (``alternate_share``), with the stream each
#: grows them on: ``_full_frame``'s, or one of ``_changing_frame``.
ALTERNATES: dict[str, tuple[str, str, dict[str, object]]] = {
    "regressor_mean": ("hoeffding_tree_regressor", "full", {}),
    "regressor_ridge": (
        "hoeffding_tree_regressor",
        "full",
        {"leaf_prediction": "model", "leaf_model": "ridge"},
    ),
    "regressor_ridge_capped": (
        "hoeffding_tree_regressor",
        "full",
        {"leaf_prediction": "model", "leaf_model": "ridge", "max_state_bytes": 30_000},
    ),
    "regressor_mean_steps": ("hoeffding_tree_regressor", "steps", {}),
    "regressor_ridge_grid": (
        "hoeffding_tree_regressor",
        "grid",
        {"leaf_prediction": "model", "leaf_model": "ridge"},
    ),
    "classifier_majority": (
        "hoeffding_tree_classifier",
        "labels",
        {"leaf_prediction": "majority"},
    ),
}


@functools.cache
def _changing_frame(stream: str) -> pl.DataFrame:
    """The sign of one feature sets the target, the other way round every
    1,500 rows. ``steps``: a target of -1, 0 and 1. ``grid``: features on a
    grid. ``labels``: a class, under weights of 1, 2 and 4."""
    n = 6_000
    rng = np.random.default_rng([{"steps": 0, "grid": 3, "labels": 1}[stream], 3])
    x0, x1 = rng.normal(size=n), 1.0 + 2.0 * rng.normal(size=n)
    if stream == "grid":
        x0, x1 = np.round(x0 * 4) / 4, np.round(x1 * 2) / 2
    sign = np.where((x0 > 0) ^ ((np.arange(n) // 1_500) % 2 == 1), 1.0, -1.0)
    if stream == "steps":
        y = np.clip(np.round(sign + 0.8 * rng.normal(size=n)), -1.0, 1.0)
    else:
        y = sign * (1.0 + x1) + 0.3 * rng.normal(size=n)
    w = rng.choice([1.0, 2.0, 4.0], n) if stream == "labels" else np.ones(n)
    df = pl.DataFrame({"x0": x0, "x1": x1, "y": y, "w": w})
    if stream == "labels":
        return df.with_columns(y=pl.Series(np.where(y > np.median(y), "a", "b")))
    return df


@pytest.mark.parametrize("case", ALTERNATES)
def test_weights_in_any_unit_swap_the_same_alternates(case: str) -> None:
    """A tree with alternates on rows at their weights and at 3, 0.1 or 1e-3
    times them: the same predictions to rounding, and as many alternates
    swapped in by every row.

    An alternate is read while it has won more than half of its race's weight,
    and at weights of 0.1 three rows won of six sum to a last bit over half of
    the six's sum: the read followed it there and not at weights of 1, and the
    ridge trees here parted by up to 3.4 on 49 of the 8,000 rows. A target of
    few values, features on a grid and a leaf of two classes at equal weight
    tie as exactly, in the residuals compared and in the class read."""
    kind, stream, extra = ALTERNATES[case]
    df = _full_frame() if stream == "full" else _changing_frame(stream)
    kw: dict[str, object] = {"grace_period": 50.0, "max_state_bytes": 1 << 20} | extra
    if kind == "hoeffding_tree_classifier":
        kw |= {"label": "y", "classes": ["a", "b"]}
    else:
        kw |= {"targets": ["y"]}

    def run(by: float) -> pl.DataFrame:
        spec = getattr(rp.spec, kind)("m", features=["x0", "x1"], weight="w", **kw)
        out = rp.ModelBank([spec]).fit_predict(df.with_columns(pl.col("w") * by))["m"]
        return out.struct.unnest()

    plain = run(1.0)
    kw |= {"alternate_share": 0.3, "emit_n_replaced": True}
    base = run(1.0)
    pred = [c for c in base.columns if c.startswith(("pred_", "p_"))]
    replaced = [c for c in base.columns if c.startswith("n_replaced")]
    assert pred and replaced
    assert not base.select(pred).equals(plain.select(pred)), "no alternate was read"
    if stream != "full":  # a stationary stream, where alternates lead and are not better
        assert base[replaced[0]].max() > 0, "no alternate was swapped in"
    for by in (3.0, 0.1, 1e-3):
        got = run(by)
        for c in [*pred, *replaced]:
            np.testing.assert_allclose(
                got[c].cast(pl.Float64).to_numpy(),
                base[c].cast(pl.Float64).to_numpy(),
                rtol=0.0,
                atol=1e-9,
                err_msg=f"{c}, times {by}",
            )
        if "class" in base.columns:
            assert got["class"].equals(base["class"], null_equal=True), f"class, times {by}"
