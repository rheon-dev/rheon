"""Every named choice of every spec builder is saved, loaded and goes on.

The per-kind sweeps (``test_every_kind.py``, ``test_state_json_every_kind.py``)
build one spec a kind, its default choices, and the frozen fixtures of
``rheon-core`` build models at the core's defaults and not the builders'. A
choice whose state differs only at a builder's own defaults fell between them:
``glm(family="binomial", link="probit")`` wrote a state its own loader refused
as damaged, since ``standardize`` is on in the builder and off in the core,
and the state holds one more sum under it.

So the choices are read off the builders' signatures, each ``Literal`` and
``bool`` a builder takes of its own (the settings every builder shares are
``test_state_json_every_kind.py``'s), and a new kind or choice joins the day
it is written. Each is built with everything else at its default, and each two
together, since one often needs the other (a probit link, the binomial
family); what a choice needs beside it that is no choice, a window or a
level, is in ``BESIDE``, and a choice no spec here reaches fails. The bank is
what a user holds: ``ModelBank``, ``save_bytes``, ``load_bytes``. It is cut on
the third row, where a start still waits, and half way; the loaded bank must
save the same bytes and go on to the bit.
"""

from __future__ import annotations

import inspect
import itertools
import math
import types
import typing

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp
from test_every_kind import frame_for
from test_model_registry import MINIMAL

TIER = "essential"

CUTS = (3, 120)

#: What some choices of a kind need set beside them (``None`` leaves out what
#: the kind's minimal spec sets): each is built alone and under every choice.
BESIDE: dict[str, list[dict[str, object]]] = {
    "audit": [{"distinct_window_size": 40.0, "distinct_precision": 10}],
    "bocpd": [{"hazard_k": 2, "hazard_p": 0.05}],
    "dcc": [
        {"margins": "garch", "alpha": None, "beta": None},
        {"gamma": 0.02},
    ],
    "deco": [{"alpha": 0.05, "beta": 0.9}],
    "ew_class": [
        {"precision_prior": None},
        {"precision_prior": None, "likelihood": "categorical", "n_categories": [3]},
    ],
    "ewridge": [{"coef_prior": "prior", "prior_weight": 5.0}],
    "glm": [{"alpha": 0.5}],
    "hmm": [
        {"targets": ["y"]},
        {
            "means": [-1.0, 0.0, 1.0, 0.0],
            "covs": [1.0, 0.0, 0.0, 1.0] * 2,
        },
    ],
    "hoeffding_tree_classifier": [{"alternate_share": 0.5}],
    "hoeffding_tree_regressor": [{"alternate_share": 0.5}, {"leaf_interval": 0.9}],
    "holt": [
        {"seasonal_periods": 4, "start": "heuristic"},
        {"initial_level": [0.0], "initial_trend": [0.0]},
    ],
    "kalman": [
        {"smooth_lag": 3},
        {"coef_half_life": None, "q": [1e-3, 1e-3], "filter": "ekf"},
        {"coef_half_life": None, "q": [1e-3, 1e-3], "filter": "ukf"},
        {"coef_half_life": None, "q": [1e-3, 1e-3], "filter": "ukf", "ukf_rule": "merwe"},
        {"coef_half_life": None, "q": [1e-3, 1e-3], "filter": "ekf", "obs_var": 0.5},
        {"coef_half_life": None, "q": [1e-3, 1e-3], "filter": "ukf", "obs_var": 0.5},
    ],
    "kmeans": [{"centers": [[-1.0, 0.0], [1.0, 0.0]]}],
    "knn_regressor": [{"aggregation": "rbf", "epsilon": 1.0}],
    "marginal": [{"bins": 4}, {"lags": [1, 2]}, {"lags": [1, 2], "window_size": 40.0}],
    "rcov": [{"spot_bandwidth": 10.0}],
    "sgd": [{"quantile": 0.5}, {"learning_rate": None, "l2": 1e-3}],
}


#: A window beside the kind's decay, and in place of whatever else forgets.
_WINDOWS: list[dict[str, object]] = [
    {"window_size": 40.0},
    {"window_size": 40.0, "half_life": math.inf},
    {"window_size": 40.0, "half_life": None, "window_rows": None},
]


def _values(hint: object) -> list[object]:
    """The named values a type hint admits: a ``Literal``'s, ``bool``'s two."""
    origin = typing.get_origin(hint)
    if origin is typing.Literal:
        return list(typing.get_args(hint))
    if origin in (typing.Union, types.UnionType):
        return [v for part in typing.get_args(hint) for v in _values(part)]
    return [False, True] if hint is bool else []


def choices(kind: str) -> list[tuple[str, object]]:
    """Each ``(parameter, value)`` ``kind``'s builder names and does not take
    by default."""
    builder = getattr(rp.spec, kind)
    hints = typing.get_type_hints(builder)
    return [
        (name, value)
        for name, p in inspect.signature(builder).parameters.items()
        if name not in MINIMAL[kind]
        for value in _values(hints.get(name))
        if value != p.default
    ]


def beside(kind: str) -> list[dict[str, object]]:
    """The settings ``kind``'s choices are built beside: none, the entries of
    ``BESIDE``, and a window where the builder takes one."""
    window = "window_size" in inspect.signature(getattr(rp.spec, kind)).parameters
    return [{}, *BESIDE.get(kind, []), *(_WINDOWS if window else [])]


def specs(kind: str) -> tuple[list[tuple[dict[str, object], dict]], set[tuple[str, object]]]:
    """``kind`` with every one and every two of its choices the builder
    accepts, and the choices it accepted in none."""
    kw = {"targets": ["y"], "features": ["x0"], "half_life": 50.0, **MINIMAL[kind]}
    named = choices(kind)
    built, seen = [], set()
    some = [(), *((c,) for c in named), *itertools.combinations(named, 2)]
    for with_, chosen in itertools.product(beside(kind), some):
        more = {**with_, **dict(chosen)}
        if any(more[name] != value for name, value in chosen):
            continue
        try:
            given = {k: v for k, v in {**kw, **more}.items() if v is not None}
            spec = getattr(rp.spec, kind)("m", **given)
            rp.ModelBank([spec])
        except ValueError:
            continue
        built.append((more, spec))
        seen |= set(chosen) | {c for c in named if with_.get(c[0]) == c[1]}
    return built, set(named) - seen


def rows_for(kind: str, more: dict[str, object]) -> pl.DataFrame:
    """``frame_for``'s rows, the target one the family or the loss takes:
    positive reals, or 0 and 1; and ``ewridge``'s column of a prior fit."""
    df = frame_for(kind).with_columns(prior=pl.lit([0.0, 1.0]))
    if {"gamma", "inverse_gaussian", "lognormal", "weibull", "mul"} & set(map(str, more.values())):
        rng = np.random.default_rng(12)
        mean = np.exp(0.3 * df["x0"].to_numpy())
        return df.with_columns(y=pl.Series(mean * rng.gamma(3.0, 1 / 3.0, df.height)))
    if {more.get("family"), more.get("loss")} & {"binomial", "poisson", "tweedie", "logistic"}:
        return df.with_columns(y=(df["y"] > 0).cast(pl.Float64))
    return df


@pytest.mark.parametrize("kind", sorted(MINIMAL))
def test_every_choice_loads_what_it_saves_and_goes_on(kind: str) -> None:
    built, unreached = specs(kind)
    assert not unreached, f"no spec here takes {unreached}: add what each needs to BESIDE"
    broken = []
    for more, spec in built:
        df = rows_for(kind, more)
        for cut in CUTS:
            a = rp.ModelBank([spec])
            a.fit_predict(df[:cut])
            saved = a.save_bytes()
            try:
                b = rp.ModelBank.load_bytes(saved, specs=[spec])
            except ValueError as e:
                broken.append((more, cut, str(e)[:120]))
                continue
            if b.save_bytes() != saved:
                broken.append((more, cut, "saves other bytes"))
            ra, rb = a.fit_predict(df[cut:]), b.fit_predict(df[cut:])
            if not ra.equals(rb, null_equal=True) or a.save_bytes() != b.save_bytes():
                broken.append((more, cut, "goes on otherwise"))
    assert not broken, broken
