"""A row learned late counts as one row in every model.

Under ``label_clock`` a label may come after those of later rows, and its
row is then learned at ``weight * 0.5 ** (age / half_life)``, the weight it
would hold had its label come in order. A model that keeps the size of a
row's own weight (its decayed mean ``m = sum(a w) / sum(a)``, ``a`` a row's
decay) divides by it, so the row has to count as ``a`` there, not as a whole
row: otherwise a stream of weight 1 reads a mean under 1, and every penalty,
step and count formed over it is of lighter rows than the stream holds.

Two consequences are held on every kind that takes ``label_clock``:

- weights of 0 and 1 leave a mean of exactly 1, which a state does not
  write, however the labels fall;
- one factor on every weight moves no output, late rows or not, except for
  the kinds whose docs say that a weight counts (``test_weight_scale``).
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp
from test_times_contract import (
    KINDS,
    LABEL_CLOCK_AS,
    NO_LABEL_CLOCK,
    delayed,
    fit,
    frame,
    full,
    unnest,
)
from test_weight_scale import EXCEPTIONS

TIER = "mixed"

ESSENTIAL = ("pa", "glm", "ewridge")
#: Every kind that takes ``label_clock`` and a weight: ``seqtest`` takes none,
#: and ``random_cut_forest`` one of 0 or 1 alone.
LATE = [k for k in KINDS if (k not in NO_LABEL_CLOCK or k in LABEL_CLOCK_AS) and k != "seqtest"]
SCALED = [k for k in LATE if k not in EXCEPTIONS and k != "random_cut_forest"]

#: A mean weight a state writes only where it is not 1.
UNIT_KEYS = frozenset({"own_size", "prior_unit", "prior_tau", "unit", "sized"})


def _param(kind: str):
    if kind in ESSENTIAL:
        return kind
    return pytest.param(kind, marks=pytest.mark.extended(reason="late rows beyond three kinds"))


def stream(kind: str) -> pl.DataFrame:
    """``frame(kind)`` with weights of 0 and 1, a step past ``gap_cap``, and
    label delays of 0 to 40: a third of the labels come at one of a few
    times, so that a row releases several at once."""
    df = frame(kind)
    r = np.random.default_rng(17)
    n = len(df)
    t = df["t"].to_numpy() + np.where(np.arange(n) >= n // 2, 200.0, 0.0)
    delay = np.floor(r.random(n) * 41.0)
    known = t + delay
    known = np.where(r.random(n) < 1 / 3, np.ceil(known / 10.0) * 10.0, known)
    # The first row's label comes after the second's.
    known[0] = t[3]
    known[1] = t[1]
    return df.with_columns(t=t, lt=known, w=(np.arange(n) % 13 != 5).astype(float))


def spec(kind: str) -> dict[str, Any]:
    s = {**delayed(full(kind), "label_clock"), "weight": "w"}
    if s.get("half_life") is not None:
        s["half_life"] = [20.0, 80.0] if isinstance(s["half_life"], list) else 20.0
    s["model"] = {**s["model"], **LABEL_CLOCK_AS.get(kind, {})}
    return s


def unit_keys(state: Any) -> set[str]:
    """The ``UNIT_KEYS`` a state's document holds, at any depth."""
    if isinstance(state, dict):
        here = {k for k, v in state.items() if k in UNIT_KEYS and v not in (None, [])}
        return here.union(*(unit_keys(v) for v in state.values()))
    if isinstance(state, list):
        return set().union(*(unit_keys(v) for v in state))
    return set()


@pytest.mark.parametrize("kind", [_param(k) for k in LATE])
def test_unit_weights_leave_a_mean_weight_of_one(kind):
    df = stream(kind)
    bank = rp.ModelBank([spec(kind)], threads=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank.fit_predict(df)
    assert unit_keys(json.loads(bank.write_json())) == set()


@pytest.mark.parametrize("kind", [_param(k) for k in SCALED])
def test_a_factor_on_every_weight_moves_no_output(kind):
    df = stream(kind)
    a = unnest(fit([spec(kind)], df))
    b = unnest(fit([spec(kind)], df.with_columns(pl.col("w") * 1024.0)))
    moved = {}
    for f in a.columns:
        if not a.schema[f].is_numeric() or f.startswith("weight_sum"):
            continue
        x, y = (c[f].cast(pl.Float64).to_numpy() for c in (a, b))
        if not np.array_equal(np.isfinite(x), np.isfinite(y)):
            moved[f] = "rows"
        elif (gap := np.nanmax(np.append(np.abs(x - y) / (1e-9 + np.abs(x)), 0.0))) > 1e-9:
            moved[f] = float(gap)
    assert not moved
