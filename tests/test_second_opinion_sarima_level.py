"""What `sarima`'s start holds to ``max_se`` where its features carry a level
(PLAN 1133), against statsmodels.

A feature's coefficient is read in what the feature adds beyond a constant
one: its standard deviation where another feature is constant, its root mean
square where none is. With no constant feature the level the features carry
at their means, ``m' beta``, is held too. The standard errors here are
``SARIMAX``'s, from the exact likelihood of the same rows, whose information
shares no code with the start's; the unit of each is numpy's. The start is
tried each time the rows have grown by half, so it opens at the first try
whose standard errors pass: they pass there, and did not at the try before.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
import pytest
from statsmodels.tsa.statespace.sarimax import SARIMAX

from rheon import polars as rp

TIER = "essential"

MAX_SE = 0.1
#: How far `SARIMAX`'s standard errors, of the exact likelihood, may lie from
#: the conditional likelihood's over a few hundred rows.
APART = 0.05
ROWS = 5_000

Features = Callable[[np.random.Generator], np.ndarray]


def one(mean: float, spread: float) -> Features:
    return lambda rng: mean + spread * rng.standard_normal((ROWS, 1))


def three(rng: np.random.Generator) -> np.ndarray:
    return np.array([1.0, -2.0, 0.1]) * (1.0 + 0.5 * rng.standard_normal((ROWS, 3)))


def indicators(k: int) -> Features:
    """``k`` of them, each row in one: they sum to 1."""
    return lambda rng: np.eye(k)[rng.integers(k, size=ROWS)]


def beside_a_constant(rng: np.random.Generator) -> np.ndarray:
    return np.column_stack([np.full(ROWS, 2.0), 0.5 + rng.standard_normal(ROWS)])


#: The features, and which of them is the constant.
CASES: dict[str, tuple[Features, int | None]] = {
    "a constant": (one(1.0, 0.0), 0),
    "a spread of one part in 10,000": (one(1.0, 1e-4), None),
    "a spread of a tenth": (one(1.0, 0.1), None),
    "a spread of a half": (one(1.0, 0.5), None),
    "a spread of twice the mean": (one(1.0, 2.0), None),
    "three means and spreads": (three, None),
    "two indicators": (indicators(2), None),
    "seven indicators": (indicators(7), None),
    "beside a constant": (beside_a_constant, 0),
}


def stream(features: Features, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """An AR(1) of 0.5 about the sum of half of each feature."""
    rng = np.random.default_rng(seed)
    x = features(rng)
    e = rng.standard_normal(ROWS)
    u = np.empty(ROWS)
    last = 0.0
    for t in range(ROWS):
        last = 0.5 * last + e[t]
        u[t] = last
    return u + 0.5 * x.sum(axis=1), x


def opening(y: np.ndarray, x: np.ndarray) -> int:
    """The rows the start was fitted on: the first prediction is the next
    row's."""
    names = [f"x{i}" for i in range(x.shape[1])]
    df = pl.DataFrame({"y": y, **{n: x[:, i] for i, n in enumerate(names)}})
    spec = rp.spec.sarima(
        "s", targets=["y"], features=names, order=(1, 0, 0), max_se=MAX_SE, min_weight=0.0
    )
    out = rp.ModelBank([spec]).fit_predict(df)["s"].struct.field("pred_y")
    opened = out.is_not_null().arg_max()
    assert opened, "never opened"
    return opened


def largest(y: np.ndarray, x: np.ndarray, constant: int | None) -> tuple[float, float]:
    """The largest standard error the rule reads, in innovations; and the
    largest with every feature read in its standard deviation, the constant
    alone at its size, and no level."""
    k = x.shape[1]
    fit = SARIMAX(y, exog=x, order=(1, 0, 0)).fit(disp=0, cov_type="oim")
    cov = np.asarray(fit.cov_params())[:k, :k] / fit.params[-1]
    sd, rms, mean = x.std(axis=0), np.sqrt((x**2).mean(axis=0)), x.mean(axis=0)
    beside = np.array([constant is not None and i != constant for i in range(k)])
    se = np.sqrt(np.diag(cov))
    ruled = [*(se * np.where(beside, sd, rms)), fit.bse[k]]
    if constant is None:
        ruled.append(np.sqrt(mean @ cov @ mean))
    return max(ruled), max([*(se * np.where(sd > 0.0, sd, rms)), fit.bse[k]])


@pytest.mark.parametrize("case", CASES)
def test_a_start_opens_where_sarimax_knows_the_level(case: str) -> None:
    features, constant = CASES[case]
    y, x = stream(features, 3)
    n = opening(y, x)
    at, _ = largest(y[:n], x[:n], constant)
    before = int(n / 1.5)
    last, _ = largest(y[:before], x[:before], constant)
    assert at <= MAX_SE * (1.0 + APART), f"opened at {n}, {at}"
    assert last > MAX_SE * (1.0 - APART), f"opened at {n}, {last} at {before}"
