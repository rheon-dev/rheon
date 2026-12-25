"""A hard window without a half-life, after a value far outside the others has
left it (task 981): the fit of exactly the rows inside, by numpy and
statsmodels, where the running sums once kept the value's rounding for good."""

from typing import Any

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from rheon import polars as rp

TIER = "essential"

ROWS, WINDOW, WILD = 700, 100, 200
#: Three windows on: one for the value to leave, one for the rows rounded beside
#: it, in which a window may start over, and one to fill it.
SETTLED = WILD + 3 * WINDOW + 5


def stream(column: str, size: float) -> pl.DataFrame:
    rng = np.random.default_rng(981)
    a, b = rng.standard_normal((2, ROWS))
    y = 3.0 + a - 0.5 * b + 0.2 * rng.standard_normal(ROWS)
    df = pl.DataFrame({"t": np.arange(float(ROWS)), "a": a, "b": b, "y": y})
    value = pl.when(pl.int_range(pl.len()) == WILD).then(size).otherwise(pl.col(column))
    return df.with_columns(value.alias(column))


def run(spec: dict[str, Any], df: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()


CLOCK: dict[str, Any] = {
    "clock": "t",
    "gap_cap": 1e9,
    "half_life": float("inf"),
    "window_size": float(WINDOW),
}


@pytest.mark.parametrize("size", [1e6, 1e7, -1e9, 1e15])
@pytest.mark.parametrize("column", ["a", "y"])
def test_ewridge_is_least_squares_on_the_rows_inside(column: str, size: float):
    df = stream(column, size)
    every = {"max_rows_between_solves": 1}
    spec = rp.spec.ewridge("m", targets=["y"], features=["a", "b"], ridge=0.0, **every, **CLOCK)
    out = run(spec, df)
    x = sm.add_constant(df.select("a", "b").to_numpy())
    y = df["y"].to_numpy()
    for i in range(SETTLED, ROWS, 20):
        # Row ``i`` reads the rows under a window old at its own stamp.
        inside = slice(i - WINDOW + 1, i)
        want = sm.OLS(y[inside], x[inside]).fit().params @ x[i]
        assert out["weight_sum"][i] == WINDOW - 1
        assert abs(out["pred_y"][i] - want) < 1e-6, (i, out["pred_y"][i], want)


@pytest.mark.parametrize("size", [1e6, 1e7, -1e9, 1e15])
def test_ew_cov_is_the_covariance_of_the_rows_inside(size: float):
    df = stream("a", size)
    out = run(rp.spec.ew_cov("m", features=["a", "b"], stats=["mean", "cov"], **CLOCK), df)
    x = df.select("a", "b").to_numpy()
    for i in range(SETTLED, ROWS, 20):
        inside = x[i - WINDOW + 1 : i]
        assert np.allclose(
            [out["mean_a"][i], out["mean_b"][i]], inside.mean(axis=0), atol=1e-9, rtol=0
        )
        assert abs(out["cov_a_b"][i] - np.cov(inside.T)[0, 1]) < 1e-9, i


def test_a_value_of_weight_zero_costs_the_window_nothing():
    df = stream("a", 1e12)
    df = df.with_columns(w=(pl.col("a").abs() < 1e6).cast(pl.Float64))
    spec = rp.spec.ew_cov("m", features=["a", "b"], stats=["cov"], weight="w", **CLOCK)
    out = run(spec, df)
    assert out["weight_sum"][WINDOW + 1 :].min() >= WINDOW - 2
