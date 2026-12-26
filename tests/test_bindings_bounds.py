"""The compiled bindings at the edge of what they accept: an entry on
float32's own bound, lists of unequal lengths, a ridge no fit can take, and
the memory a dataset is sized against, and an instrument that is not finite."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import polars as pl
import pytest

import rheon.polars as rp
from rheon import _rheon as native
from rheon import gram as pg

TIER = "essential"


def _of_variance_near(scale: float) -> rp.ModelBank:
    """A bank whose one co-moment is ``scale ** 2``: two rows at ``±scale``,
    whose mean is 0."""
    bank = rp.ModelBank([rp.spec.ew_cov("c", features=["x"], stats=["var"], lam=1.0)])
    bank.fit_predict(pl.DataFrame({"x": [scale, -scale]}))
    return bank


def test_float32s_smallest_normal_number_is_handed_over_and_one_below_is_not() -> None:
    """``gram(dtype="float32")`` refuses an entry below float32's smallest
    normal number, 2⁻¹²⁶; that number itself keeps every digit."""
    tiny = np.finfo(np.float32).tiny
    bank = _of_variance_near(2.0**-63)
    (wide,) = bank.gram("c")
    assert wide["comoments"].tolist() == [[float(tiny)]]
    (narrow,) = bank.gram("c", dtype="float32")
    assert narrow["comoments"].dtype == np.float32
    assert narrow["comoments"].tolist() == [[float(tiny)]]
    with pytest.raises(ValueError, match="smaller in size than float32's smallest normal number"):
        _of_variance_near(2.0**-63 * (1 - 2.0**-20)).gram("c", dtype="float32")


@pytest.mark.parametrize(
    ("a", "b"),
    [([1.0], [1.0, 2.0]), ([1.0, 2.0], [1.0]), ([1.0], [1.0])],
    ids=["a", "b", "both"],
)
def test_a_special_function_refuses_lists_of_unequal_lengths(a: list[float], b: list[float]):
    with pytest.raises(ValueError, match="a, b and x have different lengths"):
        native.special_function("beta_inc", a, b, [0.25, 0.5])


@pytest.mark.parametrize("ridge", [-1.0, math.inf, -math.inf, math.nan])
def test_the_native_bounded_solve_refuses_a_ridge_no_fit_can_take(ridge: float) -> None:
    """``rheon.gram.solve`` checks its ridge first; the native solve, reached
    without that check, refuses the same values, wherever they stand."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(50, 2))
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": x @ [0.3, 0.7]})
    bank = rp.ModelBank([rp.spec.ewridge("r", targets=["y"], features=["x0", "x1"], lam=1.0)])
    bank.fit_predict(df)
    (g,) = bank.gram("r")
    icept = g["columns"].index("intercept")
    slots = [g["columns"].index(c) for c in ("x0", "x1")]

    def solve(ridges: list[float]) -> tuple[bytearray, list[bool]]:
        gin = pg._native_gram(np, g, icept)
        return native.gram_qp_solve(gin, 0, slots, icept, ridges, False, [0.0] * 2, [1.0] * 2)

    _, stopped_short = solve([0.0, 0.5])
    assert stopped_short == [False, False]
    with pytest.raises(ValueError, match="ridge must be finite and at least 0"):
        solve([0.5, ridge])


def test_the_memory_a_dataset_is_sized_against_is_this_machines() -> None:
    """``lightgbm_dataset(in_memory="auto")`` holds the data when it fits the
    memory available: more than the interpreter's own few megabytes, and no
    more than the machine has."""
    available = native.gbdt_available_memory()
    assert available > 1 << 20
    if sys.platform != "win32":
        assert available <= os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
@pytest.mark.parametrize("half_life", [None, 60.0])
def test_a_giacomini_white_instrument_that_is_not_finite_reads_as_a_missing_one(
    value: float, half_life: float | None
) -> None:
    """No instrument was known at such a row, so it has no statistic of its
    own and leaves the later rows' statistics finite."""
    n = 300
    draws = np.random.default_rng(8).normal(size=(3, n))
    at = [40, 41, 150]

    def run(hole: float | None) -> pl.DataFrame:
        z = [hole if i in at else float(v) for i, v in enumerate(draws[2])]
        df = pl.DataFrame(
            {
                "a": pl.DataFrame({"resid_y": draws[0]}).to_struct("a"),
                "b": pl.DataFrame({"resid_y": 1.5 * draws[1]}).to_struct("b"),
                "z": pl.Series(z, dtype=pl.Float64),
            }
        )
        return rp.eval.giacomini_white(
            df, a="a", b="b", targets=["y"], instruments=["z"], half_life=half_life
        ).drop("z", strict=False)

    got = run(value)
    assert got.equals(run(None))
    if half_life is None:
        assert got["n"][0] < n
        assert math.isfinite(got["gw"][0])
    else:
        stat = got["giacomini_white"].struct.field("gw_y")
        assert all(stat[i] is None for i in at)
        assert math.isfinite(stat[-1])
