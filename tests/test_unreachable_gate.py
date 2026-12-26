"""The noise gate a spec's own settings keep shut on every row: told before
any row is read, and each way out it names opens the gate.

On a row clock (no clock column) with no weight column, row ``i``'s weight
is ``lam ** age_i`` at distinct whole ages, so Kish's size never reaches
``(1 + lam) / (1 - lam)``; under a window of ``W`` rows it is at most the
rows held. The bound statistic withholds a row while ``sqrt(1 + edf / (n -
edf - 1))`` is at or above ``max_error_inflation``, so a fit of ``p``
coefficients needs ``n > p + 1 + p / (max**2 - 1)``. A spec whose ceiling
is at or below that is told at its first learning call, and the test reads
the rows to see that no prediction comes, then takes each remedy the
message names at its figure and sees predictions come.
"""

from __future__ import annotations

import math
import re
import warnings

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

#: Where the message opens, before its figures.
SHUT = "can never be met, so every prediction stays withheld"


def frame(n: int, k: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, k))
    y = 1.0 + x @ np.arange(1, k + 1, dtype=float) + 0.5 * rng.standard_normal(n)
    cols = {f"x{j}": x[:, j] for j in range(k)}
    cols["y"] = y
    return pl.DataFrame(cols)


def run(spec: dict, df: pl.DataFrame) -> tuple[list[str | None], list[str]]:
    """Each row's ``withheld_reason`` and the readiness warnings that name
    the gate as shut."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = rp.ModelBank([spec]).fit_predict(df)
    told = [
        str(w.message)
        for w in caught
        if issubclass(w.category, rp.ReadinessWarning) and SHUT in str(w.message)
    ]
    return out["m"].struct.field("withheld_reason").cast(pl.String).to_list(), told


def figure(msg: str, pattern: str) -> float:
    found = re.search(pattern, msg)
    assert found, (pattern, msg)
    return float(found.group(1))


def ewridge(k: int, **kw) -> dict:
    return rp.spec.ewridge("m", targets=["y"], features=[f"x{j}" for j in range(k)], **kw)


def need_half_life(k: int, limit: float = math.sqrt(2.0)) -> float:
    """The half-life a row whose stream reaches the need of ``k`` features
    and the intercept: ``(1 + lam) / (1 - lam) = need``."""
    p = k + 1
    need = p + 1 + p / (limit * limit - 1)
    return 1.0 / -math.log2((need - 1) / (need + 1))


class TestBothSides:
    @pytest.mark.parametrize("limit", [None, 2.0])
    def test_a_half_life_just_below_is_told_and_never_predicts(self, limit):
        kw = {} if limit is None else {"max_error_inflation": limit}
        h = need_half_life(10, math.sqrt(2.0) if limit is None else limit)
        df = frame(800, 10)
        reasons, told = run(ewridge(10, half_life=0.99 * h, **kw), df)
        assert len(told) == 1, told
        assert told[0].startswith('spec "m": max_error_inflation = '), told[0]
        assert set(reasons) == {"above_max_error_inflation"}, set(reasons)
        reasons, told = run(ewridge(10, half_life=1.01 * h, **kw), df)
        assert told == []
        assert reasons[-1] is None

    def test_a_window_just_short_is_told_and_never_predicts(self):
        # 10 features and the intercept need more than 23 rows of equal
        # weight; under default closed="right", window_size=23 holds 22
        # learned rows at prediction time (23 under closed="both").
        df = frame(300, 10)
        reasons, told = run(ewridge(10, half_life=float("inf"), window_size=23.0), df)
        assert len(told) == 1, told
        assert set(reasons) == {"above_max_error_inflation"}, set(reasons)
        _, told = run(ewridge(10, half_life=float("inf"), window_size=24.0), df)
        assert told == []

    @pytest.mark.parametrize(
        ("closed", "shut_hl", "open_hl"),
        [
            ("right", [5.0, 8.0, 8.3, 8.63, 8.64, 8.71], 8.72),
            ("both", [5.0, 8.0, 8.63], 8.64),
        ],
    )
    def test_windowed_decay_kish_ceiling_is_announced_and_remedy_opens(
        self, closed: str, shut_hl: list[float], open_hl: float
    ):
        """PLAN 1137: windowed specs whose combined window+decay Kish ceiling
        stays below the need are announced, and the suggested half-life opens
        the gate on a real bank even with zero ridge."""
        df = frame(200, 10)
        for hl in shut_hl:
            reasons, told = run(ewridge(10, half_life=hl, window_size=40.0, closed=closed), df)
            assert len(told) == 1, (closed, hl, told)
            assert set(reasons) == {"above_max_error_inflation"}, (closed, hl, set(reasons))
            suggested = figure(told[0], r"ncrease half_life above ([0-9.]+[0-9])")
            assert suggested == pytest.approx(open_hl), (closed, hl, told[0])
        for kw in ({}, {"ridge": 0.0}):
            reasons, told = run(
                ewridge(10, half_life=open_hl, window_size=40.0, closed=closed, **kw), df
            )
            assert told == []
            assert reasons.count(None) > 50, (closed, kw, reasons[-20:])

    @pytest.mark.parametrize(
        "kw",
        [
            {"error_inflation_form": "in_sample"},
            {"max_error_inflation": float("inf")},
            {"clock": "t", "gap_cap": 10.0},
        ],
    )
    def test_the_gate_off_or_on_a_clock_says_nothing(self, kw):
        df = frame(200, 10).with_columns(t=pl.int_range(pl.len()).cast(pl.Float64))
        _, told = run(ewridge(10, half_life=2.0, **kw), df)
        assert told == []


class TestRemedies:
    """Each figure the message gives opens the gate on the same rows."""

    DF = frame(1500, 10)

    def told(self, **kw) -> str:
        reasons, told = run(ewridge(10, **kw), self.DF)
        assert len(told) == 1, told
        assert set(reasons) == {"above_max_error_inflation"}, set(reasons)
        return told[0]

    def opens(self, spec: dict, *, every_row: bool = True) -> None:
        """Not told, and predicting: on the last row, or, under a window,
        whose rule withholds a row of large leverage of its own, on some."""
        reasons, told = run(spec, self.DF)
        assert told == []
        if every_row:
            assert reasons[-1] is None, reasons[-20:]
        else:
            assert reasons.count(None) > len(reasons) // 4, reasons[-20:]

    def test_the_half_life(self):
        msg = self.told(half_life=5.0)
        self.opens(ewridge(10, half_life=figure(msg, r"ncrease half_life above ([0-9.]+[0-9])")))

    def test_the_lam(self):
        msg = self.told(lam=0.8)
        self.opens(ewridge(10, lam=figure(msg, r"ncrease lam above ([0-9.]+[0-9])")))

    def test_fewer_coefficients(self):
        msg = self.told(half_life=5.0)
        most = int(figure(msg, r"at most ([0-9]+) coefficients"))
        self.opens(ewridge(most - 1, half_life=5.0))

    def test_a_looser_limit(self):
        msg = self.told(half_life=5.0)
        limit = figure(msg, r"set max_error_inflation above ([0-9.]+[0-9])")
        # Kish's size only approaches its ceiling, so a hair above the figure.
        self.opens(ewridge(10, half_life=5.0, max_error_inflation=limit * 1.001))

    def test_the_window_and_the_in_sample_form(self):
        kw = {"half_life": float("inf"), "window_size": 22.0}
        msg = self.told(**kw)
        rows = figure(msg, r"ncrease window_size to at least ([0-9]+)")
        assert rows == 25
        assert 'set error_inflation_form to "in_sample"' in msg, msg
        self.opens(
            ewridge(10, half_life=float("inf"), window_size=rows, ridge=0.0), every_row=False
        )
        self.opens(ewridge(10, error_inflation_form="in_sample", **kw), every_row=False)

    def test_windowed_decay_window_remedy_opens(self):
        msg = self.told(half_life=8.3, window_size=40.0)
        w = figure(msg, r"increase window_size to at least ([0-9]+)")
        assert w == 48
        self.opens(ewridge(10, half_life=8.3, window_size=w), every_row=False)
        self.opens(ewridge(10, half_life=8.3, window_size=w, ridge=0.0), every_row=False)

    def test_windowed_underflow_half_life_is_announced_and_remedy_opens(self):
        """A half-life so small that ``lam`` underflows to ``0.0`` still
        announces both a 0-learned-row window (``window_size=1.0``) and a
        wider window (``window_size=40.0``), and names the opening half-life."""
        df = frame(200, 10)
        reasons_1, told_1 = run(ewridge(10, half_life=1e-10, window_size=1.0), df)
        assert len(told_1) == 1, told_1
        assert None not in reasons_1
        reasons_40, told_40 = run(ewridge(10, half_life=1e-10, window_size=40.0), df)
        assert len(told_40) == 1, told_40
        assert set(reasons_40) == {"above_max_error_inflation"}
        h = figure(told_40[0], r"ncrease half_life above ([0-9.]+[0-9])")
        assert h == pytest.approx(8.72)
        self.opens(ewridge(10, half_life=h, window_size=40.0), every_row=False)


class TestOtherModels:
    def test_ar(self):
        df = frame(600, 2)
        spec = rp.spec.ar("m", targets=["y"], features=["x0", "x1"], lags=5, half_life=4.0)
        reasons, told = run(spec, df)
        assert len(told) == 1 and "the model's 8 coefficients" in told[0], told
        # Withheld on every row, for whichever reason comes first.
        assert None not in reasons
        h = figure(told[0], r"ncrease half_life above ([0-9.]+[0-9])")
        spec = rp.spec.ar("m", targets=["y"], features=["x0", "x1"], lags=5, half_life=h)
        reasons, told = run(spec, df)
        assert told == [] and reasons[-1] is None

    def test_vector_ar(self):
        rng = np.random.default_rng(3)
        df = pl.DataFrame({c: rng.standard_normal(600) for c in ("a", "b", "c")})
        spec = rp.spec.vector_ar("m", targets=["a", "b", "c"], lags=2, half_life=3.0)
        reasons, told = run(spec, df)
        assert len(told) == 1 and "the model's 7 coefficients" in told[0], told
        assert None not in reasons
        h = figure(told[0], r"ncrease half_life above ([0-9.]+[0-9])")
        spec = rp.spec.vector_ar("m", targets=["a", "b", "c"], lags=2, half_life=h)
        reasons, told = run(spec, df)
        assert told == [] and reasons[-1] is None
