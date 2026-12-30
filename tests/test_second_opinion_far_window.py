"""A second opinion on a hard window after a value far off has left it:
``numpy``'s least squares and covariance on the rows still inside."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


def _weights(ages: np.ndarray, half_life: float) -> np.ndarray:
    return 0.5 ** (ages / half_life)


def _wls(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least squares with an intercept, on rows scaled by ``sqrt(w)``."""
    sw = np.sqrt(w)
    z = np.column_stack([np.ones(len(y)), x])
    return np.linalg.lstsq(z * sw[:, None], y * sw, rcond=None)[0]


class TestAFarTargetLeavesTheWindow:
    """A target value far off that has left a hard window leaves the fit of
    the rows still inside it: ``numpy.linalg.lstsq`` and ``numpy.cov`` on
    those rows. The window is the running sums less a snapshot, and the far
    value ``d`` leaves ``eps * d**2`` in the target's variance, all of it at
    ``1e9`` spreads, but ``eps * d`` in the covariances the slopes are read
    from. With the variance gone the covariances were read as 0 too: without
    a half-life every slope of ``ewridge`` and ``lasso`` was 0 from there on,
    and so were ``marginal``'s ``cov`` and ``beta``."""

    WINDOW = 60.0
    AT = 150

    def _frame(self, far: float) -> pl.DataFrame:
        rng = np.random.default_rng(981)
        n = 700
        x = rng.normal(size=(n, 2))
        y = 1.0 + x @ [0.8, -0.5] + rng.normal(0.0, 0.5, n)
        y[self.AT] += far
        return pl.DataFrame(
            {
                "t": np.cumsum(rng.uniform(0.5, 1.5, n)),
                "x0": x[:, 0],
                "x1": x[:, 1],
                "y": y,
                "g": ["a"] * n,
            }
        )

    @staticmethod
    def _spec(kind: str, **kw: Any) -> dict[str, Any]:
        common: dict[str, Any] = {"targets": ["y"], "features": ["x0", "x1"], **kw}
        if kind == "ewridge":
            return rp.spec.ewridge("m", ridge=1e-10, **common)
        return rp.spec.lasso("m", penalties=[1e-10], **common)

    @pytest.mark.parametrize("kind", ["ewridge", "lasso"])
    @pytest.mark.parametrize("half_life", [math.inf, 30.0])
    @pytest.mark.parametrize("clock", [False, True])
    @pytest.mark.parametrize("far", [1e6, 1e9, 1e11])
    def test_a_fit_is_least_squares_on_the_rows_left(self, kind, half_life, clock, far):
        df = self._frame(far)
        kw = {"clock": "t", "gap_cap": 1000.0} if clock else {}
        spec = self._spec(kind, half_life=half_life, window_size=self.WINDOW, min_weight=5, **kw)
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
        pred = out[next(c for c in out.columns if c.startswith("pred_y"))].to_numpy()
        t = df["t"].to_numpy() if clock else np.arange(len(df), dtype=float)
        x, y = df["x0", "x1"].to_numpy(), df["y"].to_numpy()
        for i in range(self.AT + 100, len(df), 23):
            age = t[i] - t[:i]
            keep = age < self.WINDOW
            b = _wls(x[:i][keep], y[:i][keep], _weights(age[keep], half_life))
            assert pred[i] == pytest.approx(b[0] + x[i] @ b[1:], abs=1e-7 + 1e-15 * far), i

    @pytest.mark.parametrize("half_life", [math.inf, 30.0])
    def test_a_marginal_pair_keeps_its_covariance(self, half_life):
        df = self._frame(1e9)
        spec = rp.spec.marginal(
            "m", features=["x0"], targets=["y"], half_life=half_life, window_size=self.WINDOW
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        pair = bank.marginal("m").row(0, named=True)
        age = (len(df) - 1.0) - np.arange(len(df))
        keep = age < self.WINDOW
        w = _weights(age[keep], half_life)
        x, y = df["x0"].to_numpy()[keep], df["y"].to_numpy()[keep]
        cov = np.cov(np.vstack([x, y]), aweights=w, ddof=0)
        assert pair["cov"] == pytest.approx(cov[0, 1], abs=1e-6)
        assert pair["beta"] == pytest.approx(cov[0, 1] / cov[0, 0], abs=1e-6)

    @pytest.mark.parametrize("kind", ["ewridge", "lasso"])
    def test_chunks_and_groups_read_the_same_fit(self, kind):
        """Whole, in chunks cut on each side of the row's leaving, and as one
        group of two beside a stream with no far value: to the bit, in every
        field a row has. ``coef`` and ``support_coef`` stand on a call's last
        row alone, so chunks give them on more rows."""

        def by_row(out: pl.Series) -> pl.DataFrame:
            return out.struct.unnest().drop("coef", "support_coef", strict=False)

        far, plain = self._frame(1e9), self._frame(0.0).with_columns(g=pl.lit("b"))
        kw = {"half_life": math.inf, "window_size": self.WINDOW, "min_weight": 5}
        whole = by_row(rp.ModelBank([self._spec(kind, **kw)]).fit_predict(far)["m"])
        bank = rp.ModelBank([self._spec(kind, **kw)])
        edges = [0, 1, 150, 151, 209, 210, 211, 212, 400, len(far)]
        parts = [bank.fit_predict(far[a:b])["m"] for a, b in itertools.pairwise(edges)]
        assert by_row(pl.concat(parts)).equals(whole, null_equal=True)
        both = pl.concat([far.with_row_index("i"), plain.with_row_index("i")]).sort("i", "g")
        grouped = rp.ModelBank([self._spec(kind, group="g", **kw)]).fit_predict(both)
        got = both.select("g").with_columns(grouped["m"]).filter(pl.col("g") == "a")["m"]
        assert by_row(got).equals(whole, null_equal=True)
