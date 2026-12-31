"""A second opinion on a hard window after a value far off has left it:
``numpy``'s least squares and covariance on the rows still inside."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import polars as pl
import pytest

import rheon.gram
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
    the rows still inside it, and every spread read beside it:
    ``numpy.linalg.lstsq`` and ``numpy.cov`` on those rows. The window's sums
    are pooled from the rows inside and nothing is subtracted, so the far
    value ``d`` leaves no ``eps * d**2`` in the target's variance."""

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
            assert pred[i] == pytest.approx(b[0] + x[i] @ b[1:], abs=1e-9), i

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
        assert pair["cov"] == pytest.approx(cov[0, 1], abs=1e-12)
        assert pair["var_y"] == pytest.approx(cov[1, 1], abs=1e-12)
        assert pair["beta"] == pytest.approx(cov[0, 1] / cov[0, 0], abs=1e-12)

    @pytest.mark.parametrize("kind", ["ewridge", "lasso"])
    def test_chunks_and_groups_read_the_same_fit(self, kind):
        """Whole, in chunks cut on each side of the row's leaving, and as one
        group of two beside a stream with no far value: to the bit, in every
        field a row has. ``coef`` and ``support_coef`` stand on a call's last
        row alone, so chunks give them on more rows."""

        def by_row(out: pl.Series) -> pl.DataFrame:
            return out.struct.unnest().drop("coef", "support_coef", strict=False)

        far, plain = self._frame(1e9), self._frame(0.0).with_columns(g=pl.lit("b"))
        kw = {
            "half_life": math.inf,
            "window_size": self.WINDOW,
            "min_weight": 5,
            "emit_sigma": True,
            "emit_zscore": True,
            "conformal": 0.1,
        }
        whole = by_row(rp.ModelBank([self._spec(kind, **kw)]).fit_predict(far)["m"])
        bank = rp.ModelBank([self._spec(kind, **kw)])
        edges = [0, 1, 150, 151, 209, 210, 211, 212, 400, len(far)]
        parts = [bank.fit_predict(far[a:b])["m"] for a, b in itertools.pairwise(edges)]
        assert by_row(pl.concat(parts)).equals(whole, null_equal=True)
        both = pl.concat([far.with_row_index("i"), plain.with_row_index("i")]).sort("i", "g")
        grouped = rp.ModelBank([self._spec(kind, group="g", **kw)]).fit_predict(both)
        got = both.select("g").with_columns(grouped["m"]).filter(pl.col("g") == "a")["m"]
        assert by_row(got).equals(whole, null_equal=True)

    SPREADS = ("sigma", "zscore", "se_coef", "pred_std", "lo_", "hi_", "conformal_p")

    @pytest.mark.parametrize("kind", ["ewridge", "evidence", "lasso", "conformal"])
    @pytest.mark.parametrize("embargo", [0, 5])
    def test_every_field_is_that_of_the_stream_without_the_value(self, kind, embargo):
        """Once the far row has left the fit's window, and the errors of the
        fits it bent the spread's, a window later: the fit, its spreads, and
        what is read from them. All but the conformal radius, which steps on
        every row of the stream and so remembers the errors."""
        kw: dict[str, Any] = {
            "half_life": math.inf,
            "window_size": self.WINDOW,
            "min_weight": 5,
            "emit_sigma": True,
            "emit_zscore": True,
        }
        if embargo:
            kw |= {"embargo": float(embargo)}
        if kind == "ewridge":
            kw |= {"emit_se_coef": True}
        if kind == "conformal":
            kw |= {"conformal": 0.1, "emit_conformal_p": True}
        common: dict[str, Any] = {"targets": ["y"], "features": ["x0", "x1"], **kw}
        if kind == "evidence":
            spec = rp.spec.ewridge("m", evidence=True, **common)
        else:
            spec = self._spec("lasso" if kind == "lasso" else "ewridge", **kw)
        gone = self.AT + int(2 * self.WINDOW) + 2 * embargo + 5
        far = rp.ModelBank([spec]).fit_predict(self._frame(1e11))["m"].struct.unnest()[gone:]
        plain = rp.ModelBank([spec]).fit_predict(self._frame(0.0))["m"].struct.unnest()[gone:]
        assert sum(c.startswith(self.SPREADS) for c in far.columns) >= 2
        for name in far.columns:
            got, want = far[name], plain[name]
            assert got.null_count() == want.null_count(), name
            if name.startswith(("lo_", "hi_", "coverage", "conformal_p")):
                continue
            if got.dtype.is_nested():
                # A list stands on the call's last row.
                assert got[-1].to_list() == pytest.approx(want[-1].to_list(), abs=1e-9), name
            elif got.dtype.is_float():
                worst = (got - want).abs().max()
                assert worst is None or worst < 1e-9, (name, worst)

    def test_a_target_held_past_a_far_value_reads_a_spread_of_0(self):
        """The other side: held at one value over the window, its variance is
        0 and is reported so."""
        held = pl.when(pl.int_range(pl.len()) >= 300).then(2.5).otherwise(pl.col("y"))
        df = self._frame(1e9).with_columns(y=held)
        kw = {"half_life": math.inf, "window_size": self.WINDOW, "min_weight": 5}
        bank = rp.ModelBank([self._spec("ewridge", emit_sigma=True, **kw)])
        out = bank.fit_predict(df)["m"].struct.unnest()
        assert out["pred_y"][-1] == pytest.approx(2.5, abs=1e-6)
        assert out["sigma_y"][-1] == 0.0
        assert bank.gram("m")[0]["target_vars"].tolist() == [0.0]
        spec = rp.spec.marginal("m", features=["x0", "x1"], targets=["y"], **kw)
        marginal = rp.ModelBank([spec])
        marginal.fit_predict(df)
        assert marginal.marginal("m")["var_y"].to_list() == [0.0, 0.0]

    def test_the_moments_read_after_a_far_target_are_the_windows(self):
        """``gram()``, a fit solved from it, and ``marginal``'s table are
        those of the window's rows."""
        df = self._frame(1e9)
        kw = {"half_life": math.inf, "window_size": self.WINDOW, "min_weight": 5}
        bank = rp.ModelBank([self._spec("ewridge", **kw)])
        bank.fit_predict(df)
        gram = bank.gram("m")[0]
        n = int(self.WINDOW)
        x, y = df["x0", "x1"].to_numpy()[-n:], df["y"].to_numpy()[-n:]
        assert gram["target_vars"] == pytest.approx([np.var(y)], rel=1e-12)
        assert rheon.gram.solve(gram, target="y", ridge=0.0) == pytest.approx(
            _wls(x, y, np.ones(n)), abs=1e-10
        )
        spec = rp.spec.marginal("m", features=["x0", "x1"], targets=["y"], **kw)
        marginal = rp.ModelBank([spec])
        marginal.fit_predict(df)
        pairs = marginal.marginal("m")
        assert pairs["var_y"].to_list() == pytest.approx([np.var(y)] * 2, rel=1e-12)
        want = [np.corrcoef(x[:, j], y)[0, 1] for j in range(2)]
        assert pairs["corr"].to_list() == pytest.approx(want, abs=1e-12)
