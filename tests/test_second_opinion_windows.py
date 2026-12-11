"""Windowed models held to third-party libraries at the window's edge
(task 278, batch 10).

At ``half_life = inf`` every row inside a window weighs its own weight and
no prior fades, so a windowed model is a batch computation on a set of rows
a library can be handed:

- ``ewridge`` at ridge 0 is weighted least squares over the rows inside,
  which statsmodels' ``RollingWLS`` computes over a fixed count of rows.
  On the row-number clock (no clock column) a row's age is the number of
  rows behind the row read, where the window is cut (PLAN 688), so
  ``window_size = W`` keeps the last ``W - 1`` rows learned under
  ``closed="right"`` (age less than ``W``) and the last ``W`` under
  ``"both"`` (age at most ``W``): ``RollingWLS`` with ``window=W - 1`` or
  ``W``.
- ``ew_class`` is a Gaussian per class over the rows inside:
  ``scipy.stats.multivariate_normal`` of numpy's class means and
  population covariances.
- ``marginal``'s table is numpy's weighted mean, covariance, correlation and
  slope of the rows inside.

Each test runs ``closed="right"`` and ``"both"`` on an integer clock, where a
row sits exactly one window back on every row, and shows that the two
oracles part by far more than the tolerance, so the edge is what it reads.
A row is scored with the state the rows before it left, its window cut at
its own clock: the rows before row ``i`` whose age at row ``i`` is inside.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.stats import multivariate_normal
from statsmodels.regression.rolling import RollingWLS

from rheon import polars as rp

TIER = "mixed"

GRID = pytest.mark.extended(reason="a grid over the window's edge, size and shape")
CLOSED = ["right", "both"]


def _rows_inside(window: float, closed: str) -> int:
    """How many learned rows a window of ``window`` rows keeps on the
    row-number clock at the row read, once the stream is longer than it: the
    row read is one row past the newest learned row (PLAN 688)."""
    return int(window) - 1 + (1 if closed == "both" else 0)


def _ages_inside(ages: np.ndarray, window: float, closed: str) -> np.ndarray:
    return ages < window if closed == "right" else ages <= window


class TestEwRidgeIsRollingWLS:
    """``ewridge`` at ``half_life = inf`` and ``ridge = 0``, solved after
    every row, against ``RollingWLS`` on the same weighted rows: the
    prediction on row ``i`` is the rolling fit ending at row ``i - 1``
    applied to row ``i``'s features. Checked from the first row whose window
    is full, so both are the fit of the same count of rows."""

    N = 400

    def _frame(self, seed: int = 5) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((self.N, 2)) * [1.0, 3.0] + [0.5, -2.0]
        # A slope that drifts, so each window's fit is its own and the row
        # at the edge moves it.
        slope = np.linspace(-1.0, 2.0, self.N)
        y = 1.0 + slope * x[:, 0] - 0.5 * x[:, 1] + 0.4 * rng.standard_normal(self.N)
        w = rng.uniform(0.5, 2.0, self.N)
        return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y, "w": w})

    def _oracle(self, df: pl.DataFrame, rows: int) -> np.ndarray:
        """Row ``i``'s prediction from the rolling fit of the ``rows`` rows
        ending at ``i - 1``; NaN before the first full window."""
        z = np.column_stack([np.ones(df.height), df.select(["x0", "x1"]).to_numpy()])
        params = RollingWLS(df["y"].to_numpy(), z, window=rows, weights=df["w"].to_numpy())
        params = params.fit(params_only=True).params
        pred = np.full(df.height, np.nan)
        pred[1:] = np.einsum("ik,ik->i", params[:-1], z[1:])
        return pred

    @pytest.mark.parametrize(
        ("window", "closed", "standardize"),
        [
            pytest.param(37.0, "both", False, id="37-both"),
            pytest.param(37.0, "right", False, id="37-right", marks=GRID),
            pytest.param(8.0, "both", False, id="8-both", marks=GRID),
            pytest.param(8.0, "right", False, id="8-right", marks=GRID),
            pytest.param(120.0, "both", True, id="120-both-std", marks=GRID),
            pytest.param(120.0, "right", True, id="120-right-std", marks=GRID),
        ],
    )
    def test_pred_is_the_rolling_wls_of_the_rows_inside(self, window, closed, standardize):
        df = self._frame()
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            ridge=0.0,
            half_life=float("inf"),
            window_size=window,
            closed=closed,
            standardize=standardize,
            solve_every=0,
            weight="w",
            min_weight=0.0,
            # Every row of a full window served, as `RollingWLS` predicts
            # it: an eight-row window holds rows whose own leverage passes
            # the noise gate's default (one per coefficient's worth of
            # estimation variance), which would withhold them.
            max_error_inflation=float("inf"),
        )
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
        rows = _rows_inside(window, closed)
        want = self._oracle(df, rows)
        got = out["pred_y"].to_numpy()
        full = np.arange(df.height) >= rows + 1
        # weight_sum is the weight of the rows inside, read before the row.
        w = df["w"].to_numpy()
        held = np.array([w[max(0, i - rows) : i].sum() for i in range(df.height)])
        np.testing.assert_allclose(out["weight_sum"].to_numpy(), held, rtol=1e-12, atol=1e-12)
        # Measured 2026-10-25: at most 2.6e-13 relative to 1 + |pred| over the
        # grid (8-both); 1e-9 is the tolerance.
        err = np.abs(got[full] - want[full]) / (1.0 + np.abs(want[full]))
        print(f"window {window} {closed} standardize={standardize}: max err {err.max():.2e}")
        assert err.max() < 1e-9, err.max()
        # The other edge is another fit: the row exactly a window back moves
        # the prediction by far more than the tolerance.
        other = self._oracle(df, _rows_inside(window, "right" if closed == "both" else "both"))
        both = full & np.isfinite(other)
        assert np.abs(other[both] - want[both]).max() > 1e-4

    def test_no_row_on_the_edge_makes_both_edges_one(self):
        """On a clock where no row is ever exactly one window behind the
        row read, ``"both"`` and ``"right"`` keep the same rows: every
        output is the same to the bit."""
        df = self._frame().with_columns(t=pl.int_range(pl.len()).cast(pl.Float64) * 0.7 + 0.05)
        t = df["t"].to_numpy()
        window = 26.0
        assert not any((t[i] - t[:i] == window).any() for i in range(len(t)))

        def run(closed: str) -> pl.DataFrame:
            spec = rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0", "x1"],
                ridge=0.0,
                clock="t",
                gap_cap=1e6,
                half_life=40.0,
                window_size=window,
                closed=closed,
                solve_every=0,
                weight="w",
                min_weight=0.0,
            )
            return rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()

        right, both = run("right"), run("both")
        for f in ("pred_y", "resid_y", "weight_sum"):
            assert right[f].equals(both[f]), f


def _class_rows(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two features whose covariance changes halfway, and a label from a
    tilted line, so each class's moments inside a window are their own."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (n, 2))
    early = np.arange(n) < n // 2
    x[early] = x[early] @ np.array([[3.0, 1.2], [0.0, 1.5]])
    labels = np.where(x[:, 0] + 0.5 * x[:, 1] + 0.3 * rng.standard_normal(n) > 0.0, "a", "b")
    return x, labels


class TestEwClassIsScipysGaussianAtTheEdge:
    """``ew_class`` at ``half_life = inf`` with a tiny precision prior: each
    row's ``p_a`` is the posterior of the two classes' Gaussians over the
    rows inside the window, by ``scipy.stats.multivariate_normal``, with the
    class prior each class's share of those rows. ``closed="both"`` keeps
    the row exactly a window back, which on this stream moves ``p_a`` by
    up to about 0.1 (the inventory's probe: 0.0897)."""

    PRIOR = 1e-12
    WINDOW = 80.0

    @pytest.mark.parametrize(
        ("shape", "closed"),
        [
            pytest.param("full", "both", id="full-both"),
            *[
                pytest.param(s, c, id=f"{s}-{c}", marks=GRID)
                for s in ("full", "diag", "tied")
                for c in CLOSED
                if (s, c) != ("full", "both")
            ],
        ],
    )
    def test_p_is_the_scipy_posterior_of_the_rows_inside(self, shape, closed):
        n = 400
        x, labels = _class_rows(n, seed=21)
        spec = rp.spec.ew_class(
            "m",
            features=["x0", "x1"],
            label="c",
            classes=["a", "b"],
            covariance_type=shape,
            precision_prior=self.PRIOR,
            half_life=float("inf"),
            window_size=self.WINDOW,
            closed=closed,
            min_weight=0,
        )
        df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "c": labels})
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()

        def posterior(i: int, edge: str) -> float:
            # The window cut at row i, the row read (PLAN 688).
            keep = _ages_inside(i - np.arange(i), self.WINDOW, edge)
            rows, lab = x[:i][keep], labels[:i][keep]
            means, covs, priors = [], [], []
            for c in ("a", "b"):
                rc = rows[lab == c]
                means.append(rc.mean(axis=0))
                covs.append(np.cov(rc.T, ddof=0) + self.PRIOR * np.eye(2))
                priors.append(len(rc) / len(rows))
            if shape == "diag":
                covs = [np.diag(np.diag(cv)) for cv in covs]
            elif shape == "tied":
                pooled = priors[0] * covs[0] + priors[1] * covs[1]
                covs = [pooled, pooled]
            logp = np.array(
                [
                    np.log(priors[c]) + multivariate_normal(means[c], covs[c]).logpdf(x[i])
                    for c in range(2)
                ]
            )
            p = np.exp(logp - logp.max())
            return float(p[0] / p.sum())

        other = "right" if closed == "both" else "both"
        apart = 0.0
        for i in range(100, n, 3):
            want = posterior(i, closed)
            # Measured 2026-10-25: at most 6.9e-13 from scipy over the grid,
            # an error that scales with the prior (6.9e-10 at a prior of
            # 1e-9, where the precision prior's form is what parts them);
            # 1e-10 is the bound.
            assert out["p_a"][i] == pytest.approx(want, abs=1e-10), (shape, closed, i)
            apart = max(apart, abs(posterior(i, other) - want))
        print(f"{shape} {closed}: the other edge moves p_a by up to {apart:.3g}")
        assert apart > 1e-4, apart


class TestMarginalTableIsNumpyAtTheEdge:
    """``marginal``'s table, read after the last row, is numpy's weighted
    mean, population variance, covariance, correlation and slope of the rows
    inside the window, each at ``w * 0.5 ** (age / half_life)``. Under
    ``closed="both"`` the row exactly a window behind the last is one of
    them; before task 278 (batch 10) only ``weight_sum`` was checked there."""

    @pytest.mark.parametrize(
        ("window", "closed"),
        [
            pytest.param(70.0, "both", id="70-both"),
            pytest.param(70.0, "right", id="70-right", marks=GRID),
            pytest.param(9.0, "both", id="9-both", marks=GRID),
            pytest.param(9.0, "right", id="9-right", marks=GRID),
        ],
    )
    def test_the_table_is_numpy_of_the_rows_inside(self, window, closed):
        rng = np.random.default_rng(11)
        n, half_life = 400, 25.0
        u = rng.normal(0.0, 1.0, n)
        x = 3.0 + u
        y = -1.0 + 2.0 * u * np.linspace(0.2, 1.5, n) + rng.normal(0.0, 0.4, n)
        wt = rng.uniform(0.5, 2.0, n)
        df = pl.DataFrame({"x": x, "y": y, "w": wt})
        spec = rp.spec.marginal(
            "m",
            features=["x"],
            targets=["y"],
            half_life=half_life,
            window_size=window,
            closed=closed,
            weight="w",
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        pair = bank.marginal("m").row(0, named=True)

        def table(edge: str) -> dict[str, float]:
            ages = (n - 1) - np.arange(n)
            keep = _ages_inside(ages, window, edge)
            w = wt[keep] * 0.5 ** (ages[keep] / half_life)
            cov = np.cov(np.vstack([x[keep], y[keep]]), aweights=w, ddof=0)
            return {
                "weight_sum": w.sum(),
                "mean_x": np.average(x[keep], weights=w),
                "mean_y": np.average(y[keep], weights=w),
                "var_x": cov[0, 0],
                "var_y": cov[1, 1],
                "cov": cov[0, 1],
                "corr": cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]),
                "beta": cov[0, 1] / cov[0, 0],
            }

        want, other = table(closed), table("both" if closed == "right" else "right")
        for key, value in want.items():
            # Measured 2026-10-25: at most 4.4e-15 relative; 1e-11 is the bound.
            assert pair[key] == pytest.approx(value, rel=1e-11, abs=1e-12), key
        moved = max(abs(other[k] - want[k]) / (1 + abs(want[k])) for k in want)
        print(f"window {window} {closed}: the other edge moves the table by up to {moved:.3g}")
        assert moved > 1e-4, moved


def _window(
    ages: np.ndarray, half_life: float, window: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """The rows a window keeps, under the default ``closed="right"``, and
    their weights."""
    keep = np.ones(ages.shape, bool) if window is None else ages < window
    return keep, 0.5 ** (ages[keep] / half_life)


def _read_window(i: int, half_life: float, window: float | None) -> tuple[np.ndarray, np.ndarray]:
    """The rows ``0 .. i - 1`` the window row ``i`` reads keeps, and their
    weights, on the row-count clock: the window is cut at row ``i``'s own
    clock (PLAN 688), so a row is inside while ``i - j < window``, and its
    weight is aged from the newest learned row, ``i - 1``."""
    rows = np.arange(i)
    keep = np.ones(i, bool) if window is None else (i - rows) < window
    return keep, 0.5 ** (((i - 1) - rows)[keep] / half_life)


def _regime_rows(n: int, seed: int) -> np.ndarray:
    """Two features whose covariance changes at row ``n // 2`` -- a wide,
    tilted cloud, then a narrow one -- so the whole history's covariance and
    a window's disagree, which is what a live read under a window shows up
    as."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, (n, 2))
    early = np.arange(n) < n // 2
    x[early] = x[early] @ np.array([[3.0, 1.2], [0.0, 1.5]])
    return x


# Moved from test_second_opinion.py, which is near the size a source file
# may reach.
class TestWindowedGaussian:
    """C12 and C14, the review's T-S6 and T-S8. At ``half_life = inf`` every row
    inside the window weighs 1 and the precision prior does not fade, so a
    windowed ``ew_class`` and ``ew_cov`` are plain Gaussian computations on the
    rows the window keeps: ``scipy.stats.multivariate_normal`` for the class
    densities, ``scipy.spatial.distance.mahalanobis`` for the distance, and
    ``numpy.linalg.eigh`` for the components -- each fed the in-window mean
    and population covariance from ``numpy``.

    C12: the ``full`` shape factorized the *live* class covariance while
    scoring against the windowed mean. C14: ``mahal`` and the PCA refresh read
    the live accumulator. ``diagonal`` and ``shared`` (which read the view)
    and ``window_size=None`` are the controls. The covariance changes halfway, so
    the whole history and the window disagree by construction."""

    WINDOW, PRIOR = 80.0, 1e-9

    @pytest.mark.parametrize("window", [None, 80.0])
    @pytest.mark.parametrize("shape", ["full", "diag", "tied"])
    def test_ew_class_is_the_scipy_gaussian_of_the_rows_inside_the_window(self, shape, window):
        """And ``coef``, the class means, is ``numpy``'s mean of each class's
        rows inside the window, on the row before: the whole history's
        means stood there beside the windowed densities (review round 4,
        CE1). ``coef`` is read after the row is learned, from the window
        that row's own read cut (PLAN 688): one row older at the edge than
        the window the next row reads."""
        from scipy.stats import multivariate_normal

        n = 400
        x = _regime_rows(n, seed=21)
        labels = np.where(x[:, 0] + 0.5 * x[:, 1] > 0.0, "a", "b")
        spec = rp.spec.ew_class(
            "m",
            features=["x0", "x1"],
            label="c",
            classes=["a", "b"],
            covariance_type=shape,
            precision_prior=self.PRIOR,
            half_life=float("inf"),
            window_size=window,
            min_weight=0,
            coef_every=0,
        )
        df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "c": labels})
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
        for i in range(250, n, 17):
            keep, _ = _read_window(i, float("inf"), window)
            rows, lab = x[:i][keep], labels[:i][keep]
            means, covs, priors = [], [], []
            for c in ("a", "b"):
                rc = rows[lab == c]
                means.append(rc.mean(axis=0))
                covs.append(np.cov(rc.T, ddof=0) + self.PRIOR * np.eye(2))
                priors.append(len(rc) / len(rows))
            if shape == "diag":
                covs = [np.diag(np.diag(cv)) for cv in covs]
            elif shape == "tied":
                pooled = priors[0] * covs[0] + priors[1] * covs[1]
                covs = [pooled, pooled]
            logp = np.array(
                [
                    np.log(priors[c]) + multivariate_normal(means[c], covs[c]).logpdf(x[i])
                    for c in range(2)
                ]
            )
            p = np.exp(logp - logp.max())
            p /= p.sum()
            assert out["p_a"][i] == pytest.approx(p[0], abs=1e-9), (shape, i)
            # `coef` after row i - 1 is the class means of the rows through
            # i - 1 inside the window cut at row i - 1, where its read cut it.
            kept, _ = _window((i - 1) - np.arange(i), float("inf"), window)
            rows_c, lab_c = x[:i][kept], labels[:i][kept]
            coef = [rows_c[lab_c == c].mean(axis=0) for c in ("a", "b")]
            np.testing.assert_allclose(
                out["coef"][i - 1].to_list(), np.concatenate(coef), rtol=0, atol=1e-9
            )

    @pytest.mark.parametrize("window", [None, 80.0])
    def test_ew_cov_mahal_and_components_are_scipy_and_numpy_of_the_window(self, window):
        from scipy.spatial.distance import mahalanobis

        n = 400
        x = _regime_rows(n, seed=22)
        spec = rp.spec.ew_cov(
            "m",
            features=["x0", "x1"],
            stats=["mean", "mahal"],
            precision_prior=self.PRIOR,
            pca=1,
            pca_every=1,
            half_life=float("inf"),
            window_size=window,
            min_weight=0,
        )
        out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1]}))
        out = out["m"].struct.unnest()
        for i in range(250, n, 17):
            keep, _ = _read_window(i, float("inf"), window)
            rows = x[:i][keep]
            # `bias=False`, the default: on unit rows with no decay the
            # correction is `ddof=1`, and it scales the ridge with the
            # co-moments, a change below the tolerance at this prior.
            mean, cov = rows.mean(axis=0), np.cov(rows.T, ddof=1)
            want = mahalanobis(x[i], mean, np.linalg.inv(cov + self.PRIOR * np.eye(2)))
            assert out["mahal"][i] == pytest.approx(want, rel=1e-9), i
            # The components a row is read with were refreshed after the row
            # before it, from the same window.
            assert out["pc0_var"][i] == pytest.approx(np.linalg.eigh(cov)[0][-1], rel=1e-9), i


def _estimable_rows(n: int, seed: int) -> pl.DataFrame:
    """Two features whose windows lose a direction and get it back: ``x1 =
    2·x0`` on rows 20 to 44, with one row at 33 off the line, and ``x1``
    flat on rows 55 to 74, with one row at 64 off the level. A window of
    eight rows inside either stretch leaves one direction open; the row that
    leaves the stretch, and the one off it, lie along that direction."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 2)) * [1.0, 2.0] + [0.5, -1.0]
    x[20:45, 1] = 2.0 * x[20:45, 0]
    x[33, 1] += 1.5
    x[55:75, 1] = 1.5
    x[64, 1] = -0.5
    y = 1.0 + x[:, 0] - 0.5 * x[:, 1] + 0.1 * rng.standard_normal(n)
    w = rng.uniform(0.5, 2.0, n)
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y, "w": w})


class TestEwRidgeServesTheEstimableRows:
    """A row's prediction is an estimable function of the rows the fit holds
    exactly when every solution of their least-squares problem gives it the
    same value (Searle, *Linear Models*, ch. 5). numpy's minimum-norm
    ``lstsq`` is one solution and ``scipy.linalg.null_space`` spans the
    rest, so the row is estimable where the prediction moved along the null
    space stays where it is. ``ewridge`` serves exactly those rows, with
    ``lstsq``'s prediction, and withholds the rest with the noise gate's
    reason: the row's own leverage, which an open direction makes as large
    as one over the ridge, decides it, with no count of rows or weight.

    The gate is set at 50, past every estimable row's ``error_inflation``
    here (at most 16, measured) and short of every other's (at least 130 at
    ``ridge = 1e-6``, the ridge's ``sqrt(1 + x_perp^2 / (ridge n))``; past
    1e5 at ``ridge = 0``, where the solver's jitter stands in for it). At
    ``ridge = 0`` a window whose two features lie exactly on the line is a
    singular system, which the conditioning rule withholds whole
    (``ill_conditioned``) before any row is read."""

    N = 90
    WINDOW = 8.0

    def _oracle(self, df: pl.DataFrame, rows: int) -> tuple[np.ndarray, np.ndarray]:
        """Per row, ``lstsq``'s prediction from the ``rows`` rows before it
        and whether a second solution, moved along the null space, agrees."""
        from scipy.linalg import null_space

        z = np.column_stack([np.ones(df.height), df.select(["x0", "x1"]).to_numpy()])
        y, sw = df["y"].to_numpy(), np.sqrt(df["w"].to_numpy())
        pred = np.full(df.height, np.nan)
        agree = np.zeros(df.height, dtype=bool)
        for i in range(1, df.height):
            lo = max(0, i - rows)
            a, b = z[lo:i] * sw[lo:i, None], y[lo:i] * sw[lo:i]
            beta = np.linalg.lstsq(a, b, rcond=None)[0]
            other = beta + null_space(a).sum(axis=1)
            pred[i], moved = z[i] @ beta, z[i] @ other
            agree[i] = abs(moved - pred[i]) <= 1e-6 * (1.0 + abs(pred[i]))
        return pred, agree

    @pytest.mark.parametrize("ridge", [1e-6, 0.0])
    def test_served_where_estimable_withheld_where_not(self, ridge):
        df = _estimable_rows(self.N, 31)
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            ridge=ridge,
            half_life=float("inf"),
            window_size=self.WINDOW,
            solve_every=0,
            weight="w",
            max_error_inflation=50.0,
        )
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
        want, agree = self._oracle(df, _rows_inside(self.WINDOW, "right"))
        got = out["pred_y"].to_numpy()
        reason = out["withheld_reason"].cast(pl.Utf8).to_list()
        served = np.isfinite(got)
        # Both kinds of row occur: the first three, which have fewer rows
        # than coefficients, and the four that leave a stretch's line.
        assert np.flatnonzero(~agree).tolist() == [0, 1, 2, 33, 45, 64, 75]
        assert not served[~agree].any()
        # A fit withheld whole names its own reason, on any row.
        whole = "ill_conditioned" if ridge == 0.0 else None
        assert all(
            reason[i] in ("above_max_error_inflation", whole) for i in np.flatnonzero(~agree)
        )
        held = np.flatnonzero(agree & ~served).tolist()
        assert all(reason[i] == whole for i in held), held
        # The ridge's own pull on an estimable row: measured 2026-12-11 at
        # most 4e-5 at 1e-6 and 3e-11 at 0, relative to 1 + |pred|.
        ok = agree & served
        assert ok.sum() > 70
        err = np.abs(got[ok] - want[ok]) / (1.0 + np.abs(want[ok]))
        assert err.max() < (1e-9 if ridge == 0.0 else 2e-4), err.max()


class TestEwRidgeWithholdsARowItsRowsDoNotIdentify:
    """The cases the weight floor of one row per coefficient let through,
    each with no weights or with weights that add up past it: a row that
    breaks a collinearity, or moves a feature that was flat, is not
    estimable from the rows before it, and is withheld; ``sigma`` learns
    nothing from it. Under a window that holds every row, where the rule is
    on."""

    @staticmethod
    def _run(df: pl.DataFrame, **kw) -> pl.DataFrame:
        spec = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            half_life=float("inf"),
            window_size=100.0,
            emit_sigma=True,
            **kw,
        )
        return rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()

    X0 = [1.0, 2.0, -1.0, 3.0, 0.5, -2.0, 1.5, 2.0]

    @pytest.mark.parametrize("pattern", ["collinear", "flat"])
    def test_the_row_that_breaks_the_pattern(self, pattern):
        x0 = np.array(self.X0)
        x1 = 2.0 * x0 if pattern == "collinear" else np.full(x0.size, 3.0)
        x1[-1] = -3.0 if pattern == "collinear" else 5.0
        y = 1.0 + x0 - 0.5 * x1 + 0.01 * np.arange(x0.size)
        out = self._run(pl.DataFrame({"x0": x0, "x1": x1, "y": y}))
        assert out["pred_y"][-1] is None
        assert out["withheld_reason"].cast(pl.Utf8)[-1] == "above_max_error_inflation"
        # Rows on the pattern are served once their own leverage is under
        # the gate: here rows 4 and 6 (rows 3 and 5 lie far out on the
        # line, and read above it).
        assert out["pred_y"].gather([4, 6]).null_count() == 0

    def test_two_rows_of_weight_two_do_not_identify_three_coefficients(self):
        df = pl.DataFrame(
            {"x0": [1.0, 2.0, 3.0, 4.0], "x1": [0.5, -1.0, 2.0, 1.0], "y": [1.0, 2.0, 0.0, 1.0]}
        ).with_columns(w=pl.Series([2.0, 2.0, 1.0, 1.0]))
        out = self._run(df, weight="w")
        assert out["pred_y"][2] is None
        assert out["withheld_reason"].cast(pl.Utf8)[2] == "above_max_error_inflation"
        # Nothing was learned from it: the spread has no residual yet.
        assert out["sigma_y"][3] is None
