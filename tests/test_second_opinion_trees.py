"""Second opinions for the Hoeffding tree regressor's leaf models and leaf
intervals (PLAN 621): river, scikit-learn and numpy on the rows the leaf
holds. Kept apart from ``tests/test_second_opinion.py`` to hold that file
under the repository's size cap for a source file.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


class TestHoeffdingTreeRegressorLeaves:
    """The regressor's leaf models and leaf intervals (PLAN 621). A root that
    never splits (a grace period past the stream) keeps every row in one
    leaf, so each row's prediction is the leaf model fitted on the rows
    before it, which another library computes from those rows: river's
    ``HoeffdingTreeRegressor(leaf_model=LinearRegression(...))`` for the
    unstandardized perceptron under ``"model"`` and ``"adaptive"`` (river
    scores each row's error once whatever its weight, so the adaptive
    selector is held to it at unit weights), scikit-learn's weighted
    ``Ridge`` for the ridge leaf, and numpy's weighted inverted-CDF quantile
    of the leaf's out-of-sample residuals for ``leaf_interval``, within the
    sketch's relative accuracy (its guarantee). With splits, the adaptive
    leaf's tail error is held against river's on piecewise-linear streams,
    and ``conformal`` over linear leaves is the adaptive conformal recursion
    replayed over the bank's own predictions."""

    N = 500

    def _stream(self, seed: int, weighted: bool) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        x0, x1 = rng.normal(size=self.N), rng.normal(size=self.N)
        half = np.arange(self.N) < self.N // 2
        # A flat noisy half, where the mean wins, then a sloped one.
        y = np.where(
            half, 0.05 * x0 + rng.normal(size=self.N), 3.0 * x0 - x1 + 0.1 * rng.normal(size=self.N)
        )
        w = rng.uniform(0.2, 2.0, self.N) if weighted else np.ones(self.N)
        return pl.DataFrame({"x0": x0, "x1": x1, "y": y, "w": w})

    def _bank(self, frame: pl.DataFrame, **kw: Any) -> pl.DataFrame:
        spec = rp.spec.hoeffding_tree_regressor(
            "m", targets=["y"], features=["x0", "x1"], weight="w", grace_period=1e12, **kw
        )
        return rp.ModelBank([spec]).fit_predict(frame)["m"].struct.unnest()

    def _river(self, frame: pl.DataFrame, mode: str, lr: float, l2: float, decay: float):
        from river import optim
        from river.linear_model import LinearRegression
        from river.tree import HoeffdingTreeRegressor

        tree = HoeffdingTreeRegressor(
            grace_period=10**9,
            leaf_prediction=mode,
            leaf_model=LinearRegression(optimizer=optim.SGD(lr), intercept_lr=lr, l2=l2),
            model_selector_decay=decay,
        )
        want = []
        w_sum = 0.0
        for i, row in enumerate(frame.iter_rows(named=True), start=1):
            xi = {"x0": row["x0"], "x1": row["x1"]}
            want.append(tree.predict_one(xi))
            # Linear leaves normalize row weights by the leaf's running mean
            # single-row weight (`own_size`, equal to 1 at unit weights).
            w_sum += row["w"]
            w_rel = row["w"] / (w_sum / i) if mode == "model" else row["w"]
            tree.learn_one(xi, row["y"], w=w_rel)
        return np.array(want)

    @pytest.mark.parametrize("weighted", [False, True])
    def test_the_model_leaf_is_rivers_linear_regression(self, weighted):
        frame = self._stream(621, weighted)
        got = self._bank(
            frame,
            leaf_prediction="model",
            leaf_standardize=False,
            leaf_learning_rate=0.02,
            leaf_l2=0.05,
        )["pred_y"].to_numpy()
        want = self._river(frame, "model", 0.02, 0.05, 0.95)
        # The first row has no leaf mean to fall back on: null here, river's
        # untrained model's 0 there.
        assert np.isnan(got[0])
        np.testing.assert_allclose(got[1:], want[1:], rtol=1e-12, atol=1e-12)

    def test_the_adaptive_leaf_is_rivers_at_unit_weights(self):
        frame = self._stream(622, weighted=False)
        out = self._bank(
            frame,
            leaf_prediction="adaptive",
            leaf_standardize=False,
            leaf_learning_rate=0.02,
            leaf_selector_decay=0.9,
        )
        got = out["pred_y"].to_numpy()
        want = self._river(frame, "adaptive", 0.02, 0.0, 0.9)
        np.testing.assert_allclose(got[1:], want[1:], rtol=1e-12, atol=1e-12)
        # The selector chose each predictor on some rows: the leaf mean on
        # the flat half, the model on the sloped one.
        y = frame["y"].to_numpy()
        means = np.array([np.mean(y[:i]) for i in range(1, self.N)])
        chose_mean = np.isclose(got[1:], means, rtol=1e-12, atol=1e-12)
        assert 50 < chose_mean.sum() < self.N - 50, chose_mean.sum()

    @pytest.mark.parametrize("standardize", [False, True])
    def test_the_ridge_leaf_is_sklearns_weighted_ridge(self, standardize):
        from sklearn.linear_model import Ridge

        frame = self._stream(623, weighted=True)
        got = self._bank(
            frame,
            leaf_prediction="model",
            leaf_model="ridge",
            leaf_ridge=2.5,
            leaf_standardize=standardize,
        )["pred_y"].to_numpy()
        x = frame.select("x0", "x1").to_numpy()
        y, w = frame["y"].to_numpy(), frame["w"].to_numpy()
        for i in range(5, self.N, 7):
            xs, ys, ws = x[:i], y[:i], w[:i]
            # Standardized: each feature over its weighted spread about its
            # weighted mean (dividing by the weight), the penalty on those
            # slopes.
            sd = (
                np.sqrt(
                    np.average((xs - np.average(xs, axis=0, weights=ws)) ** 2, axis=0, weights=ws)
                )
                if standardize
                else np.ones(2)
            )
            # Ridge leaves normalize `leaf_ridge` by the leaf's running mean
            # row weight (`own_size = mean(ws)`), so uniform weight scaling
            # leaves the fit invariant.
            fit = Ridge(alpha=2.5 * float(np.mean(ws)), solver="cholesky").fit(
                xs / sd, ys, sample_weight=ws
            )
            want = fit.predict(x[i : i + 1] / sd)[0]
            assert got[i] == pytest.approx(want, rel=1e-9, abs=1e-11), i

    def test_the_leaf_interval_is_the_leafs_residual_quantiles(self):
        frame = self._stream(624, weighted=True)
        acc = 0.01
        out = self._bank(
            frame,
            leaf_prediction="mean",
            leaf_interval=[0.5, 0.9],
            leaf_relative_accuracy=acc,
            leaf_max_bins=2048,
        )
        y, w = frame["y"].to_numpy(), frame["w"].to_numpy()
        # The leaf mean before each row, and its out-of-sample residual.
        pred = np.array([np.nan] + [np.average(y[:i], weights=w[:i]) for i in range(1, self.N)])
        np.testing.assert_allclose(out["pred_y"].to_numpy(), pred, rtol=1e-12)
        resid = y - pred
        checked = 0
        for level in (0.5, 0.9):
            lo = out[f"leaf_lo_c{level}_y"].to_numpy()
            hi = out[f"leaf_hi_c{level}_y"].to_numpy()
            alpha = 1.0 - level
            # No residual before the second row is learned: no interval.
            assert np.isnan(lo[:2]).all() and np.isnan(hi[:2]).all()
            for i in range(2, self.N):
                r, rw = resid[1:i], w[1:i]
                for got, p in ((lo[i] - pred[i], alpha / 2), (hi[i] - pred[i], 1 - alpha / 2)):
                    q = np.quantile(r, p, weights=rw, method="inverted_cdf")
                    assert abs(got - q) <= acc * abs(q) + 1e-12 * (1 + abs(pred[i])), (
                        i,
                        level,
                        got,
                        q,
                    )
                    checked += 1
        assert checked == 4 * (self.N - 2)

    def test_conformal_over_linear_leaves_is_the_replayed_recursion(self):
        from test_conformal import replay

        frame = self._stream(625, weighted=True)
        spec = rp.spec.hoeffding_tree_regressor(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            weight="w",
            grace_period=40.0,
            delta=1e-2,
            leaf_prediction="adaptive",
            emit_sigma=True,
            conformal=0.9,
        )
        out = rp.ModelBank([spec]).fit_predict(frame)
        field = lambda name: out["m"].struct.field(name).to_numpy().astype(float)  # noqa: E731
        n = frame.height
        lo, hi, cov = replay(
            field("pred_y"),
            field("resid_y"),
            field("sigma_y"),
            np.ones(n),
            frame["w"].to_numpy(),
            np.ones(n, bool),
            coverage=0.9,
        )
        np.testing.assert_array_equal(field("lo_y"), lo)
        np.testing.assert_array_equal(field("hi_y"), hi)
        np.testing.assert_array_equal(field("coverage_y"), cov)
        assert np.isfinite(lo).sum() > n - 10

    def test_the_adaptive_leaf_beats_rivers_on_piecewise_linear_streams(self):
        """Ten seeded piecewise-linear streams (two linear regimes either side
        of ``x0 = 0``), each split as it grows: the default adaptive leaf's
        tail mean absolute error against river's ``HoeffdingTreeRegressor``
        at its own defaults (adaptive, ``LinearRegression`` with ``SGD(0.01)``)
        and the same grace period and confidence."""
        from river.tree import HoeffdingTreeRegressor

        ours, theirs, means = [], [], []
        for seed in range(10):
            rng = np.random.default_rng(6210 + seed)
            n = 2000
            x = rng.uniform(-1.0, 1.0, (n, 3))
            eps = rng.uniform(-1.0, 1.0, n)
            y = (
                np.where(
                    x[:, 0] <= 0.0,
                    2.0 + 3.0 * x[:, 0] - 1.5 * x[:, 1] + 0.8 * x[:, 2],
                    -2.0 - 2.5 * x[:, 0] + 2.0 * x[:, 1] - 0.6 * x[:, 2],
                )
                + 0.1 * eps
            )
            frame = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y})
            maes = []
            for mode in ("adaptive", "mean"):
                spec = rp.spec.hoeffding_tree_regressor(
                    "m",
                    targets=["y"],
                    features=["x0", "x1", "x2"],
                    grace_period=40.0,
                    delta=1e-2,
                    leaf_prediction=mode,
                )
                pred = rp.ModelBank([spec]).fit_predict(frame)["m"].struct.field("pred_y")
                maes.append(float(np.mean(np.abs(y[1000:] - pred.to_numpy()[1000:]))))
            ours.append(maes[0])
            means.append(maes[1])
            tree = HoeffdingTreeRegressor(grace_period=40, delta=1e-2, leaf_prediction="adaptive")
            want = []
            for i in range(n):
                xi = {f"x{j}": float(x[i, j]) for j in range(3)}
                want.append(tree.predict_one(xi))
                tree.learn_one(xi, float(y[i]))
            theirs.append(float(np.mean(np.abs(y[1000:] - np.array(want[1000:])))))
        assert np.median(ours) < np.median(theirs), (ours, theirs)
        assert np.median(ours) < 0.5 * np.median(means), (ours, means)


class TestHoeffdingTreeClassifierAdaptiveMixture:
    """The adaptive leaf under ``merit_preprune``: each row reads its
    majority shares ``s`` and naive Bayes ``b`` mixed, ``s + a (b - s)``,
    with ``a`` the weighted least-squares slope through the origin of
    ``e_y - s`` on ``b - s`` over the leaf's earlier rows (each class a row
    of the regression), clamped to ``[0, 1]``, and 0 before any evidence.
    numpy's ``lstsq`` computes the slope; the clamp is the definition: the
    loss is a convex quadratic in one variable, so its minimiser over an
    interval is the unconstrained one clipped to it. ``s`` and ``b`` are read
    from the same stream under ``leaf_prediction="majority"`` and
    ``"naive_bayes"`` (``nb_threshold=0``), which learn the same leaf. A
    root that never splits keeps every row in one leaf. The stream mixes
    zeros into its features (the hurdle) at unequal weights."""

    N, CLASSES = 500, ("a", "b", "c")

    def _frame(self) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(6080)
        y = rng.choice(3, self.N, p=[0.5, 0.3, 0.2])
        mu = np.array([[0.0, 0.5], [0.6, 0.0], [0.3, 0.9]])[y]
        x = rng.normal(mu, 1.5)
        x[:, 1] = np.where(rng.random(self.N) < np.array([0.3, 0.6, 0.8])[y], x[:, 1], 0.0)
        w = rng.lognormal(0.0, 0.7, self.N)
        frame = pl.DataFrame(
            {"x0": x[:, 0], "x1": x[:, 1], "lab": [self.CLASSES[c] for c in y], "w": w}
        )
        return frame, y, w

    def _probs(self, frame: pl.DataFrame, **kw: object) -> np.ndarray:
        spec = rp.spec.hoeffding_tree_classifier(
            "m",
            features=["x0", "x1"],
            label="lab",
            classes=list(self.CLASSES),
            weight="w",
            grace_period=1e12,
            **kw,
        )
        out = rp.ModelBank([spec]).fit_predict(frame)["m"]
        return np.column_stack(
            [out.struct.field(f"p_{c}").fill_null(np.nan).to_numpy() for c in self.CLASSES]
        )

    def test_its_lean_is_numpys_clamped_least_squares_slope(self):
        frame, y, w = self._frame()
        got = self._probs(frame, leaf_prediction="adaptive")
        s = self._probs(frame, leaf_prediction="majority")
        b = self._probs(frame, leaf_prediction="naive_bayes", nb_threshold=0.0)
        onehot = np.eye(3)[y]
        root_w = np.sqrt(w)[:, None]
        d_all, r_all = root_w * (b - s), root_w * (onehot - s)
        leans = []
        for i in range(1, self.N):
            d, r = d_all[1:i].ravel(), r_all[1:i].ravel()
            if not np.any(d):
                a = 0.0
            else:
                slope = np.linalg.lstsq(d[:, None], r, rcond=None)[0][0]
                a = float(np.clip(slope, 0.0, 1.0))
            leans.append(a)
            want = s[i] + a * (b[i] - s[i])
            np.testing.assert_allclose(got[i], want, rtol=0, atol=1e-10, err_msg=f"row {i}")
        leans_arr = np.array(leans)
        # The stream reaches both arms: no evidence, then a lean by a part.
        assert leans_arr[0] == 0.0
        assert np.any((leans_arr > 0.0) & (leans_arr < 1.0)), leans_arr
