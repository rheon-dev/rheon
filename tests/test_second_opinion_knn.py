"""Second opinions on ``knn_regressor`` and ``knn_classifier``: each row's
estimate against scikit-learn's ``KNeighborsRegressor`` and
``KNeighborsClassifier`` fitted on the window's rows before it, river's
``KNNRegressor`` over the same row window, row for row, and scipy's
``RBFInterpolator(neighbors=k)`` for the neighbor-only RBF. The Rust side
of the same definitions is ``crates/rheon-core/src/knn/tests.rs`` and
``oracle_tests.rs``.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from river import neighbors as river_neighbors
from scipy.interpolate import RBFInterpolator
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from rheon import polars as rp

TIER = "essential"

N, W, K = 400, 40, 5


def _stream(seed: int, n: int = N, p: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Features of unequal spreads and a nonlinear target with noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p)) * np.array([1.0, 3.0, 0.5][:p])
    y = np.sin(x[:, 0]) + 0.3 * x[:, 1] + 0.1 * rng.normal(size=n)
    return x, y


def _frame(x: np.ndarray, **cols: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame({**{f"x{j}": x[:, j] for j in range(x.shape[1])}, **cols})


def _scaled(window: np.ndarray, *rows: np.ndarray) -> list[np.ndarray]:
    """The window's rows and each of ``rows`` divided by the window's own
    population standard deviation (1 for a constant feature), as the model
    scales them at unit weights: scikit-learn's ``StandardScaler`` less its
    centring, which no distance reads."""
    s = window.std(axis=0)
    s[s == 0.0] = 1.0
    return [window / s, *(r / s for r in rows)]


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
def test_the_regressor_is_scikit_learns_on_the_window(weights: str, metric: str) -> None:
    """Every row past the first ``K``: scikit-learn's regressor fitted on the
    last ``W`` rows before it, at the window's own scale."""
    x, y = _stream(1)
    spec = rp.spec.knn_regressor(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        n_neighbors=K,
        weights=weights,
        metric=metric,
        window_rows=W,
    )
    pred = rp.fit_predict(_frame(x, y=y), [spec]).unnest("k")["pred_y"].to_numpy()
    for i in range(N):
        lo = max(0, i - W)
        if i - lo < K:
            assert np.isnan(pred[i]), i
            continue
        win, row = _scaled(x[lo:i], x[i : i + 1])
        ref = KNeighborsRegressor(n_neighbors=K, weights=weights, metric=metric)
        want = ref.fit(win, y[lo:i]).predict(row)[0]
        assert pred[i] == pytest.approx(want, rel=1e-12, abs=1e-12), i


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_the_classifier_is_scikit_learns_on_the_window(weights: str) -> None:
    """Each class's share and the class: scikit-learn's classifier fitted on
    the last ``W`` rows, at three classes."""
    x, _ = _stream(2)
    lab = np.digitize(x[:, 0] + 0.3 * x[:, 1], [-0.5, 0.5]).astype(str)
    classes = ["0", "1", "2"]
    spec = rp.spec.knn_classifier(
        "k",
        features=["x0", "x1"],
        label="lab",
        classes=classes,
        n_neighbors=K,
        weights=weights,
        window_rows=W,
    )
    out = rp.fit_predict(_frame(x, lab=lab), [spec]).unnest("k")
    shares = out.select([f"p_{c}" for c in classes]).to_numpy()
    for i in range(K, N):
        lo = max(0, i - W)
        win, row = _scaled(x[lo:i], x[i : i + 1])
        ref = KNeighborsClassifier(n_neighbors=K, weights=weights).fit(win, lab[lo:i])
        want = np.zeros(3)
        want[[classes.index(c) for c in ref.classes_]] = ref.predict_proba(row)[0]
        np.testing.assert_allclose(shares[i], want, rtol=1e-12, atol=1e-12, err_msg=str(i))
        assert out["class"][i] == classes[int(np.argmax(want))], i


def test_the_regressor_is_rivers_row_for_row() -> None:
    """river's ``KNNRegressor`` over a ``LazySearch`` of ``W`` rows, learning
    one row at a time, at given unit scales (river scales nothing): the same
    neighbors, ties to the older row, and the same inverse-distance mean.
    river predicts from fewer than ``K`` rows and 0 from none, where the
    model withholds: only the rows with ``K`` in the window are compared."""
    x, y = _stream(3)
    spec = rp.spec.knn_regressor(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        n_neighbors=K,
        weights="distance",
        scale=[1.0, 1.0],
        window_rows=W,
    )
    pred = rp.fit_predict(_frame(x, y=y), [spec]).unnest("k")["pred_y"].to_numpy()
    model = river_neighbors.KNNRegressor(
        n_neighbors=K,
        engine=river_neighbors.LazySearch(window_size=W),
        aggregation_method="weighted_mean",
    )
    compared = 0
    for i in range(N):
        row = {"x0": float(x[i, 0]), "x1": float(x[i, 1])}
        want = model.predict_one(row)
        if i >= K:
            assert pred[i] == pytest.approx(want, rel=1e-12, abs=1e-12), i
            compared += 1
        model.learn_one(row, float(y[i]))
    assert compared == N - K


@pytest.mark.parametrize(
    ("kernel", "epsilon", "degree", "smoothing"),
    [
        ("thin_plate_spline", None, None, 0.0),
        ("cubic", None, 2, 0.0),
        ("gaussian", 0.7, None, 1e-3),
        ("multiquadric", 1.5, 0, 0.0),
        ("inverse_quadratic", 2.0, -1, 0.0),
    ],
)
def test_the_rbf_is_scipys_through_the_neighbors(
    kernel: str, epsilon: float | None, degree: int | None, smoothing: float
) -> None:
    """scipy's ``RBFInterpolator(neighbors=k)`` on the window's scaled rows:
    the interpolant through each row's ``k`` nearest, its polynomial centered
    and scaled on them. Within 1e-10 relative (2e-12 measured): the two solve the same system
    by different factorisations (partial pivoting here, LAPACK's symmetric
    indefinite one there)."""
    x, y = _stream(4, n=200, p=3)
    k = 12
    spec = rp.spec.knn_regressor(
        "k",
        targets=["y"],
        features=["x0", "x1", "x2"],
        n_neighbors=k,
        aggregation="rbf",
        kernel=kernel,
        epsilon=epsilon,
        degree=degree,
        smoothing=smoothing if smoothing else None,
        window_rows=60,
    )
    pred = rp.fit_predict(_frame(x, y=y), [spec]).unnest("k")["pred_y"].to_numpy()
    for i in range(k, 200):
        lo = max(0, i - 60)
        win, row = _scaled(x[lo:i], x[i : i + 1])
        kw = {} if epsilon is None else {"epsilon": epsilon}
        if degree is not None:
            kw["degree"] = degree
        ref = RBFInterpolator(win, y[lo:i], neighbors=k, kernel=kernel, smoothing=smoothing, **kw)
        assert pred[i] == pytest.approx(ref(row)[0], rel=1e-10, abs=1e-12), i


@pytest.mark.parametrize("kernel", ["cubic", "thin_plate_spline", "quintic"])
@pytest.mark.parametrize("spacing", [300.0, 1e4, 1e-6])
def test_rbf_wide_and_tiny_spacings_match_scipy(kernel: str, spacing: float) -> None:
    """PLAN 1056: with explicit unit scale and wide (300, 1e4) or tiny (1e-6)
    neighbor spacings, kernel-block scaling keeps the RBF system conditioned
    and matches scipy's ``RBFInterpolator`` instead of returning null."""
    n, k = 18, 5
    x = np.arange(1, n + 1, dtype=float) * spacing
    y = np.sin(np.arange(1, n + 1, dtype=float)) + 3.0
    spec = rp.spec.knn_regressor(
        "k",
        targets=["y"],
        features=["x0"],
        n_neighbors=k,
        aggregation="rbf",
        kernel=kernel,
        scale=[1.0],
        window_rows=n,
    )
    pred = rp.fit_predict(pl.DataFrame({"x0": x, "y": y}), [spec]).unnest("k")["pred_y"].to_numpy()
    for i in range(k, n):
        assert np.isfinite(pred[i]), (kernel, spacing, i)
        ref = RBFInterpolator(x[:i, None], y[:i], neighbors=k, kernel=kernel)
        want = float(ref(x[i : i + 1, None])[0])
        assert pred[i] == pytest.approx(want, rel=1e-9, abs=1e-10), (kernel, spacing, i)
