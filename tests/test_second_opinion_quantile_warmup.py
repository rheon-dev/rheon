"""``quantile`` on rows it takes as least-squares rows, held to libraries.

Until a quantile fit's predictions are known to within the noise it fits,
about two rows a coefficient, every row is a least-squares row, and the fit
is of the conditional mean. Under a half-life of less than about 1.45 rows a
coefficient that never ends, since the decayed count of rows never gets
there. The prediction served on such rows is the fit's plus the weighted
``quantile`` of its own out-of-sample residuals, each at the midpoint of its
own weight, and it is served from the row the least-squares fit is known to
within its noise: where Kish's size of the decayed weights,
``(sum v)^2 / sum v^2``, passes the edge.

The fit is held to statsmodels' ``WLS`` and the quantile to numpy; the
result's coverage is counted, and its check loss set beside scikit-learn's
``QuantileRegressor`` solved afresh on the same rows at the same weights.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from sklearn.linear_model import QuantileRegressor

from rheon import polars as rp

TIER = "essential"


def _edge(k: int) -> float:
    """The rows at which ``1/n + (k - 1)/(n - k - 1)`` is 1, ``k``
    coefficients with an intercept."""
    b = 2.0 * k + 1.0
    return (b + (b * b - 4.0 * (k + 1.0)) ** 0.5) / 2.0


def _midpoint_quantile(e: np.ndarray, v: np.ndarray, tau: float) -> float:
    order = np.argsort(e, kind="stable")
    c = np.cumsum(v[order])
    return float(np.interp(tau * c[-1], c - 0.5 * v[order], e[order]))


def _fit(df: pl.DataFrame, k: int, tau: float, **kw) -> pl.DataFrame:
    settings = {"half_life": float("inf"), "max_rows_between_solves": 1, "ridge": 1e-12}
    spec = rp.spec.quantile(
        "m",
        targets=["y0"],
        features=[f"x{i}" for i in range(k)],
        quantile=tau,
        coef_every=1,
        **(settings | kw),
    )
    return rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()


def _frame(x: np.ndarray, y: np.ndarray, **cols) -> pl.DataFrame:
    return pl.DataFrame({f"x{i}": x[:, i] for i in range(x.shape[1])} | {"y0": y} | cols)


def test_the_wait_is_kishs_size_of_the_weights_not_their_count():
    """One row in four of weight 1 and the rest 1e-9, with no decay: the count
    of rows passes the edge (6.37 rows at three coefficients) on the seventh
    row and Kish's size on the 25th, the seventh row of weight. Every row until
    then is null and says why, and none after it."""
    rng = np.random.default_rng(11)
    n = 60
    x = rng.standard_normal((n, 2))
    y = 0.5 + x @ np.array([1.0, -0.25]) + rng.standard_exponential(n) - 1.0
    w = np.where(np.arange(n) % 4 == 0, 1.0, 1e-9)
    out = _fit(_frame(x, y, w=w), 2, 0.7, min_weight=0.0, quantile_refit_rows=0, weight="w")
    kish = [w[:t].sum() ** 2 / (w[:t] ** 2).sum() for t in range(1, n)]
    waits = [t for t in range(n) if t == 0 or kish[t - 1] < _edge(3)]
    assert waits[-1] == 24
    assert out["pred_y0"].is_null().arg_true().to_list() == waits
    reasons = out["withheld_reason"].cast(pl.String).to_list()
    # A row a coefficient comes first; from there the fit predicts, too poorly.
    assert set(reasons[3:25]) == {"not_identified"}
    assert set(reasons[25:]) == {None}


@pytest.mark.parametrize("refit", [0, None])
@pytest.mark.parametrize("weighted", [False, True])
def test_the_prediction_is_wls_plus_its_residuals_quantile(refit, weighted):
    """Five coefficients under a half-life of six rows, whose decayed count
    settles at 8.2, short of the edge at 10.5: every row is a least-squares
    row. Exact while the refit's rows are held, and within the sketch's bucket
    of 2.2% without them."""
    rng = np.random.default_rng(5)
    n, k, tau, hl = 160, 4, 0.85, 6.0
    x = rng.standard_normal((n, k))
    y = 1.0 + x @ np.array([1.0, -0.5, 0.0, 0.25]) + rng.standard_exponential(n)
    w = 0.5 + rng.random(n) if weighted else np.ones(n)
    out = _fit(_frame(x, y, w=w), k, tau, half_life=hl, quantile_refit_rows=refit, weight="w")
    pred = out["pred_y0"].fill_null(np.nan).to_numpy()
    z = np.column_stack([np.ones(n), x])
    e, checked, off = np.full(n, np.nan), 0, []
    for t in range(k + 1, n):
        v = w[:t] * 0.5 ** (np.arange(t - 1, -1, -1) / hl)
        fit = z[t] @ sm.WLS(y[:t], z[:t], weights=v).fit().params
        e[t] = y[t] - fit
        # The first residuals are of fits on barely a row a coefficient, which
        # rest on the ridge's last digits: let them weigh nothing first.
        if t < 90:
            continue
        kish = v.sum() ** 2 / (v**2).sum()
        assert np.isnan(pred[t]) == (kish < _edge(k + 1)), t
        if np.isnan(pred[t]):
            continue
        g = np.isfinite(e[:t])
        level = _midpoint_quantile(e[:t][g], v[g], tau)
        checked += 1
        off.append(abs(pred[t] - (fit + level)) / abs(level))
        if refit is None:
            assert off[-1] <= 1e-4, (t, pred[t], fit, level)
    assert checked > 40
    assert np.median(off) <= (0.03 if refit == 0 else 1e-6)


@pytest.mark.parametrize("noise", ["t4", "skewed", "scaled"])
def test_a_never_ending_warm_up_covers_and_beats_a_fresh_quantile_regression(noise):
    """Ten features under a half-life of ten rows, for good on least-squares
    rows. About 0.9 of the targets fall at or below a 0.9 quantile, where the
    fit alone, the conditional mean, covers near half; and its check loss is
    below that of the linear program on the same rows and weights, which has
    eleven coefficients to spend on some 29 rows' worth of weight."""
    rng = np.random.default_rng(8)
    n, k, tau, hl = 3000, 10, 0.9, 10.0
    x = rng.standard_normal((n, k))
    e = {
        "t4": lambda: rng.standard_t(4, n),
        "skewed": lambda: rng.standard_exponential(n) - 1.0,
        "scaled": lambda: np.exp(0.5 * x[:, 0]) * rng.standard_normal(n),
    }[noise]()
    y = 1.0 + x[:, 0] - 0.5 * x[:, 1] + e
    out = _fit(_frame(x, y), k, tau, half_life=hl)
    pred = out["pred_y0"].fill_null(np.nan).to_numpy()
    rows = np.arange(200, n)
    assert np.isfinite(pred[rows]).all()
    cover = np.mean(y[rows] <= pred[rows])
    assert abs(cover - tau) < 0.03, cover

    def check_loss(p: np.ndarray, at: np.ndarray) -> float:
        d = y[at] - p
        return float(np.mean(np.where(d >= 0, tau * d, (tau - 1) * d)))

    some = rows[::9]
    fresh = []
    for t in some:
        lo = t - 200
        v = 0.5 ** (np.arange(t - 1 - lo, -1, -1) / hl)
        lp = QuantileRegressor(quantile=tau, alpha=0.0).fit(x[lo:t], y[lo:t], sample_weight=v)
        fresh.append(lp.predict(x[t : t + 1])[0])
    ours, lps = check_loss(pred[some], some), check_loss(np.array(fresh), some)
    assert ours < 0.95 * lps, (ours, lps)
