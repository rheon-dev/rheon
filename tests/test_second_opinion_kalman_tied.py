"""``kalman`` with several rows at one clock instant, against statsmodels.

The rows of one instant are one observation vector of the state-space model:
a time-varying design (each row's features), ``obs_cov = diag(R / w)``,
``state_cov = Q`` once an instant, the transition the identity. The bank
reads the rows one at a time, each predicted from the rows before it, the
earlier rows of its own instant included: statsmodels' univariate filter
(Koopman and Durbin's sequential processing) does the same, and its
``forecasts`` and the diagonal of ``forecasts_error_cov`` are each row's
prediction and innovation variance ``F = z' P z + R / w``. With ``R`` and
``Q`` given (``obs_var``, ``q``) the bank's filter is that model exactly, so
a row's ``error_inflation`` is ``sqrt(F w / R)``: the estimation variance
over the noise of that row at its own weight. Read at the instant's summed
weight it was ``sqrt(1 + K w (F - R / w) / R)``, 3.35 where its own is 1.05
for a row after 100 rows at one instant.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.kalman_filter import KalmanFilter

from rheon import polars as rp

TIER = "essential"

R = 0.7
Q = 0.01
P0 = 2.0


def _stream(k_rows: int, instants: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = k_rows * instants
    t = np.repeat(np.arange(instants, dtype=float), k_rows)
    x = rng.normal(size=(n, 2))
    w = rng.choice([0.4, 1.0, 2.5], size=n)
    y = 0.5 * x[:, 0] - x[:, 1] + rng.normal(size=n) * np.sqrt(R / w)
    return pl.DataFrame({"t": t, "x0": x[:, 0], "x1": x[:, 1], "y": y, "w": w})


def _statsmodels(df: pl.DataFrame, k_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Each row's prediction and innovation variance from statsmodels'
    univariate filter, the instant's rows one observation vector."""
    n = df.height
    instants = n // k_rows
    x = df.select("x0", "x1").to_numpy()
    w = df["w"].to_numpy()
    y = df["y"].to_numpy().reshape(instants, k_rows).T
    design = x.reshape(instants, k_rows, 2).transpose(1, 2, 0)
    obs_cov = np.zeros((k_rows, k_rows, instants))
    for i in range(k_rows):
        obs_cov[i, i, :] = R / w.reshape(instants, k_rows)[:, i]
    kf = KalmanFilter(k_endog=k_rows, k_states=2)
    kf.bind(np.asfortranarray(y))
    kf["design"] = design
    kf["obs_cov"] = obs_cov
    kf["transition"] = np.eye(2)
    kf["selection"] = np.eye(2)
    kf["state_cov"] = Q * np.eye(2)
    # The prior is sized on the first row at its weight; the first instant
    # takes no drift.
    p1 = P0 * R / w[0] * np.eye(2)
    kf.initialize(Initialization(2, "known", constant=np.zeros(2), stationary_cov=p1))
    kf.filter_univariate = True
    res = kf.filter()
    pred = res.forecasts.T.reshape(n)
    var = np.array([res.forecasts_error_cov[i, i, :] for i in range(k_rows)]).T.reshape(n)
    return pred, var


@pytest.mark.parametrize("k_rows", [1, 4, 25])
def test_a_rows_readouts_are_statsmodels_univariate_filter(k_rows):
    df = _stream(k_rows, 60, 633 + k_rows)
    spec = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=100.0,
        weight="w",
        half_life=50.0,
        min_weight=0.0,
        max_error_inflation=float("inf"),
        obs_var=R,
        q=[Q, Q],
        p0=P0,
        fit_intercept=False,
        standardize=False,
        emit_error_inflation=True,
    )
    out = rp.ModelBank([spec]).fit_predict(df)["k"]
    pred = out.struct.field("pred_y").to_numpy()
    infl = out.struct.field("error_inflation_y").to_numpy()
    sm_pred, sm_var = _statsmodels(df, k_rows)
    w = df["w"].to_numpy()
    # The first row sizes the prior and is not predicted.
    ok = np.isfinite(pred)
    assert ok[1:].all()
    np.testing.assert_allclose(pred[ok], sm_pred[ok], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(infl[ok] ** 2 * R / w[ok], sm_var[ok], rtol=1e-9)


def _readouts(out: pl.Series) -> tuple[np.ndarray, ...]:
    return tuple(
        out.struct.field(f).to_numpy()
        for f in ("pred_y", "error_inflation_y", "forecast_var_h2_y", "withheld_reason")
    )


def test_tied_rows_split_across_chunks_weight_zero_rows_and_a_reload_read_the_same():
    """The instant's rows split across chunks give the one-chunk run's
    readouts to the bit (hard rule 3); a row of weight 0 inside an instant
    reads the mean row weight and moves no later row (hard rule 9); a bank
    saved mid-instant and loaded goes on to the bit; and on 100 rows at one
    instant a row at ``x = 3`` passes ``max_error_inflation = 2``, its own
    inflation 1.05 where the instant's summed weight read 3.35."""
    df = _stream(5, 40, 7).with_columns(
        pl.when(pl.int_range(pl.len()) % 7 == 3).then(0.0).otherwise(pl.col("w")).alias("w")
    )
    spec = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=100.0,
        weight="w",
        half_life=50.0,
        min_weight=0.0,
        coef_half_life=30.0,
        forecast_spans={"h2": 2.0},
        max_error_inflation=1.5,
        emit_error_inflation=True,
    )
    whole = _readouts(rp.ModelBank([spec]).fit_predict(df)["k"])
    for size in (1, 3, 7):
        bank = rp.ModelBank([spec])
        parts = [bank.fit_predict(df.slice(i, size))["k"] for i in range(0, df.height, size)]
        split = _readouts(pl.concat(parts))
        for a, b in zip(whole, split, strict=True):
            np.testing.assert_array_equal(a, b)
    bank = rp.ModelBank([spec])
    bank.fit_predict(df.slice(0, 103))
    tail = _readouts(rp.ModelBank.load_bytes(bank.save_bytes()).fit_predict(df.slice(103))["k"])
    for a, b in zip(whole, tail, strict=True):
        np.testing.assert_array_equal(a[103:], b)
    # A row of weight 0 inside an instant: dropped, no other row moves.
    w = df["w"].to_numpy()
    kept = rp.ModelBank([spec]).fit_predict(df.filter(pl.col("w") > 0))["k"]
    for a, b in zip(whole, _readouts(kept), strict=True):
        np.testing.assert_array_equal(a[w > 0], b)
    # The review's case.
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=100), [3.0]])
    y = 1.0 + 0.5 * x + rng.normal(size=101)
    t = np.concatenate([np.zeros(100), [1.0]])
    case = pl.DataFrame({"t": t, "x": x, "y": y})
    gated = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x"],
        clock="t",
        gap_cap=100.0,
        half_life=100.0,
        coef_half_life=[100.0, 1e9],
        min_weight=2.0,
        max_error_inflation=2.0,
        emit_error_inflation=True,
    )
    last = rp.ModelBank([gated]).fit_predict(case)["k"][-1]
    assert last["withheld_reason"] is None
    assert last["error_inflation_y"] == pytest.approx(1.05, abs=0.01)
