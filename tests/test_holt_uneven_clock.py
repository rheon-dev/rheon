"""``holt``'s trend with noise on a clock of uneven steps, against the exact
filter of the model its recursion estimates.

A level that wanders and a slope that drifts, observed with noise, is the
local linear trend. Run on a clock, its filter has gains that settle, at an
even step, to Holt's fixed ``alpha`` and ``alpha * beta``, so for each pair
of half-lives there is one local linear trend whose best forecast on an even
clock is ``holt``'s own. On an uneven clock the best forecast is that
filter's with the transition and the drift of each row's step, which
``statsmodels``' ``KalmanFilter`` computes given the true variances. ``holt``
reads no variance and keeps two weights, so how near it comes on arrivals at
random is what these measure.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from statsmodels.tsa.statespace.kalman_filter import KalmanFilter

from rheon import polars as rp

TIER = "essential"

ROWS, SETTLED, SERIES = 3000, 800, 6


def _steps(clock: str, rng: np.random.Generator) -> np.ndarray:
    """Steps of mean 1 (the first row's is not read)."""
    if clock == "even":
        return np.ones(ROWS)
    if clock == "uniform":
        return rng.uniform(0.5, 1.5, ROWS)
    if clock == "lognormal":
        return rng.lognormal(-0.5, 1.0, ROWS)
    if clock == "poisson":
        return rng.exponential(1.0, ROWS)
    if clock == "bursty":
        return np.maximum(rng.gamma(0.3, 1 / 0.3, ROWS), 1e-9)
    if clock == "five":  # five rows a stamp
        return np.where(np.arange(ROWS) % 5 == 0, 5.0, 0.0)
    assert clock == "tick", clock
    return np.where(np.arange(ROWS) % 2 == 0, 1e-6, 2.0 - 1e-6)


def _variances(half_life: float, trend_half_life: float) -> tuple[float, float, float]:
    """The noise's variance, and the level's and the slope's a clock unit, of
    the local linear trend whose steady gains at a step of 1 are ``alpha`` and
    ``alpha * beta`` with innovations of variance 1: the autocovariances of
    the second difference, matched to ``e_t + (a + ab - 2) e_{t-1} +
    (1 - a) e_{t-2}``."""
    a = 1 - 0.5 ** (1 / half_life)
    b = 1 - 0.5 ** (1 / trend_half_life)
    return 1 - a, a * a - 2 * a * b + a * a * b, (a * b) ** 2


def _paths(
    s: np.ndarray, w: np.ndarray, var: tuple[float, float, float], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """``SERIES`` levels on the clock, and what is observed of them, a row of
    weight ``w`` with a ``w``-th of the noise's variance."""
    noise, wander, drift = var
    z = rng.standard_normal((4, ROWS, SERIES))
    step = s[:, None]
    slope_moves = np.sqrt(drift * step) * z[0]
    slope = np.cumsum(slope_moves, axis=0)
    before = slope - slope_moves
    # the slope's drift within the step, integrated: s/2 of its move, and the
    # rest independent of it
    within = step * slope_moves / 2 + np.sqrt(drift * step**3 / 12) * z[1]
    level = np.cumsum(before * step + within + np.sqrt(wander * step) * z[2], axis=0)
    return level, level + np.sqrt(noise / w[:, None]) * z[3]


def _exact(
    s: np.ndarray, w: np.ndarray, y: np.ndarray, var: tuple[float, float, float]
) -> np.ndarray:
    """The best forecast of each row from the rows before it."""
    noise, wander, drift = var
    # statsmodels steps from row t to t + 1 with matrix t
    ahead = np.append(s[1:], 1.0)
    move = np.zeros((2, 2, ROWS))
    move[0, 0] = move[1, 1] = 1.0
    move[0, 1] = ahead
    cov = np.zeros((2, 2, ROWS))
    cov[0, 0] = wander * ahead + drift * ahead**3 / 3
    cov[0, 1] = cov[1, 0] = drift * ahead**2 / 2
    cov[1, 1] = drift * ahead
    out = np.empty_like(y)
    for j in range(SERIES):
        kf = KalmanFilter(k_endog=1, k_states=2)
        kf.bind(y[:, j].copy())
        kf["design"] = np.array([[1.0, 0.0]])
        kf["obs_cov"] = (noise / w)[None, None, :]
        kf["selection"] = np.eye(2)
        kf["transition"] = move
        kf["state_cov"] = cov
        kf.initialize_known(np.zeros(2), np.diag([1.0, 1e-4]))
        out[:, j] = kf.filter().forecasts[0]
    return out


def _holt(
    s: np.ndarray, y: np.ndarray, half_life: float, w: np.ndarray | None = None, **kw
) -> np.ndarray:
    names = [f"y{j}" for j in range(SERIES)]
    df = pl.DataFrame({"t": np.cumsum(s), **{n: y[:, j] for j, n in enumerate(names)}})
    if w is not None:
        df = df.with_columns(w=w)
        kw["weight"] = "w"
    spec = rp.spec.holt("m", targets=names, clock="t", gap_cap=1e6, half_life=half_life, **kw)
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    return out.select(f"pred_{n}" for n in names).to_numpy()


def _rms(p: np.ndarray, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p[SETTLED:] - truth[SETTLED:]) ** 2)))


@pytest.mark.parametrize("half_life", [20.0, 50.0])
@pytest.mark.parametrize(
    "clock", ["even", "uniform", "lognormal", "poisson", "bursty", "tick", "five"]
)
def test_the_forecast_is_near_the_exact_filters_on_any_clock(clock, half_life):
    """At its defaults, on the model its half-lives describe, the forecast's
    error is within 5% of the best forecast's, whatever the clock's steps."""
    rng = np.random.default_rng([int(half_life), len(clock)])
    s = _steps(clock, rng)
    var = _variances(half_life, 4 * half_life)
    one = np.ones(ROWS)
    level, y = _paths(s, one, var, rng)
    best = _rms(_exact(s, one, y, var), level)
    got = _rms(_holt(s, y, half_life), level)
    assert got < 1.05 * best, f"{got:.4g} against the exact filter's {best:.4g}"


@pytest.mark.parametrize("half_life", [20.0, 50.0])
@pytest.mark.parametrize("clock", ["even", "poisson", "five", "light first", "heavy first"])
def test_uneven_weights_keep_the_forecast_near_the_exact_filters(clock, half_life):
    """Rows of uneven weight, and stamps that a light row or a heavy one
    opens: ``holt`` holds its half-lives where the exact filter's gains move
    with the evidence, so it gives up more than at one weight, and stays
    within a fifth of the best forecast's error."""
    rng = np.random.default_rng([int(half_life), len(clock), 1])
    if clock in ("light first", "heavy first"):
        first = np.arange(ROWS) % 2 == 0
        s = np.where(first, 2.0, 0.0)
        w = np.where(first == (clock == "light first"), 0.01, 1.0)
    else:
        s = _steps(clock, rng)
        w = rng.lognormal(-0.5, 1.0, ROWS)
    var = _variances(half_life, 4 * half_life)
    level, y = _paths(s, w, var, rng)
    best = _rms(_exact(s, w, y, var), level)
    got = _rms(_holt(s, y, half_life, w=w), level)
    assert got < 1.2 * best, f"{got:.4g} against the exact filter's {best:.4g}"


@pytest.mark.parametrize("clock", ["poisson", "bursty", "tick", "five"])
def test_the_trend_earns_its_keep_on_arrivals_at_random(clock):
    """A slope that turns slowly is worth following on an uneven clock as on
    an even one: the forecast with the trend beats the level alone, which
    lags it."""
    rng = np.random.default_rng(7)
    s = _steps(clock, rng)
    t = np.cumsum(s)
    level = np.repeat((60 * np.sin(2 * np.pi * t / 6000))[:, None], SERIES, axis=1)
    y = level + rng.standard_normal(level.shape)
    with_trend = _rms(_holt(s, y, 50.0), level)
    without = _rms(_holt(s, y, 50.0, trend=False), level)
    assert with_trend < 0.5 * without, f"{with_trend:.4g} with, {without:.4g} without"
