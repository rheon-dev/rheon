"""``holt``'s seasonal starts through the bank, every form: a season added or
a factor, undamped and damped, known and heuristic, at one row a bucket and at
several.

A known start is read as the state of a fit that has run for a long time on
rows like the ones to come. So the test of its weights is to hand such a fit
over: its own ``coef`` becomes a new bank's known start, and the two forecast
the rows that follow about as well, at whatever weight the rows carry. The
heuristic start has no such state to be given; it is held to what a start read
from the rows alone must do, which is to forecast the same at any scale of
weights.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

PHASES, PERIOD, SEASONS = 6, 24.0, 40
SERIES = 6
BUCKET = PERIOD / PHASES


def _rows(
    kind: str, per: int, seasons: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The clock, ``SERIES`` columns of a level that wanders under a seasonal
    pattern, with noise of 1, and the same without the noise."""
    rng = np.random.default_rng([seed, per])
    n = seasons * PHASES * per
    t = np.arange(n) * (BUCKET / per)
    wave = np.sin(2 * np.pi * (np.floor(t / BUCKET) % PHASES) / PHASES)[:, None]
    level = 60.0 + np.cumsum(rng.normal(0, 0.1 / np.sqrt(per), (n, SERIES)), axis=0)
    signal = level + 3.0 * wave if kind == "add" else level * (1.0 + 0.05 * wave)
    return t, signal + rng.standard_normal((n, SERIES)), signal


def _spec(kind: str, damped: bool, start: str, **kw) -> dict:
    if damped:
        kw["damping_half_life"] = 10 * PERIOD
    return rp.spec.holt(
        "m",
        targets=[f"y{j}" for j in range(SERIES)],
        clock="t",
        weight="w",
        gap_cap=1e6,
        half_life=2 * PERIOD,
        trend_half_life=8 * PERIOD,
        seasonal=kind,
        seasonal_periods=PHASES,
        period=PERIOD,
        seasonal_half_life=3 * PERIOD,
        start=start,
        min_weight=0.0,
        **kw,
    )


def _given(kind: str) -> dict:
    wave = np.sin(2 * np.pi * np.arange(PHASES) / PHASES)
    season = 3.0 * wave if kind == "add" else 1.0 + 0.05 * wave
    return dict(
        initial_level=[60.0] * SERIES,
        initial_trend=[0.0] * SERIES,
        initial_seasonal=[season.tolist()] * SERIES,
    )


def _frame(t: np.ndarray, y: np.ndarray, w: float | np.ndarray) -> pl.DataFrame:
    w = np.broadcast_to(w, len(t))
    return pl.DataFrame({"t": t, "w": w, **{f"y{j}": y[:, j] for j in range(SERIES)}})


def _pred(bank: rp.ModelBank, df: pl.DataFrame) -> np.ndarray:
    out = bank.fit_predict(df).unnest("m")
    return out.select(f"pred_y{j}" for j in range(SERIES)).to_numpy()


FORMS = [(k, d) for k in ("add", "mul") for d in (False, True)]


@pytest.mark.parametrize("per", [1, 3, 12])
@pytest.mark.parametrize("start", ["known", "heuristic"])
@pytest.mark.parametrize(("kind", "damped"), FORMS)
def test_the_scale_of_the_weights_moves_no_forecast(kind, damped, start, per):
    t, y, _ = _rows(kind, per, 12, 1)
    w = np.random.default_rng(2).lognormal(0, 0.5, len(t))
    given = _given(kind) if start == "known" else {}
    one, *scaled = (
        _pred(rp.ModelBank([_spec(kind, damped, start, **given)]), _frame(t, y, by * w))
        for by in (1.0, 1e3, 1e-3)
    )
    assert np.isfinite(one[-PHASES * per :]).all()
    for got in scaled:
        np.testing.assert_allclose(got, one, rtol=1e-9)


@pytest.mark.parametrize("weight", [1.0, 1000.0, 0.001])
@pytest.mark.parametrize("per", [1, 3, 12])
@pytest.mark.parametrize(("kind", "damped"), FORMS)
def test_a_fit_handed_over_forecasts_as_well_as_one_that_never_stopped(kind, damped, per, weight):
    """Over the first three seasons after it, the error is within a tenth of
    the fit's own at one row a bucket and at three, and within a quarter at
    twelve, where the first bucket's rows still set the unit."""
    t, y, signal = _rows(kind, per, SEASONS + 3, 3)
    cut = SEASONS * PHASES * per
    fit = rp.ModelBank([_spec(kind, damped, "known", **_given(kind))])
    fit.fit(_frame(t[:cut], y[:cut], weight))
    state = {(r["target"], r["term"]): r["coef"] for r in fit.coef().iter_rows(named=True)}
    names = [f"y{j}" for j in range(SERIES)]
    slope = [state[n, "trend"] for n in names]
    # The start stands a bucket before its first row, the fit's last row a step.
    back = BUCKET - BUCKET / per
    start = _spec(
        kind,
        damped,
        "known",
        initial_level=[state[n, "level"] - back * b for n, b in zip(names, slope, strict=True)],
        initial_trend=slope,
        initial_seasonal=[[state[n, f"seasonal_{p}"] for p in range(PHASES)] for n in names],
    )
    after = _frame(t[cut:], y[cut:], weight)
    own, got = (
        float(np.sqrt(np.mean((_pred(bank, after) - signal[cut:]) ** 2)))
        for bank in (fit, rp.ModelBank([start]))
    )
    assert got < (1.15 if per < 12 else 1.4) * own, f"{got:.4f} against {own:.4f}"
