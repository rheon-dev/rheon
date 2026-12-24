"""``holt``'s fixed forms of seasonal exponential smoothing against
statsmodels (task 488, part 2).

statsmodels is the oracle for every form it computes, with the same fixed
parameters: ``holt``'s half-lives are read as ``α = 1 - 0.5 ** (1 / h)``,
``β = 1 - 0.5 ** (1 / trend_half_life)``, ``γ = 1 - 0.5 ** (m /
seasonal_half_life)`` and ``φ = 0.5 ** (1 / damping_half_life)`` on a row
clock.

- ``ExponentialSmoothing`` (``holtwinters``) with the known start: every one
  of the nine forms (no season, an additive or a multiplicative one, by no
  trend, an additive and a damped one). ``holt`` follows its operation order
  (``model.py``'s ``_predict``), so the two agree to the bit on Linux x86-64
  and macOS (measured: 0 ulps at every row of every form). ``holt`` is held
  to the exact recursion at 50 digits (mpmath) within a bound scaled by its
  condition in the decays; statsmodels to the same exact value at its own
  looser bound, since Windows Server 2022 read its damped forms up to 63
  ulps from ``holt``.
- ``ExponentialSmoothing`` with the heuristic start: the states fitted once
  its rows are replayed, and the first forecast served. The start is the same
  definition in another order (a least squares line by its normal equations,
  where statsmodels takes NumPy's ``pinv``; the moving average summed afresh,
  where pandas keeps a running sum), and the replay carries that rounding on:
  held at 16 ulps. From there ``holt`` weighs the start as the rows it was
  read from and statsmodels as a long history, so the forecasts after the
  first are held to the definitions written out. statsmodels' own go on from
  ``holt``'s known start handed its heuristic states, at every row.
- ``ETSModel`` with the known start, for the forms without a season and with
  an additive one, both error types, whose recursions are one (the error
  type enters the likelihood, not the states): ``smoothing_trend`` is
  ``α·β``. Its additive season is updated from the new level with
  ``γ/(1 − α)``, the same number in another order, so it agrees within a
  few ulps (measured at most 8 over seeds 0-49, the damped trend's), held
  at 16. Its
  multiplicative season is another recursion, ``γ/(1 − α)·y/l_t`` on the
  new level, where Hyndman's and ``ExponentialSmoothing``'s divide by the
  level carried to the row; ``holt`` is the latter, so that form is held to
  ``ExponentialSmoothing`` alone.

- The heuristic start on a clock that is not one row a bucket (task 613):
  with several rows a bucket, ``ExponentialSmoothing`` with the heuristic
  start on the buckets' means, the first forecast within the same 16 ulps; on rows Monday to
  Friday under 7 values a week, ``_initialization_heuristic`` at
  ``seasonal_periods=5`` on the weekdays for the season, pandas' centred
  moving average and NumPy's ``polyfit`` for the line against the days,
  and the definitions written out from there (measured 1.0e-15 apart).

What statsmodels cannot compute -- a clock column, rows of other weights, a
row of weight 0, an uneven clock -- is held to the definitions written out
below (``_written_out``), and chunking and a save to the bank itself.

The six seasonal forms over seeds 0-49 are the oracle grids
(``TestFiftySeeds``), recorded in ``oracles.toml`` as
``second_opinion_ets.*`` (Linux x86-64, 2026-11-24): with the known start,
``holt`` against the exact recursion at 50 digits, in units of ``u·(|v| +
c)``, and ``ExponentialSmoothing`` a second opinion; with the heuristic start
the states and the first forecast alone, in ulps; ``ETSModel``, additive
season, at most 4 (no trend), 6 (additive) and 8 (damped) ulps under either
error type.
"""

from __future__ import annotations

import functools
import io
import warnings
from datetime import datetime, timedelta

import mpmath
import numpy as np
import pandas as pd
import polars as pl
import pytest
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.exponential_smoothing.initialization import _initialization_heuristic
from statsmodels.tsa.holtwinters import ExponentialSmoothing

import ledger
from rheon import polars as rp

TIER = "mixed"

M = 12
H_LEVEL, H_TREND, H_SEASON, H_DAMP = 3.0, 20.0, 40.0, 30.0
ALPHA = 1.0 - 0.5 ** (1.0 / H_LEVEL)
BETA = 1.0 - 0.5 ** (1.0 / H_TREND)
GAMMA = 1.0 - 0.5 ** (M / H_SEASON)
PHI = 0.5 ** (1.0 / H_DAMP)

#: The forms: season, trend, damped.
FORMS = [
    (season, trend, damped)
    for season in (None, "add", "mul")
    for trend, damped in ((False, False), (True, False), (True, True))
]


def _series(n: int, season: str | None, seed: int) -> np.ndarray:
    """A level rising 0.2 a row with a walk on it, and a season of 12
    added (amplitude 5) or multiplied (a tenth either way)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    base = 50.0 + 0.2 * t + np.cumsum(rng.normal(0.0, 0.3, n))
    wave = np.sin(2 * np.pi * t / M)
    if season == "add":
        return base + 5.0 * wave
    if season == "mul":
        return base * (1.0 + 0.1 * wave)
    return base


def _initial(season: str | None) -> list[float]:
    one, amp = (1.0, 0.1) if season == "mul" else (0.0, 5.0)
    return [one + amp * np.sin(2 * np.pi * p / M) for p in range(M)]


def _spec(season, trend, damped, start="known", **kw):
    args: dict = dict(targets=["y"], half_life=H_LEVEL, min_weight=0.0, start=start)
    if start == "known":
        args["initial_level"] = 50.0
    if season:
        args.update(seasonal=season, seasonal_periods=M, seasonal_half_life=H_SEASON)
        if start == "known":
            args["initial_seasonal"] = _initial(season)
    if trend:
        args["trend_half_life"] = H_TREND
        if start == "known":
            args["initial_trend"] = 0.2
    else:
        args["trend"] = False
    if damped:
        args["damping_half_life"] = H_DAMP
    args.update(kw)
    return rp.spec.holt("h", **args)


def _fit(spec, frame: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([spec]).fit_predict(frame)["h"].struct.unnest()


def _ulps(got: np.ndarray, want: np.ndarray) -> float:
    """The largest distance between the two, in ulps of the larger."""
    scale = np.spacing(np.maximum(np.abs(got), np.abs(want)))
    return float(np.max(np.abs(got - want) / scale))


def _holtwinters(y, season, trend, damped, start="known"):
    known = start == "known"
    model = ExponentialSmoothing(
        y,
        trend="add" if trend else None,
        damped_trend=damped,
        seasonal=season,
        seasonal_periods=M if season else None,
        initialization_method=start,
        initial_level=50.0 if known else None,
        initial_trend=0.2 if known and trend else None,
        initial_seasonal=_initial(season) if known and season else None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(
            smoothing_level=ALPHA,
            smoothing_trend=BETA if trend else None,
            smoothing_seasonal=GAMMA if season else None,
            damping_trend=PHI if damped else None,
            optimized=False,
        )


#: The unit roundoff, ``2**-53``.
U = 2.0**-53

#: The exact decays the parameters are read from: the level's, the trend's,
#: the season's over its 12 rows, and the damping, each ``2^(-s/h)``.
EXACT_DECAYS = (
    mpmath.power(2, -mpmath.mpf(1) / H_LEVEL),
    mpmath.power(2, -mpmath.mpf(1) / H_TREND),
    mpmath.power(2, -mpmath.mpf(M) / H_SEASON),
    mpmath.power(2, -mpmath.mpf(1) / H_DAMP),
)


def _exact_recursion(y, season, trend, damped, decays):
    """The known-start recursion on a unit row clock, in mpmath: each
    update the weighted mean ``λ·old + (1 − λ)·new``, the season's ``new``
    read against the level carried to the row. Returns each row's
    prediction, and the last level and slope."""
    lam_l, lam_b, lam_s, phi = decays
    level, slope = mpmath.mpf(50.0), mpmath.mpf(0.2) if trend else mpmath.mpf(0)
    seas = [mpmath.mpf(v) for v in _initial(season)] if season else []
    mul = season == "mul"
    preds = []
    for i, yi in enumerate(y):
        yi, p = mpmath.mpf(float(yi)), i % M
        big = level + (phi * slope if damped else slope) if trend else level
        preds.append(big * seas[p] if mul else big + (seas[p] if season else 0))
        obs = yi / seas[p] if mul else yi - (seas[p] if season else 0)
        new_level = lam_l * big + (1 - lam_l) * obs
        if trend:
            carried = slope * (phi if damped else 1)
            slope = lam_b * carried + (1 - lam_b) * (new_level - level)
        if season:
            seas[p] = lam_s * seas[p] + (1 - lam_s) * (yi / big if mul else yi - big)
        level = new_level
    return preds, level, slope


@functools.cache
def _exact(season, trend, damped, seed: int):
    """The exact predictions, last level and last slope at 50 digits, and
    beside each its condition ``Σ_k |∂v/∂λ_k|·λ_k`` over the four decays,
    by a difference at a step of ``1e-30`` of each."""
    y = _series(600, season, seed)
    with mpmath.workdps(50):
        base = _exact_recursion(y, season, trend, damped, EXACT_DECAYS)
        flat = [*base[0], base[1], base[2]]
        cond = [mpmath.mpf(0)] * len(flat)
        eps = mpmath.mpf(10) ** -30
        for k in range(4):
            decays = list(EXACT_DECAYS)
            decays[k] *= 1 + eps
            moved = _exact_recursion(y, season, trend, damped, decays)
            for i, (a, b) in enumerate(zip([*moved[0], moved[1], moved[2]], flat, strict=True)):
                cond[i] += abs(a - b) / eps
        value = np.array([float(v) for v in flat])
        return value, np.array([float(c) for c in cond])


def _within(got: np.ndarray, value: np.ndarray, cond: np.ndarray) -> float:
    """The largest gap from the exact value, in units of ``u·(|v| + c)``."""
    return float(np.max(np.abs(got - value) / (U * (np.abs(value) + cond))))


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(("season", "trend", "damped"), FORMS)
def test_every_form_is_statsmodels_exponential_smoothing(season, trend, damped, seed):
    """``holt`` is held to the exact recursion: each prediction, and the
    last level and slope, within ``12·u·(|v| + c)`` of the value ``v`` at
    50 digits, ``c`` its condition in the four decays. The decays are the
    platform's ``exp2``, each within ``LIBM + 1 = 7`` units of ``u`` of the
    exact one (the call and its argument's rounding), which moves ``v`` by
    at most ``7·u·c``; the rest is the recursion's rounding, which it
    contracts. The slope is learned from differences of levels, so it is
    read in units of ``u·(|l| + c)``, ``l`` the level. Measured on macOS
    arm64 over the 27 cases: at most 5.8 units (the multiplicative
    season's), the slope 0.083; ``c`` is at most half of ``|v|``.

    statsmodels' ``ExponentialSmoothing`` is a second opinion, held to the
    same exact value at its own bound: it agreed with ``holt`` to the bit on
    macOS and Linux x86-64, but on Windows Server 2022 under Python 3.14 it
    read the damped forms 6 to 63 ulps from ``holt``, while the forms
    without damping agreed. Its parameters are Python's ``0.5 ** x``, the
    platform's ``pow``. So it is held at 128 ulps of the exact value (6 on
    macOS), and ``holt`` alone to the exact recursion's bound."""
    y = _series(600, season, seed)
    out = _fit(_spec(season, trend, damped), pl.DataFrame({"y": y}))
    pred = out["pred_y"].to_numpy()
    level, slope = out["coef"][-1][0], out["coef"][-1][1]
    value, cond = _exact(season, trend, damped, seed)
    assert _within(np.append(pred, level), value[:-1], cond[:-1]) <= 12.0
    if trend:
        # The slope is learned from differences of levels, so its rounding
        # is of the level's size, not its own.
        gap = abs(slope - value[-1]) / (U * (abs(value[-2]) + cond[-1]))
        assert gap <= 12.0, gap
    else:
        assert slope == 0.0
    res = _holtwinters(y, season, trend, damped)
    assert _ulps(np.asarray(res.fittedvalues), value[:-2]) <= 128.0
    assert _ulps(np.asarray(res.level)[-1:], value[-2:-1]) <= 128.0
    if trend:
        assert _ulps(np.asarray(res.trend)[-1:], value[-1:]) <= 128.0


@pytest.mark.parametrize(("season", "trend", "damped"), FORMS)
def test_the_heuristic_start_is_statsmodels(season, trend, damped):
    """Withheld as the model's own warm-up while the start holds its rows
    (10 without a season, 5 seasons with one), then statsmodels' heuristic
    start: its states and the first forecast. The forecasts after it are
    not statsmodels', whose gains take ten rows for a long history: they are
    the weighted means that go on from the held rows' own weight."""
    y = _series(600, season, 3)
    out = _fit(_spec(season, trend, damped, start="heuristic"), pl.DataFrame({"y": y}))
    n = 5 * M if season else 10
    pred = out["pred_y"].to_numpy()
    assert np.isnan(pred[:n]).all() and not np.isnan(pred[n:]).any()
    assert out["withheld_reason"][:n].to_list() == ["below_warm_rows"] * n
    assert out["withheld_reason"][n:].is_null().all()
    assert _start_ulps(season, trend, damped, 3) <= 16.0
    cfg = _cfg(season, trend, damped, _statsmodels_start(y[:n], season, trend))
    steps = np.ones(600) - (np.arange(600) == 0)
    want = _written_out(cfg, range(600), y, np.ones(600), steps, held=n, line=9.0)
    np.testing.assert_allclose(pred[n:], want[n:], rtol=1e-12)
    theirs = np.asarray(_holtwinters(y, season, trend, damped, start="heuristic").fittedvalues)
    assert np.abs(pred[n + 1 :] - theirs[n + 1 :]).max() > 1e-3


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize(("season", "trend", "damped"), FORMS)
def test_a_known_start_handed_statsmodels_heuristic_states_is_its_whole_fit(
    season, trend, damped, seed
):
    """For statsmodels' recursion from its heuristic start, at every row from
    the first, hand its initial states to ``start="known"``."""
    y = _series(600, season, seed)
    level, slope, seasonal = _statsmodels_start(y[: _heuristic_rows(season)], season, trend)
    given = {"initial_level": level}
    if trend:
        given["initial_trend"] = slope
    if season:
        given["initial_seasonal"] = seasonal
    pred = _fit(_spec(season, trend, damped, **given), pl.DataFrame({"y": y}))["pred_y"].to_numpy()
    res = _holtwinters(y, season, trend, damped, start="heuristic")
    assert _ulps(pred, np.asarray(res.fittedvalues)) <= 16.0


@pytest.mark.parametrize("error", ["add", "mul"])
@pytest.mark.parametrize(("season", "trend", "damped"), [f for f in FORMS if f[0] != "mul"])
def test_the_error_type_does_not_enter_the_ets_recursion(season, trend, damped, error):
    y = _series(2000, season, 4)
    pred = _fit(_spec(season, trend, damped), pl.DataFrame({"y": y}))["pred_y"].to_numpy()
    model = ETSModel(
        y,
        error=error,
        trend="add" if trend else None,
        damped_trend=damped,
        seasonal=season,
        seasonal_periods=M if season else None,
        initialization_method="known",
        initial_level=50.0,
        initial_trend=0.2 if trend else None,
        initial_seasonal=_initial(season) if season else None,
    )
    params = [ALPHA] + [ALPHA * BETA] * trend + [GAMMA] * bool(season) + [PHI] * damped
    res = model.smooth(np.array(params))
    assert _ulps(pred, np.asarray(res.fittedvalues)) <= 16.0


# --- the 50-seed grids, recorded in the oracle ledger ------------------------

GRID_SEEDS = range(50)
SEASONAL_FORMS = [f for f in FORMS if f[0]]
#: The forms `ETSModel` computes as `holt` does: an additive season.
ETS_FORMS = [f for f in SEASONAL_FORMS if f[0] == "add"]


def _form(season, trend, damped) -> str:
    return f"{season}_{'damped' if damped else 'add' if trend else 'none'}"


def _heuristic_rows(season) -> int:
    return 5 * M if season else 10


def _statsmodels_start(y, season, trend) -> tuple[float, float, list[float]]:
    """statsmodels' heuristic level, slope and seasonal values on ``y``."""
    level, slope, seasonal = _initialization_heuristic(
        y,
        trend="add" if trend else None,
        seasonal=season or None,
        seasonal_periods=M if season else None,
    )
    return float(level), float(slope) if trend else 0.0, [] if not season else list(seasonal)


def _cfg(season, trend, damped, start: tuple[float, float, list[float]]) -> dict:
    """The definitions' parameters at this file's half-lives, a row a bucket,
    from the states ``start``."""
    return dict(
        m=M,
        period=float(M),
        period_units=M,
        season=season,
        level=start[0],
        trend=start[1],
        seasonal=start[2],
        has_trend=trend,
        h_level=H_LEVEL,
        h_trend=H_TREND,
        h_season=H_SEASON,
        h_damp=H_DAMP if damped else np.inf,
    )


@functools.cache
def _grid_pred(start: str, season, trend, damped, seed: int) -> np.ndarray:
    """``holt``'s predictions on seed ``seed``'s 600 rows."""
    y = _series(600, season, seed)
    return _fit(_spec(season, trend, damped, start=start), pl.DataFrame({"y": y}))[
        "pred_y"
    ].to_numpy()


@functools.cache
def _grid_start(season, trend, damped, seed: int) -> np.ndarray:
    """What the heuristic start gives on seed ``seed``'s rows: the level, the
    slope and the seasonal values once its rows are held and replayed, then
    the first forecast."""
    n = _heuristic_rows(season)
    y = _series(600, season, seed)
    bank = rp.ModelBank([_spec(season, trend, damped, start="heuristic")])
    bank.fit(pl.DataFrame({"y": y[:n]}))
    states = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
    seasonal = [states[f"seasonal_{p}"] for p in range(M)] if season else []
    pred = bank.fit_predict(pl.DataFrame({"y": y[n : n + 1]}))["h"].struct.field("pred_y")[0]
    return np.array([states["level"], states["trend"] if trend else 0.0, *seasonal, pred])


def _start_ulps(season, trend, damped, seed: int) -> float:
    """The largest distance of ``_grid_start`` from statsmodels' states after
    the same rows and its forecast of the next, in ulps of the level: the
    slope and an added season are differences of levels. A factor's is in
    ulps of the factor."""
    n = _heuristic_rows(season)
    got = _grid_start(season, trend, damped, seed)
    res = _holtwinters(_series(600, season, seed), season, trend, damped, start="heuristic")
    level = np.asarray(res.level)[n - 1]
    want = np.array(
        [
            level,
            np.asarray(res.trend)[n - 1] if trend else 0.0,
            *(np.asarray(res.season)[n - M : n] if season else []),
            np.asarray(res.fittedvalues)[n],
        ]
    )
    size = np.full(len(want), abs(level))
    if season == "mul":
        size[2:-1] = np.abs(want[2:-1])
    return float(np.max(np.abs(got - want) / np.spacing(size)))


ledger.guard(
    "holtwinters_known",
    lambda: [_grid_pred("known", *f, s) for f in SEASONAL_FORMS for s in GRID_SEEDS],
    oracles=["mpmath", "statsmodels"],
    bits=52,
)
ledger.guard(
    "holtwinters_heuristic",
    lambda: [_grid_start(*f, s) for f in SEASONAL_FORMS for s in GRID_SEEDS],
    oracles=["statsmodels"],
    bits=52,
)
ledger.guard(
    "ets_known",
    lambda: [_grid_pred("known", *f, s) for f in ETS_FORMS for s in GRID_SEEDS],
    oracles=["statsmodels"],
    bits=52,
)


def _ets_smooth(y, season, trend, damped, error) -> np.ndarray:
    model = ETSModel(
        y,
        error=error,
        trend="add" if trend else None,
        damped_trend=damped,
        seasonal=season,
        seasonal_periods=M if season else None,
        initialization_method="known",
        initial_level=50.0,
        initial_trend=0.2 if trend else None,
        initial_seasonal=_initial(season) if season else None,
    )
    params = [ALPHA] + [ALPHA * BETA] * trend + [GAMMA] * bool(season) + [PHI] * damped
    return np.asarray(model.smooth(np.array(params)).fittedvalues)


class TestFiftySeeds:
    """Each seasonal form over seeds 0-49 of 600 rows, the largest distance
    of a seed's predictions from statsmodels' in ulps, recorded in
    ``oracles.toml`` with a floor at the bound the one-seed tests hold:
    under it the distance is the platforms' last bits in ``exp2`` and
    ``pow``, not a difference in the recursion."""

    @pytest.mark.oracle_grid(
        reason="50 seeds x 6 seasonal forms against the exact recursion; ExponentialSmoothing too"
    )
    def test_holtwinters_known(self):
        """``holt`` held to the exact recursion at 50 digits, each seed's
        largest gap in units of ``u·(|v| + c)`` (``_within``, ``c`` its
        condition in the four decays), recorded, at the bound the one-seed
        test derives: 12. ``ExponentialSmoothing`` is the second opinion,
        held to the same exact value at its own bound of 128 ulps, as in
        the one-seed test. Its decays are Python's ``0.5 ** x``, the
        platform's ``pow``, where ``holt``'s are its ``exp2``, and the two
        sides are two computations of the exact value, not one: CI's Linux
        x86-64 read them up to 7 ulps apart in the damped and multiplicative
        forms (2026-11-29), past the 5 this grid once held ``holt`` to
        against statsmodels, where macOS reads them equal."""
        worst, second = {}, {}
        for f in SEASONAL_FORMS:
            gaps, ulps = [], []
            for s in GRID_SEEDS:
                value, cond = _exact(*f, s)
                gaps.append(_within(_grid_pred("known", *f, s), value[:-2], cond[:-2]))
                fitted = _holtwinters(_series(600, f[0], s), *f).fittedvalues
                ulps.append(_ulps(np.asarray(fitted), value[:-2]))
            ledger.record("holtwinters_known", f"{_form(*f)}_exact", gaps, floor=12.0)
            worst[_form(*f)] = max(gaps)
            second[_form(*f)] = max(ulps)
        print(f"holt, known start, worst units of u(|v| + c) from the exact: {worst}")
        print(f"ExponentialSmoothing, known start, worst ulps from the exact: {second}")
        assert max(worst.values()) <= 12.0, worst
        assert max(second.values()) <= 128.0, second

    @pytest.mark.oracle_grid(reason="50 seeds x 6 seasonal forms, the heuristic start")
    def test_holtwinters_heuristic(self):
        """The states the heuristic start fits and the first forecast served,
        against statsmodels'. The forecasts after it are weighed otherwise by
        design, and held to the definitions written out
        (``test_the_heuristic_start_is_statsmodels``)."""
        worst = {}
        for f in SEASONAL_FORMS:
            ulps = [_start_ulps(*f, s) for s in GRID_SEEDS]
            ledger.record("holtwinters_heuristic", f"{_form(*f)}_start", ulps, floor=16.0)
            worst[_form(*f)] = max(ulps)
        print(f"ExponentialSmoothing, heuristic start, worst ulps: {worst}")
        assert max(worst.values()) <= 16.0, worst

    @pytest.mark.oracle_grid(reason="50 seeds x 3 additive seasonal forms x 2 errors, ETSModel")
    def test_ets_known(self):
        worst = {}
        for f in ETS_FORMS:
            for error in ("add", "mul"):
                ulps = [
                    _ulps(
                        _grid_pred("known", *f, s),
                        _ets_smooth(_series(600, f[0], s), *f, error),
                    )
                    for s in GRID_SEEDS
                ]
                case = f"{_form(*f)}_{error}_error"
                ledger.record("ets_known", case, ulps, floor=16.0)
                worst[case] = max(ulps)
        print(f"ETSModel, known start, worst ulps: {worst}")
        assert max(worst.values()) <= 16.0, worst


# --- what statsmodels cannot compute: the definitions written out ------------


def _written_out(cfg: dict, clock, ys, ws, steps, held=None, line=0.0):
    """The model from its definitions: the level's update a weighted mean
    whose weight is ``A / u``, the weight of the rows learned since the start
    over the share ``u`` of a settled span they fill; a seasonal value a weighted mean of its
    visits' rows, its weight ``W`` starting where a bucket's share of the
    level's, one lot a season, saturates, and decayed and grown; a slope counted by the clock it was
    measured over, ``s``, up to ``√3/ln 2`` trend half-lives, whatever its row's
    weight, so its weight starts at that over ``1 − λ``; the damped slope
    ``(l' − l) φ^s / φ_s``; the phase from each row's own clock value
    against the epoch, in integers (a clock column, M13-11); the steps as
    the stream decays by them. Returns each row's prediction.

    With ``held``, the states are read from the first ``held`` rows, the slope
    over ``line`` of their clock, and once those are replayed each piece weighs
    what it was read from: the level the rows' own weight, the slope at most
    ``line``, a seasonal value at most its visits' weight."""
    m, period = cfg["m"], cfg["period"]
    seasonal, mul = cfg["season"] is not None, cfg["season"] == "mul"
    level, slope = cfg["level"], cfg["trend"]
    seas = list(cfg["seasonal"]) if seasonal else []
    at: list[float | None] = [None] * m
    wp: list[float | None] = [None] * m
    since, decayed, origin = period / m if seasonal else 1.0, 0.0, 0
    preds = []

    def half(s, h):
        return 0.5 ** (s / h) if np.isfinite(h) else 1.0

    weights = {"trend": None}
    # the level's rows since the start, decayed, and the share of a settled
    # span they have yet to fill
    rows, unfilled = 0.0, 1.0
    own = [0.0] * m  # each phase's visits' weight

    def mean(old, new, lam, share, which, start=1.0):
        held = start / (1.0 - lam) if weights[which] is None else weights[which]
        weights[which] = lam * held + share
        return (lam * held * old + share * new) / weights[which]

    for i, (c, y, w, d) in enumerate(zip(clock, ys, ws, steps, strict=True)):
        if i == held:
            unfilled = 0.0
            if cfg["has_trend"]:
                weights["trend"] = min(weights["trend"], line)
            wp = [None if a is None else min(a, o) for a, o in zip(wp, own, strict=True)]
        if w == 0.0:
            # Weight 0: predicted at its own phase, and counted in no clock.
            s = since + d
            p = ((m * (c - origin)) // cfg["period_units"]) % m if seasonal else 0
            big = level + (s * slope if cfg["h_damp"] == np.inf else 0.0)
            preds.append(big * seas[p] if mul else big + (seas[p] if seasonal else 0.0))
            continue
        p = ((m * (c - origin)) // cfg["period_units"]) % m if seasonal else 0
        decayed += d
        s = since + d
        if np.isfinite(cfg["h_damp"]):
            phi = half(1.0, cfg["h_damp"])
            phi_s = phi * (1.0 - phi**s) / (1.0 - phi)
        else:
            phi_s = s
        big = level + phi_s * slope
        preds.append(big * seas[p] if mul else big + (seas[p] if seasonal else 0.0))
        if y is None or (mul and y <= 0.0):
            since = s
            continue
        obs = y / seas[p] if mul else y - (seas[p] if seasonal else 0.0)
        lam = half(s, cfg["h_level"])
        rows, unfilled = lam * rows + w, lam * unfilled
        gain = w * (1.0 - unfilled) / rows
        new_level = big + gain * (obs - big)
        if cfg["has_trend"]:
            damped = np.isfinite(cfg["h_damp"])
            carried = slope * (half(s, cfg["h_damp"]) if damped else 1.0)
            rise = (new_level - level) * (half(s, cfg["h_damp"]) / phi_s if damped else 1.0 / s)
            c = min(s, 3**0.5 / np.log(2) * cfg["h_trend"])
            slope = mean(carried, rise, half(s, cfg["h_trend"]), c, "trend", start=c)
        if seasonal:
            gap = period if at[p] is None else decayed - at[p]
            seen = y / big if mul else y - big
            lam = half(gap, cfg["h_season"])
            # a bucket's share of the level's weight, one lot a season
            bucket = rows / (1.0 - unfilled) * (1.0 - half(period / m, cfg["h_level"]))
            held_p = bucket / (1.0 - lam) if wp[p] is None else wp[p]
            seas[p] = (lam * held_p * seas[p] + w * seen) / (lam * held_p + w)
            wp[p] = lam * held_p + w
            own[p] += w
            at[p] = decayed
        level, since = new_level, 0.0
    return np.array(preds)


@pytest.mark.parametrize("season", ["add", "mul"])
def test_a_temporal_clock_reads_its_phase_from_its_raw_values(season):
    """Hourly rows over a daily season of 24 values, with hours missing, a
    night's gap that ``gap_cap`` shortens to 2 hours, rows of weights 0.5
    and 2.5, a null target and rows of weight 0: every row's phase is its
    own hour of the day, whatever the steps between, and every prediction is
    the definitions' (a weighted mean's arithmetic, so within 1e-12)."""
    rng = np.random.default_rng(5)
    start = datetime(2026, 3, 2, 5)
    hours = [h for h in range(24 * 12) if not (100 <= h < 112) and h % 37 != 3]
    clock = [start + timedelta(hours=h) for h in hours]
    n = len(hours)
    hour = np.array([(5 + h) % 24 for h in hours])
    base = 30.0 + 0.01 * np.array(hours) + rng.normal(0, 0.2, n)
    wave = np.sin(2 * np.pi * hour / 24)
    y = base + 3 * wave if season == "add" else base * (1 + 0.1 * wave)
    ys: list[float | None] = [float(v) for v in y]
    ys[40] = None
    ws = np.ones(n)
    ws[7::11] = 0.5
    ws[9::13] = 2.5
    ws[20::29] = 0.0
    init = [(1.0 if season == "mul" else 0.0)] * 24
    spec = rp.spec.holt(
        "h",
        targets=["y"],
        clock="t",
        weight="w",
        gap_cap="2h",
        half_life="5h",
        trend_half_life="2d",
        seasonal=season,
        seasonal_periods=24,
        period="1d",
        seasonal_half_life="4d",
        start="known",
        initial_level=30.0,
        initial_trend=0.0,
        initial_seasonal=init,
        min_weight=0.0,
    )
    frame = pl.DataFrame({"t": clock, "y": ys, "w": ws}, schema_overrides={"y": pl.Float64})
    pred = _fit(spec, frame)["pred_y"].to_numpy()
    ns = [int((c - datetime(1970, 1, 1)).total_seconds()) * 10**9 for c in clock]
    # The steps the stream decays by: seconds since the last row of
    # positive weight, capped at 2 hours.
    steps, last = [], None
    for c, w in zip(ns, ws, strict=True):
        steps.append(0.0 if last is None else min((c - last) / 1e9, 7200.0))
        if w > 0:
            last = c
    cfg = dict(
        m=24,
        period=86400.0,
        period_units=86400 * 10**9,
        season=season,
        level=30.0,
        trend=0.0,
        seasonal=init,
        has_trend=True,
        h_level=5 * 3600.0,
        h_trend=2 * 86400.0,
        h_season=4 * 86400.0,
        h_damp=np.inf,
    )
    want = _written_out(cfg, ns, ys, ws, steps)
    np.testing.assert_allclose(pred, want, rtol=1e-12)


@pytest.mark.parametrize("clock", [False, True])
def test_a_row_of_weight_zero_is_as_if_absent(clock):
    """Every other row's output is the stream's without it, to the bit. With
    a clock column it keeps its own place in the season, and without one it
    counts in no clock, so the row after it takes its place."""
    n = 300
    y = _series(n, "add", 6)
    df = pl.DataFrame(
        {"t": np.arange(n) * 2, "y": y, "w": np.where(np.arange(n) % 17 == 9, 0.0, 1.0)}
    )
    kw = dict(weight="w", clock="t", gap_cap=1000.0, period=2.0 * M) if clock else dict(weight="w")
    spec = _spec("add", True, True, **kw)
    full = _fit(spec, df)
    keep = (df["w"] > 0).to_numpy()
    thin = _fit(spec, df.filter(pl.Series(keep)))
    for f in ("pred_y", "weight_sum", "coef"):
        assert full[f].filter(pl.Series(keep)).equals(thin[f], null_equal=True), f
    assert full["pred_y"].filter(pl.Series(~keep)).is_not_null().all(), "it is predicted"


@pytest.mark.parametrize("y_row", [0.0, -2.0, 1e-300])
def test_a_multiplicative_target_of_zero_or_below_is_predicted_and_not_learned(y_row):
    """Its prediction stands, its reason names it, and every row after is
    the stream's with its target null: not learned. A target above 0, the
    smallest a double holds near it, is learned."""
    y = _series(200, "mul", 7)
    y[120] = y_row
    spec = _spec("mul", True, False)
    out = _fit(spec, pl.DataFrame({"y": y}))
    nulled = [None if i == 120 else float(v) for i, v in enumerate(y)]
    other = _fit(spec, pl.DataFrame({"y": nulled}, schema={"y": pl.Float64}))
    assert out["pred_y"][120] is not None
    if y_row > 0:
        assert out["withheld_reason"][120] is None
        assert not out["pred_y"][121:].equals(other["pred_y"][121:])
    else:
        assert out["withheld_reason"][120] == "target_not_positive"
        assert out["withheld_reason"].null_count() == 199
        assert out["pred_y"][121:].equals(other["pred_y"][121:])


def test_a_holt_without_a_season_writes_the_schema_it_wrote_before():
    """A `holt` without a season, warm-started as before seasons, writes the
    same columns in the same dtypes, its `withheld_reason` the `Categorical`
    every spec's is."""
    frame = pl.DataFrame({"y": _series(50, None, 3)})
    for spec in (
        rp.spec.holt("h", targets=["y"], half_life=H_LEVEL),
        rp.spec.holt("h", targets=["y"], half_life=H_LEVEL, trend=False),
    ):
        out = _fit(spec, frame)
        assert out.schema == pl.Schema(
            {
                "pred_y": pl.Float64,
                "resid_y": pl.Float64,
                "weight_sum": pl.Float64,
                "settled_frac": pl.Float64,
                "withheld_reason": pl.Categorical(),
                "coef": pl.List(pl.Float64),
            }
        )
    ew = rp.ModelBank([rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=10.0)])
    got = ew.fit_predict(pl.DataFrame({"x": [1.0, 2.0], "y": [1.0, 2.0]}))["m"]
    assert got.struct.field("withheld_reason").dtype == pl.Categorical


@pytest.mark.parametrize("season", ["add", "mul"])
def test_only_a_multiplicative_season_names_not_positive(season):
    """A multiplicative season's row whose target is 0 names
    `target_not_positive`; an additive season's names nothing. The dtype is
    the `Categorical` every spec's is."""
    y = _series(200, season, 7)
    y[120] = 0.0
    out = _fit(_spec(season, True, False), pl.DataFrame({"y": y}))
    assert out.schema["withheld_reason"] == pl.Categorical
    if season == "mul":
        assert out["withheld_reason"][120] == "target_not_positive"
    assert out["withheld_reason"].null_count() == (199 if season == "mul" else 200)


@pytest.mark.parametrize("start", ["known", "heuristic"])
def test_chunks_and_a_save_go_on_to_the_bit(start):
    """One chunk and many, the heuristic start's rows held across the
    chunks' edges, give the same output to the bit; so does a state saved
    while the start holds its rows, and after, and loaded."""
    n = 400
    y = _series(n, "mul", 8)
    df = pl.DataFrame({"y": y, "w": np.where(np.arange(n) % 9 == 4, 0.5, 1.0)})
    spec = _spec("mul", True, True, start=start, weight="w")
    one = rp.ModelBank([spec]).fit_predict(df)["h"].struct.unnest().drop("coef")
    for size in (1, 7, 61):
        bank = rp.ModelBank([spec])
        many = pl.concat([bank.fit_predict(df.slice(i, size)) for i in range(0, n, size)])
        assert one.equals(many["h"].struct.unnest().drop("coef"), null_equal=True), size
    for cut in (30, 200):
        a = rp.ModelBank([spec])
        a.fit_predict(df.slice(0, cut))
        buf = io.BytesIO()
        a.save(buf)
        b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[spec])
        rest = df.slice(cut)
        assert a.fit_predict(rest).equals(b.fit_predict(rest), null_equal=True), cut


def test_the_state_is_held_to_max_state_bytes_on_both_sides():
    """A season of a year's hours under the heuristic start needs 1,717,105
    bytes for one target: refused at the default 256 KB with the bytes it
    needs, built at exactly them, refused a byte below."""
    kw = dict(
        seasonal="add",
        seasonal_periods=8760,
        seasonal_half_life=1e5,
        start="heuristic",
        targets=["y"],
        half_life=10.0,
    )
    need = 2048 + (91 + 27 * 8760 + 41 * 5 * 8760)
    frame = pl.DataFrame({"y": [1.0, 2.0]})
    with pytest.raises(Exception, match=f"raise max_state_bytes to at least {need}"):
        rp.ModelBank([rp.spec.holt("h", **kw)]).fit_predict(frame)
    rp.ModelBank([rp.spec.holt("h", max_state_bytes=need, **kw)]).fit_predict(frame)
    with pytest.raises(Exception, match="max_state_bytes"):
        rp.ModelBank([rp.spec.holt("h", max_state_bytes=need - 1, **kw)]).fit_predict(frame)


# --- the heuristic start on a clock that is not one row a bucket (task 613) --


def _dense_frame(season: str, seed: int) -> tuple[pl.DataFrame, np.ndarray, int]:
    """Rows on a clock of buckets 1 unit wide, ``M`` a season: one to four
    rows a bucket until the start's 60th bucket, then one; each bucket's
    weights sum to 1, its last row at ``k + 0.75``, and every value and
    weight a multiple of a power of two, so each bucket's weighted mean is
    exact. Returns the frame, the bucket means and where the single-row
    buckets begin."""
    n_buckets, single = 300, 5 * M
    y = _series(n_buckets, season, seed)
    rng = np.random.default_rng(seed + 100)
    offsets = {1: [0.75], 2: [0.25, 0.75], 3: [0.25, 0.5, 0.75], 4: [0.0, 0.25, 0.5, 0.75]}
    weights = {1: [1.0], 2: [0.5, 0.5], 3: [0.25, 0.25, 0.5], 4: [0.125, 0.125, 0.25, 0.5]}
    ts, ys, ws, means = [], [], [], []
    for k in range(n_buckets):
        r = 1 + (k * 7) % 4 if k < single - 1 else 1
        spread = np.round(rng.normal(0.0, 0.5, r) * 64) / 64
        vals = np.round(y[k] * 64) / 64 + (spread - np.average(spread, weights=weights[r]))
        if season == "mul":
            vals = np.maximum(vals, 1.0)
        ts += [k + o for o in offsets[r]]
        ys += list(vals)
        ws += weights[r]
        means.append(float(np.average(vals, weights=weights[r])))
    frame = pl.DataFrame({"t": ts, "y": ys, "w": ws})
    return frame, np.array(means), single


@pytest.mark.parametrize(("season", "trend", "damped"), [f for f in FORMS if f[0]])
def test_rows_sharing_a_bucket_start_as_statsmodels_on_the_bucket_means(season, trend, damped):
    """Several rows a bucket: the start reads each bucket's weighted mean as
    one value at the clock of its last row, so with each bucket's weights
    summing to 1 and its last row a bucket after the last one's, the
    first forecast is that of statsmodels' ``ExponentialSmoothing`` with
    the heuristic start on the bucket means, within the 16 ulps the start
    is held to at one row a bucket, and the stream goes on from it as from
    those means."""
    frame, means, single = _dense_frame(season, 4)
    spec = _spec(season, trend, damped, start="heuristic", clock="t", gap_cap=100.0, weight="w")
    out = _fit(spec, frame)
    pred = out["pred_y"].to_numpy()
    last = np.floor(frame["t"].to_numpy())
    held = last < single
    assert np.isnan(pred[held]).all()
    assert out["withheld_reason"].filter(pl.Series(held)).eq("below_warm_rows").all()
    res = _holtwinters(means, season, trend, damped, start="heuristic")
    first = np.asarray(res.fittedvalues)[single : single + 1]
    assert _ulps(pred[~held][:1], first) <= 16.0
    cfg = _cfg(season, trend, damped, _statsmodels_start(means[:single], season, trend))
    n = len(means)
    steps = np.ones(n) - (np.arange(n) == 0)
    want = _written_out(cfg, range(n), means, np.ones(n), steps, held=single, line=9.0)
    np.testing.assert_allclose(pred[~held], want[single:], rtol=1e-12)


def _weekday_frame(season: str, seed: int, n: int = 60 * 7) -> pl.DataFrame:
    """Rows Monday to Friday on a clock in days, day 0 a Monday, about a
    rising level with a weekly pattern."""
    rng = np.random.default_rng(seed)
    days = np.array([d for d in range(n) if d % 7 < 5], dtype=float)
    pattern = np.array([2.0, 1.0, 0.0, -1.0, -2.0, 0.0, 0.0])[days.astype(int) % 7]
    base = 40.0 + 0.1 * days + np.cumsum(rng.normal(0.0, 0.2, len(days)))
    y = base + pattern if season == "add" else base * (1.0 + 0.04 * pattern)
    return pl.DataFrame({"t": days, "y": y})


@pytest.mark.parametrize("season", ["add", "mul"])
def test_a_week_of_weekdays_starts_as_statsmodels_on_the_weekdays(season):
    """7 values a week on rows from Monday to Friday: the start reads the
    series with the weekend taken out, a season of the 5 days it visits,
    as the definition would. Its first 25 rows (5 seasons of 5) are held;
    its seasonal values are statsmodels' ``_initialization_heuristic`` on
    them at ``seasonal_periods=5``, Saturday and Sunday the neutral 0 or 1;
    its line is the least-squares line (NumPy's ``polyfit``) through the
    first 10 values of pandas' centred moving average over 5, against
    their days, one day before the first at ``x = 0``; and from those
    states every prediction is the definitions written out, the slope
    weighed by the days those 10 values span."""
    frame = _weekday_frame(season, 2)
    days, y = frame["t"].to_numpy(), frame["y"].to_numpy()
    spec = rp.spec.holt(
        "h",
        targets=["y"],
        clock="t",
        gap_cap=10.0,
        half_life=4.0,
        trend_half_life=30.0,
        seasonal=season,
        seasonal_periods=7,
        period=7.0,
        seasonal_half_life=40.0,
        start="heuristic",
        min_weight=0.0,
    )
    out = _fit(spec, frame)
    pred = out["pred_y"].to_numpy()
    n = 25
    assert np.isnan(pred[:n]).all() and not np.isnan(pred[n:]).any()
    _, _, five = _initialization_heuristic(y[:n], trend="add", seasonal=season, seasonal_periods=5)
    neutral = 1.0 if season == "mul" else 0.0
    seasonal = [*five, neutral, neutral]
    ma = pd.Series(y[:n]).rolling(5, center=True).mean().to_numpy()
    keep = ~np.isnan(ma)
    x = (days[:n][keep] - days[:n][keep][0])[:10] + 1.0
    slope, level = np.polyfit(x, ma[keep][:10], 1)
    cfg = dict(
        m=7,
        period=7.0,
        period_units=7,
        season=season,
        level=level,
        trend=slope,
        seasonal=seasonal,
        has_trend=True,
        h_level=4.0,
        h_trend=30.0,
        h_season=40.0,
        h_damp=np.inf,
    )
    steps = np.diff(days, prepend=days[0])
    want = _written_out(
        cfg, days.astype(int).tolist(), list(y), np.ones(len(y)), steps, held=n, line=x[-1] - x[0]
    )
    # Measured at most 1.0e-15 apart (macOS arm64).
    np.testing.assert_allclose(pred[n:], want[n:], rtol=1e-12)


@pytest.mark.parametrize("stream", ["dense", "weekdays"])
def test_a_start_on_buckets_goes_on_to_the_bit_across_chunks_and_a_save(stream):
    """The start that joins rows by bucket, and the one on the days a
    season visits, give the same output in one chunk and many, the held
    bucket split across the chunks' edges, and from a state saved while
    the start holds (inside a bucket) and after, loaded."""
    if stream == "dense":
        df, _, _ = _dense_frame("add", 9)
        spec = _spec("add", True, False, start="heuristic", clock="t", gap_cap=100.0, weight="w")
        cuts = (31, 100, 400)
    else:
        df = _weekday_frame("mul", 9)
        spec = _spec("mul", True, True, start="heuristic", clock="t", gap_cap=10.0, period=12.0)
        cuts = (13, 100)
    one = rp.ModelBank([spec]).fit_predict(df)["h"].struct.unnest().drop("coef")
    for size in (1, 7, 61):
        bank = rp.ModelBank([spec])
        many = pl.concat([bank.fit_predict(df.slice(i, size)) for i in range(0, df.height, size)])
        assert one.equals(many["h"].struct.unnest().drop("coef"), null_equal=True), size
    for cut in cuts:
        a = rp.ModelBank([spec])
        a.fit_predict(df.slice(0, cut))
        buf = io.BytesIO()
        a.save(buf)
        b = rp.ModelBank.load_bytes(buf.getvalue(), specs=[spec])
        rest = df.slice(cut)
        assert a.fit_predict(rest).equals(b.fit_predict(rest), null_equal=True), cut
