"""``quantile`` on errors that come in runs and are learned late, on levels that
change for good, and on both at once (PLAN 1230), by the check loss over the
true quantile's on the same rows (``quantile_streams.py`` has the streams).

The truth is the generator's own conditional quantile. The bar is version 2.2.0,
which served its fit with no level of its residuals: the tables hold the mean and
the standard deviation over seeds 1 to 12 of its excess loss, in percent of the
truth's loss, as the released wheel gave them on these streams at
``quantile_refit_rows=0`` (macOS on arm64, NumPy 2.5.5, 2026-12-30). A mean over
``m`` seeds may be two standard errors over it, ``2 sd / sqrt(m)``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import polars as pl
import pytest

import quantile_streams as streams
from rheon import polars as rp

TIER = "mixed"
INF = float("inf")
SEEDS = 12

#: Of 2.2.0, (mean, standard deviation) in percent, by the stream, the level,
#: whether the errors come in runs and the rows judged: all of them once warm,
#: and those asked about least far ahead, whose noise in ``episodes`` is a
#: third of the average row's.
STEADY = {
    ("bursts", 0.905, True, "all"): (5.04, 0.195),
    ("bursts", 0.905, True, "near"): (6.72, 0.696),
    ("episodes", 0.9, True, "all"): (3.86, 0.630),
    ("episodes", 0.9, True, "near"): (23.4, 3.30),
    ("episodes", 0.2857, True, "all"): (1.14, 0.407),
    ("episodes", 0.2857, True, "near"): (9.69, 0.819),
    ("bursts", 0.905, False, "all"): (4.52, 0.186),
    ("bursts", 0.905, False, "near"): (6.11, 0.942),
    ("episodes", 0.9, False, "all"): (2.60, 0.179),
    ("episodes", 0.9, False, "near"): (21.9, 2.10),
    ("episodes", 0.2857, False, "all"): (0.847, 0.0460),
    ("episodes", 0.2857, False, "near"): (6.61, 0.672),
}

#: Of 2.2.0, by the jump in noise deviations, the level and the half-life in
#: rows: on rows 200 to 1,000 after the jump and on rows 1,000 to 4,000.
BREAKS = {
    (3.0, 0.1, 100.0): ((2.81, 0.862), (1.17, 0.283)),
    (3.0, 0.1, 1000.0): ((113, 8.02), (11.3, 1.19)),
    (3.0, 0.1, INF): ((132, 7.62), (82.3, 4.71)),
    (3.0, 0.5, 100.0): ((1.29, 0.476), (0.835, 0.148)),
    (3.0, 0.5, 1000.0): ((143, 8.24), (5.38, 0.610)),
    (3.0, 0.5, INF): ((224, 10.5), (70.2, 3.93)),
    (3.0, 0.9, 100.0): ((3.84, 2.52), (1.14, 0.236)),
    (3.0, 0.9, 1000.0): ((172, 15.3), (14.6, 2.73)),
    (3.0, 0.9, INF): ((369, 22.3), (86.5, 6.98)),
    (-3.0, 0.1, 100.0): ((4.98, 1.59), (1.17, 0.280)),
    (-3.0, 0.1, 1000.0): ((166, 14.6), (16.9, 2.02)),
    (-3.0, 0.1, INF): ((343, 23.6), (88.4, 9.68)),
    (-3.0, 0.5, 100.0): ((1.21, 0.466), (0.833, 0.153)),
    (-3.0, 0.5, 1000.0): ((141, 10.2), (5.64, 0.889)),
    (-3.0, 0.5, INF): ((222, 13.3), (71.4, 3.84)),
    (-3.0, 0.9, 100.0): ((1.98, 0.786), (1.14, 0.233)),
    (-3.0, 0.9, 1000.0): ((113, 8.40), (11.0, 0.844)),
    (-3.0, 0.9, INF): ((133, 9.57), (82.0, 3.92)),
    (20.0, 0.1, 100.0): ((17.7, 4.07), (1.17, 0.284)),
    (20.0, 0.1, 1000.0): ((1059, 36.7), (170, 11.8)),
    (20.0, 0.1, INF): ((1094, 36.6), (917, 24.8)),
    (20.0, 0.5, 100.0): ((1.40, 0.507), (0.831, 0.147)),
    (20.0, 0.5, 1000.0): ((2106, 63.6), (46.2, 4.74)),
    (20.0, 0.5, INF): ((2338, 68.2), (1270, 25.2)),
    (20.0, 0.9, 100.0): ((2.88, 1.65), (1.13, 0.233)),
    (20.0, 0.9, 1000.0): ((6479, 239), (25.0, 5.26)),
    (20.0, 0.9, INF): ((8758, 250), (3028, 94.9)),
    (-20.0, 0.1, 100.0): ((3.00, 1.32), (1.17, 0.281)),
    (-20.0, 0.1, 1000.0): ((6391, 292), (27.8, 7.40)),
    (-20.0, 0.1, INF): ((8580, 298), (3032, 152)),
    (-20.0, 0.5, 100.0): ((1.55, 0.549), (0.835, 0.153)),
    (-20.0, 0.5, 1000.0): ((2104, 68.2), (45.9, 5.67)),
    (-20.0, 0.5, INF): ((2336, 72.3), (1271, 23.2)),
    (-20.0, 0.9, 100.0): ((16.1, 5.17), (1.13, 0.232)),
    (-20.0, 0.9, 1000.0): ((1074, 36.7), (167, 8.24)),
    (-20.0, 0.9, INF): ((1110, 38.2), (918, 15.8)),
}

#: Of 2.2.0, by the stream, the jump in the target's units, the level and the
#: half-life: 4.6 to 28.6 hours after the jump (6 to 30 for ``episodes``), and from
#: there to the end.
LATE_BREAKS = {
    ("bursts", 3.0, 0.905, "8h"): ((89.6, 6.71), (6.60, 0.472)),
    ("bursts", 3.0, 0.905, INF): ((1715, 73.3), (534, 35.8)),
    ("bursts", -3.0, 0.905, "8h"): ((80.9, 5.41), (4.28, 0.307)),
    ("bursts", -3.0, 0.905, INF): ((269, 15.5), (240, 10.6)),
    ("bursts", 20.0, 0.905, "8h"): ((3329, 142), (5.93, 0.331)),
    ("bursts", 20.0, 0.905, INF): ((19051, 748), (16614, 461)),
    ("bursts", -20.0, 0.905, "8h"): ((775, 33.0), (5.40, 0.429)),
    ("bursts", -20.0, 0.905, INF): ((2090, 87.8), (2041, 60.3)),
    ("episodes", 3.0, 0.9, "48h"): ((53.3, 11.5), (15.9, 2.09)),
    ("episodes", 3.0, 0.9, INF): ((88.7, 15.8), (39.3, 4.91)),
    ("episodes", 3.0, 0.2857, "48h"): ((53.7, 8.21), (12.5, 1.50)),
    ("episodes", 3.0, 0.2857, INF): ((63.5, 9.49), (45.0, 3.59)),
    ("episodes", -3.0, 0.9, "48h"): ((27.1, 6.95), (8.61, 1.22)),
    ("episodes", -3.0, 0.9, INF): ((30.6, 7.87), (21.4, 2.98)),
    ("episodes", -3.0, 0.2857, "48h"): ((78.1, 10.5), (14.7, 1.66)),
    ("episodes", -3.0, 0.2857, INF): ((103, 11.7), (56.6, 4.26)),
    ("episodes", 20.0, 0.9, "48h"): ((2081, 175), (157, 24.8)),
    ("episodes", 20.0, 0.9, INF): ((2813, 196), (1361, 110)),
    ("episodes", 20.0, 0.2857, "48h"): ((686, 38.6), (217, 8.89)),
    ("episodes", 20.0, 0.2857, INF): ((704, 39.9), (668, 14.6)),
    ("episodes", -20.0, 0.9, "48h"): ((364, 33.7), (142, 11.1)),
    ("episodes", -20.0, 0.9, INF): ((372, 34.4), (344, 19.8)),
    ("episodes", -20.0, 0.2857, "48h"): ((1492, 80.8), (308, 17.9)),
    ("episodes", -20.0, 0.2857, INF): ((1617, 86.7), (1314, 33.9)),
}


def _limit(released: tuple[float, float], seeds: int) -> float:
    mean, sd = released
    return mean + 2.0 * sd / seeds**0.5


def _fit(rows: pl.DataFrame, features: list[str], tau: float, **kw) -> np.ndarray:
    spec = rp.spec.quantile("m", targets=["y"], features=features, quantile=tau, group="grp", **kw)
    return rp.ModelBank([spec]).fit_predict(rows)["m"].struct.field("pred_y").to_numpy()


@cache
def _late(
    stream: str,
    tau: float,
    runs: bool,
    seed: int,
    half_life: str | float,
    jump: float,
    refit: int | None,
) -> dict[str, float]:
    """The excess loss on one seed, in percent, by the rows judged."""
    options = {} if refit is None else {"quantile_refit_rows": refit}
    options |= {"half_life": half_life, "clock": "clock", "gap_cap": "45m", "solve_every": "15m"}
    options |= {"ridge": 0.25}
    if stream == "bursts":
        s = streams.bursts(seed, runs=runs, jump=jump)
        options |= {"embargo": "35m", "standardize": True, "quantile_eps": 0.18}
    else:
        s = streams.episodes(seed, runs=runs, taus=(tau,), jump=jump)
        options |= {"label_clock": "label_clock", "standardize": False}
    pred = _fit(s.rows, s.features, tau, **options)
    return {rows: 100.0 * streams.excess(s, pred, tau, rows) for rows in s.judged}


def _steady(stream: str, tau: float, runs: bool, rows: str, seeds: int, refit: int | None) -> None:
    half_life = "8h" if stream == "bursts" else "48h"
    over = [_late(stream, tau, runs, s, half_life, 0.0, refit)[rows] for s in range(1, seeds + 1)]
    limit = _limit(STEADY[stream, tau, runs, rows], seeds)
    assert np.mean(over) <= limit, f"{np.mean(over):.2f}% over the truth's, limit {limit:.2f}%"


#: 2.3.0 lets the rows of its level go hundreds of times a stream here.
RUNS = "PLAN 1230: the bet against the level wins by chance on errors that come in runs"


def _steady_cells() -> list:
    return [
        pytest.param(
            *cell,
            marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=RUNS)
            if cell[2]
            else (),
        )
        for cell in STEADY
    ]


@pytest.mark.parametrize(("stream", "tau", "runs", "rows"), _steady_cells())
def test_errors_in_runs_learned_late_cost_no_more_than_in_2_2_0(stream, tau, runs, rows):
    """Each group's errors come in runs and are learned together, 3 to 35
    minutes late, beside the same noise drawn afresh for every row. At 12 seeds
    2.3.0's excess is 2.1 to 5.0 times 2.2.0's in the runs and within its spread
    on the independent rows. Three seeds, without a refit."""
    _steady(stream, tau, runs, rows, 3, 0)


@pytest.mark.extended(reason="a statistical test: 12 seeds a cell")
@pytest.mark.parametrize("refit", [0, None], ids=["no refit", "default"])
@pytest.mark.parametrize(("stream", "tau", "runs", "rows"), _steady_cells())
def test_errors_in_runs_learned_late_over_twelve_seeds(stream, tau, runs, rows, refit):
    """The same over every seed the bar was measured on, and with the refit's
    default, where 2.2.0's excess is within 0.01 of the bar or under it."""
    _steady(stream, tau, runs, rows, SEEDS, refit)


@cache
def _break(
    jump: float, tau: float, half_life: float, seeds: int, refit: int | None
) -> dict[str, float]:
    options = {} if refit is None else {"quantile_refit_rows": refit}
    each = streams.level_break(jump, (tau,), range(1, seeds + 1))
    pred = _fit(
        pl.concat([s.rows for s in each]), each[0].features, tau, half_life=half_life, **options
    )
    pred = pred.reshape(seeds, -1)
    return {
        rows: 100.0
        * float(np.mean([streams.excess(s, p, tau, rows) for s, p in zip(each, pred, strict=True)]))
        for rows in each[0].judged
    }


def _holds_break(jump: float, tau: float, half_life: float, seeds: int, refit: int | None) -> None:
    over = _break(jump, tau, half_life, seeds, refit)
    limits = [_limit(r, seeds) for r in BREAKS[jump, tau, half_life]]
    assert over["later"] <= limits[0] and over["last"] <= limits[1], (over, limits)


#: At a tail and a jump away from it, every row falls on the side nine in ten
#: were on before it, and at a half-life of 100 rows 2.2.0 has forgotten the old
#: level by the time the bet has won.
FAR_SIDE = "PLAN 1092, 1104: a jump to the far side of a tail is seen late"


def _break_cells() -> list:
    return [
        pytest.param(
            jump,
            tau,
            half_life,
            marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=FAR_SIDE)
            if half_life == 100.0 and (tau - 0.5) * jump < 0
            else (),
        )
        for jump, tau, half_life in BREAKS
    ]


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("jump", [20.0, -20.0])
def test_a_lasting_jump_is_followed_as_soon_as_in_2_2_0(jump, tau):
    """Independent rows and a half-life of 1,000. A store that only decays is
    4 times 2.2.0 on the last rows where the jump is to the far side of a tail."""
    _holds_break(jump, tau, 1000.0, 4, 0)


@pytest.mark.extended(reason="a statistical test: 12 seeds a cell")
@pytest.mark.parametrize("refit", [0, None], ids=["no refit", "default"])
@pytest.mark.parametrize(("jump", "tau", "half_life"), _break_cells())
def test_a_lasting_change_of_level_over_twelve_seeds(jump, tau, half_life, refit):
    _holds_break(jump, tau, half_life, SEEDS, refit)


def _holds_late_break(
    stream: str, jump: float, tau: float, half_life: str | float, seeds: int, rows: str
) -> None:
    over = [_late(stream, tau, True, s, half_life, jump, 0)[rows] for s in range(1, seeds + 1)]
    released = LATE_BREAKS[stream, jump, tau, half_life][("later", "last").index(rows)]
    limit = _limit(released, seeds)
    assert np.mean(over) <= limit, f"{np.mean(over):.2f}% over the truth's, limit {limit:.2f}%"


def _late_break_cells() -> list:
    return [
        pytest.param(
            *cell,
            rows,
            marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=RUNS)
            if cell[0] == "bursts" and cell[3] == "8h" and rows == "last"
            else (),
        )
        for cell in LATE_BREAKS
        for rows in ("later", "last")
    ]


@pytest.mark.parametrize(
    "rows",
    [
        "later",
        pytest.param(
            "last", marks=pytest.mark.xfail(strict=True, raises=AssertionError, reason=RUNS)
        ),
    ],
)
def test_a_jump_among_errors_in_runs_is_followed_and_then_settled(rows):
    """A drop of 20 at the 0.905 quantile, the rows learned 35 minutes late: a
    store that only decays is 2.6 times 2.2.0's excess in the first day and 6
    times it from there on, and 2.3.0 a quarter of it and then twice it."""
    _holds_late_break("bursts", -20.0, 0.905, "8h", 3, rows)


@pytest.mark.extended(reason="a statistical test: 12 seeds a cell")
@pytest.mark.parametrize(("stream", "jump", "tau", "half_life", "rows"), _late_break_cells())
def test_a_change_of_level_among_errors_in_runs_over_twelve_seeds(
    stream, jump, tau, half_life, rows
):
    _holds_late_break(stream, jump, tau, half_life, SEEDS, rows)


@pytest.mark.extended(reason="a statistical test: 12 seeds of each stream, 3 s a case")
@pytest.mark.parametrize("runs", [True, False], ids=["runs", "independent"])
def test_the_streams_quantile_is_the_share_under_it(runs):
    """What every bar here is measured from: over 12 seeds the share of targets
    under the truth is the level, to three standard errors over the seeds."""
    shares: dict[tuple, list[float]] = {}
    for seed in range(1, SEEDS + 1):
        for s in (streams.bursts(seed, runs=runs), streams.episodes(seed, runs=runs)):
            for tau, truth in s.truth.items():
                for rows in ("all", "near"):
                    on = s.judged[rows]
                    under = float(np.mean((s.rows["y"].to_numpy() < truth)[on]))
                    shares.setdefault((len(s.features), tau, rows), []).append(under)
    for (_, tau, rows), under in shares.items():
        error = np.std(under, ddof=1) / SEEDS**0.5
        assert abs(np.mean(under) - tau) < 3.0 * error, (tau, rows, np.mean(under), error)


@pytest.mark.extended(reason="a simulation of 4,000,000 draws")
def test_the_bursts_quantile_is_the_generators():
    """The quantile of the bursts' stationary law plus the skewed noise, whose
    standard error at so many draws is 0.0006."""
    rng = np.random.default_rng(1230)
    burst = np.zeros(4_000_000)
    for k in range(30):
        burst += 0.55**k * (rng.random(burst.size) < 0.08) * rng.exponential(1.2, burst.size)
    got = np.quantile(streams.burst_noise(burst, rng), streams.BURSTS_TAU)
    assert abs(got - streams.BURSTS_QUANTILE) < 0.002
