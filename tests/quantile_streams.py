"""Streams whose true conditional quantile is known, for ``quantile``'s level:
errors that come in runs and are learned late, levels that change for good, and
both at once. Each gives the rows and the quantile of their generator, so a
prediction is judged by its check loss over the truth's on the same rows.

Plain ``numpy`` and ``polars``, and no more of the package than its public
specs, so that a released wheel can be measured on the same rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import cache

import numpy as np
import polars as pl
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

START = datetime(2026, 1, 1, tzinfo=UTC)

BURSTS_TAU = 0.905
#: The 0.905 quantile of :func:`bursts`' noise, by simulation:
#: ``test_the_bursts_quantile_is_the_generators``.
BURSTS_QUANTILE = 0.6039


@dataclass(frozen=True)
class Stream:
    """``rows`` with the features ``f0, f1, ...``, the target ``y``, a ``clock``,
    and where they are late a ``label_clock``; ``truth`` the quantile each row's
    target was drawn with, by ``tau``; and the rows to judge, by name."""

    rows: pl.DataFrame
    features: list[str]
    truth: dict[float, np.ndarray]
    judged: dict[str, np.ndarray]


def check_loss(y: np.ndarray, at: np.ndarray, tau: float) -> np.ndarray:
    return (y - at) * (tau - (y < at))


def excess(stream: Stream, pred: np.ndarray, tau: float, rows: str) -> float:
    """The check loss of ``pred`` over the true quantile's, as a share of it."""
    on = stream.judged[rows]
    y = stream.rows["y"].to_numpy()[on]
    least = check_loss(y, stream.truth[tau][on], tau).mean()
    return float(check_loss(y, pred[on], tau).mean() / least - 1.0)


def burst_noise(shock: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    skewed = np.exp(rng.normal(0.0, 0.55, size=len(shock))) - 1.16
    return 0.45 * shock + skewed * 0.45


def bursts(seed: int, *, runs: bool, jump: float = 0.0) -> Stream:
    """Four groups of ten rows every five minutes for a week, each group's level
    pushed up by bursts that fade by 0.55 a tick. Without ``runs`` each row
    draws its burst from all of them: the same noise, independent. ``jump`` is
    added to the target for good halfway through."""
    rng = np.random.default_rng(seed)
    ticks, each, groups = 2016, 40, 4
    burst = np.zeros((ticks, groups))
    for g in range(groups):
        b = 0.0
        for t in range(ticks):
            b = 0.55 * b + (rng.exponential(1.2) if rng.random() < 0.08 else 0.0)
            burst[t, g] = b
    n = ticks * each
    tick = np.repeat(np.arange(ticks), each)
    grp = np.tile(np.repeat(np.arange(groups), each // groups), ticks)
    ahead = rng.uniform(0.5, 22.0, size=n)
    x = rng.normal(0.0, 1.0, size=(n, 11))
    x[:, 0] = (ahead - 10.0) / 6.0
    shock = burst[tick, grp] if runs else burst[rng.integers(0, ticks, size=n), grp]
    beta = np.array([0.45, 0.35, 0.30, 0.25, 0.20, 0.15, 0.12, 0.18, 0.14, 0.10, 0.22])
    line = x @ beta
    late = tick >= ticks // 2
    y = np.clip(line + burst_noise(shock, rng), -6.0, 14.0) + jump * late
    truth = np.clip(line + BURSTS_QUANTILE, -6.0, 14.0) + jump * late
    warm = tick >= 288
    return Stream(
        rows=pl.DataFrame(
            {"clock": [START + timedelta(minutes=5 * int(t)) for t in tick], "grp": grp, "y": y}
            | {f"f{j}": x[:, j] for j in range(11)}
        ),
        features=[f"f{j}" for j in range(11)],
        truth={BURSTS_TAU: truth},
        judged={"all": warm, "near": warm & (ahead < 3.0)}
        | _after(tick - ticks // 2, {"soon": (7, 55), "later": (55, 343), "last": (343, 1008)}),
    )


def _after(since: np.ndarray, spans: dict[str, tuple[int, int]]) -> dict[str, np.ndarray]:
    return {name: (since >= a) & (since < b) for name, (a, b) in spans.items()}


@cache
def episode_quantile(tau: float) -> float:
    """That of ``0.88 (A + e^(0.75 Z) - 1.32) + 0.3 N``, ``A`` the stationary
    law of the autoregression in :func:`episodes`: a normal, given ``Z``."""
    spread = float(np.hypot(0.88 * 0.75 / np.sqrt(1.0 - 0.72**2), 0.30))

    def under(c: float) -> float:
        def given(z: float) -> float:
            mean = 0.88 * (np.exp(0.75 * z) - 1.32)
            return float(norm.pdf(z) * norm.cdf((c - mean) / spread))

        return quad(given, -9.0, 9.0, epsabs=1e-10, limit=200)[0]

    return float(brentq(lambda c: under(c) - tau, -20.0, 40.0, xtol=1e-9))


def episodes(
    seed: int, *, runs: bool, taus: tuple[float, ...] = (0.9, 0.2857), jump: float = 0.0
) -> Stream:
    """4,500 episodes in ten days over four groups, each asked about twelve
    times on the way to its one outcome, so that the twelve are learned
    together and share a shock, which keeps 0.72 of the last in its group. The
    noise is wider the further ahead a row asks. Without ``runs`` each row has a
    shock and features of its own and is learned three minutes later. ``jump``
    is added to the target for good from the sixth day on."""
    rng = np.random.default_rng(seed)
    many, asks, groups = 4500, 12, 4
    day = 86400.0
    start = np.sort(rng.uniform(0.0, 10.0 * day, size=many))
    grp = rng.integers(0, groups, size=many)
    shock, kept = np.zeros(many), np.zeros(groups)
    for i, g in enumerate(grp):
        kept[g] = 0.72 * kept[g] + rng.normal(0.0, 0.75)
        shock[i] = kept[g] + (np.exp(rng.normal(0.0, 0.75)) - 1.32)
    n = many * asks
    of = np.repeat(np.arange(many), asks)
    ahead = np.tile(np.linspace(24.0, 0.8, asks), many) + rng.uniform(-0.3, 0.3, size=n)
    ahead = np.clip(ahead, 0.2, 30.0)
    known = start[of] + 27.0 * 60.0
    asked = known - ahead * 60.0 - 180.0
    shared = rng.normal(0.0, 1.0, size=(many, 7))
    if runs:
        x = shared[of] + rng.normal(0.0, 0.4, size=(n, 7))
    else:
        x = rng.normal(0.0, 1.08, size=(n, 7))
    x = np.column_stack([(ahead - 12.0) / 7.0, x])
    scale = 0.35 + 0.11 * ahead
    line = x @ np.array([1.1, 0.6, -0.45, 0.5, 0.3, -0.35, 0.4, -0.25])
    if runs:
        e = shock[of]
    else:
        e = rng.normal(0.0, 0.75 / np.sqrt(1.0 - 0.72**2), size=n)
        e = e + (np.exp(rng.normal(0.0, 0.75, size=n)) - 1.32)
        known = asked + 180.0
    noise = scale * (0.88 * e + 0.30 * rng.normal(0.0, 1.0, size=n))
    late = asked >= 5.0 * day
    to = jump * late
    by = np.argsort(asked, kind="mergesort")
    asked, known, late, ahead = asked[by], known[by], late[by], ahead[by]
    since = (asked - asked[0]) // day
    warm = since >= 3
    return Stream(
        rows=pl.DataFrame(
            {
                "clock": [START + timedelta(seconds=float(s)) for s in asked],
                "label_clock": [START + timedelta(seconds=float(s)) for s in known],
                "grp": grp[of][by],
                "y": (np.clip(line + noise, -10.0, 25.0) + to)[by],
            }
            | {f"f{j}": x[by, j] for j in range(8)}
        ),
        features=[f"f{j}" for j in range(8)],
        truth={
            tau: (np.clip(line + scale * episode_quantile(tau), -10.0, 25.0) + to)[by]
            for tau in taus
        },
        judged={"all": warm, "near": warm & (ahead < 3.0)}
        | _after(
            asked / 3600.0 - 120.0,
            {"soon": (0.5, 6.0), "later": (6.0, 30.0), "last": (30.0, 120.0)},
        ),
    )


BREAK_AT, BREAK_ROWS = 2000, 6000


def level_break(jump: float, taus: tuple[float, ...], seeds: range) -> list[Stream]:
    """A stream a seed: a line in two features and normal noise of deviation 1,
    moved by ``jump`` for good at row 2,000 of 6,000."""
    out = []
    for seed in seeds:
        rng = np.random.default_rng([1230, seed])
        x = rng.standard_normal((BREAK_ROWS, 2))
        at = np.arange(BREAK_ROWS)
        line = 1.0 + 2.0 * x[:, 0] - x[:, 1] + jump * (at >= BREAK_AT)
        out.append(
            Stream(
                rows=pl.DataFrame(
                    {"grp": np.full(BREAK_ROWS, seed)}
                    | {"y": line + rng.standard_normal(BREAK_ROWS), "f0": x[:, 0], "f1": x[:, 1]}
                ),
                features=["f0", "f1"],
                truth={tau: line + norm.ppf(tau) for tau in taus},
                judged=_after(
                    at - BREAK_AT, {"soon": (0, 200), "later": (200, 1000), "last": (1000, 4000)}
                ),
            )
        )
    return out


def level_path(
    level: np.ndarray,
    taus: tuple[float, ...],
    seeds: range,
    *,
    runs: bool,
    judged: dict[str, tuple[int, int]],
) -> list[Stream]:
    """A stream a seed: the line of :func:`level_break` with ``level`` added row
    by row, and normal noise of deviation 1, independent, or with ``runs`` four
    fifths of its variance shared by ten rows after one another."""
    out = []
    rows = len(level)
    for seed in seeds:
        rng = np.random.default_rng([1230, 7, seed])
        x = rng.standard_normal((rows, 2))
        noise = rng.standard_normal(rows)
        if runs:
            shared = np.repeat(rng.standard_normal(rows // 10), 10)
            noise = np.sqrt(0.8) * shared + np.sqrt(0.2) * noise
        line = 1.0 + 2.0 * x[:, 0] - x[:, 1] + level
        out.append(
            Stream(
                rows=pl.DataFrame(
                    {"grp": np.full(rows, seed), "y": line + noise, "f0": x[:, 0], "f1": x[:, 1]}
                ),
                features=["f0", "f1"],
                truth={tau: line + norm.ppf(tau) for tau in taus},
                judged=_after(np.arange(rows), judged),
            )
        )
    return out


def level_drift(per_row: float, tau: float, seeds: range, *, runs: bool = False) -> list[Stream]:
    """5,000 rows, each ``per_row`` over the last: judged past the first quarter."""
    level = per_row * np.arange(5000)
    return level_path(level, (tau,), seeds, runs=runs, judged={"all": (1250, 5000)})


def level_returns(jump: float, tau: float, seeds: range) -> list[Stream]:
    """8,000 rows whose errors come in runs: ``jump`` at the 4,000th, and back at
    the 6,000th. ``back`` is the 200 rows from there, ``later`` the rest."""
    at = np.arange(8000)
    level = jump * ((at >= 4000) & (at < 6000))
    judged = {"back": (6000, 6200), "later": (6200, 8000)}
    return level_path(level, (tau,), seeds, runs=True, judged=judged)
