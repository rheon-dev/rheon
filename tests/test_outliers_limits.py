"""The limits of ``outlier_threshold``, held as limits.

Each test shows where the option does not protect a fit, beside the case next
to it where it does, on ``outlier_sim``'s line (noise spread 0.5) from the seeds
given. They are stated in terms of the data, never of a row number: a row is
"before the first prediction" or "among the first residuals" by what the model
has written for it.

- A wild target before the model predicts is learned at full weight.
- A wild value among the first residuals, or the first values of a feature,
  is judged by no range or by a very wide one; without decay it stays in the
  scale for the rest of the stream.
- With ``outlier_features=False`` a wild value on a feature the target does not
  depend on yet leaves no residual, so nothing caps its leverage.
- After a long gap, the first rows back are judged by the old limit.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import pytest

from outlier_sim import NOISE, capped, frame, line, preds, rms, run, spec, target_limit

TIER = "essential"

FAR = 1e6


def clean_line(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return line(seed, 3000, after=10**9)


#: Every prediction the model can make is written: the default noise gate
#: withholds the earliest ones, and the rule judges their residuals all the
#: same.
UNGATED: dict[str, Any] = {"max_error_inflation": math.inf}


def first_prediction(x: np.ndarray, y: np.ndarray) -> int:
    """The first row the model predicts, so the first with a residual."""
    return int(np.flatnonzero(~np.isnan(preds(spec(None, **UNGATED), frame(x, y))))[0])


def wild_target(seed: int, at: int) -> tuple[pl.DataFrame, np.ndarray]:
    x, y, mu = clean_line(seed)
    y = y.copy()
    y[at] += FAR * NOISE
    return frame(x, y), mu


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_wild_target_before_the_first_prediction_is_learned_in_full(seed):
    """There is no residual to judge it by, so the fit is the plain one to the
    bit, and without decay it stays wrong for the whole stream; a row no model
    could judge is not one the option can cap."""
    x, y, _ = clean_line(seed)
    at = first_prediction(x, y) - 1
    df, mu = wild_target(seed, at)
    plain, _ = run(spec(None), df)
    option, bank = run(spec(5.0), df)
    assert option["pred_y"].equals(plain["pred_y"], null_equal=True)
    assert capped(bank) == 0
    assert rms(option["pred_y"].to_numpy()[2000:] - mu[2000:]) > 100


@pytest.mark.parametrize("behind", [0, 1], ids=["first", "second"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_wild_value_among_the_first_residuals_stays_without_decay(seed, behind):
    """The first two residuals are the whole of the scale they would be judged
    by, so the column is exempt: the wild one enters the scale, and with no
    decay it holds the limit thousands of times the noise for the rest of the
    stream. A wild fourth residual is capped, and the fit is the clean
    one."""
    x, y, _ = clean_line(seed)
    start = first_prediction(x, y)
    df, mu = wild_target(seed, start + behind)
    plain, _ = run(spec(None), df)
    option, bank = run(spec(5.0), df)
    assert option["pred_y"].equals(plain["pred_y"], null_equal=True)
    assert target_limit(bank, 5.0) > 1000 * NOISE

    df, mu = wild_target(seed, start + 3)
    option, bank = run(spec(5.0), df)
    clean = preds(spec(5.0), frame(x, y))
    assert rms(option["pred_y"].to_numpy()[2000:] - mu[2000:]) < 1.5 * rms(clean[2000:] - mu[2000:])
    assert target_limit(bank, 5.0) < 20 * NOISE


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_half_life_forgets_a_wild_first_residual(seed):
    """At a half-life of 100 the same wild value, and the scale it left wide,
    are gone by row 2000: the fit is the clean one and the limit its own."""
    x, y, _ = clean_line(seed)
    start = first_prediction(x, y)
    df, mu = wild_target(seed, start)
    option, bank = run(spec(5.0, 100.0), df)
    clean = preds(spec(5.0, 100.0), frame(x, y))
    got = rms(option["pred_y"].to_numpy()[2000:] - mu[2000:])
    assert got < 1.1 * rms(clean[2000:] - mu[2000:])
    assert target_limit(bank, 5.0) < 10 * NOISE


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_wild_value_among_the_first_values_of_a_feature_stays_without_decay(seed):
    """A feature's first value is its centre and its second sets the spread, so
    a wild one there is inside the range for good: the fit is off by as much as
    without the option. Once the range is of ordinary rows the same value is
    capped."""
    x, y, mu = line(seed, 3000, after=10**9)
    errors = {}
    for at in (1, 20):
        bad = x.copy()
        bad[at, 0] += FAR
        for c in (None, 5.0):
            errors[at, c] = rms(preds(spec(c), frame(bad, y))[2000:] - mu[2000:])
    assert errors[1, 5.0] > 0.9 * errors[1, None] > 1.0
    assert errors[20, 5.0] < 0.05 and errors[20, None] > 1.0


# ---------------------------------------------------------------------------
# Leverage with the features unjudged


def switching(seed: int, idle: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``y = 1 + 2 x0 + b1 x1 + noise``, ``b1`` being 1 from row 2000 on if
    ``idle`` and 0 before, or -1 throughout."""
    r = np.random.default_rng(seed)
    x = r.normal(size=(4000, 2))
    b1 = np.where(np.arange(4000) >= 2000, 1.0, 0.0) if idle else np.full(4000, -1.0)
    mu = 1.0 + 2.0 * x[:, 0] + b1 * x[:, 1]
    return x, mu + NOISE * r.normal(size=4000), mu


def after_wild_feature(seed: int, idle: bool, rows: slice) -> dict[str, float]:
    """The error over ``rows`` with ``x1`` of row 1000 a million spreads off."""
    x, y, mu = switching(seed, idle)
    bad = x.copy()
    bad[1000, 1] = FAR
    fits = {
        "clean": (spec(5.0, 1000.0), x),
        "plain": (spec(None, 1000.0), bad),
        "both": (spec(5.0, 1000.0), bad),
        "target only": (spec(5.0, 1000.0, outlier_features=False), bad),
    }
    return {k: rms(preds(s, frame(v, y))[rows] - mu[rows]) for k, (s, v) in fits.items()}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_target_part_alone_bounds_the_leverage_of_a_feature_that_matters(seed):
    """A wild ``x1`` the target depends on has a far residual of its own, so the
    target part caps it: the error over the rows after is within 1.3 times the
    clean stream's, where the plain fit's is 20 times it."""
    got = after_wild_feature(seed, idle=False, rows=slice(1001, 2500))
    assert got["target only"] < 1.3 * got["clean"], got
    assert got["both"] < 1.1 * got["clean"], got
    assert got["plain"] > 20 * got["clean"], got


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_an_idle_features_leverage_is_the_features_part_to_bound(seed):
    """A wild ``x1`` the target does not depend on leaves no far residual, so
    with ``outlier_features=False`` it is learned at nearly its full leverage
    and the slope it takes once ``x1`` matters is lost, as with no option. With
    the features judged the fit is the clean one."""
    got = after_wild_feature(seed, idle=True, rows=slice(2100, 2500))
    assert got["target only"] > 1.15 * got["clean"], got
    assert got["plain"] > 1.15 * got["clean"], got
    assert got["both"] < 1.02 * got["clean"], got


# ---------------------------------------------------------------------------
# A gap


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_first_row_back_after_a_gap_is_judged_by_the_old_limit(seed):
    """Ten half-lives pass with no row. The first row back, wild, is capped, as
    a decay moves no count and no scale; a row learned at full weight would
    have been most of what the fit knows. The plain fit is wrong for hundreds
    of rows; the option's matches the fit of the stream without it."""
    x, y, mu = line(seed, after=10**9)
    t = np.arange(len(y), dtype=float)
    t[2000:] += 2000.0
    wild = y.copy()
    wild[2000] += FAR * NOISE
    gapped = dict(half_life=200.0, clock="t", gap_cap=1e9)
    _, clean_bank = run(spec(5.0, **gapped), frame(x, y, t=t))
    out, bank = run(spec(5.0, **gapped), frame(x, wild, t=t))
    assert capped(bank) == capped(clean_bank) + 1
    errors = {
        "clean": rms(preds(spec(5.0, **gapped), frame(x, y, t=t))[2001:2100] - mu[2001:2100]),
        "option": rms(out["pred_y"].to_numpy()[2001:2100] - mu[2001:2100]),
        "plain": rms(preds(spec(None, **gapped), frame(x, wild, t=t))[2001:2100] - mu[2001:2100]),
    }
    assert errors["option"] < 1.2 * errors["clean"], errors
    assert errors["plain"] > 1000 * errors["clean"], errors
