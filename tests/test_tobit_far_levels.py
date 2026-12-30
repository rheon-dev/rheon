"""``tobit`` where the target or a feature lies many of its spreads from 0, or
the target follows a feature that swings many times the noise, against numpy
and scipy.

The sums of such rows about 0 lose the fit to their roundings, one way on a
tick: a pivot is what is left of a diagonal, a share ``1/r^2`` of it at ``r``
spreads. Here:

- rows none of which is censored: numpy's least squares of the rows less a
  constant, or less the line they follow, whose residuals are the same;
- the start's rows, a third at the limit: scipy's maximum of the likelihood
  of the rows about their middle;
- both limits as columns, brackets, an offset and weights: the fit of the
  same rows near 0, which ``test_tobit.py`` and ``test_tobit_brackets.py``
  hold to scipy.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from scipy import optimize, stats

from rheon import polars as rp

TIER = "essential"

INF = float("inf")


def _last(df: pl.DataFrame, spec: dict) -> tuple[np.ndarray, pl.DataFrame]:
    """The coefficients after the last row, and every output: read on that
    row once more with no target, which teaches nothing."""
    ends = [c for c in ("y", "a", "b") if c in df.columns]
    again = df.tail(1).with_columns(pl.lit(None, pl.Float64).alias(c) for c in ends)
    out = rp.ModelBank([spec], threads=1).fit_predict(pl.concat([df, again])).unnest("m")
    return np.array(out["coef"][-1].to_list()), out.head(df.height)


def _least_squares(x: np.ndarray, y: np.ndarray, v: np.ndarray, icpt: bool) -> np.ndarray:
    """``(b0, b, sigma)`` of the weighted least squares by numpy's SVD, with
    ``sigma^2 = sum v e^2 / sum v`` as the likelihood has it."""
    z = np.column_stack([np.ones(len(y)), x]) if icpt else x
    r = np.sqrt(v)
    b = np.linalg.lstsq(z * r[:, None], y * r, rcond=None)[0]
    e = y - z @ b
    return np.append(b, math.sqrt(float(np.sum(v * e * e) / np.sum(v))))


@pytest.mark.parametrize("half_life", [INF, 2000.0])
@pytest.mark.parametrize(
    ("level", "sd", "offset"),
    [(5e4, 5.0, 0.0), (6e4, 5.0, 0.0), (1e6, 1.0, 0.0), (0.0, 1.0, 1e5), (-1e6, 1.0, 1e6)],
)
def test_a_ticked_target_far_from_zero_is_numpys_fit(level, sd, offset, half_life):
    """A price on a tick of 0.25: ``sigma`` read 0.75 of its standard error
    low after a million rows at 10,000 deviations, and no start was taken past
    about 11,600, or at a feature past 8,200 of its own."""
    n = 200_000
    rng = np.random.default_rng(8)
    x = np.round(rng.standard_normal(n) * 1024) / 1024
    y = np.round(sd * (0.5 * x + rng.standard_normal(n)) * 4) / 4
    df = pl.DataFrame({"x": x + offset, "y": y + level})
    spec = rp.spec.tobit(
        "m", targets=["y"], features=["x"], left=-1e9, half_life=half_life, min_weight=0.0
    )
    got, _ = _last(df, spec)
    v = 0.5 ** (np.arange(n)[::-1] / half_life)
    want = _least_squares(x[:, None], y, v, True)
    kish = float(v.sum() ** 2 / (v**2).sum())
    se = want[2] / math.sqrt(kish)
    # A double at `level + offset` is the intercept's own last place.
    last = 8 * np.finfo(float).eps * (abs(level) + abs(got[1] * offset))
    assert abs(got[0] + got[1] * offset - level - want[0]) < 1e-5 * se + last
    assert abs(got[1] - want[1]) < 1e-5 * se
    assert abs(got[2] - want[2]) < 1e-5 * se


@pytest.mark.parametrize("icpt", [True, False])
@pytest.mark.parametrize("swing", [100.0, 8000.0])
def test_a_target_that_follows_a_wide_feature_is_numpys_fit(swing, icpt):
    """The target runs along its feature by 100 or 8,000 times the noise: no
    level is far from 0, and what the noise is read from is the share of the
    target's diagonal its line leaves."""
    n = 200_000
    rng = np.random.default_rng(3)
    x = np.round(rng.standard_normal(n) * swing * 64) / 64
    e = np.round(rng.standard_normal(n) * 64) / 64
    df = pl.DataFrame({"x": x, "y": x + e})
    spec = rp.spec.tobit(
        "m",
        targets=["y"],
        features=["x"],
        left=-1e9,
        half_life=INF,
        min_weight=0.0,
        fit_intercept=icpt,
    )
    got, _ = _last(df, spec)
    want = _least_squares(x[:, None], e, np.ones(n), icpt)
    se = want[-1] / math.sqrt(n)
    assert abs(got[-2] - 1.0 - want[-2]) * swing < 1e-5 * se + 4 * np.finfo(float).eps * swing
    assert abs(got[-1] - want[-1]) < 1e-5 * se
    if icpt:
        assert abs(got[0] - want[0]) < 1e-5 * se


@pytest.mark.parametrize("swap", [200, 2000])
def test_a_level_that_jumps_under_a_half_life_is_numpys_fit(swap):
    """A level 1e6 deviations away that comes and goes: once the rows on the
    other level are 30 half-lives old, the fit is that of the rows since."""
    n, half_life = 6000, 20.0
    rng = np.random.default_rng(4)
    x = np.round(rng.standard_normal(n) * 1024) / 1024
    e = np.round((0.5 * x + rng.standard_normal(n)) * 1024) / 1024
    on = (np.arange(n) // swap) % 2 == 1
    off = np.where(on, 1e6, 0.0)
    df = pl.DataFrame({"x": x, "y": e + off})
    # The last block, cut where it has run its length.
    df = df.head(n - n % swap)
    spec = rp.spec.tobit(
        "m", targets=["y"], features=["x"], left=-1e9, half_life=half_life, min_weight=0.0
    )
    got, _ = _last(df, spec)
    v = 0.5 ** (np.arange(n)[::-1] / half_life)
    want = _least_squares(x[:, None], e + off - off[-1], v, True)
    # At 200 rows a block the last one's 1e6 is 1e-3 of the weight: both hold it.
    assert abs(got[0] - off[-1] - want[0]) < 1e-6 * max(1.0, want[2])
    assert abs(got[1] - want[1]) < 1e-6 * max(1.0, want[2])
    assert abs(got[2] - want[2]) < 1e-6 * max(1.0, want[2])


@pytest.mark.parametrize(
    ("level", "offset"),
    [(0.0, 0.0), (5e3, 0.0), (2e4, 0.0), (1e6, 0.0), (0.0, 5e3), (0.0, 2e4), (0.0, 1e6)],
)
def test_the_start_far_from_zero_is_scipys_maximum(level, offset):
    """The start's fit of 60 rows, a third at the limit, at levels and offsets
    on both sides of the ones past which every start was refused as
    ``not_identified``. The one-pass steps after its last try leave the fit
    within 0.3 of a standard error, as they do at 0."""
    n = 60
    rng = np.random.default_rng(5)
    x = np.round(rng.standard_normal(n) * 2**20) / 2**20
    y = np.round((0.4 + 0.8 * x + rng.standard_normal(n)) * 2**20) / 2**20
    y = np.maximum(y, 0.0)
    cens = y == 0.0

    def loss(p: np.ndarray) -> float:
        z = (y - p[0] - p[1] * x) / math.exp(p[2])
        ll = np.where(cens, stats.norm.logcdf(z), stats.norm.logpdf(z) - p[2])
        return -float(ll.sum())

    res = optimize.minimize(loss, np.zeros(3), method="BFGS", options={"gtol": 1e-10})
    want, se = res.x, np.sqrt(np.diag(res.hess_inv))
    df = pl.DataFrame({"x": x + offset, "y": y + level})
    spec = rp.spec.tobit(
        "m", targets=["y"], features=["x"], left=level, half_life=INF, min_weight=0.0
    )
    (b0, b1, sigma), _ = _last(df, spec)
    assert abs(b1 - want[1]) < 0.3 * se[1]
    assert abs(b0 + b1 * offset - level - want[0]) < 0.3 * se[0]
    assert abs(math.log(sigma) - want[2]) < 0.3 * se[2]


@pytest.mark.parametrize("half_life", [INF, 300.0])
@pytest.mark.parametrize("bracket", [False, True])
def test_every_kind_of_row_far_from_zero_is_the_fit_near_zero(half_life, bracket):
    """Limits as columns that move with the target, an offset, uneven weights
    and brackets, all at a level of 2^20 with a feature at 2^18: every output
    is that of the same rows near 0, a prediction moved by the level."""
    n = 4000
    rng = np.random.default_rng(12)

    def grid(v: np.ndarray) -> np.ndarray:
        return np.round(v * 1024) / 1024

    x0, x1 = grid(rng.standard_normal(n)), grid(rng.standard_normal(n))
    o = grid(0.3 * rng.standard_normal(n))
    y = grid(1.0 + 0.5 * x0 - 0.3 * x1 + o + 1.5 * rng.standard_normal(n))
    lo, hi = grid(-0.5 + 0.2 * rng.standard_normal(n)), grid(3.0 + 0.2 * rng.standard_normal(n))
    w = rng.integers(1, 5, n) / 2.0

    def run(level: float, offset: float) -> tuple[np.ndarray, pl.DataFrame]:
        cols = {"x0": x0 + offset, "x1": x1, "o": o, "w": w, "lo": lo + level, "hi": hi + level}
        target: object = "y"
        if bracket:
            cols |= {"a": np.floor(y) + level, "b": np.floor(y) + 1.0 + level}
            target = rp.target(lower_bound="a", upper_bound="b", name="y")
        else:
            cols["y"] = np.clip(y, lo, hi) + level
        spec = rp.spec.tobit(
            "m",
            targets=[target],
            features=["x0", "x1"],
            left_column="lo",
            right_column="hi",
            offset="o",
            half_life=half_life,
            weight="w",
        )
        return _last(pl.DataFrame(cols), spec)

    level, offset = 2.0**20, 2.0**18
    (far, a), (near, b) = run(level, offset), run(0.0, 0.0)
    np.testing.assert_allclose(far[1:], near[1:], rtol=1e-8)
    assert abs(far[0] + far[1] * offset - level - near[0]) < 1e-8
    assert a["pred_y"].is_not_null().sum() > n // 2
    for col, shift in [("pred_y", level), ("latent_mean_y", level), ("p_censored_y", 0.0)]:
        assert a[col].is_null().equals(b[col].is_null()), col
        np.testing.assert_allclose(
            a[col].drop_nulls().to_numpy() - shift, b[col].drop_nulls().to_numpy(), atol=1e-7
        )
