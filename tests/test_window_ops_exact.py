"""Tests for exact window operators: ``rp.ops.rolling_quantile``,
``rp.ops.rolling_rank``, and ``rp.ops.ewm_mean(..., adjust=True)``."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import polars as pl
import pytest
from scipy.stats import rankdata

from polars_version import INSTALLED
from rheon import polars as rp

TIER = "essential"


def _clock_frame(seed: int = 11, n: int = 160) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dt = rng.choice([0.0, 0.5, 1.0, 2.0, 3.0], size=n, p=[0.1, 0.25, 0.3, 0.2, 0.15])
    t = np.cumsum(dt)
    x = rng.normal(size=n)
    # Inject ties, -0.0 / +0.0, and nulls.
    x[5] = 0.0
    x[6] = -0.0
    x[20] = x[19]
    x[21] = x[19]
    vals: list[float | None] = [float(v) for v in x]
    vals[12] = None
    vals[55] = None
    return pl.DataFrame({"t": t, "x": vals, "g": ["a" if i % 2 == 0 else "b" for i in range(n)]})


@pytest.mark.parametrize(
    "interpolation", ["nearest", "higher", "lower", "midpoint", "linear", "equiprobable"]
)
@pytest.mark.parametrize("closed", ["right", "left", "both", "none"])
@pytest.mark.parametrize(("q", "w"), [(0.37, 12), (0.0, 12), (0.5, 4), (0.5, 12), (1.0, 5)])
def test_rolling_quantile_matches_polars_bit_exact(interpolation, closed, q, w):
    """``rp.ops.rolling_quantile`` matches Polars ``rolling_quantile_by`` across
    all 6 interpolations and all 4 edge modes, streaming chunk-invariantly,
    at the levels 0, 0.5 and 1 too, where ``(n − 1) q`` is 0, ``n − 1`` or a
    half on a window of an even count, and ``"nearest"`` rounds a half."""
    rng = np.random.default_rng(42)
    n = 140
    # Use integer timestamps to match Polars rolling_quantile_by directly.
    t = np.cumsum(rng.integers(0, 4, size=n)).astype(np.int64)
    x = rng.normal(size=n)
    x[10] = x[9]
    x[25] = 0.0
    x[26] = -0.0
    df = pl.DataFrame({"t": t, "x": x})
    want = df.select(
        pl.col("x")
        .rolling_quantile_by(
            "t", window_size=f"{w}i", quantile=q, interpolation=interpolation, closed=closed
        )
        .alias("q")
    )["q"]
    op = rp.ops.rolling_quantile(
        pl.col("x"),
        quantile=q,
        window_size=w,
        interpolation=interpolation,
        closed=closed,
        min_samples=1,
    ).alias("q")
    got = rp.stream.with_windows(df.lazy(), op, clock="t", gap_cap=100).collect()["q"]
    assert got.equals(want), (interpolation, closed)

    # Chunk invariance across small chunks.
    got_chunked = rp.stream.with_windows(df.lazy(), op, clock="t", gap_cap=100).collect(
        engine="streaming"
    )["q"]
    assert got_chunked.equals(want)


@pytest.mark.parametrize("method", ["average", "min", "max", "dense"])
@pytest.mark.parametrize("closed", ["right", "both"])
def test_rolling_rank_matches_polars_bit_exact(method, closed):
    """``rp.ops.rolling_rank`` matches Polars ``rolling_rank_by`` and
    ``scipy.stats.rankdata`` across all 4 deterministic methods, including
    ties, -0.0/+0.0, and duplicate timestamps."""
    rng = np.random.default_rng(73)
    n = 140
    t = np.cumsum(rng.integers(0, 3, size=n)).astype(np.int64)
    x = np.round(rng.normal(size=n), 1)  # dense ties
    x[14] = 0.0
    x[15] = -0.0
    df = pl.DataFrame({"t": t, "x": x})
    w = 10
    op = rp.ops.rolling_rank(
        pl.col("x"), window_size=w, method=method, closed=closed, min_samples=1
    ).alias("rk")
    got = rp.stream.with_windows(df.lazy(), op, clock="t", gap_cap=100).collect()["rk"]

    # Independent scipy.stats.rankdata oracle (runs on every Polars version,
    # including 1.37.0 where Polars' rolling_rank_by mishandled duplicate stamps).
    want_scipy: list[float] = []
    for i in range(n):
        ti = t[i]
        lo = ti - w
        mask = (t >= lo) & (t <= ti) if closed == "both" else (t > lo) & (t <= ti)
        idx = np.flatnonzero(mask)
        ranks = rankdata(x[idx], method=method)
        pos = int(np.flatnonzero(idx == i)[0])
        want_scipy.append(float(ranks[pos]))
    assert got.equals(pl.Series("rk", want_scipy, dtype=pl.Float64)), (method, closed)

    if INSTALLED >= (2, 0, 0):
        want = df.select(
            pl.col("x")
            .rolling_rank_by("t", window_size=f"{w}i", method=method, closed=closed)
            .cast(pl.Float64)
            .alias("rk")
        )["rk"]
        assert got.equals(want), (method, closed)
    else:
        # On py-polars 1.x (< 2.0), verify bit-exact parity with Polars'
        # rolling_rank_by on strictly increasing timestamps where it agrees.
        t_strict = np.cumsum(rng.integers(1, 4, size=n)).astype(np.int64)
        df_s = pl.DataFrame({"t": t_strict, "x": x})
        want_s = df_s.select(
            pl.col("x")
            .rolling_rank_by("t", window_size=f"{w}i", method=method, closed=closed)
            .cast(pl.Float64)
            .alias("rk")
        )["rk"]
        got_s = rp.stream.with_windows(df_s.lazy(), op, clock="t", gap_cap=100).collect()["rk"]
        assert got_s.equals(want_s), (method, closed)


def test_rolling_quantile_and_rank_forward_windows_and_refusals():
    """Forward ``reverse=True`` matches backward on reversed clocks; illegal
    methods, quantiles, closed modes, and state caps are refused cleanly."""
    df = _clock_frame(seed=99, n=80).filter(pl.col("g") == "a")
    fwd_q = rp.ops.rolling_quantile(
        pl.col("x"),
        quantile=0.5,
        window_size=8.0,
        interpolation="linear",
        closed="left",
        partial="keep",
        reverse=True,
    ).alias("fq")
    fwd_r = rp.ops.rolling_rank(
        pl.col("x"), window_size=8.0, method="average", partial="keep", reverse=True
    ).alias("fr")
    out = rp.stream.with_windows(df.lazy(), fwd_q, fwd_r, clock="t", gap_cap=100.0).collect()
    # Direct brute-force check on every row for forward window [t_i, t_i + 8).
    # Rows whose far edge t_i + 8 lies past the stream's end remain open and null.
    ts = df["t"].to_list()
    xs = df["x"].to_list()
    t_end = ts[-1]
    for i in range(len(ts)):
        if ts[i] + 8.0 > t_end:
            assert out["fq"][i] is None
            assert out["fr"][i] is None
            continue
        win = [xs[j] for j in range(len(ts)) if ts[i] <= ts[j] < ts[i] + 8.0 and xs[j] is not None]
        if not win:
            assert out["fq"][i] is None
            assert out["fr"][i] is None
        else:
            assert np.isclose(out["fq"][i], float(np.median(win)), rtol=1e-14)
            if xs[i] is not None:
                lt = sum(1 for v in win if v < xs[i])
                eq = sum(1 for v in win if v == xs[i])
                want_rk = lt + 0.5 * (eq + 1)
                assert np.isclose(out["fr"][i], want_rk, rtol=1e-14)

    # Refusals
    with pytest.raises(ValueError, match="method"):
        rp.ops.rolling_rank(pl.col("x"), window_size=5, method="random")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="method"):
        rp.ops.rolling_rank(pl.col("x"), window_size=5, method="ordinal")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="closed"):
        rp.ops.rolling_rank(pl.col("x"), window_size=5, closed="left")
    with pytest.raises(ValueError, match="closed"):
        rp.ops.rolling_rank(pl.col("x"), window_size=5, closed="none")
    with pytest.raises(ValueError, match="closed"):
        rp.ops.rolling_rank(pl.col("x"), window_size=5, closed="right", reverse=True)
    with pytest.raises(ValueError, match="quantile"):
        rp.ops.rolling_quantile(pl.col("x"), quantile=1.5, window_size=5)
    with pytest.raises(ValueError, match="interpolation"):
        rp.ops.rolling_quantile(
            pl.col("x"),
            quantile=0.5,
            window_size=5,
            interpolation="bad",  # type: ignore[arg-type]
        )

    # max_state_bytes cap enforcement on large window
    big = pl.DataFrame({"t": np.arange(300, dtype=float), "x": np.arange(300, dtype=float)})
    tight = rp.ops.rolling_quantile(
        pl.col("x"), quantile=0.5, window_size=250.0, max_state_bytes=1024
    ).alias("q")
    with pytest.raises((ValueError, pl.exceptions.ComputeError), match="max_state_bytes"):
        rp.stream.with_windows(big.lazy(), tight, clock="t", gap_cap=1000.0).collect()


@pytest.mark.parametrize("half_life", [1.0, 5.0, 20.0, 100.0])
def test_ewm_mean_adjust_true_matches_polars_on_row_clock(half_life):
    """``rp.ops.ewm_mean(..., adjust=True)`` matches Polars
    ``ewm_mean(half_life=..., adjust=True, ignore_nulls=False)`` to 1e-14
    relative on non-null rows (Polars decays by ``1 - alpha`` a row where the
    operator takes ``exp2`` of the distance, so the two part by a few ulps),
    and carries the standing window value on null rows."""
    rng = np.random.default_rng(123)
    n = 200
    x: list[float | None] = [float(v) for v in rng.normal(size=n)]
    x[0] = None
    x[15] = None
    x[16] = None
    x[88] = None
    df = pl.DataFrame({"x": x})
    want = df.select(
        pl.col("x").ewm_mean(half_life=half_life, adjust=True, ignore_nulls=False).alias("m")
    )["m"]
    op = rp.ops.ewm_mean(pl.col("x"), half_life=half_life, adjust=True).alias("m")
    got = rp.stream.with_windows(df.lazy(), op).collect()["m"]
    assert got[0] is None
    non_null = df["x"].is_not_null()
    assert np.allclose(
        got.filter(non_null).to_numpy(),
        want.filter(non_null).to_numpy(),
        rtol=1e-14,
        atol=1e-15,
    ), half_life
    # Null rows carry the standing EW mean (never altering subsequent non-null rows).
    assert got[15] == got[14] and got[16] == got[14] and got[88] == got[87]


def test_ewm_mean_adjust_true_clock_window_reverse_and_none_unchanged():
    """``adjust=True`` works with irregular clocks, hard windows, ``reverse=True``,
    and ``half_life=inf``; ``adjust=False`` is refused; ``adjust=None`` is unchanged."""
    df = _clock_frame(seed=31, n=90).filter(pl.col("g") == "a")
    hl = 6.0
    op_pt = rp.ops.ewm_mean(pl.col("x"), half_life=hl, window_size=12.0, adjust=True).alias("pt")
    op_rev = rp.ops.ewm_mean(
        pl.col("x"),
        half_life=hl,
        window_size=12.0,
        closed="left",
        partial="keep",
        adjust=True,
        reverse=True,
    ).alias("rev")
    out = rp.stream.with_windows(df.lazy(), op_pt, op_rev, clock="t", gap_cap=100.0).collect()

    ts = df["t"].to_list()
    xs = df["x"].to_list()
    for i in range(len(ts)):
        # Backward (t_i - 12, t_i]
        num = den = 0.0
        for j in range(len(ts)):
            if ts[i] - 12.0 < ts[j] <= ts[i] and xs[j] is not None:
                w = 0.5 ** ((ts[i] - ts[j]) / hl)
                num += w * xs[j]
                den += w
        if den > 0.0:
            assert np.isclose(out["pt"][i], num / den, rtol=1e-13, atol=1e-13)
        else:
            assert out["pt"][i] is None

        # Forward [t_i, t_i + 12): rows whose far edge exceeds t_end stay open and null.
        if ts[i] + 12.0 > ts[-1]:
            assert out["rev"][i] is None
            continue
        num_f = den_f = 0.0
        for j in range(len(ts)):
            if ts[i] <= ts[j] < ts[i] + 12.0 and xs[j] is not None:
                w = 0.5 ** ((ts[j] - ts[i]) / hl)
                num_f += w * xs[j]
                den_f += w
        if den_f > 0.0:
            assert np.isclose(out["rev"][i], num_f / den_f, rtol=1e-13, atol=1e-13)
        else:
            assert out["rev"][i] is None

    # half_life=inf without window_size -> cumulative mean
    op_inf = rp.ops.ewm_mean(pl.col("x"), half_life=math.inf, adjust=True).alias("cm")
    cm = rp.stream.with_windows(df.lazy(), op_inf, clock="t", gap_cap=100.0).collect()["cm"]
    valid = [v for v in xs if v is not None]
    assert np.isclose(cm[-1], float(np.mean(valid)), rtol=1e-13)

    # adjust=False refused
    with pytest.raises(ValueError, match="adjust"):
        rp.ops.ewm_mean(pl.col("x"), half_life=10.0, adjust=False)  # type: ignore[arg-type]


@pytest.mark.parametrize("gap", [10.0, 1000.0, 1073.0, 1074.0, 1075.0, 1100.0, 1499.0, 3000.0])
@pytest.mark.parametrize("leading", [1, 2])
def test_a_forward_point_mean_from_null_rows_across_a_long_gap_is_polars(gap: float, leading: int):
    """``ewm_mean(adjust=True, reverse=True)`` read on null rows whose next
    values are ``gap`` half-lives on. Their weights from the null row
    underflow past 1,074 half-lives, and the mean, which their ratio
    alone decides, read 0.0 there: an empty window's sums met the far
    values' discounted to 0 and kept their own. The mean is the one the
    first valued row reads, Polars' ``ewm_mean(adjust=True)`` over the
    valued rows reversed, a half-life a row as the clock has them; and the
    exact weighted mean, in fractions. With a second column of the same
    kernel valued on the null rows too, and at every chunking."""
    vals = [10.0, 20.0, 5.0, 7.0]
    w = gap + leading + 10.0
    t = [float(i) for i in range(leading)]
    t += [leading - 1 + gap + i for i in range(1, len(vals) + 1)]
    # a last row past every valued row's window, so each is read whole
    t += [t[-1] + w + 1.0]
    x: list[float | None] = [None] * leading + vals + [0.0]
    df = pl.DataFrame({"t": t, "x": x, "y": [float(i) for i in range(len(t))]})
    want = pl.Series(vals).reverse().ewm_mean(half_life=1.0, adjust=True).reverse()[0]
    exact = Fraction(0)
    total = Fraction(0)
    for j, v in enumerate(vals):
        exact += Fraction(v) / 2**j
        total += Fraction(1) / 2**j
    exact /= total
    assert abs(want - float(exact)) <= 1e-15 * abs(want)
    kw = {"half_life": 1.0, "window_size": w, "adjust": True, "reverse": True, "closed": "both"}
    ops = {"m": rp.ops.ewm_mean("x", **kw), "n": rp.ops.ewm_mean("y", **kw)}
    one = rp.stream.with_windows(df, **ops, clock="t", gap_cap=1e9)
    for size in (1, 2, 3):
        got = rp.stream.with_windows(df, **ops, clock="t", gap_cap=1e9, chunk_size=size)
        assert got.equals(one), size
    m = one["m"].to_list()
    for i in range(leading):
        assert m[i] is not None and abs(m[i] - float(exact)) <= 1e-14 * float(exact), (i, m)
    # the first valued row, its own value in its window, reads the same
    assert abs(m[leading] - float(exact)) <= 1e-14 * float(exact), m


MIRROR = {"right": "left", "left": "right", "both": "both", "none": "none"}


@pytest.mark.parametrize("closed", ["right", "left", "both", "none"])
@pytest.mark.parametrize("interpolation", ["nearest", "linear", "equiprobable"])
def test_a_forward_quantile_and_rank_are_the_backward_over_the_reversed_stream(
    closed: str, interpolation: str
):
    """Looking ahead, ``rolling_quantile`` and ``rolling_rank`` are the
    backward operators over the stream reversed and its clock negated, with
    ``closed`` mirrored, to the bit, on every row whose window closed
    before the input's end."""
    rng = np.random.default_rng(9)
    n = 160
    t = np.cumsum(rng.integers(0, 3, size=n)).astype(np.int64)
    x = rng.normal(size=n).round(1)
    df = pl.DataFrame({"t": t, "x": x})
    rev = df.reverse().with_columns(t=-pl.col("t"))
    w = 6
    kw = {"clock": "t", "gap_cap": 100}
    fwd = rp.stream.with_windows(
        df,
        q=rp.ops.rolling_quantile(
            "x",
            quantile=0.3,
            window_size=w,
            interpolation=interpolation,
            closed=closed,
            reverse=True,
            partial="keep",
        ),
        **kw,
    )
    back = rp.stream.with_windows(
        rev,
        q=rp.ops.rolling_quantile(
            "x",
            quantile=0.3,
            window_size=w,
            interpolation=interpolation,
            closed=MIRROR[closed],
        ),
        **kw,
    ).reverse()
    done = (df["t"] + w < df["t"].max()).to_list()
    for i in range(n):
        if done[i]:
            assert fwd["q"][i] == back["q"][i], (i, fwd["q"][i], back["q"][i])
    if closed in ("left", "both"):
        for method in ("average", "min", "max", "dense"):
            fr = rp.stream.with_windows(
                df,
                r=rp.ops.rolling_rank(
                    "x",
                    window_size=w,
                    method=method,
                    closed=closed,
                    reverse=True,
                    partial="keep",
                ),
                **kw,
            )
            br = rp.stream.with_windows(
                rev,
                r=rp.ops.rolling_rank("x", window_size=w, method=method, closed=MIRROR[closed]),
                **kw,
            ).reverse()
            for i in range(n):
                if done[i]:
                    assert fr["r"][i] == br["r"][i], (method, i)


@pytest.mark.parametrize("half_life", [1.0, 3.0, 10.0])
def test_a_constant_rate_reads_its_stated_bias_and_the_interval_form_reads_it(half_life):
    """One unit a row on a grid of one clock unit, a true rate of 1:
    ``ewm_rate`` settles at ``u / (1 - e^-u)`` under ``"right"`` and at ``u
    e^-u / (1 - e^-u)`` under ``"left"``, ``u = ln 2 / half_life``, as its
    docstring states; the interval form, ``ewm_mean`` of ``x`` over
    ``increment`` of the clock, reads 1 on every row after the first, back
    and ahead."""
    n = 400
    df = pl.DataFrame({"t": [float(i) for i in range(n)], "x": [1.0] * n})
    u = np.log(2.0) / half_life
    out = rp.stream.with_windows(
        df,
        r=rp.ops.ewm_rate("x", half_life=half_life),
        rl=rp.ops.ewm_rate("x", half_life=half_life, closed="left"),
        i=rp.ops.ewm_mean(pl.col("x") / rp.ops.increment("t"), half_life=half_life),
        ia=rp.ops.ewm_mean(
            pl.col("x") / rp.ops.increment("t"),
            half_life=half_life,
            window_size=5.0,
            reverse=True,
        ),
        clock="t",
        gap_cap=10.0,
    )
    assert abs(out["r"][-1] - u / (1 - np.exp(-u))) < 1e-9
    assert abs(out["rl"][-1] - u * np.exp(-u) / (1 - np.exp(-u))) < 1e-9
    assert np.allclose(out["i"].to_numpy()[1:], 1.0, rtol=1e-12)
    assert np.allclose(out["ia"].to_numpy()[1 : n - 6], 1.0, rtol=1e-12)


def test_a_moments_leg_named_with_an_at_sign_is_a_pair():
    """A ``(column, lag)`` pair names its column whole: with columns ``bid``
    and ``bid@1``, ``("bid@1", 0)`` reads the column ``bid@1``, as the same
    column renamed does, where the text ``"bid@1"`` is ``bid`` lagged 1."""
    df = pl.DataFrame(
        {
            "t": [float(i) for i in range(8)],
            "bid": [1.0, 3, 2, 5, 4, 6, 5, 8],
            "bid@1": [9.0, 1, 7, 2, 8, 3, 9, 4],
        }
    )
    kw = {"half_life": float("inf"), "window_size": 100.0, "bias": True}
    out = rp.stream.with_windows(
        df.with_columns(z=pl.col("bid@1")),
        pair=rp.ops.ewm_moments({("bid@1", 0): 2}, **kw),
        renamed=rp.ops.ewm_moments({"z": 2}, **kw),
        text=rp.ops.ewm_moments({"bid@1": 2}, **kw),
        clock="t",
        gap_cap=100.0,
    )
    assert out["pair"].to_list() == out["renamed"].to_list()
    assert out["text"].to_list() != out["pair"].to_list()
