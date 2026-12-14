"""``ties`` on the window operators (PLAN 675): which rows of a row's own
stamp its window holds. ``"instant"``, the default, is Polars' ``rolling_*_by``:
a stamp is read whole, later rows included. ``"prefix"`` holds the stamp's rows
up to and including the row, in the frame's order, so no row reads a later
row of its stamp.

The oracles: Polars' ``DataFrame.rolling`` and ``rolling_*_by`` over the
frame cut after each row, whose last row's window is exactly the rows of its
stamp up to it; Polars'
``ewm_mean_by``, which gives a later tied row no weight, so on the rows with
a value it is the prefix mean, and filled forward it is the prefix mean on
the null rows; scipy's ``rankdata`` over the window written out; and on a
clock that repeats no stamp, the default itself, to the bit.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.stats import rankdata

from polars_version import INSTALLED
from rheon import polars as rp
from rheon.polars._formula import from_tree, to_tree

TIER = "essential"

#: The first py-polars whose ``rolling_*_by`` takes a column with a null:
#: 1.37.1 refuses one, and 1.38.0 was yanked (``tests/test_rolling_extrema.py``).
ROLLING_BY_TAKES_NULLS = (1, 38, 1)

CLOCK: dict[str, Any] = {"clock": "t", "gap_cap": 1e9}


def _stream(n: int, seed: int, *, tie: float, null: float) -> pl.DataFrame:
    """Integer stamps that repeat in runs (each row a tie with probability
    ``tie``), and ``x`` null with probability ``null``."""
    rng = np.random.default_rng(seed)
    steps = np.where(rng.random(n) < tie, 0, rng.integers(1, 4, size=n))
    steps[0] = 0
    t = np.cumsum(steps).astype(np.int64)
    x = rng.normal(100.0, 5.0, size=n)
    mask = rng.random(n) < null
    return pl.DataFrame(
        {"t": t, "x": [None if m else float(v) for m, v in zip(mask, x, strict=True)]}
    )


def _every_operator(ties: str) -> dict[str, pl.Expr]:
    """Every window operator, looking back and ahead, under ``ties``."""
    k: dict[str, Any] = {"ties": ties}
    return {
        "mean": rp.ops.ewm_mean("x", half_life=4.0, **k),
        "mean_w": rp.ops.ewm_mean("x", half_life=4.0, window_size=3.0, closed="both", **k),
        "point": rp.ops.ewm_mean("x", half_life=4.0, adjust=True, **k),
        "sum": rp.ops.ewm_sum("x", half_life=2.0, **k),
        "rate": rp.ops.ewm_rate("x", half_life=2.0, window_size=3.0, **k),
        "quant": rp.ops.ewm_quantile("x", half_life=4.0, quantile=0.5, window_size=3.0, **k),
        "var": rp.ops.ewm_var("x", half_life=4.0, **k),
        "std": rp.ops.ewm_std("x", half_life=4.0, window_size=4.0, **k),
        "skew": rp.ops.ewm_moments(
            {"x": 3}, half_life=4.0, window_size=4.0, kind="standardized", **k
        ),
        "max": rp.ops.rolling_max("x", window_size=3.0, **k),
        "min": rp.ops.rolling_min("x", **k),
        "rq": rp.ops.rolling_quantile("x", quantile=0.4, window_size=3.0, **k),
        "rank": rp.ops.rolling_rank("x", window_size=3.0, **k),
        "profile": rp.ops.ewm_profile("x", period=6.0, bins=3, half_life=4.0, **k),
        "fmean": rp.ops.ewm_mean("x", half_life=4.0, window_size=3.0, reverse=True, **k),
        "fsum": rp.ops.ewm_sum(
            "x", half_life=2.0, window_size=3.0, closed="left", reverse=True, **k
        ),
        "fmax": rp.ops.rolling_max("x", window_size=3.0, closed="both", reverse=True, **k),
        "frank": rp.ops.rolling_rank("x", window_size=3.0, reverse=True, **k),
    }


def test_a_null_row_carries_the_value_before_the_stamps_later_rows() -> None:
    """The case that found it. Under the default every row at ``t = 2`` reads
    the 9, the null rows before it too: 3.757. Under ``"prefix"`` they carry
    the mean before it, Polars' ``ewm_mean_by`` filled forward."""
    df = pl.DataFrame({"t": [0, 1, 2, 2, 2, 3], "x": [1.0, 3.0, None, None, 9.0, None]})
    out = rp.stream.with_windows(
        df,
        instant=rp.ops.ewm_mean("x", half_life=2.0),
        prefix=rp.ops.ewm_mean("x", half_life=2.0, ties="prefix"),
        **CLOCK,
    )
    lam = 2.0**-0.5
    before, after = 1.0 + 2.0 * (1.0 - lam), 9.0 - 6.0 * lam - 2.0 * lam * lam
    assert round(after, 3) == 3.757
    assert out["instant"].to_list() == pytest.approx([1.0, before, after, after, after, after])
    assert out["prefix"].to_list() == pytest.approx([1.0, before, before, before, after, after])
    polars = df.select(pl.col("x").ewm_mean_by("t", half_life="2i").forward_fill())["x"]
    assert out["prefix"].to_list() == pytest.approx(polars.to_list(), rel=1e-12)


def test_the_prefix_mean_is_polars_ewm_mean_by_filled_forward() -> None:
    """On a stream of tied stamps and nulls, Polars' ``ewm_mean_by`` weighs a
    later tied row by nothing, so on the rows with a value it is the prefix
    mean, and filled forward the prefix mean on every row after the first
    value. The default parts from it on a null row before a later value of
    its stamp."""
    df = _stream(400, 3, tie=0.4, null=0.25)
    out = rp.stream.with_windows(
        df,
        prefix=rp.ops.ewm_mean("x", half_life=3.0, ties="prefix"),
        instant=rp.ops.ewm_mean("x", half_life=3.0),
        **CLOCK,
    )
    ref = df.select(pl.col("x").ewm_mean_by("t", half_life="3i").forward_fill())["x"].to_list()
    got = out["prefix"].to_list()
    first = df["x"].is_not_null().arg_true()[0]
    for i in range(first, df.height):
        assert got[i] == pytest.approx(ref[i], rel=1e-12, abs=1e-12), i
    parted = [i for i in range(df.height) if abs(out["instant"][i] - ref[i]) > 1e-9 * abs(ref[i])]
    assert parted, "no row where the default reads a later row of its stamp"


@pytest.mark.parametrize("closed", ["right", "both"])
def test_a_prefix_window_is_polars_rolling_over_the_rows_so_far(closed: str) -> None:
    """Polars' rolling windows over the frame cut after row ``i``: the cut
    frame's last row holds exactly the rows of its stamp up to it, which is
    the prefix window at row ``i``. Two of them: ``DataFrame.rolling``'s
    aggregations, on every Polars, and ``rolling_*_by``, which refuses a
    column with a null before py-polars 1.38.1 (1.37.1 refuses, and 1.38.0
    was yanked), wherever it runs; on 1.38.1 and 2.1.0 the two agree to the
    bit on this stream. For the rank, scipy's ``rankdata`` of the window
    written out."""
    df = _stream(70, 5, tie=0.5, null=0.15)
    w = 3
    out = rp.stream.with_windows(
        df,
        s=rp.ops.ewm_sum("x", half_life=math.inf, window_size=w, closed=closed, ties="prefix"),
        hi=rp.ops.rolling_max("x", window_size=w, closed=closed, ties="prefix"),
        lo=rp.ops.rolling_min("x", window_size=w, closed=closed, ties="prefix"),
        q=rp.ops.rolling_quantile(
            "x",
            quantile=0.3,
            window_size=w,
            interpolation="linear",
            closed=closed,
            ties="prefix",
        ),
        rk=rp.ops.rolling_rank("x", window_size=w, closed=closed, ties="prefix"),
        **CLOCK,
    )
    t = df["t"].to_numpy()
    x = df["x"].to_list()
    by = {"window_size": f"{w}i", "closed": closed}
    for i in range(df.height):
        cut = df.head(i + 1)
        oracles = [
            cut.rolling(index_column="t", period=f"{w}i", closed=closed).agg(
                s=pl.col("x").sum(),
                hi=pl.col("x").max(),
                lo=pl.col("x").min(),
                q=pl.col("x").quantile(0.3, interpolation="linear"),
            )
        ]
        if INSTALLED >= ROLLING_BY_TAKES_NULLS:
            oracles.append(
                cut.select(
                    s=pl.col("x").rolling_sum_by("t", **by),
                    hi=pl.col("x").rolling_max_by("t", **by),
                    lo=pl.col("x").rolling_min_by("t", **by),
                    q=pl.col("x").rolling_quantile_by(
                        "t", quantile=0.3, interpolation="linear", **by
                    ),
                )
            )
        for oracle in oracles:
            for c in ("s", "hi", "lo", "q"):
                want, got = oracle[c][-1], out[c][i]
                if c == "s":
                    got = 0.0 if got is None else got
                assert got == pytest.approx(want, rel=1e-12), (c, i)
        lo_edge = t[i] - w
        inside = [
            j
            for j in range(i + 1)
            if (t[j] >= lo_edge if closed == "both" else t[j] > lo_edge) and x[j] is not None
        ]
        if x[i] is None or not inside:
            continue
        ranks = rankdata([x[j] for j in inside], method="average")
        assert out["rk"][i] == pytest.approx(float(ranks[inside.index(i)])), ("rk", i)


def test_without_a_tie_the_settings_agree_to_the_bit() -> None:
    """On a clock that repeats no stamp, every operator gives the default's
    bits under ``"prefix"``, so both are Polars' where the default is."""
    df = _stream(300, 7, tie=0.0, null=0.2)
    prefix = rp.stream.with_windows(df, **_every_operator("prefix"), **CLOCK)
    instant = rp.stream.with_windows(df, **_every_operator("instant"), **CLOCK)
    assert prefix.equals(instant, null_equal=True)
    ref = df.select(pl.col("x").ewm_mean_by("t", half_life="4i"))["x"]
    valued = df["x"].is_not_null()
    assert prefix["mean"].filter(valued).to_list() == pytest.approx(
        ref.filter(valued).to_list(), rel=1e-12
    )


@pytest.mark.parametrize("ties", ["instant", "prefix"])
@pytest.mark.parametrize("rows", [1, 2, 3, 7, 50])
def test_chunking_changes_no_bit(ties: str, rows: int) -> None:
    """A stamp's rows split across chunks give one chunk's bits, under
    either setting."""
    df = _stream(240, 11, tie=0.5, null=0.2)
    whole = rp.stream.with_windows(df, **_every_operator(ties), **CLOCK, chunk_size=100_000)
    chunked = rp.stream.with_windows(df, **_every_operator(ties), **CLOCK, chunk_size=rows)
    assert chunked.equals(whole, null_equal=True)


def test_a_later_row_of_the_stamp_moves_no_earlier_row_under_prefix() -> None:
    """Changing the last row of a stamp moves no earlier row's value looking
    back under ``"prefix"``; under the default the stamp's earlier rows
    read it."""
    df = _stream(200, 13, tie=0.5, null=0.0)
    t = df["t"].to_list()
    last = next(i for i in range(2, len(t)) if t[i] == t[i - 2] and t[i] != t[i + 1])
    moved = df.with_columns(x=pl.when(pl.int_range(pl.len()) == last).then(1e6).otherwise("x"))
    back = [k for k in _every_operator("prefix") if not k.startswith("f")]
    for ties in ("prefix", "instant"):
        ops = {k: v for k, v in _every_operator(ties).items() if k in back}
        a = rp.stream.with_windows(df, **ops, **CLOCK).head(last)
        b = rp.stream.with_windows(moved, **ops, **CLOCK).head(last)
        same = all(a[k].equals(b[k], null_equal=True) for k in back)
        assert same == (ties == "prefix"), ties


def test_ties_round_trips_through_the_tree() -> None:
    """``"prefix"`` is written into the operator's node, so the column it
    stands in as names it and a tree read back keeps it; the default is not
    written, so a formula of the default keeps its text."""
    for name, e in _every_operator("prefix").items():
        tree = to_tree(e)
        assert '"ties":"prefix"' in str(tree).replace("'", '"').replace(" ", ""), name
        assert to_tree(from_tree(tree)) == tree, name
    for name, e in _every_operator("instant").items():
        assert "ties" not in str(to_tree(e)), name


@pytest.mark.parametrize("op", sorted(_every_operator("instant")))
def test_ties_is_one_of_its_words(op: str) -> None:
    """A word that is not ``"instant"`` or ``"prefix"`` is refused by name."""
    builders = {
        "skew": lambda **k: rp.ops.ewm_moments({"x": 3}, half_life=4.0, **k),
        "profile": lambda **k: rp.ops.ewm_profile("x", period=6.0, bins=3, half_life=4.0, **k),
        "max": lambda **k: rp.ops.rolling_max("x", window_size=3.0, **k),
        "fmax": lambda **k: rp.ops.rolling_max("x", window_size=3.0, reverse=True, **k),
        "rank": lambda **k: rp.ops.rolling_rank("x", window_size=3.0, **k),
        "frank": lambda **k: rp.ops.rolling_rank("x", window_size=3.0, reverse=True, **k),
        "rq": lambda **k: rp.ops.rolling_quantile("x", quantile=0.5, window_size=3.0, **k),
        "min": lambda **k: rp.ops.rolling_min("x", **k),
        "quant": lambda **k: rp.ops.ewm_quantile("x", half_life=1.0, quantile=0.5, **k),
        "rate": lambda **k: rp.ops.ewm_rate("x", half_life=1.0, **k),
        "sum": lambda **k: rp.ops.ewm_sum("x", half_life=1.0, **k),
        "fsum": lambda **k: rp.ops.ewm_sum("x", half_life=1.0, window_size=2.0, reverse=True, **k),
        "var": lambda **k: rp.ops.ewm_var("x", half_life=1.0, **k),
        "std": lambda **k: rp.ops.ewm_std("x", half_life=1.0, **k),
    }
    build = builders.get(op, lambda **k: rp.ops.ewm_mean("x", half_life=1.0, **k))
    with pytest.raises(ValueError, match='ties must be "instant" or "prefix"'):
        build(ties="all")
