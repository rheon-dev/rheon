"""Hard rule 9 for ``rp.stream.with_windows(..., like=spec)``: a row whose
weight is 0 reads the windows at its own place without counting in any clock,
window, cross-section, profile, seasonal ring, or row operator.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import rheon.polars as rp

TIER = "essential"


def _assert_bit_equal(actual: pl.Series, expected: pl.Series, label: str = "") -> None:
    assert actual.len() == expected.len(), f"{label}: len {actual.len()} != {expected.len()}"
    a_list = actual.to_list()
    b_list = expected.to_list()
    for idx, (a, b) in enumerate(zip(a_list, b_list, strict=True)):
        if a is None and b is None:
            continue
        assert a is not None and b is not None, f"{label}[{idx}]: {a!r} != {b!r}"
        if isinstance(a, float) and isinstance(b, float):
            if math.isnan(a) and math.isnan(b):
                continue
            assert a == b and math.copysign(1.0, a) == math.copysign(1.0, b), (
                f"{label}[{idx}]: {a!r} != {b!r}"
            )
        else:
            assert a == b, f"{label}[{idx}]: {a!r} != {b!r}"


def _weighted_stream(n: int = 80, *, temporal: bool = False) -> pl.DataFrame:
    """Deterministic multi-group stream with zero-weight rows at every hazard:
    row 0, scattered, tied timestamps, a gap past gap_cap, a session change,
    a clock step back, a since/where trigger, an unseen group, and the tail."""
    rng = np.random.default_rng(594)
    ts: list[float] = []
    groups: list[str] = []
    sessions: list[str] = []
    xs: list[float] = []
    ys: list[float] = []
    ws: list[float] = []
    events: list[bool] = []
    picks: list[bool] = []
    neighbors: list[list[str]] = []

    t = 0.0
    for i in range(n):
        is_zero = i in {0, 1, 7, 15, 16, 25, 34, 42, 55, 68, n - 1}
        # Tied stamps at 14..17 (mixed positive + zero weight)
        if i in {15, 16, 17}:
            pass
        elif i == 25:
            # Zero-weight row at a huge gap past gap_cap=20
            t += 100.0
        elif i == 26:
            # Next positive-weight row returns to normal spacing from row 24
            t = ts[24] + 1.5
        elif i == 34:
            # Zero-weight row stepping back in time
            t = ts[33] - 5.0
        elif i == 35:
            t = ts[33] + 1.0
        else:
            t += float(rng.uniform(0.5, 2.0))

        g = "ghost" if i == 42 else ("a" if i % 2 == 0 else "b")
        # Zero-weight row at i=55 carries a transient session change
        sess = "s_zero" if i == 55 else ("s1" if i < 40 else "s2")
        # Huge poison values on zero-weight rows to catch any leak immediately
        x = 1e6 + float(i) if is_zero else float(rng.normal(10.0, 2.0))
        y = -1e6 - float(i) if is_zero else float(rng.normal(5.0, 1.5))
        w = 0.0 if is_zero else float(rng.uniform(0.5, 2.0))
        # Event/pick triggers on zero-weight rows must not act
        ev = i in {7, 20, 60}
        pk = i in {15, 14}

        ts.append(t)
        groups.append(g)
        sessions.append(sess)
        xs.append(x)
        ys.append(y)
        ws.append(w)
        events.append(ev)
        picks.append(pk)
        neighbors.append(["a", "b"])

    cols: dict[str, Any] = {
        "g": pl.Series(groups, dtype=pl.String),
        "s": pl.Series(sessions, dtype=pl.String),
        "x": pl.Series(xs, dtype=pl.Float64),
        "y": pl.Series(ys, dtype=pl.Float64),
        "w": pl.Series(ws, dtype=pl.Float64),
        "ev": pl.Series(events, dtype=pl.Boolean),
        "pk": pl.Series(picks, dtype=pl.Boolean),
        "nb": pl.Series(neighbors, dtype=pl.List(pl.String)),
    }
    if temporal:
        base = dt.datetime(2026, 1, 1, 9, 30, 0)
        cols["t"] = pl.Series(
            [base + dt.timedelta(seconds=v) for v in ts],
            dtype=pl.Datetime("ns"),
        )
    else:
        cols["t"] = pl.Series(ts, dtype=pl.Float64)
    return pl.DataFrame(cols)


def _positive_only_matches(
    df: pl.DataFrame, spec: dict[str, Any], formulas: dict[str, pl.Expr]
) -> None:
    """Every positive-weight row matches the stripped stream bit-for-bit."""
    with_zeros = rp.stream.with_windows(df, **formulas, like=spec)
    assert isinstance(with_zeros, pl.DataFrame)

    pos_df = df.filter(pl.col("w") != 0.0)
    without_zeros = rp.stream.with_windows(pos_df, **formulas, like=spec)
    assert isinstance(without_zeros, pl.DataFrame)

    pos_out = with_zeros.filter(pl.col("w") != 0.0)
    for name in formulas:
        _assert_bit_equal(pos_out[name], without_zeros[name], label=name)


@pytest.mark.parametrize("temporal", [False, True])
def test_all_window_families_ignore_zero_weight_rows(temporal: bool) -> None:
    df = _weighted_stream(80, temporal=temporal)
    hl = "5s" if temporal else 5.0
    win = "8s" if temporal else 8.0
    cap = "20s" if temporal else 20.0
    period = "10s" if temporal else 10.0

    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x"],
        weight="w",
        half_life=hl,
        clock="t",
        gap_cap=cap,
        session="s",
        session_gap="reset",
        group="g",
    )
    formulas: dict[str, pl.Expr] = {
        # Plain (unwindowed + windowed, left/right/both/none, point_mean,
        # var, std, sum, rate, quantile, forward)
        "m_r": rp.ops.ewm_mean("x", half_life=hl),
        "m_l": rp.ops.ewm_mean("x", half_life=hl, closed="left"),
        "mw_r": rp.ops.ewm_mean("x", half_life=hl, window_size=win),
        "mw_l": rp.ops.ewm_mean("x", half_life=hl, window_size=win, closed="left"),
        "pm_r": rp.ops.ewm_mean("x", half_life=hl, adjust=True),
        "pmw_r": rp.ops.ewm_mean("x", half_life=hl, window_size=win, adjust=True),
        "s_r": rp.ops.ewm_sum("x", half_life=hl),
        "sw_b": rp.ops.ewm_sum("x", half_life=hl, window_size=win, closed="both", min_samples=0),
        "sw_n": rp.ops.ewm_sum("x", half_life=hl, window_size=win, closed="none"),
        "rt_r": rp.ops.ewm_rate("x", half_life=hl, window_size=win),
        "v_r": rp.ops.ewm_var("x", half_life=hl, window_size=win),
        "sd_l": rp.ops.ewm_std("x", half_life=hl, closed="left"),
        "q_r": rp.ops.ewm_quantile("x", half_life=hl, quantile=0.5),
        "qw_r": rp.ops.ewm_quantile("x", half_life=hl, window_size=win, quantile=0.5),
        "q_c": rp.ops.ewm_quantile("x", half_life=hl, quantile=0.5, center=10.0),
        "q_f": rp.ops.ewm_quantile("x", half_life=hl, quantile=0.5, center="first"),
        "qw_f": rp.ops.ewm_quantile(
            "x", half_life=hl, window_size=win, quantile=0.5, center="first"
        ),
        "fwd": rp.ops.ewm_mean("x", half_life=hl, window_size=win, reverse=True),
        # Moments
        "mom": rp.ops.ewm_moments({"x": 3}, half_life=hl, kind="central"),
        "mom_w": rp.ops.ewm_moments({"x": 3}, half_life=hl, window_size=win, kind="central"),
        # Extrema (unwindowed, windowed, since)
        "rmax": rp.ops.rolling_max("x", window_size=win),
        "rmin_l": rp.ops.rolling_min("x", window_size=win, closed="left"),
        "rmax_since": rp.ops.rolling_max("x", window_size=win, since=pl.col("ev")),
        "rmax_inf_since": rp.ops.rolling_max("x", since=pl.col("ev")),
        # Far / Exact order
        "rq": rp.ops.rolling_quantile("x", window_size=win, quantile=0.5, interpolation="linear"),
        "rr": rp.ops.rolling_rank("x", window_size=win, method="average"),
        # Cross (mean, std, quantile, rank, ref, neighbors; left & right)
        "cm_r": rp.ops.cross_mean("x", closed="right"),
        "cm_l": rp.ops.cross_mean("x", closed="left"),
        "cs_r": rp.ops.cross_std("x", closed="right"),
        "cq_r": rp.ops.cross_quantile("x", quantile=0.5, closed="right"),
        "cr_r": rp.ops.cross_rank("x", method="average", closed="right"),
        "cr_l": rp.ops.cross_rank("x", method="average", closed="left"),
        "cref_r": rp.ops.cross_ref("x", where=pl.col("pk"), closed="right"),
        "cref_l": rp.ops.cross_ref("x", where=pl.col("pk"), closed="left"),
        "cnb_r": rp.ops.cross_mean("x", neighbors="nb", closed="right"),
        "cnb_l": rp.ops.cross_mean("x", neighbors="nb", closed="left"),
        # Profiles (buckets, windowed buckets, quantile buckets, harmonic, windowed harmonic)
        "pb_r": rp.ops.ewm_profile("x", period=period, bins=4, half_life=hl, closed="right"),
        "pb_l": rp.ops.ewm_profile("x", period=period, bins=4, half_life=hl, closed="left"),
        "pbw_r": rp.ops.ewm_profile(
            "x", period=period, bins=4, half_life=hl, window_size=win, closed="right"
        ),
        "pbq_r": rp.ops.ewm_profile(
            "x",
            period=period,
            bins=4,
            half_life=hl,
            stat="quantile",
            quantile=0.5,
            window_size=win,
            closed="right",
        ),
        "ph_r": rp.ops.ewm_profile("x", period=period, harmonics=1, half_life=hl, closed="right"),
        "phw_r": rp.ops.ewm_profile(
            "x", period=period, harmonics=1, half_life=hl, window_size=win, closed="right"
        ),
        # Seasonals
        "stl_l": rp.ops.stl("x", period=4, window_rows=9, lag=2, closed="left", component="trend"),
        "stl_r": rp.ops.stl("x", period=4, window_rows=9, lag=2, closed="right", component="trend"),
        # Row operators
        "inc": rp.ops.increment("x"),
        "tsign": rp.ops.tick_sign("x"),
        "rlen": rp.ops.run_length("x"),
        "cstep": rp.ops.clock_step("t", half_life=hl),
    }

    _positive_only_matches(df, spec, formulas)

    # Every forward window on a zero-weight row is null
    out = rp.stream.with_windows(df, **formulas, like=spec)
    assert isinstance(out, pl.DataFrame)
    zero_out = out.filter(pl.col("w") == 0.0)
    assert zero_out["fwd"].null_count() == zero_out.height
    # Unseen group "ghost" (row 42) gets null on group-local ops
    ghost = out.filter(pl.col("g") == "ghost")
    assert ghost["m_r"][0] is None
    assert ghost["rmax"][0] is None
    assert ghost["inc"][0] is None


def test_zero_weight_row_reads_own_place_without_entering() -> None:
    """Exact hand-checked read-only values on zero-weight rows across
    window eviction, decay, tied stamps, cross-sections, and exact rank."""
    df = pl.DataFrame(
        {
            "t": [0.0, 1.0, 2.0, 2.0, 3.0, 4.0],
            "x": [10.0, 20.0, 30.0, 999.0, 888.0, 40.0],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "w": [1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        }
    )
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x"],
        weight="w",
        half_life=1.0,
        clock="t",
        gap_cap=100.0,
    )
    out = rp.stream.with_windows(
        df,
        sum_r=rp.ops.ewm_sum("x", half_life=1.0, closed="right"),
        sum_l=rp.ops.ewm_sum("x", half_life=1.0, closed="left"),
        max_w2_r=rp.ops.rolling_max("x", window_size=2.0, closed="right"),
        max_w2_l=rp.ops.rolling_max("x", window_size=2.0, closed="left"),
        rank_w2=rp.ops.rolling_rank("x", window_size=2.0, method="average"),
        inc=rp.ops.increment("x"),
        like=spec,
    )
    assert isinstance(out, pl.DataFrame)
    # Row 2 (t=2, w=1): sum_r = 10*0.25 + 20*0.5 + 30 = 42.5; sum_l = 10*0.25 + 20*0.5 = 12.5
    assert out["sum_r"][2] == pytest.approx(42.5)
    assert out["sum_l"][2] == pytest.approx(12.5)
    # Row 3 (t=2 tied, w=0, x=999):
    # - sum_r reads t=2 state (42.5), NOT adding 999
    # - sum_l reads pre-t=2 state (12.5), excluding t=2
    # - max_w2_r on (0, 2] = max(20, 30) = 30.0
    # - max_w2_l on [0, 2) = max(10, 20) = 20.0
    # - rank_w2 ranks 999 against {20, 30} -> rank 3.0
    # - inc = 999 - 30 = 969 (reads prev without updating it)
    assert out["sum_r"][3] == pytest.approx(42.5)
    assert out["sum_l"][3] == pytest.approx(12.5)
    assert out["max_w2_r"][3] == 30.0
    assert out["max_w2_l"][3] == 20.0
    assert out["rank_w2"][3] == 3.0
    assert out["inc"][3] == 969.0
    # Row 4 (t=3, w=0, x=888):
    # - sum_r decays 42.5 by 1 half-life -> 21.25
    # - sum_l decays 42.5 by 1 half-life -> 21.25 (t=2 is strictly before t=3)
    # - max_w2_r on (1, 3] = {row 2 at t=2} -> 30.0
    # - max_w2_l on [1, 3) = {row 1 at t=1, row 2 at t=2} -> 30.0
    # - rank_w2 ranks 888 against {30} -> rank 2.0
    assert out["sum_r"][4] == pytest.approx(21.25)
    assert out["sum_l"][4] == pytest.approx(21.25)
    assert out["max_w2_r"][4] == 30.0
    assert out["max_w2_l"][4] == 30.0
    assert out["rank_w2"][4] == 2.0
    # Row 5 (t=4, w=1, x=40): identical to stream without rows 3 and 4!
    # sum_r = 42.5 * 0.25 + 40 = 50.625; inc = 40 - 30 = 10.0
    assert out["sum_r"][5] == pytest.approx(50.625)
    assert out["inc"][5] == 10.0


def test_cut_is_at_exact_zero_both_sides() -> None:
    """Both sides of the exact zero-weight cut: 0.0 and -0.0 do not count;
    smallest positive normal float (2.225e-308) counts as positive weight."""
    base = pl.DataFrame({"t": [0.0, 1.0, 2.0], "x": [10.0, 50.0, 20.0], "y": [1.0, 2.0, 3.0]})
    spec = rp.spec.ewridge(
        "m", targets=["y"], features=["x"], weight="w", half_life=math.inf, clock="t", gap_cap=100.0
    )
    expr = rp.ops.ewm_sum("x", half_life=math.inf, window_size=5.0)
    for w_mid, counts in [
        (0.0, False),
        (-0.0, False),
        (2.2250738585072014e-308, True),
        (1e-300, True),
    ]:
        df = base.with_columns(w=pl.Series([1.0, w_mid, 1.0], dtype=pl.Float64))
        out = rp.stream.with_windows(df, s=expr, like=spec)
        assert isinstance(out, pl.DataFrame)
        want_last = 80.0 if counts else 30.0
        assert out["s"][2] == want_last, f"w={w_mid!r}: got {out['s'][2]}, want {want_last}"


def test_row_clock_and_integer_clock_zero_weight() -> None:
    df = pl.DataFrame(
        {
            "ti": pl.Series([0, 1, 2, 2, 3, 4], dtype=pl.Int64),
            "x": [10.0, 20.0, 30.0, 999.0, 888.0, 40.0],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "w": [1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        }
    )
    # Row-count clock
    spec_row = rp.spec.ewridge("m", targets=["y"], features=["x"], weight="w", half_life=2.0)
    _positive_only_matches(
        df,
        spec_row,
        {
            "m_r": rp.ops.ewm_mean("x", half_life=2.0),
            "m_l": rp.ops.ewm_mean("x", half_life=2.0, closed="left"),
            "mw_r": rp.ops.ewm_mean("x", half_life=2.0, window_size=2.0),
            "mw_l": rp.ops.ewm_mean("x", half_life=2.0, window_size=2.0, closed="left"),
            "s_r": rp.ops.ewm_sum("x", half_life=2.0, window_size=2.0),
            "s_l": rp.ops.ewm_sum("x", half_life=2.0, window_size=2.0, closed="left"),
            "rmax": rp.ops.rolling_max("x", window_size=2.0),
            "rmax_l": rp.ops.rolling_max("x", window_size=2.0, closed="left"),
            "inc": rp.ops.increment("x"),
        },
    )
    # On row clock, closed="left" at row 3 (w=0) matches row 5 (w=1) since neither 3 nor 4 counted
    out_row = rp.stream.with_windows(
        df,
        s_l=rp.ops.ewm_sum("x", half_life=2.0, window_size=2.0, closed="left"),
        rmax_r1=rp.ops.rolling_max("x", window_size=1.0, closed="right"),
        like=spec_row,
    )
    assert isinstance(out_row, pl.DataFrame)
    assert out_row["s_l"][3] == out_row["s_l"][4] == out_row["s_l"][5]
    assert out_row["rmax_r1"][3] == 30.0
    assert out_row["rmax_r1"][4] == 30.0

    # Integer clock
    spec_int = rp.spec.ewridge(
        "m", targets=["y"], features=["x"], weight="w", half_life=2.0, clock="ti", gap_cap=100
    )
    _positive_only_matches(
        df,
        spec_int,
        {
            "m_r": rp.ops.ewm_mean("x", half_life=2.0, window_size=2),
            "rmax": rp.ops.rolling_max("x", window_size=2),
            "rq": rp.ops.rolling_quantile("x", window_size=2, quantile=0.5),
            "inc": rp.ops.increment("x"),
        },
    )


def test_chunk_and_save_load_invariance_with_zero_weight(tmp_path: Path) -> None:
    df = _weighted_stream(60, temporal=False)
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x"],
        weight="w",
        half_life=5.0,
        clock="t",
        gap_cap=20.0,
        session="s",
        session_gap="reset",
        group="g",
    )
    formulas = {
        "m": rp.ops.ewm_mean("x", half_life=5.0, window_size=8.0),
        "m_l": rp.ops.ewm_mean("x", half_life=5.0, window_size=8.0, closed="left"),
        "fwd": rp.ops.ewm_mean("x", half_life=5.0, window_size=5.0, reverse=True),
        "cm_r": rp.ops.cross_mean("x", closed="right"),
        "cm_l": rp.ops.cross_mean("x", closed="left"),
        "pb": rp.ops.ewm_profile("x", period=10.0, bins=4, half_life=5.0, window_size=8.0),
        "rmax": rp.ops.rolling_max("x", window_size=8.0),
        "inc": rp.ops.increment("x"),
    }
    whole = rp.stream.with_windows(df.lazy(), **formulas, like=spec, chunk_size=1000).collect()
    chunked = rp.stream.with_windows(df.lazy(), **formulas, like=spec, chunk_size=3).collect()
    for name in formulas:
        _assert_bit_equal(chunked[name], whole[name], label=f"chunk3:{name}")

    # Save/load across a clean stamp boundary (including right after a zero-weight row)
    state = tmp_path / "w.state"
    # Split at row 20 (distinct stamp from row 19)
    p1 = rp.stream.with_windows(
        df[:20].lazy(), **formulas, like=spec, chunk_size=7, save_state=state
    ).collect()
    p2 = rp.stream.with_windows(
        df[20:].lazy(), **formulas, like=spec, chunk_size=5, load_state=state
    ).collect()
    resumed = pl.concat([p1, p2])
    for name in formulas:
        _assert_bit_equal(resumed[name], whole[name], label=f"resumed:{name}")
