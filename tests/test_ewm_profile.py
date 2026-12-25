"""``rp.ops.ewm_profile``: an exponentially weighted mean, variance or standard
deviation of a column by each row's phase of a period, read at the row's
own phase.

Held to Polars on one chunk: the phase as ``t − t.dt.truncate(period)`` on
the wall clock (a zoned clock read through ``dt.replace_time_zone(None)``),
cross-checked row by row against the standard library's ``zoneinfo``; and
each row's value as a ``group_by`` over the phase of its group's earlier
rows, with the decayed weights written out. And what a window run owes:
chunk invariance, a save and load at every stamp, zero weights in no clock,
an unseen phase withheld by its weight, the state bound and its refusal.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

#: Welford's form in input order, decayed at each step, against Polars'
#: two-pass sums of the weights written out, relative.
TOL = 1e-10

DAY = 86_400 * 10**9


def close(a: pl.Series, b: pl.Series, tol: float = TOL) -> None:
    an, bn = a.is_null().to_numpy(), b.is_null().to_numpy()
    assert np.array_equal(an, bn), (int(an.sum()), int(bn.sum()), np.flatnonzero(an != bn)[:5])
    x, y = a.drop_nulls().to_numpy(), b.drop_nulls().to_numpy()
    err = np.max(np.abs(x - y) / np.maximum(np.abs(y), 1.0)) if len(x) else 0.0
    assert err < tol, err


def stream(days: int, seed: int, *, zone: str | None = None, groups: int = 3) -> pl.DataFrame:
    """Rows every 20 to 100 minutes over ``days`` days, some at a repeated
    stamp, each in one of ``groups`` groups, with a daily shape, nulls and
    zero weights."""
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 3, 25, tzinfo=UTC)
    rows = []
    t = t0
    end = t0 + timedelta(days=days)
    while t < end:
        for _ in range(1 + int(rng.uniform() < 0.15)):
            hour = t.hour + t.minute / 60
            x = (
                None
                if rng.uniform() < 0.05
                else float(np.sin(hour / 24 * 2 * np.pi) * 3 + rng.normal())
            )
            w = 0.0 if rng.uniform() < 0.08 else float(rng.uniform(0.3, 2.0))
            rows.append((t, f"g{rng.integers(groups)}", x, w))
        t += timedelta(minutes=int(rng.integers(20, 100)))
    df = pl.DataFrame(rows, schema=["t", "g", "x", "w"], orient="row")
    df = df.with_columns(pl.col("t").dt.cast_time_unit("us"))
    if zone is not None:
        df = df.with_columns(pl.col("t").dt.convert_time_zone(zone))
    else:
        df = df.with_columns(pl.col("t").dt.replace_time_zone(None))
    return df


def phase_ns(t: pl.Expr, period: str, offset_ns: int = 0) -> pl.Expr:
    """The wall-clock phase in nanoseconds, by Polars: ``t − truncate(t)``
    on the zone dropped, less the offset, mod the period."""
    wall = t.dt.replace_time_zone(None)
    p = pl.duration(nanoseconds=_ns(period)).dt.total_nanoseconds()
    raw = (wall - wall.dt.truncate(period)).dt.total_nanoseconds()
    return (raw - offset_ns) % p


#: The periods the tests read, in nanoseconds.
PERIOD_NS = {"1d": DAY, "1w": 7 * DAY}


def _ns(period: str) -> int:
    return PERIOD_NS[period]


def oracle(
    df: pl.DataFrame,
    *,
    bucket: pl.Expr,
    age: pl.Expr,
    half_life: float,
    closed: str = "right",
    min_samples: int = 1,
    bias: bool = False,
    weight: str | None = "w",
    window: float | None = None,
) -> pl.DataFrame:
    """Per row: the decayed weighted mean, variance and standard deviation
    of its group's earlier rows in its bucket -- a join on the group and
    the bucket, then a ``group_by`` of the row. ``age`` reads the clock of
    the row read (``t``) and of the row it weighs (``t_right``)."""
    d = df.with_row_index("i").with_columns(b=bucket)
    if weight is None:
        d = d.with_columns(w=pl.lit(1.0))
    members = d.filter(pl.col("x").is_not_null() & (pl.col("w") > 0)).select(
        "g", "b", "t", "x", "w"
    )
    j = d.select("i", "g", "b", "t").join(members, on=["g", "b"], how="inner")
    near = closed in ("right", "both")
    later = pl.col("t_right") <= pl.col("t") if near else pl.col("t_right") < pl.col("t")
    j = j.filter(later)
    if window is not None:
        # In integer nanoseconds, as the operator decides the edge: a float
        # age can land a last bit past a whole window.
        far = closed in ("left", "both")
        ns = (pl.col("t") - pl.col("t_right")).dt.total_nanoseconds()
        edge = round(window * 1e9)
        j = j.filter(ns <= edge if far else ns < edge)
    j = j.with_columns(
        wd=pl.col("w") * pl.lit(2.0).pow(-age / half_life)
        if np.isfinite(half_life)
        else pl.col("w")
    )
    mean = (pl.col("wd") * pl.col("x")).sum() / pl.col("wd").sum()
    agg = j.group_by("i").agg(
        n=pl.len(),
        v1=pl.col("wd").sum(),
        v2=(pl.col("wd") ** 2).sum(),
        mean=mean,
        m2=(pl.col("wd") * (pl.col("x") - mean) ** 2).sum(),
    )
    out = d.select("i").join(agg, on="i", how="left", maintain_order="left")
    seen = pl.col("n") >= min_samples
    var = (
        pl.col("m2") / pl.col("v1")
        if bias
        else pl.when(pl.col("v1") ** 2 - pl.col("v2") > 0).then(
            pl.col("m2") / pl.col("v1") * pl.col("v1") ** 2 / (pl.col("v1") ** 2 - pl.col("v2"))
        )
    )
    return out.select(
        mean=pl.when(seen).then("mean"),
        var=pl.when(seen).then(var),
        std=pl.when(seen).then(var.sqrt()),
    )


def run(df: pl.DataFrame, **exprs: Any) -> pl.DataFrame:
    kw: dict[str, Any] = {"clock": "t", "gap_cap": "30d", "group": "g"}
    kw.update(exprs.pop("_kw", {}))
    return rp.stream.with_windows(df.lazy(), **exprs, **kw).collect()


TIME_AGE = (pl.col("t") - pl.col("t_right")).dt.total_nanoseconds() / 1e9


@pytest.mark.parametrize("closed", ["right", "left"])
def test_the_profile_is_a_group_by_over_the_phase(closed: str):
    """On a naive Datetime: every statistic, weighted and decayed, is
    Polars' ``group_by`` over the hour of the day of each group's rows."""
    df = stream(12, seed=1)
    h = 2 * 86_400.0
    kw = {"period": "1d", "bins": 24, "half_life": "2d", "weight": "w", "closed": closed}
    out = run(
        df,
        m=rp.ops.ewm_profile("x", **kw),
        v=rp.ops.ewm_profile("x", stat="var", **kw),
        s=rp.ops.ewm_profile("x", stat="std", **kw),
        b=rp.ops.ewm_profile("x", stat="var", bias=True, **kw),
    )
    bucket = phase_ns(pl.col("t"), "1d") * 24 // DAY
    want = oracle(df, bucket=bucket, age=TIME_AGE, half_life=h, closed=closed)
    close(out["m"], want["mean"])
    close(out["v"], want["var"])
    close(out["s"], want["std"])
    wb = oracle(df, bucket=bucket, age=TIME_AGE, half_life=h, closed=closed, bias=True)
    close(out["b"], wb["var"])


@pytest.mark.parametrize("zone", ["Europe/Amsterdam", "America/New_York", "Asia/Kolkata"])
def test_a_zoned_clock_reads_the_wall_clock_across_both_daylight_saving_changes(zone: str):
    """Four stretches of four days in 2026 cross both changes in Amsterdam
    (29 March, 25 October) and in New York (8 March, 1 November), and
    Kolkata's half-hour offset has none. Each row's bucket is its wall
    clock's hour, as Polars reads it and as ``zoneinfo`` does row by row."""
    rng = np.random.default_rng(2)
    starts = [datetime(2026, d, m, tzinfo=UTC) for d, m in [(3, 6), (3, 27), (10, 23), (10, 30)]]
    rows = []
    for s in starts:
        for k in range(4 * 24 * 2):
            t = s + timedelta(minutes=30 * k + int(rng.integers(0, 29)))
            rows.append((t, "a", float(rng.normal() + (t.hour % 7)), 1.0))
    df = pl.DataFrame(rows, schema=["t", "g", "x", "w"], orient="row").with_columns(
        pl.col("t").dt.cast_time_unit("us").dt.convert_time_zone(zone)
    )
    # zoneinfo, row by row: the hour of the wall clock.
    tz = ZoneInfo(zone)
    by_zoneinfo = [
        (t.astimezone(tz).hour * 60 + t.astimezone(tz).minute) * 24 // 1440
        for t in df["t"].dt.convert_time_zone("UTC").to_list()
    ]
    polars_bucket = df.select(b=phase_ns(pl.col("t"), "1d") * 24 // DAY)["b"].to_list()
    assert polars_bucket == by_zoneinfo
    # The wall clock and the elapsed time part on a change's day.
    elapsed = df.select(
        b=(pl.col("t") - pl.col("t").dt.truncate("1d")).dt.total_nanoseconds() * 24 // DAY
    )["b"].to_list()
    assert (polars_bucket != elapsed) == (zone != "Asia/Kolkata")
    # One stretch across the months between the two changes.
    out = run(
        df,
        m=rp.ops.ewm_profile("x", period="1d", bins=24, half_life=float("inf")),
        _kw={"gap_cap": "400d"},
    )
    want = oracle(
        df, bucket=pl.Series(by_zoneinfo), age=TIME_AGE, half_life=float("inf"), weight=None
    )
    close(out["m"], want["mean"])


def test_a_week_starts_on_monday_and_an_offset_moves_it():
    """A week is Monday to Sunday, as Polars truncates one; ``offset="6d"``
    starts it on Sunday, and ``offset="9h30m"`` a day at 09:30. On a
    ``Date`` clock too."""
    df = stream(30, seed=3, groups=1)
    out = run(
        df,
        wk=rp.ops.ewm_profile("x", period="1w", bins=7, half_life=float("inf")),
        s=rp.ops.ewm_profile("x", period="1w", bins=7, half_life=float("inf"), offset="6d"),
        o=rp.ops.ewm_profile("x", period="1d", bins=24, half_life=float("inf"), offset="9h30m"),
    )
    week = phase_ns(pl.col("t"), "1w")
    for col, bucket in [
        ("wk", week * 7 // (7 * DAY)),
        ("s", phase_ns(pl.col("t"), "1w", 6 * DAY) * 7 // (7 * DAY)),
        ("o", phase_ns(pl.col("t"), "1d", 9 * 3600 * 10**9 + 1800 * 10**9) * 24 // DAY),
    ]:
        want = oracle(df, bucket=bucket, age=TIME_AGE, half_life=float("inf"), weight=None)
        close(out[col], want["mean"])
    # Monday is day 0 of Polars' week.
    assert df.select((week // DAY == pl.col("t").dt.weekday() - 1).all()).item()
    dates = (
        df.with_columns(t=pl.col("t").dt.date())
        .group_by("t", "g", maintain_order=True)
        .agg(pl.col("x").drop_nulls().first(), pl.col("w").first())
    )
    d_out = run(dates, d=rp.ops.ewm_profile("x", period="1w", bins=7, half_life="10d"))
    day_age = (pl.col("t") - pl.col("t_right")).dt.total_days() * 86_400.0
    want = oracle(
        dates,
        bucket=pl.col("t").dt.weekday() - 1,
        age=day_age,
        half_life=10 * 86_400.0,
        weight=None,
    )
    close(d_out["d"], want["mean"])


def test_a_numeric_an_integer_and_a_row_clock():
    """A float clock's phase is its remainder; an integer clock's in
    integers; without a clock, the group's rows of weight above 0."""
    rng = np.random.default_rng(4)
    n = 600
    t = np.cumsum(rng.integers(1, 5, n))
    df = pl.DataFrame(
        {
            "t": t,
            "g": rng.choice(["a", "b"], n),
            "x": rng.normal(size=n) + (t % 10),
            "w": np.where(rng.uniform(size=n) < 0.1, 0.0, rng.uniform(0.5, 2.0, n)),
        }
    )
    kw = {"period": 10, "bins": 5, "half_life": 40.0, "weight": "w", "stat": "var"}
    num_age = (pl.col("t") - pl.col("t_right")).cast(pl.Float64)
    for frame in (df, df.with_columns(pl.col("t").cast(pl.Float64))):
        out = run(frame, v=rp.ops.ewm_profile("x", **kw), _kw={"gap_cap": 1e9})
        want = oracle(frame, bucket=(pl.col("t") % 10) * 5 // 10, age=num_age, half_life=40.0)
        close(out["v"], want["var"])
    # The row clock: each group's rows of weight above 0, from 0.
    rows = df.drop("t").with_columns(
        t=((pl.col("w") > 0).cast(pl.Int64).cum_sum() - 1).clip(0).over("g")
    )
    out = rp.stream.with_windows(rows.drop("t"), v=rp.ops.ewm_profile("x", **kw), group="g")
    want = oracle(rows, bucket=(pl.col("t") % 10) * 5 // 10, age=num_age, half_life=40.0)
    close(out["v"], want["var"])


def test_an_unseen_phase_is_withheld_and_min_samples_counts_its_rows():
    """A phase no row has reached is null; ``min_samples`` withholds one
    holding fewer rows with a value and a weight, as Polars'
    ``rolling_*_by`` counts them, however far back they are."""
    df = pl.DataFrame(
        {
            "t": [datetime(2026, 1, d, h) for d, h in [(5, 8), (5, 9), (6, 8), (20, 8), (20, 10)]],
            "g": ["a"] * 5,
            "x": [1.0, 2.0, 3.0, 5.0, 7.0],
            "w": [1.0, 1.0, 0.0, 1.0, 1.0],
        }
    )
    kw = {"period": "1d", "bins": 24, "half_life": "1d", "weight": "w"}
    out = run(
        df,
        m=rp.ops.ewm_profile("x", closed="left", **kw),
        two=rp.ops.ewm_profile("x", closed="left", min_samples=2, **kw),
        r2=rp.ops.ewm_profile("x", min_samples=2, **kw),
    )
    assert out["m"].to_list() == [None, None, 1.0, 1.0, None]
    # The 08:00 phase holds one row before the 20th (the 6th's weighs 0).
    assert out["two"].to_list() == [None] * 5
    # Under "right" the 20th's own row is the second.
    assert out["r2"][3] is not None and out["r2"][0] is None


def test_a_zero_weight_row_reads_its_phase_and_adds_nothing():
    df = stream(6, seed=5)
    kw = {"period": "1d", "bins": 12, "half_life": "1d", "weight": "w"}
    exprs = {"m": rp.ops.ewm_profile("x", **kw), "v": rp.ops.ewm_profile("x", stat="std", **kw)}
    full = run(df, **exprs)
    kept = run(df.filter(pl.col("w") > 0), **exprs)
    assert full.filter(pl.col("w") > 0).equals(kept)


def exprs() -> dict[str, pl.Expr]:
    kw = {"period": "1d", "bins": 24, "half_life": "3d", "weight": "w"}
    return {
        "m": rp.ops.ewm_profile("x", **kw),
        "l": rp.ops.ewm_profile("x", stat="std", closed="left", **kw),
        "e": rp.ops.ewm_mean("x", half_life="1h"),
    }


@pytest.mark.parametrize("rows", [1, 2, 7, 64, 10_000])
def test_chunking_changes_nothing(rows: int):
    df = stream(8, seed=6, zone="Europe/Amsterdam")
    kw = {"clock": "t", "gap_cap": "30d", "group": "g"}
    one = rp.stream.with_windows(df.lazy(), **exprs(), **kw, chunk_size=100_000).collect()
    out = rp.stream.with_windows(df.lazy(), **exprs(), **kw, chunk_size=rows).collect()
    assert out.equals(one)


def test_a_save_and_load_at_every_stamp_is_one_run(tmp_path: Path):
    df = stream(3, seed=7, zone="America/New_York")
    kw = {"clock": "t", "gap_cap": "30d", "group": "g"}
    one = rp.stream.with_windows(df, **exprs(), **kw)
    starts = [i for i in range(1, df.height) if df["t"][i] != df["t"][i - 1]]
    for at in starts[::3]:
        state = tmp_path / f"p{at}.state"
        first = rp.stream.with_windows(df[:at], **exprs(), **kw, save_state=state)
        second = rp.stream.with_windows(df[at:], **exprs(), **kw, load_state=state)
        assert pl.concat([first, second]).equals(one), at


def test_the_state_is_bounded_by_the_buckets(tmp_path: Path):
    """A run of 5 days and one of 200 save states of the same size, give or
    take the last rows' clock: 56 bytes a bucket a group."""
    sizes = []
    for days in (5, 200):
        df = stream(days, seed=8)
        state = tmp_path / f"s{days}.state"
        rp.stream.with_windows(
            df,
            m=rp.ops.ewm_profile("x", period="1d", bins=24, half_life="3d", closed="left"),
            clock="t",
            gap_cap="30d",
            group="g",
            save_state=state,
        )
        sizes.append(state.stat().st_size)
    assert abs(sizes[0] - sizes[1]) < 400, sizes


def test_a_profile_past_its_cap_is_refused_with_its_bytes():
    df = stream(1, seed=9)
    with pytest.raises(Exception, match=r"holds 1344 bytes a group, 24 bins of 56 bytes"):
        run(
            df,
            m=rp.ops.ewm_profile("x", period="1d", bins=24, half_life="1d", max_state_bytes=1000),
        )
    run(df, m=rp.ops.ewm_profile("x", period="1d", bins=24, half_life="1d", max_state_bytes=1344))


def test_the_refusals():
    df = stream(1, seed=10)
    with pytest.raises(TypeError, match="period is required"):
        rp.ops.ewm_profile("x", period=None, bins=24, half_life="1d")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bins must be a whole number from 1"):
        rp.ops.ewm_profile("x", period="1d", bins=0, half_life="1d")
    with pytest.raises(TypeError, match="bias is given"):
        rp.ops.ewm_profile("x", period="1d", bins=24, half_life="1d", bias=True)
    for kw in ({}, {"stat": "var"}, {"harmonics": 2, "bins": None}):
        with pytest.raises(TypeError, match="center is given"):
            rp.ops.ewm_profile(
                "x", **{"period": "1d", "bins": 24, "half_life": "1d", **kw}, center=1.0
            )
    for bad in (float("nan"), float("inf"), "last"):
        with pytest.raises(ValueError, match="center must be"):
            rp.ops.ewm_profile(
                "x", period="1d", bins=24, half_life="1d", stat="quantile", quantile=0.5, center=bad
            )
    with pytest.raises(ValueError, match="stat must be"):
        rp.ops.ewm_profile("x", period="1d", bins=24, half_life="1d", stat="median")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_samples must be an integer of at least 1"):
        rp.ops.ewm_profile("x", period="1d", bins=24, half_life="1d", min_samples=0)
    with pytest.raises(Exception, match="month has no fixed length"):
        run(df, m=rp.ops.ewm_profile("x", period="1mo", bins=12, half_life="1d"))
    with pytest.raises(Exception, match="needs a temporal clock"):
        rp.stream.with_windows(
            df.drop("t").with_columns(t=pl.int_range(pl.len())),
            m=rp.ops.ewm_profile("x", period="1d", bins=24, half_life="1h"),
            clock="t",
            gap_cap="10h",
        )
    with pytest.raises(Exception, match="ewm_profile, which reads the rows before each row"):
        ahead = rp.ops.ewm_mean("x", half_life=1.0, window_size=5.0, reverse=True)
        rp.spec.ewridge(
            "m",
            targets=[
                (ahead - rp.ops.ewm_profile("x", period=24, bins=24, half_life=5.0)).alias("c")
            ],
            features=["x"],
            half_life=10.0,
            embargo=5.0,
        )


# ---- a window, and a quantile ------------------------------------------------


@pytest.mark.parametrize("closed", ["right", "left", "both", "none"])
def test_a_window_drops_the_rows_further_back(closed: str):
    """Under ``window_size`` each phase reads its rows inside the window
    alone, the far end kept under ``"left"`` and ``"both"``: Polars'
    ``group_by`` over the phase of the rows inside it, and ``min_samples``
    counted inside it."""
    df = stream(16, seed=21)
    kw = {
        "period": "1d",
        "bins": 24,
        "half_life": "2d",
        "window_size": "3d",
        "weight": "w",
        "closed": closed,
    }
    out = run(
        df,
        m=rp.ops.ewm_profile("x", **kw),
        v=rp.ops.ewm_profile("x", stat="var", **kw),
        m3=rp.ops.ewm_profile("x", min_samples=3, **kw),
    )
    bucket = phase_ns(pl.col("t"), "1d") * 24 // DAY
    args: dict[str, Any] = {
        "bucket": bucket,
        "age": TIME_AGE,
        "half_life": 2 * 86_400.0,
        "closed": closed,
        "window": 3 * 86_400.0,
    }
    want = oracle(df, **args)
    close(out["m"], want["mean"])
    close(out["v"], want["var"])
    close(out["m3"], oracle(df, min_samples=3, **args)["mean"])


def test_a_window_on_a_row_exactly_its_span_back():
    """A row exactly ``window_size`` back is in the window under ``"left"``
    and ``"both"`` and out under ``"right"`` and ``"none"``, decided in
    integers on an integer clock."""
    df = pl.DataFrame({"t": [0, 24, 48, 72], "g": ["a"] * 4, "x": [1.0, 2.0, 4.0, 8.0]})
    kw = {"period": 24, "bins": 1, "half_life": float("inf"), "window_size": 48}
    out = run(
        df,
        r=rp.ops.ewm_profile("x", closed="right", **kw),
        b=rp.ops.ewm_profile("x", closed="both", **kw),
        _kw={"gap_cap": 1000},
    )
    assert out["r"].to_list() == [1.0, 1.5, 3.0, 6.0]
    assert np.allclose(out["b"].to_list(), [1.0, 1.5, 7.0 / 3.0, 14.0 / 3.0], rtol=1e-15)


def weighted_quantile(
    df: pl.DataFrame, q: float, bucket: pl.Expr, h: float, closed: str, window: float | None
) -> list[float | None]:
    """NumPy's weighted ``inverted_cdf`` of each row's phase's earlier
    rows, the decayed weights written out."""
    d = df.with_row_index("i").with_columns(b=bucket)
    m = d.filter(pl.col("x").is_not_null() & (pl.col("w") > 0)).select("g", "b", "t", "x", "w")
    j = d.select("i", "g", "b", "t").join(m, on=["g", "b"], how="inner")
    near = closed in ("right", "both")
    j = j.filter(pl.col("t_right") <= pl.col("t") if near else pl.col("t_right") < pl.col("t"))
    if window is not None:
        far = closed in ("left", "both")
        ns = (pl.col("t") - pl.col("t_right")).dt.total_nanoseconds()
        edge = round(window * 1e9)
        j = j.filter(ns <= edge if far else ns < edge)
    j = j.with_columns(wd=pl.col("w") * pl.lit(2.0).pow(-TIME_AGE / h))
    out: list[float | None] = [None] * df.height
    for (i,), part in j.group_by("i"):
        x, w = part["x"].to_numpy(), part["wd"].to_numpy()
        out[int(i)] = float(np.quantile(x, q, method="inverted_cdf", weights=w))
    return out


#: ``ewm_quantile``'s sketch: within ``tanh(1/128)`` of the exact quantile,
#: relatively.
ALPHA = float(np.tanh(1 / 128))


@pytest.mark.parametrize(
    ("closed", "window"), [("right", None), ("left", None), ("right", 3.0), ("both", 3.0)]
)
def test_the_quantile_is_numpys_weighted_inverted_cdf_within_the_sketch(
    closed: str, window: float | None
):
    df = stream(14, seed=22).with_columns(x=pl.col("x") + 20.0)
    kw: dict[str, Any] = {
        "period": "1d",
        "bins": 12,
        "half_life": "2d",
        "weight": "w",
        "closed": closed,
    }
    if window is not None:
        kw["window_size"] = f"{int(window)}d"
    for q in (0.1, 0.5, 0.9):
        out = run(df, q=rp.ops.ewm_profile("x", stat="quantile", quantile=q, **kw))
        want = weighted_quantile(
            df,
            q,
            phase_ns(pl.col("t"), "1d") * 12 // DAY,
            2 * 86_400.0,
            closed,
            None if window is None else window * 86_400.0,
        )
        got = out["q"].to_list()
        for i, (a, b) in enumerate(zip(got, want, strict=True)):
            assert (a is None) == (b is None), (q, i, a, b)
            if a is not None and b is not None:
                assert abs(a - b) <= ALPHA * abs(b) * (1 + 1e-9), (q, i, a, b)


@pytest.mark.parametrize("window", [None, 3.0])
def test_a_quantile_about_its_bins_first_value_is_within_a_share_of_the_spread(
    window: float | None,
):
    """At a level of 1,000 the default is off by a share of the level. About
    each bin's first value ``c`` the quantile ``v`` is within the sketch's
    share of ``|v - c|``, against NumPy's; about the level, of ``|v - 1000|``."""
    df = stream(14, seed=22).with_columns(x=pl.col("x") + 1000.0)
    kw: dict[str, Any] = {
        "period": "1d",
        "bins": 12,
        "half_life": "2d",
        "weight": "w",
        "stat": "quantile",
        "quantile": 0.5,
    }
    if window is not None:
        kw["window_size"] = f"{int(window)}d"
    out = run(
        df,
        zero=rp.ops.ewm_profile("x", **kw),
        named=rp.ops.ewm_profile("x", center=0.0, **kw),
        level=rp.ops.ewm_profile("x", center=1000, **kw),
        first=rp.ops.ewm_profile("x", center="first", **kw),
    )
    assert out["named"].equals(out["zero"])
    bucket = phase_ns(pl.col("t"), "1d") * 12 // DAY
    span = None if window is None else window * 86_400.0
    want = weighted_quantile(df, 0.5, bucket, 2 * 86_400.0, "right", span)
    held = pl.col("x").is_not_null() & (pl.col("w") > 0)
    reach = (pl.col("x").filter(held).max() - pl.col("x").filter(held).min()).over("g", bucket)
    spread = df.select(reach.alias("r"))["r"].to_list()
    worst = 0.0
    for i, b in enumerate(want):
        assert (out["first"][i] is None) == (b is None), i
        if b is None:
            continue
        assert abs(out["level"][i] - b) <= ALPHA * abs(b - 1000.0) * (1 + 1e-9) + 1e-12, i
        assert abs(out["first"][i] - b) <= ALPHA * spread[i] * (1 + 1e-9), i
        worst = max(worst, abs(out["zero"][i] - b))
    assert worst > 1.0


def windowed() -> dict[str, pl.Expr]:
    kw = {"period": "1d", "bins": 6, "half_life": "2d", "weight": "w", "window_size": "2d"}
    return {
        "m": rp.ops.ewm_profile("x", **kw),
        "q": rp.ops.ewm_profile("x", stat="quantile", quantile=0.7, closed="left", **kw),
        "s": rp.ops.ewm_profile(
            "x", stat="quantile", quantile=0.3, period="1d", bins=6, half_life="1d"
        ),
        "c": rp.ops.ewm_profile("x", stat="quantile", quantile=0.5, center="first", **kw),
    }


@pytest.mark.parametrize("rows", [1, 3, 50, 10_000])
def test_a_window_and_a_quantile_change_nothing_by_chunking(rows: int):
    df = stream(9, seed=23, zone="Europe/Amsterdam")
    kw = {"clock": "t", "gap_cap": "30d", "group": "g"}
    one = rp.stream.with_windows(df.lazy(), **windowed(), **kw, chunk_size=100_000).collect()
    out = rp.stream.with_windows(df.lazy(), **windowed(), **kw, chunk_size=rows).collect()
    assert out.equals(one)


def test_a_window_and_a_quantile_save_and_load_at_every_stamp(tmp_path: Path):
    df = stream(4, seed=24)
    kw = {"clock": "t", "gap_cap": "30d", "group": "g"}
    one = rp.stream.with_windows(df, **windowed(), **kw)
    starts = [i for i in range(1, df.height) if df["t"][i] != df["t"][i - 1]]
    for at in starts[::4]:
        state = tmp_path / f"w{at}.state"
        first = rp.stream.with_windows(df[:at], **windowed(), **kw, save_state=state)
        second = rp.stream.with_windows(df[at:], **windowed(), **kw, load_state=state)
        assert pl.concat([first, second]).equals(one), at


def test_a_window_bounds_the_state(tmp_path: Path):
    """Under a window the state holds the rows inside it: a run of 6 days and
    one of 120 save states of about one size."""
    sizes = []
    for days in (6, 120):
        df = stream(days, seed=25)
        state = tmp_path / f"w{days}.state"
        rp.stream.with_windows(
            df, **windowed(), clock="t", gap_cap="30d", group="g", save_state=state
        )
        sizes.append(state.stat().st_size)
    assert sizes[1] < 2 * sizes[0], sizes


def test_a_window_past_half_its_cap_warns_once_and_past_it_is_refused():
    """One bucket of 56 bytes, and 80 bytes a row in the window: a cap of
    400 holds four rows; the second takes it past half, which warns once a
    run, and a fifth row inside the window is refused by row. Rows that
    leave the window free their bytes."""
    from rheon import RheonWarning

    def rows(n: int, step: float = 1.0) -> pl.DataFrame:
        return pl.DataFrame({"t": [step * i for i in range(n)], "g": ["a"] * n, "x": [1.0] * n})

    kw: dict[str, Any] = {
        "period": 100.0,
        "bins": 1,
        "half_life": 50.0,
        "window_size": 10.0,
        "max_state_bytes": 400,
    }
    with pytest.warns(RheonWarning, match="past half of its max_state_bytes of 400") as caught:
        run(rows(4), m=rp.ops.ewm_profile("x", **kw), _kw={"gap_cap": 1e9})
    assert len([w for w in caught if issubclass(w.category, RheonWarning)]) == 1
    with pytest.raises(
        Exception, match=r"would hold 456 bytes for one group at row 4 .*max_state_bytes of 400"
    ):
        run(rows(5), m=rp.ops.ewm_profile("x", **kw), _kw={"gap_cap": 1e9})
    run(rows(20, step=20.0), m=rp.ops.ewm_profile("x", **kw), _kw={"gap_cap": 1e9})


# ---- the harmonic form ---------------------------------------------------------


def statsmodels_profile(
    df: pl.DataFrame,
    *,
    order: int,
    half_life: float,
    closed: str,
    min_samples: int,
    window_ns: int | None = None,
) -> tuple[list[float | None], list[float | None]]:
    """Per row: statsmodels' weighted least squares of each group's earlier
    rows on ``CalendarFourier``'s daily basis, read at the row's own time of
    day: the mean profile, and the variance, statsmodels' ``WLS`` of the
    squared residuals of its own fit, over the share ``c_B`` of the noise
    it keeps, written from its definition with the hat matrix. Both are
    withheld where ``c = 1 − Σ aᵢ²`` is below 0 (a phase past the rows), and
    the variance where ``c_B`` is not above ``1e-12``."""
    import pandas as pd
    import statsmodels.api as sm
    from statsmodels.tsa.deterministic import CalendarFourier

    fourier = CalendarFourier(freq="D", order=order)
    t = df["t"].to_list()
    terms = fourier.in_sample(pd.DatetimeIndex(t)).to_numpy()
    design = np.column_stack([np.ones(len(t)), terms])
    x, w, g = df["x"].to_numpy(), df["w"].to_numpy(), df["g"].to_list()
    ns = df["t"].cast(pl.Int64).to_numpy() * 1000  # microseconds to ns
    mean: list[float | None] = []
    var: list[float | None] = []
    near = closed in ("right", "both")
    for i in range(df.height):
        age = ns[i] - ns
        keep = (np.array(g) == g[i]) & ~np.isnan(x) & (w > 0)
        keep &= age >= 0 if near else age > 0
        if window_ns is not None:
            keep &= age <= window_ns if closed in ("left", "both") else age < window_ns
        if keep.sum() < min_samples:
            mean.append(None)
            var.append(None)
            continue
        wd = w[keep] * 2.0 ** (-age[keep] / 1e9 / half_life)
        z = design[keep]
        fit = sm.WLS(x[keep], z, weights=wd).fit()
        m = fit.predict(design[i : i + 1])[0]
        resid = x[keep] - fit.predict(z)
        vb = sm.WLS(resid**2, z, weights=wd).fit().predict(design[i : i + 1])[0]
        # The definition of the shares: a = the fit's weights at the row's
        # phase, H the weighted hat matrix.
        ginv = np.linalg.inv(z.T @ (wd[:, None] * z))
        a = wd * (z @ ginv @ design[i])
        hat = (z @ ginv @ z.T) * wd[None, :]
        cb = float(np.sum(a * (1 - 2 * np.diag(hat) + np.sum(hat**2, axis=1))))
        c = 1.0 - float(np.sum(a * a))
        if c < -1e-12:
            mean.append(None)
            var.append(None)
            continue
        mean.append(float(m))
        v = float(vb) / cb if cb > 1e-12 else -1.0
        var.append(v if v >= 0 else None)
    return mean, var


@pytest.mark.parametrize(
    ("closed", "window", "order"),
    [("right", None, 2), ("left", None, 2), ("both", 4, 2), ("right", None, 1), ("left", 4, 1)],
)
def test_the_harmonic_profile_is_statsmodels_wls_on_a_fourier_basis(
    closed: str, window: int | None, order: int
):
    """The harmonic form, mean and variance, against statsmodels' ``WLS`` on
    ``CalendarFourier``'s basis of the time of day, weighted by each row's
    weight and decay, inside the window where there is one. At one harmonic
    the stream's daily cycle (three noise deviations high) is where a fit of
    ``x²`` less the square of the fit of ``x`` was biased by the curve."""
    df = stream(10, seed=31)
    kw: dict[str, Any] = {
        "period": "1d",
        "harmonics": order,
        "half_life": "3d",
        "weight": "w",
        "closed": closed,
        "min_samples": 12,
    }
    if window is not None:
        kw["window_size"] = f"{window}d"
    out = run(df, m=rp.ops.ewm_profile("x", **kw), v=rp.ops.ewm_profile("x", stat="var", **kw))
    mean, var = statsmodels_profile(
        df,
        order=order,
        half_life=3 * 86_400.0,
        closed=closed,
        min_samples=12,
        window_ns=None if window is None else window * DAY,
    )
    close(out["m"], pl.Series(mean, dtype=pl.Float64), tol=1e-8)
    close(out["v"], pl.Series(var, dtype=pl.Float64), tol=1e-7)


def test_the_harmonic_form_is_withheld_where_its_rows_do_not_pin_the_curve():
    """With two harmonics a curve has five terms: four rows at four phases
    leave it free, and it is null; a fifth phase fixes it."""
    hours = [0, 5, 10, 15, 20]
    df = pl.DataFrame(
        {
            "t": [datetime(2026, 1, 5, h) for h in hours],
            "g": ["a"] * 5,
            "x": [1.0, 2.0, 0.5, 3.0, 1.5],
        }
    )
    out = run(df, m=rp.ops.ewm_profile("x", period="1d", harmonics=2, half_life=float("inf")))
    assert out["m"].to_list()[:4] == [None] * 4
    # Five points, five terms: the curve passes through each.
    assert abs(out["m"][4] - 1.5) < 1e-9


def test_the_harmonic_variance_is_null_where_the_fit_has_no_freedom_at_the_phase():
    """One harmonic, three terms, a row every third of the period, each row
    read before it joins (``closed="left"``). The fourth row reads phase 0
    from three rows at three phases, and the fifth and sixth read phases a
    single row holds although four and five rows are in: the fit passes
    through that row, so the variance there is 0 whatever the noise, and
    its sign was rounding's. A row count would read those two. From the
    seventh row on each phase holds two rows, and the variance is read."""
    n = 9
    x = [100.3, 99.1, 100.8, 98.6, 99.5, 101.9, 100.0, 98.2, 101.1]
    df = pl.DataFrame({"t": [float(i) for i in range(n)], "g": ["a"] * n, "x": x})
    kw: dict[str, Any] = {"period": 3.0, "harmonics": 1, "half_life": float("inf")}
    out = run(
        df,
        v=rp.ops.ewm_profile("x", stat="var", closed="left", **kw),
        m=rp.ops.ewm_profile("x", closed="left", **kw),
        _kw={"gap_cap": 1e9},
    )
    v = out["v"].to_list()
    assert v[:6] == [None] * 6, v
    # The fit at each phase is the mean of its two rows (the other phases
    # pin the rest), so their mean square about it is half their difference,
    # squared, and the share of the noise it keeps is a bucket's 1/2.
    for i in range(6, n):
        want = (x[i - 3] - x[i - 6]) ** 2 / 2
        assert v[i] is not None and abs(v[i] - want) < 1e-9 * max(want, 1.0), (i, v[i], want)
    # The mean is read from the fourth row on.
    assert out["m"].to_list()[3] is not None


def harmonic() -> dict[str, pl.Expr]:
    kw = {"period": "1d", "harmonics": 2, "half_life": "2d", "weight": "w"}
    return {
        "m": rp.ops.ewm_profile("x", **kw),
        "s": rp.ops.ewm_profile("x", stat="std", closed="left", window_size="3d", **kw),
    }


@pytest.mark.parametrize("rows", [1, 3, 50, 10_000])
def test_the_harmonic_form_changes_nothing_by_chunking(rows: int):
    df = stream(8, seed=32, zone="America/New_York")
    kw = {"clock": "t", "gap_cap": "30d", "group": "g"}
    one = rp.stream.with_windows(df.lazy(), **harmonic(), **kw, chunk_size=100_000).collect()
    out = rp.stream.with_windows(df.lazy(), **harmonic(), **kw, chunk_size=rows).collect()
    assert out.equals(one)


def test_the_harmonic_form_saves_and_loads_at_every_stamp(tmp_path: Path):
    df = stream(4, seed=33)
    kw = {"clock": "t", "gap_cap": "30d", "group": "g"}
    one = rp.stream.with_windows(df, **harmonic(), **kw)
    starts = [i for i in range(1, df.height) if df["t"][i] != df["t"][i - 1]]
    for at in starts[::4]:
        state = tmp_path / f"h{at}.state"
        first = rp.stream.with_windows(df[:at], **harmonic(), **kw, save_state=state)
        second = rp.stream.with_windows(df[at:], **harmonic(), **kw, load_state=state)
        assert pl.concat([first, second]).equals(one), at


def test_the_harmonic_refusals():
    with pytest.raises(TypeError, match="give bins or harmonics, one of them"):
        rp.ops.ewm_profile("x", period="1d", half_life="1d")
    with pytest.raises(TypeError, match="both are given"):
        rp.ops.ewm_profile("x", period="1d", half_life="1d", bins=24, harmonics=2)
    with pytest.raises(ValueError, match="harmonics must be a whole number from 1 to 64"):
        rp.ops.ewm_profile("x", period="1d", half_life="1d", harmonics=65)
    with pytest.raises(ValueError, match="a quantile has no one-pass"):
        rp.ops.ewm_profile(
            "x", period="1d", half_life="1d", harmonics=2, stat="quantile", quantile=0.5
        )


def test_a_harmonic_window_past_half_its_cap_warns_once_and_past_it_is_refused():
    """One harmonic: the mean's fit is 128 bytes and each row in the window
    168, so a cap of 632 holds three rows; the second takes it past half,
    which warns once, and a fourth row inside the window is refused by
    row."""
    from rheon import RheonWarning

    def rows(n: int, step: float = 1.0) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "t": [step * i for i in range(n)],
                "g": ["a"] * n,
                "x": [float(i % 3) for i in range(n)],
            }
        )

    kw: dict[str, Any] = {
        "period": 10.0,
        "harmonics": 1,
        "half_life": 50.0,
        "window_size": 10.0,
        "max_state_bytes": 632,
    }
    with pytest.warns(RheonWarning, match="past half of its max_state_bytes of 632") as caught:
        run(rows(3), m=rp.ops.ewm_profile("x", **kw), _kw={"gap_cap": 1e9})
    assert len([w for w in caught if issubclass(w.category, RheonWarning)]) == 1
    with pytest.raises(
        Exception, match=r"would hold 800 bytes for one group at row 3 .*max_state_bytes of 632"
    ):
        run(rows(4), m=rp.ops.ewm_profile("x", **kw), _kw={"gap_cap": 1e9})
    run(rows(20, step=20.0), m=rp.ops.ewm_profile("x", **kw), _kw={"gap_cap": 1e9})
    with pytest.raises(Exception, match=r"holds 208 bytes a group, its fit of 2 harmonics"):
        run(rows(1), m=rp.ops.ewm_profile("x", **{**kw, "harmonics": 2, "max_state_bytes": 200}))


def test_a_harmonic_window_bounds_the_state(tmp_path: Path):
    sizes = []
    for days in (6, 120):
        df = stream(days, seed=34)
        state = tmp_path / f"h{days}.state"
        rp.stream.with_windows(
            df, **harmonic(), clock="t", gap_cap="30d", group="g", save_state=state
        )
        sizes.append(state.stat().st_size)
    assert sizes[1] < 2 * sizes[0], sizes


def test_the_harmonic_variance_is_the_noises_under_a_daily_cycle():
    """One harmonic, a daily cycle ``A cos`` of the hour about a level, unit
    noise, no decay: the variance read across the day is the noise's, 1, for
    a cycle of 0, 3 and 10 noise deviations. A fit of ``x²`` less the square
    of the fit of ``x`` read ``1 − (A²/2) cos 4πφ`` here: null at midnight
    and 51.7 at six for ``A = 10``."""
    rng = np.random.default_rng(77)
    n = 4_000
    t0 = datetime(2026, 1, 5)
    minutes = np.sort(rng.integers(0, 60 * 24 * 60, n))
    hours = (minutes % (60 * 24)) / 60.0
    for amp in (0.0, 3.0, 10.0):
        x = 100.0 + amp * np.cos(hours / 24 * 2 * np.pi) + rng.normal(size=n)
        df = pl.DataFrame(
            {
                "t": [t0 + timedelta(minutes=int(m)) for m in minutes],
                "g": ["a"] * n,
                "x": x,
            }
        )
        out = run(
            df,
            v=rp.ops.ewm_profile(
                "x", period="1d", harmonics=1, half_life=float("inf"), stat="var", closed="left"
            ),
        )
        v = out["v"].to_numpy()[n // 2 :]
        assert not np.isnan(v).any(), amp
        assert abs(float(np.mean(v)) - 1.0) < 0.05, (amp, float(np.mean(v)))
        assert float(np.max(np.abs(v - 1.0))) < 0.2, (amp, float(np.max(np.abs(v - 1.0))))


@pytest.mark.parametrize("cut", ["gap", "session"])
def test_a_gap_or_a_session_keeps_the_profile(cut: str):
    """Hourly rows on weekdays only, nights and weekends missing: a gap past
    ``gap_cap`` (a night) and a session change (a day) cut a window, not a
    profile, which reads every earlier day's rows of its hour, as Polars'
    ``group_by`` over the whole frame does."""
    rows = []
    rng = np.random.default_rng(5)
    for day in range(14):
        d = datetime(2026, 1, 5) + timedelta(days=day)
        if d.weekday() >= 5:
            continue
        for h in range(9, 17):
            for g in ("a", "b"):
                rows.append((d + timedelta(hours=h), g, float(rng.normal() + h), 1.0))
    df = pl.DataFrame(rows, schema=["t", "g", "x", "w"], orient="row").with_columns(
        pl.col("t").dt.cast_time_unit("us"), s=pl.col("t").dt.date()
    )
    kw = {"period": "1d", "bins": 24, "half_life": "30d", "closed": "left"}
    extra: dict[str, Any] = {"gap_cap": "2h"} if cut == "gap" else {"session": "s"}
    out = run(
        df,
        m=rp.ops.ewm_profile("x", **kw),
        v=rp.ops.ewm_profile("x", stat="var", **kw),
        _kw=extra,
    )
    bucket = phase_ns(pl.col("t"), "1d") * 24 // DAY
    want = oracle(df, bucket=bucket, age=TIME_AGE, half_life=30 * 86_400.0, closed="left")
    close(out["m"], want["mean"])
    close(out["v"], want["var"])
    # The second Monday's rows read the week before's.
    assert out["m"].null_count() == 16
