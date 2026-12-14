"""``rp.ops.active_time`` and ``rp.ops.in_periods`` (PLAN 676).

A model that learns and decays only inside fixed daily periods needs a clock
on which the hours between periods count as no time. The clock built by hand
from the periods ties across those hours, and three things break on a tie
(.claude/coord/675/OPTIONS.md, probes 2, 4 and 6): a window feature reads
later rows of the night's one instant, a window run cannot resume on a file
cut at midnight, and a live backward window waits for the next morning. The
operator's clock adds 1 ns per real millisecond, so it never ties.

The oracles, in the order of the file:

- the definition, minute by minute: ``active_time`` grows by a minute's
  nanoseconds over each minute whose local wall clock reads inside a
  period, the wall clock read by Python's ``zoneinfo`` (not Polars), and
  ``in_periods`` is that membership at the minute, on DST days in New York,
  Chicago and Lord Howe (a 30-minute shift), across midnight, with several
  periods a day, schedules that change by date and special days;
- ``exchange_calendars``: the sessions of the New York Stock Exchange
  (holidays, early closes, the 2007 DST rule change), of Hong Kong (a lunch
  break, a change of opening time, half-days) and of the CME (a session
  from 17:00 to 16:00, across midnight and DST), each minute's membership
  and each session's minute count;
- the bank: the three defects above, each shown on the hand-built tied clock
  and held absent on the operator's, and the tie-break's effect on an
  ``ewridge`` fit, measured against the exact clock without it.
"""

from __future__ import annotations

import os
import tempfile
from collections import Counter
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import exchange_calendars as xc
import numpy as np
import pandas as pd
import polars as pl
import pytest

from rheon import polars as rp
from rheon.polars.ops import active_time, in_periods

TIER = "mixed"

DAY = timedelta(days=1)
MINUTE_NS = 60 * 10**9
#: The tie-break over one minute: 1 ns per real millisecond.
TIE_MINUTE = 60_000
ALL_WEEK = (True,) * 7
WEEKDAYS = (True,) * 5 + (False,) * 2
#: How a refusal made while the query runs arrives: inside Polars'
#: ``ComputeError`` under py-polars 1.x, which wraps an exception raised in a
#: Python IO source, and the ``ValueError`` itself from 2.0. Both carry the
#: same message.
_REFUSAL = (pl.exceptions.ComputeError, ValueError)


# --- The definition, minute by minute -------------------------------------------------------


def _periods_of(d: date, cal: dict) -> list:
    if d in cal.get("special_days", {}):
        return cal["special_days"][d]
    periods = cal["periods"]
    if isinstance(periods, dict):
        keys = [k for k in sorted(periods) if k <= d]
        if not keys:
            return []
        periods = periods[keys[-1]]
    if not cal.get("week_mask", WEEKDAYS)[d.weekday()] or d in cal.get("holidays", ()):
        return []
    return periods


def _inside(wall: datetime, cal: dict, closed: str) -> bool:
    for d in (wall.date() - DAY, wall.date()):
        for s, e in _periods_of(d, cal):
            start, end = datetime.combine(d, s), datetime.combine(d, e)
            if end <= start:
                end += DAY
            lo = start <= wall if closed in ("left", "both") else start < wall
            hi = wall <= end if closed in ("right", "both") else wall < end
            if lo and hi:
                return True
    return False


DEFINITION_CASES = {
    # 01:00-04:00 holds New York's spring-forward gap (2h of real time) and its
    # fall-back repeat (4h).
    "dst-gap": (
        "America/New_York",
        {"periods": [(time(1), time(4))], "week_mask": ALL_WEEK},
        date(2024, 3, 9),
        3,
    ),
    "dst-repeat": (
        "America/New_York",
        {"periods": [(time(1), time(4))], "week_mask": ALL_WEEK},
        date(2024, 11, 2),
        3,
    ),
    # The CME's day: 17:00 to 16:00 the next day, Sunday to Thursday, a holiday
    # and a Saturday special day; DST changes inside the period.
    "across-midnight-dst": (
        "America/Chicago",
        {
            "periods": [(time(17), time(16))],
            "holidays": [date(2024, 3, 12)],
            "week_mask": (True,) * 4 + (False, False, True),
            "special_days": {date(2024, 3, 9): [(time(10), time(12))]},
        },
        date(2024, 3, 6),
        9,
    ),
    # A lunch break, a schedule that changes by date to one across midnight,
    # a holiday and an early close.
    "regimes": (
        "Europe/London",
        {
            "periods": {
                date(2024, 3, 1): [(time(8), time(12)), (time(13), time(16, 30))],
                date(2024, 3, 6): [(time(22), time(2, 30))],
            },
            "holidays": [date(2024, 3, 4)],
            "special_days": {date(2024, 3, 5): [(time(8), time(12, 30))]},
        },
        date(2024, 2, 28),
        12,
    ),
    # A 30-minute DST shift at 02:00, inside the first period, and a period
    # across midnight.
    "half-hour-shift": (
        "Australia/Lord_Howe",
        {"periods": [(time(1, 15), time(3)), (time(23), time(0, 30))], "week_mask": ALL_WEEK},
        date(2024, 4, 6),
        2,
    ),
    # A whole day, (00:00, 00:00), on weekdays.
    "whole-day": (
        "UTC",
        {"periods": [(time(0), time(0))], "holidays": [date(2024, 1, 3)]},
        date(2024, 1, 1),
        8,
    ),
}


@pytest.mark.parametrize("case", list(DEFINITION_CASES))
def test_each_minute_counts_exactly_when_the_local_clock_reads_inside(case: str) -> None:
    """The clock's step over a minute is that minute's nanoseconds where the
    local clock reads inside a period at the minute's middle, and 0
    otherwise, plus the tie-break's 60,000 ns; the flag is membership at
    the minute under each ``closed``. The wall clock comes from zoneinfo."""
    zone, cal, first, days = DEFINITION_CASES[case]
    tz = ZoneInfo(zone)
    t0 = datetime.combine(first, time(0), tzinfo=UTC)
    stamps = [t0 + timedelta(minutes=k) for k in range(days * 1440)]
    df = pl.DataFrame({"ts": stamps})
    kw = {k: v for k, v in cal.items()}
    periods = kw.pop("periods")
    out = df.select(
        a=active_time("ts", periods, time_zone=zone, **kw).dt.total_nanoseconds(),
        **{
            closed: in_periods("ts", periods, time_zone=zone, closed=closed, **kw)
            for closed in ("right", "left", "both", "none")
        },
    )
    walls = [s.astimezone(tz).replace(tzinfo=None) for s in stamps]
    mids = [(s + timedelta(seconds=30)).astimezone(tz).replace(tzinfo=None) for s in stamps]
    want_steps = [MINUTE_NS * _inside(m, cal, "both") + TIE_MINUTE for m in mids[:-1]]
    assert out["a"].diff().drop_nulls().to_list() == want_steps
    assert any(s > TIE_MINUTE for s in want_steps) and any(s == TIE_MINUTE for s in want_steps)
    for closed in ("right", "left", "both", "none"):
        assert out[closed].to_list() == [_inside(w, cal, closed) for w in walls], closed


def test_a_dst_day_counts_the_real_time_inside_the_period() -> None:
    """01:00-04:00 New York time holds 2 real hours on the day the clocks go
    forward, 3 on an ordinary day and 4 on the day they go back."""
    zone = "America/New_York"
    days = [date(2024, 3, 10), date(2024, 3, 11), date(2024, 11, 3)]
    edges = [
        datetime.combine(d, time(h), tzinfo=ZoneInfo(zone)).astimezone(UTC)
        for d in days
        for h in (0, 5)
    ]
    df = pl.DataFrame({"ts": edges})
    a = (
        df.select(active_time("ts", [(time(1), time(4))], time_zone=zone, week_mask=ALL_WEEK))
        .to_series()
        .dt.total_nanoseconds()
    )
    real = [edges[i + 1] - edges[i] for i in (0, 2, 4)]
    active = [
        a[i + 1] - a[i] - (r // timedelta(milliseconds=1))
        for i, r in zip((0, 2, 4), real, strict=True)
    ]
    assert active == [2 * 3600 * 10**9, 3 * 3600 * 10**9, 4 * 3600 * 10**9]


# --- exchange_calendars ---------------------------------------------------------------------


def _derive(cal: xc.ExchangeCalendar) -> dict:
    """The calendar's sessions in the operators' words: each session keyed
    by the local date it opens on, its periods split at a lunch break; the
    schedule of most of a year is a regime from the first day it holds
    five sessions running, and every session that differs from its regime is
    a special day; a day of the week with no session never opens, and a day
    that does open but has no session is a holiday."""
    zone = str(cal.tz)
    sched = cal.schedule
    keyed: dict[date, tuple] = {}
    for _, row in sched.iterrows():
        o, c = row["open"].tz_convert(zone), row["close"].tz_convert(zone)
        if pd.isna(row["break_start"]):
            periods = ((o.time(), c.time()),)
        else:
            bs, be = row["break_start"].tz_convert(zone), row["break_end"].tz_convert(zone)
            periods = ((o.time(), bs.time()), (be.time(), c.time()))
        keyed[o.date()] = periods
    days = sorted(keyed)
    modes = {
        y: Counter(keyed[d] for d in days if d.year == y).most_common(1)[0][0]
        for y in sorted({d.year for d in days})
    }
    regimes: dict[date, tuple] = {}
    current = None
    for i, d in enumerate(days):
        mode = modes[d.year]
        if mode != current and all(keyed[x] == mode for x in days[i : i + 5]):
            regimes[d] = mode
            current = mode
    first = min(regimes)
    regimes[days[0]] = regimes.pop(first)
    starts = sorted(regimes)

    def regime(d: date) -> tuple:
        return regimes[[s for s in starts if s <= d][-1]]

    mask = tuple(any(d.weekday() == w for d in days) for w in range(7))
    holidays, special = [], {}
    d = days[0]
    while d <= days[-1]:
        if d in keyed:
            if keyed[d] != regime(d):
                special[d] = list(keyed[d])
        elif mask[d.weekday()]:
            holidays.append(d)
        d += DAY
    return {
        "periods": {s: list(p) for s, p in regimes.items()},
        "time_zone": zone,
        "holidays": holidays,
        "week_mask": mask,
        "special_days": special,
    }


#: A few months of each in the essentials, twenty years in the extended tier.
EXCHANGES = {
    # The 2007 DST rule change, Good Friday and the early close of 3 July.
    "XNYS": (date(2007, 3, 1), date(2007, 7, 15)),
    # The opening moved from 10:00 to 09:30 on 7 March 2011, with a lunch break.
    "XHKG": (date(2011, 1, 15), date(2011, 4, 1)),
    # 17:00 to 16:00 across midnight, DST on 10 March, early closes on holidays.
    "CMES": (date(2024, 1, 1), date(2024, 3, 31)),
}


@pytest.fixture(scope="module")
def calendars() -> dict:
    return {
        name: xc.get_calendar(name, start="2005-01-03", end="2024-12-31", side="right")
        for name in EXCHANGES
    }


def _check_exchange(cal: xc.ExchangeCalendar, span: tuple[date, date]) -> None:
    """Every minute of the span: the flag is the calendar's trading minute
    (``side="right"``, a minute counts its preceding 60 seconds), and the
    clock's step into it is that minute's nanoseconds exactly when it is one.
    Then each session's span of the clock is its minute count."""
    args = _derive(cal)
    periods = args.pop("periods")
    # The grid ends at the calendar's own ends, past which it holds no session.
    first, last = pd.Timestamp(span[0]), pd.Timestamp(span[1])
    lo = max(first.tz_localize("UTC"), cal.first_minute - pd.Timedelta("1min"))
    hi = min((last + DAY).tz_localize("UTC"), cal.last_minute + pd.Timedelta("1min"))
    grid = pl.datetime_range(lo, hi, "1m", time_zone="UTC", eager=True, closed="left")
    minutes = cal.minutes[(cal.minutes >= lo) & (cal.minutes < hi)]
    trading = pl.Series(minutes.as_unit("ns").asi8).cast(pl.Datetime("ns", "UTC"))
    out = (
        pl.DataFrame({"ts": grid.dt.cast_time_unit("ns")})
        .select(
            "ts",
            a=active_time("ts", periods, **args).dt.total_nanoseconds(),
            f=in_periods("ts", periods, **args),
        )
        .with_columns(want=pl.col("ts").is_in(trading.implode()))
    )
    assert out["want"].sum() == len(minutes) > 10_000
    assert out["f"].equals(out["want"], check_names=False)
    step = out["a"].diff().drop_nulls() - TIE_MINUTE
    assert step.equals(out["want"].slice(1).cast(pl.Int64) * MINUTE_NS, check_names=False)
    # Each session: the clock from its open to its close is its minute count.
    sessions = cal.sessions_in_range(max(first, cal.first_session), min(last, cal.last_session))
    sessions = sessions[(cal.schedule.loc[sessions, "open"] >= lo).to_numpy()]
    opens = cal.schedule.loc[sessions, "open"]
    closes = cal.schedule.loc[sessions, "close"]
    edges = pl.DataFrame(
        {
            "o": pl.Series(opens.dt.as_unit("ns").astype("int64")).cast(pl.Datetime("ns", "UTC")),
            "c": pl.Series(closes.dt.as_unit("ns").astype("int64")).cast(pl.Datetime("ns", "UTC")),
        }
    ).select(
        span=(
            active_time("c", periods, **args) - active_time("o", periods, **args)
        ).dt.total_nanoseconds()
        - (pl.col("c") - pl.col("o")).dt.total_milliseconds(),
    )
    counts = cal.minutes_to_sessions(minutes).value_counts().reindex(sessions)
    assert edges["span"].to_list() == [int(n) * MINUTE_NS for n in counts]
    assert (
        int(edges["span"].sum())
        == cal.sessions_minutes_count(sessions[0], sessions[-1]) * MINUTE_NS
    )


@pytest.mark.parametrize("name", list(EXCHANGES))
def test_an_exchanges_sessions_are_exchange_calendars(calendars: dict, name: str) -> None:
    _check_exchange(calendars[name], EXCHANGES[name])


@pytest.mark.extended(reason="every minute of twenty years of three exchanges")
@pytest.mark.parametrize("name", list(EXCHANGES))
def test_twenty_years_of_an_exchange_are_exchange_calendars(calendars: dict, name: str) -> None:
    _check_exchange(calendars[name], (date(2005, 1, 1), date(2024, 12, 31)))


# --- Per row, strictly increasing, chunk invariant ------------------------------------------

NYSE = {
    "periods": {
        date(2010, 1, 1): [(time(9, 30), time(16))],
        date(2022, 1, 1): [(time(9), time(11, 30)), (time(13), time(15))],
    },
    "time_zone": "America/New_York",
    "holidays": [date(2023, 1, 2)],
    "special_days": {date(2023, 11, 24): [(time(9, 30), time(13))]},
}


def _random_stamps(n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    ns = np.sort(rng.integers(1_600_000_000 * 10**9, 1_750_000_000 * 10**9, n))
    return pl.DataFrame({"ts": pl.Series(ns).cast(pl.Datetime("ns", "UTC"))})


def _both(**cal: object) -> list[pl.Expr]:
    periods = cal.pop("periods")
    return [
        active_time("ts", periods, **cal).alias("a"),  # type: ignore[arg-type]
        in_periods("ts", periods, **cal).alias("f"),  # type: ignore[arg-type]
    ]


def test_each_value_depends_on_its_own_row_alone() -> None:
    """Shuffled, sliced into chunks, run one row at a time or in the streaming
    engine: every row's values are the same."""
    df = _random_stamps(20_000, 1)
    whole = df.select(_both(**NYSE))
    order = np.random.default_rng(2).permutation(df.height)
    shuffled = df[order].select(_both(**NYSE))
    assert shuffled.equals(whole[order])
    chunks = pl.concat([df.slice(i, 997).select(_both(**NYSE)) for i in range(0, df.height, 997)])
    assert chunks.equals(whole)
    assert df.lazy().select(_both(**NYSE)).collect(engine="streaming").equals(whole)
    singles = pl.concat([df.slice(i, 1).select(_both(**NYSE)) for i in range(0, df.height, 1999)])
    assert singles.equals(whole[::1999])


def test_the_clock_is_strictly_increasing_across_real_milliseconds() -> None:
    """Distinct real milliseconds give distinct clock values, inside a period
    or out of it, whatever the year, before 1970 included; inside a period
    it resolves nanoseconds."""
    df = _random_stamps(200_000, 3)
    a = df.select(_both(**NYSE))["a"]
    assert a.dtype == pl.Duration("ns")
    assert (a.diff().drop_nulls().dt.total_nanoseconds() > 0).all()
    early = pl.DataFrame(
        {
            "ts": pl.datetime_range(
                datetime(1969, 12, 31, 23, 59, 59),
                datetime(1970, 1, 1, 0, 0, 1),
                "1ms",
                eager=True,
                time_unit="ns",
            )
        }
    )
    steps = early.select(active_time("ts", [(time(9), time(10))], time_zone="UTC"))
    assert steps.to_series().diff().drop_nulls().dt.total_nanoseconds().unique().to_list() == [1]


def test_rows_inside_one_millisecond_tie_only_outside_the_periods() -> None:
    zone = "America/New_York"
    base = datetime(2024, 1, 10, 10, 0, tzinfo=ZoneInfo(zone)).astimezone(UTC)
    night = base + timedelta(hours=12)
    df = pl.DataFrame(
        {
            "ts": [
                base,
                base + timedelta(microseconds=1),
                night,
                night + timedelta(microseconds=1),
                night + timedelta(milliseconds=1),
            ]
        }
    ).with_columns(pl.col("ts").dt.cast_time_unit("ns"))
    a = df.select(active_time("ts", [(time(9, 30), time(16))], time_zone=zone)).to_series()
    steps = a.dt.total_nanoseconds().diff().to_list()
    assert steps[1] == 1000
    assert steps[3:] == [0, 1]


def test_a_null_timestamp_gives_null() -> None:
    df = pl.DataFrame({"ts": [None, datetime(2024, 1, 2, 15)]}, schema={"ts": pl.Datetime("us")})
    out = df.select(_both(**NYSE))
    assert out["a"].is_null().to_list() == [True, False]
    assert out["f"].to_list() == [None, True]


def test_a_naive_timestamp_is_read_as_utc_and_an_expression_keeps_its_name() -> None:
    zoned = _random_stamps(1000, 4)
    naive = zoned.with_columns(pl.col("ts").dt.replace_time_zone(None))
    assert naive.select(_both(**NYSE)).equals(zoned.select(_both(**NYSE)))
    out = zoned.select(
        active_time(pl.col("ts"), [(time(9), time(10))], time_zone="UTC"),
        in_periods(pl.col("ts").alias("x"), [(time(9), time(10))], time_zone="UTC"),
    )
    assert out.columns == ["ts", "x"]


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"periods": [(time(9), time(12)), (time(11), time(13))]}, ValueError, "overlap"),
        ({"periods": [(time(22), time(10)), (time(9), time(11))]}, ValueError, "overlap"),
        ({"periods": [(time(9), time(12)), (time(9), time(10))]}, ValueError, "overlap"),
        ({"periods": [("09:00", "12:00")]}, TypeError, "datetime.time"),
        ({"periods": [(time(9, tzinfo=UTC), time(12))]}, ValueError, "tzinfo"),
        ({"periods": {}}, ValueError, "empty mapping"),
        ({"periods": {datetime(2024, 1, 1): [(time(9), time(10))]}}, TypeError, "datetime.date"),
        ({"periods": []}, ValueError, "no period is ever open"),
        ({"time_zone": "Mars/Olympus"}, ValueError, "not a zone"),
        ({"time_zone": None}, TypeError, "name of a zone"),
        ({"week_mask": (True,) * 6}, ValueError, "seven booleans"),
        ({"week_mask": (False,) * 7}, ValueError, "at least one True"),
        ({"holidays": "2024-01-01"}, TypeError, "sequence of dates"),
        (
            {"holidays": [date(2024, 7, 3)], "special_days": {date(2024, 7, 3): []}},
            ValueError,
            "both a holiday and a special day",
        ),
        ({"special_days": [date(2024, 7, 3)]}, TypeError, "mapping"),
        # A Friday period to 02:00 runs into a Saturday special day's 01:00 start.
        (
            {
                "periods": [(time(20), time(2))],
                "special_days": {date(2024, 7, 6): [(time(1), time(3))]},
            },
            ValueError,
            "runs past midnight",
        ),
        (
            {
                "periods": {
                    date(2024, 1, 1): [(time(20), time(2))],
                    date(2024, 1, 9): [(time(1), time(5))],
                }
            },
            ValueError,
            "runs past midnight",
        ),
    ],
)
def test_refusals_name_the_argument(kwargs: dict, error: type, match: str) -> None:
    args = {"periods": [(time(9), time(10))], "time_zone": "UTC"} | kwargs
    for f in (active_time, in_periods):
        with pytest.raises(error, match=match):
            f("ts", **args)


def test_closed_takes_polars_words() -> None:
    with pytest.raises(ValueError, match="closed must be one of"):
        in_periods("ts", [(time(9), time(10))], time_zone="UTC", closed="open")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="column name"):
        active_time(3, [(time(9), time(10))], time_zone="UTC")  # type: ignore[arg-type]


def test_the_operators_are_in_ops() -> None:
    assert rp.ops.active_time is active_time and rp.ops.in_periods is in_periods
    assert {"active_time", "in_periods"} <= set(rp.ops.__all__)


# --- With the bank ---------------------------------------------------------------------------

ZONE = "America/New_York"
HOLIDAY = date(2024, 1, 15)
CAL = {"time_zone": ZONE, "holidays": [HOLIDAY]}
PERIOD = [(time(10), time(12))]


def _frame(days: int = 9, seed: int = 11) -> pl.DataFrame:
    """Rows every 15 minutes from 08:00 to 16:00 local, from Thursday
    2024-01-11, with a holiday on the Monday: the period, 10:00 to 12:00,
    in the middle. ``y`` follows one law inside the period and another out
    of it, so a model that learns off hours is visibly wrong."""
    rng = np.random.default_rng(seed)
    local = [
        datetime(2024, 1, 11 + d, 8) + timedelta(minutes=15 * k)
        for d in range(days)
        for k in range(33)
    ]
    n = len(local)
    x0, x1 = rng.normal(size=n), rng.normal(size=n)
    df = pl.DataFrame({"ts": pl.Series(local).dt.replace_time_zone(ZONE), "x0": x0, "x1": x1})
    df = df.with_columns(
        clock=active_time("ts", PERIOD, **CAL),
        w=in_periods("ts", PERIOD, **CAL),
    )
    inside = df["w"].to_numpy()
    y = np.where(inside, 1.5 * x0 - 0.5 * x1, -1.0 * x0 + 0.5 * x1) + rng.normal(0.0, 0.3, n)
    return df.with_columns(y=pl.Series(y), mid=pl.lit(100.0))


def _tied_clock(df: pl.DataFrame) -> pl.DataFrame:
    """The hand-built active clock without the tie-break: every row of a
    night shares one value."""
    exact = pl.col("clock").dt.total_nanoseconds() - pl.col("ts").dt.epoch("ms")
    return df.with_columns(tied=exact.cast(pl.Duration("ns")))


def test_a_window_feature_reads_no_later_row() -> None:
    """A ``rolling_max`` over a column with values off hours: changing one
    off-hours value on Friday morning changes no output before it. On the
    tied clock, Thursday noon reads it, since the night is one instant."""
    df = _tied_clock(_frame(days=2))
    fri = pl.col("ts") == pl.datetime(2024, 1, 12, 9, 45, time_zone=ZONE)
    changed = df.with_columns(mid=pl.when(fri).then(1000.0).otherwise("mid"))
    before = df.with_row_index().filter(
        pl.col("ts") < pl.datetime(2024, 1, 12, 9, 45, time_zone=ZONE)
    )
    cut = before.height
    for clock, leaks in (("tied", True), ("clock", False)):
        op = {"m": rp.ops.rolling_max("mid", window_size="1h"), "clock": clock, "gap_cap": "2h"}
        a = df.rheon.with_windows(**op)["m"][:cut]
        b = changed.rheon.with_windows(**op)["m"][:cut]
        assert (not a.equals(b)) is leaks, clock
    # And for every row, the output equals the run over the rows up to it.
    op = {"m": rp.ops.rolling_max("x0", window_size="1h"), "clock": "clock", "gap_cap": "2h"}
    full = df.rheon.with_windows(**op)["m"]
    for k in range(0, df.height, 7):
        assert df.head(k + 1).rheon.with_windows(**op)["m"][-1] == full[k]


def test_a_window_run_resumes_from_a_file_cut_at_midnight() -> None:
    """Two files cut at midnight equal one run. On the tied clock the second
    file starts inside the night's instant, and the resume is refused."""
    df = _tied_clock(_frame(days=3))
    cut = int((df["ts"].dt.day() == 11).sum())
    feature = rp.ops.rolling_max(pl.when("w").then("x0"), window_size="1h")
    with tempfile.TemporaryDirectory() as tmp:
        state = os.path.join(tmp, "w.state")
        for clock in ("tied", "clock"):
            op = {"m": feature, "clock": clock, "gap_cap": "2h"}
            first = df.head(cut).rheon.with_windows(**op, save_state=state)
            if clock == "tied":
                with pytest.raises(_REFUSAL, match="starts at the last clock value"):
                    df.slice(cut).rheon.with_windows(**op, load_state=state)
                continue
            rest = df.slice(cut).rheon.with_windows(**op, load_state=state)
            assert pl.concat([first, rest])["m"].equals(df.rheon.with_windows(**op)["m"])


def test_ewridge_learns_inside_the_periods_and_predicts_outside() -> None:
    """``clock=active_time`` and ``weight=in_periods``: every row is
    predicted, and the targets of the rows off hours change nothing."""
    df = _frame()
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        clock="clock",
        weight="w",
        half_life="5h",
        gap_cap="2h",
        coef_every=0,
    )
    out = df.rheon.fit_predict([spec])["m"].struct.unnest()
    later = df["ts"] >= datetime(2024, 1, 12, tzinfo=ZoneInfo(ZONE))
    assert out["pred_y"].filter(later).null_count() == 0
    assert (~df["w"]).sum() > df.height // 2
    noisy = df.with_columns(y=pl.when("w").then("y").otherwise(pl.col("y") * 50 + 7))
    again = noisy.rheon.fit_predict([spec])["m"].struct.unnest()
    assert again.drop("resid_y").equals(out.drop("resid_y"))


def test_the_tie_break_moves_weight_sum_by_about_1e_5() -> None:
    """Against the exact active clock (no tie-break), a 5-hour half-life
    over nine days: 1 ns per real millisecond is 79 ms of clock over a
    22-hour night, 3.0e-6 of decay at that half-life, and weight_sum, which
    carries about four nights, moves by at most 2e-5 relative."""
    df = _tied_clock(_frame())
    common = dict(
        targets=["y"], features=["x0", "x1"], weight="w", coef_every=0, half_life="5h", gap_cap="2h"
    )
    fit = df.rheon.fit_predict(
        [
            rp.spec.ewridge("on_tied", clock="tied", **common),
            rp.spec.ewridge("on_ours", clock="clock", **common),
        ]
    )
    exact = fit["on_tied"].struct.field("weight_sum")
    ours = fit["on_ours"].struct.field("weight_sum")
    rel = ((ours - exact).abs() / exact).max()
    pred = (
        (fit["on_ours"].struct.field("pred_y") - fit["on_tied"].struct.field("pred_y")).abs().max()
    )
    print(f"weight_sum max relative gap {rel:.2e}, prediction max gap {pred:.2e}")
    assert 1e-6 < rel < 2e-5
    assert pred < 1e-4
