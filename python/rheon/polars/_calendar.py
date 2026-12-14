"""A clock of open hours, and the flag of a row inside them, as plain Polars expressions.

Two builders, each returning one ``pl.Expr`` that needs no state and no
window: a row's value is a function of its own timestamp alone, so it
streams in any query and is the same however the rows are chunked.

``active_time(ts, periods, time_zone=...)``
    An integer ``Duration`` in nanoseconds: the real time during which the
    local clock read inside a period, from a fixed zero, plus 1 ns for each
    real millisecond since 1970-01-01 UTC (the tie-break)::

        A(t)     = W(wall(t)) + K(t)
        clock(t) = A(t) + floor(t_ms)

    ``wall(t)`` is the local wall clock of ``t`` in ``time_zone``, a naive
    datetime. ``W(w)`` is the wall-clock length of the periods before ``w``:
    whole days by business-day counts against the schedule in force, plus
    the parts of the day before and the day itself up to ``w``. Between two
    offset changes of the zone the wall clock runs at the rate of real time,
    so ``A`` and ``W`` grow together; at a change at instant ``tau`` the wall
    clock jumps from ``tau + off_before`` to ``tau + off_after``, and ``A``,
    an integral, does not. So ``K`` steps by ``W(tau + off_before) - W(tau +
    off_after)`` at each change, read from a table of the zone's changes
    that is computed once per zone, by Polars, at the call.

``in_periods(ts, periods, time_zone=...)``
    ``True`` when ``wall(t)`` is inside a period of its day or a period of
    the day before that runs past midnight, under ``closed``. ``active_time``
    grows, apart from the tie-break, exactly while ``in_periods`` is true.

The names follow Polars' ``business_day_count`` and ``is_business_day``
(``week_mask``, ``holidays``), ``convert_time_zone`` (``time_zone``) and
``is_between`` (``closed``).
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Literal

import polars as pl

from rheon._errors import RefusedValueError, WrongTypeError

__all__ = ["active_time", "in_periods"]

#: Nanoseconds in a day and in a millisecond.
_DAY_NS = 86_400 * 10**9
_MS_NS = 10**6
#: The zero of the wall-clock count on a schedule with no start date.
_EPOCH = date(1970, 1, 1)
#: The span of a ``Datetime("ns")``, which the zone's changes are read over.
_NS_FIRST = -(2**63) + _DAY_NS
_NS_LAST = 2**63 - 1 - _DAY_NS
#: The step of the scan for the zone's offset changes, then bisected to 1 ns.
_SCAN_NS = 6 * 3600 * 10**9
_WEEK_MASK = (True, True, True, True, True, False, False)
_CLOSED = ("right", "left", "both", "none")


@dataclass(frozen=True)
class _Calendar:
    """The checked arguments, as integer tables.

    ``schedules[k]`` is a day's periods as ``(start_ns, length_ns)`` sorted by
    start, schedule 0 the closed day. ``regimes`` pairs each start date (or
    ``None``, from the earliest date) with its schedule, sorted; ``specials``
    each special day with its schedule."""

    who: str
    schedules: tuple[tuple[tuple[int, int], ...], ...]
    regimes: tuple[tuple[date | None, int], ...]
    specials: tuple[tuple[date, int], ...]
    time_zone: str
    holidays: tuple[date, ...]
    week_mask: tuple[bool, ...]

    def length(self, k: int) -> int:
        return sum(n for _, n in self.schedules[k])

    def regime_at(self, d: date) -> int:
        """The index of the regime in force on ``d``, or -1 before the first."""
        at = -1
        for i, (start, _) in enumerate(self.regimes):
            if start is None or start <= d:
                at = i
        return at

    def schedule_on(self, d: date) -> int:
        """The schedule of day ``d``, as the expressions read it."""
        for day, k in self.specials:
            if day == d:
                return k
        r = self.regime_at(d)
        if r < 0 or not self.is_business_day(d):
            return 0
        return self.regimes[r][1]

    def is_business_day(self, d: date) -> bool:
        return self.week_mask[d.weekday()] and d not in self.holidays


def _time_ns(t: object, who: str, where: str) -> int:
    if not isinstance(t, time):
        raise WrongTypeError(
            f"{who}: each period is a (start, end) pair of datetime.time, but {where} holds "
            f"{t!r}. Give the local times as datetime.time, such as time(9, 30)."
        )
    if t.tzinfo is not None:
        raise RefusedValueError(
            f"{who}: a period's times are local wall times, but {where} holds {t!r}, which "
            "carries a time zone. Drop its tzinfo and give the zone as time_zone."
        )
    return ((t.hour * 60 + t.minute) * 60 + t.second) * 10**9 + t.microsecond * 1000


def _periods(value: object, who: str, where: str) -> tuple[tuple[int, int], ...]:
    """A day's periods as sorted ``(start_ns, length_ns)``, refused where two
    overlap on the 24-hour circle, which is where this day's periods and the
    same schedule's next day's would."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise WrongTypeError(
            f"{who}: {where} must be a sequence of (start, end) pairs, but it is {value!r}. "
            "Give a list such as [(time(9, 30), time(16, 0))]."
        )
    out = []
    for item in value:
        if isinstance(item, (str, bytes)) or not isinstance(item, Sequence) or len(item) != 2:
            raise WrongTypeError(
                f"{who}: each period is a (start, end) pair, but {where} holds {item!r}. "
                "Give it as (time(9, 30), time(16, 0))."
            )
        start = _time_ns(item[0], who, where)
        end = _time_ns(item[1], who, where)
        length = (end - start) % _DAY_NS or _DAY_NS
        out.append((start, length))
    out.sort()
    for i, (s0, n0) in enumerate(out if len(out) > 1 else []):
        s1 = out[(i + 1) % len(out)][0]
        if s1 == s0 or (s1 - s0) % _DAY_NS < n0:
            raise RefusedValueError(
                f"{who}: the periods of {where} overlap, at the one starting "
                f"{_clock_text(s0)}. Merge them into one period or move an edge."
            )
    return tuple(out)


def _clock_text(ns: int) -> str:
    seconds, rest = divmod(ns, 10**9)
    text = f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}"
    if seconds % 60 or rest:
        text += f":{seconds % 60:02d}"
    return text + (f".{rest // 1000:06d}" if rest else "")


def _a_date(value: object, who: str, where: str) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise WrongTypeError(
            f"{who}: {where} must be a datetime.date, but it is {value!r}. Give a date, such "
            "as date(2024, 1, 2)."
        )
    return value


def _calendar(
    who: str,
    periods: object,
    time_zone: object,
    holidays: object,
    week_mask: object,
    special_days: object,
) -> _Calendar:
    schedules: list[tuple[tuple[int, int], ...]] = [()]

    def index(p: tuple[tuple[int, int], ...]) -> int:
        if p not in schedules:
            schedules.append(p)
        return schedules.index(p)

    if isinstance(periods, Mapping):
        if not periods:
            raise RefusedValueError(
                f"{who}: periods is an empty mapping, so no period is ever open. Give each "
                "start date its periods, such as {date(2024, 1, 2): [(time(9, 30), time(16, 0))]}."
            )
        regimes: list[tuple[date | None, int]] = sorted(
            (_a_date(d, who, "each key of periods"), index(_periods(p, who, f"periods[{d!r}]")))
            for d, p in periods.items()
        )
    else:
        regimes = [(None, index(_periods(periods, who, "periods")))]
    if not isinstance(time_zone, str):
        raise WrongTypeError(
            f"{who}: time_zone must be the name of a zone, but it is {time_zone!r}. Give an "
            'IANA name, such as "America/New_York", or "UTC".'
        )
    try:
        pl.Series([datetime(2000, 1, 1)]).dt.replace_time_zone(time_zone)
    except Exception:
        raise RefusedValueError(
            f"{who}: time_zone {time_zone!r} is not a zone Polars knows. Give an IANA name, "
            'such as "America/New_York", or "UTC".'
        ) from None
    if isinstance(holidays, (str, bytes)) or not isinstance(holidays, Iterable):
        raise WrongTypeError(
            f"{who}: holidays must be a sequence of dates, but it is {holidays!r}. Give a "
            "list of datetime.date."
        )
    days_off = tuple(sorted({_a_date(d, who, "each holiday") for d in holidays}))
    if isinstance(week_mask, (str, bytes)) or not isinstance(week_mask, Iterable):
        raise WrongTypeError(
            f"{who}: week_mask must be seven booleans, Monday first, but it is {week_mask!r}. "
            "Give a tuple such as (True, True, True, True, True, False, False)."
        )
    mask = tuple(week_mask)
    if len(mask) != 7 or not all(isinstance(b, bool) for b in mask) or not any(mask):
        raise RefusedValueError(
            f"{who}: week_mask must be seven booleans, Monday first, with at least one True, "
            f"but it is {week_mask!r}. Give a tuple such as (True, True, True, True, True, "
            "False, False)."
        )
    if special_days is None:
        special_days = {}
    if not isinstance(special_days, Mapping):
        raise WrongTypeError(
            f"{who}: special_days must be a mapping from a date to its periods, but it is "
            f"{special_days!r}. Give a dict such as {{date(2024, 7, 3): [(time(9, 30), "
            "time(13, 0))]}."
        )
    specials = sorted(
        (
            _a_date(d, who, "each key of special_days"),
            index(_periods(p, who, f"special_days[{d!r}]")),
        )
        for d, p in special_days.items()
    )
    both = sorted(set(days_off) & {d for d, _ in specials})
    if both:
        raise RefusedValueError(
            f"{who}: {both[0]!r} is both a holiday and a special day. Drop it from holidays "
            "to open its special periods, or from special_days to close it."
        )
    if len(schedules) == 1 or all(not schedules[k] for _, k in regimes + specials):
        raise RefusedValueError(
            f"{who}: no period is ever open, since every schedule is empty. Give at least one "
            "(start, end) pair."
        )
    cal = _Calendar(
        who=who,
        schedules=tuple(schedules),
        regimes=tuple(regimes),
        specials=tuple(specials),
        time_zone=time_zone,
        holidays=days_off,
        week_mask=mask,
    )
    _check_spill(cal)
    return cal


def _check_spill(cal: _Calendar) -> None:
    """Refuse a period past midnight that runs into the next day's first
    period where the schedule changes between the two days. Within one
    schedule, ``_periods`` refused it already."""
    edges: set[date] = {d for d, _ in cal.regimes if d is not None}
    for d, _ in cal.specials:
        edges |= {d, date.fromordinal(d.toordinal() + 1)}
    for day in sorted(edges):
        before = cal.schedules[cal.schedule_on(date.fromordinal(day.toordinal() - 1))]
        after = cal.schedules[cal.schedule_on(day)]
        spill = max((s + n - _DAY_NS for s, n in before), default=0)
        if after and spill > after[0][0]:
            raise RefusedValueError(
                f"{cal.who}: a period of {date.fromordinal(day.toordinal() - 1)!r} runs past "
                f"midnight to {_clock_text(spill)}, into the period of {day!r} that starts at "
                f"{_clock_text(after[0][0])}. Move the first period's end earlier, or the "
                "second period's start later."
            )


def _ts(ts: object, who: str) -> tuple[pl.Expr, str | None]:
    if isinstance(ts, str):
        return pl.col(ts), ts
    if isinstance(ts, pl.Expr):
        return ts, ts.meta.output_name(raise_if_undetermined=False)
    raise WrongTypeError(
        f"{who}: ts must be a column name or a Polars expression, but it is {ts!r}. Pass the "
        "timestamp column's name."
    )


def _lit(values: Sequence[int] | Sequence[date], dtype: pl.DataType) -> pl.Expr:
    return pl.lit(pl.Series(values, dtype=dtype))


class _Exprs:
    """The expressions both builders share, over a naive wall clock ``wall``
    in nanoseconds."""

    def __init__(self, cal: _Calendar, wall: pl.Expr) -> None:
        self.cal = cal
        self.wall_ns = wall.to_physical()
        self.day = wall.dt.date()
        self.day_ns = self.day.cast(pl.Int64) * _DAY_NS
        self.width = max(len(p) for p in cal.schedules)

    def bday(self, d: pl.Expr) -> pl.Expr:
        return d.dt.is_business_day(week_mask=self.cal.week_mask, holidays=self.cal.holidays)

    def regime(self, d: pl.Expr) -> pl.Expr:
        """The index of the regime in force on ``d``, -1 before the first."""
        starts = [s for s, _ in self.cal.regimes if s is not None]
        if not starts:
            return pl.lit(0, dtype=pl.Int64)
        found = _lit(starts, pl.Date()).search_sorted(d, side="right").cast(pl.Int64)
        return found - 1

    def schedule(self, d: pl.Expr) -> pl.Expr:
        """The schedule of day ``d``: a special day's, else the regime's on a
        business day, else 0, the closed day."""
        r = self.regime(d)
        sids = _lit([k for _, k in self.cal.regimes], pl.Int64())
        out = (
            pl.when((r >= 0) & self.bday(d))
            .then(sids.gather(r.clip(0)))
            .otherwise(pl.lit(0, dtype=pl.Int64))
        )
        if self.cal.specials:
            days = _lit([d for d, _ in self.cal.specials], pl.Date())
            at = days.search_sorted(d, side="left").clip(0, len(self.cal.specials) - 1)
            sids = _lit([k for _, k in self.cal.specials], pl.Int64())
            out = pl.when(days.gather(at) == d).then(sids.gather(at)).otherwise(out)
        return out

    def table(self, i: int, sid: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
        """The start and length of each schedule's period ``i`` (0 past its
        last), gathered by ``sid``."""
        rows = [p[i] if i < len(p) else (0, 0) for p in self.cal.schedules]
        starts = _lit([s for s, _ in rows], pl.Int64()).gather(sid)
        lengths = _lit([n for _, n in rows], pl.Int64()).gather(sid)
        return starts, lengths

    def offsets(self, sid: pl.Expr, day_ns: pl.Expr) -> list[tuple[pl.Expr, pl.Expr]]:
        """Each period's ``(wall - start, length)`` for the day at ``day_ns``."""
        out = []
        for i in range(self.width):
            start, length = self.table(i, sid)
            out.append((self.wall_ns - (day_ns + start), length))
        return out

    def before(self, d: pl.Expr) -> pl.Expr:
        """The wall-clock length of every period of the days before ``d``,
        from the zero of the count."""
        cal = self.cal
        starts = [s for s, _ in cal.regimes]
        lengths = [cal.length(k) for _, k in cal.regimes]
        mask, days_off = cal.week_mask, cal.holidays
        if starts[0] is None:
            anchors: list[date] = [_EPOCH]
            done = [0]
            r = pl.lit(0, dtype=pl.Int64)
        else:
            anchors = [s for s in starts if s is not None]
            done = [0]
            for a, b, n in zip(anchors, anchors[1:], lengths, strict=False):
                days = pl.select(pl.business_day_count(a, b, week_mask=mask, holidays=days_off))
                done.append(done[-1] + n * int(days.item()))
            r = self.regime(d)
        at = r.clip(0)
        count = pl.business_day_count(
            _lit(anchors, pl.Date()).gather(at), d, week_mask=mask, holidays=days_off
        ).cast(pl.Int64)
        total = _lit(done, pl.Int64()).gather(at) + _lit(lengths, pl.Int64()).gather(at) * count
        total = pl.when(r >= 0).then(total).otherwise(pl.lit(0, dtype=pl.Int64))
        if cal.specials:
            cum = [0]
            for day, k in cal.specials:
                reg = cal.regime_at(day)
                usual = cal.length(cal.regimes[reg][1]) if reg >= 0 else 0
                usual = usual if cal.is_business_day(day) else 0
                cum.append(cum[-1] + cal.length(k) - usual)
            special = _lit([s for s, _ in cal.specials], pl.Date())
            total = total + _lit(cum, pl.Int64()).gather(special.search_sorted(d, side="left"))
        return total

    def wall_count(self) -> pl.Expr:
        """``W``: the wall-clock length of the periods before the row's wall
        clock, in nanoseconds."""
        yesterday = (self.day.cast(pl.Int32) - 1).cast(pl.Date)
        day_sid, eve_sid = self.schedule(self.day), self.schedule(yesterday)
        out = self.before(self.day)
        for o, n in self.offsets(eve_sid, self.day_ns - _DAY_NS):
            out = out - n + o.clip(0, n)
        for o, n in self.offsets(day_sid, self.day_ns):
            out = out + o.clip(0, n)
        return out

    def inside(self, closed: str) -> pl.Expr:
        yesterday = (self.day.cast(pl.Int32) - 1).cast(pl.Date)
        pairs = self.offsets(self.schedule(yesterday), self.day_ns - _DAY_NS)
        pairs += self.offsets(self.schedule(self.day), self.day_ns)
        tests = []
        for o, n in pairs:
            lo = o >= 0 if closed in ("left", "both") else o > 0
            hi = o <= n if closed in ("right", "both") else o < n
            tests.append(lo & hi & (n > 0))
        return pl.when(self.wall_ns.is_null()).then(None).otherwise(pl.any_horizontal(tests))


def _wall(expr: pl.Expr, time_zone: str) -> pl.Expr:
    """The local wall clock of ``expr``, naive, in nanoseconds. A naive
    ``Datetime`` is read as UTC, as Polars' ``convert_time_zone`` reads it."""
    return expr.dt.cast_time_unit("ns").dt.convert_time_zone(time_zone).dt.replace_time_zone(None)


def _offsets(stamps: pl.Series, time_zone: str) -> pl.Series:
    local = stamps.cast(pl.Datetime("ns", "UTC")).dt.convert_time_zone(time_zone)
    return (local.dt.base_utc_offset() + local.dt.dst_offset()).dt.total_nanoseconds()


@functools.lru_cache(maxsize=64)
def _changes(time_zone: str) -> tuple[tuple[int, int, int], ...]:
    """Every change of ``time_zone``'s UTC offset Polars knows over a
    ``Datetime("ns")``'s span: ``(instant, offset before, offset after)`` in
    nanoseconds, the instant the first at the new offset. A scan every six
    hours finds each span holding a change, and a bisection finds its
    nanosecond; a span holding two is bisected again past the first."""
    grid = pl.int_range(_NS_FIRST, _NS_LAST, _SCAN_NS, eager=True, dtype=pl.Int64)
    off = _offsets(grid, time_zone)
    moved = (off != off.shift(1)).fill_null(False)
    todo = [
        (int(a), int(b), int(oa), int(ob))
        for a, b, oa, ob in zip(
            grid.shift(1).filter(moved),
            grid.filter(moved),
            off.shift(1).filter(moved),
            off.filter(moved),
            strict=True,
        )
    ]
    found: list[tuple[int, int, int]] = []
    while todo:
        lo = pl.Series([t[0] for t in todo], dtype=pl.Int64)
        hi = pl.Series([t[1] for t in todo], dtype=pl.Int64)
        before = pl.Series([t[2] for t in todo], dtype=pl.Int64)
        while bool(((hi - lo) > 1).any()):
            mid = lo + (hi - lo) // 2
            same = _offsets(mid, time_zone) == before
            lo = pl.select(pl.when(same).then(mid).otherwise(lo)).to_series()
            hi = pl.select(pl.when(same).then(hi).otherwise(mid)).to_series()
        after = _offsets(hi, time_zone)
        again = []
        for (_, end, oa, ob), tau, oc in zip(todo, hi, after, strict=True):
            found.append((int(tau), oa, int(oc)))
            if int(oc) != ob:
                again.append((int(tau), end, int(oc), ob))
        todo = again
    return tuple(sorted(found))


def _correction(cal: _Calendar) -> tuple[list[int], list[int]]:
    """The instants where ``K`` steps, and ``K`` after each, from 0 before
    the first: the zone's changes whose jump of the wall clock moves ``W``."""
    changes = _changes(cal.time_zone)
    if not changes:
        return [], []
    frame = pl.DataFrame(
        {
            "before": [tau + ob for tau, ob, _ in changes],
            "after": [tau + oa for tau, _, oa in changes],
        },
        schema={"before": pl.Int64, "after": pl.Int64},
    )
    walls = {c: pl.col(c).cast(pl.Datetime("ns")) for c in ("before", "after")}
    steps = frame.select(
        _Exprs(cal, walls["before"]).wall_count() - _Exprs(cal, walls["after"]).wall_count()
    ).to_series()
    instants, cum, total = [], [0], 0
    for (tau, _, _), step in zip(changes, steps, strict=True):
        if step:
            total += int(step)
            instants.append(tau)
            cum.append(total)
    return instants, cum


def active_time(
    ts: str | pl.Expr,
    periods: Sequence[tuple[time, time]] | Mapping[date, Sequence[tuple[time, time]]],
    *,
    time_zone: str,
    holidays: Iterable[date] = (),
    week_mask: Iterable[bool] = _WEEK_MASK,
    special_days: Mapping[date, Sequence[tuple[time, time]]] | None = None,
) -> pl.Expr:
    """Build a clock expression counting only time inside open daily periods.

    Use it as the ``clock`` of a spec or of
    :func:`rheon.polars.stream.with_windows` so decay and windows advance
    only during open hours (such as exchange sessions), compressing closed
    gaps to near zero. Pair it with :func:`in_periods` as the spec's
    ``weight`` so rows outside open periods emit predictions without
    learning. For seasonal time-of-day features, use
    :func:`~rheon.polars.ops.calendar_fourier`.

    .. rubric:: Parameters

    ``ts``
        Timestamp column name or ``pl.Expr`` of a ``Datetime`` column. Zoned
        columns are read at their instant; naive columns are read as UTC
        (matching Polars' ``convert_time_zone``). Must fall within the
        nanosecond ``Datetime`` range (years 1678 to 2261).
    ``periods``
        Sequence of local ``(start, end)`` ``datetime.time`` pairs open on
        each business day, or a mapping from effective start ``datetime.date``
        to its period sequence (closed before the first start date; empty
        sequence closes covered dates). A period with ``end <= start`` wraps
        past midnight into the next day and belongs to its start date.
        Periods may touch but not overlap.
    ``time_zone``
        IANA time zone name used to interpret ``periods`` (such as
        ``"America/New_York"`` or ``"UTC"``). Required.
    ``holidays``
        Dates closed even when enabled in ``week_mask``, as in Polars'
        ``business_day_count``.
    ``week_mask``
        Seven booleans, Monday first, marking open days of the week (default
        Monday through Friday).
    ``special_days``
        Optional mapping from ``datetime.date`` to custom periods overriding
        the regular schedule and ``week_mask`` for that date (empty sequence
        closes the date; may not overlap ``holidays``).

    .. rubric:: Returns

    A ``pl.Expr`` of ``Duration("ns")`` named after ``ts`` (or
    ``"active_time"`` when unnamed), null where ``ts`` is null. Depends only
    on the row's own timestamp, streaming identically under any chunking.
    Only differences matter; ``half_life``, ``window_size``, and ``gap_cap``
    on this clock measure open time (``"5h"`` means five open hours).

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid types for ``ts``, ``periods``, dates (``datetime`` is refused
        where ``date`` is required), ``time_zone``, ``holidays``,
        ``week_mask``, or ``special_days``.
    ``ValueError``, :class:`~rheon.RefusedValueError`
        Overlapping periods (including across midnight schedule changes),
        zone-aware ``datetime.time`` values, all-empty schedules, unknown
        ``time_zone``, invalid ``week_mask``, or a date in both ``holidays``
        and ``special_days``; at query execution, non-``Datetime`` or
        out-of-range ``ts``.

    .. rubric:: Examples

    .. code-block:: python

        from datetime import datetime, time

        import polars as pl
        from rheon import polars as rp

        hours = {"periods": [(time(9, 30), time(16))], "time_zone": "America/New_York"}
        rows = pl.DataFrame(
            {"ts": [datetime(2024, 1, 8, 15), datetime(2024, 1, 8, 16, 30),
                    datetime(2024, 1, 9, 9), datetime(2024, 1, 9, 10)]}
        ).with_columns(pl.col("ts").dt.replace_time_zone("America/New_York"))
        out = rows.select(
            step=rp.ops.active_time("ts", **hours).diff().dt.total_seconds(fractional=True),
            learn=rp.ops.in_periods("ts", **hours),
        )
        print(out["step"].to_list())   # an hour open, a night, half an hour open
        print(out["learn"].to_list())

    .. code-block:: text

        [None, 3600.0054, 0.0594, 1800.0036]
        [True, False, False, True]

    .. rubric:: See also

    - :func:`in_periods`, boolean indicator for rows inside open periods.
    - :func:`rheon.polars.stream.with_windows`, window runs using this clock.

    .. rubric:: Notes

    Computes ``clock(t) = |{u <= t : wall(u) inside a period}| + floor(t / 1 ms) ns``
    in exact integer nanoseconds from a fixed origin, adjusting continuously
    across DST offset transitions so open intervals measure true elapsed
    time (for example, 01:00–04:00 counts two hours on spring-forward days
    and four hours on fall-back days).

    The 1 ns per real millisecond tie-break prevents rows during closed
    hours from collapsing onto one identical clock stamp (which would cause
    window operators to pool an entire overnight gap into one instant). Its
    effect on model decay is tiny: 79 ms over a 22-hour closed gap changes
    ``weight_sum`` by at most 1.4e-5 and predictions by at most 4.6e-6 on a
    5-hour half-life ``ewridge``. Rows within the same closed real
    millisecond still share one clock value.
    """
    who = "rp.ops.active_time"
    expr, name = _ts(ts, who)
    cal = _calendar(who, periods, time_zone, holidays, week_mask, special_days)
    utc_ns = expr.dt.cast_time_unit("ns").to_physical()
    out = _Exprs(cal, _wall(expr, cal.time_zone)).wall_count()
    instants, cum = _correction(cal)
    if instants:
        at = _lit(instants, pl.Int64()).search_sorted(utc_ns, side="right")
        out = out + _lit(cum, pl.Int64()).gather(at)
    out = (out + utc_ns.floordiv(_MS_NS)).cast(pl.Duration("ns"))
    return out.alias(name) if name is not None else out.alias("active_time")


def in_periods(
    ts: str | pl.Expr,
    periods: Sequence[tuple[time, time]] | Mapping[date, Sequence[tuple[time, time]]],
    *,
    time_zone: str,
    holidays: Iterable[date] = (),
    week_mask: Iterable[bool] = _WEEK_MASK,
    special_days: Mapping[date, Sequence[tuple[time, time]]] | None = None,
    closed: Literal["right", "left", "both", "none"] = "right",
) -> pl.Expr:
    """Test whether each row's local timestamp falls inside an open daily period.

    Use it as a spec's ``weight`` beside :func:`active_time` as its ``clock``
    so rows outside open sessions emit predictions without learning, or in
    ``pl.when`` to mask inputs to window operators. For the elapsed open-time
    clock itself, use :func:`active_time`.

    .. rubric:: Parameters

    ``ts``, ``periods``, ``time_zone``, ``holidays``, ``week_mask``, ``special_days``
        As in :func:`active_time`.
    ``closed``
        Which period boundaries count as inside, matching Polars'
        ``is_between``: ``"right"`` (default, ``(start, end]``, so rows at the
        open do not learn and rows at the close do), ``"left"``
        (``[start, end)``), ``"both"``, or ``"none"``.

    .. rubric:: Returns

    A ``pl.Expr`` of ``Boolean`` named after ``ts`` (or ``"in_periods"`` when
    unnamed), null where ``ts`` is null. Spec ``weight`` reads ``Boolean`` as
    ``1`` and ``0`` without casting. Depends only on the row's own timestamp
    and streams identically under any chunking.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        As in :func:`active_time`.
    ``ValueError``, :class:`~rheon.RefusedValueError`
        As in :func:`active_time`, plus an invalid ``closed`` value.

    .. rubric:: Examples

    .. code-block:: python

        from datetime import datetime, time

        import polars as pl
        from rheon import polars as rp

        lunch = [(time(9, 30), time(12)), (time(13), time(16))]
        rows = pl.DataFrame(
            {"ts": [datetime(2024, 1, 8, h, m) for h, m in ((9, 30), (12, 0), (12, 30), (13, 1))]}
        )
        out = rows.select(rp.ops.in_periods("ts", lunch, time_zone="UTC"))
        print(out["ts"].to_list())   # the open is out, the close is in

    .. code-block:: text

        [False, True, False, True]

    .. rubric:: See also

    - :func:`active_time`, clock counting elapsed open time over the same
      schedule.
    - Polars' ``dt.is_business_day``, whole-day business-day indicator.

    .. rubric:: Notes

    Checks local wall-clock readings in ``time_zone`` against the day's
    periods and any period of the previous day wrapping past midnight. On
    fall-back DST transitions, periods spanning the repeated hour match both
    passes; on spring-forward transitions, edges inside the skipped hour fall
    at the jump instant.
    """
    who = "rp.ops.in_periods"
    expr, name = _ts(ts, who)
    if closed not in _CLOSED:
        raise RefusedValueError(
            f"{who}: closed must be one of {', '.join(map(repr, _CLOSED))}, but it is "
            f'{closed!r}. Give "right" to learn on (start, end], or another edge.'
        )
    cal = _calendar(who, periods, time_zone, holidays, week_mask, special_days)
    out = _Exprs(cal, _wall(expr, cal.time_zone)).inside(closed)
    return out.alias(name) if name is not None else out.alias("in_periods")
