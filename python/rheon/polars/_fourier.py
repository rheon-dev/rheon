"""Fourier seasonality terms of a clock column, as plain Polars expressions.

Two builders, each returning a list of ``pl.Expr``, one per term, that need
no state and no window: a row's terms are a function of its own clock
alone, so they stream in any query and are the same however the rows are
chunked.

``fourier(clock, period=P, harmonics=K)``
    For a clock ``t`` in integer units (nanoseconds of a ``Datetime``'s or a
    ``Date``'s wall clock, or the integer itself), an origin ``t0`` and a
    period ``P`` in the same units::

        b   = (t - t0) mod P          a floor mod, in [0, P)
        r_i = (i b) mod P             exact in Int64, since P K < 2**63
        u_i = f64(r_i) / f64(P)
        sin(2 pi u_i), cos(2 pi u_i)  i = 1 .. K

    The angle stays inside ``[0, 2 pi)`` however long the stream, so its
    rounding does not grow with the clock. A phase held in a double, such
    as epoch seconds over the period, loses 1e-6 rad at a one-second period
    from the first row of today's clock.

``calendar_fourier(clock, every=F, harmonics=K)``
    The share of the calendar hour, day, week (Monday to Sunday), month,
    quarter or year that has elapsed at ``t``::

        s = t truncated to F,  e = s + F
        x = 2 pi (f64(t - s) / f64(e - s))     in the column's own unit
        sin(i x), cos(i x)                      i = 1 .. K

The definitions are statsmodels' ``Fourier`` and ``CalendarFourier``
(``statsmodels.tsa.deterministic``), the second to the bit. The names follow
Polars': ``every`` is the calendar unit, as in ``dt.truncate(every)``, and
``harmonics`` the number of sine and cosine pairs, as in
``rp.ops.ewm_profile``.

A zoned ``Datetime`` is read on its wall clock in its own zone, so a daily
term peaks at the same local hour in summer and winter.
"""

from __future__ import annotations

import numbers
from datetime import date, datetime, timedelta
from typing import Any

import polars as pl
import polars.selectors as cs

from rheon._duration import duration_text
from rheon._errors import WrongTypeError
from rheon._rheon import format_duration, parse_duration

#: ``2 * math.pi`` as a double, the factor statsmodels multiplies by.
TWO_PI = 6.283185307179586

#: Nanoseconds in a week, and from the epoch (a Thursday) to Monday 1970-01-05.
_WEEK_NS = 7 * 86_400 * 10**9
_MONDAY_NS = 4 * 86_400 * 10**9

#: The calendar units ``calendar_fourier`` takes, each as Polars writes it.
_CALENDAR = ("1h", "1d", "1w", "1mo", "1q", "1y")


def _refusal(clock: str, accepted: Any, message: str, dtype: pl.DataType) -> pl.Expr:
    """An arm that selects the clock only when its dtype is not ``accepted``,
    and then raises ``message`` when the query runs. An expression cannot see
    its column's dtype when it is built; a selector resolves against the
    schema, so for an accepted clock this arm selects nothing and leaves no
    Python function in the plan."""

    def refuse(_: pl.Series) -> pl.Series:
        raise ValueError(message)

    return (cs.by_name(clock) & ~accepted).as_expr().map_batches(refuse, return_dtype=dtype)


def _wall(clock: str, keep_unit: bool, who: str, refusal: str) -> pl.Expr:
    """A temporal clock column on its wall clock: a ``Date`` as a
    ``Datetime`` at midnight (in milliseconds, or nanoseconds), a naive
    ``Datetime`` as is, a zoned one with its zone dropped after reading the
    local time. Each arm selects the column only when its dtype matches, so
    exactly one arm is non-empty; a column of no temporal type selects the
    refusal's arm, which raises ``refusal`` when the query runs.

    A ``Date`` is read as its midnight, not as days: an hour added to a date
    is the same date, so the share of the hour would be ``0 / 0``, where the
    midnight it stands for is at share 0, as statsmodels reads it."""
    col = cs.by_name(clock)
    date_arm = (col & cs.date()).as_expr().cast(pl.Datetime("ms"))
    datetime_arm = (col & cs.datetime()).as_expr().dt.replace_time_zone(None)
    if not keep_unit:
        date_arm = date_arm.dt.cast_time_unit("ns")
        datetime_arm = datetime_arm.dt.cast_time_unit("ns")
    refused = _refusal(clock, cs.date() | cs.datetime(), f"{who}: {refusal}", pl.Datetime("ns"))
    return pl.max_horizontal(date_arm, datetime_arm, refused)


def _check_harmonics(harmonics: object, who: str) -> int:
    if isinstance(harmonics, bool) or not isinstance(harmonics, numbers.Integral):
        raise WrongTypeError(
            f"{who}: harmonics must be an int, but it is {harmonics!r}. Give the number of sine "
            "and cosine pairs."
        )
    if harmonics < 1:
        raise ValueError(
            f"{who}: harmonics must be at least 1, but it is {harmonics}. Give 1 or more."
        )
    return int(harmonics)


def _check_prefix(prefix: object, default: str, who: str) -> str:
    """The stem of the terms' names: ``prefix``, or ``default`` for
    ``None``."""
    if prefix is None:
        return default
    if not isinstance(prefix, str):
        raise WrongTypeError(
            f"{who}: prefix must be a str or None, but it is {prefix!r}. Pass a string prefix, "
            "or leave prefix as None."
        )
    if not prefix:
        raise ValueError(
            f"{who}: prefix must be a non-empty string, but it is ''. Pass a non-empty prefix, "
            "or leave prefix as None."
        )
    return prefix


def _origin_ns(origin: object, who: str) -> int:
    """An origin of a temporal clock in nanoseconds of the naive wall clock."""
    if isinstance(origin, datetime):
        if origin.tzinfo is not None:
            raise ValueError(
                f"{who}: origin {origin!r} carries a time zone, but the terms read a zoned "
                "clock on its wall clock. Give origin as a naive datetime of that wall clock."
            )
        delta = origin - datetime(1970, 1, 1)
    elif isinstance(origin, date):
        delta = datetime(origin.year, origin.month, origin.day) - datetime(1970, 1, 1)
    else:
        raise WrongTypeError(
            f"{who}: the period is a duration, so origin must be a date or a datetime, "
            f"but it is {origin!r}. Give origin as a date or a naive datetime."
        )
    return (delta.days * 86_400 + delta.seconds) * 10**9 + delta.microseconds * 1_000


def fourier(
    clock: str,
    *,
    period: int | timedelta | str | pl.Expr,
    harmonics: int,
    origin: int | date | datetime | None = None,
    prefix: str | None = None,
) -> list[pl.Expr]:
    """Build sine and cosine Fourier expressions for a fixed period.

    Use them as stateless seasonal features for regression models on periodic
    series such as intraday or weekly cycles. For variable-length calendar
    periods (months, quarters, years), use :func:`calendar_fourier`; for a
    nonparametric seasonal profile learned online, use
    :func:`~rheon.polars.ops.ewm_profile`. Each term reads only the row's own
    clock, streaming identically under any chunking.

    .. rubric:: Parameters

    ``clock``
        Clock column name: a ``Datetime`` or ``Date`` column (read on its
        local wall clock in nanoseconds), or an integer column (read in its
        own units).
    ``period``
        Fixed cycle length: a duration (such as ``"1d"``, ``"1w"``,
        ``"90m"``, or a ``timedelta``) on a temporal clock, or a positive
        integer on an integer clock. Calendar units (``"1mo"``, ``"1q"``,
        ``"1y"``) are refused; use :func:`calendar_fourier` instead.
    ``harmonics``
        Number of sine/cosine pairs (integer >= 1), emitting
        ``2 * harmonics`` expressions.
    ``origin``
        Phase-zero reference: ``None`` (default) uses 0 on integer clocks,
        1970-01-01 on temporal clocks, or Monday 1970-01-05 when ``period``
        is a whole number of weeks. Pass a naive ``date`` / ``datetime`` on
        temporal clocks or an ``int`` on integer clocks.
    ``prefix``
        Output name stem (defaults to ``clock``).

    .. rubric:: Returns

    A list of ``pl.Expr`` named ``{prefix}_sin{i}_{period}`` and
    ``{prefix}_cos{i}_{period}`` in order ``sin1, cos1, sin2, ...``. Text
    periods keep their spelling (``"1w"``); ``timedelta`` values use canonical
    duration text. Null clocks yield null terms.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid types for ``clock``, ``period``, ``harmonics``, ``origin``,
        or ``prefix``.
    ``ValueError``
        ``harmonics < 1``, non-positive or calendar ``period``,
        ``period * harmonics >= 2**63``, zone-aware ``origin``, or empty
        ``prefix``; at query execution, float clock or clock/period mismatch.

    .. rubric:: Examples

    .. code-block:: python

        from datetime import datetime

        import polars as pl
        from rheon import polars as rp

        rows = pl.DataFrame({"t": [datetime(2026, 1, 1, h) for h in (0, 6, 12, 18)]})
        out = rows.with_columns(rp.ops.fourier("t", period="1d", harmonics=1))
        print(out["t_sin1_1d"].round(3).to_list())

    .. code-block:: text

        [0.0, 1.0, 0.0, -1.0]

    .. rubric:: See also

    - :func:`calendar_fourier`, Fourier terms over calendar hours, days,
      weeks, months, quarters, or years.
    - :func:`~rheon.polars.ops.ewm_profile`, online learned seasonal profile.

    .. rubric:: Notes

    Computes ``r_i = (i * (t - t0)) mod P`` in exact ``Int64`` before taking
    ``sin(2 * pi * r_i / P)`` and ``cos(2 * pi * r_i / P)``, keeping phase
    angles inside ``[0, 2 * pi)`` without epoch-magnitude drift. Matches
    statsmodels' ``Fourier`` to the bit on the first period while avoiding
    multi-period floating-point drift. Zoned ``Datetime`` clocks use local
    wall time so daily peaks stay aligned across DST changes.
    """
    who = "rp.ops.fourier"
    if not isinstance(clock, str):
        raise WrongTypeError(
            f"{who}: clock must be a column name, but it is {clock!r}. Pass the name as a str."
        )
    order = _check_harmonics(harmonics, who)
    stem = _check_prefix(prefix, clock, who)
    if isinstance(period, (bool, float)):
        raise WrongTypeError(
            f"{who}: period must be an int on an integer clock or a duration on a temporal "
            f'one, but it is {period!r}. Give an int, or a duration such as "1d".'
        )
    if isinstance(period, numbers.Integral):
        p = int(period)
        label = str(p)
        t0 = 0 if origin is None else origin
        if isinstance(t0, bool) or not isinstance(t0, numbers.Integral):
            raise WrongTypeError(
                f"{who}: the period is an int, so origin must be an int of the clock's units, "
                f"but it is {origin!r}. Give origin as an int."
            )
        t0 = int(t0)
        refused = _refusal(
            clock,
            cs.integer(),
            f"{who}: clock {clock!r} is not an integer column, but the period is an int. A "
            "float clock has no exact reduction, so cast it to integer units first; give a "
            "temporal clock a duration period.",
            pl.Int64(),
        )
        t: pl.Expr | None = None  # built below, once the period is known to be above 0
    else:
        try:
            text = duration_text(period, who, "period")
            p = parse_duration(text)
        except ValueError as e:
            if isinstance(period, str) and period.endswith(("mo", "q", "y")):
                raise ValueError(
                    f"{who}: period {period!r} is a calendar unit, whose length varies. "
                    "Use calendar_fourier for it."
                ) from None
            if str(e).startswith(who):
                raise
            reason = str(e).rstrip(".")
            raise ValueError(
                f'{who}: period {reason}. Give a fixed duration such as "1d".'
            ) from None
        # The period as it was written, when it is text: a reader selects
        # the column they wrote ("1w"), not the canonical "7d".
        label = period if isinstance(period, str) else format_duration(p)
        t0 = (_MONDAY_NS if p % _WEEK_NS == 0 else 0) if origin is None else _origin_ns(origin, who)
        t = _wall(
            clock,
            keep_unit=False,
            who=who,
            refusal=f"clock {clock!r} is not a Date or Datetime column, but the period is a "
            "duration. Use a temporal clock, or an integer clock with an int period.",
        ).dt.epoch("ns")
    if p <= 0:
        raise ValueError(
            f"{who}: period must be above 0, but it is {label}. Give a positive period."
        )
    if p * order >= 2**63:
        raise ValueError(
            f"{who}: period {label} times harmonics {order} must stay below 2**63 so the "
            "reduction is exact in Int64. Lower harmonics."
        )
    if t is None:
        # A `UInt64` clock past `2**63` has no `Int64` value, but its residue
        # does: reduced modulo the period first (exact, the period being
        # below `2**63`), it reads as every other clock does, and `t % p`
        # below is the same residue again.
        signed = (cs.by_name(clock) & cs.integer() - cs.by_dtype(pl.UInt64)).as_expr()
        unsigned = (cs.by_name(clock) & cs.by_dtype(pl.UInt64)).as_expr() % pl.lit(
            p, dtype=pl.UInt64
        )
        t = pl.max_horizontal(signed.cast(pl.Int64), unsigned.cast(pl.Int64), refused)
    # (t - t0) mod P, without forming t - t0, which may overflow Int64.
    base = ((t % p) - (t0 % p)) % p
    out: list[pl.Expr] = []
    for i in range(1, order + 1):
        r = ((base * i) % p).cast(pl.Float64)
        # Divided by P as a column: Polars divides a column by a scalar as a
        # product with its reciprocal, which is not the correctly rounded
        # quotient (5 of 24 hours in a day differ by an ulp, Polars 2.1.0),
        # while a column by a column is IEEE division. `r * 0.0` is 0 for
        # every finite r, and null where r is.
        x = r / (r * 0.0 + float(p)) * TWO_PI
        out.append(x.sin().alias(f"{stem}_sin{i}_{label}"))
        out.append(x.cos().alias(f"{stem}_cos{i}_{label}"))
    return out


def calendar_fourier(
    clock: str, *, every: str, harmonics: int, prefix: str | None = None
) -> list[pl.Expr]:
    """Build sine and cosine Fourier expressions over a calendar period.

    Use them where seasonality follows variable-length calendar spans such as
    day of month or day of year. For fixed-duration or integer periods, use
    :func:`fourier`. Each term reads only the row's own clock, requiring no
    state and streaming identically under any chunking.

    .. rubric:: Parameters

    ``clock``
        Clock column name: a ``Datetime`` or ``Date`` column. Zoned
        ``Datetime`` columns use local wall time; ``Date`` columns read as
        midnight.
    ``every``
        Calendar unit matching Polars' ``dt.truncate``: ``"1h"``, ``"1d"``,
        ``"1w"`` (Monday to Sunday), ``"1mo"``, ``"1q"``, or ``"1y"``.
    ``harmonics``
        Number of sine/cosine pairs (integer >= 1), emitting
        ``2 * harmonics`` expressions.
    ``prefix``
        Output name stem (defaults to ``{clock}_cal``).

    .. rubric:: Returns

    A list of ``pl.Expr`` named ``{prefix}_sin{i}_{every}`` and
    ``{prefix}_cos{i}_{every}`` in order ``sin1, cos1, sin2, ...``.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        ``clock`` is not a column name, ``harmonics`` is not an integer, or
        ``prefix`` is neither a ``str`` nor ``None``.
    ``ValueError``
        ``harmonics < 1``, ``every`` is not one of the six calendar units, or
        ``prefix`` is empty; at query execution, ``clock`` is not a ``Date``
        or ``Datetime`` column.

    .. rubric:: Examples

    .. code-block:: python

        from datetime import date

        import polars as pl
        from rheon import polars as rp

        days = pl.DataFrame({"t": [date(2026, 1, 1), date(2026, 1, 16), date(2026, 2, 1)]})
        out = days.select(rp.ops.calendar_fourier("t", every="1mo", harmonics=1))
        print(out["t_cal_cos1_1mo"].round(3).to_list())

    .. code-block:: text

        [1.0, -0.995, 1.0]

    .. rubric:: See also

    - :func:`fourier`, Fourier terms of a fixed period.

    .. rubric:: Notes

    Computes ``x = 2 * pi * (t - s) / (e - s)`` where ``s = t.dt.truncate(every)``
    and ``e = s.dt.offset_by(every)`` in the column's own time unit, then
    emits ``sin(i * x)`` and ``cos(i * x)`` for ``i = 1..harmonics``,
    matching statsmodels' ``CalendarFourier(freq, order).in_sample`` to the
    bit.
    """
    who = "rp.ops.calendar_fourier"
    if not isinstance(clock, str):
        raise WrongTypeError(
            f"{who}: clock must be a column name, but it is {clock!r}. Pass the name as a str."
        )
    order = _check_harmonics(harmonics, who)
    stem = _check_prefix(prefix, f"{clock}_cal", who)
    if every not in _CALENDAR:
        raise ValueError(
            f"{who}: every must be one of {', '.join(_CALENDAR)}, but it is {every!r}. "
            "For a fixed span of several units, use rp.ops.fourier's period."
        )
    t = _wall(
        clock,
        keep_unit=True,
        who=who,
        refusal=f"clock {clock!r} is not a Date or Datetime column, but the terms read the "
        "calendar, which only a temporal clock has. Use a Date or Datetime clock.",
    )
    start = t.dt.truncate(every)
    gap = start.dt.offset_by(every) - start
    ratio = (t - start).to_physical().cast(pl.Float64) / gap.to_physical().cast(pl.Float64)
    x = ratio * TWO_PI
    out: list[pl.Expr] = []
    for i in range(1, order + 1):
        xi = x * float(i)
        out.append(xi.sin().alias(f"{stem}_sin{i}_{every}"))
        out.append(xi.cos().alias(f"{stem}_cos{i}_{every}"))
    return out
