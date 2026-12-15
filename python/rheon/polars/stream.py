"""Streaming transforms of a query before or beside a bank.

Each function takes a ``LazyFrame`` or ``DataFrame`` and returns the same kind,
holding bounded state in memory rather than the full stream. They share three
conventions:

- **Frame first, same kind back.** Chain any transform with Polars ``pipe``,
  such as ``lf.pipe(rp.stream.embargo, clock="t", delay=5.0)``.
- **Spec clock semantics.** ``clock`` and ``group`` read columns the same way a
  spec does, and clock intervals take a duration on a temporal clock.
  ``session_gap`` is the one difference (see :func:`with_windows`). Only
  :func:`with_windows` allows omitting ``clock`` (counting one unit per row).
- **Resumable state and atomic checkpoints.** Stateful transforms accept
  ``load_state``, ``save_state``, and ``chunk_size``. :func:`embargo` is a
  plain Polars query with no state to save. :func:`save_checkpoint` writes the
  states of multiple stages (including a :class:`~rheon.polars.ModelBank`) into
  one atomic file, and :func:`load_checkpoint` reads each stage back.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Function
     - What it does
   * - :func:`embargo`
     - Doubles a stream for a target known ``delay`` after its row: each row
       appears once as a zero-weight predict row at ``clock`` and once as a
       learn row at ``clock + delay``, merged back into clock order.
   * - :func:`with_windows`
     - Evaluates formulas over the streaming operators of
       :mod:`rheon.polars.ops` (trailing and forward windows, profiles,
       seasonal filters, cross-group transforms, and row operators) in one
       pass, emitting each row once every window over it closes.
   * - :func:`merge`
     - Merges multiple clock-ordered streams into one clock-ordered stream,
       tagging every row with its source and optionally carrying columns
       forward with their age.
   * - :func:`refresh_time`
     - Aligns asynchronously ticking series onto a common Barndorff-Nielsen,
       Hansen, Lunde, and Shephard refresh-time grid.
   * - :func:`bars`
     - Aggregates a stream into tick, volume, dollar, or imbalance bars that
       close when an exact running count, sum, or signed sum reaches a
       threshold.
   * - :func:`save_checkpoint`, :func:`load_checkpoint`
     - Atomically save and reload multiple pipeline stages (stream operators
       and banks) in a single checkpoint file.

:func:`embargo` merges two sorted copies of its input with Polars
``merge_sorted``; :func:`with_windows`, :func:`merge`, :func:`refresh_time`,
and :func:`bars` run as chunked Rust operators exposed through a lazy source.
"""

from __future__ import annotations

import json
import math
import numbers
import os
import warnings
from collections.abc import Iterator, Mapping, Sequence
from datetime import timedelta
from typing import Any, Literal, overload

import polars as pl
from polars.io.plugins import register_io_source

from rheon import _rheon as _native
from rheon._duration import Duration, duration_text
from rheon._errors import RefusedValueError, WrongTypeError
from rheon._rheon import parse_duration
from rheon._spec import _RENAMED, _RENAMED_KEYWORDS, _renamed_keywords
from rheon._warnings import ReadinessWarning, RheonWarning, _user_stacklevel
from rheon.polars import _formula
from rheon.polars._bank import ModelBank, _refuse_uint128
from rheon.polars._clock import clock_nanoseconds
from rheon.polars._errors import ColumnNotFoundError
from rheon.polars._frame import (
    ConsumedSourceWarning,
    State,
    _and_list,
    _check_chunk_size,
    _explain_named,
    _in_morsels,
    _is_python_scan,
    _plan_text,
    _read_state,
    _save_path,
    _source_started,
    _sources_ran_since,
    _warn_if_order_unspecified,
)

__all__ = [
    "ROLE",
    "bars",
    "embargo",
    "load_checkpoint",
    "merge",
    "refresh_time",
    "save_checkpoint",
    "with_windows",
]

#: Column :func:`embargo` adds to say which copy of a row this is.
ROLE = "_online_role"

#: The integer dtypes a clock may have: every one an ``Int64`` holds, or a
#: ``UInt64`` refused by row past it. A wider one is refused by name.
_INTEGER_CLOCKS = (
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
)


#: The largest magnitude a bank reads as a value: past it a feature, target
#: or weight is missing, as a null is (``rheon_core::INPUT_BOUND``).
_INPUT_BOUND = 1e100


def _landing_after(clock: pl.Expr, later: pl.Expr, name: str, delay: float) -> pl.Expr:
    """``later``, refused when the plan runs on a row where it is not a finite
    number above ``clock``: a learn copy there would be merged at or before
    its own row's prediction.

    Polars has no expression that raises, so the refusal is a strict cast of
    the message to a number, made only on such a row: the cast fails there,
    with the message among the values it names, and nowhere else.
    """
    lands_at_or_before = (~later.is_finite() | (later <= clock)).fill_null(False)
    msg = (
        f"rp.stream.embargo: on clock column {name!r}, a row's clock plus delay {delay!r} is not "
        "a finite number above the clock. Where a float has too few digits for the delay, as "
        "epoch nanoseconds in a Float64 do, the sum rounds back to the clock, and the row's "
        "lesson would come before its own prediction; a sum past the largest float, or a clock "
        "that is not finite, has no place after the row. Subtract an origin from the clock, so "
        "that its values are small, or give the clock as a Datetime or an integer."
    )
    refused = pl.when(lands_at_or_before).then(pl.lit(msg)).cast(pl.Float64, strict=True)
    return pl.when(lands_at_or_before.not_()).then(later).otherwise(refused)


@overload
def embargo(
    lf: pl.LazyFrame,
    *,
    clock: str,
    delay: float | Duration,
    weight: str | None = None,
    role: str = ROLE,
) -> pl.LazyFrame: ...


@overload
def embargo(
    lf: pl.DataFrame,
    *,
    clock: str,
    delay: float | Duration,
    weight: str | None = None,
    role: str = ROLE,
) -> pl.DataFrame: ...


def embargo(
    lf: pl.LazyFrame | pl.DataFrame,
    *,
    clock: str,
    delay: float | Duration,
    weight: str | None = None,
    role: str = ROLE,
) -> pl.LazyFrame | pl.DataFrame:
    """Double a stream so each row's target is learned ``delay`` after its row.

    Use it when a forward target becomes known ``delay`` clock units after its
    row and you want the delayed schedule materialized in the frame—for
    inspection, for a model without native ``embargo``, or as an independent
    check of a spec's own ``embargo``. Otherwise pass ``embargo=delay`` on the
    spec (which avoids doubling the stream) or ``label_clock`` when each row's
    target arrives at its own time (see Notes).

    .. rubric:: Parameters

    ``lf``
        The input ``LazyFrame`` or ``DataFrame``, already sorted in global
        ``clock`` order across all rows (not only within groups). Because the
        two copies are merged on ``clock`` alone, sort first with
        ``lf.sort(clock, maintain_order=True)`` or embargo each group
        separately.
    ``clock``
        Name of the numeric, ``Datetime``, ``Date``, or ``Duration`` clock
        column.
    ``delay``
        Finite positive delay from predicting a row to learning it: a number in
        clock units on a numeric clock, or a duration
        (``pl.duration(minutes=5)``, ``timedelta``, or ``"5m"``) on a temporal
        clock. A duration must be a whole multiple of the column's step (e.g.,
        whole days on ``Date``). Whole numeric delays preserve integer clock
        dtypes; on ``Float32`` clocks, addition runs in ``Float64`` and both
        copies return ``Float64`` to prevent precision collapse.
    ``weight``
        Optional numeric weight column carried onto learn rows and set to
        ``0.0`` on predict rows (preserving unusable weights—null, NaN,
        infinite, above ``1e100``, or negative—on predict rows too so a bank
        skips or refuses them identically). Cast to ``Float64``. Default
        ``None`` adds ``role + "_weight"`` (``1.0`` on learn rows, ``0.0`` on
        predict rows) for passing to a spec's ``weight=``.
    ``role``
        Name of the added column distinguishing ``"predict"`` and ``"learn"``
        rows. Default ``"_online_role"`` (:data:`ROLE`).

    .. rubric:: Returns

    The same frame type as ``lf``, containing every row twice in clock order:

    .. list-table::
       :header-rows: 1
       :widths: 22 24 54

       * - Row copy
         - Clock value
         - Weight and contents
       * - Predict row
         - ``clock``
         - Weight set to ``0.0`` (unless unusable, as noted under ``weight``),
           so the model predicts without learning.
       * - Learn row
         - ``clock + delay``
         - Original features, target, and weight (``1.0`` when ``weight`` is
           omitted).

    Output columns are the input columns, the added weight column (when
    ``weight`` is ``None``), and ``role``. At equal clock timestamps, learn
    rows precede predict rows—matching a spec's native ``embargo`` release
    order. Filter predictions with ``out.filter(pl.col(role) == "predict")``.

    .. rubric:: Raises

    :class:`~rheon.ColumnNotFoundError`
        ``clock`` or ``weight`` is missing from ``lf``.
    :class:`~rheon.WrongTypeError`
        ``clock`` is neither numeric nor temporal, is ``Int128``, or is
        ``Time``; or ``delay`` is not a real number on a numeric clock.
    ``ValueError``
        ``delay`` is non-positive, non-finite, wrong kind for the clock,
        fractional on an integer clock, or not a whole multiple of a temporal
        clock's step; or ``role`` (or ``role + "_weight"``) collides with an
        existing column.
    ``TypeError``
        ``delay`` is an expression that references columns or does not evaluate
        to a single duration.
    ``polars.exceptions.InvalidOperationError``
        At query execution time, if ``clock + delay`` overflows an integer
        clock or rounds back to ``clock`` / overflows on a float clock (for
        instance epoch nanoseconds in ``Float64``). Subtract an origin or use
        ``Datetime`` or an integer clock.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0]})
        doubled = rp.stream.embargo(rows, clock="t", delay=1.0)   # adds a weight and a role column
        for row in doubled.rows():                                # (t, weight, role)
            print(row)

    .. code-block:: text

        (0.0, 0.0, 'predict')
        (1.0, 1.0, 'learn')
        (1.0, 0.0, 'predict')
        (2.0, 1.0, 'learn')
        (2.0, 0.0, 'predict')
        (3.0, 1.0, 'learn')

    A bank fed the doubled stream learns each row's target 5 rows late, and the
    predict rows carry its predictions. This code reads ``lf`` from
    `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        doubled = rp.stream.embargo(lf, clock="t", delay=5.0)
        scored = doubled.rheon.fit_predict(
            [rp.spec.ewridge("m", targets=["y"], features=["x0"], clock="t", gap_cap=10.0,
                             half_life=50.0, weight="_online_role_weight")]
        ).filter(pl.col("_online_role") == "predict").collect()
        pred = scored["m"].struct.field("pred_y")
        print(scored.height, pred.count())         # predict rows, and those with a prediction

    .. code-block:: text

        400 390

    .. rubric:: See also

    - The spec's ``embargo`` and ``label_clock`` (:mod:`rheon.spec`), which
      delay learning inside the bank without doubling rows.
    - `Learn targets known late
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/learn-targets-known-late.md>`_,
      the how-to comparing all three delay mechanisms.

    .. rubric:: Notes

    A forward target over ``delay`` clock units is unknown at its own row;
    learning it immediately contaminates all intervening out-of-sample
    predictions. Setting weight ``0.0`` on predict rows leaves the clock and
    model state untouched while emitting predictions at ``clock``, and the
    learn copy updates the model at ``clock + delay``.

    When each row's target becomes known at its own time, pass ``label_clock``
    on the spec rather than doubling manually. On a doubled stream, residual
    diagnostics (such as conformal intervals) score each target against the
    re-evaluated prediction at the learn row rather than the original
    prediction served at the predict row; ``label_clock`` scores against the
    original served prediction and interval.

    Because learn copies carry ``clock + delay``, a model ages each row from
    when it was learned. Exponential ``half_life`` decay is identical either
    way, whereas a hard ``window_size`` of ``w`` spans rows within
    ``w + delay`` of the prediction timestamp (one ``delay`` wider than a
    spec's native ``embargo``, which ages from each row's own clock).

    This function reads its input twice, once per copy, merging both as they
    stream. A single-use Python source (such as ``pl.scan_arrow_c_stream`` over
    a DuckDB relation or pyarrow reader) yields nothing on the second read, so
    :func:`embargo` issues :class:`~rheon.polars.ConsumedSourceWarning` when
    building the query over a Python scan. Materialize such inputs to a file or
    ``DataFrame`` first.

    A bank refuses any doubled stream whose per-group clock steps back unless
    ``restart_after_step_back`` permits it.
    """
    lazy = lf.lazy()
    schema = lazy.collect_schema()
    if clock not in schema:
        msg = (
            f"rp.stream.embargo: the input has no clock column {clock!r}, only {schema.names()}. "
            "Set clock to one of those columns."
        )
        raise ColumnNotFoundError(msg)
    if not (schema[clock].is_numeric() or schema[clock].is_temporal()):
        # Named before the plan is built; a String clock failed inside polars'
        # arithmetic when the plan ran (review round 4, YB15).
        msg = (
            f"rp.stream.embargo: clock column {clock!r} must be numeric or temporal, but it is "
            f"{schema[clock]}. Cast it to a number or a Datetime."
        )
        raise WrongTypeError(msg)
    if schema[clock].is_integer() and schema[clock] not in _INTEGER_CLOCKS:
        # An integer clock is held as an Int64 (task 200), so a bank refuses
        # an Int128 by name; said here, before the doubled frame is built
        # for a bank that would refuse it (review round 5, B3).
        msg = (
            f"rp.stream.embargo: clock column {clock!r} is {schema[clock]}, wider than the Int64 "
            "an integer clock is held in. Cast it to Int64 if its values fit, or after "
            "subtracting an origin."
        )
        raise WrongTypeError(msg)
    ns = clock_nanoseconds(delay, schema[clock], "rp.stream.embargo", "delay", clock)
    if ns is None:
        if isinstance(delay, bool) or not isinstance(delay, numbers.Real):
            msg = (
                f"rp.stream.embargo: delay must be a number on numeric clock column {clock!r}, "
                f"but its type is {type(delay).__name__}. Set delay to the clock units from "
                "predicting a row to learning it, such as 5."
            )
            raise WrongTypeError(msg)
        if not (delay > 0.0) or delay == float("inf"):
            msg = (
                f"rp.stream.embargo: delay must be finite and above 0, but it is {delay!r}. Set "
                "delay to the time from predicting a row to learning it, such as 5 clock units."
            )
            raise ValueError(msg)
        later = pl.col(clock) + delay
        if schema[clock].is_float():
            # A float clock's learn copy must land after its row, or the
            # merge puts the row's lesson before its own prediction (hard
            # rule 2). Where `clock + delay` rounds back to `clock` -- epoch
            # nanoseconds in a Float64, epoch seconds in a Float32 -- or
            # overflows, it did, in silence (task 627; review 2026-12-05,
            # THY-02). A narrower float is added in Float64, which holds a
            # Float32's every value exactly and has 29 more bits for the sum;
            # and the copy that cannot land after its row is refused when
            # the plan runs, as the integer clock's strict cast is.
            wide_clock = pl.col(clock).cast(pl.Float64)
            later = _landing_after(wide_clock, wide_clock + delay, clock, delay)
        elif schema[clock].is_integer():
            # The learn copy's clock must keep the column's dtype, or the
            # merge of the two copies dies in a SchemaError; `delay=5.0`, the
            # example above, did (review 2026-10-05, YB3).
            if not float(delay).is_integer():
                msg = (
                    f"rp.stream.embargo: delay {delay!r} is not a whole number, but clock column "
                    f"{clock!r} is {schema[clock]}, which holds whole numbers. Give a whole "
                    "delay, or cast the clock to a float."
                )
                raise ValueError(msg)
            # Widened before the add, and cast back strictly: Polars adds
            # integers in the column's width and wraps at its top, so a
            # clock within `delay` of it put the learn copy before the
            # stream, where a bank learned the row before scoring it (review
            # round 5, B2). Past 64 bits the add is in Int128; either way the
            # cast back refuses a sum the column cannot hold when the plan
            # runs. Measured the same on the 1.34.0 floor and on 1.44.2.
            wide = pl.Int128 if schema[clock] in (pl.Int64, pl.UInt64) else pl.Int64
            later = (pl.col(clock).cast(wide) + int(delay)).cast(schema[clock], strict=True)
    else:
        # Exact: the delay is whole steps of the column, so the cast back to
        # its own dtype drops nothing.
        later = (pl.col(clock) + pl.duration(nanoseconds=ns)).cast(schema[clock])
    if weight is not None and weight not in schema:
        msg = (
            f"rp.stream.embargo: the input has no weight column {weight!r}, only {schema.names()}. "
            "Set weight to one of those columns, or leave it out."
        )
        raise ColumnNotFoundError(msg)
    if role in schema:
        msg = (
            f"rp.stream.embargo: the input already has a column named {role!r}, the name of the "
            "column this adds. Pass another role=."
        )
        raise ValueError(msg)

    wcol = weight if weight is not None else f"{role}_weight"
    if weight is None and wcol in schema:
        # The weight column added beside the role, which polars refused as a
        # duplicate (review 2026-10-05, YB10).
        msg = (
            f"rp.stream.embargo: the input already has a column named {wcol!r}, the name of the "
            "weight column this adds. Pass another role=, or pass that column as weight= to have "
            "it set to 0 on the rows that only predict."
        )
        raise ValueError(msg)
    if _is_python_scan(lazy):
        # The two copies are two reads of the input (review round 4, YB3).
        warnings.warn(
            ConsumedSourceWarning(
                "rp.stream.embargo: the query reads a source written in Python, and embargo reads "
                "its input twice, once for each copy, so a source that gives its rows once, such "
                "as `pl.scan_arrow_c_stream` over a DuckDB relation or a pyarrow reader, gives the "
                "second read nothing and half the doubled stream goes missing with no error. "
                "Write the input to a file and read that file as a query, or pass its result "
                "as a frame, or, if the source can be read twice, silence this warning with "
                '`warnings.simplefilter("ignore", rheon.polars.ConsumedSourceWarning)`.'
            ),
            stacklevel=_user_stacklevel(),
        )
    # `merge_sorted` needs both halves sorted on the key it merges by. Each
    # half is the input in its own order, so a single key sorts both: the
    # clock, with the learn copy first at a tie. The weight is a float in
    # both, so the two schemas agree whatever the column's dtype; `w * 0.0`
    # beside an integer `w` died in the merge (review round 4, YB2).
    weight_value = pl.col(weight).cast(pl.Float64) if weight is not None else None
    # The predict copy learns nothing, so a usable weight is 0 there; a
    # weight a bank cannot use -- null, NaN, infinite, past 1e100, or below
    # 0 -- is passed through, so that the bank skips or refuses the row as
    # a spec's own `embargo` does, where `w * 0.0` made a `2e100` or a `-1.0`
    # into a weight of 0 and served the row (task 627).
    predict_weight = (
        pl.when((weight_value >= 0.0) & (weight_value <= _INPUT_BOUND))
        .then(pl.lit(0.0))
        .otherwise(weight_value)
        if weight_value is not None
        else pl.lit(0.0)
    )
    # A narrower float clock is held in Float64 in both copies, as its
    # learn copy's sum is (above), so the two merge on one dtype.
    float_widened = schema[clock].is_float() and schema[clock] != pl.Float64
    # The two helper columns take names the input does not hold: fixed
    # names made a polars error of an input that held them (review
    # 2026-11-23, PY-7).
    taken = set(schema.names()) | {role, wcol}
    order, key = "__embargo_order", "__embargo_key"
    while order in taken or key in taken:
        order, key = f"_{order}", f"_{key}"
    predict = lazy.with_columns(
        pl.lit("predict").alias(role),
        predict_weight.alias(wcol),
        pl.lit(1, pl.UInt8).alias(order),
        *([pl.col(clock).cast(pl.Float64)] if float_widened else []),
    )
    learn = lazy.with_columns(
        pl.lit("learn").alias(role),
        (weight_value if weight_value is not None else pl.lit(1.0)).alias(wcol),
        later.alias(clock),
        pl.lit(0, pl.UInt8).alias(order),
    )
    # One sort key, so the merge is by (clock, order): at a tie the lesson
    # lands before the prediction that may use it.
    both = [
        f.with_columns(
            pl.struct(pl.col(clock), pl.col(order)).alias(key),
        )
        for f in (predict, learn)
    ]
    out = (
        both[0]
        .merge_sorted(both[1], key=key)
        .drop(key, order)
        .select(*schema.names(), *([] if weight is not None else [wcol]), role)
    )
    return out if isinstance(lf, pl.LazyFrame) else out.collect()


@overload
def refresh_time(
    lf: pl.LazyFrame,
    *,
    series: str,
    names: Sequence[str],
    clock: str,
    value: str,
    group: str | None = None,
    pairs: bool = False,
    keep: Sequence[str] = (),
    age: bool = False,
    on_step_back: Literal["error", "skip"] = "error",
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    group_close: Literal["monotone"] | None = None,
) -> pl.LazyFrame: ...


@overload
def refresh_time(
    lf: pl.DataFrame,
    *,
    series: str,
    names: Sequence[str],
    clock: str,
    value: str,
    group: str | None = None,
    pairs: bool = False,
    keep: Sequence[str] = (),
    age: bool = False,
    on_step_back: Literal["error", "skip"] = "error",
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    group_close: Literal["monotone"] | None = None,
) -> pl.DataFrame: ...


@_renamed_keywords
def refresh_time(
    lf: pl.LazyFrame | pl.DataFrame,
    *,
    series: str,
    names: Sequence[str],
    clock: str,
    value: str,
    group: str | None = None,
    pairs: bool = False,
    keep: Sequence[str] = (),
    age: bool = False,
    on_step_back: Literal["error", "skip"] = "error",
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    group_close: Literal["monotone"] | None = None,
) -> pl.LazyFrame | pl.DataFrame:
    """Put asynchronously ticking series onto a common grid of refresh times.

    Use it before a correlation or covariance model such as
    :func:`rheon.spec.rcov` or :func:`rheon.spec.ew_cov` when series tick at
    different times, avoiding both Epps attenuation on fine grids and invented
    observations from forward-filling. Wide synchronous frames need no refresh
    grid.

    .. rubric:: Parameters

    ``lf``
        Long-form tick stream (``LazyFrame`` or ``DataFrame``) with one row per
        tick and ``series``, ``clock``, and ``value`` columns, ordered by
        ``clock`` within each ``group``. Convert wide frames with
        ``lf.unpivot(index=[clock], variable_name="series", value_name="value")``.
    ``series``
        Column naming each tick's series.
    ``names``
        At least two distinct series names, in output column order. Required up
        front so lazy queries declare their output schema before reading rows;
        ticks whose ``series`` is absent from ``names`` are refused.
    ``clock``
        Numeric or temporal clock column (``Boolean`` and ``Null`` count as
        numeric). Temporal clocks are compared in exact integer nanoseconds.
    ``value``
        Numeric value column (``Boolean`` and ``Null`` count as numeric).
        Null, NaN, infinite, or magnitude-``> 1e100`` values count as missing
        and do not update their series.
    ``group``
        Optional grouping column giving each value an independent grid (such as
        a trading day). Default ``None`` runs one grid.
    ``pairs``
        When ``True``, run an independent two-series refresh grid for each
        unordered pair, retaining more ticks when one series is slow. Default
        ``False`` runs one joint grid across all ``names``.
    ``keep``
        Extra input columns carried into each output row from the tick that
        completes the refresh point. Default ``()``.
    ``age``
        When ``True``, add ``<s>_age`` columns reporting each series value's
        staleness relative to ``time_refresh``. Default ``False``.
    ``on_step_back``
        Policy when a group's clock steps strictly backward: ``"error"``
        (default) refuses the row; ``"skip"`` drops the stale row without
        advancing the clock or grid, records per-group drop counts in state,
        and emits one :class:`~rheon.ReadinessWarning` per run when any row is
        dropped. State resumes cleanly across policies.
    ``chunk_size``
        Rows read per chunk (at least ``1``). Default ``None`` uses the library
        default; does not affect output.
    ``load_state``
        Optional saved state path or bytes (for example from
        :func:`load_checkpoint`) read when building the query. Must match
        ``names``, ``pairs``, ``age``, clock kind (numeric vs. temporal), and
        presence of ``group``. Default ``None``.
    ``save_state``
        Optional path to atomically save grid state once the query finishes.
        Default ``None``.
    ``max_total_bytes``
        Maximum host memory across all open groups' states (``float("inf")``
        for unbounded). Default ``None`` warns at 512 MiB and 1 GiB without
        refusing; an explicit cap refuses any row that would open a group past
        the limit. Not persisted in saved state.
    ``group_close``
        Set to ``"monotone"`` so arriving rows with a greater ``group`` key
        close and drop all earlier groups (bounding state for growing keys such
        as dates). Keys must arrive in ascending order (numeric for integer
        columns, lexicographic otherwise) with no nulls. Default ``None``.

    .. rubric:: Returns

    The same frame type as ``lf``, with one row per refresh point:

    ``time_refresh``
        Clock value of the tick that completed the refresh point (latest of all
        series' updates since the previous point).
    ``<s>_value``
        Each series' most recent value at ``time_refresh``.
    ``<s>_age``
        Included when ``age=True``: ``time_refresh`` minus the clock of the
        tick that supplied ``<s>_value`` (``Duration`` on a temporal clock;
        ``0`` for the completing series).
    ``n_obs_<s>``
        Count of series ``s`` ticks since the previous point.
    ``retained_fraction``
        ``m / sum(n_obs)`` across the ``m`` series: the fraction of interval
        ticks retained.

    ``group`` (when set) appears first in its input dtype and ``keep`` columns
    appear last. Under ``pairs=True``, returns one long frame with ``group``
    (if set), ``pair`` (``"a|b"`` in ``names`` order), ``time_refresh``,
    ``a_value``, ``b_value``, optional ``a_age`` / ``b_age``, ``n_obs_a``,
    ``n_obs_b``, ``retained_fraction``, and ``keep``.

    .. rubric:: Raises

    :class:`~rheon.ColumnNotFoundError`
        ``series``, ``clock``, ``value``, ``group``, or any ``keep`` column is
        missing.
    :class:`~rheon.WrongTypeError`
        Invalid ``clock`` or ``value`` dtype, ``Int128`` or ``Time`` clock,
        ``UInt128`` column anywhere in the frame, or non-integer
        ``chunk_size``.
    ``ValueError``
        Fewer than two or duplicate ``names``; invalid ``chunk_size``,
        ``on_step_back``, or ``group_close``; incompatible ``load_state``; or,
        at execution time, an unknown ``series``, a clock step back under
        ``on_step_back="error"``, or exceeding ``max_total_bytes`` (wrapped in
        ``polars.exceptions.ComputeError`` on py-polars 1.x).
    ``TypeError``
        Deprecated keyword alias (such as ``chunk_rows``).
    ``FileNotFoundError``, ``IsADirectoryError``
        Missing ``load_state`` path, missing ``save_state`` parent directory,
        or directory passed as a state file path.

    .. rubric:: Examples

    .. code-block:: python

        ticks = pl.DataFrame({              # one row per tick, each series at its own times
            "symbol": ["AAA", "BBB", "AAA", "CCC", "BBB", "AAA", "AAA", "CCC"],
            "t": [0.4, 0.9, 1.3, 1.6, 2.2, 2.5, 2.8, 3.1],
            "px": [100.0, 20.0, 100.2, 50.0, 20.1, 100.1, 100.4, 49.9],
        })
        grid = rp.stream.refresh_time(      # a DataFrame in, a DataFrame out
            ticks, series="symbol", names=["AAA", "BBB", "CCC"], clock="t", value="px"
        )
        for row in grid.rows():             # each point: CCC's tick completes it
            print(row)
        returns = grid.select(pl.col("^.*_value$").diff())   # what rcov and ew_cov take

    .. code-block:: text

        (1.6, 100.2, 20.0, 50.0, 2, 1, 1, 0.75)
        (3.1, 100.4, 20.1, 49.9, 2, 1, 1, 0.75)

    .. rubric:: See also

    - :func:`rheon.spec.rcov` and :func:`rheon.spec.ew_cov`, covariance models
      fed by refresh-grid returns.
    - :func:`rheon.corr.epps_invert`, lag-based Epps correction without grid
      resampling.
    - :func:`merge`, to interleave streams without resampling.
    - `Align series that tick at their own times
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/align-series-that-tick-at-their-own-times.md>`_.

    .. rubric:: Notes

    Implements Barndorff-Nielsen, Hansen, Lunde, and Shephard's refresh-time
    scheme (Definition 1):

    .. code-block:: text

        tau_0     = max_i (first tick of series i)
        tau_{j+1} = max_i (first tick of series i strictly after tau_j)

    Every emitted value was actually observed (no interpolation), and the grid
    adapts to the slowest series. Each series' value at ``time_refresh`` can
    still be up to one of its own inter-tick intervals old (Section 2.1); use
    ``age=True`` to filter stale points (e.g.,
    ``grid.filter(pl.max_horizontal(pl.col("^.*_age$")) <= limit)``) and check
    ``retained_fraction`` and ``n_obs_<s>`` before trusting downstream
    correlations.

    Ties on ``clock`` break by input row order, making emission immediate and
    chunk-invariant. ``save_state`` atomically persists every group's partial
    interval, last clock, and (with ``age=True``) per-series tick timestamps;
    under ``.head(n)``, input is read only through the tick that completed the
    ``n``-th point (holding any remaining pairwise points from that tick in
    state for the next resumed run).
    """
    lazy = lf.lazy()
    in_schema = lazy.collect_schema()
    names = list(names)
    keep = list(keep)
    for role, col in [("series", series), ("clock", clock), ("value", value)] + (
        [("group", group)] if group is not None else []
    ):
        if col not in in_schema:
            msg = (
                f"rp.stream.refresh_time: the input has no {role} column {col!r}, "
                f"only {in_schema.names()}. Set {role} to one of those columns."
            )
            raise ColumnNotFoundError(msg)
    for col in keep:
        if col not in in_schema:
            msg = (
                f"rp.stream.refresh_time: keep names column {col!r}, but the input does not "
                f"have it, only {in_schema.names()}. List only those columns in keep."
            )
            raise ColumnNotFoundError(msg)
    # Every column of a chunk crosses to the extension, which cannot take a
    # `UInt128` one in.
    _refuse_uint128(in_schema, "rp.stream.refresh_time", (clock,))
    # A number or a temporal column, as a spec's clock is: a boolean or a
    # column of nulls is a number (task 197, PC7's rule). Read through a
    # non-strict cast, text of digits was taken as a clock.
    clock_dtype = in_schema[clock]
    if not (
        clock_dtype.is_numeric()
        or clock_dtype.is_temporal()
        or clock_dtype in (pl.Boolean, pl.Null)
    ):
        msg = (
            f"rp.stream.refresh_time: clock column {clock!r} must be numeric or temporal, "
            f"but it is {clock_dtype}. Cast it, such as with pl.col({clock!r}).cast(pl.Float64) or "
            f"pl.col({clock!r}).str.to_datetime()."
        )
        raise WrongTypeError(msg)
    # A number, as a spec's feature is: a boolean or a column of nulls too
    # (review round 4, PC7). Read through a non-strict cast, text came out
    # all null, an empty grid with nothing said, and a `Date` as its days.
    value_dtype = in_schema[value]
    if not (value_dtype.is_numeric() or value_dtype in (pl.Boolean, pl.Null)):
        msg = (
            f"rp.stream.refresh_time: value column {value!r} must be numeric, "
            f"but it is {value_dtype}. Cast it, such as with pl.col({value!r}).cast(pl.Float64)."
        )
        raise WrongTypeError(msg)
    skip_step_back = _check_on_step_back(on_step_back, "rp.stream.refresh_time") == "skip"
    if group_close not in (None, "monotone"):
        msg = (
            f'rp.stream.refresh_time: group_close must be "monotone" or None, but it is '
            f"{group_close!r}. Set it to one of those, or leave it out."
        )
        raise ValueError(msg)
    if group_close is not None and group is None:
        msg = (
            'rp.stream.refresh_time: group_close="monotone" closes each group when a greater '
            "key arrives, but no group is given. Give group, or leave out group_close."
        )
        raise ValueError(msg)
    monotone = group_close == "monotone"
    checked = _check_chunk_size(chunk_size, "rp.stream.refresh_time")
    rows = checked if checked is not None else _native.default_chunk_size()
    # The two plan checks a bank makes of its input, made here of this one's,
    # as `merge` and `with_windows` make them: a bank after this sees only
    # this source, and not the plan beneath it.
    plan_text = _plan_text(lazy)
    _warn_if_order_unspecified(
        lazy,
        "rp.stream.refresh_time",
        plan_text,
        reads="the grid reads each series' ticks in row order",
        before="the sampler",
    )
    python_scan = _is_python_scan(lazy, plan_text)
    # Read now, as a bank's `load_state` is: a plan collected twice goes on
    # from the same state, whatever the file holds by then.
    loaded = _read_state(load_state) if load_state is not None else None
    save_path = _save_path(save_state, "rp.stream.refresh_time")

    def build() -> _native.RefreshTime:
        if loaded is not None:
            return _native.RefreshTime.load_bytes(
                loaded,
                names,
                series,
                clock,
                value,
                group,
                pairs,
                keep,
                age,
                skip_step_back,
                max_total_bytes,
                monotone,
            )
        return _native.RefreshTime(
            names,
            series,
            clock,
            value,
            group,
            pairs,
            keep,
            age,
            skip_step_back,
            max_total_bytes,
            monotone,
        )

    # The schema is what the operator says it is, taken from a run over no
    # rows -- so a name that cannot be a column is reported while the plan is
    # built, as polars reports its own schema errors.
    schema = build().feed(pl.DataFrame(schema=in_schema)).schema

    # A frame in is a frame out: collected whole, so slices bound nothing.
    eager = not isinstance(lf, pl.LazyFrame)

    def source(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        # Polars does not re-apply the three pushdowns after a Python source,
        # so each is honoured here, and in the order `_frame.py` explains:
        # the slice counts *output* rows, since the grid is what the query
        # sliced. Under a slice the sampler stops at the tick that completed
        # the last point wanted (`feed(limit=)`), so the state is the state
        # after the input behind the rows returned, as a bank's is after a
        # `head(n)`, and the same whatever the chunk size.
        this_run = _source_started()
        rt = build()
        # Only the columns the sampler reads and a point carries: the held
        # row of a saved state holds those alone, so a wider input changes
        # nothing but the bytes it moves.
        plan = lazy.select(
            list(
                dict.fromkeys(
                    [series, clock, value, *([group] if group is not None else []), *keep]
                )
            )
        )
        seen = 0
        read = 0

        def emit(out: pl.DataFrame) -> pl.DataFrame:
            if predicate is not None:
                out = out.filter(predicate)
            if with_columns is not None:
                out = out.select(with_columns)
            return out

        for chunk in plan.collect_batches(chunk_size=rows, maintain_order=True):
            read += chunk.height
            # Exactly the points still wanted: the rest of a tick's points
            # past them are held, in the state too, for the next feed.
            out = rt.feed(chunk, None if n_rows is None else n_rows - seen)
            seen += out.height
            yield from _in_morsels(emit(out), eager=eager)
            if n_rows is not None and seen >= n_rows:
                break
        else:
            # Points a resumed state held come out on the first feed; an
            # input of no rows gives no chunk to feed, so a frame of none
            # takes them.
            out = rt.feed(pl.DataFrame(schema=in_schema), None if n_rows is None else n_rows - seen)
            if out.height:
                yield from _in_morsels(emit(out), eager=eager)
        # Reached once the input is fed, or the slice is: not on a run the
        # caller abandons, nor one the sampler ended with an error.
        for notice in rt.take_notices():
            warnings.warn(ReadinessWarning(notice), stacklevel=_user_stacklevel())
        if save_path is not None:
            rt.save(save_path)
        # As the bank warns (`ConsumedSourceWarning`): no rows at all from a
        # Python scan is the shape of a spent single-use stream.
        if python_scan and read == 0 and n_rows != 0 and not _sources_ran_since(this_run):
            warnings.warn(
                ConsumedSourceWarning(
                    "rp.stream.refresh_time: the query gave no rows, and it reads a source "
                    "written in Python, such as `pl.scan_arrow_c_stream` over a DuckDB relation, "
                    "a pyarrow reader or anything with `__arrow_c_stream__`, which gives its rows "
                    "once, so a second run of the query reads nothing. Build the query again for "
                    "each run, calling `pl.scan_arrow_c_stream(...)` inside the loop, or, if the "
                    "source really is empty, silence this warning with "
                    '`warnings.simplefilter("ignore", rheon.polars.ConsumedSourceWarning)`.'
                ),
                stacklevel=_user_stacklevel(),
            )

    # Not pure where it saves a state: polars may not run it twice, or not
    # at all, as it may a pure source (`merge`, `with_windows`).
    plan = register_io_source(
        source,
        schema=schema,
        validate_schema=True,
        is_pure=save_path is None,
        **_explain_named(f"refresh_time: {len(names)} series"),
    )
    return plan if isinstance(lf, pl.LazyFrame) else plan.collect()


def _warn_spent_source(who: str, what: str) -> None:
    """The bank's `ConsumedSourceWarning`, for a stream function whose
    Python-scan input gave no rows: the shape of a spent single-use
    stream. ``what`` says what gave none, such as "the query"."""
    warnings.warn(
        ConsumedSourceWarning(
            f"{who}: {what} gave no rows, and it reads a source written in Python, such as "
            "`pl.scan_arrow_c_stream` over a DuckDB relation, a pyarrow reader or anything with "
            "`__arrow_c_stream__`, which gives its rows once, so a second run of the query reads "
            "nothing. Build the query again for each run, calling `pl.scan_arrow_c_stream(...)` "
            "inside the loop, or, if the source really is empty, silence this warning with "
            '`warnings.simplefilter("ignore", rheon.polars.ConsumedSourceWarning)`.'
        ),
        stacklevel=_user_stacklevel(),
    )


#: The kinds of bar :func:`bars` builds.
_BAR_KINDS = ("count", "sum", "imbalance")

#: The aggregations a bar takes, by Polars' serialized name.
_BAR_AGGS = {"First": "first", "Last": "last", "Min": "min", "Max": "max", "Sum": "sum"}

#: The keys an aggregation's body may hold beside its input, by Polars'
#: serialized name: any other is an option this version does not read, and
#: is refused by name rather than dropped.
_BAR_AGG_KEYS = {
    "Min": {"input", "propagate_nans"},
    "Max": {"input", "propagate_nans"},
    "Count": {"input", "include_nulls"},
}

#: The columns every bar has, which an aggregate cannot be named.
_BAR_COLUMNS = (
    "bar",
    "time_open",
    "time_close",
    "time_known",
    "thresholds",
    "carry",
    "complete",
)


def _refuse_operator(tree: Any, who: str, role: str) -> None:
    """Refuse a part of :func:`bars` that holds a window operator or an
    invert: a bar reads its columns a row at a time, and computes no
    operator, so the operator's column would reach Polars as a column no
    frame has."""
    ops = _formula.operators(tree)
    if ops or _formula.holds_invert(tree):
        name = ops[0][0] if ops else "invert"
        raise RefusedValueError(
            f"{who}: {role} holds the operator {name}, which a bar does not compute. Add it as a "
            "column with rp.stream.with_windows first, and pass that column, such as "
            f'{role}=pl.col("signed") after with_windows(..., signed=...).'
        )


#: The prefix of the columns :func:`bars` computes for itself.
_BAR_HIDDEN = "_rp_bars_"


def _bar_aggregates(
    named: dict[str, Any], prefix: str
) -> tuple[list[tuple[str, Any]], list[dict[str, Any]], dict[str, pl.Expr], list[str]]:
    """Each aggregate of :func:`bars` split in two: the aggregations it
    holds, each over an element-wise input computed as a column, and the
    element-wise expression around them, computed on each bar's row.

    Returns the outer expression of each name (its tree), the aggregations
    (the JSON the Rust side reads), the input columns to compute, and each
    aggregate's text for the state's check."""
    who = "rp.stream.bars"
    seen: dict[str, str] = {}
    aggs: list[dict[str, Any]] = []
    inputs: dict[str, pl.Expr] = {}
    outer: list[tuple[str, Any]] = []
    texts: list[str] = []
    accepted = "first, last, min, max, sum, count and pl.len()"
    for name, expr in named.items():
        if not isinstance(expr, pl.Expr):
            raise TypeError(
                f"{who}: aggregate {name!r} must be a Polars aggregation, such as "
                f'pl.col("price").last(), but it is {type(expr).__name__}. Give each aggregate as '
                "an expression."
            )
        if name in _BAR_COLUMNS or name.startswith(_BAR_HIDDEN):
            raise ValueError(
                f"{who}: an aggregate is named {name!r}, which a bar's own column takes. Name it "
                "otherwise."
            )
        found = 0
        used: list[str] = []

        def walk(node: Any, name: str = name, used: list[str] = used) -> Any:
            nonlocal found
            if node == "Len":
                kind, tree = "len", None
            elif isinstance(node, dict) and len(node) == 1 and "Agg" in node:
                ((agg, body),) = node["Agg"].items()
                if isinstance(body, dict) and "input" in body:
                    extra = sorted(set(body) - _BAR_AGG_KEYS.get(agg, {"input"}))
                    if extra:
                        raise RefusedValueError(
                            f"{who}: aggregate {name!r} gives the aggregation {agg} the option "
                            f"{extra[0]}, which a bar does not read. Write it with {accepted}, "
                            "without that option."
                        )
                if agg in _BAR_AGGS:
                    inner = body["input"] if isinstance(body, dict) and "input" in body else body
                    kind = _BAR_AGGS[agg]
                    if (
                        agg in ("Min", "Max")
                        and isinstance(body, dict)
                        and body.get("propagate_nans")
                    ):
                        kind = "nan_" + kind
                elif agg == "Count" and isinstance(body, dict):
                    inner = body["input"]
                    kind = "len" if body.get("include_nulls") else "count"
                else:
                    raise RefusedValueError(
                        f"{who}: aggregate {name!r} holds the aggregation {agg}, which a bar does "
                        f"not take. Write it with {accepted}, over an element-wise expression of "
                        "the row, with element-wise arithmetic around them."
                    )
                tree = _formula._walk(inner, f"{who}: the input of aggregate {name!r}")
                _refuse_operator(tree, who, f"the input of aggregate {name!r}")
            else:
                if isinstance(node, dict):
                    return {k: walk(v) for k, v in node.items()}
                if isinstance(node, list):
                    return [walk(v) for v in node]
                return node
            found += 1
            key = json.dumps([kind, tree], sort_keys=True)
            if key not in seen:
                column = None
                if tree is not None:
                    if tree[0] == "col":
                        column = tree[1]
                    else:
                        column = f"{prefix}in{len(inputs)}"
                        inputs[column] = _formula.from_tree(tree)
                seen[key] = f"{prefix}agg{len(aggs)}"
                aggs.append({"kind": kind, "column": column, "name": seen[key]})
            # The aggregation itself in the aggregate's text, so a load
            # compares what each aggregation is of, not just the arithmetic
            # around it: an edited kind, input column or input expression
            # is another call.
            used.append(f"{seen[key]}={kind}({'' if tree is None else _formula.compact(tree)})")
            return {"Column": seen[key]}

        try:
            replaced = walk(json.loads(expr.meta.serialize(format="json")))
        except KeyError:
            raise RefusedValueError(
                f"{who}: aggregate {name!r} has an aggregation this version of rheon cannot read "
                f"under this version of Polars. Write it with {accepted}."
            ) from None
        if found == 0:
            raise ValueError(
                f"{who}: aggregate {name!r} holds no aggregation, so it has no value for a bar. "
                f'Write an aggregation of the rows, such as pl.col("price").last(), with '
                f"{accepted}."
            )
        tree = _formula._walk(replaced, f"{who}: aggregate {name!r}")
        _refuse_operator(tree, who, f"aggregate {name!r}")
        outer.append((name, tree))
        texts.append(f"{name}={_formula.compact(tree)} with {', '.join(used)}")
    return outer, aggs, inputs, texts


@overload
def bars(
    lf: pl.LazyFrame,
    *,
    clock: str,
    kind: Literal["count", "sum", "imbalance"],
    threshold: float | str | pl.Expr,
    quantity: str | pl.Expr | None = None,
    group: str | None = None,
    weight: str | None = None,
    session: str | None = None,
    gap_cap: float | Duration | None = None,
    max_span: float | Duration | None = None,
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] = "error",
    partial: Literal["keep", "drop"] = "keep",
    group_close: Literal["monotone"] | None = None,
    final: bool = False,
    max_state_bytes: int = 256 * 1024,
    max_total_bytes: int = 1 << 30,
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    **aggregates: pl.Expr,
) -> pl.LazyFrame: ...


@overload
def bars(
    lf: pl.DataFrame,
    *,
    clock: str,
    kind: Literal["count", "sum", "imbalance"],
    threshold: float | str | pl.Expr,
    quantity: str | pl.Expr | None = None,
    group: str | None = None,
    weight: str | None = None,
    session: str | None = None,
    gap_cap: float | Duration | None = None,
    max_span: float | Duration | None = None,
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] = "error",
    partial: Literal["keep", "drop"] = "keep",
    group_close: Literal["monotone"] | None = None,
    final: bool = False,
    max_state_bytes: int = 256 * 1024,
    max_total_bytes: int = 1 << 30,
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    **aggregates: pl.Expr,
) -> pl.DataFrame: ...


@_renamed_keywords
def bars(
    lf: pl.LazyFrame | pl.DataFrame,
    *,
    clock: str,
    kind: Literal["count", "sum", "imbalance"],
    threshold: float | str | pl.Expr,
    quantity: str | pl.Expr | None = None,
    group: str | None = None,
    weight: str | None = None,
    session: str | None = None,
    gap_cap: float | Duration | None = None,
    max_span: float | Duration | None = None,
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] = "error",
    partial: Literal["keep", "drop"] = "keep",
    group_close: Literal["monotone"] | None = None,
    final: bool = False,
    max_state_bytes: int = 256 * 1024,
    max_total_bytes: int = 1 << 30,
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    **aggregates: pl.Expr,
) -> pl.LazyFrame | pl.DataFrame:
    """Aggregate a stream into bars that close when a running quantity reaches a threshold.

    Use it to construct tick, volume, dollar, and imbalance bars: each output
    row summarizes consecutive input rows until their count, sum, or signed sum
    reaches ``threshold``. Feed the resulting bars to a
    :class:`~rheon.polars.ModelBank` or to :func:`with_windows` like any other
    stream.

    .. rubric:: Parameters

    ``lf``
        Input ``LazyFrame`` or ``DataFrame`` ordered by ``clock`` within each
        ``group``.
    ``clock``
        Numeric, ``Datetime``, ``Date``, or ``Duration`` clock column. Temporal
        clocks are compared in exact integer nanoseconds.
    ``kind``
        Bar rule:

        - ``"count"``: row count (tick bars).
        - ``"sum"``: non-negative running sum of ``quantity`` (volume or dollar
          bars). Bars close at each multiple of ``threshold``, carrying the
          excess past the last multiple into the next bar.
        - ``"imbalance"``: signed running sum of ``quantity`` closing once
          ``|sum| >= threshold`` and resetting to ``0`` for the next bar.
    ``threshold``
        Positive finite number at most ``1e100`` (integer under ``"count"``),
        or a column name / element-wise ``pl.Expr`` read per row. Expressions
        cannot embed window operators; compute those with :func:`with_windows`
        first.
    ``quantity``
        Column name or element-wise ``pl.Expr`` summed under ``"sum"`` and
        ``"imbalance"`` (forbidden under ``"count"``). Null, NaN, infinite, or
        magnitude-``> 1e100`` values add ``0`` while keeping the row in the
        bar. Refuses ``> 64``-bit integers and window operators (compute
        :func:`rheon.polars.ops.tick_sign` with :func:`with_windows` first).
    ``group``
        Optional grouping column (integer, ``String``, ``Categorical``, or
        ``Date``) maintaining independent bars per key, emitted in closing-row
        order. Default ``None``.
    ``weight``
        Optional ``0`` / ``1`` inclusion column (null counts as ``0``; other
        values are refused). Zero-weight rows enter no bar, aggregate, or clock
        advance while still checked for per-group order. For weighted counts,
        sum the weight column with ``kind="sum"``. Default ``None``.
    ``session``, ``gap_cap``, ``max_span``, ``restart_after_step_back``
        Optional clock cuts (all off by default). Cuts close the open bar
        before the triggering row—and drop any carried remainder—at a new
        ``session``, a clock gap exceeding ``gap_cap``, a bar span exceeding
        ``max_span`` from its opening row, or a step back exceeding
        ``restart_after_step_back`` (smaller step-backs follow
        ``on_step_back``). Spans take numeric clock units or temporal
        durations; infinite disables the cut.
    ``on_step_back``
        Policy for strict step-backs not exceeding
        ``restart_after_step_back``: ``"error"`` (default) refuses the row;
        ``"skip"`` drops the stale row without updating bars or advancing the
        clock, tracks per-group drop counts in state, and emits one
        :class:`~rheon.ReadinessWarning` per run when any row is dropped. State
        resumes cleanly across policies.
    ``partial``
        ``"keep"`` (default) emits cut bars with ``complete=False`` and
        ``thresholds=0``; ``"drop"`` discards them.
    ``group_close``
        ``"monotone"`` closes and drops all groups below an arriving greater
        ``group`` key (bounding memory on growing keys such as dates). Keys
        must arrive in ascending order. Default ``None``.
    ``final``
        When ``True``, emit still-open bars at end of input with
        ``complete=False`` (in group-key order; respecting output slices).
        Default ``False`` keeps unfinished bars in state for the next run.
    ``max_state_bytes``
        Maximum bytes per open group. Default ``262144`` (256 KiB).
    ``max_total_bytes``
        Maximum total bytes across all open groups. Default ``1 << 30``
        (1 GiB); emits a :class:`~rheon.ReadinessWarning` once at half the cap
        and refuses new groups past the cap.
    ``chunk_size``
        Rows read per chunk (at least ``1``). Default ``None`` uses the library
        default; does not affect output.
    ``load_state``
        Optional saved state path or bytes (for example from
        :func:`load_checkpoint`). Must match the exact bar settings,
        aggregates, and input column categories (``on_step_back`` may differ).
        Default ``None``.
    ``save_state``
        Optional path to atomically save open bar state once input is consumed.
        Default ``None``.
    ``**aggregates``
        Named output aggregates built from Polars ``first``, ``last``, ``min``,
        ``max``, ``nan_min``, ``nan_max``, ``sum``, ``count``, and ``pl.len()``
        over element-wise row expressions, optionally combined by outer
        element-wise arithmetic (for example
        ``vwap=(pl.col("price") * pl.col("size")).sum() / pl.col("size").sum()``).
        Float sums are correctly rounded (like ``math.fsum``) up to magnitude
        ``2**1020``; integer sums refuse overflow rather than wrapping;
        unsupported aggregation options are refused.

    .. rubric:: Returns

    The same frame type as ``lf``, one row per bar in emission order: optional
    ``group`` (input dtype), ``bar`` (0-based per-group index continued across
    resumes), ``time_open`` and ``time_close`` (clock dtype), ``time_known``
    (clock when emitted—``time_close`` for complete bars, cutting row's clock
    for cut bars, null for ``final`` bars), ``thresholds`` (number of
    thresholds crossed by the closing row; ``0`` for cut bars), ``carry``
    (``"sum"`` only: excess past the last threshold multiple, dropped on cuts
    and ``final``), ``complete`` (``Boolean``), and each named aggregate.

    .. rubric:: Raises

    :class:`~rheon.ColumnNotFoundError`
        A referenced column is missing from ``lf``.
    :class:`~rheon.WrongTypeError`
        Unsupported column dtype or wrong keyword value type.
    :class:`~rheon.RefusedValueError`
        Unsupported aggregation, unsupported aggregation option, or window
        operator / :func:`~rheon.polars.ops.invert` inside ``quantity``,
        ``threshold``, or an aggregate.
    ``ValueError``
        Out-of-range settings, incompatible ``load_state``, name collision with
        reserved bar columns, or execution-time row errors (null clock, step
        back, weight outside ``{0, 1}``, negative ``"sum"`` quantity, invalid
        threshold, integer overflow, or memory cap exceeded; wrapped in
        ``polars.exceptions.ComputeError`` on py-polars 1.x).

    .. rubric:: Examples

    .. code-block:: python

        trades = pl.DataFrame({
            "t": [1, 2, 3, 4, 5, 6],
            "price": [10.0, 10.5, 10.25, 10.0, 9.75, 10.0],
            "size": [4.0, 6.0, 3.0, 35.0, 2.0, 8.0],
        })
        volume_bars = rp.stream.bars(
            trades, clock="t", kind="sum", quantity="size", threshold=10.0,
            close=pl.col("price").last(), volume=pl.col("size").sum(),
        )
        for row in volume_bars.rows():
            print(row)

    .. code-block:: text

        (0, 1, 2, 2, 1, 0.0, True, 10.5, 10.0)
        (1, 3, 4, 4, 3, 8.0, True, 10.0, 38.0)
        (2, 5, 5, 5, 1, 0.0, True, 9.75, 2.0)

    The second bar's last row, a trade of 35, takes the total from 13 to 48:
    it crosses three multiples of 10 at once and stays whole in the bar, and
    the 8 past the fourth multiple is carried, so the next bar closes at the
    row of size 2, at a total of 50.

    Imbalance bars of signed volume take the sign from a window operator,
    which a bar does not compute, so the sign is a column of a
    :func:`with_windows` run first:

    .. code-block:: python

        ticks = pl.DataFrame(
            {
                "t": [0, 1, 2, 3, 4, 5],
                "price": [10.0, 10.5, 10.5, 10.0, 9.5, 10.0],
                "size": [5.0, 6.0, 7.0, 3.0, 4.0, 9.0],
            }
        )
        ticks.write_parquet("ticks.parquet")
        signed = rp.stream.with_windows(
            pl.scan_parquet("ticks.parquet"),
            clock="t",
            gap_cap=10,
            signed=rp.ops.tick_sign("price") * pl.col("size"),
        )
        imbalance = rp.stream.bars(
            signed, clock="t", kind="imbalance", quantity="signed", threshold=10.0
        ).collect()

    .. rubric:: See also

    - :func:`with_windows`, to compute upstream operators (such as
      :func:`rheon.polars.ops.tick_sign`) or downstream rolling statistics over
      closed bars.
    - :func:`save_checkpoint` and :func:`load_checkpoint`, to persist bar state
      alongside other pipeline stages.

    .. rubric:: Notes

    **Exact running totals.** Remainders are stored with Shewchuk floating-point
    expansion arithmetic rather than a single rounded double, preventing
    rounding drift from shifting rows across bar boundaries and keeping results
    and resumed states the same to the bit across platforms and chunk sizes.

    **Causality via ``time_known``.** While bar contents come from rows at or
    before ``time_close``, cut bars become known only when the cutting row
    arrives (``time_known``). Join or merge bars with other streams on
    ``time_known`` to avoid lookahead. Ties on ``clock`` break by input row
    order, so consecutive bars can share ``time_close``.

    **Bounded streaming state.** State holds one open bar per active group
    (constant in stream length), is invariant to ``chunk_size``, and respects
    output slices (``.head(n)``) so a resumed run continues from the exact row
    after the last returned bar.
    """
    who = "rp.stream.bars"
    if kind not in _BAR_KINDS:
        raise ValueError(
            f'{who}: kind must be "count", "sum" or "imbalance", but it is {kind!r}. Set kind '
            "to one of those."
        )
    step_back = _check_on_step_back(on_step_back, who)
    if partial not in ("keep", "drop"):
        raise ValueError(
            f'{who}: partial must be "keep" or "drop", but it is {partial!r}. Set it to one of '
            "those."
        )
    if group_close not in (None, "monotone"):
        raise ValueError(
            f'{who}: group_close must be "monotone" or None, but it is {group_close!r}. Set it '
            "to one of those, or leave it out."
        )
    if not isinstance(final, bool):
        raise WrongTypeError(
            f"{who}: final must be True or False, but it is {final!r}. Pass final=True to emit "
            f"the bars still open at the end."
        )
    for key, cap in (("max_state_bytes", max_state_bytes), ("max_total_bytes", max_total_bytes)):
        if isinstance(cap, bool) or not isinstance(cap, numbers.Integral):
            raise WrongTypeError(
                f"{who}: {key} must be a whole number of bytes, but its type is "
                f"{type(cap).__name__}. Give it as an int, such as {key}=1 << 20."
            )
        if cap < 1:
            raise ValueError(
                f"{who}: {key} must be a whole number of bytes of at least 1, but it is {cap!r}. "
                f"Give it as an int, such as {key}=1 << 20."
            )
    lazy = lf.lazy()
    in_schema = lazy.collect_schema()
    for role, col in (("clock", clock), ("group", group), ("weight", weight), ("session", session)):
        if col is None:
            continue
        if not isinstance(col, str):
            raise TypeError(
                f"{who}: {role} takes a column name, but it is {type(col).__name__}. Give the "
                "column's name."
            )
        if col not in in_schema:
            raise ColumnNotFoundError(
                f"{who}: the input has no {role} column {col!r}, only {in_schema.names()}. Set "
                f"{role} to one of those columns."
            )
    if any(c.startswith(_BAR_HIDDEN) for c in in_schema.names()):
        raise ValueError(
            f"{who}: the input has a column whose name starts with {_BAR_HIDDEN!r}, which the "
            "call keeps for the columns it computes. Rename it."
        )
    _refuse_uint128(in_schema, who, (clock,))
    clock_dtype = in_schema[clock]
    if not (
        clock_dtype.is_numeric() or isinstance(clock_dtype, pl.Datetime | pl.Date | pl.Duration)
    ):
        raise WrongTypeError(
            f"{who}: clock column {clock!r} must be a number, a Datetime, a Date or a Duration, "
            f"but it is {clock_dtype}. Cast it, such as with pl.col({clock!r}).cast(pl.Float64)."
        )
    computed: dict[str, pl.Expr] = {}
    call: dict[str, str] = {"clock": clock}
    for role, col in (("group", group), ("weight", weight), ("session", session)):
        if col is not None:
            call[role] = col

    def column_of(role: str, value: Any) -> str:
        if isinstance(value, str):
            if value not in in_schema:
                raise ColumnNotFoundError(
                    f"{who}: the input has no {role} column {value!r}, only {in_schema.names()}. "
                    f"Give {role} as one of those columns, or as an expression."
                )
            call[role] = value
            return value
        tree = _formula.to_tree(value, f"{who}: {role}")
        _refuse_operator(tree, who, role)
        call[role] = _formula.compact(tree)
        name = f"{_BAR_HIDDEN}{role}"
        computed[name] = value
        return name

    if kind == "count" and quantity is not None:
        raise ValueError(
            f'{who}: kind="count" counts rows, so it takes no quantity. Leave out quantity, or set '
            'kind to "sum" or "imbalance".'
        )
    if kind != "count" and quantity is None:
        raise ValueError(
            f"{who}: kind={kind!r} sums a quantity, but none is given. Give quantity, a column or "
            "an element-wise expression of the row."
        )
    if quantity is not None and not isinstance(quantity, str | pl.Expr):
        raise TypeError(
            f"{who}: quantity takes a column name or an expression, but it is "
            f'{type(quantity).__name__}. Pass a column name, such as quantity="size".'
        )
    q_col = column_of("quantity", quantity) if quantity is not None else None
    if isinstance(threshold, bool):
        raise WrongTypeError(
            f"{who}: threshold must be a number or a column, but it is a bool. Give the "
            f"threshold as a number, such as threshold=500."
        )
    if isinstance(threshold, numbers.Real):
        th: dict[str, Any] = {"value": float(threshold)}
        x = float(threshold)
        if not math.isfinite(x) or x <= 0 or x > 1e100:
            raise ValueError(
                f"{who}: threshold is {threshold!r}, but a threshold must be a number above 0 and "
                "at most 1e100. Give a threshold that is."
            )
        if float(threshold) != threshold:
            raise ValueError(
                f"{who}: threshold {threshold!r} is not exactly a double. Give a number a double "
                "holds, such as an integer up to 2^53."
            )
        call["threshold"] = repr(float(threshold))
    elif isinstance(threshold, str | pl.Expr):
        th = {"column": column_of("threshold", threshold)}
    else:
        raise TypeError(
            f"{who}: threshold takes a number, a column name or an expression, but it is "
            f"{type(threshold).__name__}. Give a number, such as threshold=500, or a column."
        )
    outer, aggs, inputs, texts = _bar_aggregates(aggregates, _BAR_HIDDEN)
    if group is not None and group in aggregates:
        raise ValueError(
            f"{who}: an aggregate is named {group!r}, which the group column takes in the "
            "output. Name it otherwise."
        )
    # Each aggregation's input columns, named here in this library's words
    # rather than by Polars' error from inside the plan.
    read = [a["column"] for a in aggs if a["column"] and not a["column"].startswith(_BAR_HIDDEN)]
    for e in inputs.values():
        read += e.meta.root_names()
    for c in read:
        if c not in in_schema:
            raise ColumnNotFoundError(
                f"{who}: an aggregate reads column {c!r}, which the input does not have, only "
                f"{in_schema.names()}. Correct the column's name, or add the column to the "
                f"input."
            )
    computed.update(inputs)
    call["aggregates"] = ";".join(texts)
    spans: dict[str, Any] = {}
    for key, value in (
        ("gap_cap", gap_cap),
        ("max_span", max_span),
        ("restart_after_step_back", restart_after_step_back),
    ):
        x, text = _restart_setting(value, clock_dtype, who, clock, key)
        # An infinite span is no cut, as a spec reads it: left out.
        if x is not None and not (isinstance(x, float) and math.isinf(x)):
            spans[key] = x
    if step_back != "error":
        call["on_step_back"] = step_back
    config = {
        "kind": kind,
        "clock": clock,
        "threshold": th,
        "quantity": q_col,
        "group": group,
        "weight": weight,
        "session": session,
        **spans,
        **({"on_step_back": step_back} if step_back != "error" else {}),
        "keep_partial": partial == "keep",
        "monotone": group_close == "monotone",
        "max_state_bytes": int(max_state_bytes),
        "max_total_bytes": int(max_total_bytes),
        "aggregates": aggs,
        "call": call,
    }
    config_json = json.dumps(config)
    needed = [clock, group, weight, session, q_col, th.get("column")]
    needed += [a["column"] for a in aggs]
    keep_cols: list[str] = []
    for c in needed:
        if c is not None and c not in keep_cols:
            keep_cols.append(c)
    prepared = lazy.with_columns(**computed) if computed else lazy
    prepared = prepared.select(keep_cols)
    rows = _check_chunk_size(chunk_size, who) or _native.default_chunk_size()
    # The two plan checks a bank makes of its input, as `refresh_time`
    # makes them: the order, and a spent single-use source.
    plan_text = _plan_text(lazy)
    _warn_if_order_unspecified(
        lazy, who, plan_text, reads="a bar is a run of rows in row order", before="the bars"
    )
    python_scan = _is_python_scan(lazy, plan_text)
    loaded = _read_state(load_state) if load_state is not None else None
    save_path = _save_path(save_state, who)
    empty = pl.DataFrame(schema=prepared.collect_schema())

    def build() -> _native.Bars:
        if loaded is not None:
            return _native.Bars.load_bytes(loaded, config_json, empty)
        return _native.Bars(config_json, empty)

    fixed = [c for c in ([group] if group is not None else [])]
    fixed += ["bar", "time_open", "time_close", "time_known", "thresholds"]
    fixed += ["carry"] if kind == "sum" else []
    fixed += ["complete"]
    finals = [pl.col(c) for c in fixed] + [
        _formula.from_tree(tree).alias(name) for name, tree in outer
    ]

    def finish(out: pl.DataFrame) -> pl.DataFrame:
        return out.select(finals)

    schema = finish(build().feed(empty)).schema

    # A frame in is a frame out: collected whole, so slices bound nothing.
    eager = not isinstance(lf, pl.LazyFrame)

    def source(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        # The slice counts bars, the output's rows: under it the run stops
        # at the row that gave the last bar wanted, so a saved state goes on
        # from there whatever the chunk size.
        this_run = _source_started()
        b = build()
        seen = 0
        read = 0

        def emit(out: pl.DataFrame) -> pl.DataFrame:
            for notice in b.take_notices():
                warnings.warn(ReadinessWarning(notice), stacklevel=_user_stacklevel())
            out = finish(out)
            if predicate is not None:
                out = out.filter(predicate)
            if with_columns is not None:
                out = out.select(with_columns)
            return out

        sliced = False
        for chunk in prepared.collect_batches(chunk_size=rows, maintain_order=True):
            read += chunk.height
            out = b.feed(chunk, None if n_rows is None else n_rows - seen)
            seen += out.height
            yield from _in_morsels(emit(out), eager=eager)
            if n_rows is not None and seen >= n_rows:
                sliced = True
                break
        if final and not sliced:
            # Under a slice, only the open bars it still wants: the rest
            # stay open, in the state too, so the state is the state after
            # the last bar returned.
            out = b.finish(None if n_rows is None else n_rows - seen)
            yield from _in_morsels(emit(out), eager=eager)
        for notice in b.take_step_back_notices():
            warnings.warn(ReadinessWarning(notice), stacklevel=_user_stacklevel())
        if save_path is not None:
            b.save(save_path)
        if python_scan and read == 0 and n_rows != 0 and not _sources_ran_since(this_run):
            _warn_spent_source(who, "the query")

    plan = register_io_source(
        source,
        schema=schema,
        validate_schema=True,
        is_pure=save_path is None,
        **_explain_named(f"bars: kind={kind}"),
    )
    return plan if isinstance(lf, pl.LazyFrame) else plan.collect()


#: What :func:`merge` takes as its inputs: frames by position, or one mapping
#: of each input's name to its frame.
_Frame = pl.LazyFrame | pl.DataFrame


@overload
def merge(
    *frames: pl.DataFrame,
    clock: str,
    source: str = "source",
    group: str | None = None,
    carry: str | Sequence[str] = (),
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] = "error",
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    group_close: str | Sequence[str] | None = None,
    group_idle: float | Duration | None = None,
    group_close_on: str | None = None,
) -> pl.DataFrame: ...


@overload
def merge(
    *frames: pl.LazyFrame,
    clock: str,
    source: str = "source",
    group: str | None = None,
    carry: str | Sequence[str] = (),
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] = "error",
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    group_close: str | Sequence[str] | None = None,
    group_idle: float | Duration | None = None,
    group_close_on: str | None = None,
) -> pl.LazyFrame: ...


@overload
def merge(
    frames: Mapping[str, pl.DataFrame],
    /,
    *,
    clock: str,
    source: str = "source",
    group: str | None = None,
    carry: str | Sequence[str] = (),
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] = "error",
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    group_close: str | Sequence[str] | None = None,
    group_idle: float | Duration | None = None,
    group_close_on: str | None = None,
) -> pl.DataFrame: ...


@overload
def merge(
    frames: Mapping[str, pl.LazyFrame],
    /,
    *,
    clock: str,
    source: str = "source",
    group: str | None = None,
    carry: str | Sequence[str] = (),
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] = "error",
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    group_close: str | Sequence[str] | None = None,
    group_idle: float | Duration | None = None,
    group_close_on: str | None = None,
) -> pl.LazyFrame: ...


@overload
def merge(
    *frames: pl.LazyFrame | pl.DataFrame | Mapping[str, pl.LazyFrame | pl.DataFrame],
    clock: str,
    source: str = "source",
    group: str | None = None,
    carry: str | Sequence[str] = (),
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] = "error",
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    group_close: str | Sequence[str] | None = None,
    group_idle: float | Duration | None = None,
    group_close_on: str | None = None,
) -> pl.LazyFrame | pl.DataFrame: ...


def merge(
    *frames: pl.LazyFrame | pl.DataFrame | Mapping[str, pl.LazyFrame | pl.DataFrame],
    clock: str,
    source: str = "source",
    group: str | None = None,
    carry: str | Sequence[str] = (),
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] = "error",
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    group_close: str | Sequence[str] | None = None,
    group_idle: float | Duration | None = None,
    group_close_on: str | None = None,
) -> pl.LazyFrame | pl.DataFrame:
    """Merge multiple clock-ordered streams into one clock-ordered stream without dropping rows.

    Use it to feed a :class:`~rheon.polars.ModelBank` or :func:`with_windows`
    from separate feeds (such as quotes, trades, and events) while tagging each
    row with its stream name and optionally carrying values forward with their
    age. To sample asynchronous series onto a synchronized grid instead, use
    :func:`refresh_time`.

    .. rubric:: Parameters

    ``*frames``
        Clock-ordered ``LazyFrame`` or ``DataFrame`` inputs (each sorted across
        all its rows, including across groups). Pass either positional frames
        (tagged ``"0"``, ``"1"``, …) or a single mapping of stream name to
        frame. Listing order breaks timestamp ties (see Notes).
    ``clock``
        Clock column present in every stream with matching dtype, unit, and
        time zone (integer, float, ``Datetime``, ``Date``, or ``Duration``).
        Temporal clocks are compared in exact integer steps.
    ``source``
        Name of the added string column tagging each row's input stream.
        Default ``"source"``.
    ``group``
        Optional grouping column present in every stream; merged per-group
        clock order is validated and ``carry`` fills independently per group.
        Default ``None``.
    ``carry``
        Column name or sequence of column names to forward-fill across merged
        rows (within ``group`` when set), adding ``<c>_age`` columns alongside.
        Default ``()``.
    ``restart_after_step_back``
        Optional non-negative threshold (numeric clock units or temporal
        duration) above which a stream step-back starts a new epoch rather than
        following ``on_step_back``. Default ``None``.
    ``on_step_back``
        Policy for strict step-backs not exceeding
        ``restart_after_step_back``: ``"error"`` (default) refuses the row;
        ``"skip"`` drops the stale row, records per-group drop counts in state,
        and emits one :class:`~rheon.ReadinessWarning` per run when any row is
        dropped.
    ``chunk_size``
        Rows read per chunk from each stream (at least ``1``). Default ``None``
        uses the library default; does not affect output.
    ``load_state``
        Optional saved state path or bytes (for example from
        :func:`load_checkpoint`) read when building the query. Must match
        stream names and order, ``clock``, ``group``, ``carry``, clock dtype,
        and ``group_close``. Default ``None``.
    ``save_state``
        Optional path to atomically save merge state once the streams or output
        slice finish. Default ``None``.
    ``max_total_bytes``
        Maximum host memory across open group states (``float("inf")`` for
        unbounded). Default ``None`` warns at 512 MiB and 1 GiB without
        refusing; an explicit cap refuses chunks opening groups past the limit.
        Not persisted in saved state.
    ``group_close``
        ``"monotone"`` closes and drops all groups below an arriving greater
        ``group`` key (bounding memory on growing keys such as dates). Keys
        must arrive in ascending order with no nulls; state saved under
        ``"monotone"`` loads only under ``"monotone"``. Default ``None``.

        ``"idle"``, ``"flag"`` or both, as a list, bound the memory of a pool
        whose keys come and go: ``"idle"`` closes a group at the first merged
        row, of any group, whose clock is more than ``group_idle`` past the
        group's last merged row; ``"flag"`` closes a group after a merged row
        its ``group_close_on`` column holds true at. A closed group's last
        clock, its carried values and its count of skipped rows are dropped,
        and its key's next row starts it as a key never seen: its order check
        and the values ``carry`` fills start over. ``"idle"`` needs the merged
        rows in clock order across groups, so a resumed run refuses a row
        behind the newest clock merged, and it is refused beside
        ``restart_after_step_back`` and ``on_step_back="skip"``.
        ``"monotone"`` is given alone.
    ``group_idle``
        Span after which ``group_close=["idle"]`` closes a group with no
        merged row: a number of clock units, or a duration on a temporal
        clock. A group closes when the clock is past its last row by more
        than this span, not at it. Default ``None``.
    ``group_close_on``
        Boolean column, in any of the inputs, that closes the row's group
        after the row under ``group_close=["flag"]``; a null reads as false,
        and an input without the column closes no group. Default ``None``.

    .. rubric:: Returns

    A ``DataFrame`` if every input is a ``DataFrame``, otherwise a
    ``LazyFrame``, containing every input row in clock order. Output columns
    are the union of input columns (in first-seen order), ``source``, and for
    each ``carry`` column ``c``:

    ``<c>_age``
        Row clock minus the clock of the row that supplied ``c`` (``Duration``
        on a temporal clock; ``0`` when the row supplied its own value; null
        where ``c`` is null).

    Columns absent from a stream are null on its rows unless listed in
    ``carry``.

    .. rubric:: Raises

    :class:`~rheon.ColumnNotFoundError`
        ``clock`` or ``group`` missing from a stream, or a ``carry`` column
        absent from every stream.
    :class:`~rheon.WrongTypeError`
        Invalid or mismatched ``clock`` dtypes/units/time zones, mismatched
        shared-column dtypes, ``UInt128`` columns, non-string stream/``carry``
        names, or non-frame inputs.
    ``ValueError``
        No streams, duplicate names, colliding ``source`` / ``<c>_age`` column
        names, invalid settings or incompatible ``load_state``, or execution-
        time errors (null/non-finite clock, refused step-back, or monotone
        group violation; wrapped in ``polars.exceptions.ComputeError`` on
        py-polars 1.x).
    ``FileNotFoundError``, ``IsADirectoryError``
        Missing state file / directory, or directory passed as state file path.

    .. rubric:: Examples

    .. code-block:: python

        quotes = pl.DataFrame({"t": [1.0, 2.0, 4.0], "bid": [9.9, 10.0, 10.1]})
        trades = pl.DataFrame({"t": [2.0, 3.0], "price": [10.05, 10.2]})
        merged = rp.stream.merge({"quotes": quotes, "trades": trades}, clock="t")
        for row in merged.rows():          # (t, bid, price, source)
            print(row)

    .. code-block:: text

        (1.0, 9.9, None, 'quotes')
        (2.0, 10.0, None, 'quotes')
        (2.0, None, 10.05, 'trades')
        (3.0, None, 10.2, 'trades')
        (4.0, 10.1, None, 'quotes')

    .. rubric:: See also

    - :func:`refresh_time`, to align asynchronous series on a common grid.
    - Polars ``merge_sorted``, for merging two already-sorted frames on one key.
    - `Merge streams by the clock
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/merge-streams-by-the-clock.md>`_.

    .. rubric:: Notes

    **Ordering and memory.** Rows emerge in stable clock order—equivalent to
    ``pl.concat(frames, how="diagonal").sort(clock, maintain_order=True)``—using
    a k-way heap that holds one chunk per stream plus one output chunk,
    invariant to ``chunk_size``. At identical timestamps, streams appear in
    input listing order and each stream preserves its own row order. Under
    ``restart_after_step_back``, each stream counts its own resets so its
    ``k``-th epoch aligns with every other stream's ``k``-th epoch; use only
    when every stream has rows in every epoch.

    **Carrying values forward.** Each ``carry`` column behaves like a backward
    as-of join in merged row order: listing quotes before trades gives exact-
    timestamp matches (``bid_age == 0``), while listing trades before quotes
    carries only strictly earlier quotes (``bid_age > 0``). Filter staleness in
    Polars (e.g., ``pl.col("bid_age") <= pl.duration(seconds=1)``). Carried
    values reset across ``restart_after_step_back`` boundaries.

    **Resuming and warnings.** ``save_state`` holds back rows at the final
    timestamp so a resumed run interleaves any late-arriving ties in their
    exact position; under ``.head(n)``, nothing is held back and each stream
    reads only through its last emitted row. Issues
    :class:`~rheon.polars.OrderNotGuaranteedWarning` if an upstream query drops
    row order, and :class:`~rheon.polars.ConsumedSourceWarning` if a Python
    scan finishes with zero rows.
    """
    who = "rp.stream.merge"
    named = _merge_inputs(frames, who)
    names = [n for n, _ in named]
    lazies = [f.lazy() for _, f in named]
    schemas = [lz.collect_schema() for lz in lazies]
    for schema in schemas:
        # Every column of a chunk crosses to the extension, which cannot
        # take a `UInt128` one in.
        _refuse_uint128(schema, who, (clock,))
    restart, restart_text = _restart_setting(
        restart_after_step_back, next((s[clock] for s in schemas if clock in s), None), who, clock
    )
    rows = _check_chunk_size(chunk_size, who) or _native.default_chunk_size()
    # Read now, as a bank's `load_state` is: a plan collected twice goes on
    # from the same state, whatever the file holds by then.
    loaded = _read_state(load_state) if load_state is not None else None
    save_path = _save_path(save_state, who)
    empties = [pl.DataFrame(schema=s) for s in schemas]
    carried = [carry] if isinstance(carry, str) else list(carry)
    for c in carried:
        if not isinstance(c, str):
            raise WrongTypeError(
                f"{who}: carry must name columns, but it holds {c!r}, of type "
                f"{type(c).__name__}. Name each column to carry as text, as in carry=['bid']."
            )
    skip_step_back = _check_on_step_back(on_step_back, who) == "skip"
    monotone, group_idle_json, close_on = _merge_closes(
        who, group, group_close, group_idle, group_close_on
    )
    settings = (
        clock,
        source,
        group,
        restart,
        restart_text,
        carried,
        skip_step_back,
        max_total_bytes,
        monotone,
        group_idle_json,
        close_on,
    )

    def build() -> _native.Merge:
        if loaded is not None:
            return _native.Merge.load_bytes(loaded, names, empties, *settings)
        return _native.Merge(names, empties, *settings)

    # Built once now, so a stream without the clock, two clocks that do not
    # compare and a state that does not fit are reported while the plan is
    # built, as polars reports its own schema errors.
    schema = build().empty().schema
    # Both plan checks a bank makes of its input, made of each stream: the
    # order, and a spent single-use source (a merged stream missing one of
    # its streams would look like a quiet stream).
    python_scans: list[bool] = []
    for name, lz in zip(names, lazies, strict=True):
        text = _plan_text(lz)
        _warn_if_order_unspecified(
            lz,
            f"{who} (stream {name!r})",
            text,
            reads="the merge reads each stream in row order",
            before="the merge",
        )
        python_scans.append(_is_python_scan(lz, text))

    # Frames only in is a frame out: collected whole, so slices bound nothing.
    eager = all(isinstance(f, pl.DataFrame) for _, f in named)

    def source_fn(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        # Polars does not re-apply the three pushdowns after a Python
        # source, so each is honoured here (`_frame.py` explains the order).
        # The slice counts *output* rows, and the merge reads each stream
        # only up to its last row returned, so a state saved there is the
        # state after the rows returned, whatever the chunk size.
        this_run = _source_started()
        plans = lazies
        if with_columns is not None and loaded is None and save_path is None:
            # A projection reaches each stream when no state is loaded or
            # saved (the rows a state holds are the streams' whole rows): the
            # columns asked for, the clock, the group and each carried one.
            wanted = {*with_columns, clock, *carried}
            if group is not None:
                wanted.add(group)
            plans = [
                lz.select([c for c in sc.names() if c in wanted])
                for lz, sc in zip(lazies, schemas, strict=True)
            ]
            m = _native.Merge(
                names,
                [
                    pl.DataFrame(schema=pl.Schema({c: sc[c] for c in sc.names() if c in wanted}))
                    for sc in schemas
                ],
                *settings,
            )
        else:
            m = build()
        # A run that saves its state holds the rows at the last clock it
        # read, for the next part of the streams; a slice holds nothing, so
        # each stream resumes after its rows the slice returned.
        hold = save_path is not None and n_rows is None
        batches: list[Iterator[pl.DataFrame] | None] = [None] * len(lazies)
        read = [0] * len(lazies)
        ended = [False] * len(lazies)
        seen = 0

        def emit(out: pl.DataFrame) -> pl.DataFrame:
            if predicate is not None:
                out = out.filter(predicate)
            if with_columns is not None:
                out = out.select(with_columns)
            return out

        while n_rows is None or seen < n_rows:
            # At most a chunk's rows a pull: the output is a chunk at a time
            # beside the one chunk of each stream the merge holds.
            cap = rows if n_rows is None else min(rows, n_rows - seen)
            out, want = m.pull(cap, hold)
            seen += out.height
            if out.height:
                yield from _in_morsels(emit(out), eager=eager)
            # A slice met reads no further: the stream the merge asks for
            # next may hold a row past it, which the slice must not read
            # (review 2026-11-23, MERGE-1).
            if n_rows is not None and seen >= n_rows:
                break
            if want is None and out.height < cap:
                break
            if want is None:
                continue
            if batches[want] is None:
                batches[want] = plans[want].collect_batches(chunk_size=rows, maintain_order=True)
            chunk = next(batches[want], None)  # type: ignore[arg-type]
            if chunk is None:
                ended[want] = True
                m.end(want)
            else:
                read[want] += chunk.height
                m.push(want, chunk)
        # Reached once the streams are read, or the slice is: not on a run
        # the caller abandons, nor one the merge ended with an error.
        for notice in m.take_notices():
            warnings.warn(ReadinessWarning(notice), stacklevel=_user_stacklevel())
        if save_path is not None:
            m.save(save_path)
        # A stream read to its end with no row, from a Python scan: named.
        if not _sources_ran_since(this_run):
            for name, scan, n, done in zip(names, python_scans, read, ended, strict=True):
                if scan and done and n == 0:
                    _warn_spent_source(who, f"stream {name!r}")

    plan = register_io_source(
        source_fn,
        schema=schema,
        validate_schema=True,
        is_pure=save_path is None,
        **_explain_named(f"merge: {len(names)} stream(s)"),
    )
    return plan.collect() if eager else plan


def _merge_inputs(frames: tuple[Any, ...], who: str) -> list[tuple[str, _Frame]]:
    """:func:`merge`'s streams, each with its name: one mapping's items, or
    the frames by position, named by it."""
    if len(frames) == 1 and isinstance(frames[0], Mapping):
        items = list(frames[0].items())
        for name, _ in items:
            if not isinstance(name, str):
                raise WrongTypeError(
                    f"{who}: a stream's name must be text, but one is {name!r}. Name each "
                    "stream with a str, as in {'quotes': quotes, 'trades': trades}."
                )
    else:
        items = [(str(i), f) for i, f in enumerate(frames)]
    for name, f in items:
        if not isinstance(f, pl.LazyFrame | pl.DataFrame):
            raise WrongTypeError(
                f"{who}: stream {name!r} is a {type(f).__name__}, not a frame. Pass each stream "
                "as a LazyFrame or a DataFrame, by position or in one dict of name to frame."
            )
    return items


_I128_MAX = (1 << 127) - 1


def _restart_setting(
    value: Any,
    dtype: pl.DataType | None,
    who: str,
    clock: str,
    key: str = "restart_after_step_back",
) -> tuple[int | float | None, str | None]:
    """``restart_after_step_back``, or another span of the clock named by
    ``key``, in the clock's units, integer nanoseconds on a temporal clock,
    and as the message names it; ``(None, None)`` left out."""
    restart = key == "restart_after_step_back"
    what = (
        "the smallest step back that starts a stream again"
        if restart
        else "a span of the clock's units"
    )
    if value is None:
        return None, None
    if dtype is not None and isinstance(dtype, pl.Time):
        # Said by the extension, with the rest of the clock's refusals.
        return None, None
    temporal = dtype is not None and dtype.is_temporal()
    duration = isinstance(value, timedelta | str | pl.Expr)
    if temporal:
        if not duration:
            raise ValueError(
                f"{who}: clock column {clock!r} is {dtype}, a temporal clock, so {key} must be a "
                f'duration, but it is {value!r}. Give {key} as a duration, such as "1h", '
                "timedelta(hours=1) or pl.duration(hours=1)."
            )
        text = duration_text(value, who, key)
        try:
            ns = parse_duration(text)
        except ValueError as e:
            raise ValueError(f"{who}: {key} {e}") from None
        if ns < 0:
            raise ValueError(
                f"{who}: {key} must be 0 or more, but it is {text}. Set it to a duration of 0 or "
                "more, or leave it out."
            )
        return int(ns), str(text)
    if duration:
        raise ValueError(
            f"{who}: {key} is a duration, but clock column {clock!r} is "
            f"{dtype if dtype is not None else 'not there'}, which has no unit to measure it in. "
            f"Give {key} as a number of the clock's units, or use a temporal clock."
        )
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise WrongTypeError(
            f"{who}: {key} must be a number on numeric clock column {clock!r}, but its type is "
            f"{type(value).__name__}. Set it to {what}, such as 3600."
        )
    if isinstance(value, numbers.Integral):
        n = int(value)
        if n < 0:
            raise ValueError(
                f"{who}: {key} must be 0 or more, but it is {value!r}. Set it to {what}, or leave "
                f"it out{' to refuse every step back' if restart else ''}."
            )
        if n <= _I128_MAX:
            return n, str(n)
        try:
            return float(n), str(n)
        except OverflowError:
            return math.inf, str(n)
    x = float(value)
    if math.isnan(x) or x < 0:
        raise ValueError(
            f"{who}: {key} must be 0 or more, but it is {value!r}. Set it to {what}, or leave it "
            f"out{' to refuse every step back' if restart else ''}."
        )
    return x, ("inf" if math.isinf(x) else repr(value) if isinstance(value, float) else str(value))


def _check_on_step_back(value: Any, who: str) -> Literal["error", "skip"]:
    """Validate ``on_step_back``: must be ``"error"`` or ``"skip"``."""
    if not isinstance(value, str):
        raise WrongTypeError(
            f'{who}: on_step_back must be "error" or "skip", but it is {value!r} '
            f'({type(value).__name__}). Set on_step_back to "error" or "skip".'
        )
    if value not in ("error", "skip"):
        raise ValueError(
            f'{who}: on_step_back must be "error" or "skip", but it is {value!r}. Set '
            'on_step_back to "error" to refuse step-backs, or "skip" to skip stale rows.'
        )
    return value  # type: ignore[return-value]


#: The clock keywords ``like=`` takes from a spec, and refuses beside it.
def _merge_closes(
    who: str,
    group: str | None,
    group_close: str | Sequence[str] | None,
    group_idle: float | Duration | None,
    group_close_on: str | None,
) -> tuple[bool, str | None, str | None]:
    """``merge``'s ``group_close``, ``group_idle`` and ``group_close_on``: the
    monotone close, ``group_idle`` as the JSON of a span, and the flag column."""
    if group_close == "monotone":
        if group is None:
            msg = (
                f'{who}: group_close="monotone" closes each group when a greater key arrives, '
                "but no group is given. Give group, or leave out group_close."
            )
            raise ValueError(msg)
        if group_idle is not None or group_close_on is not None:
            given = "group_idle" if group_idle is not None else "group_close_on"
            msg = (
                f'{who}: {given} is given, but group_close="monotone" reads none: it closes '
                f"each group when a greater key arrives. Leave out {given}, or give group_close "
                '"idle" or "flag".'
            )
            raise ValueError(msg)
        return True, None, None
    config = _window_closes(who, group_close, group_idle, group_close_on)
    words: list[str] = config.get("group_close", [])
    if group_close is not None:
        if not words:
            msg = (
                f"{who}: group_close is an empty list, which names no rule to close a group "
                'by. Name "idle", "flag" or both, or leave out group_close.'
            )
            raise ValueError(msg)
        for i, w in enumerate(words):
            if w == "monotone":
                msg = (
                    f'{who}: group_close holds "monotone" beside {words!r}, but "monotone" '
                    "closes every group but the greatest key's as that key arrives, so it is "
                    'given alone. Give "monotone" alone, or "idle" and "flag".'
                )
                raise ValueError(msg)
            if w not in ("idle", "flag"):
                msg = (
                    f'{who}: group_close must be "monotone", "idle", "flag" or a list of '
                    f'"idle" and "flag", or None, but it holds {w!r}. Set it to one of those, '
                    "or leave it out."
                )
                raise ValueError(msg)
            if w in words[:i]:
                msg = f"{who}: group_close names {w!r} twice. Name each rule once."
                raise ValueError(msg)
        if group is None:
            msg = (
                f"{who}: group_close={words!r} closes a group, but no group is given, so every "
                "row belongs to one group. Give group, or leave out group_close."
            )
            raise ValueError(msg)
    for word, key in (("idle", "group_idle"), ("flag", "group_close_on")):
        named = key in config
        if named != (word in words):
            msg = (
                f'{who}: {key} is given, but group_close does not name "{word}", so it would '
                f'be read by no rule. Add "{word}" to group_close, or leave out {key}.'
                if named
                else f'{who}: group_close names "{word}", but {key} is not given. Give {key}.'
            )
            raise ValueError(msg)
    idle = config.get("group_idle")
    return False, None if idle is None else json.dumps(idle), config.get("group_close_on")


def _window_closes(
    who: str,
    group_close: str | Sequence[str] | None,
    group_idle: float | Duration | None,
    group_close_on: str | None,
) -> dict[str, Any]:
    """``group_close``, ``group_idle`` and ``group_close_on`` as the call's
    config holds them; the extension checks what they say."""
    out: dict[str, Any] = {}
    for key, value in (
        ("group_close", group_close),
        ("group_idle", group_idle),
        ("group_close_on", group_close_on),
    ):
        if isinstance(value, pl.Expr) and key != "group_idle":
            raise TypeError(
                f"{who}: {key} takes "
                + ("a word or a list of words" if key == "group_close" else "a column name")
                + f", not an expression. For an output column named {key!r}, name the "
                f"expression with .alias({key!r}) and pass it by position."
            )
    if group_close is not None:
        words = [group_close] if isinstance(group_close, str) else group_close
        if not isinstance(words, Sequence) or not all(isinstance(w, str) for w in words):
            raise TypeError(
                f'{who}: group_close takes "idle", "flag" or a list of them, but it is '
                f'{group_close!r}. Give it as "idle" or ["idle", "flag"].'
            )
        out["group_close"] = list(words)
    if group_idle is not None:
        if isinstance(group_idle, pl.Expr):
            try:
                group_idle = duration_text(group_idle, who, "group_idle")
            except (TypeError, ValueError):
                raise TypeError(
                    f"{who}: group_idle takes a number or a duration, but it is given an "
                    'expression that is not one duration reading no column. Give it as "30m" '
                    "or pl.duration(minutes=30), or, for an output column named 'group_idle', "
                    "name the expression with .alias('group_idle') and pass it by position."
                ) from None
        out["group_idle"] = _clock_value(group_idle, who, "group_idle")
    if group_close_on is not None:
        if not isinstance(group_close_on, str):
            raise TypeError(
                f"{who}: group_close_on takes a column name, but it is {group_close_on!r}. "
                "Name the Boolean column as text, as in group_close_on='filled'."
            )
        out["group_close_on"] = group_close_on
    return out


_CLOCK_KEYS = (
    "clock",
    "gap_cap",
    "restart_after_step_back",
    "on_step_back",
    "session",
    "session_gap",
    "group",
)


def _clock_value(value: Any, who: str, key: str) -> Any:
    """A clock quantity as the JSON the Rust side reads: a duration as its
    text, an infinity as ``"inf"``, NaN refused."""
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        x = float(value)
        if math.isnan(x):
            raise ValueError(
                f"{who}: {key} is NaN, which is no number of clock units. Set {key} to a number "
                "or a duration."
            )
        return ("inf" if x > 0 else "-inf") if math.isinf(x) else value
    return duration_text(value, who, key)


#: The package's directory: a warning skips its frames, so it names the
#: caller's line through any wrapper (the frame namespace's method).
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


#: The clock keywords of ``with_windows``, reserved: not output names.
_WINDOW_KEYS = (
    "clock",
    "gap_cap",
    "restart_after_step_back",
    "on_step_back",
    "session",
    "session_gap",
    "group",
)


def _formulas(who: str, exprs: tuple[Any, ...], named: dict[str, Any]) -> list[dict[str, Any]]:
    """The call's expressions as named trees: a keyword names its expression,
    a positional one is named by its alias."""
    out: list[dict[str, Any]] = []
    for e in exprs:
        if not isinstance(e, pl.Expr):
            raise TypeError(
                f"{who}: each value passed by position must be a Polars expression (a column "
                f"computation, "
                f'such as pl.col("x") + 1) over the window operators, but one is of type '
                f"{type(e).__name__}. "
                'Pass expressions such as rp.ops.ewm_mean("x", half_life=10).alias("m"), or name '
                'each as a keyword, as in with_windows(m=rp.ops.ewm_mean("x", half_life=10)).'
            )
        tree = _formula.to_tree(e, who)
        name = e.meta.output_name()
        if name.startswith(_formula.PREFIX):
            raise ValueError(
                f"{who}: an expression has no name of its own, only its window operator's. "
                f'Name it with .alias("...") or as a keyword, as in with_windows(name=expr).'
            )
        out.append({"name": name, "tree": tree})
    for name, e in named.items():
        if name in _RENAMED_KEYWORDS:
            new = _RENAMED_KEYWORDS[name]
            raise TypeError(f"{who}: {name} was renamed {new}. Use {new} instead.")
        # Only the old name of one of this call's own keywords is refused: any
        # other old name of a spec's parameter, such as `window`, is a valid
        # output column, which was refused (task 352).
        if name in _RENAMED and _RENAMED[name] in _WINDOW_KEYS:
            raise TypeError(
                f"{who}: {name} was renamed {_RENAMED[name]}. Use {_RENAMED[name]} instead."
            )
        if not isinstance(e, pl.Expr):
            raise TypeError(
                f"{who}: the keyword {name} names an output column, so it must be a pl.Expr "
                f"over the window operators, but it is of type {type(e).__name__} ({e!r}). "
                "Pass an expression such as rp.ops.ewm_mean(...)."
            )
        out.append({"name": name, "tree": _formula.to_tree(e, who)})
    for f in out:
        if not _formula.operators(f["tree"]) and not _formula.holds_invert(f["tree"]):
            raise ValueError(
                f"{who}: {f['name']!r} holds no window operator, so it reads only its own row. "
                "Compute it with Polars' with_columns instead."
            )
    # A run of inverts alone is a run: it computes on an empty core, as a
    # run of row operators alone does (review 584, P2-6).
    return out


@overload
def with_windows(
    lf: pl.LazyFrame,
    *exprs: pl.Expr,
    clock: str | None = None,
    gap_cap: float | Duration | None = None,
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] | None = None,
    session: str | None = None,
    session_gap: float | Duration | None = None,
    group: str | None = None,
    like: dict[str, Any] | None = None,
    group_close: str | Sequence[str] | None = None,
    group_idle: float | Duration | None = None,
    group_close_on: str | None = None,
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    **named: pl.Expr,
) -> pl.LazyFrame: ...


@overload
def with_windows(
    lf: pl.DataFrame,
    *exprs: pl.Expr,
    clock: str | None = None,
    gap_cap: float | Duration | None = None,
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] | None = None,
    session: str | None = None,
    session_gap: float | Duration | None = None,
    group: str | None = None,
    like: dict[str, Any] | None = None,
    group_close: str | Sequence[str] | None = None,
    group_idle: float | Duration | None = None,
    group_close_on: str | None = None,
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    **named: pl.Expr,
) -> pl.DataFrame: ...


def with_windows(
    lf: pl.LazyFrame | pl.DataFrame,
    *exprs: pl.Expr,
    clock: str | None = None,
    gap_cap: float | Duration | None = None,
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] | None = None,
    session: str | None = None,
    session_gap: float | Duration | None = None,
    group: str | None = None,
    like: dict[str, Any] | None = None,
    group_close: str | Sequence[str] | None = None,
    group_idle: float | Duration | None = None,
    group_close_on: str | None = None,
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    **named: pl.Expr,
) -> pl.LazyFrame | pl.DataFrame:
    """Add columns of formulas over streaming window and row operators in one pass.

    Use it like Polars ``with_columns`` to build trailing or forward features
    and targets from :mod:`rheon.polars.ops` while holding only bounded window
    state in memory. For purely row-local expressions with no streaming
    operator, use Polars ``with_columns``. Specs also accept forward-window
    formulas directly as targets inside :class:`~rheon.polars.ModelBank`.

    .. rubric:: Parameters

    ``lf``
        Input ``LazyFrame`` or ``DataFrame`` sorted globally in clock order.
    ``*exprs``
        Positional formulas, each named via ``.alias()``.
    ``clock``
        Optional clock column. Default ``None`` counts one unit per row.
    ``gap_cap``
        Maximum clock step within a continuous stretch (required when ``clock``
        is set); longer steps cause a clock break closing open windows. Accepts
        numeric clock units or a temporal duration (``"5m"``, ``timedelta``, or
        ``pl.duration(minutes=5)``).
    ``restart_after_step_back``
        Optional threshold (same units as ``gap_cap``; requires ``clock``)
        above which a clock step-back resets every window; smaller step-backs
        follow ``on_step_back``. Default ``None``.
    ``on_step_back``
        Policy for strict step-backs not exceeding
        ``restart_after_step_back``: ``"error"`` (default when ``None``)
        refuses the row; ``"skip"`` keeps the stale row in the output with null
        formula columns without feeding it into any operator or advancing the
        clock, persists per-group drop counts in state, and emits one
        :class:`~rheon.ReadinessWarning` per run when any row is skipped.
        ``"skip"`` requires ``clock``.
    ``session``
        Optional column whose value change closes open windows.
    ``session_gap``
        Set to ``"reset"`` (requires ``session``) to discard forward windows
        left open across a session change instead of cutting them. Numeric or
        duration values are refused here. Default ``None``.
    ``group``
        Optional grouping column giving each key independent clocks, sessions,
        and windows. Forward windows with ``group`` require ``clock``.
    ``like``
        Optional spec dict supplying all seven clock settings above (mutually
        exclusive with passing those keywords directly) and matching the spec's
        feature/weight acceptance rules (see Notes). Default ``None``.
    ``group_close``
        Optional rule, or list of rules, under which a group closes so the
        run's state holds only the keys still live (requires ``group``):
        ``"idle"`` closes a group at the first row of weight above 0, of any
        group, whose clock is more than ``group_idle`` past the group's last
        such row; ``"flag"`` closes a group after a row of weight above 0 its
        ``group_close_on`` column holds true at. A closed group's open
        windows end as at a gap past ``gap_cap``, its state is dropped, and
        its key's next row starts it fresh: every operator, ``increment``,
        ``tick_sign``, ``run_length`` and ``ewm_profile`` included (they
        carry across a ``gap_cap`` cut), starts over. Rows of weight 0 close
        nothing. Not with a cross-group operator or ``on_step_back="skip"``.
        Default ``None`` closes no group.
    ``group_idle``
        Span after which ``group_close=["idle"]`` closes a group with no row
        of weight above 0, in clock units or as a duration (read exactly, in
        nanoseconds, on a temporal clock); a step of exactly the span is not
        past it. Requires ``clock``, and refuses ``restart_after_step_back``:
        the rows must be in clock order across the groups.
    ``group_close_on``
        Boolean column whose true rows close their group under
        ``group_close=["flag"]``, the row itself still read and counted;
        null reads as false.
    ``chunk_size``
        Rows read per chunk (at least ``1``). Default ``None`` uses the library
        default; does not affect output.
    ``load_state``
        Optional saved state path or bytes (for example from
        :func:`load_checkpoint`) read when building the query. Default ``None``.
    ``save_state``
        Optional path to atomically save operator state and pending lookahead
        rows when input or slice ends. Default ``None``.
    ``max_total_bytes``
        Maximum host memory across open group states (``float("inf")`` for
        unbounded). Default ``None`` warns at 512 MiB and 1 GiB without
        refusing; an explicit cap refuses chunks opening groups past the limit
        and bounds every operator's ``max_state_bytes``. Not saved in state.
    ``**named``
        Output formulas named by keyword. Because the keywords above
        configure the call, pass an output column sharing one of their names
        positionally via ``.alias()``.

    Each formula combines operators from :mod:`rheon.polars.ops` (or
    :func:`rheon.polars.ops.invert`) with element-wise Polars expressions
    (columns, literals, arithmetic, comparisons, boolean ops, ``log``, ``exp``,
    ``abs``, ``sqrt``, ``pow``, ``clip``, ``fill_null``, ``is_null``,
    ``is_not_null``, ``when/then/otherwise``, ``cast``, ``alias``). Chunk-
    dependent Polars expressions (``shift``, rolling, cumulative, ``over``,
    aggregations) are refused when building the query.

    .. rubric:: Returns

    The same frame type as ``lf``, keeping all input columns in order followed
    by one column per formula. Rows emerge in input order once every window
    over them closes; unresolved windows at end of input emit null unless
    ``save_state`` holds them for a resumed run.

    .. rubric:: Raises

    ``TypeError``
        Non-expression formula, expression passed to ``clock`` / ``session`` /
        ``group``, invalid duration expression, deprecated keyword alias, or
        invalid ``like``.
    :class:`~rheon.RefusedValueError`
        Clock keywords supplied alongside ``like``.
    :class:`~rheon.WrongTypeError`
        Unsupported operator input dtype or ``UInt128`` column in ``lf``.
    ``ValueError``
        Invalid operator/clock configuration, formula without any operator or
        :func:`~rheon.polars.ops.invert`, unnamed positional formula, colliding
        output names, ``chunk_size < 1``, incompatible ``load_state``, or
        execution-time clock step-back / mismatched resume input (wrapped in
        ``polars.exceptions.ComputeError`` on py-polars 1.x).
    ``FileNotFoundError``, ``IsADirectoryError``
        Missing state file / directory, or directory passed as state file path.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 5.0, 6.0], "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
        out = rp.stream.with_windows(
            rows,
            trend=pl.col("x") - rp.ops.ewm_mean("x", half_life=1.0),   # x above its trailing mean
            ahead=rp.ops.ewm_sum("x", half_life=float("inf"), window_size=1.0, reverse=True),
            clock="t", gap_cap=2.0,                    # the gap from 2 to 5 is a clock break
        )
        print(out["trend"].round(4).to_list())   # 0 at row 3: the windows start over
        print(out["ahead"].to_list())            # next unit's sum: null if cut, or past the end

    .. code-block:: text

        [0.0, 0.5, 0.75, 0.0, 0.5]
        [2.0, 3.0, None, 5.0, None]

    Over ``trades``, quotes with a ``mid`` and trades between them with a
    ``side``, a ``quantity`` and a ``price``, a trailing mean of the mid and
    forward VWAPs of all trades and of the buys. This code reads ``trades``
    from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        notional = pl.col("price") * pl.col("quantity")
        buys = pl.when(pl.col("side") == "buy")
        ahead = {"half_life": "10s", "window_size": "1m", "reverse": True, "min_samples": 1}
        out = rp.stream.with_windows(
            trades,
            mid_trend=rp.ops.ewm_mean("mid", half_life="5s", window_size="1m") - pl.col("mid"),
            fwd_vwap=rp.ops.ewm_sum(notional, half_life="10s", window_size="1m", reverse=True)
                     / rp.ops.ewm_sum("quantity", half_life="10s", window_size="1m", reverse=True),
            fwd_buy_vwap=rp.ops.ewm_sum(buys.then(notional), **ahead)
                         / rp.ops.ewm_sum(buys.then("quantity"), **ahead),
            clock="ts", gap_cap="5m", group="symbol",
        )
        print(out.height, out.columns[-3:], out["fwd_vwap"].count())

    .. code-block:: text

        3000 ['mid_trend', 'fwd_vwap', 'fwd_buy_vwap'] 2890

    .. rubric:: See also

    - :mod:`rheon.polars.ops`, the streaming operators and ``closed`` /
      ``partial`` tables.
    - ``lf.rheon.with_windows`` and ``df.rheon.with_windows``, frame-namespace
      shortcuts.
    - `Make features that look back over the stream
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/make-window-features.md>`_,
      `Make a target that looks ahead
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/make-a-target-that-looks-ahead.md>`_,
      and `Resume a window run
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/resume-a-window-run.md>`_.

    .. rubric:: Notes

    **Execution and clock semantics.** Distinct operator kernels run once in
    Rust and outer element-wise Polars expressions evaluate per chunk from a
    version-independent compact formula tree. Clock breaks (steps exceeding
    ``gap_cap``) and session changes close open windows according to each
    operator's ``partial`` policy; ``session_gap="reset"`` discards forward
    windows left open at session changes. Global clock order is also checked in
    input order, and silent groups under ``group`` are bounded by ``gap_cap``
    so lookahead memory stays bounded to one window of input chunks.

    **Spec alignment under ``like``.** Forward windows over rows a spec would
    skip (null, NaN, infinite, or magnitude-``> 1e100`` feature or weight)
    evaluate to null. When the spec names a ``weight`` column, zero-weight rows
    read backward, cross-group, profile, seasonal, and row operators at their
    arrival position (prefix order at tied timestamps) without modifying any
    state—leaving positive-weight rows the same to the bit as with zero-weight
    rows removed—while emitting null for forward windows.

    **Resuming, slices, and compatibility.** ``save_state`` persists kernel
    running sums and pending lookahead rows (flushing trailing tied stamps that
    cannot receive later rows; cut files between distinct timestamps so a
    resumed run does not collide with the last saved stamp). A state one
    release saves loads in every later release, including its stored formula
    tree. Under ``.head(n)``, input is read only through the row resolving row
    ``n``, recording consumed rows so resuming on the same unsliced input
    skips already-consumed rows and continues seamlessly; resuming on a
    subsequent file starts at the next forward stamp or new session. Issues
    :class:`~rheon.polars.OrderNotGuaranteedWarning` if an upstream query drops
    row order, and :class:`~rheon.polars.ConsumedSourceWarning` if a Python
    scan returns zero rows.
    """
    who = "with_windows"
    given = {
        "clock": clock,
        "gap_cap": gap_cap,
        "restart_after_step_back": restart_after_step_back,
        "on_step_back": on_step_back,
        "session": session,
        "session_gap": session_gap,
        "group": group,
    }
    for key, value in given.items():
        if isinstance(value, pl.Expr) and key in ("clock", "session", "group"):
            example = {"clock": "ts", "session": "day", "group": "symbol"}[key]
            raise TypeError(
                f"{who}: {key} takes a column name, but it is given an expression (a column "
                f'computation, such as pl.col("x") + 1). Give the column\'s name, as '
                f'{key}="{example}", or, for an output column named {key!r}, name the '
                f"expression with .alias({key!r}) and pass it by position."
            )
        if key == "on_step_back" and value is not None:
            if isinstance(value, pl.Expr):
                raise TypeError(
                    f'{who}: on_step_back takes "error" or "skip", not an expression. '
                    'For an output column named "on_step_back", pass it with '
                    '.alias("on_step_back") by position.'
                )
            given[key] = _check_on_step_back(value, who)
            continue
        if isinstance(value, pl.Expr):
            # gap_cap, restart_after_step_back and session_gap: each a span
            # of the clock, which takes a duration expression as a spec's
            # does (task 352), read here as its text.
            try:
                given[key] = duration_text(value, who, key)
            except (TypeError, ValueError):
                raise TypeError(
                    f"{who}: {key} takes a number or a duration, but it is given an expression "
                    f"that is not one duration reading no column. Give {key} as "
                    f'pl.duration(minutes=5) or "5m", or, for an output column named {key!r}, '
                    f"name the expression with .alias({key!r}) and pass it by position."
                ) from None
    formulas = _formulas(who, exprs, named)
    config: dict[str, Any] = {"formulas": formulas}
    config.update(_window_closes(who, group_close, group_idle, group_close_on))
    if like is not None:
        if not (isinstance(like, dict) and isinstance(like.get("features"), list)):
            raise TypeError(
                f"{who}: like must be a spec, such as rheon.spec.ewridge(...), but it is "
                f"{like!r}. Pass a spec."
            )
        clash = [k for k, v in given.items() if v is not None]
        if clash:
            raise RefusedValueError(
                f'rp.stream.with_windows: like= takes the clock settings from spec "'
                f'{like.get("name")}", but '
                f"{_and_list(clash)} {'is' if len(clash) == 1 else 'are'} given too. Leave out "
                f"{_and_list(clash)}, or like=."
            )
        # A hand-written dict with a clock key under its old name would be
        # read as not setting it (review R1, F1): refused naming the new one.
        if old := [k for k in like if k in _RENAMED]:
            raise TypeError(
                f"{who}: like= spec {like.get('name')!r}: {old[0]} was renamed "
                f"{_RENAMED[old[0]]}. Use {_RENAMED[old[0]]} in the spec."
            )
        policy = {k: like.get(k) for k in _CLOCK_KEYS}
        weight = like.get("weight")
        like_cfg: dict[str, Any] = {
            "spec": str(like.get("name")),
            "accept": [*like["features"], *([weight] if weight is not None else [])],
        }
        if weight is not None:
            like_cfg["weight"] = weight
        config["like"] = like_cfg
    else:
        policy = given
    for key, value in policy.items():
        if value is None:
            continue
        if key in ("gap_cap", "restart_after_step_back", "session_gap"):
            value = _clock_value(value, who, key)
        config[key] = value
    config_json = json.dumps(config)

    lazy = lf.lazy()
    in_schema = lazy.collect_schema()
    # Before the empty frame below crosses to the extension, which cannot
    # take a `UInt128` column in.
    _refuse_uint128(in_schema, who, (policy.get("clock"),))
    rows = _check_chunk_size(chunk_size, who) or _native.default_chunk_size()
    # The two plan checks a bank makes of its input, made here of this one's:
    # a bank after this sees only this source, and not the plan beneath it.
    plan_text = _plan_text(lazy)
    _warn_if_order_unspecified(
        lazy, who, plan_text, reads="a window is taken over rows in row order", before="the windows"
    )
    python_scan = _is_python_scan(lazy, plan_text)
    # Read now, as a bank's `load_state` is: a plan collected twice goes on
    # from the same state, whatever the file holds by then.
    loaded = _read_state(load_state) if load_state is not None else None
    save_path = _save_path(save_state, who)
    empty = pl.DataFrame(schema=in_schema)

    def build() -> _native.Windows:
        if loaded is not None:
            return _native.Windows.load_bytes(loaded, config_json, empty, max_total_bytes)
        return _native.Windows(config_json, empty, max_total_bytes)

    # Built once now, so a formula or a column that cannot run is reported
    # while the plan is built, as polars reports its own errors.
    first = build()
    # A number or a duration as `session_gap` is refused by the build above,
    # once the call's other refusals have had their say.
    schema = first.feed(empty).schema
    needed = set(first.needed())

    # A frame in is a frame out: collected whole, so slices bound nothing.
    eager = not isinstance(lf, pl.LazyFrame)

    def source(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        this_run = _source_started()
        # Polars does not re-apply the three pushdowns after a Python source,
        # so each is honoured here (`_frame.py` explains the order). The
        # slice counts *output* rows, and the run reads the input only up to
        # the row that resolved the last one wanted, so a saved state goes on
        # from there whatever the chunk size. A projection reaches the input
        # only when no state is loaded or saved: the rows a state holds are
        # the input's whole rows, for whatever the next run asks of them.
        w = build()
        plan = lazy
        if with_columns is not None and loaded is None and save_path is None:
            wanted = set(with_columns) | needed
            plan = plan.select([c for c in in_schema.names() if c in wanted])
        seen = 0
        read = 0

        def done(out: pl.DataFrame) -> pl.DataFrame:
            if predicate is not None:
                out = out.filter(predicate)
            if with_columns is not None:
                out = out.select(with_columns)
            return out

        sliced = False
        for chunk in plan.collect_batches(chunk_size=rows, maintain_order=True):
            read += chunk.height
            out = w.feed(chunk, None if n_rows is None else n_rows - seen)
            _warn_state(w)
            seen += out.height
            yield from _in_morsels(done(out), eager=eager)
            if n_rows is not None and seen >= n_rows:
                sliced = True
                break
        if not sliced and save_path is None:
            # The input's end: what still waits for a window is unresolved.
            out = w.finish()
            if n_rows is not None:
                out = out.head(n_rows - seen)
            yield from _in_morsels(done(out), eager=eager)
        elif not sliced and n_rows is None:
            # The input's end under a saved state: a run resumed on this
            # state is refused an input that starts at the last stamp, so no
            # row can join the backward windows waiting on it. They are read
            # as they stand, and the rows whose windows have all resolved
            # leave now, not with a later call.
            out = w.settle()
            seen += out.height
            yield from _in_morsels(done(out), eager=eager)
        # Reached once the input is fed, or the slice is: not on a run the
        # caller abandons, nor one the windows ended with an error. Under a
        # slice -- asked for, satisfied or not (review R5, C2) -- the state
        # records the rows of the input consumed so far, and a run resumed
        # on that input skips them (review R2, W4; R4, B1; R5, C1).
        for notice in w.take_notices():
            warnings.warn(ReadinessWarning(notice), stacklevel=_user_stacklevel())
        if save_path is not None:
            w.save(save_path, w.consumed() if n_rows is not None else 0, not sliced)
        # As the bank warns (`ConsumedSourceWarning`): no rows at all from a
        # Python scan is the shape of a spent single-use stream.
        if python_scan and read == 0 and n_rows != 0 and not _sources_ran_since(this_run):
            warnings.warn(
                ConsumedSourceWarning(
                    f"{who}: the query gave no rows, and it reads a source written in Python, "
                    "such as `pl.scan_arrow_c_stream` over a DuckDB relation, a pyarrow reader or "
                    "anything with `__arrow_c_stream__`, which gives its rows once, so a second "
                    "run of the query reads nothing. Build the query again for each run, calling "
                    "`pl.scan_arrow_c_stream(...)` inside the loop, or, if the source "
                    "really is empty, silence this warning with "
                    '`warnings.simplefilter("ignore", rheon.polars.ConsumedSourceWarning)`.'
                ),
                stacklevel=_user_stacklevel(),
            )

    plan = register_io_source(
        source,
        schema=schema,
        validate_schema=True,
        is_pure=save_path is None,
        **_explain_named(f"with_windows: {len(formulas)} formula(s)"),
    )
    return plan if isinstance(lf, pl.LazyFrame) else plan.collect()


def save_checkpoint(
    path: str | os.PathLike[str], stages: Mapping[str, ModelBank | bytes | str | os.PathLike[str]]
) -> None:
    """Save multiple pipeline stages' states into one atomic checkpoint file.

    Use it when chaining stateful stages (such as :func:`refresh_time`,
    :func:`with_windows`, :func:`bars`, :func:`merge`, and a
    :class:`~rheon.polars.ModelBank`) so a crash never leaves stages stopped at
    different rows. For a single bank alone, use
    :meth:`~rheon.polars.ModelBank.save`.

    .. rubric:: Parameters

    ``path``
        Destination file path (its parent directory must already exist).
    ``stages``
        Non-empty mapping of stage name to state: a
        :class:`~rheon.polars.ModelBank`, raw state bytes (e.g.,
        ``bank.save_bytes()``), or a state file path written via
        ``save_state=...``. Stage order is preserved.

    .. rubric:: Returns

    ``None``. Restore all stages with :func:`load_checkpoint`.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``stages`` is not a mapping, a stage name is not ``str``, or a stage
        value is not a bank, bytes-like object, or path.
    ``ValueError``
        ``stages`` is empty, a stage name is empty, or a stage payload is
        corrupted, unrecognized, or already a checkpoint (existing file at
        ``path`` is untouched).
    ``FileNotFoundError``, ``IsADirectoryError``
        Parent directory of ``path`` or a stage path does not exist, or
        ``path`` is a directory.
    ``OSError``
        I/O or directory-sync failure.

    .. rubric:: Examples

    .. code-block:: python

        import tempfile, os
        spec = rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=50.0)
        df = pl.DataFrame({"x": [0.0, 1.0, 2.0, 3.0], "y": [0.1, 1.9, 4.2, 5.8]})
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        path = os.path.join(tempfile.mkdtemp(), "run.checkpoint")
        rp.stream.save_checkpoint(path, {"bank": bank})
        stages = rp.stream.load_checkpoint(path)
        print(list(stages))
        print(rp.ModelBank.load_bytes(stages["bank"]).coef().height > 0)

    .. code-block:: text

        ['bank']
        True

    .. rubric:: See also

    - :func:`load_checkpoint`, to read back every stage from a checkpoint.
    - :meth:`~rheon.polars.ModelBank.save`, for persisting a bank alone.

    .. rubric:: Notes

    The checkpoint is written to a sibling temporary file, flushed to disk, and
    atomically renamed over ``path`` so readers see either the old or new
    checkpoint whole. On macOS and Linux, the parent directory is also flushed
    after rename so the new checkpoint survives power loss once the call
    returns (commit external stream offsets after this call returns). On
    Windows (and filesystems without directory flush), write-through rename is
    requested; a power loss immediately after return may still roll back to the
    prior intact checkpoint.
    """
    who = "rp.stream.save_checkpoint"
    target = os.fspath(path)
    _save_path(target, who, "path")
    if not isinstance(stages, Mapping):
        msg = (
            f"{who}: stages must map each stage's name to its state, but it is a "
            f"{type(stages).__name__}. Pass a dict, such as {{'bank': bank}}."
        )
        raise WrongTypeError(msg)
    pairs: list[tuple[str, bytes]] = []
    for name, state in stages.items():
        if not isinstance(name, str):
            msg = f"{who}: a stage's name must be text, but one is {name!r}. Name it with a str."
            raise WrongTypeError(msg)
        if isinstance(state, ModelBank):
            data = state.save_bytes()
        elif isinstance(state, bytes | bytearray | memoryview):
            data = bytes(state)
        elif isinstance(state, str | os.PathLike):
            data = _read_state(state)
        else:
            msg = (
                f"{who}: the stage {name!r} is a {type(state).__name__}, not a state. Give a "
                "ModelBank, a state's bytes or the path of a state file."
            )
            raise WrongTypeError(msg)
        pairs.append((name, data))
    _native.save_checkpoint(target, pairs)


def load_checkpoint(source: str | os.PathLike[str] | bytes) -> dict[str, bytes]:
    """Read back every stage's state bytes from a checkpoint written by :func:`save_checkpoint`.

    Pass each returned byte string to the stage that produced it: a bank's
    bytes to :meth:`~rheon.polars.ModelBank.load_bytes`, and a stream
    operator's bytes to its ``load_state`` parameter. Checkpoints load across
    this release and every later release.

    .. rubric:: Parameters

    ``source``
        Path to a checkpoint file, or its raw bytes.

    .. rubric:: Returns

    A ``dict[str, bytes]`` mapping each stage name to its state bytes in the
    order saved.

    .. rubric:: Raises

    ``ValueError``
        ``source`` is not a checkpoint, is corrupted, or was written by a newer
        release of rheon.
    ``FileNotFoundError``
        ``source`` is a path that does not exist.

    .. rubric:: Examples

    A grid run over the first part of a file of ticks, its state checkpointed,
    and the run resumed on the rest from the checkpoint's stage:

    .. code-block:: python

        pl.DataFrame({
            "symbol": ["A", "B", "A", "B", "A", "B"],
            "t": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            "px": [10.0, 20.0, 10.1, 20.2, 10.2, 20.1],
        }).write_parquet("ticks.parquet")
        ticks = pl.scan_parquet("ticks.parquet")
        grid = {"series": "symbol", "names": ["A", "B"], "clock": "t", "value": "px"}
        first = rp.stream.refresh_time(
            ticks.filter(pl.col("t") < 2.2), **grid, save_state="grid.state"
        ).collect()
        rp.stream.save_checkpoint("run.checkpoint", {"grid": "grid.state"})
        stages = rp.stream.load_checkpoint("run.checkpoint")   # a new process starts here
        print(list(stages))
        rest = rp.stream.refresh_time(
            ticks.filter(pl.col("t") >= 2.2), **grid, load_state=stages["grid"]
        ).collect()
        print(first["time_refresh"].to_list(), rest["time_refresh"].to_list())

    .. code-block:: text

        ['grid']
        [1.0, 2.0] [3.0]

    .. rubric:: See also

    - :func:`save_checkpoint`, to create an atomic multi-stage checkpoint.
    - :meth:`~rheon.polars.ModelBank.load_bytes`, to restore a bank stage.
    """
    data = (
        bytes(source) if isinstance(source, bytes | bytearray | memoryview) else _read_state(source)
    )
    return {name: state for name, _kind, state in _native.load_checkpoint(data)}


def _warn_state(run: Any) -> None:
    """The warning a cross-group operator or a profile raised on the chunk,
    once a run: a stamp took a cross operator's state, or a row took a
    group's profile, past half of its ``max_state_bytes``."""
    message = run.take_warning()
    if message is not None:
        warnings.warn(message, RheonWarning, stacklevel=_user_stacklevel())
