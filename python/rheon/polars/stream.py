"""Streaming transforms of a query before a bank: targets known only after a
delay, windows looking back or ahead, and series that tick at their own times.

Each function takes a ``LazyFrame`` or a ``DataFrame`` and gives back the same
kind, holding a bounded state in memory rather than the stream, before or
beside a bank. They share three rules:

- **Frame first, the same kind back.** Chain one with Polars' own ``pipe``, as
  ``lf.pipe(rp.stream.embargo, clock="t", delay=5.0)``.
- **The clock settings mean what they mean on a spec.** ``clock`` and
  ``group`` read their columns as a spec does, and a clock parameter takes a
  duration on a temporal clock. ``session_gap`` is the one difference, as
  :func:`with_windows` says. With no ``clock``, which only
  :func:`with_windows` allows, one unit is one row.
- **A stateful transform resumes** with ``load_state`` and ``save_state``, and
  takes ``chunk_size``, as a bank does. :func:`embargo` is a plain Polars query
  with nothing to save, and takes neither. :func:`save_checkpoint` saves the
  states of several stages, a bank's among them, as one file written in full
  or not at all, and :func:`load_checkpoint` gives each back.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - function
     - what it does
   * - :func:`embargo`
     - doubles a stream for a target known only ``delay`` after its row:
       each row once as a prediction at its own clock with weight 0, and
       once as a learn row at ``clock + delay``, merged back into clock order.
       It is the delay a spec's ``embargo`` runs inside the bank, written out
       in Polars, for seeing what the delay does, for a model with no
       ``embargo``, and as an independent check of the bank's own
       ``embargo``.
   * - :func:`with_windows`
     - adds formulas over the window operators of :mod:`rheon.polars.ops`
       (exponentially weighted means, sums, rates and quantiles looking back
       or ahead, and variances looking back, each with an optional hard
       cutoff), any number in one pass, each row out once every window over
       it has closed
   * - :func:`merge`
     - merges streams that each run in clock order into one stream in clock
       order, every row kept and tagged with its stream, holding one chunk
       of each
   * - :func:`refresh_time`
     - puts series that tick at their own times on a common grid by
       Barndorff-Nielsen, Hansen, Lunde & Shephard's refresh-time rule: a
       grid point wherever every series has ticked at least once since the
       last one
   * - :func:`bars`
     - aggregates a stream into bars that close when a running count, sum
       or signed sum reaches a threshold: tick, volume, dollar and
       imbalance bars, the running total kept exactly
   * - :func:`save_checkpoint`, :func:`load_checkpoint`
     - save the states of a run's stages, such as a grid, a window run and a
       bank, as one file that a crash leaves whole, old or new, and read each
       stage's state back to load where it was saved

Each streams: :func:`embargo` merges two sorted copies of the same input with
Polars' ``merge_sorted``, and the other four run as an operator of the Rust
core fed one chunk at a time, read as a lazy source.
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
    """Double a stream so that each row's target is learned ``delay`` after its
    row.

    Use it when a target is a forward quantity, known only ``delay`` clock
    units after its row, and you want the delay visible in the data: an
    independent check of a spec's own ``embargo``, a demonstration, or a model
    or engine with no ``embargo`` of its own.
    Otherwise give the spec ``embargo=delay``, which does the same in the
    stream with no second copy of each row, or a ``label_clock`` column when
    each row's target becomes known at a time of its own (Notes).

    .. rubric:: Parameters

    ``lf``
        The stream, a ``LazyFrame`` or a ``DataFrame``, already in ``clock``
        order across all its rows, not only within each group. The two copies
        are merged by the clock alone, so a frame sorted within its groups but
        not across them comes back with a group's clock stepping back. Sort it
        first with ``lf.sort(clock, maintain_order=True)``, or embargo each
        group and concatenate.
    ``clock``
        The clock column: numeric, ``Datetime``, ``Date`` or ``Duration``.
    ``delay``
        The time from predicting a row to learning it, finite and above 0. It
        is measured as a spec's clock parameters are: a number of the clock's
        own units on a numeric clock, and a duration
        (``pl.duration(minutes=5)``, a ``timedelta`` or ``"5m"``) on a temporal
        one. A duration must be a whole number of the column's own steps, since
        the learn copy's clock is the column plus the delay: a ``Date`` clock
        takes whole days, where ``"12h"`` would be cut to nothing. On an
        integer clock a whole ``delay``, ``5.0`` as well as ``5``, keeps the
        clock's dtype. On a ``Float32`` clock the learn copy's clock is
        added in ``Float64``, and both copies' clocks come back as
        ``Float64``: a ``Float32`` holding epoch seconds has steps of 128
        seconds, which a shorter delay would vanish into.
    ``weight``
        An existing weight column, of any numeric dtype, to carry onto the
        learn rows and set to 0 on the predict rows. A weight a bank cannot
        use, one that is null, NaN, infinite, past ``1e100`` or below 0, is
        kept on the predict row too, so the bank skips or refuses that row as
        it does under a spec's ``embargo``, rather than serving it. It comes
        back as ``Float64``, the number a bank reads it as. The default, ``None``, adds
        a weight column named ``role + "_weight"``: 1 on learn rows and 0 on
        predict rows. Pass that name to the spec's ``weight=``.
    ``role``
        The name of the column that says which copy a row is, ``"predict"`` or
        ``"learn"``. Default ``"_online_role"`` (:data:`ROLE`).

    .. rubric:: Returns

    The kind of frame it was given, with every row twice, in clock order:

    .. list-table::
       :header-rows: 1
       :widths: 22 24 54

       * - the row
         - at
         - carrying
       * - a predict row
         - ``clock``
         - its weight set to 0, so the model predicts it and learns
           nothing from it (a weight a bank cannot use is kept, as
           ``weight`` says)
       * - a learn row
         - ``clock + delay``
         - the same features and target at the row's own weight (1 without
           ``weight``)

    The columns are the input's, then the weight column it adds (without
    ``weight``), then ``role``. At the same clock value a learn row comes
    before a predict row, since a target whose ``delay`` has just run out is
    known at that instant, and a prediction made then may use it. A spec's
    ``embargo`` releases in the same order, so the two can be compared row for
    row. Keep the predictions with ``out.filter(pl.col(role) == "predict")``.

    .. rubric:: Raises

    :class:`~rheon.ColumnNotFoundError`
        The frame has no ``clock`` or ``weight`` column of that name. It is
        both a ``ValueError`` and Polars' ``ColumnNotFoundError``.
    :class:`~rheon.WrongTypeError`
        The ``clock`` column is neither numeric nor temporal, is an integer
        wider than 64 bits (``Int128``), which a bank refuses as a clock, or
        is a ``Time``, since a time of day starts again at midnight; or, on
        a numeric clock, ``delay`` is neither a number nor a duration, such
        as ``None``. It is a ``TypeError``.
    ``ValueError``
        When:

        - ``delay`` is not finite and above 0 (``0`` would be the undoubled
          stream, and a negative delay a target learned before its row);
        - ``delay`` is of the wrong kind for the clock, or is not a whole
          number on an integer clock;
        - ``delay`` is a duration that is not a whole number of the clock
          column's steps, such as ``"12h"`` on a ``Date``;
        - the frame already has a column named ``role``, or, without
          ``weight``, one named ``role + "_weight"``.
    ``TypeError``
        ``delay`` is an expression that reads a column or does not give one
        duration.
    ``polars.exceptions.InvalidOperationError``
        When the query runs, if an integer clock within ``delay`` of its dtype's
        top cannot hold its learn copy. Polars names the column, where wrapping
        the clock around would put the learn copy before the stream. And on a
        float clock, where a row's ``clock + delay`` is not a finite number
        above its clock: epoch nanoseconds in a ``Float64`` have steps of 256
        at today's dates, so a delay of 100 rounds back to the clock and the
        row's lesson would come before its own prediction. The error's text
        says so. Subtract an origin from the clock, or give it as a
        ``Datetime`` or an integer.
    :class:`~rheon.polars.ConsumedSourceWarning`
        A warning, not an error, issued as the query is built when the input
        reads a source written in Python (Notes).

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

    - The spec's ``embargo`` and ``label_clock`` (:mod:`rheon.spec`),
      which delay the learning inside the bank.
    -
      `Learn targets known late
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/learn-targets-known-late.md>`_,
      the how-to: each of the three ways, with a check that it worked.

    .. rubric:: Notes

    A target that is a forward quantity over ``delay`` clock units is not known
    at the row it sits on. A stream that learns it there has seen ``delay`` of
    the future before predicting the rows in between, and every out-of-sample
    number after that is contaminated. With an autocorrelated feature, even a
    pure-noise column shows a correlation with its target. A row of weight 0 is
    legal and means "learn nothing, and leave the clock where it was", so the doubled stream
    says what is wanted: predict here, learn later.

    When each row's target becomes known at a time of its own, give the spec a
    ``label_clock`` column of those times rather than doubling by hand. A
    doubled stream learns the same targets at the same clocks, so its predict
    rows' predictions are the ones a ``label_clock`` bank serves. But on each
    learn row the bank predicts again before learning, and computes every
    residual diagnostic from that second prediction, not the one the predict
    row was given. On New York's 2013 flights its 90% interval covered 88.0%
    of the delays it was shown while reporting 90.0%. ``label_clock`` scores
    each target against the prediction and interval its row was served.

    The learn copy is dated at the row's known time, ``clock + delay``, not at
    the row's own clock, so a model fed the doubled stream ages each row from
    the time it was learned. A ``half_life`` decays the same either way, since
    every learned row is shifted by the same ``delay``. But a ``window_size``
    of ``w`` keeps the rows whose own clock is within ``w + delay`` of the
    predicted row, one ``delay`` more than a spec's ``embargo`` keeps, which
    ages a row from its own clock. Under the spec's ``embargo`` the same rows
    take ``window_size = w + delay``.

    The function reads its input twice, once for each copy, merging the two as
    they stream. A source that can be read once only, such as what
    ``pl.scan_arrow_c_stream`` builds over a DuckDB relation or a pyarrow
    reader, gives the second read nothing, and half the stream would go missing
    with no error. Whether a source is spent cannot be seen until the query
    runs. So where the query reads a source written in Python, as such a
    stream does, the function issues a
    :class:`~rheon.polars.ConsumedSourceWarning` as the query is built. Write
    such an input to a file and read that file as a query, or pass it as a
    frame.

    A bank refuses a doubled stream in which a group's clock steps back, as it
    refuses every step back unless ``restart_after_step_back`` says it is a new
    start.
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
    """Put series that tick at their own times on a common grid of refresh times.

    Use it before a correlation or a covariance model, such as ``rcov`` or
    ``ew_cov``, over series observed at their own times. A correlation over a
    fine grid of such series is pulled toward 0 (the Epps effect), and filling
    each series forward invents observations. For series already observed at
    the same times, a wide frame needs no grid.

    .. rubric:: Parameters

    ``lf``
        The ticks, a ``LazyFrame`` or a ``DataFrame``, in long form: one row
        per tick, with a ``series`` column naming it, a ``clock`` and a
        ``value``.
        ``lf.unpivot(index=[clock], variable_name="series", value_name="value")``
        makes the long form from a wide one. Rows must be in ``clock`` order
        within each ``group``, as a stream must be.
    ``series``
        The column that names each tick's series.
    ``names``
        The series, at least two and each once, in the order of the output
        columns. It is required, not discovered from the data, because a lazy
        query declares its schema before a row is read, and the output columns
        are named after the series. A row whose ``series`` is not in ``names``
        is refused, naming it, since dropping it would hide a misspelling.
    ``clock``
        The clock column: numeric or temporal (a Boolean and a column of nulls
        count as numbers). A temporal clock is compared exactly, in integer
        nanoseconds.
    ``value``
        The column of the ticks' values, numeric (a Boolean and a column of
        nulls count as numbers). A value that is null, NaN, infinite or past
        1e100 in magnitude is missing, the rule every spec column follows: the
        tick observed nothing, so it does not update its series.
    ``group``
        A column whose every value gets a grid of its own, such as a trading
        day. Default ``None``: one grid.
    ``pairs``
        ``True`` runs an independent grid of two series for each unordered
        pair, which keeps far more of the data when one series is slow. Default
        ``False``: one grid of every series. With two ``names`` the one pair's
        grid is the joint grid.
    ``keep``
        Columns to carry to the output, at their value on the tick that
        completes each grid point. Default: none.
    ``age``
        ``True`` adds each series' value's age (Returns), which says how stale
        a point's values are. Default ``False``.
    ``on_step_back``
        What to do when a group's clock steps strictly backward: ``"error"``
        (default) refuses the row, while ``"skip"`` drops the stale row without
        advancing the group's clock or emitting into the grid, records the
        per-group count in state, and emits one :class:`~rheon.ReadinessWarning`
        a run when any row is dropped. A state saved under either policy goes
        on under the other, its counts kept.
    ``chunk_size``
        The rows read at a time, at least 1. The default, ``None``, is the
        library's default chunk size. It changes no output.
    ``load_state``
        The path of a state :func:`refresh_time` saved, to go on from, or the
        state's bytes, such as a stage :func:`load_checkpoint` gives back. It is
        read when the query is built. It must have been saved with the same
        ``names``, ``pairs`` and ``age``, on the same kind of clock (a
        temporal state resumes on any unit). Default ``None``: start with no
        state loaded.
    ``save_state``
        The path of a file to save the state to once the input is fed. Default
        ``None``: save nothing (Notes).
    ``max_total_bytes``
        The bytes the groups' states may hold in all; ``float("inf")`` for no
        bound. A group holds a grid state for its series, or one a pair under
        ``pairs=True``, fixed by the call, and a ``group`` key that only
        grows, such as a day, adds one for each. ``None``, the default, is
        1 GiB, said in a warning at half of it and at it, and not refused.
        Set, the row that would open a group past it is refused, naming the
        group. Not saved with the state.
    ``group_close``
        ``"monotone"``: a row of a greater ``group`` key closes every group
        before it, its grids and clock dropped with any point it had not
        completed, which holds a key that only grows, such as a day, to one
        group at a time. Keys must then come in ascending order, as numbers
        for an integer column and as text otherwise, and none may be null.
        Default ``None``.

    .. rubric:: Returns

    The kind of frame it was given, with one row per grid point:

    ``time_refresh``
        The clock of the tick that completed the point: the latest, over the
        series, of their last update (the paper's Definition 1).
    ``<s>_value``
        Each series' last value at that instant.
    ``<s>_age``
        With ``age=True``, the age of ``<s>_value``: ``time_refresh`` less the
        clock of the tick it came from, as ``pl.col("time_refresh") -
        pl.col(clock)`` gives it, in that dtype (a ``Duration`` on a temporal
        clock). 0 for the series whose tick completed the point.
    ``n_obs_<s>``
        The ticks of ``s`` since the previous point. The grid keeps the last of
        them, the series' value at the refresh time.
    ``retained_fraction``
        ``m / sum(n_obs)``, with ``m`` the number of series: the share of the
        interval's ticks the grid kept. Read it before trusting a correlation
        computed on the result.

    The ``group`` column comes first, in the dtype it came in as, and the
    ``keep`` columns last. Under ``pairs=True`` it is one long frame of the
    columns ``group`` (with a group), ``pair``, ``time_refresh``, ``a_value``,
    ``b_value``, ``a_age`` and ``b_age`` (with ``age=True``), ``n_obs_a``,
    ``n_obs_b``, ``retained_fraction`` and the ``keep`` columns, with ``pair
    = "a|b"`` and ``a`` the pair's series listed first in ``names``. Each
    group runs its own pairs.

    .. rubric:: Raises

    :class:`~rheon.ColumnNotFoundError`
        The frame has no ``series``, ``clock``, ``value``, ``group`` or
        ``keep`` column of that name. It is both a ``ValueError`` and Polars'
        ``ColumnNotFoundError``.
    :class:`~rheon.WrongTypeError`
        The ``clock`` column is neither numeric nor temporal (a Boolean and a
        column of nulls are numbers), is an ``Int128``, wider than the
        ``Int64`` an integer clock is held in, or is a ``Time``, which starts
        again at midnight; the ``value`` column is not numeric; or a column,
        read or not, is ``UInt128``, which rheon cannot read (the
        message names a cast to make). It is a ``TypeError``.
    ``ValueError``
        When:

        - ``names`` lists fewer than two series, or one twice;
        - ``chunk_size`` is below 1, or is not a whole number, which raises
          :class:`~rheon.WrongTypeError`;
        - ``load_state`` is not such a state, or was saved with other
          ``names``, ``pairs`` or ``age``, or on the other kind of clock
          (numeric or temporal), or with a ``group`` where this call has none,
          or the reverse;
        - when the query runs, a row's ``series`` is not in ``names``, or a
          clock steps below the previous row's in its group, the row named, as
          a spec refuses one with ``restart_after_step_back`` unset. A row
          before its group's saved clock is refused the same way. Under
          py-polars 1.x the error arrives inside Polars' ``ComputeError``,
          since the grid runs as a Polars source, for a ``DataFrame`` too.
          Under 2.0 it is the ``ValueError`` itself.
    ``TypeError``
        A keyword under its old name, such as ``chunk_rows``.
    ``FileNotFoundError``
        ``load_state`` is not there, or the folder of ``save_state`` is not.
    ``IsADirectoryError``
        ``save_state`` is a folder, on every system. A ``load_state`` that is
        a folder raises it too on macOS and Linux, and ``PermissionError`` on
        Windows, where opening a folder fails that way.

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

    - ``rp.spec.rcov`` and ``rp.spec.ew_cov``, the models a grid's returns
      feed.
    - :func:`rheon.corr.epps_invert`, which corrects a correlation for
      the Epps effect instead.
    -
      `Align series that tick at their own times
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/align-series-that-tick-at-their-own-times.md>`_,
      the how-to.

    .. rubric:: Notes

    The grid is Barndorff-Nielsen, Hansen, Lunde & Shephard's refresh-time
    rule. A grid point is the first instant by which every series has ticked at
    least once since the previous point, and each series' last value there is
    taken:

    .. code-block:: text

        tau_0     = max_i (first tick of series i)
        tau_{j+1} = max_i (first tick of series i strictly after tau_j)

    Nothing is interpolated, every value in the output was observed, and the
    grid adapts to the slowest series rather than carry a stale value across an
    interval.

    The staleness caveat (their section 2.1): the output looks synchronous and
    is not. A refresh vector is treated as observed at ``time_refresh``, but
    each series' value is up to one of its own inter-tick intervals old.
    ``age=True`` gives that age, ``<s>_age``, so a point whose values are too
    old to treat as one instant is a filter on it, such as
    ``grid.filter(pl.max_horizontal(pl.col("^.*_age$")) <= limit)``.
    ``n_obs_<s>`` counts the ticks of each series the point folded in, of which
    it kept one. A large count is ticks the grid dropped, and the series
    holding the grid up, the one whose tick completes each point, sits near 1.

    Ties are broken by row order: "strictly after ``tau_j``" is read against
    the row sequence. So a tick carrying the same clock value as the one that
    just closed a point, but later in the frame, belongs to the next interval.
    That lets a point be emitted the moment its last series ticks, which makes
    the result chunk-invariant: feeding the input in one chunk or a thousand
    gives the same grid, since a point is a property of the ticks up to it.
    Sort the input by ``clock``, and by the order you want within a clock
    value.

    **It resumes.** ``save_state`` writes the grid's state once the input is
    fed: every group's grid, part-way through an interval or not, and its last
    clock. The state is written in full or not at all. Under a slice of the
    output (``.head(n)``), the input is read up to the tick that completed the
    last point returned and no further. So the state saved is the state after
    that tick, whatever the chunk size, as a bank's is after the rows a
    ``head(n)`` pulled. A run resumed on the input after that tick goes on
    with the next point. With ``pairs=True`` one tick can complete several
    pairs' points at once. If the slice ends among them, the state holds the
    tick's points the slice left out, and a run resumed on the input after
    that tick returns them first. The slice and the resumed run together give
    the one run's grid, wherever the slice ends. ``load_state`` goes on from
    where its run stopped, so feeding a stream in two runs gives the grid one
    run gives. With ``age=True`` the state keeps the clock of each series'
    last tick since the last point, one a series, so a resumed run gives the
    ages of values it read before the save.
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

    Use it for tick, volume, dollar and imbalance bars: a bar is one output
    row for a run of consecutive input rows, and it closes at the row where
    the run's count, sum or signed sum reaches ``threshold``. Feed the bars to
    a bank or to :func:`with_windows` as any other stream: a statistic over
    the last 50 bars, such as VPIN, is a window of 50 rows over them.

    .. rubric:: Parameters

    ``lf``
        The rows, a ``LazyFrame`` or a ``DataFrame``, in ``clock`` order
        within each ``group``, as a stream must be.
    ``clock``
        The clock column: numeric, or a ``Datetime``, ``Date`` or
        ``Duration``. A temporal clock is compared exactly, in integer
        nanoseconds.
    ``kind``
        What the running quantity is:

        - ``"count"``: the bar's rows. A bar of ``threshold`` rows: tick bars.
        - ``"sum"``: the sum of ``quantity``, which must not be below 0. The
          bars are the multiples of ``threshold`` on the running total: a bar
          closes at the row that brings the total to the next multiple, and
          the part past it is carried into the next bar. Volume bars, and
          dollar bars with ``quantity=pl.col("price") * pl.col("size")``.
        - ``"imbalance"``: the signed sum of ``quantity`` within the bar, which
          closes once ``|sum| >= threshold`` and starts the next bar from 0.
          Tick, volume and dollar imbalance bars, with the sign of each row
          in ``quantity``.
    ``threshold``
        A number above 0 and at most 1e100 (under ``"count"`` a whole number
        of rows), or a column or an element-wise expression read at each row,
        such as a day's expected volume joined from a small table. A bar
        closes when its quantity *reaches* the threshold: ``>=``. An
        expression holds no window operator: compute one with
        :func:`with_windows` first and pass its column (Examples).
    ``quantity``
        Under ``"sum"`` and ``"imbalance"``, the column or element-wise
        expression of the row to sum, such as
        ``pl.col("price") * pl.col("size")``. A value that is null, NaN,
        infinite or past 1e100 in magnitude (the rule every spec column
        follows) adds 0, and the row is still a row of the bar. An integer
        column wider than 64 bits is refused, and so is an expression that
        holds a window operator, such as ``rp.ops.tick_sign``: compute it
        with :func:`with_windows` first and pass its column (Examples). Not
        taken under ``"count"``.
    ``group``
        A column whose every value has bars of its own, such as a symbol: an
        integer, a String, a Categorical or a Date. The bars of all groups come
        out in the order of their closing rows. Default ``None``: one stream.
    ``weight``
        A column of 0 and 1. A row of weight 0 is in no bar and no clock: it
        adds nothing to the quantity, enters no aggregate, is never a bar's
        open or close, and cannot end a gap or start a session. It is still
        held to its group's order, against the last row of positive weight,
        and moves no clock, so the stream behaves as if it were not there.
        A null weight is 0. Any other value is
        refused: a row is in its bar or not, and a bar's count or high has no
        meaning for a fraction of a row. For a weighted count, sum the weight
        column with ``kind="sum"``. Default ``None``: every row is in.
    ``session``, ``gap_cap``, ``max_span``, ``restart_after_step_back``
        Optional cuts by the clock, each off by default. The open bar is cut
        short, before the row that cuts it, at the first row of a new
        ``session``; at a row whose step from its group's last row is past
        ``gap_cap``; at a row more than ``max_span`` after the bar's first
        row; and at a row whose clock steps back by more than
        ``restart_after_step_back`` (without it any step back follows
        ``on_step_back``).
        A span is a number of clock units, or a duration on a temporal clock;
        an infinite one is no cut. A cut also drops the remainder carried,
        since the carry counts thresholds over one unbroken stretch of the
        stream.
    ``on_step_back``
        What to do when a group's clock steps strictly backward without
        exceeding ``restart_after_step_back``: ``"error"`` (default) refuses
        the row, while ``"skip"`` drops the stale row without updating any bar
        or advancing the group's clock, keeps each open group's drop count in
        the state, and emits one :class:`~rheon.ReadinessWarning` a run when
        any row is dropped. The policy shapes nothing else in the state, so a
        state saved under either goes on under the other: a day that failed
        on a late row reruns from the day before's state under ``"skip"``.
    ``partial``
        ``"keep"``, the default, emits a bar cut short with ``complete`` false
        and ``thresholds`` 0; ``"drop"`` leaves it out.
    ``group_close``
        ``"monotone"``: a row of a greater ``group`` key closes every group
        before it, its open bar cut and its state dropped, which bounds the
        state of a key that only grows, such as a trading day. Keys must then
        come in ascending order, as numbers for an integer column and as
        text otherwise. Default ``None``.
    ``final``
        ``True`` when the input is the whole stream: the bars still open at its
        end are emitted, with ``complete`` false, and a saved state holds none
        open. The open bars come out in the order of the groups' keys, as
        numbers for an integer ``group`` and as text otherwise; under a slice
        of the output only those the slice wants, the rest kept open in the
        state. Default ``False``: an open bar has not reached its threshold, so
        it is not a bar of the rule; it is kept in the state for the next run.
    ``max_state_bytes``
        The most bytes one group may hold, 262144 (256 KB) by default. A group's bytes
        are fixed by the call but for its key's text, so a call past it is
        refused when the query is built, and a group whose key takes it past
        is refused when it first appears.
    ``max_total_bytes``
        The most bytes the groups together may hold, 1 GiB by default. A new
        group past it is refused, naming the group, and a
        :class:`~rheon.ReadinessWarning` comes once at half of it.
    ``chunk_size``
        The rows read at a time, at least 1. The default, ``None``, is the
        library's default chunk size. It changes no output.
    ``load_state``
        The path of a state :func:`bars` saved, to go on from, or the state's
        bytes, such as a stage :func:`load_checkpoint` gives back. It must have
        been saved by the same call: the same settings, the same aggregations
        of the same inputs, each read from a column of the same kind (an
        integer, an unsigned integer, a float, a Boolean, or one temporal
        type), so that an open bar's values mean what they say; anything
        else is named and refused. ``on_step_back`` may differ. Default
        ``None``.
    ``save_state``
        The path of a file to save the state to once the input is fed. Default
        ``None``: save nothing.
    ``**aggregates``
        Each output column's name and its Polars aggregation over the bar's
        rows: ``first``, ``last``, ``min``, ``max``, ``nan_min``, ``nan_max``,
        ``sum``, ``count`` and ``pl.len()``, each over an element-wise
        expression of the row, with element-wise arithmetic around them, such
        as ``vwap=(pl.col("price") * pl.col("size")).sum() / pl.col("size").sum()``.
        Each gives what Polars' ``group_by`` gives over the bar's rows, dtype
        and nulls included, but for sums. A float sum is rounded once, to
        nearest, as Python's ``math.fsum`` rounds it; Polars' own float sum
        is not correctly rounded, so it can differ from it in the last bits.
        Past ``2**1020`` in magnitude, where an exact sum could overflow, the
        sum goes on in one double, as Polars' does. A ``Float32`` sum is
        rounded twice, to a double and then to ``Float32``. An integer sum
        past its dtype is refused, where Polars wraps it. An option of an
        aggregation that a bar does not read is refused by name.

    .. rubric:: Returns

    The kind of frame it was given, with one row per bar, in the order of the
    rows that emitted them: the ``group`` column, in its input dtype;
    ``bar``, the bar's index within its group from 0, continued across a
    resume; ``time_open`` and ``time_close``, the clock of the bar's first
    and last row, in the clock's dtype; ``time_known``, the clock of the row
    the bar was emitted at, when it became known: its ``time_close`` for a
    bar that reached its threshold, the clock of the row that cut it for a
    bar cut short, and null for one ``final`` emits; ``thresholds``, how many
    thresholds the closing row crossed (1 almost always, more for a row
    larger than the threshold, which stays whole in one bar; 0 for a bar cut
    short); ``carry``, under ``"sum"`` only, the quantity past the last
    multiple of the threshold at the bar's end, rounded once to a double,
    which a complete bar carries into the next and a bar cut short or
    emitted by ``final`` drops; ``complete``, false for a bar cut short or
    emitted by ``final``; and the aggregates, in the order given.

    .. rubric:: Raises

    :class:`~rheon.ColumnNotFoundError`
        A column named is not in the frame.
    :class:`~rheon.WrongTypeError`
        A column is of a type the call cannot read, or a keyword's value is,
        such as a ``max_state_bytes`` that is not an int.
    ``ValueError``
        A setting outside its range; a threshold that is not finite, above
        0 and at most 1e100; an aggregate that is not one a bar takes, or an
        option of one it does not read; a window operator or an invert in
        ``quantity``, ``threshold`` or an aggregate
        (:class:`~rheon.RefusedValueError`); a ``load_state`` saved by
        another call; or, when the query runs, a row the call cannot take,
        named: a null clock, a step back, a weight other than 0 or 1, a
        quantity below 0 under ``"sum"``, a missing or non-positive
        threshold, a row that crosses ``2**53`` thresholds, an integer sum
        past its dtype, or a group past the caps. Under py-polars 1.x the
        error arrives inside Polars' ``ComputeError``.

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

    .. rubric:: Notes

    **The running total is exact.** A total kept in one double rounds at each
    row, and a rounding that moves the total across a multiple of the
    threshold moves a row from one bar to the next. The remainder is kept
    instead as a short list of doubles whose exact sum it is (Shewchuk's
    expansion sums), changed only by exact additions and by scaling a
    threshold by a power of two. So the bars are those of exact arithmetic,
    and the same bits on every system: a state saved on one continues to
    the bit on another.

    **A bar's clock is when it is known.** Every value in a bar comes from
    rows at or before its ``time_close``, but a bar is known only at the row
    that emitted it: the closing row for a bar that reached its threshold,
    and for a bar cut short the row that cut it, which may come a
    ``gap_cap`` later, at the next session, or at another group's row under
    a monotone close. Join or merge the bars with other streams on
    ``time_known``, so a consumer at that clock reads nothing ahead; a bank
    that learns on bars at ``time_known`` predicts each bar before learning
    from it. Ties on the clock are broken by row order: a row at the closing
    row's clock but after it opens the next bar, so two bars can share a
    ``time_close``.

    **It streams and it resumes.** A chunk gives the bars it closed, and the
    open bars stay in memory, one a group: feeding the input as one chunk or a
    thousand gives the same bars, to the bit. Under a slice of the output
    (``.head(n)``) the input is read up to the row that gave the last bar
    returned, and the state saved is the state after it. A run resumed from
    a state goes on with the next bar. The state holds one open bar a group,
    bytes fixed by the call but for the key, so it is flat in the stream's
    length and linear in its groups; ``group_close="monotone"`` drops the
    groups a key that only grows has passed. A bar has no decay and no
    window: a
    bar of 10,000 shares holds 10,000 shares however long they took; decay
    and windows belong to the statistics over the bars.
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
    group_close: Literal["monotone"] | None = None,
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
    group_close: Literal["monotone"] | None = None,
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
    group_close: Literal["monotone"] | None = None,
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
    group_close: Literal["monotone"] | None = None,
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
    group_close: Literal["monotone"] | None = None,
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
    group_close: Literal["monotone"] | None = None,
) -> pl.LazyFrame | pl.DataFrame:
    """Merge streams that each run in clock order into one stream in clock
    order, every row kept.

    Use it to feed one bank, or one :func:`with_windows` run, from several
    streams that tick at their own times, such as quotes, trades and news,
    each read from a file of its own. Each row comes out once, at its own
    clock, tagged with the stream it came from, and nothing is filled in or
    dropped. To put such series on a common grid instead, one row per
    instant that every series has ticked by, use :func:`refresh_time`.

    .. rubric:: Parameters

    ``*frames``
        The streams, each a ``LazyFrame`` or a ``DataFrame`` in ``clock``
        order across all its rows, its groups included. Pass them by
        position, named ``"0"``, ``"1"`` and on in that order, or pass one
        ``dict`` of each stream's name to its frame. The order they are
        given in breaks a tie (Notes).
    ``clock``
        The clock column, in every stream, of one dtype across them: an
        integer, a float, a ``Datetime``, a ``Date`` or a ``Duration``, with
        one unit and one time zone. A temporal clock is compared exactly, in
        its integer steps.
    ``source``
        The name of the column added to name each row's stream. Default
        ``"source"``.
    ``group``
        The column a bank reading the merged stream groups by, in every
        stream. The merged rows of each of its groups are then checked as
        that bank checks them (Notes), and ``carry`` fills each group from
        its own rows. Default ``None``: the merged rows are checked as one
        stream.
    ``carry``
        A column, or a list of columns, to fill forward over the merged rows,
        each with its age on the clock beside it (Returns and Notes), so
        that a row of one stream reads another stream's latest value and how
        old it is. Default: none.
    ``restart_after_step_back``
        By default a step back of a stream's clock follows ``on_step_back``.
        If it is set, a step back larger than it starts that stream again, as a
        new day's rows start a clock again, and one no larger follows
        ``on_step_back``. A number of clock units, or a duration on a temporal
        clock (``"1h"``, a ``timedelta`` or ``pl.duration(hours=1)``), at least
        0.
    ``on_step_back``
        What to do when a stream's or group's clock steps strictly backward
        without exceeding ``restart_after_step_back``: ``"error"`` (default)
        refuses the row, while ``"skip"`` drops the stale row without emitting
        it into the merged stream, persists per-group drop counts in state, and
        emits one :class:`~rheon.ReadinessWarning` when any row is dropped.
    ``chunk_size``
        The rows read from each stream at a time, at least 1. The default,
        ``None``, is the library's default chunk size. It changes no output.
    ``load_state``
        The path of a state :func:`merge` saved, to go on from, or the
        state's bytes, such as a stage :func:`load_checkpoint` gives back. It
        is read when the query is built. It must have been saved merging
        streams of the same names, in the same order, on the same ``clock``
        and ``group``, and a clock of the same dtype. Default ``None``: start
        with no state loaded.
    ``save_state``
        The path of a file to save the state to once the streams are read,
        or the slice of the output is. Default ``None``: save nothing
        (Notes).
    ``max_total_bytes``
        The bytes the groups' states may hold in all; ``float("inf")`` for no
        bound. Under ``group`` each group holds its last clock, its key and
        each ``carry`` column's value, a hundred bytes or so fixed by the
        call, and a key that only grows, such as a day, adds one for each.
        ``None``, the default, is 1 GiB, said in a warning at half of it and
        at it, and not refused. Set, the chunk that would open a group past
        it is refused, naming the group. Not saved with the state.
    ``group_close``
        ``"monotone"``: the merged rows' ``group`` keys only grow, and a row
        of a greater key closes every group below it, its last clock,
        carried values and stale-row count dropped (the count kept in the
        state's total), which holds a key that only grows, such as a day, to
        one group at a time. Keys must then come in ascending order in the
        merged rows, as numbers for an integer column and as text otherwise,
        and none may be null: a row of a lesser key is refused, naming the
        stream and its row. A state saved under it is loaded under it alone.
        Default ``None``.

    .. rubric:: Returns

    A ``DataFrame`` when every stream is a ``DataFrame``, and otherwise a
    ``LazyFrame``, with every row of every stream in clock order. Its columns
    are the streams' columns, matched by name in the order they first appear,
    then ``source``. A column a stream does not have is null on that
    stream's rows, but a ``carry`` column, which is filled forward. Then,
    for each ``carry`` column ``c`` in order:

    ``<c>_age``
        The age of the row's value of ``c``: the row's clock less the clock
        of the row the value came from, as ``pl.col(clock) - clock_then``
        gives it, in that dtype (a ``Duration`` on a temporal clock). 0 on a
        row with a value of its own, and null where ``c`` is.

    .. rubric:: Raises

    :class:`~rheon.ColumnNotFoundError`
        A stream has no ``clock`` or ``group`` column of that name, or no stream
        has a ``carry`` column. It is both a ``ValueError`` and Polars'
        ``ColumnNotFoundError``.
    :class:`~rheon.WrongTypeError`
        The ``clock`` column is not an integer, a float or a temporal
        column, or its dtype, unit or time zone differ between two streams,
        which are named; a column of one name has two dtypes in two streams,
        which are named; or a column, read or not, is ``UInt128``, which
        rheon cannot read; or ``carry`` holds something other than text. It
        is a ``TypeError``.
    ``ValueError``
        When the query is built: no stream is given, or a name twice; a
        stream already has a column named ``source``; ``carry`` names the
        clock or ``group`` column, or a column twice, or one whose
        ``<c>_age`` is already a stream's column or ``source``;
        ``chunk_size`` is below 1; ``restart_after_step_back`` is below 0, or
        a duration on a numeric clock, or a number on a temporal one;
        ``group_close`` is neither ``"monotone"`` nor ``None``, or given
        without ``group``; ``load_state`` is not such a state, or was saved
        with other streams, ``clock``, ``group``, ``carry``, clock dtype or
        ``group_close``. And when the query runs: a clock that is null, NaN
        or infinite, or one that steps back where the rule above refuses
        it, each naming the stream and its row, counted from 0 in that
        stream; a step back in the merged rows of a group (Notes); or, under
        ``group_close``, a key below the greatest of the merged rows before
        it, or a null one. Under py-polars
        1.x these arrive inside Polars' ``ComputeError``, since the merge
        runs as a Polars source, for a ``DataFrame`` too. Under 2.0 each is
        the ``ValueError`` itself.
    ``TypeError``
        A stream is neither a ``LazyFrame`` nor a ``DataFrame``, or a name
        in a ``dict`` is not text.
    ``FileNotFoundError``
        ``load_state`` is not there, or the folder of ``save_state`` is not.
    ``IsADirectoryError``
        ``save_state`` is a folder, on every system. A ``load_state`` that is
        a folder raises it too on macOS and Linux, and ``PermissionError`` on
        Windows, where opening a folder fails that way.
    :class:`~rheon.polars.OrderNotGuaranteedWarning`
        A warning: the query before this call does not keep a stream's rows
        in order, which the merge reads them in.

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

    - :func:`refresh_time`, which samples series on a common grid rather
      than interleaving their rows.
    - Polars' ``merge_sorted``, which merges two frames sorted on one key.
    -
      `Merge streams by the clock
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/merge-streams-by-the-clock.md>`_,
      the how-to.

    .. rubric:: Notes

    **The order.** Rows come out by their clock. At one clock value the
    stream given first comes first, and a stream's own rows keep their
    order, so the output is what sorting the streams' rows, concatenated in
    the order given, by the clock with a stable sort gives:
    ``pl.concat(frames, how="diagonal").sort(clock, maintain_order=True)``,
    computed a chunk of each stream at a time. Under
    ``restart_after_step_back`` a stream that starts again sorts after every
    row before it starts again: its ``k``-th start sorts with every stream's
    ``k``-th. A day is read from each stream's own count of its starts, which
    the data cannot check against the others': it is the day only where every
    stream has rows on every day. A stream with no rows on a day starts again
    once where the others start twice, and from then on its rows sort with
    the others' rows of the day before, interleaved by time of day; nothing
    is refused, since no group's merged clock steps back. Merge streams that
    start again only where each has rows every day, or one stream at a time.

    **Memory.** A stream in clock order has its least row still to come at
    its head, so the least head of all the streams is the next row out. The
    merge keeps the streams' heads in a heap, takes the least, and reads a
    stream's next chunk when its current one is used up. It holds one chunk
    of each stream and one chunk of output, and the output is the same
    however the chunks fall. Each stream is read by a Polars query of its
    own, whose reader keeps buffers of its own beside the merge's. A
    stream that steps back would put a row of its own after rows of the
    others that should follow it, so the order is checked in each stream,
    across its groups, as it is read.

    **Carrying a value forward.** Each ``carry`` column is filled as
    Polars' ``forward_fill`` fills it, over each ``group``'s merged rows:
    a row where it is null takes its last value before it, and a null in a
    stream is no value, so the value before it goes on. It is what a
    backward ``join_asof`` of each merged row onto the rows with a value
    gives, matched on the row's place in the merge, so a tie on the clock
    goes as the merge orders it. So the order the streams are listed in
    decides whether a value stamped at a row's own clock is carried to it.
    With quotes listed before trades, a trade at ``t`` carries the last quote
    stamped ``t`` (``bid_age`` 0), as ``join_asof`` does by default. With
    trades listed first, it carries the last quote stamped strictly before
    ``t``, as ``join_asof(allow_exact_matches=False)`` does. Whether a quote
    stamped at a trade's own time was known when the trade happened depends
    on the feed: where stamps are coarse, a quote at the same stamp is often
    the quote after the trade. To read only what was known, list the stream
    that is read from after the stream that reads it, or filter on the age
    (``pl.col("bid_age") > 0``). Its age is a clock difference, so how stale
    a value may be is a filter in Polars, such as ``pl.col("bid_age") <=
    pl.duration(seconds=1)``. Before a group's first value the column and
    its age are null. Under ``restart_after_step_back`` a value is carried
    within its day: the rows of a stream started again, or of a group whose
    merged rows started again, carry nothing from before, since a clock that
    started again does not compare with the one before it. To carry a
    column per stream where two streams share its name, rename it in each
    first. To have a null end the value carried, fill the null with a value
    of its own before the merge. A row of weight 0 is carried like any
    other: the merge reads no weight, so drop such rows first if their
    values should not be carried.

    **The merged rows.** With ``group``, the merged rows of each group are read
    as a bank grouped by ``group`` reads them, under the same
    ``restart_after_step_back``: a group whose rows step back where that bank
    would refuse it is refused here, naming the stream and its row. Each
    stream in clock order gives merged rows in clock order, so in one run
    this catches only a group that steps back by little where its stream
    started again. Across runs it catches streams cut at different clocks:
    a resumed run whose rows belong before rows the last run returned.
    Without ``group`` the merged rows are checked as one group.

    **It resumes.** ``save_state`` writes each stream's last row read, how
    many times it started again, and the merged rows' last clock in each
    group. The state is written in full or not at all. A run resumed with
    ``load_state`` on the next part of every stream goes on where the last
    stopped, so feeding the streams in two runs gives the rows one run
    gives, when every stream is cut at the same clock. With ``carry`` the
    state keeps each group's last value of each column, with its clock: one
    value a column a group, however long the streams, so the resumed run
    carries what the last left. A part may end inside
    a tie: a stream's next part can bring more rows at the clock the last
    part ended on, which belong before the rows of the streams after it. So
    a run that saves its state holds back the rows at the last clock it
    read, saves them in the state, and the resumed run returns them in
    their place. The rows held are those of one clock value, and the memory
    they take is one tie's rows. A zero-weight row is a row like any other:
    the merge carries no weights.

    Under a slice of the output (``.head(n)``) each stream is read only up
    to its last row returned, and nothing is held: the state saved is the
    state after the rows returned, whatever the chunk size. Resume on each
    stream after its rows the slice returned, which the ``source`` column
    counts.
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
    if group_close not in (None, "monotone"):
        msg = (
            f'{who}: group_close must be "monotone" or None, but it is {group_close!r}. Set it '
            "to one of those, or leave it out."
        )
        raise ValueError(msg)
    if group_close is not None and group is None:
        msg = (
            f'{who}: group_close="monotone" closes each group when a greater key arrives, but no '
            "group is given. Give group, or leave out group_close."
        )
        raise ValueError(msg)
    settings = (
        clock,
        source,
        group,
        restart,
        restart_text,
        carried,
        skip_step_back,
        max_total_bytes,
        group_close == "monotone",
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
    chunk_size: int | None = None,
    load_state: State | bytes | None = None,
    save_state: State | None = None,
    max_total_bytes: float | None = None,
    **named: pl.Expr,
) -> pl.LazyFrame | pl.DataFrame:
    """Add columns of formulas over the window operators, computed over a stream
    in one pass.

    Use it, as you would Polars' ``with_columns``, for features or targets
    that look back or ahead over the stream's clock, built from the operators
    of :mod:`rheon.polars.ops`, with one window of rows in memory, never the
    whole stream. For a formula that reads only its own row, use Polars'
    ``with_columns``. A spec also takes a formula over the operators as its
    target, computed inside the bank.

    .. rubric:: Parameters

    ``lf``
        The stream, a ``LazyFrame`` or a ``DataFrame``, in clock order across
        groups, as one stream.
    ``*exprs``
        Formulas passed by position, each named by its ``.alias()``.
    ``clock``
        The clock column. The default, ``None``, counts one unit a row.
    ``gap_cap``
        The longest step of the clock between two rows of one stretch (the
        rows between two clock breaks): a longer step is a clock break, which
        ends every window open across it. Required with a
        clock. A number of clock units, or a duration on a temporal clock: text
        such as ``"5m"``, a ``timedelta``, or an expression that reads no
        column, such as ``pl.duration(minutes=5)``.
    ``restart_after_step_back``
        By default a step back of the clock follows ``on_step_back``. If it is
        set, a step back larger than it resets every window, and one no larger
        follows ``on_step_back``. In the units ``gap_cap`` takes. Needs
        ``clock``.
    ``on_step_back``
        What to do when the clock steps strictly backward without exceeding
        ``restart_after_step_back``: ``"error"`` (default when ``None``)
        refuses the row, while ``"skip"`` keeps the stale row in the output
        with null formula outputs without feeding it into any window or
        advancing the clock watermark, persists per-group skipped counts in
        state, and emits one :class:`~rheon.ReadinessWarning` when any row is
        skipped. Needs ``clock`` when ``"skip"``.
    ``session``
        A column whose change of value ends every window open across it.
    ``session_gap``
        ``"reset"``, to discard the windows a session change leaves open rather
        than cut them. Needs ``session``. A number or a duration is refused
        here, since no window reads it (Notes).
    ``group``
        A column whose every value has its own clock, sessions and windows. A
        window looking ahead under ``group`` needs ``clock``.
    ``like``
        A spec to take the clock settings from, all seven above, in place of
        giving them. With them it takes the rule for the rows the spec learns
        from: a window looking ahead over a row the spec would skip is null
        (Notes). Default ``None``.
    ``chunk_size``
        The rows read at a time, at least 1. The default, ``None``, is the
        library's default chunk size. It changes no output.
    ``load_state``
        The path of a state this call saved, to go on from, or the state's
        bytes, such as a stage :func:`load_checkpoint` gives back. It is read
        when the query is built. Default ``None``: start with no state loaded.
    ``save_state``
        The path of a file to save the state to once the input is fed, or the
        slice of the output is. Default ``None``: save nothing (Notes).
    ``max_total_bytes``
        The bytes the groups' states may hold in all; ``float("inf")`` for no
        bound. Under ``group`` each group holds its clock and each operator's
        running state, fixed by the call (about 530 bytes for one
        ``ewm_mean``, more with each operator and column it reads), beside
        the rows its windows hold, which each operator's own
        ``max_state_bytes`` bounds; a key that only grows, such as an order
        id, adds a group for each. ``None``, the default, is 1 GiB, said in a
        warning at half of it and at it, and not refused. Set, a chunk that
        would open groups past it is refused before any of its rows is
        learned. It bounds each operator's ``max_state_bytes`` too: a cap
        above it, or above 1 GiB where it is ``None``, is refused before a
        row is read. Not saved with the state.
    ``**named``
        Formulas by keyword, each named by its keyword. The seven clock keywords
        (``clock`` to ``group``) are the call's clock settings, not output
        names: to add a column named
        ``session``, name its expression with ``.alias("session")`` and pass it
        by position.

    A formula is element-wise Polars over the operators: columns, literals,
    arithmetic, negation, comparisons, ``&`` and ``|``, ``log``, ``exp``,
    ``abs``, ``sqrt``, ``pow``, ``clip``, ``fill_null``, ``is_null``,
    ``is_not_null``, ``when/then/otherwise``, ``cast`` and ``alias``. Each
    formula must hold at least one operator or a root solved by
    :func:`rheon.polars.ops.invert`, and the run at least one operator. A
    ``shift``, a cumulative or rolling function, ``over`` or an aggregation
    would depend on the chunking, and is refused by name when the query is
    built.

    .. rubric:: Returns

    The kind of frame it was given: the input's columns, unchanged and in
    order, then a column for each formula. Rows leave in input order, each once
    every window over it has resolved. A row whose window has not passed when
    the input ends gives null, unless ``save_state`` keeps it for the next run.

    .. rubric:: Raises

    ``TypeError``
        When the query is built: a value that is not an expression, an
        expression given to ``clock``, ``session`` or ``group``, a ``gap_cap``,
        ``restart_after_step_back`` or ``session_gap`` expression that is not
        one duration reading no column, a keyword under its old name, or a
        ``like`` that is not a spec.
    :class:`~rheon.RefusedValueError`
        A clock keyword given beside ``like=``. It is a ``ValueError``.
    :class:`~rheon.WrongTypeError`
        When the query is built, a window operator's input is not a number,
        or an increment's is neither a number nor temporal; or a column, read
        or not, is ``UInt128``, which rheon cannot read (the message
        names a cast to make). It is a ``TypeError``.
    ``ValueError``
        When the query is built:

        - a formula, a clock policy or a column that cannot run, such as a
          window looking ahead under ``group`` with no ``clock``, or
          ``half_life=float("inf")`` with no ``window_size`` for a mean, a
          variance or a standard deviation;
        - a formula that holds no window operator or invert, a run whose
          formulas hold no window operator, or a formula by position that
          has no name of its own;
        - a ``session_gap`` without ``session``, or a
          ``restart_after_step_back`` without ``clock``, which would do
          nothing;
        - an output name that collides, or ``chunk_size`` below 1;
        - a ``load_state`` that another call saved.

        And when the query runs: a step back of the clock, naming the row, or a
        state resumed on another input (Notes). Under py-polars 1.x these
        arrive inside Polars' ``ComputeError``, since the rows come from a
        Python source. Under 2.0 each is the ``ValueError`` itself.
    ``FileNotFoundError``
        ``load_state`` is not there, or the folder of ``save_state`` is not.
    ``IsADirectoryError``
        ``save_state`` is a folder, on every system. A ``load_state`` that is
        a folder raises it too on macOS and Linux, and ``PermissionError`` on
        Windows, where opening a folder fails that way.
    :class:`~rheon.polars.OrderNotGuaranteedWarning`
        A warning: the query before this call does not keep its rows in order,
        while a window is taken over rows in row order.
    :class:`~rheon.polars.ConsumedSourceWarning`
        A warning: a run that reads a source written in Python gave no rows,
        the shape of a stream that gives its rows once and was spent by an
        earlier run.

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

    - :mod:`rheon.polars.ops`, the operators, and the tables of ``closed`` and
      ``partial``.
    - ``lf.rheon.with_windows`` and ``df.rheon.with_windows``, the same call
      on a frame's ``rheon`` namespace.
    -
      `Make features that look back over the stream
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/make-window-features.md>`_,
      `Make a target that looks ahead
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/make-a-target-that-looks-ahead.md>`_
      and `Resume a window run
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/resume-a-window-run.md>`_,
      the guides.

    .. rubric:: Notes

    The operators are stateful kernels the core computes, each distinct one
    once. The formula around them is element-wise Polars, evaluated on each
    chunk the call emits. The formula is kept as a compact tree of the
    library's own, in the query and in a saved state, so a state saved under one
    Polars version loads under another: Polars' own serialized form of an
    expression changes between versions.

    **The clock.** A window is measured on the clock with each step capped at
    ``gap_cap``. A gap longer than ``gap_cap`` or a session change ends every
    window open across it, under each operator's ``partial``. A reset discards
    them: each gives null, and its row stays in the output. Only a window
    looking ahead is still open at a session change, so
    ``session_gap="reset"`` changes those windows and nothing else. Since
    every window ends at a session change, no window measures the clock's step
    across one, and the number a spec takes there would change nothing. So a
    session needs no ``session_gap`` here. A window looking ahead under
    ``closed="right"`` or ``"both"`` whose far edge is the last row before a
    cut or a reset, or its group's last row when the input ends, holds every
    row it covers, so it is whole, and gives its value under any ``partial``.
    A window looking ahead whose far edge lies past the input's last row is
    null.

    The clock is also read in input order, under the same settings. So a step
    back there is refused or, past ``restart_after_step_back``, resets every
    group, and a gap there ends every group's windows. With ``group`` a session
    is each group's, read on its own clock, so a clock that starts over with a
    session is a step back on the stream's. Without ``group`` the stream is the
    one group. A group silent past ``gap_cap`` is cut as the stream's clock
    passes the cap, before its next row can say its session changed, so a
    ``session_gap="reset"`` there discards only what is still open.

    Under ``like=spec``, a window looking ahead over a row the spec would skip
    is null, as the model never learns its target. The spec skips a row whose
    feature or weight it cannot use: null, NaN, infinite or past ``1e100`` in
    magnitude, each of which counts as null. When the spec names a ``weight``
    column, a row whose weight is ``0`` reads each backward, cross-group,
    profile, seasonal, and row operator at its own place without counting in
    any clock, window, cross-section, profile, seasonal ring, or row state,
    leaving every positive-weight row bit-identical to the stream with
    zero-weight rows removed; its forward windows are null. It is read as it
    arrives and holds nothing back, so at a stamp it shares with other rows
    it reads the rows of that stamp before it, as ``ties="prefix"`` reads a
    stamp, whatever ``ties`` says: under ``closed="right"`` or ``"both"`` a
    backward window and a cross-group operator give it the stamp's rows so
    far, where the stamp's other rows read the whole stamp under the default
    ``ties="instant"``, as Polars' ``rolling_*_by`` does.

    **The rows' order and memory.** A backward window under ``closed="right"``
    or ``"both"`` waits for the next distinct stamp (a clock value), and a
    look-ahead for its window to pass, so the output trails the input by
    one clock step for a backward window and by the longest window for a
    look-ahead. A
    group that falls silent holds every later row for at most ``gap_cap`` of
    the stream's time. Past that its next row is certain to open with a gap
    past the cap, so its windows end then. Only a clock column has a cap, so a
    look-ahead under ``group`` needs one, and is refused without it: each
    group's clock would count only its own rows, and a silent group would hold
    every later row to the end of the input. The rows a look-ahead holds are
    kept as the input's own chunks, not copied, so the memory is one window of
    input whatever its width. The kernels' own sums are one window of the rows
    that count in them.

    **It resumes.** ``save_state`` writes the kernels' sums and the rows still
    waiting, which the next run, given ``load_state``, emits first. When the
    input ends, the windows looking back that wait on the last stamp are read
    as they stand and their rows leave in this run, since no row can join them
    later: a resumed run refuses an input that starts at that stamp. The rows
    that wait are those with a window looking ahead still open. Feeding a
    stream in two runs gives what one run gives. Any resumed run refuses by
    name an input whose first row is at the last stamp the state read, unless
    that row starts a new session. A file boundary inside a tied stamp cannot
    be told from an input that repeats rows the state read, which would come
    out twice. So cut a stream into files between stamps. Without a clock
    column there is no stamp to compare, and a repeated row is not caught.

    A state one release saves loads in every later release, as a bank's
    does, the formula tree it holds included: its file names its version, and
    each later layout ships a loader for the one before.

    Under a slice of the output (``.head(n)``) the input is read only up to the
    row that resolved the *n*-th row, and the state records how many rows of
    the input were consumed so far. A run resumed with ``load_state`` on the
    *same input*, unsliced, skips those rows and goes on. So any chain of
    sliced runs gives what one run gives, whatever the chunk size. Such a state
    knows its input by its first row's clock and session, and by the last rows
    it read: the rows it holds that are the input's, or the last row alone
    where it holds none. An input whose first row differs is the next file when
    the clock settings take that row as a step forward or a new start, which is
    a step back past ``restart_after_step_back`` or a new session. The run then
    skips nothing and first returns the rows the state held. Besides the input
    at the last stamp read, a state saved under a slice refuses by name:

    - an input that steps back where the clock settings refuse it: the same input
      sliced by hand, or an overlapping file (a hand slice that starts after
      the last clock read is taken as the next file);
    - without a clock column, an input that does not begin with a new session;
    - an input that starts as the saved input did but differs where the state
      was cut, and one shorter than the rows consumed.

    A clock that starts over at the same stamp each day needs a session column
    for the next day's file to differ from the saved input at its first row.
    Without a clock column a row-count clock steps forward at every row. So the
    next file is one that begins with a new session (under ``group``, a new
    session of a group the state has read), and not with the saved input's
    first session, which marks the saved input itself. Without a session column
    either, there is no next file: resume on the same input. An input whose
    rows match the state's where it was cut is taken as the same input, so
    resume a stream whose rows can repeat (a daily grid with the same values)
    on the same input only. A state resumes only the call that saved it, on the
    same kind of clock.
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
    """Save the states of a run's stages as one file, written in full or not at all.

    A run that chains stateful stages, such as :func:`refresh_time`, then
    :func:`with_windows`, then a bank, keeps a state for each. Saved as
    separate files, a crash between two saves leaves stages that stopped at
    different rows, and a stream processor that commits its input's offsets
    after the saves has no single point to resume from. A checkpoint holds every
    stage's state in one file. The file is written beside ``path`` under
    another name, flushed to the disk, and renamed over ``path``, so a reader
    finds the old checkpoint or the new one and never a part of either. On
    macOS and Linux, once the call returns, the new one survives a power
    loss, since the folder is flushed after the rename; commit the offsets
    after it returns. On Windows, which has no call that flushes a folder,
    the rename is asked to write through to the disk before it returns; a
    filesystem that does not take that request, and a Unix filesystem that
    cannot flush a folder, give the weaker guarantee: a power loss soon
    after the call may bring back the old checkpoint, whole.

    .. rubric:: Parameters

    ``path``
        The file to write. Its folder must exist.
    ``stages``
        Each stage's state by a name of your choosing, in the order to keep
        them: a :class:`~rheon.polars.ModelBank`, whose state is saved; the
        bytes of a state, such as ``bank.save_bytes()``; or the path of a
        state file a stage wrote, such as ``with_windows(save_state=...)``.
        At least one.

    .. rubric:: Returns

    ``None``. :func:`load_checkpoint` reads the stages back.

    .. rubric:: Raises

    ``ValueError``
        No stage is given, a name is empty, or a state is not
        one this version of rheon saves, is damaged, or is itself a
        checkpoint. The file at ``path`` is left as it was.
    ``FileNotFoundError``
        The folder of ``path`` is not there, or a stage's path is not.
    ``IsADirectoryError``
        ``path`` is a folder.
    ``OSError``
        The file cannot be written, or the folder cannot be opened to be
        flushed; the file at ``path`` is left as it was. Or, once the new
        file is in place, flushing its folder failed: the message says the
        new checkpoint is in place and not known to survive a power loss.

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
    """Read back the stages of a checkpoint :func:`save_checkpoint` wrote.

    Each stage's state comes back as the bytes it was saved as, under its
    name and in the order it was saved. Hand each to the stage that saved
    it: a bank's to :meth:`ModelBank.load_bytes <rheon.polars.ModelBank.load_bytes>`,
    and a window run's or a grid's to that call's ``load_state``. Each loads
    there as a state file of its own would, in this release and every later
    one.

    .. rubric:: Parameters

    ``source``
        The checkpoint's path, or its bytes.

    .. rubric:: Returns

    A ``dict`` of each stage's name to its state's bytes.

    .. rubric:: Raises

    ``ValueError``
        The file is not a checkpoint (another state is named for what it is),
        is damaged, or was written by a newer version of rheon.
    ``FileNotFoundError``
        ``source`` is a path that is not there.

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
