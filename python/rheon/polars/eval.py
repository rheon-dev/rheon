"""Evaluation scores and model-comparison tests for a model bank's output.

Scores out-of-sample predictions per spec, slot, target, and group over a
whole frame, in clock windows, or incrementally chunk by chunk. Compares two
specs with Diebold-Mariano, Clark-West, Giacomini-White, and sequential tests,
evaluates conformal intervals and binary calibration, and selects grid points
in one streaming pass.

.. list-table::
   :header-rows: 1
   :widths: 26 42 32

   * - category
     - functions
     - streaming query memory
   * - point scores (whole frame, clock windows, multi-spec)
     - :func:`metrics`, :func:`window_metrics`, :func:`compare_specs`
     - one chunk plus ten sums per slot and group key (and window)
   * - incremental chunk sums
     - :func:`sums`, :func:`merge_sums`, :func:`from_sums`
     - one chunk plus ten sums per slot and group key
   * - unconditional and conditional spec tests
     - :func:`diebold_mariano`, :func:`clark_west`, :func:`giacomini_white`
     - one chunk plus per-key lag buffers and sums (256 KiB cap per target/key for Giacomini-White)
   * - anytime-valid sequential tests
     - :func:`seqtest`, :func:`mean_seqtest`
     - one chunk plus running counts and wealth/bounds per key
   * - binary calibration and ranking
     - :func:`classification_metrics`, :func:`reliability_bins`
     - one chunk plus two per-class t-digests and bins, or bins alone
   * - conformal intervals and quantile scores
     - :func:`interval_metrics` (and :func:`metrics` with ``quantiles``)
     - collects the scored columns because width strata and null quantiles read all rows
   * - long-form unpacking
     - :func:`unpack`
     - deferred until executed; then one chunk at a time
   * - single-pass grid selection
     - :func:`grid_search`
     - bank state, one chunk, and three sums per slot per split segment

**Pass a query for outputs too large for memory.** Every function that reads a
bank's output accepts a Polars ``LazyFrame`` query as well as an in-memory
``DataFrame`` frame, validating schema and options before the query runs.
Summary functions stream one chunk at a time into bounded running sums;
per-row functions (:func:`unpack`, :func:`seqtest`, :func:`mean_seqtest`, and
:func:`diebold_mariano`, :func:`clark_west`, and :func:`giacomini_white` with
``half_life``) return a ``LazyFrame``. To bound Polars' file read-ahead, see
`Cut what Polars reads ahead
<https://github.com/rheon-dev/rheon/blob/main/docs/how-to/bound-memory.md#cut-what-polars-reads-ahead>`__.
:func:`merge_sums` and :func:`from_sums` take collected ``DataFrame`` frames.

**Pass the spec dict when targets are renamed or formula targets.** Passing
the spec dict lets :func:`unpack` and scoring functions resolve targets from
:func:`rheon.spec.output_index` and infer ``binary`` from logistic/binomial
specs. Passing a spec name alone falls back to matching field suffixes against
column names.

``group`` accepts one column name or a sequence of column names (``None``
scores all rows together). ``min_samples`` sets the minimum scored rows per
group key; keys below it keep their row with ``n`` populated and derived
scores null. See `docs/DIAGNOSTICS.md
<https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md>`_ for
decision thresholds and recipes.
"""

from __future__ import annotations

import functools
import itertools
import math
import numbers
import operator
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import timedelta
from typing import Any, Literal, overload

import polars as pl

from rheon import _rheon as _native
from rheon._duration import Duration
from rheon._errors import RefusedValueError, WrongTypeError
from rheon._renamed import renamed_function, renamed_keywords
from rheon.polars._clock import clock_nanoseconds
from rheon.polars._errors import ColumnNotFoundError, OutputColumnNotFoundError
from rheon.polars._eval_classification import (
    compute_classification_metrics as _compute_classification_metrics,
)
from rheon.polars._eval_classification import (
    compute_reliability_bins as _compute_reliability_bins,
)
from rheon.polars._eval_compare import (
    LossSpec,
    apply_cw_pvalue,
    apply_hln_and_pvalue,
    build_loss_diffs,
    check_cw_options,
    check_dm_options,
    giacomini_white,
    hln_ew_factor_expr,
    mean_seqtest,
)
from rheon.polars._eval_intervals import (
    check_bool_flag as _check_bool_flag,
)
from rheon.polars._eval_intervals import (
    check_quantiles as _check_quantiles,
)
from rheon.polars._eval_intervals import (
    compute_interval_metrics as _compute_interval_metrics,
)
from rheon.polars._eval_intervals import (
    pinball_and_d2_frame as _pinball_and_d2_frame,
)
from rheon.polars._eval_intervals import (
    quantile_col_names as _quantile_col_names,
)

__all__ = [
    "metrics",
    "window_metrics",
    "interval_metrics",
    "classification_metrics",
    "reliability_bins",
    "compare_specs",
    "grid_search",
    "unpack",
    "seqtest",
    "mean_seqtest",
    "diebold_mariano",
    "giacomini_white",
    "clark_west",
    "sums",
    "merge_sums",
    "from_sums",
    "SUM_FIELDS",
    "RESERVED",
]

# The keywords renamed before 1.0 (docs/PLAN.md task 197): `min_obs` is
# Polars' `min_samples` for the same count, and `by` is `group`, the specs'
# word since 0.12.0 (review round 4, AP6); `window_metrics`' `every` was
# `rolling_metrics`' `window_size` (YB5). Literal tables, each whole: Sphinx's
# source parser fails on a `{**a, **b}` in a decorator, and then drops every
# `#:` comment of the module, so `SUM_FIELDS` and `RESERVED` went unrendered.
_GROUP = {"by": "group"}
_MIN_SAMPLES = {"min_obs": "min_samples"}
_BOTH = {"by": "group", "min_obs": "min_samples"}
_WINDOW = {"by": "group", "min_obs": "min_samples", "window_size": "every"}

#: The columns :func:`sums` produces beside the keys, in order: ten numbers
#: per (key, slot) are all the memory evaluating a stream takes.
SUM_FIELDS = (
    "n",
    "w",
    "mean_y",
    "mean_pred",
    "m2_y",
    "m2_pred",
    "cov",
    "sse",
    "hits",
    "signed",
)


def _frame(who: str, df: object, *, lazy: bool = False) -> None:
    """Refuse anything but a ``DataFrame``, and a ``LazyFrame`` where the
    call reads a query (``lazy``): a ``LazyFrame`` once reached Polars' own
    calls, which warned three times and then failed on ``LazyFrame is not
    subscriptable``."""
    if isinstance(df, pl.DataFrame):
        return
    if lazy:
        if isinstance(df, pl.LazyFrame):
            return
        msg = (
            f"{who}: the frame must be a Polars DataFrame or LazyFrame, but it is of type "
            f"{type(df).__name__}. Pass a Polars DataFrame, or a LazyFrame to read a query."
        )
        raise TypeError(msg)
    if isinstance(df, pl.LazyFrame):
        msg = (
            f"{who}: the frame must be a Polars DataFrame, but it is a LazyFrame. Pass the "
            f"query's result, lf.collect(), which runs the query and returns its rows."
        )
    else:
        msg = (
            f"{who}: the frame must be a Polars DataFrame, but it is of type {type(df).__name__}. "
            f"Pass a Polars DataFrame."
        )
    raise TypeError(msg)


def _spec_of(who: str, spec: str | dict) -> tuple[str, dict | None]:
    """``spec`` as the struct column's name and, when it is the spec dict,
    the dict too."""
    if isinstance(spec, str):
        return spec, None
    if isinstance(spec, dict) and isinstance(spec.get("name"), str):
        return spec["name"], spec
    if isinstance(spec, dict):
        msg = (
            f"{who}: spec must be a spec's name or the spec itself, but it is a dict with no "
            f"name, which no rheon.spec builder returns. Pass a spec built by rheon.spec, or "
            f"its name as a str."
        )
        raise TypeError(msg)
    msg = (
        f"{who}: spec must be a spec's name or the spec itself, but it is of type "
        f"{type(spec).__name__}. Pass the spec, or its name as a str."
    )
    raise TypeError(msg)


def _takes_spec[R](
    who: str, *, lazy: bool = False
) -> Callable[[Callable[..., R]], Callable[..., R]]:
    """A decorator for a call whose ``spec_name`` and ``spec=`` became one
    ``spec``, the name or the dict: the old forms, ``spec_name=`` and a name
    beside ``spec=``, are refused naming ``spec``, and a frame that is not a
    ``DataFrame`` (or a ``LazyFrame``, where ``lazy``) is refused by name."""

    def decorate(fn: Callable[..., R]) -> Callable[..., R]:
        @functools.wraps(fn)
        def wrapper(df: Any, *args: Any, **kwargs: Any) -> R:
            _frame(who, df, lazy=lazy)
            if "spec_name" in kwargs:
                msg = f"{who}: spec_name was merged into spec. Pass the name or the spec as spec."
                raise TypeError(msg)
            if args and isinstance(args[0], str) and isinstance(kwargs.get("spec"), dict):
                msg = (
                    f"{who}: a spec's name beside spec= was merged into spec. Pass the spec "
                    "alone as spec."
                )
                raise TypeError(msg)
            return fn(df, *args, **kwargs)

        return wrapper

    return decorate


def _logistic(spec: dict | None) -> bool:
    """Whether ``spec`` names a fit with ``loss = "logistic"``, whose
    ``pred`` is a probability and its target a 0/1 label: ``ftrl``'s default,
    one of ``sgd``'s losses, and a binomial ``glm``."""
    model = (spec or {}).get("model") or {}
    if model.get("type") == "glm":
        return model.get("family") == "binomial"
    loss = model.get("loss", "logistic" if model.get("type") == "ftrl" else None)
    return loss == "logistic"


def _binary(binary: bool | None, spec: dict | None) -> bool:
    """``binary`` as given, or read from the spec when ``None``: on for a
    logistic fit, off without a spec, where the loss cannot be known. A
    string is refused: ``"false"`` is a non-empty string, which Python reads
    as true, and scored a regression as a classifier."""
    numpy_bool = type(binary).__name__ == "bool_"
    if binary is not None and not isinstance(binary, (bool, numbers.Integral)) and not numpy_bool:
        msg = (
            f"rp.eval: binary must be True, False or None, but it is {binary!r}. Give "
            "True for a 0/1 target scored as a probability, False for a regression, or "
            "None to read it from the spec."
        )
        raise WrongTypeError(msg)
    return _logistic(spec) if binary is None else bool(binary)


def _pred_fields(who: str, df: pl.DataFrame, spec_name: str) -> list[str]:
    dtype = df.schema.get(spec_name)
    if dtype is None:
        msg = (
            f'{who}: spec "{spec_name}" has no output column in the frame, whose columns are '
            f"{df.columns}. Name a spec whose output column the frame holds."
        )
        raise OutputColumnNotFoundError(msg)
    if not isinstance(dtype, pl.Struct):
        msg = (
            f"{who}: column {spec_name!r} must be a spec's output column, but it is "
            f"{dtype}. Name a spec whose output column the frame holds."
        )
        raise TypeError(msg)
    fields = [f.name for f in dtype.fields if f.name.startswith("pred_")]
    if not fields:
        msg = (
            f"{who}: output column {spec_name!r} has no prediction fields (pred_*), since its "
            "model writes other fields: an ew_cov model statistics, a kmeans or micro model "
            "cluster assignments, an ew_class model a class and its posterior probabilities, "
            "and a seqtest model evidence. Read those fields with pl.col(...).struct.field(...), "
            "or pass a spec whose model predicts a target."
        )
        raise TypeError(msg)
    return fields


#: `rheon_core::INPUT_BOUND`: a magnitude beyond it is a missing value to
#: the bank, so it is one to :func:`seqtest` too.
_INPUT_BOUND = 1e100

#: Column names :func:`unpack` produces. Input columns with these names are
#: dropped rather than duplicated (the target's values come back as ``y``).
RESERVED = ("slot", "target", "pred", "y")


@overload
def unpack(
    df: pl.DataFrame, spec: str | dict, *, targets: Sequence[str] | None = None
) -> pl.DataFrame: ...


@overload
def unpack(
    df: pl.LazyFrame, spec: str | dict, *, targets: Sequence[str] | None = None
) -> pl.LazyFrame: ...


@_takes_spec("rp.eval.unpack", lazy=True)
def unpack(
    df: pl.DataFrame | pl.LazyFrame,
    spec: str | dict,
    *,
    targets: Sequence[str] | None = None,
) -> pl.DataFrame | pl.LazyFrame:
    """Unpack a spec's output column into long form with one row per input row and slot.

    Use it to compute custom metrics or plots with Polars expressions, placing
    each slot's prediction beside its target value. For standard out-of-sample
    scores, use :func:`metrics`.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` containing the input columns and the
        spec's output column.
    ``spec``
        Spec dict (recommended) or spec name. Passing the spec dict resolves
        each slot's target through :func:`rheon.spec.output_index`, supporting
        renamed targets (:func:`rheon.target`) and formula targets (read from
        the column written by :func:`rheon.polars.stream.with_windows`).
        Passing a bare name matches each ``pred_<suffix>`` field to the
        longest matching column name, which cannot resolve renamed targets or
        disambiguate columns that collide with ``__`` or ``@`` grid suffixes.
    ``targets``
        Candidate target column names used when ``spec`` is a bare name
        (defaults to all columns of ``df``; a bare string names one column).
        Ignored when ``spec`` is a spec dict.

    .. rubric:: Returns

    A ``DataFrame`` (or ``LazyFrame`` when ``df`` is a ``LazyFrame``) keeping
    all non-output columns of ``df`` outside :data:`RESERVED`, repeated once
    per slot with four columns appended:

    ``slot``
        Prediction field name, such as ``pred_y__r0.5@h500``.
    ``target``
        Target name carried by the slot.
    ``pred``, ``y``
        Prediction and observed target value on the row.

    .. rubric:: Raises

    ``TypeError``
        ``df`` is neither a ``DataFrame`` nor a ``LazyFrame``, ``spec`` is
        neither a name nor a spec dict, or the output column is not a struct
        or holds no ``pred_*`` fields.
    :class:`~rheon.OutputColumnNotFoundError`
        ``df`` has no output column for ``spec``.
    :class:`~rheon.ColumnNotFoundError`
        When ``spec`` is a dict, a slot's target column is missing from
        ``df``.
    ``ValueError``
        When ``spec`` is a bare name, no column matches a slot; or
        :func:`rheon.spec.output_index` rejects the spec dict.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        out = rp.ModelBank([spec]).fit_predict(df)
        long = rp.eval.unpack(out, spec)                       # one row per row of out and slot
        slot, target, pred, y = long.select("slot", "target", "pred", "y").row(399)
        print(f"{slot} predicts {target}: {pred:.3f} on the last row, where y is {y:.3f}")

    .. code-block:: text

        pred_y predicts y: 1.768 on the last row, where y is 1.479

    .. rubric:: See also

    - :func:`metrics`, standard out-of-sample scores per slot, target, and group.
    - :func:`rheon.spec.output_index`, slot, target, and grid metadata for a spec.

    .. rubric:: Notes

    Input columns named in :data:`RESERVED` (``slot``, ``target``, ``pred``,
    ``y``) are dropped before adding the unpacked columns so a target column
    named ``y`` does not collide.

    On a ``LazyFrame``, unpacking concatenates one projection per slot, which
    reads ``df`` once per slot. If ``df`` runs a model bank, write the bank's
    output to a file with ``sink_parquet`` first and unpack a scan of that
    file to avoid re-running the bank. To bound Polars' file read-ahead during
    streaming writes, see `Cut what Polars reads ahead
    <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/bound-memory.md#cut-what-polars-reads-ahead>`__.
    """
    if isinstance(df, pl.LazyFrame):
        return _unpack(df, spec, targets=targets, who="rp.eval.unpack")
    return _unpack(df, spec, targets=targets, who="rp.eval.unpack")


def _unpack[F: (pl.DataFrame, pl.LazyFrame)](
    df: F,
    spec: str | dict,
    *,
    targets: Sequence[str] | None = None,
    columns: Sequence[str] | None = None,
    who: str = "rp.eval.unpack",
) -> F:
    """:func:`unpack`, carrying of the input's columns only those in
    ``columns`` (all of them when ``None``). A score reads the key columns
    and the clock or weight beside ``pred`` and ``y``; carrying every input
    column once per slot made its long form the frame's width times the
    slots, 1.4 GiB from a 290 MiB frame of 43 columns and 8 slots, where
    the four columns it reads take 137 MiB."""
    probe = _probe(df)
    spec_name, slots = _slots(probe, spec, targets, who)
    keep = _kept(probe, columns)
    frames = [
        df.select(
            *keep,
            pl.lit(slot).alias("slot"),
            pl.lit(target).alias("target"),
            pl.col(spec_name).struct.field(slot).alias("pred"),
            y.alias("y"),
        )
        for slot, target, y in slots
    ]
    return pl.concat(frames)


def _probe(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """``df`` itself, or for a query a frame of no rows with the query's
    schema: what the checks of a spec and its columns read, so a query is
    refused as a frame is, with the same message, before it runs."""
    return df if isinstance(df, pl.DataFrame) else pl.DataFrame(schema=df.collect_schema())


def _slots(
    df: pl.DataFrame, spec: str | dict, targets: Sequence[str] | None, who: str
) -> tuple[str, list[tuple[str, str, pl.Expr]]]:
    """The spec's output column, and each of its ``pred`` fields with the
    target it predicts and the expression of the target's value."""
    spec_name, written = _spec_of(who, spec)
    fields = _pred_fields(who, df, spec_name)
    # With the spec in hand, the slot -> target mapping comes from
    # `output_index` -- the same Rust code that named the fields -- and each
    # target's value from the spec's own table of it, instead of the
    # heuristic name-parsing below, which exists only for callers who have a
    # frame but no spec.
    exact = {} if written is None else _spec_targets(written, df, who)
    slots = []
    for slot in fields:
        if slot in exact:
            target, y = exact[slot]
        else:
            target = _target_of(who, slot, df, targets)
            y = pl.col(target)
        slots.append((slot, target, y))
    return spec_name, slots


def _kept(df: pl.DataFrame, columns: Sequence[str] | None) -> list[str]:
    """The input columns :func:`unpack` carries: every one that is not a
    record or :data:`RESERVED`, or of those only the ones in ``columns``."""
    keep = [c for c, d in df.schema.items() if not isinstance(d, pl.Struct) and c not in RESERVED]
    if columns is not None:
        wanted = set(columns)
        keep = [c for c in keep if c in wanted]
    return keep


def _spec_targets(spec: dict, df: pl.DataFrame, who: str) -> dict[str, tuple[str, pl.Expr]]:
    """Each ``pred`` field of ``spec`` -> its target's name and the
    expression of the target's value on the frame."""
    from rheon import spec as _spec_mod
    from rheon._spec import target_name

    tables = {target_name(t): t for t in spec.get("targets") or []}
    idx = _spec_mod.output_index(spec).filter(pl.col("kind") == "pred")
    return {
        r["field"]: (
            r["target"],
            _target_value(
                who, r["field"], tables.get(r["target"]), r["target"], df, spec.get("model")
            ),
        )
        for r in idx.iter_rows(named=True)
        if r["target"] is not None
    }


def _target_value(
    who: str, slot: str, table: Any, name: str, df: pl.DataFrame, model: Any = None
) -> pl.Expr:
    """A target's value on the frame as the bank reads it: its column, or
    for a formula target the column of its own name that
    :func:`rheon.polars.stream.with_windows` writes, or for a ``tobit``
    bracket the value where its ends meet (equal, or once held to the
    spec's limits), null where it is a band. A value the bank would not
    learn from is dropped by :func:`_scored`."""

    def column(c: str) -> pl.Expr:
        if c not in df.columns:
            msg = (
                f"{who}: slot {slot!r} reads target {name!r} from column {c!r}, but the frame "
                f"has no such column (it has {df.columns}). Pass a frame that holds the target "
                f"column."
            )
            raise ColumnNotFoundError(msg)
        return pl.col(c)

    if table is None or isinstance(table, str):
        return column(name if table is None else table)
    if "formula" in table:
        if name not in df.columns:
            msg = (
                f"{who}: slot {slot!r} predicts formula target {name!r}, which the bank computes "
                f"as it learns and does not write out, and the frame has no column {name!r} to "
                f"score it against. Add the column with rp.stream.with_windows before scoring."
            )
            raise ColumnNotFoundError(msg)
        return pl.col(name)
    if "lower_bound" in table:
        return _bracket_value(column(table["lower_bound"]), column(table["upper_bound"]), model)
    return column(table["column"])  # a column renamed


def _bracket_value(lo: pl.Expr, hi: pl.Expr, model: Any) -> pl.Expr:
    """A bracket's value as the bank reads it: null where both ends are
    open (null, not finite, or past 1e100 in magnitude, as the bank reads
    any input) or the lower is above the upper; its ends where they are
    equal; else where they meet once each is clamped into the spec's limits
    (an open end taking the limit on its side); else null. A row whose
    limit column is not a usable number has none."""
    model = model or {}

    def usable(e: pl.Expr) -> pl.Expr:
        return e.is_finite() & (e.abs() <= 1e100)

    def limit(key: str) -> pl.Expr | None:
        if model.get(f"{key}_column") is not None:
            return pl.col(model[f"{key}_column"]).cast(pl.Float64)
        return None if model.get(key) is None else pl.lit(float(model[key]))

    left, right = limit("left"), limit("right")
    a = pl.when(usable(lo)).then(lo)
    b = pl.when(usable(hi)).then(hi)

    def held(e: pl.Expr, fill: pl.Expr | None) -> pl.Expr:
        if left is not None:
            e = pl.when(e < left).then(left).otherwise(e)
        if right is not None:
            e = pl.when(e > right).then(right).otherwise(e)
        return e if fill is None else e.fill_null(fill)

    a_c, b_c = held(a, left), held(b, right)
    bad_limit = pl.lit(False)
    for lim in (left, right):
        if lim is not None:
            bad_limit = bad_limit | lim.is_null() | ~lim.is_finite()
    return pl.when(bad_limit | (a > b)).then(None).when(a == b).then(a).when(a_c == b_c).then(a_c)


def _target_of(who: str, slot: str, df: pl.DataFrame, targets: Sequence[str] | None) -> str:
    """``pred_<target>[__combo][@hN]`` -> ``<target>``. Longest match wins, so
    targets whose names are prefixes of each other still resolve."""
    body = slot[len("pred_") :]
    if isinstance(targets, str):
        # One name, as `group` takes one: iterated, "ret" was the targets
        # "r", "e" and "t" (task 382a, A14).
        targets = [targets]
    candidates = targets if targets is not None else list(df.columns)
    matches = [
        t for t in candidates if body == t or body.startswith(t + "__") or body.startswith(t + "@")
    ]
    if not matches and targets is not None:
        msg = (
            f"{who}: no target in targets matches slot {slot!r}, so its target column is not "
            "known. Add the slot's target to targets, or pass the spec itself as spec."
        )
        raise ValueError(msg)
    if not matches:
        msg = (
            f"{who}: no column of the frame is named after slot {slot!r}, so its target column "
            "is not known. Add the target column to the frame, or, for a target named with "
            "rheon.target(name=), pass the spec itself as spec."
        )
        raise ValueError(msg)
    return max(matches, key=len)


def _group_keys(group: str | Iterable[str] | None) -> list[str]:
    """``group`` as the list of its key columns: a bare string is one key,
    as in Polars' ``group_by`` and ``over`` and a spec's ``group``. Iterated
    as a sequence, ``group="group"`` would be the keys ``g``, ``r``, ``o``,
    ``u``, ``p``. ``None`` is no key, as a spec's ``group=None`` is."""
    if group is None:
        return []
    return [group] if isinstance(group, str) else list(group)


def _exact_key_exprs(schema: Mapping[str, Any], keys: Sequence[str]) -> list[pl.Expr]:
    """The key columns as expressions whose Python values are the keys
    exactly, for a scorer that keys its states by them: a date or time
    column as its physical integer. A Python ``datetime``, ``timedelta`` or
    ``time`` holds microseconds, so two ``Datetime("ns")`` keys 1 ns apart
    read as one key and their rows as one group. :func:`_restore_keys`
    gives a result's key columns their dtype back."""
    return [pl.col(k).to_physical() if schema[k].is_temporal() else pl.col(k) for k in keys]


def _physical_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """``schema`` with each date or time dtype as its physical one, the
    dtype of the values :func:`_exact_key_exprs` gives."""
    return {
        k: pl.Series([], dtype=dt).to_physical().dtype if dt.is_temporal() else dt
        for k, dt in schema.items()
    }


def _restore_keys(out: pl.DataFrame, schema: Mapping[str, Any]) -> pl.DataFrame:
    """Each key column of ``out`` made from Python values, cast back to its
    dtype in ``schema``: a date or time from the physical value
    :func:`_exact_key_exprs` gives, the frame's own to the nanosecond, and a
    ``Categorical`` or ``Enum`` from its strings."""
    back = [
        pl.col(k).cast(dt) for k, dt in schema.items() if k in out.schema and out.schema[k] != dt
    ]
    return out.with_columns(back) if back else out


#: The names of the columns the scores make, beside :data:`RESERVED`'s:
#: :data:`SUM_FIELDS`, each score's name, and a window's ``window_start``.
#: A key, clock or weight column of one of these names collides with the
#: column made (task 382a, A6 and A11).
_SCORE_NAMES = (
    "r2", "ic", "hit_rate", "mse", "rmse", "brier_skill", "accuracy", "log_loss", "window_start",
)  # fmt: skip
_PRODUCED = (*RESERVED, *SUM_FIELDS, *_SCORE_NAMES)

#: The names a clock or a weight column may not take: :data:`RESERVED`,
#: which :func:`unpack` puts in its place, and for a clock the window's
#: ``window_start``, which a time window joins beside it.
_TAKEN_BY_LONG = {"clock": (*RESERVED, "window_start"), "weight": RESERVED}


def _check_columns(
    df: pl.DataFrame, who: str, *, produced: Iterable[str] = (), **roles: str | Iterable[str] | None
) -> None:
    """Each column a score reads beside a spec's output, by its role
    (``group``, ``clock``, ``weight``), checked to be in ``df``: a missing
    one is :class:`~rheon.ColumnNotFoundError`, a ``ValueError``
    too, as a bank's refusal of a missing column is. A column named in
    ``produced``, a name the call's result or its sums give a column of
    their own, is refused with ``ValueError``: named ``y`` or ``pred`` it
    was replaced by the unpacked target or prediction, so ``group="y"``
    keyed the scores by the target's value, and named ``n`` or ``w`` it
    raised Polars' ``DuplicateError``. An ``Object`` key is refused with
    :class:`~rheon.WrongTypeError`: it grouped a frame and failed
    over a query on Polars' internals (task 382a, A6, A11 and C9)."""
    produced = set(produced)
    for role, value in roles.items():
        # A key is a column of the result; a clock or a weight is read beside
        # the unpacked long form only, so only its own names collide there.
        taken = produced if role == "group" or not produced else set(_TAKEN_BY_LONG[role])
        for column in _group_keys(value):
            if column not in df.schema:
                msg = (
                    f"{who}: {role} column {column!r} is not in the frame, whose columns are "
                    f"{df.columns}. Name a column of the frame as {role}."
                )
                raise ColumnNotFoundError(msg)
            if column in taken:
                msg = (
                    f"{who}: {role} column {column!r} is named like a column the scores make "
                    f"({', '.join(sorted(taken))}), and would be confused with it. Rename the "
                    f"column, with df.rename({{{column!r}: ...}}), and pass the new name."
                )
                raise ValueError(msg)
            if role == "group" and isinstance(df.schema[column], pl.Object):
                msg = (
                    f"{who}: group column {column!r} is an Object column, which Polars can group "
                    "a frame by but not join or deduplicate a query's chunks by. Cast it to "
                    "String or Categorical."
                )
                raise WrongTypeError(msg)


def _check_min_samples(who: str, min_samples: object) -> None:
    """``min_samples`` a whole number of at least 0, numpy's integers
    included but not a bool: ``None``, ``True`` and -5 scored every key,
    20.5 thinned a key of 20 rows, and "30" raised Polars' error on
    comparing a string with a number (task 382a, A14)."""
    if isinstance(min_samples, bool) or not isinstance(min_samples, numbers.Integral):
        msg = (
            f"{who}: min_samples must be a whole number of rows, but it is {min_samples!r}. "
            "Give a whole number, such as the default 30."
        )
        raise WrongTypeError(msg)
    if min_samples < 0:
        msg = (
            f"{who}: min_samples must be a whole number of at least 0, but it is {min_samples}. "
            "Give 0 to score every key, or more."
        )
        raise ValueError(msg)


def _int_range(dtype: pl.DataType) -> tuple[int, int]:
    """The least and the greatest value of an integer ``dtype``."""
    bits = int(re.sub(r"\D", "", str(dtype)))
    if str(dtype).startswith("U"):
        return 0, 2**bits - 1
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def _usable(value: pl.Expr) -> pl.Expr:
    """Whether a float is one the bank learns from: finite, and within its
    input bound of 1e100; null where ``value`` is."""
    return value.is_finite() & (value.abs() <= _INPUT_BOUND)


#: `rheon_core::WEIGHT_FLOOR`: a weight other than 0 below it in magnitude is
#: missing to the bank, as one past `_INPUT_BOUND` is.
_WEIGHT_FLOOR = 1e-100


def _usable_weight(value: pl.Expr) -> pl.Expr:
    """Whether a weight is one the bank learns from: exactly 0, or finite
    and between 1e-100 and 1e100 in magnitude; null where ``value`` is."""
    magnitude = value.abs()
    return _usable(value) & ((magnitude >= _WEIGHT_FLOOR) | (magnitude == 0.0))


def _scored(long: pl.DataFrame) -> pl.DataFrame:
    """The rows of :func:`unpack`'s long form whose prediction and target are
    both values the bank would learn from: not null, not NaN, not infinite and
    not past its input bound of 1e100. The bank reads such a target as
    missing and still predicts its row. Dropping nulls alone would keep the
    row, make ``r2``, ``ic`` and ``mse`` NaN, and quietly lower
    ``hit_rate``.

    ``pred`` and ``y`` come back as ``Float64``, so every score is computed
    in doubles: a bank passes a ``Float32`` target through as it is, and its
    deviations were squared in single precision on a frame, 2e-8 apart from
    the same scores of a query (task 382a, A4)."""
    long = long.with_columns(pl.col("pred").cast(pl.Float64), pl.col("y").cast(pl.Float64))
    return long.filter(_usable(pl.col("pred")) & _usable(pl.col("y")))


def _no_hit(spec: dict | None) -> bool:
    """Whether ``spec`` names a fit with no sign to hit, whose ``hit_rate``
    the bank's ``emit_metrics`` nulls: a Poisson ``sgd`` (``loss =
    "poisson"``), where a rate is positive and a count never negative, so
    the sign test about zero agrees on every row and reads 1.0 whatever the
    fit; and a ``glm`` of every family but the binomial, whose mean is
    positive against a target never negative. Without ``spec``
    the loss cannot be known, and the sign test is read."""
    model = (spec or {}).get("model") or {}
    if model.get("type") == "glm":
        return (model.get("family") or "poisson") != "binomial"
    return model.get("type") == "sgd" and model.get("loss") == "poisson"


def _check_labels(long: pl.DataFrame, who: str) -> None:
    """Under ``binary``, refuse a scored row whose target is not 0 or 1: a
    regression target scored as a classifier's read a negative log loss
    and an accuracy with nothing to say why (task 382a, A15)."""
    bad = long.filter(~pl.col("y").is_in([0.0, 1.0])).head(1)
    if bad.height:
        row = bad.row(0, named=True)
        msg = (
            f"{who}: under binary the target is a 0/1 label, but slot {row['slot']!r} reads "
            f"target {row['target']!r}, which is {row['y']} on a scored row, where the log loss, "
            "the accuracy and the Brier skill score have no meaning. Pass binary=False to "
            "score it as a regression, or pass the 0/1 target column."
        )
        raise ValueError(msg)


def _thin(out: pl.DataFrame, min_samples: int, keep: Iterable[str]) -> pl.DataFrame:
    """``out`` with every column but the keys, ``n`` and ``keep`` null where
    ``n`` is below ``min_samples``: Polars' meaning of ``min_samples`` in
    ``rolling_*`` and ``ewm_*``, where a window too thin gives null and never
    leaves the result. The row stays, its count read (task 244, M-6)."""
    held = {"n", *keep}
    thin = pl.col("n") < min_samples
    return out.with_columns(
        pl.when(thin).then(None).otherwise(pl.col(c)).alias(c) for c in out.columns if c not in held
    )


@renamed_keywords("rp.eval.metrics", _BOTH)
@_takes_spec("rp.eval.metrics", lazy=True)
def metrics(
    df: pl.DataFrame | pl.LazyFrame,
    spec: str | dict,
    *,
    group: str | Iterable[str] | None = None,
    targets: Sequence[str] | None = None,
    min_samples: int = 30,
    binary: bool | None = None,
    mae: bool = False,
    quantiles: Sequence[float] | None = None,
) -> pl.DataFrame:
    """Score a spec's out-of-sample predictions over a whole frame or query.

    Use it to compute R², IC, hit rate, MSE, RMSE (plus optional MAE and
    quantile pinball / D² scores) per slot, target, and group key. For scores
    in clock windows use :func:`window_metrics`; for multiple specs side by
    side use :func:`compare_specs`; for incremental chunk accumulation use
    :func:`sums`; for streaming exponentially weighted scores kept inside the
    model, enable ``emit_metrics`` on the spec.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` containing the spec's output column.
        A ``LazyFrame`` is streamed one chunk at a time in bounded memory
        (unless ``quantiles`` is set).
    ``spec``
        Spec dict (recommended) or spec name, as in :func:`unpack`. Passing
        the dict resolves renamed and formula targets and infers ``binary``
        from the spec's loss or family.
    ``group``
        One group column name or a sequence of column names to score
        separately. ``None`` (default) scores all rows together.
    ``targets``
        Candidate target column names when ``spec`` is a bare name, as in
        :func:`unpack`.
    ``min_samples``
        Minimum scored rows required per key (default 30). Keys with fewer
        rows keep their row with ``n`` populated and derived scores null.
    ``binary``
        Whether to score predictions as binary probabilities against a 0/1
        target (renaming ``r2`` to ``brier_skill`` and ``hit_rate`` to
        ``accuracy``, and adding ``log_loss``). ``None`` (default) infers this
        from a logistic ``sgd``/``ftrl`` or binomial ``glm`` spec dict and
        defaults to ``False`` for a bare spec name. Non-0/1 targets are
        refused when enabled.
    ``mae``
        If ``True``, add ``mae``, the mean absolute error
        :math:`\\frac{1}{n} \\sum_i |y_i - \\hat{y}_i|` (default ``False``).
    ``quantiles``
        Optional sequence of quantile levels :math:`\\tau \\in (0, 1)`. For
        each level, adds ``pinball_q<τ>`` and ``d2_pinball_q<τ>`` (deviance
        explained relative to the group's empirical :math:`\\tau`-quantile
        under scikit-learn's ``average=True`` convention; null when fewer than
        2 rows or when the null loss is 0). ``None`` by default.

    .. rubric:: Returns

    A ``DataFrame`` with one row per ``slot``, ``target``, and ``group`` key,
    sorted by keys (omitting keys with zero scored rows):

    ``n``
        Number of scored rows.
    ``r2`` (or ``brier_skill`` under ``binary``)
        Out-of-sample R² against the target's sample mean (null when target
        variance is 0). Under ``binary``, the Brier skill score.
    ``ic``
        Pearson correlation between prediction and target (point-biserial
        correlation under ``binary``; null when either series is constant).
    ``hit_rate`` (or ``accuracy`` under ``binary``)
        Share of rows with matching signs where ``y != 0`` and ``pred != 0``
        (null for Poisson ``sgd`` or non-binomial ``glm`` specs passed as a
        dict). Under ``binary``, accuracy at threshold 0.5 across all rows.
    ``log_loss``
        Included under ``binary``: mean of
        ``-(y * ln(p) + (1 - y) * ln(1 - p))`` with ``p`` clipped to
        ``[1e-15, 1 - 1e-15]``.
    ``mse``, ``rmse``
        Mean squared residual and its square root (root Brier score under
        ``binary``).
    ``mae``, ``pinball_q<τ>``, ``d2_pinball_q<τ>``
        Included when ``mae=True`` or ``quantiles`` is set.

    .. rubric:: Raises

    Whatever :func:`unpack` raises for ``df`` and ``spec``, plus:

    :class:`~rheon.ColumnNotFoundError`
        A ``group`` column is missing from ``df``.
    ``ValueError``
        A ``group`` column collides with a produced column name; ``binary``
        encounters a target value other than 0 or 1; ``min_samples < 0``; or
        ``quantiles`` is empty, duplicated, or outside ``(0, 1)``.
    :class:`~rheon.WrongTypeError`
        A ``group`` column has ``Object`` dtype, or ``min_samples``, ``mae``,
        or ``quantiles`` has the wrong type.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        out = rp.ModelBank([spec]).fit_predict(df)
        scores = rp.eval.metrics(out, spec, group="stock_id")  # one row per slot, target and stock
        for row in scores.select("stock_id", "n", "r2", "hit_rate").iter_rows():
            print(f"{row[0]}: {row[1]} rows, r2 {row[2]:.3f}, hit rate {row[3]:.3f}")

    .. code-block:: text

        b0: 98 rows, r2 0.947, hit rate 0.898
        b1: 98 rows, r2 0.938, hit rate 0.939
        b2: 98 rows, r2 0.948, hit rate 0.949
        b3: 98 rows, r2 0.948, hit rate 0.929

    .. rubric:: See also

    - :func:`window_metrics`, the same scores in non-overlapping clock windows.
    - :func:`compare_specs`, side-by-side scores for several specs.
    - :func:`sums` and :func:`from_sums`, incremental chunk-by-chunk scoring.
    - `Diagnostics <https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md>`_,
      online diagnostics emitted alongside predictions.

    .. rubric:: Notes

    Only rows where both ``pred`` and ``y`` are finite and within the bank's
    input bound (``1e100``) are scored; warm-up rows with withheld predictions
    and null targets are excluded.

    On a ``LazyFrame`` (without ``quantiles``), the query runs once in chunks
    of 100,000 rows, reducing each chunk to the ten centered sums of
    :func:`sums` (plus log loss / MAE sums when requested) and merging via
    :func:`merge_sums`. To bound Polars' file read-ahead, see `Cut what Polars
    reads ahead
    <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/bound-memory.md#cut-what-polars-reads-ahead>`__.
    Over a single chunk, query results match frame results to the bit; across
    multiple chunks, rounding in each chunk's mean perturbs ``m2_y``,
    ``m2_pred``, ``cov``, ``r2``, and ``ic`` by roughly
    ``eps * |mean| / (spread * sqrt(N))`` (about ``1e-13`` at mean ``1e4``
    over 1,000 rows). Score targets whose level dwarfs their spread (such as
    raw prices) as differences or returns.

    For targets that never cross zero (such as raw price ratios), ``hit_rate``
    reads ``1.0`` regardless of fit quality. Pass the spec dict for Poisson
    ``sgd`` or non-binomial ``glm`` so ``hit_rate`` is nulled as in
    ``emit_metrics``.
    """
    return _metrics(
        df, spec, group=group, targets=targets, min_samples=min_samples, binary=binary,
        mae=mae, quantiles=quantiles, who="rp.eval.metrics",
    )  # fmt: skip


def _metrics(
    df: pl.DataFrame | pl.LazyFrame,
    spec: str | dict,
    *,
    group: str | Iterable[str] | None,
    targets: Sequence[str] | None,
    min_samples: int,
    binary: bool | None,
    who: str,
    mae: bool = False,
    quantiles: Sequence[float] | None = None,
) -> pl.DataFrame:
    """:func:`metrics`, refusing in the name of ``who``: the call made,
    :func:`compare_specs`' own where it scores each of its specs."""
    spec_name, written = _spec_of(who, spec)
    _check_min_samples(who, min_samples)
    mae = _check_bool_flag(who, "mae", mae)
    qs = _check_quantiles(who, quantiles)
    extra_produced = [*(("mae",) if mae else ()), *_quantile_col_names(qs)]
    _check_columns(_probe(df), who, group=group, produced=(*_PRODUCED, *extra_produced))
    binary = _binary(binary, written)
    keys = _keys(group)
    if isinstance(df, pl.LazyFrame):
        job = _job(
            df, written or spec_name, targets, group, None, binary, who, log_loss=True, mae=mae
        )
        merged = _query_sums(df, [job], keys=keys, weight=None)[0]
        if merged is not None:
            res = _thin(_scores(merged, keys, binary=binary), min_samples, keys)
        else:
            res = _thin(
                _scores(_frame_sums(_probe(df), job, keys, None), keys, binary=binary),
                min_samples,
                keys,
            )
    else:
        job = _job(
            df, written or spec_name, targets, group, None, binary, who, log_loss=True, mae=mae
        )
        s = _frame_sums(df, job, keys, None)
        res = _thin(_scores(s, keys, binary=binary), min_samples, keys)
    if qs:
        qdf = _pinball_and_d2_frame(
            df,
            job.spec_name,
            job.slots,
            job.keep,
            keys,
            qs,
            min_samples,
            scored_fn=_scored,
            weighed_fn=_weighed,
        )
        res = res.join(qdf, on=keys, how="left", maintain_order="left", nulls_equal=True)
    return res


#: Polars' duration text, every unit it takes: ``mo``, ``q`` and ``y`` are
#: the calendar's and have no fixed length.
_EVERY_TEXT = re.compile(r"(?:\d+(?:ns|us|ms|s|m|h|d|w|mo|q|y))+")
_CALENDAR_PART = re.compile(r"\d+(?:mo|q|y)")


def _is_calendar(every: object) -> bool:
    """Whether ``every`` is duration text with a month, quarter or year in
    it, which no number of nanoseconds measures."""
    return isinstance(every, str) and bool(_CALENDAR_PART.search(every.strip()))


def _calendar_every(every: str, dtype: pl.DataType, clock: str) -> int:
    """Check text with a calendar part, as ``group_by_dynamic`` would read
    it on a ``Datetime`` or ``Date`` clock: Polars' grammar, at least one
    unit above 0, and any fixed part a whole number of the column's steps.
    Returns the fixed part's nanoseconds (0 for none)."""
    text = every.strip()
    if not _EVERY_TEXT.fullmatch(text) or not re.search(r"[1-9]", text):
        msg = (
            f"rp.eval.window_metrics: every must be a duration above 0 in Polars' text, but it "
            f'is {every!r}. Give every as text such as "1mo", "1q" or "1y2w".'
        )
        raise ValueError(msg)
    fixed = _CALENDAR_PART.sub("", text)
    if fixed and re.search(r"[1-9]", fixed):
        return int(clock_nanoseconds(fixed, dtype, "rp.eval.window_metrics", "every", clock) or 0)
    return 0


def _polars_every(every: Any, ns: int | None) -> str | timedelta:
    """``every`` as ``group_by_dynamic`` takes it: text and a ``timedelta``
    as given, so Polars reads them its own way (its ``d``, ``w``, ``mo``,
    ``q`` and ``y`` follow the calendar; a ``timedelta``'s whole days are
    days), and an expression as the nanoseconds it evaluates to, a length of
    time."""
    if isinstance(every, str):
        return every.strip()
    if isinstance(every, timedelta):
        return every
    return f"{ns}ns"


def _dynamic_windows(
    long: pl.DataFrame, clock: str, every: str | timedelta, keys: list[str]
) -> pl.DataFrame:
    """``long`` with each row's ``window_start``: the left edge of its window
    in Polars' ``group_by_dynamic`` over ``keys``, closed and labelled on the
    left, the windows starting where Polars starts them. A row with no clock
    is in no window (its ``window_start`` is null)."""
    idx = "__po_row"
    while idx in long.columns:
        idx = "_" + idx
    long = long.with_row_index(idx)
    starts = (
        long.filter(pl.col(clock).is_not_null())
        .select(*keys, clock, idx)
        .sort(*keys, clock, maintain_order=True)
        .group_by_dynamic(clock, every=every, group_by=keys, closed="left", label="left")
        .agg(pl.col(idx))
        .explode(idx)
        .select(idx, pl.col(clock).alias("window_start"))
    )
    return long.join(starts, on=idx, how="left", maintain_order="left").drop(idx)


@renamed_keywords("rp.eval.window_metrics", _WINDOW)
@_takes_spec("rp.eval.window_metrics", lazy=True)
def window_metrics(
    df: pl.DataFrame | pl.LazyFrame,
    spec: str | dict,
    *,
    clock: str,
    every: float | Duration,
    group: str | Iterable[str] | None = None,
    targets: Sequence[str] | None = None,
    min_samples: int = 30,
    binary: bool | None = None,
    mae: bool = False,
    quantiles: Sequence[float] | None = None,
) -> pl.DataFrame:
    """Score a spec's out-of-sample predictions in non-overlapping clock windows.

    Use it to track how a spec's scores change over time, such as R² per hour
    or per day. Each row falls in one left-closed window, matching Polars'
    ``group_by_dynamic``. For one summary over the whole frame, use
    :func:`metrics`.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` containing the spec's output column
        and the ``clock`` column.
    ``spec``
        Spec dict (recommended) or spec name, as in :func:`metrics`.
    ``clock``
        Numeric, ``Datetime``, ``Date``, or ``Duration`` column placing each
        row into a window. Rows with null, non-finite, or out-of-bound float
        clocks are omitted. ``Time`` columns are refused.
    ``every``
        Window length in clock units: a positive finite number on numeric
        clocks (an integer on integer clocks); a Polars duration string such
        as ``"1h"`` or ``"1mo"``, a ``timedelta``, or a ``pl.duration``
        expression on ``Datetime`` or ``Date`` clocks; or a fixed-length
        duration (no months, quarters, or years) on ``Duration`` clocks.
    ``group``, ``targets``, ``min_samples``, ``binary``, ``mae``, ``quantiles``
        As in :func:`metrics`. Windows with fewer than ``min_samples`` rows
        keep their row with ``n`` populated and derived scores null.

    .. rubric:: Returns

    A ``DataFrame`` with :func:`metrics`' columns plus ``window_start`` (the
    window's left edge in ``clock``'s dtype) after the group keys, sorted by
    ``slot``, ``target``, ``group``, and ``window_start``.

    .. rubric:: Raises

    Whatever :func:`unpack` and :func:`metrics` raise, plus:

    ``ValueError``
        ``every`` is non-positive, non-finite, non-integer on an integer
        clock, or a calendar unit on a ``Duration`` clock; a window edge
        underflows or overflows the integer clock's dtype; ``clock`` collides
        with :data:`RESERVED` or ``window_start``; or a time-zoned query's
        clock steps back before an earlier chunk's window origin.
    :class:`~rheon.WrongTypeError`
        ``every`` is ``None`` or ``bool``, or ``clock`` is ``Time`` or neither
        numeric nor temporal.
    :class:`~rheon.ColumnNotFoundError`
        ``clock`` or a ``group`` column is missing from ``df``.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        out = rp.ModelBank([spec]).fit_predict(df)
        windows = rp.eval.window_metrics(out, spec, clock="t", every=100.0)   # 100 units of t each
        for start, n, r2 in windows.select("window_start", "n", "r2").iter_rows():
            print(f"from t = {start:.0f}: {n} rows, r2 {r2:.3f}")
        by_hour = rp.eval.window_metrics(out, spec, clock="ts", every="1h")    # a Datetime clock
        print(by_hour.height, "windows of an hour")

    .. code-block:: text

        from t = 0: 92 rows, r2 0.949
        from t = 100: 100 rows, r2 0.941
        from t = 200: 100 rows, r2 0.956
        from t = 300: 100 rows, r2 0.926
        8 windows of an hour

    .. rubric:: See also

    - :func:`metrics`, whole-frame scores without clock windows.
    - :func:`interval_metrics`, conformal interval scores in fixed-row windows.

    .. rubric:: Notes

    Windows match Polars' ``group_by_dynamic(clock, every=every, closed="left",
    label="left")`` per key:

    - Numeric clocks place edges at ``floor(clock / every) * every``. Use an
      integer clock when decimal edges must be exact.
    - ``Datetime`` and ``Date`` clocks treat ``"ns"`` through ``"h"`` as
      elapsed time and ``"d"``, ``"w"``, ``"mo"``, ``"q"``, and ``"y"`` as
      wall-calendar units. ``timedelta`` follows Polars' convention (whole
      days are calendar days); ``pl.duration`` is elapsed time.
    - ``Duration`` clocks place edges at integer multiples of ``every`` from 0.

    On a ``LazyFrame`` (without ``quantiles``), memory holds one chunk plus
    ten running sums per key and seen window; see `Cut what Polars reads ahead
    <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/bound-memory.md#cut-what-polars-reads-ahead>`__.
    For time-zoned clocks with fixed windows that do not divide a day (such as
    ``"90m"``), Polars anchors windows to each key's earliest timestamp. If a
    later chunk of a query steps back before an earlier chunk's origin and
    shifts window boundaries, the call raises ``ValueError``; sort the query
    by ``clock`` within each key or pass a collected frame.
    """
    who = "rp.eval.window_metrics"
    spec_name, written = _spec_of(who, spec)
    _check_min_samples(who, min_samples)
    mae = _check_bool_flag(who, "mae", mae)
    qs = _check_quantiles(who, quantiles)
    extra_produced = [*(("mae",) if mae else ()), *_quantile_col_names(qs)]
    if every is None or isinstance(every, bool):
        # `True` read as one clock unit, and `None` raised Python's own
        # comparison error.
        msg = (
            f"rp.eval.window_metrics: every must be a number of clock units or a duration, "
            f'but it is {every!r}. Give the windows\' length, such as 10 or "1d".'
        )
        raise WrongTypeError(msg)
    probe = _probe(df)
    dtype = probe.schema.get(clock)
    if dtype is None:
        # Named before the window is checked against it (review R2, P9).
        msg = (
            f"rp.eval.window_metrics: clock column {clock!r} is not in the frame, whose "
            f"columns are {probe.columns}. Name a column of the frame as clock."
        )
        raise ColumnNotFoundError(msg)
    _check_columns(probe, who, group=group, clock=clock, produced=(*_PRODUCED, *extra_produced))
    # The clock's dtype before `every` is read against it: a String clock was
    # refused for the window, not for itself (task 352).
    if not (dtype.is_numeric() or dtype.is_temporal()):
        msg = (
            f"rp.eval.window_metrics: clock column {clock!r} must be numeric or temporal, but "
            f"it is {dtype}. Cast the clock to a number or a Datetime."
        )
        raise WrongTypeError(msg)
    ns: int | None
    narrow: pl.DataType | None = None
    below: pl.Expr | None = None
    if isinstance(dtype, (pl.Datetime, pl.Date)) and isinstance(every, str) and _is_calendar(every):
        ns = _calendar_every(every, dtype, clock)
    else:
        ns = clock_nanoseconds(every, dtype, "rp.eval.window_metrics", "every", clock)
    if ns is None and not every > 0:  # type: ignore[operator]
        msg = (
            f"rp.eval.window_metrics: every must be above 0, but it is {every}. Give every a "
            f"positive number of clock units."
        )
        raise ValueError(msg)
    if ns is None and math.isinf(every):  # type: ignore[arg-type]
        # One bucket, whose `window_start` was NaN (review 2026-10-05, YB11).
        msg = (
            f"rp.eval.window_metrics: every must be finite, but it is {every}. Give every a "
            "finite number of clock units, or use rp.eval.metrics for one window over the "
            "whole frame."
        )
        raise ValueError(msg)
    if ns is None and dtype.is_integer():
        # The bucket's left edge in the clock's own dtype, as a temporal
        # clock's is, in integers, so no edge is rounded through a float; a
        # window that is not whole would put edges between the column's
        # values (review round 4, YB14).
        if not float(every).is_integer():  # type: ignore[arg-type]
            msg = (
                f"rp.eval.window_metrics: every must be a whole number, since clock column "
                f"{clock!r} is {dtype}, but it is {every!r}. Give every a whole number, or cast "
                "the clock to Float64."
            )
            raise ValueError(msg)
        whole = int(every)  # type: ignore[arg-type]
        low, high = _int_range(dtype)
        if whole > high:
            # Polars' own cast error, from the supertype the literal took
            # (task 382a, A13).
            msg = (
                f"rp.eval.window_metrics: every is {every!r}, which clock column {clock!r}, "
                f"{dtype}, cannot hold, so no window's edge but 0 is a value of the column. Cast "
                "the clock to Int64, or give a smaller every."
            )
            raise ValueError(msg)
        if low < 0:
            # In Int64, and back to the clock's dtype only where the edge
            # fits: the window of 100 that holds -120 starts at -200, which
            # Int8 wrapped to 56 (task 382a, A13). The edge is the clock less
            # its floor remainder, which never passes the clock's greatest
            # value; below the least value of an Int64 clock it is refused,
            # where `// whole * whole` wrapped to near the greatest (review
            # 2026-11-23, PY-1).
            c64 = pl.col(clock).cast(pl.Int64)
            start, below = _floor_edge(c64, whole)
            narrow = dtype if low > -(2**63) else None
        else:
            start = (pl.col(clock) // whole * whole).cast(dtype)
    elif ns is None:
        start = (pl.col(clock) / every).floor() * every
    elif isinstance(dtype, pl.Duration):
        # In the clock's own units where `every` is a whole number of them:
        # through its nanoseconds, a clock of milliseconds past 292 years
        # wrapped (review 2026-11-23, PY-1).
        per = {"ns": 1, "us": 10**3, "ms": 10**6}[dtype.time_unit]
        if ns % per == 0:
            start, below = _floor_edge(pl.col(clock).to_physical(), ns // per)
            start = start.cast(pl.Duration(dtype.time_unit))
        else:
            most = (2**63 - 1) // per
            physical = pl.col(clock).to_physical()
            unheld = (physical > most) | (physical < -most)
            start, below = _floor_edge(pl.when(unheld).then(None).otherwise(physical) * per, ns)
            start = start.cast(pl.Duration("ns")).cast(dtype)
            below = unheld | below
    else:
        start = None
    keys = ["slot", "target", *_group_keys(group), "window_start"]
    binary = _binary(binary, written)
    every_text = None if start is not None else _polars_every(every, ns)
    if isinstance(df, pl.LazyFrame):
        job = _job(df, written or spec_name, targets, group, None, binary, who, log_loss=True,
                   mae=mae, also=[clock])  # fmt: skip
        windows = _windowing(clock, start, every_text, keys[:-1], every, narrow, below)
        merged = _query_sums(df, [job], keys=keys, weight=None, prepare=windows)[0]
        if merged is not None:
            res = _thin(_scores(merged, keys, binary=binary), min_samples, keys)
        else:
            s = _frame_sums(probe, job, keys, None, windows)
            res = _thin(_scores(s, keys, binary=binary), min_samples, keys)
    else:
        job = _job(df, written or spec_name, targets, group, None, binary, who, log_loss=True,
                   mae=mae, also=[clock])  # fmt: skip
        windows = _windowing(clock, start, every_text, keys[:-1], every, narrow, below)
        s = _frame_sums(df, job, keys, None, windows)
        res = _thin(_scores(s, keys, binary=binary), min_samples, keys)
    if qs:
        q_windows = _windowing(clock, start, every_text, keys[:-1], every, narrow, below)
        qdf = _pinball_and_d2_frame(
            df,
            job.spec_name,
            job.slots,
            job.keep,
            keys,
            qs,
            min_samples,
            prepare=q_windows,
            scored_fn=_scored,
            weighed_fn=_weighed,
        )
        res = res.join(qdf, on=keys, how="left", maintain_order="left", nulls_equal=True)
    return res


@renamed_keywords("rp.eval.interval_metrics", _BOTH)
@_takes_spec("rp.eval.interval_metrics", lazy=True)
def interval_metrics(
    df: pl.DataFrame | pl.LazyFrame,
    spec: str | dict,
    *,
    group: str | Iterable[str] | None = None,
    targets: Sequence[str] | None = None,
    weight: str | None = None,
    window_rows: int | None = None,
    ssc_bins: int = 3,
    min_samples: int = 30,
    coverage: float | Sequence[float] | None = None,
) -> pl.DataFrame:
    r"""Evaluate prediction intervals emitted by a conformal spec.

    Use it to measure realized coverage, mean width, Winkler interval score,
    and size-stratified coverage (SSC) on single-level (``lo_*``, ``hi_*``)
    or multi-level (``lo_c<lvl>_*``, ``hi_c<lvl>_*``) conformal outputs. For
    point-prediction scores or quantile pinball loss, use :func:`metrics`.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` containing the spec's output column.
    ``spec``
        Spec dict (recommended, so nominal coverage levels and targets are
        read directly) or spec name. Passing a bare name for a single-level
        conformal spec also requires ``coverage``.
    ``group``
        One group column name or a sequence of column names to score
        separately. ``None`` (default) scores all rows together.
    ``targets``
        Candidate target column names when ``spec`` is a bare name, as in
        :func:`unpack`.
    ``weight``
        Optional non-negative weight column. Rows with zero, null, non-finite,
        or negative weight are skipped.
    ``window_rows``
        Optional positive integer window length. When set, splits each key's
        scored rows in arrival order into non-overlapping windows of
        ``window_rows`` rows, adding ``window_start`` (0, ``window_rows``, …).
    ``ssc_bins``
        Number of equal-count width strata for size-stratified coverage
        (default 3; must be at least 1).
    ``min_samples``
        Minimum scored rows per key (or window) required to report metrics
        (default 30). Keys below it keep their row with ``n`` filled and
        metric columns null.
    ``coverage``
        Optional nominal coverage level or sequence of levels in ``(0, 1)``
        to filter a multi-level spec or identify a single-level spec passed
        by name.

    .. rubric:: Returns

    A ``DataFrame`` sorted by ``slot``, ``target``, ``nominal_coverage`` (and
    ``group`` / ``window_start`` when set) with columns:

    ``n``
        Number of scored rows with finite ``y``, ``lo``, and ``hi``.
    ``coverage``
        Realized coverage over un-crossed intervals
        :math:`[l_i, u_i] = [\min(\text{lo}_i, \text{hi}_i), \max(\text{lo}_i, \text{hi}_i)]`.
    ``mean_width``
        Weighted mean interval width :math:`\frac{1}{W} \sum_i w_i (u_i - l_i)`.
    ``winkler``
        Mean Winkler interval score at :math:`\alpha = 1 - \text{nominal\_coverage}`:
        :math:`(u_i - l_i) + \frac{2}{\alpha}\bigl(\max(0, l_i - y_i) + \max(0, y_i - u_i)\bigr)`.
    ``ssc``
        Size-stratified coverage: minimum coverage across ``ssc_bins``
        equal-count bins sorted by interval width ascending (null when
        ``n < ssc_bins`` or any bin has zero weight).

    .. rubric:: Raises

    ``ValueError``
        The spec has no conformal interval fields, ``ssc_bins < 1``,
        ``window_rows < 1``, ``min_samples < 0``, ``coverage`` is outside
        ``(0, 1)`` or missing from the spec, or a ``group`` / ``weight``
        column collides with an output column name.
    :class:`~rheon.WrongTypeError`
        An argument has the wrong type (such as a non-integer ``ssc_bins`` or
        an ``Object`` ``group`` column).
    :class:`~rheon.ColumnNotFoundError`
        A ``group``, ``weight``, or target column is missing from ``df``.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge(
            "m", targets=["y"], features=["x0"], half_life=50.0, conformal=[0.8, 0.9]
        )
        out = rp.ModelBank([spec]).fit_predict(df)
        iv = rp.eval.interval_metrics(out, spec, ssc_bins=3)

    .. rubric:: See also

    - :func:`metrics`, point-prediction scores (R², IC, hit rate, MAE,
      pinball, and D² pinball).
    - :func:`window_metrics`, point-prediction scores in clock windows.

    .. rubric:: Notes

    Intervals are un-crossed with :math:`l = \min(\text{lo}, \text{hi})` and
    :math:`u = \max(\text{lo}, \text{hi})` before scoring. On a ``LazyFrame``,
    scored columns are collected into memory because width stratification
    ranks all rows within each key.
    """
    return _compute_interval_metrics(
        df,
        spec,
        group=group,
        targets=targets,
        weight=weight,
        window_rows=window_rows,
        ssc_bins=ssc_bins,
        min_samples=min_samples,
        coverage=coverage,
        spec_of_fn=_spec_of,
        probe_fn=_probe,
        check_min_samples_fn=_check_min_samples,
        check_columns_fn=_check_columns,
        group_keys_fn=_group_keys,
        kept_fn=_kept,
        slots_fn=_slots,
        weighed_fn=_weighed,
    )


@renamed_keywords("rp.eval.classification_metrics", _BOTH)
@_takes_spec("rp.eval.classification_metrics", lazy=True)
def classification_metrics(
    df: pl.DataFrame | pl.LazyFrame,
    spec: str | dict | None = None,
    *,
    pred: str | None = None,
    target: str | None = None,
    group: str | Iterable[str] | None = None,
    targets: Sequence[str] | None = None,
    weight: str | None = None,
    min_samples: int = 30,
    bins: int = 10,
    compression: float = 200.0,
    max_state_bytes: int | None = None,
    chunk_size: int | None = None,
) -> pl.DataFrame:
    r"""Compute binary classification metrics in bounded memory.

    Use it to compute ROC-AUC, PR-AUC, ECE, MCE, and Brier score over a frame
    or streaming query without storing all rows. For the full per-bin
    calibration table, use :func:`reliability_bins`; for log loss and Brier
    skill score, use :func:`metrics` with ``binary=True``.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` holding either a bank spec's output
        column or plain ``pred`` and ``target`` columns.
    ``spec``
        Optional spec dict or spec name (scores every ``pred_*`` slot of that
        spec). Leave ``None`` and pass ``pred`` and ``target`` to score plain
        columns directly.
    ``pred``
        Numeric predicted-score column name when ``spec`` is ``None``.
    ``target``
        Binary ``0``/``1`` or boolean target column name when ``spec`` is
        ``None``.
    ``group``
        Optional group column name or sequence of column names.
    ``targets``
        Optional candidate target column names when ``spec`` is a bare name.
    ``weight``
        Optional non-negative weight column. Rows with zero, null, non-finite,
        or negative weight are skipped.
    ``min_samples``
        Minimum usable positive-weight rows per key required to report
        derived scores (default 30). Keys below it keep counts and null
        scores.
    ``bins``
        Number of uniform reliability bins over ``[0, 1]`` for ECE and MCE
        (default 10; must be at least 1).
    ``compression``
        Merging t-digest compression per class (default 200.0; finite and at
        least 10.0). Higher values tighten ROC-AUC and PR-AUC rank accuracy
        with proportionally larger per-key digest state.
    ``max_state_bytes``
        Optional per-key byte budget (default 262,144; must be above 0).
    ``chunk_size``
        Optional chunk height when streaming chunks.

    .. rubric:: Returns

    A ``DataFrame`` sorted by keys (``slot``, ``target``, and ``group`` in
    spec mode; ``group`` in plain-column mode) with columns ``n``, ``n_pos``,
    ``n_neg``, ``weight_sum``, ``pos_rate``, ``roc_auc``, ``pr_auc``,
    ``ece``, ``mce``, and ``brier``. ``roc_auc`` and ``pr_auc`` are null when
    either class has zero weight.

    .. rubric:: Raises

    ``ValueError``
        Invalid mode combination, non-binary target values on positive-weight
        rows, invalid ``bins``, ``compression``, ``max_state_bytes``,
        ``min_samples``, or ``chunk_size``, or colliding column names.
    :class:`~rheon.WrongTypeError`
        An argument or column has an incompatible type.
    :class:`~rheon.ColumnNotFoundError`
        A ``pred``, ``target``, ``group``, or ``weight`` column is missing.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        df_bin = df.with_columns((pl.col("y") > 0).cast(pl.Float64).alias("y"))
        spec = rp.spec.ftrl("clf", targets=["y"], features=["x0", "x1"], half_life=50)
        out = rp.ModelBank([spec]).fit_predict(df_bin)
        scores = rp.eval.classification_metrics(out, spec, bins=10)

    .. rubric:: See also

    - :func:`reliability_bins`, exact per-bin calibration table behind ``ece``
      and ``mce``.
    - :func:`metrics`, point-prediction scores including ``log_loss`` and
      ``brier_skill``.

    .. rubric:: Notes

    Per key, positive and negative predictions are folded into two merging
    t-digests alongside exact uniform probability bins. At default
    ``compression=200.0`` (twice :func:`rheon.spec.tdigest`'s default of 100),
    maximum rank error halves from 2.0e-3 to 9.3e-4. ``roc_auc`` integrates
    :math:`P(S_+ > S_-) + \frac{1}{2} P(S_+ = S_-)` over the centroid
    distributions, and ``pr_auc`` computes Average Precision
    :math:`\sum_k (R_k - R_{k-1}) P_k` stepping from the highest centroid
    downward. ``ece`` and ``mce`` are exact over ``bins`` uniform bins on
    ``[0, 1]``, and ``brier`` is the exact weighted MSE
    :math:`\frac{1}{W} \sum_i w_i (p_i - y_i)^2`. When any prediction lies
    outside ``[0, 1]`` (for example raw margins), ``ece``, ``mce``, and
    ``brier`` return null while rank metrics ``roc_auc`` and ``pr_auc`` stay
    populated. Results are the same to the bit across chunk sizes on both
    ``DataFrame`` and ``LazyFrame``.
    """
    return _compute_classification_metrics(
        df,
        spec,
        pred=pred,
        target=target,
        group=group,
        targets=targets,
        weight=weight,
        min_samples=min_samples,
        bins=bins,
        compression=compression,
        max_state_bytes=max_state_bytes,
        chunk_size=chunk_size,
        probe_fn=_probe,
        check_min_samples_fn=_check_min_samples,
        check_columns_fn=_check_columns,
        group_keys_fn=_group_keys,
        slots_fn=_slots,
    )


@renamed_keywords("rp.eval.reliability_bins", _GROUP)
@_takes_spec("rp.eval.reliability_bins", lazy=True)
def reliability_bins(
    df: pl.DataFrame | pl.LazyFrame,
    spec: str | dict | None = None,
    *,
    pred: str | None = None,
    target: str | None = None,
    group: str | Iterable[str] | None = None,
    targets: Sequence[str] | None = None,
    weight: str | None = None,
    bins: int = 10,
    chunk_size: int | None = None,
) -> pl.DataFrame:
    r"""Compute a uniform-bin reliability table for binary probabilities.

    Use it to plot or inspect calibration curves across ``bins`` uniform
    intervals on ``[0, 1]`` without building t-digests. For summary metrics
    (ROC-AUC, PR-AUC, ECE, MCE, Brier), use :func:`classification_metrics`.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` holding either a bank spec's output
        column or plain ``pred`` and ``target`` columns.
    ``spec``
        Optional spec dict or spec name. Leave ``None`` and pass ``pred`` and
        ``target`` to score plain columns directly.
    ``pred``
        Numeric predicted-probability column name when ``spec`` is ``None``.
    ``target``
        Binary ``0``/``1`` or boolean target column name when ``spec`` is
        ``None``.
    ``group``
        Optional group column name or sequence of column names.
    ``targets``
        Optional candidate target column names when ``spec`` is a bare name.
    ``weight``
        Optional non-negative weight column. Rows with zero, null, non-finite,
        or negative weight are skipped.
    ``bins``
        Number of uniform bins over ``[0, 1]`` (default 10; must be at least
        1).
    ``chunk_size``
        Optional chunk height when streaming chunks.

    .. rubric:: Returns

    A ``DataFrame`` sorted by keys and ``bin`` with columns ``bin``,
    ``bin_lo``, ``bin_hi``, ``n``, ``weight_sum``, ``mean_pred``,
    ``mean_actual``, and ``abs_gap``. Empty bins keep ``n = 0``,
    ``weight_sum = 0.0``, and null means and gap.

    .. rubric:: Raises

    ``ValueError``
        Invalid mode combination, non-binary target values on positive-weight
        rows, ``bins < 1``, ``chunk_size < 1``, or colliding column names.
    :class:`~rheon.WrongTypeError`
        An argument or column has an incompatible type.
    :class:`~rheon.ColumnNotFoundError`
        A ``pred``, ``target``, ``group``, or ``weight`` column is missing.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        df_bin = df.with_columns((pl.col("y") > 0).cast(pl.Float64).alias("y"))
        spec = rp.spec.ftrl("clf", targets=["y"], features=["x0", "x1"], half_life=50)
        out = rp.ModelBank([spec]).fit_predict(df_bin)
        bins = rp.eval.reliability_bins(out, spec, bins=10)

    .. rubric:: See also

    - :func:`classification_metrics`, summary metrics including ``ece`` and
      ``mce`` aggregated from these bins.

    .. rubric:: Notes

    Each probability is clipped to ``[0, 1]`` and assigned to bin
    :math:`b = \min(\lfloor p \cdot B \rfloor, B - 1)`. Results are the same
    to the bit across chunk sizes on both ``DataFrame`` and ``LazyFrame``.
    """
    return _compute_reliability_bins(
        df,
        spec,
        pred=pred,
        target=target,
        group=group,
        targets=targets,
        weight=weight,
        bins=bins,
        chunk_size=chunk_size,
        probe_fn=_probe,
        check_columns_fn=_check_columns,
        group_keys_fn=_group_keys,
        slots_fn=_slots,
    )


def _windowing(
    clock: str,
    start: pl.Expr | None,
    every: str | timedelta | None,
    keys: list[str],
    given: object,
    narrow: pl.DataType | None = None,
    below: pl.Expr | None = None,
) -> Callable[[pl.DataFrame], pl.DataFrame]:
    """What puts each scored row of a long form in its window: the rows with
    a clock, each with its ``window_start``, by ``start`` or by Polars'
    ``group_by_dynamic`` over ``keys`` (``every``). Called on each chunk of
    a query in turn, it starts a key's windows where its first chunk
    started them: Polars counts a time-zoned clock's windows of a length
    that does not divide a day from a key's first row, so each chunk is
    windowed after a row at that first clock, which is then dropped.
    ``narrow`` is a signed integer clock's dtype narrower than ``Int64``,
    whose ``start`` is computed in ``Int64`` and cast back where it fits.
    ``below`` is true on a row whose window starts before the least value
    its clock's dtype holds, which is refused."""
    anchors: pl.DataFrame | None = None
    mark = "__po_anchor"

    def windowed(long: pl.DataFrame) -> pl.DataFrame:
        nonlocal anchors
        # A row with no clock is in no window, as Polars leaves a null key out
        # of `group_by_dynamic`; scored as a window of its own, it was a row
        # of null `window_start` (task 359). A float clock's NaN or infinity
        # is as unusable, and made windows labelled NaN, inf and -inf (task
        # 382a, A7); so is a float past 1e100 in magnitude, the largest a
        # float clock may have (task 657).
        has = pl.col(clock).is_not_null()
        if long.schema[clock].is_float():
            has = has & _usable(pl.col(clock))
        long = long.filter(has)
        if start is not None:
            if below is not None:
                unheld = long.filter(below)
                if unheld.height:
                    dtype = long.schema[clock]
                    msg = (
                        f"rp.eval.window_metrics: the window of every={given!r} that holds "
                        f"clock {unheld[clock][0]} starts before the least value clock column "
                        f"{clock!r}, {dtype}, can hold. Give a smaller every, or move the "
                        "clock's origin."
                    )
                    raise ValueError(msg)
            out = long.with_columns(start.alias("window_start"))
            if narrow is not None:
                edge = out.select(pl.col("window_start").arg_min()).item()
                if edge is not None and out["window_start"][edge] < _int_range(narrow)[0]:
                    msg = (
                        f"rp.eval.window_metrics: the window of every={given!r} that holds "
                        f"clock {out[clock][edge]} starts at {out['window_start'][edge]}, which "
                        f"clock column {clock!r}, {narrow}, cannot hold. Cast the clock to Int64."
                    )
                    raise ValueError(msg)
                out = out.with_columns(pl.col("window_start").cast(narrow))
            return out
        assert every is not None
        firsts = long.group_by(keys).agg(pl.col(clock).min())
        if anchors is None:
            anchors = firsts
            return _dynamic_windows(long, clock, every, keys)
        seen = firsts.join(anchors, on=keys, how="inner", nulls_equal=True, suffix="_was")
        back = seen.filter(pl.col(clock) < pl.col(f"{clock}_was"))
        for i in range(back.height):
            _check_step_back(back.slice(i, 1), clock, every, keys, given)
        # Each key's earliest clock so far, and the keys new in this chunk.
        earlier = seen.select(*keys, pl.min_horizontal(clock, f"{clock}_was").alias(clock))
        anchors = pl.concat(
            [
                anchors.join(earlier, on=keys, how="anti", nulls_equal=True),
                earlier,
                firsts.join(anchors, on=keys, how="anti", nulls_equal=True),
            ]
        )
        here = anchors.join(firsts.select(keys), on=keys, how="semi", nulls_equal=True)
        both = pl.concat(
            [
                here.with_columns(pl.lit(True).alias(mark)),
                long.with_columns(pl.lit(False).alias(mark)),
            ],
            how="diagonal",
        )
        return _dynamic_windows(both, clock, every, keys).filter(~pl.col(mark)).drop(mark)

    return windowed


def _floor_edge(value: pl.Expr, whole: int) -> tuple[pl.Expr, pl.Expr]:
    """The left edge of the window of ``whole`` that holds an ``Int64``
    ``value``, as the value less its floor remainder (Polars' ``%`` is the
    floor's, so the edge is ``value // whole * whole`` where that fits), and
    whether it is before the least ``Int64``."""
    rest = value % whole
    return value - rest, value < pl.lit(-(2**63), pl.Int64) + rest


def _check_step_back(
    row: pl.DataFrame, clock: str, every: str | timedelta, keys: list[str], given: object
) -> None:
    """Refuse a key whose clock steps back, in a later chunk of a query, to
    before the first clock of its earlier chunks, where its windows counted
    from that earlier first clock are not the windows counted from the new
    one. A frame in memory is windowed from each key's earliest clock."""
    was, now = row[f"{clock}_was"][0], row[clock][0]
    key = {k: row[k][0] for k in keys}
    pair = pl.concat(
        [row.select(*keys, clock), row.select(*keys, pl.col(f"{clock}_was").alias(clock))]
    )
    chained = _dynamic_windows(pair, clock, every, keys)["window_start"][1]
    alone = _dynamic_windows(pair.tail(1), clock, every, keys)["window_start"][0]
    if chained != alone:
        msg = (
            f"rp.eval.window_metrics: clock column {clock!r} steps back to {now} for "
            f"{key}, before {was}, where an earlier chunk of the query started its windows of "
            f"{given!r}, and windows of that length on this clock are counted from a key's "
            "first clock, so the chunks' windows would not be the frame's. Sort the query by "
            "the clock within each key, or run the query first and pass its result."
        )
        raise ValueError(msg)


#: Renamed :func:`window_metrics`, and its ``window_size`` ``every``, before
#: 1.0: the old names are refused, and the error names the new ones.
rolling_metrics = renamed_function(
    "rp.eval.rolling_metrics", "rp.eval.window_metrics", ", and window_size was renamed every"
)


def _takes_specs[R](fn: Callable[..., R]) -> Callable[..., R]:
    """:func:`compare_specs`' ``spec_names`` and ``specs=`` merged into one
    ``specs``, names or dicts: the old forms are refused naming ``specs``, as
    :func:`_takes_spec` does for one spec."""
    who = "rp.eval.compare_specs"

    @functools.wraps(fn)
    def wrapper(df: Any, *args: Any, **kwargs: Any) -> R:
        _frame(who, df, lazy=True)
        if "spec_names" in kwargs:
            msg = f"{who}: spec_names was merged into specs. Pass the names or the specs as specs."
            raise TypeError(msg)
        if args and "specs" in kwargs:
            msg = (
                f"{who}: a list of names beside specs= was merged into specs. Pass the specs "
                "alone as specs."
            )
            raise TypeError(msg)
        return fn(df, *args, **kwargs)

    return wrapper


@renamed_keywords("rp.eval.compare_specs", _BOTH)
@_takes_specs
def compare_specs(
    df: pl.DataFrame | pl.LazyFrame,
    specs: Iterable[str | dict],
    *,
    group: str | Iterable[str] | None = None,
    targets: Sequence[str] | None = None,
    min_samples: int = 30,
    binary: bool | None = None,
) -> pl.DataFrame:
    """Score several specs' out-of-sample predictions side by side in one table.

    Use it to compare :func:`metrics` across multiple specs already run in a
    bank. To test whether one spec's residuals are smaller than another's,
    use :func:`diebold_mariano`, :func:`clark_west`, :func:`giacomini_white`,
    :func:`seqtest`, or :func:`mean_seqtest`; to run and select grid points
    in one pass, use :func:`grid_search`.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` containing each spec's output column.
        A ``LazyFrame`` is streamed once across all specs in bounded memory.
    ``specs``
        Iterable of spec dicts or spec names, each read as in :func:`metrics`.
    ``group``, ``targets``, ``min_samples``
        As in :func:`metrics`, applied to every spec.
    ``binary``
        As in :func:`metrics`, applied to every spec. When ``None`` (default),
        inferred from the spec dicts and refused if some specs are binary
        classifiers and others are regressions.

    .. rubric:: Returns

    A ``DataFrame`` stacking :func:`metrics`' table for each spec with a
    leading ``spec`` column naming the spec. An empty ``specs`` iterable
    returns an empty ``DataFrame``.

    .. rubric:: Raises

    Whatever :func:`metrics` raises for each spec, plus ``ValueError`` when
    ``binary=None`` mixes binary and regression specs or when a ``group``
    column is named ``"spec"``.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        ridge = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        x0_only = rp.spec.ewridge("x0_only", targets=["y"], features=["x0"], half_life=100.0)
        out = rp.ModelBank([ridge, x0_only]).fit_predict(df)
        table = rp.eval.compare_specs(out, [ridge, x0_only])   # one row per spec and slot
        for name, n, r2, mse in table.select("spec", "n", "r2", "mse").iter_rows():
            print(f"{name}: {n} rows, r2 {r2:.3f}, mse {mse:.3f}")

    .. code-block:: text

        ridge: 392 rows, r2 0.946, mse 0.264
        x0_only: 394 rows, r2 0.737, mse 1.291

    .. rubric:: See also

    - :func:`metrics`, scores for a single spec.
    - :func:`diebold_mariano`, :func:`clark_west`, and :func:`giacomini_white`,
      formal loss-differential tests between two specs.
    - :func:`seqtest` and :func:`mean_seqtest`, anytime-valid sequential
      comparison tests.
    - `Compare two models
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/compare-two-models.md>`_,
      end-to-end comparison guide.

    .. rubric:: Notes

    Each spec is scored on its own ready rows, so specs with different
    warm-up lengths can have different row counts ``n``. Formal two-spec
    tests (:func:`diebold_mariano`, :func:`clark_west`,
    :func:`giacomini_white`) restrict to rows where both specs emit a
    residual. On a ``LazyFrame``, all specs are accumulated in a single
    streaming pass; see `Cut what Polars reads ahead
    <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/bound-memory.md#cut-what-polars-reads-ahead>`__.

    Choosing a formal comparison test:

    - **Non-nested mean loss:** :func:`diebold_mariano` tests the mean loss
      differential with Newey-West HAC variance and Kiefer-Vogelsang fixed-b
      critical values when ``lags > 0``.
    - **Nested squared error:** :func:`clark_west` adds back the estimation
      noise term ``(pred_small - pred_big)²`` that biases Diebold-Mariano
      toward the smaller model under the null (Clark and West, 2007).
    - **Conditional predictive ability:** :func:`giacomini_white` tests
      whether loss differentials are predictable from lagged differentials or
      exogenous instruments.
    - **Row-by-row sequential evidence:** :func:`seqtest` bets on the sign of
      ``|resid_b| - |resid_a|`` (which spec is closer more often, not smaller
      mean squared error), and :func:`mean_seqtest` tests bounded mean loss
      differentials with anytime-valid confidence sequences.
    """
    given = [_spec_of("rp.eval.compare_specs", s) for s in specs]
    if binary is None:
        reads = {_logistic(written) for _, written in given}
        if len(reads) > 1:
            logistic = [name for name, written in given if _logistic(written)]
            others = [name for name, written in given if not _logistic(written)]
            msg = (
                f'rp.eval.compare_specs: specs {logistic} are fits with loss="logistic" and '
                f"{others} are not, and the metrics of the two differ in kind. Pass the two sets "
                "in two calls, or set binary to True or False."
            )
            raise ValueError(msg)
        binary = reads.pop() if reads else False
    who = "rp.eval.compare_specs"
    _check_min_samples(who, min_samples)
    _check_columns(_probe(df), who, group=group, produced=(*_PRODUCED, "spec"))
    if isinstance(df, pl.LazyFrame):
        frames = _compare_query(df, given, group, targets, min_samples, binary)
    else:
        frames = [
            _metrics(
                df,
                written or name,
                group=group,
                targets=targets,
                min_samples=min_samples,
                binary=binary,
                who=who,
            ).with_columns(pl.lit(name).alias("spec"))
            for name, written in given
        ]
    cols = ["spec", *frames[0].columns[:-1]] if frames else []
    return pl.concat(frames).select(cols) if frames else pl.DataFrame()


def _compare_query(
    lf: pl.LazyFrame,
    given: list[tuple[str, dict | None]],
    group: str | Iterable[str] | None,
    targets: Sequence[str] | None,
    min_samples: int,
    binary: bool,
) -> list[pl.DataFrame]:
    """:func:`compare_specs`' tables over a query, every spec's sums read in
    one pass: each spec checked as :func:`metrics` checks it, in order, in
    :func:`compare_specs`' name."""
    who = "rp.eval.compare_specs"
    probe = _probe(lf)
    jobs = [
        _job(lf, written or name, targets, group, None, binary, who, log_loss=True)
        for name, written in given
    ]
    keys = _keys(group)
    frames = []
    for (name, written), merged in zip(
        given, _query_sums(lf, jobs, keys=keys, weight=None) if jobs else [], strict=True
    ):
        if merged is None:
            out = _metrics(probe, written or name, group=group, targets=targets,
                           min_samples=min_samples, binary=binary, who=who)  # fmt: skip
        else:
            out = _thin(_scores(merged, keys, binary=binary), min_samples, keys)
        frames.append(out.with_columns(pl.lit(name).alias("spec")))
    return frames


#: :func:`grid_search`'s scorings: each names the column it writes and
#: whether a lower value is the better one.
_SCORINGS = {"mse": True, "loglik": False}

#: The settings a spec's own grid varies, as :func:`rheon.spec.output_index`
#: names them: :func:`grid_search` writes a column for each that varies.
_GRID_COLUMNS = ("half_life", "ridge", "feature_set", "penalty")

#: :func:`grid_search`'s own columns, which a ``param_grid`` key may not take.
_SEARCH_COLUMNS = ("kind", "spec", "slot", "target", "n", "rank", "folds_chosen", *_SCORINGS)

#: What each of :func:`grid_search`'s rows is, by the field's kind in
#: :func:`rheon.spec.output_index`: a setting to choose among, or a
#: spec's own pick or blend of its grid, scored beside them and never chosen.
_SEARCH_KINDS = {
    "pred": "candidate",
    "loglik": "candidate",
    "pred_selected": "selected",
    "pred_averaged": "averaged",
}


def _points(param_grid: Any) -> list[dict[str, Any]]:
    """``param_grid`` as its list of points, in scikit-learn's
    ``ParameterGrid`` order: the keys sorted, the last key varying fastest."""
    who = "rp.eval.grid_search"
    if not isinstance(param_grid, Mapping) or not param_grid:
        msg = (
            f"{who}: param_grid must be a non-empty dict of each keyword's values, but it is "
            f'{param_grid!r}. Pass a dict such as {{"half_life": [50, 500]}}.'
        )
        raise TypeError(msg) if not isinstance(param_grid, Mapping) else RefusedValueError(msg)
    keys = sorted(param_grid)
    for key in keys:
        values = param_grid[key]
        if not isinstance(key, str):
            msg = (
                f"{who}: each key of param_grid must be a keyword of the spec builder, but one "
                f"is {key!r}. Use the builder's keyword names, as str, for keys."
            )
            raise TypeError(msg)
        if key in _SEARCH_COLUMNS:
            msg = (
                f"{who}: param_grid key {key!r} is the name of one of the result's own columns. "
                f"Rename the builder's keyword, or wrap the builder in a function that takes "
                f"another name."
            )
            raise ValueError(msg)
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
            msg = (
                f"{who}: param_grid[{key!r}] must be a list of the values to try, but it is "
                f"{values!r}. Give a non-empty list."
            )
            wrong_type = isinstance(values, (str, bytes)) or not isinstance(values, Sequence)
            raise TypeError(msg) if wrong_type else RefusedValueError(msg)
    return [
        dict(zip(keys, point, strict=True))
        for point in itertools.product(*(param_grid[k] for k in keys))
    ]


def _search_specs(
    specs: Any, param_grid: Mapping[str, Sequence[Any]] | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The specs to run, and each one's point of the grid (``{}`` without one)."""
    who = "rp.eval.grid_search"
    if callable(specs):
        points = _points(param_grid)
        built = []
        for point in points:
            name = ", ".join(f"{k}={v}" for k, v in point.items())
            spec = specs(name, **point)
            if not isinstance(spec, dict) or spec.get("name") != name:
                got = spec.get("name") if isinstance(spec, dict) else type(spec).__name__
                msg = (
                    f"{who}: the spec builder must return a spec named by its first argument, "
                    f"but called with {name!r} it returned {got!r}. Name the spec it returns "
                    f"by its first argument, as rheon.spec's builders do."
                )
                raise ValueError(msg)
            built.append(spec)
        return built, points
    if param_grid is not None:
        msg = (
            f"{who}: param_grid needs a spec builder to call, but specs holds specs already "
            f"built. Pass a builder, such as rheon.spec.ewridge, as specs, or leave out param_grid."
        )
        raise RefusedValueError(msg)
    given = [specs] if isinstance(specs, dict) else list(specs)
    if not given or not all(isinstance(s, dict) for s in given):
        if not isinstance(specs, (list, tuple)):
            got = f"of type {type(specs).__name__}"
        elif not given:
            got = "an empty list"
        else:
            got = "a list holding something other than a spec"
        msg = (
            f"{who}: specs must be a spec, a list of specs or a spec builder, but it is {got}. "
            f"Pass one of those."
        )
        raise TypeError(msg)
    return given, [{} for _ in given]


def _time_series_folds(n: int, n_splits: int, gap: int) -> list[tuple[int, int, int]]:
    """Each fold as ``(choose_end, test_start, test_end)``, in rows: scikit-learn's
    ``TimeSeriesSplit(n_splits, gap=gap)`` over ``n`` rows, each fold's choice read
    from the rows before ``choose_end`` and scored on ``test_start:test_end``."""
    who = "rp.eval.grid_search"
    # Any whole number, numpy's integers included (task 352), but not a bool.
    wrong_type = isinstance(n_splits, bool) or not isinstance(n_splits, numbers.Integral)
    if wrong_type or operator.index(n_splits) < 1:
        msg = (
            f"{who}: n_splits must be a whole number of at least 1, but it is {n_splits!r}. "
            f"Set n_splits to 1 or more."
        )
        raise WrongTypeError(msg) if wrong_type else ValueError(msg)
    wrong_type = isinstance(gap, bool) or not isinstance(gap, numbers.Integral)
    if wrong_type or operator.index(gap) < 0:
        msg = (
            f"{who}: gap must be a whole number of rows of at least 0, but it is {gap!r}. "
            f"Set gap to 0 or more."
        )
        raise WrongTypeError(msg) if wrong_type else ValueError(msg)
    n_splits, gap = operator.index(n_splits), operator.index(gap)
    test_size = n // (n_splits + 1)
    first = n - n_splits * test_size
    if test_size < 1:
        have = "1 row is" if n == 1 else f"{n} rows are"
        remedy = (
            f"fewer n_splits, {n - 1} at most, or more rows"
            if n >= 2
            else f"{n_splits + 1} rows at least, or fewer n_splits"
        )
        msg = (
            f"{who}: n_splits={n_splits} cuts the rows into {n_splits + 1} spans of a row or "
            f"more, but {have} too few. Give {remedy}."
        )
        raise ValueError(msg)
    if first - gap < 1:
        msg = (
            f"{who}: the first span, rows 0-{first - 1} of {n} at n_splits={n_splits}, is "
            f"{first} row{'' if first == 1 else 's'}, and gap={gap} leaves none of them to "
            f"choose from. Give a smaller gap, below {first}, fewer n_splits, or more rows."
        )
        raise ValueError(msg)
    return [(s - gap, s, s + test_size) for s in range(first, n, test_size)]


def _search_slots(
    specs: list[dict[str, Any]], frame: pl.DataFrame, scoring: str
) -> list[dict[str, Any]]:
    """One record per field :func:`grid_search` scores: its spec, field and
    target, the target's value as an expression, the spec grid's settings,
    and what its row is: ``"candidate"``, a setting to choose among, or
    ``"selected"`` and ``"averaged"``, ``emit_selected``'s and
    ``emit_averaged``'s fields, scored beside them and never chosen."""
    from rheon import spec as _spec_mod

    slots = []
    for i, spec in enumerate(specs):
        idx = _spec_mod.output_index(spec)
        if scoring == "loglik":
            rows = idx.filter(pl.col("kind") == "loglik")
            if rows.is_empty():
                msg = (
                    f'rp.eval.grid_search: spec "{spec["name"]}" writes no loglik field to score '
                    'by scoring="loglik", which only bocpd, hmm and deco write. Use '
                    'scoring="mse" for a spec that predicts a target.'
                )
                raise ValueError(msg)
            for r in rows.iter_rows(named=True):
                slots.append(
                    {
                        "spec": i,
                        "field": r["field"],
                        "target": None,
                        "y": None,
                        "kind": _SEARCH_KINDS[r["kind"]],
                        **{c: r[c] for c in _GRID_COLUMNS},
                    }
                )
            continue
        targets = _spec_targets(spec, frame, "rp.eval.grid_search")
        if not targets:
            msg = (
                f'rp.eval.grid_search: spec "{spec["name"]}" makes no prediction of a target to '
                'score by scoring="mse", and only bocpd, hmm and deco write the loglik that '
                'scoring="loglik" scores. Pass specs that predict a target, or bocpd, hmm or deco '
                'specs with scoring="loglik".'
            )
            raise ValueError(msg)
        rows = idx.filter(pl.col("kind").is_in(["pred", "pred_selected", "pred_averaged"]))
        for r in rows.iter_rows(named=True):
            if r["kind"] == "pred":
                if r["field"] not in targets:
                    continue
                target, y = targets[r["field"]]
            else:
                target = r["target"]
                y = next(v for t, v in targets.values() if t == target)
            slots.append(
                {
                    "spec": i,
                    "field": r["field"],
                    "target": target,
                    "y": y,
                    "kind": _SEARCH_KINDS[r["kind"]],
                    **{c: r[c] for c in _GRID_COLUMNS},
                }
            )
    _check_same_data(specs, slots, scoring)
    return slots


def _check_same_data(
    specs: list[dict[str, Any]], slots: list[dict[str, Any]], scoring: str
) -> None:
    """Refuse to rank slots that score different data against each other: a
    log density compares two models only as densities of the same columns,
    and a squared error two predictions only of the same quantity. Ranked
    together, ``bocpd`` over a column and over that column times 1000 read
    ranks by the scale alone, and two targets named ``ret`` read from ``y``
    and from a column a thousand times larger got one choice (task 382a,
    C5)."""
    who = "rp.eval.grid_search"
    if scoring == "loglik":
        data: dict[frozenset[str], list[str]] = {}
        for spec in specs:
            data.setdefault(frozenset(spec.get("features") or ()), []).append(spec["name"])
        if len(data) > 1:
            sets = "; ".join(f"{names} model {sorted(cols)}" for cols, names in data.items())
            msg = (
                f'{who}: scoring="loglik" ranks log densities, which compare two models only '
                f"as densities of the same columns, but the specs model different ones: {sets}. "
                "Pass the specs of each set of columns in a call of their own."
            )
            raise ValueError(msg)
        return
    read: dict[str, dict[str, list[str]]] = {}
    for slot in slots:
        names = read.setdefault(slot["target"], {}).setdefault(str(slot["y"]), [])
        if specs[slot["spec"]]["name"] not in names:
            names.append(specs[slot["spec"]]["name"])
    for target, columns in read.items():
        if len(columns) > 1:
            ways = "; ".join(f"{names} read {column}" for column, names in columns.items())
            msg = (
                f"{who}: target {target!r} is read from different columns by different specs "
                f"({ways}), so their squared errors are of different quantities and cannot be "
                "ranked together. Name each target after what it reads, with "
                "rheon.target(column, name=...), or score the specs in separate calls."
            )
            raise ValueError(msg)


def _slot_sums(
    chunk: pl.DataFrame, specs: list[dict[str, Any]], slots: list[dict[str, Any]], scoring: str
) -> tuple[list[tuple[float, int, int]], dict[str | None, int]]:
    """Each slot's sum of squared errors, or of ``loglik``, and its row count,
    over the rows of ``chunk`` where every slot of its target has a value,
    with the rows it has a value on alone; and the rows each target is
    present on (under ``loglik``, every row). The last two only name the
    late setting when no row is common to all."""

    def value(s: dict[str, Any]) -> pl.Expr:
        return pl.col(specs[s["spec"]]["name"]).struct.field(s["field"]).cast(pl.Float64)

    exprs = []
    for target in dict.fromkeys(s["target"] for s in slots):
        mine = [(k, s) for k, s in enumerate(slots) if s["target"] == target]
        common = pl.all_horizontal(
            [_usable(value(s)) for _, s in mine]
            + ([] if scoring == "loglik" else [_usable(mine[0][1]["y"].cast(pl.Float64))])
        ).fill_null(False)
        known = pl.len() if scoring == "loglik" else _usable(mine[0][1]["y"].cast(pl.Float64)).sum()
        exprs.append(known.cast(pl.Int64).alias(f"t{mine[0][0]}"))
        for k, s in mine:
            v = value(s) if scoring == "loglik" else (value(s) - s["y"].cast(pl.Float64)) ** 2
            exprs.append(v.filter(common).sum().alias(f"s{k}"))
            exprs.append(common.sum().cast(pl.Int64).alias(f"n{k}"))
            exprs.append(_usable(value(s)).sum().cast(pl.Int64).alias(f"o{k}"))
    row = chunk.select(exprs).row(0, named=True)
    sums = [(float(row[f"s{k}"]), int(row[f"n{k}"]), int(row[f"o{k}"])) for k in range(len(slots))]
    present = {s["target"]: int(row[f"t{k}"]) for k, s in enumerate(slots) if f"t{k}" in row}
    return sums, present


def grid_search(
    source: pl.LazyFrame | pl.DataFrame,
    specs: dict[str, Any] | Sequence[dict[str, Any]] | Callable[..., dict[str, Any]],
    param_grid: Mapping[str, Sequence[Any]] | None = None,
    *,
    n_splits: int = 5,
    gap: int = 0,
    scoring: Literal["mse", "loglik"] = "mse",
    chunk_size: int | None = None,
    threads: int | None = None,
) -> pl.DataFrame:
    """Score every grid point in one streaming pass and evaluate sequential selection.

    Use it to choose spec settings (such as ``half_life``, ``ridge``, or
    ``learning_rate``) from out-of-sample residuals and measure how well
    sequential selection performs on unseen test spans. To compare specs
    already fitted on a frame, use :func:`compare_specs`.

    .. rubric:: Parameters

    ``source``
        Input ``LazyFrame`` or ``DataFrame`` streamed once in chunks through
        one :class:`~rheon.polars.ModelBank`. A ``LazyFrame`` is counted first
        to place splits (read from parquet footers when scanning parquet
        files).
    ``specs``
        A spec dict, a sequence of spec dicts, or a callable invoked as
        ``specs(name, **point)`` for each grid point in ``param_grid``. When a
        callable is passed, the returned spec must carry the ``name`` passed
        as its first argument.
    ``param_grid``
        Mapping of builder keyword names to non-empty sequences of values,
        expanded in scikit-learn ``ParameterGrid`` order (keys sorted, last
        key varying fastest). Leave ``None`` when ``specs`` are already built.
        Keys may not collide with result column names.
    ``n_splits``
        Number of test spans (default 5). Divides ``n`` rows into
        ``n_splits + 1`` spans matching scikit-learn's
        ``TimeSeriesSplit(n_splits, gap=gap)``, with the last ``n_splits``
        spans each of length ``n // (n_splits + 1)`` (``n_splits=1`` gives one
        test span of ``n // 2`` rows).
    ``gap``
        Number of stream rows skipped between each selection span and its
        test span (default 0). Set ``gap`` to the target's lookahead in stream
        rows (roughly ``h * G`` for ``G`` interleaved groups with an ``h``-step
        target).
    ``scoring``
        ``"mse"`` (default, lower is better) for target predictions, or
        ``"loglik"`` (higher is better) for ``bocpd``, ``hmm``, and ``deco``
        predictive log-likelihoods.
    ``chunk_size``
        Rows processed per chunk, as in
        :meth:`~rheon.polars.ModelBank.fit_predict_batches` (``None`` uses
        100,000 rows for a ``LazyFrame`` and takes a ``DataFrame`` whole).
    ``threads``
        Worker thread count passed to :class:`~rheon.polars.ModelBank`
        (``None`` uses the shared pool).

    .. rubric:: Returns

    A ``DataFrame`` containing, per target, one row per scored slot in grid
    order followed by a ``kind == "choice"`` row:

    ``kind``
        ``"candidate"`` for selectable slots, ``"selected"`` or ``"averaged"``
        for a spec's ``emit_selected`` / ``emit_averaged`` fields (scored
        alongside but never chosen), or ``"choice"`` for the out-of-sample
        score of choosing the best slot prior to each test span.
    ``spec``
        Spec name (null on the ``"choice"`` row).
    ``param_grid`` keys and varying spec-grid columns
        Parameter values for each grid point (``half_life``, ``ridge``,
        ``feature_set``, ``penalty`` included when they vary across grid
        points; null on ``"choice"``).
    ``slot``, ``target``
        Output field scored and its target (null ``target`` under
        ``scoring="loglik"``; null ``slot`` on ``"choice"``).
    ``n``, ``mse`` or ``loglik``
        Scored row count and pooled score over the test spans.
    ``rank``
        1-based rank over test spans among ``"candidate"`` rows (ties share
        the lower rank; null on other rows).
    ``folds_chosen``
        Count of test spans on which the selection rule picked this slot
        (ties go to the first in grid order; null on non-candidate rows).

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid argument types for ``source``, ``specs``, ``param_grid``,
        ``n_splits``, ``gap``, or ``chunk_size``.
    :class:`~rheon.RefusedValueError`
        ``param_grid`` passed with pre-built ``specs``, empty ``param_grid``,
        or an empty parameter value list.
    :class:`~rheon.ColumnNotFoundError`
        A spec's target column is missing from ``source`` (formula targets are
        not computed into ``source`` and cannot be scored here).
    ``ValueError``
        Invalid ``scoring``, ``n_splits < 1``, ``gap < 0``, ``chunk_size < 1``;
        builder returns a differently named spec; ``param_grid`` collides with
        output columns; specs have no scorable fields or read different
        targets / feature sets; a query returns a different row count than
        counted; or the first selection span has no rows predicted by every
        slot.

    .. rubric:: Examples

    This code reads ``ticks.parquet`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        import functools

        sgd = functools.partial(rp.spec.sgd, targets=["y"], features=["x0", "x1"], half_life=1000.0)
        table = rp.eval.grid_search(
            pl.scan_parquet("ticks.parquet"), sgd, {"learning_rate": [0.001, 0.01, 0.1]}, n_splits=4
        )
        points = table.filter(pl.col("kind") == "candidate")     # one row per grid point
        for rate, mse, rank in points.select("learning_rate", "mse", "rank").iter_rows():
            print(f"learning_rate={rate}: mse {mse:.3f}, rank {rank}")
        choice = table.filter(pl.col("kind") == "choice")        # the score of choosing
        print(f"choosing from earlier rows: mse {choice['mse'][0]:.3f}")

    .. code-block:: text

        learning_rate=0.001: mse 3.130, rank 3
        learning_rate=0.01: mse 0.386, rank 2
        learning_rate=0.1: mse 0.304, rank 1
        choosing from earlier rows: mse 0.304

    .. rubric:: See also

    - :func:`compare_specs`, score specs that have already been run.
    - `Calibration guide
      <https://github.com/rheon-dev/rheon/blob/main/docs/CALIBRATION.md>`_,
      tuning model settings from out-of-sample residuals.

    .. rubric:: Notes

    **Out-of-sample selection evaluation.** Ranking grid points over the test
    spans is optimistic because selecting the minimum reflects noise as well
    as true accuracy. Before each test span ``[start_k, start_k + size)``,
    the ``"choice"`` rule picks the slot with the best score over
    ``[from_k, start_k - gap)`` (where ``from_k = start_0`` once test rows
    precede ``start_k - gap``, skipping initial warm-up, else ``0``) and
    scores that chosen slot on the span. The gap between the ``"choice"``
    score and the rank-1 score upper-bounds selection optimism (including
    finite-sample selection regret).

    **Row alignment and weights.** For each target, only rows where every
    slot of that target is finite and the target is present enter the sums,
    so all grid points are compared on identical rows. Spec ``weight``
    columns are not applied here (use :func:`sums` with ``weight`` to score
    weighted residuals). Under ``scoring="loglik"``, summing pre-learning log
    predictive densities gives the prequential log marginal likelihood.

    **Memory.** Keeps only three numbers per slot per split segment plus the
    bank's state and one chunk, regardless of stream length.

    **Settings not selectable here:**

    - ``kmeans`` ``n_clusters``: distance to the nearest center decreases
      monotonically as clusters are added even on unseen rows (no likelihood
      is emitted). Choose from domain needs or an offline criterion.
    - ``hmm`` ``n_components``: streaming ``loglik`` can still favor extra
      states over the true state count; set from domain structure.
    - ``huber_delta``: choosing by squared error pushes ``huber_delta``
      toward least squares; keep 1.345 (95% Gaussian efficiency) or evaluate
      a robust loss on :func:`unpack`.
    """
    from rheon.polars._bank import ModelBank

    who = "rp.eval.grid_search"
    if scoring not in _SCORINGS:
        msg = (
            f'{who}: scoring must be "mse" or "loglik", but it is {scoring!r}. '
            f"Set scoring to one of those words."
        )
        raise ValueError(msg)
    wrong_type = chunk_size is not None and (
        isinstance(chunk_size, bool) or not isinstance(chunk_size, numbers.Integral)
    )
    if wrong_type or (chunk_size is not None and chunk_size < 1):
        # Refused here, where the bank's own refusal named a method the
        # caller did not call (task 382a, C10).
        msg = (
            f"{who}: chunk_size must be a whole number of rows of at least 1, or None, but it "
            f"is {chunk_size!r}. Give a number of rows, or None for the default."
        )
        raise WrongTypeError(msg) if wrong_type else ValueError(msg)
    built, points = _search_specs(specs, param_grid)
    if isinstance(source, pl.LazyFrame):
        n = int(source.select(pl.len()).collect().item())
    elif isinstance(source, pl.DataFrame):
        n = source.height
    else:
        msg = (
            f"{who}: source must be a query or a frame, but it is of type {type(source).__name__}. "
            f"Pass a Polars LazyFrame or DataFrame."
        )
        raise TypeError(msg)
    folds = _time_series_folds(n, n_splits, gap)
    # The rows split at every place a fold starts or its choice stops, so a
    # span's sums are the sums of whole segments.
    cuts = sorted({0, n, *(c for f in folds for c in f[:2])})
    segments = list(itertools.pairwise(cuts))
    slots: list[dict[str, Any]] | None = None
    totals: list[list[tuple[float, int, int]]] = []
    known: list[dict[str | None, int]] = []
    seen = 0
    bank = ModelBank(built, threads=threads)
    for chunk in bank.fit_predict_batches(source, chunk_size=chunk_size):
        if slots is None:
            slots = _search_slots(built, chunk, scoring)
            totals = [[(0.0, 0, 0)] * len(slots) for _ in segments]
            known = [{} for _ in segments]
        for j, (a, b) in enumerate(segments):
            lo, hi = max(a, seen), min(b, seen + chunk.height)
            if lo < hi:
                part, here = _slot_sums(chunk.slice(lo - seen, hi - lo), built, slots, scoring)
                totals[j] = [
                    (s0 + s1, n0 + n1, o0 + o1)
                    for (s0, n0, o0), (s1, n1, o1) in zip(totals[j], part, strict=True)
                ]
                known[j] = {t: known[j].get(t, 0) + c for t, c in here.items()}
        seen += chunk.height
    if seen != n:
        msg = (
            f"{who}: the query gave {n} rows when counted and {seen} when run, so the spans "
            "placed by the count do not fit the rows scored. Give a query that returns the "
            "same rows each time it runs, or pass its result as a frame."
        )
        raise ValueError(msg)
    assert slots is not None  # n >= 2 rows, so at least one chunk

    def over(k: int, start: int, end: int) -> tuple[float, int, int]:
        parts = [totals[j][k] for j, (a, b) in enumerate(segments) if start <= a and b <= end]
        return math.fsum(p[0] for p in parts), sum(p[1] for p in parts), sum(p[2] for p in parts)

    lower = _SCORINGS[scoring]
    rows: list[dict[str, Any]] = []
    for target in dict.fromkeys(s["target"] for s in slots):
        mine = [k for k, s in enumerate(slots) if s["target"] == target]
        chosen_from = [k for k in mine if slots[k]["kind"] == "candidate"]
        # The first choice reads the fewest rows, so it alone can find none.
        first_end = folds[0][0]
        first = {k: over(k, 0, first_end) for k in chosen_from}
        if not first[chosen_from[0]][1]:
            late = min(chosen_from, key=lambda k: first[k][2])
            who_late = f'{slots[late]["field"]!r} of spec "{built[slots[late]["spec"]]["name"]}"'
            rows_read = (
                f"rows 0-{first_end - 1}, the {first_end}" if first_end > 1 else "row 0, the one"
            )
            ahead = (
                f"the gap of {gap} rows ahead of the first test span"
                if gap
                else "the first test span"
            )
            if target is None:
                lacks = "a loglik from every slot"
                fewest = f"{who_late} has one on {first[late][2]}, the fewest"
            else:
                present = sum(
                    known[j].get(target, 0) for j, (_, b) in enumerate(segments) if b <= first_end
                )
                lacks = f"a prediction of target {target!r} from every slot with the target present"
                fewest = (
                    f"{who_late} predicts on {first[late][2]}, the fewest, and the target is "
                    f"present on {present}"
                )
            msg = (
                f"{who}: at n_splits={n_splits}, the first choice of a grid point reads "
                f"{rows_read} before {ahead}. None of them has {lacks}: {fewest}. Give fewer "
                "n_splits, a smaller gap, a shorter warm-up "
                "(min_weight, warm_rows) or more rows."
            )
            raise ValueError(msg)
        picks = []
        honest_sum, honest_n = 0.0, 0
        tested_from = folds[0][1]
        for choose_end, start, end in folds:
            # The first choice reads the first span, the only rows it has. Each
            # later one reads the test spans' rows before it, as the rank reads
            # them, so no model's start-up rows weigh on it: read from row 0, a
            # model whose first errors were large was passed over on every
            # span it was best on (task 382a, C3(b)). With a gap as long as a
            # span, or no row there every slot predicts, it reads from row 0.
            low = tested_from if choose_end > tested_from else 0
            before = {k: over(k, low, choose_end) for k in chosen_from}
            if not before[chosen_from[0]][1]:
                before = {k: over(k, 0, choose_end) for k in chosen_from}
            means = {k: s / c for k, (s, c, _) in before.items()}
            pick = (min if lower else max)(chosen_from, key=lambda k: means[k])
            picks.append(pick)
            s, c, _ = over(pick, start, end)
            honest_sum, honest_n = honest_sum + s, honest_n + c
        tested = {k: over(k, folds[0][1], n) for k in mine}
        scores: dict[int, float | None] = {
            k: (s / c if c else None) for k, (s, c, _) in tested.items()
        }
        ranked = [v for k in chosen_from if (v := scores[k]) is not None]
        for k in mine:
            slot = slots[k]
            score = scores[k]
            candidate = slot["kind"] == "candidate"
            rank = None
            if candidate and score is not None:
                rank = 1 + sum(
                    1 for r in ranked if (r < score if lower else r > score)
                )  # ties share
            rows.append(
                {
                    "kind": slot["kind"],
                    "spec": built[slot["spec"]]["name"],
                    **points[slot["spec"]],
                    **{c: slot[c] for c in _GRID_COLUMNS},
                    "slot": slot["field"],
                    "target": target,
                    "n": tested[k][1],
                    scoring: score,
                    "rank": rank,
                    "folds_chosen": picks.count(k) if candidate else None,
                }
            )
        # The choice is no one spec's field: each span runs whichever candidate
        # the rows before it chose, so its spec, settings and slot are null.
        rows.append(
            {
                "kind": "choice",
                "target": target,
                "n": honest_n,
                scoring: honest_sum / honest_n if honest_n else None,
            }
        )
    keys = list(points[0]) if points else []
    varying = [
        c
        for c in _GRID_COLUMNS
        if c not in keys and len({s[c] for s in slots if s["kind"] == "candidate"}) > 1
    ]
    columns = [
        "kind",
        "spec",
        *keys,
        *varying,
        "slot",
        "target",
        "n",
        scoring,
        "rank",
        "folds_chosen",
    ]
    schema: dict[str, Any] = {
        "kind": pl.String,
        "spec": pl.String,
        "slot": pl.String,
        "target": pl.String,
        "n": pl.Int64,
        scoring: pl.Float64,
        "rank": pl.Int64,
        "folds_chosen": pl.Int64,
    }
    data = {c: [r.get(c) for r in rows] for c in columns}
    return pl.DataFrame(
        {c: pl.Series(c, v, dtype=schema.get(c), strict=False) for c, v in data.items()}
    )


def _resid_fields(who: str, df: pl.DataFrame, spec_name: str) -> list[str]:
    dtype = df.schema.get(spec_name)
    if dtype is None:
        msg = (
            f'{who}: spec "{spec_name}" has no output column in the frame, whose columns are '
            f"{df.columns}. Name a spec whose output column the frame holds."
        )
        raise OutputColumnNotFoundError(msg)
    if not isinstance(dtype, pl.Struct):
        msg = (
            f"{who}: column {spec_name!r} must be a spec's output column, but it is "
            f"{dtype}. Name a spec whose output column the frame holds."
        )
        raise TypeError(msg)
    return [f.name for f in dtype.fields if f.name.startswith("resid_")]


@overload
def seqtest(
    df: pl.DataFrame,
    *,
    targets: Sequence[str] | None = None,
    a: str | None = None,
    b: str | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    group: str | Iterable[str] | None = None,
    min_weight: float = 0.0,
    name: str = "seqtest",
) -> pl.DataFrame: ...


@overload
def seqtest(
    df: pl.LazyFrame,
    *,
    targets: Sequence[str] | None = None,
    a: str | None = None,
    b: str | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    group: str | Iterable[str] | None = None,
    min_weight: float = 0.0,
    name: str = "seqtest",
) -> pl.LazyFrame: ...


@renamed_keywords("rp.eval.seqtest", _GROUP)
def seqtest(
    df: pl.DataFrame | pl.LazyFrame,
    *,
    targets: Sequence[str] | None = None,
    a: str | None = None,
    b: str | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    group: str | Iterable[str] | None = None,
    min_weight: float = 0.0,
    name: str = "seqtest",
) -> pl.DataFrame | pl.LazyFrame:
    """Test a sign sequentially by betting over a frame or query.

    Use it to accumulate row-by-row evidence that a column's sign leans one
    way, or that one spec is closer than another on more rows, remaining valid
    under optional stopping at every row (see Notes). Produces the same fields
    to the bit as :func:`rheon.spec.seqtest`. For bounded mean differences
    rather than signs, use :func:`mean_seqtest`; for fixed-sample squared
    error tests, use :func:`diebold_mariano` or :func:`clark_west`.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` holding either the numeric columns in
        ``targets`` (column mode) or two specs' output columns ``a`` and ``b``
        (compare mode).
    ``targets``
        In column mode (required), the numeric columns whose sign is tested.
        In compare mode, target names whose residuals are compared
        (``resid_<t><a_suffix>`` vs. ``resid_<t><b_suffix>``; defaults to all
        shared targets).
    ``a``, ``b``
        Output column names of two specs for compare mode (pass both or
        neither). Tests the sign of ``|resid_b| - |resid_a|`` (positive when
        ``a`` is closer).
    ``a_suffix``, ``b_suffix``
        Optional grid suffixes for each spec's residual fields (such as
        ``"__r0.1"``; default ``""``).
    ``group``
        Optional group column or list of columns to run one test per group in
        row order (default ``None``).
    ``min_weight``
        Minimum prior rows in a group before emitting fields other than
        ``weight_sum`` (default 0.0).
    ``name``
        Name of the added output column (default ``"seqtest"``).

    .. rubric:: Returns

    ``df`` (or a streaming ``LazyFrame``) with an added output column ``name``
    containing pre-row fields per target ``t``:

    ``log_e_pos_<t>``, ``log_e_neg_<t>``, ``n_pos_<t>``, ``n_neg_<t>``
        Column mode: log wealth of positive and negative bets and prior sign
        counts.
    ``log_e_a_<t>``, ``log_e_b_<t>``, ``wins_a_<t>``, ``wins_b_<t>``
        Compare mode: log wealth and prior win counts for ``a`` and ``b``.
    ``weight_sum``
        Rows before this one in the group; other fields are null until
        ``weight_sum >= min_weight``.

    .. rubric:: Raises

    ``ValueError``
        ``name`` already exists in ``df``; only one of ``a`` and ``b`` is
        given; ``targets`` is omitted in column mode; no shared residual
        fields exist; a requested target has no residual on one side; or
        ``min_weight`` is non-finite or below 0.
    :class:`~rheon.OutputColumnNotFoundError`
        ``a`` or ``b`` is missing from ``df``.
    ``TypeError``, :class:`~rheon.WrongTypeError`
        ``df`` is neither a ``DataFrame`` nor a ``LazyFrame``, ``targets`` is
        a bare string, or ``a`` / ``b`` is not a spec output column.
    :class:`~rheon.ColumnNotFoundError`
        A ``group`` column or column-mode target is missing from ``df``.

    .. rubric:: Update equation

    Per target, with ``s`` in ``{-1, 0, +1}`` and prior sign counts ``n_pos``
    and ``n_neg``:

    .. code-block:: text

        lam_pos = max(0, (n_pos - n_neg) / (n_pos + n_neg + 1))
        lam_neg = max(0, (n_neg - n_pos) / (n_pos + n_neg + 1))
        log_e_pos += log1p(lam_pos * s)
        log_e_neg += log1p(-lam_neg * s)

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        ridge = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        x0_only = rp.spec.ewridge("x0_only", targets=["y"], features=["x0"], half_life=100.0)
        out = rp.ModelBank([ridge, x0_only]).fit_predict(df)
        evidence = rp.eval.seqtest(out, a="ridge", b="x0_only")
        last = evidence["seqtest"].struct.unnest().row(-1, named=True)    # the last row's fields
        print(f"ridge closer on {last['wins_a_y']:.0f} rows, x0_only on {last['wins_b_y']:.0f}")
        log_e = last["log_e_a_y"]                                        # ridge's log evidence
        print(f"log evidence for ridge {log_e:.1f}, past ln 20: {log_e > np.log(20)}")

    .. code-block:: text

        ridge closer on 287 rows, x0_only on 104
        log evidence for ridge 42.0, past ln 20: True

    .. rubric:: See also

    - :func:`rheon.spec.seqtest`, bank-run model adding clock sessions and
      step-back resets.
    - :func:`mean_seqtest`, anytime-valid sequential test of bounded means.
    - :func:`diebold_mariano` and :func:`clark_west`, fixed-sample mean loss
      tests.

    .. rubric:: Notes

    Reject one direction at the 5% level the first time its log wealth reaches
    ``ln 20`` (about 3.0), or watch both sides at 5% with ``ln 40``. Zero,
    null, non-finite, and out-of-bound (``> 1e100``) values contribute sign 0.

    By Ville's inequality, anytime validity holds when the next sign has at
    most 50% probability of leaning either way given all prior rows. Serial
    correlation breaks this condition: on 5,000-row simulated null streams,
    each bet crossed ``ln 20`` on 3.6% of independent streams but 61%–62% of
    AR(1) (0.9) streams (88% two-sided at ``ln 40``). Filter autocorrelated
    streams to spaced blocks longer than residual memory before testing.

    On a ``LazyFrame``, chunks stream in bounded memory carrying counts and
    log wealth across chunk boundaries, matching the collected frame to the
    bit; see `Cut what Polars reads ahead
    <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/bound-memory.md#cut-what-polars-reads-ahead>`__.
    """
    who = "rp.eval.seqtest"
    _frame(who, df, lazy=True)
    if isinstance(targets, str):
        # A string is a sequence of its characters: `"ret"` read `r`, `e`
        # and `t`.
        msg = (
            f"{who}: targets must be a list of column names, but it is the string "
            f"{targets!r}. Give the names in a list, such as [{targets!r}]."
        )
        raise WrongTypeError(msg)
    probe = _probe(df)
    _check_name("rp.eval.seqtest", probe, name)
    _check_columns(probe, who, group=group)
    keys = _group_keys(group)
    if (a is None) != (b is None):
        msg = (
            "rp.eval.seqtest: a and b go together, but only one is given. Name both specs to "
            "compare them, or neither."
        )
        raise ValueError(msg)
    if a is not None and b is not None:
        have = {a: _resid_fields(who, probe, a), b: _resid_fields(who, probe, b)}
        if targets is None:
            # `resid_<t><a_suffix>` of a, for every t with `resid_<t><b_suffix>` in b.
            bodies = [f.removeprefix("resid_") for f in have[a] if f.endswith(a_suffix)]
            stems = [x[: len(x) - len(a_suffix)] for x in bodies]
            targets = [t for t in stems if f"resid_{t}{b_suffix}" in have[b]]
            if not targets:
                msg = (
                    f"{who}: {a!r} and {b!r} share no residual field with a_suffix "
                    f"{a_suffix!r} and b_suffix {b_suffix!r}: {a!r} has {have[a]}, and "
                    f"{b!r} has {have[b]}. Name the targets, or set the suffixes to match."
                )
                raise ValueError(msg)
        for t in targets:
            for side, suffix in ((a, a_suffix), (b, b_suffix)):
                want = f"resid_{t}{suffix}"
                if want not in have[side]:
                    msg = (
                        f"{who}: target {t!r} names no residual of {side!r}, which has no field "
                        f"{want!r} (its residual fields are {have[side]}). Set a_suffix and "
                        "b_suffix to the suffixes these fields carry, or name a target both specs "
                        "predict."
                    )
                    raise ValueError(msg)
        signs = {
            t: pl.col(b).struct.field(f"resid_{t}{b_suffix}").abs()
            - pl.col(a).struct.field(f"resid_{t}{a_suffix}").abs()
            for t in targets
        }
        names = ("log_e_a", "log_e_b", "wins_a", "wins_b")
    else:
        if targets is None:
            msg = (
                "rp.eval.seqtest: targets is required without a and b, but it is not given. "
                "Name the columns whose sign is tested in targets, or name two specs as a and b."
            )
            raise ValueError(msg)
        signs = {t: pl.col(t) for t in targets}
        names = ("log_e_pos", "log_e_neg", "n_pos", "n_neg")
    if (
        isinstance(min_weight, bool)
        or not isinstance(min_weight, numbers.Real)
        or not (math.isfinite(min_weight) and min_weight >= 0.0)
    ):
        # NaN nulled every output, and -5 and `True` were taken.
        msg = (
            f"{who}: min_weight must be a finite number of at least 0, but it is "
            f"{min_weight!r}. Give the weight a key's sums must reach before its test reads, "
            "such as the default 0."
        )
        raise ValueError(msg)
    test = _SeqTest(signs, names, keys, min_weight, name)
    if isinstance(df, pl.LazyFrame):
        # A column-mode target the query lacks is Polars' own refusal, here
        # as on a frame, before the query runs.
        schema = test.run(probe)[0].schema
        needed = set(keys).union(*(d.meta.root_names() for d in signs.values()))

        def step() -> Callable[[pl.DataFrame], pl.DataFrame]:
            carry: pl.DataFrame | None = None

            def one(chunk: pl.DataFrame) -> pl.DataFrame:
                nonlocal carry
                out, carry = test.run(chunk, carry, carrying=True)
                return out

            return one

        return _row_query(df, needed, schema, step)
    return test.run(df)[0]


class _SeqTest:
    """:func:`seqtest`'s arithmetic over a frame, or over one chunk of a
    query after the chunks before it.

    A chunk carries in, per key, the rows before it, the signs counted, and
    each bet's log wealth after the last of them; the running sums go on
    from those. The log wealth is a sum in row order, so the carried sum
    is added to the chunk's first term and the chunk's sums run on from it,
    the same additions in the same order as over the frame, and the result
    is the frame's to the bit."""

    def __init__(
        self,
        signs: dict[str, pl.Expr],
        names: tuple[str, str, str, str],
        keys: list[str],
        min_weight: float,
        name: str,
    ) -> None:
        self.signs, self.names, self.keys = signs, names, keys
        self.min_weight, self.name = min_weight, name

    def run(
        self, df: pl.DataFrame, carry: pl.DataFrame | None = None, *, carrying: bool = False
    ) -> tuple[pl.DataFrame, pl.DataFrame | None]:
        """``df`` with the record column added, and, when ``carrying``, what
        the next chunk carries in."""
        keys = self.keys

        def over(e: pl.Expr) -> pl.Expr:
            return e.over(keys) if keys else e

        def before(e: pl.Expr) -> pl.Expr:
            """The running sum of ``e`` over the rows before this one."""
            return over(e.cum_sum().shift(1, fill_value=0))

        # Two passes, so that no window sits inside another: the log wealth is a
        # running sum over the rows before, of a bet sized by counts that are
        # themselves running sums. Polars 1.34.0 refuses a window inside a
        # window ("window expression not allowed in aggregation"; 1.44.2 takes
        # it), which failed every `group` at the declared floor (task 109's floor run,
        # 2026-09-27). The counts go into columns first, then the wealth reads
        # them; the arithmetic is the same.
        taken = {*df.columns, self.name}

        def temp(label: str) -> str:
            column = f"__po_seqtest_{label}"
            while column in taken:
                column = "_" + column
            taken.add(column)
            return column

        n_eff_col = temp("weight_sum")
        count = over(pl.int_range(pl.len()))
        # The carried-in columns: the rows before the chunk, and per target
        # the signs counted and each bet's log wealth (null for a key the
        # chunks before did not have).
        rows_in = temp("rows_in")
        held = [tuple(temp(f"{k}_in_{i}") for k in ("pos", "neg", "lpos", "lneg"))
                for i in range(len(self.signs))]  # fmt: skip
        if carrying:
            counts = [rows_in, *(c for h in held for c in h[:2])]
            df = _carried_in(df, carry, keys, counts, [c for h in held for c in h[2:]])
            count = count + pl.col(rows_in)
        first: list[pl.Expr] = [count.cast(pl.Float64).alias(n_eff_col)]
        staged: dict[str, tuple[str, str, str]] = {}
        for i, (t, d) in enumerate(self.signs.items()):
            # What the bank does not learn from -- null, NaN, an infinity, a
            # magnitude beyond its input bound (docs/PLAN.md section 3) -- is no
            # sign here either. Polars orders NaN above every float, so without
            # this `NaN > 0` would be a positive sign.
            d = d.cast(pl.Float64)
            d = pl.when(d.is_finite() & (d.abs() <= _INPUT_BOUND)).then(d)
            cols = (temp(f"s_{i}"), temp(f"n_pos_{i}"), temp(f"n_neg_{i}"))
            pos = before((d > 0).cast(pl.Int64).fill_null(0))
            neg = before((d < 0).cast(pl.Int64).fill_null(0))
            if carrying:
                pos, neg = pos + pl.col(held[i][0]), neg + pl.col(held[i][1])
            first += [
                pl.when(d > 0).then(1.0).when(d < 0).then(-1.0).otherwise(0.0).alias(cols[0]),
                pos.alias(cols[1]),
                neg.alias(cols[2]),
            ]
            staged[t] = cols
        ready = pl.col(n_eff_col) >= self.min_weight
        fields: list[pl.Expr] = []
        sums: list[pl.Expr] = []
        totals: list[tuple[str, str]] = []
        for i, (t, (s_col, pos_col, neg_col)) in enumerate(staged.items()):
            s, n_pos, n_neg = pl.col(s_col), pl.col(pos_col), pl.col(neg_col)
            n1 = (n_pos + n_neg + 1).cast(pl.Float64)
            lam_pos = pl.max_horizontal((n_pos - n_neg).cast(pl.Float64) / n1, 0.0)
            lam_neg = pl.max_horizontal((n_neg - n_pos).cast(pl.Float64) / n1, 0.0)
            bets = ((lam_pos * s).log1p(), (-lam_neg * s).log1p())
            if carrying:
                # The carried log wealth added to the key's first term in the
                # chunk, so each running sum goes on from it.
                start = over(pl.int_range(pl.len())) == 0
                wealth = []
                for bet, kept, label in zip(bets, held[i][2:], ("lpos", "lneg"), strict=True):
                    total = temp(f"{label}_{i}")
                    lead = pl.when(start & pl.col(kept).is_not_null())
                    sums.append(
                        over(lead.then(bet + pl.col(kept)).otherwise(bet).cum_sum()).alias(total)
                    )
                    wealth.append(
                        over(pl.col(total).shift(1)).fill_null(pl.col(kept).fill_null(0.0))
                    )
                    totals.append((total, label))
                log_e_pos, log_e_neg = wealth
            else:
                log_e_pos, log_e_neg = before(bets[0]), before(bets[1])
            for label, e in zip(self.names, (log_e_pos, log_e_neg, n_pos, n_neg), strict=True):
                fields.append(pl.when(ready).then(e).alias(f"{label}_{t}"))
        fields.append(pl.col(n_eff_col).alias("weight_sum"))
        temps = [n_eff_col, *(c for cols in staged.values() for c in cols)]
        staged_df = df.with_columns(first)
        if sums:
            staged_df = staged_df.with_columns(sums)
        out = staged_df.with_columns(pl.struct(fields).alias(self.name))
        if not carrying:
            return out.drop(temps), None
        last = [
            (pl.col(n_eff_col).last().cast(pl.Int64) + 1).alias(rows_in),
            *(
                e
                for i, (s_col, pos_col, neg_col) in enumerate(staged.values())
                for e in (
                    (pl.col(pos_col).last() + (pl.col(s_col).last() > 0).cast(pl.Int64)).alias(
                        held[i][0]
                    ),
                    (pl.col(neg_col).last() + (pl.col(s_col).last() < 0).cast(pl.Int64)).alias(
                        held[i][1]
                    ),
                    pl.col(totals[2 * i][0]).last().alias(held[i][2]),
                    pl.col(totals[2 * i + 1][0]).last().alias(held[i][3]),
                )
            ),
        ]
        kept_cols = [rows_in, *(c for h in held for c in h)]
        if out.is_empty():
            new = carry
        else:
            now = out.group_by(keys, maintain_order=True).agg(last) if keys else out.select(last)
            new = _carry_on(carry, now, keys)
        drop = [*temps, *kept_cols, *(t for t, _ in totals)]
        return out.drop(drop), new


def _carried_in(
    df: pl.DataFrame,
    carry: pl.DataFrame | None,
    keys: list[str],
    counts: list[str],
    sums: list[str],
) -> pl.DataFrame:
    """``df`` with the carried-in columns beside each row, by its key: the
    ``counts`` 0 and the ``sums`` null for a key the chunks before did not
    have."""
    if carry is None:
        return df.with_columns(
            *(pl.lit(0, dtype=pl.Int64).alias(c) for c in counts),
            *(pl.lit(None, dtype=pl.Float64).alias(c) for c in sums),
        )
    if keys:
        joined = df.join(carry, on=keys, how="left", nulls_equal=True, maintain_order="left")
    else:
        joined = df.with_columns(
            pl.lit(carry[c][0], dtype=carry.schema[c]).alias(c) for c in (*counts, *sums)
        )
    return joined.with_columns(pl.col(c).fill_null(0) for c in counts)


def _carry_on(old: pl.DataFrame | None, now: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    """The carry after a chunk: each key's from ``now``, and the keys the
    chunk did not have from ``old``."""
    if old is None or not keys:
        return now
    return pl.concat([old.join(now, on=keys, how="anti", nulls_equal=True), now])


def _row_query(
    lf: pl.LazyFrame,
    needed: set[str],
    schema: pl.Schema,
    step: Callable[[], Callable[[pl.DataFrame], pl.DataFrame]],
) -> pl.LazyFrame:
    """A query of ``lf``'s rows, each chunk passed through a fresh ``step()``
    in order: what a call that adds a column computed row by row returns for
    a query, read in one pass a chunk at a time when it runs.

    A Polars IO source: Polars hands it the columns, the filter and the row
    count the query asks of it, and does not apply them again, so it applies
    all three, the filter and the row count after the column is computed,
    since each row's value reads the rows before it. Each chunk's result is
    handed on in slices of at most a mebibyte, as the package's other
    sources hand theirs."""
    from polars.io.plugins import register_io_source

    from rheon.polars._frame import _in_morsels

    columns = list(lf.collect_schema())

    def source(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        plan = lf
        if with_columns is not None:
            wanted = set(with_columns) | needed
            plan = plan.select([c for c in columns if c in wanted])
        one = step()
        seen = 0
        for chunk in plan.collect_batches(chunk_size=_chunk_rows(), maintain_order=True):
            if n_rows is not None:
                chunk = chunk.head(n_rows - seen)
            out = one(chunk)
            seen += chunk.height
            if predicate is not None:
                out = out.filter(predicate)
            if with_columns is not None:
                out = out.select(with_columns)
            yield from _in_morsels(out)
            if n_rows is not None and seen >= n_rows:
                break

    return register_io_source(source, schema=schema, validate_schema=True, is_pure=True)


@renamed_keywords("rp.eval.sums", _GROUP)
@_takes_spec("rp.eval.sums", lazy=True)
def sums(
    df: pl.DataFrame | pl.LazyFrame,
    spec: str | dict,
    *,
    group: str | Iterable[str] | None = None,
    targets: Sequence[str] | None = None,
    weight: str | None = None,
    binary: bool | None = None,
) -> pl.DataFrame:
    """Reduce a bank's output into centered running sums for incremental scoring.

    Use it to summarize chunks of a stream into ten numbers per slot, target,
    and group key, combine parts with :func:`merge_sums`, and convert to
    scores with :func:`from_sums`. To compute scores directly over one frame
    or query, use :func:`metrics`.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` containing the spec's output column.
        A ``LazyFrame`` streams one chunk at a time into bounded running sums.
    ``spec``
        Spec dict (recommended) or spec name, as in :func:`unpack`.
    ``group``, ``targets``
        As in :func:`metrics`.
    ``weight``
        Optional non-negative weight column (defaults to weight 1 per row, so
        ``w == n``). Rows with null, non-finite, out-of-bound, or negative
        weight are dropped; zero-weight rows contribute nothing to ``n``,
        ``w``, or moments so :func:`from_sums`' ``min_samples`` counts only
        positive-weight rows.
    ``binary``
        As in :func:`metrics`: controls whether ``hits`` and ``signed`` count
        0.5-threshold accuracy or sign agreement. Non-0/1 targets are refused
        when enabled. Combine only sums produced with the same ``binary``
        setting.

    .. rubric:: Returns

    A ``DataFrame`` with one row per ``slot``, ``target``, and ``group`` key
    having scored rows, followed by :data:`SUM_FIELDS`:

    ``n``, ``w``
        Positive-weight scored row count and total weight.
    ``mean_y``, ``mean_pred``
        Weighted means of target and prediction.
    ``m2_y``, ``m2_pred``, ``cov``
        Weighted second central moments and central cross-moment.
    ``sse``
        Weighted sum of squared residuals.
    ``hits``, ``signed``
        Weighted sign hits and counted signed rows (or 0.5 accuracy hits and
        all rows under ``binary``; both 0 for Poisson ``sgd`` or non-binomial
        ``glm`` specs passed as a dict).

    .. rubric:: Raises

    Whatever :func:`unpack` and :func:`metrics` raise, plus
    :class:`~rheon.ColumnNotFoundError` for a missing ``weight`` column and
    ``ValueError`` if ``weight`` collides with :data:`RESERVED`.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        out = rp.ModelBank([spec]).fit_predict(df)
        part = rp.eval.sums(out.head(200), spec)         # ten numbers per slot and target
        rest = rp.eval.sums(out.tail(200), spec)
        running = rp.eval.merge_sums(part, rest)         # the two halves, added
        scores = rp.eval.from_sums(running)
        whole = rp.eval.metrics(out, spec)
        print(f"r2 from sums {scores['r2'][0]:.6f}, from the frame {whole['r2'][0]:.6f}")

    .. code-block:: text

        r2 from sums 0.946186, from the frame 0.946186

    .. rubric:: See also

    - :func:`merge_sums`, merge sum frames from disjoint chunks.
    - :func:`from_sums`, convert sums into :func:`metrics`' score columns.
    - :func:`metrics`, compute scores directly in one call.

    .. rubric:: Notes

    Second moments are stored centered about the chunk mean rather than as raw
    sums of squares, preventing catastrophic cancellation when ``|mean|``
    dwarfs the spread. On a ``LazyFrame``, chunks of 100,000 rows are reduced
    and merged in bounded memory; see `Cut what Polars reads ahead
    <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/bound-memory.md#cut-what-polars-reads-ahead>`__.
    """
    spec_name, written = _spec_of("rp.eval.sums", spec)
    _check_columns(_probe(df), "rp.eval.sums", group=group, weight=weight, produced=_PRODUCED)
    binary = _binary(binary, written)
    if isinstance(df, pl.LazyFrame):
        jobs = [_job(df, written or spec_name, targets, group, weight, binary, "rp.eval.sums")]
        merged = _query_sums(df, jobs, keys=_keys(group), weight=weight)[0]
        if merged is not None:
            return merged.select(*_keys(group), *SUM_FIELDS)
        df = _probe(df)
    job = _job(df, written or spec_name, targets, group, weight, binary, "rp.eval.sums")
    return _frame_sums(df, job, _keys(group), weight).select(*_keys(group), *SUM_FIELDS)


def _keys(group: str | Iterable[str] | None) -> list[str]:
    """The keys a score is read per: the slot, its target and ``group``'s."""
    return ["slot", "target", *_group_keys(group)]


def _weighed(long: pl.DataFrame, weight: str | None) -> pl.DataFrame:
    """``long`` with each row's weight as ``__w``: ``weight``'s column, the
    rows whose weight the bank cannot use left out, or 1.0 without one."""
    if weight is not None:
        # What the bank does with the same weight: it skips a row whose
        # weight it cannot use and refuses a negative one (review round 4,
        # YB21: a null weight counted in `n` and not in `w`).
        wexpr = pl.col(weight).cast(pl.Float64)
        long = long.filter(_usable_weight(wexpr) & (wexpr >= 0.0))
    else:
        wexpr = pl.lit(1.0)
    return long.with_columns(wexpr.alias("__w"))


def _sum_aggs(binary: bool, no_hit: bool, *, weighted: bool = True) -> list[pl.Expr]:
    """:data:`SUM_FIELDS` as aggregations of a long form's ``y``, ``pred``
    and weight ``__w``. Not ``weighted``, every row weighs 1 and ``__w`` is
    not read: the same numbers to the bit, since a product by 1.0 is exact,
    without the products and the filter of rows that weigh, which took a
    frame's ``metrics`` of 20 slots over a million rows from 560 ms to 860
    (task 382a, A5)."""
    y, p = pl.col("y"), pl.col("pred")
    w = pl.col("__w") if weighted else None

    def times(e: pl.Expr) -> pl.Expr:
        return e if w is None else w * e

    tw = pl.len().cast(pl.Float64) if w is None else w.sum()

    def mean(v: pl.Expr) -> pl.Expr:
        # A value the rows that weigh all share is its own mean, exactly: the
        # computed `sum(w * c) / sum(w)` of a constant `c` is `c` only where
        # the sum happens to be exact, and otherwise leaves a spread of
        # rounding, about `n * (eps * c)**2`, that read as a variance: `r2`
        # about -1e32 and `ic` of a constant prediction 0.14 (task 382a, A2).
        held = v if w is None else v.filter(w > 0)
        return pl.when(held.min() == held.max()).then(held.first()).otherwise(times(v).sum() / tw)

    my, mp = mean(y), mean(p)
    if binary:
        hits, signed = times(((p > 0.5) == (y > 0.5)).cast(pl.Float64)), times(pl.lit(1.0))
    else:
        # A target or a prediction of zero has no sign, as in :func:`metrics`
        # and the bank (docs/PLAN.md task 195, S6); a fit with no sign to
        # hit signs no row at all, so :func:`from_sums` gives null (E1).
        scored = pl.lit(False) if no_hit else (y != 0) & (p != 0)
        hits = times(((y.sign() == p.sign()) & scored).cast(pl.Float64))
        signed = times(scored.cast(pl.Float64))
    return [
        (pl.len() if w is None else (w > 0.0).sum()).cast(pl.Int64).alias("n"),
        tw.alias("w"),
        my.alias("mean_y"),
        mp.alias("mean_pred"),
        times((y - my) ** 2).sum().alias("m2_y"),
        times((p - mp) ** 2).sum().alias("m2_pred"),
        times((y - my) * (p - mp)).sum().alias("cov"),
        times((y - p) ** 2).sum().alias("sse"),
        hits.sum().alias("hits"),
        (pl.len().cast(pl.Float64) if binary and w is None else signed.sum()).alias("signed"),
    ]


#: The column a query's sums carry beside :data:`SUM_FIELDS` for
#: :func:`metrics`' ``log_loss``: the sum of each row's log loss.
_LOG_LOSS = "__po_log_loss"

#: The column a query's sums carry beside :data:`SUM_FIELDS` for
#: :func:`metrics`' ``mae``: the weighted sum of ``|y - pred|``.
_MAE = "__po_mae"

#: How many chunks' sums a query's reading keeps before it merges them into
#: one, so what it holds is bounded by the keys, not by the query's length.
_MERGE_EVERY = 64


def _chunk_rows() -> int:
    """The rows of a query read at once: a bank's default ``chunk_size``."""
    return int(_native.default_chunk_size())


def _log_loss_sum() -> pl.Expr:
    """The sum of :func:`metrics`' log loss over a long form's rows,
    ``-(y*ln(p) + (1-y)*ln(1-p))``, read over the rows rather than kept in a
    spec's streaming ``emit_metrics``: an exponentially weighted sum would
    put a ``ln`` result into model state, and glibc's last bit is not
    Apple's (that difference broke a frozen state fixture on Linux alone).
    ``p`` is clipped to ``[1e-15, 1 - 1e-15]`` so a confident miss, whose
    term is ``-ln(1e-15)``, is a large number rather than ``+inf``."""
    p = pl.col("pred").clip(1e-15, 1.0 - 1e-15)
    y = pl.col("y")
    return (-(y * p.log() + (1.0 - y) * (1.0 - p).log())).sum().alias(_LOG_LOSS)


def _mae_sum(*, weighted: bool) -> pl.Expr:
    """Weighted sum of ``|y - pred|`` carried alongside :data:`SUM_FIELDS`."""
    err = (pl.col("y") - pl.col("pred")).abs()
    return ((pl.col("__w") * err) if weighted else err).sum().alias(_MAE)


class _Job:
    """One spec's sums to read from a query: its output column, its slots
    (each field, its target and the target's value), what to count as a hit,
    and whether to keep the log loss or MAE."""

    def __init__(
        self,
        spec_name: str,
        slots: list[tuple[str, str, pl.Expr]],
        keep: list[str],
        binary: bool,
        no_hit: bool,
        log_loss: bool,
        who: str,
        *,
        mae: bool = False,
    ) -> None:
        self.spec_name, self.slots, self.keep = spec_name, slots, keep
        self.binary, self.no_hit, self.log_loss, self.mae = binary, no_hit, log_loss, mae
        self.who = who

    def extra(self) -> list[str]:
        """The columns its sums carry beside :data:`SUM_FIELDS`."""
        out: list[str] = []
        if self.log_loss:
            out.append(_LOG_LOSS)
        if self.mae:
            out.append(_MAE)
        return out

    def columns(self) -> set[str]:
        """The query's columns this job reads."""
        roots = {r for _, _, y in self.slots for r in y.meta.root_names()}
        return {self.spec_name, *self.keep, *roots}


def _job(
    lf: pl.DataFrame | pl.LazyFrame,
    spec: str | dict,
    targets: Sequence[str] | None,
    group: str | Iterable[str] | None,
    weight: str | None,
    binary: bool,
    who: str,
    *,
    log_loss: bool = False,
    mae: bool = False,
    also: Sequence[str] = (),
) -> _Job:
    """``spec``'s :class:`_Job` over ``lf``, checked against the query's
    schema as :func:`_unpack` checks a frame, so it raises what a frame
    raises, before the query runs. ``also`` names more columns to carry,
    such as a clock."""
    probe = _probe(lf)
    spec_name, slots = _slots(probe, spec, targets, who)
    keep = _kept(probe, [*_group_keys(group), *([] if weight is None else [weight]), *also])
    _, written = _spec_of(who, spec)
    return _Job(spec_name, slots, keep, binary, _no_hit(written), log_loss and binary, who, mae=mae)


def _query_sums(
    lf: pl.LazyFrame,
    jobs: list[_Job],
    *,
    keys: list[str],
    weight: str | None,
    prepare: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
) -> list[pl.DataFrame | None]:
    """Each job's sums over every row of ``lf`` by ``keys``, read in one
    pass a chunk at a time: each chunk reduced to :data:`SUM_FIELDS` per
    key, and the chunks' sums merged as :func:`merge_sums` merges them,
    every :data:`_MERGE_EVERY` chunks and at the end. ``prepare`` takes each
    slot's scored rows in a chunk and adds a key, such as a window's start.
    ``None`` for a job no row of the query was scored for. What it holds is
    one chunk and the sums, not the query's rows."""
    needed = set().union(*(job.columns() for job in jobs))
    plan = lf.select([c for c in lf.collect_schema() if c in needed])
    parts: dict[int, list[pl.DataFrame]] = {id(job): [] for job in jobs}
    for chunk in plan.collect_batches(chunk_size=_chunk_rows(), maintain_order=True):
        for job in jobs:
            got = _chunk_sums(chunk, job, keys, weight, prepare)
            if got is None:
                continue
            held = parts[id(job)]
            held.append(got)
            if len(held) >= _MERGE_EVERY:
                held[:] = [_merge(held, keys, job.extra())]
    return [_merge(parts[id(job)], keys, job.extra()) if parts[id(job)] else None for job in jobs]


def _chunk_sums(
    chunk: pl.DataFrame,
    job: _Job,
    keys: list[str],
    weight: str | None,
    prepare: Callable[[pl.DataFrame], pl.DataFrame] | None,
    *,
    empty: bool = False,
) -> pl.DataFrame | None:
    """``job``'s sums of one chunk by ``keys``, a slot at a time: each slot's
    scored rows reduced to :data:`SUM_FIELDS` per key. ``None`` where no row
    of the chunk is scored, or, with ``empty``, a frame of no rows with the
    sums' columns. A frame is scored as one chunk, so its scores are a
    one-chunk query's to the bit; a slot at a time, it holds one slot's long
    form, where the long form of every slot held 2.9 GiB of a 20-slot
    million-row frame's ``metrics`` (task 382a, A5)."""
    aggs = _sum_aggs(job.binary, job.no_hit, weighted=weight is not None)
    if job.log_loss:
        aggs.append(_log_loss_sum())
    if job.mae:
        aggs.append(_mae_sum(weighted=weight is not None))
    got = []
    long = None
    for slot, target, y in job.slots:
        long = chunk.select(
            *job.keep,
            pl.lit(slot).alias("slot"),
            pl.lit(target).alias("target"),
            pl.col(job.spec_name).struct.field(slot).alias("pred"),
            y.alias("y"),
        )
        long = _scored(long)
        if job.binary:
            _check_labels(long, job.who)
        if prepare is not None:
            long = prepare(long)
        long = _weighed(long, weight)
        if not long.is_empty():
            # A `group_by` even without a `group`, though a plain reduction
            # over the column would be about nine times as fast there: Polars
            # sums a whole column and a group's rows in different orders, and
            # a key's scores are the call on its rows alone, to the bit.
            got.append(long.group_by(keys).agg(aggs))
    if got:
        return pl.concat(got)
    if empty and long is not None:
        return long.group_by(keys).agg(aggs)
    return None


def _frame_sums(
    df: pl.DataFrame,
    job: _Job,
    keys: list[str],
    weight: str | None,
    prepare: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """``job``'s sums of a frame by ``keys``, read as a query of one chunk
    reads them."""
    got = _chunk_sums(df, job, keys, weight, prepare, empty=True)
    assert got is not None  # a spec has a slot, so `empty` gives a frame
    return _merge([got], keys, job.extra())


def merge_sums(first: pl.DataFrame, *rest: pl.DataFrame) -> pl.DataFrame:
    """Merge sum frames from disjoint chunks as if evaluated in one pass.

    Use it to combine frames returned by :func:`sums` before reading final
    scores with :func:`from_sums`. For one-call evaluation over a frame or
    query, use :func:`metrics`.

    .. rubric:: Parameters

    ``first``, ``*rest``
        ``DataFrame`` frames returned by :func:`sums` over disjoint row sets
        sharing identical key columns and dtypes. Passing one frame returns
        its sums sorted by keys.

    .. rubric:: Returns

    A ``DataFrame`` with the key columns followed by :data:`SUM_FIELDS`, one
    row per key sorted by keys. Keys present in only some inputs are carried
    through unchanged.

    .. rubric:: Raises

    ``TypeError``
        An input is not a ``DataFrame``.
    ``ValueError``
        An input is missing a column of :data:`SUM_FIELDS` (for example a
        score frame from :func:`metrics` or :func:`from_sums`), or key column
        names or dtypes differ across inputs.

    .. rubric:: Update equation

    Pooling weights ``w_g`` across chunks ``g`` (with ``mean`` / ``m2``
    representing each of ``y`` and ``pred``):

    .. code-block:: text

        w    = sum(w_g)
        mean = sum(w_g * mean_g) / w
        m2   = sum(m2_g + w_g * (mean_g - mean)**2)
        cov  = sum(cov_g + w_g * (mean_y_g - mean_y) * (mean_pred_g - mean_pred))

    ``n``, ``sse``, ``hits``, and ``signed`` are summed. Zero-weight parts
    contribute nothing, and equal chunk means preserve exact zero variance.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        out = rp.ModelBank([spec]).fit_predict(df)
        chunks = [rp.eval.sums(out.slice(i, 100), spec) for i in range(0, 400, 100)]
        merged = rp.eval.merge_sums(*chunks)                  # four chunks of 100 rows, added
        whole = rp.eval.sums(out, spec)                       # the 400 rows as one chunk
        print(f"m2_y {merged['m2_y'][0]:.6f} merged, {whole['m2_y'][0]:.6f} whole")

    .. code-block:: text

        m2_y 1922.470276 merged, 1922.470276 whole

    .. rubric:: See also

    - :func:`sums`, produce sum frames per chunk.
    - :func:`from_sums`, compute scores from merged sums.

    .. rubric:: Notes

    Implements the n-way Chan-Golub-LeVeque parallel-axis merge, adding
    non-negative terms without subtracting running squares. Measured on
    100,000 rows at level ``1e4`` standard deviations against exact rational
    arithmetic across eight streams: 2 chunks merged within 6e-15 relative
    error in ``m2_y``, ``m2_pred``, and ``cov``, and 1,000 chunks within
    9e-15. Chunk-mean rounding enters at roughly
    ``eps * |mean| / (spread * sqrt(N))`` relative error, independent of chunk
    count.
    """
    who = "rp.eval.merge_sums"
    frames = [first, *rest]
    for f in frames:
        _frame(who, f)
        _check_sums(who, f)
    keys = [c for c in frames[0].columns if c not in SUM_FIELDS]
    for f in frames[1:]:
        other = [c for c in f.columns if c not in SUM_FIELDS]
        if other != keys:
            msg = (
                f"rp.eval.merge_sums: every part must have the same key columns, but one has "
                f"{keys} and another {other}. Pass parts from rp.eval.sums with the same group."
            )
            raise ValueError(msg)
        for k in keys:
            if f.schema[k] != frames[0].schema[k]:
                msg = (
                    f"rp.eval.merge_sums: key column {k!r} is {frames[0].schema[k]} in one part "
                    f"and {f.schema[k]} in another, so their keys cannot be matched. Cast the "
                    "key to one dtype before rp.eval.sums."
                )
                raise ValueError(msg)
    return _merge(frames, keys)


def _check_sums(who: str, f: pl.DataFrame) -> None:
    """Refuse a frame that is not one :func:`sums` made: one without every
    column of :data:`SUM_FIELDS` raised Polars' ``ColumnNotFoundError`` or
    ``ShapeError``, and :func:`metrics`' scores beside sums were read as
    keys (task 382a, A12)."""
    missing = [c for c in SUM_FIELDS if c not in f.columns]
    if not missing:
        return
    if any(c in f.columns for c in ("r2", "brier_skill")):
        msg = (
            f"{who}: a frame holds scores, not sums: its columns {f.columns} are those "
            "rp.eval.metrics or rp.eval.from_sums returns. Pass the frames rp.eval.sums returns, "
            "whose scores rp.eval.from_sums reads."
        )
    else:
        msg = (
            f"{who}: a frame lacks {missing} of the sums' columns, {list(SUM_FIELDS)}, so it is "
            "not a frame rp.eval.sums returned. Pass the frames rp.eval.sums returns."
        )
    raise ValueError(msg)


def _merge(frames: list[pl.DataFrame], keys: list[str], extra: Sequence[str] = ()) -> pl.DataFrame:
    """:func:`merge_sums` of ``frames`` by ``keys``, each column of
    ``extra`` added as ``n`` is."""
    w_g = pl.col("w")
    w = w_g.sum()
    # A part whose rows all weigh 0 has means of 0/0, NaN, and moments of
    # NaN; it adds its rows to `n` and nothing else, where its `0 * NaN`
    # terms turned the key's moments to NaN (task 382a, A1).
    weighed = w_g > 0

    def pooled(field: str) -> pl.Expr:
        # Parts whose means are all one value pool to that value exactly, so
        # a constant stays constant through any number of merges, its
        # parallel-axis terms exactly 0 (task 382a, A2).
        held = pl.col(field).filter(weighed)
        return (
            pl.when(held.min() == held.max())
            .then(held.first())
            .otherwise((w_g * pl.col(field)).filter(weighed).sum() / w)
        )

    mean_y, mean_p = pooled("mean_y"), pooled("mean_pred")

    def summed(term: pl.Expr) -> pl.Expr:
        return pl.when(weighed).then(term).otherwise(0.0).sum()

    def merged(field: str, expr: pl.Expr) -> pl.Expr:
        # A key whose weight is in one part alone keeps that part's sums as
        # they are: recomputed as `w * mean / w`, about one mean in ten moved
        # by its last bit, and a small `m2` by `w` times that bit squared
        # (task 359). A key whose parts all weigh 0 keeps the NaN of a
        # frame of such rows.
        return (
            pl.when(weighed.sum() == 1)
            .then(pl.col(field).filter(weighed).first())
            .when(pl.len() == 1)
            .then(pl.col(field).first())
            .when(w > 0)
            .then(expr)
            .otherwise(float("nan"))
            .alias(field)
        )

    return (
        pl.concat(frames)
        .group_by(keys)
        .agg(
            pl.col("n").sum(),
            w.alias("w"),
            merged("mean_y", mean_y),
            merged("mean_pred", mean_p),
            merged("m2_y", summed(pl.col("m2_y") + w_g * (pl.col("mean_y") - mean_y) ** 2)),
            merged(
                "m2_pred", summed(pl.col("m2_pred") + w_g * (pl.col("mean_pred") - mean_p) ** 2)
            ),
            merged(
                "cov",
                summed(
                    pl.col("cov")
                    + w_g * (pl.col("mean_y") - mean_y) * (pl.col("mean_pred") - mean_p)
                ),
            ),
            pl.col("sse").sum(),
            pl.col("hits").sum(),
            pl.col("signed").sum(),
            *(pl.col(c).sum() for c in extra),
        )
        .select(*keys, *SUM_FIELDS, *extra)
        .sort(keys)
    )


@renamed_keywords("rp.eval.from_sums", _MIN_SAMPLES)
def from_sums(s: pl.DataFrame, *, min_samples: int = 30, binary: bool = False) -> pl.DataFrame:
    """Compute evaluation scores from running sums built by :func:`sums`.

    Use it after reducing chunks with :func:`sums` and combining them with
    :func:`merge_sums`. To score a frame or query directly (including
    ``log_loss``, ``mae``, or ``quantiles``), use :func:`metrics`.

    .. rubric:: Parameters

    ``s``
        A ``DataFrame`` returned by :func:`sums` or :func:`merge_sums`.
    ``min_samples``
        Minimum positive-weight rows required per key (default 30). Keys below
        it keep their row with ``n`` populated and scores null.
    ``binary``
        If ``True``, name ``r2`` as ``brier_skill`` and ``hit_rate`` as
        ``accuracy`` to match sums produced with ``binary=True`` (default
        ``False``).

    .. rubric:: Returns

    A ``DataFrame`` sorted by keys with columns ``n``, ``r2`` (or
    ``brier_skill``), ``ic``, ``hit_rate`` (or ``accuracy``), ``mse``, and
    ``rmse``. Undefined scores (zero variance or zero total weight ``w``) are
    null. Does not include ``log_loss`` because :data:`SUM_FIELDS` does not
    carry a log-loss sum.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        ``s`` is not a ``DataFrame``, or ``min_samples`` is not an integer.
    ``ValueError``
        ``s`` lacks a column of :data:`SUM_FIELDS` (such as a score table from
        :func:`metrics`), or ``min_samples < 0``.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        out = rp.ModelBank([spec]).fit_predict(df)
        s = rp.eval.sums(out, spec, group="stock_id")          # ten numbers per stock
        scores = rp.eval.from_sums(s)
        for stock, n, r2 in scores.select("stock_id", "n", "r2").iter_rows():
            print(f"{stock}: {n} rows, r2 {r2:.3f}")

    .. code-block:: text

        b0: 98 rows, r2 0.947
        b1: 98 rows, r2 0.938
        b2: 98 rows, r2 0.948
        b3: 98 rows, r2 0.948

    .. rubric:: See also

    - :func:`sums` and :func:`merge_sums`, produce and merge the input sums.
    - :func:`metrics`, compute all scores in one call.
    """
    _frame("rp.eval.from_sums", s)
    _check_sums("rp.eval.from_sums", s)
    _check_min_samples("rp.eval.from_sums", min_samples)
    keys = [c for c in s.columns if c not in SUM_FIELDS]
    return _thin(_scores(s, keys, binary=binary), min_samples, keys)


def _scores(s: pl.DataFrame, keys: list[str], *, binary: bool) -> pl.DataFrame:
    """:func:`from_sums` before ``min_samples``, and :func:`metrics`'
    ``log_loss`` after ``accuracy`` where ``s`` holds its sum."""
    # Rows that all weigh 0 have no weighted score: their means are 0/0, so
    # every sum but `sse` is NaN, and Polars orders NaN above 0, so each
    # score is null by `w` first, as `hit_rate` is by `signed` (task 359).
    weighed = pl.col("w") > 0
    mse = pl.when(weighed).then(pl.col("sse") / pl.col("w"))
    m2_y, m2_pred = pl.col("m2_y"), pl.col("m2_pred")
    # The roots before the product: `m2_y * m2_pred` overflowed to inf (an
    # `ic` of 0.0) or underflowed to 0 (null) at scales inside the input
    # bound of 1e100, where each root cannot. Clipped, since the roots'
    # rounding read two rows that agree as 1.0000000000000002 (task 382a,
    # A3 and A16).
    ic = (pl.col("cov") / (m2_y.sqrt() * m2_pred.sqrt())).clip(-1.0, 1.0)
    log_loss = [(pl.col(_LOG_LOSS) / pl.col("n")).alias("log_loss")] if _LOG_LOSS in s else []
    mae_col = [pl.when(weighed).then(pl.col(_MAE) / pl.col("w")).alias("mae")] if _MAE in s else []
    return s.select(
        *keys,
        pl.col("n"),
        pl.when(weighed & (m2_y > 0))
        .then(1.0 - pl.col("sse") / m2_y)
        .otherwise(None)
        .alias("brier_skill" if binary else "r2"),
        pl.when(weighed & (m2_y > 0) & (m2_pred > 0)).then(ic).otherwise(None).alias("ic"),
        pl.when(pl.col("signed") > 0)
        .then(pl.col("hits") / pl.col("signed"))
        .otherwise(None)
        .alias("accuracy" if binary else "hit_rate"),
        *log_loss,
        mse.alias("mse"),
        mse.sqrt().alias("rmse"),
        *mae_col,
    ).sort(keys)


def _paired_residuals(
    df: pl.DataFrame,
    a: str,
    b: str,
    targets: Sequence[str] | None,
    a_suffix: str,
    b_suffix: str,
    who: str,
) -> dict[str, tuple[pl.Expr, pl.Expr]]:
    """Per target, ``a``'s and ``b``'s residual fields, resolved as
    :func:`seqtest` resolves them, NaN, infinities and values past the
    bank's input bound read as null."""
    have = {a: _resid_fields(who, df, a), b: _resid_fields(who, df, b)}
    if targets is None:
        bodies = [f.removeprefix("resid_") for f in have[a] if f.endswith(a_suffix)]
        stems = [x[: len(x) - len(a_suffix)] for x in bodies]
        targets = [t for t in stems if f"resid_{t}{b_suffix}" in have[b]]
        if not targets:
            msg = (
                f"{who}: {a!r} and {b!r} share no residual field with suffixes {a_suffix!r} "
                f"and {b_suffix!r}: {a!r} has {have[a]}, and {b!r} has {have[b]}. Name the "
                f"targets, or set the suffixes to match."
            )
            raise ValueError(msg)
    out: dict[str, tuple[pl.Expr, pl.Expr]] = {}
    for t in targets:
        pair = []
        for side, suffix in ((a, a_suffix), (b, b_suffix)):
            want = f"resid_{t}{suffix}"
            if want not in have[side]:
                msg = (
                    f"{who}: target {t!r} names no residual of {side!r}, which has no field "
                    f"{want!r} (its residual fields are {have[side]}). Set a_suffix and b_suffix "
                    "to the suffixes these fields carry, or name a target both specs predict."
                )
                raise ValueError(msg)
            r = pl.col(side).struct.field(want).cast(pl.Float64)
            pair.append(pl.when(r.is_finite() & (r.abs() <= _INPUT_BOUND)).then(r))
        out[t] = (pair[0], pair[1])
    return out


def _check_name(who: str, df: pl.DataFrame, name: str) -> None:
    """Refuse a result ``name`` the frame already has: ``with_columns`` would
    replace that column -- the target, a spec's output -- with nothing said."""
    if name in df.columns:
        msg = (
            f"{who}: name {name!r} is a column of the frame already, and the result would "
            "replace it. Give the result a name the frame does not have."
        )
        raise ValueError(msg)


def _free(taken: set[str], label: str) -> str:
    """A working column's name that is in ``taken`` neither as the frame's
    column nor as the result's name; added to ``taken``."""
    column = f"__po_{label}"
    while column in taken:
        column = "_" + column
    taken.add(column)
    return column


#: The rows a key needs per lag of the Newey-West variance, ``lags + 1``
#: counting lag 0, before its statistic is read: a rule of thumb (see
#: :func:`diebold_mariano`'s ``lags``).
_ROWS_PER_LAG = 4


def _few_rows(lags: int) -> int:
    """The most rows with a value on which a key's statistic is null for
    its ``lags``: ``4 (lags + 1)``. The deviations from the mean sum to 0,
    so the Bartlett sum of a short key shrinks toward 0 as ``lags`` nears
    its rows, and the statistic grows with no meaning."""
    return _ROWS_PER_LAG * (lags + 1)


def _hac_test(
    df: pl.DataFrame | pl.LazyFrame,
    values: dict[str, pl.Expr],
    keys: list[str],
    lags: int,
    stat: str,
    min_samples: int,
) -> pl.DataFrame:
    """Per key and target, the mean of each value column and its t
    statistic against Newey and West's variance: with ``d`` the value and
    ``d̄`` its mean over the ``n`` rows that have one,

    ``S = Σ (d − d̄)² + 2 Σ_{l ≤ L} (1 − l/(L+1)) Σ_t (d_t − d̄)(d_{t−l} − d̄)``,
    ``stat = d̄ · n / sqrt(S)``.
    """
    if isinstance(df, pl.LazyFrame):
        got = _hac_query(df, values, keys, lags, stat)
        if got is not None:
            return _thin(got, min_samples, [*keys, "target"])
        df = _probe(df)
    frames = []
    for t, d in values.items():
        col = "__po_d"
        while col in df.columns:
            col = "_" + col
        rows = df.select(*keys, d.alias(col)).filter(pl.col(col).is_not_null())
        dd = pl.col(col)
        dev = dd - dd.mean()
        s = (dev * dev).sum()
        for lag in range(1, lags + 1):
            weight = 1.0 - lag / (lags + 1.0)
            s = s + 2.0 * weight * (dev * (dd.shift(lag) - dd.mean())).sum()
        exprs = [
            pl.len().alias("n"),
            dd.mean().alias("mean"),
            # Null where every value is the same, whose S is 0 but for the
            # rounding of the mean, and on a key too short for its lags.
            pl.when((s > 0) & (dd.min() < dd.max()) & (pl.len() > _few_rows(lags)))
            .then(dd.mean() * pl.len() / s.sqrt())
            .alias(stat),
        ]
        g = rows.group_by(keys, maintain_order=True).agg(exprs) if keys else rows.select(exprs)
        frames.append(g.with_columns(pl.lit(t).alias("target")))
    out = pl.concat(frames).select(*keys, "target", pl.col("n").cast(pl.Int64), "mean", stat)
    return _thin(out, min_samples, [*keys, "target"])


def _hac_query(
    lf: pl.LazyFrame, values: dict[str, pl.Expr], keys: list[str], lags: int, stat: str
) -> pl.DataFrame | None:
    """:func:`_hac_test` over a query, read in one pass a chunk at a time, or
    ``None`` where no row has a value.

    Each lag's sum is a co-moment about the overall mean, of the pairs of
    rows ``l`` apart with a value: with ``x`` the later of a pair and ``y``
    the earlier, ``Σ (x − d̄)(y − d̄) = C + n (x̄ − d̄)(ȳ − d̄)``, where ``C``
    is the pairs' co-moment about their own means. So each chunk keeps, per
    key and lag, the pairs' count, means and co-moment, which merge as
    :func:`merge_sums` merges a chunk's (lag 0 is the rows themselves), and
    the last ``lags`` values of each key, which pair with the next chunk's
    first rows. What it holds is one chunk, and per key and target ``lags``
    values and ``lags + 1`` rows of sums, not the query's rows."""
    schema = lf.collect_schema()
    taken = set(schema)
    col, other, mark, lag_col = (_free(taken, n) for n in ("d", "d_back", "carried", "lag"))
    needed = set(keys).union(*(d.meta.root_names() for d in values.values()))
    plan = lf.select([c for c in schema if c in needed])
    pair_keys = [*keys, lag_col]
    carry: dict[str, pl.DataFrame | None] = dict.fromkeys(values)
    seen: dict[str, pl.DataFrame | None] = dict.fromkeys(values)
    parts: dict[str, list[pl.DataFrame]] = {t: [] for t in values}
    # Each key's least and greatest value: where they are equal, every
    # value is, and the statistic is null.
    bounds: dict[str, pl.DataFrame | None] = dict.fromkeys(values)
    x, y = pl.col(col), pl.col(other)
    lo, hi = _free(taken, "lo"), _free(taken, "hi")
    aggs = [
        pl.len().cast(pl.Int64).alias("n"),
        pl.len().cast(pl.Float64).alias("w"),
        x.mean().alias("mean_y"),
        y.mean().alias("mean_pred"),
        ((x - x.mean()) ** 2).sum().alias("m2_y"),
        ((y - y.mean()) ** 2).sum().alias("m2_pred"),
        ((x - x.mean()) * (y - y.mean())).sum().alias("cov"),
        *(pl.lit(0.0).alias(f) for f in ("sse", "hits", "signed")),
    ]
    for chunk in plan.collect_batches(chunk_size=_chunk_rows(), maintain_order=True):
        for t, d in values.items():
            rows = chunk.select(*keys, d.alias(col)).filter(x.is_not_null())
            if rows.is_empty():
                continue
            ends = [x.min().alias(lo), x.max().alias(hi)]
            spans = rows.group_by(keys).agg(ends) if keys else rows.select(ends)
            was_spans = bounds[t]
            if was_spans is not None:
                spans = pl.concat([was_spans, spans])
                ends = [pl.col(lo).min(), pl.col(hi).max()]
                spans = spans.group_by(keys).agg(ends) if keys else spans.select(ends)
            bounds[t] = spans
            # The keys in the order they first have a value, as the frame's
            # `group_by(maintain_order=True)` gives them.
            first = rows.select(keys).unique(maintain_order=True) if keys else rows.head(1)
            was = seen[t]
            if was is None:
                seen[t] = first
            elif keys:
                fresh = first.join(was, on=keys, how="anti", nulls_equal=True)
                seen[t] = pl.concat([was, fresh])
            both = rows.with_columns(pl.lit(False).alias(mark))
            held = carry[t]
            if held is not None:
                both = pl.concat([held, both])
            got = []
            for lag in range(lags + 1):
                back = x.shift(lag).over(keys) if keys and lag else x.shift(lag)
                pairs = both.with_columns(back.alias(other)).filter(~pl.col(mark) & y.is_not_null())
                summed = pairs.group_by(keys).agg(aggs) if keys else pairs.select(aggs)
                got.append(summed.filter(pl.col("n") > 0).with_columns(pl.lit(lag).alias(lag_col)))
            parts[t].append(pl.concat(got).select(*pair_keys, *SUM_FIELDS))
            if len(parts[t]) >= _MERGE_EVERY:
                parts[t] = [_merge(parts[t], pair_keys)]
            if lags:
                kept = (
                    both.group_by(keys, maintain_order=True).tail(lags) if keys else both.tail(lags)
                )
                carry[t] = kept.with_columns(pl.lit(True).alias(mark))
    frames = []
    for t in values:
        if not parts[t]:
            if not keys:
                # The frame's row for a target no row has a value of.
                types = {"target": pl.String, "n": pl.Int64, "mean": pl.Float64, stat: pl.Float64}
                none = {"target": [t], "n": [0], "mean": [None], stat: [None]}
                frames.append(pl.DataFrame(none, schema=types))
            continue
        merged = _merge(parts[t], pair_keys)
        own = merged.filter(pl.col(lag_col) == 0).select(
            *keys, "n", pl.col("mean_y").alias("mean"), pl.col("m2_y").alias("s")
        )
        s_expr = pl.col("s")
        if lags:
            lagged = merged.filter(pl.col(lag_col) > 0)
            on = own.select(*keys, "mean")
            if keys:
                lagged = lagged.join(on, on=keys, how="left", nulls_equal=True)
            else:
                lagged = lagged.with_columns(pl.lit(own["mean"][0]).alias("mean"))
            weight = 1.0 - pl.col(lag_col) / (lags + 1.0)
            term = (
                2.0
                * weight
                * (
                    pl.col("cov")
                    + pl.col("w")
                    * (pl.col("mean_y") - pl.col("mean"))
                    * (pl.col("mean_pred") - pl.col("mean"))
                )
            )
            extra = (
                lagged.group_by(keys).agg(term.sum().alias("__po_lagged"))
                if keys
                else lagged.select(term.sum().alias("__po_lagged"))
            )
            own = (
                own.join(extra, on=keys, how="left", nulls_equal=True)
                if keys
                else own.with_columns(extra.to_series())
            )
            s_expr = s_expr + pl.col("__po_lagged").fill_null(0.0)
        ends_t = bounds[t]
        if ends_t is not None:
            own = (
                own.join(ends_t, on=keys, how="left", nulls_equal=True)
                if keys
                else own.with_columns(pl.lit(ends_t[c][0]).alias(c) for c in (lo, hi))
            )
        live = (s_expr > 0) & (pl.col(lo) < pl.col(hi)) & (pl.col("n") > _few_rows(lags))
        result = own.select(
            *keys,
            pl.lit(t).alias("target"),
            "n",
            "mean",
            pl.when(live).then(pl.col("mean") * pl.col("n") / s_expr.sqrt()).alias(stat),
        )
        order = seen[t]
        if keys and order is not None:
            result = order.join(
                result, on=keys, how="left", nulls_equal=True, maintain_order="left"
            )
        frames.append(result)
    if not frames:
        return None
    return pl.concat(frames).select(*keys, "target", pl.col("n").cast(pl.Int64), "mean", stat)


def _check_ew_gate_reachable(
    stat: str, half_life: float, min_samples: int, lags: int, q: int = 1
) -> None:
    """Refuse a ``half_life`` whose statistic can never be read: the
    variance's size ``(Σω²)² / Σω⁴`` never passes ``(1 + λ²) / (1 − λ²)``,
    known at the call, so where that is below ``min_samples``, below ``q``
    (the statistic's dimension, 1 but for ``giacomini_white``) or below
    ``max(q + 1, 4) (lags + 1)`` every row of any stream would be null. An
    output null on every row is an error in the call, not a result (review
    584, P7-6)."""
    lam2 = 0.5 ** (2.0 / half_life)
    sup = (1.0 + lam2) / (1.0 - lam2) if lam2 < 1.0 else math.inf
    per_lag = max(q + 1, _ROWS_PER_LAG)
    need = max(float(min_samples), float(q), float(per_lag * (lags + 1)))
    if sup >= need:
        return
    # The least half-life whose supremum reaches `need`: (1 + μ)/(1 − μ) =
    # need at μ = (need − 1)/(need + 1), μ = 0.5^(2/h).
    mu = (need - 1.0) / (need + 1.0)
    least = 2.0 * math.log(0.5) / math.log(mu)
    # Up to three figures, rounded up, so the half-life named passes.
    scale = 10.0 ** (2 - math.floor(math.log10(least)))
    least = math.ceil(least * scale) / scale
    who = {"dm": "rp.eval.diebold_mariano", "cw": "rp.eval.clark_west"}.get(
        stat, "rp.eval.giacomini_white"
    )
    asks = f"min_samples={min_samples} and lags={lags}"
    lower = "min_samples or lags"
    if stat == "gw":
        asks = f"min_samples={min_samples}, lags={lags} and q={q} instruments"
        lower = "min_samples, lags or the instruments"
    msg = (
        f"{who}: half_life={half_life:.3g} can never be read: the statistic's variance is "
        f"summed at weights whose size never passes {sup:.3g} rows, below the "
        f"{int(need)} that {asks} ask for, so every row would be null. Set half_life to "
        f"at least {least:.3g}, or lower {lower}."
    )
    raise ValueError(msg)


@overload
def _ew_test(
    df: pl.DataFrame,
    values: dict[str, pl.Expr],
    keys: list[str],
    lags: int,
    half_life: float,
    stat: str,
    name: str,
    min_samples: int,
    harvey_correction: bool = False,
) -> pl.DataFrame: ...


@overload
def _ew_test(
    df: pl.LazyFrame,
    values: dict[str, pl.Expr],
    keys: list[str],
    lags: int,
    half_life: float,
    stat: str,
    name: str,
    min_samples: int,
    harvey_correction: bool = False,
) -> pl.LazyFrame: ...


def _ew_test(
    df: pl.DataFrame | pl.LazyFrame,
    values: dict[str, pl.Expr],
    keys: list[str],
    lags: int,
    half_life: float,
    stat: str,
    name: str,
    min_samples: int,
    harvey_correction: bool = False,
) -> pl.DataFrame | pl.LazyFrame:
    """Per row, the same t statistic with each row before it weighed by
    ``λ^age``, ``λ = 0.5 ** (1 / half_life)``, one step per row that has a
    value, the row itself included:

    ``m = Σ ω d / Σ ω``, ``S = Σ ω_t² (d_t − m)² + 2 Σ_l (1 − l/(L+1)) Σ_t ω_t ω_{t−l}
    (d_t − m)(d_{t−l} − m)``, ``stat = m Σ ω / sqrt(S)``.

    ``S`` is summed about the weighted means, so no sum in it cancels a
    level against itself. With ``ω_t ω_{t−l} = λ^l ω_t²``, each double sum
    is one at the weights ``ω_t²``, which ``ewm_mean`` and
    ``ewm_var(bias=True)`` at ``α = 1 − λ²`` read: with ``W₂ = Σ ω²``, and
    ``m₂`` and ``v₂`` the mean and variance of ``d`` at those weights, lag
    0's is ``W₂ (v₂ + (m₂ − m)²)``; lag ``l``'s, over the pairs ``(u, v) =
    (d_t, d_{t−l})``, is ``λ^l W_l (c_l + (μ_l − m)(ν_l − m))``, with
    ``W_l`` the pairs' weight, ``μ_l`` and ``ν_l`` their means and ``c_l =
    (var(u + v) − var(u − v)) / 4`` their covariance. The statistic is null
    where ``S`` is no more than its rounding, :func:`_ew_rounding`, and
    until Kish's effective sample size ``n_eff = (Σ ω)² / Σ ω²`` reaches
    ``min_samples`` and Bartlett effective degrees of freedom
    ``n_eff / (lags + 1) >= 4``.
    """
    _check_ew_gate_reachable(stat, half_life, min_samples, lags)
    if isinstance(df, pl.LazyFrame):
        return _ew_query(
            df, values, keys, lags, half_life, stat, name, min_samples, harvey_correction
        )
    return _ew_chunk(
        df, values, keys, lags, half_life, stat, name, min_samples, {}, harvey_correction
    )


def _ew_rounding(
    lags: int, lam2: float, s0: pl.Expr, r: pl.Expr, w1: pl.Expr, w2: pl.Expr
) -> pl.Expr:
    """The most rounding the per-row ``S`` carries, from ``s0 = W₂ (v₂ +
    (m₂ − m)²)``, its lag-0 sum, ``r = W₂ (v₂ + m₂²) = Σ ω² d²``, and the
    row's weights ``w1 = Σ ω`` and ``w2 = W₂ = Σ ω²``:
    ``E = 10 (1 + L) ((η_r + η_w) s0 + η_r sqrt(s0 r) + η_r² r)``, with
    ``η_r = ε w1`` and ``η_w = ε / ((1 − λ²) W₂)``.

    ``η_r``, the recursions. Each mean and variance is an exponentially
    weighted recursion (``ewm_mean``, ``ewm_var``) that steps by ``(x −
    mean) / weight``, its weight the sum of its own weights so far: at
    most the rows read and at most ``1 / α``, so never above ``w1`` (``m``
    is at ``α = 1 − λ``, whose weight is ``w1``; the rest at ``1 − λ²``,
    whose weight ``W₂`` is below it). Each step rounds by about ``ε`` of the
    value held, and the next step keeps ``1 − 1 / weight`` of that, so the
    roundings rest within ``ε · weight`` of its size; and a mean of a
    constant ``c``, whose step ``(c − mean) / weight`` is below half an ulp
    and rounds to nothing, rests up to ``ε |c| weight / 2`` from it. So
    every mean is within ``η_r`` of its size, and so is ``λ²`` raised to
    the recursion's powers, ``λ²`` being ``λ`` squared to a double. A key
    with few rows has gathered few roundings: ``η_r`` grows with ``w1``
    to ``ε / (1 − λ)`` once the key has had many half-lives, where a
    settled recursion's ``ε / (1 − λ²)`` for every row nulled the rows of
    a young key at a long half-life that were right to 1e-9 and better.

    ``η_w``, the totals. ``W = (1 − μ^n) / (1 − μ)`` is read from the
    count, and ``μ^n`` rounds to within ``ε``, so ``1 − μ^n`` is within
    ``ε`` of its value, ``ε / ((1 − μ) W)`` relative: ``η_w`` for ``W₂``,
    at most ``2 η_w`` for ``w1``. Near ``μ = 1`` it is most of the
    rounding; it is ``ε`` once a key has had many half-lives.

    The sums. On rows of a constant ``c``, where ``S`` is 0, ``|m₂ − m| <=
    2 η_r |c|``, and what is left is: lag 0, ``W₂ ((2 η_r c)² + (η_r
    c)²)``, the difference of the means squared and the variance's floor
    (its mean's offset squared); lag ``l``, ``λ^l W_l ((2 η_r c)² / 4 +
    (2 η_r c)²)``, the floor of ``var(u + v)`` (``u + v = 2c``; ``u − v``
    is 0 exactly) and the product of the means' offsets; each at most ``10
    η_r² W₂ c² = 10 η_r² r``, at Bartlett weights that add up to ``1 +
    L``. Away from a constant the error is relative, ``η_r + η_w`` of each
    sum, and the lag sums are each at most ``s0`` by Cauchy and Schwarz
    (``λ^l Σ ω_t² (d_t − m)² <= s0``, and so for ``d_{t−l}``), the
    covariance's polarisation at most their mean, so ``10 (1 + L) (η_r +
    η_w) s0`` holds the terms' rounding; and the cross term of the means'
    offsets, ``2 W₂ |m₂ − m| 2 η_r |c|``, is at most ``4 η_r sqrt(s0
    r)``. ``E`` adds the three: no less than ``S``'s rounding, so ``S <=
    E`` is ``S`` zero but for rounding, and above it the statistic's own
    rounding is at most about ``E / (2 S)`` of its value."""
    eps = sys.float_info.epsilon
    eta_r = eps * w1
    eta_w = eps / ((1.0 - lam2) * w2)
    return (
        10.0 * (1.0 + lags) * ((eta_r + eta_w) * s0 + eta_r * (s0 * r).sqrt() + eta_r * eta_r * r)
    )


def _ew_query(
    lf: pl.LazyFrame,
    values: dict[str, pl.Expr],
    keys: list[str],
    lags: int,
    half_life: float,
    stat: str,
    name: str,
    min_samples: int,
    harvey_correction: bool = False,
) -> pl.LazyFrame:
    """:func:`_ew_test` over a query: a query of its rows with the record
    column added, read in one pass a chunk at a time when it runs.

    Each of the statistic's weighted means and variances is of the rows
    ``j ≤ t`` at weights ``μ^{t−j}`` (``μ`` is ``λ`` or ``λ²``), whose total
    follows from the count, so a chunk carries in each key's count and its
    means and variances after the rows before it, decays their weight by
    ``μ^{k+1}`` over the chunk's own ``k + 1`` rows so far, and pools them
    with the chunk's own, as two groups' means and variances pool: every
    term non-negative. With them it carries the last ``lags`` values of
    each key, which the chunk's first rows read as the rows ``l`` before
    them. What it holds is one chunk, and per key and target ``lags``
    values and ``3 + 4 lags`` means and variances, not the query's rows."""
    schema = _ew_test(
        _probe(lf), values, keys, lags, half_life, stat, name, min_samples, harvey_correction
    ).schema
    needed = set(keys).union(*(d.meta.root_names() for d in values.values()))

    def step() -> Callable[[pl.DataFrame], pl.DataFrame]:
        carry: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}

        def one(chunk: pl.DataFrame) -> pl.DataFrame:
            return _ew_chunk(
                chunk,
                values,
                keys,
                lags,
                half_life,
                stat,
                name,
                min_samples,
                carry,
                harvey_correction,
            )

        return one

    return _row_query(lf, needed, schema, step)


def _ew_chunk(
    df: pl.DataFrame,
    values: dict[str, pl.Expr],
    keys: list[str],
    lags: int,
    half_life: float,
    stat: str,
    name: str,
    min_samples: int,
    carry: dict[str, tuple[pl.DataFrame, pl.DataFrame]],
    harvey_correction: bool = False,
) -> pl.DataFrame:
    """One chunk of :func:`_ew_query`, after the chunks whose counts, means,
    variances and last values ``carry`` holds per target; ``carry`` is
    updated in place. A key the chunks before did not have reads the
    chunk's own means and variances as they are, so a frame is one chunk
    with nothing carried in, and a query of one chunk gives the frame's
    result to the bit."""
    lam = 0.5 ** (1.0 / half_life)
    lam2 = lam * lam
    taken = {*df.columns, name}
    idx = _free(taken, "row")
    col, mark, count = _free(taken, "d"), _free(taken, "carried"), _free(taken, "count")
    seq = _free(taken, "seq")
    # Each pooled quantity: its name, its decay, the lag whose pairs it is
    # of (0 for the rows themselves), and the mean it is a variance about
    # (None for a mean), as (name, sign) pairs of the means of `u` and `v`.
    means = [("m", lam, 0), ("m2", lam2, 0)]
    variances: list[tuple[str, int, list[tuple[str, float]]]] = [("v2", 0, [("m2", 1.0)])]
    for lag in range(1, lags + 1):
        means += [(f"mu{lag}", lam2, lag), (f"nu{lag}", lam2, lag)]
        variances += [
            (f"vp{lag}", lag, [(f"mu{lag}", 1.0), (f"nu{lag}", 1.0)]),
            (f"vm{lag}", lag, [(f"mu{lag}", 1.0), (f"nu{lag}", -1.0)]),
        ]
    names = [q for q, _, _ in means] + [q for q, _, _ in variances]
    held = {q: _free(taken, f"in_{q}") for q in names}
    now = {q: _free(taken, f"now_{q}") for q in names}
    base = df.with_row_index(idx)
    fields: list[pl.Expr] = []
    temps: list[str] = []

    def over(e: pl.Expr) -> pl.Expr:
        return e.over(keys) if keys else e

    raw = pl.col(col)
    # Rows of the key before the chunk, `c`, and up to this row, `n`; `j`
    # the chunk's own.
    c = pl.col(count).cast(pl.Float64)
    j = pl.col(seq)

    def total(mu: float, rows: pl.Expr) -> pl.Expr:
        """``Σ μ^age`` over ``rows`` rows, 0 over none."""
        return (1.0 - pl.lit(mu).pow(rows.clip(lower_bound=0.0))) / (1.0 - mu)

    def pairs(rows: pl.Expr, lag: int) -> pl.Expr:
        return rows - float(lag)

    def ewm(e: pl.Expr, mu: float, var: bool = False) -> pl.Expr:
        a = 1.0 - mu
        got = (
            e.ewm_var(alpha=a, adjust=True, bias=True) if var else e.ewm_mean(alpha=a, adjust=True)
        )
        return over(got)

    for t, d in values.items():
        rows = base.select(idx, *keys, d.alias(col)).filter(raw.is_not_null())
        carried, tail_in = carry.get(t, (None, None))
        both = rows.with_columns(pl.lit(False).alias(mark))
        if tail_in is not None:
            both = pl.concat([tail_in, both], how="diagonal")
        backs = [over(raw.shift(lag)).alias(f"__po_back{lag}") for lag in range(1, lags + 1)]
        loc = both.with_columns(backs).filter(~pl.col(mark))
        loc = _carried_in(loc, carried, keys, [count], list(held.values()))
        # The chunk's own means and variances, each key's rows from the
        # chunk's first: of the rows, and of each lag's pairs, which start
        # where a row `l` back has a value.
        own: dict[str, pl.Expr] = {
            "m": ewm(raw, lam),
            "m2": ewm(raw, lam2),
            "v2": ewm(raw, lam2, var=True),
        }
        for lag in range(1, lags + 1):
            v = pl.col(f"__po_back{lag}")
            u = pl.when(v.is_not_null()).then(raw)
            own |= {
                f"mu{lag}": ewm(u, lam2),
                f"nu{lag}": ewm(v, lam2),
                f"vp{lag}": ewm(u + v, lam2, var=True),
                f"vm{lag}": ewm(u - v, lam2, var=True),
            }
        loc = loc.with_columns(
            *(e.alias(now[q]) for q, e in own.items()),
            (over(pl.int_range(pl.len())).cast(pl.Float64) + 1.0).alias(seq),
        )

        # Pool the carried quantities, decayed over the chunk's rows so far,
        # with the chunk's own: `A` the carried weight, `B` the chunk's, one
        # pair of columns per decay and lag.
        shares: dict[tuple[float, int], tuple[str, str]] = {}
        for mu, lag in sorted({(mu, lag) for _, mu, lag in means}):
            shares[(mu, lag)] = (_free(taken, f"a{len(shares)}"), _free(taken, f"b{len(shares)}"))

        def share(mu: float, lag: int) -> tuple[pl.Expr, pl.Expr]:
            before = total(mu, pairs(c, lag))
            after = total(mu, pairs(c + j, lag)) - pl.lit(mu).pow(j) * before
            return pl.lit(mu).pow(j) * before, after

        loc = loc.with_columns(
            e.alias(nm)
            for key, names_ab in shares.items()
            for e, nm in zip(share(*key), names_ab, strict=True)
        )

        pooled: dict[str, pl.Expr] = {}
        shift: dict[str, pl.Expr] = {}
        for q, mu, lag in means:
            a, b = (pl.col(nm) for nm in shares[(mu, lag)])
            gap = pl.col(held[q]) - pl.col(now[q])
            shift[q] = gap
            pooled[q] = (
                pl.when(a <= 0.0)
                .then(pl.col(now[q]))
                .when(b <= 0.0)
                .then(pl.col(held[q]))
                .otherwise(pl.col(now[q]) + gap * (a / (a + b)))
            )
        for q, lag, parts in variances:
            a, b = (pl.col(nm) for nm in shares[(lam2, lag)])
            gap = functools.reduce(operator.add, (sign * shift[p] for p, sign in parts))
            pooled[q] = (
                pl.when(a <= 0.0)
                .then(pl.col(now[q]))
                .when(b <= 0.0)
                .then(pl.col(held[q]))
                .otherwise(
                    (a * pl.col(held[q]) + b * pl.col(now[q])) / (a + b)
                    + a * b * gap * gap / ((a + b) * (a + b))
                )
            )
        loc = loc.with_columns(pooled[q].alias(now[q]) for q in names)
        got = loc.with_columns(pl.col(now[q]).alias(held[q]) for q in names)

        def p(q: str) -> pl.Expr:
            return pl.col(held[q])

        n = c + j
        w1, w2 = total(lam, n), total(lam2, n)
        # The statistic's degrees of freedom are its variance's: `S` is a sum
        # at weights `ω²`, whose own size is `(Σω²)² / Σω⁴`, about half
        # Kish's size of the mean (review 584, P7-6).
        w4 = total(lam2 * lam2, n)
        n_eff = (w2 * w2) / w4
        df_nw = n_eff / float(lags + 1)
        m = p("m")
        s0 = w2 * (p("v2") + (p("m2") - m) * (p("m2") - m))
        s = s0
        for lag in range(1, lags + 1):
            cov = (p(f"vp{lag}") - p(f"vm{lag}")) / 4.0
            term = lam**lag * total(lam2, pairs(n, lag))
            term = term * (cov + (p(f"mu{lag}") - m) * (p(f"nu{lag}") - m))
            weight = 1.0 - lag / (lags + 1.0)
            s = s + 2.0 * weight * pl.when(n > lag).then(term).otherwise(0.0)
        r = w2 * (p("v2") + p("m2") * p("m2"))
        out_col = _free(taken, f"{stat}_{len(temps)}")
        cut = _ew_rounding(lags, lam2, s0, r, w1, w2)
        # Gate both min_samples and Newey-West Bartlett degrees of freedom on
        # the variance's size n_eff = (sum w^2)^2 / sum(w^4), so a long
        # stream with tiny half_life (small n_eff) is properly withheld.
        live = (s > cut) & (n_eff >= float(min_samples)) & (df_nw >= float(_ROWS_PER_LAG))
        raw_stat = m * w1 / s.sqrt()
        if harvey_correction:
            raw_stat = raw_stat * hln_ew_factor_expr(w2, w4, lags)
        got = got.with_columns(pl.when(live).then(raw_stat).alias(out_col))
        base = base.join(got.select(idx, out_col), on=idx, how="left", maintain_order="left")
        fields.append(pl.col(out_col).alias(f"{stat}_{t}"))
        temps.append(out_col)
        if not got.is_empty():
            last = [
                (pl.col(count).first() + pl.len().cast(pl.Int64)).alias(count),
                *(pl.col(held[q]).last() for q in names),
            ]
            summed = got.group_by(keys).agg(last) if keys else got.select(last)
            back_tail = both.select(*keys, col, pl.lit(True).alias(mark))
            if lags:
                back_tail = (
                    back_tail.group_by(keys, maintain_order=True).tail(lags)
                    if keys
                    else back_tail.tail(lags)
                )
            else:
                back_tail = back_tail.head(0)
            carry[t] = (
                _carry_on(carried, summed.select(*keys, count, *held.values()), keys),
                back_tail,
            )
    return base.with_columns(pl.struct(fields).alias(name)).drop(idx, *temps)


def _check_half_life(who: str, half_life: float) -> None:
    """The per-row form's ``half_life``: above 0, finite, and short enough
    that ``0.5 ** (1 / half_life)`` is below 1 in a double, up to about
    1.25e16 rows. An infinite one, or a longer one, reached polars'
    ``ewm_mean`` as ``alpha = 0``, which it refuses with no word of the
    parameter."""
    if isinstance(half_life, bool) or not isinstance(half_life, numbers.Real):
        # `True` read as a half-life of one row.
        msg = (
            f"{who}: half_life must be a number of rows, but it is {half_life!r}. Give "
            f"half_life a positive number of rows, or leave it None for one statistic over "
            f"every row."
        )
        raise WrongTypeError(msg)
    finite = 0 < half_life < math.inf
    if not finite or 0.5 ** (1.0 / half_life) == 1.0:
        why = (
            ""
            if not finite
            else ", longer than a double can tell from no decay (0.5 ** (1 / half_life) is 1.0)"
        )
        msg = (
            f"{who}: half_life must be finite and above 0, but it is {half_life}{why}. Give "
            f"half_life a positive number of rows, or leave it None for one statistic over "
            f"every row."
        )
        raise ValueError(msg)


def _lags(who: str, lags: Any) -> int:
    """``lags`` as an int, once it is checked to be a whole number of at least 0:
    any whole number, numpy's integers included, but not a bool."""
    wrong_type = isinstance(lags, bool) or not isinstance(lags, numbers.Integral)
    if wrong_type:
        msg = (
            f"{who}: lags must be a whole number of at least 0, but it is {lags!r}. Set lags "
            "to a whole number: 0 where the loss differentials are uncorrelated from row to "
            "row, or about twice the horizon for a target that looks ahead."
        )
        raise WrongTypeError(msg)
    if operator.index(lags) < 0:
        msg = f"{who}: lags must be at least 0, but it is {lags}. Set lags to 0 or more."
        raise ValueError(msg)
    return operator.index(lags)


@overload
def diebold_mariano(
    df: pl.DataFrame,
    *,
    a: str,
    b: str,
    targets: Sequence[str] | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    loss: LossSpec = "squared",
    quantile: float | None = None,
    linex_a: float | None = None,
    lags: int = 0,
    harvey_correction: bool = False,
    reference: Literal["fixed-b", "normal", "t"] | None = None,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    group: str | Iterable[str] | None = None,
    half_life: float | None = None,
    min_samples: int = 30,
    name: str = "diebold_mariano",
) -> pl.DataFrame: ...


@overload
def diebold_mariano(
    df: pl.LazyFrame,
    *,
    a: str,
    b: str,
    targets: Sequence[str] | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    loss: LossSpec = "squared",
    quantile: float | None = None,
    linex_a: float | None = None,
    lags: int = 0,
    harvey_correction: bool = False,
    reference: Literal["fixed-b", "normal", "t"] | None = None,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    group: str | Iterable[str] | None = None,
    half_life: None = None,
    min_samples: int = 30,
    name: str = "diebold_mariano",
) -> pl.DataFrame: ...


@overload
def diebold_mariano(
    df: pl.LazyFrame,
    *,
    a: str,
    b: str,
    targets: Sequence[str] | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    loss: LossSpec = "squared",
    quantile: float | None = None,
    linex_a: float | None = None,
    lags: int = 0,
    harvey_correction: bool = False,
    reference: Literal["fixed-b", "normal", "t"] | None = None,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    group: str | Iterable[str] | None = None,
    half_life: float,
    min_samples: int = 30,
    name: str = "diebold_mariano",
) -> pl.LazyFrame: ...


@renamed_keywords("rp.eval.diebold_mariano", _GROUP)
def diebold_mariano(
    df: pl.DataFrame | pl.LazyFrame,
    *,
    a: str,
    b: str,
    targets: Sequence[str] | None = None,
    a_suffix: str = "",
    b_suffix: str = "",
    loss: LossSpec = "squared",
    quantile: float | None = None,
    linex_a: float | None = None,
    lags: int = 0,
    harvey_correction: bool = False,
    reference: Literal["fixed-b", "normal", "t"] | None = None,
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    group: str | Iterable[str] | None = None,
    half_life: float | None = None,
    min_samples: int = 30,
    name: str = "diebold_mariano",
) -> pl.DataFrame | pl.LazyFrame:
    """Test whether two non-nested specs have different mean loss.

    Use it to compare two non-nested specs on out-of-sample residuals with
    Diebold and Mariano's (1995) HAC test. When one spec's features are a
    subset of the other's, use :func:`clark_west` instead; to test conditional
    predictability from instruments, use :func:`giacomini_white`; for
    anytime-valid row-by-row testing, use :func:`seqtest` or
    :func:`mean_seqtest`.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` containing both specs' output
        columns. A ``LazyFrame`` streams one chunk at a time in bounded
        memory.
    ``a``, ``b``
        Names of the two specs' output columns. Positive statistics favor
        ``a`` (lower loss than ``b``).
    ``targets``, ``a_suffix``, ``b_suffix``
        As in :func:`seqtest` in compare mode: target names to compare
        (defaults to all shared residual targets) and optional field suffixes.
    ``loss``, ``quantile``, ``linex_a``
        Loss applied to each residual ``e = y - pred``: ``"squared"``
        (default, ``e²``), ``"absolute"`` (``|e|``), ``"pinball"`` (requires
        ``quantile`` in ``(0, 1)``), ``"linex"`` (requires non-zero
        ``linex_a``), or a callable mapping a residual Polars expression to a
        loss expression. The differential is ``d = L(resid_b) - L(resid_a)``.
    ``lags``
        Newey-West Bartlett lag truncation order ``L >= 0`` (default 0).
        ``0`` is valid only when differentials are serially uncorrelated. For
        an ``h``-step overlapping target over ``n`` rows, choose
        ``min(max(2 * h, ceil(1.3 * sqrt(n))), (n - 1) // 4 - 1)`` to shrink
        truncation bias while staying inside the ``n > 4 * (lags + 1)`` gate;
        keys with ``n <= 4 * (lags + 1)`` report null ``dm``.
    ``harvey_correction``
        If ``True``, apply Harvey, Leybourne, and Newbold's (1997)
        small-sample multiplier ``sqrt((n + 1 - 2h + h(h - 1)/n) / n)`` at
        ``h = lags + 1`` (default ``False``). Refused with
        ``reference="fixed-b"`` (including the default when ``lags > 0``);
        set ``reference="t"`` or ``reference="normal"`` when enabling it.
        Under ``half_life``, ``n`` is Kish's size of the squared weights,
        ``(Σ w²)² / Σ w⁴``.
    ``reference``
        Reference distribution for ``p_value``: ``None`` (default:
        ``"fixed-b"`` when ``lags > 0``, ``"normal"`` when ``lags == 0``),
        ``"fixed-b"`` (Kiefer-Vogelsang Bartlett limit at
        ``b = (lags + 1) / n``), ``"normal"`` (standard normal), or ``"t"``
        (Student's ``t`` with ``n - 1`` degrees of freedom). Refused with
        ``half_life`` unless ``None`` or ``"normal"``.
    ``alternative``
        ``"two-sided"`` (default), ``"greater"`` (``a`` better), or
        ``"less"`` (``b`` better). Refused with ``half_life`` unless
        ``"two-sided"``.
    ``group``
        Optional group column or list of columns to test each group
        separately.
    ``half_life``
        ``None`` (default) returns one summary row per ``(group, target)``.
        A finite positive number of rows adds an output column ``name`` with
        the exponentially weighted per-row statistic ``dm_<t>`` (each earlier
        differential weighted by ``0.5 ** (age / half_life)``).
    ``min_samples``
        Minimum rows with a differential required per key (default 30).
        Without ``half_life``, shorter keys keep their row with ``n`` filled
        and null ``mean``, ``dm``, and ``p_value``. With ``half_life``,
        ``dm_<t>`` is null while the variance sum's size ``(Σ w²)² / Σ w⁴``
        is below ``min_samples`` or ``4 * (lags + 1)``; unreachable
        combinations are refused upfront.
    ``name``
        Output column name when ``half_life`` is set (default
        ``"diebold_mariano"``).

    .. rubric:: Returns

    Without ``half_life``, a ``DataFrame`` with columns
    ``[*group, "target", "n", "mean", "dm", "p_value"]``. ``dm`` is null when
    every differential is identical or ``n <= 4 * (lags + 1)``.

    With ``half_life``, ``df`` (or a streaming ``LazyFrame``) with an added
    output column ``name`` holding ``dm_<t>`` per target.

    .. rubric:: Raises

    Whatever :func:`seqtest` raises for ``a``, ``b``, ``targets``, suffixes,
    and ``group``, plus:

    ``ValueError``
        Invalid ``lags``, ``loss``, ``reference``, ``alternative``,
        ``half_life``, or ``min_samples``; ``harvey_correction=True`` with
        ``reference="fixed-b"``; unreachable ``half_life`` gate; ``name``
        already in ``df`` (with ``half_life``); or a ``group`` column
        colliding with summary columns (without ``half_life``).
    :class:`~rheon.WrongTypeError`
        ``lags``, ``min_samples``, ``half_life``, or boolean options have the
        wrong type.

    .. rubric:: Update equation

    Per target over the ``n`` rows where both specs emit a finite residual,
    with ``d = L(resid_b) - L(resid_a)``, mean ``d̄``, and Bartlett weights
    ``1 - l / (lags + 1)``:

    .. code-block:: text

        S  = Σ (d - d̄)² + 2 Σ_{l ≤ lags} (1 - l/(lags+1)) Σ_i (d_i - d̄)(d_{i-l} - d̄)
        dm = d̄ · n / sqrt(S)

    Lags step across rows that have a differential, skipping rows where
    either side is null.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        x0_only = rp.spec.ewridge("x0_only", targets=["y"], features=["x0"], half_life=500.0)
        x1_only = rp.spec.ewridge("x1_only", targets=["y"], features=["x1"], half_life=500.0)
        out = rp.ModelBank([x0_only, x1_only]).fit_predict(df)
        test = rp.eval.diebold_mariano(out, a="x0_only", b="x1_only")
        n, dm, p = test.select("n", "dm", "p_value").row(0)
        print(f"{n} rows, dm {dm:.2f}, p {p:.2g}")   # dm above 1.96: x0_only did better, at 5%

    .. code-block:: text

        394 rows, dm 8.73, p 2.5e-18

    .. rubric:: See also

    - :func:`clark_west`, nested-spec comparison test.
    - :func:`giacomini_white`, conditional predictive ability test.
    - :func:`seqtest` and :func:`mean_seqtest`, anytime-valid sequential
      tests.
    - :func:`compare_specs`, summary of when to use each test.

    .. rubric:: Notes

    **Fixed-b calibration.** When ``lags > 0``, ``reference="fixed-b"``
    (Kiefer and Vogelsang, 2005) accounts for the randomness of the Bartlett
    variance estimate at ``b = (lags + 1) / n``. Using ``lags =
    min(max(2 * h, ceil(1.3 * sqrt(n))), (n - 1) // 4 - 1)`` with
    ``reference="fixed-b"`` holds 5% null rejections near 5%–8% across
    ``n = 250..2,000`` and ``h = 5..20`` (vs. 7%–15% under
    ``reference="normal"`` at ``2 * h``). Persistent one-step residuals with
    ``lags=0`` over-reject sharply (28%–32% at 5% nominal on AR(1) 0.9
    omitted features).

    **Mean loss vs. win rate.** This test evaluates mean loss; :func:`seqtest`
    tests which spec is closer on more rows. Rare large residuals can flip the
    two answers.

    **Exponentially weighted per-row mode.** With ``half_life``, the variance
    ``S`` is accumulated about weighted means at squared weights ``w²`` (whose
    effective sample size is ``(Σ w²)² / Σ w⁴ ≈ 1.44 * half_life``) and
    withheld whenever ``S`` falls within its floating-point rounding bound
    ``E`` (preventing spurious statistics on constant streams). Per-row
    ``dm_<t>`` is a point-in-time test against ``N(0, 1)``, not a sequential
    test — stopping the first time ``|dm_<t>| > 1.96`` inflates false alarms
    (65%–96% over 2,000 null rows); use :func:`seqtest` or
    :func:`mean_seqtest` for optional stopping.

    **Streaming queries.** On a ``LazyFrame``, lag co-moments merge across
    chunks via parallel-axis sums while carrying only the last ``lags``
    differentials per key, matching the collected frame within rounding; see
    `Cut what Polars reads ahead
    <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/bound-memory.md#cut-what-polars-reads-ahead>`__.
    """
    who = "rp.eval.diebold_mariano"
    _frame(who, df, lazy=True)
    _check_min_samples(who, min_samples)
    lags = _lags(who, lags)
    hln_b, ref, alt = check_dm_options(
        who,
        lags=lags,
        harvey_correction=harvey_correction,
        reference=reference,
        alternative=alternative,
        half_life=half_life,
    )
    probe = _probe(df)
    # The summary's own columns; with `half_life` the result is the frame and
    # one record column, which `_check_name` holds.
    produced = ("target", "n", "mean", "dm", "p_value") if half_life is None else ()
    _check_columns(probe, who, group=group, produced=produced)
    keys = _group_keys(group)
    pairs = _paired_residuals(probe, a, b, targets, a_suffix, b_suffix, who)
    values = build_loss_diffs(who, pairs, loss, quantile, linex_a)
    if half_life is not None:
        _check_half_life(who, half_life)
        _check_name(who, probe, name)
        return _ew_test(df, values, keys, lags, half_life, "dm", name, min_samples, hln_b)
    out = _hac_test(df, values, keys, lags, "dm", min_samples)
    return apply_hln_and_pvalue(
        out, lags=lags, harvey_correction=hln_b, reference=ref, alternative=alt
    )


@overload
def clark_west(
    df: pl.DataFrame,
    *,
    big: str,
    small: str,
    targets: Sequence[str] | None = None,
    big_suffix: str = "",
    small_suffix: str = "",
    lags: int = 0,
    reference: Literal["fixed-b", "normal"] | None = None,
    group: str | Iterable[str] | None = None,
    half_life: float | None = None,
    min_samples: int = 30,
    name: str = "clark_west",
) -> pl.DataFrame: ...


@overload
def clark_west(
    df: pl.LazyFrame,
    *,
    big: str,
    small: str,
    targets: Sequence[str] | None = None,
    big_suffix: str = "",
    small_suffix: str = "",
    lags: int = 0,
    reference: Literal["fixed-b", "normal"] | None = None,
    group: str | Iterable[str] | None = None,
    half_life: None = None,
    min_samples: int = 30,
    name: str = "clark_west",
) -> pl.DataFrame: ...


@overload
def clark_west(
    df: pl.LazyFrame,
    *,
    big: str,
    small: str,
    targets: Sequence[str] | None = None,
    big_suffix: str = "",
    small_suffix: str = "",
    lags: int = 0,
    reference: Literal["fixed-b", "normal"] | None = None,
    group: str | Iterable[str] | None = None,
    half_life: float,
    min_samples: int = 30,
    name: str = "clark_west",
) -> pl.LazyFrame: ...


@renamed_keywords("rp.eval.clark_west", _GROUP)
def clark_west(
    df: pl.DataFrame | pl.LazyFrame,
    *,
    big: str,
    small: str,
    targets: Sequence[str] | None = None,
    big_suffix: str = "",
    small_suffix: str = "",
    lags: int = 0,
    reference: Literal["fixed-b", "normal"] | None = None,
    group: str | Iterable[str] | None = None,
    half_life: float | None = None,
    min_samples: int = 30,
    name: str = "clark_west",
) -> pl.DataFrame | pl.LazyFrame:
    """Test whether a larger spec improves over a nested smaller spec.

    Use it when one spec's features are a subset of the other's (for example,
    testing whether an added feature improves squared error) with Clark and
    West's (2007) one-sided HAC test. For non-nested specs, use
    :func:`diebold_mariano`; for sequential row-by-row evidence, use
    :func:`seqtest` or :func:`mean_seqtest`.

    .. rubric:: Parameters

    ``df``
        A ``DataFrame`` or ``LazyFrame`` containing both specs' output
        columns. A ``LazyFrame`` streams one chunk at a time in bounded
        memory.
    ``big``, ``small``
        Output column names of the larger and nested smaller specs.
    ``targets``
        Target names to compare (defaults to all shared residual targets).
    ``big_suffix``, ``small_suffix``
        Optional grid suffixes on each spec's residual fields (default
        ``""``).
    ``lags``
        Newey-West Bartlett lag truncation order ``L >= 0`` (default 0),
        chosen as in :func:`diebold_mariano`.
    ``reference``
        Reference distribution for the one-sided ``p_value``: ``None``
        (default: ``"fixed-b"`` when ``lags > 0``, ``"normal"`` when
        ``lags == 0``), ``"fixed-b"`` (symmetric Kiefer-Vogelsang Bartlett
        tail at ``b = (lags + 1) / n``), or ``"normal"`` (standard normal).
        Refused beside ``half_life`` unless ``None`` or ``"normal"``.
    ``group``, ``half_life``, ``min_samples``
        As in :func:`diebold_mariano`.
    ``name``
        Output column name when ``half_life`` is set (default
        ``"clark_west"``).

    .. rubric:: Returns

    Without ``half_life``, a ``DataFrame`` with columns
    ``[*group, "target", "n", "mean", "cw", "p_value"]``, where ``p_value`` is
    one-sided (rejecting at 5% when ``cw > 1.645`` under the normal limit).

    With ``half_life``, ``df`` (or a streaming ``LazyFrame``) with an added
    output column ``name`` holding ``cw_<t>`` per target.

    .. rubric:: Raises

    Whatever :func:`diebold_mariano` raises, with ``big`` and ``small`` in
    place of ``a`` and ``b``.

    .. rubric:: Update equation

    Per target over the ``n`` rows where both specs emit a finite residual:

    .. code-block:: text

        f  = resid_small² - resid_big² + (resid_big - resid_small)²
        cw = f̄ · n / sqrt(S)          S as in diebold_mariano, of f

    Because ``pred_small - pred_big == resid_big - resid_small``, only the
    two residual fields are required.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        small = rp.spec.ewridge("small", targets=["y"], features=["x0"], half_life=500.0)
        big = rp.spec.ewridge("big", targets=["y"], features=["x0", "x1"], half_life=500.0)
        out = rp.ModelBank([small, big]).fit_predict(df)
        test = rp.eval.clark_west(out, big="big", small="small")
        n, cw, p = test.select("n", "cw", "p_value").row(0)
        print(f"{n} rows, cw {cw:.2f}, p {p:.2g}")   # cw above 1.645: x1 helps, at 5%

    .. code-block:: text

        392 rows, cw 12.93, p 1.6e-38

    .. rubric:: See also

    - :func:`diebold_mariano`, test for non-nested specs.
    - :func:`giacomini_white`, conditional predictive ability test.
    - :func:`compare_specs`, summary of when to use each test.

    .. rubric:: Notes

    Under the null that the smaller spec is true, estimating zero extra
    coefficients adds ``(pred_small - pred_big)²`` to the larger spec's
    squared residual on average, biasing :func:`diebold_mariano` toward the
    smaller spec. Clark and West (2007) add that term back to center ``f`` at
    zero under the null.

    Gating, lag choice (``min(max(2 * h, ceil(1.3 * sqrt(n))), (n - 1) // 4 -
    1)`` for ``h``-step overlapping targets), exponentially weighted
    ``(Σ w²)² / Σ w⁴`` degrees of freedom, and streaming ``LazyFrame`` memory
    behave identically to :func:`diebold_mariano` with ``f`` in place of
    ``d``.
    """
    who = "rp.eval.clark_west"
    _frame(who, df, lazy=True)
    _check_min_samples(who, min_samples)
    lags = _lags(who, lags)
    ref = check_cw_options(who, lags=lags, reference=reference, half_life=half_life)
    probe = _probe(df)
    produced = ("target", "n", "mean", "cw", "p_value") if half_life is None else ()
    _check_columns(probe, who, group=group, produced=produced)
    keys = _group_keys(group)
    pairs = _paired_residuals(probe, big, small, targets, big_suffix, small_suffix, who)
    values = {t: rs * rs - rb * rb + (rb - rs) * (rb - rs) for t, (rb, rs) in pairs.items()}
    if half_life is not None:
        _check_half_life(who, half_life)
        _check_name(who, probe, name)
        return _ew_test(df, values, keys, lags, half_life, "cw", name, min_samples)
    out = _hac_test(df, values, keys, lags, "cw", min_samples)
    return apply_cw_pvalue(out, lags=lags, reference=ref)
