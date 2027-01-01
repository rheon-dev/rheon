"""Streaming model bank processing rows one chunk at a time in bounded memory."""

from __future__ import annotations

import copy
import datetime
import io
import math
import numbers
import operator
import os
import warnings
from collections.abc import Collection, Iterable, Iterator, Mapping
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal, NamedTuple, NoReturn, overload

import polars as pl

from rheon import _rheon as _native
from rheon._errors import WrongTypeError
from rheon._renamed import renamed_keywords, renamed_method
from rheon._rheon import ArrowStruct
from rheon._spec import (
    _coef_index_schema,
    _from_json,
    _json,
    _renamed_keywords,
    coef_index,
    output_index,
    target_name,
)
from rheon._threads import _check_threads
from rheon._warnings import warn_unstable
from rheon.polars._errors import ColumnNotFoundError

if TYPE_CHECKING:
    from rheon.gram import Gram

#: What `gram()` calls the constant column a spec's `fit_intercept` puts in
#: front of the features -- the `term` name `coef_index` gives it.
_INTERCEPT = "intercept"

#: Models whose Gram is over the features alone: they learn from no target,
#: so there is no cross-moment and no intercept column in the accumulator.
_NO_TARGET_GRAM = ("ew_cov",)

#: The columns of :meth:`ModelBank.coef` before :func:`coef_index`'s: what
#: every reader leads with -- the spec, the group, the instance with its
#: decay -- and the weight behind the fit.
_COEF_SCHEMA_HEAD: dict[str, Any] = {
    "spec": pl.String,
    "group": pl.String,
    "instance": pl.String,
    "half_life": pl.Float64,
    "lam": pl.Float64,
    "weight_sum": pl.Float64,
}

#: The last column of :meth:`ModelBank.coef`: the value.
_COEF_VALUE: dict[str, Any] = {"coef": pl.Float64}

#: Why :meth:`ModelBank.coef` refuses a named spec of a kind with no named
#: coefficient, where saying so helps; every other kind "emits no
#: coefficients".
_NO_COEF = {
    "ew_cov": (
        "an ew_cov model gives statistics, not coefficients. Read them from its output "
        "column, or its Gram with ModelBank.gram."
    ),
    "seqtest": (
        "a seqtest gives evidence (log e-values and counts), not coefficients. Read it from "
        "its output column."
    ),
    "micro": (
        "a micro model keeps a varying number of clusters, so its coef field has no fixed "
        "positions to index. Read it from the coef field of the spec's output column."
    ),
}

__all__ = ["ModelBank"]


class _CalledInt(int):
    """:attr:`ModelBank.rows_fed`'s value, which refuses the call it was
    before it became a property, naming the property."""

    def __call__(self) -> int:
        _refuse_called("rows_fed")


class _CalledDict(dict[str, list[str]]):
    """:attr:`ModelBank.output_fields`'s value, which refuses the call it
    was before it became a property, naming the property."""

    def __call__(self) -> dict[str, list[str]]:
        _refuse_called("output_fields")


def _refuse_called(name: str) -> NoReturn:
    who = f"ModelBank.{name}"
    raise TypeError(
        f"{who}: it is a property, so it takes no call. Read bank.{name} without the call."
    )


_EPOCH_DATE = datetime.date(1970, 1, 1)
_EPOCH_NAIVE = datetime.datetime(1970, 1, 1)
_EPOCH_UTC = datetime.datetime(1970, 1, 1, tzinfo=datetime.UTC)
_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


def _to_drain_clock(
    clock: float | int | datetime.datetime | datetime.date | datetime.timedelta,
    meta: list[tuple[str | None, str | None, bool, bool]],
    names: list[str],
    spec_index: int | None,
    who: str = "ModelBank.drain_to",
    arg: str = "clock",
) -> tuple[str, float, int]:
    """Validate and convert a Python clock argument for ``ModelBank.drain_to``,
    or, named by ``who`` and ``arg``, for ``drop_groups(before=)``."""
    call = who.removeprefix("ModelBank.")
    if isinstance(clock, bool) or clock is None:
        msg = (
            f"{who}: {arg} must be a number, date, datetime, or timedelta, not "
            f"{type(clock).__name__}. Pass a clock value matching the bank's clock column."
        )
        raise WrongTypeError(msg)

    any_clocked = any(has_clock for _, _, has_clock, _ in meta)
    if spec_index is not None:
        selected = [spec_index]
    else:
        selected = [
            i for i, (_, _, has_clock, _) in enumerate(meta) if has_clock or not any_clocked
        ]

    if isinstance(clock, datetime.datetime):
        for i in selected:
            kind, tz, _, _ = meta[i]
            if kind == "datetime":
                if tz is not None and clock.tzinfo is None:
                    msg = (
                        f'spec "{names[i]}": clock column has time zone {tz!r}, but {call} '
                        "received a naive datetime. Pass a timezone-aware datetime."
                    )
                    raise WrongTypeError(msg)
                if tz is None and clock.tzinfo is not None:
                    msg = (
                        f'spec "{names[i]}": clock column has no time zone, but {call} '
                        "received a timezone-aware datetime. Pass a naive datetime."
                    )
                    raise WrongTypeError(msg)
            elif kind in ("date", "duration"):
                msg = (
                    f'spec "{names[i]}": clock column is a {kind}, but {call} received a '
                    f"datetime. Pass a {kind} value matching the clock column."
                )
                raise WrongTypeError(msg)
        delta = (
            clock.astimezone(datetime.UTC) - _EPOCH_UTC
            if clock.tzinfo is not None
            else clock - _EPOCH_NAIVE
        )
        ns = (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000
        if not (_I64_MIN <= ns <= _I64_MAX):
            msg = (
                f"{who}: datetime {clock!r} overflows 64-bit nanoseconds. Pass a timestamp "
                "between 1677-09-21 and 2262-04-11."
            )
            raise ValueError(msg)
        return ("ns", 0.0, ns)

    if isinstance(clock, datetime.date):
        for i in selected:
            kind = meta[i][0]
            if kind in ("datetime", "duration"):
                msg = (
                    f'spec "{names[i]}": clock column is a {kind}, but {call} received a date. '
                    f"Pass a {kind} value matching the clock column."
                )
                raise WrongTypeError(msg)
        ns = (clock - _EPOCH_DATE).days * 86_400 * 1_000_000_000
        if not (_I64_MIN <= ns <= _I64_MAX):
            msg = (
                f"{who}: date {clock!r} overflows 64-bit nanoseconds. Pass a date between "
                "1677-09-22 and 2262-04-11."
            )
            raise ValueError(msg)
        return ("ns", 0.0, ns)

    if isinstance(clock, datetime.timedelta):
        for i in selected:
            kind = meta[i][0]
            if kind in ("date", "datetime"):
                msg = (
                    f'spec "{names[i]}": clock column is a {kind}, but {call} received a '
                    f"timedelta. Pass a {kind} value matching the clock column."
                )
                raise WrongTypeError(msg)
        ns = (clock.days * 86_400 + clock.seconds) * 1_000_000_000 + clock.microseconds * 1_000
        if not (_I64_MIN <= ns <= _I64_MAX):
            msg = (
                f"{who}: timedelta {clock!r} overflows 64-bit nanoseconds. "
                "Pass a smaller timedelta."
            )
            raise ValueError(msg)
        return ("ns", 0.0, ns)

    if isinstance(clock, numbers.Integral):
        v = operator.index(clock)
        kinds = {meta[i][0] for i in selected}
        has_int_or_rows = any(meta[i][0] in ("int", "rows") or not meta[i][2] for i in selected)
        if has_int_or_rows:
            if "numeric" in kinds:
                msg = (
                    f"{who}: the bank mixes integer and floating-point clocks across specs. "
                    "Pass spec= to handle each separately."
                )
                raise ValueError(msg)
            if not (_I64_MIN <= v <= _I64_MAX):
                msg = (
                    f"{who}: integer clock {v} overflows 64-bit signed integers. "
                    "Pass an integer inside signed 64-bit range."
                )
                raise ValueError(msg)
            return ("i64", 0.0, v)
        return ("f64", float(v), 0)

    if isinstance(clock, numbers.Real):
        return ("f64", float(clock), 0)

    msg = (
        f"{who}: {arg} must be a number, date, datetime, or timedelta, not "
        f"{type(clock).__name__}. Pass a clock value matching the bank's clock column."
    )
    raise WrongTypeError(msg)


def _group_keys(
    group: str | Iterable[str | None] | None, who: str = "ModelBank"
) -> list[str | None] | None:
    """``group=`` on the readers, as the native side takes it: one key, or
    several, each as :meth:`ModelBank.groups` reports it -- a string, or
    ``None`` for the null group, which a lone ``None``, every group, cannot
    name (review round 4, N21)."""
    if group is None:
        return None
    if isinstance(group, str):
        return [group]
    if not isinstance(group, Iterable):
        msg = (
            f"{who}: group must be a group key (a str), a list of group keys, or None for every "
            f"group, but it is of type {type(group).__name__} ({group!r}). Pass a group key, or "
            "a list of group keys with None in it for the null group, such as [None]."
        )
        raise TypeError(msg)
    keys = list(group)
    for k in keys:
        if k is not None and not isinstance(k, str):
            msg = (
                f"{who}: each group key in group must be a str, or None for the null group, but "
                f"one is of type {type(k).__name__} ({k!r}). Pass each group key as a str, or "
                "None."
            )
            raise TypeError(msg)
    return keys


def _one_age_type(frames: list[pl.DataFrame], who: str) -> None:
    """Refuse frames whose ``age`` columns are of two types, which one column
    cannot hold: a number clock's differences and a ``Duration`` are not stacked."""
    kinds = {f.schema["age"] for f in frames if f.schema["age"] != pl.Null}
    if len(kinds) > 1:
        shown = ", ".join(sorted(str(k) for k in kinds))
        msg = (
            f"{who}: the specs that read a clock have clocks of different types, so their age "
            f"columns ({shown}) cannot share one column. Read the specs one at a time, with "
            "spec=."
        )
        raise ValueError(msg)


def _with_outputs(df: pl.DataFrame, outs: list[pl.Series]) -> pl.DataFrame:
    """``df`` with each output column appended. The extension has refused a
    frame that holds a column named as a spec, and a spec name given twice is
    refused at construction, so every output name is new and the columns can
    be appended as they are. Going through ``with_columns`` builds and
    optimizes a one-node query for every call, most of a one-row call's
    cost."""
    return df.hstack(outs)


def _refuse_nul_names(names: Iterable[str], who: str) -> None:
    """Refuse a column whose name holds a NUL character, before its frame
    crosses to the extension: a frame crosses as Arrow, whose column names
    are C strings, and Polars' export of one panicked (``NulError``) rather
    than refused it (review P11)."""
    for name in names:
        if "\0" in name:
            msg = (
                f"{who}: column {name!r} has a name holding a NUL character (\\0), which no "
                "column name of an Arrow export can hold, so the frame cannot be handed to "
                "rheon. Rename the column."
            )
            raise ValueError(msg)


def _refuse_uint128(schema: pl.Schema, who: str, clocks: Collection[str | None] = ()) -> None:
    """Refuse a ``UInt128`` column by name, before a frame with one crosses
    to the extension. The extension's Polars is built without 128-bit
    unsigned integers, and converting such a column panicked there
    (``PanicException: activate 'dtype-u128' feature``) before any of this
    library's code ran, whether a spec read the column or not (task 208's
    worker). A clock is told what an ``Int128`` clock is told (review round
    5, B3); any other column, the cast to make. A name holding a NUL
    character is refused first (:func:`_refuse_nul_names`)."""
    _refuse_nul_names(schema.names(), who)
    for name, dtype in schema.items():
        if dtype != pl.UInt128:
            continue
        if name in clocks:
            msg = (
                f"{who}: clock column {name!r} is UInt128, wider than the Int64 an integer "
                "clock is held in. Cast it to Int64 if its values fit, or after subtracting "
                "an origin."
            )
        else:
            msg = (
                f"{who}: column {name!r} is UInt128, which rheon cannot read. Cast it "
                "to Int64 if its values fit, or to Float64, or leave it out of the frame."
            )
        raise WrongTypeError(msg)


class ModelBank:
    """Collection of online models fitted together over a stream, one chunk at a time.

    Use a model bank when you feed chunks yourself from frames or a query and
    need to inspect, save, or serve state between chunks. To run inside a
    Polars query, use ``lf.rheon.fit_predict`` (:func:`rheon.polars.fit_predict`);
    to run file-to-file outside Python, use the ``rheon`` command line.

    .. rubric:: Parameters

    ``specs``
        Non-empty iterable of spec dicts built with :mod:`rheon.spec`, each
        with a distinct name. The bank maintains one model per spec and group
        key, adding one output column per spec to every chunk.
    ``threads``
        Worker thread count. Default ``None`` uses the process's shared bank
        threads sized by ``RHEON_MAX_THREADS`` on first use (unset or ``0``:
        one thread per core). A positive integer ``n`` uses ``n`` threads
        shared across banks created with that ``n`` (or reuses the shared bank
        threads when their count already equals ``n``). Outputs and saved
        states are identical to the bit at any thread count. Not saved in
        state files; pass ``threads`` to :meth:`load` as needed. Spec-level
        ``gram_threads`` and ``marginal``'s ``shards`` subdivide work within
        these threads without spawning additional ones.
    ``max_total_bytes``
        Total byte cap across every spec and group, unread closed groups, and
        pending readiness warnings. Default ``None`` applies a soft 1 GiB
        threshold that emits a :class:`~rheon.ReadinessWarning` at half and at
        the full threshold without refusing chunks; ``float("inf")`` disables
        the cap. When set to a finite byte limit, any chunk that would open
        groups beyond the cap (or any chunk after the bank exceeds it) is
        refused whole without altering state. Each spec's ``max_state_bytes``
        must not exceed ``max_total_bytes`` (or 1 GiB when ``None``), checked
        at construction. Not saved in state files; pass ``max_total_bytes`` to
        :meth:`load` as needed. Read current usage via :meth:`total_bytes`.

    .. rubric:: Raises

    ``ValueError``
        When:

        - ``specs`` is empty, repeats a spec name, or contains an invalid spec;
        - ``threads`` is below ``1`` or above ``max(1024, cpu_count)``, or
          ``RHEON_MAX_THREADS`` is invalid when ``threads=None`` first runs;
        - ``max_total_bytes`` is not positive, or any spec's
          ``max_state_bytes`` exceeds ``max_total_bytes`` (1 GiB when
          ``None``).
    :class:`~rheon.WrongTypeError`
        ``specs`` is a single spec dict, ``str``, or ``bytes`` instead of a
        list of specs.
    ``TypeError``
        ``specs`` is not iterable, or ``threads`` is not an integer (booleans
        are refused).
    ``RuntimeError``
        From any method when the bank is concurrently in use on another thread
        (see Notes).

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        bank = rp.ModelBank([spec])
        for chunk in df.iter_slices(100):          # chunks in stream order
            out = bank.fit_predict(chunk)          # the chunk, with the output column "ridge" added
        coefs = bank.coef()                        # what it has learned, read without the rows
        bank.save("bank.state")                    # a state file, to resume from on any OS
        print(bank)

    .. code-block:: text

        ModelBank(['ridge'], groups=1, rows_fed=400)

    .. rubric:: See also

    - :meth:`fit_predict`, :meth:`fit_predict_batches`, and :meth:`fit`, to
      learn rows.
    - :meth:`predict`, to serve predictions without learning.
    - :meth:`coef`, :meth:`gram`, :meth:`marginal`, :meth:`dependence`,
      :meth:`last_row`, :meth:`summary`, :meth:`describe`, and :meth:`check`,
      to inspect learned state.
    - :meth:`save` and :meth:`load`, to persist and restore state.
    - :func:`rheon.polars.fit_predict`, to run a bank inside a Polars query.

    .. rubric:: Notes

    A bank processes rows in stream order, predicting each row strictly before
    learning from it. Memory scales with model state and one chunk rather than
    stream length, and results are identical to the bit regardless of chunk
    boundaries or thread count.

    Because learning mutates sequential state, concurrent calls that mutate
    the bank raise ``RuntimeError`` (even though :meth:`fit_predict` releases
    the GIL). Concurrent :meth:`predict` calls do not mutate state and may run
    in parallel with one another, refusing only while a learning call is active.
    """

    def __init__(
        self,
        specs: Iterable[dict[str, Any]],
        *,
        threads: int | None = None,
        max_total_bytes: float | None = None,
    ) -> None:
        threads = _check_threads(threads)
        # One spec, or a string, is iterable too: read as a list it was its
        # keys or its characters, refused as `invalid type: string "name",
        # expected struct Spec`, which named neither the mistake nor the fix.
        if isinstance(specs, dict):
            msg = (
                "ModelBank: specs must be a list of specs, but it is one spec. Pass the spec in a "
                "list, as [spec], for a bank of one."
            )
            raise WrongTypeError(msg)
        if isinstance(specs, (str, bytes)):
            msg = (
                "ModelBank: specs must be a list of specs, such as [rheon.spec.ewridge(...)], but "
                f"it is of type {type(specs).__name__}. Pass a list of specs."
            )
            raise WrongTypeError(msg)
        if not isinstance(specs, Iterable):
            msg = (
                "ModelBank: specs must be a list of specs, such as [rheon.spec.ewridge(...)], but "
                f"it is of type {type(specs).__name__}. Pass a list of specs."
            )
            raise WrongTypeError(msg)
        # A hand-written dict may put a window expression in `targets`, as
        # the builders take one; `_json` writes it as the builders would
        # (review R1 D8, R2 P5).
        self._native = _native.ModelBank(_json(list(specs)), threads, max_total_bytes)
        # The specs as the bank runs them -- filled, as a state file carries
        # them -- so they read the same before a round trip as after it. The
        # caller's own dicts were kept, and a dict the builders did not write
        # was one spec here and another after a save (review 2026-09-12, S21).
        self._specs = _from_json(self._native.specs_json())

    def total_bytes(self) -> int:
        """Return total accounted state bytes held by the bank.

        Use this method to monitor memory against ``max_total_bytes``. Sums
        fixed per-group state across every spec and group (including
        settings-sized diagnostics), data-grown buffers counted by per-group
        caps (held delayed rows, hard windows, formula-target windows, tree
        leaves, forest points, sketch centroids, live runs, and warm-up or
        refit buffers), unread closed groups, and pending readiness warnings.
        Group totals refresh after each chunk for touched groups.

        .. rubric:: Returns

        ``int``: accounted state bytes.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec], max_total_bytes=1 << 20)
            bank.fit_predict(df)
            print(bank.total_bytes() < 1 << 20)

        .. code-block:: text

            True

        .. rubric:: See also

        - :class:`ModelBank`, for ``max_total_bytes`` enforcement.
        - :meth:`drop_groups` and :meth:`closed_groups`, to release group
          memory.

        .. rubric:: Notes

        This count measures logical state payload rather than OS heap RSS or
        serialized file size. Serialized MessagePack files add field names
        (measured at 0.7x to 2.5x on data-grown models), and live heap memory
        adds allocator slack and vector capacity (1.1x to 2.2x at fullest state
        on arm64). Each group also carries roughly 6 to 8 KB of fixed struct
        and allocation overhead (plus about 3 KB per extra grid instance), so
        many tiny groups occupy a larger heap multiple (5.5x for grouped
        five-feature ``ewridge`` and 27x for grouped ``seqtest`` at 20 rows
        per group). Size ``max_total_bytes`` for high-cardinality small groups
        using that fixed per-group overhead as well as ``total_bytes()``.
        """
        return int(self._native.total_bytes())

    @property
    def specs(self) -> list[dict[str, Any]]:
        """Read-only copy of the normalized spec dicts run by this bank.

        Every default field is populated, so a bank loaded from a state file
        reports its complete specs without prior knowledge. Mutating the
        returned list has no effect on the bank, and assigning to
        ``bank.specs`` raises ``AttributeError``.
        """
        return copy.deepcopy(self._specs)

    @property
    def threads(self) -> int | None:
        """Worker thread count configured for this bank.

        ``None`` indicates the process's shared bank threads
        (:class:`ModelBank`). Pickling and ``copy.deepcopy`` preserve this
        setting.
        """
        return self._native.threads

    @property
    def is_broken(self) -> bool:
        """Whether an error aborted learning midway through a chunk.

        Most refusals happen before any row is learned, leaving this property
        ``False`` and the bank unchanged. When an error occurs mid-chunk (or
        after a panic), some models hold learned rows whose outputs were never
        returned, so this property becomes ``True`` and subsequent learning,
        serving, saving, reading, or group-dropping calls raise ``ValueError``
        naming the original failure. Fix the cause and reload from your last
        saved state with :meth:`load`, or rebuild the bank from the start.
        """
        return bool(self._native.is_broken)

    def explain(self) -> str:
        """Describe when each spec predicts, knows targets, learns, and ages rows.

        Use this method to verify timing rules in your own column names and
        units before running a bank. Reads only the specs (plus inherited
        legacy window status on loaded banks) without touching data; use
        :meth:`check_lookahead` to verify causality empirically on sample rows.

        .. rubric:: Returns

        ``str``: one formatted block per spec in spec order, naming the model,
        clock, group, and each timing rule:

        - *predicted at*: the row's own clock value, using only rows learned
          strictly before it.
        - *target known at*: when the target becomes usable (the row's clock,
          ``clock + embargo``, or ``label_clock``).
        - *learned*: immediately before predicting the first positive-weight
          row at or after the known time.
        - *age*: clock elapsed from a learned row to the predicted row, each
          step capped at ``gap_cap`` (steps past ``gap_cap`` or session
          changes form clock breaks that reset lags and window operators while
          preserving fitted parameters).
        - *decay* and *window_size*: both depend solely on age; under
          ``label_clock``, rows whose target arrives at or past
          ``window_size`` age are never learned.
        - *diagnostics*, *prior_from*, and ``seqtest`` sides where configured,
          plus any ``inherited_label_window`` notice on a legacy loaded state.

        .. rubric:: Examples

        .. code-block:: python

            spec = rp.spec.ewridge("m", targets=["y"], features=["x"], clock="t",
                                   gap_cap=60.0, half_life=30.0, embargo=5.0)
            print(rp.ModelBank([spec]).explain().splitlines()[2].strip())

        .. code-block:: text

            target known at  t + 5   (embargo)

        .. rubric:: See also

        - :meth:`check_lookahead`, which tests the same timing contract on
          real rows.
        - `Time and decay
          <https://github.com/rheon-dev/rheon/blob/main/docs/explanation/time-and-decay.md>`_,
          for the complete rules of time.
        """
        from rheon._times import explain

        inherited = [
            bool(self.summary(i)["label_window_inherited"].any())
            if s.get("label_clock") is not None
            else False
            for i, s in enumerate(self._specs)
        ]
        return explain(self._specs, inherited)

    def check_lookahead(
        self,
        frame: pl.DataFrame | pl.LazyFrame,
        *,
        n: int = 20,
        seed: int | None = 0,
    ) -> pl.DataFrame:
        """Verify on sample rows that no prediction uses a target before its known time.

        Use this method on a few thousand sample rows to verify the end-to-end
        wiring of specs, groups, embargoes, ``label_clock``, and cross-spec
        dependencies. Builds a new bank starting with nothing learned, runs
        ``frame`` once as a baseline, then perturbs one row's numeric targets
        at a time across ``n`` sampled rows (``n + 1`` runs total). Confirms
        no output changes before the row's known time and no pre-target field
        changes on the perturbed row itself. Leaves ``self`` unchanged.

        .. rubric:: Parameters

        ``frame``
            Sample ``DataFrame`` or ``LazyFrame`` in the schema fed to this
            bank.
        ``n``
            Number of rows with usable numeric targets to perturb one at a
            time. Default ``20``.
        ``seed``
            Random seed forwarded to Polars' ``sample``. Default ``0``.

        .. rubric:: Returns

        ``DataFrame`` with one row per ``(spec, sampled row)``:

        ``spec``
            Spec name.
        ``row``
            Zero-based row index in ``frame`` whose target was perturbed.
        ``known_clock``
            Known time of that row's target, as written by ``emit_clocks``.
        ``first_moved_clock``
            Clock of the earliest other row whose output changed, or null if
            none changed.
        ``ok``
            ``True`` when no output changed before ``known_clock`` and no
            pre-target field changed on the perturbed row. On unclocked specs,
            ordering follows ``frame`` row order across all rows.

        .. rubric:: Examples

        .. code-block:: python

            spec = rp.spec.ewridge("m", targets=["y"], features=["x"], clock="t",
                                   gap_cap=60.0, half_life=30.0, embargo=5.0)
            rows = pl.DataFrame({"t": [float(i) for i in range(200)],
                                 "x": [float(i % 7) for i in range(200)],
                                 "y": [float(i % 5) for i in range(200)]})
            print(rp.ModelBank([spec]).check_lookahead(rows, n=5)["ok"].all())

        .. code-block:: text

            True

        .. rubric:: See also

        - :meth:`explain`, which summarizes each spec's timing rules without
          running data.

        .. rubric:: Notes

        Each numeric target column is perturbed by adding ``1 + |y|``. Formula
        targets derive from later rows automatically and are omitted from the
        returned table. This check verifies the declared timing contract, not
        whether a precomputed column already hides future data: build forward
        targets as formula targets or check ``known_clock - scored_clock``
        against the target horizon.
        """
        from rheon._times import check_lookahead

        return check_lookahead(self._specs, frame, n=n, seed=seed, threads=self.threads)

    def __repr__(self) -> str:
        names = ", ".join(repr(s["name"]) for s in self._specs)
        n_groups = max(self._native.group_counts(), default=0)
        return f"ModelBank([{names}], groups={n_groups}, rows_fed={self.rows_fed})"

    @property
    def rows_fed(self) -> int:
        """Total rows fed to the bank across all chunks and groups.

        Each row counts once regardless of spec count, including skipped rows
        and rows belonging to groups later removed with :meth:`drop_groups` or
        closed under ``group_close``. Calling ``bank.rows_fed()`` raises
        ``TypeError`` because it is a property.
        """
        return _CalledInt(self._native.rows_fed())

    rows_seen = renamed_method("ModelBank", "rows_seen", "rows_fed", read_as="bank.rows_fed")

    def groups(
        self,
        spec: str | int | None = None,
        *,
        at: float | int | datetime.datetime | datetime.date | datetime.timedelta | None = None,
    ) -> pl.DataFrame:
        """Return every live group in the bank with its row count, last clock, and readiness.

        Use this method to inspect groups in a live or loaded bank, locate
        inactive groups to free with :meth:`drop_groups`, and find the groups
        that are ready to serve. For groups closed automatically under
        ``group_close``, use :meth:`closed_groups`.

        .. rubric:: Parameters

        ``spec``
            Spec name or integer index. Default ``None`` includes every spec.
        ``at``
            The clock to read ``ready`` and ``age`` at, of the type of the
            spec's clock column: a number, an integer, a ``datetime``
            (timezone-aware only where the column has a time zone), a ``date``
            or a ``timedelta``. Given, the frame gains ``ready`` and ``age``.
            Default ``None`` reads no clock and adds neither. A spec with no
            clock column has no ``at``: it is read at its next row.

        .. rubric:: Returns

        ``DataFrame`` with one row per ``(spec, group)`` in spec order and
        sorted group-key order (numeric for integer keys, lexicographic
        otherwise, null group first):

        ``spec``, ``group``
            Spec name and stringified group key (``""`` for ungrouped specs,
            null for null keys, UTC wall time for timezone-aware ``Datetime``
            keys).
        ``rows_fed``
            Total rows routed to that group, including skipped rows.
        ``clock_last``
            Most recent clock value in the clock column's exact dtype
            (``Datetime``, ``Date``, ``Duration``, integer width, or
            ``Float64``), null before the first row or on unclocked specs.
            It is the clock the group's next row is measured from, which
            :meth:`drain_to` moves.
        ``ready``
            With ``at`` only. ``Boolean``: whether a row of the group at clock ``at`` would be
            predicted by every gate that reads no feature (``min_weight``,
            ``min_settled_frac`` and a model's own waits), read from the weight
            the group holds. It is the ``withheld_reason`` that a row of weight 0
            at ``at`` would carry, and it is not decayed to ``at``: the next row's
            gate reads the stored weight whatever its clock. See
            :meth:`last_row` for what it judges and what it leaves to
            :meth:`predict`.
        ``age``
            With ``at`` only. ``at`` less the clock of the group's last row,
            which :meth:`drain_to` does not move (a drain is no row of the
            group): ``Float64`` for a number clock, ``Int64`` for an integer
            one, a ``Duration`` for ``Date``, ``Datetime`` and ``Duration``
            clocks. Null on a spec with no clock column and for a group with
            no last row.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        :class:`~rheon.WrongTypeError`
            ``at`` is of another type than a selected spec's clock column, or
            a ``datetime`` of the wrong time-zone kind.
        ``ValueError``
            ``spec=None`` and specs in the bank use incompatible clock dtypes,
            or ``at`` is not finite, overflows 64-bit nanoseconds, or is given
            where no selected spec reads a clock column.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge(
                "ridge", targets=["y"], features=["x0"], group="stock_id",
                clock="ts", gap_cap="5m", half_life="1h",
            )
            bank = rp.ModelBank([spec])
            bank.fit_predict(df)
            print(bank.groups())
            # the groups with no row in the last 2 minutes of the stream
            cutoff = pl.lit(df["ts"].max()) - pl.duration(minutes=2)
            quiet = bank.groups().filter(pl.col("clock_last") < cutoff)
            print(bank.drop_groups(quiet["group"]))

        .. code-block:: text

            shape: (4, 4)
            ┌───────┬───────┬──────────┬─────────────────────┐
            │ spec  ┆ group ┆ rows_fed ┆ clock_last          │
            │ ---   ┆ ---   ┆ ---      ┆ ---                 │
            │ str   ┆ str   ┆ i64      ┆ datetime[μs]        │
            ╞═══════╪═══════╪══════════╪═════════════════════╡
            │ ridge ┆ b0    ┆ 100      ┆ 2024-01-02 16:06:00 │
            │ ridge ┆ b1    ┆ 100      ┆ 2024-01-02 16:07:00 │
            │ ridge ┆ b2    ┆ 100      ┆ 2024-01-02 16:08:00 │
            │ ridge ┆ b3    ┆ 100      ┆ 2024-01-02 16:09:00 │
            └───────┴───────┴──────────┴─────────────────────┘
            1

        Read at the stream's newest clock, ``age`` is how long each group has
        been quiet, and ``ready`` is whether a row now would be predicted:

        .. code-block:: python

            now = df["ts"].max()
            print(bank.groups(at=now).select("group", "age", "ready"))

        .. rubric:: See also

        - :meth:`drop_groups`, to remove inactive groups.
        - :meth:`summary`, for detailed per-group row counts and readiness.
        - :meth:`closed_groups`, for groups ended by ``group_close``.
        - :meth:`last_row`, for each group's last output beside ``ready`` and ``age``.
        """
        who = "ModelBank.groups"
        names = self._native.spec_names()
        picked = range(len(names)) if spec is None else [self._spec_index(spec, who)]
        kind, f64_val, i64_val = None, 0.0, 0
        if at is not None:
            kind, f64_val, i64_val = _to_drain_clock(
                at, self._native.clock_dtypes(), names, None if spec is None else picked[0],
                who=who, arg="at",
            )  # fmt: skip
        return self._native.groups(list(picked), kind, f64_val, i64_val)

    def drop_groups(
        self,
        keys: str | Iterable[str | None] | None = None,
        spec: str | int | None = None,
        *,
        before: float | int | datetime.datetime | datetime.date | datetime.timedelta | None = None,
    ) -> int:
        """Remove live model state for the given group keys, or for every group
        a clock has left behind.

        Use this method to reclaim memory from inactive groups found via
        :meth:`groups`. Name the groups with ``keys``, or let ``before=`` pick
        them in one call, which is a chunk loop's sweep of the groups that
        have gone quiet. To close and free groups automatically as they end,
        configure ``group_close`` on the spec instead.

        .. rubric:: Parameters

        ``keys``
            One group key string or an iterable of group key strings (use
            ``[None]`` to drop the null group), matching the ``group`` column
            of :meth:`groups`. Absent keys are ignored silently. Give ``keys``
            or ``before``, not both.
        ``spec``
            Spec name or integer index to drop from. Default ``None`` drops
            from every spec (with ``before``, from every spec that reads a
            clock column).
        ``before``
            A clock value of the type of the spec's clock column: a number, an
            integer, a ``datetime`` (timezone-aware only where the column has a
            time zone), a ``date`` or a ``timedelta``. Drops, spec by spec,
            every group whose last row is before it, as
            ``drop_groups(keys, spec=s)`` drops the keys of those groups from
            spec ``s``. A group whose last row is exactly at ``before`` is
            kept. A row of weight 0 moves the clock nowhere, so such a row
            does not keep a group alive; a row with a missing feature does.
            :meth:`drain_to` moves the clock the next row is measured from
            (``clock_last`` in :meth:`groups`), but a drain is no row of the
            group, so it keeps no group alive: a loop that drains each cycle
            and then sweeps drops the groups quiet for longer than its
            cut-off. A group with no row yet, because every row routed to it
            had weight 0, has no clock to be before ``before`` and is kept;
            ``keys`` removes it. A temporal clock is
            compared in the integer nanoseconds the stream keeps, so two
            stamps a nanosecond apart are told apart.

            Without ``spec``, a spec with no clock column has nothing to
            compare and is left as it is. With ``spec`` naming one, or in a bank
            where no spec reads a clock column, the call is refused: drop such
            groups by ``keys``.

        .. rubric:: Returns

        ``int``: number of ``(spec, group)`` models removed. Any dropped group
        seen again later starts with nothing learned; :attr:`rows_fed` still
        includes previously fed rows.

        .. rubric:: Raises

        ``TypeError``
            Neither ``keys`` nor ``before`` is given, both are, or ``keys`` is
            not a string or iterable of strings/``None``.
        :class:`~rheon.WrongTypeError`
            ``before`` is of another type than a selected spec's clock column,
            or a ``datetime`` of the wrong time-zone kind.
        ``ValueError``
            ``before`` is not finite or overflows 64-bit nanoseconds, ``spec``
            has no clock column, no spec reads a clock column, or the bank is
            broken. A refusal leaves every group in place.
        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge(
                "ridge", targets=["y"], features=["x0"], group="stock_id", half_life=50.0
            )
            bank = rp.ModelBank([spec])
            bank.fit_predict(df)
            print(bank.drop_groups(["b0", "b9"]))   # b9 was never seen, so one model is dropped

        .. code-block:: text

            1

        A loop that keeps a group for ten minutes after its last row:

        .. code-block:: python

            import datetime

            spec = rp.spec.ewridge(
                "ridge", targets=["y"], features=["x0"], group="stock_id",
                clock="ts", gap_cap="5m", half_life="1h",
            )
            bank = rp.ModelBank([spec])
            bank.fit_predict(df)
            cutoff = df["ts"].max() - datetime.timedelta(minutes=10)
            print(bank.drop_groups(before=cutoff))

        .. code-block:: text

            0

        .. rubric:: See also

        - :meth:`groups`, to list live groups and their last clock values.
        - :meth:`total_bytes`, to verify reclaimed memory.
        """
        who = "ModelBank.drop_groups"
        index = None if spec is None else self._spec_index(spec, who)
        if before is not None:
            if keys is not None:
                msg = (
                    f"{who}: keys and before both name the groups to drop, so give one. Pass "
                    "keys for the groups by name, or before for the groups whose last clock is "
                    "before it."
                )
                raise TypeError(msg)
            meta = self._native.clock_dtypes()
            names = self._native.spec_names()
            kind, f64_val, i64_val = _to_drain_clock(
                before, meta, names, index, who=f"{who}(before=)", arg="before"
            )
            return self._native.drop_groups_before(kind, f64_val, i64_val, index)
        # A string alone is one key, not its characters: a group key is a
        # string, and Polars reads a lone name where it takes a list the same way.
        if keys is None or not isinstance(keys, (str, Iterable)):
            # `None` alone is how every reader names the null group, but here
            # it would be read as no keys at all (review fable2, Y4).
            msg = (
                f"{who}: keys must be a list of group keys, or one key as a string, but it is "
                f"{keys!r}. Pass a list of keys, as groups() writes them; to drop the null "
                "group, pass [None]. To drop the groups whose last clock is before a clock "
                "value, pass before=."
            )
            raise TypeError(msg)
        listed: list[str | None] = [keys] if isinstance(keys, str) else list(keys)
        for key in listed:
            if key is not None and not isinstance(key, str):
                msg = (
                    f"{who}: each key must be a string, or None for the null group, but one "
                    f"is {key!r}, of type {type(key).__name__}. Pass the keys as groups() "
                    "writes them in its group column."
                )
                raise TypeError(msg)
        return self._native.drop_groups(listed, index)

    def drain_to(
        self,
        clock: float | int | datetime.datetime | datetime.date | datetime.timedelta,
        *,
        spec: str | int | None = None,
        group: str | Iterable[str | None] | None = None,
    ) -> int:
        """Advance the clock to ``clock`` and learn all matured held rows.

        Use this method at stream end or before saving state when ``embargo``
        or ``label_clock`` still holds rows whose targets have matured,
        without feeding a synthetic row. Validation and memory-cap checks run
        before mutating any group, so a refusal leaves the bank unchanged.

        .. rubric:: Parameters

        ``clock``
            Target clock value matching the clock column's type (number,
            ``date``, ``datetime``, ``timedelta``, or non-negative integer row
            index for unclocked specs). Must be at or after each selected
            group's last clock.
        ``spec``
            Spec name or integer index. Default ``None`` drains every spec.
        ``group``
            Group key or iterable of keys (``[None]`` for the null group).
            Default ``None`` drains every group.

        .. rubric:: Returns

        ``int``: count of held rows released and learned across the selected
        specs and groups. :attr:`rows_fed` is unchanged and no new row is
        buffered.

        .. rubric:: Raises

        :class:`~rheon.WrongTypeError`
            ``clock`` type or timezone disagrees with a selected spec's clock.
        ``ValueError``
            ``clock`` is non-finite, steps back before a group's last clock,
            overflows 64-bit clock bounds, mixes integer and float clocks
            across specs without ``spec=``, or would exceed a state cap.
        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.

        .. rubric:: Examples

        .. code-block:: python

            import polars as pl
            from rheon import polars as rp

            spec = rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x"],
                clock="t",
                gap_cap=100.0,
                half_life=10.0,
                embargo=3.0,
            )
            bank = rp.ModelBank([spec])
            df = pl.DataFrame(
                {"t": [0.0, 1.0, 2.0, 3.0], "x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0]}
            )
            bank.fit_predict(df)
            released = bank.drain_to(6.0)
            print(released)

        .. code-block:: text

            3

        .. rubric:: See also

        - :meth:`groups`, to read each group's current clock value.
        - :meth:`predict`, to serve predictions from the drained state.
        """
        who = "ModelBank.drain_to"
        index = None if spec is None else self._spec_index(spec, who)
        keys = _group_keys(group, who)
        meta = self._native.clock_dtypes()
        names = self._native.spec_names()
        kind, f64_val, i64_val = _to_drain_clock(clock, meta, names, index)
        released = self._native.drain_to(kind, f64_val, i64_val, index, keys)
        self._warn_notices()
        return released

    @overload
    def skip_learned(self, frame: pl.DataFrame, *, clock_runs_on: bool = False) -> pl.DataFrame: ...

    @overload
    def skip_learned(self, frame: pl.LazyFrame, *, clock_runs_on: bool = False) -> pl.LazyFrame: ...

    def skip_learned(
        self, frame: pl.DataFrame | pl.LazyFrame, *, clock_runs_on: bool = False
    ) -> pl.DataFrame | pl.LazyFrame:
        """Filter a frame or query down to rows not yet learned by this bank.

        Use this method when resuming a saved bank on input that overlaps
        previously learned rows so :meth:`fit_predict` does not refuse the
        overlap as a step back. Unclocked banks have no clock position to
        compare against, so slice unclocked inputs manually past the last
        learned row.

        Because filtering compares each row against each group's last clock,
        it is safe only when a group's clock never steps back. If any clocked
        spec sets ``session`` or ``restart_after_step_back``, pass
        ``clock_runs_on=True`` to assert that the clock stays monotone across
        sessions; otherwise filter on an external monotonic key before the
        bank.

        .. rubric:: Parameters

        ``frame``
            Input ``DataFrame`` or ``LazyFrame`` containing every clocked
            spec's clock, group, and weight columns.
        ``clock_runs_on``
            Set ``True`` to confirm each group's clock never resets across
            sessions or step backs. Required when any clocked spec sets
            ``session`` or ``restart_after_step_back``. Default ``False``.

        .. rubric:: Returns

        Filtered ``DataFrame`` or ``LazyFrame`` (matching ``frame``'s type) in
        original row order. Drops rows strictly before any clocked spec's
        group clock and rows of groups already closed under
        ``group_close="monotone"``. Keeps rows strictly after a group's last
        clock, rows of unseen groups, null-clock rows (left for
        :meth:`fit_predict` to refuse), and zero-weight rows tied at the last
        clock unless another spec learns them with positive weight.

        .. rubric:: Raises

        ``ValueError``
            No spec uses a clock, or a clocked spec sets ``session`` or
            ``restart_after_step_back`` while ``clock_runs_on`` is ``False``.
        :class:`~rheon.WrongTypeError`
            A clock column has an unsupported or mismatched dtype (temporal vs.
            numeric).
        :class:`~rheon.ColumnNotFoundError`
            A required clock or group column is missing from ``frame``.
        ``TypeError``
            ``frame`` is neither a ``DataFrame`` nor a ``LazyFrame``, or
            ``clock_runs_on`` is not a ``bool``.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge(
                "m", targets=["y"], features=["x0"], clock="t", half_life=50.0, gap_cap=10.0
            )
            saved = rp.ModelBank([spec])
            saved.fit_predict(df.head(300))   # the stream as far as the save
            saved.save("bank.state")

            bank = rp.ModelBank.load("bank.state")
            rerun = df                        # the whole day again: its first 300 rows overlap
            out = bank.fit_predict(bank.skip_learned(rerun))
            print(f"{out.height} rows learned, from t = {out['t'][0]}")

        .. code-block:: text

            100 rows learned, from t = 300.0

        .. rubric:: See also

        - :meth:`load`, to restore the saved bank.
        - `Resume from a saved state
          <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/resume-from-a-saved-state.md#resume-on-input-that-overlaps-the-state>`_.

        .. rubric:: Notes

        Temporal clocks compare instants in integer nanoseconds regardless of
        unit or time zone, integer clocks compare exact integers, and float
        clocks compare doubles. Because positive-weight rows tied at the last
        clock count as learned, saving between two tied timestamps drops later
        rows with that timestamp. Any kept row is fed to every spec in the
        bank.
        """
        if not isinstance(frame, (pl.DataFrame, pl.LazyFrame)):
            msg = (
                "ModelBank.skip_learned: frame must be a DataFrame or a LazyFrame, but its type "
                f"is {type(frame).__name__}. Pass the input you would pass to fit_predict."
            )
            raise TypeError(msg)
        if not isinstance(clock_runs_on, bool):
            msg = (
                "ModelBank.skip_learned: clock_runs_on must be a bool, but its type is "
                f"{type(clock_runs_on).__name__}. Pass True only if, within each group, the "
                "clock never goes back."
            )
            raise TypeError(msg)
        if not clock_runs_on:
            _refuse_a_clock_that_may_start_again(self.specs)
        schema = frame.lazy().collect_schema()
        _refuse_a_flag_without_order(self.specs)
        # Each spec's verdict on a row, gathered over the specs that read a clock.
        verdicts: list[_Verdict] = []
        for spec, groups, mark, floor, flagged in zip(
            self.specs,
            self._native.last_clocks(),
            self._native.group_marks(),
            self._native.close_floors(),
            self._native.close_flagged(),
            strict=True,
        ):
            clock = spec.get("clock")
            if clock is None:
                continue
            # A group a flag closed at the newest clock learned its rows
            # there, and is gone from the bank: it stands at that clock.
            if floor is not None and flagged:
                held = {key for key, *_ in groups}
                groups = groups + [(key, *floor) for key in flagged if key not in held]
            verdicts.append(
                _unlearned(
                    spec["name"],
                    clock,
                    spec.get("group"),
                    spec.get("weight"),
                    groups,
                    schema,
                    mark,
                    floor,
                )
            )
        keep: pl.Expr | None = None
        if verdicts:
            before = pl.any_horizontal(*(v.before for v in verdicts))
            new = pl.any_horizontal(*(v.new for v in verdicts))
            tied_at_zero = pl.any_horizontal(*(v.tied_at_zero for v in verdicts))
            tied = pl.any_horizontal(*(v.tied for v in verdicts))
            keep = ~before & (new | (tied_at_zero & ~tied))
        if keep is None:
            msg = (
                "ModelBank.skip_learned: no spec reads a clock, so the bank has no place on a "
                "clock to resume from. Without a clock the bank resumes at the next row. Pass "
                "the bank only the rows after the last one it learned."
            )
            raise ValueError(msg)
        return frame.filter(keep)

    def _spec_index(self, spec: str | int, who: str = "ModelBank") -> int:
        """A spec's position from its name or index: ``KeyError`` for a name
        the bank has not got, ``IndexError`` for a position it has not got."""
        names = self._native.spec_names()
        # Any whole number is an index, numpy's integers included (task 352);
        # a bool is not one, and is looked up as a name.
        at: int | None = None
        if isinstance(spec, numbers.Integral) and not isinstance(spec, bool):
            at = operator.index(spec)
        if at is not None:
            if not -len(names) <= at < len(names):
                msg = (
                    f"{who}: spec index {at} is out of range, since the bank has {len(names)} "
                    f"specs. Pass an index from {-len(names)} to {len(names) - 1}, or a spec's "
                    "name."
                )
                raise IndexError(msg)
            return at % len(names)
        if spec not in names:
            msg = (
                f"{who}: the bank has no spec named {spec!r}, only {names}. Pass one of those "
                "names, or an index."
            )
            raise KeyError(msg)
        return names.index(spec)

    def fit_predict(self, df: pl.DataFrame) -> pl.DataFrame:
        """Predict and learn a chunk in memory, returning it with each spec's output column.

        Use this method for an in-memory ``DataFrame`` when you want the
        output back in one frame. For streams larger than memory, use
        ``lf.rheon.fit_predict`` or :meth:`fit_predict_batches`; to learn
        without keeping output rows, use :meth:`fit`; to serve without
        learning, use :meth:`predict`.

        .. rubric:: Parameters

        ``df``
            Next chunk of the stream as a ``DataFrame`` containing every
            column referenced by the bank's specs (targets, features, clock,
            session, weight, group, ``label_clock``, and formula-target
            inputs). Within each group and session, clocked rows must stay in
            non-decreasing clock order unless ``restart_after_step_back`` or
            ``on_step_back="skip"`` handles step backs.

        .. rubric:: Returns

        ``DataFrame`` equal to ``df`` with one output column appended per spec
        (named after the spec), holding a record of named fields per row.
        Regressions write ``pred_<t>``, ``resid_<t>``, ``weight_sum``,
        ``settled_frac``, ``withheld_reason``, ``coef``, and any enabled
        diagnostic fields. Across a half-life grid, per-instance fields carry
        their instance suffix such as ``@h100`` (an instance is the sub-model
        fitting one half-life); cross-instance selectors and ``emit_clocks``
        carry none. Across ``ridge``, ``feature_sets``, or ``penalties``
        grids, each slot's fields carry the slot suffix such as
        ``pred_y__r0.1``. Every prediction is out-of-sample (computed before
        learning the row); ``coef``, ``support_coef``, and standard errors
        reflect the fit after learning. See :attr:`output_fields` and
        `docs/OUTPUTS.md
        <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md>`_.

        .. rubric:: Raises

        ``TypeError``
            ``df`` is not a ``DataFrame``.
        :class:`~rheon.ColumnNotFoundError`
            A column required by a spec is missing from ``df``.
        :class:`~rheon.WrongTypeError`
            A column has an unsupported dtype (``UInt128``, non-numeric
            feature/target/weight, unsupported clock or ``label_clock`` type,
            nested group/session/``label`` column, or invalid
            ``group_close="monotone"`` key type).
        ``ValueError``
            A column value, clock step, or cap is refused: ``UInt64`` clock
            overflow, clock or key dtype change across chunks, mismatched
            clock-parameter units, null or non-finite clock, negative weight,
            spec name colliding with an input column, unhandled step back,
            out-of-order monotone group key, ``label_clock`` earlier than
            clock, ``max_held_rows`` or ``window_budget`` or
            ``max_total_bytes`` overrun, formula-target ``embargo`` shorter
            than look-ahead ``window_size``, model-specific value refusal,
            broken bank state, or invalid ``RHEON_MAX_THREADS``.
        ``RuntimeError``
            The bank is currently in use on another thread.
        :class:`~rheon.ReadinessWarning`
            Warning emitted on first occurrence of readiness, horizon, cap, or
            dropped-row conditions (:class:`~rheon.ReadinessWarning`).

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge(
                "ridge", targets=["y"], features=["x0", "x1"], half_life=100.0, ridge=[1e-6, 0.1]
            )
            bank = rp.ModelBank([spec])
            out = bank.fit_predict(df)                         # df, with the column "ridge" added
            pred = out["ridge"].struct.field("pred_y__r0.1")   # the slot with ridge 0.1
            first = pred.is_not_null().arg_true()[0]           # the first row after its warm-up
            print(f"{pred.count()} of {out.height} rows predicted, the first at row {first}")

        .. code-block:: text

            393 of 400 rows predicted, the first at row 7

        .. rubric:: See also

        - :func:`rheon.polars.fit_predict`, to run inside a Polars query.
        - :meth:`fit_predict_batches`, to stream chunks from a query or
          iterator.
        - :meth:`fit`, to learn without keeping output rows.
        - :meth:`predict`, to serve without learning.
        - `Why every prediction is out-of-sample
          <https://github.com/rheon-dev/rheon/blob/main/docs/explanation/out-of-sample.md>`_.

        .. rubric:: Notes

        Predictions and state are identical to the bit regardless of chunk
        boundaries; only default ``coef`` emission rows (each group's last row
        per chunk) depend on chunking unless ``coef_every`` or
        ``max_rows_between_coefs`` is set.

        Clock steps, monotone group keys, and hard-window snapshot schedules
        are validated across the whole chunk before any row is learned, so
        refusals leave the bank intact. Two ``window_budget`` overruns can
        surface only mid-chunk (under ``drift_action="reset"`` or growing
        snapshots); those mark :attr:`is_broken` ``True`` so you must reload
        from :meth:`load`.

        Because the call releases the GIL without polling Ctrl-C mid-chunk,
        ``KeyboardInterrupt`` triggers only after the whole frame finishes.
        Stream large inputs in chunks via :meth:`fit_predict_batches` or
        ``lf.rheon.fit_predict`` when interactive cancellation is needed.
        """
        return self._fit_predict_from(df, 0)

    def _fit_predict_from(
        self, df: pl.DataFrame, row_base: int, learn_only: bool = False, what: str = "fit_predict"
    ) -> pl.DataFrame:
        """:meth:`fit_predict` for rows ``row_base..`` of a longer input: an error
        names the input's row, not the chunk's. The chunked surfaces pass the rows
        they have fed before the chunk; ``learn_only`` is :meth:`fit`'s run, which
        keeps no prediction. ``what`` is the public method the caller used, for a
        chunk that is not a frame (review round 4, SF11: it named
        ``fit_predict`` under :meth:`fit_predict_batches` and :meth:`fit`)."""
        self._check_frame(df, what)
        outs = self._native.fit_predict(df, row_base, learn_only)
        self._warn_notices()
        return _with_outputs(df, outs)

    def _warn_notices(self) -> None:
        """Raise each readiness notice the last chunk left as a
        :class:`rheon.ReadinessWarning`, once per (spec, group), or
        per session span under ``group_close="session"``, which it names: a
        coefficient the ridge determined more than the data did, or a
        ``max_error_inflation`` the stream has settled below
        (docs/WARMUP-AND-CONVERGENCE.md §3)."""
        notices = self._native.take_notices()
        if not notices:
            return
        from rheon._warnings import ReadinessWarning, _user_stacklevel

        for notice in notices:
            warnings.warn(ReadinessWarning(notice), stacklevel=_user_stacklevel())

    def predict(self, df: pl.DataFrame) -> pl.DataFrame:
        """Serve predictions for a frame from the current state without learning.

        Use this method for online serving after loading or fitting a bank:
        state never changes, row order does not affect results, and multiple
        threads may call ``predict`` concurrently. Feed the same rows to
        :meth:`fit_predict` later once targets arrive. For a lazy query, use
        ``lf.rheon.predict`` (:func:`rheon.polars.predict`).

        .. rubric:: Parameters

        ``df``
            ``DataFrame`` of rows to serve, containing each spec's feature,
            clock, and group columns. Target columns are optional (providing
            ``resid`` and ``zscore`` when present, null when omitted); session
            columns are optional (applied for ``session_gap`` and
            ``group_close="session"``); weight columns are ignored.

        .. rubric:: Returns

        ``DataFrame`` equal to ``df`` with each spec's output column appended,
        computed from the frozen state:

        .. list-table::
           :header-rows: 1
           :widths: 40 60

           * - field or row
             - behavior under ``predict``
           * - ``weight_sum``, ``penalty_selected_<t>``, ``sigma``, residual
               quantiles, autocorrelation, and streaming metrics
             - frozen at the bank's current values
           * - ``coef``
             - emitted on each group's last non-skipped row; ``coef_every``
               and ``max_rows_between_coefs`` are ignored
           * - ``drift``
             - never fires
           * - unseen group or skipped row (null feature)
             - all-null output record
           * - new session under ``group_close="session"`` or
               ``session_gap="reset"``
             - predicted from an empty reset state (null prediction,
               ``weight_sum=0``)
           * - clock earlier than the group's last learned clock
             - served from the current state without refusing or resetting

        .. rubric:: Raises

        The same column and dtype errors as :meth:`fit_predict`, except missing
        target columns, step backs, negative weights, and learning memory caps
        are not refused, and ``RuntimeError`` fires only when a learning call
        is concurrently in flight.

        .. rubric:: Examples

        This code reads ``df`` and ``today`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit_predict(df)                        # learn df's rows
            served = bank.predict(today.drop("y"))      # the next rows, their targets not yet known
            pred = served["ridge"].struct.field("pred_y")
            print(f"{pred.count()} of {served.height} rows predicted, {bank.rows_fed} rows learned")

        .. code-block:: text

            400 of 400 rows predicted, 400 rows learned

        .. rubric:: See also

        - :meth:`fit_predict`, to predict and learn.
        - :meth:`predict_arrow`, to export predictions via Arrow PyCapsule.
        - :func:`rheon.polars.predict`, to serve over a lazy query.

        .. rubric:: Notes

        ``holt`` extrapolates across elapsed clock distance from the last
        learned row (capped at ``gap_cap``), and ``kalman`` with
        ``revert_half_life`` reverts coefficients across that same distance.
        Under ``embargo`` or ``label_clock``, ``predict`` releases no held
        rows; call :meth:`drain_to` first if matured held rows should be
        learned before serving.
        """
        return self._predict_from(df, 0)

    def _predict_from(self, df: pl.DataFrame, row_base: int) -> pl.DataFrame:
        """:meth:`predict` for rows ``row_base..`` of a longer input, as
        :meth:`_fit_predict_from` is to :meth:`fit_predict`."""
        self._check_frame(df, "predict")
        outs = self._native.predict(df, row_base)
        return _with_outputs(df, outs)

    def fit_predict_arrow(self, df: pl.DataFrame) -> list[ArrowStruct]:
        """Predict and learn a chunk, returning each spec's output as an Arrow array.

        Use this method to hand outputs to non-Polars consumers through the
        public Arrow PyCapsule interface (``__arrow_c_array__``). To append
        output columns directly to ``df``, use :meth:`fit_predict`.

        .. warning::
            The Arrow export interface (this method, :meth:`predict_arrow`,
            and :class:`~rheon.ArrowStruct`) is **unstable** and may change in
            any release without constituting a breaking change. Under
            ``RHEON_WARN_UNSTABLE=1``, each call issues
            :class:`~rheon.UnstableWarning`.

        .. rubric:: Parameters

        ``df``
            Input Polars ``DataFrame``, identical to :meth:`fit_predict`.

        .. rubric:: Returns

        List of :class:`~rheon.ArrowStruct` objects in spec order, matching
        :meth:`fit_predict` value for value and named after each spec. Consume
        each struct once via ``pl.Series(s)``, ``pyarrow.array(s)``, or
        ``pyarrow.table``; for DuckDB, pass ``pl.Series(s)``.

        .. rubric:: Raises

        All exceptions raised by :meth:`fit_predict` for the same input.

        :class:`~rheon.UnstableWarning`
            Warning emitted when ``RHEON_WARN_UNSTABLE=1``.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            structs = bank.fit_predict_arrow(df)            # one per spec, as Arrow
            out = df.with_columns([pl.Series(s) for s in structs])
            print(out["ridge"].struct.field("pred_y").count())

        .. code-block:: text

            392

        .. rubric:: See also

        - :meth:`fit_predict`, to return a Polars ``DataFrame``.
        - :meth:`predict_arrow`, to serve predictions as Arrow without
          learning.

        .. rubric:: Notes

        Each :class:`~rheon.ArrowStruct` transfers ownership of its Arrow
        buffers on first export via ``__arrow_c_array__``, so a second read
        raises ``ValueError``.
        """
        warn_unstable("ModelBank.fit_predict_arrow and the ArrowStruct it returns")
        self._check_frame(df, "fit_predict_arrow")
        out = self._native.fit_predict_arrow(df)
        self._warn_notices()
        return out

    def predict_arrow(self, df: pl.DataFrame) -> list[ArrowStruct]:
        """Serve predictions without learning, returning each spec's output as an Arrow array.

        Use this method to serve a bank to non-Polars consumers over Arrow
        PyCapsule without mutating state. For a Polars ``DataFrame``, use
        :meth:`predict`.

        .. warning::
            The Arrow export interface (:meth:`fit_predict_arrow`, this
            method, and :class:`~rheon.ArrowStruct`) is **unstable** and may
            change in any release without constituting a breaking change.
            Under ``RHEON_WARN_UNSTABLE=1``, each call issues
            :class:`~rheon.UnstableWarning`.

        .. rubric:: Parameters

        ``df``
            Input Polars ``DataFrame``, identical to :meth:`predict`.

        .. rubric:: Returns

        List of single-use :class:`~rheon.ArrowStruct` objects in spec order,
        matching :meth:`predict` value for value.

        .. rubric:: Raises

        All exceptions raised by :meth:`predict` for the same input.

        :class:`~rheon.UnstableWarning`
            Warning emitted when ``RHEON_WARN_UNSTABLE=1``.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit_predict(df.head(300))
            structs = bank.predict_arrow(df.tail(100))      # the bank is not changed
            served = df.tail(100).with_columns([pl.Series(s) for s in structs])
            print(served["ridge"].struct.field("pred_y").count(), bank.rows_fed)

        .. code-block:: text

            100 300

        .. rubric:: See also

        - :meth:`predict`, to return a Polars ``DataFrame``.
        - :meth:`fit_predict_arrow`, to predict and learn as Arrow.
        """
        warn_unstable("ModelBank.predict_arrow and the ArrowStruct it returns")
        self._check_frame(df, "predict_arrow")
        return self._native.predict_arrow(df)

    def _clocks(self) -> set[str | None]:
        """The clock columns this bank's specs read."""
        return {s.get("clock") for s in self._specs}

    def _check_frame(self, df: object, what: str) -> None:
        if isinstance(df, pl.DataFrame):
            _refuse_nul_names(df.columns, f"ModelBank.{what}")
            # `dtypes` is a list; `schema` builds a Schema object. Only a
            # frame that holds a UInt128 column needs the names.
            if any(d == pl.UInt128 for d in df.dtypes):
                _refuse_uint128(df.schema, f"ModelBank.{what}", self._clocks())
            return
        # A LazyFrame is the common slip, and the attribute error it used to
        # produce named an internal method.
        if isinstance(df, pl.LazyFrame):
            who = f"ModelBank.{what}"
            msg = f"{who}: it takes a frame, but it was given a query (a LazyFrame). "
            if what == "fit_predict":
                msg += (
                    "Pass the query's result as a DataFrame, or pass the query to "
                    "fit_predict_batches(lf), which reads it in chunks."
                )
            else:
                msg += "Pass the query's result as a DataFrame."
        else:
            who = f"ModelBank.{what}"
            msg = (
                f"{who}: it takes a Polars DataFrame, but it was given an object of type "
                f"{type(df).__name__}. Pass a DataFrame."
            )
        raise TypeError(msg)

    @_renamed_keywords
    def fit_predict_batches(
        self,
        batches: pl.LazyFrame | pl.DataFrame | Iterable[pl.DataFrame],
        *,
        closed_groups: str | os.PathLike[str] | None = None,
        chunk_size: int | None = None,
    ) -> Iterator[pl.DataFrame]:
        """Stream a query, frame, or chunk iterator through the bank, yielding output chunks.

        Use this method for streams larger than memory when you want output
        one chunk at a time while keeping the live bank. For a single
        in-memory frame use :meth:`fit_predict`; to discard outputs and keep
        only state use :meth:`fit`; to compose inside a Polars query use
        ``lf.rheon.fit_predict`` (:func:`rheon.polars.fit_predict`).

        .. rubric:: Parameters

        ``batches``
            Input stream: a ``LazyFrame`` (read ``chunk_size`` rows at a
            time), a ``DataFrame`` (sliced by ``chunk_size`` when set), or an
            iterable of ``DataFrame`` chunks.
        ``closed_groups``
            Optional output path for closed-group rows (requires a spec with
            ``group_close``; format inferred from extension). Default ``None``
            keeps closed rows in the bank for :meth:`closed_groups`.
        ``chunk_size``
            Rows per chunk for a query or frame. Default ``None`` reads
            queries in 100,000-row chunks and feeds a ``DataFrame`` whole;
            does not re-slice an iterable of frames.

        .. rubric:: Returns

        Generator yielding one ``DataFrame`` per chunk with each spec's output
        column appended, matching :meth:`fit_predict`.

        .. rubric:: Raises

        Eagerly when called:

        :class:`~rheon.WrongTypeError`
            ``chunk_size`` is not an integer.
        ``TypeError``
            ``closed_groups`` is not a path, or ``batches`` is not a query,
            frame, or iterable of frames.
        ``ValueError``
            ``chunk_size < 1``, unknown ``closed_groups`` extension, no spec
            uses ``group_close``, or CSV requested with nested list columns.
        ``FileNotFoundError``
            Parent directory of ``closed_groups`` does not exist.
        :class:`~rheon.polars.OrderNotGuaranteedWarning`
            Warning when a query contains a step whose streaming row order
            Polars does not guarantee (see Notes).

        While iterating:

        ``TypeError``
            An iterable yields an object other than a ``DataFrame``.
        Any exception raised by :meth:`fit_predict`
            Raised on the failing chunk; earlier chunks remain learned.
        :class:`~rheon.polars.ConsumedSourceWarning`
            Warning if a Python-backed query yields zero rows.

        .. rubric:: Examples

        This code reads ``lf`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            for out in bank.fit_predict_batches(lf, chunk_size=100):
                print(out.height, out["ridge"].struct.field("pred_y").count())   # each chunk

        .. code-block:: text

            100 92
            100 100
            100 100
            100 100

        .. rubric:: See also

        - :meth:`fit_predict`, for one in-memory frame.
        - :meth:`fit`, to learn chunks without yielding output.
        - :meth:`closed_groups`, to drain closed groups manually between
          chunks.
        - :func:`rheon.polars.fit_predict`, to run inside a Polars query.

        .. rubric:: Notes

        Memory stays proportional to model state plus one chunk. Because
        online models depend on row order, preserve order in upstream Polars
        queries with ``maintain_order="left"`` on ``join``,
        ``maintain_order=True`` on ``group_by``, or an explicit ``sort``.

        When ``closed_groups`` is set, closed rows are drained after every
        chunk and written to disk when iteration ends (including on ``break``
        or error) so no drained row is lost; CSV encodes list columns as JSON
        text (readable with Polars' ``str.json_decode``).
        """
        return self._batches(batches, closed_groups, chunk_size, "fit_predict_batches")

    def _batches(
        self,
        batches: pl.LazyFrame | pl.DataFrame | Iterable[pl.DataFrame],
        closed_groups: str | os.PathLike[str] | None,
        chunk_size: int | None,
        what: str,
    ) -> Iterator[pl.DataFrame]:
        """The run behind :meth:`fit_predict_batches` and :meth:`fit`: the
        arguments checked eagerly, then a generator. ``what`` is the public
        method the caller used, for the messages that name it."""
        from rheon.polars._frame import (
            _check_chunk_size,
            _check_closed_format,
            _closed_path,
            _order_free,
            _plan_text,
            _warn_if_order_unspecified,
        )

        chunk_size = _check_chunk_size(chunk_size, f"ModelBank.{what}")
        # Before anything is read: `None`, a dict of columns or a string was
        # iterated and refused as Python's own `not iterable`, or, frame by
        # frame, as "an object of type str" (review fable2, Y4).
        if not isinstance(batches, (pl.LazyFrame, pl.DataFrame)) and (
            not isinstance(batches, Iterable) or isinstance(batches, (str, bytes, Mapping))
        ):
            who = f"ModelBank.{what}"
            msg = (
                f"{who}: batches must be a LazyFrame, a DataFrame or an iterator of "
                f"DataFrames, but it is of type {type(batches).__name__}. Pass a query, a frame "
                "(pl.DataFrame(...) of a dict of columns), or frames in a list or a generator."
            )
            raise TypeError(msg)
        path = _closed_path(closed_groups, self._specs, f"ModelBank.{what}")
        if path is not None:
            _check_closed_format(path, self.closed_groups(drop=False).clear(), f"ModelBank.{what}")
        # Bound as a narrowed local rather than an `is_plan` flag: a bool does
        # not carry the type, so mypy could not see that the three calls below
        # get a `LazyFrame`. Only a frame or an iterator of frames reaches
        # `None`, and neither has a plan to read.
        plan = batches if isinstance(batches, pl.LazyFrame) else None
        # Both checks below read the plan through `explain`. Read it once and
        # hand it to both: reading it twice costs more than the JSON scan the
        # order check skips on a small plan (0.105 ms against 0.074 ms), so
        # sharing is what makes the skip a saving rather than a wash.
        plan_text = _plan_text(plan) if plan is not None else None
        # The order a plan delivers is the model, so a plan is inspected
        # before a row moves. The exception is `fit`, whose product is the
        # state alone: over accumulator-only specs with no decay the same
        # rows reach the same state in any order (to rounding), so warning
        # there would be a false positive. `fit_predict_batches` never
        # qualifies, because it hands back predictions and every prediction
        # is out-of-sample -- reordering moves all of them.
        if plan is not None and not (what == "fit" and _order_free(self._specs)):
            _warn_if_order_unspecified(plan, f"ModelBank.{what}", plan_text)
        # A plan whose source is a Python scan may be reading a single-use
        # Arrow stream, which yields nothing the second time and says nothing
        # about it. Decided here, before a row moves, because `explain` must
        # be read off the plan the caller gave.
        from rheon.polars._frame import _is_python_scan, _source_runs

        guard = (
            f"ModelBank.{what}" if plan is not None and _is_python_scan(plan, plan_text) else None
        )
        # Read before the plan is: one of this package's own plan forms over
        # an empty input is a Python scan with no rows too, and the run
        # counter is how it is told from a spent stream (task 159, P2), here
        # as in the sources (review 2026-10-05, YB6).
        started = _source_runs()
        return self._feed(
            self._chunks(batches, chunk_size), path, guard, what == "fit", started, what
        )

    def _feed(
        self,
        source: Iterable[pl.DataFrame],
        path: str | None,
        guard: str | None = None,
        learn_only: bool = False,
        started: int | None = None,
        what: str = "fit_predict_batches",
    ) -> Iterator[pl.DataFrame]:
        """The loop behind :meth:`fit_predict_batches`, once its arguments are
        checked: a generator, so nothing here runs until a caller asks.

        ``guard`` names the calling method when the source is a plan that might
        be reading a single-use Arrow stream; a run that then sees no rows at
        all is reported rather than passed off as a finished fit, unless one of
        this package's own sources ran since ``started``: then the plan is
        one of its plan forms over an input that was empty. ``what`` names the
        calling method for a chunk that is not a frame."""
        from rheon._warnings import _user_stacklevel
        from rheon.polars._frame import (
            ConsumedSourceWarning,
            _sources_ran_since,
            _write_closed,
        )

        drained: list[pl.DataFrame] = []
        fed = 0
        try:
            for chunk in source:
                out = self._fit_predict_from(chunk, fed, learn_only, what)
                fed += chunk.height
                if path is not None:
                    rows = self.closed_groups()
                    if rows.height:
                        drained.append(rows)
                yield out
        finally:
            if path is not None:
                _write_closed(path, drained, self.closed_groups(drop=False).clear())
        # After the loop and outside the `finally`, so an error on the way
        # through is the thing the caller hears about, not this.
        ours = started is not None and _sources_ran_since(started)
        if guard is not None and fed == 0 and not ours:
            warnings.warn(
                ConsumedSourceWarning(
                    f"{guard}: the query gave no rows, and it reads a source written in Python, "
                    "such as `pl.scan_arrow_c_stream` over a DuckDB relation, a pyarrow reader or "
                    "anything with `__arrow_c_stream__`, which gives its rows once, so a second "
                    "run of the query reads nothing and this bank learns from nothing. Build the "
                    "query again for each run, calling "
                    "`pl.scan_arrow_c_stream(...)` inside the loop, or, if the source "
                    "really is empty, silence this warning with "
                    '`warnings.simplefilter("ignore", rheon.polars.ConsumedSourceWarning)`.'
                ),
                stacklevel=_user_stacklevel(),
            )

    @staticmethod
    def _chunks(
        batches: pl.LazyFrame | pl.DataFrame | Iterable[pl.DataFrame],
        chunk_size: int | None,
    ) -> Iterable[pl.DataFrame]:
        """The frames to feed, from a plan, a frame, or an iterator of frames.

        The plan's order is inspected by :meth:`_batches`, which can see the
        specs; whether the warning applies depends on them, and this cannot."""
        if isinstance(batches, pl.LazyFrame):
            rows = _native.default_chunk_size() if chunk_size is None else chunk_size
            return batches.collect_batches(chunk_size=rows, maintain_order=True)
        if isinstance(batches, pl.DataFrame):
            if chunk_size is None:
                return [batches]
            # `iter_slices` is zero-copy: views of the one frame, in order.
            return batches.iter_slices(n_rows=chunk_size)
        return batches

    @_renamed_keywords
    def fit(
        self,
        batches: pl.LazyFrame | pl.DataFrame | Iterable[pl.DataFrame],
        *,
        closed_groups: str | os.PathLike[str] | None = None,
        chunk_size: int | None = None,
    ) -> None:
        """Learn every row of a query, frame, or chunk iterator and keep only the state.

        Use this method when you only need the resulting state (for saving,
        serving, or reading coefficients) and do not need per-row output.
        Calling ``fit`` continues incrementally from the bank's current state,
        like scikit-learn's ``partial_fit`` rather than resetting like
        scikit-learn's ``fit``; create a new :class:`ModelBank` to start with
        nothing learned. To yield per-chunk outputs, use
        :meth:`fit_predict_batches`.

        .. rubric:: Parameters

        ``batches``
            Input ``LazyFrame``, ``DataFrame``, or iterable of ``DataFrame``
            chunks, as in :meth:`fit_predict_batches`.
        ``closed_groups``
            Optional path to write closed-group rows, as in
            :meth:`fit_predict_batches`. Default ``None`` leaves them in the
            bank.
        ``chunk_size``
            Rows per chunk for a query or frame. Default ``None`` reads
            queries 100,000 rows at a time and feeds a ``DataFrame`` whole.

        .. rubric:: Raises

        All exceptions raised by :meth:`fit_predict_batches`, with two
        differences:

        - :class:`~rheon.polars.OrderNotGuaranteedWarning` is omitted when
          every spec's final state is invariant to row order (see Notes);
        - a formula target whose ``embargo`` is shorter than its look-ahead
          ``window_size`` is accepted here because no per-row predictions are
          returned; each row is learned once its forward window closes.

        .. rubric:: Examples

        This code reads ``lf`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit(lf, chunk_size=100)        # learn every row, keep no output
            bank.save("bank.state")
            print(bank.rows_fed)

        .. code-block:: text

            400

        .. rubric:: See also

        - :meth:`fit_predict_batches`, to yield each chunk's outputs.
        - :meth:`save`, to write the resulting state to disk.

        .. rubric:: Notes

        ``fit`` runs :meth:`fit_predict_batches` and discards each chunk's
        output, leaving byte-identical state without holding output frames in
        memory.

        **Order-invariant state check.** :class:`~rheon.polars.OrderNotGuaranteedWarning`
        is omitted only when every spec is a no-decay ``ewridge`` or ``rls``
        (``lam=1.0`` or ``half_life=float("inf")``) without order-dependent
        options (no hard window, session, weight column, embargo,
        ``label_clock``, drift reset, ``coef`` cadence, formula target,
        ``gram_block_rows``, ``restart_after_step_back``, ``group_close``,
        non-``"mean"`` ``ridge_scale``, non-``"own_rows"`` ``target_gaps``,
        ``conformal``, ``long_half_life``, ``session_shrink``,
        ``emit_averaged``, or order-dependent diagnostics). Across 200
        reordered rows, final coefficients differed by at most 6.7e-16 for
        ``ewridge`` and 1.4e-15 for ``rls``, whereas out-of-sample predictions
        in :meth:`fit_predict_batches` moved by up to 0.087 for ``ewridge``.
        Step-based, reweighting, and penalty-selecting models (``sgd``,
        ``pa``, ``ftrl``, ``quantile``, ``huber``, ``lasso``) remain
        order-dependent even with decay off.
        """
        # A formula target's window need not fit the embargo here: the run
        # keeps the state alone, and each row is learned once its window
        # closes (docs/PLAN.md task 104). `fit_predict` refuses that spec.
        # Said per call (review R2, P1): a flag on the bank could be left
        # set when a `predict` on another thread held the bank.
        for _ in self._batches(batches, closed_groups, chunk_size, "fit"):
            pass

    def coef(
        self, spec: str | int | None = None, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return learned coefficients across specs and groups, one row per coefficient.

        Use this method to inspect fitted coefficients from a live or loaded
        bank without replaying data. For row-by-row coefficient paths read the
        ``coef`` field of :meth:`fit_predict`, and for underlying sufficient
        moments use :meth:`gram`.

        .. rubric:: Parameters

        ``spec``
            Spec name or integer index. Default ``None`` reads every spec and
            skips specs whose model has no indexed coefficients (returning an
            empty frame with the same schema if none do).
        ``group``
            One group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` reads every group; unseen keys return no
            rows.

        .. rubric:: Returns

        ``DataFrame`` with one row per ``(spec, group, instance, position)`` in
        spec order and :meth:`groups` order, reflecting each model's fit after
        its last learned row:

        ``spec``, ``group``, ``instance``
            Spec name, group key, and instance suffix (``""`` for single
            half-life specs, else e.g. ``"@h500"``; an instance is the
            sub-model fitting one half-life).
        ``half_life``, ``lam``
            Instance decay in clock units (``inf`` without decay) or ``lam``;
            the unset column is null.
        ``weight_sum``
            Accumulated weight behind the fit.
        ``position``, ``target``, ``ridge``, ``feature_set``, ``penalty``
            Columns from :func:`rheon.spec.coef_index` identifying the flat
            ``coef`` position and slot.
        ``cluster``, ``state``, ``class``
            Columns from :func:`rheon.spec.coef_index` naming ``kmeans``
            cluster, ``hmm`` state, or ``ew_class`` class (null otherwise).
        ``term``
            ``"intercept"``, feature name, ``"level"``/``"trend"`` for
            ``holt``, or ``"rho"`` for ``deco``.
        ``coef``
            Coefficient in original feature units; null before the first solve
            or when withheld or unseen.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.
        ``ValueError``
            Named ``spec`` belongs to a model without indexed coefficients
            (such as ``ew_cov``, ``seqtest``, ``micro``, ``marginal``,
            ``rcov``, ``corrchange``, ``bocpd``, or ``audit``).

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit(df)
            coefs = bank.coef()                                 # one row per coefficient
            for term, value in coefs.select("term", "coef").iter_rows():
                print(f"{term}: {value:.2f}")                   # the truth: 1, 2 and -1

        .. code-block:: text

            intercept: 0.99
            x0: 1.97
            x1: -1.00

        Filter grid points by column (for example,
        ``coefs.filter(pl.col("ridge") == 0.1)``), or pivot terms into columns
        with ``pivot("term", index=["spec", "group", "instance", "target",
        "ridge", "feature_set", "penalty", "cluster", "state", "class"],
        values="coef")``.

        .. rubric:: See also

        - :func:`rheon.spec.coef_index`, for the layout of ``coef``.
        - :meth:`last_row`, for the full last non-skipped output record.
        - :meth:`gram`, for the Gram matrix behind the fit.
        - :meth:`solve_failures`, for jittered or failed solves.

        .. rubric:: Notes

        ``coef`` may populate before ``pred_<t>`` passes ``min_weight``,
        because solve schedules (such as ``ewridge``'s ``solve_every``) can
        solve during warm-up. Every returned frame shares the same column
        schema so outputs from multiple banks concatenate directly with
        ``pl.concat``.
        """
        names = self._native.spec_names()
        keys = _group_keys(group, "ModelBank.coef")
        if spec is not None:
            i = self._spec_index(spec, "ModelBank.coef")
            return self._coef_one(i, keys, names[i])
        frames = [
            f
            for i in range(len(names))
            # A spec that emits statistics or evidence rather than coefficients
            # is skipped when sweeping, and still refused when named.
            if (f := self._coef_try(i, keys, names[i])) is not None
        ]
        if not frames:
            # Every `coef()` frame's columns, `coef_index`'s among them, so
            # this one stacks with the others: it had seven columns of the
            # eleven, and a plain concat raised (review round 4, SF3).
            return pl.DataFrame(schema=_COEF_SCHEMA_HEAD | _coef_index_schema() | _COEF_VALUE)
        return pl.concat(frames, how="diagonal_relaxed")

    def _coef_try(self, idx: int, group: list[str | None] | None, name: str) -> pl.DataFrame | None:
        """[`_coef_one`] or ``None`` for a spec that has no coefficients."""
        # A broken bank's refusal is not a spec without coefficients.
        if self._native.is_broken:
            return self._coef_one(idx, group, name)
        try:
            return self._coef_one(idx, group, name)
        except ValueError:
            return None

    def _coef_one(self, idx: int, group: list[str | None] | None, name: str) -> pl.DataFrame:
        spec = self._specs[idx]
        layout = coef_index(spec)
        if layout.is_empty():
            kind = spec["model"]["type"]
            why = _NO_COEF.get(
                kind,
                f"a {kind} model has no coefficients. Read its fields from the spec's output "
                "column.",
            )
            msg = f'spec "{name}": {why}'
            raise ValueError(msg)
        n = layout.height
        # Each instance's decay, by its suffix, as `output_index` gives it.
        decay = {
            i: (h, lam)
            for i, h, lam in output_index(spec)
            .filter(pl.col("kind") == "weight_sum")
            .select("instance", "half_life", "lam")
            .iter_rows()
        }
        groups: list[str | None] = []
        instances: list[str] = []
        n_effs: list[float] = []
        values: list[float | None] = []
        for g, instance, weight_sum, coef in self._native.coef(idx, group):
            if coef is not None and len(coef) != n:
                msg = (
                    f'spec "{self._specs[idx]["name"]}": the model returned {len(coef)} '
                    f"coefficients for {n} positions, which is a defect in rheon. Open "
                    "an issue at https://github.com/rheon-dev/rheon/issues with this message."
                )
                raise AssertionError(msg)
            groups += [g] * n
            instances += [instance] * n
            n_effs += [weight_sum] * n
            values += coef if coef is not None else [None] * n
        k = len(instances) // n
        body = pl.concat([layout] * k) if k else layout.clear()
        return body.with_columns(
            pl.Series("group", groups, pl.String),
            pl.Series("instance", instances, pl.String),
            pl.Series("half_life", [decay[i][0] for i in instances], pl.Float64),
            pl.Series("lam", [decay[i][1] for i in instances], pl.Float64),
            pl.Series("weight_sum", n_effs, pl.Float64),
            # Finite-or-null, as the output's `coef` field is: an `ew_class`
            # class no row has carried yet has NaN means.
            pl.Series("coef", values, pl.Float64).fill_nan(None),
            pl.Series("spec", [name] * len(instances), pl.String),
        ).select(*_COEF_SCHEMA_HEAD, *layout.columns, *_COEF_VALUE)

    def last_row(
        self,
        spec: str | int | None = None,
        group: str | Iterable[str | None] | None = None,
        *,
        at: float | int | datetime.datetime | datetime.date | datetime.timedelta | None = None,
    ) -> pl.DataFrame:
        """Return each model's output on its last non-skipped row, and whether it is ready.

        Use this method to inspect end-of-stream predictions, diagnostics, and
        readiness fields from a live or loaded bank without storing the full
        output frame. For coefficients regardless of emission schedule use
        :meth:`coef`; for row counters use :meth:`summary`.

        .. rubric:: Parameters

        ``spec``
            Spec name or integer index. Default ``None`` reads every spec.
        ``group``
            Group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` reads every group.
        ``at``
            The clock to read readiness at, of the type of the spec's clock
            column: a number, an integer, a ``datetime`` (timezone-aware only
            where the column has a time zone), a ``date`` or a ``timedelta``.
            Given, the frame gains ``ready`` and ``age``. Default ``None``
            reads no clock and adds neither. A spec with no clock column has
            no ``at``: it is read at its next row.

        .. rubric:: Returns

        ``DataFrame`` with ``spec``, ``group``, and every output field
        unnested in spec order and :meth:`groups` order (fields absent from a
        spec are null; ``withheld_reason`` is ``Categorical``). The output
        fields are those of the last predicted row, even if it had zero weight
        or a null target; groups whose rows were all skipped appear as
        all-null records. ``coef`` is populated only if that last row emitted
        ``coef`` under the active cadence. With ``at``, ``ready`` and ``age``
        follow ``group``, read at ``at`` whatever that last row said:

        ``ready``
            ``Boolean``. ``True`` where a row of the group at clock ``at``
            would be predicted by every gate that reads no feature:
            ``min_weight``, ``min_settled_frac`` and a model's own waits (its
            warm-up, a start that has not converged, a fit not yet
            identified). It is the ``withheld_reason`` that a row of weight 0
            at ``at`` would carry, found by scoring such a row as
            :meth:`predict` does. The weight a gate reads is the weight the
            group holds after its last row's update: it is not decayed to
            ``at``, because the next row's gate reads the same stored weight
            whatever its clock, so after a long gap a decayed model is as
            ready as before it. ``at`` matters where the fit is a hard window
            in clock units (``window_size``), whose rows are cut at ``at``
            (each step of their age at most ``gap_cap``), and where a gap past
            ``gap_cap`` would break the group's rows. An ``at`` before
            ``clock_last`` reads as ``clock_last`` does. Under several
            half-lives or targets the group is ready where every one is. A
            gate that reads the row's own feature values is not judged, since
            there is no row to read: the noise gate under
            ``error_inflation_form="in_sample"`` and under ``kalman``,
            ``rls``, ``lasso`` and ``glm``, a ``garch`` input below zero, and a
            ``glm`` link's range. A row that only one of them withholds is ``True`` here; call
            :meth:`predict` with the real row for those. The noise gate is
            judged where its ratio is infinite, as it is at any row of a fit
            with nothing learned. Three things a real
            row brings are not read either: held rows (``embargo``,
            ``label_clock``) are released by a real row and not by this read,
            so a group can read ``False`` where its next row is predicted; no
            session is passed, so a session change is not read; and a
            ``prior_from`` spec is read without its parent's prior.
        ``age``
            ``at`` less the clock of the group's last row, in the clock
            column's difference type: ``Float64`` for a number clock,
            ``Int64`` for an integer one, a ``Duration`` for ``Date``,
            ``Datetime`` and ``Duration`` clocks (in the column's unit,
            microseconds for ``Date``, as Polars takes the difference of two
            of them). Null on a spec with no clock
            column and for a group with no last row. It is read from the
            group's last row, which :meth:`drain_to` does not move: a drain is
            no row of the group. It is negative for an ``at`` before that
            row. A snapshot of warmed, fresh groups is
            ``bank.last_row(at=now).filter(pl.col("ready") & (pl.col("age") <= bound))``.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.
        :class:`~rheon.WrongTypeError`
            ``at`` is of another type than a selected spec's clock column, or
            a ``datetime`` of the wrong time-zone kind.
        ``ValueError``
            ``at`` is not finite or overflows 64-bit nanoseconds, or is given
            where no selected spec reads a clock column; or ``spec=None`` and
            the specs that read a clock use incompatible clock dtypes (their
            ``age`` columns cannot share one).

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge(
                "ridge", targets=["y"], features=["x0", "x1"], half_life=100.0, group="stock_id"
            )
            bank = rp.ModelBank([spec])
            bank.fit(df)
            last = bank.last_row()                              # one row per (spec, group)
            for group, pred in last.select("group", "pred_y").iter_rows():
                print(f"{group}: {pred:.2f}")                   # each stock's last prediction

        .. code-block:: text

            b0: 4.72
            b1: -0.11
            b2: 2.92
            b3: 1.80

        The groups ready to serve at a clock, and not stale:

        .. code-block:: python

            spec = rp.spec.ewridge(
                "ridge", targets=["y"], features=["x0"], group="stock_id",
                clock="t", gap_cap=300.0, half_life=100.0, min_weight=5.0,
            )
            bank = rp.ModelBank([spec])
            bank.fit(df)
            now = df["t"].max()
            fresh = bank.last_row(at=now).filter(pl.col("ready") & (pl.col("age") <= 10.0))
            print(fresh.select("group", "ready", "age"))

        Stack saved banks for comparison with ``pl.concat``:

        .. code-block:: python

            bank.save("bank.state")                             # one saved bank; list more
            files = ["bank.state"]
            table = pl.concat(
                [rp.ModelBank.load(f).last_row().with_columns(file=pl.lit(f)) for f in files],
                how="diagonal_relaxed",
            )

        .. rubric:: See also

        - :meth:`coef`, for current coefficients regardless of cadence.
        - :meth:`summary`, for per-group row counters and readiness.
        - :meth:`fit_predict`, for per-row outputs during streaming.
        - :meth:`predict`, for the gates that read a row's features.

        .. rubric:: Notes

        The output fields are stored inside saved state files so reloaded banks
        report the identical record. :meth:`predict` does not alter ``last_row``,
        and trailing skipped rows leave the preceding non-skipped record intact.
        ``ready`` and ``age`` are computed at the read, from the state, and
        change nothing in it.
        """
        names = self._native.spec_names()
        who = "ModelBank.last_row"
        picked = range(len(names)) if spec is None else [self._spec_index(spec, who)]
        wanted = _group_keys(group, who)
        meta = self._native.clock_dtypes()
        kind, f64_val, i64_val = None, 0.0, 0
        if at is not None:
            kind, f64_val, i64_val = _to_drain_clock(
                at, meta, names, None if spec is None else picked[0], who=who, arg="at"
            )
            if not any(meta[i][2] for i in picked):
                msg = (
                    f"{who}: at is a clock to read at, and no spec read has a clock column. "
                    "Leave at out; a spec with no clock column is read at its next row."
                )
                raise ValueError(msg)
        if at is None:
            # Without `at`, the frame of releases before 2.2.0: no `ready` or
            # `age`, and specs of clocks of two types stack.
            return pl.concat(
                [self._last_row_fields(i, group) for i in picked], how="diagonal_relaxed"
            )
        frames: list[pl.DataFrame] = []
        for i in picked:
            keys, struct = self._native.last_row(i, wanted)
            clocked = meta[i][2]
            _, ready, age = self._native.readiness(
                i, wanted, kind if clocked else None, f64_val, i64_val
            )
            if not clocked:
                # No clock column, no age: a null of no type, which stacks with any.
                age = pl.Series("age", [None] * len(keys), pl.Null)
            frames.append(
                pl.DataFrame(
                    [
                        pl.Series("spec", [names[i]] * len(keys), pl.String),
                        pl.Series("group", keys, pl.String),
                        pl.Series("ready", ready, pl.Boolean),
                        age,
                        struct,
                    ]
                ).unnest(names[i])
            )
        _one_age_type(frames, who)
        return pl.concat(frames, how="diagonal_relaxed")

    def _last_row_fields(
        self, spec: int, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """:meth:`last_row` of one spec without ``ready`` and ``age``: the last
        row's output fields alone, for a reader that needs no read at a clock."""
        names = self._native.spec_names()
        keys, struct = self._native.last_row(spec, _group_keys(group, "ModelBank.last_row"))
        return pl.DataFrame(
            [
                pl.Series("spec", [names[spec]] * len(keys), pl.String),
                pl.Series("group", keys, pl.String),
                struct,
            ]
        ).unnest(names[spec])

    def summary(
        self, spec: str | int | None = None, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return per-spec, per-group row counts, clock bounds, and readiness summaries.

        Use this method after a run or after loading a state file to audit how
        many rows each model learned, skipped, or reset on, and whether
        warm-up gates are satisfied. For per-column input statistics use
        :meth:`describe`; for automated data-quality findings use
        :meth:`check`.

        .. rubric:: Parameters

        ``spec``
            Spec name or integer index. Default ``None`` reads every spec.
        ``group``
            Group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` reads every group.

        .. rubric:: Returns

        ``DataFrame`` with one row per ``(spec, group)`` in spec order and
        :meth:`groups` order. All counts are undecayed ``Int64`` totals over
        the life of the group:

        ``spec``, ``group``
            Spec name and group key as in :meth:`groups`.
        ``rows_fed``, ``rows_processed``, ``rows_skipped``
            Total routed rows, rows with usable features and weights, and
            skipped rows (``rows_fed - rows_processed``).
        ``rows_learned``, ``rows_zero_weight``
            Processed rows with positive weight and a usable target (counted
            on release for formula targets), and processed weight-``0`` rows
            (predicted without learning or advancing the clock).
        ``weight_sum``
            Undecayed sum of processed row weights (distinct from the decayed
            output field ``weight_sum``).
        ``clock_min``, ``clock_max``, ``clock_last``
            Observed clock bounds and last clock value in the clock column's
            dtype; null on unclocked specs.
        ``session_changes``, ``clock_backwards``, ``resets``
            Count of session transitions, step-back rows (both resets and rows
            dropped by ``on_step_back="skip"``), and full model resets.
        ``solve_failures``, ``refit_given_up``
            Solves requiring jitter or keeping prior fits
            (:meth:`solve_failures`), and targets whose initial refit exceeded
            ``refit_budget`` or buffer age limits (``huber``, ``quantile``,
            ``sgd(loss="huber")``, and binned ``marginal``).
        ``refit_at_room``
            Targets whose adaptive refit (``glm``, ``expectile``,
            ``multinomial``, ``ordinal``, ``tobit``) filled ``max_state_bytes``
            while the one-pass fit still differed by more than ``0.25`` SE from
            the batch fit of the same rows. The model keeps the buffer cap and
            freezes its oldest rows into quadratic sums until the two agree
            (or, under ``half_life``, until prior try rows fade to 7.5% of
            their weight; under ``glm``'s ``"inverse"``, ``"power"``,
            ``"identity"``, and ``"sqrt"`` links, refitting ends there). Emits
            one :class:`~rheon.ReadinessWarning`.
        ``labels_missing``, ``labels_dropped``, ``labels_outside_window``
            Under ``label_clock``: non-skipped rows with null ``label_clock``,
            held rows evicted by ``held_overflow="drop_oldest"`` or resets,
            and rows whose target arrived at or past ``window_size`` age so
            they were never learned. ``0`` on other specs.
        ``label_window_inherited``
            ``True`` when a loaded legacy ``label_clock`` + ``window_size``
            state still holds rows keyed by arrival time (withholding windowed
            fields as ``inherited_label_window`` until they age out);
            ``False`` otherwise.
        ``groups_closed_idle``
            Under ``group_close=["idle"]``: the groups of the spec that rule
            has closed since the bank began, the same count on each of the
            spec's rows, as a closed group has no row of its own. Null on
            other specs.
        ``groups_closed_flag``
            Under ``group_close=["flag"]``: the groups of the spec a flag has
            closed since the bank began, counted as ``groups_closed_idle``
            is. Null on other specs.
        ``close_flags_ignored``
            Under ``group_close=["flag"]``: the flags on rows of weight ``0``,
            which learn nothing and so close nothing, counted as
            ``groups_closed_idle`` is. Null on other specs.
        ``n_replaced``
            Cumulative trees, subtrees, or ensemble members replaced on drift
            since the group began (summed across targets): trees in
            ``arf_classifier`` / ``arf_regressor``, subtrees swapped in by
            alternates in ``hat_classifier`` / ``hat_regressor`` and in
            ``hoeffding_tree_classifier`` / ``hoeffding_tree_regressor`` with
            ``alternate_share``, and members replaced in
            ``online_bagging_classifier``, ``online_bagging_regressor``, and
            ``online_boosting_classifier``. Null on other specs.
        ``n_dropped``
            The rules an ``amrules`` dropped on a drift since the group
            began, the default rule among them, over its targets.
            Null on other specs.
        ``n_passed_over``
            The rows an ``fm`` predicted and did not learn since the group
            began, a feature being past its bound or a target going on a run
            of rows past its own (:func:`rheon.spec.fm`).
            Null on other specs.
        ``n_recovered``
            The times a ``bocpd``'s likeliest run became one that
            ``prune_below`` alone would have dropped, since the group began:
            breaks found, or dates moved, by a run ``max_break_date_error`` kept
            (:func:`rheon.spec.bocpd`). Null under
            ``max_break_date_error=inf`` and on other specs.
        ``n_capped``
            The rows on which a ``bocpd``'s ``max_state_bytes`` dropped a run
            that ``max_break_date_error`` would have kept, since the group
            began. Above 0, a break may be dated by more than that share of
            its age: raise ``max_state_bytes``. Null where ``n_recovered`` is.
        ``outlier_rows_feature``, ``outlier_weight_feature``
            Under ``outlier_threshold``: the rows learned at less than their
            weight because a feature was far out, and the weight taken from
            them, since the group began, over the spec's instances. Null where
            the features are not judged.
        ``outlier_rows_target``, ``outlier_weight_target``
            The same for a target far from its prediction; the weight is what
            is taken after the features' share. Null where the targets are not
            judged.
        ``label_max_age``
            Maximum clock age (seconds on temporal clocks) at which a delayed
            row was learned since bank creation or load (not persisted in
            state files); null without delay or before any release.
        ``settled_frac``, ``weight_sum_settled``
            First instance's progress toward steady state under decay and
            projected steady-state ``weight_sum`` ceiling (null without decay,
            on a single row, or under a hard window).
        ``error_inflation``
            Maximum ``max_error_inflation`` ratio across slots of the first
            instance (null where inapplicable).
        ``support_coef_min``, ``support_coef_min_feature``, ``n_coef``
            Minimum coefficient data share, its feature name, and coefficient
            count per target in the first instance.

        For :func:`rheon.spec.audit` specs, ``rows_processed == rows_fed``,
        ``rows_skipped == 0``, and ``rows_learned`` and ``n_coef`` are null.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.
        ``ValueError``
            ``spec=None`` and specs in the bank use incompatible clock dtypes.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge(
                "ridge", targets=["y"], features=["x0", "x1"], half_life=100.0,
                clock="t", gap_cap=300.0,
            )
            bank = rp.ModelBank([spec])
            holes = pl.when(pl.col("t") % 10 == 0).then(None).otherwise(pl.col("x1"))
            bank.fit(df.with_columns(x1=holes))                 # x1 null on every tenth row
            row = bank.summary().row(0, named=True)             # one row: the spec has no groups
            print(row["rows_fed"], row["rows_processed"], row["rows_skipped"], row["rows_learned"])

        .. code-block:: text

            400 360 40 360

        .. rubric:: See also

        - :meth:`describe`, for per-column input statistics.
        - :meth:`check`, for automated data-quality findings.
        - :meth:`solve_failures`, for failure counts alone.
        - `Is it ready?
          <https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready>`__.

        .. rubric:: Notes

        All counts except ``label_max_age`` persist in saved state files, are
        unchanged by :meth:`predict`, and are chunk-invariant to the bit.

        ``error_inflation`` reports ``sqrt(1 + edf / (n_kish - edf - 1))`` for
        ``ewridge`` (``sqrt(1 + edf / n_kish)`` under
        ``error_inflation_form="in_sample"``), ``sqrt(1 + k_total / n_kish)``
        for ``rls``, ``sqrt(1 + df / n_kish)`` for ``lasso``, and the design
        mean ``sqrt(1 + sum_i P_ii E[z_i^2] / R)`` for ``kalman``.

        ``weight_sum_settled`` equals ``(W - w1 * (1 - s)) / s`` where ``W``
        is current ``weight_sum``, ``w1`` is mean row weight, and ``s`` is
        learned-clock ``settled_frac`` (excluding embargo-held span), clamped
        to ``0`` within floating-point rounding ``8 * 2**-53 * rows * (W + w1)``.
        """
        n = len(self._native.spec_names())
        picked = range(n) if spec is None else [self._spec_index(spec, "ModelBank.summary")]
        return self._native.summary(list(picked), _group_keys(group, "ModelBank.summary"))

    def describe(
        self, spec: str | int | None = None, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return undecayed summary statistics for every input column fed to each model.

        Use this method to inspect counts, means, spreads, and ranges of
        features, targets, and weights from a live or loaded bank. For row
        counters use :meth:`summary`; for automated data-quality checks use
        :meth:`check`.

        .. rubric:: Parameters

        ``spec``
            Spec name or integer index. Default ``None`` reads every spec.
        ``group``
            Group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` reads every group.

        .. rubric:: Returns

        ``DataFrame`` with one row per ``(spec, group, input column)`` ordered
        by spec, :meth:`groups`, then features, targets, a bracket's ends,
        and weight:

        ``spec``, ``group``
            Spec name and group key as in :meth:`groups`.
        ``column``, ``role``
            Column name and role (``"feature"``, ``"target"``, ``"weight"``,
            or a bracket's ``"lower_bound"`` and ``"upper_bound"``).
        ``count``, ``unusable_count``
            Usable values (finite and within ``1e100`` in magnitude) and
            unusable values (Polars null, NaN, infinite, or out of bound).
        ``mean``, ``std``, ``min``, ``max``
            Undecayed moments over usable values in row order (``ddof=1`` for
            ``std``, null below two values), including skipped rows.

        ``ew_class`` ``label`` columns report counts only; two-spec
        ``seqtest`` specs summarize ``|resid_b| - |resid_a|`` as their target;
        formula targets count values only as held rows mature and release; a
        ``tobit`` bracket's own row counts the rows whose ends meet, its value.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit(df)
            stats = bank.describe().select("column", "role", "count", "mean")
            for column, role, count, mean in stats.iter_rows():
                print(f"{column} ({role}): {count} values, mean {mean:.2f}")

        .. code-block:: text

            x0 (feature): 400 values, mean -0.04
            x1 (feature): 400 values, mean -0.02
            y (target): 400 values, mean 0.94

        .. rubric:: See also

        - :meth:`summary`, for per-group row counters and readiness.
        - :meth:`check`, which diagnoses input anomalies from these tables.
        - :meth:`audit`, for fuller column profiling from an ``audit`` spec.
        """
        names = self._native.spec_names()
        picked = (
            range(len(names)) if spec is None else [self._spec_index(spec, "ModelBank.describe")]
        )
        keys = _group_keys(group, "ModelBank.describe")
        frames = [
            self._native.describe(i, keys).select(pl.lit(names[i]).alias("spec"), pl.all())
            for i in picked
        ]
        return pl.concat(frames)

    def gram(
        self,
        spec: str | int,
        group: str | Iterable[str | None] | None = None,
        *,
        dtype: Any = "float64",
        layout: Literal["full", "packed"] = "full",
    ) -> list[Gram]:
        """Export the Gram matrices behind a spec's fit as NumPy arrays.

        Use this method to run offline solves, custom penalties, standard
        errors, VIFs, subset solves, or pooled regressions across groups via
        :mod:`rheon.gram`. For fitted coefficients alone use :meth:`coef`; for
        closed groups use :meth:`closed_groups`.

        .. rubric:: Parameters

        ``spec``
            Spec name or integer index. Exported for ``ewridge``, ``lasso``,
            and ``ew_cov``; other models return an empty list.
        ``group``
            Group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` exports every group in :meth:`groups`
            order.
        ``dtype``
            Dtype of ``comoments`` and ``lag_comoments``: ``"float64"``
            (default) or ``"float32"`` (also accepts matching NumPy or Polars
            dtypes). All other arrays stay ``float64``.
        ``layout``
            ``"full"`` (default) for a ``(k, k)`` ``comoments`` matrix, or
            ``"packed"`` for a 1-D upper-triangular array of length
            ``k * (k + 1) // 2``. ``lag_comoments`` is always unpacked because
            lagged cross-moments are asymmetric.

        .. rubric:: Returns

        List of :class:`~rheon.gram.Gram` dicts, one per ``(group, instance)``
        (and per distinct target null-pattern Gram under
        ``target_gaps="own_rows"``), with exponentially weighted moments in
        original feature units (or hard-window moments under
        ``window_size``):

        ``group``, ``instance``
            Group key (``""`` if ungrouped, ``None`` for null key) and
            instance suffix (``""`` or e.g. ``"@h500"``).
        ``columns``, ``targets``
            Axis labels: ``columns`` holds features with ``"intercept"`` first
            when fitted; ``targets`` lists targets for this Gram (empty for
            ``ew_cov``).
        ``weight_sum``, ``n_kish``
            Accumulated weight and Kish's effective sample size
            ``weight_sum**2 / sum(w**2)`` (``None`` before the first row or
            when hard-window subtraction leaves no precision).
        ``means``, ``comoments``
            EW column means of shape ``(k,)`` and centered feature co-moments
            of shape ``(k, k)`` (or packed). Column ``0`` has zero variance
            when ``"intercept"`` is present.
        ``cross_moments``, ``means_by_target``, ``cross_centered``
            Per-target ``(n_targets, k)`` arrays of raw ``E[z * y]``,
            per-target column means ``m_t``, and centered
            ``E[(z - m_t) * (y - ybar_t)]`` (empty for ``ew_cov``).
        ``target_weights``, ``target_means``, ``target_vars``, ``target_n_kish``
            Per-target ``(n_targets,)`` accumulated weight, EW mean, centered
            variance, and Kish size (``nan`` before first weighted row; empty
            for ``ew_cov``).
        ``lags``, ``lag_comoments``
            Lag list and ``(L, k, k)`` lagged cross-moments for
            ``ew_cov(lags=...)`` where ``lag_comoments[l][a][b]`` is
            ``E_w[d_a(t) * d_b(t - lags[l])]``; ``None`` without ``lags``.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.
        ``ValueError``
            Invalid ``dtype`` or ``layout``, or a ``float32`` entry overflows
            or underflows normal ``float32`` precision (about ``1.2e-38`` to
            ``3.4e38``).
        ``ModuleNotFoundError``
            NumPy is not installed (install via ``pip install rheon[numpy]``).

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge(
                "ridge", targets=["y"], features=["x0", "x1"], half_life=100.0, ridge=1e-6
            )
            bank = rp.ModelBank([spec])
            bank.fit(df)
            g = bank.gram("ridge")[0]                           # one dict: one group, one instance
            coef = rp.gram.solve(g, target="y", ridge=1e-6)     # solved again from the Gram
            print(g["columns"], coef.round(2))
            print(bank.coef()["coef"].round(2).to_list())       # the model's own fit
            var_y = g["target_vars"][0]                         # the target's moments give its R²
            r2 = 1 - (var_y - coef[1:] @ g["comoments"][1:, 1:] @ coef[1:]) / var_y
            print(f"R² {r2:.2f}")

        .. code-block:: text

            ['intercept', 'x0', 'x1'] [ 0.99  1.97 -1.  ]
            [0.99, 1.97, -1.0]
            R² 0.94

        .. rubric:: See also

        - :mod:`rheon.gram`, for pooling, subsetting, solving, and diagnosing
          Grams.
        - :meth:`closed_groups`, for packed Grams emitted on group close.
        - :meth:`coef`, for coefficients solved online.
        - `How a Gram stands in for the rows
          <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md#how-a-gram-stands-in-for-the-rows>`__.

        .. rubric:: Notes

        Target moments make each Gram a complete sufficient statistic for
        residual variance, R², information criteria, and standard errors. Raw
        and centered forms relate by (up to ridge, with ``m =
        means_by_target[t]`` and ``ybar = cross_moments[t][0]``):

        .. code-block:: text

            raw = comoments + outer(means, means)
            raw @ coef[t] == cross_moments[t]
            comoments[1:, 1:] @ coef[t][1:] == cross_centered[t][1:]
            coef[t][0] == ybar - m[1:] @ coef[t][1:]

        The internal state always stays ``float64`` and unpacked. Exporting
        with ``dtype="float32"`` and ``layout="packed"`` shrinks ``comoments``
        to one quarter of its size while :mod:`rheon.gram` promotes back to
        ``float64`` when merging or solving. Packed entries follow
        ``numpy.triu_indices(k)`` order at index
        ``i * (2 * k - i + 1) // 2 + (j - i)`` for ``i <= j``.
        """
        try:
            import numpy as np
        except ModuleNotFoundError as e:  # pragma: no cover - exercised by a stub
            msg = (
                "ModelBank.gram: it returns numpy arrays, and numpy is not installed. Install "
                "it with `pip install numpy` or `pip install rheon[numpy]`."
            )
            raise ModuleNotFoundError(msg) from e

        if layout not in ("full", "packed"):
            msg = (
                f'ModelBank.gram: layout must be "full" or "packed", but it is {layout!r}. '
                "Set layout to one of those words."
            )
            raise ValueError(msg)
        polars_dtypes = {pl.Float64: "float64", pl.Float32: "float32"}
        try:
            as_dtype = np.dtype(polars_dtypes.get(dtype, dtype))
        except TypeError as e:
            msg = (
                f'ModelBank.gram: dtype must be "float64" or "float32", but it is {dtype!r}. '
                "Set dtype to one of those words."
            )
            raise ValueError(msg) from e
        if as_dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
            msg = (
                f'ModelBank.gram: dtype must be "float64" or "float32", but it is {dtype!r}. '
                "Set dtype to one of those words."
            )
            raise ValueError(msg)
        float32 = as_dtype == np.dtype(np.float32)
        packed = layout == "packed"
        idx = self._spec_index(spec, "ModelBank.gram")
        spec_dict = self._specs[idx]
        # `ew_cov` accumulates over the features alone -- no target, and so no
        # constant column to regress one on.
        unsupervised = spec_dict["model"]["type"] in _NO_TARGET_GRAM
        columns = list(spec_dict["features"])
        if spec_dict.get("fit_intercept", True) and not unsupervised:
            columns = [_INTERCEPT, *columns]
        names = [] if unsupervised else [target_name(t) for t in spec_dict["targets"]]
        out: list[Gram] = []
        native = self._native.gram(
            idx, _group_keys(group, "ModelBank.gram"), float32, packed, columns
        )
        for row, lag, (tidx, by_target, centred) in native:
            g, instance, k, weight_sum, n_kish, means, como, cross, tw = row[:9]
            tmeans, tvars, tkish = row[9:]
            lags = None if lag is None else lag[0]
            out.append(
                {
                    "group": g,
                    "instance": instance,
                    "columns": columns,
                    "targets": [names[j] for j in tidx],
                    "weight_sum": weight_sum,
                    "n_kish": n_kish,
                    "means": np.asarray(means),
                    "comoments": np.frombuffer(como, dtype=as_dtype)
                    if packed
                    else np.frombuffer(como, dtype=as_dtype).reshape(k, k),
                    "cross_moments": np.asarray(cross).reshape(len(cross), k)
                    if cross
                    else np.zeros((0, k)),
                    "means_by_target": np.asarray(by_target, dtype=float).reshape(len(tidx), k)
                    if tidx
                    else np.zeros((0, k)),
                    "cross_centered": np.asarray(centred, dtype=float).reshape(len(tidx), k)
                    if tidx
                    else np.zeros((0, k)),
                    "target_weights": np.asarray(tw),
                    "target_means": np.asarray(tmeans, dtype=float),
                    "target_vars": np.asarray(tvars, dtype=float),
                    # A target with no weighted row yet has no Kish size; the
                    # array says `nan` where the Rust side says `None`, as
                    # every other float array here does.
                    "target_n_kish": np.asarray(
                        [np.nan if v is None else v for v in tkish], dtype=float
                    ),
                    "lags": None if lags is None else list(lags),
                    "lag_comoments": None
                    if lag is None
                    else np.frombuffer(lag[1], dtype=as_dtype).reshape(len(lag[0]), k, k),
                }
            )
        return out

    def marginal(
        self, spec: str | int, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return pairwise feature-target screening statistics for a ``marginal`` spec.

        Use this method to rank features against targets by linear moments,
        lag correlations, or binned target profiles from a live or loaded
        bank. For nonlinear dependence (mutual information, rank correlations,
        Chatterjee's xi) use :meth:`dependence`; for joint feature covariance
        use :meth:`gram`.

        .. rubric:: Parameters

        ``spec``
            ``marginal`` spec name or integer index.
        ``group``
            Group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` reads every group.

        .. rubric:: Returns

        ``DataFrame`` with one row per ``(group, instance, feature, target)``
        in sorted group order, then target and feature order:

        ``spec``, ``group``, ``instance``, ``half_life``, ``lam``
            Spec name, group key, instance suffix (``""`` or e.g. ``"@h500"``),
            and instance decay as in :meth:`coef`.
        ``feature``, ``target``
            Feature column name and target name.
        ``weight_sum``, ``n_kish``
            Target's accumulated decayed weight ``W_t`` and Kish effective
            sample size ``W_t^2 / Q_t`` (null before the first row or when
            hard-window subtraction leaves no precision).
        ``mean_x``, ``var_x``, ``mean_y``, ``var_y``, ``cov``
            Population EW moments over decayed weights.
        ``corr``, ``beta``, ``t_stat``
            Pairwise correlation, univariate slope ``cov / var_x``, and
            Kish-scaled t-statistic (for ranking, not i.i.d. p-values). Null
            when ``weight_sum < min_weight``, ``settled_frac <
            min_settled_frac``, or undefined.
        ``lag_corr_xx``, ``lag_corr_yy``, ``lag_corr_xy``, ``lag_corr_yx``
            Present with ``lags``: autocorrelations and cross-correlations
            (feature now vs. lagged target, and target now vs. lagged feature;
            cross columns omitted when ``cross_lags=[]``).
        ``n_serial``, ``t_stat_serial``, ``phi_x``, ``phi_y``
            Present with ``lags``: Bartlett-adjusted effective sample size and
            t-statistic (when ``serial_rule`` is set), and fitted geometric
            decays under ``serial_rule="geometric"``.
        ``bin_edges``, ``bin_n``, ``bin_mean_y``, ``bin_var_y``
            Present with ``bins`` or ``bin_edges``: fixed interior bin edges
            and per-bin target weight, mean, and variance (Huber location and
            spread under ``bin_stat="huber"``).
        ``split_gain``, ``split_at``, ``split_gain_t``
            Present with ``bins`` or ``bin_edges``: best single-cut variance
            reduction (comparable to ``corr**2``), cut position, and ranking
            t-statistic.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.
        ``ValueError``
            ``spec`` is not a ``marginal`` spec.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            pairs = rp.spec.marginal(
                "pairs", targets=["y"], features=["x0", "x1", "x2"], half_life=500.0
            )
            bank = rp.ModelBank([pairs])
            bank.fit(df)
            table = bank.marginal("pairs")
            table = table.sort(pl.col("t_stat").abs(), descending=True)   # strongest first
            for feature, corr, beta in table.select("feature", "corr", "beta").iter_rows():
                print(f"{feature}: corr {corr:.2f}, beta {beta:.2f}")

        .. code-block:: text

            x0: corr 0.86, beta 1.89
            x1: corr -0.37, beta -0.81
            x2: corr 0.04, beta 0.09

        .. rubric:: See also

        - :func:`rheon.spec.marginal`, for lag, serial, and binning options.
        - :meth:`dependence`, for mutual information and rank dependence.
        - :meth:`closed_groups`, for ``pair_*`` columns emitted on group
          close.

        .. rubric:: Notes

        Persisted in saved state and chunk-invariant to the bit. Lagged
        moments start at ``0.0`` until ``l + 1`` rows have been learned (null
        below ``min_weight``). On contemporaneous series,
        ``lag_corr_yx[0] > corr`` indicates the feature leads the target; this
        interpretation does not hold against forward-looking targets whose
        lagged values overlap recent rows.
        """
        return self._native.marginal(
            self._spec_index(spec, "ModelBank.marginal"), _group_keys(group, "ModelBank.marginal")
        )

    def dependence(
        self, spec: str | int, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return pairwise nonlinear dependence statistics for a ``dependence`` spec.

        Use this method to inspect mutual information, Miller-Madow MI,
        Spearman's rho, Kendall's tau-b, and Chatterjee's xi for every
        ``(feature, target)`` pair from a live or loaded bank. For linear
        moments, lags, and binned mean-target profiles, use :meth:`marginal`.

        .. rubric:: Parameters

        ``spec``
            ``dependence`` spec name or integer index.
        ``group``
            Group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` reads every group; unseen keys return an
            empty frame with the same schema.

        .. rubric:: Returns

        ``DataFrame`` with one row per ``(group, instance, feature, target)``
        in sorted group order, then target and feature order:

        ``spec``, ``group``, ``instance``, ``half_life``, ``lam``
            Spec name, group key, instance suffix (``""`` or e.g. ``"@h500"``),
            and instance decay as in :meth:`marginal`.
        ``feature``, ``target``
            Feature column name and target name.
        ``weight_sum``
            Target's accumulated weight over the decayed history or active
            hard window.
        ``mi``, ``mi_mm``, ``spearman``, ``kendall``, ``xi``
            Columns for each measure enabled in the spec's ``measures`` order.
            Periodic rank measures (``spearman`` and ``xi``) are recomputed
            from the current window even when ``rank_every`` or
            ``rank_every_rows`` throttles per-row output. Null during MI bin
            warm-up, below ``min_weight`` or ``min_settled_frac``, or on
            constant columns.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.
        ``ValueError``
            ``spec`` is not a ``dependence`` spec.

        .. rubric:: Examples

        .. code-block:: python

            import numpy as np

            rng = np.random.default_rng(7)
            x = rng.uniform(-2.0, 2.0, 400)
            frame = pl.DataFrame({"x": x, "y": x**2 + 0.1 * rng.standard_normal(400)})
            spec = rp.spec.dependence(
                "dep", targets=["y"], features=["x"],
                measures=["mi", "xi"], bins=8, bin_warm_rows=100, window_rows=200,
            )
            bank = rp.ModelBank([spec])
            bank.fit(frame)
            row = bank.dependence("dep").row(0, named=True)
            print(f"mi={row['mi']:.2f}, xi={row['xi']:.2f}")

        .. code-block:: text

            mi=1.06, xi=0.87

        .. rubric:: See also

        - :func:`rheon.spec.dependence`, for measure and binning options.
        - :meth:`marginal`, for linear pair moments and binned profiles.
        """
        return self._native.dependence(
            self._spec_index(spec, "ModelBank.dependence"),
            _group_keys(group, "ModelBank.dependence"),
        )

    def smoothed_tail(
        self, spec: str | int, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return trailing fixed-lag smoothed coefficients from a ``kalman`` spec.

        Use this method at stream end (or on a loaded bank) to read the final
        observations still buffered inside a ``kalman`` spec's fixed-lag
        smoother (``smooth_lag`` or ``smooth_span``) that have not yet been
        emitted inline.

        .. rubric:: Parameters

        ``spec``
            ``kalman`` spec name or integer index configured with
            ``smooth_lag`` or ``smooth_span``.
        ``group``
            Group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` reads every group.

        .. rubric:: Returns

        ``DataFrame`` with one row per ``(group, instance, target,
        observation)``, ordered by group, target, and oldest observation first
        (the newest equals the filtered state; older rows incorporate later
        observations):

        ``spec``, ``group``, ``instance``, ``half_life``, ``lam``
            Spec, group, instance suffix, and decay as in :meth:`marginal`.
        ``target``
            Target name.
        ``smoothed_for``
            Observation clock in the clock column's dtype, or group row index
            when unclocked.
        ``withheld_reason``
            ``"below_min_weight"``, ``"not_observed"`` (under ``share_p``), or
            null when emitted.
        ``smoothed_coef``, ``smoothed_se_coef``
            Smoothed coefficient vector (same layout as one target's ``coef``,
            null when withheld or unsized), plus smoothed standard errors when
            ``emit_smoothed_se=True``.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.
        ``ValueError``
            ``spec`` is not a ``kalman`` spec with ``smooth_lag`` or
            ``smooth_span``.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            k = rp.spec.kalman(
                "k", targets=["y"], features=["x0"], clock="t", gap_cap=300.0,
                half_life=600.0, coef_half_life=50.0, smooth_lag=3,
            )
            bank = rp.ModelBank([k])
            bank.fit(df)
            tail = bank.smoothed_tail("k")
            for row, coef in tail.select("smoothed_for", "smoothed_coef").iter_rows():
                print(f"t = {row}: slope {coef[1]:.4f}")

        .. code-block:: text

            t = 397.0: slope 1.6815
            t = 398.0: slope 1.6816
            t = 399.0: slope 1.6815

        .. rubric:: See also

        - :func:`rheon.spec.kalman`, for ``smooth_lag``, ``smooth_span``, and
          inline smoothed fields.

        .. rubric:: Notes

        Persisted in saved states and chunk-invariant to the bit. Under
        ``embargo`` or a formula target, covers only released (learned)
        observations; rows still waiting for their targets are excluded.
        """
        return self._native.smoothed_tail(
            self._spec_index(spec, "ModelBank.smoothed_tail"),
            _group_keys(group, "ModelBank.smoothed_tail"),
        )

    def audit(
        self,
        spec: str | int | None = None,
        group: str | Iterable[str | None] | None = None,
        *,
        table: Literal["columns", "pairs", "clock"] = "columns",
        pooled: bool = False,
    ) -> pl.DataFrame:
        """Return column, pair, or clock profiling tables from an ``audit`` spec.

        Use this method to read detailed data-quality statistics collected by
        :func:`rheon.spec.audit` (sentinel values, frozen feeds, distinct
        counts, heavy tails, duplicate columns, and clock spacing). For
        automated rule findings use :meth:`check`; for lighter input summaries
        across every spec use :meth:`describe`.

        .. rubric:: Parameters

        ``spec``
            ``audit`` spec name or integer index. Default ``None`` selects the
            bank's single ``audit`` spec.
        ``group``
            Group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` reads every group.
        ``table``
            Table to return: ``"columns"`` (default, per column), ``"pairs"``
            (per column pair, requires ``pairs=True``), or ``"clock"`` (per
            group clock spacing).
        ``pooled``
            Set ``True`` to merge all selected groups into one pooled audit
            without a ``group`` column (counts merge exactly, moments to
            rounding, bounded sketches approximately). Default ``False``.

        .. rubric:: Returns

        ``DataFrame`` led by ``spec`` with ``Int64`` counts.

        For ``table="columns"`` (``spec``, ``group``, ``column``):

        ``rows_fed``, ``count``
            Total rows fed and count of usable finite values within
            ``[-1e100, 1e100]``.
        ``null_count``, ``nan_count``, ``pos_inf_count``, ``neg_inf_count``, ``beyond_bound_count``
            Five unusable-value counts (together with ``count``, six disjoint
            counts summing to ``rows_fed``; ``beyond_bound_count`` counts
            finite magnitudes above ``1e100``).
        ``mean``, ``std``, ``skew``, ``kurtosis``, ``min``, ``max``
            Usable-value moments (``std`` with ``ddof=1``; biased sample skew
            and excess kurtosis matching SciPy).
        ``median``, ``mad``, ``robust_z``
            Exact median and MAD up to ``distinct_cap`` (t-digest beyond the
            cap, ~1% rank accuracy) and maximum robust z-score
            ``max(max - median, median - min) / (1.4826 * mad)``.
        ``n_unique``, ``approx_n_unique``
            Exact distinct usable count (null past ``distinct_cap``; ``-0``
            merged with ``0``), plus HyperLogLog++ ``approx_n_unique`` when
            ``distinct_precision`` is set (under ``pooled=True``, plain and
            clocked-window sketches merge; row windows, unclocked windows, or
            unions past ``max_state_bytes`` return null).
        ``top_value``, ``top_count``, ``second_count``, ``count_error``
            Most frequent value, top two counts, and Space-Saving error bound
            past ``distinct_cap``.
        ``longest_run``, ``equal_prev``, ``adjacent``, ``equal_by_chance``
            Longest consecutive constant run, count of equal adjacent values
            out of ``adjacent`` usable pairs, and chance repeat share
            ``sum p_v^2``.
        ``min_change``, ``min_change_count``
            Smallest nonzero adjacent step ``|x_t - x_(t-1)|`` and count of
            steps matching it within ``8 * eps`` of max magnitude.
        ``autocorr``, ``unit_root_t``
            Lag-1 autocorrelation and Dickey-Fuller constant-only t-statistic
            (above roughly ``-3`` for random walks, near ``-sqrt(n)`` for
            stationary noise, ``+inf``/``-inf`` for zero-residual slopes).

        For ``table="pairs"``: ``spec``, ``group``, ``column_a``,
        ``column_b``, ``count``, ``corr``, and ``equal``.

        For ``table="clock"`` (empty when unclocked): ``spec``, ``group``,
        ``steps``, ``duplicates`` (zero steps), ``gaps`` (steps ``>=
        gap_cap``), ``regular`` (neither), ``step_mean``, ``step_std``,
        ``step_cv``, and ``step_max`` (``Duration`` on temporal clocks,
        numeric otherwise).

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.
        ``ValueError``
            ``spec=None`` with zero or multiple ``audit`` specs, non-``audit``
            ``spec``, ``table="pairs"`` without ``pairs=True``, or unknown
            ``table``.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            audit = rp.spec.audit(
                "audit", columns=["x0", "x1"], clock="t", gap_cap=300.0, pairs=True
            )
            bank = rp.ModelBank([audit])
            holes = pl.when(pl.col("t") < 10).then(None).otherwise(pl.col("x1"))
            bank.fit(df.with_columns(x1=holes))                 # x1 null on the first 10 rows
            columns = bank.audit()                              # one row per (group, column)
            pairs = bank.audit(table="pairs")                   # one row per (group, pair)
            clock = bank.audit(table="clock")                   # one row per group
            print(columns.select("column", "rows_fed", "null_count", "count").rows())
            print(pairs.select("column_a", "column_b", "count").rows())
            print(clock.select("steps", "regular", "gaps").rows())

        .. code-block:: text

            [('x0', 400, 0, 400), ('x1', 400, 10, 390)]
            [('x0', 'x1', 390)]
            [(399, 399, 0)]

        .. rubric:: See also

        - :func:`rheon.spec.audit`, for profiling options and memory caps.
        - :meth:`check`, for automated findings drawn from these tables.
        - :meth:`describe`, for lighter statistics kept on every spec.

        .. rubric:: Notes

        Persisted in saved state and chunk-invariant. Clock steps record raw
        uncapped elapsed steps (or numeric ``session_gap`` across sessions);
        step backs reset steps under ``restart_after_step_back`` and are
        counted in :meth:`summary`'s ``clock_backwards``.
        """
        if spec is None:
            audits = [i for i, s in enumerate(self._specs) if s["model"]["type"] == "audit"]
            if len(audits) != 1:
                names = [self._specs[i]["name"] for i in audits]
                msg = (
                    f"ModelBank.audit: the bank has {len(audits)} audit specs, {names}. Name the "
                    "one to read with spec=."
                    if audits
                    else "ModelBank.audit: the bank has no audit spec. Add rheon.spec.audit(...) "
                    "to its specs."
                )
                raise ValueError(msg)
            idx = audits[0]
        else:
            idx = self._spec_index(spec, "ModelBank.audit")
        return self._native.audit(idx, _group_keys(group, "ModelBank.audit"), table, pooled)

    def vector_ar(
        self,
        spec: str | int | None = None,
        group: str | Iterable[str | None] | None = None,
        *,
        table: Literal[
            "irf", "orth_irf", "fevd", "stability", "mean", "order", "causality"
        ] = "irf",
        steps: int = 10,
        se: bool = False,
        caused: str | Iterable[str] | None = None,
        causing: str | Iterable[str] | None = None,
        kind: Literal["f", "wald", "ssr_f", "ssr_chi2", "lr"] | None = None,
    ) -> pl.DataFrame:
        """Compute structural tables from a fitted ``vector_ar`` spec's current moments.

        Use this method on a live or loaded bank to extract impulse responses,
        orthogonalized impulse responses, variance decompositions, companion
        eigenvalues, long-run means, lag-order information criteria, or
        post-hoc Granger causality tests. For raw lag coefficients use
        :meth:`coef`.

        .. rubric:: Parameters

        ``spec``
            ``vector_ar`` spec name or integer index. Default ``None`` selects
            the bank's single ``vector_ar`` spec.
        ``group``
            Group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` reads every group.
        ``table``
            Analysis table: ``"irf"`` (default), ``"orth_irf"``, ``"fevd"``,
            ``"stability"``, ``"mean"``, ``"order"``, or ``"causality"``.
        ``steps``
            Number of periods for ``"irf"`` / ``"orth_irf"`` (``0`` to
            ``steps``) and horizons for ``"fevd"`` (``1`` to ``steps``).
            Default ``10``.
        ``se``
            When ``True``, appends asymptotic standard errors (``stderr``) to
            ``"irf"`` and ``"orth_irf"``. Default ``False``.
        ``caused``, ``causing``, ``kind``
            Options for ``table="causality"``: target(s) tested as driven
            (required), target(s) whose lags are tested (default: all other
            targets), and test statistic matching
            :func:`rheon.spec.vector_ar`'s ``causality_kind``.

        .. rubric:: Returns

        ``DataFrame`` led by ``spec``, ``group``, and ``instance`` (with
        ``Φ_0 = I``, ``Φ_i = Σ_{j ≤ min(i, q)} Φ_{i-j} A_j``, and Cholesky
        ``Σ_u = P Pᵀ`` in target order):

        ``table="irf"``
            ``period``, ``response``, ``impulse``, ``value`` (and ``stderr``
            when ``se=True``): effect on ``response`` at ``period`` steps
            after a unit shock to ``impulse``, matching statsmodels
            ``irf(periods).irfs`` and ``stderr()``.
        ``table="orth_irf"``
            Same columns for ``Θ_i = Φ_i P``, a one-standard-deviation
            orthogonalized shock (matching ``orth_irfs`` and
            ``stderr(orth=True)``).
        ``table="fevd"``
            ``horizon``, ``response``, ``shock``, ``share``: share of
            ``horizon``-step prediction-error variance attributable to each
            orthogonalized shock, matching statsmodels ``fevd(periods).decomp``.
        ``table="stability"``
            ``root``, ``real``, ``imag``, ``modulus``, ``stable``: companion
            matrix eigenvalues sorted by descending modulus (reciprocals of
            statsmodels ``roots``) and stability indicator (all moduli
            ``< 1``).
        ``table="mean"``
            ``target``, ``mean``: implied long-run mean ``(I - Σ A_j)⁻¹ c``
            (null when ``I - Σ A_j`` is singular).
        ``table="order"``
            ``order``, ``aic``, ``aicc``, ``bic``, ``hqic``, ``fpe``,
            ``in_force``: information criteria per lag order using Kish's
            count, marking the active order.
        ``table="causality"``
            One row per group/instance: ``order``, ``statistic``,
            ``p_value``, ``df_num``, ``df_denom`` (null for χ² tests),
            matching statsmodels ``test_causality``.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.
        ``ValueError``
            Zero or multiple ``vector_ar`` specs when ``spec=None``,
            non-``vector_ar`` ``spec``, unidentified group fit, unknown
            ``table`` or ``kind``, invalid ``caused``/``causing`` columns, or
            ``table="mean"`` on a spec with exogenous features.

        .. rubric:: Examples

        .. code-block:: python

            import numpy as np

            rng = np.random.default_rng(5)
            a, b = [0.0], [0.0]
            for _ in range(2_000):
                a.append(0.5 * a[-1] + rng.standard_normal())
                b.append(0.3 * b[-1] + 0.4 * a[-2] + rng.standard_normal())
            df = pl.DataFrame({"a": a, "b": b})

            model = rp.spec.vector_ar("v", targets=["a", "b"], lags=1, half_life=float("inf"))
            bank = rp.ModelBank([model])
            bank.fit(df)
            irf = bank.vector_ar(table="irf", steps=2).filter(response="b", impulse="a")
            print([(p, round(v, 3)) for p, v in irf.select("period", "value").rows()])
            print(bank.vector_ar(table="stability")["stable"][0])

        .. code-block:: text

            [(0, 0.0), (1, 0.448), (2, 0.341)]
            True

        .. rubric:: See also

        - :func:`rheon.spec.vector_ar`, for spec parameters and inline
          Granger fields.
        - :meth:`coef`, for the fitted lag coefficient matrices.
        """
        who = "ModelBank.vector_ar"
        if spec is None:
            found = [i for i, s in enumerate(self._specs) if s["model"]["type"] == "vector_ar"]
            if len(found) != 1:
                names = [self._specs[i]["name"] for i in found]
                msg = (
                    f"{who}: the bank has {len(found)} vector_ar specs, {names}. Name the one "
                    "to read with spec=."
                    if found
                    else f"{who}: the bank has no vector_ar spec. Add rheon.spec.vector_ar(...) "
                    "to its specs."
                )
                raise ValueError(msg)
            idx = found[0]
        else:
            idx = self._spec_index(spec, who)

        def as_list(v: str | Iterable[str] | None) -> list[str] | None:
            if v is None:
                return None
            return [v] if isinstance(v, str) else list(v)

        return self._native.vector_ar(
            idx,
            _group_keys(group, who),
            table,
            steps,
            se,
            as_list(caused),
            as_list(causing),
            kind,
        )

    def closed_groups(self, spec: str | int | None = None, *, drop: bool = True) -> pl.DataFrame:
        """Return unread summaries for groups closed under ``group_close``, oldest first.

        Use this method in chunk loops when specs configure ``group_close`` so
        completed group Grams and fits are harvested while live memory stays
        bounded. To stream closed rows directly to a file, pass
        ``closed_groups=`` to :meth:`fit_predict_batches` or
        ``lf.rheon.fit_predict``; for still-open groups use :meth:`gram`.

        .. rubric:: Parameters

        ``spec``
            Spec name or integer index. Default ``None`` reads every spec.
        ``drop``
            When ``True`` (default), removes returned rows from the internal
            queue; when ``False``, peeks without removing.

        .. rubric:: Returns

        ``DataFrame`` with one row per ``(group, instance)`` (and per Gram
        under ``target_gaps="own_rows"``). Common columns: ``spec``, ``group``,
        ``instance``, ``half_life``, ``lam``, ``session`` (session value under
        ``"session"``, null under ``"monotone"``), ``weight_sum``, ``n_kish``,
        ``rows_fed``, ``rows_learned``, ``clock_min``, ``clock_max``, and
        ``coef``. Model-specific blocks (null on other kinds):

        .. list-table::
           :header-rows: 1
           :widths: 24 36 40

           * - model kind
             - columns
             - contents
           * - Gram models (``ewridge``, ``lasso``, ``ew_cov``)
             - ``columns``, ``means``, ``comoments``, ``targets``,
               ``target_means``, ``target_vars``, ``target_weights``,
               ``target_n_kish``, ``cross_moments``, ``means_by_target``,
               ``cross_centered``
             - packed upper-triangular ``comoments`` and row-major target
               arrays; pass any row to :func:`rheon.gram.from_row` to recover
               the exact :meth:`gram` dict
           * - ``ew_cov`` with ``lags``
             - ``lags``, ``lag_comoments``
             - flattened row-major ``L * k * k`` lagged cross-moments
           * - ``ew_cov`` with ``pca``
             - ``eig_vals``, ``eig_vecs``
             - sign-aligned to the previous closed row of the same
               ``(spec, instance)`` (or same group under ``"session"``)
           * - ``rcov``
             - ``rcov``, ``rcorr``, ``rcov_n``, ``rcov_kind``,
               ``rcov_bandwidth_used``, ``rcov_omega2``, ``rcov_iv_sparse``,
               ``rcov_iq``, ``rcov_psd_repaired``
             - per-block realized covariance fields (:func:`rheon.spec.rcov`)
           * - ``marginal``
             - ``pair_*``
             - :meth:`marginal` columns transposed into per-row lists
               (nested lists when ``lags`` or ``bins`` are set, requiring
               Parquet or IPC rather than CSV)

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``ValueError``
            ``spec=None`` and closing specs use incompatible clock dtypes
            (leaves the queue intact).

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            blocks = rp.spec.ew_cov(
                "cov", features=["x0", "x1"], lam=1.0, group="block", group_close="monotone"
            )
            by_block = df.with_columns(block=pl.int_range(pl.len()) // 100)   # 4 blocks of 100 rows
            bank = rp.ModelBank([blocks])
            bank.fit(by_block)
            closed = bank.closed_groups()               # blocks 0 to 2: block 3 is still open
            print(closed.select("group", "rows_fed").rows())
            g = rp.gram.from_row(closed.head(1))        # block 0's sums, as gram() gives them
            print(g["comoments"].shape)

        .. code-block:: text

            [('0', 100), ('1', 100), ('2', 100)]
            (2, 2)

        .. rubric:: See also

        - :meth:`fit_predict_batches`, for automatic ``closed_groups=`` export.
        - :func:`rheon.gram.from_row`, to expand packed Gram rows.
        - `Close groups and read each one's row
          <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/close-groups.md>`__.

        .. rubric:: Notes

        Under ``group_close="monotone"`` a group closes when a strictly larger
        key arrives; under ``"session"`` when a group's session changes. Live
        model state is freed immediately on close, while unread closed rows
        remain queued (and persist across :meth:`save` / :meth:`load`) until
        drained. :meth:`predict` never closes groups.
        """
        idx = None if spec is None else self._spec_index(spec, "ModelBank.closed_groups")
        return self._native.closed_groups(idx, drop)

    def check(
        self, spec: str | int | None = None, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return data-quality and readiness findings across the bank, worst severity first.

        Use this method after a first pass over your data (or on a loaded
        bank) to catch missing columns, constant or collinear features, one
        value that holds most of a column's spread, leakage, step backs,
        unready models, and delayed conformal instability. Add an
        :func:`rheon.spec.audit` spec to also check for sentinels, frozen
        feeds, unit roots, heavy tails, duplicate columns, and clock
        irregularities.

        .. rubric:: Parameters

        ``spec``
            Spec name or integer index. Default ``None`` checks every spec.
        ``group``
            Group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` checks every group.

        .. rubric:: Returns

        ``DataFrame`` with one row per finding sorted by ``severity``,
        ``spec``, :meth:`groups` order, ``code``, and ``column`` (empty when
        no rows have been fed):

        ``severity``
            ``Enum(["error", "warning", "info"])`` ordered worst first.
        ``code``
            Stable ``String`` identifier from the tables below.
        ``spec``, ``group``, ``column``
            Spec name, group key (null for spec-wide ``not_checked``), and
            relevant input column (null when group-wide).
        ``value``, ``threshold``
            Measured statistic and crossed threshold (null for ``withheld``
            and ``not_checked``).
        ``message``
            Actionable diagnosis ending with a link to ``docs/DATA-QUALITY.md#<code>``.

        Codes checked across every spec:

        .. list-table::
           :header-rows: 1
           :widths: 18 10 72

           * - code
             - severity
             - fires when
           * - ``nothing_learned``
             - error
             - rows were fed but zero rows were learned (names the column most
               often unusable)
           * - ``missing``
             - warning
             - feature or weight unusable on ``>= 10%`` of rows (``error`` at
               100%); ``info`` when a target is null on ``>= 50%`` of rows
           * - ``few_learned``
             - warning
             - more than half of fed rows were skipped for unusable features
               or weights
           * - ``constant``
             - error, warning
             - a target (``error``) or feature (``warning``) had zero spread
           * - ``level_over_spread``
             - warning, info
             - feature ``|mean| / std`` exceeds the uncentered model limit
               (see Notes), or ``>= 1e6`` (``info``) on centered models
           * - ``scales_apart``
             - warning
             - widest-to-narrowest feature spread ratio exceeds the model's
               scale-sensitivity limit (see Notes)
           * - ``ridge_shrinks``
             - warning
             - unstandardized ``ewridge``, ``huber``, ``quantile``, or
               ``expectile`` at ``ridge_scale="mean"`` has smallest
               ``ridge / var >= 0.25``
           * - ``collinear``
             - warning
             - max VIF or design condition index exceeds ``30`` on ``ewridge``
               or ``lasso`` (``info`` on ``ew_cov``), using correlation matrix
               with intercept or Belsley's uncentered index without
               (:func:`rheon.gram.condition`)
           * - ``leakage``
             - warning
             - ``|corr(feature, target)| >= 0.9999`` in a Gram or ``marginal``
           * - ``step_back``
             - warning
             - clock stepped back (reset under ``restart_after_step_back`` or
               skipped under ``on_step_back="skip"``)
           * - ``resets``
             - info
             - model reset via ``session_gap="reset"`` or step back
           * - ``few_rows``
             - warning
             - regression learned fewer rows than its coefficient count
           * - ``group_sizes``
             - info
             - largest group learned at least ``100x`` as many rows as the
               smallest group
           * - ``never_settled``
             - warning
             - ``settled_frac < 0.5`` (under one half-life of elapsed clock)
           * - ``below_min_weight``
             - warning
             - projected ``weight_sum_settled`` lies below ``min_weight``
           * - ``withheld``
             - warning
             - last non-skipped row withheld predictions (names reason)
           * - ``low_support``
             - warning
             - minimum coefficient data share ``< 0.5`` on a feature not
               already flagged constant, collinear, or ridge-shrunk
           * - ``dominant_value``
             - warning, info
             - with ``x`` the value farthest from the mean of a column's ``n``
               values and ``m2`` their squared deviations, ``R = (x - mean)^2 n
               / ((n - 1) m2)`` exceeds ``0.5`` and Grubbs' p, ``n P(|T_{n-2}| >
               t)`` at ``t^2 = (n - 2) R / (1 - R)``, is under the normal tail
               at 5 (``warning`` from ``R >= 0.9``); ``info`` also where every
               value but one is the same and that one lies outside the range
               the column takes over the spec's other groups, or there is none
               to read
           * - ``solve_failures``
             - warning, info
             - :meth:`solve_failures` ``> 0`` (``warning``), or ``lasso`` cap
               hits significantly above 5% of solves (``info``)
           * - ``conformal_delay``
             - warning
             - fixed numeric ``conformal_rate`` with delayed rows reaches
               feedback loop gain ``rate * g(alpha) * n >= 1.0``
           * - ``not_checked``
             - info
             - NumPy is absent so Gram checks (``collinear`` and ``leakage``)
               could not run
           * - ``past_limit``
             - warning
             - a ``tobit`` target lies strictly past a fixed ``left`` or
               ``right`` limit, so each such row is read as censored there
           * - ``crossed_bracket``
             - warning
             - a ``tobit`` bracket's ``lower_bound`` is above its
               ``upper_bound`` on some rows, which teach nothing
           * - ``row_kinds``
             - info
             - the share of a ``tobit`` target's rows read as exact, at or
               past each limit, and between a bracket's two ends

        Additional codes checked on :func:`rheon.spec.audit` specs (where
        ``missing`` is ``info``/``error`` and ``constant`` is ``warning``):

        .. list-table::
           :header-rows: 1
           :widths: 18 10 72

           * - code
             - severity
             - fires when
           * - ``sentinel``
             - warning, info
             - column contains ``±inf`` or ``|x| > 1e100`` (``warning``), NaN
               (``info``), or a single value accounts for ``>= 1%`` of usable
               rows and ``>= 5x`` any other value (excluding ``<= 10`` unique
               or frozen columns)
           * - ``frozen``
             - warning
             - excess adjacent repeats exceed smallest-step moves by ``>= 5``
               standard errors on a non-coarse-grid column
           * - ``few_values``
             - info
             - ``<= 10`` distinct values with Good-Turing unseen probability
               ``<= 0.05``
           * - ``random_walk``
             - warning
             - lag-1 slope ``t > 1.96`` and Dickey-Fuller statistic above
               MacKinnon (2010) 1% finite-sample critical value
           * - ``heavy_tails``
             - info
             - excess kurtosis ``>= 5`` or maximum robust z-score ``>= 10``
           * - ``duplicate``
             - warning
             - two columns correlate at ``|corr| >= 0.999`` (``pairs=True``)
           * - ``duplicate_stamps``
             - info
             - consecutive rows share an identical clock value
           * - ``gaps``
             - info
             - at least one clock step reaches ``gap_cap``
           * - ``irregular_clock``
             - info
             - regular clock steps have coefficient of variation ``>= 0.5``

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge(
                "ridge", targets=["y"], features=["x0", "x1", "x2"], half_life=100.0
            )
            bank = rp.ModelBank([spec])
            bank.fit(df.with_columns(x2=pl.lit(1.0)))           # x2 made constant
            problems = bank.check()                             # the worst first
            print(problems.select("severity", "code", "column").rows())

        .. code-block:: text

            [('warning', 'constant', 'x2')]

        Filter out informational rows with
        ``problems.filter(pl.col("severity") != "info")``.

        .. rubric:: See also

        - `Data quality
          <https://github.com/rheon-dev/rheon/blob/main/docs/DATA-QUALITY.md>`__,
          for remedies and code recipes for every code.
        - :meth:`summary`, :meth:`describe`, and :meth:`audit`, the underlying
          state tables.
        - :func:`rheon.spec.audit`, for standalone column profiling.

        .. rubric:: Notes

        Reads only existing state tables (:meth:`summary`, :meth:`describe`,
        :meth:`solve_failures`, :meth:`last_row`, :meth:`gram`,
        :meth:`marginal`, :meth:`audit`), adding zero work during streaming
        and matching on loaded banks. Groups already freed by ``group_close``
        are not checked.

        Per-model ``level_over_spread`` and ``scales_apart`` limits (calibrated
        to at most 0.05 out-of-sample R² loss; guarded by 5-sigma finite-sample
        tests and exact F/t Gram significance tests so small groups stay
        quiet):

        .. list-table::
           :header-rows: 1

           * - model
             - level limit
             - spread-ratio limit
           * - ``ftrl``, ``standardize=False``
             - 0.5
             - 1.5
           * - ``ftrl``, ``fit_intercept=False``
             - 1
             - none
           * - ``kalman``, ``standardize=False``
             - 2
             - 2
           * - ``sgd``, ``standardize=False``
             - 3
             - 3
           * - ``pa``, ``standardize=False``
             - 3
             - 2
           * - ``kalman``, ``fit_intercept=False``
             - 15
             - none
           * - ``sgd``, ``fit_intercept=False``
             - 2
             - none
           * - ``pa``, ``fit_intercept=False``
             - 15
             - none
           * - ``glm`` (default ``standardize=True``)
             - 1e6
             - none
           * - ``glm``, ``standardize=False``
             - 1e6
             - 15
           * - ``glm``, ``standardize=None``
             - 10
             - none
           * - ``glm``, ``fit_intercept=False`` (``standardize=True`` or ``None``)
             - 8
             - none
           * - ``rls`` with ``delta`` above 0
             - ``0.9 * sqrt(W / delta_left)``
             - 30
           * - ``expectile``, ``fit_intercept=False`` (default ``standardize=True``)
             - 250
             - 1e6
           * - ``expectile``, ``fit_intercept=False`` (``standardize=False`` or ``ridge=0``)
             - 1e6
             - 1e6
        """
        from rheon.polars._check import check

        return check(self, spec, group)

    def solve_failures(
        self, spec: str | int | None = None, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return counts of jittered solves, failed factorizations, or capped iterations per model.

        Use this method to identify groups with collinear features,
        insufficient rows, or non-convergent refits or seeding. For every
        summary count together, use :meth:`summary`.

        .. rubric:: Parameters

        ``spec``
            Spec name or integer index. Default ``None`` reads every spec.
        ``group``
            Group key string or iterable of keys (``[None]`` for the null
            group). Default ``None`` reads every group.

        .. rubric:: Returns

        ``DataFrame`` with columns ``spec``, ``group``, and
        ``solve_failures`` (``Int64``) in spec order and :meth:`groups` order:

        ``ewridge``, ``huber``, ``quantile``, ``expectile``
            Solves needing diagonal jitter or retaining prior coefficients,
            plus refits hitting their pass limit (200 on ``huber`` and
            ``quantile``, 50 on ``expectile``).
        ``sgd(loss="huber")``, ``marginal``
            Targets whose initial Huber or bin refit hit its 200-pass limit.
        ``lasso``
            Coordinate-descent passes hitting ``max_iter`` before meeting
            ``tol`` (excusing early warm-up Grams whose Kish size is too
            small for even independent features to converge within
            ``max_iter``, unless ``max_iter < ln(1/tol) / 2``).
        ``kmeans``, ``hmm``
            ``"lloyd"`` seeding runs still moving points after 300 passes,
            plus ``hmm`` rows whose state densities could not be evaluated.
        ``ew_class``, ``bocpd``
            Rows where class covariance factorization (``ew_class``) or
            predictive density evaluation (``bocpd``) failed.

        Other models report ``0``.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` names a spec not in this bank.
        ``IndexError``
            ``spec`` index is out of range.
        ``TypeError``
            ``group`` is not a string, iterable of strings/``None``, or
            ``None``.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit(df)
            print(bank.solve_failures().rows())                 # no solve needed help

        .. code-block:: text

            [('ridge', '', 0)]

        .. rubric:: See also

        - :meth:`summary`, which includes ``solve_failures``.
        - :meth:`check`, which surfaces nonzero failure counts.
        - :meth:`coef`, for the resulting fits.

        .. rubric:: Notes

        Near-singular solves retry with increasing diagonal jitter, each refused
        try counted, and retain prior coefficients if no try factorizes, so
        solves never silently emit NaN. On ``lasso``, each full pass shrinks error by roughly
        ``1 - 2 * lmin``, where ``lmin = (1 - sqrt(k / dof)) ** 2`` for
        independent features; cap hits past the corresponding effective-row
        threshold indicate correlated features or insufficient window size.
        """
        names = self._native.spec_names()
        picked = (
            range(len(names))
            if spec is None
            else [self._spec_index(spec, "ModelBank.solve_failures")]
        )
        wanted = _group_keys(group, "ModelBank.solve_failures")
        native = self._native.solve_failures()
        rows = [
            (names[i], key, count)
            for i in picked
            for key, count in native[i]
            if wanted is None or key in wanted
        ]
        return pl.DataFrame(
            rows,
            schema={"spec": pl.String, "group": pl.String, "solve_failures": pl.Int64},
            orient="row",
        )

    @property
    def output_fields(self) -> dict[str, list[str]]:
        """Mapping from each spec name to its output column's ordered field names.

        Matches :func:`rheon.spec.output_fields` for each spec before any rows
        are fed. Calling ``bank.output_fields()`` raises ``TypeError`` because
        it is a property.
        """
        return _CalledDict(
            zip(self._native.spec_names(), self._native.output_fields(), strict=True)
        )

    @renamed_keywords("ModelBank.save", {"path": "file"})
    def save(self, file: str | os.PathLike[str] | IO[bytes]) -> None:
        """Write the bank's complete state to a portable binary state file.

        Use this method to persist learned state for resuming or serving
        across supported OSes. For in-memory bytes use :meth:`save_bytes`; for
        human-readable inspection outside rheon use :meth:`write_json`.

        State files written by this release load in this release and every
        later release, including formula targets and their held window rows,
        because files are schema-versioned with backward-compatible loaders.

        .. rubric:: Parameters

        ``file``
            Destination path (written atomically via temp file + sync +
            rename) or binary writable file object (such as ``open(..., "wb")``
            or ``io.BytesIO``).

        .. rubric:: Raises

        ``OSError``
            Path cannot be written (e.g. ``FileNotFoundError``,
            ``PermissionError``); any existing file stays untouched.
        ``TypeError``
            ``file`` is not a path or binary writable stream.
        ``ValueError``
            Bank is broken after a partial-chunk failure (:attr:`is_broken`).
        ``RuntimeError``
            A learning call is concurrently in flight on another thread.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit_predict(df)
            bank.save("bank.state")                       # a path, replaced safely
            print(rp.ModelBank.load("bank.state").rows_fed)

        .. code-block:: text

            400

        .. rubric:: See also

        - :meth:`load`, to restore the saved bank.
        - :meth:`save_bytes` and :meth:`write_json`, for bytes and JSON
          exports.
        - `Resume from a saved state
          <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/resume-from-a-saved-state.md>`_.

        .. rubric:: Notes

        States serialize as versioned MessagePack, and a state saved in one
        release loads in every later release. Path writes sync the
        temporary file before atomic rename, ensuring readers never see a
        truncated file. On Unix, ``save`` does not fsync the parent directory
        after rename; when durability across sudden power loss is required,
        sync the parent directory, use
        :func:`rheon.polars.stream.save_checkpoint`, or use the ``rheon``
        command line.
        """
        if isinstance(file, (str, os.PathLike)):
            self._native.save(os.fspath(file))
            return
        if not callable(getattr(file, "write", None)):
            msg = (
                "ModelBank.save: file must be a path or a file object opened for binary "
                f"writing, but it is of type {type(file).__name__}. Pass a path, or a file opened "
                "with 'wb'."
            )
            raise TypeError(msg)
        if isinstance(file, io.TextIOBase):
            msg = (
                "ModelBank.save: file is open for text, but a state is bytes. Open the file "
                "with 'wb', pass an io.BytesIO, or pass a path."
            )
            raise TypeError(msg)
        file.write(bytes(self._native.save_bytes()))

    def save_bytes(self) -> bytes:
        """Serialize the bank's complete state to portable MessagePack bytes.

        Use this method to store state in databases, caches, or object stores,
        and restore with :meth:`load_bytes`. Pickle and ``copy.deepcopy``
        serialize banks through these bytes.

        .. rubric:: Returns

        ``bytes``: serialized state identical to what :meth:`save` writes.

        .. rubric:: Raises

        ``RuntimeError``
            A learning call is concurrently in flight on another thread.
        ``ValueError``
            Bank is broken after a partial-chunk failure (:attr:`is_broken`).

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit_predict(df)
            blob = bank.save_bytes()                     # to keep wherever bytes can be kept
            print(rp.ModelBank.load_bytes(blob).rows_fed)

        .. code-block:: text

            400

        .. rubric:: See also

        - :meth:`load_bytes`, to restore from bytes.
        - :meth:`save`, to write atomically to a file.
        """
        return bytes(self._native.save_bytes())

    @overload
    def write_json(self, file: None = None, *, pretty: bool = True) -> str: ...

    @overload
    def write_json(
        self, file: str | os.PathLike[str] | IO[str] | IO[bytes], *, pretty: bool = True
    ) -> None: ...

    def write_json(
        self,
        file: str | os.PathLike[str] | IO[str] | IO[bytes] | None = None,
        *,
        pretty: bool = True,
    ) -> str | None:
        """Export the bank's state as human-readable JSON.

        Use this method to inspect, diff, or pass state to external tools.
        JSON is an export format only; use :meth:`save` and :meth:`load` for
        resumable state files.

        .. rubric:: Parameters

        ``file``
            Output path, text or binary writable file object (UTF-8), or
            ``None`` (default) to return the JSON string directly. Paths are
            written directly without atomic rename.
        ``pretty``
            Indent JSON across multiple lines when ``True`` (default), or emit
            compact single-line JSON when ``False``.

        .. rubric:: Returns

        JSON ``str`` when ``file`` is ``None``, else ``None``. Non-finite
        floats encode losslessly as ``"nan"``, ``"-nan"``, ``"nan:0x<hex>"``,
        ``"inf"``, and ``"-inf"``.

        .. rubric:: Raises

        ``ValueError``
            Round-trip MessagePack verification fails, or the bank is broken.
        ``TypeError``
            ``file`` is not a path, file object, or ``None``.
        ``OSError``
            Path cannot be written.
        ``RuntimeError``
            A learning call is concurrently in flight on another thread.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            import json

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit_predict(df)
            state = json.loads(bank.write_json())     # the state, as Python objects
            bank.write_json("bank.json")               # the same text, in a file
            print(state["rows_fed"], [s["name"] for s in state["specs"]])

        .. code-block:: text

            400 ['ridge']

        .. rubric:: See also

        - :meth:`save`, to write a reloadable binary state file.

        .. rubric:: Notes

        Every JSON export is round-tripped back to MessagePack internally and
        compared byte for byte against the live state before returning.
        """
        text = str(self._native.save_json_string(pretty))
        if file is None:
            return text
        if isinstance(file, (str, os.PathLike)):
            Path(file).write_text(text, encoding="utf-8")
        elif isinstance(file, io.TextIOBase):
            file.write(text)
        elif callable(getattr(file, "write", None)):
            # A binary file object, or one that does not say which: bytes, as
            # UTF-8, and the text where it takes no bytes.
            writer: Any = file
            try:
                writer.write(text.encode("utf-8"))
            except TypeError:
                writer.write(text)
        else:
            msg = (
                "ModelBank.write_json: file must be a path, a file object or None, but it is "
                f"of type {type(file).__name__}. Pass a path or a file object, or None to get the "
                "text back."
            )
            raise TypeError(msg)
        return None

    to_json = renamed_method("ModelBank", "to_json", "write_json")
    save_json = renamed_method("ModelBank", "save_json", "write_json")

    @classmethod
    @renamed_keywords("ModelBank.load", {"path": "source"})
    def load(
        cls,
        source: str | os.PathLike[str] | bytes | IO[bytes],
        specs: Iterable[dict[str, Any]] | None = None,
        *,
        threads: int | None = None,
        max_total_bytes: float | None = None,
    ) -> ModelBank:
        """Load a bank from a state file, binary stream, or serialized bytes.

        Use this method to resume learning or serve predictions from a state
        written by :meth:`save` or :meth:`save_bytes` on any supported OS. The
        state carries its specs, so ``specs`` is optional unless you want to
        assert an exact match. Cap validation (``max_total_bytes`` and each
        spec's ``max_state_bytes``) runs before allocating model state.

        .. rubric:: Parameters

        ``source``
            File path, serialized ``bytes``/``bytearray``/``memoryview``, or
            binary readable stream (such as ``open(..., "rb")`` or
            ``io.BytesIO``).
        ``specs``
            Optional expected specs. When provided, load fails if the saved
            specs differ, except that ``max_state_bytes`` may be changed for
            the new run (refused if existing group state already exceeds the
            new cap). Default ``None`` accepts the saved specs as stored.
        ``threads``
            Worker thread count for the loaded bank (not persisted in state
            files). Default ``None`` uses shared bank threads.
        ``max_total_bytes``
            Total byte cap for the loaded bank (not persisted in state files;
            checked against each spec's ``max_state_bytes`` and the loaded
            state before allocating models). Default ``None`` uses the soft
            1 GiB warning threshold.

        .. rubric:: Returns

        Restored :class:`ModelBank` ready to resume from the next row or serve
        via :meth:`predict`.

        .. rubric:: Raises

        ``OSError``
            Path cannot be read (e.g. ``FileNotFoundError``).
        ``TypeError``
            ``source`` is invalid or yields text instead of bytes, or
            ``threads`` is not an integer.
        ``ValueError``
            Invalid or corrupt envelope, unsupported schema version (newer
            than :func:`rheon.schema_version` or older than 1.0's schema),
            inconsistent state shapes, mismatched ``specs``, invalid
            ``threads``, ``max_state_bytes > max_total_bytes``, or loaded
            state exceeding ``max_state_bytes`` or ``max_total_bytes``.

        .. rubric:: Examples

        This code reads ``df`` and ``today`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            saved = rp.ModelBank([spec])
            saved.fit_predict(df)
            saved.save("bank.state")

            bank = rp.ModelBank.load("bank.state", specs=[spec])   # refused if the specs differ
            bank.fit_predict(today)                                # and the stream goes on
            print(bank.rows_fed)

        .. code-block:: text

            800

        .. rubric:: See also

        - :meth:`save`, to write the state file.
        - :meth:`load_bytes`, to load directly from bytes.
        - :meth:`skip_learned`, to drop overlapping rows before resuming.
        - `Resume from a saved state
          <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/resume-from-a-saved-state.md>`_.

        .. rubric:: Notes

        State files validate magic bytes, schema versions, and internal vector
        dimensions against specs, but carry no cryptographic checksum; keep an
        external checksum if bit-rot detection is required.
        """
        threads = _check_threads(threads)
        if isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
        elif isinstance(source, (str, os.PathLike)):
            data = Path(source).read_bytes()
        elif callable(getattr(source, "read", None)):
            data = source.read()
            if not isinstance(data, (bytes, bytearray)):
                msg = (
                    "ModelBank.load: the file object gave an object of type "
                    f"{type(data).__name__}, not bytes. Open the file in binary mode ('rb')."
                )
                raise TypeError(msg)
            data = bytes(data)
        else:
            msg = (
                "ModelBank.load: source must be a path, bytes or a file object opened for "
                f"binary reading, but it is of type {type(source).__name__}. Pass one of those."
            )
            raise TypeError(msg)
        # One frame more than `load_bytes`: the keyword forwarding's.
        return cls._load_bytes(data, specs, threads=threads, max_total_bytes=max_total_bytes)

    @classmethod
    def load_bytes(
        cls,
        data: bytes,
        specs: Iterable[dict[str, Any]] | None = None,
        *,
        threads: int | None = None,
        max_total_bytes: float | None = None,
    ) -> ModelBank:
        """Load a bank from serialized bytes returned by :meth:`save_bytes`.

        Use this method to restore state from in-memory stores or databases;
        :meth:`load` also accepts bytes with identical validation, including
        pre-allocation ``max_total_bytes`` and ``max_state_bytes`` checks.

        .. rubric:: Parameters

        ``data``
            ``bytes``, ``bytearray``, or ``memoryview`` produced by
            :meth:`save_bytes`.
        ``specs``
            Optional expected specs verified as in :meth:`load`. Default
            ``None``.
        ``threads``
            Worker thread count for the loaded bank (:class:`ModelBank`).
        ``max_total_bytes``
            Total byte cap enforced before model allocation (:class:`ModelBank`).

        .. rubric:: Returns

        Restored :class:`ModelBank`.

        .. rubric:: Raises

        ``TypeError``
            ``data`` is not ``bytes``, ``bytearray``, or ``memoryview``, or
            ``threads`` is not an integer.
        ``ValueError``
            All validation, version, spec-mismatch, and memory-cap errors
            raised by :meth:`load`.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit_predict(df)
            again = rp.ModelBank.load_bytes(bank.save_bytes(), specs=[spec])
            print(again.rows_fed)

        .. code-block:: text

            400

        .. rubric:: See also

        - :meth:`save_bytes`, to serialize a bank to bytes.
        - :meth:`load`, to load from a file path, binary stream, or bytes.
        """
        # Bytes-like, as `load` takes it; anything else named here, where
        # pyo3's text named neither the call nor the argument (review fable2, Y4).
        if isinstance(data, (bytearray, memoryview)):
            data = bytes(data)
        elif not isinstance(data, bytes):
            msg = (
                "ModelBank.load_bytes: data must be the bytes save_bytes gave, but it is of type "
                f"{type(data).__name__}. Pass bytes, or pass a path or a file object to "
                "ModelBank.load."
            )
            raise TypeError(msg)
        return cls._load_bytes(
            data, specs, threads=_check_threads(threads), max_total_bytes=max_total_bytes
        )

    @classmethod
    def _load_bytes(
        cls,
        data: bytes,
        specs: Iterable[dict[str, Any]] | None,
        threads: int | None = None,
        max_total_bytes: float | None = None,
    ) -> ModelBank:
        """:meth:`load_bytes`, for each public method that loads."""
        specs_json = _json(list(specs)) if specs is not None else None
        native = _native.ModelBank.load_bytes(data, specs_json, threads, max_total_bytes)
        return cls._wrap(native)

    @classmethod
    def _wrap(cls, native: Any) -> ModelBank:
        obj = cls.__new__(cls)
        obj._native = native
        # The state file carries the specs; they come back as the same dicts
        # the builders made.
        obj._specs = _from_json(native.specs_json())
        return obj


#: A temporal clock's physical value in nanoseconds, per unit, as the bank
#: reads it (a ``Date`` counts days).
_NANOS_PER = {"ms": 1_000_000, "us": 1_000, "ns": 1}
_NANOS_PER_DAY = 86_400 * 1_000_000_000


def _refuse_a_clock_that_may_start_again(specs: list[dict[str, Any]]) -> None:
    """`skip_learned` places a row by its group's last clock, which is a place
    in the stream only while a group's clock never goes back. Refuse the first
    spec whose settings let it start again, unless the caller has declared
    that this stream's clock runs on (the command line's `Bank::learned`
    gives the same refusal)."""
    for spec in specs:
        # Under group_close=["idle"] a row behind the newest clock is refused
        # across the spec's groups, so no group's clock starts again lower.
        if spec.get("clock") is None or _closes_idle(spec):
            continue
        if spec.get("session") is not None:
            setting = f"session={spec['session']!r}"
            how = "a session change"
        elif spec.get("restart_after_step_back") is not None:
            setting = "restart_after_step_back"
            how = "a step back larger than restart_after_step_back"
        else:
            continue
        name = spec["name"]
        msg = (
            f'ModelBank.skip_learned: spec "{name}" sets {setting}, so a group\'s clock '
            f"may start again lower at {how}, and then its last clock is not a place in the "
            "stream: the rows after it are not the rows the bank has not learned. If, within "
            "each group, the clock never goes back (a timestamp that runs on across sessions), "
            "pass clock_runs_on=True. Otherwise filter the input before the bank on a column "
            "that orders the whole stream, such as a date or a row number."
        )
        raise ValueError(msg)


def _refuse_a_flag_without_order(specs: list[dict[str, Any]]) -> None:
    """A group ``group_close=["flag"]`` closed is gone from the bank with its
    last clock; only ``"idle"`` beside it keeps the newest clock the spec has
    read, under an order across groups, that places such a group's rows (the
    command line's ``Bank::learned`` gives the same refusal)."""
    for spec in specs:
        if spec.get("clock") is None or not _closes(spec, "flag") or _closes(spec, "idle"):
            continue
        name = spec["name"]
        msg = (
            f'ModelBank.skip_learned: spec "{name}" sets group_close=["flag"] without "idle", '
            "so a group a flag closed is gone from the bank with its last clock, and its rows "
            'cannot be told from a new group\'s. Add "idle" with group_idle, which holds the '
            "spec's rows in clock order across its groups and keeps the newest clock it has "
            "read. Otherwise filter the input before the bank on a column that orders the "
            "whole stream, such as a date or a row number."
        )
        raise ValueError(msg)


def _closes(spec: dict[str, Any], word: str) -> bool:
    """Whether a spec's ``group_close`` names ``word``."""
    close = spec.get("group_close")
    return close == word or (isinstance(close, list) and word in close)


def _closes_idle(spec: dict[str, Any]) -> bool:
    """Whether a spec closes a group its clock has left behind
    (``group_close=["idle"]``)."""
    close = spec.get("group_close")
    return close == "idle" or (isinstance(close, list) and "idle" in close)


class _Verdict(NamedTuple):
    """One spec's reading of each row against its groups' last clocks
    (:meth:`ModelBank.skip_learned`): four exclusive, never-null booleans, at
    most one true a row, none when the spec reads no clock for it."""

    #: Strictly before the group's last clock: the bank is past the row.
    before: pl.Expr
    #: After the last clock, in a group the spec has not seen, or on a null
    #: clock: kept for the bank to judge.
    new: pl.Expr
    #: At the last clock, with a weight the spec learns from.
    tied: pl.Expr
    #: At the last clock with weight 0: it learns nothing and counts in no
    #: clock, so replaying it is harmless.
    tied_at_zero: pl.Expr


def _unlearned(
    name: str,
    clock: str,
    group: str | None,
    weight: str | None,
    groups: list[tuple[str | None, float | None, int | None, int | None]],
    schema: pl.Schema,
    mark: tuple[str | None, bool] | None = None,
    floor: tuple[float | None, int | None, int | None] | None = None,
) -> _Verdict:
    """One spec's :class:`_Verdict` of each row of its input. ``mark`` is a
    monotone close's largest group key read, and whether the keys order as
    numbers: a group below it was learned and closed. ``floor`` is, under
    ``group_close=["idle"]``, the newest clock of a row of weight above 0
    the spec has read: its rows of weight above 0 are in clock order across
    groups, so every row before it was read, a closed group's included."""
    for column, role in ((clock, "clock"), (group, "group")):
        if column is not None and column not in schema:
            msg = (
                f'spec "{name}": {role} column {column!r} is not in the input. Pass an input '
                f"with the {role} column the spec reads."
            )
            raise ColumnNotFoundError(msg)
    dtype = schema[clock]
    value: pl.Expr
    # A temporal column is compared in its own unit, its physical integer
    # against the saved nanoseconds scaled down: `v * per > last` is
    # `v > last // per` for integers, and scaling the column up instead
    # wrapped past 2262 in polars arithmetic, so such a row was dropped
    # where the bank refuses it by name (review 2026-09-28).
    per = 1
    if dtype == pl.Date:
        per = _NANOS_PER_DAY
        value = pl.col(clock).cast(pl.Int64)
    elif isinstance(dtype, pl.Datetime | pl.Duration):
        per = _NANOS_PER[dtype.time_unit or "us"]
        value = pl.col(clock).cast(pl.Int64)
    elif dtype.is_numeric():
        value = pl.col(clock).cast(pl.Float64)
    else:
        msg = (
            f'spec "{name}": clock column {clock!r} has dtype {dtype}, which is not a clock. '
            "Pass the clock as a number, a Date, a Datetime or a Duration."
        )
        raise WrongTypeError(msg)
    temporal = not dtype.is_numeric()
    lasts: dict[str | None, float | int] = {}
    # A frame coarser than the bank's nanoseconds has no value at a last
    # clock between two of its steps: `v * per < last` is `v < ceil(last /
    # per)`, so a row there is before it, and `v * per == last` only where
    # `per` divides `last`. Read at the floor alone, the row a step below
    # was taken as tied: kept beside a spec that had not seen it, and then
    # refused for stepping back (review 2026-12-05, IMP-23).
    ceilings: dict[str | None, float | int] = {}
    whole = True
    for key, number, nanos, integer in groups:
        if number is None and nanos is None and integer is None:
            continue
        if (nanos is not None) != temporal:
            was, now = ("temporal", "numeric") if nanos is not None else ("numeric", "temporal")
            msg = (
                f'spec "{name}": clock column {clock!r} is {now} in the frame, but it was {was} '
                f"in the bank. Cast the clock back to the {was} type the bank learned it as."
            )
            raise WrongTypeError(msg)
        seen: float | int
        if nanos is not None:
            seen = nanos // per
            ceilings[key] = -(-nanos // per)
        elif integer is not None:
            seen = integer
        else:
            assert number is not None
            seen = number
            whole = False
        lasts[key] = seen
    # An integer clock the bank held as one is compared in integers (task
    # 200): as doubles, two epoch nanoseconds near 1.8e18 a step apart tie,
    # and the later row was dropped as learned. A value past an `Int64` is
    # kept, null, for the bank to refuse by name.
    integer_clock = dtype.is_integer() and whole
    if integer_clock:
        value = pl.col(clock).cast(pl.Int64, strict=False)
    elif not temporal:
        lasts = {k: float(v) for k, v in lasts.items()}
    kind: type[pl.DataType] = pl.Int64 if temporal or integer_clock else pl.Float64
    keys = pl.col(group) if group is not None else pl.lit(None)
    if group is not None:
        keyed = schema[group]
        if isinstance(keyed, pl.Datetime) and keyed.time_zone is not None:
            # The bank keys a zoned Datetime by its instant, the UTC wall
            # time without the zone; cast to text, the zone's own wall time
            # and offset matched no key (review 2026-10-05, PA4b).
            keys = keys.cast(pl.Datetime(keyed.time_unit))

    def placed(values: dict[str | None, float | int]) -> pl.Expr:
        """Each row's group's value in ``values``, null for a group not in it."""
        if group is None:
            return pl.lit(values.get(""), dtype=kind)
        named = {k: v for k, v in values.items() if k is not None}
        at = (
            keys.cast(pl.String).replace_strict(
                list(named), list(named.values()), default=None, return_dtype=kind
            )
            if named
            else pl.lit(None, dtype=kind)
        )
        if None in values:
            at = (
                pl.when(pl.col(group).is_null())
                .then(pl.lit(values[None], dtype=kind))
                .otherwise(at)
            )
        return at

    last = placed(lasts)
    # The least value of the frame's unit at or after the last clock: the
    # last clock itself in the bank's own unit.
    ceiling = placed(ceilings) if temporal else last
    closed = pl.lit(False)
    top, integer = mark if mark is not None else (None, False)
    if group is not None and top is not None:
        # A group below the largest key a monotone close has read was
        # learned and closed, and the bank holds no last clock for it
        # (review 2026-11-23, BANK-1): in key order, as numbers for an
        # integer column and as the key's text otherwise.
        if integer:
            below = pl.col(group).cast(pl.Int128, strict=False) < int(top)
        else:
            below = keys.cast(pl.String) < top
        closed = last.is_null() & below.fill_null(False)
    # A clock that is not a finite number is no place on the clock, and is
    # kept for the bank to refuse by row: read as before the last clock,
    # `-inf` was dropped in silence (review 2026-11-23, BANK-2).
    unplaced = value.is_null() | (~value.is_finite() if kind is pl.Float64 else pl.lit(False))
    if floor is not None:
        number, nanos, integer_floor = floor
        least: float | int
        if nanos is not None:
            if not temporal:
                msg = (
                    f'spec "{name}": clock column {clock!r} is numeric in the frame, but it was '
                    "temporal in the bank. Cast the clock back to the temporal type the bank "
                    "learned it as."
                )
                raise WrongTypeError(msg)
            # `v * per < floor` is `v < ceil(floor / per)`.
            least = -(-nanos // per)
        elif integer_floor is not None:
            least = integer_floor
        else:
            assert number is not None
            least = math.ceil(number) if kind is pl.Int64 else number
        behind = ~unplaced & (value < pl.lit(least, dtype=kind))
        closed = closed | behind
    new = ~closed & (unplaced | last.is_null() | (value > last))
    before = closed | (~new & (value < ceiling))
    at_last = ~new & ~before
    zero = pl.lit(False)
    if weight is not None and weight in schema:
        zero = pl.col(weight).cast(pl.Float64, strict=False).eq(0.0).fill_null(False)
    return _Verdict(before=before, new=new, tied=at_last & ~zero, tied_at_zero=at_last & zero)
