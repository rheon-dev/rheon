"""The model bank, fed one chunk at a time, whose memory holds its models' state and one chunk."""

from __future__ import annotations

import copy
import datetime
import io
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
) -> tuple[str, float, int]:
    """Validate and convert a Python clock argument for ``ModelBank.drain_to``."""
    who = "ModelBank.drain_to"
    if isinstance(clock, bool) or clock is None:
        msg = (
            f"{who}: clock must be a number, date, datetime, or timedelta, not "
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
                        f'spec "{names[i]}": clock column has time zone {tz!r}, but drain_to '
                        "received a naive datetime. Pass a timezone-aware datetime."
                    )
                    raise WrongTypeError(msg)
                if tz is None and clock.tzinfo is not None:
                    msg = (
                        f'spec "{names[i]}": clock column has no time zone, but drain_to '
                        "received a timezone-aware datetime. Pass a naive datetime."
                    )
                    raise WrongTypeError(msg)
            elif kind in ("date", "duration"):
                msg = (
                    f'spec "{names[i]}": clock column is a {kind}, but drain_to received a '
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
                    f'spec "{names[i]}": clock column is a {kind}, but drain_to received a date. '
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
                    f'spec "{names[i]}": clock column is a {kind}, but drain_to received a '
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
                    "Pass spec= to drain each separately."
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
        f"{who}: clock must be a number, date, datetime, or timedelta, not "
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
    """A set of models fitted together over the same rows, fed one chunk at a time.

    Use a model bank when you feed the rows yourself, from frames you hold or a
    query you hand it to read in chunks, and when you want to read, save or
    serve what it has learned between chunks. To run the same bank inside a
    Polars query, use ``lf.rheon.fit_predict(specs)``, and to run it outside
    Python, from a file to a file, use the ``rheon`` command line.

    .. rubric:: Parameters

    ``specs``
        A list of the specs the :mod:`rheon.spec` builders make, at
        least one, with distinct names. The bank keeps one model for each
        spec and each group of the spec's ``group`` column, and adds one
        output column per spec to each chunk it learns.
    ``threads``
        How many threads the bank's work runs on. ``None``, the default, is the
        process's shared threads, whose number ``RHEON_MAX_THREADS``
        sets when they are first used (unset or ``0``: one thread per core). An
        integer ``n`` is ``n`` threads, which every bank given the same ``n``
        shares and which end with the last of those banks, unless the process's
        shared threads already number ``n``, in which case the bank runs on
        those. The output and the saved state are the same to the bit at any
        count (see Notes). The count is not saved with the state, so
        :meth:`load` takes its own. A spec's ``gram_threads`` caps the threads
        it uses to learn each row into its Gram, and ``marginal``'s ``shards``
        splits its pair work across the bank's threads. Neither adds a thread.
    ``max_total_bytes``
        The bytes the bank may hold in all: every group of every spec, the
        closed groups waiting to be read and the notices not yet taken.
        ``float("inf")`` is no bound. ``None``, the default, is 1 GiB, which
        the bank says in a warning at half of it and at it, and does not
        refuse. Set, a chunk that would open groups past it, or the chunk
        after one that took the bank past it, is refused whole and the bank
        is left as it was. A group's own state is held to its spec's
        ``max_state_bytes``; this bounds the groups together, whose count is
        the data's. It also bounds each spec's ``max_state_bytes``, since one
        group cannot hold more than every group together: a cap above it,
        1 GiB where none is set, is refused when the bank is built, so a
        group given more than 1 GiB needs a total that holds it, or
        ``float("inf")``. Not saved with the state, so :meth:`load` takes
        its own. :meth:`total_bytes` reads what the bank holds.

    .. rubric:: Raises

    ``ValueError``
        When:

        - ``specs`` is empty, two specs share a name, or an item is not a
          spec (the message names the field);
        - a spec's settings are refused, as its builder would refuse them;
        - ``threads`` is below 1 (``None``, not 0, gives the shared threads:
          one per core unless ``RHEON_MAX_THREADS`` is set), or above
          1024 (or the machine's core count, where that is larger), refused
          before any thread starts;
        - from the bank's first call that runs, with ``threads=None``:
          ``RHEON_MAX_THREADS`` is not a whole number, or is past
          the same bound;
        - ``max_total_bytes`` is not above 0, or a spec's ``max_state_bytes``
          is above it (above 1 GiB where it is ``None``); the message names
          the total that would hold the cap.
    :class:`~rheon.WrongTypeError`
        ``specs`` is one spec, a string or bytes, in place of a list of specs. It
        is a ``TypeError``.
    ``TypeError``
        ``specs`` is not iterable, or ``threads`` is not an integer, a bool
        included.
    ``RuntimeError``
        From any method: the bank is in use on another thread (see Notes).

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

    - :meth:`fit_predict`, :meth:`fit_predict_batches` and :meth:`fit`, which
      learn rows.
    - :meth:`predict`, which predicts rows from the state and learns nothing.
    - :meth:`coef`, :meth:`gram`, :meth:`marginal`, :meth:`last_row`,
      :meth:`summary` and :meth:`describe`, which read what the bank has
      learned without the rows.
    - :meth:`save` and :meth:`load`, which write and read the state file.
    - ``lf.rheon.fit_predict``, the same bank inside a query.

    .. rubric:: Notes

    A bank feeds each chunk to its models in stream order. Every prediction
    is made before the model learns the row it is for. Memory holds the
    models' state and one chunk, however long the stream, and the numbers do
    not depend on how the stream is cut into chunks.

    The output and the state do not depend on ``threads``: each piece of work
    is the same arithmetic whichever thread runs it, and the work is divided
    by the data, not by the number of threads.

    A bank is one ordered stream, so two threads cannot use it at once. A
    method that finds the bank in use on another thread raises
    ``RuntimeError``, so that two calls never interleave their rows. Without
    the check they could, since :meth:`fit_predict` releases Python's global
    interpreter lock while it works. :meth:`predict` learns nothing, so any
    number of ``predict`` calls may run at once. Only a call that learns, in
    flight, refuses them, and they refuse it.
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
        """The bytes the bank holds in all, as ``max_total_bytes`` counts them.

        Every group of every spec at the bytes its settings fix (a fresh
        group's numbers, and its settings-sized diagnostics at the most they
        hold), the parts of it its rows grow at the bytes their own caps count
        (rows held for their labels, windows over the clock, a formula
        target's window, a tree's leaves, a forest's points, a sketch's
        centroids, live runs, a start's or a refit's buffer), the closed
        groups waiting to be read, and the notices not yet taken. The groups'
        parts are read after each chunk for the groups it touched.

        These are the bytes of the numbers a state holds, not the process's
        memory nor the state file's size: the file adds each field's name and
        ran 0.7 to 2.5 times the count on the kinds whose rows grow their
        state, and the live heap, which adds the allocator's slack and each
        vector's spare room, 1.1 to 2.2 times it (measured on arm64 at each
        kind's fullest state). A group whose state is small has a fixed part
        the numbers leave out, its own struct and the allocations of its
        parts, of about 6 to 8 KB whatever the model (and about 3 KB more for
        each further instance of a grid), so with many such groups the heap
        is many times the count: 5.5 times for a grouped ``ewridge`` on five
        features, 27 times for a grouped ``seqtest``, at 20 rows a group. Size
        a cap for many small groups by the groups' count times that
        constant, not by the count alone.

        .. rubric:: Returns

        An ``int`` of bytes.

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
        """
        return int(self._native.total_bytes())

    @property
    def specs(self) -> list[dict[str, Any]]:
        """The specs this bank runs, with every field filled in.

        These are the dicts the builders made, with the fields a hand-written
        dict may leave out filled in, such as ``targets`` for a model with no
        target, and ``drift_action``. A state file carries them, so a bank
        loaded from one reports its specs without being told what they are.
        With :meth:`groups`, :attr:`output_fields` and the tables the bank's
        readers return, a caller who knows nothing about a state file in
        advance can find what it holds.

        The list is a read-only copy. The bank runs from the state it built
        when it was made, not from this list, so a change here could only
        disagree with it, and a stale copy would put the wrong names on
        coefficients. Assigning to ``bank.specs`` raises ``AttributeError``,
        and changing what it returns changes nothing in the bank.
        """
        return copy.deepcopy(self._specs)

    @property
    def threads(self) -> int | None:
        """The ``threads`` count the bank was made or loaded with.

        ``None`` means the process's shared threads (:class:`ModelBank`). A
        bank that is pickled or copied with ``copy.deepcopy`` keeps its count.
        """
        return self._native.threads

    @property
    def is_broken(self) -> bool:
        """Whether the bank stopped part of the way through a chunk.

        A chunk refused after the bank had learned some of its rows, or a
        call stopped there by a panic, leaves streams that hold rows whose
        output was never returned. Such a bank refuses every further call
        that learns, scores, saves, reads its state or drops groups, each
        with a ``ValueError`` that names the first refusal. Fix what it
        names, then :meth:`load` the bank's last saved state, or build the
        bank again and fit it from the start of its input.

        Most refusals come before any row is learned and leave the bank as
        it was, so this stays ``False`` for them.
        """
        return bool(self._native.is_broken)

    def explain(self) -> str:
        """Say, for each spec, when a row is predicted, known, learned and aged.

        Use it to check the times a spec will read before a run, in the
        spec's own column names and units. It reads the specs alone, no data.

        .. rubric:: Returns

        A string with one block per spec, in spec order. Each block names
        the spec's model, clock and group, then gives one line for each of
        these:

        - *predicted at*: the row's own clock value. A prediction reads only
          rows learned before it.
        - *target known at*: when the row's target may be used, its clock
          plus the ``embargo``, its ``label_clock`` value, or its clock with
          no delay.
        - *learned*: just before the first row of weight above 0 at or past
          that time is predicted.
        - *age*: the clock from a learned row to the row predicted, a step
          longer than ``gap_cap`` counted as ``gap_cap``. A step past
          ``gap_cap`` or a session change is a break: a fit keeps what it
          learned across it, and lags and window operators start over.
        - *decay* and *window_size*: the weight and the window each read the
          age, and nothing else. Under ``label_clock`` a row whose label
          comes once it is ``window_size`` old is never learned.
        - *diagnostics*, *prior_from* and a ``seqtest``'s sides, where set.

        One line reads the bank's state rather than its specs: a
        ``label_clock`` spec with a ``window_size``, in a bank loaded from a
        file an earlier version saved, whose window still holds rows that
        version kept by their label time, says so, and that every field
        reading the window is withheld (``inherited_label_window``) until
        those rows have left it.

        .. rubric:: Examples

        .. code-block:: python

            spec = rp.spec.ewridge("m", targets=["y"], features=["x"], clock="t",
                                   gap_cap=60.0, half_life=30.0, embargo=5.0)
            print(rp.ModelBank([spec]).explain().splitlines()[2].strip())

        .. code-block:: text

            target known at  t + 5   (embargo)

        .. rubric:: See also

        - :meth:`check_lookahead`, which checks the same times on your data.
        - `Time and decay
          <https://github.com/rheon-dev/rheon/blob/main/docs/explanation/time-and-decay.md>`_,
          the rules for time that every spec follows.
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
        """Check on your own data that no prediction uses a target before it is known.

        Use it once on a sample of a stream, to check the whole wiring of a
        bank: every spec, its groups, its delays, and the specs that read
        another. It builds a model bank that starts with nothing learned from
        this bank's specs, runs ``frame`` through it, then, for each of ``n``
        rows drawn from ``frame``, changes that row's targets and runs it
        again. A change to a target may move no output on a row before the
        target's known time, and no field of the row itself but the ones
        formed from its target (its residual, and the fit after it learns
        the row). This bank is not changed.

        It costs ``n + 1`` runs over ``frame``, so give it a sample of the
        stream, a few thousand rows.

        .. rubric:: Parameters

        ``frame``
            The rows, a ``DataFrame`` or a ``LazyFrame``, as this bank would
            be fed them.
        ``n``
            How many rows to change, one at a time, drawn among the rows
            with a usable numeric target. Default 20.
        ``seed``
            The seed of the draw, as Polars' ``sample`` takes it. Default 0.

        .. rubric:: Returns

        A ``DataFrame`` with one row per spec and row changed:

        ``spec``
            The spec's name.
        ``row``
            The changed row's index in ``frame``.
        ``known_clock``
            When that row's target is known, as ``emit_clocks`` writes it.
        ``first_moved_clock``
            The clock of the first other row whose output moved, or null
            where none did.
        ``ok``
            Whether nothing moved before ``known_clock``, and no field of
            the changed row that is known at its own clock moved. On a spec
            without a clock, whose clock counts each group's rows, "before"
            is in the order of ``frame``'s rows: a row of another group is
            compared by where it sits, not by its own group's count.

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

        .. rubric:: Notes

        It changes the target columns named by the specs: numeric ones, by
        adding ``1 + |y|``. A formula target, which the bank derives from
        rows after the one it sits on, is not changed, and its spec is not
        listed. What it cannot see is a target known later than its spec
        says: a column of forward returns given as a target with no
        ``embargo`` reads as known at its row. Build a forward target as a
        formula target, which carries its own known time, or compare
        ``known_clock - scored_clock`` with the horizon the target was built
        over.
        """
        from rheon._times import check_lookahead

        return check_lookahead(self._specs, frame, n=n, seed=seed, threads=self.threads)

    def __repr__(self) -> str:
        names = ", ".join(repr(s["name"]) for s in self._specs)
        n_groups = max(self._native.group_counts(), default=0)
        return f"ModelBank([{names}], groups={n_groups}, rows_fed={self.rows_fed})"

    @property
    def rows_fed(self) -> int:
        """The rows fed to the bank so far, over every chunk and group.

        Each row counts once, however many specs the bank holds. Skipped rows
        count, as they do in :meth:`summary`'s ``rows_fed``, which gives the
        count for each spec and group. So do the rows of groups since dropped with
        :meth:`drop_groups`, or closed under ``group_close``, which
        :meth:`summary` no longer lists.

        It is a property, as :attr:`specs` is, and as Polars' ``height`` is:
        a count the bank keeps, read without work. Calling it, as
        ``bank.rows_fed()``, is refused with a ``TypeError`` that says so.
        """
        return _CalledInt(self._native.rows_fed())

    rows_seen = renamed_method("ModelBank", "rows_seen", "rows_fed", read_as="bank.rows_fed")

    def groups(self, spec: str | int | None = None) -> pl.DataFrame:
        """The groups the bank holds a model for, one row for each spec and group.

        Use it to see which groups a bank has learned, such as a bank loaded
        from a state file, and to find the groups that have gone quiet, whose
        models stay in the bank until :meth:`drop_groups` removes them.

        .. rubric:: Parameters

        ``spec``
            A spec's name or position, which narrows the table to that spec.
            ``None``, the default, lists every spec.

        .. rubric:: Returns

        A ``DataFrame`` with one row for each spec and group, in the bank's
        spec order, each spec's groups sorted by key: integer keys as
        numbers, text keys as text, the null group first. Its columns:

        ``spec``, ``group``
            The spec's name, and the group key as a string: ``""`` for a spec
            without a ``group`` column, and null for the rows whose key was
            null. A ``Datetime`` key with a time zone is written as its
            instant's UTC wall time.
        ``rows_fed``
            The rows the bank routed to the group, skipped rows included, as
            :meth:`summary` counts them.
        ``clock_last``
            The group's last clock value, exactly, in the clock column's own
            type: a ``Datetime`` in its unit and time zone, a ``Date``, a
            ``Duration``, an integer clock in its own width, and a
            ``Float64`` for a float clock (the type ``emit_clocks`` gives
            ``scored_clock``). It is null before the group's first row, and on
            a spec without a clock. The column is a ``Float64`` of nulls only
            when no spec read has a clock.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not hold. The message lists the
            names.
        ``IndexError``
            ``spec`` is a position the bank does not hold.
        ``ValueError``
            ``spec`` is ``None`` and the specs read clocks of different
            types, which one ``clock_last`` column cannot hold. Read such a
            bank one spec at a time.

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

        .. rubric:: See also

        - :meth:`drop_groups`, which removes groups' models.
        - :meth:`summary`, which counts each group's rows by what happened
          to them.
        - :meth:`closed_groups`, for the groups ``group_close`` ends.
        """
        n = len(self._native.spec_names())
        picked = range(n) if spec is None else [self._spec_index(spec, "ModelBank.groups")]
        return self._native.groups(list(picked))

    def drop_groups(self, keys: str | Iterable[str | None], spec: str | int | None = None) -> int:
        """Remove the models of these groups, in every spec or in one.

        Use it to free the memory a long-running bank holds for groups that
        have gone quiet, which :meth:`groups` finds. To have the bank end a
        group's model itself, as its rows end, set the spec's
        ``group_close``.

        .. rubric:: Parameters

        ``keys``
            The group keys to drop, as :meth:`groups` writes them in its
            ``group`` column: strings, with ``None`` for the null group. A
            list of keys, or one key as a string, as Polars reads one column
            name where it takes a list of them. A key the bank does not hold
            drops nothing, and is not an error.
        ``spec``
            A spec's name or position, which drops the groups from that spec
            alone. ``None``, the default, drops them from every spec.

        .. rubric:: Returns

        ``int``: the number of models dropped, one for each spec and group.
        A dropped group that appears again starts with nothing learned, as a
        group the bank has never seen does. Nothing else in the bank changes,
        and :attr:`rows_fed` still counts the dropped groups' rows.

        .. rubric:: Raises

        ``TypeError``
            A key is neither a string nor ``None``, or ``keys`` is neither a
            list of keys nor a string, such as ``None`` alone.
        ``KeyError``
            ``spec`` is a name the bank does not hold.
        ``IndexError``
            ``spec`` is a position the bank does not hold.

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

        .. rubric:: See also

        - :meth:`groups`, which lists the groups and their last clock values.
        """
        index = None if spec is None else self._spec_index(spec, "ModelBank.drop_groups")
        # A string alone is one key, not its characters: a group key is a
        # string, and Polars reads a lone name where it takes a list the same way.
        who = "ModelBank.drop_groups"
        if keys is None or not isinstance(keys, (str, Iterable)):
            # `None` alone is how every reader names the null group, but here
            # it would be read as no keys at all (review fable2, Y4).
            msg = (
                f"{who}: keys must be a list of group keys, or one key as a string, but it is "
                f"{keys!r}. Pass a list of keys, as groups() writes them; to drop the null "
                "group, pass [None]."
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
        """Advance the clock to ``clock`` and learn every held row whose wait has ended.

        Use it at the end of a stream or before scoring a checkpoint when
        ``embargo`` or ``label_clock`` still holds rows whose labels have
        matured, without feeding a dummy row. Validation and state-cap checks
        run before any stream moves, so a refusal leaves the bank unchanged.

        .. rubric:: Parameters

        ``clock``
            The time to advance to, in the type of the clock column: a
            number, a ``date``, a ``datetime``, a ``timedelta``, or a
            non-negative integer row index for a spec with no clock column.
            Must be at or after each selected stream's last clock.
        ``spec``
            A spec's name or position, which drains that spec alone.
            ``None``, the default, drains every spec in the bank.
        ``group``
            A group key or list of keys, which drains those groups alone,
            with ``None`` in a list for the null group. ``None``, the
            default, drains every group.

        .. rubric:: Returns

        ``int``: the number of held rows released and learned across the
        selected specs and groups. :attr:`rows_fed` does not change, and no
        new row is learned or buffered.

        .. rubric:: Raises

        :class:`~rheon.WrongTypeError`
            ``clock`` does not match a selected spec's clock type or time
            zone.
        ``ValueError``
            ``clock`` is non-finite, steps backward behind a stream's last
            clock, overflows clock arithmetic, or releasing held rows would
            exceed a state cap or window budget.
        ``KeyError``
            ``spec`` is a name the bank does not hold.
        ``IndexError``
            ``spec`` is a position the bank does not hold.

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

        - :meth:`groups`, which reports each group's last clock value.
        - :meth:`predict`, which scores against the updated state without
          learning.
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
        """The rows of a frame or query that the bank has not learned.

        Use it to resume a saved bank on input that overlaps what the bank
        learned before it was saved, such as a rerun of the day or a file
        that overlaps the last one. A loaded bank goes on from the next row,
        so the overlap steps each group's clock back, which :meth:`fit_predict`
        refuses unless ``restart_after_step_back`` reads it as a new start.
        Without a clock in any spec, pass the bank only the rows after the
        last one it learned.

        It finds the rows by each group's last clock, so it is right only
        where, within a group, the clock never goes back. A spec with
        ``session`` or ``restart_after_step_back`` lets a group's clock start
        again lower, and on such a stream the last clock is not a place in
        it: the rule would drop the next session's unlearned rows and keep
        learned ones, and the bank would take them without a word. Nothing in
        the frame or the state tells that stream from one whose clock runs on
        across sessions, such as a timestamp with the day as the session, so
        under those settings the call refuses unless ``clock_runs_on=True``
        says the clock runs on.

        .. rubric:: Parameters

        ``frame``
            The input, a ``DataFrame`` or a ``LazyFrame``, holding each spec's
            clock column and ``group`` column.
        ``clock_runs_on``
            ``True`` declares that, within each group, the clock never goes
            back, across sessions and step backs included. Needed when a spec
            that reads a clock sets ``session`` or ``restart_after_step_back``;
            accepted, and changing nothing, otherwise. Where the clock does
            start again, do not set it: filter the input before the bank on a
            column that orders the whole stream, such as a date or a row
            number, instead.

        .. rubric:: Returns

        ``frame``'s rows that the bank has not learned, of the same type, in
        the same order: a ``LazyFrame`` stays lazy. A row that some spec that
        reads a clock has strictly before its group's last clock is dropped:
        the bank is past it. So is a row of a group a spec with
        ``group_close="monotone"`` closed, below the largest group key it has
        read: that group was learned in full. Any other row is kept when at
        least one spec has its clock after its group's last clock, its group
        is one that spec has not seen, or its clock is null. A null clock is left for
        :meth:`fit_predict` to judge. A row at its group's last clock counts as
        learned by that spec, but only a spec that has learned the row can
        say so: one spec's tie does not drop a row another spec has not
        learned. A row of weight 0 at a last clock is kept, unless a spec that
        learns from it at a positive weight has it there: it learns nothing and
        moves no clock, so a resumed bank takes it again harmlessly, as it
        takes the predict row of ``rp.stream.embargo``.

        .. rubric:: Raises

        ``ValueError``
            No spec reads a clock, so there is no position on a clock to
            resume from; or a spec that reads a clock sets ``session`` or
            ``restart_after_step_back`` and ``clock_runs_on`` is not ``True``.
        :class:`~rheon.WrongTypeError`
            A clock column is not a number, a ``Date``, a ``Datetime`` or a
            ``Duration``, or a clock is temporal in the frame and was numeric
            in the bank, or the other way round. It is a ``TypeError``.
        :class:`~rheon.ColumnNotFoundError`
            A spec's clock or group column is not in the frame. It is both a
            ``ValueError`` and Polars' ``ColumnNotFoundError``.
        ``TypeError``
            ``frame`` is neither a ``DataFrame`` nor a ``LazyFrame``, such as
            a dict, or ``clock_runs_on`` is not a bool.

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

        - :meth:`load`, which loads the saved bank.
        - `Resume from a saved state
          <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/resume-from-a-saved-state.md#resume-on-input-that-overlaps-the-state>`_.

        .. rubric:: Notes

        A temporal clock is compared at the instant each value stands for,
        whatever its unit or time zone, against the integer nanoseconds the
        bank keeps, and an integer clock in integers. A frame in a coarser
        unit than the bank's, such as microseconds against a bank that
        learned in nanoseconds, has no value at a last clock that falls
        between two of its steps: its row a step below is before it, and is
        dropped, and only a last clock on a whole step of the frame's unit
        has rows at it. A float clock is compared as the doubles are. Since a
        row of positive weight at its group's last clock counts as learned, a
        stream that repeats a clock value and was saved between two rows with
        that value loses the later ones. A kept row goes to every spec, so a
        spec that has learned it already, at its last clock, learns it again.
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
        # Each spec's verdict on a row, gathered over the specs that read a clock.
        verdicts: list[_Verdict] = []
        for spec, groups, mark in zip(
            self.specs, self._native.last_clocks(), self._native.group_marks(), strict=True
        ):
            clock = spec.get("clock")
            if clock is None:
                continue
            verdicts.append(
                _unlearned(
                    spec["name"],
                    clock,
                    spec.get("group"),
                    spec.get("weight"),
                    groups,
                    schema,
                    mark,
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
        """Learn a frame's rows, and return them with each spec's output.

        Use it for rows held in memory as a frame, when you want the output
        back as one frame. For a query or a stream too large to hold, use
        ``lf.rheon.fit_predict`` or :meth:`fit_predict_batches`. To learn
        without keeping the output, use :meth:`fit`, and to predict without
        learning, :meth:`predict`.

        .. rubric:: Parameters

        ``df``
            The next rows of the stream, as one chunk: a ``DataFrame``
            holding every column the bank's specs read. Those are the specs'
            targets and features, the clock, session, weight, group and
            ``label_clock`` columns they name, and the columns a formula
            target's expression reads. In each group of a spec with a
            clock, the rows continue the group's clock within each session.
            A step back is refused, unless ``restart_after_step_back`` is
            set below it, where the model resets.

        .. rubric:: Returns

        ``df`` with one output column added for each spec, named after the
        spec, whose value in each row is a record of named fields. For a
        regression they are ``pred_<t>``, ``resid_<t>``, ``weight_sum``,
        ``settled_frac``, ``withheld_reason`` and ``coef``, with
        ``support_coef`` where the model reports it, ``lasso``'s
        ``penalty_selected_<t>``, and the fields of the diagnostics switched
        on. Under a grid of half-lives every field read from one instance
        carries its suffix, such as ``weight_sum@h100`` (an instance is the
        part of the model that fits one half-life). The fields that choose
        across instances (``emit_selected``, ``emit_averaged``) and those
        ``emit_clocks`` writes carry none. Under a grid of ``ridge`` values,
        feature sets or penalties, each slot's fields, its ``pred``, its
        ``resid`` and its diagnostics, carry the slot's suffix, such as
        ``pred_y__r0.1``. :attr:`output_fields` lists a
        bank's fields, :mod:`rheon.spec` describes them under *What
        a spec writes*, and `docs/OUTPUTS.md
        <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md>`_
        gives every model's. Each prediction is out-of-sample: the model
        makes it from what it learned before the row, and only then learns
        the row. ``coef``, ``support_coef`` and the standard errors are the
        fit after the row.

        .. rubric:: Raises

        ``TypeError``
            ``df`` is not a ``DataFrame``, such as a ``LazyFrame``.
        :class:`~rheon.ColumnNotFoundError`
            A column a spec reads is not in ``df``. It is both a
            ``ValueError`` and Polars' ``ColumnNotFoundError``.
        :class:`~rheon.WrongTypeError`
            A column of a type its role cannot take. It is a
            ``TypeError``. When:

            - a column of ``df`` is ``UInt128``, which rheon cannot
              read;
            - a target column (other than ``ew_class``'s), a feature or a
              weight column is neither numeric nor Boolean;
            - a clock is not a number, a Boolean, a ``Datetime``, a ``Date``
              or a ``Duration`` (a ``Time`` starts again at midnight), or is
              an ``Int128``;
            - a temporal column is read as a feature, target or weight, or
              by a formula target, other than as the clock;
            - a ``label_clock`` column's type does not match the clock's, a
              temporal one for a temporal clock and a numeric one for a
              numeric clock;
            - a group or session column, or an ``ew_class`` target, has a
              type with no text form, such as a nested one;
            - under ``group_close="monotone"``, the group column is not an
              integer, String or Categorical type.
        ``ValueError``
            When:

            - a clock is a ``UInt64`` past the largest ``Int64``;
            - between chunks, an integer clock column changes its width or
              becomes a float, a float clock becomes an integer, or a group
              or session column changes between integer, float, text and
              Boolean keys;
            - a spec gives its clock the other kind of clock parameter: a
              plain number to a temporal clock, or a duration to a numeric
              one (*Clock units* in :mod:`rheon.spec`), or a
              ``gap_cap`` or ``restart_after_step_back`` finer than the
              clock's smallest step;
            - the clock has a null or non-finite value, or a step between
              two of its values that is not a finite number;
            - a weight is negative (a null weight skips the row);
            - a spec is named like an input column, which its output column
              would replace;
            - a group's clock steps back within a session, with
              ``restart_after_step_back`` not set, the default, or by no
              more than it. A chunk that overlaps what a loaded state has
              learned is refused the same way, and :meth:`skip_learned`
              drops the overlap;
            - under ``group_close="monotone"``, a group key is null or below
              the key before it;
            - a ``label_clock`` time is before its row's clock, or a group's
              rows waiting for their ``label_clock`` times would pass
              ``max_held_rows`` under ``held_overflow="refuse"``, the
              default, or a group's rows held under an ``embargo`` would
              pass ``max_held_rows``;
            - a formula target's ``embargo`` is shorter than its longest
              look-ahead ``window_size``;
            - a chunk would take a hard window's snapshots past a
              ``window_budget`` that refuses;
            - a model refuses a value of its own, such as a ``strict_binary``
              target that is not 0 or 1, as its builder's docstring says;
            - the bank refused an earlier chunk after learning part of it
              (see Notes);
            - ``RHEON_MAX_THREADS`` is not a whole number, or is
              above 1024 (or the machine's core count, where that is
              larger), on a bank
              with ``threads=None``, at the first call that runs on the
              process's threads.
        ``RuntimeError``
            The bank is in use on another thread (:class:`ModelBank`).
        :class:`~rheon.ReadinessWarning`
            A warning, not an error: issued when a finding that casts doubt
            on what a model reports first holds, such as a gate still unmet
            once the model has learned long enough to judge. That class's
            docstring lists each finding and how often it is issued.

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

        - ``lf.rheon.fit_predict``, the same over a query, run as the query
          runs.
        - :meth:`fit_predict_batches`, the same over an iterator of chunks.
        - :meth:`fit`, which learns and keeps no output.
        - :meth:`predict`, which predicts and learns nothing.
        - `Why every prediction is out-of-sample
          <https://github.com/rheon-dev/rheon/blob/main/docs/explanation/out-of-sample.md>`_.

        .. rubric:: Notes

        Chunk boundaries never change the numbers: a stream fed as one chunk
        or a thousand gives the same predictions to the bit. By default they
        move the rows ``coef`` is reported on, each group's last row in the
        chunk; under ``coef_every`` or ``max_rows_between_coefs`` not even
        those.

        A refused chunk leaves the bank as it was, so the corrected chunk can
        be fed. The bank checks every group's clock steps in every spec over
        the whole chunk, and plays the chunk's clock through each hard
        window's snapshot schedule, before it learns a row. Two overruns of
        a ``window_budget`` are found only as the rows are learned: one under
        ``drift_action="reset"``, whose resets the check cannot foresee, and
        one where a snapshot grows within the chunk. Then the chunk is
        refused after some of it has been learned, and the bank refuses
        every later call that learns, predicts or saves: load its last saved
        state with :meth:`load` and feed it the rows since that save.

        The call does not look for Ctrl-C while it runs. It releases the
        GIL, but Python raises ``KeyboardInterrupt`` only once the call has
        returned, so an interrupt during a large frame waits for the whole
        frame, the bank learns every row, and the exception then replaces the
        frame it would have returned: the predictions are lost and the bank
        has moved on (on a clocked spec, feeding the frame again is a step
        back). To be able to stop a long run, feed it as a ``LazyFrame``
        through ``lf.rheon.fit_predict`` or :meth:`fit_predict_batches`,
        which return to Python between chunks, or cut the frame into chunks
        yourself.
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
        """Predict a frame's rows from the bank as it stands, learning nothing.

        Use it to serve a bank that has learned: :meth:`load` it once, call ``predict``
        for each request, and feed the same rows to :meth:`fit_predict` later,
        in order, once their targets arrive. The bank is left exactly as it
        was, so any number of threads may call ``predict`` at once, and row
        order does not matter. For a query, use ``lf.rheon.predict``.

        .. rubric:: Parameters

        ``df``
            The rows to predict, as a ``DataFrame``. Each row is predicted as
            the next row of its group's stream would be. ``df`` needs each
            spec's feature, clock and ``group`` columns. A target column is
            optional: present, it gives ``resid`` and the standardized
            residual, and absent, they are null. The session column is
            optional, and is read for ``session_gap`` and
            ``group_close="session"``. A weight column is not read.

        .. rubric:: Returns

        ``df`` with each spec's output column added, with the fields
        :meth:`fit_predict` gives, computed from the current state. Some
        fields and rows differ from what ``fit_predict`` would give:

        .. list-table::
           :header-rows: 1
           :widths: 40 60

           * - the field or the row
             - what ``predict`` gives
           * - ``weight_sum``, ``penalty_selected_<t>``, ``sigma``, the residual
               quantiles, the autocorrelation and the metrics
             - the values the bank holds, unchanged by the rows
           * - ``coef``
             - filled on each group's last row that is not skipped, since the
               same coefficients predict every row. ``coef_every`` and
               ``max_rows_between_coefs`` are not read
           * - ``drift``
             - never fires
           * - a row of a group the bank has never seen, or a row whose
               features are null
             - null throughout, as a skipped row is in ``fit_predict``
           * - under ``group_close="session"``, a row from a session other
               than the group's current one
             - the first row of a new stream, null with ``weight_sum`` 0,
               since ``fit_predict`` would start the stream again there
           * - a row on which ``session_gap="reset"`` would reset the model
             - the same
           * - a row before the group's last learned clock
             - predicted from the state as it stands, whatever
               ``restart_after_step_back`` says: predicting learns nothing,
               so it neither refuses the row nor resets

        .. rubric:: Raises

        What :meth:`fit_predict` raises for a frame's columns and their
        types, such as a missing column or a bad clock value, with these
        differences:

        - it does not refuse what only learning would: a step back, a
          negative weight, a ``window_budget`` overrun or held rows past
          ``max_held_rows``;
        - a missing target column is not an error;
        - ``RuntimeError`` comes only when a call that learns is in flight on
          another thread, since ``predict`` calls may run at once.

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

        - :meth:`fit_predict`, which predicts each row and then learns it.
        - :meth:`predict_arrow`, the same with the output as Arrow.
        - ``lf.rheon.predict``, the same over a query.

        .. rubric:: Notes

        A trend model (``holt``) extrapolates over the clock distance from the
        row it last learned, capped by ``gap_cap``. A ``kalman`` with
        ``revert_half_life`` shrinks its coefficients over that distance
        exactly as the next ``fit_predict`` row would. The other models that
        predict from coefficients use their current coefficients whatever the
        clock says.

        Under an ``embargo``, ``predict`` releases nothing. A held row whose
        delay has passed by the predicted row's clock stays held, and the next
        ``fit_predict`` learns it. So every row is predicted from the model
        the last ``fit_predict`` left, its ``weight_sum`` and
        ``learned_clock`` included.
        """
        return self._predict_from(df, 0)

    def _predict_from(self, df: pl.DataFrame, row_base: int) -> pl.DataFrame:
        """:meth:`predict` for rows ``row_base..`` of a longer input, as
        :meth:`_fit_predict_from` is to :meth:`fit_predict`."""
        self._check_frame(df, "predict")
        outs = self._native.predict(df, row_base)
        return _with_outputs(df, outs)

    def fit_predict_arrow(self, df: pl.DataFrame) -> list[ArrowStruct]:
        """Learn a frame's rows, and return each spec's output as an Arrow array.

        Use it to hand a bank's output to a library other than Polars, or to
        take the output through the public Arrow PyCapsule interface, without
        Polars' private series boundary (see Notes). For a frame
        back, use :meth:`fit_predict`, the same call with the output added to
        the frame for you.

        .. warning::
            The Arrow output (this method, :meth:`predict_arrow` and
            :class:`~rheon.ArrowStruct`) is **unstable**: it may change
            in any release without that counting as a breaking change. Under
            ``RHEON_WARN_UNSTABLE=1``, each call issues
            :class:`~rheon.UnstableWarning`.

        .. rubric:: Parameters

        ``df``
            The next rows of the stream, as one chunk, a Polars ``DataFrame``,
            as :meth:`fit_predict` takes it. Only the output is Arrow.

        .. rubric:: Returns

        A list of :class:`~rheon.ArrowStruct`, one per spec, in the
        order of the bank's specs. Each holds the spec's output column as an
        Arrow struct array, with :meth:`fit_predict`'s values exactly, field
        for field and null for null, and is named after its spec. A consumer
        reads it through the Arrow PyCapsule interface
        (``__arrow_c_array__``): Polars' ``pl.Series``, and pyarrow's
        ``pa.array`` and ``pa.table``. DuckDB reads Arrow streams instead, so
        give it ``pl.Series(s)``. Each struct can be read once (see Notes).

        .. rubric:: Raises

        What :meth:`fit_predict` raises for the same frame.

        :class:`~rheon.UnstableWarning`
            A warning, not an error: issued by each call under
            ``RHEON_WARN_UNSTABLE=1``.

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

        - :meth:`fit_predict`, the same with the output added to the frame.
        - :meth:`predict_arrow`, which predicts and learns nothing.

        .. rubric:: Notes

        A Polars ``Series`` crosses from the extension to Python through
        Polars' private ``_export`` and ``_import``, an interface with no
        promise of stability, which is why :class:`ModelBank` needs Polars
        1.28.1 or later. The Arrow PyCapsule interface is a public standard, so a
        consumer of it reads the struct directly. Reading a struct hands its
        buffers to the consumer, so a second read raises ``ValueError``. The
        struct's Arrow field carries its spec's name, which ``pl.Series``
        gives the series it builds.
        """
        warn_unstable("ModelBank.fit_predict_arrow and the ArrowStruct it returns")
        self._check_frame(df, "fit_predict_arrow")
        out = self._native.fit_predict_arrow(df)
        self._warn_notices()
        return out

    def predict_arrow(self, df: pl.DataFrame) -> list[ArrowStruct]:
        """Predict a frame's rows without learning, and return each spec's output as an Arrow array.

        Use it to serve a bank's predictions to a library other than Polars.
        It is to :meth:`predict` what :meth:`fit_predict_arrow` is to
        :meth:`fit_predict`: the same predictions, the same values, and the
        bank left exactly as it was.

        .. warning::
            The Arrow output (:meth:`fit_predict_arrow`, this method and
            :class:`~rheon.ArrowStruct`) is **unstable**: it may change
            in any release without that counting as a breaking change. Under
            ``RHEON_WARN_UNSTABLE=1``, each call issues
            :class:`~rheon.UnstableWarning`.

        .. rubric:: Parameters

        ``df``
            The rows to predict, as a Polars ``DataFrame``, as :meth:`predict`
            takes it.

        .. rubric:: Returns

        A list of :class:`~rheon.ArrowStruct`, one per spec, as
        :meth:`fit_predict_arrow` returns, each readable once.

        .. rubric:: Raises

        What :meth:`predict` raises for the same frame.

        :class:`~rheon.UnstableWarning`
            A warning, not an error: issued by each call under
            ``RHEON_WARN_UNSTABLE=1``.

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

        - :meth:`predict`, the same with the output added to the frame.
        - :meth:`fit_predict_arrow`, which learns the rows too.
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
        """Learn a stream one chunk at a time, and yield each chunk with each spec's output.

        Use it for a stream too large to hold in memory, when you want the
        output one chunk at a time, as a generator. For a frame in memory, use
        :meth:`fit_predict`. To keep only the state, use :meth:`fit`, and to
        run the bank as a step of a query, use ``lf.rheon.fit_predict``.

        .. rubric:: Parameters

        ``batches``
            The stream: a ``LazyFrame``, a ``DataFrame`` or an iterator of
            ``DataFrame`` chunks. A query is run ``chunk_size`` rows at a
            time, and each chunk is learned when the generator reaches it. A
            frame is one chunk, or slices of ``chunk_size`` rows when
            ``chunk_size`` is given. An iterator's frames are learned as they
            come.
        ``closed_groups``
            A path to which to write the closed groups' rows, in the format
            its extension names (see Notes). It takes a spec that closes
            groups, under ``group_close``. ``None``, the default, leaves the
            closed groups in the bank, for :meth:`closed_groups` to read.
        ``chunk_size``
            How many rows of a query or a frame make one chunk. ``None``, the
            default, reads a query 100,000 rows at a time and takes a frame
            whole. It does not cut an iterator's frames.

        .. rubric:: Returns

        A generator of ``DataFrame`` chunks, each the chunk's rows with one
        output column added for each spec, as :meth:`fit_predict` returns
        them.

        .. rubric:: Raises

        When called, before a row is read:

        :class:`~rheon.WrongTypeError`
            ``chunk_size`` is not a whole number, such as ``2.5``. It is a
            ``TypeError``.
        ``TypeError``
            ``closed_groups`` is neither a string nor a path, or ``batches``
            is neither a query, a frame nor an iterator of frames, such as
            ``None`` or a dict of columns.
        ``ValueError``
            ``chunk_size`` is below 1, or ``closed_groups`` names no format
            by its extension, or names a file beside specs none of which sets
            ``group_close``, or names a CSV file while the closed rows hold a
            nested column that CSV cannot hold.
        ``FileNotFoundError``
            ``closed_groups`` names a file in a folder that does not exist.
        :class:`~rheon.polars.OrderNotGuaranteedWarning`
            A warning, not an error: issued when the query holds a step that
            does not keep row order, naming the step (see Notes).

        As the generator runs:

        ``TypeError``
            An iterator yields something other than a ``DataFrame``.
        Any error :meth:`fit_predict` raises
            For the chunk where it happens. The chunks before it have been
            learned.
        :class:`~rheon.polars.ConsumedSourceWarning`
            A warning, not an error: the query gave no rows, and it reads a
            source written in Python, which may give its rows only once.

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

        - :meth:`fit_predict`, the same over one frame.
        - :meth:`fit`, which learns the same rows and keeps no output.
        - :meth:`closed_groups`, which reads the closed groups between chunks.
        - ``lf.rheon.fit_predict``, the bank as a step of a query.

        .. rubric:: Notes

        Memory holds the state and one chunk, however long the stream.

        A model learns rows in their order, so the order in which Polars
        delivers a query's rows is part of the result. A ``join``,
        ``group_by`` or ``unique`` that does not keep order may deliver the
        rows in another order than the query's whole result has, and in
        another order from one run to the next. Give a join
        ``maintain_order="left"``, a ``group_by`` ``maintain_order=True``,
        and sort after a ``unique``, or sort before the bank.

        Under ``closed_groups``, the bank's closed groups are read out after
        every chunk, so none waits in the bank when a chunk is handed on,
        and the rows read out are written to the file when the chunks stop.
        Without it, or a call to :meth:`closed_groups` between chunks, every
        closed group waits in the bank, and :meth:`save` writes them all. The
        file is written however the chunks stop, at their end, at a
        ``break`` or at an error, since a row read out of the bank is then in
        no other place. The file and the bank together always hold every
        group that closed. A CSV file holds each list column, such as
        ``coef``, as JSON text, the bytes the command line writes. Read it
        back with Polars' ``str.json_decode``.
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
        """Learn every row of a query, a frame or an iterator of frames, and keep only the state.

        Use it when the product of a run is the state, such as a bank you
        will save and serve, or coefficients you will read, and the
        predictions on the way are not needed. It goes on from the state the
        bank holds, as scikit-learn's ``partial_fit`` does, not as its
        ``fit``, which starts over: for a bank that starts with nothing
        learned, make a new :class:`ModelBank`. To keep the output too, use
        :meth:`fit_predict_batches`.

        .. rubric:: Parameters

        ``batches``
            The stream: a ``LazyFrame``, a ``DataFrame`` or an iterator of
            ``DataFrame`` chunks, as :meth:`fit_predict_batches` takes it.
        ``closed_groups``
            A path to which to write the closed groups' rows, as
            :meth:`fit_predict_batches` takes it. ``None``, the default,
            leaves them in the bank.
        ``chunk_size``
            How many rows of a query or a frame make one chunk, as
            :meth:`fit_predict_batches` takes it. ``None``, the default, reads
            a query 100,000 rows at a time and takes a frame whole.

        .. rubric:: Raises

        What :meth:`fit_predict_batches` raises, with two differences:

        - :class:`~rheon.polars.OrderNotGuaranteedWarning` is not issued
          when every spec reaches the same state in any row order (see
          Notes);
        - a spec whose ``embargo`` is shorter than its formula target's
          longest look-ahead ``window_size`` is not refused: ``fit`` learns
          each of its rows once the window the row's target reads has
          closed, while :meth:`fit_predict`, which would give predictions
          for them, refuses it.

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

        - :meth:`fit_predict_batches`, the same run with its output yielded.
        - :meth:`save`, which writes the state the run leaves.

        .. rubric:: Notes

        ``fit`` is :meth:`fit_predict_batches` with each chunk's output
        dropped as it comes, so no output is held and no frame is assembled
        from the chunks. Over a long stream that saves the memory the output
        would take. A spec whose output on each row is ``weight_sum`` alone
        still writes gigabytes over a billion rows. A fit whose product is
        its coefficients has no use for its predictions. The state ``fit`` leaves is
        the state :meth:`fit_predict_batches` leaves over the same rows, byte
        for byte. Each row is still predicted before it is learned, and the
        output columns are still built before they are dropped. Two calls
        over two days of rows leave the state one call over both would.

        **A fit whose specs reach the same state in any row order is not
        warned about row order.** Such a spec is an ``ewridge`` or ``rls``
        with no decay (``lam=1.0`` or ``half_life=float("inf")``) and none
        of the settings that read the row order, which are:

        - a hard window, a session, a weight, an embargo or ``label_clock``;
        - a drift reset, a ``coef`` cadence or a formula target;
        - ``gram_block_rows``, ``restart_after_step_back`` or ``group_close``;
        - a ``ridge_scale`` other than ``"mean"``, or a ``target_gaps`` other
          than ``"own_rows"``;
        - ``conformal``, ``long_half_life``, ``session_shrink`` or
          ``emit_averaged``;
        - any diagnostic but ``emit_drift``, ``emit_clocks`` and
          ``emit_error_inflation``;
        - any other setting not known to keep the state free of the row
          order.

        Such a spec's running sums are the same whatever order the rows are
        added in, to rounding. Measured
        over 200 rows, the coefficients differed by at most 6.7e-16 for
        ``ewridge`` and 1.4e-15 for ``rls``. The warning stays for
        :meth:`fit_predict_batches` over the same specs, whose predictions are
        out-of-sample and so move with the order: by up to 0.087 for
        ``ewridge`` on those rows. It stays for every model whose fit
        depends on the order it learns rows (``sgd``, ``pa``, ``ftrl``,
        ``quantile`` and a reweighting ``huber`` differ materially with no decay at all), and
        for a model that chooses by its out-of-sample error, as ``lasso``
        chooses its penalty.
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
        """Return the coefficients of every fit the bank holds, one row per coefficient.

        Use it to read the coefficients from a bank, or from one loaded from a
        state file, without a row of data. For the coefficients on each row of a
        stream, read the ``coef`` field of :meth:`fit_predict`'s output, and for
        the sums behind a fit, :meth:`gram`.

        .. rubric:: Parameters

        ``spec``
            The spec to read, by name or by position. The default, ``None``,
            reads every spec and skips each one that has no coefficients (see
            Raises). A bank whose specs have no coefficients at all gives an
            empty frame, with the same columns.
        ``group``
            The group to read: one group key, as :meth:`groups` reports it, or a
            list of keys, with ``None`` in the list for the null group. The
            default, ``None``, reads every group. A key the bank has never seen
            gives no rows.

        .. rubric:: Returns

        A ``DataFrame`` with one row per (spec, group, instance, position), in
        spec order, then in :meth:`groups`' order. It leads with ``spec``, as
        :meth:`last_row`, :meth:`summary` and :meth:`describe` do. Every frame
        it returns has the same columns, so the frames of several banks stack
        with a plain ``pl.concat``. The values are the fit after the last row
        each model learned, which the next row's
        ``pred_<t>`` is computed from. That is the fit the output's ``coef`` field
        shows on the rows where it is written. The columns:

        ``spec``, ``group``, ``instance``
            The spec's name, the group key as :meth:`groups` reports it, and the
            instance's field suffix (``"@h500"``, or ``""`` for a spec with one
            instance). An instance is the part of a model that fits one
            half-life of a grid.
        ``half_life``, ``lam``
            The instance's decay, as :func:`rheon.spec.output_index`
            gives it: the half-life in clock units (``inf`` for no decay), or
            the ``lam``. The other one is null.
        ``weight_sum``
            The accumulated weight behind the fit, which the next row's
            ``weight_sum`` field reports.
        ``position``, ``target``, ``ridge``, ``feature_set``, ``penalty``
            :func:`rheon.spec.coef_index`'s columns: ``position``
            indexes the flat ``coef`` list, and the others name the
            slot it belongs to.
        ``cluster``, ``state``, ``class``
            ``coef_index``'s columns too: the ``kmeans`` center, the ``hmm``
            state or the ``ew_class`` class a position belongs to. Null for
            every other model.
        ``term``
            ``"intercept"``, a feature's name, ``"level"`` or ``"trend"`` for
            ``holt``, or ``"rho"`` for ``deco``.
        ``coef``
            The coefficient, in the features' original units. Null until the
            model's first solve, and null wherever the model reports no
            number, as the ``coef`` field is on those rows: a fit withheld as
            too ill-conditioned to keep a digit, or an ``ew_class`` class no
            row has carried yet.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``TypeError``
            ``group`` is not a str, a list of them with ``None`` allowed, or
            ``None``.
        ``ValueError``
            ``spec`` names a spec whose model has no coefficients to index:
            ``ew_cov``, which gives statistics; ``seqtest``, which gives
            evidence; ``micro``, whose number of clusters varies; and
            ``marginal``, ``rcov``, ``corrchange``, ``bocpd`` and ``audit``.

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

        To read one slot of a grid, filter on its columns, such as
        ``coefs.filter(pl.col("ridge") == 0.1)``. To lay the terms out as
        columns, pivot the frame on every column that tells two fits apart:
        ``pivot("term", index=["spec", "group", "instance", "target",
        "ridge", "feature_set", "penalty", "cluster", "state", "class"],
        values="coef")``.

        .. rubric:: See also

        - :func:`rheon.spec.coef_index`, the layout of a spec's
          ``coef`` list.
        - :meth:`last_row`, the whole output of each model's last row.
        - :meth:`gram`, the Gram a fit is solved from.
        - :meth:`solve_failures`, the solves that needed help.

        .. rubric:: Notes

        ``coef`` can be filled before ``pred_<t>`` is. ``pred_<t>`` waits for
        ``min_weight``, while ``coef`` reads each solve the model has run, and
        a model's solve schedule can run one sooner. For example, an
        ``ewridge`` with three coefficients, ``min_weight=10``, a half-life of
        100 and the default schedule carries coefficients on its third row,
        while its ``weight_sum`` reads near 2. :func:`rheon.spec.ewridge`
        gives its schedule (``solve_every``). A coefficient read while ``weight_sum`` is below
        ``min_weight`` comes from fewer rows than the spec asks of a
        prediction.

        Sweeping every spec skips the ones with no coefficients, since the
        question was about the coefficients in the bank. Naming one of them
        still raises, since then the question was about that spec.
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
        self, spec: str | int | None = None, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return each model's output on the last row it did not skip, one row per spec and group.

        Use it to see how each model was doing at the end of a stream, from the
        bank or from one loaded from a state file, without keeping the output
        frame. For the coefficients alone, whichever row was last, use
        :meth:`coef`, and for what each model was fed, :meth:`summary`.

        .. rubric:: Parameters

        ``spec``
            The spec to read, by name or by position. The default, ``None``,
            reads every spec.
        ``group``
            The group to read: one group key, as :meth:`groups` reports it, or a
            list of keys, with ``None`` in the list for the null group. The
            default, ``None``, reads every group. A key the bank has never seen
            gives no rows.

        .. rubric:: Returns

        A ``DataFrame`` with ``spec`` and ``group``, then the row
        :meth:`fit_predict` reported for that row, field for field, unnested:
        ``pred_<t>``, ``resid_<t>``, ``weight_sum``, ``settled_frac``,
        ``withheld_reason``, the diagnostics' fields, and ``coef`` where the
        row carried it. Rows come in
        spec order, then in :meth:`groups`' order. Specs with different fields
        are stacked into one frame, so a field a spec does not write is null
        on its rows; ``withheld_reason`` is a ``Categorical``, as every
        spec's is. The row is the last one the model predicted, whether or
        not it learned from it: a row of weight 0 or with a null target
        replaces it, and a skipped row does not. A group whose every row so
        far was skipped is a row of nulls.

        ``coef`` is on the row where the output carried it: by default each
        group's last row in a chunk that was not skipped, and under ``coef_every`` or
        ``max_rows_between_coefs`` only a row on that schedule. So it can be
        null here where :meth:`coef` has the fit.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``TypeError``
            ``group`` is not a str, a list of them with ``None`` allowed, or
            ``None``.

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

        To compare saved banks, stack their last rows, each marked with its
        file:

        .. code-block:: python

            bank.save("bank.state")                             # one saved bank; list more
            files = ["bank.state"]
            table = pl.concat(
                [rp.ModelBank.load(f).last_row().with_columns(file=pl.lit(f)) for f in files],
                how="diagonal_relaxed",
            )

        .. rubric:: See also

        - :meth:`coef`, the coefficients of each fit, one row per
          coefficient.
        - :meth:`summary`, what each model was fed.
        - :meth:`fit_predict`, whose output fields this row repeats.

        .. rubric:: Notes

        The row travels with the state, so a bank loaded from a file gives the
        row its saved bank would. :meth:`predict` does not move it, and a chunk
        that ends in skipped rows leaves the row before them.
        """
        names = self._native.spec_names()
        picked = (
            range(len(names)) if spec is None else [self._spec_index(spec, "ModelBank.last_row")]
        )
        wanted = _group_keys(group, "ModelBank.last_row")
        frames: list[pl.DataFrame] = []
        for i in picked:
            keys, struct = self._native.last_row(i, wanted)
            frames.append(
                pl.DataFrame(
                    [
                        pl.Series("spec", [names[i]] * len(keys), pl.String),
                        pl.Series("group", keys, pl.String),
                        struct,
                    ]
                ).unnest(names[i])
            )
        return pl.concat(frames, how="diagonal_relaxed")

    def summary(
        self, spec: str | int | None = None, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return what each model has been fed, one row per spec and group.

        Use it after a run to see how many rows each model learned, skipped or
        reset on, and whether it is warmed up, from the bank or from one
        loaded from a state file. For each input column's statistics use
        :meth:`describe`, and for findings about the data, :meth:`check`.

        .. rubric:: Parameters

        ``spec``
            The spec to read, by name or by position. The default, ``None``,
            reads every spec.
        ``group``
            The group to read: one group key, as :meth:`groups` reports it, or a
            list of keys, with ``None`` in the list for the null group. The
            default, ``None``, reads every group. A key the bank has never seen
            gives no rows.

        .. rubric:: Returns

        A ``DataFrame`` with one row per (spec, group), in spec order, then in
        :meth:`groups`' order. The counts and ranges cover every row routed to
        the group since its state began, undecayed, so they say what the model
        learned from, not what it still remembers. Every count is an
        ``Int64``. The columns:

        ``spec``, ``group``
            As :meth:`groups` reports them.
        ``rows_fed``
            The rows routed to the group, skipped or not, as :meth:`groups`
            counts them.
        ``rows_processed``
            The rows the models saw: every feature and the weight usable.
        ``rows_skipped``
            ``rows_fed - rows_processed``: the rows with a null, NaN, infinite
            or out-of-bound feature or weight.
        ``rows_learned``
            The processed rows with a positive weight and, for a model with
            targets, at least one usable target. A formula target's row counts
            when it is released with a value, once its window has closed.
        ``rows_zero_weight``
            The processed rows with weight 0: they were scored, nothing was
            learned, and the clock stayed where it was.
        ``weight_sum``
            The sum of the processed rows' weights, 1 for a row without a
            weight column. It is undecayed, so it is not the output's
            ``weight_sum`` field.
        ``clock_min``, ``clock_max``, ``clock_last``
            The range of the clock fed, and its last value, exactly, in the
            clock column's own dtype, as :meth:`groups` gives ``clock_last``.
            Null for a spec without a clock.
        ``session_changes``
            The rows whose session differed from the row before.
        ``clock_backwards``
            The rows whose clock fell below the row before within a session,
            which ``on_step_back`` and ``restart_after_step_back`` decided
            about (both resets and stale rows skipped under
            ``on_step_back="skip"``).
        ``resets``
            The rows at which ``session_gap = "reset"`` or
            ``restart_after_step_back`` reset the model.
        ``solve_failures``
            The solves that needed jitter or kept the previous fit, which
            :meth:`solve_failures` reports.
        ``refit_given_up``
            The targets whose refit of their first rows was given up, past the
            spec's ``refit_budget`` or past the cap on how long its buffer of
            rows ages. Four models refit their first rows and count it:
            ``huber``, ``quantile``, ``sgd(loss="huber")``, and a ``marginal``
            whose bins refit (``bin_refit_rows``). 0 on every other spec.
        ``labels_missing``, ``labels_dropped``
            Under ``label_clock``, the rows whose targets were never learned.
            ``labels_missing`` counts the rows not skipped whose
            ``label_clock`` is null.
            ``labels_dropped`` counts the rows held for their ``label_clock``
            time and dropped, by ``held_overflow="drop_oldest"`` or by a clock
            that reset the model. 0 on every other spec.
        ``labels_outside_window``
            Under ``label_clock`` with a ``window_size``, the rows whose label
            came when the row was already ``window_size`` old, by its own
            clock, at the row it would be learned before: never learned, since
            the window holds rows by their own clock, not their label time.
            Each still has its served prediction scored by the residual
            diagnostics that keep no window, though by no windowed
            ``sigma``. 0 on every other spec.
        ``label_window_inherited``
            Under ``label_clock`` with a ``window_size``, in a bank loaded
            from a file an earlier version saved: whether the group's window
            still holds rows that version kept by their label time, which no
            file can key again by their own time. While it does, every field
            that reads the window is withheld, with ``withheld_reason``
            ``inherited_label_window``; once those rows have left the window
            it holds what a fresh run's does. Under a ``sigma`` cut by the
            window, it stays true, and ``sigma`` and what reads it withheld,
            until the errors of the predictions served from such a window
            have left the residual spread's window too, up to a window more.
            False on every other spec.
        ``label_max_age``
            Under ``embargo``, ``label_clock`` or a formula target, the
            largest age at which a held row was learned since the bank was
            built or loaded: the clock from the
            row to the row whose prediction it was learned before, a step
            longer than ``gap_cap`` counted as ``gap_cap``, in clock units
            (seconds on a temporal clock), as a ``Float64``. Under one
            ``embargo`` it is the delay or a step more; under ``label_clock``
            it says how old the slowest target was when it arrived, against
            the spec's ``window_size`` and ``half_life``. Rows released at
            the end of a stream by advancing the clock past them are not
            counted. It is not saved with the state, since a file cannot
            rebuild a maximum over rows it no longer holds: a loaded bank
            counts from its load. Null with no delay, and before the first
            held row is learned since then.
        ``settled_frac``
            How far the first instance (the part of the model that fits the
            spec's first half-life) has come toward its steady state under
            decay, after the last row: the fraction the next row's ``settled_frac`` field
            reads. Under ``embargo`` it counts the clock the held rows have
            covered too. Null where the model has no such reading.
        ``weight_sum_settled``
            The weight the model's ``weight_sum`` tops out at, projected from
            where it stands (see Notes). It says, before the model gets there,
            whether a ``min_weight`` can be met. Null after a single row, with
            no decay, and under ``window_size``.
        ``error_inflation``
            The largest ratio the ``max_error_inflation`` gate checks, over the
            first instance's slots (see Notes). Null where the model has no
            such gate.
        ``support_coef_min``, ``support_coef_min_feature``, ``n_coef``
            The smallest coefficient's data share, the feature it belongs to,
            and the number of coefficients a target, read from the model's
            first instance after the last row, as ``settled_frac`` and
            ``error_inflation`` are.

        An ``audit`` (:func:`rheon.spec.audit`) reads every row and
        learns from none: its ``rows_processed`` is ``rows_fed``, its
        ``rows_skipped`` is 0, and its ``rows_learned`` and ``n_coef`` are
        null. What it counted is :meth:`audit`'s.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``TypeError``
            ``group`` is not a str, a list of them with ``None`` allowed, or
            ``None``.
        ``ValueError``
            ``spec`` is ``None`` and two specs read clocks of different
            dtypes, which one clock column cannot hold. Read them one spec at a
            time, as for :meth:`groups`.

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

        - :meth:`describe`, each input column's statistics.
        - :meth:`check`, findings about the data, read from this summary and
          more.
        - :meth:`solve_failures`, one of these columns alone.
        - `Is it ready?
          <https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#is-it-ready>`__,
          on ``settled_frac``, ``error_inflation`` and ``weight_sum_settled``.

        .. rubric:: Notes

        The counts are kept in the state file, so a bank loaded from a file
        gives them too. :meth:`predict` moves none of them, and feeding the
        same rows in one chunk or a thousand gives the same numbers to the
        bit.

        ``settled_frac`` reads the model's own decay, ``half_life``, as
        ``min_settled_frac`` and the readiness warnings do. It does not read a
        second memory the model keeps beside it, such as ``holt``'s trend: the
        diagnostics wait for the longest of those instead (`One memory per
        diagnostic
        <https://github.com/rheon-dev/rheon/blob/main/docs/DIAGNOSTICS.md#one-memory-per-diagnostic-run-once-or-windowed>`__).

        ``error_inflation`` is ``ewridge``'s ``sqrt(1 + edf / (n_kish - edf -
        1))`` (``sqrt(1 + edf / n_kish)`` under
        ``error_inflation_form="in_sample"``),
        ``rls``'s ``sqrt(1 + k_total / n_kish)`` and ``lasso``'s
        ``sqrt(1 + df / n_kish)``. ``kalman``'s gate reads each row's own
        value, so its reading here is the gate's mean over the design,
        ``sqrt(1 + sum_i P_ii E[z_i^2] / R)``.

        ``weight_sum_settled`` is ``(W - w1 * (1 - s)) / s``. ``W`` is the
        accumulated weight a next row would report as ``weight_sum``, ``w1`` a
        row's weight (1 without a weight column, the rows' mean with one), and
        ``s`` how far the learned rows have come toward their steady state.
        ``s`` is ``settled_frac`` except under ``embargo``, where the held rows' clock
        is left out: ``W`` has neither decayed by nor accumulated them, and the
        projection pairs a weight with the clock it has covered. On a regular
        stream, rows ``d`` apart of one weight, it is exactly the ceiling
        ``1 / (1 - 2 ** (-d / half_life))`` times that weight, from the second
        row on. It is exactly 0 where ``W - w1 * (1 - s)`` is within its own
        rounding: a model whose weight is still its first row's alone, which
        would otherwise read a few 1e-16 above or below 0, by the platform's
        math library. The rounding allowed is ``8 * 2**-53`` times the rows
        read times ``W + w1``.
        """
        n = len(self._native.spec_names())
        picked = range(n) if spec is None else [self._spec_index(spec, "ModelBank.summary")]
        return self._native.summary(list(picked), _group_keys(group, "ModelBank.summary"))

    def describe(
        self, spec: str | int | None = None, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return statistics of each input column each model was fed, one row per column.

        Use it to see the counts and moments of the features, targets and
        weight each model was fed, from the bank or from one loaded from a
        state file. For each model's row counts use :meth:`summary`, and for
        findings about the data, :meth:`check`.

        .. rubric:: Parameters

        ``spec``
            The spec to read, by name or by position. The default, ``None``,
            reads every spec.
        ``group``
            The group to read: one group key, as :meth:`groups` reports it, or a
            list of keys, with ``None`` in the list for the null group. The
            default, ``None``, reads every group. A key the bank has never seen
            gives no rows.

        .. rubric:: Returns

        A ``DataFrame`` with one row per (spec, group, input column), in spec
        order, then in :meth:`groups`' order, and within each group the
        features, then the targets, then the weight column. The columns:

        ``spec``, ``group``
            As :meth:`groups` reports them.
        ``column``, ``role``
            The column's name, and ``"feature"``, ``"target"`` or ``"weight"``.
        ``count``, ``unusable_count``
            The rows fed, split in two. A value counts when it is finite and
            within the input bound, as the models take it, and is unusable
            otherwise: a Polars null, NaN, an infinity and a magnitude beyond
            the bound alike. So ``unusable_count`` is not Polars'
            ``null_count``, which counts the nulls alone.
        ``mean``, ``std``, ``min``, ``max``
            Over the counted values of every row fed, skipped rows included,
            undecayed and in row order, so chunking
            cannot move them. ``std`` is the sample standard deviation
            (``ddof=1``), null below two values.

        A model with no targets lists none. An ``ew_class`` label column has
        its counts only. A ``seqtest`` that compares two specs (``a=`` and
        ``b=``) lists as its target the value it tests on each row,
        ``|resid_b| - |resid_a|``, named as the spec names it. A formula target counts the
        value each row is learned from, when the row is learned: a null until
        the row's window closes and its ``embargo`` passes, and a null for a
        row still held when the input ends.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``TypeError``
            ``group`` is not a str, a list of them with ``None`` allowed, or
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

        - :meth:`summary`, each model's row counts.
        - :meth:`check`, which reads these statistics for its findings.
        - :meth:`audit`, the fuller counts an ``audit`` spec keeps.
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
        """Return the Gram behind a spec's fit, per group and instance, as numpy arrays.

        Use it to do with a fit's Gram what the model does not: a custom
        penalty, an information criterion, a condition number, standard errors,
        or a fit pooled over groups, with the functions of
        :mod:`rheon.gram`. For the coefficients alone use :meth:`coef`,
        and for the sums of a group that has closed, :meth:`closed_groups`.

        .. rubric:: Parameters

        ``spec``
            The spec to read, by name or by position. Only ``ewridge``,
            ``lasso`` and ``ew_cov`` report. Every other model gives an empty
            list, which is not an error: ``huber`` and ``quantile`` keep a
            reweighted Gram per target that is not exported, ``rls`` keeps a
            Cholesky factor, ``kalman`` a covariance, and the gradient models
            no second moment.
        ``group``
            The group to read: one group key, as :meth:`groups` reports it, or a
            list of keys, with ``None`` in the list for the null group. The
            default, ``None``, reads every group, in :meth:`groups`' order. A key
            the bank has never seen gives an empty list.
        ``dtype``
            The dtype of ``comoments`` and ``lag_comoments``: ``"float64"``, the
            default, or ``"float32"``, which halves their bytes (see Notes). A
            numpy or Polars dtype of either is taken too. Every other array
            stays float64.
        ``layout``
            ``"full"``, the default, for ``comoments`` as a ``(k, k)`` matrix,
            or ``"packed"`` for its upper triangle with the diagonal, row by row,
            a 1-D array of ``k * (k + 1) // 2``: about half the bytes (see
            Notes). ``lag_comoments`` is never packed, since a lagged matrix is
            not symmetric.

        .. rubric:: Returns

        A list of dicts, one per (group, instance), an instance being the
        part of the model that fits one half-life, and one per Gram where a
        spec reads several. Under ``target_gaps = "own_rows"``, the default,
        targets missing on different rows are fitted from Grams of their own,
        one per set of targets present on the same rows, and each dict names
        its ``targets``. ``k`` is the number of columns, and the arrays are
        exponentially weighted (EW) and decayed on the model's own clock. Each
        dict has:

        ``group``, ``instance``
            The group key as :meth:`groups` reports it (``""`` for a spec
            without a ``group`` column, ``None`` for a null key), and the
            instance's field suffix (``"@h500"``, or ``""`` for a single
            instance).
        ``columns``, ``targets``
            What the axes mean. ``columns`` is the spec's features, with
            ``"intercept"`` first when the spec has one: the ``term`` names of
            :func:`rheon.spec.coef_index`. ``targets`` is the target
            names the per-target arrays are indexed by: the spec's, or the ones
            this Gram's rows belong to. It is empty for ``ew_cov``, which
            learns from none. The names make the dict self-describing, so
            :mod:`rheon.gram` takes a column or a target by name.
        ``weight_sum``
            The accumulated weight behind these moments.
        ``n_kish``
            Kish's effective sample size, ``weight_sum**2 / sum(w**2)``: the
            number of equally weighted rows these moments are worth, which a
            standard error divides by (see Notes). ``None`` before the first
            row, and under a hard window where subtracting the rows that leave
            keeps no digit of the sum of squared weights.
        ``means``
            The EW column means, shape ``(k,)``.
        ``comoments``
            The centered co-moments, the EW analogue of a centered ``X'X / n``,
            shape ``(k, k)``, or packed under ``layout="packed"``. Centering is
            what keeps them accurate at a large offset.
        ``cross_moments``
            Per target, the uncentered cross-moments ``E[z*y]``, with ``z`` a
            row's columns and ``y`` the target, over the rows the target was
            present on, shape ``(n_targets, k)``. Empty for
            ``ew_cov``.
        ``means_by_target``
            Per target, the column means over the rows it was present on, shape
            ``(n_targets, k)``: what its cross-moments are centered at, and its
            intercept is recovered from. They equal ``means``, to rounding, for
            a target present on every row the Gram learned, which every target
            is under ``target_gaps = "own_rows"``. Under ``"pairwise"`` a
            target with gaps has its own. :func:`rheon.gram.solve` reads
            them. Empty for ``ew_cov``.
        ``cross_centered``
            Per target, the cross-moments centered at its column means and its
            own mean, ``E[(z - m_t) * (y - ybar_t)]``, shape
            ``(n_targets, k)``: what the model solves from, and what
            :func:`rheon.gram.solve` reads. Empty for ``ew_cov``.
        ``target_weights``
            Per target, the accumulated weight, shape ``(n_targets,)``. It
            differs from ``weight_sum`` when targets have different null
            patterns.
        ``target_means``, ``target_vars``
            Per target, the EW mean and centered variance of the target itself,
            shape ``(n_targets,)``, in the same arithmetic as ``comoments``: a
            target's variance here is, to the bit, the one an ``ew_cov`` over
            that column would report. Empty for ``ew_cov``.
        ``target_n_kish``
            Per target, Kish's effective sample size over that target's rows,
            ``target_weights**2 / sum(w**2)``. ``nan`` for a target that has not
            seen a weighted row, and under a hard window where the squared
            weights keep no digit, as for ``n_kish``. Empty for ``ew_cov``.
        ``lags``, ``lag_comoments``
            The lags an ``ew_cov(lags=[...])`` accumulates at, in the order
            given, and their cross-moments as an ``(L, k, k)`` array, ``L`` the
            number of lags. ``lag_comoments[l][a][b]`` is
            ``E_w[d_a(t) * d_b(t - lags[l])]``, both deviations taken against
            the mean before the row. The matrix is not symmetric for a lag
            above 0, since ``a`` leading ``b`` is not ``b`` leading ``a``, and
            at lag 0 it would be ``comoments`` exactly. Both are ``None`` for a
            spec without ``lags``.

        Values are in the features' original units. The intercept, when the
        spec has one, is column 0: a constant 1, so it has zero variance in
        ``comoments``. Under a ``window_size`` every array is the hard
        window's, the target moments included, since the window's snapshots
        carry them too. So :func:`rheon.gram.solve` on it fits the
        hard window as it stood after the last row.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``TypeError``
            ``group`` is not a str, a list of them with ``None`` allowed, or
            ``None``.
        ``ValueError``
            ``dtype`` is not float64 or float32, or ``layout`` is not
            ``"full"`` or ``"packed"``. Under ``dtype="float32"``, an entry
            float32 cannot hold to its precision, which the message names by
            its column (see Notes).
        ``ModuleNotFoundError``
            numpy is not installed. It is not a dependency of this package, as
            it is not of Polars: ``pip install rheon[numpy]`` adds it.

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

        - :mod:`rheon.gram`, the functions that pool, narrow and solve
          these dicts.
        - :meth:`closed_groups`, the same sums for each group that has closed.
        - :meth:`coef`, the fit the model solved.
        - `How a Gram stands in for the rows
          <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md#how-a-gram-stands-in-for-the-rows>`__.

        .. rubric:: Notes

        **Why the Gram is exported.** The Gram is the expensive part of a
        fit, and it is already exact, centered, decayed on the
        model's own clock with its session and ``gap_cap`` handling, and
        resumable. Without it, anything other than the model's own solve
        (a custom penalty, an information criterion, ``cond(G)``, a scree
        plot, forward stepwise, orthogonal matching pursuit, or a fit checked
        by hand) would recompute ``X'X`` from the raw data in a second pass.
        It comes from one pass over data that is never materialized, at
        every point in the stream rather than one, and it holds the matrices
        the deployed model solves against. It is not a speed claim: for one
        Gram computed at once over materialized data, BLAS ``dgemm`` is blocked,
        vectorized, and comfortably faster. The target moments make the
        export a complete sufficient statistic. With the cross-moments alone
        a saved Gram gives no residual variance, no R², no information
        criterion and no standard error, since each of them needs ``Var[y]``.

        **Kish's size.** ``weight_sum`` counts weight, not rows, so it is not
        a sample size. ``(1 + lam**d) / (1 - lam**d)`` is the Kish size of an
        EW window of unit rows ``d`` clock units apart, with
        ``lam = 0.5 ** (1 / half_life)``. It is scale-free: decay scales
        ``weight_sum**2`` and ``sum(w**2)`` by the same factor, so it does not
        shrink when a stream goes quiet. It says how many rows these moments average, not how old
        they are, which ``weight_sum`` and ``target_weights`` say. Under a
        hard window it is ``None`` where the window's sum of squared weights is
        no more than ``64 eps`` times the history's: a window of rows far lighter than
        the history, where the ratio would be rounding.

        **The centered cross-moments.** ``cross_centered[t]`` equals
        ``cross_moments[t] - means_by_target[t] * ybar_t`` in exact
        arithmetic. Formed in floating point at a level ``L``, that difference
        carries a rounding error of about ``L**2 * eps``, so the model keeps
        the centered form itself.

        **The two moment forms.** Mixing the raw and the centered forms gives
        a wrong answer, not an error, so the identities between them are
        stated here, with ``coef[t]`` target ``t``'s coefficients, intercept
        first. For a target present on every row the Gram holds, which is
        every target under ``target_gaps = "own_rows"``:

        .. code-block:: text

            raw = comoments + outer(means, means)
            raw @ coef[t] == cross_moments[t]                       (up to the ridge term)

        and, for a spec with an intercept, every target's centered form the
        model solves, up to the ridge term, with ``m = means_by_target[t]``
        and ``ybar = cross_moments[t][0]``:

        .. code-block:: text

            comoments[1:, 1:] @ coef[t][1:] == cross_centered[t][1:]
            coef[t][0] == ybar - m[1:] @ coef[t][1:]

        With an intercept, ``raw[0] == means``.

        **A compact Gram.** ``comoments``, and ``lag_comoments`` under
        ``lags``, are the arrays that grow as ``k²``: ``comoments`` is 800 MB
        a Gram in float64 at 10,000 columns. Together, the two options make
        ``comoments`` a quarter of its bytes and ``lag_comoments`` half, since
        it is never packed. Every function of
        :mod:`rheon.gram` takes either, merging and solving in float64
        whatever it is given. The state itself stays float64 and whole: the
        options shape only what is handed back.

        Under ``dtype="float32"`` each entry is the float64 rounded to
        nearest, so it is within ``2**-24`` of it, relative, about 6e-8, and a
        solve read from it carries that error times the system's condition
        number. The other arrays stay float64: they are ``k`` long, and the
        means are what a merge's spread term is made of. An entry is refused
        when float32 cannot hold it to that precision: past float32's largest
        number, about 3.4e38, which would read ``inf``, or nonzero and below
        its smallest normal number, about 1.2e-38, which would read 0 or keep
        fewer digits. A column spread 1e20 wide, or 1e-20, gets there, since
        its variance squares the scale. Rescale it with Polars before the
        bank, or read the Gram in float64.

        Under ``layout="packed"`` entry ``(i, j)`` with ``i <= j`` is at
        ``i * (2 * k - i + 1) // 2 + (j - i)``, the order of
        ``numpy.triu_indices(k)``, and ``(j, i)`` is the same entry. Laid back
        into a ``k x k`` array ``m`` by ``m[np.triu_indices(k)] = packed`` and
        mirrored, it is the full layout's matrix, bit for bit, since the
        model keeps the matrix symmetric. A closed row's ``comoments`` is
        packed the same way.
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
        """Return the feature and target pairs a ``marginal`` spec keeps, one row per pair.

        Use it to rank features by how each one alone relates to a target, from
        the bank or from one loaded from a state file. For a spec of another
        model use :meth:`gram`, which gives an ``ew_cov``'s moments, and for
        what an ``audit`` counted, :meth:`audit`.

        .. rubric:: Parameters

        ``spec``
            The ``marginal`` spec to read, by name or by position.
        ``group``
            The group to read: one group key, as :meth:`groups` reports it, or a
            list of keys, with ``None`` in the list for the null group. The
            default, ``None``, reads every group. A key the bank has never seen
            gives an empty frame.

        .. rubric:: Returns

        A ``DataFrame`` with one row per (group, instance, feature, target),
        an instance being the part of the model that fits one half-life:
        groups sorted, targets in the spec's order, and features in the spec's
        order within each. Its moments are exponentially weighted (EW). The
        columns:

        ``spec``, ``group``, ``instance``
            The spec's name, and the group and instance as :meth:`gram` reports
            them: ``""`` for a spec without a ``group`` column, and ``""`` for a
            single instance, else the field suffix, such as ``"@h500"``.
        ``half_life``, ``lam``
            The instance's decay, as :meth:`coef` gives it.
        ``feature``, ``target``
            The pair's feature column, and the target's name: its column,
            unless :func:`rheon.target` gave it another name.
        ``weight_sum``
            The target's accumulated weight ``W_t``: the rows where the target
            was present, weighted and decayed. It differs from the output's
            ``weight_sum`` when targets have different null patterns.
        ``n_kish``
            ``W_t^2 / Q_t``, with ``Q_t`` the accumulated squared weight:
            Kish's effective sample size, the number of equally weighted rows
            that carry the same information. Null before the target's first
            row, and under a hard window where subtracting the rows that leave
            keeps no digit of ``Q_t`` (at most ``64 eps`` times the history's).
        ``mean_x``, ``var_x``, ``mean_y``, ``var_y``, ``cov``
            The pair's EW moments, in population form over the decayed
            weights, so a variance is never negative.
        ``corr``, ``beta``, ``t_stat``
            ``cov / sqrt(var_x var_y)``; ``cov / var_x``, the slope of the
            target on that feature alone; and
            ``corr * sqrt((n_kish - 2) / (1 - corr^2))``, the t-statistic of
            that correlation at Kish's size.
            Read ``t_stat`` as a scale to compare pairs by, not as a p-value:
            the rows are neither independent nor Gaussian. Each is null until
            ``weight_sum`` reaches the target's ``min_weight``, null while the
            instance's ``settled_frac`` is below ``min_settled_frac``, and null
            where it is undefined (a constant column, ``n_kish <= 2``). Both gates
            withhold ``t_stat_serial``, the ``lag_corr_*`` columns, ``phi_x``,
            ``phi_y`` and the split columns too. ``n_serial``, a count as
            ``n_kish`` is, stays.

        With ``lags``, four more list columns and four numbers:

        ``lag_corr_xx``, ``lag_corr_yy``
            Each series' own autocorrelation at the spec's lags (see Notes on
            the first rows).
        ``lag_corr_xy``, ``lag_corr_yx``
            The feature now against the target ``l`` rows back, and the target
            now against the feature ``l`` rows back, at each of ``cross_lags``
            (every lag by default). Absent under ``cross_lags=[]``. Notes say
            how to read them for a lead or a lag.
        ``n_serial``, ``t_stat_serial``
            ``n_kish`` divided by Bartlett's serial-dependence factor, and the
            statistic against it. Null without ``serial_rule``.
        ``phi_x``, ``phi_y``
            The per-row decays fitted under ``serial_rule = "geometric"``. Null
            otherwise, and null when fewer than two kept lags are positive.
            They are fitted from the lag correlations, so both gates withhold
            them where they withhold those.

        With ``bins`` or ``bin_edges``, the nonlinear view. These columns are
        present whenever the spec asked for bins, and hold empty lists and
        nulls until the edges are fixed:

        ``bin_edges``
            The feature's interior edges, fixed once and never moved. Ragged: a
            feature keeps only the bins it can support, so a binary feature has
            two bins and a constant one has a single bin.
        ``bin_n``, ``bin_mean_y``, ``bin_var_y``
            The target's weight, mean and variance inside each bin: the
            feature's response curve. Each has one more entry than
            ``bin_edges``, since the outer two bins are open. A bin no row has
            landed in has ``bin_n = 0`` and null for the two moments. Under
            ``bin_stat="huber"`` the mean is Huber's M-location of the bin's
            rows, and the variance the mean square of their deviations from
            it, clipped at the cut. The weight is the rows' either way
            (:func:`rheon.spec.marginal`).
        ``split_gain``, ``split_at``
            The fraction of the target's variance removed by the best single
            cut of the feature, and where that cut falls. It compares directly
            with ``corr ** 2``, so ``split_gain - corr ** 2`` is the nonlinear
            surplus.
        ``split_gain_t``
            The ``t_stat`` a ``corr`` would need to match that gain, against
            ``n_serial`` where there is one. It is optimistic, since the cut
            was chosen as the best of the candidates: a ranking, not a p-value.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``TypeError``
            ``group`` is not a str, a list of them with ``None`` allowed, or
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

        - :func:`rheon.spec.marginal`, the spec, its lags and its
          bins.
        - :meth:`closed_groups`, the same columns for each group that has
          closed, as ``pair_<column>``.
        - :meth:`gram`, the moments of an ``ewridge``, ``lasso`` or
          ``ew_cov``.

        .. rubric:: Notes

        The pairs are read from the state, so a bank loaded from a file
        reports them as the bank that saved it would. Feeding the rows in one
        chunk or a thousand gives the same numbers to the bit.

        As in ``ew_cov``, a lagged moment starts at 0 and takes its first
        product when a learned row has one ``l`` rows back. So each of the
        four lag columns reads 0.0, not null, at a lag ``l`` while a group has
        learned no more than ``l`` rows and ``weight_sum`` has reached
        ``min_weight``. Below ``min_weight`` each is null, as ``corr`` is.

        For two series that describe the same moment, a feature whose
        ``lag_corr_yx[0]`` exceeds its ``corr`` leads the target, and one
        whose ``lag_corr_xy[0]`` does follows it. That reading does not hold
        against a forward-looking target, one built from the rows after its
        own. There the target ``l`` rows back is built partly from the
        feature's newest ``l`` rows, so a feature built from the same rows'
        information shows ``lag_corr_xy`` above ``corr`` however it is sampled.
        """
        return self._native.marginal(
            self._spec_index(spec, "ModelBank.marginal"), _group_keys(group, "ModelBank.marginal")
        )

    def dependence(
        self, spec: str | int, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return the nonlinear dependence table a ``dependence`` spec keeps, one row per pair.

        Use it to inspect mutual information, Miller-Madow MI, Spearman's rho,
        Kendall's tau-b, and Chatterjee's xi for every ``(feature, target)``
        pair from a live bank or one loaded from a state file. For linear
        moments, lags, and binned mean response curves, use :meth:`marginal`.

        .. rubric:: Parameters

        ``spec``
            The ``dependence`` spec to read, by name or by position.
        ``group``
            The group to read: one group key, as :meth:`groups` reports it, or a
            list of keys, with ``None`` in the list for the null group. The
            default, ``None``, reads every group. A key the bank has never seen
            gives an empty frame with the same schema.

        .. rubric:: Returns

        A ``DataFrame`` with one row per ``(group, instance, feature, target)``:
        groups sorted, targets in the spec's order, and features in the spec's
        order within each. The columns:

        ``spec``, ``group``, ``instance``
            The spec's name, group key (``""`` without a ``group`` column), and
            instance suffix (``""`` for a single instance, else ``"@h..."``).
        ``half_life``, ``lam``
            The instance's decay, as :meth:`marginal` and :meth:`coef` give it.
        ``feature``, ``target``
            The pair's feature column and target name.
        ``weight_sum``
            The target's accumulated weight over the active sample (decayed, or
            inside the rolling window).
        ``mi``, ``mi_mm``, ``spearman``, ``kendall``, ``xi``
            Included for each active measure in the spec's ``measures`` order.
            Periodic rank measures (``spearman`` and ``xi``) are computed fresh
            from the current window even when ``rank_every`` or
            ``rank_every_rows`` throttles per-row output. Any measure is null
            while MI bin edges are still warming up, while the target is below
            ``min_weight`` or ``settled_frac`` is below ``min_settled_frac``,
            or when a column is constant in the window.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``ValueError``
            ``spec`` is not a ``dependence`` spec.

        .. rubric:: Example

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

        - :func:`rheon.spec.dependence`, the spec and its measures.
        - :meth:`marginal`, the linear pair table and binned response curves.
        """
        return self._native.dependence(
            self._spec_index(spec, "ModelBank.dependence"),
            _group_keys(group, "ModelBank.dependence"),
        )

    def smoothed_tail(
        self, spec: str | int, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return the smoother's last observations of a ``kalman`` spec, from the state.

        A ``kalman`` spec with ``smooth_lag = L`` writes an observation's
        smoothed coefficients on the row that completes ``L`` observations
        after it. The last ``L`` observations of each target have no such row
        yet, and the stream may have none to come. Use this to read them from
        the bank, or from one loaded from a state file, at the end of a
        stream.

        .. rubric:: Parameters

        ``spec``
            The ``kalman`` spec to read, by name or by position.
        ``group``
            The group to read: one group key, as :meth:`groups` reports it, or a
            list of keys, with ``None`` in the list for the null group. The
            default, ``None``, reads every group. A key the bank has never seen
            gives an empty frame.

        .. rubric:: Returns

        A ``DataFrame`` with one row per (group, instance, target,
        observation), groups sorted, targets in the spec's order, and each
        target's observations oldest first. The newest is the filter's own
        value; each older one is smoothed with the observations after it. The
        columns:

        ``spec``, ``group``, ``instance``, ``half_life``, ``lam``
            As :meth:`marginal` gives them.
        ``target``
            The target's name.
        ``smoothed_for``
            The observation's clock, in the clock column's own type, or its
            row index in the group with no clock column.
        ``withheld_reason``
            ``"below_min_weight"`` where the spec's ``min_weight`` withheld
            that row's prediction, ``"not_observed"`` for a target its shared
            covariance (``share_p``) had not yet seen, null where the value
            stands.
        ``smoothed_coef``
            The coefficients, laid out like one target's ``coef``, null where
            withheld and for a coefficient not yet sized.
        ``smoothed_se_coef``
            Under ``emit_smoothed_se``, their standard errors, laid out the
            same way.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``TypeError``
            ``group`` is not a str, a list of them with ``None`` allowed, or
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

        - :func:`rheon.spec.kalman`, ``smooth_lag`` and the smoothed fields.

        .. rubric:: Notes

        The values are read from the state, so a bank loaded from a file
        reports them as the bank that saved it would, and feeding the rows in
        one chunk or a thousand gives the same numbers to the bit. Under
        ``embargo`` or a formula target, this covers the last ``L`` released
        (learned) observations of each target; rows still waiting for their
        labels are not included.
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
        """Return what an ``audit`` spec counted, one row per column, pair of columns or clock.

        Use it to read the counts an ``audit`` keeps about the data itself:
        sentinel values, frozen feeds, few distinct values, heavy tails,
        duplicate columns and the clock's spacing. For the findings drawn from
        them use :meth:`check`, and for the statistics every spec keeps,
        :meth:`describe`.

        .. rubric:: Parameters

        ``spec``
            The ``audit`` spec to read, by name or by position
            (:func:`rheon.spec.audit`). The default, ``None``, reads the
            bank's one ``audit`` spec.
        ``group``
            The group to read: one group key, as :meth:`groups` reports it, or a
            list of keys, with ``None`` in the list for the null group. The
            default, ``None``, reads every group. A key the bank has never seen
            gives no rows.
        ``table``
            Which table to return: ``"columns"``, the default, one row per
            (group, column); ``"pairs"``, one row per (group, pair of columns),
            for a spec built with ``pairs=True``; or ``"clock"``, one row per
            group.
        ``pooled``
            ``True`` merges the groups the frame covers into one audit, as if
            they were one stream, and drops the ``group`` column. The counts
            merge exactly and the moments to rounding, and the counters past the cap
            and the digests approximately, as
            :func:`rheon.spec.audit` says. The default, ``False``, gives
            a row per group.

        .. rubric:: Returns

        A ``DataFrame`` led by ``spec``, as every reader of the bank's is, with
        every count an ``Int64``. ``table="columns"`` has ``spec``, ``group``
        and ``column``, then:

        ``rows_fed``, ``null_count``, ``nan_count``
            The rows read, then two kinds of value a model cannot learn from:
            the nulls, as Polars' ``null_count`` counts them, and the NaNs.
        ``pos_inf_count``, ``neg_inf_count``, ``beyond_bound_count``, ``count``
            The other kinds, each counted apart (``beyond_bound_count`` is
            finite but past ``1e100`` in magnitude), and ``count``, the usable
            values. The six counts add up to ``rows_fed``.
        ``mean``, ``std``, ``skew``, ``kurtosis``, ``min``, ``max``
            Over the usable values: ``std`` with ``ddof = 1``, and ``skew`` and
            the excess ``kurtosis`` as scipy's biased estimators. Null where
            undefined: no usable value, one, or no spread.
        ``median``, ``mad``, ``robust_z``
            The median and the median absolute deviation, exact while
            ``n_unique`` is not null and from a t-digest past the cap (about 1%
            of the rows in rank), and the largest robust z,
            ``max(max - median, median - min) / (1.4826 mad)``.
        ``n_unique``
            The distinct usable values, as Polars' ``n_unique`` counts them,
            with ``-0`` read as ``0``. Null past the spec's ``distinct_cap``.
        ``approx_n_unique``
            Present only when ``distinct_precision`` is set on the spec. The
            HyperLogLog++ estimated count of distinct usable values (whole
            stream, or the active window under ``distinct_window_rows`` or
            ``distinct_window_size``), rounded, an ``Int64``. Under
            ``pooled=True``, plain sketches merge by register-wise maximum
            and clock windows on a clock column merge their register
            frontiers at the latest group stamp, the clock's own values being
            one clock for every group. A row window, a clock window without a
            clock column (each group counts its own rows, with no shared
            clock), and a union past ``max_state_bytes`` do not pool: their
            pooled ``approx_n_unique`` is null, and every other column and
            table pools as ever.
        ``top_value``, ``top_count``, ``second_count``, ``count_error``
            The most repeated value, its count and the next value's count.
            They are exact while ``n_unique`` is, and past the cap each is at
            most ``count_error`` short of the truth, where a value not held has
            a count of at most ``count_error``.
        ``longest_run``, ``equal_prev``, ``adjacent``, ``equal_by_chance``
            ``longest_run`` is the longest run of one value on consecutive
            rows. ``equal_prev`` counts the rows equal to the row before, out
            of ``adjacent``, the rows whose row before was usable too.
            ``equal_by_chance`` is ``sum p_v^2`` over the values' shares
            ``p_v``: the share of ``adjacent`` rows that independent rows would
            make equal, a lower bound past the cap.
        ``min_change``, ``min_change_count``
            The smallest nonzero change ``|x_t - x_(t-1)|`` between two
            consecutive usable rows (null before there is one), and how many
            changes sit at it. Two changes count as one size when they differ
            by no more than the rounding of one step of a grid, ``8 eps`` of
            the largest magnitude seen. :meth:`check`'s ``frozen`` weighs
            ``min_change_count`` against ``equal_prev``, the changes at 0.
        ``autocorr``, ``unit_root_t``
            ``autocorr`` is the correlation of each usable row with the usable
            row before it. ``unit_root_t`` is the Dickey-Fuller statistic of
            that regression with a constant. It reads:

            - above about -3 for a random walk;
            - about ``-sqrt(n)`` for rows that do not persist;
            - ``+inf`` for a fit with no residual and a slope of 1, such as a
              row counter;
            - ``-inf`` for a fit with no residual and a slope below 1.

        ``table="pairs"`` has ``spec``, ``group``, ``column_a``, ``column_b``,
        and, over the rows where both are usable, ``count``, ``corr`` and
        ``equal``, the rows on which the two are equal.

        ``table="clock"`` has no rows for a spec without a ``clock``. Its
        columns:

        ``spec``, ``group``
            As :meth:`groups` reports them.
        ``steps``
            The number of steps between consecutive rows.
        ``duplicates``
            How many steps are 0.
        ``gaps``
            How many steps are at or past ``gap_cap`` (a clock requires
            ``gap_cap``). A step past ``gap_cap`` is a break: the fit keeps what it learned
            across it and ages by ``gap_cap``, and lags start over.
        ``regular``
            How many steps are neither.
        ``step_mean``, ``step_std``, ``step_cv``
            The regular steps' mean, population standard deviation and
            coefficient of variation.
        ``step_max``
            The largest step of all.

        On a temporal clock ``step_mean``, ``step_std`` and ``step_max`` are a
        ``Duration`` in the clock column's unit (milliseconds for a ``Date``),
        on a number clock numbers in its units, and a ``Float64`` before a
        chunk has said which.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``TypeError``
            ``group`` is not a str, a list of them with ``None`` allowed, or
            ``None``.
        ``ValueError``
            When:

            - ``spec`` is ``None`` and the bank holds no ``audit`` spec, or
              several;
            - ``spec`` is not an ``audit`` spec;
            - ``table="pairs"`` reads a spec built without ``pairs=True``;
            - ``table`` is not ``"columns"``, ``"pairs"`` or ``"clock"``.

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

        ``bank.audit(pooled=True)`` gives every group as one stream, with no
        ``group`` column.

        .. rubric:: See also

        - :func:`rheon.spec.audit`, the spec and what it keeps.
        - :meth:`check`, the findings read from these tables.
        - :meth:`describe`, the statistics every spec keeps.

        .. rubric:: Notes

        The counts are read from the state, so a bank loaded from its file
        reports what the bank that saved it would, and the stream's chunking
        moves none of them.

        A clock step is the time that passed between the two rows, uncapped:
        a model ages by at most ``gap_cap`` of it, and the audit counts all of
        it (across a session change under a numeric ``session_gap``, that
        gap). A step back is refused, as for every spec. With
        ``restart_after_step_back`` each one resets the audit's steps
        instead (``0`` resets at every one), and :meth:`summary`'s
        ``clock_backwards`` and :meth:`check`'s ``step_back`` count them.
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
        """Return what a ``vector_ar`` spec's fit implies, read from its moments as they stand.

        Use it for what a VAR is fitted for beyond its next row: the impulse
        responses and their standard errors, the forecast-error variance
        decomposition, whether the process is stable and its long-run mean,
        every order's information criteria, and a Granger test of any two
        sets of series asked after the fact. Each is computed when asked,
        from the fit as it stands after the last row the bank learned, at
        the order in force; none is kept in the state, so a bank loaded from
        its file reads the same.

        .. rubric:: Parameters

        ``spec``
            The ``vector_ar`` spec to read, by name or by position
            (:func:`rheon.spec.vector_ar`). The default, ``None``, reads the
            bank's one ``vector_ar`` spec.
        ``group``
            The group to read: one group key, as :meth:`groups` reports it,
            or a list of keys, with ``None`` in the list for the null group.
            The default, ``None``, reads every group. A key the bank has
            never seen gives no rows.
        ``table``
            Which read to return (each described under Returns): ``"irf"``,
            the default, ``"orth_irf"``, ``"fevd"``, ``"stability"``,
            ``"mean"``, ``"order"`` or ``"causality"``.
        ``steps``
            The steps of the impulse responses (``0`` to ``steps``) and
            the horizons of the decomposition (``1`` to ``steps``).
            Default 10.
        ``se``
            ``True`` adds each impulse response's asymptotic standard
            error (column ``stderr``). Default ``False``.
        ``caused``, ``causing``, ``kind``
            For ``table="causality"``: the target columns whose equations
            the test reads (a name or a list; required), those whose lags
            it tests (left out, every other target), and the statistic, as
            :func:`rheon.spec.vector_ar`'s ``causality_kind`` (left out, the
            spec's).

        .. rubric:: Returns

        A ``DataFrame`` led by ``spec``, ``group`` and ``instance`` (the
        decay grid's suffix), one block per group and instance. With
        ``Φ_0 = I``, ``Φ_i = Σ_{j ≤ min(i, q)} Φ_{i-j} A_j`` and
        ``Σ_u = P Pᵀ`` (Cholesky, the targets in their given order):

        ``table="irf"``
            ``period``, ``response``, ``impulse``, ``value``: ``Φ_i``'s entry,
            the response of ``response`` ``period`` rows after a unit shock
            to ``impulse``, statsmodels' ``irf(periods).irfs``. With
            ``se``, ``stderr``, the square root of the diagonal of
            ``Cov(vec Φ_i) = G_i Σ_α G_iᵀ``, its ``irf().stderr()``.
        ``table="orth_irf"``
            The same for ``Θ_i = Φ_i P``, the response to a shock of one
            standard deviation of ``impulse``'s orthogonalized noise,
            ``irf().orth_irfs``; its ``stderr`` adds the term from ``Σ_u``'s
            own estimation, ``irf().stderr(orth=True)``.
        ``table="fevd"``
            ``horizon``, ``response``, ``shock``, ``share``: the share of
            ``response``'s forecast-error variance ``horizon`` rows ahead
            that ``shock``'s orthogonalized noise accounts for,
            statsmodels' ``fevd(periods).decomp``. Each response's shares
            sum to 1 at every horizon.
        ``table="stability"``
            ``root``, ``real``, ``imag``, ``modulus``, ``stable``: the
            eigenvalues of the companion matrix, largest modulus first, and
            whether every one is inside the unit circle. statsmodels'
            ``roots`` are their reciprocals.
        ``table="mean"``
            ``target``, ``mean``: the long-run mean ``(I - Σ A_j)⁻¹ c``,
            statsmodels' ``mean()``; null where ``I - Σ A_j`` is exactly
            singular. Near a unit root it is a very large number: read it
            beside ``table="stability"``, whose moduli at or near 1 say so.
        ``table="order"``
            ``order``, ``aic``, ``aicc``, ``bic``, ``hqic``, ``fpe``,
            ``in_force``: each order's criteria on the same rows (statsmodels'
            ``select_order(lags).ics`` beside Bedrick–Tsai ``aicc`` on the same
            per-observation scale), with Kish's count for the rows; null for an
            order the moments do not identify or where a criterion is
            undefined. ``in_force`` marks the order the fit reads at.
        ``table="causality"``
            One row: ``order``, ``statistic``, ``p_value``, ``df_num``,
            ``df_denom`` (null for a χ² law), as statsmodels'
            ``test_causality`` and ``grangercausalitytests`` report them.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``TypeError``
            ``group`` is not a str, a list of them with ``None`` allowed, or
            ``None``.
        ``ValueError``
            When:

            - ``spec`` is ``None`` and the bank holds no ``vector_ar`` spec,
              or several;
            - ``spec`` is not a ``vector_ar`` spec;
            - a group's fit is not identified yet (the group and the reason
              are named);
            - ``table`` or ``kind`` is not one of its words;
            - ``table="causality"`` without ``caused``, or naming a column
              that is not a target, or one series on both sides;
            - ``table="mean"`` of a spec with features, whose mean depends
              on their values.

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

        - :func:`rheon.spec.vector_ar`, the spec, its tests per row and the
          algebra.
        - :meth:`coef`, the coefficients themselves.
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
        """Return the groups that have closed and not yet been read, oldest first, as one frame.

        Use it with a spec that sets ``group_close``, to read each group's sums
        and fit once no further row can join it, and to keep a bank over an
        unbounded number of keys bounded. To have each chunk's closed groups
        read for you, pass ``closed_groups=`` to :meth:`fit_predict_batches`.
        For the sums of a group still open, use :meth:`gram`.

        .. rubric:: Parameters

        ``spec``
            The spec whose closed groups to read, by name or by position. The
            default, ``None``, reads every spec's.
        ``drop``
            ``True``, the default, removes what it returns from the queue of
            closed groups not yet read, as a
            loop that reads after each chunk wants. ``False`` reads the queue and
            leaves it as it is.

        .. rubric:: Returns

        A ``DataFrame`` with one row per (group, instance), an instance being
        the part of the model that fits one half-life, and one per Gram
        where a spec reads several: under ``target_gaps = "own_rows"`` targets
        missing on different rows are fitted from Grams of their own. The
        columns every row has:

        ``spec``, ``group``, ``instance``, ``half_life``, ``lam``, ``session``
            Which group closed, and its instance with the instance's decay, as
            :meth:`coef` gives it. ``session`` is the value of the session that
            ended under ``group_close = "session"``, and null under
            ``"monotone"``.
        ``weight_sum``, ``n_kish``
            As :meth:`gram` reports them, at the moment the group closed.
        ``rows_fed``, ``rows_learned``, ``clock_min``, ``clock_max``
            The span's own :meth:`summary` counts, ``Int64`` as there, and its
            clock range, in the clock column's own dtype as there.
        ``coef``
            On a Gram's row, the coefficients of that Gram's ``targets``, and
            on a kind that reports coefficients, its coefficients. Null on
            the rows of a kind that reports none.

        Then, for each kind of model among the specs that close groups, a block
        of columns, null on the rows of the other kinds:

        .. list-table::
           :header-rows: 1
           :widths: 24 36 40

           * - kind
             - columns
             - what they hold
           * - a kind that keeps a Gram
             - ``columns``, ``means``, ``comoments``, ``targets``,
               ``target_means``, ``target_vars``, ``target_weights``,
               ``target_n_kish``, ``cross_moments``, ``means_by_target`` and
               ``cross_centered``
             - :meth:`gram`'s arrays, packed: ``comoments`` is the upper
               triangle with the diagonal, row by row (``k(k+1)/2`` numbers),
               and the per-target arrays are row-major ``(n_targets, k)``.
               :func:`rheon.gram.from_row` expands them, and hands
               back exactly what :meth:`gram` would have returned for that
               group, so the exact solve on a closed group is
               ``rp.gram.solve(rp.gram.from_row(row))``
           * - an ``ew_cov`` with ``lags``
             - ``lags`` and ``lag_comoments``
             - :meth:`gram`'s, the co-moments at each lag flattened lag by
               lag, row-major: ``L*k*k`` numbers for ``L`` lags
           * - an ``ew_cov`` with ``pca``
             - ``eig_vals`` and ``eig_vecs``
             - the vectors signed to continue those of the previous closed row
               of the same (spec, instance): the previous group under
               ``"monotone"``, and the same group's previous close under
               ``"session"``, never the previous chunk. So a sign flip between
               two rows is a real rotation, not an eigensolver's arbitrary
               choice
           * - an ``rcov``
             - ``rcov``, ``rcorr``, ``rcov_n``, ``rcov_kind``,
               ``rcov_bandwidth_used``, ``rcov_omega2``, ``rcov_iv_sparse``,
               ``rcov_iq`` and ``rcov_psd_repaired``
             - :func:`rheon.spec.rcov` explains each
           * - a ``marginal``
             - ``pair_*``
             - :meth:`marginal`'s frame turned on its side: ``pair_feature``
               and ``pair_target`` name the pairs, and every other
               ``marginal`` column becomes ``pair_<column>``, with one entry
               per pair in the same order

        A ``marginal`` column that is a list per pair there (the
        ``lag_corr_*`` columns with ``lags``, and ``bin_edges``, ``bin_n``,
        ``bin_mean_y`` and ``bin_var_y`` with ``bins``) is a list of lists
        here, present when any closing ``marginal`` asked for it. A nested
        list has no CSV form, so write a closed frame with them to parquet, or
        keep it as a frame.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``ValueError``
            ``spec`` is ``None`` and the specs that close groups read clocks of
            different dtypes, which one clock column cannot hold. The message
            names them, and nothing is removed from the queue. Read them one
            spec at a time, as for :meth:`groups`.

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

        - :meth:`fit_predict_batches`, whose ``closed_groups=`` reads the
          queue after each chunk.
        - :func:`rheon.gram.from_row`, a closed row's sums as
          :meth:`gram` gives them.
        - `Close groups and read each one's row
          <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/close-groups.md>`__,
          a worked example.

        .. rubric:: Notes

        A spec with ``group_close`` gives a group's sums at the moment the
        bank can prove no further row will join it, and then drops its
        model. Under ``"monotone"`` that is at the end of the chunk in which a
        larger key arrives, and
        under ``"session"`` when the group's session ends. Without
        ``group_close``, every key ever seen stays in memory. A closed group's
        model is freed when the group closes, whether or not the queue is
        read. Its rows (see Returns) stay in the queue until
        they are read, so read it between chunks. What is unread is saved with
        the state, so a loop that saves between chunks loses no row.
        :meth:`predict` never closes a group.
        """
        idx = None if spec is None else self._spec_index(spec, "ModelBank.closed_groups")
        return self._native.closed_groups(idx, drop)

    def check(
        self, spec: str | int | None = None, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return findings about the data each model was fed, one row per problem, the worst first.

        Run it after a first pass over the data, before trusting a fit: it
        names features null on many rows, constant or collinear features, leakage, a clock
        that steps back, models that never warmed up, and more. To find what
        no model keeps, such as sentinel values or a frozen feed, put an
        :func:`rheon.spec.audit` in the bank, and read its counts with
        :meth:`audit`.

        .. rubric:: Parameters

        ``spec``
            The spec to check, by name or by position. The default, ``None``,
            checks every spec.
        ``group``
            The group to check: one group key, as :meth:`groups` reports it, or
            a list of keys, with ``None`` in the list for the null group. The
            default, ``None``, checks every group. A key the bank has never
            seen gives no rows.

        .. rubric:: Returns

        A ``DataFrame`` with one row per finding, in severity order, then spec
        order, then :meth:`groups`' order. A bank that has seen no rows gives
        an empty frame. The columns:

        ``severity``
            ``error`` (the model cannot learn), ``warning`` (the fit is
            unreliable) or ``info``: an ``Enum`` in that order, worst first.
        ``code``
            Which check found it: a short name that stays the same across
            releases, one of the codes listed under Returns. It is a ``String``, not an
            ``Enum`` as ``severity`` is. A minor release may add a check, and
            an ``Enum``'s categories are part of its dtype, so a new code would
            change the column's type under code that pins it.
        ``spec``, ``group``
            The spec and group, as :meth:`summary` names them. ``group`` is null for
            ``not_checked``, which is about the spec as a whole.
        ``column``
            The input column the finding is about, where there is one.
        ``value``, ``threshold``
            The measured number, and the line it crossed. Null for
            ``withheld`` and ``not_checked``.
        ``message``
            What is wrong and, for most codes, what to do. It ends with
            a link to the code's section of `docs/DATA-QUALITY.md
            <https://github.com/rheon-dev/rheon/blob/main/docs/DATA-QUALITY.md>`_,
            which shows what the problem does to each model and how to fix it
            with Polars, before the bank, in a program that runs.

        The codes every spec can find:

        .. list-table::
           :header-rows: 1
           :widths: 18 10 72

           * - code
             - severity
             - fires when
           * - ``nothing_learned``
             - error
             - a model was fed rows and learned from none; the column null
               most often is named
           * - ``missing``
             - warning
             - a feature or the weight column is null, NaN, infinite or past
               1e100 on 10% of the rows or more, each of them skipped; an
               error at 100%, and information for a target missing on half the
               rows or more, since sparse targets are a design, not a fault
           * - ``few_learned``
             - warning
             - more than half the rows were skipped for a missing feature or
               weight, whichever columns caused it
           * - ``constant``
             - error, warning
             - a target (error) or a feature (warning) took one value on
               every row
           * - ``level_over_spread``
             - warning, info
             - a feature's ``|mean| / std`` passes the limit of a model that
               does not center it (Notes); information past 1e6 for the models
               that do
           * - ``scales_apart``
             - warning
             - the widest feature's spread over the narrowest's passes the
               limit of a model whose fit is not scale-free (Notes)
           * - ``ridge_shrinks``
             - warning
             - ``ewridge``, ``huber``, ``quantile``, or ``expectile`` without
               ``standardize``, at ``ridge_scale="mean"`` (the default;
               ``expectile`` defaults to ``standardize=True``, and ``glm``
               sits out because its ridge is on the sum scale): the smallest
               ridge is a quarter of a feature's variance or more, so it takes
               a fifth of that coefficient
           * - ``collinear``
             - warning
             - the largest variance inflation factor, or the condition index
               of the design the model solves, over the features passes 30,
               from the Gram of an ``ewridge`` or ``lasso`` (information for
               an ``ew_cov``). A model with an intercept centers, so its index
               is the features' correlation matrix's, ``sqrt(d_max / d_min)``;
               one fitted through the origin reads Belsley's uncentered index
               (:func:`rheon.gram.condition`)
           * - ``leakage``
             - warning
             - a feature correlates with a target at 0.9999 or more, from
               the Gram or a ``marginal``: it contains the target, both are
               one random walk, or the relation is nearly exact (a
               correlation of 0.9999 is an R² of 0.9998 for that feature
               alone)
           * - ``step_back``
             - warning
             - the clock stepped back, a reset under
               ``restart_after_step_back`` or a stale row skipped under
               ``on_step_back="skip"``
           * - ``resets``
             - info
             - a model reset at a ``session_gap = "reset"`` or a step back
           * - ``few_rows``
             - warning
             - a regression learned from fewer rows than it has
               coefficients
           * - ``group_sizes``
             - info
             - the largest group learned from 100 times the rows of the
               smallest or more
           * - ``never_settled``
             - warning
             - a model has seen less than one half-life of clock
               (``settled_frac`` below 0.5)
           * - ``below_min_weight``
             - warning
             - the weight a model's ``weight_sum`` tops out at
               (``weight_sum_settled``) is
               below the spec's ``min_weight``, so its predictions stay null
           * - ``withheld``
             - warning
             - a model's last row had its predictions withheld, with the
               reason
           * - ``low_support``
             - warning
             - the smallest coefficient's data share is below 0.5, the
               command line's readiness line; not repeated for a column
               already found constant, collinear or shrunk by the ridge
           * - ``solve_failures``
             - warning, info
             - a model's :meth:`solve_failures` count is above 0
               (warning); for ``lasso``, more than 5% of solves over at least
               20 learned rows (information)
           * - ``conformal_delay``
             - warning
             - a spec with ``conformal`` and a fixed numeric ``conformal_rate``
               has enough rows waiting under ``embargo`` or ``label_clock``
               that the delayed feedback loop gain ``rate * g(alpha) * n``
               reaches 1.0, where the interval overshoots and widens; set
               ``conformal_rate="auto"`` or lower ``conformal_rate``
           * - ``not_checked``
             - info
             - numpy is not installed, so ``collinear`` and ``leakage`` were
               not checked on a spec with a Gram and a group to read it from;
               said only of a spec with a group to check

        An ``audit`` knows no roles, so its column's ``missing`` share is
        information (an error at every row), and its ``constant`` a warning.
        ``step_back`` and ``resets`` are read from its :meth:`summary` as for
        any spec. Its own codes, read from :meth:`audit`:

        .. list-table::
           :header-rows: 1
           :widths: 18 10 72

           * - code
             - severity
             - fires when
           * - ``sentinel``
             - warning, info
             - a column holds ``+inf``, ``-inf`` or a value past ``1e100``
               (warning); holds NaN, not null (information); or one value is
               1% of its usable rows or more, at least 5 times as often as any
               other can be (warning), unless the column has 10 values or
               fewer or is frozen
           * - ``frozen``
             - warning
             - the rows equal to the row before, less those the column's
               value frequencies give by chance, outnumber the changes at its
               smallest step by five standard errors,
               ``(repeats - chance - at_step) / sqrt(repeats + at_step)``,
               where that step is less than half the column's moves: an
               atom of changes at zero, which a stale feed adds and a column
               on a coarse grid (an hour, a regime, a price in ticks) does
               not show
           * - ``few_values``
             - info
             - 10 distinct values or fewer, and the set of them complete:
               the distinct values over the usable rows, which bounds Good
               and Turing's estimate of the chance the next row brings a
               value not yet seen, is 0.05 or less (a flag's two values over
               40 rows, ten over 200)
           * - ``random_walk``
             - warning
             - the column persists (its lag-1 slope is told from 0 at
               ``t > 1.96``) and its Dickey-Fuller statistic is above the
               MacKinnon (2010) 1% finite-sample critical value (toward
               -3.43 asymptotically); the alarm misses a true random walk 1
               time in 100
           * - ``heavy_tails``
             - info
             - an excess kurtosis of 5 or more, or a value 10 robust standard
               deviations or more from the median; ``value`` is the robust z
               where it fired, the kurtosis otherwise, each beside its own
               threshold
           * - ``duplicate``
             - warning
             - with ``pairs=True``, two columns correlate at 0.999 or more
           * - ``duplicate_stamps``
             - info
             - a row shares the clock of the row before
           * - ``gaps``
             - info
             - a step reaches ``gap_cap``
           * - ``irregular_clock``
             - info
             - the regular steps' coefficient of variation is 0.5 or more

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``TypeError``
            ``group`` is not a str, a list of them with ``None`` allowed, or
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

        To keep only what needs action, drop the information:
        ``problems.filter(pl.col("severity") != "info")``.

        .. rubric:: See also

        - `Data quality
          <https://github.com/rheon-dev/rheon/blob/main/docs/DATA-QUALITY.md>`__,
          each problem, what it does to each model, and its fix.
        - :meth:`summary`, :meth:`describe` and :meth:`audit`, the counts the
          findings are read from.
        - :func:`rheon.spec.audit`, the spec that keeps what no model
          keeps.

        .. rubric:: Notes

        ``check`` reads only what the bank keeps anyway: :meth:`summary`,
        :meth:`describe`, :meth:`solve_failures`, :meth:`last_row`, and
        :meth:`gram`, :meth:`marginal` or :meth:`audit` where the spec has
        one. So it adds no work to the run, a bank loaded from its file gives
        the same findings as the bank that saved it, and the input's chunking
        moves none of them.

        **Every threshold was measured before it shipped**, for how often it
        finds a planted problem and how often it fires on clean data. `How
        the checks work
        <https://github.com/rheon-dev/rheon/blob/main/docs/DATA-QUALITY.md#how-the-checks-work>`__
        gives the clean streams, the planted problems and the numbers each
        line was set from.

        ``level_over_spread`` and ``scales_apart`` read a limit for each
        model: the largest value at which its out-of-sample R² fell by no more
        than 0.05, at half-lives of 20, 200 and infinite (for ``rls``'s level
        limit, at half-lives of 200, 2,000 and infinite, over 2,000 and
        20,000 rows).

        .. list-table::
           :header-rows: 1

           * - model
             - level limit
             - spread-ratio limit
           * - ``ftrl``
             - 0.5
             - 1.5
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
           * - ``rls``
             - ``0.9 sqrt(W / delta_left)``
             - 30
           * - ``expectile``, ``fit_intercept=False`` (default ``standardize=True``)
             - 250
             - 1e6
           * - ``expectile``, ``fit_intercept=False`` (``standardize=False`` or ``ridge=0``)
             - 1e6
             - 1e6

        ``rls``'s level limit is read from the summary. A level lowers its
        accuracy only through the part of its prior ``delta I`` it still
        holds, ``delta_left = delta (1 - settled_frac)`` (all of ``delta``
        without decay), set against the weight its fit holds, ``W``
        (``settled_frac * weight_sum_settled``, or ``weight_sum`` without
        decay). So a decaying ``rls`` that has forgotten its prior is told
        nothing, at any level. The models that center their features
        (``ewridge``, ``lasso``, ``huber``, ``quantile``, ``expectile`` with
        an intercept, and ``kalman``, ``sgd`` and ``pa`` at their default
        ``standardize=True``) lost nothing up to a level of 1e12 to 1e14 times
        the spread. Nor did they at spreads 1e8 apart, except where a narrow
        feature met an unstandardized ridge, which ``ridge_shrinks`` finds.
        ``glm`` with ``standardize=True`` and an intercept centers its slope
        penalty (so spreads apart cost it nothing to 1e8 and offsets stay
        accurate to 1e6), but its Gram matrix stays uncentered and loses
        precision past 1e6. Without an intercept, ``expectile`` solves an
        uncentered system whose Cholesky pivot floor cuts off past 1e6 in
        level or spread ratio, and whose default standardized ridge penalizes
        raw mean squares past a level of 250.

        A level or a spread ratio counts only when it is five standard errors
        from what a centered column, or two of equal spread, would show by
        chance in that many rows. The Gram's checks wait for ten Kish rows a
        coefficient. Both guards keep a small group quiet.

        **What it cannot see.** :meth:`describe` keeps every row's moments
        undecayed, so a feature that drifted slowly can sit far above its
        recent spread without showing as a level. The Gram's checks cover the
        three models whose Gram the bank exports (:meth:`gram`), and
        ``leakage`` also reads a ``marginal``. An ``audit`` measures what no
        model keeps: sentinel values counted apart from nulls, a frozen feed, a
        column of few distinct values, a level fed as a feature, heavy tails,
        duplicate columns, and the clock's duplicate stamps, gaps and irregular
        spacing. Without one in the bank, nothing is said about them. A group a
        spec closes (``group_close``) leaves the bank with its model, so
        nothing is said about it either: the findings cover the groups still
        open. An ``audit`` refuses ``group_close`` for that reason.
        """
        from rheon.polars._check import check

        return check(self, spec, group)

    def solve_failures(
        self, spec: str | int | None = None, group: str | Iterable[str | None] | None = None
    ) -> pl.DataFrame:
        """Return how many of each model's solves needed help, one row per spec and group.

        Use it to find the models whose inputs are degenerate (constant or
        collinear features, or far too few rows for the number of features),
        or whose refit or seeding stopped at its pass cap. A
        count above 0 means a solve needed help, not that anything crashed.
        For every count of a model at once, use :meth:`summary`, which
        carries this one as its ``solve_failures`` column.

        .. rubric:: Parameters

        ``spec``
            The spec to read, by name or by position. The default, ``None``,
            reads every spec.
        ``group``
            The group to read: one group key, as :meth:`groups` reports it, or a
            list of keys, with ``None`` in the list for the null group. The
            default, ``None``, reads every group. A key the bank has never seen
            gives no rows.

        .. rubric:: Returns

        A ``DataFrame`` with ``spec``, ``group`` (as :meth:`groups` reports it)
        and ``solve_failures``, an ``Int64``, in spec order, then in
        :meth:`groups`' order. What each model counts:

        ``ewridge``, ``huber``, ``quantile``
            A solve that needed jitter, or failed at every jitter and kept the
            previous fit, the standardized solve included. ``huber`` and
            ``quantile`` also count each target whose refit of its first rows
            took all 200 of its passes, where the fit of the last pass stands.
        ``sgd(loss="huber")``
            Each target whose refit of its first rows took all 200 of its
            passes.
        ``marginal``
            Each target whose bins' refit of their first rows took all 200 of
            its passes, under ``bin_refit_rows``.
        ``lasso``
            A coordinate descent that ran out of ``max_iter`` sweeps before
            every coefficient moved less than ``tol``, one per target and path
            point. Not counted: one whose Gram has too few effective rows
            (Kish's size) for its features to settle in ``max_iter`` sweeps
            even if they were independent. A sweep shrinks the error by about
            ``1 - 2 * lmin``, ``lmin`` the smallest eigenvalue of the
            correlation matrix, with the ridge share of the penalty added, so
            settling to ``tol`` takes about ``ln(1/tol) / (2 * lmin)``
            sweeps. ``n`` independent rows of ``k`` features give at best
            ``lmin = (1 - sqrt(k / dof)) ** 2``, ``dof`` being ``n``, less one
            with an intercept. Below ``ln(1/tol) / (2 * max_iter)`` that
            says nothing about the data, and the fit is where the descent
            stopped. At 100 sweeps and the default ``tol`` that is under about
            2.3 rows a feature, at 1,000 sweeps 1.25. Past it every cap hit
            counts, so nearly dependent features show here. So does every
            cap hit under a decay whose Kish size stays below that bound
            (about ``(1 + lam) / (1 - lam)`` rows for ``lam`` the decay a
            row), or under a ``window_size`` once rows have aged out of a
            window that holds fewer than that bound, which no more rows
            would lift: the stream is then never out of its warm-up. A
            ``max_iter``
            below ``ln(1/tol) / 2``, about 12, is never excused: no number of
            rows would settle it.
        ``kmeans``
            Each run of a ``"lloyd"`` start that was still moving rows after
            300 passes, and stopped there.
        ``ew_class``
            A row on which a class covariance could not be factorized.
        ``hmm``
            A row whose state densities could not be evaluated, where the
            filter is left where it stands, and, as for ``kmeans``, each run
            of a ``"lloyd"`` start of its seeding that was still moving rows
            after 300 passes.
        ``bocpd``
            A row whose predictive density could not be evaluated. It reports
            nulls and leaves the run-length posterior where it stands, and the
            count makes a run of them visible.

        Every other model reports 0 because it counts nothing, not because
        nothing can fail: ``rls`` keeps a Cholesky factor and ``kalman`` a
        covariance, and the gradient models keep no second moment to
        factorize.

        .. rubric:: Raises

        ``KeyError``
            ``spec`` is a name the bank does not have.
        ``IndexError``
            ``spec`` is a position the bank does not have.
        ``TypeError``
            ``group`` is not a str, a list of them with ``None`` allowed, or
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

        To find the models that need a look, keep the rows above 0:
        ``bank.solve_failures().filter(pl.col("solve_failures") > 0)``.

        .. rubric:: See also

        - :meth:`summary`, which carries this count beside the rest.
        - :meth:`check`, whose ``solve_failures`` finding reads it.
        - :meth:`coef`, the fits the solves gave.

        .. rubric:: Notes

        A solve never returns NaN silently. A near-singular system is tried
        again with a larger diagonal jitter at each try, and a solve that
        fails at every jitter keeps the previous coefficients. Both are
        counted here.

        Past about 20% of outliers on one side, a Huber refit converges
        slowly. Over 3,000 simulated targets of 50 to 500 rows, with up to 45%
        of the rows on one side moved by a level, 50 passes ran out on 149 of
        them, and 200 passes on 9, all nine past 39%.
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
        """Each spec's name, mapped to the names of its output column's fields, in order.

        For each spec, the list is :func:`rheon.spec.output_fields`
        of that spec. The spec fixes its fields, so this is the output's
        layout before any row is fed. It is a property, as :attr:`specs` is.
        Calling it, as ``bank.output_fields()``, is refused with a
        ``TypeError`` that says so.
        """
        return _CalledDict(
            zip(self._native.spec_names(), self._native.output_fields(), strict=True)
        )

    @renamed_keywords("ModelBank.save", {"path": "file"})
    def save(self, file: str | os.PathLike[str] | IO[bytes]) -> None:
        """Write the bank's state to a file that :meth:`load` reads on any supported OS.

        Use it to keep what a bank has learned, to resume it later or to
        serve from it. For the bytes without a file, use :meth:`save_bytes`,
        and to read a state outside this library, use :meth:`write_json`.

        The file loads in this release and every later one, a spec's formula
        target (an expression in ``targets`` holding a window operator of
        :mod:`rheon.polars.ops` that looks ahead) and the rows its windows
        hold included: the file names its version, and each later layout
        ships a loader for the one before.

        .. rubric:: Parameters

        ``file``
            A path, or a file object opened for binary writing, such as
            ``open(..., "wb")`` or an ``io.BytesIO``, as Polars' ``write_*``
            methods take either. A path is replaced safely: an interrupted
            save leaves the file that was there before (see Notes). A file
            object is handed the bytes in one ``write``, and whether that
            write can be interrupted is up to whoever opened it.

        .. rubric:: Raises

        ``OSError``
            The file cannot be written, with the path in the message:
            ``FileNotFoundError`` for a folder that does not exist,
            ``PermissionError`` for one that cannot be written. A file that
            was there is left untouched.
        ``TypeError``
            ``file`` is neither a path nor a binary file object, such as a
            file opened for text or an ``io.StringIO``.
        ``ValueError``
            A refused chunk left the bank unable to go on
            (:meth:`fit_predict`, Notes).
        ``RuntimeError``
            A call that learns is in flight on another thread.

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

        - :meth:`load`, which reads the file back.
        - :meth:`save_bytes` and :meth:`write_json`, the state as bytes and as
          JSON.
        - `Resume from a saved state
          <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/resume-from-a-saved-state.md>`_.

        .. rubric:: Notes

        The state is versioned MessagePack. A path is written to a temporary
        file beside it, synced to the disk, and renamed into place, so a
        crash or power loss never leaves a truncated or empty file where a
        good state was: readers see either the previous state or the new one.
        On Unix, ``ModelBank.save`` does not fsync the parent directory after
        the rename, so a sudden power loss right after ``save`` returns can
        still leave the previous file in place until the directory entry
        reaches disk. When the rename itself must survive an immediate power
        loss (for example, before committing external offsets or pairing state
        with output), sync the parent directory as well, use
        :func:`rheon.stream.save_checkpoint`, or run the ``rheon`` command
        line, both of which sync the parent directory after each rename. The
        file sync takes about 4 ms on macOS, against about 0.1 ms to write a
        state of 396 KiB. In the same measurement, on a Mac, a whole save of
        500 groups (encoding the state, writing it and renaming it) took
        5.0 ms with the sync and 0.5 ms without it. A save after every chunk
        is dominated by the sync, and a save after every hundredth chunk is
        not.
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
        """The bytes :meth:`save` writes, for a store that is not a file.

        Use it to keep a state in a database or an object store, and read it
        back with :meth:`load_bytes`. Pickle and ``copy.deepcopy`` carry a
        bank as these bytes.

        .. rubric:: Returns

        ``bytes``: the state, as :meth:`save` writes it to a file.

        .. rubric:: Raises

        ``RuntimeError``
            A call that learns is in flight on another thread.
        ``ValueError``
            A refused chunk left the bank unable to go on
            (:meth:`fit_predict`, Notes).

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

        - :meth:`load_bytes`, which reads the bytes back.
        - :meth:`save`, which writes them to a file.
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
        """Write the bank's state as JSON, which can be read without this library.

        Use it to look at a state, to compare two states, or to hand one to a
        program that is not Python. It is an export, not a second form of
        state file: :meth:`load` reads only what :meth:`save` writes.

        .. rubric:: Parameters

        ``file``
            Where to write: a path, or a file object, text or binary (the
            bytes are UTF-8). ``None``, the default, returns the text, as
            Polars' ``DataFrame.write_json()`` does. A path is written
            directly, without :meth:`save`'s safe replacement: an export of a
            state kept elsewhere is mended by writing it again.
        ``pretty``
            Whether to indent the JSON over several lines. ``True`` by
            default. ``False`` writes it on one line.

        .. rubric:: Returns

        The JSON text when ``file`` is ``None``, and otherwise ``None``. It
        holds everything :meth:`save` writes, every value included: NaN and
        the infinities, which JSON has no literal for, are written as the
        strings ``"nan"``, ``"inf"`` and ``"-inf"``, the spellings a spec's
        ``half_life`` takes. A NaN keeps its bits: one whose sign bit is set
        is ``"-nan"``, and any other but the usual one is ``"nan:0x"`` and
        the 16 hex digits of its bits.

        .. rubric:: Raises

        ``ValueError``
            The export, read back, does not give the state's MessagePack
            byte for byte (see Notes), or a refused chunk left the bank
            unable to go on.
        ``TypeError``
            ``file`` is neither a path, a file object nor ``None``.
        ``OSError``
            A path cannot be written, such as ``FileNotFoundError`` for a
            folder that does not exist.
        ``RuntimeError``
            A call that learns is in flight on another thread.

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

        - :meth:`save`, which writes the state :meth:`load` reads.

        .. rubric:: Notes

        Every export is read back and converted to MessagePack, which must
        match the state's byte for byte. One that does not raises
        ``ValueError`` naming the problem, so the export is never a file that
        is wrong without saying so.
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
        """Load a bank from a state file :meth:`save` wrote, on this OS or any other.

        Use it to resume a saved bank, or to serve predictions from it with
        :meth:`predict`. The file carries the bank's specs, so you need not
        give them. For bytes from a store that is not a file, this call takes
        them as well, as :meth:`load_bytes` does.

        .. rubric:: Parameters

        ``source``
            A path, the bytes :meth:`save_bytes` gave, or a file object opened
            for binary reading, such as ``open(..., "rb")`` or an
            ``io.BytesIO``, as Polars' ``read_*`` functions take any of the
            three.
        ``specs``
            The specs you expect the file to hold. Given, the load is refused
            unless they are the file's, which is how a job that resumes
            checks that the state it found belongs to the bank it is about to
            run. ``None``, the default, takes the file's specs unchecked.
            Their ``max_state_bytes`` is yours to set: a cap is a setting of
            the run, not of the fit, so a state saved under one goes on under
            another, and one that already holds more than yours is refused
            in the cap's words.
        ``threads``
            The loaded bank's ``threads``, as :class:`ModelBank` takes it.
            The file carries no count, so a bank saved on eight threads and
            loaded with none runs on the process's shared threads, with the
            same numbers.
        ``max_total_bytes``
            The loaded bank's ``max_total_bytes``, as :class:`ModelBank`
            takes it; the file carries none.

        .. rubric:: Returns

        A :class:`ModelBank` holding the saved state, which goes on from the
        row after the last one it learned before the save.

        .. rubric:: Raises

        ``OSError``
            The file cannot be read, such as ``FileNotFoundError`` for a path
            that does not exist.
        ``TypeError``
            ``source`` is not a path, bytes or a file object, or the file
            object gives text rather than bytes. ``threads`` is not an
            integer.
        ``ValueError``
            The file can be read but is not a bank this build loads:

            - it is not a bank's state file, or it is damaged in a way the
              checks find (see Notes);
            - a newer build wrote it, under a format or state version above
              this build's;
            - a build of 0.13.0 or earlier wrote it, below the oldest state
              version this build loads, which is 1.0's
              (:func:`rheon.schema_version` gives the current one):
              fit the bank again from its input;
            - a state contradicts its own spec, such as an ``sgd`` state
              without the scaler its ``standardize`` needs;
            - ``specs`` are given and differ from the file's;
            - ``threads`` is below 1, or above 1024 (or the machine's core
              count, where that is larger).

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

        - :meth:`save`, which writes the state file.
        - :meth:`skip_learned`, for input that overlaps what the state has
          learned.
        - `Resume from a saved state
          <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/resume-from-a-saved-state.md>`_.

        .. rubric:: Notes

        **The file carries no checksum.** The load checks the file's envelope
        (its magic number, its format and state versions, its number of
        states) and each state's shape against its spec, every vector at the
        length its spec gives it. A damaged file that still decodes and passes
        those checks loads: a flipped bit in a stored number is a slightly
        different state, consistent with itself, and the model goes on from
        it. Keep a state file where it cannot be damaged, or keep a checksum
        beside it.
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
        """Load a bank from the bytes :meth:`save_bytes` gave.

        Use it for a state kept in a store that is not a file. :meth:`load`
        takes bytes as well, with the same checks.

        .. rubric:: Parameters

        ``data``
            The bytes :meth:`save_bytes` returned, or a ``bytearray`` or
            ``memoryview`` of them.
        ``specs``
            The specs you expect the bytes to hold, checked as :meth:`load`
            checks them. ``None``, the default, takes their specs unchecked.
        ``threads``
            The loaded bank's ``threads``, as :class:`ModelBank` takes it.
        ``max_total_bytes``
            The loaded bank's ``max_total_bytes``, as :class:`ModelBank`
            takes it.

        .. rubric:: Returns

        A :class:`ModelBank` holding the saved state.

        .. rubric:: Raises

        ``ValueError`` and ``TypeError``
            As :meth:`load` raises them, for bytes that are not a bank this
            build loads, and for a ``threads`` it refuses. ``TypeError`` also
            when ``data`` is not ``bytes``, a ``bytearray`` or a ``memoryview``.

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

        - :meth:`save_bytes`, which gives the bytes.
        - :meth:`load`, which reads a file too.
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
        if spec.get("clock") is None:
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
) -> _Verdict:
    """One spec's :class:`_Verdict` of each row of its input. ``mark`` is a
    monotone close's largest group key read, and whether the keys order as
    numbers: a group below it was learned and closed."""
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
    new = ~closed & (unplaced | last.is_null() | (value > last))
    before = closed | (~new & (value < ceiling))
    at_last = ~new & ~before
    zero = pl.lit(False)
    if weight is not None and weight in schema:
        zero = pl.col(weight).cast(pl.Float64, strict=False).eq(0.0).fill_null(False)
    return _Verdict(before=before, new=new, tied=at_last & ~zero, tied_at_zero=at_last & zero)
