"""Polars frame namespaces and typed top-level functions for running a model bank.

Importing :mod:`rheon.polars` registers the ``.rheon`` namespace on
``pl.LazyFrame`` and ``pl.DataFrame``. Calling ``lf.rheon.fit_predict(specs)``
builds a pure streaming query that feeds chunks through a bank starting with
nothing learned (or copied from ``load_state``) whenever the query executes,
keeping memory bounded by model state plus one chunk. Filtering after the bank
never changes what the bank learns; assign weight ``0`` in ``weight`` to
predict rows without learning them.

Because static type checkers cannot follow dynamically registered namespaces,
:func:`rheon.polars.fit_predict`, :func:`rheon.polars.predict`,
:func:`rheon.polars.unnest`, and :func:`rheon.polars.stream.with_windows`
expose the same operations as typed functions taking the query or frame first.
"""

from __future__ import annotations

import contextlib
import itertools
import json
import numbers
import operator
import os
import re
import secrets
import stat
import threading
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import polars as pl
from polars.io.plugins import register_io_source

from rheon import _rheon as _native
from rheon._errors import WrongTypeError
from rheon._spec import _renamed_keywords, coef_fields, output_index, target_columns
from rheon._threads import _check_threads
from rheon._warnings import ReadinessWarning, RheonWarning, _user_stacklevel
from rheon.polars._bank import ModelBank, _refuse_uint128

if TYPE_CHECKING:
    from rheon._duration import Duration

__all__ = [
    "ConsumedSourceWarning",
    "DataFrameRheonNamespace",
    "LazyFrameRheonNamespace",
    "OrderNotGuaranteedWarning",
    "fit_predict",
    "predict",
    "unnest",
]

Specs = Iterable[dict[str, Any]]
State = str | os.PathLike[str]

# The input columns a spec reads, by key (crates/rheon-polars/src/bank.rs
# `extract`); the rest of the frame is carried through.
_SCALAR_COLUMN_KEYS = ("clock", "session", "weight", "group", "group_close_on")
_MODEL_COLUMN_KEYS = ("offset", "exposure", "left_column", "right_column")


def _bank(
    specs: Specs | None,
    load_state: State | ModelBank | None,
    what: str,
    threads: int | None = None,
    max_total_bytes: float | None = None,
) -> Callable[[], ModelBank]:
    """How to make the bank a plan starts from, from the specs, a state file
    or a bank.

    A state file is read here, once, when the plan is built -- the plan
    carries the bytes, as ``df.lazy()`` carries the frame -- and each
    execution deserialises them. Read at run time instead, a plan collected
    twice would not be the same frame if the file changed in between, and
    ``load_state=p, save_state=p`` used twice in one query would race the
    second run's load against the first run's write. A bank is snapshotted
    the same way, so the plan learns on a copy and the caller's bank does not
    move (task 244, M-25: ``predict(bank=)`` already took a bank).

    ``threads`` is the bank's pool (task 253); a copied bank keeps its own
    count unless one is given. ``max_total_bytes`` is the bank's total (a
    setting of the run, given again to a copied or loaded bank).
    """
    threads = _check_threads(threads)
    if isinstance(load_state, ModelBank):
        state = load_state.save_bytes()
        count = load_state.threads if threads is None else threads
        return lambda: ModelBank.load_bytes(
            state, specs, threads=count, max_total_bytes=max_total_bytes
        )
    if load_state is not None:
        state = _read_state(load_state)
        return lambda: ModelBank.load_bytes(
            state, specs, threads=threads, max_total_bytes=max_total_bytes
        )
    if specs is None:
        who = what
        msg = (
            f"{who}: neither specs nor load_state is given, so there is no spec to fit. Pass "
            "specs, or load_state= to take them from a saved state."
        )
        raise ValueError(msg)
    return lambda: ModelBank(specs, threads=threads, max_total_bytes=max_total_bytes)


def _check_chunk_size(chunk_size: Any, who: str) -> int | None:
    """``chunk_size`` as an int, or ``None`` left out, once it is checked to
    be a whole number of at least 1: any whole number, numpy's integers
    included, but not a bool. ``who`` is the caller's name for the messages."""
    if chunk_size is None:
        return None
    wrong_type = isinstance(chunk_size, bool) or not isinstance(chunk_size, numbers.Integral)
    if wrong_type:
        msg = (
            f"{who}: chunk_size must be a whole number of at least 1, but it is {chunk_size!r}. "
            "Set chunk_size to a whole number, such as 10_000, or leave it out."
        )
        raise WrongTypeError(msg)
    if operator.index(chunk_size) < 1:
        msg = (
            f"{who}: chunk_size must be at least 1, but it is {chunk_size}. Set chunk_size to "
            "1 or more, or leave it out."
        )
        raise ValueError(msg)
    return operator.index(chunk_size)


def _in_chunks(
    df: pl.DataFrame,
    chunk_size: int | None,
    run: Callable[[pl.DataFrame, int], pl.DataFrame],
) -> pl.DataFrame:
    """``run`` over ``df`` in ``chunk_size`` slices, each fed as rows of the
    whole frame so an error names the frame's row; the frame whole without
    ``chunk_size``, and an empty frame as itself, which has no slice."""
    if chunk_size is None or df.height == 0:
        return run(df, 0)
    outs = []
    fed = 0
    for chunk in df.iter_slices(n_rows=chunk_size):
        outs.append(run(chunk, fed))
        fed += chunk.height
    return pl.concat(outs)


def _read_state(state: State | bytes) -> bytes:
    """A state's bytes: read from its path, or as given."""
    if isinstance(state, bytes | bytearray | memoryview):
        return bytes(state)
    with open(os.fspath(state), "rb") as f:
        return f.read()


def _save_path(save_state: State | None, who: str, key: str = "save_state") -> str | None:
    """The ``save_state`` path, checked while the plan is built: a directory
    that is not there, and a path that is itself a directory, are reported
    now, not after the stream (review 2026-10-05, YB7: the second failed once
    every row had been read). Raised here, so the error is the same on every
    OS, where opening a directory raises a different one on Windows. ``key``
    is the parameter's name in the caller's signature, which the message
    names (``save_checkpoint``'s is ``path``)."""
    if save_state is None:
        return None
    path = os.fspath(save_state)
    if path and os.path.isdir(path):
        msg = f"{who}: {key} {path!r} is a folder, not a file. Name a file in it."
        raise IsADirectoryError(msg)
    # An empty path, or one ending in a separator, names no file: each was
    # taken here and failed once the stream had run (review 2026-11-23).
    if path == "" or path.endswith(("/", os.sep)):
        msg = f"{who}: {key} {path!r} names no file. Name a file, such as 'run.state'."
        raise ValueError(msg)
    parent = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(parent):
        msg = (
            f"{who}: {key} names a file in the folder {parent!r}, which does not exist. "
            "Make the folder, or name a file in a folder that does."
        )
        raise FileNotFoundError(msg)
    return path


_WRITE: dict[str, str] = {
    "parquet": "write_parquet",
    "ipc": "write_ipc",
    "ndjson": "write_ndjson",
}


def _closed_path(
    closed_groups: State | None, specs: Iterable[dict[str, Any]], who: str
) -> str | None:
    """The ``closed_groups`` sidecar path, checked while the plan is built:
    a directory that is not there, an extension that names no format, and a
    bank with nothing to close are all reported now (E54)."""
    if closed_groups is None:
        return None
    if not isinstance(closed_groups, (str, os.PathLike)):
        msg = (
            f"{who}: closed_groups must be a path, but its type is "
            f"{type(closed_groups).__name__}. Pass the file to write the closed groups to, "
            'such as "closed.parquet", or leave closed_groups out.'
        )
        raise TypeError(msg)
    path = os.fspath(closed_groups)
    parent = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(parent):
        msg = (
            f"{who}: closed_groups names a file in the folder {parent!r}, which does not exist. "
            "Make the folder, or name a file in a folder that does."
        )
        raise FileNotFoundError(msg)
    # Raises ValueError naming the extensions it knows.
    _native.format_of_path(path, f"{who}: closed_groups")
    if not any(spec.get("group_close") for spec in specs):
        msg = (
            f"{who}: closed_groups names a file, but no spec closes groups, so the file would "
            'stay empty. Add group_close="monotone", "session", "idle" or "flag" to the spec '
            "whose closed groups you want, or leave closed_groups out."
        )
        raise ValueError(msg)
    return path


def _check_closed_format(path: str | None, schema: pl.DataFrame, who: str) -> None:
    """A ``closed_groups`` file the closed rows' columns can be written to,
    checked before the fit: CSV carries a list column only as JSON text,
    and a nested column that is not such a list not at all (the error
    names it)."""
    if path is not None and _native.format_of_path(path) == "csv":
        _native.csv_flat(schema, f'{who}: closed_groups "{path}"')


def _write_closed(path: str, frames: list[pl.DataFrame], schema: pl.DataFrame) -> None:
    """The drained closed rows as one file, in the format the extension
    names. An empty run writes the empty frame with the schema, as an empty
    output does. A CSV goes through the command line's own writer: every
    closed row has a list column, which Polars' CSV writer refuses, and the
    runner writes each list as JSON text (task 269, D-1), so the file is the
    CLI's to the byte."""
    df = pl.concat(frames) if frames else schema
    fmt = _native.format_of_path(path)
    if fmt == "csv":
        # The native writer replaces the file atomically already.
        _native.write_frame(df, path)
    else:
        _replace_atomically(path, lambda tmp: getattr(df, _WRITE[fmt])(tmp))


def _replace_atomically(path: str, write: Callable[[str], object]) -> None:
    """``write`` to a temporary sibling of ``path``, synced and renamed over
    it, so a reader sees the old file or the new one and never part of
    either; the native writers' rule. Written straight to ``path``, a kill
    part way through left a torn file where the last run's had been.

    The temporary is named by pid and a random token, since a pid alone
    names no single process across PID namespaces (two containers on one
    volume). It takes the destination's permission bits, as the native
    writers' does. On Windows a rename refused while another process holds
    the destination for a moment (a scanner, an indexer) is tried again over
    about a second."""
    folder, name = os.path.split(os.path.abspath(path))
    tmp = os.path.join(folder, f".{name}.tmp{os.getpid()}-{secrets.token_hex(8)}")
    done = False
    try:
        write(tmp)
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        with contextlib.suppress(FileNotFoundError):
            os.chmod(tmp, stat.S_IMODE(os.stat(path).st_mode))
        _rename_over(tmp, path)
        done = True
    finally:
        if not done:
            with contextlib.suppress(FileNotFoundError):
                os.remove(tmp)


def _rename_over(tmp: str, path: str) -> None:
    """``os.replace(tmp, path)``; on Windows tried again while another
    process holds ``path`` for a moment, six times over about 0.8 s, before
    the last try's error is the caller's."""
    if os.name == "nt":
        pause = 0.012
        for _ in range(6):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(pause)
                pause *= 2
    os.replace(tmp, path)


def _explain_kwargs(specs: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """`explain_name` / `explain_detail` for `register_io_source`, when the
    installed polars takes them (py-polars 2.0 added them; 1.x has neither).

    Without them a plan holding a bank shows as `PYTHON SCAN []` in
    `LazyFrame.explain()`, which says nothing about which models are in it.
    Passed by name and only when supported, so this is additive: on a polars
    without them the plan is exactly what it was.
    """
    import inspect

    try:
        takes = inspect.signature(register_io_source).parameters
    except (TypeError, ValueError):  # pragma: no cover - a C or wrapped callable
        return {}
    if "explain_name" not in takes:
        return {}
    names = [str(spec.get("name", "?")) for spec in specs]
    detail = ", ".join(names)
    return _explain_named(f"{len(names)} spec(s): {detail}" if names else "no specs")


def _explain_named(detail: str) -> dict[str, Any]:
    """:func:`_explain_kwargs` for any of this package's sources: the name
    ``rheon`` and ``detail``, when the installed polars takes them."""
    import inspect

    try:
        takes = inspect.signature(register_io_source).parameters
    except (TypeError, ValueError):  # pragma: no cover - a C or wrapped callable
        return {}
    if "explain_name" not in takes:
        return {}
    return {"explain_name": "rheon", "explain_detail": detail}


def _spec_columns(specs: Iterable[dict[str, Any]]) -> set[str]:
    """Every column the specs read, which a plan must keep: a table target's
    column and its reference among them (review 2026-09-26, D1/F1: a table
    was added to the set as a dict, and every LazyFrame path raised)."""
    cols: set[str] = set()
    for spec in specs:
        for t in spec.get("targets") or ():
            cols.update(target_columns(t))
        cols.update(spec.get("features") or ())
        for key in _SCALAR_COLUMN_KEYS:
            if spec.get(key) is not None:
                cols.add(spec[key])
        # One label-time column, or one per target.
        label = spec.get("label_clock")
        if label is not None:
            cols.update([label] if isinstance(label, str) else label)
        # Dynamic `coef_prior` column on `ewridge` when passed as a column name.
        model = spec.get("model")
        if isinstance(model, dict) and isinstance(model.get("coef_prior"), str):
            cols.add(model["coef_prior"])
        # The model's own columns: an offset, one or one per class, an exposure,
        # and the two limits of a `tobit`.
        if isinstance(model, dict):
            for key in _MODEL_COLUMN_KEYS:
                named = model.get(key)
                if named is not None:
                    cols.update([named] if isinstance(named, str) else named)
    return cols


class OrderNotGuaranteedWarning(RheonWarning, UserWarning):
    """Warning issued when a Polars query contains a step that may reorder streamed rows.

    Online models depend on arrival order, so streaming a query whose upstream
    operations do not preserve order can change both fitted state and
    out-of-sample predictions across runs. Issued by :meth:`ModelBank.fit`,
    :meth:`ModelBank.fit_predict_batches`, ``lf.rheon.fit_predict``,
    ``lf.rheon.predict``, and :func:`rheon.polars.stream.with_windows`. Fix
    the reported query step or silence with
    ``warnings.simplefilter("ignore", rheon.polars.OrderNotGuaranteedWarning)``
    when order is established externally.

    Each flagged Polars step and its remedy:

    .. list-table::
       :header-rows: 1
       :widths: 35 65

       * - query step
         - how to preserve order
       * - ``join``
         - pass ``maintain_order="left"``
       * - ``group_by``
         - pass ``maintain_order=True``
       * - multi-key ``sort``
         - pass ``maintain_order=True`` so tied keys stay deterministic
       * - ``unique``
         - add an explicit ``sort`` after ``unique``
       * - any step above
         - sort explicitly before the bank or window run

    :meth:`ModelBank.fit` suppresses this warning only when every spec is a
    no-decay ``ewridge`` or ``rls`` free of order-dependent options (see
    :meth:`ModelBank.fit` Notes). All prediction-returning calls and all
    step-based, reweighting, or penalty-selecting models still warn.

    .. rubric:: Examples

    This code reads ``ticks.parquet`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        import warnings

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        sides = pl.scan_parquet("ticks.parquet").select("t", "x0", "x1")
        # A join with no maintain_order: Polars may deliver its rows in any order.
        rows = pl.scan_parquet("ticks.parquet").select("t", "y").join(sides, on="t")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rows.rheon.fit_predict([spec])
        print([type(w.message).__name__ for w in caught])

    .. code-block:: text

        ['OrderNotGuaranteedWarning']

    .. rubric:: See also

    - `Put rows in clock order
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/put-rows-in-clock-order.md>`_.
    - :class:`~rheon.RheonWarning`, the base class shared by every rheon
      warning.

    .. rubric:: Notes

    Measured on 200,000 rows, eager ``collect()`` kept input order while
    chunked ``collect_batches()`` reordered rows. Across 200 reordered rows,
    no-decay ``fit`` coefficients differed by 6.7e-16 for ``ewridge`` and
    1.4e-15 for ``rls``, whereas out-of-sample predictions moved by up to
    0.087 for ``ewridge`` and 0.65 for ``rls``.

    Inspection is best-effort: it scans ``explain`` first and inspects
    serialized query nodes only when a join, aggregation, ``unique``, or sort
    is present, never failing a run if Polars cannot serialize a query.
    """


class ConsumedSourceWarning(RheonWarning, UserWarning):
    """Warning issued when a Python-backed query yields zero rows or may be single-use.

    An Arrow C stream capsule (such as ``pl.scan_arrow_c_stream(...)`` over a
    DuckDB relation or pyarrow ``RecordBatchReader``) yields its rows once; a
    second run silently produces zero rows. Rebuild the query inside your
    loop so each run obtains a fresh Arrow stream, or silence this warning if
    the input is genuinely empty.

    :meth:`ModelBank.fit`, :meth:`ModelBank.fit_predict_batches`,
    ``lf.rheon.fit_predict``, ``lf.rheon.predict``, and
    :func:`rheon.polars.stream.with_windows` warn when a Python-backed query
    returns zero rows. :func:`rheon.polars.stream.embargo` warns upfront when
    given a Python-backed query because it reads its input twice. Queries over
    Parquet files or in-memory frames never emit this warning.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        import warnings


        class Once:  # a producer of one Arrow stream, as a database cursor's result is
            def __init__(self, frame):
                self.stream = frame.__arrow_c_stream__()

            def __arrow_c_stream__(self, requested_schema=None):
                return self.stream


        rows = pl.scan_arrow_c_stream(Once(df))
        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        bank = rp.ModelBank([spec])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bank.fit(rows)                       # learns all 400 rows
            bank.fit(rows)                       # the stream is spent: no rows
        print(bank.rows_fed, [type(w.message).__name__ for w in caught])

    .. code-block:: text

        400 ['ConsumedSourceWarning']

    .. rubric:: See also

    - :meth:`ModelBank.fit`, which streams a query chunk by chunk.
    - :class:`~rheon.RheonWarning`, the base class shared by every rheon
      warning.
    """


#: A Python source in ``explain``, in both spellings polars uses. 1.x writes
#: ``PYTHON SCAN []``; 2.0 writes ``PYTHON[<name>] SCAN []`` for a source given
#: an ``explain_name``, which is what ``_explain_kwargs`` gives this package's
#: own plan form. A literal ``"PYTHON SCAN" in text`` therefore stopped
#: recognising our plan on 2.0 -- measured on 2.0.0-rc.1, where
#: `scan_arrow_c_stream` is *not* named and still reads ``PYTHON SCAN``, so the
#: spent-stream guard kept working and only our own plan form was missed.
#: Matching both keeps the behaviour the same on either polars rather than
#: quietly different.
_PYTHON_SCAN = re.compile(r"PYTHON(?:\[[^\]]*\])?\s+SCAN")


#: Bumped at every run of one of this package's own sources. A source that
#: got no rows from a Python scan tells a spent single-use stream from one of
#: our own plan forms over an input that was simply empty by whether another
#: of our sources ran during its collect (task 159, P2: a chain of two plan
#: forms over an empty frame warned). Best-effort, as the warning is: a
#: source running in another thread at the same time silences it too.
_SOURCE_RUNS = itertools.count(1)
_SOURCE_RUNS_LOCK = threading.Lock()
_SOURCE_RUNS_LAST = 0


def _source_started() -> int:
    """This run's number; `_sources_ran_since(n)` says whether another ran."""
    global _SOURCE_RUNS_LAST
    with _SOURCE_RUNS_LOCK:
        _SOURCE_RUNS_LAST = next(_SOURCE_RUNS)
        return _SOURCE_RUNS_LAST


def _sources_ran_since(run: int) -> bool:
    with _SOURCE_RUNS_LOCK:
        return run < _SOURCE_RUNS_LAST


def _source_runs() -> int:
    """The last run's number, without starting one: what a reader of a plan
    that is not itself a source -- a bank's ``fit`` -- hands
    `_sources_ran_since` after reading it (review 2026-10-05, YB6)."""
    with _SOURCE_RUNS_LOCK:
        return _SOURCE_RUNS_LAST


#: The most bytes of a chunk's output one of this package's sources hands
#: Polars at a time (task 348). Polars' streaming engine bounds what it holds
#: from a source by a number of frames, not of bytes: between a Python source
#: and a node that runs on every thread (a `with_columns`, a `select` that
#: computes, `.rheon.unnest`) it keeps up to about ten frames a thread in
#: flight, however slowly the node after them consumes -- 148 on a 14-thread
#: Mac, 28 under `POLARS_MAX_THREADS=2`, on py-polars 1.37.0 and 2.0.0 alike
#: (a scan straight into `collect_batches` keeps 6). So a source in front of
#: a slower consumer, one `fit_predict` feeding another through a
#: `with_columns`, runs that many frames ahead of it. As whole 100,000-row
#: chunks of three factor ridges' output, 29 MB each, that was the whole of
#: a 4,000,000-row stream: 1,379 MB at its peak, where a loop over the same
#: two banks held 311. In slices of at most 1 MiB the same frames are a few
#: chunks' rows, and the query held 455 MB at 1,000,000 rows and 629 MB at
#: 4,000,000, flat from its first second to the input's end (2 MiB: 774 MB
#: at 4,000,000, still filling). The chunk the bank is fed, and every value
#: out, are unchanged; a slice shares its chunk's buffers. Each extra frame
#: costs Polars about 30 µs, 3-4% of the fastest single bank's time
#: (an `ewridge` on two features, 0.17 µs a row).
_MORSEL_BYTES = 1 << 20


def _in_morsels(out: pl.DataFrame, *, eager: bool = False) -> Iterator[pl.DataFrame]:
    """``out`` in consecutive slices of as many rows as fit in
    `_MORSEL_BYTES` at its mean bytes a row by ``estimated_size()`` (one at
    the least), the last taking the rest: what a source yields in place of
    ``out``. A frame within the bound, an empty one included, is yielded
    whole, and so is every frame when the caller collects eagerly (``eager``,
    for a frame given and a frame returned): the whole result is held then,
    so a bound on the frames in flight keeps nothing, and its slices only
    leave the result in more chunks for whatever reads it next."""
    size = out.estimated_size()
    if eager or size <= _MORSEL_BYTES:
        yield out
        return
    rows = max(1, int(out.height * _MORSEL_BYTES // size))
    for start in range(0, out.height, rows):
        yield out.slice(start, rows)


def _is_python_scan(lf: pl.LazyFrame, plan_text: str | None = None) -> bool:
    """Whether ``lf``'s source is a Python scan, which is what an Arrow C
    stream and this package's own plan form both are.

    Read from ``explain``, which does not execute the plan and so cannot
    consume the very stream this is here to protect (checked: a plan still
    yields its rows after being explained). Any failure to read the plan is
    "not a python scan", so the guard never turns a working run into an
    error. ``plan_text`` is that output when the caller already has it, so a
    run reads the plan once for this and the order check together."""
    if plan_text is None:
        plan_text = _plan_text(lf)
    return bool(plan_text and _PYTHON_SCAN.search(plan_text))


def _walk(node: Any, found: list[str]) -> None:
    """Collect the nodes of a serialized plan whose output order is unspecified,
    top-down. A ``Sort`` settles the order of everything beneath it, so the
    walk stops there -- up to ties, which a sort by several keys without
    ``maintain_order`` leaves in no particular order, and that is reported; a
    join that keeps one side's order is followed on that side alone. Anything
    unrecognised is descended into generically."""
    if isinstance(node, list):
        for item in node:
            _walk(item, found)
        return
    if not isinstance(node, dict):
        return
    if len(node) == 1:
        ((tag, body),) = node.items()
        # A plan's sort has an `input`; an expression's (`pl.col(..).sort()`)
        # is tagged `Sort` too, with `expr` and `options`, and is descended as
        # any other node (review 2026-09-28).
        if tag == "Sort" and isinstance(body, dict) and "input" in body:
            # Measured on polars 1.44.2 (task 120): sorted by two keys without
            # maintain_order, 2,109 of 10,000 rows came out in another order
            # than the stable sort's -- rows of one group at one clock value,
            # reordered -- and by one key, none did. Polars promises neither,
            # and `test_order_hazards.py` pins both, so a change shows.
            opts = body.get("sort_options", {})
            keys = body.get("by_column", [])
            if len(keys) > 1 and not opts.get("maintain_order", False):
                found.append(
                    "a sort by several keys without maintain_order=True, which gives rows "
                    "with equal keys in no particular order"
                )
            return
        if tag == "Join" and isinstance(body, dict):
            args = body.get("options", {}).get("args", {})
            mode = str(args.get("maintain_order", "None")).lower()
            if mode == "none":
                found.append("a join without maintain_order")
                _walk(body.get("input_left"), found)
                _walk(body.get("input_right"), found)
            elif mode == "left":
                _walk(body.get("input_left"), found)
            elif mode == "right":
                _walk(body.get("input_right"), found)
            else:
                _walk(body.get("input_left"), found)
                _walk(body.get("input_right"), found)
            return
        if tag == "GroupBy" and isinstance(body, dict):
            if not body.get("maintain_order", False):
                found.append("a group_by without maintain_order=True")
            _walk(body.get("input"), found)
            return
        if tag == "Distinct" and isinstance(body, dict):
            found.append(
                "a unique(), whose order Polars does not keep when it runs a query in "
                "chunks, even under maintain_order=True"
            )
            _walk(body.get("input"), found)
            return
    for value in node.values():
        _walk(value, found)


#: The plan tags :func:`_walk` reports, each with the substring polars'
#: ``explain`` prints for it. Two things read this: the walk, which is the
#: authority on what counts as a hazard, and the pre-filter below, which skips
#: the deprecated JSON read when none of these can be in the plan. **They must
#: not drift apart** -- a tag the walk handles but this omits would stop being
#: warned about, silently, which is the worst shape this code can fail in, so
#: ``test_order_hazards.py`` fails if the two ever diverge. ``Sort`` is here
#: since task 120: a sort by several keys without ``maintain_order`` reports.
#: Checked, filter against raw walk,
#: across every join form -- the seven ``how=`` variants plus ``join_asof`` and
#: ``join_where`` -- and ``group_by``, ``group_by_dynamic``, ``rolling``,
#: three ``unique`` forms and ``merge_sorted``: no disagreement in any, each
#: hazard carries its marker, and a plan with no hazard carries none.
_HAZARD_TAGS: dict[str, str] = {
    "Join": "JOIN",
    "GroupBy": "AGGREGATE",
    "Distinct": "UNIQUE",
    "Sort": "SORT BY",
}


def _plan_text(lf: pl.LazyFrame) -> str | None:
    """``explain`` once per run, for the two checks that read a plan.

    Both :func:`_is_python_scan` and :func:`_order_hazards` want this text, and
    reading it twice costs more than the JSON scan it saves on a small plan
    (0.105 ms against 0.074 ms, measured) -- so a caller reads it once and
    hands it to both. ``None`` when the plan cannot be explained, which every
    reader treats as "no finding" rather than as an error."""
    try:
        return lf.explain(optimized=False)
    except Exception:  # a plan that cannot be explained is not one to inspect
        return None


def _order_hazards(lf: pl.LazyFrame, plan_text: str | None = None) -> list[str]:
    """The nodes of ``lf`` whose output order is unspecified, each as a phrase
    naming the fix; ``[]`` when there are none -- or when the plan cannot be
    read, since this inspects a deprecated polars format and is best-effort by
    design, never a reason for a run to fail.

    ``plan_text`` is ``explain``'s output when the caller already has it. It is
    read first as a filter: no hazard marker in it means no node this reports,
    so the deprecated ``serialize(format="json")`` is never touched -- which on
    a 200-column plan is 2.13 ms saved, and on any plan is one less use of a
    format polars has said it is removing. A plan that cannot be explained, or
    that explains to nothing, falls through to the JSON path rather than being
    skipped, so the filter can only ever make the check cheaper, never blinder.
    (``if plan_text``, not ``is not None``: an empty string would otherwise
    read as "inspected, no markers" and skip a real hazard -- unreachable
    today, since polars never explains a plan to nothing, and closed anyway.)"""
    if plan_text is None:
        plan_text = _plan_text(lf)
    if plan_text and not any(m in plan_text for m in _HAZARD_TAGS.values()):
        return []
    try:
        with warnings.catch_warnings():
            # polars' own deprecation of the json format is the library's to
            # hear, not the caller's.
            warnings.filterwarnings("ignore", message="'json' serialization format")
            text = lf.serialize(format="json")
        plan = json.loads(text)
        found: list[str] = []
        _walk(plan, found)
    except Exception:  # any failure to read the plan is "no finding", by design
        return []
    return found


#: Models whose fit is an accumulation, so the state after a ``fit()`` is the
#: same whatever order the rows arrived in -- **to rounding, never to the
#: bit**: the Gram sums commute mathematically but not in floating point.
#: Measured over 200 rows with no decay: ``ewridge`` 6.7e-16, ``rls`` 1.4e-15
#: (re-measured 2026-10-10; 3.3e-16 and 8.9e-16 when first listed).
#: Every other model moves materially even with no decay at all, because its
#: update is not commutative -- ``sgd`` 5.9e-03, ``pa`` 5.1e-02, ``ftrl``
#: 3.3e-02, ``quantile`` 2.8e-03 -- so "no half-life" is not on its own a
#: reason to expect order not to matter. ``huber`` and ``lasso`` were listed
#: here until 2026-09-29 (docs/PLAN.md task 139). ``huber`` read 6.7e-16 on
#: rows no residual reached ``delta * sigma``, where every weight is 1; once
#: it reweights, the fit before each row sets that row's weight, and with one
#: row in ten lifted by 5 a shuffle moved its coefficients by 1.05e-02.
#: ``lasso``'s path points commute to rounding, but ``penalty_selected`` ranks
#: them by out-of-sample error, and on the same rows shuffles moved the
#: penalty it selects from 0.01 to 0.1 and to 0.001
#: (``tests/test_order_hazards.py``).
_ORDER_FREE_MODELS = frozenset({"ewridge", "rls"})

#: Spec keys that change the *path* a fit takes, with the only values that
#: leave it order-free. Measured on the same rows: ``window_size`` 8.3e-03,
#: ``gram_block_rows`` 6.3e-04 (which row sits in the pending block when a
#: solve fires depends on arrival order), ``embargo`` 4.3e-04, and
#: ``drift_action="reset"`` **8.9e-01** -- the largest of all, and the one that
#: read as harmless until the fixture actually made drift fire. The rest are
#: denied as *unproven* rather than refuted: their code path never ran in the
#: probe, and a green result from a path that did not execute is not evidence.
_ORDER_FREE_ONLY_WHEN: dict[str, tuple[Any, ...]] = {
    # Decay off, either way the README names it: `lam=1.0` (with no
    # `half_life`), or `half_life` infinite (with no `lam`), as a float or as
    # the text a hand-written dict may carry. Only `lam=1.0` passed, so a fit
    # with `half_life=inf` warned where the README says it does not (review
    # round 4, TB2). A spec gives one of the two, so a `None` here is the
    # other's.
    "lam": (None, 1.0),
    "half_life": (None, float("inf"), "inf"),
    "window_size": (None,),
    # The window's edge, at its default, which is all a spec with no window
    # may carry (docs/PLAN.md task 196).
    "closed": ("right",),
    "window_budget": (None,),
    "snapshot_every": (None,),
    "max_rows_between_snapshots": (None,),
    "embargo": (None,),
    "label_clock": (None,),
    "gram_block_rows": (None,),
    "drift_action": ("flag",),
    "session": (None,),
    "session_gap": (None,),
    "session_shrink": (None,),
    "long_half_life": (None,),
    "ridge_scale": ("mean",),
    "conformal": (None,),
    "conformal_symmetric": (True,),
    "conformal_rate": (None,),
    "emit_conformal_p": (False,),
    "conformal_p_window_rows": (None,),
    "conformal_p_window_size": (None,),
    "average_eta": (None,),
    "selection_half_life": (None,),
    "error_inflation_form": (None,),
    # Each row is judged by the rows learned before it.
    "outlier_threshold": (None,),
    "outlier_features": (True,),
    "emit_averaged": (False,),
    "group_close": (None,),
    "group_idle": (None,),
    "group_close_on": (None,),
    "weight": (None,),
    # Unset, a step back is refused, loudly; given, a step back that large
    # starts over, which is order itself.
    "restart_after_step_back": (None,),
    "on_step_back": (None, "error"),
    "target_gaps": ("own_rows",),
    "coef_every": (None,),
    "max_rows_between_coefs": (None,),
    "emit_autocorr": (False,),
    "emit_metrics": (False,),
    "metric_quantiles": (None,),
    "emit_zscore": (False,),
    "emit_selected": (False,),
    "emit_sigma": (False,),
    # `sigma` times a fit's own variances: order-free no more than `sigma`.
    "emit_se_coef": (False,),
    "resid_autocorr_lag": (None,),
    "resid_quantiles": (None,),
    # Task 221's diagnostics keep a state of their own, whose order-freeness
    # is unmeasured: denied until it is.
    "emit_calibration": (False,),
    "emit_spiegelhalter": (False,),
    "calibration_half_life": (None,),
    "emit_breaks": (False,),
    "breaks_half_life": (None,),
    "emit_robust_se": (False,),
    "robust_se_half_life": (None,),
    "robust_se_lags": (None,),
    "robust_se_types": (None,),
    "max_state_bytes": (None,),
    "constraints": (None,),
    "emit_specification": (False,),
    "emit_arch_lm": (False,),
    "arch_lm_lags": (None,),
    "emit_white": (False,),
    "white_interaction_terms": (None,),
    "specification_half_life": (None,),
    "ljung_box_lags": (None,),
    "horizon_rows": (None,),
    "horizon_span": (None,),
    "robust_se_span": (None,),
    "hac_kernel": (None,),
    "emit_tails": (False,),
    "tails_half_life": (None,),
    "emit_influence": (False,),
    "emit_cooks_distance": (False,),
    "emit_dfbetas": (False,),
    "influence_half_life": (None,),
    "emit_feature_health": (False,),
    "feature_health_half_life": (None,),
    "feature_ks_window_rows": (None,),
    "feature_ks_recent_rows": (None,),
    "feature_ks_window_size": (None,),
    "feature_ks_recent_span": (None,),
}

#: Keys free to hold any value without touching order-freeness: what the fit
#: reads, how it solves, and (for ``emit_drift``, measured at 3.3e-16 with
#: ``drift_action`` left at ``"flag"``) what it reports. ``group`` is here
#: because each group accumulates independently, and ``standardize`` and
#: ``select_half_life`` because both measured at rounding.
_ORDER_FREE_ANY = frozenset(
    {
        "name",
        "type",
        "targets",
        "features",
        "feature_sets",
        "min_weight",
        # The readiness gates withhold output and change no number a fit
        # produces, and the per-row field is read from the state; order-free
        # where the fit is (docs/WARMUP-AND-CONVERGENCE.md).
        "min_settled_frac",
        "max_error_inflation",
        "emit_error_inflation",
        # The clock fields are read from the state and change no number a
        # fit produces (task 152).
        "emit_clocks",
        # Each target's own weight, read from the state as `weight_sum` is
        # (task 568).
        "emit_target_weight",
        "group",
        "clock",
        "gap_cap",
        "fit_intercept",
        "standardize",
        "ridge",
        # `rls`'s prior strength, its `ridge` until task 195 (N11).
        "delta",
        "coef_prior",
        "solve_every",
        "max_rows_between_solves",
        "emit_drift",
        "drift_delta",
        "drift_threshold",
        # How many threads the Gram's update runs on: the same bits at every
        # count (docs/PLAN.md task 225, tests/test_gram_threads.py).
        "gram_threads",
    }
)


def _spec_items(spec: Any) -> Any:
    """Every ``(key, value)`` of a spec, with the nested ``model`` dict walked
    in place -- ``window_size`` lives *there* for ``ewridge`` and ``lasso``, not at
    the top level, so a top-level-only check would miss a windowed spec, which
    is the worst case after a drift reset."""
    for key, value in spec.items():
        if key == "model" and isinstance(value, dict):
            yield from value.items()
        else:
            yield key, value


def _order_free(specs: Any) -> bool:
    """Whether ``ModelBank.fit`` over these specs reaches the same state
    whatever order the rows arrive in -- to rounding, not to the bit.

    Deliberately narrow, and **unknown means no**: a key in neither table
    fails the check, so a spec option added later cannot quietly become exempt
    from the warning. Relaxing an entry is a measurement, not a guess.

    This is about ``fit()`` alone, whose product is the state. It is never
    about a prediction: ``pred`` is out-of-sample by construction, so row *i*
    is predicted from the rows before it, and reordering moves every
    prediction even where the coefficients commute (measured 2026-10-10: by
    up to 0.087 on a no-decay ``ewridge`` whose coefficients agreed to
    6.7e-16)."""
    if not specs:
        return False
    for spec in specs:
        model = spec.get("model")
        if not isinstance(model, dict) or model.get("type") not in _ORDER_FREE_MODELS:
            return False
        for key, value in _spec_items(spec):
            if key in _ORDER_FREE_ONLY_WHEN:
                if not any(value == ok for ok in _ORDER_FREE_ONLY_WHEN[key]):
                    return False
            elif key == "targets":
                # A target that is a window expression reads the rows ahead,
                # so the order is the target (review R2, P2).
                if any(
                    isinstance(t, pl.Expr) or (isinstance(t, dict) and "formula" in t)
                    for t in (value or ())
                ):
                    return False
            elif key not in _ORDER_FREE_ANY:
                return False
    return True


def _warn_if_order_unspecified(
    lf: pl.LazyFrame,
    what: str,
    plan_text: str | None = None,
    *,
    reads: str = "an online model learns in row order",
    before: str = "the bank",
) -> None:
    """Warn, naming ``what`` the caller called, when ``lf`` has a node whose
    output order is not guaranteed. ``plan_text`` is ``explain``'s output when
    the caller already has it (see :func:`_plan_text`). ``reads`` says why the
    order matters to the caller, and ``before`` names it in the fix."""
    hazards = _order_hazards(lf, plan_text)
    if not hazards:
        return
    msg = (
        f"{what}: the query's row order is not guaranteed, and {reads}. Its steps that "
        "leave the order open (" + "; ".join(hazards) + ") let Polars give the rows in "
        "another order when it runs the query, so the output can change from run to run. "
        'Fix the order with maintain_order="left" on a join, maintain_order=True on a '
        f"group_by, or a sort after a unique() or before {before}, or, where the order is "
        "fixed by other means, silence this warning with "
        '`warnings.simplefilter("ignore", rheon.polars.OrderNotGuaranteedWarning)`.'
    )
    warnings.warn(OrderNotGuaranteedWarning(msg), stacklevel=_user_stacklevel())


def _source(
    lf: pl.LazyFrame,
    make_bank: Callable[[], ModelBank],
    step: Literal["fit_predict", "predict"],
    chunk_size: int | None,
    save_state: State | None = None,
    closed_groups: State | None = None,
) -> pl.LazyFrame:
    """``lf`` streamed through the bank method ``step`` names, on a bank from
    ``make_bank``, as a plan. Each chunk is fed as rows of the whole input, so an
    error names the input's row."""
    chunk_size = _check_chunk_size(chunk_size, f"lf.rheon.{step}")
    # At build time, before anything runs: the order the plan will deliver is
    # decided here, and a caller should hear about it before the first chunk.
    called = f"lf.rheon.{step}"
    run = ModelBank._fit_predict_from if step == "fit_predict" else ModelBank._predict_from
    # One `explain` for both plan checks: the order hazards below and the
    # Python-scan test further down. Reading it twice would cost more than the
    # JSON scan the first one skips.
    plan_text = _plan_text(lf)
    _warn_if_order_unspecified(lf, called, plan_text)
    # Also decided here, off the plan as handed over: whether its source is a
    # Python scan, which is the shape `pl.scan_arrow_c_stream` has and so the
    # shape a single-use stream arrives in. Read now because `explain` must
    # see the caller's plan, and acted on below only if the run sees no rows.
    python_scan = _is_python_scan(lf, plan_text)
    rows = chunk_size or _native.default_chunk_size()
    save_path = _save_path(save_state, called)
    in_schema = lf.collect_schema()
    # The output schema, from a bank run on no rows. This is also where a spec
    # naming a column the input lacks is reported: while the plan is built,
    # as polars reports its own schema errors, not when it runs.
    bank = make_bank()
    # Before the empty frame crosses, in this call's own name: a `UInt128`
    # column cannot cross at all.
    _refuse_uint128(in_schema, called, bank._clocks())
    schema = run(bank, pl.DataFrame(schema=in_schema), 0).schema
    needed = _spec_columns(bank.specs)
    closed_path = _closed_path(closed_groups, bank.specs, called)
    # Peeked, not drained: `make_bank` can hand back the caller's own bank
    # (`lf.rheon.predict(bank)`), whose queue building a plan must leave
    # alone (review 2026-09-12, C4).
    closed_schema = bank.closed_groups(drop=False).clear()
    _check_closed_format(closed_path, closed_schema, called)

    def fed(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        made: list[ModelBank],
    ) -> Iterator[pl.DataFrame]:
        this_run = _source_started()
        # Projection pushdown reaches the input: read only the columns the
        # bank needs plus the ones the query asked for. Polars does not
        # re-apply any of the three pushdowns after a Python source, so each
        # is honoured here, and in this order: `n_rows` counts rows *before*
        # the predicate, because polars pushes a slice into a Python scan
        # only while the scan has no predicate yet (slice pushdown runs first,
        # `slice_pushdown_lp.rs`), so both present means the plan sliced
        # before it filtered. (Polars' own `pl.defer` filters first, and
        # returns 100 rows for `head(100).filter(..)`.) The slice is applied
        # to the *input*, so the bank is fed exactly the rows the query
        # pulled and no more: the state it ends in -- what `save_state`
        # writes -- is the state after those rows, whatever the chunk size.
        plan = lf
        if with_columns is not None:
            wanted = set(with_columns) | needed
            plan = plan.select([c for c in in_schema if c in wanted])
        bank = make_bank()
        # One run, however polars chunks it: the stale rows a run skips
        # under `on_step_back="skip"` are said once, at its end (`source`
        # below), as the stream functions say them, and not once a chunk, so
        # `chunk_size` changes no warning either (review 584, P6-13). Only a
        # run that learns skips rows; a `predict` reads the caller's bank
        # under a shared borrow, which other threads' predicts hold at the
        # same time, so it leaves the bank's setting alone.
        if step == "fit_predict":
            made.append(bank)
            bank._native.set_defer_step_back(True)
        seen = 0
        closed: list[pl.DataFrame] = []
        # A closed group's row is read into `closed_groups=` or saved with
        # the state; a learning run with neither has no reader for it, and
        # its bank, its own, kept every closed group's row (its Gram among
        # it) to the end of the query (review P8). `group_close` is what
        # bounds a bank of many groups, so those rows are dropped instead.
        discard_closed = (
            step == "fit_predict"
            and closed_path is None
            and save_path is None
            and any(s.get("group_close") is not None for s in bank.specs)
        )
        for chunk in plan.collect_batches(chunk_size=rows, maintain_order=True):
            if n_rows is not None:
                chunk = chunk.head(n_rows - seen)
            out = run(bank, chunk, seen)
            seen += chunk.height
            if closed_path is not None:
                # Drained per chunk so the bank's queue stays bounded; the
                # file is written once, at the end, where the CLI hands each
                # drain to its writer as it comes (review 2026-09-12, P5).
                # So the sidecar's rows -- one per closed (group, instance)
                # -- are held until then: bounded by the number of closes,
                # not by the input, and empty drains cost nothing.
                drained = bank.closed_groups()
                if drained.height:
                    closed.append(drained)
            elif discard_closed:
                bank.closed_groups()
            if predicate is not None:
                out = out.filter(predicate)
            if with_columns is not None:
                out = out.select(with_columns)
            yield from _in_morsels(out)
            if n_rows is not None and seen >= n_rows:
                break
        # Reached only when the source has fed the bank its last row: the
        # input's end, or the rows a `head(n)` asked for. Not in a `finally`:
        # a run the caller abandons is closed whenever polars drops it -- on
        # some versions when the plan object goes -- and a run the bank
        # ended with an error never gets here, so the file, if any, stands.
        # A node after this one failing does not stop this one (polars
        # drains a Python source first), so the state is written even then;
        # the CLI saves after its output is committed, for callers who need
        # the two tied together. The sidecar goes first, as the CLI writes
        # it, so a state file has its closed rows beside it; but a sidecar
        # that cannot be written does not take the fit's state with it
        # (task 269, D-1: a refused CSV once lost both).
        try:
            if closed_path is not None:
                _write_closed(closed_path, closed, closed_schema)
        finally:
            if save_path is not None:
                bank.save(save_path)
        # Last, so a state file is written before anything is said about it.
        # `n_rows == 0` is a `head(0)` pushed into the scan, where no rows is
        # what the query asked for rather than a stream that is spent.
        if python_scan and seen == 0 and n_rows != 0 and not _sources_ran_since(this_run):
            warnings.warn(
                ConsumedSourceWarning(
                    f"{called}: the query gave no rows, and it reads a source written in Python, "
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

    def source(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        made: list[ModelBank] = []
        try:
            yield from fed(with_columns, predicate, n_rows, made)
        finally:
            # The bank may be the caller's own (`lf.rheon.predict(bank)`),
            # so its summary goes back to a call at a time whatever ends
            # the run.
            for bank in made:
                bank._native.set_defer_step_back(False)
        for bank in made:
            for notice in bank._native.take_step_back_summary():
                warnings.warn(ReadinessWarning(notice), stacklevel=_user_stacklevel())

    # `is_pure` tells polars two occurrences of this scan in one plan are the
    # same node, which lets it drop one of them: in the source it is the only
    # thing that can make two `PythonOptions` compare equal
    # (`polars-plan/src/plans/ir/equality.rs`), and node equality is what CSE
    # and plan dedup are keyed on. Dropping an occurrence drops its *effects*
    # too, so the claim is only ours to make when a run has none.
    #
    # The rows are pure either way: `make_bank()` is called inside `source`,
    # so every execution starts from the same bytes `load_state` fixed when
    # the plan was built (R3) and feeds them the same rows in the same order.
    # That is R2's idempotence, and it is why the two runs of an impure plan
    # write identical bytes rather than racing to a different answer
    # (measured: byte-identical to a single ordinary run).
    #
    # But identical bytes are not no bytes. `save_state` and the
    # `closed_groups` sidecar are writes, and a source that writes is not
    # pure whatever its rows do. So it is declared exactly when there is
    # nothing to write -- which is every `predict` and every fit that keeps
    # its state in memory. When there is, polars runs the source twice,
    # concurrently, and `atomic.rs`' counter makes the two writers safe
    # (docs/records/STATE-WORKFLOW-RESEARCH.md R2).
    #
    # We cannot dedupe those two runs ourselves. Polars hands the source
    # callable `(with_columns, predicate, n_rows, batch_size)` and nothing
    # that identifies an execution, so a second concurrent run of one query
    # is indistinguishable from a later `collect()` -- which must re-run.
    # Overlap in time is the only signal left, and sharing rows between two
    # consumers pulling at their own rates means buffering the whole stream,
    # which is the memory bound this library exists to hold.
    pure = save_path is None and closed_path is None
    return register_io_source(
        source,
        schema=schema,
        validate_schema=True,
        is_pure=pure,
        **_explain_kwargs(bank.specs),
    )


def _fit_predict_lazy(
    lf: pl.LazyFrame,
    specs: Specs | None,
    load_state: State | ModelBank | None,
    save_state: State | None,
    chunk_size: int | None,
    closed_groups: State | None = None,
    threads: int | None = None,
    max_total_bytes: float | None = None,
) -> pl.LazyFrame:
    specs = list(specs) if specs is not None else None
    return _source(
        lf,
        _bank(specs, load_state, "lf.rheon.fit_predict", threads, max_total_bytes),
        "fit_predict",
        chunk_size,
        save_state,
        closed_groups,
    )


def _predict_lazy(
    lf: pl.LazyFrame, bank: ModelBank | State, chunk_size: int | None, threads: int | None = None
) -> pl.LazyFrame:
    if bank is None:
        # Read as no load_state, it would be refused for the specs it has not
        # got; the bank is what is missing.
        msg = (
            "lf.rheon.predict: bank must be a ModelBank or the path of a state file, but it is "
            "None. Pass a bank."
        )
        raise ValueError(msg)
    if not isinstance(bank, ModelBank) or _check_threads(threads) is not None:
        # A bank given with a count of its own is scored as a copy on that
        # pool: the caller's bank keeps its pool.
        return _source(lf, _bank(None, bank, "lf.rheon.predict", threads), "predict", chunk_size)

    def own() -> ModelBank:
        # `predict` leaves a bank as it was, so the caller's own is safe to
        # share with the plan; it scores as the bank stands when the plan runs.
        return bank

    return _source(lf, own, "predict", chunk_size)


def _specs_of(specs: Specs | ModelBank | State, what: str) -> list[dict[str, Any]]:
    """The spec dicts behind ``specs``: a list of them, a bank's, or a saved
    bank's (the file carries them; it is read here, once)."""
    if isinstance(specs, ModelBank):
        return specs.specs
    if isinstance(specs, (str, os.PathLike)):
        return ModelBank.load(os.fspath(specs)).specs
    who = f"rheon.{what}"
    if isinstance(specs, dict):
        msg = (
            f"{who}: specs must be a list of specs, a ModelBank or the path of a state file, "
            "but it is one spec. Pass it in a list, as [spec]."
        )
        raise TypeError(msg)
    out = list(specs)
    bad = [spec for spec in out if not isinstance(spec, dict)]
    if bad:
        msg = (
            f"{who}: specs must be a list of specs, a ModelBank or the path of a state file, "
            f"but one of its items is of type {type(bad[0]).__name__}. Pass a list whose every "
            "item is a spec."
        )
        raise TypeError(msg)
    return out


#: The fields laid out like ``coef``, one value per coefficient, longest
#: prefix first.
_BESIDE_COEF = (
    "support_coef",
    "se_coef_hc0",
    "se_coef_hc2",
    "se_coef_hac",
    "se_coef_cluster",
    "se_coef",
    "dfbetas",
)


def _unnest_exprs(
    schema: pl.Schema, specs: list[dict[str, Any]], separator: str | None = None
) -> list[pl.Expr]:
    """The columns of ``schema`` with each spec's struct replaced, in place, by
    its fields -- the ``coef`` lists as one column per coefficient, named by
    :func:`rheon.spec.coef_fields`. With a ``separator``, each column
    is named ``{spec}{separator}{name}``, as Polars 2.0's
    ``DataFrame.unnest(separator=)`` names a struct's fields.

    A spec whose column the frame has not got, or whose struct lacks a field
    the spec produces, is reported here, while the plan is built.
    """
    if separator is not None and not isinstance(separator, str):
        msg = (
            f"rheon.unnest: separator must be a str or None, but it is {separator!r}. Pass a "
            "str, or None to keep the field names as they are."
        )
        raise TypeError(msg)
    by_name: dict[str, dict[str, Any]] = {}
    for spec in specs:
        if spec["name"] in by_name:
            msg = f'rheon.unnest: spec "{spec["name"]}" is given twice. Pass each spec once.'
            raise ValueError(msg)
        by_name[spec["name"]] = spec
    exprs: list[pl.Expr] = []
    # Each output column's name and where it comes from: a spec's name, or
    # None for a column of the frame kept as it is.
    origins: list[tuple[str, str | None]] = []
    # The output names that are a struct field taken whole, by name, with
    # the spec they come from: the only ones `struct.field` can take again.
    plain: set[tuple[str, str]] = set()
    for column, dtype in schema.items():
        if column not in by_name:
            exprs.append(pl.col(column))
            origins.append((column, None))
            continue
        spec = by_name.pop(column)
        if not isinstance(dtype, pl.Struct):
            msg = (
                f"rheon.unnest: column {column!r} is {dtype}, not the output column of spec "
                f'"{column}". Rename the column, or leave spec "{column}" out of specs.'
            )
            raise ValueError(msg)
        fields = [f.name for f in dtype.fields]
        dtypes = {f.name: f.dtype for f in dtype.fields}
        idx = output_index(spec)
        missing = [f for f in idx["field"] if f not in fields]
        if missing:
            msg = (
                f'rheon.unnest: column {column!r} lacks the fields spec "{column}" writes: '
                f"{', '.join(missing)}. Pass the spec the column was written by."
            )
            raise ValueError(msg)
        coefs = coef_fields(spec)
        # A `coef` with no named positions (`micro`: one row per established
        # summary, as many as there are) stays the list it is.
        lists = set(idx.filter(pl.col("kind") == "coef")["field"]) & set(coefs["field"])

        def named(name: str, col: str = column) -> str:
            return name if separator is None else f"{col}{separator}{name}"

        for field in fields:
            col = pl.col(column).struct.field(field)
            # `support_coef`, `se_coef` and the robust `se_coef_hc0` and
            # `se_coef_hac` are laid out like `coef` -- one value per
            # coefficient (docs/WARMUP-AND-CONVERGENCE.md §2.2, docs/PLAN.md
            # tasks 116 and 221 (c)) -- so they unnest the same way,
            # `support_coef_<t>_<term>`, `se_coef_<t>_<term>` and
            # `se_coef_hc0_<t>_<term>` (and `hc2`, `hac`, `cluster`). The
            # longer prefixes are tried first.
            beside = next((b for b in _BESIDE_COEF if field.startswith(b)), "")
            base = "coef" + field.removeprefix(beside) if beside else field
            if base not in lists:
                exprs.append(col.alias(named(field)))
                origins.append((named(field), column))
                if separator is None:
                    plain.add((field, column))
                continue
            # A `List` as the bank writes it, or an `Array` as a file written
            # by a build that wrote one (task 244, reverted by task 250).
            get = col.arr.get if isinstance(dtypes[field], pl.Array) else col.list.get
            for position, name in (
                coefs.filter(pl.col("field") == base).select("position", "name").iter_rows()
            ):
                out = beside + "_" + name.removeprefix("coef_") if beside else name
                exprs.append(get(position, null_on_oob=False).alias(named(out)))
                origins.append((named(out), column))
    if by_name:
        missing = [f'"{name}"' for name in by_name]
        specs_word = "spec" if len(missing) == 1 else "specs"
        msg = (
            f"rheon.unnest: the input has no output column of {specs_word} "
            f"{_and_list(missing)}. Pass only the specs whose output columns the input holds."
        )
        raise ValueError(msg)
    _refuse_shared_names(origins, separator, plain)
    return exprs


def _and_list(words: list[str]) -> str:
    """``words`` as one English list: ``a``, ``a and b``, ``a, b and c``."""
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _refuse_shared_names(
    origins: list[tuple[str, str | None]],
    separator: str | None,
    plain: set[tuple[str, str]],
) -> None:
    """Refuse an unnest that would name two columns alike: two specs with a
    field of the same name (three fits of one kind each have ``weight_sum``),
    or a spec's field and a column of the frame. Polars would refuse the
    selection with its ``DuplicateError`` naming one column and neither
    source, after the plan was built; this names every shared field, the
    specs it comes from, and the two ways out. The error is Polars'
    ``DuplicateError`` still, so a handler for Polars' own catches it."""
    sources: dict[str, list[str | None]] = {}
    for name, origin in origins:
        sources.setdefault(name, []).append(origin)
    # The shared names, grouped by the specs (and frame columns) they come
    # from, so three specs sharing five fields read as one clause.
    shared: dict[tuple[str | None, ...], list[str]] = {}
    for name, origin_list in sources.items():
        if len(origin_list) > 1:
            shared.setdefault(tuple(dict.fromkeys(origin_list)), []).append(name)
    if not shared:
        return
    clauses = []
    for where, names in shared.items():
        specs = [f'"{w}"' for w in where if w is not None]
        one = len(names) == 1
        whose = "a field of " if one else "fields of "
        whose += ("spec " if len(specs) == 1 else "specs ") + _and_list(specs)
        if None in where:
            whose += " and a column of the input" if one else " and columns of the input"
        # Two specs of one target share their coefficients' names too, a
        # dozen fields or more: the first few name the clash.
        shown = names if len(names) <= 6 else [*names[:5], f"{len(names) - 5} more"]
        clauses.append(f"{_and_list(shown)} {'is' if one else 'are'} {whose}")
    # A field to take again by name: the first shared one that is a spec's
    # struct field whole, not a coefficient's element or a prefixed name.
    field = next(
        (
            (w, n)
            for where, names in shared.items()
            for n in names
            for w in where
            if w is not None and (n, w) in plain
        ),
        None,
    )
    other = (
        'separator="." to name each column after its spec'
        if separator is None
        else f"a separator other than {separator!r}"
    )
    take = (
        ""
        if field is None
        else f', or take the fields you need with pl.col("{field[0]}").struct.field("{field[1]}")'
    )
    msg = (
        f"rheon.unnest: {'; '.join(clauses)}, so the columns unnested would share a name. "
        f"Pass {other}{take}."
    )
    raise pl.exceptions.DuplicateError(msg)


def _unnest_lazy(
    lf: pl.LazyFrame, specs: Specs | ModelBank | State, separator: str | None = None
) -> pl.LazyFrame:
    return lf.select(_unnest_exprs(lf.collect_schema(), _specs_of(specs, "unnest"), separator))


@pl.api.register_lazyframe_namespace("rheon")
class LazyFrameRheonNamespace:
    """Streaming ``.rheon`` methods attached to Polars ``LazyFrame`` queries."""

    def __init__(self, lf: pl.LazyFrame) -> None:
        self._lf = lf

    @_renamed_keywords
    def fit_predict(
        self,
        specs: Specs | None = None,
        *,
        load_state: State | ModelBank | None = None,
        save_state: State | None = None,
        closed_groups: State | None = None,
        chunk_size: int | None = None,
        threads: int | None = None,
        max_total_bytes: float | None = None,
    ) -> pl.LazyFrame:
        """Append each spec's output column to a query, streaming through a model bank on execution.

        Use this method for streams larger than memory or to chain downstream
        filters, joins, and sinks in one query. For an in-memory frame use
        :meth:`DataFrameRheonNamespace.fit_predict`; to keep a live bank across
        chunks use :meth:`~rheon.polars.ModelBank.fit_predict_batches`; to
        learn without keeping outputs use :meth:`~rheon.polars.ModelBank.fit`.

        .. rubric:: Parameters

        ``specs``
            Specs for a bank starting with nothing learned
            (:class:`~rheon.polars.ModelBank`). Omit to resume directly from
            ``load_state``, or supply both to verify the saved specs match.
        ``load_state``
            Path to a saved state file or a live :class:`~rheon.polars.ModelBank`
            (read or snapshotted at query-build time so the caller's bank is
            never mutated and re-executions start from identical state).
        ``save_state``
            Path where final state is written atomically after the last row
            completes (:meth:`~rheon.polars.ModelBank.save`). Nothing is
            written if execution fails or stops early.
        ``closed_groups``
            Path to write groups closed under ``group_close`` (format from
            extension; drained after every chunk to keep memory bounded; CSV
            encodes list columns as JSON readable with ``str.json_decode``).
        ``chunk_size``
            Rows processed per chunk. Default ``None`` uses ``100,000``. Never
            changes predictions; affects only default ``coef`` emission rows.
        ``threads``
            Bank worker thread count (:class:`~rheon.polars.ModelBank`).
            Default ``None`` uses shared bank threads (or keeps a loaded
            bank's own count).
        ``max_total_bytes``
            Total byte cap enforced across all specs and groups
            (:class:`~rheon.polars.ModelBank`). Default ``None`` applies the
            soft 1 GiB warning threshold; ``float("inf")`` disables the cap.
            Validated against each spec's ``max_state_bytes`` before execution.

        .. rubric:: Returns

        ``LazyFrame`` preserving all input rows and order with one output
        column appended per spec (:meth:`~rheon.polars.ModelBank.fit_predict`).

        .. rubric:: Raises

        At query construction time:

        ``ValueError``
            Neither ``specs`` nor ``load_state`` given, ``chunk_size < 1`` or
            invalid ``threads``, invalid spec or colliding output column name,
            invalid ``closed_groups`` format or no ``group_close`` spec,
            unreadable or mismatched ``load_state``, or cap conflict.
        :class:`~rheon.ColumnNotFoundError`
            Required input column missing from the query schema.
        :class:`~rheon.WrongTypeError`
            Unsupported column dtype (including ``UInt128``).
        ``TypeError``
            Invalid ``threads`` type.
        ``FileNotFoundError`` / ``IsADirectoryError``
            Missing ``load_state`` file, missing parent directory for
            ``save_state`` / ``closed_groups``, or ``save_state`` is a
            directory.
        :class:`~rheon.polars.OrderNotGuaranteedWarning`
            Warning when the upstream query has a step that may reorder rows.

        During execution, data-value errors (null clock, negative weight, step
        back, cap overrun, or write ``OSError``) arrive wrapped in Polars'
        ``ComputeError`` on py-polars 1.x and directly on 2.0.

        .. rubric:: Examples

        This code reads ``lf`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            fitted = lf.rheon.fit_predict([spec], save_state="fit.state").collect()
            # Every field as a column of its own, coef as one column per coefficient.
            flat = lf.rheon.fit_predict([spec]).rheon.unnest([spec]).collect()
            print(fitted.columns[-1], flat.select("^coef_.*$").columns)

        .. code-block:: text

            ridge ['coef_y_intercept', 'coef_y_x0', 'coef_y_x1']

        .. rubric:: See also

        - :meth:`DataFrameRheonNamespace.fit_predict`, for an in-memory frame.
        - :meth:`~rheon.polars.ModelBank.fit_predict_batches`, to keep the
          bank across chunks.
        - :meth:`predict`, to serve without learning.
        - :meth:`unnest`, to unpack output fields into plain columns.
        - :func:`rheon.polars.fit_predict`, the typed function equivalent.

        .. rubric:: Notes

        The query is pure: each execution starts from the same initial state
        and produces identical output and ``save_state`` bytes. To make daily
        reruns idempotent, name each state file after the day learned and pass
        the previous day's state as ``load_state``.

        Polars pushes downstream filters, column projections, and ``head(n)``
        into the bank source without altering what rows the bank learns
        (filter after the bank rather than before so Parquet readers stay
        streaming; use weight ``0`` to predict without learning). For wide
        output columns written with ``sink_parquet()``, call
        :meth:`unnest` first because Polars encodes wide nested output columns
        several times more slowly in Parquet than flat columns (while
        ``sink_ipc()`` writes nested output columns at roughly the same speed
        as flat columns).
        """
        return _fit_predict_lazy(
            self._lf,
            specs,
            load_state,
            save_state,
            chunk_size,
            closed_groups,
            threads,
            max_total_bytes,
        )

    @_renamed_keywords
    def predict(
        self,
        bank: ModelBank | State,
        *,
        chunk_size: int | None = None,
        threads: int | None = None,
    ) -> pl.LazyFrame:
        """Serve predictions over a query from a live or saved bank without learning.

        Use this method to serve streaming queries (such as
        ``pl.scan_parquet``) without mutating model state. For an in-memory
        frame use :meth:`DataFrameRheonNamespace.predict`; to predict and
        learn use :meth:`fit_predict`.

        .. rubric:: Parameters

        ``bank``
            Live :class:`~rheon.polars.ModelBank` (read without mutation on
            each run) or path to a saved state file (loaded once at query
            build time).
        ``chunk_size``
            Rows served per chunk. Default ``None`` uses ``100,000``; ``coef``
            is emitted on each group's last non-skipped row per chunk.
        ``threads``
            Worker thread count (:class:`~rheon.polars.ModelBank`). Default
            ``None`` uses the bank's own threads or shared bank threads for a
            state file.

        .. rubric:: Returns

        ``LazyFrame`` with each spec's output column appended, matching
        :meth:`~rheon.polars.ModelBank.predict` (target columns optional).

        .. rubric:: Raises

        At build time: ``FileNotFoundError``, ``ValueError`` (invalid state
        file, ``bank=None``, invalid ``chunk_size`` or ``threads``),
        :class:`~rheon.ColumnNotFoundError`, :class:`~rheon.WrongTypeError`,
        ``TypeError``, and :class:`~rheon.polars.OrderNotGuaranteedWarning`.
        During execution: runtime value refusals wrapped in ``ComputeError``
        on py-polars 1.x or raised directly on 2.0.

        .. rubric:: Examples

        This code reads ``lf`` and ``later`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit(lf)                              # learn df's 400 rows
            bank.save("trained.state")
            scored = later.rheon.predict("trained.state").collect()   # the next 400, unlearned
            print(scored["ridge"].struct.field("pred_y").count(), bank.rows_fed)

        .. code-block:: text

            400 400

        .. rubric:: See also

        - :meth:`~rheon.polars.ModelBank.predict`, for exact field behavior.
        - :meth:`fit_predict`, to learn after predicting.
        - :func:`rheon.polars.predict`, the typed function equivalent.
        """
        return _predict_lazy(self._lf, bank, chunk_size, threads)

    def unnest(
        self, specs: Specs | ModelBank | State, *, separator: str | None = None
    ) -> pl.LazyFrame:
        """Expand each spec's output column in a query into flat columns.

        Use this method after :meth:`fit_predict` or on Parquet output from
        the ``rheon`` command line to unpack struct fields and expand ``coef``,
        ``support_coef``, and ``se_coef*`` list fields into named columns. For
        an in-memory frame use :meth:`DataFrameRheonNamespace.unnest`; to read
        one field without expanding, use ``pl.col("ridge").struct.field("pred_y")``.

        .. rubric:: Parameters

        ``specs``
            Spec dicts, a :class:`~rheon.polars.ModelBank`, or a saved state
            path naming the output columns to expand. Other columns remain
            untouched.
        ``separator``
            Optional string inserted as ``{spec}{separator}{field}`` (for
            example ``separator="."`` yields ``ridge.pred_y``). Required when
            multiple specs share field names such as ``weight_sum``. Default
            ``None`` uses bare field names.

        .. rubric:: Returns

        ``LazyFrame`` with each named output column replaced by its scalar
        fields and expanded coefficient/standard-error columns
        (:func:`rheon.spec.coef_fields`).

        .. rubric:: Raises

        ``ValueError``
            Missing or non-struct output column, missing expected fields,
            duplicate or invalid specs, or unreadable state file.
        ``TypeError``
            ``specs`` is not spec dicts, a bank, or a path.
        ``FileNotFoundError``
            State file path does not exist.
        ``polars.exceptions.DuplicateError``
            Multiple expanded columns collide without ``separator``.

        .. rubric:: Examples

        This code reads ``lf`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            betas = (
                lf.rheon.fit_predict([spec])
                .rheon.unnest([spec], separator=".")
                .select("t", "^ridge.coef_.*$")
                .collect()
            )
            print(betas.columns)

        .. code-block:: text

            ['t', 'ridge.coef_y_intercept', 'ridge.coef_y_x0', 'ridge.coef_y_x1']

        .. rubric:: See also

        - :func:`rheon.spec.coef_fields`, for expanded coefficient names.
        - :func:`rheon.spec.output_fields`, for raw output field names.
        - :func:`rheon.polars.unnest`, the typed function equivalent.
        """
        return _unnest_lazy(self._lf, specs, separator)

    def with_windows(
        self,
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
    ) -> pl.LazyFrame:
        """Append streaming window-operator columns to a query.

        Method form of :func:`rheon.polars.stream.with_windows` for chaining
        window operators directly before :meth:`fit_predict`. For an in-memory
        frame use :meth:`DataFrameRheonNamespace.with_windows`.

        .. rubric:: Parameters

        ``*exprs``, ``**named``, and keyword options
            Forwarded identically to :func:`rheon.polars.stream.with_windows`
            with this query as the input frame.

        .. rubric:: Returns

        ``LazyFrame`` with one column appended per window expression.

        .. rubric:: Raises

        All exceptions raised by :func:`rheon.polars.stream.with_windows`.

        .. rubric:: Examples

        This code reads ``trades.parquet`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            fitted = (
                pl.scan_parquet("trades.parquet")
                .rheon.with_windows(
                    mid_5s=rp.ops.ewm_mean("mid", half_life="5s", window_size="1m"),
                    clock="ts", gap_cap="5m", group="symbol",
                )
                .collect()
            )
            print(fitted.columns[-1], fitted.height)

        .. code-block:: text

            mid_5s 3000

        .. rubric:: See also

        - :func:`rheon.polars.stream.with_windows`, for full parameter
          documentation and refusals.
        - :mod:`rheon.polars.ops`, for available window operators.
        """
        from rheon.polars.stream import with_windows

        return with_windows(
            self._lf,
            *exprs,
            clock=clock,
            gap_cap=gap_cap,
            restart_after_step_back=restart_after_step_back,
            on_step_back=on_step_back,
            session=session,
            session_gap=session_gap,
            group=group,
            like=like,
            group_close=group_close,
            group_idle=group_idle,
            group_close_on=group_close_on,
            chunk_size=chunk_size,
            load_state=load_state,
            save_state=save_state,
            max_total_bytes=max_total_bytes,
            **named,
        )


@pl.api.register_dataframe_namespace("rheon")
class DataFrameRheonNamespace:
    """In-memory ``.rheon`` methods attached to Polars ``DataFrame`` objects."""

    def __init__(self, df: pl.DataFrame) -> None:
        self._df = df

    def fit_predict(
        self,
        specs: Specs | None = None,
        *,
        load_state: State | ModelBank | None = None,
        save_state: State | None = None,
        closed_groups: State | None = None,
        chunk_size: int | None = None,
        threads: int | None = None,
        max_total_bytes: float | None = None,
    ) -> pl.DataFrame:
        """Fit a one-shot model bank over an in-memory frame and append its output columns.

        Use this method for quick in-memory fits when you do not need to keep
        the live bank afterward (pass ``save_state`` to persist it). To feed
        more chunks later, instantiate :class:`~rheon.polars.ModelBank`; for
        streaming queries, use :meth:`LazyFrameRheonNamespace.fit_predict`.

        .. rubric:: Parameters

        ``specs``
            Specs for a bank starting with nothing learned, or omitted to
            resume from ``load_state``.
        ``load_state``
            Saved state path or live :class:`~rheon.polars.ModelBank` (copied
            so the caller's bank stays unchanged).
        ``save_state``
            Optional path to save final state before the bank is dropped.
        ``closed_groups``
            Optional path to write closed-group rows before saving state.
        ``chunk_size``
            Optional chunk size for slicing the frame. Default ``None`` feeds
            the frame as one chunk.
        ``threads``
            Worker thread count (:class:`~rheon.polars.ModelBank`).
        ``max_total_bytes``
            Total byte cap (:class:`~rheon.polars.ModelBank`).

        .. rubric:: Returns

        ``DataFrame`` with one output column appended per spec, matching
        :meth:`~rheon.polars.ModelBank.fit_predict`.

        .. rubric:: Raises

        All exceptions raised by :class:`~rheon.polars.ModelBank`,
        :meth:`~rheon.polars.ModelBank.fit_predict`,
        :meth:`~rheon.polars.ModelBank.load`, and
        :meth:`~rheon.polars.ModelBank.save`, plus ``ValueError`` or
        ``FileNotFoundError`` for invalid ``chunk_size``, ``closed_groups``,
        or missing output directories checked upfront.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            out = df.rheon.fit_predict([spec], save_state="ridge.state")
            print(out["ridge"].struct.field("pred_y").count(), "of", out.height, "rows predicted")

        .. code-block:: text

            392 of 400 rows predicted

        .. rubric:: See also

        - :meth:`LazyFrameRheonNamespace.fit_predict`, for streaming queries.
        - :meth:`~rheon.polars.ModelBank.fit_predict`, to retain the bank.
        - :func:`rheon.polars.fit_predict`, the typed function equivalent.
        """
        chunk_size = _check_chunk_size(chunk_size, "df.rheon.fit_predict")
        save_path = _save_path(save_state, "df.rheon.fit_predict")
        bank = _bank(specs, load_state, "df.rheon.fit_predict", threads, max_total_bytes)()
        closed_path = _closed_path(closed_groups, bank.specs, "df.rheon.fit_predict")
        if closed_path is not None:
            _check_closed_format(
                closed_path, bank.closed_groups(drop=False).clear(), "df.rheon.fit_predict"
            )
        out = _in_chunks(self._df, chunk_size, bank._fit_predict_from)
        try:
            if closed_path is not None:
                # One drain, and its empty frame the schema: two calls were
                # right only by the order Python evaluates arguments in (C4).
                drained = bank.closed_groups()
                _write_closed(closed_path, [drained], drained.clear())
        finally:
            # Saved even when the sidecar fails, as the plan form saves it.
            if save_path is not None:
                bank.save(save_path)
        return out

    def predict(
        self,
        bank: ModelBank | State,
        *,
        chunk_size: int | None = None,
        threads: int | None = None,
    ) -> pl.DataFrame:
        """Serve predictions over an in-memory frame without learning.

        Use this method to serve an in-memory frame from a live
        :class:`~rheon.polars.ModelBank` or saved state file without mutating
        state. For a lazy query use :meth:`LazyFrameRheonNamespace.predict`.

        .. rubric:: Parameters

        ``bank``
            Live :class:`~rheon.polars.ModelBank` or saved state path.
        ``chunk_size``
            Optional chunk size. Default ``None`` predicts the frame whole.
        ``threads``
            Worker thread count (:meth:`LazyFrameRheonNamespace.predict`).

        .. rubric:: Returns

        ``DataFrame`` with one output column appended per spec, matching
        :meth:`~rheon.polars.ModelBank.predict`.

        .. rubric:: Raises

        All exceptions raised by :meth:`~rheon.polars.ModelBank.load` and
        :meth:`~rheon.polars.ModelBank.predict`, plus ``TypeError`` /
        :class:`~rheon.WrongTypeError` or ``ValueError`` for invalid ``bank``
        or ``chunk_size``.

        .. rubric:: Examples

        This code reads ``df`` and ``today`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            bank = rp.ModelBank([spec])
            bank.fit(df)                                  # learn df's 400 rows
            scored = today.rheon.predict(bank)           # the next 400, unlearned
            print(scored["ridge"].struct.field("pred_y").count(), bank.rows_fed)

        .. code-block:: text

            400 400

        .. rubric:: See also

        - :meth:`LazyFrameRheonNamespace.predict`, for streaming queries.
        - :func:`rheon.polars.predict`, the typed function equivalent.
        """
        chunk_size = _check_chunk_size(chunk_size, "df.rheon.predict")
        threads = _check_threads(threads)
        if not isinstance(bank, ModelBank):
            bank = ModelBank.load(os.fspath(bank), threads=threads)
        elif threads is not None:
            # Scored as a copy on that pool: the caller's bank keeps its own.
            bank = ModelBank.load_bytes(bank.save_bytes(), threads=threads)
        return _in_chunks(self._df, chunk_size, bank._predict_from)

    def unnest(
        self, specs: Specs | ModelBank | State, *, separator: str | None = None
    ) -> pl.DataFrame:
        """Expand each spec's output column in an in-memory frame into flat columns.

        Eager counterpart of :meth:`LazyFrameRheonNamespace.unnest`.

        .. rubric:: Parameters

        ``specs``, ``separator``
            Same arguments as :meth:`LazyFrameRheonNamespace.unnest`.

        .. rubric:: Returns

        ``DataFrame`` with each named output column replaced by its scalar
        fields and expanded coefficient/standard-error columns.

        .. rubric:: Raises

        All exceptions raised by :meth:`LazyFrameRheonNamespace.unnest`.

        .. rubric:: Examples

        This code reads ``df`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
            flat = df.rheon.fit_predict([spec]).rheon.unnest([spec])
            print(flat.select("^coef_.*$").columns)

        .. code-block:: text

            ['coef_y_intercept', 'coef_y_x0', 'coef_y_x1']

        .. rubric:: See also

        - :func:`rheon.spec.coef_fields`, for expanded coefficient names.
        - :func:`rheon.polars.unnest`, the typed function equivalent.
        """
        return self._df.select(
            _unnest_exprs(self._df.schema, _specs_of(specs, "unnest"), separator)
        )

    def with_windows(
        self,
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
    ) -> pl.DataFrame:
        """Append window-operator columns to an in-memory frame.

        Eager counterpart of :meth:`LazyFrameRheonNamespace.with_windows` and
        method form of :func:`rheon.polars.stream.with_windows`.

        .. rubric:: Parameters

        ``*exprs``, ``**named``, and keyword options
            Forwarded identically to :func:`rheon.polars.stream.with_windows`
            with this frame as the input.

        .. rubric:: Returns

        ``DataFrame`` with one column appended per window expression.

        .. rubric:: Raises

        All exceptions raised by :func:`rheon.polars.stream.with_windows`.

        .. rubric:: Examples

        This code reads ``trades`` from `Example data
        <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

        .. code-block:: python

            out = trades.rheon.with_windows(
                mid_5s=rp.ops.ewm_mean("mid", half_life="5s", window_size="1m"),
                clock="ts", gap_cap="5m", group="symbol",
            )
            print(out.columns[-1], out.height)

        .. code-block:: text

            mid_5s 3000

        .. rubric:: See also

        - :func:`rheon.polars.stream.with_windows`, for full parameter
          documentation and refusals.
        """
        from rheon.polars.stream import with_windows

        return with_windows(
            self._df,
            *exprs,
            clock=clock,
            gap_cap=gap_cap,
            restart_after_step_back=restart_after_step_back,
            on_step_back=on_step_back,
            session=session,
            session_gap=session_gap,
            group=group,
            like=like,
            group_close=group_close,
            group_idle=group_idle,
            group_close_on=group_close_on,
            chunk_size=chunk_size,
            load_state=load_state,
            save_state=save_state,
            max_total_bytes=max_total_bytes,
            **named,
        )


@overload
def fit_predict(
    frame: pl.LazyFrame,
    specs: Specs | None = None,
    *,
    load_state: State | ModelBank | None = None,
    save_state: State | None = None,
    closed_groups: State | None = None,
    chunk_size: int | None = None,
    threads: int | None = None,
    max_total_bytes: float | None = None,
) -> pl.LazyFrame: ...


@overload
def fit_predict(
    frame: pl.DataFrame,
    specs: Specs | None = None,
    *,
    load_state: State | ModelBank | None = None,
    save_state: State | None = None,
    closed_groups: State | None = None,
    chunk_size: int | None = None,
    threads: int | None = None,
    max_total_bytes: float | None = None,
) -> pl.DataFrame: ...


@_renamed_keywords
def fit_predict(
    frame: pl.LazyFrame | pl.DataFrame,
    specs: Specs | None = None,
    *,
    load_state: State | ModelBank | None = None,
    save_state: State | None = None,
    closed_groups: State | None = None,
    chunk_size: int | None = None,
    threads: int | None = None,
    max_total_bytes: float | None = None,
) -> pl.LazyFrame | pl.DataFrame:
    """Append each spec's output column to a query or frame while learning rows.

    Typed function equivalent of ``frame.rheon.fit_predict(...)`` for static
    type checkers, dispatching to
    :meth:`~rheon.polars._frame.LazyFrameRheonNamespace.fit_predict` or
    :meth:`~rheon.polars._frame.DataFrameRheonNamespace.fit_predict`.

    .. rubric:: Parameters

    ``frame``
        Input ``LazyFrame`` or ``DataFrame``.
    ``specs``
        Specs for a bank starting with nothing learned, or omitted when
        ``load_state`` is given.
    ``load_state``
        Saved state path or live :class:`~rheon.polars.ModelBank` (copied).
    ``save_state``
        Optional path to save final state.
    ``closed_groups``
        Optional path to write closed-group rows.
    ``chunk_size``
        Rows per chunk.
    ``threads``
        Worker thread count (:class:`~rheon.polars.ModelBank`).
    ``max_total_bytes``
        Total byte cap (:class:`~rheon.polars.ModelBank`).

    .. rubric:: Returns

    ``LazyFrame`` for a query input or ``DataFrame`` for a frame input, with
    one output column appended per spec.

    .. rubric:: Raises

    ``TypeError``
        ``frame`` is neither a ``LazyFrame`` nor a ``DataFrame``.

    All other exceptions raised by the corresponding namespace method.

    .. rubric:: Examples

    This code reads ``lf`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        out = rp.fit_predict(lf, [spec])     # a LazyFrame to a type checker too
        print(out.collect()["ridge"].struct.field("pred_y").count())

    .. code-block:: text

        392

    .. rubric:: See also

    - :meth:`~rheon.polars._frame.LazyFrameRheonNamespace.fit_predict`, for
      detailed query semantics.
    - :meth:`~rheon.polars._frame.DataFrameRheonNamespace.fit_predict`, for
      in-memory frame semantics.
    """
    if isinstance(frame, pl.LazyFrame):
        return _fit_predict_lazy(
            frame,
            specs,
            load_state,
            save_state,
            chunk_size,
            closed_groups,
            threads,
            max_total_bytes,
        )
    _check_frame(frame, "fit_predict")
    return DataFrameRheonNamespace(frame).fit_predict(
        specs,
        load_state=load_state,
        save_state=save_state,
        closed_groups=closed_groups,
        chunk_size=chunk_size,
        threads=threads,
        max_total_bytes=max_total_bytes,
    )


@overload
def predict(
    frame: pl.LazyFrame,
    bank: ModelBank | State,
    *,
    chunk_size: int | None = None,
    threads: int | None = None,
) -> pl.LazyFrame: ...


@overload
def predict(
    frame: pl.DataFrame,
    bank: ModelBank | State,
    *,
    chunk_size: int | None = None,
    threads: int | None = None,
) -> pl.DataFrame: ...


@_renamed_keywords
def predict(
    frame: pl.LazyFrame | pl.DataFrame,
    bank: ModelBank | State,
    *,
    chunk_size: int | None = None,
    threads: int | None = None,
) -> pl.LazyFrame | pl.DataFrame:
    """Serve predictions over a query or frame from a bank without learning.

    Typed function equivalent of ``frame.rheon.predict(...)`` for static type
    checkers, dispatching to
    :meth:`~rheon.polars._frame.LazyFrameRheonNamespace.predict` or
    :meth:`~rheon.polars._frame.DataFrameRheonNamespace.predict`.

    .. rubric:: Parameters

    ``frame``
        Input ``LazyFrame`` or ``DataFrame``.
    ``bank``
        Live :class:`~rheon.polars.ModelBank` or saved state path.
    ``chunk_size``
        Rows served per chunk.
    ``threads``
        Worker thread count (:class:`~rheon.polars.ModelBank`).

    .. rubric:: Returns

    ``LazyFrame`` for a query input or ``DataFrame`` for a frame input, with
    one output column appended per spec.

    .. rubric:: Raises

    ``TypeError``
        ``frame`` is neither a ``LazyFrame`` nor a ``DataFrame``.

    All other exceptions raised by the corresponding namespace method.

    .. rubric:: Examples

    This code reads ``df`` and ``today`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        bank = rp.ModelBank([spec])
        bank.fit(df)
        scored = rp.predict(today, bank)     # a DataFrame to a type checker too
        print(scored["ridge"].struct.field("pred_y").count())

    .. code-block:: text

        400

    .. rubric:: See also

    - :meth:`~rheon.polars._frame.LazyFrameRheonNamespace.predict`, for
      detailed query serving options.
    - :meth:`~rheon.polars.ModelBank.predict`, for field behavior under
      serving.
    """
    if isinstance(frame, pl.LazyFrame):
        return _predict_lazy(frame, bank, chunk_size, threads)
    _check_frame(frame, "predict")
    return DataFrameRheonNamespace(frame).predict(bank, chunk_size=chunk_size, threads=threads)


@overload
def unnest(
    frame: pl.LazyFrame, specs: Specs | ModelBank | State, *, separator: str | None = None
) -> pl.LazyFrame: ...


@overload
def unnest(
    frame: pl.DataFrame, specs: Specs | ModelBank | State, *, separator: str | None = None
) -> pl.DataFrame: ...


def unnest(
    frame: pl.LazyFrame | pl.DataFrame,
    specs: Specs | ModelBank | State,
    *,
    separator: str | None = None,
) -> pl.LazyFrame | pl.DataFrame:
    """Expand each spec's output column in a query or frame into flat columns.

    Typed function equivalent of ``frame.rheon.unnest(...)`` for static type
    checkers, dispatching to
    :meth:`~rheon.polars._frame.LazyFrameRheonNamespace.unnest` or
    :meth:`~rheon.polars._frame.DataFrameRheonNamespace.unnest`.

    .. rubric:: Parameters

    ``frame``
        Input ``LazyFrame`` or ``DataFrame``.
    ``specs``
        Spec dicts, :class:`~rheon.polars.ModelBank`, or saved state path.
    ``separator``
        Optional prefix separator ``{spec}{separator}{field}``.

    .. rubric:: Returns

    ``LazyFrame`` for a query input or ``DataFrame`` for a frame input, with
    each output column expanded into scalar and named coefficient columns.

    .. rubric:: Raises

    ``TypeError``
        ``frame`` is neither a ``LazyFrame`` nor a ``DataFrame``.

    All other exceptions raised by the corresponding namespace method.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        flat = rp.unnest(df.rheon.fit_predict([spec]), [spec], separator=".")
        print(flat.select("^ridge.coef_.*$").columns)

    .. code-block:: text

        ['ridge.coef_y_intercept', 'ridge.coef_y_x0', 'ridge.coef_y_x1']

    .. rubric:: See also

    - :meth:`~rheon.polars._frame.LazyFrameRheonNamespace.unnest`, for full
      column-expansion rules.
    - :func:`rheon.spec.coef_fields`, for expanded coefficient names.
    """
    if isinstance(frame, pl.LazyFrame):
        return _unnest_lazy(frame, specs, separator)
    _check_frame(frame, "unnest")
    return DataFrameRheonNamespace(frame).unnest(specs, separator=separator)


def _check_frame(frame: object, what: str) -> None:
    if not isinstance(frame, pl.DataFrame):
        who = f"rp.{what}"
        msg = (
            f"{who}: it takes a Polars DataFrame or LazyFrame, but it was given an object of "
            f"type {type(frame).__name__}. Pass a DataFrame or a LazyFrame."
        )
        raise TypeError(msg)
