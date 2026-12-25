"""Formulas: a Polars expression over the window operators, kept as this
library's own compact tree.

An operator such as :func:`~rheon.polars.ops.ewm_mean` returns a genuine
``pl.Expr``: a column reference whose name carries the operator's compact
JSON after ``@po:``. So it composes with ``pl.col``, ``pl.lit``, numbers,
``when/then`` and the element-wise functions on either side of a Polars
operator. At build time :func:`to_tree` reads the expression's own tree
(``expr.meta.serialize(format="json")``, under the caller's Polars). It
walks seven node kinds -- ``Column``, ``Literal``, ``BinaryExpr``,
``Function`` (log, exp, abs, sqrt, pow, clip, fill_null, is_null,
is_not_null, negate), ``Ternary``, ``Cast`` and ``Alias`` -- into nested
lists, with the operators inlined as nodes of their own:

.. code-block:: python

    ["-", ["rewm_mean", ["col", "mid"], {"half_life": "10s", "window_size": "1m"}], ["col", "mid"]]

Polars' own serialized expression form is unstable across Polars versions,
which is why only these seven node kinds are read here into rheon's own
compact list tree, and the Rust side rebuilds the formula through Polars'
public builders. That compact list tree is the library's stable serialized
form across spec dicts, TOML configs, and saved states. A node outside the
seven -- ``shift``,
``cum_sum``, a rolling window, ``over``, an aggregation -- would depend on
the chunking, where one chunk or a thousand must give the same numbers, and
is refused by name. :func:`from_tree`
rebuilds the expression in Python, for a round trip.
"""

from __future__ import annotations

import json
import math
import numbers
import re
from datetime import timedelta
from typing import Any, NoReturn

import polars as pl

from rheon._duration import _INFINITY, duration_text
from rheon._errors import RefusedValueError, WrongTypeError
from rheon._rheon import parse_duration

#: The prefix of the column an operator stands in as.
# The @po: spelling is kept: it is part of the serialized formula, so a rename
# would break formulas saved by 1.x.
PREFIX = "@po:"

#: The window operators, and the row operators, computed a row at a time
#: from the group's previous rows: the steps, then the last three.
OPERATORS = (
    "ewm_mean",
    "rewm_mean",
    "ewm_sum",
    "rewm_sum",
    "ewm_rate",
    "rewm_rate",
    "ewm_var",
    "ewm_std",
    "ewm_quantile",
    "rewm_quantile",
    "ewm_moments",
    "rolling_max",
    "rolling_min",
    "rrolling_max",
    "rrolling_min",
    "rolling_quantile",
    "rrolling_quantile",
    "rolling_rank",
    "rrolling_rank",
    "increment",
    "cross_mean",
    "cross_std",
    "cross_rank",
    "cross_quantile",
    "cross_ref",
    "cross_min",
    "cross_max",
    "ewm_profile",
    "tick_sign",
    "run_length",
    "clock_lag",
    "clock_drift",
    "clock_step",
    "stl",
    "mstl",
)

#: The column the unknown of :func:`~rheon.polars.ops.invert` stands in as
#: while its function is read: an operator's prefix and the leaf's list.
UNKNOWN_COLUMN = PREFIX + '["unknown"]'

#: The column :func:`~rheon.polars.ops.norm_cdf` pairs its argument with in
#: a struct, so an invert's reader knows the node and Polars, which has no
#: such column, refuses the expression anywhere else.
NORM_CDF_COLUMN = PREFIX + '["norm_cdf"]'

#: The name :func:`~rheon.polars.ops.norm_cdf` gives its argument in the
#: struct.
NORM_CDF_ARG = PREFIX + "arg"


def norm_cdf_node(x: Any) -> pl.Expr:
    """The standard normal CDF of ``x`` as an invert's part writes it."""
    if isinstance(x, str):
        x = pl.col(x)
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        x = pl.lit(float(x))
    if not isinstance(x, pl.Expr):
        raise TypeError(
            f"rp.ops.norm_cdf: x must be a pl.Expr, a column name or a number, but it is of type "
            f"{type(x).__name__}. Give it an expression of the row or of rp.ops.unknown()."
        )
    return pl.struct(x.alias(NORM_CDF_ARG), pl.col(NORM_CDF_COLUMN))


#: An invert's node: its head, its four parts and its parameters.
INVERT_ARITY = 6

#: The cross-group operators: a statistic over every group's row at one
#: stamp of the clock, with no kernel of their own.
CROSS = (
    "cross_mean",
    "cross_std",
    "cross_rank",
    "cross_quantile",
    "cross_ref",
    "cross_min",
    "cross_max",
)

#: The operators that read the row before, not a window: their input is a
#: formula of the row, and a window operator's input may read them.
STEPS = ("increment", "tick_sign")

#: The row operators: no window, each read off its group's previous rows.
ROW_OPERATORS = ("increment", "tick_sign", "run_length", "clock_lag", "clock_drift", "clock_step")

#: What a clock step reads of its time's steps.
STEP_STATS = ("mean", "var", "std", "zeros", "backs")

#: The row operators that read two times, an arrival (their input) and an
#: event (a parameter).
CLOCKS = ("clock_lag", "clock_drift")

#: The operators that take ``bias``: a variance's own (task 212).
VARIANCES = ("ewm_var", "ewm_std")

#: The operators that take ``quantile``, the level (task 272 (d)).
QUANTILES = ("ewm_quantile", "rewm_quantile")

#: The words a moments operator's ``kind`` takes (task 554).
MOMENT_KINDS = ("central", "raw", "standardized", "cumulant")

#: The highest order with an unbiased form.
MAX_UNBIASED_ORDER = 4

#: The extrema (task 561): no ``half_life``, and a ``since`` event.
EXTREMA = ("rolling_max", "rolling_min", "rrolling_max", "rrolling_min")

#: Exact windowed quantiles and ranks: no ``half_life``, bounded state.
EXACT_QUANTILES = ("rolling_quantile", "rrolling_quantile")
EXACT_RANKS = ("rolling_rank", "rrolling_rank")
EXACT_ORDER = EXACT_QUANTILES + EXACT_RANKS

#: Rolling rank tie rules: Polars' ``rolling_rank_by`` deterministic methods.
ROLLING_RANK_METHODS = ("average", "min", "max", "dense")

_BINARY = {
    "Plus": "+",
    "Minus": "-",
    "Multiply": "*",
    "TrueDivide": "/",
    "Eq": "==",
    "NotEq": "!=",
    "Lt": "<",
    "LtEq": "<=",
    "Gt": ">",
    "GtEq": ">=",
    "And": "&",
    "Or": "|",
    "LogicalAnd": "&",
    "LogicalOr": "|",
}

_UNARY = {"Negate": "neg", "Abs": "abs", "Exp": "exp"}

_DTYPES = {
    "Float64": pl.Float64,
    "Float32": pl.Float32,
    "Int64": pl.Int64,
    "Int32": pl.Int32,
    "Int16": pl.Int16,
    "Int8": pl.Int8,
    "UInt64": pl.UInt64,
    "UInt32": pl.UInt32,
    "UInt16": pl.UInt16,
    "UInt8": pl.UInt8,
    "Boolean": pl.Boolean,
    "String": pl.String,
    # A date or a time-of-day literal serializes as its integer under the
    # dtype's name, and is carried through a cast to it: read as the bare
    # integer, its text and its arithmetic were not Polars' (review
    # 2026-10-05, YB1).
    "Date": pl.Date,
    "Time": pl.Time,
}


#: What a formula reads around the operators, in the words a reader looks
#: for, each with the nodes of the compact tree it stands for. The refusal
#: message lists these words, and a test holds their nodes to the ones
#: :func:`from_tree` rebuilds and to the Rust reader's list, and their words
#: to the table in the windows guide, so the message cannot leave out a node
#: that is accepted.
ACCEPTED: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("columns", ("col",)),
    ("literals", ("lit",)),
    ("arithmetic", ("+", "-", "*", "/")),
    ("negation", ("neg",)),
    ("comparisons", ("==", "!=", "<", "<=", ">", ">=")),
    ("& and |", ("&", "|")),
    ("log", ("log",)),
    ("exp", ("exp",)),
    ("abs", ("abs",)),
    ("sqrt", ("sqrt",)),
    ("pow", ("**",)),
    ("clip", ("clip",)),
    ("fill_null", ("fill_null",)),
    ("is_null", ("is_null",)),
    ("is_not_null", ("is_not_null",)),
    ("is_nan", ("is_nan",)),
    ("not", ("not",)),
    ("when/then/otherwise", ("when",)),
    ("cast", ("cast",)),
    ("alias", ("alias",)),
)


def accepted_text() -> str:
    """The words of :data:`ACCEPTED` as one English list."""
    words = [word for word, _ in ACCEPTED]
    return ", ".join(words[:-1]) + " and " + words[-1]


class FormulaError(ValueError):
    """An expression a formula cannot carry: a node that is not element-wise,
    a literal with no JSON form, a cast to a dtype not read."""


def _refuse(who: str, kind: str, detail: str = "", *, other_rows: bool = False) -> FormulaError:
    """The refusal of a node a formula cannot carry, named by ``kind`` (and
    ``detail``, which follows it in the sentence). ``other_rows`` gives the
    reason of a node that reads other rows; any other node is refused as one
    the formula does not read."""
    if other_rows:
        why = (
            "The formula is computed a chunk at a time, so a part that reads other rows, such "
            "as a shift, a cumulative or rolling function or an aggregation, would read only its "
            "chunk's rows."
        )
    else:
        why = (
            "It reads a short list of element-wise nodes, each rebuilt from Polars' serialized "
            "form, which changes between Polars versions, so each node read is one maintained."
        )
    return FormulaError(
        f"{who}: a formula over window operators reads each row alone, but its expression (a "
        f'column computation, such as pl.col("x") + 1) holds {kind}{detail}, which it cannot '
        f"read. {why} Build the formula from "
        f"{accepted_text()} around the operators, and compute anything else as a column first."
    )


#: Polars' functions that read other rows than the row's own, as the reader
#: names them (prefixes end in ``_``).
_OTHER_ROWS = (
    "shift",
    "diff",
    "pct_change",
    "rank",
    "sort",
    "reverse",
    "interpolate",
    "unique",
    "mode",
    "head",
    "tail",
    "slice",
    "gather",
    "explode",
    "implode",
    "top_k",
    "bottom_k",
    "forward_fill",
    "backward_fill",
    "fill_null_with_strategy",
    "peak_max",
    "peak_min",
    "rle",
    "rle_id",
    "cum_",
    "rolling",
    "ewm_",
    "arg_",
)


def _refuse_method(who: str, method: str) -> NoReturn:
    """Refuse a method, with the reason that is its own."""
    rows = any(method == m or (m.endswith("_") and method.startswith(m)) for m in _OTHER_ROWS)
    rows = rows or method.startswith("rolling")
    raise _refuse(who, f"the method {method}", other_rows=rows)


#: What a refused cast is told: the types a formula casts to.
_CASTS = (
    " (a formula casts only to Int8, Int16, Int32, Int64, UInt8, UInt16, UInt32, UInt64, "
    "Float32, Float64, Boolean, String, Date or Time)"
)

#: Polars' serialized names of the binary operators a formula refuses, as
#: the reader writes them.
_REFUSED_OPERATORS = {
    "FloorDivide": "//",
    "Modulus": "%",
    "Xor": "^",
    "EqValidity": "eq_missing",
    "NotEqValidity": "ne_missing",
}

#: Polars' serialized names of the expressions that read other rows, as the
#: reader writes them.
_REFUSED_KINDS = {
    "Agg": "an aggregation",
    "Over": "the method over",
    "Window": "the method over",
    "Len": "pl.len()",
    "Selector": "pl.all() or another selector",
    "Wildcard": "pl.all()",
    "RollingExpr": "a rolling function",
    "RollingExprBy": "a rolling function",
}


def _refuse_kind(who: str, kind: str) -> NoReturn:
    """Refuse a node of :data:`_REFUSED_KINDS`: a selector expands to
    columns, every other one reads other rows."""
    rows = kind not in ("Selector", "Wildcard")
    raise _refuse(who, _REFUSED_KINDS[kind], other_rows=rows)


#: Function families Polars serializes under one name, the method in the
#: detail: ``.sin()`` is ``{"Trigonometry": "Sin"}``.
_FAMILIES = ("Boolean", "Pow", "Trigonometry", "StringExpr", "TemporalExpr")


def _method(name: str) -> str:
    """A serialized function's name as the method the reader called: Polars
    serializes ``.cum_sum()`` as ``CumSum``."""
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()
    # Polars' own methods spell the inverse functions as one word: arcsin.
    return re.sub(r"^arc_", "arc", snake)


def _reserved(who: str, column: str) -> FormulaError:
    """The refusal of a column whose name an operator's own column takes."""
    return FormulaError(
        f"{who}: the column {column!r} has a name starting with {PREFIX!r}, which is kept for "
        f"the window operators' own columns. Rename the column."
    )


def _literal(v: Any, who: str) -> tuple[Any, str | None]:
    """The JSON value of a serialized literal and, for a typed one
    (``pl.lit(x, dtype=...)``, or a numpy scalar), its dtype's name; or a
    refusal."""
    if v == "Null":
        return None, None
    if isinstance(v, dict) and len(v) == 1:
        ((kind, inner),) = v.items()
        if kind in ("Dyn", "Scalar") and isinstance(inner, dict) and len(inner) == 1:
            ((dtype, value),) = inner.items()
            if dtype == "Null":
                return None, None
            if (
                kind == "Scalar"
                and dtype.startswith(("Int", "UInt", "Float", "Decimal"))
                and dtype not in _DTYPES
            ):
                # A typed literal of a dtype no cast reads (Int128, UInt128,
                # Float16, a decimal) would lose its type, and with it
                # Polars' arithmetic, if carried bare.
                raise _refuse(
                    who,
                    f"a literal of type {dtype}",
                    " (a formula carries a literal of a type it casts to"
                    + _CASTS.removeprefix(" (a formula casts only to").removesuffix(")")
                    + ")",
                )
            if value is None:
                # Polars serializes inf and nan alike, as a null value under
                # the float's type, so a formula cannot carry either; a clip
                # with one bound has a form of its own (task 159, F4).
                raise _refuse(
                    who,
                    "a literal that is inf or nan",
                    " (for a clip with one bound, leave the other out)",
                )
            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and not -(2**63) <= value < 2**64
            ):
                raise _refuse(
                    who,
                    f"the integer literal {value}",
                    " (an integer literal must fit in Int64 or UInt64)",
                )
            if isinstance(value, (bool, int, float, str)):
                # A typed numeric literal keeps its type through a cast, so
                # its dtype and last bits are Polars' own (task 159, F3), and
                # so does a date's or a time's integer (YB1). A string or a
                # boolean is `Scalar` untyped too, and has one type to be.
                numeric = dtype in _DTYPES and dtype not in ("String", "Boolean")
                typed = dtype if kind == "Scalar" and numeric else None
                return value, typed
    if isinstance(v, dict) and len(v) == 1:
        ((kind, inner),) = v.items()
        if kind in ("Dyn", "Scalar") and isinstance(inner, dict) and len(inner) == 1:
            ((dtype, _),) = inner.items()
            if dtype.startswith(("Datetime", "Duration")):
                raise _refuse(
                    who,
                    f"a {dtype.split('(')[0].lower()} literal (a datetime or timedelta)",
                    " (compare against a date, or compute the comparison as a column first)",
                )
    raise _refuse(who, "a literal of a type a formula does not carry, such as a list or bytes")


def _walk(node: Any, who: str, unknown: bool = False) -> Any:
    if isinstance(node, str) and node in _REFUSED_KINDS:
        _refuse_kind(who, node)
    if not isinstance(node, dict) or len(node) != 1:
        raise _refuse(who, "a part of the expression it does not recognize")
    ((kind, body),) = node.items()
    if kind == "Column":
        if body == UNKNOWN_COLUMN:
            if unknown:
                return ["unknown"]
            raise FormulaError(
                f"{who}: an expression holds rp.ops.unknown() outside the function f of "
                f"rp.ops.invert. The unknown stands only in the function an invert solves. Write "
                f"the target and the bracket, and every other formula, without it."
            )
        if isinstance(body, str) and body.startswith(PREFIX):
            reserved = _reserved(who, body)
            try:
                op = json.loads(body[len(PREFIX) :])
            except json.JSONDecodeError:
                raise reserved from None
            # Only an operator's own node is one: a list headed by an
            # operator, with its input and, but for a step, its
            # parameters. A short list raised a bare IndexError where the tree
            # is walked, and a number was refused as holding no operator
            # (review round 4, PD3).
            # An invert's node: its four parts and its parameters, checked
            # where rp.ops.invert wrote it and again where the run reads it.
            if isinstance(op, list) and len(op) == INVERT_ARITY and op[0] == "invert":
                return op
            if not (isinstance(op, list) and len(op) in (2, 3) and op[0] in OPERATORS):
                raise reserved
            return op
        return ["col", body]
    if kind == "Literal":
        value, typed = _literal(body, who)
        # A null literal is `["lit"]`: TOML has no null (review R2, P3).
        node = ["lit"] if value is None else ["lit", value]
        return ["cast", node, typed] if typed else node
    if kind == "BinaryExpr":
        op = body.get("op")
        if op not in _BINARY:
            raise _refuse(who, f"the operator {_REFUSED_OPERATORS.get(op, _method(str(op)))}")
        return [_BINARY[op], _walk(body["left"], who, unknown), _walk(body["right"], who, unknown)]
    if kind == "Ternary":
        return [
            "when",
            _walk(body["predicate"], who, unknown),
            _walk(body["truthy"], who, unknown),
            _walk(body["falsy"], who, unknown),
        ]
    if kind == "Cast":
        dtype = body.get("dtype")
        name = dtype.get("Literal") if isinstance(dtype, dict) else dtype
        if isinstance(name, dict) and len(name) == 1:
            # A dtype with parameters -- Datetime, Duration, Decimal, List,
            # Categorical, Enum, Struct -- is a mapping under its name, which
            # the lookup below could not hash (review 2026-10-05, YB2).
            raise _refuse(who, f"a cast to {json.dumps(next(iter(name)))}", _CASTS)
        if not isinstance(name, str) or name not in _DTYPES:
            raise _refuse(
                who,
                f"a cast to {json.dumps(name if isinstance(name, str) else dtype)[:60]}",
                _CASTS,
            )
        # Strict, Polars' default, unless the cast says otherwise; a wrapping
        # cast (`wrap_numerical=True`) has no form here.
        options = body.get("options", "Strict")
        if options == "Strict":
            return ["cast", _walk(body["expr"], who, unknown), name]
        if options == "NonStrict":
            return ["cast", _walk(body["expr"], who, unknown), name, "non_strict"]
        raise _refuse(who, f"a cast with options {json.dumps(options)}")
    if kind == "Alias":
        expr, name = body
        return ["alias", _walk(expr, who, unknown), name]
    if kind == "Function":
        fn = body.get("function")
        inputs = body.get("input", [])
        if fn == "AsStruct" and len(inputs) == 2 and inputs[1] == {"Column": NORM_CDF_COLUMN}:
            if not unknown:
                raise FormulaError(
                    f"{who}: an expression holds rp.ops.norm_cdf outside the function f of "
                    f"rp.ops.invert, the one place it is read. Compute a normal CDF elsewhere "
                    f"as a column first."
                )
            arg = inputs[0]
            if isinstance(arg, dict) and "Alias" in arg and arg["Alias"][1] == NORM_CDF_ARG:
                arg = arg["Alias"][0]
            return ["norm_cdf", _walk(arg, who, unknown)]
        args = [_walk(a, who, unknown) for a in inputs]
        if isinstance(fn, str):
            if fn in _REFUSED_KINDS:
                _refuse_kind(who, fn)
            if fn in _UNARY and len(args) == 1:
                return [_UNARY[fn], args[0]]
            if fn == "Log" and len(args) == 2:
                return ["log", args[0], args[1]]
            if fn == "FillNull" and len(args) == 2:
                return ["fill_null", args[0], args[1]]
            _refuse_method(who, _method(fn))
        if isinstance(fn, dict) and len(fn) == 1:
            ((name, detail),) = fn.items()
            if name == "Pow" and detail == "Generic" and len(args) == 2:
                return ["**", args[0], args[1]]
            if name == "Pow" and detail == "Sqrt" and len(args) == 1:
                return ["sqrt", args[0]]
            if name == "Boolean" and detail in ("IsNull", "IsNotNull") and len(args) == 1:
                return ["is_null" if detail == "IsNull" else "is_not_null", args[0]]
            if name == "Boolean" and detail == "IsNan" and len(args) == 1:
                return ["is_nan", args[0]]
            if name == "Boolean" and detail == "Not" and len(args) == 1:
                return ["not", args[0]]
            if name == "Clip" and isinstance(detail, dict):
                rest = args[1:]
                lo = rest.pop(0) if detail.get("has_min") else ["lit"]
                hi = rest.pop(0) if detail.get("has_max") else ["lit"]
                return ["clip", args[0], lo, hi]
            for part in (name, detail):
                if isinstance(part, str) and part in _REFUSED_KINDS:
                    _refuse_kind(who, part)
            shown = name
            if name in _FAMILIES and isinstance(detail, str):
                shown = detail
            elif name in _FAMILIES and isinstance(detail, dict) and detail:
                shown = str(next(iter(detail)))
            _refuse_method(who, _method(shown))
        if isinstance(fn, dict) and fn:
            _refuse_method(who, _method(str(next(iter(fn)))))
        raise _refuse(who, "a function it does not recognize")
    if kind in _REFUSED_KINDS:
        _refuse_kind(who, kind)
    raise _refuse(who, "a part of the expression it does not recognize")


def to_tree(expr: pl.Expr, who: str = "window formula", *, unknown: bool = False) -> list[Any]:
    """The compact tree of ``expr``, the operators inlined; under
    ``unknown``, the stand-in of an invert's unknown read as its leaf.

    Raises :class:`FormulaError` for an expression a formula cannot carry,
    naming ``who``, the call the expression was given to.
    """
    return _walk(json.loads(expr.meta.serialize(format="json")), who, unknown)


def operators(tree: Any) -> list[list[Any]]:
    """Every operator node in ``tree``, outermost first."""
    out: list[list[Any]] = []

    def walk(node: Any) -> None:
        if not isinstance(node, list) or not node:
            return
        head = node[0]
        if head in OPERATORS:
            out.append(node)
            walk(node[1])
            if len(node) > 2 and isinstance(node[2], dict):
                for key in ("weight", "where", "event"):
                    if key in node[2]:
                        walk(node[2][key])
        elif head not in ("col", "lit"):
            for arg in node[1:]:
                walk(arg)

    walk(tree)
    return out


#: The operators that look ahead: a formula with one is a target of the
#: row's future (docs/PLAN.md task 104).
FORWARD = (
    "rewm_mean",
    "rewm_sum",
    "rewm_rate",
    "rewm_quantile",
    "rrolling_max",
    "rrolling_min",
    "rrolling_quantile",
    "rrolling_rank",
)


def columns(tree: Any) -> list[str]:
    """Every column ``tree`` reads, in first-seen order."""
    out: list[str] = []

    def walk(node: Any) -> None:
        if not isinstance(node, list) or not node:
            return
        head = node[0]
        if head == "col":
            if node[1] not in out:
                out.append(node[1])
        elif head == "lit":
            return
        elif head in OPERATORS:
            walk(node[1])
            if len(node) > 2 and isinstance(node[2], dict):
                for key in ("weight", "where", "since", "event"):
                    if key in node[2]:
                        walk(node[2][key])
                if node[2].get("neighbors") is not None and node[2]["neighbors"] not in out:
                    out.append(node[2]["neighbors"])
        else:
            for arg in node[1:]:
                walk(arg)

    walk(tree)
    return out


def looks_ahead(tree: Any) -> bool:
    """Whether ``tree`` holds an operator over the rows after each row."""
    return any(op[0] in FORWARD for op in operators(tree))


def compact(node: Any) -> str:
    """One operator node as the text its column carries: compact JSON with
    sorted keys, so one operator asked for twice is one column."""
    return json.dumps(node, separators=(",", ":"), sort_keys=True)


def operator_column(node: list[Any]) -> pl.Expr:
    """The column an operator stands in as."""
    return pl.col(PREFIX + compact(node))


def from_tree(tree: Any) -> pl.Expr:
    """The expression a tree stands for, rebuilt with Polars' builders; an
    operator comes back as its column."""
    if not isinstance(tree, list) or not tree or not isinstance(tree[0], str):
        raise FormulaError(
            f"from_tree: a formula node is a list headed by its kind, but it is {tree!r}. "
            f"Give it a tree that to_tree wrote."
        )
    head, args = tree[0], tree[1:]
    if head in OPERATORS or head == "invert":
        return operator_column(tree)
    if head == "unknown":
        return pl.col(UNKNOWN_COLUMN)
    if head == "col":
        return pl.col(args[0])
    if head == "lit":
        return pl.lit(args[0]) if args else pl.lit(None)
    if head == "clip":
        # A missing bound is the null literal `["lit"]` (or a bare null in
        # a tree written before TOML could not carry one).
        lo = None if args[1] in (None, ["lit"]) else from_tree(args[1])
        hi = None if args[2] in (None, ["lit"]) else from_tree(args[2])
        return from_tree(args[0]).clip(lo, hi)
    e = [from_tree(a) for a in args if isinstance(a, list)]
    match head:
        case "+":
            return e[0] + e[1]
        case "-":
            return e[0] - e[1]
        case "*":
            return e[0] * e[1]
        case "/":
            return e[0] / e[1]
        case "**":
            return e[0] ** e[1]
        case "==":
            return e[0] == e[1]
        case "!=":
            return e[0] != e[1]
        case "<":
            return e[0] < e[1]
        case "<=":
            return e[0] <= e[1]
        case ">":
            return e[0] > e[1]
        case ">=":
            return e[0] >= e[1]
        case "&":
            return e[0] & e[1]
        case "|":
            return e[0] | e[1]
        case "neg":
            return -e[0]
        case "abs":
            return e[0].abs()
        case "exp":
            return e[0].exp()
        case "sqrt":
            return e[0].sqrt()
        case "is_null":
            return e[0].is_null()
        case "is_not_null":
            return e[0].is_not_null()
        case "is_nan":
            return e[0].is_nan()
        case "not":
            return e[0].not_()
        case "log":
            return e[0].log(args[1][1]) if args[1][0] == "lit" else e[0].log() / e[1].log()
        case "fill_null":
            return e[0].fill_null(e[1])
        case "when":
            return pl.when(e[0]).then(e[1]).otherwise(e[2])
        case "cast":
            return from_tree(args[0]).cast(_DTYPES[args[1]], strict=len(args) < 3)
        case "alias":
            return from_tree(args[0]).alias(args[1])
    raise FormulaError(
        f"from_tree: the formula node {head!r} is not one it reads. Give it a tree that to_tree "
        f"wrote."
    )


def _input_tree(who: str, value: Any) -> list[Any]:
    if isinstance(value, str):
        if value.startswith(PREFIX):
            raise _reserved(who, value)
        return ["col", value]
    if isinstance(value, pl.Expr):
        tree = to_tree(value, who)
        if any(op[0] not in ROW_OPERATORS for op in operators(tree)):
            raise ValueError(
                f"{who}: the input holds another window operator, but an operator's input may "
                f"hold only columns and Polars expressions of the same row (a column "
                f'computation, such as pl.col("x") + 1) and the row operators (rp.ops.increment, '
                f"tick_sign, run_length, clock_lag, clock_drift, clock_step). To apply an "
                f"operator to another's output, add the inner one as a column with "
                f"rp.stream.with_windows first, and pass that column."
            )
        return tree
    raise TypeError(
        f"{who}: the input must be a column name or a pl.Expr, but it is of type "
        f'{type(value).__name__}. Pass a column name or an expression, such as pl.col("x").'
    )


def _span(who: str, key: str, value: Any, *, inf_ok: bool) -> float | str:
    if isinstance(value, bool) or not isinstance(value, (numbers.Real, str, timedelta, pl.Expr)):
        raise TypeError(
            f"{who}: {key} must be a number or a duration, but it is of type "
            f"{type(value).__name__}. "
            f'Give {key} a number of clock units, or a duration such as "5m".'
        )
    # A word is checked as the number it names, and a duration as its length,
    # here, as a number is: "nan", "-inf", "reset", an infinite window and a
    # duration at or below 0 passed, and were refused only when the plan was
    # built, under a serde path (review round 4, PD9).
    if isinstance(value, str):
        word = value.strip().lower()
        if word == "reset":
            # `session_gap`'s word, which the clock parameters' words admit.
            raise ValueError(
                f"{who}: {key} must be a number or a duration, but it is {value!r}. "
                f'Give {key} a number of clock units, or a duration such as "5m".'
            )
        if word == "nan" or word in _INFINITY:
            _number(who, key, math.nan if word == "nan" else _INFINITY[word], value, inf_ok=inf_ok)
            return value.strip()
    if isinstance(value, numbers.Real):
        return _number(who, key, float(value), value, inf_ok=inf_ok)
    text = duration_text(value, who, key)
    if parse_duration(text) <= 0:
        raise ValueError(
            f"{who}: {key} must be above 0, but it is {text}. Give {key} a positive duration."
        )
    return text


def _number(who: str, key: str, x: float, shown: Any, *, inf_ok: bool) -> float | str:
    """A clock parameter given as the number ``x`` (``shown`` as written):
    above 0, and finite unless ``inf_ok``; an infinity is ``"inf"``."""
    above = "above 0" if inf_ok else "finite and above 0"
    inf = ", or inf for no decay" if inf_ok else ""
    if math.isnan(x):
        raise ValueError(
            f"{who}: {key} must be {above}, but it is NaN. Give {key} a positive number of "
            f"clock units, or a duration{inf}."
        )
    if math.isinf(x):
        if not inf_ok or x < 0:
            raise ValueError(
                f"{who}: {key} must be {above}, but it is {shown}. Give {key} a positive "
                f"number of clock units, or a duration{inf}."
            )
        return "inf"
    if x <= 0:
        raise ValueError(
            f"{who}: {key} must be {above}, but it is {shown}. Give {key} a positive number of "
            f"clock units, or a duration{inf}."
        )
    return x


#: The most rows ``min_samples`` can ask for: the windows core counts them
#: in a ``u32``.
MAX_MIN_SAMPLES = 2**32 - 1

#: The most an operator's ``max_state_bytes`` may be written as: the width
#: of the Rust side's count. What bounds it is the run's
#: ``max_total_bytes`` (1 GiB where it is not set, ``inf`` for no bound),
#: checked when the run starts: no group may hold more than every group
#: together.
MAX_STATE_BYTES = 2**64 - 1


def _ties(who: str, ties: Any, params: dict[str, Any]) -> None:
    """Check ``ties`` and write it into ``params`` where it is not the
    default: a node of the default keeps its text, so its column's name and
    a saved state's bytes do not move."""
    if ties not in ("instant", "prefix"):
        raise ValueError(
            f'{who}: ties must be "instant" or "prefix", but it is {ties!r}. Set ties to '
            f'"instant" to read every row of a row\'s own stamp, or to "prefix" to read only '
            f"the rows of the stamp up to the row."
        )
    if ties == "prefix":
        params["ties"] = "prefix"


#: Sentinel for omitted optional keyword parameters in :func:`operator`.
_UNSET: Any = object()


def operator(
    name: str,
    input: Any,
    *,
    half_life: Any = None,
    window_size: Any = None,
    closed: str = "right",
    ties: Any = "instant",
    min_samples: int = 1,
    partial: str | None = None,
    bias: Any = None,
    adjust: Any = None,
    quantile: Any = None,
    center: Any = _UNSET,
    weight: Any = None,
    since: Any = None,
    max_state_bytes: Any = None,
    method: Any = "average",
    descending: Any = False,
    interpolation: Any = None,
    neighbors: Any = None,
    where: Any = None,
    carry: Any = False,
    max_age: Any = None,
    who: str | None = None,
) -> pl.Expr:
    """The expression of operator ``name`` over ``input`` with these
    parameters, checked here so a wrong value names its parameter; ``bias``
    a variance's alone, ``quantile`` a quantile's. ``who`` is the call a
    message names, ``rp.ops.<name>`` unless given: a window looking ahead is
    ``ewm_*(reverse=True)`` to the caller and ``rewm_*`` in the tree."""
    who = who or f"rp.ops.{name}"
    tree = _input_tree(who, input)
    if name in STEPS:
        inner = [op[0] for op in operators(tree) if op[0] not in STEPS]
        if inner:
            raise ValueError(
                f"{who}: the input holds the row operator {inner[0]}, but a step's input may "
                f"hold only columns, Polars expressions of the same row and another step. Add "
                f"the inner operator as a column with rp.stream.with_windows first, and pass "
                f"that column."
            )
        return operator_column([name, tree])
    if name in CROSS:
        return _cross(
            name,
            tree,
            who,
            closed=closed,
            bias=bias,
            weight=weight,
            max_state_bytes=max_state_bytes,
            quantile=quantile,
            method=method,
            descending=descending,
            interpolation=interpolation,
            neighbors=neighbors,
            where=where,
            carry=carry,
            max_age=max_age,
        )
    params: dict[str, Any] = {}
    if name in EXTREMA or name in EXACT_ORDER:
        # Extrema and exact rolling quantile/rank weigh no row, so no half_life.
        if half_life is not None:
            raise TypeError(f"{who}: half_life is given, but {name} weighs no row. Leave it out.")
    elif half_life is None:
        raise TypeError(
            f"{who}: half_life is required, but it is not given. Give half_life in clock units, "
            f"or inf for no decay."
        )
    else:
        params["half_life"] = _span(who, "half_life", half_life, inf_ok=True)
    if window_size is not None:
        params["window_size"] = _span(who, "window_size", window_size, inf_ok=False)
    elif name in EXACT_ORDER:
        raise RefusedValueError(
            f"{who}: window_size is required for {name} so state stays bounded, but it is not "
            f"given. Give window_size in clock units or as a duration."
        )
    elif name.startswith("rewm") or name.startswith("rrolling"):
        raise RefusedValueError(
            f"{who}: window_size is required when the operator looks ahead, since the rows "
            f"after a row have no end without one, but it is not given. Give window_size in "
            f"clock units."
        )
    if closed not in ("right", "left", "both", "none"):
        raise ValueError(
            f'{who}: closed must be "right", "left", "both" or "none", but it is {closed!r}. '
            f"Set closed to one of those words."
        )
    if name in EXACT_RANKS:
        allowed = ("left", "both") if name.startswith("rrolling") else ("right", "both")
        if closed not in allowed:
            names = " or ".join(f'"{c}"' for c in allowed)
            raise RefusedValueError(
                f"{who}: rolling_rank requires the row's own stamp to be inside the window, so "
                f"closed must be {names}, but it is {closed!r}. Set closed to {names}."
            )
    params["closed"] = closed
    _ties(who, ties, params)
    # Any integer Polars' `rolling_*_by` takes, a numpy one included, up to
    # the core's ceiling, named; past it the refusal came later and said "at
    # least 1" (review round 4, PD4).
    # A sum may ask for no minimum: with 0, as in Polars' `rolling_sum_by`, a
    # window with no value sums to 0.0 where every other window gives null.
    least = 0 if name in ("ewm_sum", "rewm_sum") else 1
    wrong_type = isinstance(min_samples, bool) or not isinstance(min_samples, numbers.Integral)
    if wrong_type or not least <= min_samples <= MAX_MIN_SAMPLES:
        msg = (
            f"{who}: min_samples must be an integer of at least {least} and at most "
            f"{MAX_MIN_SAMPLES}, but it is {min_samples!r}. Set min_samples to a whole number "
            f"of rows in that range."
        )
        raise WrongTypeError(msg) if wrong_type else ValueError(msg)
    params["min_samples"] = int(min_samples)
    if partial is not None:
        if partial not in ("keep", "null", "drop"):
            raise ValueError(
                f'{who}: partial must be "keep", "null" or "drop", but it is {partial!r}. '
                f"Set partial to one of those words."
            )
        if window_size is None:
            # What a window cut short gives needs a window to cut; without
            # one it was taken and did nothing (review 2026-10-05, YB5).
            raise ValueError(
                f"{who}: partial needs window_size, but window_size is not given. partial says "
                f"what a window cut short by a clock break (a step past gap_cap, or a session "
                f"change) gives, and without window_size no window is cut short. Give "
                f"window_size, or leave out partial."
            )
        params["partial"] = partial
    if name in VARIANCES:
        # A bool, as Polars' `bias` is; written always, as `closed` is, so
        # one variance asked for twice is one column.
        if not isinstance(bias, bool):
            raise TypeError(
                f"{who}: bias must be True or False, but it is of type {type(bias).__name__}. "
                f"Set bias to True or False."
            )
        params["bias"] = bias
    elif bias is not None:
        raise TypeError(
            f"{who}: bias is given, but only a variance (ewm_var, ewm_std) takes it. "
            f"Leave out bias."
        )
    if name in ("ewm_mean", "rewm_mean"):
        if adjust is not None:
            if not isinstance(adjust, bool):
                raise TypeError(
                    f"{who}: adjust must be True or None, but it is of type "
                    f"{type(adjust).__name__}. Leave adjust as None for the time-weighted mean, "
                    f"or pass adjust=True for the point-mass EW mean."
                )
            if not adjust:
                raise ValueError(
                    f"{who}: adjust must be True or None, but it is False. Leave adjust as None "
                    f"for the time-weighted mean (Polars' ewm_mean_by, which equals Polars' "
                    f"ewm_mean(adjust=False) on a unit-step clock without nulls), or set "
                    f"adjust=True for the point-mass EW mean."
                )
            params["adjust"] = True
    elif adjust is not None:
        raise TypeError(f"{who}: adjust is given, but only ewm_mean takes it. Leave out adjust.")
    if name in QUANTILES:
        # A number in (0, 1), as Polars' `quantile` takes it; NaN and the
        # ends refused by name.
        if isinstance(quantile, bool) or not isinstance(quantile, numbers.Real):
            raise TypeError(
                f"{who}: quantile must be a number, but it is of type {type(quantile).__name__}. "
                f"Set quantile to a number above 0 and below 1."
            )
        if not 0.0 < float(quantile) < 1.0:
            raise ValueError(
                f"{who}: quantile must be above 0 and below 1, but it is {quantile!r}. "
                f"Set quantile to a number above 0 and below 1, such as 0.5 for the median."
            )
        params["quantile"] = float(quantile)
        if center is not _UNSET:
            _center(who, center, params)
    elif name in EXACT_QUANTILES:
        if center is not _UNSET:
            raise TypeError(
                f"{who}: center is given, but only ewm_quantile takes it. Leave out center."
            )
        wrong = isinstance(quantile, bool) or not isinstance(quantile, numbers.Real)
        if wrong or not 0.0 <= float(quantile) <= 1.0:
            msg = (
                f"{who}: quantile must be a number from 0 to 1, but it is {quantile!r}. "
                f"Set quantile within that range, such as 0.5 for the median."
            )
            raise WrongTypeError(msg) if wrong else ValueError(msg)
        params["quantile"] = float(quantile)
        interp = "nearest" if interpolation is None else interpolation
        if interp not in INTERPOLATIONS:
            raise ValueError(
                f"{who}: interpolation must be one of "
                f"{', '.join(map(repr, INTERPOLATIONS))}, but it is {interp!r}. "
                f"Set interpolation to one of those words."
            )
        params["interpolation"] = interp
    elif quantile is not None:
        raise TypeError(
            f"{who}: quantile is given, but only ewm_quantile and rolling_quantile take it. "
            f"Leave out quantile."
        )
    elif center is not _UNSET:
        raise TypeError(
            f"{who}: center is given, but only ewm_quantile takes it. Leave out center."
        )
    if name in EXACT_RANKS:
        if method not in ROLLING_RANK_METHODS:
            raise ValueError(
                f"{who}: method must be one of {', '.join(map(repr, ROLLING_RANK_METHODS))}, "
                f"but it is {method!r}. Set method to one of those four deterministic methods."
            )
        params["method"] = method
    if since is not None:
        if name not in EXTREMA:
            raise TypeError(
                f"{who}: since is given, but only rolling_max and rolling_min take it. "
                f"Leave out since."
            )
        if name.startswith("rrolling"):
            raise RefusedValueError(
                f"{who}: since cannot be combined with reverse=True yet. A window looking ahead "
                f"would end at the next event, and whether such a window is whole or partial "
                f"has no rule yet. Leave out since, or read the rows at or before each row."
            )
        since_tree = _input_tree(f"{who} since", since)
        if operators(since_tree):
            raise ValueError(
                f"{who}: since holds an operator, but it may hold only columns and Polars "
                f'expressions of the same row, such as pl.col("new_period"). Add the operator '
                f"as a column with rp.stream.with_windows first, and pass that column."
            )
        params["since"] = since_tree
    if max_state_bytes is not None:
        if name not in EXTREMA and name not in EXACT_ORDER:
            raise TypeError(
                f"{who}: max_state_bytes is given, but only rolling_max, rolling_min, "
                f"rolling_quantile and rolling_rank take it. Leave out max_state_bytes."
            )
        wrong = isinstance(max_state_bytes, bool) or not isinstance(
            max_state_bytes, numbers.Integral
        )
        if wrong or not 0 < max_state_bytes <= MAX_STATE_BYTES:
            msg = (
                f"{who}: max_state_bytes must be an integer above 0 and at most "
                f"{MAX_STATE_BYTES}, but it is {max_state_bytes!r}. Set it to the "
                f"bytes a group's window may hold."
            )
            raise WrongTypeError(msg) if wrong else ValueError(msg)
        params["max_state_bytes"] = int(max_state_bytes)
    return operator_column([name, tree, params])


#: A cross-group operator's ``max_state_bytes`` at most, as written: the
#: width of the Rust side's count (the run's ``max_total_bytes`` bounds it).
CROSS_STATE_BYTES_CEILING = MAX_STATE_BYTES


#: A cross rank's tie rules: Polars' ``rank(method=)`` less ``"random"``.
RANK_METHODS = ("average", "min", "max", "dense", "ordinal")

#: A cross quantile's readings between two values: Polars' ``interpolation``.
INTERPOLATIONS = ("nearest", "higher", "lower", "midpoint", "linear", "equiprobable")


def _cross(
    name: str,
    tree: list[Any],
    who: str,
    *,
    closed: Any,
    bias: Any,
    weight: Any,
    max_state_bytes: Any,
    quantile: Any = None,
    method: Any = "average",
    descending: Any = False,
    interpolation: Any = None,
    neighbors: Any = None,
    where: Any = None,
    carry: Any = False,
    max_age: Any = None,
) -> pl.Expr:
    """A cross-group operator's node: its stamp (``closed``), a standard
    deviation's ``bias``, a rank's ``method`` and ``descending``, a
    quantile's level and ``interpolation``, its weight's tree, its cap, and
    a carried cross-section's ``carry`` and ``max_age`` where given, each
    default resolved."""
    if closed not in ("right", "left"):
        raise ValueError(
            f'{who}: closed must be "right" (the row\'s own stamp) or "left" (the stamp before '
            f"it), but it is {closed!r}. Set closed to one of those words."
        )
    params: dict[str, Any] = {"closed": closed}
    if name == "cross_ref":
        if where is None:
            raise TypeError(
                f"{who}: where is required: the predicate that picks the stamp's reference row, "
                f'such as pl.col("symbol") == "SPY". Give where.'
            )
        params["where"] = _input_tree(f"{who}: where", where)
    if neighbors is not None:
        if not isinstance(neighbors, str) or not neighbors:
            raise TypeError(
                f"{who}: neighbors must name a list column, but it is {neighbors!r}. Set "
                f"neighbors to the name of a column whose rows list the group keys each row "
                f"reads."
            )
        params["neighbors"] = neighbors
    if not isinstance(carry, bool):
        raise TypeError(
            f"{who}: carry must be True or False, but it is of type {type(carry).__name__}. "
            f"Set carry to True or False."
        )
    if carry:
        if neighbors is not None:
            raise ValueError(
                f"{who}: carry and neighbors are both given, but a carried cross-section reads "
                f"every group's latest row, and neighbors names the groups of the row's own "
                f"stamp. Leave out one of them."
            )
        if weight is not None and name in ("cross_rank", "cross_quantile"):
            raise ValueError(
                f"{who}: weight is given with carry=True, but a carried quantile or rank reads its "
                f"values' order alone. Remove weight, or leave out carry."
            )
        if name == "cross_rank" and method == "ordinal":
            raise ValueError(
                f'{who}: method "ordinal" is given with carry=True, but a carried cross-section '
                f"keeps each group's value, not the order its tied values came in. Set method "
                f'to "average", "min", "max" or "dense", or leave out carry.'
            )
        params["carry"] = True
    if max_age is not None:
        if not carry:
            raise ValueError(
                f"{who}: max_age is given, but carry is not True: max_age is the age at which a "
                f"value carried from an earlier stamp leaves, and without carry no value is "
                f"carried. Set carry=True, or leave out max_age."
            )
        params["max_age"] = _span(who, "max_age", max_age, inf_ok=False)
    if name == "cross_std":
        if not isinstance(bias, bool):
            raise TypeError(
                f"{who}: bias must be True or False, but it is of type {type(bias).__name__}. "
                f"Set bias to True or False."
            )
        params["bias"] = bias
    if name == "cross_rank":
        if method not in RANK_METHODS:
            raise ValueError(
                f"{who}: method must be one of {', '.join(map(repr, RANK_METHODS))}, but it is "
                f"{method!r}. Set method to one of those words."
            )
        if not isinstance(descending, bool):
            raise TypeError(
                f"{who}: descending must be True or False, but it is of type "
                f"{type(descending).__name__}. Set descending to True or False."
            )
        params["method"] = method
        params["descending"] = descending
    if name == "cross_quantile":
        wrong = isinstance(quantile, bool) or not isinstance(quantile, numbers.Real)
        if wrong or not 0.0 <= float(quantile) <= 1.0:
            msg = (
                f"{who}: quantile must be a number from 0 to 1, but it is {quantile!r}. Set "
                f"quantile within that range, such as 0.5 for the median."
            )
            raise WrongTypeError(msg) if wrong else ValueError(msg)
        params["quantile"] = float(quantile)
        if interpolation is None:
            interpolation = "nearest" if weight is None else "equiprobable"
        if interpolation not in INTERPOLATIONS:
            raise ValueError(
                f"{who}: interpolation must be one of "
                f"{', '.join(map(repr, INTERPOLATIONS))}, but it is {interpolation!r}. Set "
                f"interpolation to one of those words."
            )
        if weight is not None and interpolation != "equiprobable":
            raise ValueError(
                f"{who}: interpolation {interpolation!r} has no weighted form: with weight= the "
                f"quantile is the first value whose cumulative weight share reaches the level, "
                f'"equiprobable". Set interpolation to "equiprobable" or leave it out, or '
                f"remove weight."
            )
        params["interpolation"] = interpolation
    if weight is not None:
        params["weight"] = _input_tree(f"{who}: weight", weight)
    if max_state_bytes is not None:
        wrong = isinstance(max_state_bytes, bool) or not isinstance(
            max_state_bytes, numbers.Integral
        )
        if wrong or not 1 <= max_state_bytes <= CROSS_STATE_BYTES_CEILING:
            msg = (
                f"{who}: max_state_bytes must be a whole number from 1 to "
                f"{CROSS_STATE_BYTES_CEILING}, but it is {max_state_bytes!r}. Set it "
                f"within that range, or leave it out for 262144 (256 KB)."
            )
            raise WrongTypeError(msg) if wrong else ValueError(msg)
        params["max_state_bytes"] = int(max_state_bytes)
    return operator_column([name, tree, params])


def _lag(who: str, key: str, text: str) -> float | str | None:
    """The lag ``text`` after a leg's last ``@`` names: a number of clock
    units at least 0, or a duration; ``None`` where it is neither, so the
    whole key is a column's name."""
    word = text.strip()
    try:
        x = float(word)
    except ValueError:
        try:
            ns = parse_duration(word)
        except ValueError:
            return None
        if ns <= 0:
            raise ValueError(
                f"{who}: the leg {key!r} lags by {word}, which is not above 0. Give a lag "
                f"above 0, or name the column alone for the row itself."
            ) from None
        return word
    if not math.isfinite(x) or x < 0:
        raise ValueError(
            f"{who}: the leg {key!r} lags by {word}, but a lag is a finite number of clock "
            f"units of at least 0. Give such a number, or a duration on a temporal clock."
        )
    return x


def moments_operator(
    legs: Any,
    *,
    half_life: Any,
    kind: Any,
    bias: Any,
    window_size: Any,
    lag_tolerance: Any,
    partial: Any,
    ties: Any = "instant",
) -> pl.Expr:
    """The expression of :func:`~rheon.polars.ops.ewm_moments`: its legs
    and their lags read from the keys of ``legs``, each checked here so a
    wrong value names its leg or its parameter."""
    who = "rp.ops.ewm_moments"
    if not isinstance(legs, dict) or not legs:
        raise TypeError(
            f"{who}: legs must be a dict from each leg (a column, or a column and its lag "
            f'written "x@1") to its power, such as {{"x": 3}}, but it is {legs!r}. Give the '
            f"legs as such a dict."
        )
    trees: list[list[Any]] = []
    powers: list[int] = []
    lags: list[float | str] = []
    for key, power in legs.items():
        pair = isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], str) and key[0]
        if not pair and (not isinstance(key, str) or not key):
            raise TypeError(
                f"{who}: a leg must be a column's name as text, a column and its lag written "
                f'"x@1", or a (column, lag) pair, but it is {key!r}. Name the leg as text, or as '
                f'a pair such as ("bid@1", 0) for a column whose name holds "@".'
            )
        if isinstance(power, bool) or not isinstance(power, numbers.Integral):
            raise WrongTypeError(
                f"{who}: the leg {key!r} has the power {power!r}, but a power is a whole number "
                f"from 1. Give the leg a whole number."
            )
        if power < 1:
            raise ValueError(
                f"{who}: the leg {key!r} has the power {power}, but a power is a whole number "
                f"from 1. Give the leg a power of at least 1, or leave the leg out."
            )
        lag: float | str = 0.0
        if isinstance(key, tuple):
            # A pair names the column whole, so a name holding "@" is that
            # column, never a column and its lag.
            column = key[0]
            given = key[1]
            if isinstance(given, bool) or not isinstance(given, (numbers.Real, str)):
                raise TypeError(
                    f"{who}: the leg {key!r} has the lag {given!r}, but a lag is a number of "
                    f"clock units or a duration. Give one, or 0 for the row itself."
                )
            parsed = _lag(who, str(key), str(given))
            if parsed is None:
                raise ValueError(
                    f"{who}: the leg {key!r} has the lag {given!r}, which is neither a number "
                    f'nor a duration. Give a number of clock units, or a duration such as "5s".'
                )
            lag = parsed
        else:
            column = key
            if "@" in key:
                head, _, tail = key.rpartition("@")
                parsed = _lag(who, key, tail)
                if parsed is not None and head:
                    column, lag = head, parsed
        if column.startswith(PREFIX):
            raise _reserved(who, column)
        tree = ["col", column]
        if any(t == tree and lg == lag for t, lg in zip(trees, lags, strict=True)):
            raise ValueError(
                f"{who}: the leg {key!r} names a column and a lag that another leg names too. "
                f"Give each leg once, with its power."
            )
        trees.append(tree)
        powers.append(int(power))
        lags.append(lag)
    order = sum(powers)
    if kind not in MOMENT_KINDS:
        raise ValueError(
            f'{who}: kind must be "central", "raw", "standardized" or "cumulant", but it is '
            f"{kind!r}. Set kind to one of those words."
        )
    if kind == "cumulant" and len(trees) > 1:
        raise ValueError(
            f"{who}: a cumulant is of one leg, but legs has {len(trees)}. Ask for a central "
            f'cross-moment (kind="central") of several legs instead.'
        )
    if kind == "standardized" and order == 1:
        raise ValueError(
            f"{who}: a standardized moment of order 1 is 0 by definition. Give the legs an "
            f"order of at least 2."
        )
    if bias is None:
        bias = not (kind in ("central", "cumulant") and order == 2)
    elif not isinstance(bias, bool):
        raise TypeError(
            f"{who}: bias must be True, False or None, but it is of type "
            f"{type(bias).__name__}. Set bias to True or False, or leave it out."
        )
    if not bias and kind != "raw" and order > MAX_UNBIASED_ORDER:
        raise ValueError(
            f"{who}: bias=False asks for the unbiased form, which stops at order "
            f"{MAX_UNBIASED_ORDER}, but the legs' order is {order}. Set bias=True for this term."
        )
    if half_life is None:
        raise TypeError(
            f"{who}: half_life is required, but it is not given. Give half_life in clock units, "
            f"or inf for no decay."
        )
    params: dict[str, Any] = {"half_life": _span(who, "half_life", half_life, inf_ok=True)}
    if window_size is not None:
        params["window_size"] = _span(who, "window_size", window_size, inf_ok=False)
    elif params["half_life"] == "inf" or (
        isinstance(params["half_life"], str) and params["half_life"].lower() in _INFINITY
    ):
        raise RefusedValueError(
            f"{who}: half_life is inf and window_size is not given, so a value held from before "
            f"the first row would have no finite weight. Give window_size, or a finite half_life."
        )
    params["closed"] = "right"
    _ties(who, ties, params)
    if partial is not None:
        if partial not in ("keep", "null", "drop"):
            raise ValueError(
                f'{who}: partial must be "keep", "null" or "drop", but it is {partial!r}. '
                f"Set partial to one of those words."
            )
        if window_size is None:
            raise ValueError(
                f"{who}: partial needs window_size, but window_size is not given. partial says "
                f"what a window cut short by a clock break (a step past gap_cap, or a session "
                f"change) gives, and without window_size no window is cut short. Give "
                f"window_size, or leave out partial."
            )
        params["partial"] = partial
    params["powers"] = powers
    params["lags"] = lags
    params["kind"] = kind
    params["bias"] = bias
    if lag_tolerance is not None:
        if isinstance(lag_tolerance, numbers.Real) and not isinstance(lag_tolerance, bool):
            if not (math.isfinite(float(lag_tolerance)) and float(lag_tolerance) >= 0):
                raise ValueError(
                    f"{who}: lag_tolerance must be a finite span of at least 0, but it is "
                    f"{lag_tolerance!r}. Give how far before t - lag the row a lag pairs with "
                    f"may sit."
                )
            params["lag_tolerance"] = float(lag_tolerance)
        else:
            params["lag_tolerance"] = _span(who, "lag_tolerance", lag_tolerance, inf_ok=False)
    return operator_column(["ewm_moments", ["legs", *trees], params])


#: A profile's ``max_state_bytes`` at most, as written: the width of the
#: Rust side's count (the run's ``max_total_bytes`` bounds it).
PROFILE_STATE_BYTES_CEILING = MAX_STATE_BYTES

#: The most harmonics a profile takes.
MAX_HARMONICS = 64

#: What a profile reads of each phase.
PROFILE_STATS = ("mean", "var", "std", "quantile")


def _center(who: str, center: Any, params: dict[str, Any]) -> None:
    """A quantile sketch's ``center``, checked and written into ``params``:
    0 is the reader's default, and left out."""
    if isinstance(center, str):
        if center != "first":
            raise ValueError(
                f'{who}: center must be a finite number or "first", but it is '
                f"{center!r}. Set center to 0.0, a finite number near the series "
                f'level, or "first".'
            )
        params["center"] = "first"
        return
    if isinstance(center, bool) or not isinstance(center, numbers.Real):
        raise TypeError(
            f'{who}: center must be a finite number or "first", but it is of type '
            f"{type(center).__name__}. Set center to 0.0, a finite number near the "
            f'series level, or "first".'
        )
    c = float(center)
    if not math.isfinite(c):
        raise ValueError(
            f'{who}: center must be finite or "first", but it is {center!r}. '
            f"Set center to 0.0, a finite number near the series level, or "
            f'"first".'
        )
    if c != 0.0:
        params["center"] = c


def profile(
    input: Any,
    *,
    period: Any,
    half_life: Any,
    bins: Any = None,
    harmonics: Any = None,
    stat: Any = "mean",
    quantile: Any = None,
    center: Any = None,
    window_size: Any = None,
    closed: Any = "right",
    ties: Any = "instant",
    offset: Any = None,
    weight: Any = None,
    min_samples: Any = 1,
    bias: Any = None,
    max_state_bytes: Any = None,
    who: str = "rp.ops.ewm_profile",
) -> pl.Expr:
    """The expression of an ``ewm_profile`` node, each parameter checked
    here by name, written with the keys the native reader reads."""
    tree = _input_tree(who, input)
    if half_life is None:
        raise TypeError(
            f"{who}: half_life is required, but it is not given. Give half_life in clock units, "
            f"or inf for no decay."
        )
    if period is None:
        raise TypeError(
            f'{who}: period is required, but it is not given. Give period, such as "1d" for the '
            f"time of day."
        )
    params: dict[str, Any] = {
        "half_life": _span(who, "half_life", half_life, inf_ok=True),
        "period": _span(who, "period", period, inf_ok=False),
    }
    if offset is not None:
        params["offset"] = _offset(who, offset)
    if window_size is not None:
        params["window_size"] = _span(who, "window_size", window_size, inf_ok=False)
    if closed not in ("right", "left", "both", "none"):
        raise ValueError(
            f'{who}: closed must be "right", "left", "both" or "none", but it is {closed!r}. '
            f"Set closed to one of those words."
        )
    params["closed"] = closed
    _ties(who, ties, params)
    if (bins is None) == (harmonics is None):
        raise TypeError(
            f"{who}: give bins or harmonics, one of them: how many equal phases the period "
            f"is cut into, or how many Fourier terms fit it, but "
            + ("both are given." if bins is not None else "neither is given.")
            + " Set one, such as bins=24 for the hours of a day."
        )
    if bins is not None:
        wrong = isinstance(bins, bool) or not isinstance(bins, numbers.Integral)
        if wrong or not 1 <= bins <= 2**32 - 1:
            msg = (
                f"{who}: bins must be a whole number from 1 to {2**32 - 1}, but it is "
                f"{bins!r}. Set bins to the number of phases of the period, such as 24 "
                f"for the hours of a day."
            )
            raise WrongTypeError(msg) if wrong else ValueError(msg)
        params["bins"] = int(bins)
    else:
        wrong = isinstance(harmonics, bool) or not isinstance(harmonics, numbers.Integral)
        if wrong or not 1 <= harmonics <= MAX_HARMONICS:
            msg = (
                f"{who}: harmonics must be a whole number from 1 to {MAX_HARMONICS}, but it is "
                f"{harmonics!r}. Set harmonics to the Fourier terms the profile takes, such as "
                f"3 for the daily shape of an hourly series."
            )
            raise WrongTypeError(msg) if wrong else ValueError(msg)
        if stat == "quantile":
            raise ValueError(
                f'{who}: harmonics takes stat "mean", "var" or "std": a quantile has no '
                f"one-pass Fourier fit. Give bins for a quantile."
            )
        params["harmonics"] = int(harmonics)
    if stat not in PROFILE_STATS:
        raise ValueError(
            f'{who}: stat must be "mean", "var", "std" or "quantile", but it is {stat!r}. Set '
            f"stat to one of those words."
        )
    params["stat"] = stat
    if stat == "quantile":
        if isinstance(quantile, bool) or not isinstance(quantile, numbers.Real):
            raise TypeError(
                f'{who}: quantile must be a number, as stat="quantile" needs one, but it is of '
                f"type {type(quantile).__name__}. Set quantile to a number above 0 and below 1."
            )
        if not 0.0 < float(quantile) < 1.0:
            raise ValueError(
                f"{who}: quantile must be above 0 and below 1, but it is {quantile!r}. Set "
                f"quantile within that range, such as 0.5 for the median."
            )
        params["quantile"] = float(quantile)
        if center is not None:
            _center(who, center, params)
    elif quantile is not None:
        raise TypeError(
            f'{who}: quantile is given, but only stat="quantile" takes it. Leave out quantile.'
        )
    elif center is not None:
        raise TypeError(
            f'{who}: center is given, but only stat="quantile" takes it. Leave out center.'
        )
    if stat in ("var", "std"):
        if bias is None:
            bias = False
        if not isinstance(bias, bool):
            raise TypeError(
                f"{who}: bias must be True or False, but it is of type {type(bias).__name__}. "
                f"Set bias to True or False."
            )
        params["bias"] = bias
    elif bias is not None:
        raise TypeError(
            f'{who}: bias is given, but only stat="var" or "std" takes it. Leave out bias.'
        )
    wrong = isinstance(min_samples, bool) or not isinstance(min_samples, numbers.Integral)
    if wrong or not 1 <= min_samples <= MAX_MIN_SAMPLES:
        msg = (
            f"{who}: min_samples must be an integer of at least 1 and at most "
            f"{MAX_MIN_SAMPLES}, but it is {min_samples!r}. Set min_samples to the rows a phase "
            f"needs before it is read."
        )
        raise WrongTypeError(msg) if wrong else ValueError(msg)
    params["min_samples"] = int(min_samples)
    if weight is not None:
        params["weight"] = _input_tree(f"{who}: weight", weight)
    if max_state_bytes is not None:
        wrong = isinstance(max_state_bytes, bool) or not isinstance(
            max_state_bytes, numbers.Integral
        )
        if wrong or not 1 <= max_state_bytes <= PROFILE_STATE_BYTES_CEILING:
            msg = (
                f"{who}: max_state_bytes must be a whole number from 1 to "
                f"{PROFILE_STATE_BYTES_CEILING}, but it is {max_state_bytes!r}. Set it "
                f"within that range, or leave it out for 262144 (256 KB)."
            )
            raise WrongTypeError(msg) if wrong else ValueError(msg)
        params["max_state_bytes"] = int(max_state_bytes)
    return operator_column(["ewm_profile", tree, params])


def _whole(who: str, key: str, value: Any, least: int) -> int:
    """A whole number of an ``stl`` or ``mstl`` parameter, at least ``least``."""
    wrong = isinstance(value, bool) or not isinstance(value, numbers.Integral)
    if wrong or value < least or value > 2**32 - 1:
        msg = (
            f"{who}: {key} must be a whole number of at least {least}, but it is {value!r}. "
            f"Give {key} as such a number."
        )
        raise WrongTypeError(msg) if wrong else ValueError(msg)
    return int(value)


def seasonal_decomposition(
    input: Any,
    *,
    periods: list[int],
    windows: list[int] | None,
    iterate: Any,
    season: Any,
    component: Any,
    window_rows: Any,
    lag: Any,
    closed: Any,
    trend: Any,
    low_pass: Any,
    seasonal_deg: Any,
    trend_deg: Any,
    low_pass_deg: Any,
    seasonal_jump: Any,
    trend_jump: Any,
    low_pass_jump: Any,
    robust: Any,
    inner_iter: Any,
    outer_iter: Any,
    max_state_bytes: Any,
    mstl: bool,
    who: str,
) -> pl.Expr:
    """The expression of an ``stl`` or ``mstl`` node, each parameter checked
    here by name and written with the keys the native reader reads, each
    default resolved."""
    tree = _input_tree(who, input)
    ps = [_whole(who, "periods" if mstl else "period", p, 2) for p in periods]
    if windows is None:
        # statsmodels' defaults: 7 for STL, 7 + 4 i for MSTL's i-th shortest.
        spans = [7] if not mstl else [0] * len(ps)
        if mstl:
            for rank, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
                spans[i] = 7 + 4 * (rank + 1)
    else:
        spans = [_whole(who, "windows" if mstl else "seasonal", w, 3) for w in windows]
        if len(spans) != len(ps):
            raise ValueError(
                f"{who}: windows has {len(spans)} spans for {len(ps)} periods. Give one span a "
                f"period."
            )
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    seasons = [(ps[i], spans[i]) for i in order]
    params: dict[str, Any] = {}
    if mstl:
        params["periods"] = [p for p, _ in seasons]
        params["windows"] = [s for _, s in seasons]
        params["iterate"] = _whole(who, "iterate", iterate, 1)
    else:
        params["period"], params["seasonal"] = seasons[0]
    if trend is not None:
        params["trend"] = _whole(who, "trend", trend, 3)
    if low_pass is not None:
        params["low_pass"] = _whole(who, "low_pass", low_pass, 3)
    for key, deg in (
        ("seasonal_deg", seasonal_deg),
        ("trend_deg", trend_deg),
        ("low_pass_deg", low_pass_deg),
    ):
        if isinstance(deg, bool) or deg not in (0, 1):
            raise ValueError(
                f"{who}: {key} must be 0 or 1, but it is {deg!r}. Give 0 for a local mean or 1 "
                f"for a local line."
            )
        params[key] = int(deg)
    for key, jump in (
        ("seasonal_jump", seasonal_jump),
        ("trend_jump", trend_jump),
        ("low_pass_jump", low_pass_jump),
    ):
        params[key] = _whole(who, key, jump, 1)
    if not isinstance(robust, bool):
        raise TypeError(
            f"{who}: robust must be True or False, but it is of type {type(robust).__name__}. "
            f"Set robust to True or False."
        )
    params["robust"] = robust
    for key, value, least in (
        ("inner_iter", inner_iter, 1),
        ("outer_iter", outer_iter, 0),
        ("window_rows", window_rows, 1),
        ("lag", lag, 0),
    ):
        if value is not None:
            params[key] = _whole(who, key, value, least)
    if closed not in ("left", "right"):
        raise ValueError(
            f'{who}: closed must be "left" or "right", but it is {closed!r}. Set closed to '
            f'"left", which reads no row at or after the row\'s own, or "right".'
        )
    params["closed"] = closed
    if component not in ("seasonal", "trend", "resid"):
        raise ValueError(
            f'{who}: component must be "seasonal", "trend" or "resid", but it is '
            f"{component!r}. Set component to one of those words."
        )
    params["component"] = component
    if component == "seasonal" and mstl:
        if season is None:
            raise ValueError(
                f'{who}: component "seasonal" needs season, the period whose seasonal to read. '
                f"Give season as one of the periods."
            )
        if season not in params["periods"]:
            raise ValueError(
                f"{who}: season {season!r} is not one of the periods {params['periods']}. Give "
                f"season as one of them."
            )
        params["season"] = int(season)
    elif season is not None:
        raise TypeError(
            f'{who}: season is given, but only mstl\'s component="seasonal" takes it. Leave '
            f"out season."
        )
    if max_state_bytes is not None:
        wrong = isinstance(max_state_bytes, bool) or not isinstance(
            max_state_bytes, numbers.Integral
        )
        if wrong or not 1 <= max_state_bytes <= PROFILE_STATE_BYTES_CEILING:
            msg = (
                f"{who}: max_state_bytes must be a whole number from 1 to "
                f"{PROFILE_STATE_BYTES_CEILING}, but it is {max_state_bytes!r}. Set it "
                f"within that range, or leave it out for 262144 (256 KB)."
            )
            raise WrongTypeError(msg) if wrong else ValueError(msg)
        params["max_state_bytes"] = int(max_state_bytes)
    return operator_column(["mstl" if mstl else "stl", tree, params])


def _offset(who: str, value: Any) -> float | str:
    """A profile's offset, Polars' word for a span added to a period's
    default start: any finite span, 0 or negative included (the phase is a
    remainder, so every finite span means something), where every other
    span is above 0."""
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        if not math.isfinite(value):
            raise ValueError(
                f"{who}: offset must be finite, but it is {value!r}. Set offset to how far after "
                f'its default start the period starts, such as "9h30m".'
            )
        return float(value)
    if isinstance(value, (str, timedelta)) and not isinstance(value, bool):
        text = duration_text(value, who, "offset")
        if str(text).strip().lower() in {*_INFINITY, "nan", "reset"}:
            raise ValueError(
                f"{who}: offset must be finite, but it is {value!r}. Set offset to how far after "
                f'its default start the period starts, such as "9h30m".'
            )
        return str(text)
    raise TypeError(
        f"{who}: offset must be a number or a duration, but it is of type "
        f'{type(value).__name__}. Give it in clock units, or as a duration such as "9h30m".'
    )


def _row_input(who: str, key: str, value: Any) -> list[Any]:
    """A row operator's input: a column name, or an element-wise
    expression of the row holding no operator at all."""
    if isinstance(value, str):
        if value.startswith(PREFIX):
            raise _reserved(who, value)
        return ["col", value]
    if isinstance(value, pl.Expr):
        tree = to_tree(value, who)
        inner = operators(tree)
        if inner:
            raise ValueError(
                f"{who}: {key} holds the operator {inner[0][0]}, but it may hold only columns "
                f'and Polars expressions of the same row (a column computation, such as pl.col("x")'
                f" + 1). Add the inner operator's result as a column with one "
                f"rp.stream.with_windows call first, and pass that column to a second."
            )
        return tree
    raise TypeError(
        f"{who}: {key} must be a column name or a pl.Expr, but it is of type "
        f'{type(value).__name__}. Pass a column name or an expression, such as pl.col("x").'
    )


def row_operator(
    name: str,
    input: Any,
    *,
    abs_tol: Any = 0.0,
    event: Any = None,
    half_life: Any = None,
    stat: Any = "mean",
    bias: Any = None,
) -> pl.Expr:
    """The expression of the row operator ``name``: a run length
    over ``input`` with ``abs_tol``, a clock lag or drift of ``input``, the
    arrival time, against ``event``, or a clock step's ``stat`` of the
    steps of ``input``, decayed across ``half_life``. Checked here, so a
    wrong value names its parameter."""
    who = f"rp.ops.{name}"
    if name == "clock_step":
        return _clock_step(who, input, half_life=half_life, stat=stat, bias=bias)
    if name == "run_length":
        tree = _row_input(who, "input", input)
        if isinstance(abs_tol, bool) or not isinstance(abs_tol, numbers.Real):
            raise TypeError(
                f"{who}: abs_tol must be a number, but it is of type "
                f"{type(abs_tol).__name__}. Set abs_tol to 0 for values exactly equal, or to the "
                f"largest difference two adjacent rows of one run may have."
            )
        t = float(abs_tol)
        if not (math.isfinite(t) and t >= 0.0):
            raise ValueError(
                f"{who}: abs_tol must be finite and at least 0, but it is {abs_tol!r}. Set "
                f"abs_tol to 0 for values exactly equal, or to the largest difference two adjacent "
                f"rows of one run may have."
            )
        # A run under the default tolerance carries no parameters, so one
        # run asked for twice is one column whichever way it was written.
        return operator_column(
            ["run_length", tree] if t == 0.0 else ["run_length", tree, {"abs_tol": t}]
        )
    assert name in CLOCKS, name
    arrival = _row_input(who, "arrival", input)
    if event is None:
        raise TypeError(
            f"{who}: event is required, but it is not given. Give event as the column of each "
            f"row's event time."
        )
    happened = _row_input(who, "event", event)
    if half_life is None:
        raise TypeError(
            f"{who}: half_life is required, but it is not given. Give half_life in clock units, "
            f"or inf for no decay."
        )
    params = {"event": happened, "half_life": _span(who, "half_life", half_life, inf_ok=True)}
    return operator_column([name, arrival, params])


def _clock_step(who: str, input: Any, *, half_life: Any, stat: Any, bias: Any) -> pl.Expr:
    """A clock step's node: its time, half-life and statistic,
    and a spread's ``bias``, resolved to ``False`` where not given, as the
    native reader writes it back."""
    tree = _row_input(who, "time", input)
    if half_life is None:
        raise TypeError(
            f"{who}: half_life is required, but it is not given. Give half_life in clock units, "
            f"or inf for no decay."
        )
    if stat not in STEP_STATS:
        raise ValueError(
            f'{who}: stat must be "mean", "var", "std", "zeros" or "backs", but it is {stat!r}. '
            f"Set stat to one of those words."
        )
    params: dict[str, Any] = {
        "half_life": _span(who, "half_life", half_life, inf_ok=True),
        "stat": stat,
    }
    if stat in ("var", "std"):
        if bias is None:
            bias = False
        if not isinstance(bias, bool):
            raise TypeError(
                f"{who}: bias must be True or False, but it is of type {type(bias).__name__}. "
                f"Set bias to True or False."
            )
        params["bias"] = bias
    elif bias is not None:
        raise TypeError(
            f'{who}: bias is given, but only stat="var" or "std" takes it. Leave out bias.'
        )
    return operator_column(["clock_step", tree, params])


def holds_invert(tree: Any) -> bool:
    """Whether ``tree`` holds an invert's node anywhere."""
    if not isinstance(tree, list) or not tree:
        return False
    if tree[0] == "invert":
        return True
    if tree[0] in ("col", "lit"):
        return False
    return any(holds_invert(arg) for arg in tree[1:])


#: The nodes the solve evaluates a row at a time, in each part of an invert:
#: the leaf of the unknown, columns, numbers, arithmetic, ``**``, negation,
#: ``abs``, ``exp``, ``sqrt``, ``log`` and a cast to Float64.
INVERT_NODES = (
    "unknown",
    "col",
    "lit",
    "+",
    "-",
    "*",
    "/",
    "**",
    "log",
    "neg",
    "abs",
    "exp",
    "sqrt",
    "norm_cdf",
    "cast",
)

#: The default absolute tolerance of an invert, in the unknown's units.
INVERT_XTOL = 2e-12

#: The least relative tolerance of an invert: four machine epsilons.
INVERT_MIN_REL_TOL = 4 * 2.0**-52


def _invert_nodes(who: str, part: str, tree: Any) -> None:
    """Refuse, naming ``part``, a node of ``tree`` that the solve does not
    evaluate a row at a time."""
    if not isinstance(tree, list) or not tree:
        raise FormulaError(f"{who}: its {part} is not an expression it can read. Rewrite it.")
    head = tree[0]
    if head in OPERATORS or head == "invert":
        what = "another invert" if head == "invert" else f"the window operator {head}"
        raise FormulaError(
            f"{who}: its {part} holds {what}, but the solve evaluates its equation a row at a "
            f"time and reads the row alone. Add it as a column with rp.stream.with_windows "
            f"first, and read that column."
        )
    if head not in INVERT_NODES:
        raise FormulaError(
            f"{who}: its {part} holds {head!r}, which the solve does not evaluate. It can hold "
            f"columns, numbers, + - * /, ** (pow), negation, abs, exp, log, sqrt and "
            f"rp.ops.norm_cdf, and a cast to Float64. Compute anything else as a column first "
            f"and read that column."
        )
    if head == "lit":
        value = tree[1] if len(tree) == 2 else None
        if (
            isinstance(value, bool)
            or not isinstance(value, numbers.Real)
            or not math.isfinite(value)
        ):
            raise FormulaError(
                f"{who}: its {part} holds the literal {value!r}, but the solve reads only finite "
                f"numbers. Write the literal as a number."
            )
        return
    if head == "cast":
        if len(tree) != 3 or tree[2] != "Float64":
            raise FormulaError(
                f"{who}: its {part} holds a cast to {tree[2] if len(tree) > 2 else None!r}, but "
                f"the solve reads every value as a Float64, so it casts to Float64 alone, and "
                f"strictly. Cast to pl.Float64, or leave the cast out; for a typed number, give "
                f"a plain float."
            )
        _invert_nodes(who, part, tree[1])
        return
    if head == "col":
        return
    for arg in tree[1:]:
        _invert_nodes(who, part, arg)


def _holds_unknown(tree: Any) -> bool:
    if not isinstance(tree, list) or not tree:
        return False
    if tree[0] == "unknown":
        return True
    if tree[0] in ("col", "lit"):
        return False
    return any(_holds_unknown(arg) for arg in tree[1:])


def _invert_value(who: str, key: str, value: Any) -> list[Any]:
    """``equals``, ``lo`` or ``hi`` as a tree: a column name, a finite
    number, or an expression of the row without the unknown."""
    if isinstance(value, str):
        if value.startswith(PREFIX):
            raise _reserved(who, value)
        return ["col", value]
    if isinstance(value, bool) or not isinstance(value, (numbers.Real, pl.Expr)):
        raise TypeError(
            f"{who}: {key} must be a column name, a number or a pl.Expr of the row, but it is of "
            f'type {type(value).__name__}. Give {key} such as "price", 1.5 or pl.col("price").'
        )
    if isinstance(value, numbers.Real):
        if not math.isfinite(float(value)):
            raise ValueError(
                f"{who}: {key} must be finite, but it is {value!r}. Give {key} a finite number, "
                f"or a column that holds one on each row."
            )
        return ["lit", float(value)]
    return to_tree(value, f"{who}: {key}")


def invert_node(
    f: Any,
    equals: Any,
    lo: Any,
    hi: Any,
    *,
    increasing: Any,
    abs_tol: Any,
    rel_tol: Any,
    detail: Any,
) -> pl.Expr:
    """The expression of :func:`~rheon.polars.ops.invert`: its function read
    with the unknown as a leaf, its target and bracket as trees, its
    parameters checked here so a wrong one is named, and the node written
    with every parameter, as the native reader writes it back."""
    who = "rp.ops.invert"
    if isinstance(f, pl.Expr):
        expr = f
    elif callable(f):
        expr = f(pl.col(UNKNOWN_COLUMN))
        if not isinstance(expr, pl.Expr):
            raise TypeError(
                f"{who}: f must return a pl.Expr of the unknown, but it returns a value of type "
                f"{type(expr).__name__}. Write f with Polars' operators on its argument, and "
                f"return the expression."
            )
    else:
        raise TypeError(
            f"{who}: f must be a pl.Expr in rp.ops.unknown(), or a function of the unknown that "
            f"returns one, but it is of type {type(f).__name__}. Give the equation's left side "
            f"as such an expression."
        )
    trees = {"function": to_tree(expr, f"{who}: f", unknown=True)}
    if not _holds_unknown(trees["function"]):
        raise ValueError(
            f"{who}: f does not hold the unknown, so there is nothing to solve for. Write f in "
            f"terms of rp.ops.unknown(), or of its argument where f is a function."
        )
    for key, value in (("equals", equals), ("lo", lo), ("hi", hi)):
        trees[key] = _invert_value(who, key, value)
    for part, tree in trees.items():
        _invert_nodes(who, part, tree)
    if not any(columns(tree) for tree in trees.values()):
        raise ValueError(
            f"{who}: the equation reads no column, so it has the same root on every row. Read a "
            f"column in f, equals, lo or hi, or compute the root once."
        )
    if trees["lo"][0] == "lit" and trees["hi"][0] == "lit" and not trees["lo"][1] < trees["hi"][1]:
        raise ValueError(
            f"{who}: the bracket is [{trees['lo'][1]!r}, {trees['hi'][1]!r}], but lo must be "
            f"below hi, so it holds no interval to search. Give lo below hi."
        )
    for key, value in (("increasing", increasing), ("detail", detail)):
        if not isinstance(value, bool):
            raise TypeError(
                f"{who}: {key} must be True or False, but it is {value!r}. Set {key} to True or "
                f"False."
            )
    tol: dict[str, float] = {}
    for key, value, least in (("abs_tol", abs_tol, 0.0), ("rel_tol", rel_tol, INVERT_MIN_REL_TOL)):
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(
                f"{who}: {key} must be a number, but it is of type {type(value).__name__}. Set "
                f"{key} to a number."
            )
        x = float(value)
        ok = math.isfinite(x) and (x > least if key == "abs_tol" else x >= least)
        if not ok:
            need = "above 0" if key == "abs_tol" else f"at least {least!r} (four machine epsilons)"
            why = (
                "at 0 a bracket around a root at 0 would never narrow to it"
                if key == "abs_tol"
                else "below that a bracket around a large root cannot narrow as asked"
            )
            raise ValueError(
                f"{who}: {key} must be finite and {need}, but it is {value!r}: {why}. Set {key} "
                f"within that range."
            )
        tol[key] = x
    params = {
        "increasing": increasing,
        "abs_tol": tol["abs_tol"],
        "rel_tol": tol["rel_tol"],
        "detail": detail,
    }
    node = [
        "invert",
        trees["function"],
        trees["equals"],
        trees["lo"],
        trees["hi"],
        params,
    ]
    return operator_column(node)
