"""Spec builders: plain dicts, validated eagerly by the Rust core.

The public module is :mod:`rheon.spec`; its docstring says what a
spec is, what every model shares and what a builder raises. Here: the
checker each builder is wrapped in (:func:`_checked`, a ``TypeError`` per
keyword whose value has the wrong shape, a ``ValueError`` for a count below
0 or a non-finite value where infinity means nothing), the shared
parameters (:func:`_common`, which has the Rust side validate the finished
dict), and the JSON the two sides exchange (:func:`_json`, where
``inf`` becomes the string the Rust side reads).
"""

from __future__ import annotations

import functools
import json
import math
import numbers
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, Unpack

from rheon._duration import Duration, _Expr, _is_expr, duration_text, infinity_as_number
from rheon._kwargs import CommonKwargs
from rheon._renamed import removed_keywords, renamed_keywords
from rheon._rheon import validate_spec
from rheon._spec_given import put_given
from rheon._spec_words import (
    _INF_OK,
    _INF_REFUSED_BY_RUST,
    _SKIPPED_WHEN_ABSENT,
    _WORD_REASONS,
    _bad_word,
    _listed,
    _one_of,
    quoted,
    refusal,
    word_reason,
    words_refusal,
)

if TYPE_CHECKING:
    import polars as pl


def _who(name: Any) -> str:
    """How a refusal names a spec: ``spec "<name>"``, or, for a hand-built
    dict with no name, ``a spec with no name`` -- which read ``spec null``
    (review 2026-10-06, YA6)."""
    return "a spec with no name" if name is None else f"spec {quoted(name)}"


def _json(spec: dict[str, Any] | list[dict[str, Any]]) -> str:
    """JSON has no infinity literal, but ``half_life=inf`` is meaningful (it pins
    a coefficient), so infinities are encoded as strings the Rust side
    understands. A NaN is never meaningful in a spec and is refused here, by
    parameter name, rather than by the JSON offset serde would report. NumPy
    scalars are plain numbers here (``json`` alone refuses them).

    A raw dict may hold what a builder takes: a window expression in
    ``targets`` is a formula target, and anywhere else an expression or a
    ``timedelta`` is a duration, written as its text as the builders write it
    (review 2026-10-05, YA11: an expression under any key was read as a
    formula, so ``half_life=pl.duration(minutes=10)`` was refused as a formula
    literal that named no key)."""

    def enc(v: Any, key: str, who: Any, inner: bool = False) -> Any:
        # `key` is the parameter `v` belongs to, and `inner` whether `v` is
        # one value of it (an entry of a list, a value of a dict), not all.
        if isinstance(v, bool):
            return v
        if isinstance(v, numbers.Integral):
            return int(v)
        if isinstance(v, numbers.Real):
            v = float(v)
            if math.isnan(v):
                if inner:
                    raise ValueError(
                        f"{_who(who)}: {key} must hold numbers, but one of its values is NaN. "
                        "Replace the NaN with a number."
                    )
                raise ValueError(
                    f"{_who(who)}: {key} must be a number, but it is NaN. Set {key} to a number."
                )
            if math.isinf(v):
                return "inf" if v > 0 else "-inf"
            return v
        if isinstance(v, Mapping):
            # The spec's and its model table's keys are parameters; any
            # other dict (or read-only mapping) is one parameter's value.
            if key in ("spec", "model"):
                return {k: enc(x, k, who) for k, x in v.items()}
            return {k: enc(x, key, who, inner=True) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [enc(x, key, who, inner=True) for x in v]
        if key == "targets" and _is_expr(v):
            # A window expression in `targets`, as the builders take one
            # (review R2, P5: every surface that writes a spec dict).
            return enc(formula_target(_who(who), v), key, who)
        if isinstance(v, timedelta) or _is_expr(v):
            if key in _CLOCK_KEYS:
                return duration_text(v, _who(who), key)
            raise TypeError(
                f"{_who(who)}: {key} takes no {type(v).__name__}, since it is not measured "
                "on the clock and is not a target. Pass the value the parameter takes, such "
                "as a number, a word or a column's name."
            )
        if v is not None and not isinstance(v, str):
            # Anything else is no JSON value, and `json` refused it naming
            # neither the spec nor the key (review fable2, Y4). A set's order
            # is not fixed, and a list's is the outputs' order.
            if isinstance(v, (set, frozenset)):
                raise TypeError(
                    f"{_who(who)}: {key} takes no set, since its order is not fixed and the "
                    "order of a spec's columns is the order of its outputs. Pass a list."
                )
            raise TypeError(
                f"{_who(who)}: {key} takes no {type(v).__name__}. Pass the value the parameter "
                "takes, such as a number, a word, a column's name or a list of them."
            )
        return v

    def name(s: Any) -> Any:
        return s.get("name") if isinstance(s, dict) else None

    # A list of specs is `ModelBank`'s path: each spec names its own NaN,
    # where the message read `spec null` (review 2026-09-12, D8).
    if isinstance(spec, list):
        return json.dumps([enc(s, "spec", name(s)) for s in spec])
    return json.dumps(enc(spec, "spec", name(spec)))


def to_json(spec: dict[str, Any] | Sequence[dict[str, Any]]) -> str:
    """Serialize a spec or sequence of specs to the JSON format read by Rheon's Rust runtime.

    Use ``to_json`` when passing specs built in Python to a Rust program using
    the ``rheon-bank`` crate (``Spec::from_json`` for one spec, or
    ``Spec::list_from_json`` for a list or a single spec). This produces the
    exact JSON :class:`rheon.polars.ModelBank` passes to the native bank. To
    transfer a bank that has already learned, use
    :meth:`rheon.polars.ModelBank.save` instead because state files embed
    their specs.

    .. rubric:: Parameters

    ``spec``
        A spec dict returned by a builder in :mod:`rheon.spec`, or a list or
        tuple of spec dicts.

    .. rubric:: Returns

    JSON string containing one object for a single spec or an array for a
    sequence. Infinite floats (such as ``half_life=float("inf")``) serialize
    as the string ``"inf"`` and durations serialize as text (such as
    ``"10m"``). Standard ``json.dumps`` writes bare ``Infinity``, which
    ``rheon-bank`` also accepts.

    .. rubric:: Raises

    ``ValueError``
        Any parameter value is ``NaN``.
    ``TypeError``
        A parameter value has no JSON representation (such as a ``set``), or
        ``spec`` is neither a spec mapping nor a list or tuple of specs.

    .. rubric:: Examples

    .. code-block:: python

        import json

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x"], half_life=float("inf"))
        text = rp.spec.to_json([spec])
        print(json.loads(text)[0]["half_life"])   # infinity encoded as a string

    .. code-block:: text

        inf

    .. rubric:: See also

    - :meth:`rheon.polars.ModelBank.save` — save a fitted bank (including its
      specs) for ``Bank::load_bytes`` in Rust.
    """
    if isinstance(spec, Mapping):
        return _json(dict(spec))
    if isinstance(spec, (str, bytes, bytearray)) or not isinstance(spec, Sequence):
        # A str is a sequence of characters, a set has no order, and
        # `list()` of either wrote something that is no list of specs.
        raise TypeError(
            "rheon.spec.to_json: spec must be a spec, as a builder of rheon.spec returns it, "
            f"or a list or tuple of them, but it is a {type(spec).__name__}. Pass a spec or "
            "a list of specs."
        )
    return _json(list(spec))


def _from_json(text: str) -> Any:
    """The inverse of :func:`_json`: the ``"inf"`` strings the Rust side writes
    for infinite numeric parameters become floats again, so a loaded bank's
    ``specs`` compare equal to the dicts that built it (a ``rp.target`` table
    that names its own column comes back as the column, which is what it is).

    Only a position the parameter's annotation reads as a number is touched:
    a column may be called ``"inf"``, and so may a ``coef_prior`` column or a
    ``forecast_spans`` label, under parameters that also take numbers
    (review 2026-12-05, IMP-15 (4))."""

    return _decode(json.loads(text))


def _members(hints: Any) -> list[Any]:
    """The alternatives of a tuple of annotations, unions flattened."""
    out: list[Any] = []
    stack = list(hints)
    while stack:
        h = stack.pop()
        if typing.get_origin(h) in (types.UnionType, typing.Union):
            stack.extend(typing.get_args(h))
        else:
            out.append(h)
    return out


def _at(v: Any, hints: Any) -> Any:
    """``v`` decoded where ``hints``, the annotations of its position, read a
    number: ``"inf"`` and ``"-inf"`` become floats only where a ``float`` is
    one of the position's alternatives, so a name beside it stays a name.

    A list is read by the list-shaped alternatives (``list``, ``Sequence``,
    ``tuple``); a dict-shaped alternative also reads a list of two-entry lists,
    as a builder writes ``{label: span}`` (``forecast_spans``). A dict is read
    by the dict-shaped alternatives and the tables (``TypedDict``). A shape no
    alternative reads is decoded as a spec's table is, by its keys."""
    members = _members(hints)
    if isinstance(v, str):
        if v in ("inf", "-inf") and float in members:
            return math.inf if v == "inf" else -math.inf
        return v
    if isinstance(v, list):
        items: list[Any] = []
        positional: list[tuple[Any, ...]] = []
        pairs: list[tuple[Any, Any]] = []
        for m in members:
            origin = typing.get_origin(m)
            args = typing.get_args(m)
            if origin in (list, Sequence):
                items.append(args[0])
            elif origin is tuple:
                if len(args) == 2 and args[1] is Ellipsis:
                    items.append(args[0])
                else:
                    positional.append(args)
            elif origin in (dict, Mapping):
                pairs.append(args)
        if positional and len(v) in {len(p) for p in positional}:
            n = len(v)
            return [_at(x, tuple(p[i] for p in positional if len(p) == n)) for i, x in enumerate(v)]
        if not items and not pairs:
            return _decode(v)
        item_lists = any(typing.get_origin(m) in (list, Sequence, tuple) for m in _members(items))
        out = []
        for x in v:
            if pairs and isinstance(x, list) and len(x) == 2 and not item_lists:
                out.append(
                    [_at(x[0], tuple(k for k, _ in pairs)), _at(x[1], tuple(w for _, w in pairs))]
                )
            else:
                out.append(_at(x, tuple(items)))
        return out
    if isinstance(v, dict):
        values = [typing.get_args(m)[1] for m in members if typing.get_origin(m) in (dict, Mapping)]
        tables = [m for m in members if typing.is_typeddict(m)]
        if values:
            return {k: _at(x, tuple(values)) for k, x in v.items()}
        if tables:
            fields: dict[str, list[Any]] = {}
            for t in tables:
                for k, h in typing.get_type_hints(t).items():
                    fields.setdefault(k, []).append(h)
            return {
                k: _at(x, tuple(fields[k])) if k in fields else _decode(x) for k, x in v.items()
            }
        return _decode(v)
    return v


def _decode(v: Any) -> Any:
    """A value read by its keys alone: a dict's keys are parameters (the spec,
    its model table, a formula's arguments), each value decoded by its key's
    annotations, and nothing else moves."""
    if isinstance(v, dict):
        return {k: _at(x, _KEY_HINTS[k]) if k in _KEY_HINTS else _decode(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_decode(x) for x in v]
    return v


# The builders' annotations are the contract, and these two functions read
# them, so a wrong shape is named by parameter ("half_life must be a number or
# a list of numbers, got str '10'") before anything is serialized. Rust checks
# the same, but serde cannot name a field inside the model's tagged union.


def _matches(v: Any, hint: Any) -> bool:
    origin = typing.get_origin(hint)
    if origin in (types.UnionType, typing.Union):
        return any(_matches(v, a) for a in typing.get_args(hint))
    if origin is Literal:
        # The words a parameter takes (task 244, P-1): a str among them.
        return isinstance(v, str) and v in typing.get_args(hint)
    if hint is type(None):
        return v is None
    if origin in (list, Sequence):
        # A list or a tuple: a str is a sequence of strs too, and never what
        # a list parameter means. For `Sequence` of numbers (or nested
        # sequences of numbers), also accept array-like objects (e.g. numpy).
        (inner,) = typing.get_args(hint)
        if origin is Sequence and hasattr(v, "tolist") and hasattr(v, "ndim"):
            v = v.tolist()
        return isinstance(v, (list, tuple)) and all(_matches(x, inner) for x in v)
    if origin is tuple:
        args = typing.get_args(hint)
        if len(args) == 2 and args[1] is Ellipsis:
            return isinstance(v, tuple) and all(_matches(x, args[0]) for x in v)
        return (
            isinstance(v, tuple)
            and len(v) == len(args)
            and all(_matches(x, a) for x, a in zip(v, args, strict=True))
        )
    if origin in (dict, Mapping):
        # A `Mapping` parameter takes any mapping, a read-only one too; it
        # fell through to "not read" (review 2026-11-23, PY-3).
        key, val = typing.get_args(hint)
        return isinstance(v, dict if origin is dict else Mapping) and all(
            _matches(k, key) and _matches(x, val) for k, x in v.items()
        )
    if hint is bool:
        return isinstance(v, bool)
    if hint is float:
        return isinstance(v, numbers.Real) and not isinstance(v, bool)
    if hint is int:
        return isinstance(v, numbers.Integral) and not isinstance(v, bool)
    if hint is str:
        return isinstance(v, str)
    if hint is timedelta:
        return isinstance(v, timedelta)
    if hint is _Expr:
        # The run time's stand-in for `pl.Expr` (rheon._duration): an
        # expression exists only once Polars is imported.
        return _is_expr(v)
    if typing.is_typeddict(hint):
        # A table (`rp.target`): its keys and no other, the required ones
        # present, each value of its annotated shape (review 2026-09-26, F4:
        # a table fell through to "not read", and a wrong entry was named
        # by JSON path).
        if not isinstance(v, dict):
            return False
        # `__required_keys__` reads every key as required under
        # `from __future__ import annotations`; the annotations say which.
        hints = typing.get_type_hints(hint, include_extras=True)
        qualified = (typing.NotRequired, typing.Required)
        required = {k for k, h in hints.items() if typing.get_origin(h) is not typing.NotRequired}
        plain = {
            k: typing.get_args(h)[0] if typing.get_origin(h) in qualified else h
            for k, h in hints.items()
        }
        return (
            set(v) <= set(plain)
            and required <= set(v)
            and all(_matches(x, plain[k]) for k, x in v.items())
        )
    return True  # an annotation this does not read; the Rust side still checks


def _describe(hint: Any, plural: bool = False) -> str:
    if hint == TargetList:
        return (
            "lists of column names, rheon.target tables or formula targets"
            if plural
            else "a list of column names, rheon.target tables or formula targets"
        )
    origin = typing.get_origin(hint)
    if origin in (types.UnionType, typing.Union):
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        # A clock parameter's three duration forms read as one word.
        duration = set(typing.get_args(Duration))
        if duration <= set(args):
            args = [a for a in args if a not in duration]
            parts = [_describe(a, plural) for a in args]
            parts.insert(1, "durations" if plural else "a duration")
        else:
            parts = [_describe(a, plural) for a in args]
        return " or ".join(parts)
    if origin is Literal:
        words = _one_of(typing.get_args(hint))
        return f"strs, each one of {words}" if plural else words
    if origin in (list, Sequence):
        (inner,) = typing.get_args(hint)
        return ("lists of " if plural else "a list of ") + _describe(inner, plural=True)
    if origin is tuple:
        targs = typing.get_args(hint)
        if len(targs) == 2 and targs[1] is Ellipsis:
            return ("tuples of " if plural else "a tuple of ") + _describe(targs[0], plural=True)
        joined = ", ".join(_describe(a) for a in targs)
        return f"tuples of ({joined})" if plural else f"a ({joined}) tuple"
    if origin in (dict, Mapping):
        key, val = typing.get_args(hint)
        noun = "a dict" if origin is dict else "a mapping"
        return f"{noun} from {_describe(key, plural=True)} to {_describe(val, plural=True)}"
    nouns = {float: ("a number", "numbers"), int: ("an int", "ints")}
    nouns |= {bool: ("a bool", "bools"), str: ("a str", "strs")}
    one, many = nouns.get(hint, (str(hint), str(hint)))
    return many if plural else one


def _got(v: Any) -> str:
    r = repr(v)
    return f"{type(v).__name__} {r if len(r) <= 60 else r[:57] + '...'}"


def _takes_duration(hint: Any) -> bool:
    """Whether a parameter's annotation admits a duration: the clock
    parameters, and nothing else."""
    if hint is timedelta:
        return True
    return any(_takes_duration(a) for a in typing.get_args(hint))


def _finite(value: Any) -> bool:
    if hasattr(value, "tolist") and hasattr(value, "ndim") and not isinstance(value, (str, bytes)):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return all(_finite(x) for x in value)
    if isinstance(value, Mapping):
        return all(_finite(x) for x in value.values())
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return not math.isinf(value)
    return True


def _constraints_table(
    constraints: tuple[Sequence[Sequence[float]], Sequence[float]],
) -> dict[str, Any]:
    """Encode ``constraints=(R, r)`` as the ``{"matrix": ..., "rhs": ...}`` table."""
    mat, rhs = constraints
    if hasattr(mat, "tolist") and hasattr(mat, "ndim"):
        mat = mat.tolist()
    if hasattr(rhs, "tolist") and hasattr(rhs, "ndim"):
        rhs = rhs.tolist()
    return {
        "matrix": [[float(x) for x in row] for row in mat],
        "rhs": [float(x) for x in rhs],
    }


#: The int parameters whose Rust floor is 1, not 0 (review 2026-09-12, D8);
#: for a list of ints, each entry's floor.
_AT_LEAST_ONE = frozenset(
    {
        "lags",
        "cross_lags",
        "shards",
        "gram_threads",
        "update_every_rows",
        "split_merge_every_rows",
        "max_clusters",
        "resid_autocorr_lag",
        "ljung_box_lags",
        "n_clusters",
        "n_components",
        # A lasso of no sweeps never descends: every solve is a failure, and
        # the coefficients read like a fit (review 2026-10-05, PB7).
        "max_iter",
        # A cap of no rows is no schedule: every row is `coef_every = 0`
        # (docs/PLAN.md task 178), and in every row cap the clock form's `0`
        # is every row (task 196, U7).
        "max_rows_between_coefs",
        "max_rows_between_solves",
        "max_rows_between_snapshots",
        "max_rows_between_pcas",
        "max_rows_between_prunes",
        # rcov's: a jitter of 1 is none, and a stride of 1 every return; a
        # negative one was told ">= 0", and 0 then refused (task 278, b11).
        "jitter",
        "noise_stride",
        "iv_stride",
    }
)


#: The int parameters whose floor the Rust side refuses with its reason,
#: and the floor as this side's refusal of a negative one states it: a
#: negative one was told ">= 0", which is not the floor (task 278, b11).
#: Between 0 and the floor the Rust refusal, which gives the reason, is
#: left to speak.
_FLOOR = {
    "block_rows": ("1", "1 or more"),
    "preavg_rows": ("2 (3 under psd=False)", "2 or more (3 or more under psd=False)"),
    # 0 is the Rust side's to refuse, which says why: no component.
    "pca": ("1", "1 or more"),
    # The counts the models added since 2.0, each refused at 0 on the Rust
    # side with its reason; a negative one was told "Set it to 0 or more"
    # (review 2026-11-23, PY-13). `window_rows`' floor is the model's own
    # above 1 where it has one (`expectile`: a row per coefficient), and
    # `warm_rows`' `garch`'s by its form, which the Rust side says.
    "horizon": ("1", "1 or more"),
    "truncation": ("1", "1 or more"),
    "window_events": ("1", "1 or more"),
    "window_rows": ("1", "1 or more"),
    "distinct_precision": ("8", "8 to 16"),
    "distinct_window_rows": ("1", "1 or more"),
    "conformal_p_window_rows": ("1", "1 or more"),
    "leaf_conformal_window_rows": ("1", "1 or more"),
    "max_state_bytes": ("1", "1 or more"),
    "warm_rows": ("1", "1 or more, and to garch's least for its form"),
    "n_trees": ("1", "1 or more"),
    "height": ("1", "1 to 58, as max_state_bytes holds"),
    "tree_size": ("2", "2 or more"),
    "shingle_size": ("1", "1 or more"),
}


#: Each ``drift_options`` key's type, as the Rust side's ``DriftOptions``
#: reads it: a key outside it is the Rust side's to name, with the keys it
#: takes. Unchecked, ``{"delta": True}`` or ``{"stat_size": 1.5}`` reached
#: the Rust parser and its raw error (review 2026-11-23, PY-13).
_DRIFT_OPTION_TYPES: dict[str, Any] = {
    **dict.fromkeys(
        (
            "cap",
            "false_alarm_rate",
            "delta",
            "error_above",
            "error_above_sigma",
            "drift_sigmas",
            "beta",
            "alpha",
            "min_effect_size",
        ),
        float,
    ),
    **dict.fromkeys(
        (
            "scan_every_rows",
            "max_buckets",
            "min_window_length",
            "grace_period",
            "max_width",
            "max_state_bytes",
            "warm_start",
            "window_rows",
            "stat_size",
            "seed",
        ),
        int,
    ),
    "autocorr_adjust": bool,
    "restart": bool,
    "range": float | Literal["window"],
}


def _drift_option_problem(who: str, options: Mapping[str, Any]) -> Exception | None:
    """The first ``drift_options`` value of the wrong type, a count below 0,
    or a non-finite number (other than ``cap = inf``), as its refusal."""
    for k, v in options.items():
        hint = _DRIFT_OPTION_TYPES.get(k)
        if hint is None:
            continue
        if not _matches(v, hint):
            return TypeError(
                f"{who}: drift_options[{k!r}] must be {_describe(hint)}, but it is {_got(v)}. "
                "Pass a value of that kind."
            )
        if hint is int and v < 0:
            return ValueError(
                f"{who}: drift_options[{k!r}] must be at least 0, but it is {v}. "
                f"Set drift_options[{k!r}] to 0 or more."
            )
        if isinstance(v, numbers.Real) and not isinstance(v, bool):
            fv = float(v)
            if math.isnan(fv):
                return ValueError(
                    f"{who}: drift_options[{k!r}] must be a finite number, but it is NaN. "
                    f"Set drift_options[{k!r}] to a valid number."
                )
            if k != "cap" and not math.isfinite(fv):
                return ValueError(
                    f"{who}: drift_options[{k!r}] must be finite, but it is {_shown(v)}. "
                    f"Set drift_options[{k!r}] to a finite number."
                )
    return None


#: A floor one builder's int has that the shared table does not say:
#: ``knn_regressor``'s ``degree`` takes ``-1`` for no polynomial, as scipy's
#: ``RBFInterpolator`` does; the Rust side refuses a degree below what the
#: kernel needs.
_FLOOR_OF = {"knn_regressor": {"degree": (-1, "-1", "-1 or more")}}


def _int_floor(key: str, builder: str = "") -> tuple[int, str, str]:
    """The least an int parameter may be here, how its refusal states the
    floor, and the values its remedy asks for."""
    if key in _FLOOR_OF.get(builder, {}):
        return _FLOOR_OF[builder][key]
    if key in _FLOOR:
        return 0, *_FLOOR[key]
    floor = 1 if key in _AT_LEAST_ONE else 0
    return floor, str(floor), f"{floor} or more"


#: The int parameters that are a ``u32`` on the Rust side; every other count
#: is a ``u64`` (``usize`` on the 64-bit platforms the package ships for).
#: A count past the width was named by serde as ``model`` (review
#: 2026-10-06, YA4); ``test_an_int_past_the_rust_width_is_refused_by_name``
#: holds this table to the Rust side.
_U32 = frozenset(
    {
        "max_rows_between_coefs",
        "max_rows_between_solves",
        "max_rows_between_snapshots",
        "max_rows_between_pcas",
        "max_rows_between_prunes",
        "max_iter",
        "update_every_rows",
        "split_merge_every_rows",
        "huber_refit_rows",
        "bin_refit_rows",
        "quantile_refit_rows",
        "refit_rows",
        "degree",
    }
)

#: The counts whose ceiling is tighter than their width where the call writes
#: no ``max_state_bytes`` (``_LIFTED_BY_CAP``): each sizes an allocation
#: before the first row -- a ring of that many rows, or the
#: permutation draws held for a quantile -- and Rust refuses past it too
#: (``rheon_core::MAX_LAG``, ``MAX_PERM``; review 2026-10-06, CD10). For a
#: list of counts, each entry's ceiling.
_CEILING = {
    "lags": 2**20,
    "resid_autocorr_lag": 2**20,
    "robust_se_lags": 2**20,
    "ljung_box_lags": 2**20,
    # Newey and West's lags are twice it.
    "horizon_rows": 2**19,
    "n_perm": 2**20,
    # A refit's buffer is held whole from a target's first learned row.
    "huber_refit_rows": 2**20,
    "quantile_refit_rows": 2**20,
}

#: Why a count's ceiling is where it is, said after the refusal where the
#: Rust side says it too (``rheon_core::MAX_PERM``'s message).
_REFIT_ROWS_WHY = (
    "the refit holds that many rows from a target's first learned row, so the count sets "
    "aside memory before any row is seen"
)
_CEILING_WHY = {
    "n_perm": "every draw is kept, and each takes a pass over the rows",
    "huber_refit_rows": _REFIT_ROWS_WHY,
    "quantile_refit_rows": _REFIT_ROWS_WHY,
}

#: A ceiling one builder's count has that its width does not say:
#: ``hmm``'s ``n_components`` counts its transition matrix's ``k**2`` cells
#: in 64 bits (``rheon_core::Hmm::MAX_K``); the matrix's memory is held to
#: ``max_state_bytes``. ``kmeans``' ``n_clusters`` is held to 2^16 by the
#: Rust side, for its work a row.
_CEILING_OF = {"hmm": {"n_components": 2**28}, "knn_regressor": {"degree": 2**63 - 1}}

#: The keys of ``_U32`` one builder holds in another width: ``knn_regressor``'s
#: ``degree`` is signed, an ``i64``, for scipy's ``-1`` (no polynomial), and
#: its ceiling in ``_CEILING_OF`` is that width's.
_NOT_U32_OF = {"knn_regressor": frozenset({"degree"})}


def _is_u32(key: str, builder: str = "") -> bool:
    """Whether ``builder``'s int parameter ``key`` is a ``u32`` on the Rust side."""
    return key in _U32 and key not in _NOT_U32_OF.get(builder, frozenset())


#: The counts of ``_CEILING`` that bound a group's memory: a written
#: ``max_state_bytes`` lifts them, held in bytes by the Rust side (PLAN 700).
#: ``n_perm`` bounds work and stays.
_LIFTED_BY_CAP = frozenset(_CEILING) - {"n_perm"}
_LIFT = ", or write max_state_bytes to hold more"


def _int_ceiling(key: str, builder: str = "", capped: bool = False) -> int:
    """The most an int parameter of ``builder`` may be: its own ceiling,
    else its width. ``capped``: the call writes ``max_state_bytes``, which
    lifts the counts of ``_LIFTED_BY_CAP`` to their width here."""
    own = _CEILING_OF.get(builder, {})
    if key in own:
        return own[key]
    width = 2**32 - 1 if _is_u32(key, builder) else 2**64 - 1
    if capped and key in _LIFTED_BY_CAP:
        return width
    return _CEILING.get(key, width)


def _lists(value: Any) -> Any:
    """``value`` with every tuple a list, at any depth: the dict a builder
    returns is the one the bank reports back, and ``features=("x0",)`` kept
    its tuple, so ``ModelBank([s]).specs[0] != s`` (review 2026-10-06,
    YA5)."""
    if isinstance(value, (list, tuple)):
        return [_lists(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _lists(v) for k, v in value.items()}
    return value


#: The parameters task 144 renamed (docs/PLAN.md): an old name is refused
#: naming the new one, with no alias.
_RENAMED = {
    "halflife": "half_life",
    "long_halflife": "long_half_life",
    "coef_halflife": "coef_half_life",
    "revert_halflife": "revert_half_life",
    "select_halflife": "select_half_life",
    "level_halflife": "half_life",
    "trend_halflife": "trend_half_life",
    "label_delay": "embargo",
    "max_dclock": "gap_cap",
    "window": "window_size",
    "min_periods": "min_weight",
    "emit_resid_z": "emit_zscore",
    "scale_features": "standardize",
    "on_clock_reset": "restart_after_step_back",
    "min_backwards_jump": "restart_after_step_back",
    "ridge_decay": "ridge_scale",
    "add_intercept": "fit_intercept",
    "max_cd_iters": "max_iter",
    "cd_tol": "tol",
    "reset": "change_action",
    # Task 196 (N16): holt's level takes the spec's `half_life`. Its N14
    # names are task 538's clock forms now.
    "level_half_life": "half_life",
}

#: The builders with no ``features`` keyword (task 244, P-6), and what each
#: reads instead. A spec dict or a TOML table still says ``features = []``:
#: every spec has the key there.
_NO_FEATURES = {
    "dist_fit": "it fits a distribution to each target on its own",
    "holt": "it fits only each target's own level and trend",
    "seqtest": "it reads only its targets, or the residuals of the specs a and b name",
    "hawkes": "each of its targets is a node, whose values above 0 are its events",
    "dcc": "its targets are the return series whose correlation it models",
    "realized": "each of its targets is a return series it measures",
    "power_variation": "each of its targets is a return series it measures",
    "tdigest": "each of its targets is a column whose quantiles it reads",
    "ddsketch": "each of its targets is a column whose quantiles it reads",
    "spectral": "each of its targets is a series it transforms",
}

#: The parameters renamed in one builder, or whose old name another keeps
#: (docs/PLAN.md task 195, N11): ``rls``'s ``ridge`` is ``delta``, and
#: ``ridge`` is still :func:`ewridge`'s, :func:`huber`'s and :func:`quantile`'s;
#: ``kmeans``' ``k`` is ``n_clusters`` and ``hmm``'s ``n_components``. Names
#: renamed for 1.0 and read until 2.0 are refused: the builder names the new.
_RENAMED_IN = {
    "rls": {"ridge": "delta"},
    "kmeans": {"k": "n_clusters", "seed_rule": "init"},
    "hmm": {"k": "n_components", "seed_rule": "init", "covariance": "covariance_type"},
    "ew_class": {"covariance": "covariance_type", "window_every": "snapshot_every"},
    "ewridge": {"window_every": "snapshot_every"},
    "lasso": {"window_every": "snapshot_every", "lasso_path": "penalties"},
    "ew_cov": {"window_every": "snapshot_every", "max_rows_between_pca": "max_rows_between_pcas"},
    "marginal": {"window_every": "snapshot_every"},
    "bocpd": {
        "emission": "covariance_type",
        "prior_mean": "mean_prior",
        "prior_kappa": "mean_precision_prior",
        "prior_nu": "degrees_of_freedom_prior",
        "prior_scale": "covariance_prior",
    },
    "corrchange": {"span_rows": "window_rows", "reset_on_flag": "change_action"},
}

#: A builder's keywords that were dropped, and what does their work now
#: (docs/PLAN.md task 902).
_DROPPED_IN = {
    "fm": {
        "clip_gradient": "each row's step is already held to the row's own error",
        "init_std": "init_scale took its place, the pairs' share of the score at the start in "
        "the target's standard deviations",
    },
}

#: The keywords of the functions that run a stream that task 196 renamed
#: (docs/PLAN.md §18, N2): ``chunk_size`` is Polars' name on the call it
#: feeds, ``collect_batches(chunk_size=)``. :func:`_renamed_keywords`
#: refuses the old one naming the new.
_RENAMED_KEYWORDS = {"chunk_rows": "chunk_size"}


def _renamed_keywords[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """``fn``, refusing a keyword :data:`_RENAMED_KEYWORDS` names by the new
    name, where Python would say only that it is unexpected: the refusal
    :func:`rheon._renamed.renamed_keywords` gives every helper, as
    ``<qualified name>(): <old> was renamed <new>``."""
    return renamed_keywords(f"{fn.__qualname__}()", _RENAMED_KEYWORDS)(fn)


def _shown(v: Any) -> str:
    """A value as a refusal shows it: its repr, cut at 60 characters."""
    r = repr(v)
    return r if len(r) <= 60 else r[:57] + "..."


def _keyword_problem(
    builder: str,
    who: str,
    key: str,
    value: Any,
    own: dict[str, Any],
    shared: dict[str, Any],
    inf_ok: frozenset[str],
    problems: list[Exception],
    capped: bool = False,
) -> None:
    """What is wrong with one keyword of a builder, added to ``problems`` as
    the exception to raise for it: a name the builder does not take, a value of
    the wrong kind or out of its range. The Rust side checks the rest once
    every keyword passes here."""
    if key == "targets" and isinstance(value, (list, tuple)):
        # A table written by hand with a relative target's keys (task 201):
        # refused by name, where the table's shape check would say only that
        # `targets` is not a list of targets.
        for t in value:
            if isinstance(t, dict) and any(k in t for k in _RELATIVE_KEYS):
                what = t.get("column", t.get("name"))
                target = "a target" if what is None else f"target {quoted(what)}"
                given = next(k for k in _RELATIVE_KEYS if k in t)
                problems.append(
                    TypeError(
                        f"{who}: {target} sets {given}, but relative targets were removed. "
                        f"{_RELATIVE_REMEDY}"
                    )
                )
                return
    if key == "features" and builder in _NO_FEATURES:
        problems.append(
            TypeError(
                f"{who}: {builder}() takes no features, since {_NO_FEATURES[builder]}. "
                "Leave out features."
            )
        )
        return
    hint = own.get(key, shared.get(key))
    if hint is None:
        new = _RENAMED.get(key) or _RENAMED_IN.get(builder, {}).get(key)
        # Named only where this builder takes the new name: `window` was
        # renamed `window_size`, which `rls` does not take.
        if new is not None and (new in own or new in shared):
            problems.append(
                TypeError(
                    f"{who}: {key} was renamed {new}, and {builder}() takes only the new name. "
                    f"Use {new}."
                )
            )
            return
        if (why := _DROPPED_IN.get(builder, {}).get(key)) is not None:
            problems.append(TypeError(f"{who}: {builder}() takes no {key}: {why}. Remove {key}."))
            return
        problems.append(
            TypeError(
                f"{who}: {builder}() takes no parameter {quoted(key)}. "
                "Remove it, or correct its spelling."
            )
        )
        return
    if not _matches(value, hint):
        # A word outside the ones the parameter takes is a value error, in
        # the shape every surface gives it (task 244, P-4); anything else of
        # the wrong shape is a type error.
        if (bad := _bad_word(value, hint)) is not None:
            if (reason := word_reason(who, key, bad[0])) is not None:
                problems.append(ValueError(reason))
                return
            if (why := _WORD_REASONS.get((builder, key))) is not None:
                problems.append(ValueError(f"{who}: {why.format(got=quoted(bad[0]))}"))
                return
            problems.append(ValueError(words_refusal(who, key, *bad, hint=hint)))
            return
        # A parameter that takes only words says so in its remedy.
        kind, got = _describe(hint), _got(value)
        if typing.get_origin(hint) is Literal:
            problems.append(
                TypeError(f"{who}: {key} must be {kind}, but it is {got}. Use one of those words.")
            )
        else:
            problems.append(
                TypeError(
                    f"{who}: {key} must be {kind}, but it is {got}. Pass a value of that kind."
                )
            )
        return
    # Every int parameter is a count (u32 on the Rust side), and some are
    # counts of something there must be one of: the Rust side's floor, said
    # here, where `0` passed with nothing said (review 2026-09-12, D8).
    if (
        isinstance(value, numbers.Integral)
        and not isinstance(value, bool)
        and int in (hint, *typing.get_args(hint))
    ):
        floor, stated, more = _int_floor(key, builder)
        if value < floor:
            problems.append(
                ValueError(
                    f"{who}: {key} must be at least {stated}, but it is {value}. "
                    f"Set {key} to {more}."
                )
            )
            return
        # And at most its width, or the tighter ceiling of a count that sizes
        # an allocation (review 2026-10-06, YA4 and CD10).
        ceiling = _int_ceiling(key, builder, capped)
        if int(value) > ceiling:
            why = _CEILING_WHY.get(key)
            said = f": {why}" if why else ""
            lift = _LIFT if key in _LIFTED_BY_CAP else ""
            problems.append(
                ValueError(
                    f"{who}: {key} must be at most {ceiling}, but it is {value}{said}. "
                    f"Lower {key} to {ceiling} or below{lift}."
                )
            )
            return
    # And each entry of a list of counts (review 2026-09-26, F7: a negative
    # lag was named by serde as `model`).
    if (
        isinstance(value, (list, tuple))
        and value
        and all(isinstance(x, numbers.Integral) and not isinstance(x, bool) for x in value)
        and list[int] in (hint, *typing.get_args(hint))
    ):
        floor, stated, more = _int_floor(key)
        if min(value) < floor:
            problems.append(
                ValueError(
                    f"{who}: {key} must each be at least {stated}, but one of them is "
                    f"{min(value)}. Set each to {more}."
                )
            )
            return
        ceiling = _int_ceiling(key, builder, capped)
        if max(value) > ceiling:
            problems.append(
                ValueError(
                    f"{who}: {key} must each be at most {ceiling}, but one of them is "
                    f"{max(value)}. Lower each to {ceiling} or below"
                    f"{_LIFT if key in _LIFTED_BY_CAP else ''}."
                )
            )
            return
    if key == "drift_options" and (problem := _drift_option_problem(who, value)) is not None:
        problems.append(problem)
        return
    if key == "base" and isinstance(value, Mapping):
        # A wrapper's base is a model table: what may be infinite in it is
        # what the kind's own builder takes so.
        takes = _INF_OK["*"] | _INF_OK.get(str(value.get("type")), frozenset())
        for k, v in value.items():
            if k not in takes and not _finite(v):
                problems.append(
                    ValueError(
                        f"{who}: {k} in base must be finite, but it is {_shown(v)}. "
                        f"Set {k} to a finite number."
                    )
                )
        return
    if key not in inf_ok and key not in _INF_REFUSED_BY_RUST and not _finite(value):
        if isinstance(value, (list, tuple, Mapping)):
            problems.append(
                ValueError(
                    f"{who}: {key} must hold finite numbers, but one of its values is "
                    f"infinite. Set each value of {key} to a finite number."
                )
            )
            return
        problems.append(
            ValueError(
                f"{who}: {key} must be finite, but it is {_shown(value)}. "
                f"Set {key} to a finite number."
            )
        )
        return


def _checked[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
    """Check each keyword against ``fn``'s annotations (and ``_common``'s for
    the shared parameters) so a wrong shape names the parameter."""
    skip = {"return", "common"}
    own = {k: v for k, v in typing.get_type_hints(fn).items() if k not in skip}
    shared = typing.get_type_hints(_common)
    shared = {k: v for k, v in shared.items() if k not in {"return", "name", "model"}}
    inf_ok = _INF_OK["*"] | _INF_OK.get(fn.__name__, frozenset())
    clock = frozenset(k for k, v in {**shared, **own}.items() if _takes_duration(v))

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        name = args[0] if args else kwargs.get("name")
        if not isinstance(name, str):
            got = "none is given" if name is None else f"it is {_got(name)}"
            raise TypeError(
                f"rheon.spec: a spec's name must be a str, but {got}. "
                "Pass the name of the spec's output column as its first argument."
            )
        who = f"spec {quoted(name)}"
        given = kwargs
        # Every keyword is checked, and every problem raised at once (WRITING
        # §11; task 338's decision 2): one keyword's problem does not hide the
        # next keyword's.
        problems: list[Exception] = []
        capped = given.get("max_state_bytes") is not None
        for key, value in given.items():
            if key == "name":
                continue
            _keyword_problem(fn.__name__, who, key, value, own, shared, inf_ok, problems, capped)
        if problems:
            raise refusal(who, problems)
        # A clock parameter's duration, however it was written, is kept as
        # the text a TOML config writes and a state file stores (task 88),
        # and an infinity word as the number it names (YA7). Every tuple is a
        # list, as the bank reports the dict back (YA5).
        written = {
            key: infinity_as_number(duration_text(_lists(value), who, key))
            if key in clock
            else _lists(value)
            for key, value in given.items()
        }
        return typing.cast(Callable[..., R], fn)(*args, **written)

    return wrapper


__all__ = [
    "ar",
    "audit",
    "bocpd",
    "corrchange",
    "dcc",
    "deco",
    "hmm",
    "rcov",
    "ew_class",
    "ew_cov",
    "ewm_moments",
    "ewridge",
    "expectile",
    "ftrl",
    "garch",
    "dist_fit",
    "glm",
    "gmm",
    "hawkes",
    "holt",
    "huber",
    "kalman",
    "kmeans",
    "lasso",
    "marginal",
    "micro",
    "output_fields",
    "pa",
    "pca",
    "power_variation",
    "quantile",
    "realized",
    "rls",
    "seqtest",
    "sgd",
    "fm",
    "multinomial",
    "ordinal",
    "tdigest",
    "ddsketch",
    "spectral",
    "isotonic",
    "knn_classifier",
    "knn_regressor",
    "krls",
    "vector_ar",
    "dependence",
    "hoeffding_tree_classifier",
    "hoeffding_tree_regressor",
    "amf_classifier",
    "amf_regressor",
    "hat_classifier",
    "sgt_classifier",
    "hat_regressor",
    "sgt_regressor",
    "amrules",
    "arf_classifier",
    "arf_regressor",
    "online_bagging_classifier",
    "online_bagging_regressor",
    "online_boosting_classifier",
    "bandit",
    "half_space_trees",
    "random_cut_forest",
    "sarima",
    "dynamic_factor",
    "tobit",
]


class Target(TypedDict):
    """TypedDict pairing a target column with an optional output field name.

    Returned by :func:`rheon.target` and accepted in a spec's ``targets`` list
    or in a ``[[specs]]`` TOML target table. ``column`` names the input column
    to learn, and optional ``name`` overrides the suffix used on output fields
    (defaulting to ``column`` when omitted).

    .. rubric:: Examples

    .. code-block:: python

        price: rp.Target = {"column": "y", "name": "price"}   # same as rp.target("y", name="price")
        print(price == rp.target("y", name="price"))

    .. code-block:: text

        True
    """

    column: str
    name: NotRequired[str]


class FormulaTarget(TypedDict):
    """TypedDict representing a forward-looking window formula target and its alias.

    Created automatically when a spec's ``targets`` list receives a Polars
    expression built from :mod:`rheon.polars.ops` containing at least one
    forward-looking window operator (``reverse=True``), or written directly as
    a ``[[specs]]`` TOML table. ``name`` is the expression alias used on
    output fields, and ``formula`` is the compact list-tree encoding that
    remains stable across releases in spec dicts, TOML configs, and saved
    states.

    .. rubric:: Examples

    .. code-block:: python

        ahead = rp.ops.ewm_mean("y", half_life=5.0, window_size=10.0, reverse=True).alias("y_ahead")
        spec = rp.spec.ewridge("m", targets=[ahead], features=["x0"], half_life=50.0)
        print(list(spec["targets"][0]), spec["targets"][0]["name"])   # a FormulaTarget

    .. code-block:: text

        ['name', 'formula'] y_ahead
    """

    name: str
    formula: list[Any]


class BracketTarget(TypedDict):
    """TypedDict of a value known only to lie between two columns' values.

    Returned by :func:`rheon.target` given ``lower_bound`` and
    ``upper_bound``, and read only by :func:`rheon.spec.tobit` (interval
    regression, Stata's ``intreg``, R's ``Surv(type = "interval2")``).
    ``name`` suffixes the target's output fields, and is required, since no
    one column names it. ``lower_bound`` and ``upper_bound`` are the columns
    of the two ends: equal ends are the value itself, and a null, NaN or
    infinite end is open on its side.

    .. rubric:: Examples

    .. code-block:: python

        income: rp.BracketTarget = {"name": "income", "lower_bound": "lo", "upper_bound": "hi"}
        print(income == rp.target(lower_bound="lo", upper_bound="hi", name="income"))

    .. code-block:: text

        True
    """

    name: str
    lower_bound: str
    upper_bound: str


#: What a builder's ``targets`` takes: column names, with
#: :func:`rheon.target` tables and window expressions
#: (:mod:`rheon.polars.ops`, looking ahead) among them, in a list or a tuple.
#: A ``Sequence``, being covariant, takes a ``list[str]``, a list of tables, of
#: expressions or a mix: ``list`` is invariant, and a union of two lists
#: refused all three (review 2026-10-05, YA4). A ``str`` is a sequence of strs
#: to a type checker; the builders refuse one by name when they run.
#: A type checker reads ``pl.Expr``; the run time reads the stand-in
#: ``rheon._duration._Expr``, so the builders' annotations resolve without
#: Polars.
if TYPE_CHECKING:
    TargetList = Sequence[str | Target | FormulaTarget | BracketTarget | pl.Expr]
else:
    TargetList = Sequence[str | Target | FormulaTarget | BracketTarget | _Expr]

#: The keys of task 107a's relative target, removed in task 201: a target
#: table naming one is refused by name, with :data:`_RELATIVE_REMOVED`.
_RELATIVE_KEYS = ("relative_to", "relative")

#: What a relative target is told to do on the Python side; the Rust side
#: says the same of a spec dict, a TOML file and a saved state, with the
#: command line's input file in place of the query.
_RELATIVE_REMEDY = (
    "Compute the target as a column with Polars' with_columns in the query before the bank, "
    'such as lf.with_columns(ret=pl.col("p") - pl.col("mid")), and name that column in '
    "targets."
)

#: What ``rp.target`` says of ``relative_to`` and ``relative``.
_RELATIVE_REMOVED = (
    "relative targets were removed, and relative_to and relative with them. " + _RELATIVE_REMEDY
)


def target_name(t: str | Target | FormulaTarget | BracketTarget) -> str:
    """The name a target's output fields carry: a string target's own, a
    table's ``name``, or its ``column`` when it gives none."""
    if isinstance(t, str):
        return t
    if "formula" in t or "lower_bound" in t:
        return typing.cast(FormulaTarget, t)["name"]
    return t.get("name", t["column"])


def target_columns(t: str | Target | FormulaTarget | BracketTarget) -> list[str]:
    """The columns a target reads: a string target's own; a table's
    ``column``; a formula's columns; a bracket's two ends. What a plan must
    keep for the bank (review 2026-09-26, D1/F1)."""
    if isinstance(t, str):
        return [t]
    if "formula" in t:
        from rheon.polars import _formula

        return _formula.columns(typing.cast(FormulaTarget, t)["formula"])
    if "lower_bound" in t:
        b = typing.cast(BracketTarget, t)
        return [b["lower_bound"], b["upper_bound"]]
    return [t["column"]]


def formula_target(who: str, expr: pl.Expr) -> Target | FormulaTarget:
    """A window expression as a target table (docs/PLAN.md task 104): named by
    its alias, holding at least one operator looking ahead. A bare column
    under an alias, ``pl.col("p").alias("price")``, is Polars' spelling of
    ``rp.target("p", name="price")``, and is read as it (task 244, M-11)."""
    from rheon.polars import _formula

    tree = _formula.to_tree(expr, who)
    name = expr.meta.output_name()
    # The alias names the target; the tree kept is the formula under it.
    if isinstance(tree, list) and tree and tree[0] == "alias":
        name = tree[2]
        tree = tree[1]
    if isinstance(tree, list) and len(tree) == 2 and tree[0] == "col":
        column = tree[1]
        if name == column:
            raise ValueError(
                f"{who}: target pl.col({column!r}) is the column itself, with no name of its "
                f"own. Write the string {column!r} in targets, or name the target with "
                f'.alias("...") or rheon.target({column!r}, name="...").'
            )
        return target(column, name=name)
    if name.startswith(_formula.PREFIX):
        raise ValueError(
            f"{who}: target {_shown(str(expr))} needs a name, but it has only the name of its "
            f'window operator. Name it with .alias("...").'
        )
    if name in _formula.columns(tree):
        # Unaliased, a positional expression is named after its leftmost
        # column, here one the formula itself reads; the bank could never
        # add the target beside it (task 159, P1).
        raise ValueError(
            f"{who}: target {quoted(name)} takes its name from a column its formula reads, so "
            f"the bank cannot add it beside that column. Give it a name of its own with "
            '.alias("...").'
        )
    if _formula.holds_invert(tree):
        raise ValueError(
            f"{who}: target {quoted(name)} holds rp.ops.invert, which a formula target does not "
            "read. Compute the root as a column with rp.stream.with_windows in the query before "
            "the bank, and read that column in the formula."
        )
    if not _formula.looks_ahead(tree):
        # Name the call that makes the column: with_windows for a formula over
        # operators looking back, Polars' with_columns for one of the row alone,
        # which with_windows refuses in turn.
        if _formula.operators(tree):
            raise ValueError(
                f"{who}: target {quoted(name)} holds no window operator looking ahead (ewm_mean, "
                "ewm_sum, ewm_rate, ewm_quantile, rolling_max, rolling_min, rolling_quantile or "
                "rolling_rank with reverse=True), so it is known at its own row. Add it as a "
                "column with rp.stream.with_windows in the query before the bank, and name that "
                "column in targets."
            )
        raise ValueError(
            f"{who}: target {quoted(name)} holds no window operator, so it is known at its own "
            "row. Add it as a column with Polars' with_columns in the query before the bank, "
            "and name that column in targets."
        )
    return {"name": name, "formula": tree}


@typing.overload
def target(column: str, *, name: str | None = None) -> Target: ...


@typing.overload
def target(*, lower_bound: str, upper_bound: str, name: str) -> BracketTarget: ...


@removed_keywords("rheon.target", _RELATIVE_KEYS, _RELATIVE_REMOVED)
def target(
    column: str | None = None,
    *,
    name: str | None = None,
    lower_bound: str | None = None,
    upper_bound: str | None = None,
) -> Target | BracketTarget:
    """Map a target column to a custom output field name, or name a bracket.

    Use ``target`` in a spec's ``targets`` list when output fields should use
    a different name than the raw column. For targets computed from same-row
    columns, add a column with Polars ``with_columns`` before the bank; for
    targets computed from future rows, pass a forward-looking window
    expression from :mod:`rheon.polars.ops`. For a value known only to lie
    between two columns' values (an income band, a reading between two
    inspections), pass ``lower_bound`` and ``upper_bound`` in place of
    ``column``; only :func:`rheon.spec.tobit` reads such a target.

    .. rubric:: Parameters

    ``column``
        Input column name to learn. A column named as a target cannot also
        appear in ``features``. Give it, or ``lower_bound`` and
        ``upper_bound``, never both.
    ``name``
        Suffix for this target's output fields (for example,
        ``rp.target("p", name="price")`` writes ``pred_price`` and
        ``resid_price``). Default ``None`` uses ``column`` directly; required
        beside ``lower_bound`` and ``upper_bound``.
    ``lower_bound``
        The column of the lowest value the target may take on each row: a
        null, NaN or infinite value leaves it open below. Default ``None``.
    ``upper_bound``
        The column of the highest value the target may take on each row: a
        null, NaN or infinite value leaves it open above. Equal ends are the
        value itself, and a row whose lower end is above its upper end
        teaches nothing. Default ``None``.

    .. rubric:: Returns

    A :class:`Target` dictionary ``{"column": column, "name": name}``,
    omitting ``"name"`` when ``name`` is ``None``; or, given the two ends, a
    :class:`BracketTarget` ``{"name": name, "lower_bound": lower_bound,
    "upper_bound": upper_bound}``.

    .. rubric:: Raises

    ``TypeError``
        ``column``, ``name``, ``lower_bound`` or ``upper_bound`` is not a
        ``str``; ``column`` beside the ends, or neither; one end without the
        other; the ends without ``name``; or an unsupported ``relative_to``
        / ``relative`` keyword is passed.
    ``ValueError``
        ``column``, ``name`` or an end is an empty string.

    .. rubric:: Examples

    .. code-block:: python

        spec = rp.spec.ewridge(
            "m", targets=[rp.target("y", name="price")], features=["x0"], half_life=50.0
        )
        print(rp.target("y", name="price"), rp.spec.output_fields(spec)[:2])
        print(rp.target(lower_bound="lo", upper_bound="hi", name="income"))

    .. code-block:: text

        {'column': 'y', 'name': 'price'} ['pred_price', 'resid_price']
        {'name': 'income', 'lower_bound': 'lo', 'upper_bound': 'hi'}

    .. rubric:: See also

    - :mod:`rheon.polars.ops` — window operators for forward-looking formula targets.
    - :func:`rheon.spec.tobit` — the model that reads a bracket.

    .. rubric:: Notes

    ``pl.col("p").alias("price")`` in ``targets`` is equivalent to
    ``rp.target("p", name="price")``, as is the TOML table
    ``{ column = "p", name = "price" }``; a bracket's TOML table is
    ``{ name = "income", lower_bound = "lo", upper_bound = "hi" }``. When
    defining return targets, prefer a log ratio (``(pl.col("p") /
    pl.col("mid")).log()``) or difference centered near zero so ``hit_rate``
    evaluates sign accuracy meaningfully.
    """
    if lower_bound is not None or upper_bound is not None:
        return _bracket(column, name, lower_bound, upper_bound)
    if not isinstance(column, str):
        got = "none is given" if column is None else f"it is {_got(column)}"
        raise TypeError(
            f"rheon.target: column must be a str, but {got}. Pass the name of the target's "
            "column, or lower_bound and upper_bound for a value known to lie between two."
        )
    if not column:
        raise ValueError(
            "rheon.target: column must name a column, but it is empty. "
            "Pass the name of the target's column."
        )
    out: Target = {"column": column}
    if name is not None:
        if not isinstance(name, str):
            raise TypeError(
                f"rheon.target({column!r}): name must be a str, but it is {_got(name)}. "
                "Pass the name the target's fields take, or leave name out."
            )
        if not name:
            raise ValueError(
                f"rheon.target({column!r}): name must not be empty, since it names the target's "
                "fields. Pass a name, or leave name out to use the column's."
            )
        out["name"] = name
    return out


def _bracket(
    column: str | None, name: str | None, lower_bound: str | None, upper_bound: str | None
) -> BracketTarget:
    """:func:`target` given an end: the bracket's table, its arguments
    checked."""
    who = "rheon.target"
    if column is not None:
        raise TypeError(
            f"{who}: column was given beside lower_bound and upper_bound, but a target is one "
            "column's value or a value known to lie between two columns' values. Pass column, "
            "or the two ends."
        )
    if lower_bound is None or upper_bound is None:
        raise TypeError(
            f"{who}: a bracket names both lower_bound and upper_bound, each a column, but one "
            "is missing. Pass both, and leave an end open with a null in its column."
        )
    if name is None:
        raise TypeError(
            f"{who}: a bracket needs a name, which its output fields carry (pred_<name> and "
            "the rest), since no one column names it. Pass name."
        )
    for key, value in (("lower_bound", lower_bound), ("upper_bound", upper_bound), ("name", name)):
        if not isinstance(value, str):
            raise TypeError(
                f"{who}: {key} must be a str, but it is {_got(value)}. Pass a column name."
            )
        if not value:
            raise ValueError(f"{who}: {key} must not be empty. Pass a column name.")
    return {"name": name, "lower_bound": lower_bound, "upper_bound": upper_bound}


def _common(
    name: str,
    model: dict[str, Any],
    *,
    targets: TargetList,
    features: list[str],
    fit_intercept: bool = True,
    clock: str | None = None,
    half_life: float | Duration | list[float | Duration] | None = None,
    lam: float | None = None,
    gap_cap: float | Duration | None = None,
    restart_after_step_back: float | Duration | None = None,
    on_step_back: Literal["error", "skip"] = "error",
    session: str | None = None,
    session_gap: float | Duration | None = None,
    weight: str | None = None,
    min_weight: float | list[float] | None = None,
    min_settled_frac: float | None = None,
    max_error_inflation: float | None = None,
    error_inflation_form: Literal["bound", "in_sample", "per_row"] | None = None,
    emit_error_inflation: bool = False,
    emit_se_coef: bool = False,
    emit_clocks: bool = False,
    emit_target_weight: bool = False,
    outlier_threshold: float | None = None,
    outlier_features: bool = True,
    coef_every: float | Duration | None = None,
    max_rows_between_coefs: int | None = None,
    emit_sigma: bool = False,
    emit_zscore: bool = False,
    emit_selected: bool = False,
    emit_averaged: bool = False,
    average_eta: float | None = None,
    selection_half_life: float | Duration | Literal["own"] | None = None,
    emit_metrics: (
        bool
        | list[
            Literal[
                "ic",
                "r2",
                "hit_rate",
                "mae",
                "pinball",
                "log_loss",
                "coverage",
                "width",
                "winkler",
            ]
        ]
    ) = False,
    metric_quantiles: list[float] | None = None,
    conformal: float | list[float] | None = None,
    conformal_symmetric: bool = True,
    conformal_rate: float | Literal["auto"] | None = None,
    emit_conformal_p: bool = False,
    conformal_p_window_rows: int | None = None,
    conformal_p_window_size: float | Duration | None = None,
    max_state_bytes: int | None = None,
    resid_quantiles: list[float] | None = None,
    emit_autocorr: bool = False,
    resid_autocorr_lag: int | None = None,
    emit_drift: bool = False,
    drift_delta: float | None = None,
    drift_threshold: float | Duration | None = None,
    drift_action: Literal["flag", "reset"] = "flag",
    drift_kind: Literal["page_hinkley", "cusum", "adwin", "ddm", "eddm", "kswin"] | None = None,
    drift_options: Mapping[str, float | int | bool | str] | None = None,
    emit_calibration: bool = False,
    emit_spiegelhalter: bool = False,
    calibration_half_life: float | Duration | None = None,
    emit_breaks: bool = False,
    breaks_half_life: float | Duration | None = None,
    emit_robust_se: bool = False,
    robust_se_half_life: float | Duration | None = None,
    robust_se_lags: int | None = None,
    robust_se_types: list[Literal["hc0", "hc2", "cluster"]] | None = None,
    emit_specification: bool = False,
    emit_arch_lm: bool = False,
    arch_lm_lags: int | None = None,
    emit_white: bool = False,
    white_interaction_terms: bool | None = None,
    specification_half_life: float | Duration | None = None,
    ljung_box_lags: int | None = None,
    horizon_rows: int | None = None,
    horizon_span: float | Duration | None = None,
    robust_se_span: float | Duration | None = None,
    hac_kernel: Literal["truncated", "bartlett", "trapezoid"] | None = None,
    emit_tails: bool = False,
    tails_half_life: float | Duration | None = None,
    emit_influence: bool = False,
    emit_cooks_distance: bool = False,
    emit_dfbetas: bool = False,
    influence_half_life: float | Duration | None = None,
    emit_feature_health: bool = False,
    feature_health_half_life: float | Duration | None = None,
    feature_ks_window_rows: int | None = None,
    feature_ks_recent_rows: int | None = None,
    feature_ks_window_size: float | Duration | None = None,
    feature_ks_recent_span: float | Duration | None = None,
    embargo: float | Duration | None = None,
    label_clock: str | Sequence[str] | None = None,
    max_held_rows: int | None = None,
    held_overflow: Literal["refuse", "drop_oldest"] | None = None,
    group: str | None = None,
    group_close: (
        Literal["monotone", "session", "idle", "flag"]
        | Sequence[Literal["monotone", "session", "idle", "flag"]]
        | None
    ) = None,
    group_idle: float | Duration | None = None,
    group_close_on: str | None = None,
) -> dict[str, Any]:
    for t in targets:
        # Every tuple is a list by here (`_checked`).
        if isinstance(t, (list, tuple)):
            raise TypeError(
                f"spec {quoted(name)}: a target is a column name or a table, not a pair "
                f"({_shown(str(list(t)))}), which has no name for its output fields. For a "
                "value known to lie between two columns, pass "
                'rheon.target(lower_bound="...", upper_bound="...", name="...").'
            )
    written: list[str | Target | FormulaTarget | BracketTarget] = [
        formula_target(f"spec {quoted(name)}", t)
        if _is_expr(t)
        else typing.cast("str | Target | FormulaTarget | BracketTarget", t)
        for t in targets
    ]
    spec = {
        "name": name,
        "model": model,
        "targets": written,
        "features": features,
        "fit_intercept": fit_intercept,
        "clock": clock,
        "half_life": half_life,
        "lam": lam,
        "gap_cap": gap_cap,
        "restart_after_step_back": restart_after_step_back,
        "session": session,
        "session_gap": session_gap,
        "weight": weight,
        "min_weight": min_weight,
        "min_settled_frac": min_settled_frac,
        "max_error_inflation": max_error_inflation,
        "emit_error_inflation": emit_error_inflation,
        "emit_se_coef": emit_se_coef,
        "emit_clocks": emit_clocks,
        "coef_every": coef_every,
        "max_rows_between_coefs": max_rows_between_coefs,
        "emit_sigma": emit_sigma,
        "emit_zscore": emit_zscore,
        "emit_selected": emit_selected,
        "emit_averaged": emit_averaged,
        "average_eta": average_eta,
        "emit_metrics": emit_metrics,
        "conformal": conformal,
        # `"auto"` beside an interval whose targets arrive late (an
        # `embargo`, a `label_clock` or a formula target), unless told
        # otherwise: with nothing waiting it is 0.05 to the bit, and a spec
        # without the key is the fixed 0.05, the form a bank saved by an
        # earlier release has, so a spec without a delay keeps that form.
        "conformal_rate": (
            "auto"
            if conformal_rate is None
            and conformal is not None
            and (
                embargo is not None
                or label_clock is not None
                or any(isinstance(t, dict) and "formula" in t for t in written)
            )
            else conformal_rate
        ),
        "resid_quantiles": resid_quantiles,
        "emit_autocorr": emit_autocorr,
        "resid_autocorr_lag": resid_autocorr_lag,
        "emit_drift": emit_drift,
        "drift_delta": drift_delta,
        "drift_threshold": drift_threshold,
        "drift_action": drift_action,
        "emit_calibration": emit_calibration,
        "calibration_half_life": calibration_half_life,
        "emit_breaks": emit_breaks,
        "breaks_half_life": breaks_half_life,
        "emit_robust_se": emit_robust_se,
        "robust_se_half_life": robust_se_half_life,
        "robust_se_lags": robust_se_lags,
        "emit_specification": emit_specification,
        "specification_half_life": specification_half_life,
        "ljung_box_lags": ljung_box_lags,
        "horizon_rows": horizon_rows,
        "emit_tails": emit_tails,
        "tails_half_life": tails_half_life,
        "emit_influence": emit_influence,
        "influence_half_life": influence_half_life,
        "emit_feature_health": emit_feature_health,
        "feature_health_half_life": feature_health_half_life,
        "embargo": embargo,
        "group": group,
        # A list of rules as a list; a word alone as the word, as a spec
        # with one rule always wrote it.
        "group_close": (
            group_close
            if group_close is None or isinstance(group_close, str)
            else list(group_close)
        ),
    }
    # Written only when given, as the Rust spec writes them, so a spec
    # without them is the dict it always was.
    if label_clock is not None:
        spec["label_clock"] = label_clock if isinstance(label_clock, str) else list(label_clock)
    if on_step_back != "error":
        spec["on_step_back"] = on_step_back
    put_given(
        spec,
        max_held_rows=max_held_rows,
        held_overflow=held_overflow,
        drift_kind=drift_kind,
        group_idle=group_idle,
        group_close_on=group_close_on,
    )
    # Anything but the default goes through, so a value that is not a bool
    # is refused as `emit_clocks=1` is.
    if emit_target_weight is not False:
        spec["emit_target_weight"] = emit_target_weight
    if outlier_threshold is not None:
        spec["outlier_threshold"] = outlier_threshold
    if outlier_features is not True:
        spec["outlier_features"] = outlier_features
    put_given(
        spec,
        horizon_span=horizon_span,
        robust_se_span=robust_se_span,
        hac_kernel=hac_kernel,
        error_inflation_form=error_inflation_form,
        selection_half_life=selection_half_life,
    )
    if emit_arch_lm is not False:
        spec["emit_arch_lm"] = emit_arch_lm
    if arch_lm_lags is not None:
        spec["arch_lm_lags"] = arch_lm_lags
    if emit_white is not False:
        spec["emit_white"] = emit_white
    if white_interaction_terms is not None:
        spec["white_interaction_terms"] = white_interaction_terms
    if emit_spiegelhalter is not False:
        spec["emit_spiegelhalter"] = emit_spiegelhalter
    if emit_cooks_distance is not False:
        spec["emit_cooks_distance"] = emit_cooks_distance
    if emit_dfbetas is not False:
        spec["emit_dfbetas"] = emit_dfbetas
    if drift_options is not None:
        spec["drift_options"] = dict(drift_options)
    if robust_se_types is not None:
        spec["robust_se_types"] = list(robust_se_types)
    if metric_quantiles is not None:
        spec["metric_quantiles"] = list(metric_quantiles)
    if conformal_symmetric is not True:
        spec["conformal_symmetric"] = conformal_symmetric
    if emit_conformal_p is not False:
        spec["emit_conformal_p"] = emit_conformal_p
    put_given(
        spec,
        conformal_p_window_rows=conformal_p_window_rows,
        conformal_p_window_size=conformal_p_window_size,
        max_state_bytes=max_state_bytes,
        feature_ks_window_rows=feature_ks_window_rows,
        feature_ks_recent_rows=feature_ks_recent_rows,
        feature_ks_window_size=feature_ks_window_size,
        feature_ks_recent_span=feature_ks_recent_span,
    )
    validate_spec(_json(spec))
    return spec


def _mirror_target(
    name: str,
    kind: str,
    features: list[str],
    common: Any,
    statistic: str,
    noun: str = "features",
) -> list[str]:
    """The ``targets`` a model with no target hands the plumbing: its first
    feature. ``targets=`` is refused by name, and so is an empty
    ``features``, which the Rust side names for every other model and these
    indexed before it could (review 2026-10-05, YA1 and YA5: an
    ``IndexError``, and a ``TypeError`` naming ``_common()``). ``noun`` is
    what the builder calls its features: ``audit``'s are ``columns``."""
    # Both problems at once, where both hold.
    problems: list[Exception] = []
    if "targets" in common:
        problems.append(
            TypeError(
                f"spec {quoted(name)}: {kind}() takes no targets, since {statistic} the "
                f"{noun}. Leave out targets."
            )
        )
    if not features:
        problems.append(
            ValueError(
                f"spec {quoted(name)}: {noun} must name at least one column, but it is empty. "
                f"List the columns in {noun}."
            )
        )
    if problems:
        raise refusal(f"spec {quoted(name)}", problems)
    return [features[0]]


@_checked
def ewridge(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    ridge: float | list[float] | None = None,
    ridge_factor: float | None = None,
    feature_sets: dict[str, list[str]] | None = None,
    standardize: bool = False,
    ridge_scale: Literal["mean", "sum"] = "mean",
    coef_prior: list[list[float]] | str | None = None,
    session_shrink: float | None = None,
    long_half_life: float | Duration | None = None,
    solve_every: float | Duration | None = None,
    max_rows_between_solves: int | None = None,
    gram_block_rows: int | None = None,
    gram_threads: int | Literal["auto"] | None = None,
    target_gaps: Literal["own_rows", "pairwise"] = "own_rows",
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    snapshot_every: float | Duration | None = None,
    max_rows_between_snapshots: int | None = None,
    window_budget: dict[Literal["thin", "refuse"], float] | None = None,
    constraints: tuple[Sequence[Sequence[float]], Sequence[float]] | None = None,
    evidence: bool = False,
    evidence_prior: float | list[float] | None = None,
    coef_min: float | list[float] | None = None,
    coef_max: float | list[float] | None = None,
    coef_sum: float | None = None,
    prior_from: str | None = None,
    prior_weight: float | None = None,
    prior_include_intercept: bool = True,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Fit exponentially weighted ridge regression on streaming running sums.

    Reach for ``ewridge`` first on numeric targets: one set of running sums
    feeds any grid of ridge values and feature sets with zero extra per-row
    learning cost (O(k^2) per row for ``k`` features). Use :func:`kalman` for
    random-walk coefficients, :func:`huber` or :func:`quantile` for outliers
    or quantiles, :func:`lasso` for L1 sparsity, and :func:`sgd` or :func:`pa`
    when per-row learning must stay O(k).

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, ``max_error_inflation``, ``group``, and diagnostic
    switches) are documented in :mod:`rheon.spec`.

    ``ridge``
        Explicit L2 penalty shrinking slopes toward ``coef_prior`` (or 0), in
        squared feature units unless ``standardize = True``. Finite and at
        least 0 (``0`` is ordinary least squares); the intercept is penalized
        only under ``ridge_scale = "sum"``. Passing two or more distinct
        values fits a grid from the same sums, emitting ``pred_<t>__r<ridge>``
        per slot (a one-element list is a plain fit; duplicates are refused).
        When omitted with ``standardize = False`` and
        ``ridge_scale = "mean"``, defaults to the variance-relative penalty
        ``ridge_factor * c_ii`` (default ``1e-6 * c_ii``).
    ``ridge_factor``
        Dimensionless factor for the variance-relative default ridge,
        penalizing slope ``i`` by ``ridge_factor * c_ii`` (its centered
        variance, or raw second moment without an intercept). Finite and above
        0; default ``1e-6`` when ``ridge`` is omitted with
        ``standardize = False``, ``ridge_scale = "mean"``, and
        ``evidence = False``. Makes default fits scale-equivariant across
        feature units and sets zero-variance columns to 0. Refused beside
        ``ridge``, ``standardize = True``, ``ridge_scale = "sum"``, or
        ``evidence = True``.
    ``feature_sets``
        Named subsets of ``features`` fitted from the same running sums,
        emitting ``pred_<t>__<set>`` per subset (with two or more sets,
        ``emit_selected`` tracks the best subset; a single set drops the
        suffix). Default ``None`` fits all features once. Only the named sets
        are fitted; empty dicts, duplicate set names, empty sets, unknown
        columns, or repeated columns within a set are refused.
    ``standardize``
        Solve on the feature correlation matrix (or RMS-scaled raw moments
        when ``fit_intercept = False``) and unscale coefficients back to raw
        units, making ``ridge`` dimensionless and dropping zero-variance
        columns cleanly. Default ``False`` keeps ``ridge`` in raw squared
        feature units.
    ``ridge_scale``
        Scale on which ``ridge`` acts: ``"mean"`` (default) applies a
        permanent per-observation penalty ``(S + ridge * D) beta = eta`` with
        the intercept unpenalized; ``"sum"`` applies a fading prior
        ``(W S + p * ridge * I) beta = W eta`` matching :func:`rls`,
        penalizing the intercept too. ``"sum"`` is refused beside
        ``standardize = True``, multi-slot ``ridge`` or ``feature_sets``
        grids, or ``window_size``.
    ``coef_prior``
        Target coefficients to shrink toward instead of zero, given either as
        static vectors (one list per target in raw feature units, length
        ``len(features) + fit_intercept``; intercept entry used only under
        ``ridge_scale = "sum"``) or as the name (``str``) of a
        ``List(Float64)`` input column supplying a row-varying causal prior
        paired with ``prior_weight``. Column priors represent the post-row
        prior (for example, an upstream spec's ``coef`` emitted with
        ``coef_every = 0``), so they take effect only after the current row is
        scored and never leak unreleased labels under ``embargo``,
        ``label_clock``, or formula targets. Default ``None`` shrinks toward
        zero.
    ``session_shrink``
        Blend share in ``[0, 1]`` applied at each session boundary to mix this
        session's moments with a slower twin tracked at ``long_half_life``
        (``0`` keeps this session's moments; ``1`` adopts the long-run moments
        at this session's weight). Default ``None`` (no blend). Requires
        ``session`` and ``long_half_life``; refused beside
        ``session_gap = "reset"``, ``group_close = "session"``, or
        ``window_size``.
    ``long_half_life``
        Half-life in clock units (above 0, or ``inf``) for the slow twin used
        by ``session_shrink``. Default ``None``; refused without
        ``session_shrink``.
    ``solve_every``
        Solve cadence in clock units, at least 0 (``0`` solves every row;
        ``inf`` disables clock-triggered solves). When omitted under a finite
        ``half_life``, solves whenever weight learned since the last solve
        reaches ``ln(2) / 50`` of current weight (roughly ``half_life / 50``
        in steady state); under ``half_life = inf`` or ``lam``, defaults to
        solving every row. Coarser cadences run faster with slightly older
        coefficients.
    ``max_rows_between_solves``
        Maximum learned rows between solves regardless of the clock, at least
        1 (``1`` solves every row). Default ``None`` (no row cap).
    ``gram_block_rows``
        Buffer this many rows before updating the ``k x k`` Gram matrix with
        one matrix multiply instead of per-row rank-1 updates, speeding up
        wide fits (hundreds of features). Default ``0`` (off). Buffered rows
        travel in saved state; refused when solves run every row, beside
        ``window_size``, or when buffers would exceed 256 MiB.
    ``gram_threads``
        Maximum bank threads (integer ``>= 1`` or ``"auto"``) used to update
        the ``k x k`` Gram matrix. Default ``"auto"`` parallelizes only when
        the bank has idle threads and never adds threads. Outputs are
        bit-identical across thread counts.
    ``target_gaps``
        How missing targets affect feature covariances: ``"own_rows"``
        (default) keeps one Gram matrix per missingness pattern so each target
        uses only its own rows; ``"pairwise"`` shares one Gram over all rows.
        Keep ``"own_rows"`` whenever target missingness depends on features.
    ``window_size``
        Hard lookback window in clock units, finite and above 0. Rows older
        than ``window_size`` drop out completely while weights inside the
        window remain exponential. Default ``None`` (infinite tail). Refused
        beside ``ridge_scale = "sum"``, ``session_shrink``, or
        ``gram_block_rows``.
    ``closed``
        Boundary rule for rows exactly ``window_size`` old: ``"right"``
        (default) excludes them; ``"both"`` includes them (refused without
        ``window_size``). ``"left"`` and ``"none"`` are refused.
    ``snapshot_every``
        Minimum clock spacing in clock units between hard-window snapshots
        (finite and at least 0, or a duration string on a temporal clock).
        Default ``None`` snapshots every row unless
        ``max_rows_between_snapshots`` is set. Coarser spacing reduces memory
        and can shorten the effective window by at most one spacing. Refused
        without ``window_size``.
    ``max_rows_between_snapshots``
        Maximum rows between hard-window snapshots, at least 1 (whichever of
        this and ``snapshot_every`` triggers first). Default ``None``. Refused
        without ``window_size``.
    ``window_budget``
        Per-ring memory cap in MiB for hard-window snapshots:
        ``{"thin": mib}`` halves snapshot density on overrun, or
        ``{"refuse": mib}`` raises an error (default 256 MiB refuse cap;
        ``{"refuse": float("inf")}`` for uncapped). Refused without
        ``window_size``.
    ``constraints``
        Linear equality constraints ``(R, r)`` enforcing ``R @ beta_slopes = r``
        with ``R`` full row rank of shape ``(q, len(features))``
        (``1 <= q <= k``) and ``r`` of length ``q`` (intercept unconstrained).
        Standard errors, ``error_inflation``, and ``support_coef`` use the
        constrained covariance and ``edf - q``. Refused beside
        ``feature_sets``, ``evidence = True``, or ``coef_min`` / ``coef_max``
        / ``coef_sum``.
    ``evidence``
        Select ridge and noise precision automatically at each solve by MacKay
        empirical-Bayes evidence maximization (matching scikit-learn's
        ``BayesianRidge`` fixed point, iterating until the coefficients' L1
        move is under ``1e-12`` of their L1 norm, or 500 passes). Default
        ``False``. When ``True``, emits ``pred_std_<t>`` and refuses explicit
        ``ridge``, ``ridge_factor``, ``ridge_scale = "sum"``, ``coef_prior``,
        ``constraints``, ``coef_min`` / ``coef_max`` / ``coef_sum``,
        ``emit_cooks_distance``, and ``emit_dfbetas``.
    ``evidence_prior``
        Gamma hyperprior ``(alpha_1, alpha_2, lambda_1, lambda_2)`` for
        ``evidence = True``, given as one non-negative finite float broadcast
        to all four or a list of four. Default ``0.0`` (scale-equivariant
        maximum marginal likelihood; ``1e-6`` matches scikit-learn's
        ``BayesianRidge`` default). Refused when ``evidence = False``.
    ``coef_min``, ``coef_max``, ``coef_sum``
        Box bounds (scalar or per-feature list; ``-inf`` / ``inf`` for open
        sides) and optional finite sum constraint on slopes in raw feature
        units (intercept unconstrained). Default ``None``. Solved on the
        regular solve cadence by a warm-started active-set QP; readiness
        gating uses the unbounded fit's ``max_error_inflation`` bound. Omits
        ``support_coef`` and refuses ``feature_sets``, ``constraints``,
        ``evidence = True``, ``emit_se_coef``, ``emit_robust_se``,
        ``emit_error_inflation``, and ``emit_influence``.
    ``prior_from``
        Name of a parent spec in the same :class:`~rheon.polars.ModelBank`
        whose causal coefficients act as a row-varying prior mean, paired with
        ``prior_weight``. The parent runs first in topological order so
        predictions on row ``t`` never see row ``t``'s target. The parent
        gives a target's coefficients only where it would itself predict from
        them: past its own ``min_weight`` and ``min_settled_frac``, and with
        its noise gate (its own ``max_error_inflation``) open. Until then,
        and whenever that gate shuts again, the child has no prior and is
        its plain fit, withheld where the same spec alone is. Parent and
        child must share identical ``targets``, ``features``, and
        ``fit_intercept``; the parent must have a single decay and ridge slot
        and an embargo / label clock at least as strict as the child's (and
        matching group/clock settings for formula targets or row-clock
        embargoes). Refused without ``prior_weight``, beside a column
        ``coef_prior``, or beside ``evidence = True``.
    ``prior_weight``
        Positive finite strength ``τ`` of the dynamic prior from
        ``prior_from`` or a column ``coef_prior``, in rows of the stream's
        own mean weight ``m`` (see Notes). Adds
        ``τ m D_prior (β - β_parent)`` on the sum scale (in standardized units
        when ``standardize = True``), so a factor on every weight moves no
        fit. Sets default ``min_weight = 0`` so
        targets can serve a ready parent's coefficients from row 0 (falling back
        to the row-per-unknown floor whenever the parent provides no prior).
        Under finite decay, data weight ages to the predicted row's clock
        while ``prior_weight`` stays constant, triggering an extra solve if
        clock aging alone shifts ``W / (W + τ m)`` past the schedule share.
        Refused without ``prior_from`` or a column ``coef_prior``, or beside
        ``feature_sets`` or ``evidence = True``.
    ``prior_include_intercept``
        Whether ``prior_weight`` pools the intercept alongside slopes
        (``D_prior = I`` when ``True``; ``diag(0, 1, ..., 1)`` when
        ``False``). Default ``True``. Refused as ``False`` without
        ``prior_weight``, with ``evidence = True``, or with
        ``fit_intercept = False``.

    .. rubric:: Output

    One output column named after the spec containing a struct with the fields
    below. See `docs/OUTPUTS.md#ewridge
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#ewridge>`_
    for exact types and null rules:

    ``pred_<t>``, ``resid_<t>``
        Per-target out-of-sample prediction and residual ``y - pred`` where
        the target is non-null.
    ``pred_std_<t>``
        Emitted when ``evidence = True``: posterior predictive standard
        deviation per target (and feature set), null wherever ``pred_<t>`` is
        null.
    ``weight_sum``
        Total decayed weight seen before the current row and before the
        current row's decay.
    ``settled_frac``
        Fraction of steady-state weight reached under decay before the row.
    ``withheld_reason``
        Reason predictions were withheld on this row, or null when served
        (:mod:`rheon.spec`).
    ``coef``
        Per ``(target, ridge, feature_set)`` slot, the intercept (when
        enabled) followed by one entry per feature (``0`` for features outside
        the slot's set; see :func:`coef_index` and :func:`coef_fields`).
    ``support_coef``
        Data share per coefficient laid out like ``coef`` (omitted under
        ``coef_min`` / ``coef_max`` / ``coef_sum``; see :mod:`rheon.spec`).

    Enabled diagnostic switches append their shared fields (:mod:`rheon.spec`).
    Under ``half_life``, ``ridge``, or ``feature_sets`` grids, per-slot fields
    carry the grid suffixes documented in :mod:`rheon.spec` (for example,
    ``pred_y__mkt_r0.1``). :meth:`rheon.polars.ModelBank.gram` exports the
    underlying Gram sums (one per missingness pattern under
    ``target_gaps = "own_rows"``), and closed groups write the same rows to
    :meth:`rheon.polars.ModelBank.closed_groups`.

    .. rubric:: Raises

    In addition to the shared builder checks (:mod:`rheon.spec`), raises
    ``ValueError`` for:

    - invalid ``ridge`` (negative, non-finite, or duplicate values) or invalid
      ``ridge_factor`` (non-finite, ``<= 0``, or paired with ``ridge``,
      ``standardize = True``, ``ridge_scale = "sum"``, or
      ``evidence = True``);
    - invalid ``feature_sets`` (empty dict, duplicate names, empty subset,
      unknown column, or duplicate column in a subset);
    - invalid ``coef_prior`` (wrong vector count/length or non-finite entry);
    - unknown ``ridge_scale``, or ``ridge_scale = "sum"`` beside
      ``standardize = True``, multi-slot ``ridge``/``feature_sets``, or
      ``window_size``;
    - invalid ``session_shrink`` or ``long_half_life``, or incompatible
      ``session_gap = "reset"``, ``group_close = "session"``, or
      ``window_size``;
    - ``solve_every < 0``, ``max_rows_between_solves < 1``,
      ``gram_threads < 1``, or invalid ``gram_block_rows`` (beside
      ``window_size``, without spaced solves, or exceeding 256 MiB);
    - invalid ``window_size``, ``closed``, ``snapshot_every``,
      ``max_rows_between_snapshots``, or ``window_budget``, or window-only
      parameters without ``window_size``;
    - invalid ``constraints`` (empty, rank-deficient, wrong shape, non-finite,
      or paired with ``feature_sets``, ``evidence = True``, or slope bounds);
    - invalid ``evidence`` / ``evidence_prior`` combinations or values;
    - invalid ``coef_min`` / ``coef_max`` / ``coef_sum`` or incompatible
      switches (``constraints``, ``evidence = True``, ``feature_sets``,
      ``emit_se_coef``, ``emit_robust_se``, ``emit_error_inflation``,
      ``emit_influence``);
    - invalid ``prior_from``, ``prior_weight``, or
      ``prior_include_intercept`` combinations or values.

    .. rubric:: Update equation

    Let ``w`` be the row weight, ``λ = 0.5 ** (Δclock / half_life)`` (or
    ``lam ** Δclock``) the decay across the capped clock step ``Δclock``, ``z``
    the feature vector with leading ``1`` under ``fit_intercept``, and
    ``beta0_j`` target ``j``'s static ``coef_prior`` (``0`` if unset). Under
    ``target_gaps = "own_rows"``, target ``j`` updates its weight ``W_j`` and
    weighted means ``S_j`` (of ``z z'``) and ``eta_j`` (of ``z * y_j``) on
    rows where ``y_j`` is present:

    .. code-block:: text

        W_j'   = λ * W_j + w
        S_j'   = (λ * W_j * S_j + w * z z') / W_j'
        eta_j' = (λ * W_j * eta_j + w * z * y_j) / W_j'
        on schedule:  (S_j + ridge * D) beta_j = eta_j + ridge * D * beta0_j
                      D = diag(0, 1, ..., 1) under fit_intercept

    When ``ridge`` is omitted under ``standardize = False`` and
    ``ridge_scale = "mean"``, ``ridge * D`` is replaced by
    ``diag(0, ridge_factor * c_11, ..., ridge_factor * c_kk)``. With
    ``prior_weight = τ`` and causal prior ``beta_p``, the sum-scale system
    adds ``τ m_j D_prior beta_j`` on the left and ``τ m_j D_prior beta_p`` on
    the right, where ``m_j`` is the decayed mean weight of the rows target
    ``j``'s fit is read from, those inside the window under a
    ``window_size``::

        m_j = (sum over rows of λ^age * w) / (sum over rows of λ^age)

    ``m_j`` is exactly 1 while every weight is 0 or 1.

    .. rubric:: Examples

    Track a drifting slope under two ridge values sharing the same running
    sums:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(1)
        x = rng.standard_normal(5_000)
        slope = 1.0 + np.arange(5_000) / 2_500                # true slope, row by row
        y = slope * x + 0.5 * rng.standard_normal(5_000)
        pl.DataFrame({"x": x, "y": y}).write_parquet("drift.parquet")

        rr = rp.spec.ewridge(
            "rr", targets=["y"], features=["x"], half_life=500.0,
            ridge=[1e-6, 0.5],                     # one fit per value from shared sums
        )
        bank = rp.ModelBank([rr])
        bank.fit(pl.scan_parquet("drift.parquet"))  # learn every row, keep no output
        print(f"the true slope at the last row: {slope[-1]:.2f}")
        for r in bank.coef().filter(pl.col("term") == "x").iter_rows(named=True):
            print(f"ridge {r['ridge']:g}: slope {r['coef']:.2f}")

    .. code-block:: text

        the true slope at the last row: 3.00
        ridge 1e-06: slope 2.70
        ridge 0.5: slope 1.81

    .. rubric:: See also

    - `ewridge in docs/models/regression.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/models/regression.md#ewridge--exponentially-weighted-ridge-regression>`_
      — worked recipes and reference checks.
    - :func:`rls` — square-root recursive least squares matching
      ``ridge_scale = "sum"`` solved every row.
    - :func:`huber` and :func:`quantile` — robust and quantile fits on running sums.
    - :meth:`rheon.polars.ModelBank.gram` and :mod:`rheon.gram` — export,
      merge, and solve Gram matrices offline.

    .. rubric:: Notes

    **Running sums and Cholesky solve.** Sums are kept as centered Welford
    weighted means so they remain bounded and accurate on high-offset
    features. Each solve uses Cholesky factorization (parallelized across bank
    threads for wide systems with bit-identical results across thread counts).
    A system ``A`` that does not factorize, or whose diagonally scaled
    condition estimate reaches ``3 * k * gamma_{3k+1} * ||H^-1||_1 >= 1``
    (where ``gamma_m = m u / (1 - m u)``, ``u = 2^-53``, and ``||H^-1||_1`` is
    estimated via Hager-Higham ``dlacn2`` when the factor bound does not
    already clear), is refused and counted in
    :meth:`rheon.polars.ModelBank.solve_failures`. The solve is then made on
    the first of ``A + eps * diag(A)``, ``eps = 1e-12, 1e-9, 1e-6, 1e-3``,
    that passes the same test. Rows are withheld with ``withheld_reason =
    "ill_conditioned"`` where none does, and for a target whose fit so made is
    more than a tenth of a standard error from least squares. With ``R = eps *
    diag(A)`` and ``beta`` that fit, one step of refinement ``d = (A + R)^-1 R
    beta`` lowers the residual sum of squares ``S`` by ``rise = sum_i R_ii d_i
    (beta_i + d_i)``, and least squares is lower still; the target is withheld
    where ``rise * (n - p) > 0.01 * p * S``, ``n`` the Kish size of its rows
    and ``p`` the unknowns, and the step is past what the rounding of the sums
    makes of an exact dependence.

    **Dependent features at** ``ridge = 0``. A feature that repeats another,
    or is a line in or a sum of others, leaves ``A`` singular. The fit served
    is the least-squares solution whose coefficients are smallest in units of
    each feature's standard deviation (root mean square with
    ``fit_intercept = False``). Its prediction is the one every least-squares
    solution makes on a row that keeps the relation; the dependent features'
    own coefficients are not identified, which their ``support_coef`` below 1,
    large ``se_coef`` and ``solve_failures`` say, though not on every row of a
    long stream without decay. Two features closer than about ``1e-7`` of
    their spread are fitted as one, or withheld where the sums show that to
    cost a target too much; closer than about ``1e-9``, they cannot be told
    from a repeat.

    **Readiness and error inflation.** Under the default
    ``error_inflation_form = "bound"``, ``ewridge`` reports
    ``sqrt(1 + edf / (n_kish - edf - 1))`` and gates predictions against
    ``max_error_inflation`` (see :mod:`rheon.spec`). Standard errors
    (``emit_se_coef``) and ``sigma`` use the deflated residual scale
    ``eps * sqrt(S)`` (``se_coef`` omits ``eps``). Under ``window_size``,
    per-row leverage ``h(x) = (1 + z'(C + ridge I)^-1 z) / n_kish`` withholds
    out-of-span rows whenever ``sqrt(1 + h(x)) >= max(max_error_inflation, sqrt(2))``
    with ``withheld_reason = "above_max_error_inflation"``; setting
    ``max_error_inflation = inf`` disables this check. Without a hard window
    (or under slope bounds or ``prior_weight``), the model enforces the
    minimum row-per-unknown weight floor ``k + fit_intercept`` (or ``0`` when a
    causal prior is active).

    **Empirical-Bayes evidence.** With ``evidence = True``, each solve
    eigendecomposes ``X'X = n C`` (correlation form when
    ``standardize = True``, ``n`` Kish's effective sample size) and iterates
    MacKay's fixed point from ``alpha = 1 / var(y)``, ``lambda = 1``:
    ``coef = V diag(1 / (e_m + lambda / alpha)) V' X'y``,
    ``gamma = sum alpha * e_m / (lambda + alpha * e_m)``,
    ``lambda = (gamma + 2 * lambda_1) / (||coef||^2 + 2 * lambda_2)``, and
    ``alpha = (n - gamma + 2 * alpha_1) / (SSE + 2 * alpha_2)``, stopping when
    the coefficients' L1 move is under ``1e-12`` of their L1 norm, or 500
    passes. Predictive uncertainty is
    ``pred_std = sqrt(1 / alpha + z' Sigma z)`` with
    ``Sigma = V diag(1 / (alpha * e_m + lambda)) V'``.

    **Solve schedule and warm-up skipping.** Under the default weight-based
    schedule, solves trigger whenever weight grows by ``ln(2) / 50`` (about
    1.4%) and skip solves below ``(1 - ln(2) / 50)(1 - 2^-16)`` of the
    readiness floor (so groups that never reach the floor emit null ``coef``
    unless ``min_weight = 0`` or ``solve_every = 0``). A target's first solve
    runs once its weight reaches ``k + fit_intercept`` regardless of larger
    ``min_weight`` settings. An explicit finite ``solve_every > 0`` (< ``1e18``)
    starts with one weight-based warm-up period lasting until ``solve_every``
    or ``max_rows_between_solves`` elapses; set ``solve_every = inf`` with
    ``max_rows_between_solves`` for pure row-cap solves. Zero-weight rows
    never trigger solves or advance clocks.

    **Blocked updates and threading.** ``gram_block_rows`` flushes queued rows
    into the Gram matrix and per-target cross-moments at each block boundary
    and before every solve, preserving chunk invariance and matching unblocked
    sums up to floating-point rounding. ``gram_threads = "auto"`` allocates
    ``min(P, 2 * P // T)`` bank threads per spec-group update when ``2 * T <= P``
    (``T`` concurrent spec-groups, ``P`` bank threads) and ``1`` otherwise,
    keeping narrow updates (< 256 blocked columns or < 725 rank-1 columns) on
    one thread.

    **Session blending and hard windows.** At a session boundary,
    ``session_shrink = f`` forms the mixture
    ``m' = (1 - f) m_fast + f m_slow`` and
    ``C' = (1 - f) C_fast + f C_slow + f (1 - f) (m_fast - m_slow)(m_fast - m_slow)'``
    while preserving this session's weight; set
    ``max_rows_between_solves = 1`` if the very first post-boundary row must
    immediately reflect the blend. Under ``window_size``, snapshots of the
    running totals allow exact subtraction of aged-out rows so the effective
    window lies in ``[window_size - snapshot_every, window_size]`` clock
    units (with ``weight_sum``, ``sigma``, ``zscore``, drift, conformal bands,
    and selection all evaluated over the window). Chunks that would exceed a
    ``{"refuse": mib}`` budget are rejected upfront before mutating state
    (except when ``drift_action = "reset"`` triggers an unforeseen reset
    mid-chunk, which leaves the bank unusable until reloaded from a saved state).

    **Target gaps.** Each target ``j`` tracks its own mean ``ybar_j``, feature
    means ``m_j``, and centered cross-moments ``c_j`` over rows where ``y_j``
    is non-null, solving ``(C + ridge * I) beta = c_j`` and
    ``beta_0 = ybar_j - m_j . beta``. Under ``target_gaps = "own_rows"``,
    ``C`` comes from target ``j``'s rows; under ``"pairwise"``, ``C`` comes
    from all rows.
    """
    model: dict[str, Any] = {
        "type": "ewridge",
        "ridge": ridge,
        "ridge_factor": ridge_factor,
        # `{}` is written as `[]`, which the Rust side refuses by name, as it
        # refuses a dict spec's `[]`: read as `None` it was no sets, in
        # silence (review 2026-10-06, YA5).
        "feature_sets": (
            [[k, list(v)] for k, v in feature_sets.items()] if feature_sets is not None else None
        ),
        "standardize": standardize,
        "ridge_scale": ridge_scale,
        "coef_prior": coef_prior,
        "session_shrink": session_shrink,
        "long_half_life": long_half_life,
        "solve_every": solve_every,
        "max_rows_between_solves": max_rows_between_solves,
        "gram_block_rows": gram_block_rows,
        "gram_threads": gram_threads,
        "target_gaps": target_gaps,
        "window_size": window_size,
        "closed": closed,
        "snapshot_every": snapshot_every,
        "max_rows_between_snapshots": max_rows_between_snapshots,
        "window_budget": window_budget,
        "evidence": True if evidence else None,
        "evidence_prior": evidence_prior,
    }
    # Written only when given, as the Rust spec skips them when absent.
    skipped = _SKIPPED_WHEN_ABSENT["ewridge"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    if constraints is not None:
        model["constraints"] = _constraints_table(constraints)
    if coef_min is not None:
        model["coef_min"] = coef_min
    if coef_max is not None:
        model["coef_max"] = coef_max
    if coef_sum is not None:
        model["coef_sum"] = coef_sum
    if prior_from is not None:
        model["prior_from"] = prior_from
    if prior_weight is not None:
        model["prior_weight"] = prior_weight
    if not prior_include_intercept:
        model["prior_include_intercept"] = False
    if ridge_scale not in ("mean", "sum"):
        raise ValueError(
            words_refusal(f"spec {quoted(name)}", "ridge_scale", ridge_scale, ("mean", "sum"))
        )
    return _common(name, model, targets=targets, features=features, **common)


def _admits_float(hint: Any) -> bool:
    """Whether ``hint`` admits a float at any nesting depth."""
    seen: set[Any] = set()
    stack: list[Any] = [hint]
    while stack:
        h = stack.pop()
        if h is float:
            return True
        if h in seen:
            continue
        seen.add(h)
        stack.extend(typing.get_args(h))
    return False


def _key_hints() -> dict[str, tuple[Any, ...]]:
    """Every parameter, across the builders, whose annotation admits a float,
    with every annotation the builders give it: :func:`_from_json` reads a
    stored value by them, position by position.

    Every builder in ``__all__``: a list kept by hand named sixteen of
    twenty-one, and a float of the other five -- ``bocpd``'s ``hazard``, say
    -- came back from a state file as the string ``"inf"`` (review
    2026-09-12, D8)."""
    every: dict[str, tuple[Any, ...]] = {}
    helpers = {"output_fields", "output_index", "coef_fields", "coef_index"}
    builders = [globals()[name] for name in __all__ if name not in helpers]
    for fn in (_common, *builders):
        for key, hint in typing.get_type_hints(getattr(fn, "__wrapped__", fn)).items():
            if hint not in every.get(key, ()):
                every[key] = (*every.get(key, ()), hint)
    # A key keeps every builder's annotation, so a name one builder takes
    # where another takes a number is read as either (`params`).
    return {k: hints for k, hints in every.items() if any(map(_admits_float, hints))}


def _clock_keys() -> frozenset[str]:
    """Every parameter, across the builders, whose annotation admits a
    duration: the clock parameters, where a raw dict may hold an expression
    or a ``timedelta`` as a builder takes one (:func:`_json`)."""
    helpers = {"output_fields", "output_index", "coef_fields", "coef_index"}
    builders = [globals()[name] for name in __all__ if name not in helpers]
    return frozenset(
        key
        for fn in (_common, *builders)
        for key, hint in typing.get_type_hints(getattr(fn, "__wrapped__", fn)).items()
        if _takes_duration(hint)
    )


@_checked
def rls(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    delta: float | None = None,
    coef_prior: list[list[float]] | None = None,
    constraints: tuple[Sequence[Sequence[float]], Sequence[float]] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Fit exponentially weighted recursive least squares with an exact per-row solve.

    Reach for ``rls`` when every row must be predicted from coefficients
    solved through the immediately preceding row, or when ill-conditioned
    designs benefit from square-root QR updates instead of forming normal
    equations. By default it is plain decayed least squares, with no prior.
    Use :func:`ewridge` where a steady ridge should hold collinear features,
    and :func:`huber` with ``ridge_scale = "sum"`` for the robust equivalent.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, ``group``, and diagnostic switches) are documented in
    :mod:`rheon.spec`. Here ``min_weight`` counts decayed weight on rows where
    every target is present (rows with any null target are predicted for all
    targets and learned for none because the factor ``R`` is shared), while
    ``weight_sum`` counts all rows. The noise gate is on by default, as a
    start gate: rows are served from the first where

    .. code-block:: text

        sqrt(1 + e / (N - e - 1)) < max_error_inflation     default sqrt(2): N > 2 e + 1
        N = sum of min(1, w / w̄) over the rows learned since the fit started

    and the gate stays open until a reset starts the fit again. ``N`` is not
    aged, so a short ``half_life`` waits no longer than a long one; ``w̄`` is
    the decayed mean weight, so ``N`` is the count of rows at equal weights.
    It is at most the sum of ``min(w, w̄)`` over the mean weight now, so rows
    far lighter than those after them stop counting. Where Kish's size of the
    rows the fit holds is larger, as at weights that rise row by row, the
    gate reads that. Weights growing for good by more than about ``1 / e`` a
    row, less under a decay, never open it.
    ``e`` is ``k_total`` less the share carried by a non-zero ``delta`` prior.
    The default ``min_weight`` floor is ``k_total`` rows; after a long gap it
    withholds rows until remaining decayed history plus new rows clear it
    (*Long gaps*, below).

    ``delta``
        Initial prior precision ``A_0 = delta * I`` (equivalent to
        ``P_0 = I / delta`` in classic RLS notation), in summed squared
        feature units. Finite and at least 0. Default ``None`` is ``0``, no
        prior, or ``1.0`` where ``coef_prior`` is given. Above 0 it matches
        :func:`ewridge` with ``ridge_scale = "sum"``: it penalizes the
        intercept as well as slopes and fades as rows arrive. It is a
        statement about the units: ``delta = 1`` is one row in which every
        feature is 1 and the target is 0, which holds back a feature measured
        in ten-thousandths for a whole stream and pulls a target at a level
        of 100 toward 0 (*No prior*, below). Passing ``ridge`` raises
        ``TypeError`` pointing to ``delta``.
    ``coef_prior``
        Initial prior coefficients to shrink toward: one finite vector per
        target in raw feature units, length ``len(features) +
        fit_intercept``, counted as ``delta`` rows (default ``1.0`` then).
        Default ``None``.
    ``constraints``
        Linear equality constraints ``(R, r)`` enforcing
        ``R @ beta_slopes = r`` with ``R`` full row rank of shape
        ``(q, len(features))`` (``1 <= q <= len(features)``) and ``r`` of
        length ``q`` (intercept unconstrained). Default ``None``. When
        ``R A R'`` is singular at solve time, the constrained fit is withheld;
        ``se_coef``, ``error_inflation``, and ``support_coef`` use the
        projected covariance ``A - A R' (R A R')^-1 R A``.

    .. rubric:: Output

    One output column named after the spec containing a struct with the fields
    below. See `docs/OUTPUTS.md#rls
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#rls>`_ for
    exact types and null rules:

    ``pred_<t>``, ``resid_<t>``
        Per-target out-of-sample prediction and residual ``y - pred`` where
        the target is non-null.
    ``weight_sum``
        Total decayed weight seen before the current row and before the
        current row's decay.
    ``settled_frac``
        Fraction of steady-state weight reached under decay before the row.
    ``withheld_reason``
        Reason predictions were withheld on this row, or null when served
        (:mod:`rheon.spec`).
    ``coef``
        Per-target coefficients in raw feature units after the row update
        (intercept first when enabled, then features; see :func:`coef_index`).

    Enabled diagnostic switches append their shared fields (:mod:`rheon.spec`).

    .. rubric:: Raises

    In addition to the shared builder checks (:mod:`rheon.spec`):

    - ``TypeError`` if ``ridge`` is passed (use ``delta`` instead).
    - ``ValueError`` if ``delta`` is non-finite or below 0, if ``coef_prior``
      has the wrong vector count, wrong length, or non-finite entries or is
      given with ``delta = 0``, or if
      ``constraints`` has the wrong shape, non-finite entries, or rank
      deficiency.

    .. rubric:: Update equation

    Let ``w`` be the row weight, ``λ`` the decay across the capped clock step
    ``Δclock``, ``z`` the feature vector with leading ``1`` under
    ``fit_intercept``, and ``beta0_j`` target ``j``'s ``coef_prior`` (``0`` if
    unset):

    .. code-block:: text

        A <- λ * A + w * z z'          b_j <- λ * b_j + w * y_j * z        beta_j = A^-1 b_j
        A_0 = delta * I                b_0j = delta * beta0_j        both 0 by default

        λ = 0.5 ** (Δclock / half_life)      (or lam ** Δclock)
          = L / n                            where that takes n through L

        n = the learned rows' decayed weight over their decayed mean weight
        L = min(f / 4, (n_kish - 1) / 2)     f = k_total less the constraints

    ``n`` is the count of rows the fit still holds and ``n_kish`` Kish's size
    of them. ``A``, ``b_j`` and the prior in them decay by the one ``λ``.
    ``weight_sum`` decays by the first line's, to no less than the fit's own
    weight. On an even clock at equal weights, only a step longer than those
    before it reaches the second line (*Long gaps*, below).

    Rheon maintains the upper-triangular Cholesky factor ``R`` of ``A = R'R``
    and transformed right-hand side ``u_j = R^-T b_j``, folding each row in
    via Givens rotations and solving for ``beta_j`` by back-substitution.

    .. rubric:: Examples

    Fit a plane with no decay and print the recovered coefficients:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(2)
        x0, x1 = rng.standard_normal(2_000), rng.standard_normal(2_000)
        y = 1.0 + 2.0 * x0 - 0.5 * x1 + 0.3 * rng.standard_normal(2_000)
        pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("plane.parquet")

        rls = rp.spec.rls(
            "rls", targets=["y"], features=["x0", "x1"], half_life=float("inf"),
        )
        bank = rp.ModelBank([rls])
        bank.fit(pl.scan_parquet("plane.parquet"))  # learn every row, keep no output
        print("planted: intercept 1.00, x0 2.00, x1 -0.50")
        for r in bank.coef().iter_rows(named=True):
            print(f"{r['term']}: {r['coef']:.2f}")

    .. code-block:: text

        planted: intercept 1.00, x0 2.00, x1 -0.50
        intercept: 1.02
        x0: 2.00
        x1: -0.50

    .. rubric:: See also

    - :func:`ewridge` — matching fit under ``ridge_scale = "sum"``, plus a
      mean-scale default ridge that never fades.
    - :func:`huber` — robust Huber regression supporting ``ridge_scale = "sum"``.
    - :func:`kalman` — state-space regression for random-walk coefficients.

    .. rubric:: Notes

    **No prior.** The default fit is unchanged, but for rounding, by the units
    of the features, of the target and of the weights. A feature the rows say
    nothing about, one that has held one value since the start or is a
    combination of those before it, has a coefficient of 0 and a null
    ``se_coef``, and the intercept or the others carry its part. It is tested
    on each row: what is left of the feature's value, once the features before
    it are taken out, counts as rounding where it is within the rounding of
    the rows behind the fit. That is about ``8 * j * n`` units in the last
    place of the most such a row could hold, for the ``j``-th coefficient and
    ``n`` rows held. The model keeps ``n`` in its state as the rows whose
    rounding its sums still carry, ``n W / (W + w) + 1`` after a row of weight
    ``w`` beside a held weight ``W``: a gap in the clock takes the weight and
    leaves the rounding. With 100 rows held a feature is read down to a spread
    of about ``1e-12`` of its level. On the first row that moves such a feature,
    that row alone sets its slope. A feature held at one value for some 2,100
    half-lives has no digit of its slope left, and is then such a feature too.

    **Square-root stability.** Unlike the textbook inverse-covariance ``P``
    recursion—which loses symmetry under rounding and can collapse a direction
    to zero on an extreme row—the Givens square-root form keeps ``R'R``
    symmetric positive definite and loses half as many digits on collinear
    designs as forming ``X'X``. Its coefficients agree with :func:`ewridge`
    under ``ridge_scale = "sum"`` solved every row to better than ``1e-9``.

    **Long gaps.** Decay scales ``A`` and ``b_j`` alike, preserving
    coefficients while reducing precision. Decaying ``A`` all the way to zero
    over a multi-half-life gap would let the first ``f`` post-gap rows
    interpolate noise, so the clock step stops decaying at
    ``L = min(f / 4, (n_kish - 1) / 2)`` (a quarter row per free coefficient),
    bounding post-gap variance inflation while letting ``f`` new rows outweigh
    the old fit five-to-one if coefficients shifted. Use a lower ``gap_cap`` to
    retain more pre-gap precision, or ``session_gap="reset"`` to discard it.
    On an even clock with equal weights, ``L`` is never reached; on highly
    irregular steps or weights with a very short ``half_life``, ``L`` modestly
    lengthens effective memory.

    **A feature that goes quiet.** While a feature holds one value, the
    information that tells its slope from the intercept decays with nothing to
    renew it. By default the slope stays where it was: both of its sums decay
    alike, and rounding is kept out of them. Once the feature moves again the
    old slope counts for what is left of it, which after many half-lives is
    nothing, and the first rows set it afresh. With a ``delta`` above 0 the
    rounding is not kept out, and after roughly 40–60 half-lives the slope
    wanders wildly until the feature moves again (covariance wind-up). There,
    prefer :func:`ewridge` with its permanent mean-scale ridge.
    """
    model: dict[str, Any] = {"type": "rls", "delta": delta, "coef_prior": coef_prior}
    if constraints is not None:
        model["constraints"] = _constraints_table(constraints)
    return _common(name, model, targets=targets, features=features, **common)


@_checked
def lasso(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    penalties: list[float],
    l1_ratio: float | None = None,
    select_half_life: float | Duration | None = None,
    solve_every: float | Duration | None = None,
    max_rows_between_solves: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    snapshot_every: float | Duration | None = None,
    max_rows_between_snapshots: int | None = None,
    window_budget: dict[Literal["thin", "refuse"], float] | None = None,
    max_iter: int | None = None,
    tol: float | None = None,
    target_gaps: Literal["own_rows", "pairwise"] = "own_rows",
    positive: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Fit an exponentially weighted lasso or elastic-net path with online penalty selection.

    Reach for ``lasso`` when you want exact zero slopes on a mean-scale L1
    penalty that stays invariant to stream weight and row density: every point
    on the path is predicted in parallel and ``penalty_selected_<t>`` tracks
    the lowest exponentially weighted out-of-sample squared error. Use
    :func:`ewridge` for dense ridge fits, and :func:`ftrl` for sparse logistic
    models on 0/1 targets.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, ``group``, and diagnostic switches) are documented in
    :mod:`rheon.spec`.

    ``penalties``
        Required non-empty list of strictly decreasing finite penalties
        (``>= 0``). Each penalty defines a grid point emitting
        ``pred_<t>__p<penalty>`` (a single-element list omits the suffix). The
        L1 part has the target's units; the L2 part is dimensionless.
    ``l1_ratio``
        L1 share of the penalty in ``[0, 1]``. Default ``1.0`` (pure lasso);
        values below ``1.0`` fit an elastic net.
    ``select_half_life``
        Half-life in clock units (above 0, or ``inf``) for the EW
        out-of-sample squared error ranking the path. Defaults to the spec's
        ``half_life``. ``penalty_selected_<t>`` reports the winner chosen
        before the current row (defaulting to the last penalty before scoring
        begins; ties keep the first penalty in list order).
    ``solve_every``
        Solve cadence in clock units, at least 0 (as in :func:`ewridge`). A
        target's first solve triggers once its decayed Kish sample size
        reaches ``k + fit_intercept`` unless scheduled sooner.
    ``max_rows_between_solves``
        Maximum learned rows between path solves, at least 1. Default
        ``None``.
    ``window_size``
        Hard lookback window in clock units, finite and above 0 (as in
        :func:`ewridge`). Both the Gram sums and penalty-selection errors are
        cut at the hard window, so inactive features can drop to exact zero
        when old regimes age out. Default ``None``.
    ``closed``
        Boundary rule for rows exactly ``window_size`` old: ``"right"``
        (default) or ``"both"`` (refused without ``window_size``). ``"left"``
        and ``"none"`` are refused.
    ``snapshot_every``
        Minimum clock spacing in clock units between hard-window snapshots,
        finite and at least 0 (as in :func:`ewridge`). Default ``None``.
        Refused without ``window_size``.
    ``max_rows_between_snapshots``
        Maximum rows between hard-window snapshots, at least 1. Default
        ``None``. Refused without ``window_size``.
    ``window_budget``
        Per-ring memory cap in MiB for hard-window snapshots
        (``{"thin": mib}`` or ``{"refuse": mib}``; default 256 MiB refuse
        cap). Refused without ``window_size``.
    ``max_iter``
        Maximum coordinate-descent sweeps per solve, at least 1. Default
        ``100`` (each penalty warm-started from its own previous solve, or from
        the penalty before it; see Notes).
        Non-convergent solves increment
        :meth:`rheon.polars.ModelBank.solve_failures` once past initial
        rank warm-up.
    ``tol``
        Relative stopping tolerance on standardized coordinate moves, finite
        and above 0. Default ``1e-10`` (stops when no standardized slope moves
        by more than ``tol * max(s_y, max(|c_i|))``).
    ``target_gaps``
        How missing targets affect feature correlations: ``"own_rows"``
        (default) or ``"pairwise"``, as in :func:`ewridge`.
    ``positive``
        Constrain all slopes to be non-negative (intercept unconstrained),
        matching scikit-learn's ``Lasso(positive=True)``. Default ``False``.

    .. rubric:: Output

    One output column named after the spec containing a struct with the fields
    below. See `docs/OUTPUTS.md#lasso
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#lasso>`_ for
    exact types and null rules:

    ``pred_<t>``, ``resid_<t>``
        Per-target out-of-sample prediction and residual ``y - pred`` where
        the target is non-null (suffixed ``__p<penalty>`` when two or more
        penalties are given).
    ``penalty_selected_<t>``
        Per-target penalty currently selected before this row based on lowest
        EW out-of-sample squared error.
    ``weight_sum``
        Total decayed weight seen before the current row and before the
        current row's decay.
    ``settled_frac``
        Fraction of steady-state weight reached under decay before the row.
    ``withheld_reason``
        Reason predictions were withheld on this row, or null when served
        (:mod:`rheon.spec`).
    ``coef``
        Per target and penalty grid point, intercept (when enabled) followed
        by one entry per feature (:func:`coef_index`).

    Enabled diagnostic switches append their shared fields (:mod:`rheon.spec`).
    :meth:`rheon.polars.ModelBank.gram` exports the underlying running sums.

    .. rubric:: Raises

    In addition to the shared builder checks (:mod:`rheon.spec`), raises
    ``ValueError`` for:

    - empty, non-decreasing, negative, or non-finite ``penalties``;
    - ``l1_ratio`` outside ``[0, 1]``, ``select_half_life <= 0``, ``tol``
      non-finite or ``<= 0``, ``max_iter < 1``, ``solve_every < 0``, or
      ``max_rows_between_solves < 1``;
    - unknown ``target_gaps``;
    - invalid ``window_size``, ``closed``, ``snapshot_every``,
      ``max_rows_between_snapshots``, or ``window_budget``, or window-only
      parameters without ``window_size``;
    - ``emit_error_inflation``, ``emit_influence``, ``emit_se_coef``, or
      ``emit_robust_se`` (not defined for sparse lasso estimates).

    .. rubric:: Update equation

    Running sums match :func:`ewridge`. On each solve, let ``C`` be the
    feature correlation matrix (or RMS-scaled second-moment matrix without an
    intercept), ``s_i`` feature ``i``'s standard deviation (or RMS),
    ``c_i = cov(x_i, y) / s_i``, and ``b_i = beta_i * s_i``. For each penalty
    ``l`` in ``penalties``, cyclic coordinate descent sweeps:

    .. code-block:: text

        rho_i = c_i - sum_{j != i} C_ij b_j
        b_i   = soft(rho_i, l * l1_ratio) / (C_ii + l * (1 - l1_ratio))
        soft(v, t) = sign(v) * max(|v| - t, 0)

    Under ``positive = True``, ``soft(rho_i, t)`` is replaced by
    ``max(rho_i - t, 0)``. Coefficients unscale via ``beta_i = b_i / s_i`` and
    ``beta_0 = ybar - m . beta``. Each penalty warm-starts from its own prior
    solution where ``C`` tells every feature apart (its smallest eigenvalue,
    with ``l * (1 - l1_ratio)`` added, is above about ``1e-8``). There the
    optimum is one point and the start only saves sweeps. On fewer rows than
    features, or with a repeated feature, it may not be. Each penalty then
    starts from the one before it in the path, as every penalty does on the
    first solve. Under a ``window_size`` the path's first penalty is reached
    from 0 (*Where a windowed solve starts*), so that nothing of a row the
    window has dropped stays in the fit, and from its own prior solution
    without one.

    .. rubric:: Examples

    Fit a sparse target on four features where only ``x0`` and ``x1`` carry
    signal, printing slopes across two penalties:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(6)
        x = rng.standard_normal((5_000, 4))
        y = 2.0 * x[:, 0] - 1.0 * x[:, 1] + rng.standard_normal(5_000)
        frame = pl.DataFrame({f"x{i}": x[:, i] for i in range(4)} | {"y": y})
        frame.write_parquet("sparse.parquet")

        las = rp.spec.lasso(
            "las", targets=["y"], features=["x0", "x1", "x2", "x3"], half_life=float("inf"),
            penalties=[0.1, 0.01],                # decreasing; every point is predicted
        )
        bank = rp.ModelBank([las])
        bank.fit(pl.scan_parquet("sparse.parquet"))  # learn every row, keep no output
        print("planted: x0 2, x1 -1, x2 0, x3 0")
        slopes = bank.coef().filter(pl.col("term") != "intercept")
        wide = slopes.pivot(on="term", index="penalty", values="coef")
        for r in wide.iter_rows(named=True):
            found = ", ".join(f"{t} {r[t]:.2f}" for t in ["x0", "x1", "x2", "x3"])
            print(f"penalty {r['penalty']:g}: {found}")

    .. code-block:: text

        planted: x0 2, x1 -1, x2 0, x3 0
        penalty 0.1: x0 1.87, x1 -0.90, x2 0.00, x3 0.00
        penalty 0.01: x0 1.96, x1 -0.99, x2 -0.01, x3 -0.00

    .. rubric:: See also

    - :func:`ewridge` — dense ridge regression on the same running sums.
    - :func:`rheon.gram.lasso_path` — offline coordinate-descent path from an exported Gram.
    - :func:`ftrl` — O(k) sparse logistic or linear regression.

    .. rubric:: Notes

    **Scaling and units.** Because the target is centered but unscaled,
    ``l * l1_ratio`` carries the target's units while ``l * (1 - l1_ratio)``
    is dimensionless. For a pure lasso (``l1_ratio = 1.0``), multiplying both
    ``y`` and ``penalties`` by a power of two scales predictions and
    coefficients by the same factor to the bit.

    **Penalty selection.** Out-of-sample errors start scoring once a target's
    decayed Kish sample size reaches ``k + fit_intercept`` (independent of
    ``min_weight`` so gating does not alter the chosen path). Zero-weight rows
    add no error; under ``embargo`` or ``label_clock``, rows are scored at
    label release using the predictions served at arrival.

    **Coordinate-descent convergence.** Cyclic descent contracts error along
    correlated pairs at rate ``rho^2`` per sweep (roughly ``kappa / 4`` sweeps
    per e-fold for condition number ``kappa``). Where sweeping on would cost
    more than solving for it, a solve moves straight to the minimum over the
    nonzero slopes ``A``,

    .. code-block:: text

        (C_AA + l * (1 - l1_ratio) * I) z = c_A - l * l1_ratio * sign(b_A)

    or, where a slope would change sign on the way, to the least point of the
    objective on the line there. Sweeps go on after it. Neither raises the
    objective, and the stopping rule stays the sweeps': no slope is ``tol``
    times the target's spread from its own optimum given the others. The move
    is made only where ``C`` tells every feature apart. Fewer rows than
    features, or one pair of features whose correlation is within about
    ``1e-8`` of 1, turns it off for the whole solve, so slopes on other
    correlated features can stop short of their optimum too. Drop one of the
    pair, or raise ``max_iter``, if ``solve_failures`` rises. Sweeps hitting
    ``max_iter`` while Kish sample size is below the Marchenko-Pastur
    feasibility floor (roughly ``2.3 * k`` at 100 sweeps, or ``1.25 * k`` at
    1,000 sweeps) are not counted as failures unless steady-state decay or a
    hard window caps effective sample size below that floor permanently, or
    ``max_iter < ln(1 / tol) / 2``.

    **Small penalties on few rows and windowed warm starts.** Near ``n ≈ k``
    (a short ``window_size`` with many features), tiny penalties approach
    unregularized interpolation and suffer unbounded prediction error—a
    property of the objective rather than solver failure; use larger penalties,
    a longer window, or a decreasing path with ``penalty_selected_<t>``. Under
    ``window_size``, when ``C`` is rank-deficient, the first penalty starts
    from the null-slope penalty along geometric steps ``l * 3^j`` so exited
    rows cannot linger in a non-unique solution; starting ``penalties`` at a
    large value avoids those extra descents.
    """
    model: dict[str, Any] = {
        "type": "lasso",
        "penalties": penalties,
        "l1_ratio": l1_ratio,
        "select_half_life": select_half_life,
        "solve_every": solve_every,
        "max_rows_between_solves": max_rows_between_solves,
        "max_iter": max_iter,
        "tol": tol,
        "target_gaps": target_gaps,
        "window_size": window_size,
        "closed": closed,
        "snapshot_every": snapshot_every,
        "max_rows_between_snapshots": max_rows_between_snapshots,
        "window_budget": window_budget,
        "positive": True if positive else None,
    }
    skipped = _SKIPPED_WHEN_ABSENT["lasso"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    return _common(name, model, targets=targets, features=features, **common)


@_checked
def ew_cov(
    name: str,
    *,
    features: list[str],
    stats: list[
        Literal[
            "mean",
            "var",
            "std",
            "cov",
            "raw_cov",
            "corr",
            "partial_corr",
            "mahal",
            "loglik",
            "lag_corr",
            "shrinkage",
        ]
    ]
    | None = None,
    bias: bool = False,
    precision_prior: float | None = None,
    mahal_quantiles: list[float] | None = None,
    pca: int | None = None,
    pca_every: float | Duration | None = None,
    max_rows_between_pcas: int | None = None,
    lags: list[int] | None = None,
    gram_threads: int | Literal["auto"] | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    snapshot_every: float | Duration | None = None,
    max_rows_between_snapshots: int | None = None,
    window_budget: dict[Literal["thin", "refuse"], float] | None = None,
    shrinkage: Literal["ledoit_wolf", "oas"] | float | None = None,
    shrinkage_target: Literal["diagonal", "identity"] | list[list[float]] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Track exponentially weighted moments, correlations, precision statistics, and PCA.

    Reach for ``ew_cov`` when you need online means, variances, correlations,
    partial correlations, Mahalanobis distances, shrinkage covariances, or
    principal components read strictly before each row without lookahead. It
    takes no target: use :func:`ewridge` for regression on the same running
    co-moments, :func:`marginal` for screening thousands of features against a
    few targets, and :func:`rcov` for microstructure-noise-robust realized
    covariance.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group``) are documented in :mod:`rheon.spec`. This
    model takes no ``targets``, ignores ``fit_intercept``, and refuses
    residual diagnostics (``emit_sigma``, ``emit_metrics``, ``conformal``,
    ``emit_drift``, etc.) as well as ``coef_every`` and
    ``max_rows_between_coefs``.

    ``stats``
        List of statistics to emit per row from ``"mean"``, ``"var"``,
        ``"std"``, ``"cov"``, ``"raw_cov"``, ``"corr"``, ``"partial_corr"``,
        ``"mahal"``, ``"loglik"``, ``"lag_corr"``, and ``"shrinkage"``.
        Default ``["mean", "std", "corr"]`` (single-feature specs must omit
        two-column stats ``"cov"``, ``"corr"``, and ``"partial_corr"``).
        Passing ``[]`` emits only ``weight_sum``, ``settled_frac``, and
        ``withheld_reason`` while updating state for
        :meth:`rheon.polars.ModelBank.gram` and
        :meth:`rheon.polars.ModelBank.describe`. ``"partial_corr"``,
        ``"mahal"``, and ``"loglik"`` require ``precision_prior``;
        ``"lag_corr"`` requires ``lags``; ``"shrinkage"`` requires
        ``shrinkage``.
    ``bias``
        Whether to omit Bessel's Kish-sample-size correction on ``var``,
        ``std``, and ``cov``. Default ``False`` multiplies centered moments by
        ``W^2 / (W^2 - Q)`` (matching Polars ``ewm_var`` / ``ewm_std`` with
        ``adjust=True`` and emitting null on a single row); ``True`` emits the
        raw weighted means as stored in :meth:`rheon.polars.ModelBank.gram`.
    ``precision_prior``
        Fading diagonal ridge (in squared feature units, finite and above 0)
        making the precision matrix ``P`` invertible when ``"partial_corr"``,
        ``"mahal"``, or ``"loglik"`` is requested. Default ``None`` (no ridge,
        no matrix inversion).
    ``mahal_quantiles``
        Quantile levels in ``(0, 1)`` tracking online EW quantiles
        ``mahal_q<p>`` of past Mahalanobis distances (within ``tanh(1/128)``,
        about 0.78%, of exact). Requires ``"mahal"`` in ``stats``; refused
        beside ``window_size``. Default ``None``.
    ``pca``
        Number of leading covariance principal components to track
        (``1 <= pca <= len(features)``), emitting ``pc<j>_var``,
        ``pc<j>_share``, ``pc<j>_loading_<feature>``, and ``pc<j>_score`` with
        sign continuity across refreshes. Default ``None`` (off).
    ``pca_every``
        Minimum clock spacing in clock units (finite and at least 0, or a
        duration string on a temporal clock) between O(k^3) PCA refreshes.
        Default ``None`` refreshes every row unless ``max_rows_between_pcas``
        is set. Refused without ``pca``.
    ``max_rows_between_pcas``
        Maximum learned rows between PCA refreshes, at least 1. Default
        ``None``. Refused without ``pca``.
    ``lags``
        Strictly increasing positive row lags (``1 <= lag <= 2^20``, or
        bounded by ``max_state_bytes``) for lagged cross-moments within each
        group. Add ``"lag_corr"`` to ``stats`` to emit ``k^2`` fields
        ``lag_corr_l<l>_<a>_<b>`` per lag, or read ``lag_comoments`` from
        :meth:`rheon.polars.ModelBank.gram`. Default ``None``. Refused beside
        ``window_size``.
    ``gram_threads``
        Maximum bank threads (integer ``>= 1`` or ``"auto"``) used to update
        the ``k x k`` co-moments, as in :func:`ewridge`. Default ``"auto"``.
        Outputs are bit-identical across thread counts.
    ``window_size``
        Hard lookback window in clock units, finite and above 0 (as in
        :func:`ewridge`). Rows older than ``window_size`` drop out completely
        while remaining weights stay exponential. Default ``None``. Refused
        beside ``lags``, ``mahal_quantiles``, or ``shrinkage = "ledoit_wolf"``.
    ``closed``
        Boundary rule for rows exactly ``window_size`` old: ``"right"``
        (default) or ``"both"`` (refused without ``window_size``). ``"left"``
        and ``"none"`` are refused.
    ``snapshot_every``
        Minimum clock spacing in clock units between hard-window snapshots,
        finite and at least 0 (as in :func:`ewridge`). Default ``None``.
        Refused without ``window_size``.
    ``max_rows_between_snapshots``
        Maximum rows between hard-window snapshots, at least 1. Default
        ``None``. Refused without ``window_size``.
    ``window_budget``
        Per-ring memory cap in MiB for hard-window snapshots
        (``{"thin": mib}`` or ``{"refuse": mib}``; default 256 MiB refuse
        cap). Refused without ``window_size``.
    ``shrinkage``
        Covariance shrinkage intensity toward ``shrinkage_target``:
        ``"ledoit_wolf"``, ``"oas"``, or a fixed float in ``[0, 1]``. Default
        ``None`` (no shrinkage). Applies to ``var``, ``std``, ``cov``,
        ``corr``, ``partial_corr``, ``mahal``, and PCA while leaving ``mean``
        unchanged. ``"ledoit_wolf"`` is refused beside ``window_size``.
    ``shrinkage_target``
        Target matrix ``T`` for ``(1 - s) C + s T`` when ``shrinkage`` is set:
        ``"diagonal"`` (default, ``T = diag(C)`` with ``s`` estimated on the
        correlation matrix ``R``, keeping feature variances intact and
        preserving per-feature scale equivariance), ``"identity"``
        (``T = (tr(C) / p) * I`` in raw feature units matching scikit-learn's
        ``LedoitWolf`` / ``ShrunkCovariance``), or a symmetric positive
        semidefinite ``k x k`` matrix (allowed only with a fixed float
        ``shrinkage``). Refused without ``shrinkage``.

    .. rubric:: Output

    One output column named after the spec containing a struct with the fields
    below, all read strictly before the row is learned. See
    `docs/OUTPUTS.md#ew_cov
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#ew_cov>`_
    for exact types and null rules:

    ``mean_<column>``, ``var_<column>``, ``std_<column>``
        Per-feature mean, variance, and standard deviation when requested in
        ``stats``.
    ``cov_<column>_<column>``, ``corr_<column>_<column>``, ``partial_corr_<column>_<column>``
        Unordered feature-pair (``i < j``) covariance, correlation, and
        partial correlation when requested in ``stats``.
    ``raw_cov_<column>_<column>``
        Uncentered second moment ``E_w[x_i x_j]`` for all ``i <= j``
        (diagonals included) when ``"raw_cov"`` is in ``stats``.
    ``lag_corr_l<l>_<a>_<b>``
        Ordered-pair lagged correlation at lag ``l`` when ``"lag_corr"`` is
        in ``stats``.
    ``mahal``, ``mahal_q<p>``, ``loglik``
        Mahalanobis distance, online distance quantiles, and Gaussian
        log-density under the regularized covariance when requested.
    ``shrinkage``
        Shrinkage intensity ``s`` applied on this row when ``"shrinkage"`` is
        in ``stats``.
    ``pc<j>_var``, ``pc<j>_share``, ``pc<j>_loading_<feature>``, ``pc<j>_score``
        Principal component eigenvalue, variance share, unit loadings, and
        row projection score under ``pca``.
    ``weight_sum``
        Total decayed weight seen before the current row and before the
        current row's decay.
    ``settled_frac``
        Fraction of steady-state weight reached under decay before the row.
    ``withheld_reason``
        Reason statistics were withheld on this row, or null when served
        (:mod:`rheon.spec`).

    ``min_weight`` defaults to ``len(features) + 1`` and is floored at ``2``
    internally (withholding earlier rows as ``below_min_weight``).
    :meth:`rheon.polars.ModelBank.gram` exports ``means``, ``comoments``,
    ``lags``, ``lag_comoments``, and ``n_kish``; closed groups write the same
    moments (plus ``eig_vals`` and ``eig_vecs`` under ``pca``) to
    :meth:`rheon.polars.ModelBank.closed_groups`.

    .. rubric:: Raises

    In addition to the shared builder checks (:mod:`rheon.spec`):

    - ``TypeError`` if ``targets`` is passed.
    - ``ValueError`` for unknown or duplicate ``stats`` entries, two-column
      stats on one feature, ``"partial_corr"`` / ``"mahal"`` / ``"loglik"``
      without ``precision_prior``, ``"lag_corr"`` without ``lags``, or
      ``"shrinkage"`` without ``shrinkage``;
    - ``ValueError`` for invalid ``precision_prior``, ``lags``,
      ``mahal_quantiles``, ``pca``, ``pca_every``, ``max_rows_between_pcas``,
      ``gram_threads``, ``window_size``, ``closed``, ``snapshot_every``,
      ``max_rows_between_snapshots``, ``window_budget``, ``shrinkage``, or
      ``shrinkage_target``;
    - ``ValueError`` for residual diagnostics or ``coef_every``.

    .. rubric:: Update equation

    Let ``w`` be the row weight, ``λ = 0.5 ** (Δclock / half_life)`` (or
    ``lam ** Δclock``) the decay across capped step ``Δclock``, and ``x`` the
    feature vector. Welford updates maintain weight ``W``, squared-weight sum
    ``Q``, mean ``m``, and centered co-moments ``C``:

    .. code-block:: text

        W'    = λ * W + w
        Q'    = λ^2 * Q + w^2
        a     = λ * W / W'        b = w / W'
        delta = x - m
        m'    = m + b * delta
        C'_ij = a * C_ij + a * b * delta_i * delta_j

        c     = W^2 / (W^2 - Q)   (1 under bias=True)
        var_i = c * C_ii          std_i = sqrt(var_i)        cov_ij = c * C_ij
        corr_ij = C_ij / sqrt(C_ii * C_jj)                   raw_cov_ij = C_ij + m_i * m_j

    With regularized precision ``P = (c * (C + s_p * precision_prior * I))^-1``
    (``s_p`` starting at 1 and multiplying by ``a`` each row) and lagged
    co-moments ``C_l``:

    .. code-block:: text

        partial_corr_ij = -P_ij / sqrt(P_ii * P_jj)
        mahal           = sqrt((x - m)' P (x - m))
        loglik          = -0.5 * (k * ln(2 pi) + ln|S| + (x - m)' P (x - m))
        C_l'            = a * C_l + a * b * (x_t - m) (x_{t-l} - m)'

    Under ``shrinkage``, every second moment uses ``C_s = (1 - s) C + s T``
    with Kish sample size ``n = W^2 / Q``. Under ``shrinkage_target = "diagonal"``
    (``T = diag(C)``, ``q`` positive-variance features, ``R_off2 = sum_{i!=j} r_ij^2``,
    ``F_off = sum_{i!=j} E_w[z_i^2 z_j^2]``) and ``shrinkage_target = "identity"``
    (``T = mu * I``, ``mu = tr(C) / p``, ``F = E_w[||x - m||^4]``):

    .. code-block:: text

        # shrinkage_target = "diagonal" (default):
        s_lw  = clamp((F_off - R_off2) / (n * R_off2), 0, 1)         (0 if R_off2 == 0)
        s_oas = min((q * (q - 1) + R_off2) / ((n + 1) * R_off2), 1)
        # shrinkage_target = "identity":
        delta_s = (||C||_F^2 - p * mu^2) / p
        beta    = min(max((F - ||C||_F^2) / (p * n), 0), delta_s)
        s_lw    = beta / delta_s                                     (0 if beta or delta_s == 0)
        alpha   = ||C||_F^2 / p^2
        s_oas   = min(((1 - 2/p) * alpha + mu^2) / ((n + 1 - 2/p) * (alpha - mu^2 / p)), 1)

    .. rubric:: Examples

    Recover planted standard deviation and correlation from two correlated
    columns:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(5)
        a, b = rng.standard_normal(10_000), rng.standard_normal(10_000)
        x0 = 2.0 * a                                    # spread 2
        x1 = 0.6 * a + 0.8 * b                          # correlation 0.6 with x0
        pl.DataFrame({"x0": x0, "x1": x1}).write_parquet("pair.parquet")

        mv = rp.spec.ew_cov(
            "mv", features=["x0", "x1"], half_life=float("inf"),
            stats=["std", "corr"],                      # std_x0, std_x1 and corr_x0_x1
        )
        out = pl.scan_parquet("pair.parquet").rheon.fit_predict([mv]).collect().unnest("mv")
        last = out.row(-1, named=True)                  # read before the last row is learned
        print("planted: std_x0 2.00, corr 0.60")
        print(f"found: std_x0 {last['std_x0']:.2f}, corr {last['corr_x0_x1']:.2f}")

    .. code-block:: text

        planted: std_x0 2.00, corr 0.60
        found: std_x0 2.01, corr 0.60

    .. rubric:: See also

    - :func:`ewridge` — exponentially weighted regression on the same running co-moments.
    - :func:`marginal` — O(p * T) pairwise screening for thousands of features.
    - :func:`ew_class` and :func:`hmm` — Gaussian classifiers and HMMs on these moments.
    - :func:`rcov` — realized covariance robust to microstructure noise.
    - :meth:`rheon.polars.ModelBank.gram` — export the stored moments and lagged co-moments.

    .. rubric:: Notes

    **Shrinkage targets and estimators.** Under ``shrinkage_target = "diagonal"``
    (Schaefer and Strimmer 2005, Target D), diagonal self-variances are never
    shrunk and ``s`` is estimated on the off-diagonal correlation matrix ``R``
    (excluding constant features), keeping ``s``, ``corr``, ``partial_corr``,
    and ``mahal`` invariant to per-feature rescaling. Under
    ``shrinkage_target = "identity"``, eigenvalues shrink toward ``mu = tr(C) / p``
    (matching scikit-learn's ``LedoitWolf`` in raw units), which works best
    when all features share a common unit. ``"oas"`` implements Chen et al.
    (2010) Eq. 23 including its ``2 / p`` terms. Both estimators use Kish's
    effective sample size ``n = W^2 / Q`` (scale-invariant in row weights) and
    power-of-two rescaling on fourth moments to prevent overflow/underflow
    across extreme feature scales. ``"ledoit_wolf"`` keeps
    ``4 * p * (3 * p + 1)`` bytes of auxiliary third/fourth cross-moments
    under ``"diagonal"`` (``8 * (p + 1)`` under ``"identity"``), whereas
    ``"oas"`` adds only 8 bytes for ``n``.

    **Bias correction and PCA.** ``c = n / (n - 1)`` equals ``ddof = 1`` for
    unweighted rows without decay; it scales ``var``, ``cov``, ``pc<j>_var``,
    and the ridge on ``P`` (dividing ``mahal`` by ``sqrt(c)``) without
    changing ``corr``, variance shares, loadings, or scores. The PCA
    eigensolver uses a fixed parallel degree of eight so eigenvectors are
    bit-identical across thread counts, aligning each refreshed component
    within 90 degrees of its previous orientation (first refresh makes the
    largest-magnitude loading positive).

    **Lags and clock breaks.** Lagged cross-moments use the exact same
    ``a`` and ``b`` weights as contemporaneous co-moments, centered at the
    pre-row mean. The lag ring clears on any clock gap shortened by
    ``gap_cap`` or any session change, and zero-weight rows neither enter the
    ring nor advance clocks. Before ``l`` learned rows have accumulated,
    ``lag_corr`` reads ``0.0`` once ``min_weight`` is met.

    **Hard windows and threading.** Hard-window subtraction uses a ring of
    snapshots (``k^2 + k + 3`` doubles per snapshot) giving an exact window in
    ``[window_size - snapshot_every, window_size]`` clock units measured on
    the decayed clock; a gap longer than ``window_size`` empties the window
    and emits nulls until ``min_weight`` refills. Note that subtraction
    precision degrades if ``window_size`` is close to ``half_life`` (it is
    negligible at ``3 * half_life``). Per-row updates parallelize across bank
    threads above 725 features under ``gram_threads``; lagged updates always
    run single-threaded.
    """
    model: dict[str, Any] = {
        "type": "ew_cov",
        "stats": stats,
        "bias": bias,
        "precision_prior": precision_prior,
        "mahal_quantiles": mahal_quantiles,
        "pca": pca,
        "pca_every": pca_every,
        "max_rows_between_pcas": max_rows_between_pcas,
        "lags": lags,
        "gram_threads": gram_threads,
        "window_size": window_size,
        "closed": closed,
        "snapshot_every": snapshot_every,
        "max_rows_between_snapshots": max_rows_between_snapshots,
        "window_budget": window_budget,
        "shrinkage": shrinkage,
        "shrinkage_target": shrinkage_target,
    }
    # Written only when given, as the Rust spec skips them when absent.
    if gram_threads is None:
        del model["gram_threads"]
    if shrinkage is None:
        del model["shrinkage"]
    if shrinkage_target is None:
        del model["shrinkage_target"]
    targets = _mirror_target(name, "ew_cov", features, common, "its statistics are over")
    return _common(name, model, targets=targets, features=features, **common)


@_checked
def seqtest(
    name: str,
    *,
    targets: TargetList,
    a: str | None = None,
    b: str | None = None,
    a_suffix: str | None = None,
    b_suffix: str | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Run an anytime-valid sequential sign test by betting on a target or between two bank specs.

    Reach for ``seqtest`` when you want to monitor a target's sign—or test
    whether spec ``a`` beats spec ``b`` in out-of-sample error—and act at the
    first crossing without inflating type-I error from peeking. Use
    :func:`rheon.polars.eval.seqtest` on an in-memory DataFrame, and
    :func:`rheon.polars.eval.compare_specs` to summarize several specs across
    a completed run.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``group``, ``session``,
    ``restart_after_step_back``) are documented in :mod:`rheon.spec`. This
    model takes no ``features`` (TOML configs write ``features = []``),
    ignores ``fit_intercept``, defaults ``min_weight`` to ``0``, and refuses
    ``weight``, ``half_life``, ``lam``, and all residual diagnostics because
    forgetting losses would break the anytime validity guarantee. It resets on
    ``session_gap = "reset"``, steps back past ``restart_after_step_back``,
    and ``group_close = "session"``.

    ``a``, ``b``
        Names of two specs in the same bank to compare head-to-head on each
        target ``t`` using the sign of ``|resid_b| - |resid_a|`` (positive
        when ``a`` is closer under any monotone loss of ``|resid|``). Must be
        passed together; the bank executes ``a`` and ``b`` first and skips
        rows where either residual is null. Default ``None`` tests each
        target's own sign directly.
    ``a_suffix``, ``b_suffix``
        Optional grid suffixes selecting specific slots of ``a`` and ``b``
        (for example, ``a_suffix = "@h20"`` vs ``b_suffix = "@h400"`` on the
        same spec, or ``"__r0.1"`` for a ridge slot). Refused without ``a``
        and ``b``. Default ``None``.

    .. rubric:: Output

    One output column named after the spec containing a struct with the fields
    below, read before the current row is learned. See
    `docs/OUTPUTS.md#seqtest
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#seqtest>`_
    for exact types and null rules:

    ``log_e_pos_<t>``, ``log_e_neg_<t>``
        Log e-value wealth (``log E``) betting that target ``t`` is positive
        or negative (``0`` is no evidence; ``log(20)``, about ``3.0``, rejects
        at level ``0.05``).
    ``n_pos_<t>``, ``n_neg_<t>``
        Cumulative counts of positive and negative rows seen so far
        (``Int64``; zeros and nulls neither bet nor count).
    ``weight_sum``
        Total undecayed row count seen before the current row.
    ``settled_frac``
        Always null because nothing decays.
    ``withheld_reason``
        Null at default ``min_weight = 0``, or ``below_min_weight`` until a
        custom ``min_weight`` is reached.

    When comparing ``a`` and ``b``, the four per-target fields above are
    replaced by:

    ``log_e_a_<t>``, ``log_e_b_<t>``
        Log e-value wealth betting that ``a`` beats ``b`` or that ``b`` beats
        ``a``.
    ``wins_a_<t>``, ``wins_b_<t>``
        Counts of rows where ``a`` or ``b`` had strictly smaller ``|resid|``
        (``Int64``; ties and nulls count for neither).

    .. rubric:: Raises

    In addition to the shared builder checks (:mod:`rheon.spec`):

    - ``TypeError`` if ``features`` is passed.
    - ``ValueError`` for ``weight``, ``half_life``, or ``lam``; ``a`` without
      ``b`` (or vice versa); ``a_suffix`` / ``b_suffix`` without ``a`` and
      ``b``; or ``a`` and ``b`` naming the same spec with the same suffix or
      naming this spec itself.

    At bank construction, ``ValueError`` is raised if ``a`` or ``b`` is
    missing or is itself a ``seqtest``, lacks a compared target's residual,
    uses a formula target (materialize it first with
    :func:`rheon.polars.stream.with_windows`), or has a longer ``embargo`` or
    stricter ``label_clock`` than the test.

    .. rubric:: Update equation

    Each target maintains two wealth processes ``E_pos`` and ``E_neg``,
    initialized at ``1``. Reducing each non-null row to its sign
    ``s in {-1, 0, +1}`` with prior counts ``n_pos``, ``n_neg``, and
    ``n = n_pos + n_neg``:

    .. code-block:: text

        stake_pos = max(0, (n_pos - n_neg) / (n + 1))     E_pos *= 1 + stake_pos * s
        stake_neg = max(0, (n_neg - n_pos) / (n + 1))     E_neg *= 1 - stake_neg * s

    The two-sided e-value is ``(E_pos + E_neg) / 2``.

    .. rubric:: Examples

    Monitor a fair target alongside a slightly positive target and print the
    peak evidence and first crossing at level ``0.05``:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        fair = rng.standard_normal(2_000)              # positive half the time
        up = 0.2 + rng.standard_normal(2_000)          # positive 58% of the time
        pl.DataFrame({"fair": fair, "up": up}).write_parquet("signs.parquet")

        sign = rp.spec.seqtest("sign", targets=["fair", "up"])
        out = pl.scan_parquet("signs.parquet").rheon.fit_predict([sign]).collect()
        out = out.unnest("sign")
        for t in ["fair", "up"]:
            e = out[f"log_e_pos_{t}"]
            crossed = (e >= np.log(20)).arg_true()     # level 0.05
            first = crossed[0] if len(crossed) else None
            print(f"{t}: largest log_e_pos {e.max():.2f}, first row past log(20): {first}")

    .. code-block:: text

        fair: largest log_e_pos 0.51, first row past log(20): None
        up: largest log_e_pos 19.81, first row past log(20): 46

    .. rubric:: See also

    - :func:`rheon.polars.eval.seqtest` — equivalent Polars expression over an in-memory DataFrame.
    - :func:`rheon.polars.eval.compare_specs` — summary comparison across multiple bank specs.

    .. rubric:: Notes

    **Krichevsky-Trofimov stake.** ``(n_pos - n_neg) / (n + 1)`` equals
    ``2p - 1`` for the ``Beta(1/2, 1/2)`` posterior probability
    ``p = (n_pos + 1/2) / (n + 1)``, clipped at ``0`` so each process bets
    only in its tested direction.

    **Anytime validity.** Under the null hypothesis (conditional probability
    of a positive sign at most ``0.5`` given past rows), ``E_pos`` is a
    non-negative supermartingale starting at ``1``, so Ville's inequality
    guarantees ``P(max_t E_pos[t] >= 1 / alpha) <= alpha`` across all
    stopping times with no assumptions on magnitude, variance, or
    independence. Because only signs are tested, a series that is slightly
    positive 60% of the time and deeply negative 40% of the time still
    rejects the positive-sign null.
    """
    model: dict[str, Any] = {
        "type": "seqtest",
        "a": a,
        "b": b,
        "a_suffix": a_suffix,
        "b_suffix": b_suffix,
    }
    return _common(name, model, targets=targets, features=[], **common)


@_checked
def marginal(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    lags: list[int] | None = None,
    cross_lags: list[int] | None = None,
    serial_rule: Literal["truncated", "bartlett", "geometric"] | None = None,
    bins: int | None = None,
    bin_rule: Literal["quantile", "fixed"] | None = None,
    bin_warm_rows: int | None = None,
    bin_edges: dict[str, list[float]] | list[list[float]] | None = None,
    bin_budget: float | None = None,
    bin_stat: Literal["mean", "huber"] = "mean",
    bin_huber_delta: float | None = None,
    bin_refit_rows: int | None = None,
    refit_budget: float | None = None,
    bin_warm_span: float | Duration | None = None,
    bin_refit_span: float | Duration | None = None,
    shards: int | Literal["auto"] | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    snapshot_every: float | Duration | None = None,
    max_rows_between_snapshots: int | None = None,
    window_budget: dict[Literal["thin", "refuse"], float] | None = None,
    window_lags: bool = False,
    feature_moments: Literal["per_target", "shared"] = "per_target",
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Screen every feature against every target using pairwise exponentially weighted moments.

    Reach for ``marginal`` to screen thousands of features against a few
    targets in O(p * T) time per row instead of O((p + T)^2) for a full joint
    covariance, optionally adding lagged correlations, serial-dependence
    t-statistics, and nonlinear binned response curves. Use :func:`ew_cov` for
    a joint covariance over a smaller feature set, and :func:`ewridge` or
    :func:`lasso` for a multivariate regression.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group``) are documented in :mod:`rheon.spec`. This
    model makes no per-row prediction, ignores ``fit_intercept``, refuses all
    residual diagnostics, ``coef_every``, and ``max_rows_between_coefs``, and
    requires ``features`` and ``targets`` to be disjoint. ``min_weight``
    defaults to ``3`` (below a target's ``min_weight`` or ``min_settled_frac``,
    ``corr``, ``beta``, ``t_stat``, ``t_stat_serial``, lag correlations,
    ``phi_x`` / ``phi_y``, and split fields are null while raw moments and
    ``n_serial`` still report).

    ``lags``
        Strictly increasing positive learned-row lags (``1 <= lag <= 2^20``,
        or bounded by ``max_state_bytes``) for pairwise autocorrelations
        (``lag_corr_xx``, ``lag_corr_yy``) and cross-correlations
        (``lag_corr_xy``, ``lag_corr_yx``). Default ``None`` (no lags).
    ``cross_lags``
        Subset of ``lags`` (strictly increasing, or ``[]`` for none) at which
        to keep ``lag_corr_xy`` and ``lag_corr_yx`` while still computing
        autocorrelations at all ``lags`` for ``n_serial``. Default ``None``
        keeps cross terms at all ``lags``. Refused without ``lags``.
    ``serial_rule``
        Serial-dependence correction rule turning ``lags`` into effective
        sample size ``n_serial`` and ``t_stat_serial``: ``"truncated"`` (raw
        sum of lag products), ``"bartlett"`` (Newey-West linear taper
        ``1 - l / (L + 1)``), or ``"geometric"`` (exponential decay
        ``phi^l`` fitted on positive lag correlations, reporting ``phi_x`` and
        ``phi_y``). Default ``None``. Refused without ``lags``.
    ``bins``
        Number of bins (``>= 2``) for each feature's binned nonlinear response
        curve (``bin_edges``, ``bin_n``, ``bin_mean_y``, ``bin_var_y``) and
        best regression-stump cut (``split_gain``, ``split_at``,
        ``split_gain_t``). Default ``None`` (off). Refused beside
        ``bin_edges`` or ``window_size``.
    ``bin_rule``
        Edge-learning rule when ``bins`` is set: ``"quantile"`` (default,
        equal weight per bin, isolating point masses into dedicated bins) or
        ``"fixed"`` (equal widths across the observed warm-up range). Refused
        without ``bins`` or beside ``bin_edges``.
    ``bin_warm_rows``
        Number of learned rows buffered to fix bin edges once before
        replaying them into the histogram (``>= bins``). Default
        ``ceil(125 * bins^2 / 32)`` (capped to fit ``bin_budget`` with a
        warning). Refused without ``bins``, beside ``bin_edges``, or beside
        ``bin_warm_span``.
    ``bin_edges``
        Explicit fixed strictly increasing finite bin edges (dict keyed by
        feature name, or list of lists in ``features`` order), skipping warm-up
        so bins match across runs and groups. Refused beside ``bins``,
        ``bin_rule``, ``bin_warm_rows``, ``bin_warm_span``, or
        ``window_size``.
    ``bin_budget``
        Per-group, per-half-life memory cap in MiB for the warm-up buffer and
        histogram, above 0 or ``inf``. Default ``256.0``. Refused when neither
        ``bins`` nor ``bin_edges`` is set.
    ``bin_stat``
        Within-bin location estimator: ``"mean"`` (default, weighted mean) or
        ``"huber"`` (one-pass Huber M-location robust to outlier spikes).
        ``"huber"`` is refused without ``bins`` or ``bin_edges``.
    ``bin_huber_delta``
        Huber cutoff in units of the target's robust scale ``sigma_t`` when
        ``bin_stat = "huber"``, above 0 (``inf`` matches ``"mean"``). Default
        ``1.345``. Refused under ``bin_stat = "mean"``.
    ``bin_refit_rows``
        Number of positive-weight rows after which target scales and bin
        locations refit once to their converged Huber solution under
        ``bin_stat = "huber"``. Default ``max(500, 30 * max_bins)`` (``0``
        disables the refit). Refused under ``bin_stat = "mean"``,
        ``bin_huber_delta = inf``, or beside ``bin_refit_span``.
    ``refit_budget``
        Total memory cap in MiB across all groups' Huber refit buffers, above
        0 or ``inf``. Default ``320.0`` (groups exceeding the cap keep the
        one-pass fit with a readiness warning and increment
        ``refit_given_up`` in ``bank.summary()``). Refused under
        ``bin_stat = "mean"`` or ``bin_huber_delta = inf``.
    ``bin_warm_span``
        Bin edge warm-up duration in clock units (or rows without a clock, or
        a duration string such as ``"5m"`` on a temporal clock), replacing
        ``bin_warm_rows``. Buffered rows are capped by ``max_state_bytes``
        (default 256 KB per group, at most ``bin_budget``). Refused beside
        ``bin_warm_rows`` or ``bin_edges``.
    ``bin_refit_span``
        Huber bin refit window in clock units (or rows without a clock, or a
        duration string on a temporal clock), replacing ``bin_refit_rows``
        and bounded by ``max_state_bytes``. Runs once both the span elapses
        and bin edges are fixed. Refused beside ``bin_refit_rows``, under
        ``bin_stat = "mean"``, or under ``bin_huber_delta = inf``.
    ``shards``
        Parallel feature-range sharding across bank threads: positive integer
        or ``"auto"`` (never adds threads; bit-identical across shard counts).
        Default ``None`` runs on the group's thread.
    ``window_size``
        Hard lookback window in clock units, finite and above 0 (as in
        :func:`ewridge`). Cuts all pair moments (and lag moments when
        ``window_lags = True``) at the window boundary. Default ``None``.
        Refused beside ``bins``, ``bin_edges``, or
        ``feature_moments = "shared"``.
    ``closed``
        Boundary rule for rows exactly ``window_size`` old: ``"right"``
        (default) or ``"both"`` (refused without ``window_size``). ``"left"``
        and ``"none"`` are refused.
    ``snapshot_every``
        Minimum clock spacing in clock units between hard-window snapshots,
        finite and at least 0 (as in :func:`ewridge`). Default ``None``.
        Refused without ``window_size``.
    ``max_rows_between_snapshots``
        Maximum rows between hard-window snapshots, at least 1. Default
        ``None``. Refused without ``window_size``.
    ``window_budget``
        Per-ring memory cap in MiB for hard-window snapshots
        (``{"thin": mib}`` or ``{"refuse": mib}``; default 256 MiB refuse
        cap). Refused without ``window_size``.
    ``window_lags``
        Opt in to storing lagged moments inside hard-window snapshots when
        both ``window_size`` and ``lags`` are set (adds ``3 * (L + C) * p * T + 6 * L * T``
        doubles per snapshot, counted toward ``window_budget``). Default
        ``False``. Refused without both ``window_size`` and ``lags``.
    ``feature_moments``
        Whether feature means and variances are tracked per target
        (``"per_target"``, default, exact on missing targets) or shared once
        per feature across all learned rows (``"shared"``, faster and smaller
        for multi-target screens when target missingness is independent of
        features). Refused beside ``window_size``.

    .. rubric:: Output

    One output column named after the spec containing a struct with one field,
    ``weight_sum`` (total decayed weight seen before the current row and
    before the row's decay). See `docs/OUTPUTS.md#marginal
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#marginal>`_
    for its type. The per-pair screening table lives in state and is returned
    by :meth:`rheon.polars.ModelBank.marginal` (one row per
    ``(group, instance, feature, target)`` with moments, ``corr``, ``beta``,
    ``t_stat``, ``n_kish``, and any lag or bin columns); closed groups write
    the same table as ``pair_*`` list columns in
    :meth:`rheon.polars.ModelBank.closed_groups`.

    .. rubric:: Raises

    In addition to the shared builder checks (:mod:`rheon.spec`), raises
    ``ValueError`` for:

    - invalid ``bin_edges`` (missing/extra features, non-finite or
      non-increasing edges, or all features empty), invalid ``bins``
      (``< 2``), ``bin_warm_rows < bins``, or incompatible bin options;
    - empty or non-increasing ``lags``, lags outside ``[1, 2^20]`` (without
      ``max_state_bytes``), ``cross_lags`` or ``serial_rule`` without
      ``lags``, or cross lags not in ``lags``;
    - ``lags`` beside ``window_size`` without ``window_lags = True``, or
      ``window_lags = True`` without both;
    - invalid ``bin_budget`` or bin state exceeding ``bin_budget``;
    - ``bin_stat = "huber"`` without bins, or ``bin_huber_delta`` /
      ``bin_refit_rows`` / ``bin_refit_span`` / ``refit_budget`` under
      ``bin_stat = "mean"`` or ``bin_huber_delta = inf``;
    - invalid ``shards``, ``feature_moments``, ``serial_rule``, ``bin_rule``,
      ``bin_stat``, or ``feature_moments = "shared"`` beside ``window_size``;
    - invalid ``window_size``, ``closed``, ``snapshot_every``,
      ``max_rows_between_snapshots``, or ``window_budget``, or window-only
      parameters without ``window_size``.

    .. rubric:: Update equation

    Let ``w`` be the row weight and ``λ = 0.5 ** (Δclock / half_life)`` (or
    ``lam ** Δclock``) the decay across capped step ``Δclock``. On rows where
    target ``t`` is present (under ``feature_moments = "per_target"``), each
    pair updates via Welford weighted means:

    .. code-block:: text

        W'_t       = λ * W_t + w         a = λ * W_t / W'_t        b = w / W'_t
        Q'_t       = λ^2 * Q_t + w^2
        S'_yy      = a * S_yy      + a * b * (y_t - m_y)^2
        S'_xx[t,j] = a * S_xx[t,j] + a * b * (x_j - m_x[t,j])^2
        S'_xy[t,j] = a * S_xy[t,j] + a * b * (x_j - m_x[t,j]) * (y_t - m_y)
        m'         = m + b * (value - m)

    Null targets decay ``W_t`` and ``Q_t`` without updating moments; null
    features skip the row. Under ``feature_moments = "shared"``, ``m_x[j]``
    and ``S_xx[j]`` update once per feature across all learned rows and
    ``S_xy[t,j]`` centers ``x_j`` on the shared mean. Under
    ``bin_stat = "huber"``, each bin location ``m`` and Huber weight
    ``Omega`` update against target robust scale ``sigma_t`` (EW MAD over
    0.6745):

    .. code-block:: text

        c      = bin_huber_delta * sigma_t
        omega  = w * min(1, c / |y - m|)            Omega' = λ * Omega + omega
        m'     = m + (omega / Omega') * (y - m)

    .. rubric:: Examples

    Screen a linear feature ``x0``, noise ``x1``, and a nonlinear step feature
    ``x2`` whose correlation is zero but whose binned split gain catches the
    signal:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(4)
        x0, x1, x2 = rng.standard_normal((3, 5_000))
        y = 0.5 * x0 + np.where(np.abs(x2) > 1.0, 1.0, -0.5) + rng.standard_normal(5_000)
        pl.DataFrame({"x0": x0, "x1": x1, "x2": x2, "y": y}).write_parquet("screen.parquet")

        pairs = rp.spec.marginal(
            "pairs", targets=["y"], features=["x0", "x1", "x2"], half_life=float("inf"),
            bins=8,                                   # response curve and best cut per pair
        )
        bank = rp.ModelBank([pairs])
        bank.fit(pl.scan_parquet("screen.parquet"))   # learn every row, keep no output
        for r in bank.marginal("pairs").iter_rows(named=True):
            print(f"{r['feature']}: corr {r['corr']:+.2f}, split_gain {r['split_gain']:.2f}")

    .. code-block:: text

        x0: corr +0.38, split_gain 0.10
        x1: corr +0.00, split_gain 0.00
        x2: corr -0.00, split_gain 0.07

    .. rubric:: See also

    - :meth:`rheon.polars.ModelBank.marginal` — read the full per-pair table and column definitions.
    - :func:`ew_cov` — joint covariance using the same Welford arithmetic.
    - :func:`huber` — robust linear regression sharing the same Huber weighting.

    .. rubric:: Notes

    **Comparison with ew_cov.** Pair means and unadjusted variances match
    ``ew_cov(bias=True)`` to the bit, and covariances/correlations match to
    floating-point rounding. Pairwise lagged correlations match
    ``ew_cov(lags=...)`` to the bit; before ``l`` learned rows have arrived,
    each lag reads ``0.0`` once ``min_weight`` is met. For contemporaneous
    series, ``lag_corr_yx[0] > corr`` suggests the feature leads the target
    while ``lag_corr_xy[0] > corr`` suggests it lags (this interpretation does
    not apply to forward-looking formula targets).

    **Serial-dependence effective sample size.** ``t_stat`` uses Kish's
    effective sample size ``n_kish``, which accounts for unequal weights but
    ignores autocorrelation. Under ``serial_rule``, ``n_serial`` divides
    ``n_kish`` by Bartlett's bracket ``1 + 2 * sum_l w_l * rho_x(l) * rho_y(l)``
    so ``t_stat_serial`` restores calibrated rejection rates on persistent
    series. ``n_serial`` is null if the bracket is non-positive (or fewer than
    two positive lags exist under ``"geometric"``).

    **Binned curves and Huber refit.** During warm-up, learned rows are
    buffered and replayed with exact decay once bin edges fix, making the
    histogram bit-identical to pre-specified edges. Ragged bin lists drop
    unsupported bins (a binary feature keeps 2 bins; a constant feature keeps
    1 bin with null split fields). Treat ``split_gain_t`` as a ranking score
    rather than a calibrated p-value because ``split_at`` maximizes over
    ``bins - 1`` cutpoints (using ``n_serial`` when available). Under
    ``bin_stat = "huber"``, the one-time refit at ``bin_refit_rows`` (or
    ``bin_refit_span``) jointly converges the target location/MAD scale and
    every bin location to prevent early outlier capture without altering
    ``bin_n``, ``weight_sum``, or pair moments.

    **Shards and hard-window lags.** ``shards = "auto"`` splits wide feature
    blocks (above roughly 1,300 pairs) into thread ranges targeting ~0.1 ms
    per range (up to twice the bank's threads) with bit-identical output; the
    setting is not stored in state and can be changed on ``load``. Under
    ``window_lags = True``, lagged moments stay anchored to each series'
    initial origin and re-center on the window's means at readout, using
    boundary-crossing lagged pairs for the window's first ``l`` rows.
    """
    edges: list[list[float]] | None
    # `spec "m":` as every other refusal, where these read `marginal 'm':`
    # (review 2026-10-06, YA6).
    who = _who(name)
    if isinstance(bin_edges, dict):
        # Both problems at once, where both hold.
        problems: list[Exception] = []
        missing = [f for f in features if f not in bin_edges]
        if missing:
            problems.append(
                ValueError(
                    f"{who}: bin_edges must give edges for every feature, but it has none for "
                    f"{_listed([quoted(f) for f in missing])}. Add a list of edges for each, "
                    "or pass a list of lists in the order of features."
                )
            )
        extra = [f for f in bin_edges if f not in features]
        if extra:
            problems.append(
                ValueError(
                    f"{who}: bin_edges must name only features, but it names "
                    f"{_listed([quoted(f) for f in extra])}, which "
                    f"{'is not a feature' if len(extra) == 1 else 'are not features'}. "
                    f"Remove {'it' if len(extra) == 1 else 'them'} from bin_edges, or add "
                    f"{'it' if len(extra) == 1 else 'them'} to features."
                )
            )
        if problems:
            raise refusal(who, problems)
        edges = [list(bin_edges[f]) for f in features]
    elif bin_edges is not None:
        edges = [list(e) for e in bin_edges]
        if len(edges) != len(features):
            raise ValueError(
                f"{who}: bin_edges must hold one list of edges for each feature, "
                f"{len(features)} in all, but it holds {len(edges)}. Give one list for each "
                "feature, in the order of features."
            )
    else:
        edges = None
    model: dict[str, Any] = {
        "type": "marginal",
        "lags": lags,
        "cross_lags": cross_lags,
        "serial_rule": serial_rule,
        "bins": bins,
        "bin_rule": bin_rule,
        "bin_warm_rows": bin_warm_rows,
        "bin_edges": edges,
        "bin_budget": bin_budget,
        "bin_stat": None if bin_stat == "mean" else bin_stat,
        "bin_huber_delta": bin_huber_delta,
        "bin_refit_rows": bin_refit_rows,
        "refit_budget": refit_budget,
        "shards": shards,
        "window_size": window_size,
        "closed": closed,
        "snapshot_every": snapshot_every,
        "max_rows_between_snapshots": max_rows_between_snapshots,
        "window_budget": window_budget,
        "window_lags": window_lags or None,
        "feature_moments": None if feature_moments == "per_target" else feature_moments,
        "bin_warm_span": bin_warm_span,
        "bin_refit_span": bin_refit_span,
    }
    # The keys the Rust spec skips when absent are written only when given,
    # as `holt`'s `trend` is, so `ModelBank.specs` is the dict made here.
    skipped = _SKIPPED_WHEN_ABSENT["marginal"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    return _common(name, model, targets=targets, features=features, **common)


#: The model types with no target column: their outputs are read from the
#: state before each row, their ``targets`` mirror ``features[0]`` for the
#: plumbing, and nothing residual-based applies to them. ``ew_class`` is
#: not one -- its label column travels as the target -- though it predicts
#: no number either, and refuses the residual switches the same way.
# Most builders live in `_spec_<family>.py` files of their own (the 250 KB
# cap); read back here, after everything they use, for `__all__`, the key
# tables below and `rheon.spec`.
from rheon._spec_amf import amf_classifier, amf_regressor  # noqa: E402
from rheon._spec_amrules import amrules  # noqa: E402
from rheon._spec_anomaly import half_space_trees, random_cut_forest  # noqa: E402
from rheon._spec_ar import ar, spectral  # noqa: E402
from rheon._spec_arf import arf_classifier, arf_regressor  # noqa: E402
from rheon._spec_audit import audit  # noqa: E402
from rheon._spec_bandit import bandit  # noqa: E402
from rheon._spec_changepoint import bocpd, corrchange  # noqa: E402
from rheon._spec_class import ew_class  # noqa: E402
from rheon._spec_cluster import gmm, kmeans, micro  # noqa: E402
from rheon._spec_dcc import dcc  # noqa: E402
from rheon._spec_ddsketch import ddsketch  # noqa: E402
from rheon._spec_deco import deco  # noqa: E402
from rheon._spec_dependence import dependence  # noqa: E402
from rheon._spec_dist import dist_fit  # noqa: E402
from rheon._spec_dynamic_factor import dynamic_factor  # noqa: E402
from rheon._spec_ensemble import (  # noqa: E402
    online_bagging_classifier,
    online_bagging_regressor,
    online_boosting_classifier,
)
from rheon._spec_expectile import expectile  # noqa: E402
from rheon._spec_fm import fm  # noqa: E402
from rheon._spec_garch import garch  # noqa: E402
from rheon._spec_glm import glm  # noqa: E402
from rheon._spec_gradient import ftrl, pa, sgd  # noqa: E402
from rheon._spec_hat import hat_classifier, hat_regressor  # noqa: E402
from rheon._spec_isotonic import isotonic  # noqa: E402
from rheon._spec_kalman import kalman  # noqa: E402
from rheon._spec_knn import knn_classifier, knn_regressor  # noqa: E402
from rheon._spec_krls import krls  # noqa: E402
from rheon._spec_moments import ewm_moments  # noqa: E402
from rheon._spec_multinomial import multinomial  # noqa: E402
from rheon._spec_ordinal import ordinal  # noqa: E402
from rheon._spec_pca import pca  # noqa: E402
from rheon._spec_point import hawkes  # noqa: E402
from rheon._spec_power_variation import power_variation  # noqa: E402
from rheon._spec_realized import realized  # noqa: E402
from rheon._spec_regimes import hmm, rcov  # noqa: E402
from rheon._spec_robust import huber, quantile  # noqa: E402
from rheon._spec_sarima import sarima  # noqa: E402
from rheon._spec_sgt import sgt_classifier, sgt_regressor  # noqa: E402
from rheon._spec_tdigest import tdigest  # noqa: E402
from rheon._spec_tobit import tobit  # noqa: E402
from rheon._spec_tree import (  # noqa: E402
    hoeffding_tree_classifier,
    hoeffding_tree_regressor,
)
from rheon._spec_trend import holt  # noqa: E402
from rheon._spec_vector_ar import vector_ar  # noqa: E402

UNSUPERVISED = frozenset(
    {
        "ew_cov",
        "kmeans",
        "gmm",
        "micro",
        "deco",
        "rcov",
        "hmm",
        "corrchange",
        "bocpd",
        "audit",
        "pca",
        "ewm_moments",
        "half_space_trees",
        "random_cut_forest",
    }
)

_KEY_HINTS = _key_hints()
_NUMERIC_KEYS = frozenset(_KEY_HINTS)
_CLOCK_KEYS = _clock_keys()


# The field helpers live beside this module, which they read (its _json),
# and stay importable from here.
from rheon import _spec_fields  # noqa: E402

output_fields = _spec_fields.output_fields
output_index = _spec_fields.output_index
coef_fields = _spec_fields.coef_fields
coef_index = _spec_fields.coef_index
_coef_index_schema = _spec_fields._coef_index_schema
