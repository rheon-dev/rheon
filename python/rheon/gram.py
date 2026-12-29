"""Pool, subset, solve, and diagnose Grams exported from a bank.

A Gram holds the running sufficient statistics behind a least-squares fit:
total weight, column means and centered co-moments, and per-target moments.
:meth:`~rheon.polars.ModelBank.gram` exports one per group and model instance
(each half-life fit) from a single streaming pass. This module operates on
exported Grams offline in five groups of calls:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Task
     - Functions
   * - Reshape or load a Gram
     - :func:`merge` (union or within-part pooling), :func:`subset` (column
       selection), and :func:`from_row` (closed-group row decoding)
   * - Fit coefficients
     - :func:`solve` (ridge, OLS, linear equality constraints, box/sum QP),
       :func:`lasso_path` (elastic-net grid), :func:`lars_path`, and
       :func:`lars_paths` (exact knot-by-knot LARS-lasso path)
   * - Inference and fit stats
     - :func:`coef_stats` (residual variance, standard errors, ``t``-stats,
       and ``R^2``)
   * - Batched subset fits
     - :func:`solve_subsets` (parallel merge-and-fit across subsets, draws,
       and per-job feature sets)
   * - Design diagnostics
     - :func:`correlation`, :func:`vif`, and :func:`condition`

Every function except :func:`from_row` accepts :class:`Gram` mappings from
:meth:`~rheon.polars.ModelBank.gram` (including compact ``dtype="float32"`` and
``layout="packed"`` forms, promoted to float64). :func:`merge`, :func:`subset`,
and :func:`from_row` return the same :class:`Gram` structure, so closed-group
rows from :meth:`~rheon.polars.ModelBank.closed_groups` interoperate directly.
``merge(within=True)`` adds ``within_parts`` and ``target_within_parts``, which
every solver and diagnostic respects.

Offline arithmetic matches the streaming models to floating-point rounding.
Streaming models factorize via ``faer`` Cholesky, whereas here numpy runs
symmetric eigendecomposition (``numpy.linalg.eigh``) in :func:`solve` and
:func:`vif`, matrix inversion (``numpy.linalg.inv``) in :func:`coef_stats`, and
equilibrated solves for positive ridges on unevenly scaled columns (see
:func:`solve` Notes). Path solvers, bounded QP, and :func:`solve_subsets` run
in Rust, with optional multi-threading via ``threads``.

Requires the optional ``numpy`` extra (``pip install rheon[numpy]``); raises
``ModuleNotFoundError`` if numpy is absent. Needs neither scipy nor
scikit-learn. See `docs/GRAM.md
<https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md>`__ for theory and
worked recipes.
"""

from __future__ import annotations

import math
import numbers
import operator
import sys
import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NotRequired, TypedDict

from rheon import _rheon as _native
from rheon._errors import WrongTypeError
from rheon._renamed import renamed_keywords
from rheon._threads import _check_threads
from rheon._warnings import ReadinessWarning, _user_stacklevel

if TYPE_CHECKING:
    import polars as pl
else:
    from rheon._duration import _PolarsTypes as pl

__all__ = [
    "Gram",
    "INTERCEPT",
    "coef_stats",
    "condition",
    "correlation",
    "from_row",
    "lars_path",
    "lars_paths",
    "lasso_path",
    "merge",
    "solve",
    "solve_subsets",
    "subset",
    "vif",
]

#: The name :meth:`~rheon.polars.ModelBank.gram` gives the constant column a
#: spec's ``fit_intercept`` puts in front of the features, matching the
#: ``term`` column of :func:`rheon.spec.coef_index`.
INTERCEPT = "intercept"


class Gram(TypedDict):
    """Typed mapping representing an exported Gram matrix and target moments.

    Returned by :meth:`~rheon.polars.ModelBank.gram`, :func:`merge`,
    :func:`subset`, and :func:`from_row`, and accepted by every solver and
    diagnostic in :mod:`rheon.gram` and :mod:`rheon.corr`. See
    :meth:`~rheon.polars.ModelBank.gram` for the meaning and shape of each key.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        g = bank.gram("ridge")[0]                  # the spec has no groups: one Gram
        print(g["columns"], g["targets"], g["comoments"].shape)

    .. code-block:: text

        ['intercept', 'x0', 'x1'] ['y'] (3, 3)

    .. rubric:: See also

    - :meth:`~rheon.polars.ModelBank.gram`, which exports Grams and documents
      each field.
    - :func:`from_row`, which decodes a closed-group row into a :class:`Gram`.

    .. rubric:: Notes

    Array values are typed ``Any`` because ``numpy`` is an optional extra.
    ``within_parts`` and ``target_within_parts`` appear only on Grams created
    with ``merge(..., within=True)``.
    """

    group: str | None
    instance: str | None
    columns: list[str]
    targets: list[str]
    weight_sum: float
    n_kish: float | None
    means: Any
    comoments: Any
    cross_moments: Any
    means_by_target: Any
    cross_centered: Any
    target_weights: Any
    target_means: Any
    target_vars: Any
    target_n_kish: Any
    lags: list[int] | None
    lag_comoments: Any
    within_parts: NotRequired[Any]
    target_within_parts: NotRequired[Any]


def _np() -> Any:
    try:
        import numpy as np
    except ModuleNotFoundError as e:  # pragma: no cover - exercised by a stub
        msg = (
            "rheon.gram: it works in numpy arrays, but numpy is not installed. "
            "Install it with `pip install numpy` or `pip install rheon[numpy]`."
        )
        raise ModuleNotFoundError(msg) from e
    return np


def _columns(g: Gram, who: str = "rheon.gram") -> list[str]:
    if not isinstance(g, Mapping):
        msg = (
            f"{who}: a Gram must be a mapping, but its type is {type(g).__name__}. "
            "Pass a Gram that ModelBank.gram() or rheon.gram.from_row returns."
        )
        raise WrongTypeError(msg)
    cols = g.get("columns")
    if cols is None:
        msg = (
            f"{who}: a Gram must name its columns, but this mapping has no 'columns' key. "
            "Pass a Gram that ModelBank.gram() or rheon.gram.from_row returns."
        )
        raise KeyError(msg)
    return list(cols)


def _as_position(v: Any) -> int | None:
    """``v`` as an integer -- anything ``operator.index`` reads as one,
    numpy's integers included -- or ``None`` for a name, a bool, or anything
    else, which is looked up as a name (task 269, D-6)."""
    if isinstance(v, (str, bool)):
        return None
    try:
        return operator.index(v)
    except TypeError:
        return None


def _col_index(g: Gram, cols: Sequence[str | int], who: str = "rheon.gram") -> list[int]:
    names = _columns(g, who)
    # Each name's first position, looked up once: `list.index` per name made
    # a subset of 400 of 1,500 columns take 3 ms (task 256).
    where: dict[str, int] = {}
    for i, name in enumerate(names):
        where.setdefault(name, i)
    out = []
    for c in cols:
        at = _as_position(c)
        if at is not None:
            if not -len(names) <= at < len(names):
                msg = (
                    f"{who}: a column's position must be from {-len(names)} to {len(names) - 1} "
                    "for a "
                    f"Gram of {len(names)} columns, but it is {c}. Name the column, or give "
                    "a position inside the Gram."
                )
                raise IndexError(msg)
            out.append(at % len(names))
        elif isinstance(c, str) and c in where:
            out.append(where[c])
        else:
            msg = (
                f"{who}: the Gram has no column {c!r}, but it has {_listed(names)}. Name one of "
                "the "
                "Gram's columns."
            )
            raise KeyError(msg)
    return out


def _target_index(g: Gram, target: str | int, who: str = "rheon.gram") -> int:
    names = list(g.get("targets") or [])
    i = _as_position(target)
    if i is not None:
        n = len(g["cross_moments"])
        if n == 0:
            msg = (
                f"{who}: the Gram has no targets, but target is {target}. Pass the Gram of a "
                "spec with targets, such as ewridge or lasso."
            )
            raise IndexError(msg)
        if not -n <= i < n:
            msg = (
                f"{who}: a target's position must be from {-n} to {n - 1} for a Gram of {n} "
                f"targets, but it is {target}. Name the target, or give a position inside the "
                "Gram."
            )
            raise IndexError(msg)
        return i % n
    if not isinstance(target, str) or target not in names:
        if not names:
            msg = (
                f"{who}: the Gram has no targets, but target is {target!r}. Pass the Gram of a "
                "spec with targets, such as ewridge or lasso."
            )
            raise KeyError(msg)
        msg = (
            f"{who}: the Gram has no target {target!r}, but it has {_listed(names)}. Name one of "
            "the Gram's targets."
        )
        raise KeyError(msg)
    return names.index(target)


def _listed(names: Sequence[Any]) -> str:
    """Names for a message: the list whole up to ten, else its first ten and
    the count of the rest."""
    names = list(names)
    if len(names) <= 10:
        return repr(names)
    return f"{names[:10]!r} and {len(names) - 10} more"


def _repeated(names: list[str], slots: list[int]) -> str | None:
    """The name of the first column ``slots`` holds twice, or ``None``."""
    seen: set[int] = set()
    for c in slots:
        if c in seen:
            return names[c]
        seen.add(c)
    return None


def _refuse_repeated(names: list[str], slots: list[int], who: str, key: str) -> None:
    """``ValueError`` when ``slots`` names a column twice, by name or by
    position, or by both: its moments would be read twice, and the matrix
    of the two copies is singular."""
    twice = _repeated(names, slots)
    if twice is not None:
        msg = (
            f"{who}: {key} names column {twice!r} twice, and two copies of one column make a "
            "singular matrix. Name each column once."
        )
        raise ValueError(msg)


def _means_of(np: Any, g: Gram, t: int) -> Any:
    """The column means target ``t``'s cross-moments are centred at and its
    intercept is recovered from: its own, over the rows it was present on
    (``means_by_target``), or the Gram's ``means`` in a mapping without
    them."""
    by_target = g.get("means_by_target")
    if by_target is None or len(by_target) == 0:
        return np.asarray(g["means"], dtype=float)
    return np.asarray(by_target, dtype=float)[t]


def _cross_centered(np: Any, g: Gram, t: int, m: Any, ybar: float) -> Any:
    """Target ``t``'s cross-moments centred at its column means ``m`` and its
    mean ``ybar``, as the model holds them: ``cross_centered``, or -- in a
    mapping without it -- ``cross_moments[t] - m * ybar``, a difference of
    two numbers the size of ``L**2`` at a level ``L``, which keeps ``L**2 *
    eps`` of the answer."""
    cc = g.get("cross_centered")
    if cc is not None and len(cc):
        return np.asarray(cc, dtype=float)[t]
    return np.asarray(g["cross_moments"], dtype=float)[t] - m * ybar


def _ybar_of(np: Any, g: Gram, icept: int) -> Any:
    """Each target's mean, which its centred cross-moments are centred at:
    the raw cross-moment at the intercept, exactly (``0 + 1 * ybar``), or
    ``target_means``; ``None`` when the mapping has neither."""
    cross = np.asarray(g["cross_moments"], dtype=float)
    if icept >= 0 and cross.size:
        return cross[:, icept].copy()
    tm = g.get("target_means")
    return None if tm is None else np.asarray(tm, dtype=float).copy()


def _feature_slots(
    g: Gram, features: Sequence[str | int] | None, who: str = "rheon.gram"
) -> tuple[list[int], int]:
    """The column positions to regress on, and the intercept's position or -1.

    The intercept is never one of the features: it is a constant column with
    zero variance, and treating it as a regressor is how a solve ends up
    singular.
    """
    names = _columns(g, who)
    icept = names.index(INTERCEPT) if INTERCEPT in names else -1
    if features is None:
        slots = [i for i in range(len(names)) if i != icept]
    else:
        slots = _col_index(g, features, who)
        if icept in slots:
            msg = (
                f"{who}: features names {INTERCEPT!r}, but it is the intercept's constant "
                "column, which the fit adds itself. Leave it out of features."
            )
            raise ValueError(msg)
        twice = _repeated(names, slots)
        if twice is not None:
            msg = (
                f"{who}: features names column {twice!r} twice, and a fit given one column "
                "twice has no single answer, so one coefficient would overwrite the other. "
                "Name each column once."
            )
            raise ValueError(msg)
    return slots, icept


def _check_shapes(np: Any, g: Gram, who: str) -> None:
    """Refuse a Gram whose arrays are not sized to its columns and targets,
    with the message the native half gives (`gramfit.rs`). A Gram is a
    mapping a caller can build or edit: a `means` of one entry was broadcast
    by numpy into a wrong fit with nothing said, and a 2 x 2 `comoments` of a
    3-column Gram raised numpy's own index error (review fable2, Y6).

    `k` is the number of `columns` and `m` of `targets`. `comoments` is
    `k x k`, or the packed upper triangle of `k (k + 1) / 2`. A key is
    checked only when given: `correlation` reads a mapping of `columns` and
    `comoments` alone, and the functions fill `means_by_target`,
    `cross_centered` and the target moments when they are absent."""
    k = len(_columns(g, who))
    m = len(g.get("targets") or ())
    como = g.get("comoments")
    como_size = 0 if como is None else int(np.size(como))
    packed = como is not None and np.ndim(como) == 1 and como_size == k * (k + 1) // 2
    shapes: list[tuple[str, Any, int]] = [
        ("means", g.get("means"), k),
        ("comoments", como, k * (k + 1) // 2 if packed else k * k),
        ("cross_moments", g.get("cross_moments"), m * k),
    ]
    for key in ("means_by_target", "cross_centered"):
        v = g.get(key)
        if v is not None and (np.size(v) > 0 or m == 0):
            shapes.append((key, v, m * k))
    for key in ("target_weights", "target_means", "target_vars", "target_n_kish"):
        if g.get(key) is not None:
            shapes.append((key, g.get(key), m))
    if g.get("target_within_parts") is not None:
        shapes.append(("target_within_parts", g.get("target_within_parts"), m))
    for key, v, want in shapes:
        if v is None:
            continue
        got = int(np.size(v))
        square = key != "comoments" or packed or np.ndim(v) == 2
        if got != want or not square:
            msg = (
                f"{who}: the Gram's {key} has {got} entries, but a Gram of {k} columns and {m} "
                f"targets has {want}. Pass each Gram as ModelBank.gram() or rheon.gram.merge() "
                "returns it, with every array sized to its columns and targets."
            )
            raise ValueError(msg)


def _is_packed(np: Any, g: Gram) -> bool:
    """Whether a Gram's ``comoments`` is the packed upper triangle
    (``ModelBank.gram(layout="packed")``), one axis, rather than the whole
    matrix."""
    return bool(np.ndim(g["comoments"]) == 1)


def _unpack(np: Any, v: Any, k: int) -> Any:
    """The symmetric ``k x k`` float64 matrix whose upper triangle, row by row,
    is ``v``: its upper triangle and diagonal bit for bit, its lower the mirror."""
    m = np.zeros((k, k))
    m[np.triu_indices(k)] = np.asarray(v, dtype=float)
    return m + np.triu(m, 1).T


def _comoments(np: Any, g: Gram) -> Any:
    """``g``'s co-moments as the whole ``k x k`` matrix in float64, whatever
    form ``ModelBank.gram()`` handed them over in (``dtype``, ``layout``)."""
    if _is_packed(np, g):
        return _unpack(np, g["comoments"], len(_columns(g)))
    return np.asarray(g["comoments"], dtype=float)


def merge(grams: Sequence[Gram], *, within: bool = False) -> Gram:
    """Pool Grams of disjoint row sets into their union or within-part Gram.

    Use it to combine Grams sharing a weighting scheme—across shards, groups,
    workers, or time blocks. To select columns instead, use :func:`subset`; to
    merge and fit many subsets in parallel, use :func:`solve_subsets`.

    .. rubric:: Parameters

    ``grams``
        Non-empty sequence of :class:`Gram` mappings with identical ``columns``
        and ``targets`` (compact ``float32`` / ``packed`` forms merge in
        float64). Merging a single Gram with ``within=False`` returns a shallow
        copy unchanged. Under ``target_gaps="own_rows"``, merge Grams sharing
        the same ``targets`` list across shards.
    ``within``
        ``False`` (default) pools into the union Gram. ``True`` pools moments
        about each part's own means, dropping between-part mean differences to
        form the within (fixed-effects) Gram (see Notes).

    .. rubric:: Returns

    A pooled :class:`Gram`. Preserves ``packed`` layout if every input part is
    packed; otherwise returns a full ``comoments`` matrix. Sets ``lags``,
    ``lag_comoments``, ``group``, and ``instance`` to ``None``, and drops
    ``n_kish``, target moments, ``means_by_target``, or ``cross_centered`` if
    unavailable on any weighted input part.

    With ``within=True``, adds ``within_parts`` and ``target_within_parts``
    counting weighted parts (summing existing counts if inputs were already
    within-pooled); downstream solvers emit ``nan`` for the intercept and
    :func:`coef_stats` deducts one degree of freedom per part.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        An element of ``grams`` is not a mapping.
    ``KeyError``
        An element lacks a ``"columns"`` key.
    ``ValueError``
        ``grams`` is empty; parts differ in ``columns`` or ``targets``; arrays
        do not match column/target counts; union pooling mixes in a
        within-pooled Gram; or ``within=True`` receives a part lacking
        ``cross_centered`` and both an intercept and ``target_means``.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge(
            "ridge", targets=["y"], features=["x0", "x1"], half_life=100.0, group="stock_id"
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        parts = bank.gram("ridge")                      # one Gram per stock
        pooled = rp.gram.merge(parts)                   # the Gram of every stock's rows together
        within = rp.gram.merge(parts, within=True)      # each stock's level left out
        print(len(parts), round(pooled["weight_sum"], 2), within["within_parts"])

    .. code-block:: text

        4 289.54 4

    .. rubric:: See also

    - :func:`solve_subsets`, parallel merge-and-fit across many subsets.
    - :func:`subset`, column subsetting on a single Gram.
    - *Pooling blocks* in `docs/GRAM.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md>`__ and
      `Pool blocks, and score a fit on blocks held out
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/fit-weekly-grams-in-one-pass.md#pool-blocks-and-score-a-fit-on-blocks-held-out>`__.

    .. rubric:: Notes

    **Union pooling** uses Chan, Golub, and LeVeque's centered parallel-update
    equations (folding parts sequentially with weights ``W_a``, ``W_b``, means
    ``m_a``, ``m_b``, co-moments ``C_a``, ``C_b``, squared-weight sums ``Q_a``,
    ``Q_b``, and mean gap ``d = m_b - m_a``):

    .. code-block:: text

        W = W_a + W_b
        m = m_a + (W_b / W) * d
        C = (W_a * C_a + W_b * C_b) / W + (W_a * W_b / W**2) * outer(d, d)
        Q = Q_a + Q_b

    Each target's ``means_by_target`` and ``cross_centered`` pool analogously
    by ``target_weights``. Power-of-two weight scaling keeps ``Q = W**2 / n_kish``
    exact within normal float64 range while avoiding underflow/overflow past
    ``1.5e-154`` / ``1.3e154``; zero-weight parts contribute nothing even if
    their moments are ``nan``.

    Because every part enters centered at its own mean, offset features retain
    precision. Measured on 100,000 rows of three columns offset by ``1e4``
    standard deviations against exact rational arithmetic (relative to spread):

    .. list-table::
       :header-rows: 1
       :widths: 60 40

       * - How the union was formed
         - Co-moments relative error
       * - This merge of 2 parts, each exact to float64
         - 2.4e-15
       * - This merge of 1,000 parts
         - 3.8e-14
       * - Raw sums of 2 parts, centered afterwards
         - 4.0e-08
       * - Raw sums of 1,000 parts, centered afterwards
         - 2.5e-07
       * - One bank's own Gram, learned over all rows
         - 3.8e-14

    **Within-part pooling** (Wooldridge 2010, ch. 10) averages centered moments
    directly:

    .. code-block:: text

        W = sum W_i          C = sum W_i C_i / W
        T = sum T_i          c = sum T_i c_i / T          V = sum T_i V_i / T
        n_kish = W**2 / sum(W_i**2 / n_kish_i),   target_n_kish likewise

    setting ``means``, ``means_by_target``, and ``target_means`` to ``0`` (with
    the intercept mean ``1``) and ``cross_moments = cross_centered``.

    **Merging decayed time halves.** Under finite ``half_life``, scale the
    earlier half's ``weight_sum`` and ``target_weights`` by
    ``0.5 ** (dt / half_life)`` (where ``dt`` is the gap-capped elapsed clock
    between halves' end rows) before merging; means, co-moments, and Kish sizes
    are scale-invariant and stay untouched. This code reads ``df`` from
    `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        halves = rp.spec.ewridge("h", targets=["y"], features=["x0", "x1"],
                                 clock="t", gap_cap=10.0, half_life=100.0)

        def gram_of(rows):                               # the Gram of a new bank fed these rows
            fitted = rp.ModelBank([halves])
            fitted.fit_predict(rows)
            return fitted.gram("h")[0]

        # Each half's Gram, the early one aged to the late one's last row.
        early, late = gram_of(df.head(200)), gram_of(df.tail(200))
        dt = df["t"][399] - df["t"][199]                 # early half's last row to late half's
        decay = 0.5 ** (dt / 100.0)
        early = dict(early, weight_sum=early["weight_sum"] * decay,
                     target_weights=early["target_weights"] * decay)
        aged = rp.gram.merge([early, late])              # the Gram of one bank over all 400 rows
        whole = gram_of(df)
        print(np.allclose(aged["comoments"], whole["comoments"], rtol=1e-12, atol=1e-12),
              round(float(aged["weight_sum"]), 6), round(float(whole["weight_sum"]), 6))

    .. code-block:: text

        True 135.721952 135.721952
    """
    np = _np()
    parts = list(grams)
    if not parts:
        msg = (
            "rheon.gram.merge: grams must hold at least one Gram, but it is empty. Pass the Grams "
            "to pool."
        )
        raise ValueError(msg)
    for p in parts:
        _check_shapes(np, p, "rheon.gram.merge")
    if len(parts) == 1 and not within:
        # Nothing to pool: the part is its own union, its group, instance and
        # lags included, which the pooled form drops (review 2026-10-05, YB8).
        return parts[0].copy()
    who = "rheon.gram.merge"
    cols = _columns(parts[0], who)
    targets = list(parts[0].get("targets") or [])
    for i, p in enumerate(parts[1:], 1):
        if _columns(p, who) != cols:
            msg = (
                f"{who}: every Gram must have the same columns, but Gram 0 has {_listed(cols)} "
                f"and Gram {i} has {_listed(_columns(p, who))}. Pass Grams of specs with the "
                "same features."
            )
            raise ValueError(msg)
        if list(p.get("targets") or []) != targets:
            msg = (
                f"{who}: every Gram must have the same targets, but Gram 0 has {targets} and "
                f"Gram {i} has {list(p.get('targets') or [])}. Pass Grams of specs with the "
                "same targets."
            )
            raise ValueError(msg)
    if within:
        return _merge_within(np, parts, cols, targets)
    _refuse_within_union(who, parts)

    # Packed parts merge packed, entry for entry; any whole one makes the
    # merge whole. Float32 parts merge in float64.
    packed = all(_is_packed(np, p) for p in parts)
    iu = np.triu_indices(len(cols))

    def matrix(p: Gram) -> Any:
        if packed:
            return np.asarray(p["comoments"], dtype=float)
        return _comoments(np, p)

    w = float(parts[0]["weight_sum"])
    mean = np.asarray(parts[0]["means"], dtype=float).copy()
    como = matrix(parts[0]).copy()
    scale, tscale = _kish_scales(np, parts)
    q = _q_of(parts[0], scale)
    tw = np.asarray(parts[0]["target_weights"], dtype=float).copy()
    cross = np.asarray(parts[0]["cross_moments"], dtype=float).copy()
    by_target = _opt(np, parts[0].get("means_by_target"))
    tmean = _opt(np, parts[0]["target_means"])
    tvar = _opt(np, parts[0]["target_vars"])
    tq = _target_q(np, parts[0], tscale)
    _, icept = _feature_slots(parts[0], None)
    cc = _opt(np, parts[0].get("cross_centered"))
    ybar = _ybar_of(np, parts[0], icept)

    for p in parts[1:]:
        wb = float(p["weight_sum"])
        total = w + wb
        if total > 0.0 and wb != 0.0:
            mb = np.asarray(p["means"], dtype=float)
            cb = matrix(p)
            if w == 0.0:
                # The first part with weight is its moments as they are.
                como, mean = cb.copy(), mb.copy()
            else:
                d = mb - mean
                spread = np.outer(d, d)[iu] if packed else np.outer(d, d)
                como = _blend(np, w, como, wb, cb, total) + _spread_weight(w, wb, total) * spread
                mean = mean + (wb / total) * d
        w = total
        q = None if q is None else _add_opt(q, _q_of(p, scale))

        twb = np.asarray(p["target_weights"], dtype=float)
        crossb = np.asarray(p["cross_moments"], dtype=float)
        tmb, tvb = _opt(np, p["target_means"]), _opt(np, p["target_vars"])
        ttotal = tw + twb
        live = ttotal > 0.0
        # A side with no weight on a target holds nothing of it, and may
        # hold NaN there (a Gram from elsewhere): its moments read 0, so
        # `0 * nan` poisons no pool (review 2026-11-23, MATH-3).
        here, there = tw > 0.0, twb > 0.0
        tmean, tvar, cross = _held(np, here, tmean), _held(np, here, tvar), _held(np, here, cross)
        tmb, tvb, crossb = _held(np, there, tmb), _held(np, there, tvb), _held(np, there, crossb)
        if tmean is not None and tmb is not None and tvar is not None and tvb is not None:
            d = np.where(here & there, tmb - tmean, 0.0)
            a = np.divide(tw, ttotal, out=np.zeros_like(ttotal), where=live)
            b = np.divide(twb, ttotal, out=np.zeros_like(ttotal), where=live)
            tvar = a * tvar + b * tvb + a * b * d * d
            tmean = np.where(here, tmean + b * d, tmb)
        else:
            tmean = tvar = None
        tq = None if tq is None else _add_opt(tq, _target_q(np, p, tscale))
        if cross.size or crossb.size:
            inv = np.divide(1.0, ttotal, out=np.zeros_like(ttotal), where=live)
            plain = (tw[:, None] * cross + twb[:, None] * crossb) * inv[:, None]
            # In shares where a product leaves the doubles, as the
            # co-moments' blend reads them.
            a = np.divide(tw, ttotal, out=np.zeros_like(ttotal), where=live)
            b = np.divide(twb, ttotal, out=np.zeros_like(ttotal), where=live)
            off = ~np.isfinite(plain) & np.isfinite(cross) & np.isfinite(crossb)
            cross = np.where(off, a[:, None] * cross + b[:, None] * crossb, plain)
        # Each target's column means pool over its own rows, by its weights,
        # and its centred cross-moments as the co-moments do: each part's,
        # weighted, plus the product of the gaps between the parts' column
        # means and target means (review 2026-09-12, N4).
        by_target_b = _held(np, there, _opt(np, p.get("means_by_target")))
        cc_b = _held(np, there, _opt(np, p.get("cross_centered")))
        ybar_b = _held(np, there, _ybar_of(np, p, icept))
        by_target, cc, ybar = _held(np, here, by_target), _held(np, here, cc), _held(np, here, ybar)
        if any(v is None for v in (cc, cc_b, ybar, ybar_b, by_target, by_target_b)):
            cc = ybar = None
        elif cc.size or cc_b.size:
            a = np.divide(tw, ttotal, out=np.zeros_like(ttotal), where=live)
            b = np.divide(twb, ttotal, out=np.zeros_like(ttotal), where=live)
            both = here & there
            dy = np.where(both, ybar_b - ybar, 0.0)
            dm = np.where(both[:, None], by_target_b - by_target, 0.0)
            cc = a[:, None] * cc + b[:, None] * cc_b + (a * b * dy)[:, None] * dm
            ybar = np.where(here, ybar + b * dy, ybar_b)
        if by_target is None or by_target_b is None:
            by_target = None
        elif by_target.size or by_target_b.size:
            a = np.divide(tw, ttotal, out=np.zeros_like(ttotal), where=live)
            b = np.divide(twb, ttotal, out=np.zeros_like(ttotal), where=live)
            by_target = a[:, None] * by_target + b[:, None] * by_target_b
        tw = ttotal

    return {
        "group": None,
        "instance": None,
        "columns": cols,
        "targets": targets,
        "weight_sum": w,
        "n_kish": _kish_of(w, q, scale),
        "means": mean,
        "comoments": como,
        "cross_moments": cross,
        "means_by_target": by_target,
        "cross_centered": cc,
        "target_weights": tw,
        "target_means": tmean,
        "target_vars": tvar,
        "target_n_kish": None if tq is None else _target_kish(np, tw, tq, tscale),
        # A lagged cross-moment pairs a row with the row `l` back *in its own
        # part*, and the pairing across a part boundary is exactly what no
        # part holds. There is no Chan-style update for it, so a pooled Gram
        # reports none rather than a plausible wrong one (E56).
        "lags": None,
        "lag_comoments": None,
    }


def _held(np: Any, has: Any, v: Any) -> Any:
    """``v``, one entry (or row) a target, with each target ``has`` is false
    for read as 0: a side of a merge with no weight on a target holds none
    of its moments, and a NaN there would poison the pool as ``0 * nan``."""
    if v is None:
        return None
    v = np.asarray(v, dtype=float)
    if v.size == 0 or v.shape[0] != has.shape[0]:
        return v
    mask = has.reshape((-1,) + (1,) * (v.ndim - 1))
    return np.where(mask, v, 0.0)


def _is_within(g: Gram) -> bool:
    """Whether ``g`` was pooled within parts (``merge(within=True)``)."""
    return g.get("within_parts") is not None


def _refuse_within_union(what: str, parts: Sequence[Gram]) -> None:
    """Refuse to pool a Gram pooled within parts as a union beside others:
    its means are 0, the demeaned rows', so the union would add the gap
    from 0 to the other parts' means as if their rows had not been
    demeaned."""
    for i, p in enumerate(parts):
        if _is_within(p):
            msg = (
                f"{what}: Gram {i} was pooled within parts (within_parts={p['within_parts']}), "
                "so its means are 0, and pooling it as a union would add the gap from 0 to the "
                "other Grams' means as if its rows had not been centered. Pass within=True to "
                "pool every Gram within parts."
            )
            raise ValueError(msg)


def _target_parts(np: Any, g: Gram) -> Any:
    """Per target, the parts ``g`` holds: its ``target_within_parts`` if it
    was pooled within, else 1 for each target with weight and 0 for one
    without."""
    if _is_within(g):
        return np.asarray(g["target_within_parts"], dtype=np.int64)
    return (np.asarray(g["target_weights"], dtype=float) > 0.0).astype(np.int64)


def _centred_rows(np: Any, g: Gram, icept: int, m: int, k: int) -> Any:
    """Every target's centred cross-moments, ``m x k``: ``cross_centered``,
    or in a mapping without it, as :func:`solve` forms them."""
    cc = g.get("cross_centered")
    if cc is not None and len(cc):
        return np.asarray(cc, dtype=float).reshape(m, k).copy()
    if m == 0:
        return np.zeros((0, k))
    ybar = _ybar_of(np, g, icept)
    if ybar is None:
        msg = (
            "rheon.gram.merge: within=True needs each target's cross-moments about its means, but "
            "a Gram has no cross_centered, and no intercept column or target_means to center "
            "them at. Pass the Grams as ModelBank.gram() returns them, which carry "
            "cross_centered."
        )
        raise ValueError(msg)
    return np.stack([_cross_centered(np, g, t, _means_of(np, g, t), ybar[t]) for t in range(m)])


def _merge_within(np: Any, parts: list[Gram], cols: list[str], targets: list[str]) -> Gram:
    """:func:`merge` with ``within=True``: the parts' moments about their
    own means, folded in order, and the Gram of the rows demeaned part by
    part around them. The fold is
    ``rheon_core::gramfit::merge_within``'s, entry for entry, so
    :func:`solve_subsets` agrees with it to the bit."""
    packed = all(_is_packed(np, p) for p in parts)
    k = len(cols)
    _, icept = _feature_slots(parts[0], None)

    def matrix(p: Gram) -> Any:
        if packed:
            return np.asarray(p["comoments"], dtype=float)
        return _comoments(np, p)

    w = float(parts[0]["weight_sum"])
    como = matrix(parts[0]).copy()
    scale, tscale = _kish_scales(np, parts)
    q = _q_of(parts[0], scale)
    for p in parts[1:]:
        wb = float(p["weight_sum"])
        total = w + wb
        if total > 0.0:
            como = _blend(np, w, como, wb, matrix(p), total)
        w = total
        q = None if q is None else _add_opt(q, _q_of(p, scale))

    tw = np.asarray(parts[0]["target_weights"], dtype=float).copy()
    m = len(tw)
    tvar = _opt(np, parts[0]["target_vars"])
    tq = _target_q(np, parts[0], tscale)
    cc = _centred_rows(np, parts[0], icept, m, k)
    for p in parts[1:]:
        twb = np.asarray(p["target_weights"], dtype=float)
        ttotal = tw + twb
        live = ttotal > 0.0
        a = np.divide(tw, ttotal, out=np.zeros_like(ttotal), where=live)
        b = np.divide(twb, ttotal, out=np.zeros_like(ttotal), where=live)
        here, there = tw > 0.0, twb > 0.0
        tvb = _held(np, there, _opt(np, p["target_vars"]))
        tvar = _held(np, here, tvar)
        tvar = None if tvar is None or tvb is None else a * tvar + b * tvb
        tq = None if tq is None else _add_opt(tq, _target_q(np, p, tscale))
        cc = a[:, None] * _held(np, here, cc) + b[:, None] * _held(
            np, there, _centred_rows(np, p, icept, m, k)
        )
        tw = ttotal

    # The demeaned rows' means: 0 for every feature, and the intercept's
    # constant 1.
    means = np.zeros(k)
    if icept >= 0:
        means[icept] = 1.0
    return {
        "group": None,
        "instance": None,
        "columns": cols,
        "targets": targets,
        "weight_sum": w,
        "n_kish": _kish_of(w, q, scale),
        "means": means,
        "comoments": como,
        "cross_moments": cc.copy(),
        "means_by_target": np.tile(means, (m, 1)),
        "cross_centered": cc,
        "target_weights": tw,
        "target_means": np.zeros(m),
        "target_vars": tvar,
        "target_n_kish": None if tq is None else _target_kish(np, tw, tq, tscale),
        "lags": None,
        "lag_comoments": None,
        "within_parts": sum(
            int(p["within_parts"]) if _is_within(p) else int(float(p["weight_sum"]) > 0.0)
            for p in parts
        ),
        "target_within_parts": sum(
            (_target_parts(np, p) for p in parts[1:]), _target_parts(np, parts[0])
        ),
    }


def _row_mapping(row: Any) -> dict[str, Any]:
    """One closed row as a mapping, from a one-row frame, a row of
    ``iter_rows(named=True)``, or a mapping already."""
    to_dicts = getattr(row, "to_dicts", None)
    if to_dicts is not None:  # a polars DataFrame
        rows = to_dicts()
        if len(rows) != 1:
            msg = (
                f"rheon.gram.from_row: row must be one closed group's row, but the frame has "
                f"{len(rows)} rows. Pass one row, such as closed.row(i, named=True) or "
                "closed[i]."
            )
            raise ValueError(msg)
        return dict(rows[0])
    try:
        return dict(row)
    except (TypeError, ValueError) as e:
        msg = (
            "rheon.gram.from_row: row must be a one-row frame of ModelBank.closed_groups(), a "
            f"row of its iter_rows(named=True), or a mapping, but its type is "
            f"{type(row).__name__}. Pass one of those."
        )
        raise TypeError(msg) from e


def _unvech(np: Any, flat: Any, k: int) -> Any:
    """The symmetric ``k x k`` matrix whose upper triangle, row by row, is
    ``flat`` -- the inverse of the closed row's packing."""
    v = np.asarray([np.nan if x is None else x for x in flat], dtype=float)
    want = k * (k + 1) // 2
    if v.size != want:
        msg = (
            f"rheon.gram.from_row: comoments must hold {want} entries, the upper triangle of a "
            f"Gram of {k} columns, but it holds {v.size}. Pass the row as "
            "ModelBank.closed_groups() wrote it."
        )
        raise ValueError(msg)
    m = np.zeros((k, k))
    iu = np.triu_indices(k)
    m[iu] = v
    return m + np.triu(m, 1).T


def _floats(np: Any, v: Any) -> Any:
    """A list column's values as floats, with null read as ``nan`` -- the
    frame writes null where the state says NaN (an undefined ``corr``, a
    target with no weighted row)."""
    return np.asarray([np.nan if x is None else x for x in v], dtype=float)


def from_row(row: Any) -> Gram:
    """Decode a closed group's row into a :class:`Gram`.

    Use it on rows returned by :meth:`~rheon.polars.ModelBank.closed_groups`
    (or reloaded from Parquet/IPC) so every :mod:`rheon.gram` and
    :mod:`rheon.corr` function works on closed groups. For groups still open in
    the bank, call :meth:`~rheon.polars.ModelBank.gram` directly.

    .. rubric:: Parameters

    ``row``
        A one-row ``DataFrame`` from
        :meth:`~rheon.polars.ModelBank.closed_groups`, a row dict from
        ``closed.iter_rows(named=True)``, or an equivalent mapping. Rows using
        the retired spelling ``cross_centred`` are refused.

    .. rubric:: Returns

    A :class:`Gram` with packed upper-triangle ``comoments`` unpacked to a full
    symmetric ``(k, k)`` float64 matrix and flattened ``cross_moments``,
    ``means_by_target``, and ``cross_centered`` reshaped to ``(n_targets, k)``.

    .. rubric:: Raises

    ``TypeError``
        ``row`` is not a one-row frame or mapping, or contains the deprecated
        key ``cross_centred``.
    ``ValueError``
        The row comes from a model without a Gram (``columns`` is null), the
        frame does not have exactly one row, or ``comoments`` length does not
        equal ``k * (k + 1) // 2``.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        blocks = rp.spec.ew_cov(
            "cov", features=["x0", "x1"], lam=1.0, group="block", group_close="monotone"
        )
        bank = rp.ModelBank([blocks])
        bank.fit_predict(df.with_columns(block=pl.int_range(pl.len()) // 100))
        closed = bank.closed_groups()                 # one row per closed block
        for row in closed.iter_rows(named=True):
            g = rp.gram.from_row(row)
            r = rp.gram.correlation(g)
            print(row["group"], round(float(r[0, 1]), 3))

    .. code-block:: text

        0 0.021
        1 0.108
        2 -0.053

    .. rubric:: See also

    - :meth:`~rheon.polars.ModelBank.closed_groups`, which produces these rows.
    - `Read Grams from saved files
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/read-grams-from-saved-files.md>`__.

    .. rubric:: Notes

    The decoded Gram is the same to the bit as what
    :meth:`~rheon.polars.ModelBank.gram` would have returned before the group
    closed. Storing only the upper triangle cuts serialized matrix size nearly
    in half with no loss of precision.
    """
    np = _np()
    d = _row_mapping(row)
    if "cross_centred" in d:
        msg = "rheon.gram.from_row: cross_centred was renamed cross_centered. Use cross_centered."
        raise TypeError(msg)
    cols = d.get("columns")
    if cols is None:
        name = d.get("spec")
        whose = "this closed group" if name is None else f"spec {name!r}'s closed group"
        msg = (
            f"rheon.gram.from_row: {whose} has no Gram, since only ewridge, lasso and ew_cov keep "
            "one. Pass a row of ModelBank.closed_groups() from one of those specs."
        )
        raise ValueError(msg)
    columns = list(cols)
    k = len(columns)
    targets = list(d.get("targets") or [])
    cross = _floats(np, d.get("cross_moments") or [])
    n_kish = d.get("n_kish")
    tkish = d.get("target_n_kish")
    return {
        "group": d.get("group"),
        "instance": d.get("instance"),
        "columns": columns,
        "targets": targets,
        "weight_sum": float(d["weight_sum"]),
        "n_kish": None if n_kish is None else float(n_kish),
        "means": _floats(np, d["means"]),
        "comoments": _unvech(np, d["comoments"], k),
        "cross_moments": cross.reshape(len(targets), k) if targets else np.zeros((0, k)),
        "means_by_target": _floats(np, d["means_by_target"]).reshape(len(targets), k)
        if targets and d.get("means_by_target")
        else np.zeros((0, k)),
        "cross_centered": _floats(np, d["cross_centered"]).reshape(len(targets), k)
        if targets and d.get("cross_centered")
        else (None if targets else np.zeros((0, k))),
        "target_weights": _floats(np, d.get("target_weights") or []),
        "target_means": None if d.get("target_means") is None else _floats(np, d["target_means"]),
        "target_vars": None if d.get("target_vars") is None else _floats(np, d["target_vars"]),
        "target_n_kish": None if tkish is None else _floats(np, tkish),
        "lags": None if d.get("lags") is None else [int(v) for v in d["lags"]],
        "lag_comoments": None
        if d.get("lag_comoments") is None
        else _floats(np, d["lag_comoments"]).reshape(len(d["lags"]), k, k),
    }


def _opt(np: Any, v: Any) -> Any:
    return None if v is None else np.asarray(v, dtype=float).copy()


def _add_opt(a: Any, b: Any) -> Any:
    return None if b is None else a + b


def _pow2_below(v: float) -> float:
    """The power of two at or below ``v``, 1 where ``v`` is not a positive
    normal double: a scale a weight is read over, which divides it exactly."""
    if math.isfinite(v) and v >= sys.float_info.min:
        return math.ldexp(1.0, math.frexp(v)[1] - 1)
    return 1.0


def _kish_scales(np: Any, parts: list[Gram]) -> tuple[float, Any]:
    """The scales each sum of squared weights is read at: the power of two
    at or below the largest ``weight_sum`` of any part, and per target the
    one at or below its largest target weight. A weight read over its scale
    is near 1, so its square neither underflows below ``1.5e-154`` nor
    overflows past ``1.3e154``, and a power of two divides exactly, so in
    that range every Kish size is the unscaled form's to the bit (as
    ``rheon_core::gramfit::merge`` reads them)."""
    top = max((float(p["weight_sum"]) for p in parts), default=0.0)
    tws = np.stack([np.asarray(p["target_weights"], dtype=float) for p in parts])
    ttop = np.nan_to_num(np.nanmax(np.where(np.isnan(tws), 0.0, tws), axis=0), posinf=0.0)
    return _pow2_below(top), np.array([_pow2_below(float(v)) for v in ttop])


def _q_of(g: Gram, s: float) -> float | None:
    """`sum(w**2)` behind the feature moments over ``s**2``, back out of
    `n_kish`: 0 for a part that learned nothing, whose `n_kish` is None for
    want of a weight to divide by, not for want of the sums."""
    w = float(g["weight_sum"])
    if w == 0.0:
        return 0.0
    nk = g.get("n_kish")
    if nk is None or not nk > 0.0:
        return None
    ws = w / s
    return ws * ws / float(nk)


def _kish_of(w: float, q: float | None, s: float) -> float | None:
    """Kish's size ``W**2 / Q`` from ``Q`` over ``s**2``: None where the sum
    is unknown or holds nothing."""
    if q is None or not q > 0.0:
        return None
    ws = w / s
    return ws * ws / q


def _target_q(np: Any, g: Gram, s: Any) -> Any:
    """Each target's `sum(w**2)` over its scale ``s**2``, back out of
    `target_n_kish`: 0 where the part has no weight for the target, and NaN
    where it has weight but no Kish size (NaN, or 0: it could not count its
    rows), so the merged size is unknown rather than one that counts the
    part's weight and none of its rows."""
    nk = g.get("target_n_kish")
    if nk is None:
        return None
    nk = np.asarray(nk, dtype=float)
    ws = np.asarray(g["target_weights"], dtype=float) / s
    known = np.isfinite(nk) & (nk > 0.0)
    q = np.divide(ws * ws, nk, out=np.full_like(ws, np.nan), where=known)
    return np.where(ws > 0.0, q, 0.0)


def _target_kish(np: Any, tw: Any, tq: Any, s: Any) -> Any:
    """Each target's Kish size from its weight and its `Q` over its scale
    squared: NaN where `Q` is unknown or holds nothing."""
    ws = tw / s
    return np.divide(ws * ws, tq, out=np.full_like(tq, np.nan), where=tq > 0.0)


def _spread_weight(w: float, wb: float, total: float) -> float:
    """The spread term's weight ``w wb / total**2``, read in shares where the
    product or the square leaves the doubles (past ``1.3e154`` or below
    ``1.5e-154``), and in the plain form wherever it is a number, so a merge
    in range keeps its bits. The square is Python's ``total**2``, which can
    differ from ``total * total`` in the last bit; it is kept so that a
    merge in range keeps the bits it had."""
    try:
        tt = total**2
    except OverflowError:
        tt = math.inf
    plain = w * wb / tt if tt > 0.0 else math.nan
    if math.isfinite(plain) and plain > 0.0:
        return plain
    return (w / total) * (wb / total)


def _blend(np: Any, w: float, a: Any, wb: float, b: Any, total: float) -> Any:
    """``(w a + wb b) / total``, read in shares where a product leaves the
    doubles; ``a`` alone where ``wb`` is 0 and ``b`` alone where ``w`` is,
    so a part that adds nothing adds nothing even where its moments are NaN."""
    if wb == 0.0:
        return a
    if w == 0.0:
        return np.array(b, dtype=float, copy=True)
    plain = (w * a + wb * b) / total
    off = ~np.isfinite(plain) & np.isfinite(a) & np.isfinite(b)
    if off.any():
        plain = np.where(off, (w / total) * a + (wb / total) * b, plain)
    return plain


@renamed_keywords("rheon.gram.subset", {"cols": "columns"})
def subset(g: Gram, columns: Sequence[str | int]) -> Gram:
    """Select a subset of a Gram's columns in the order given.

    Use it to fit or diagnose a smaller design—such as stepwise selection or
    information-criterion search—from a wider single-pass Gram. For a single
    fit without building a new Gram, pass ``features`` directly to
    :func:`solve`, :func:`lasso_path`, :func:`lars_path`, or
    :func:`coef_stats`.

    .. rubric:: Parameters

    ``g``
        A :class:`Gram` returned by :meth:`~rheon.polars.ModelBank.gram`,
        :func:`merge`, or :func:`from_row`.
    ``columns``
        Column names or integer positions (negative positions count from the
        end) to keep. Include ``"intercept"`` (:data:`INTERCEPT`) to keep an
        intercept; **omitting it makes all downstream fits go through the
        origin** (reading raw moments ``E[z z']`` and ``E[z y]`` without
        centering, matching ``fit_intercept=False``). The deprecated keyword
        ``cols`` is refused.

    .. rubric:: Returns

    A :class:`Gram` restricted to ``columns`` (promoting ``comoments`` to
    float64 while preserving ``packed`` layout if present). Targets are
    unchanged.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``g`` is not a mapping.
    ``KeyError``
        A column name is not in ``g`` (or ``g`` lacks ``"columns"``).
    ``IndexError``
        A column position is out of range.
    ``TypeError``
        Deprecated keyword ``cols`` is passed.
    ``ValueError``
        A column is named twice, or an array in ``g`` does not match its column
        or target count.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge(
            "ridge", targets=["y"], features=["x0", "x1", "x2"], half_life=100.0
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        g = bank.gram("ridge")[0]
        narrow = rp.gram.subset(g, ["intercept", "x0"])     # the fit on x0 alone
        print(narrow["columns"], rp.gram.solve(narrow).round(2))

    .. code-block:: text

        ['intercept', 'x0'] [1.03 1.81]

    .. rubric:: See also

    - :func:`solve`, whose ``features`` narrows one fit in place.
    - *Every least-squares fit is a function of the Gram* in `docs/GRAM.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md>`__.

    .. rubric:: Notes

    Subsetting is exact: moments of a column subset are the corresponding
    principal sub-block of the full Gram.
    """
    np = _np()
    _check_shapes(np, g, "rheon.gram.subset")
    idx = _col_index(g, columns, "rheon.gram.subset")
    names = _columns(g, "rheon.gram.subset")
    _refuse_repeated(names, idx, "rheon.gram.subset", "columns")
    como = _comoments(np, g)
    cross = np.asarray(g["cross_moments"], dtype=float)
    by_target = g.get("means_by_target")
    by_target = None if by_target is None else np.asarray(by_target, dtype=float)
    cc = g.get("cross_centered")
    cc = None if cc is None else np.asarray(cc, dtype=float)
    lag = g.get("lag_comoments")
    return {
        **g,
        "columns": [names[i] for i in idx],
        "means": np.asarray(g["means"], dtype=float)[idx],
        "comoments": como[np.ix_(idx, idx)][np.triu_indices(len(idx))]
        if _is_packed(np, g)
        else como[np.ix_(idx, idx)],
        # By shape, not size: with no targets it is `0 x k`, of size 0,
        # and kept whole it was `k` wide beside the subset (review
        # 2026-11-23, MATH-6).
        "cross_moments": cross[:, idx] if cross.ndim == 2 else cross,
        "means_by_target": by_target[:, idx]
        if by_target is not None and by_target.ndim == 2
        else by_target,
        "cross_centered": cc[:, idx] if cc is not None and cc.ndim == 2 else cc,
        # The lagged matrices are over the same axes, so they slice the same
        # way -- in both, since a lagged matrix is not symmetric.
        "lag_comoments": None if lag is None else np.asarray(lag, dtype=float)[:, idx][:, :, idx],
    }


def correlation(g: Gram) -> Any:
    """Compute the correlation matrix of a Gram's columns from their co-moments.

    Use it to inspect column correlations or feed :mod:`rheon.corr` (whose
    functions also accept a :class:`Gram` directly, stripping the intercept).
    To check collinearity, use :func:`vif` or :func:`condition`.

    .. rubric:: Parameters

    ``g``
        A :class:`Gram` in any form returned by
        :meth:`~rheon.polars.ModelBank.gram`, :func:`merge`, :func:`subset`, or
        :func:`from_row`.

    .. rubric:: Returns

    A ``k x k`` float64 array ``C_ij / sqrt(C_ii C_jj)`` for the ``k`` columns
    of ``g``. Constant columns (including the intercept) have ``nan`` across
    their row and column rather than ``0.0``; columns with positive variance
    have ``1.0`` on the diagonal to rounding.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``g`` is not a mapping.
    ``KeyError``
        ``g`` lacks ``"columns"``.
    ``ValueError``
        An array in ``g`` does not match its column or target count.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ew_cov("cov", features=["x0", "x1", "x2"], half_life=100.0)
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        g = bank.gram("cov")[0]
        print(g["columns"])
        print(rp.gram.correlation(g).round(2))

    .. code-block:: text

        ['x0', 'x1', 'x2']
        [[ 1.    0.16  0.08]
         [ 0.16  1.   -0.01]
         [ 0.08 -0.01  1.  ]]

    .. rubric:: See also

    - :func:`vif` and :func:`condition`, design collinearity diagnostics.
    - :mod:`rheon.corr`, correlation repair, summaries, and scoring.
    - *Is the fit determined?* in `docs/GRAM.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md>`__ and
      `Find the columns that leave a fit undetermined
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/fit-a-ridge-from-a-gram.md#find-the-columns-that-leave-a-fit-undetermined>`__.

    .. rubric:: Notes

    The diagonal is ``C_ii / sqrt(C_ii)**2``, which came within 2.2e-16 of
    1 on 200 random matrices.
    """
    np = _np()
    _check_shapes(np, g, "rheon.gram.correlation")
    c = _comoments(np, g)
    s = np.sqrt(np.clip(np.diag(c), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = c / np.outer(s, s)
    r[~np.isfinite(r)] = np.nan
    dead = s <= 0.0
    r[dead, :] = np.nan
    r[:, dead] = np.nan
    return r


def solve(
    g: Gram,
    *,
    ridge: float | Sequence[float] = 0.0,
    target: str | int = 0,
    features: Sequence[str | int] | None = None,
    standardize: bool = False,
    constraints: tuple[Sequence[Sequence[float]], Sequence[float]] | None = None,
    coef_min: float | Sequence[float] | None = None,
    coef_max: float | Sequence[float] | None = None,
    coef_sum: float | None = None,
) -> Any:
    """Compute ridge or least-squares coefficients from a Gram in original feature units.

    Use it to solve least squares (``ridge=0``), a ridge grid, linearly
    constrained ridge, or box/sum-constrained quadratic programs offline on an
    exported :class:`Gram`. For L1/elastic-net grids use :func:`lasso_path`;
    for exact LARS knots use :func:`lars_path`; for parallel subset fits use
    :func:`solve_subsets`.

    .. rubric:: Parameters

    ``g``
        A :class:`Gram` from :meth:`~rheon.polars.ModelBank.gram`,
        :func:`merge`, :func:`subset`, or :func:`from_row`.
    ``ridge``
        Non-negative finite ridge penalty added to the mean-scale co-moments
        (matching :func:`rheon.spec.ewridge` under ``ridge_scale="mean"``), or
        a sequence of penalties returning one row per value. Default ``0.0``
        (ordinary least squares).
    ``target``
        Target name or integer position among ``g["targets"]``. Default ``0``.
    ``features``
        Optional feature column names or positions to fit on (omitted columns
        receive ``0.0`` in the returned vector). Default ``None`` fits all
        non-intercept columns. Refuses ``"intercept"`` and duplicates.
    ``standardize``
        When ``True``, solve in correlation form before rescaling back to
        original units (dropping zero-variance columns at ``0.0``). Match the
        spec's ``standardize`` flag to reproduce :meth:`~rheon.polars.ModelBank.coef`.
        Default ``False``.
    ``constraints``
        Optional linear equality constraints ``(R, r)`` enforcing
        ``R @ beta_slopes = r`` on active slopes (never the intercept) in
        original feature units, where ``R`` has shape ``(q, k)`` with full row
        rank and ``r`` has length ``q``. Solved in closed form as
        ``beta_c = beta - A R' (R A R')^-1 (R beta - r)`` (returning ``nan``
        if ``R A R'`` is singular). Mutually exclusive with ``coef_min``,
        ``coef_max``, and ``coef_sum``. Default ``None``.
    ``coef_min``, ``coef_max``, ``coef_sum``
        Optional slope box bounds and fixed slope sum (never the intercept) in
        original feature units (even with ``standardize=True``). ``coef_min``
        and ``coef_max`` accept a scalar broadcast across active slopes or a
        length-``k`` sequence (``-inf`` / ``inf`` leave an edge unbounded);
        ``coef_sum`` fixes the sum of active slopes to a finite scalar. Solved
        by the same Rust primal active-set QP as bounded
        :func:`rheon.spec.ewridge` (matching it to the bit), emitting
        :class:`~rheon.ReadinessWarning` if any ridge ends on a point that does
        not meet the optimality conditions.
        Mutually exclusive with ``constraints``. Default ``None``.

    .. rubric:: Returns

    A 1-d float64 array over ``g["columns"]`` (or 2-d ``(len(ridge), k)`` when
    ``ridge`` is a sequence), in :func:`rheon.spec.coef_index` order. At
    ``ridge=0`` on a collinear or singular Gram (any equilibrated eigenvalue at
    or below ``d_max * max(k, sqrt(n)) * eps``, where ``n`` is ``n_kish`` if
    positive, else ``target_n_kish[target]``, else ``weight_sum``), each
    identified coefficient (zero loading on every null direction) keeps its
    exact least-squares value, each unidentified coefficient is ``nan``, and
    the intercept is ``nan`` whenever the feature mean loads on a null
    direction. On a within-pooled Gram (``merge(within=True)``), the intercept
    is ``nan``.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``g`` is not a mapping, or ``constraints`` has invalid structure.
    ``TypeError``
        Non-numeric ``coef_min``, ``coef_max``, or ``coef_sum``.
    ``KeyError``, ``IndexError``
        Unknown or out-of-range ``target`` or ``features`` entry, or target
        requested on a target-less Gram.
    ``ValueError``
        Invalid ``ridge``, duplicate or intercept column in ``features``,
        mismatched Gram array sizes, ``constraints`` combined with bounds, or
        malformed / infeasible constraints or bounds.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge(
            "ridge", targets=["y"], features=["x0", "x1"], half_life=100.0,
            ridge=0.1, standardize=True,
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        g = bank.gram("ridge")[0]
        coef = rp.gram.solve(g, target="y", ridge=0.1, standardize=True)   # the spec's own fit
        grid = rp.gram.solve(g, target="y", ridge=[1e-6, 0.01, 0.1, 1.0])  # one row per ridge
        print(coef.round(3), grid.shape)

    .. code-block:: text

        [ 0.986  1.773 -0.884] (4, 3)

    .. rubric:: See also

    - :func:`coef_stats`, standard errors, ``t``-statistics, and ``R^2``.
    - :func:`lasso_path` and :func:`lars_path`, L1/elastic-net paths.
    - *A ridge and its t* in `docs/GRAM.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md>`__ and
      `Fit a ridge from a Gram
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/fit-a-ridge-from-a-gram.md>`__.

    .. rubric:: Notes

    Matches :func:`rheon.spec.ewridge` on the same Gram except for
    ``ridge_scale="sum"``, nonzero ``coef_prior``, and ``ridge=0`` on collinear
    columns (where ``ewridge`` emits the smallest coefficients that fit, with
    a :class:`~rheon.ReadinessWarning`, while :func:`solve` returns exact
    identified coefficients and ``nan`` for unidentified ones).

    With an intercept column, slopes solve the centered system
    ``(C + ridge * I) b = c`` using ``cross_centered[t]`` (or
    ``cross_moments[t] - m * ybar`` if absent) and recover
    ``b_0 = ybar - m . b``; without an intercept, all columns solve the
    uncentered system ``(E[z z'] + ridge * I) b = E[z y]``.

    When ``diag(C + ridge * I)`` spans a ratio of at most ``4`` (including all
    ``standardize=True`` calls), a single eigendecomposition ``V d V'`` solves
    an entire grid of ridges as ``V diag(1 / (d + r)) V' c``. For wider
    diagonal spreads, each ridge equilibrates columns by the square root of
    their diagonals so feature units from ``1e-10`` to ``1e10`` do not degrade
    conditioning, using a direct solve for ``ridge > 0`` and an equilibrated
    eigendecomposition at ``ridge == 0``.
    """
    np = _np()
    _check_shapes(np, g, "rheon.gram.solve")
    ridges = np.atleast_1d(np.asarray(ridge, dtype=float))
    if not np.all(np.isfinite(ridges) & (ridges >= 0.0)):
        # A negative ridge solved a different, possibly indefinite, system
        # and returned it as the fit (review round 4, YB12).
        msg = (
            f"rheon.gram.solve: ridge must be finite and at least 0, but it is "
            f"{float(ridges[0]) if np.ndim(ridge) == 0 else ridges.tolist()!r}. Set "
            "ridge to 0 for no shrinkage, or to a finite positive value."
        )
        raise ValueError(msg)
    t = _target_index(g, target, "rheon.gram.solve")
    slots, icept = _feature_slots(g, features, "rheon.gram.solve")
    has_bounds = coef_min is not None or coef_max is not None or coef_sum is not None
    if has_bounds and constraints is not None:
        msg = (
            "rheon.gram.solve: coef_min, coef_max and coef_sum cannot be used with "
            "constraints: linear equality constraints and slope bounds solve different "
            "systems. Leave out constraints, or leave out coef_min, coef_max and coef_sum."
        )
        raise ValueError(msg)
    scalar = np.ndim(ridge) == 0
    k = len(_columns(g, "rheon.gram.solve"))
    if has_bounds:
        lo, hi, sum_val, is_trivial = _parmax_ses(
            coef_min, coef_max, coef_sum, len(slots), "rheon.gram.solve"
        )
        if not is_trivial:
            raw, hit_max_iter = _native.gram_qp_solve(
                _native_gram(np, g, icept),
                t,
                slots,
                icept if icept >= 0 else None,
                [float(r) for r in ridges],
                bool(standardize),
                lo,
                hi,
                sum_val,
            )
            out = np.frombuffer(raw, dtype=np.float64).reshape(len(ridges), k).copy()
            if any(hit_max_iter):
                warnings.warn(
                    ReadinessWarning(
                        "rheon.gram.solve: the bounded quadratic program ended on a point "
                        "that does not meet its optimality conditions on one or more ridges; "
                        "returning its last iterate."
                    ),
                    stacklevel=_user_stacklevel(),
                )
            return out[0] if scalar else out
    parsed_constraints = (
        None
        if constraints is None
        else _parse_constraints(np, constraints, len(slots), "rheon.gram.solve")
    )

    means = np.asarray(g["means"], dtype=float)
    cross = np.asarray(g["cross_moments"], dtype=float)[t]
    como = _comoments(np, g)
    out = np.zeros((len(ridges), k))

    m, ybar = means, 0.0
    if icept >= 0:
        m = _means_of(np, g, t)
        ybar = cross[icept]
        a = como[np.ix_(slots, slots)]
        b = _cross_centered(np, g, t, m, ybar)[slots]
    else:
        a = como[np.ix_(slots, slots)] + np.outer(means[slots], means[slots])
        b = cross[slots]
    if standardize:
        s = np.sqrt(np.clip(np.diag(a), 0.0, None))
        keep = [i for i in range(len(slots)) if s[i] > 0.0]
    else:
        s = np.ones(len(slots))
        keep = list(range(len(slots)))
    singular_icept: dict[int, float] = {}
    if keep:
        kk = np.ix_(keep, keep)
        cols = [slots[i] for i in keep]
        if parsed_constraints is None:
            m_in = (m[cols] / s[keep]) if (icept >= 0 and not _is_within(g)) else None
            rows, singular_icept = _ridge_solves_with_intercept(
                np,
                a[kk] / np.outer(s[keep], s[keep]),
                b[keep] / s[keep],
                ridges,
                m_in=m_in,
                ybar=ybar,
                n_eff=_gram_n_eff(np, g, t),
            )
            out[:, cols] = rows / s[keep]
        else:
            r_mat, r_rhs = parsed_constraints
            c_mat = r_mat[:, keep] / s[keep]
            rows = _ridge_solves_constrained(
                np,
                a[kk] / np.outer(s[keep], s[keep]),
                b[keep] / s[keep],
                ridges,
                c_mat,
                r_rhs,
            )
            bad = ~np.all(np.isfinite(rows), axis=1)
            out[:, cols] = rows / s[keep]
            if np.any(bad):
                out[bad, :] = np.nan
    elif parsed_constraints is not None:
        out[:, :] = np.nan
    if icept >= 0:
        if _is_within(g):
            out[:, icept] = np.nan
        else:
            good = np.all(np.isfinite(out[:, slots]), axis=1)
            out[good, icept] = ybar - out[good][:, slots] @ m[slots]
            out[~good, icept] = np.nan
            for idx, val in singular_icept.items():
                out[idx, icept] = val
    return out[0] if scalar else out


def _parmax_ses(
    coef_min: float | Sequence[float] | None,
    coef_max: float | Sequence[float] | None,
    coef_sum: float | None,
    k_slopes: int,
    who: str,
) -> tuple[list[float], list[float], float | None, bool]:
    """Validate and expand ``coef_min``, ``coef_max``, and ``coef_sum``."""

    def expand(val: Any, default: float, name: str) -> list[float]:
        if val is None:
            return [default] * k_slopes
        if isinstance(val, (bool, str, bytes, Mapping)):
            msg = (
                f"{who}: {name} must be a number or a sequence of numbers, "
                f"but it is {type(val).__name__}. Pass a number or a sequence of numbers."
            )
            raise TypeError(msg)
        if isinstance(val, numbers.Real):
            return [float(val)] * k_slopes
        if not isinstance(val, Sequence):
            try:
                val = list(val)
            except TypeError as exc:
                msg = (
                    f"{who}: {name} must be a number or a sequence of numbers, "
                    f"but it is {type(val).__name__}. Pass a number or a sequence of numbers."
                )
                raise TypeError(msg) from exc
        out: list[float] = []
        for x in val:
            if isinstance(x, bool) or not isinstance(x, numbers.Real):
                msg = (
                    f"{who}: {name} entries must be numbers, but found {type(x).__name__}. "
                    f"Pass finite numbers or infinities in {name}."
                )
                raise TypeError(msg)
            out.append(float(x))
        return out

    lo = expand(coef_min, -math.inf, "coef_min")
    hi = expand(coef_max, math.inf, "coef_max")
    sum_val: float | None = None
    if coef_sum is not None:
        if isinstance(coef_sum, bool) or not isinstance(coef_sum, numbers.Real):
            msg = (
                f"{who}: coef_sum must be a finite number, "
                f"but it is {type(coef_sum).__name__}. Pass a finite number or None."
            )
            raise TypeError(msg)
        sum_val = float(coef_sum)
    is_trivial = (
        len(lo) == k_slopes
        and len(hi) == k_slopes
        and sum_val is None
        and all(math.isinf(x) and x < 0.0 for x in lo)
        and all(math.isinf(x) and x > 0.0 for x in hi)
    )
    return lo, hi, sum_val, is_trivial


def _parse_constraints(
    np: Any,
    constraints: Any,
    k_slopes: int,
    who: str,
) -> tuple[Any, Any]:
    """Check ``constraints=(R, r)`` for ``k_slopes`` slope columns by the
    rules a spec's ``constraints`` is checked by: its type as the spec
    builders read the annotation, then the native check (shape, finite
    values, no zero row, full row rank) the spec's goes through, so a pair a
    bank fitted under is a pair this solves under (review 584, P6-9)."""
    from rheon import _spec

    pair = tuple(constraints) if isinstance(constraints, list) else constraints
    hint = tuple[Sequence[Sequence[float]], Sequence[float]]
    if isinstance(constraints, (str, bytes, Mapping)) or not _spec._matches(pair, hint):
        msg = (
            f"{who}: constraints must be a pair (R, r) of a list of rows of numbers and a list "
            f"of numbers, but it is {constraints!r}. Pass R of shape (q, {k_slopes}) and r of "
            "length q."
        )
        raise WrongTypeError(msg)
    table = _spec._constraints_table(pair)
    _native.validate_constraints(table["matrix"], table["rhs"], k_slopes, who)
    r_mat = np.asarray(table["matrix"], dtype=float)
    rhs = np.asarray(table["rhs"], dtype=float)
    # A row and its right-hand side scaled together are one constraint, so
    # each is taken by its largest entry: a row at 1e200 or 1e-200, which
    # the check accepts, would overflow or underflow the solve's products.
    scale = np.max(np.abs(r_mat), axis=1)
    return r_mat / scale[:, None], rhs / scale


def _ridge_solves_constrained(
    np: Any,
    a: Any,
    b: Any,
    ridges: Any,
    c_mat: Any,
    rhs: Any,
) -> Any:
    """Constrained ``min 0.5 x'(a + r I)x - b'x s.t. c_mat x = rhs`` per ridge."""
    k = len(b)
    q = c_mat.shape[0]
    out = np.full((len(ridges), k), np.nan)
    diag = np.clip(np.diag(a), 0.0, None)
    b_all = np.column_stack([b, c_mat.T])

    def solve_one(r: float) -> Any:
        e = np.sqrt(diag + r)
        e = np.where(e > 0.0, e, 1.0)
        h = (a + r * np.eye(k)) / np.outer(e, e)
        rhs_e = b_all / e[:, None]
        x_all = None
        if r > 0.0:
            try:
                x_all = np.linalg.solve(h, rhs_e) / e[:, None]
            except np.linalg.LinAlgError:
                x_all = None
        if x_all is None:
            d, v = np.linalg.eigh(h)
            if not np.all(d > 0.0):
                return np.full(k, np.nan)
            x_all = (v @ ((v.T @ rhs_e) / d[:, None])) / e[:, None]
        if not np.all(np.isfinite(x_all)):
            return np.full(k, np.nan)
        x_u = x_all[:, 0]
        u = x_all[:, 1:]
        m_mat = c_mat @ u
        m_mat = 0.5 * (m_mat + m_mat.T)
        dm = np.sqrt(np.clip(np.diag(m_mat), 0.0, None))
        if not np.all((dm > 0.0) & np.isfinite(dm)):
            return np.full(k, np.nan)
        m_hat = m_mat / np.outer(dm, dm)
        try:
            l_m = np.linalg.cholesky(m_hat)
        except np.linalg.LinAlgError:
            return np.full(k, np.nan)
        if not np.all(np.diag(l_m) ** 2 > 1e-12):
            return np.full(k, np.nan)
        if q > 1 and np.linalg.cond(m_hat) > 1e14:
            return np.full(k, np.nan)
        res = (c_mat @ x_u - rhs) / dm
        # Solve L_m L_m' lam_hat = res via forward/back solve.
        y_m = np.linalg.solve(l_m, res)
        lam_hat = np.linalg.solve(l_m.T, y_m)
        x_c = x_u - u @ (lam_hat / dm)
        return x_c if np.all(np.isfinite(x_c)) else np.full(k, np.nan)

    for i, r in enumerate(ridges):
        out[i] = solve_one(float(r))
    return out


#: How far apart a system's diagonal may be, largest over smallest, for a
#: ridge to ride the eigendecomposition of the system as given. That
#: decomposition's eigenvalues are accurate to ``u`` times the largest, which
#: in the coordinates the solve is accurate in -- each column scaled by the
#: root of its diagonal -- is a backward error up to this ratio times the
#: equilibrated solve's: four costs at most two bits.
_SHORTCUT_SPREAD = 4.0


def _gram_n_eff(np: Any, g: Gram, t: int) -> float:
    """Effective sample size over which rounding accumulated in ``g``'s Gram:
    ``n_kish`` when present and positive, else ``target_n_kish[t]``, else
    ``weight_sum`` if positive, else ``0.0``."""
    nk = g.get("n_kish")
    if nk is not None:
        val = float(nk)
        if math.isfinite(val) and val > 0.0:
            return val
    tnk = g.get("target_n_kish")
    if tnk is not None:
        arr = np.asarray(tnk, dtype=float)
        if 0 <= t < arr.size:
            val = float(arr[t])
            if math.isfinite(val) and val > 0.0:
                return val
    ws = g.get("weight_sum")
    if ws is not None:
        val = float(ws)
        if math.isfinite(val) and val > 0.0:
            return val
    return 0.0


def _solve_singular_zero_ridge(
    np: Any,
    a: Any,
    b: Any,
    diag: Any,
    *,
    m_in: Any = None,
    ybar: float = 0.0,
    n_eff: float = 0.0,
) -> tuple[bool, Any, float]:
    """Check ``a x = b`` at ``ridge = 0`` for rank deficiency in equilibrated
    coordinates using tolerance ``d_max * max(k, sqrt(n_eff)) * eps`` so that
    accumulated Gram rounding (which grows like ``O(sqrt(n_eff) * eps)``) is
    recognized alongside eigensolver error ``k * eps``.

    Returns ``(is_singular, slopes, intercept)``. When ``is_singular`` is
    ``False`` the caller uses the exact full-rank solve unchanged to the bit.
    When ``True``, identified slope coordinates take their exact least-squares
    values, unidentified coordinates are ``nan``, and ``intercept`` is
    ``ybar - m_in @ x_pinv`` when ``m_in`` is orthogonal to every null
    direction, else ``nan``."""
    k = len(b)
    eps = float(np.finfo(float).eps)
    e = np.sqrt(diag)
    e = np.where(e > 0.0, e, 1.0)
    h = a / np.outer(e, e)
    d, v = np.linalg.eigh(h)
    d_max = float(d[-1]) if k else 0.0
    scale = max(float(k), math.sqrt(n_eff)) if n_eff > 0.0 else float(k)
    tol = d_max * scale * eps if d_max > 0.0 else 0.0
    null = d <= tol
    if not np.any(null):
        return False, None, math.nan

    # Identified coordinates have zero loading in every null direction;
    # the equilibrated pseudo-inverse agrees with every solution of `a x = b`
    # on every identified coordinate.
    pos = ~null
    if np.any(pos):
        x_pinv = (v[:, pos] @ ((v[:, pos].T @ (b / e)) / d[pos])) / e
    else:
        x_pinv = np.zeros(k, dtype=float)
    v_null = v[:, null]
    unidentified = np.sum(v_null**2, axis=1) > eps
    slopes = np.where(unidentified, np.nan, x_pinv)

    icept_val = math.nan
    if m_in is not None:
        # Null directions in `rows` coordinates are columns of `E^{-1} V_0`.
        # Intercept is identified iff `m_in` is orthogonal to every null direction.
        u_null = v_null / e[:, None]
        proj = m_in @ u_null
        denom = np.sqrt(proj**2 + 1.0 + np.sum((m_in[:, None] * u_null) ** 2, axis=0))
        if np.all(np.abs(proj) <= math.sqrt(eps) * denom):
            icept_val = float(ybar - float(m_in @ x_pinv))
    return True, slopes, icept_val


def _ridge_solves_with_intercept(
    np: Any,
    a: Any,
    b: Any,
    ridges: Any,
    *,
    m_in: Any = None,
    ybar: float = 0.0,
    n_eff: float = 0.0,
) -> tuple[Any, dict[int, float]]:
    """Solve ``(a + r I) x = b`` per ridge, returning ``(out, singular_icept)``
    where ``singular_icept`` maps each singular ``r == 0`` row index to its
    identified intercept (or ``nan`` when unidentified)."""
    k = len(b)
    out = np.empty((len(ridges), k))
    diag = np.clip(np.diag(a), 0.0, None)
    eps = float(np.finfo(float).eps)
    scale = max(float(k), math.sqrt(n_eff)) if n_eff > 0.0 else float(k)
    singular_icept: dict[int, float] = {}

    def equilibrated(r: float) -> Any:
        e = np.sqrt(diag + r)
        e = np.where(e > 0.0, e, 1.0)
        h = (a + r * np.eye(k)) / np.outer(e, e)
        if r > 0.0:
            # Positive definite: an LU solve, backward stable on it and a
            # tenth of an eigendecomposition's work.
            try:
                return np.linalg.solve(h, b / e) / e
            except np.linalg.LinAlgError:
                pass
        d, v = np.linalg.eigh(h)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (v @ ((v.T @ (b / e)) / d)) / e

    raw = None
    zero_cache: tuple[bool, Any, float] | None = None
    for i, r in enumerate(ridges):
        rf = float(r)
        spread = (diag.max() + rf) / (diag.min() + rf) if diag.min() + rf > 0.0 else np.inf
        if spread <= _SHORTCUT_SPREAD:
            if raw is None:
                d, v = np.linalg.eigh(a)
                raw = (d, v, v.T @ b)
            d, v, vb = raw
            if rf == 0.0 and (
                d.size == 0
                or float(d[0]) <= 2.0 * _SHORTCUT_SPREAD * max(float(d[-1]), 0.0) * scale * eps
            ):
                if zero_cache is None:
                    zero_cache = _solve_singular_zero_ridge(
                        np, a, b, diag, m_in=m_in, ybar=ybar, n_eff=n_eff
                    )
                is_sing, slopes, icept_val = zero_cache
                if is_sing:
                    out[i] = slopes
                    singular_icept[i] = icept_val
                    continue
            with np.errstate(divide="ignore", invalid="ignore"):
                out[i] = v @ (vb / (d + rf))
        else:
            if rf == 0.0:
                if zero_cache is None:
                    zero_cache = _solve_singular_zero_ridge(
                        np, a, b, diag, m_in=m_in, ybar=ybar, n_eff=n_eff
                    )
                is_sing, slopes, icept_val = zero_cache
                if is_sing:
                    out[i] = slopes
                    singular_icept[i] = icept_val
                    continue
            out[i] = equilibrated(rf)
    return out, singular_icept


def _ridge_solves(np: Any, a: Any, b: Any, ridges: Any) -> Any:
    """``(a + r I) x = b`` for each ridge ``r``, one row of ``x`` per ridge.

    A solve of a symmetric positive definite system is accurate in the
    coordinates that scale each column by the root of its diagonal: there
    the system is the equilibrated ``H = E^-1 a E^-1`` with a diagonal of 1,
    and its condition, not ``a``'s, is what the answer can lose. ``eigh``
    finds eigenvalues accurate to ``u`` times the largest, so on ``a`` as
    given, with columns from ``1e-10`` to ``1e10``, a small column's
    eigenvalue (``1e-20``) is lost beside ``1e20``. So the eigendecomposition
    is taken of ``H``, and scaled back: ``x = E^-1 V diag(1/d) V' E^-1 b``.

    A uniform ridge on ``a`` is a diagonal ``r E^-2`` on ``H``, which ``H``'s
    eigenvectors do not diagonalize, so one decomposition serves every ridge
    only on ``a`` as given. That shortcut is kept where it is accurate: where
    ``a + r I``'s diagonal spreads by no more than ``_SHORTCUT_SPREAD``,
    largest over smallest, so that equilibrating would change little. There
    ``x = V diag(1/(d + r)) V' b`` from ``a``'s own decomposition, taken once,
    as before. Elsewhere each ridge is solved on its own equilibrated ``a +
    r I``: by an LU solve where ``r > 0`` and the matrix is positive
    definite, by its eigendecomposition at ``r = 0``, where a singular system
    returns identified coefficients and ``nan`` for unidentified ones."""
    out, _ = _ridge_solves_with_intercept(np, a, b, ridges)
    return out


@renamed_keywords("rheon.gram.lasso_path", {"lambdas": "penalties"})
def lasso_path(
    g: Gram,
    penalties: Sequence[float],
    *,
    l1_ratio: float = 1.0,
    penalty_weights: Sequence[float] | None = None,
    target: str | int = 0,
    features: Sequence[str | int] | None = None,
    max_iter: int = 1000,
    tol: float = 1e-10,
) -> Any:
    """Compute the elastic-net path from a Gram across a penalty grid.

    Use it to fit the lasso or elastic net offline over user-chosen penalties,
    matching :func:`rheon.spec.lasso`. For exact lasso knots without choosing a
    grid, use :func:`lars_path`; for pure ridge, use :func:`solve`.

    .. rubric:: Parameters

    ``g``
        A :class:`Gram` from :meth:`~rheon.polars.ModelBank.gram`,
        :func:`merge`, :func:`subset`, or :func:`from_row`.
    ``penalties``
        Sequence of non-negative finite penalties ``l`` (preferably ordered
        from large to small so each penalty warm-starts from the previous one),
        matching :func:`rheon.spec.lasso`'s ``penalties``. The deprecated
        keyword ``lambdas`` is refused.
    ``l1_ratio``
        L1 share of the penalty in ``[0, 1]`` (``1.0`` is lasso; ``0.0`` is
        standardized ridge). Default ``1.0``.
    ``penalty_weights``
        Optional non-negative finite per-feature penalty multipliers in
        ``features`` order (or non-intercept ``columns`` order). ``0.0`` leaves
        a feature unpenalized; zero-variance columns are still dropped. Default
        ``None`` sets all weights to ``1.0``.
    ``target``, ``features``
        As in :func:`solve`.
    ``max_iter``
        Maximum coordinate-descent sweeps per penalty (at least ``1``). Default
        ``1000``.
    ``tol``
        Positive finite stopping tolerance: descent stops when no standardized
        coefficient moves by ``tol * s`` or more, where ``s`` is the target's
        spread (see Notes). Default ``1e-10``.

    .. rubric:: Returns

    A ``(len(penalties), k)`` float64 array over ``g["columns"]`` in original
    feature units with recovered intercept (``nan`` on within-pooled Grams),
    comparable directly to :meth:`~rheon.polars.ModelBank.coef`. Emits
    :class:`~rheon.ReadinessWarning` listing any penalty that reached
    ``max_iter`` without meeting ``tol``.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``g`` is not a mapping.
    ``TypeError``
        Deprecated keyword ``lambdas`` is passed.
    ``KeyError``, ``IndexError``
        As in :func:`solve`.
    ``ValueError``
        Out-of-range ``penalties``, ``l1_ratio``, ``max_iter``, ``tol``, or
        ``penalty_weights``; invalid ``features``; or mismatched Gram arrays.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        g = bank.gram("ridge")[0]
        path = rp.gram.lasso_path(g, [1.0, 0.1, 0.001], target="y")   # one row per penalty
        print(path.round(3) + 0.0)                                  # + 0.0 prints -0.0 as 0.0

    .. code-block:: text

        [[ 0.966  0.784  0.   ]
         [ 0.991  1.848 -0.885]
         [ 0.992  1.968 -1.002]]

    .. rubric:: See also

    - :func:`lars_path`, exact lasso knots without a penalty grid.
    - :func:`solve`, ridge solutions on the same Gram.
    - *Choosing columns on the lasso path* in `docs/GRAM.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md>`__ and
      `Choose columns on the lasso path
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/choose-columns-on-the-lasso-path.md#choose-columns-on-a-grams-lasso-path>`__.

    .. rubric:: Notes

    Runs the Rust cyclic coordinate-descent kernel from :func:`rheon.spec.lasso`
    in standardized (correlation) coordinates, warm-starting each penalty from
    the previous one:

    .. code-block:: text

        b_i = soft(rho_i, l * l1_ratio * pw_i) / (C_ii + l * (1 - l1_ratio) * pw_i)
        soft(v, t) = sign(v) * max(|v| - t, 0)

    With an intercept, moments are centered at the target's own means; without
    an intercept, raw moments are used. The scale-free stopping threshold uses
    target spread ``s`` (standard deviation with an intercept, root mean square
    through the origin, floored by ``max_i |d_i|``). On 15 features across
    seven penalties, ``tol=1e-10`` took the same time as ``1e-7`` (0.07 ms)
    while landing within ``3e-10`` of the converged path. Strongly correlated
    features with condition number ``kappa`` slow cyclic descent to roughly
    ``kappa / 4`` sweeps per e-fold; use :func:`lars_path` when exact knots are
    needed on collinear designs.
    """
    np = _np()
    _check_shapes(np, g, "rheon.gram.lasso_path")
    # Each was taken as given: `max_iter=0` returned the intercept with every
    # slope 0, a fully penalised fit to look at, and `tol=nan` never stopped
    # early (review round 4, YB12).
    lams = np.asarray(penalties, dtype=float).reshape(-1)
    if not np.all(np.isfinite(lams) & (lams >= 0.0)):
        msg = (
            "rheon.gram.lasso_path: penalties must be finite and at least 0, but they are "
            f"{lams.tolist()!r}. Set each penalty to 0 for no shrinkage, or to a finite "
            "positive value."
        )
        raise ValueError(msg)
    if not 0.0 <= l1_ratio <= 1.0:
        msg = (
            f"rheon.gram.lasso_path: l1_ratio must be from 0 to 1, but it is {l1_ratio!r}. Set "
            "l1_ratio from 0 (a ridge) to 1 (the lasso)."
        )
        raise ValueError(msg)
    if max_iter < 1:
        msg = (
            f"rheon.gram.lasso_path: max_iter must be at least 1, but it is {max_iter!r}, and "
            "with no sweep of the descent every coefficient but the intercept stays at 0. Set "
            "max_iter to 1 or more."
        )
        raise ValueError(msg)
    if not (math.isfinite(tol) and tol > 0.0):
        msg = (
            f"rheon.gram.lasso_path: tol must be finite and above 0, but it is {tol!r}. Set tol "
            "to a small positive value, such as the default, 1e-10."
        )
        raise ValueError(msg)
    t = _target_index(g, target, "rheon.gram.lasso_path")
    slots, icept = _feature_slots(g, features, "rheon.gram.lasso_path")
    k = len(_columns(g, "rheon.gram.lasso_path"))
    pw = (
        np.ones(len(slots)) if penalty_weights is None else np.asarray(penalty_weights, dtype=float)
    )
    if pw.shape != (len(slots),):
        msg = (
            f"rheon.gram.lasso_path: penalty_weights must have one entry for each of the "
            f"{len(slots)} features, but it has shape {pw.shape}. Pass one weight for each "
            "feature, in the order of features, or of the Gram's columns without the intercept "
            "when features is not set."
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(pw) & (pw >= 0.0)):
        msg = (
            "rheon.gram.lasso_path: penalty_weights must be finite and at least 0, but they are "
            f"{pw.tolist()!r}. Set each weight to 0 to leave its feature unpenalized, or to a "
            "finite positive value."
        )
        raise ValueError(msg)
    flat, unconverged = _native.gram_cd_path(
        _native_gram(np, g, icept),
        t,
        slots,
        None if icept < 0 else icept,
        [float(v) for v in lams],
        float(l1_ratio),
        [float(v) for v in pw],
        int(max_iter),
        float(tol),
    )
    short = [float(v) for v, u in zip(lams, unconverged, strict=True) if u]
    if short:
        # Counted and said (task 278, D6): the rows were returned as the
        # descent left them with nothing to tell them apart.
        warnings.warn(
            ReadinessWarning(
                f"rheon.gram.lasso_path: the coordinate descent ran out of sweeps at {len(short)} "
                f"of {len(lams)} penalties, {short}, still moving a coefficient by tol times "
                f"the target's spread or more after max_iter = {max_iter} sweeps, so the path's "
                "rows at those penalties are where it stopped, short of the fit. Strongly "
                "correlated features slow the descent. Increase "
                "max_iter, or take the path's knots exactly from rheon.gram.lars_path."
            ),
            stacklevel=_user_stacklevel(),
        )
    return np.asarray(flat, dtype=float).reshape(len(lams), k)


def _native_gram(np: Any, g: Gram, icept: int) -> tuple[Any, ...]:
    """A Gram's arrays as the Rust fits read them: ``k`` and
    ``weight_sum``, then ``means``, ``comoments``, ``cross_moments``,
    ``means_by_target``, ``cross_centered``, ``target_weights``,
    ``target_means``, ``target_vars`` and ``target_n_kish``, each
    C-contiguous float64, and last ``target_within_parts`` as a list for a
    Gram pooled within parts, else ``None``. A mapping without ``means_by_target`` or
    ``cross_centered`` gets them as :func:`solve` forms them: ``means`` for
    every target, and ``cross_moments[t] - m * ybar``; one without a target
    moment gets ``nan`` for it."""
    k = len(_columns(g))
    means = np.ascontiguousarray(g["means"], dtype=np.float64)
    cross = np.ascontiguousarray(np.asarray(g["cross_moments"], dtype=np.float64).reshape(-1, k))
    m = cross.shape[0]
    by_target = g.get("means_by_target")
    if by_target is None or len(by_target) == 0:
        by_target = np.tile(means, (m, 1))
    by_target = np.ascontiguousarray(np.asarray(by_target, dtype=np.float64).reshape(m, k))
    cc = g.get("cross_centered")
    if cc is None or (len(cc) == 0 and m > 0):
        cc = np.zeros((m, k))
        if icept >= 0:
            for t in range(m):
                cc[t] = _cross_centered(np, g, t, by_target[t], cross[t][icept])
    cc = np.ascontiguousarray(np.asarray(cc, dtype=np.float64).reshape(m, k))
    # The co-moments go over as they are, float32 or packed included: the
    # Rust side reads every form, and a copy here would be the Gram's size.
    como = np.asarray(g["comoments"])
    if como.dtype not in (np.float64, np.float32):
        como = como.astype(np.float64)
    como = np.ascontiguousarray(como.reshape(-1))

    def per_target(key: str) -> Any:
        v = g.get(key)
        if v is None:
            return np.full(m, np.nan)
        return np.ascontiguousarray(v, dtype=np.float64).reshape(m)

    return (
        k,
        float(g["weight_sum"]),
        means,
        como,
        cross,
        by_target,
        cc,
        per_target("target_weights"),
        per_target("target_means"),
        per_target("target_vars"),
        per_target("target_n_kish"),
        [int(v) for v in g["target_within_parts"]] if _is_within(g) else None,
    )


def _limit(name: str, v: int | None, who: str) -> int | None:
    if v is None:
        return None
    # Any whole number, numpy's integers included (task 352), but not a bool.
    if isinstance(v, bool) or not isinstance(v, numbers.Integral):
        msg = (
            f"{who}: {name} must be a whole number of at least 1, or None, but it is {v!r}. "
            "Pass a whole number of at least 1, or None for no limit."
        )
        raise WrongTypeError(msg)
    n = operator.index(v)
    if n < 1:
        msg = (
            f"{who}: {name} must be at least 1, or None, but it is {n}. Set {name} to 1 or "
            "more, or to None for no limit."
        )
        raise ValueError(msg)
    return n


def _lars_weights(
    np: Any, n: int, penalty_weights: Sequence[float] | None, who: str
) -> list[float]:
    if penalty_weights is None:
        return []
    pw = np.asarray(penalty_weights, dtype=float)
    if pw.shape != (n,):
        msg = (
            f"{who}: penalty_weights must have one entry for each of the {n} features, but it "
            f"has shape {pw.shape}. Pass one weight for each feature, in the order of features, "
            "or of the Gram's columns without the intercept when features is not set."
        )
        raise ValueError(msg)
    if not np.all(np.isfinite(pw) & (pw > 0.0)):
        msg = (
            f"{who}: penalty_weights must be finite and above 0, but they are "
            f"{pw.tolist()!r}, and a path cannot start from the largest penalty with a "
            "feature that no penalty removes. Set each weight above 0, or use "
            "rheon.gram.lasso_path for a weight of 0."
        )
        raise ValueError(msg)
    tiny = float(np.finfo(float).tiny)
    if not np.all(pw >= tiny):
        msg = (
            f"{who}: penalty_weights must be no smaller than the least normal double, {tiny!r}, "
            f"but they are {pw.tolist()!r}: a subnormal weight has lost digits, and where every "
            "weight is one the path cannot be scaled into the doubles. Set each weight to a "
            "finite positive value of at least that size."
        )
        raise ValueError(msg)
    return [float(v) for v in pw]


@renamed_keywords("rheon.gram.lars_path", {"max_steps": "max_iter"})
def lars_path(
    g: Gram,
    *,
    target: str | int = 0,
    features: Sequence[str | int] | None = None,
    max_iter: int | None = None,
    max_active: int | None = None,
    penalty_weights: Sequence[float] | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Compute exact lasso path knots from a Gram via least angle regression.

    Use it to trace which features enter or leave the lasso active set and at
    what exact penalties without specifying a penalty grid. For user-chosen
    grids, zero penalty weights, or elastic-net penalties, use
    :func:`lasso_path`; for multiple Grams or targets in parallel, use
    :func:`lars_paths`.

    .. rubric:: Parameters

    ``g``
        A :class:`Gram` from :meth:`~rheon.polars.ModelBank.gram`,
        :func:`merge`, :func:`subset`, or :func:`from_row`.
    ``target``, ``features``
        As in :func:`solve`.
    ``max_iter``
        Optional positive integer stopping after this many knots past the first
        knot. Default ``None`` (no limit). The deprecated keyword ``max_steps``
        is refused.
    ``max_active``
        Optional positive integer stopping at the first knot with at least
        ``max_active`` active features (more if features tie). Default ``None``
        runs to ``l = 0``; set a cap when selecting only the leading features
        since each step takes ``O(k |A|)`` operations.
    ``penalty_weights``
        Optional sequence of strictly positive finite feature weights (at least
        ``sys.float_info.min``). Default ``None`` weights every feature ``1.0``.
        Zero weights require :func:`lasso_path`.
    ``threads``
        Optional positive integer thread count (default ``None`` uses the
        process thread pool). One path is single-threaded; this setting affects
        :func:`lars_paths` and leaves results unchanged.

    .. rubric:: Returns

    A ``dict`` with four keys:

    ``penalties``
        Decreasing 1-d float64 array of knot penalties in :func:`lasso_path` /
        :func:`rheon.spec.lasso` units.
    ``coef``
        ``(n_knots, k)`` float64 array of coefficients in original feature
        units with recovered intercept (``nan`` on within-pooled Grams).
    ``active``
        List of active feature-name lists immediately below each knot, ordered
        by entry (ties broken in ``features`` order).
    ``stop``
        Stopping reason: ``"max_iter"``, ``"max_active"``, or ``"end"``.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``g`` is not a mapping, or ``max_iter`` / ``max_active`` is not an
        integer or ``None``.
    ``TypeError``
        Invalid ``threads`` type or deprecated keyword ``max_steps``.
    ``KeyError``, ``IndexError``
        As in :func:`solve`.
    ``ValueError``
        Limits or ``threads`` below ``1``; invalid ``penalty_weights``; or
        invalid ``features`` / Gram array sizes.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge(
            "ridge", targets=["y"], features=["x0", "x1", "x2"], half_life=100.0
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        g = bank.gram("ridge")[0]
        path = rp.gram.lars_path(g, target="y")
        for l, active in zip(path["penalties"], path["active"]):
            print(f"{l:.3f}", active)       # a knot's penalty, and the columns active below it
        print(path["stop"])

    .. code-block:: text

        1.766 ['x0']
        0.848 ['x0', 'x1']
        0.016 ['x0', 'x1', 'x2']
        0.000 ['x0', 'x1', 'x2']
        end

    .. rubric:: See also

    - :func:`lars_paths`, parallel LARS paths across Grams and targets.
    - :func:`lasso_path`, coordinate-descent elastic net over a penalty grid.
    - *Choosing columns on the lasso path* in `docs/GRAM.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md>`__ and
      `Choose columns on the lasso path
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/choose-columns-on-the-lasso-path.md#choose-columns-on-a-grams-lasso-path>`__.

    .. rubric:: Notes

    Implements Efron, Hastie, Johnstone, and Tibshirani's (2004) LARS algorithm
    with the lasso modification on the standardized correlation system
    ``0.5 * b' R b - d' b + l * sum_j w_j |b_j|``, starting at
    ``l_max = max_j |d_j| / w_j`` and stepping piecewise linearly to ``l = 0``.
    Features tying within ``64 * eps * l_max`` are resolved simultaneously at a
    single knot (matching exact lasso optimality rather than sequential
    one-at-a-time tie breaking). Constant columns and columns collinear with
    the active set (Cholesky pivot below ``1e-12`` of variance) are skipped
    without creating spurious knots. Each step runs in Rust in ``O(k |A|)``
    operations.
    """
    return _lars_paths(
        [g],
        targets=[target],
        features=features,
        max_iter=max_iter,
        max_active=max_active,
        penalty_weights=penalty_weights,
        threads=threads,
        who="rheon.gram.lars_path",
    )[0][0]


@renamed_keywords("rheon.gram.lars_paths", {"max_steps": "max_iter"})
def lars_paths(
    grams: Sequence[Gram],
    *,
    targets: Sequence[str | int] | None = None,
    features: Sequence[str | int] | None = None,
    max_iter: int | None = None,
    max_active: int | None = None,
    penalty_weights: Sequence[float] | None = None,
    threads: int | None = None,
) -> list[list[dict[str, Any]]]:
    """Compute :func:`lars_path` across multiple Grams and targets in parallel.

    Use it to trace exact lasso paths for every group's Gram or every target in
    one multi-threaded Rust call without merging Grams. To pool subsets of
    Grams first, use :func:`solve_subsets`; for a single path, use
    :func:`lars_path`.

    .. rubric:: Parameters

    ``grams``
        Sequence of :class:`Gram` mappings sharing identical ``columns``. Each
        Gram is fitted independently (nothing is merged).
    ``targets``
        Optional sequence of target names or positions to trace in each Gram.
        Default ``None`` traces every target.
    ``features``, ``max_iter``, ``max_active``, ``penalty_weights``
        As in :func:`lars_path` (applied to every path; deprecated ``max_steps``
        is refused).
    ``threads``
        Optional positive integer thread count; default ``None`` uses the
        process thread pool (capped by ``RHEON_MAX_THREADS``). Results are
        invariant to thread count.

    .. rubric:: Returns

    Nested list ``paths[gram_idx][target_idx]`` of :func:`lars_path` result
    dicts (empty list if ``grams`` is empty).

    .. rubric:: Raises

    ``ValueError``
        Grams have differing ``columns``, plus all ``ValueError`` conditions of
        :func:`lars_path`.
    :class:`~rheon.WrongTypeError`, ``TypeError``, ``KeyError``, ``IndexError``
        As in :func:`lars_path`.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"],
                               half_life=100.0, group="stock_id")
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        paths = rp.gram.lars_paths(bank.gram("ridge"), max_active=1)   # one list per stock
        # the first column to enter each stock's path
        print([per_gram[0]["active"][-1] for per_gram in paths])

    .. code-block:: text

        [['x0'], ['x0'], ['x0'], ['x0']]

    .. rubric:: See also

    - :func:`lars_path`, single-Gram single-target path.
    - :func:`solve_subsets`, pooled subsets with per-job features and weights.

    .. rubric:: Notes

    Column standardization is computed once per Gram while targets and Grams
    run concurrently across threads, producing results that are the same to the
    bit as calling :func:`lars_path` individually.
    """
    return _lars_paths(
        grams,
        targets=targets,
        features=features,
        max_iter=max_iter,
        max_active=max_active,
        penalty_weights=penalty_weights,
        threads=threads,
        who="rheon.gram.lars_paths",
    )


def _lars_paths(
    grams: Sequence[Gram],
    *,
    targets: Sequence[str | int] | None,
    features: Sequence[str | int] | None,
    max_iter: int | None,
    max_active: int | None,
    penalty_weights: Sequence[float] | None,
    threads: int | None,
    who: str,
) -> list[list[dict[str, Any]]]:
    """:func:`lars_paths`, its refusals naming ``who``, the call the reader
    made (:func:`lars_path` runs through here too)."""
    np = _np()
    threads = _check_threads(threads)
    parts = list(grams)
    if not parts:
        return []
    for p in parts:
        _check_shapes(np, p, who)
    cols = _columns(parts[0], who)
    for i, p in enumerate(parts[1:], 1):
        if _columns(p, who) != cols:
            msg = (
                f"{who}: every Gram must have the same columns, but Gram 0 has {_listed(cols)} "
                f"and Gram {i} has {_listed(_columns(p, who))}. Pass Grams of specs with the "
                "same features."
            )
            raise ValueError(msg)
    slots, icept = _feature_slots(parts[0], features, who)
    steps, active = _limit("max_iter", max_iter, who), _limit("max_active", max_active, who)
    weights = _lars_weights(np, len(slots), penalty_weights, who)
    tidx = [
        list(range(len(p["cross_moments"])))
        if targets is None
        else [_target_index(p, t, who) for t in targets]
        for p in parts
    ]
    native = [_native_gram(np, p, icept) for p in parts]
    out = _native.gram_lars_paths(
        native, tidx, slots, None if icept < 0 else icept, weights, steps, active, threads
    )
    k = len(cols)
    return [
        [
            {
                "penalties": np.asarray(pen, dtype=float),
                "coef": np.frombuffer(coef, dtype=np.float64).reshape(len(pen), k),
                "active": [[cols[i] for i in a] for a in act],
                "stop": stop,
            }
            for pen, coef, act, stop in per
        ]
        for per in out
    ]


_PATH_KEYS = ("max_iter", "max_active", "penalty_weights")


def solve_subsets(
    grams: Sequence[Gram],
    subsets: Sequence[Sequence[int]],
    *,
    targets: Sequence[str | int] | None = None,
    features: Sequence[str | int] | None = None,
    ridge: float | Sequence[float] = 0.0,
    standardize: bool = False,
    path: dict[str, Any] | None = None,
    within: bool = False,
    target_signs: Any = None,
    threads: int | None = None,
    jobs: Sequence[Mapping[str, Any]] | pl.DataFrame | None = None,
) -> list[Any]:
    """Merge subsets of Grams and fit ridge or lasso paths across all subsets in parallel.

    Use it for batched subset estimation in Rust—such as per-block fits,
    complementary-pair stability selection halves, and sign-flip null runs—
    without Python per-subset copying. For a single merge and fit, use
    :func:`merge` followed by :func:`solve`, :func:`coef_stats`, or
    :func:`lars_path`; for unmerged paths, use :func:`lars_paths`.

    .. rubric:: Parameters

    ``grams``
        Non-empty sequence of :class:`Gram` mappings with identical
        ``columns`` and ``targets``, each carrying ``means_by_target`` and
        ``cross_centered``.
    ``subsets``
        Sequence of non-empty index lists into ``grams`` (no duplicate indices
        within a subset). ``[[0], [1], ...]`` fits each Gram alone.
    ``targets``
        Optional target names or positions to fit (default ``None`` fits all
        targets). Mutually exclusive with ``jobs``.
    ``features``
        As in :func:`solve`.
    ``ridge``, ``standardize``
        As in :func:`solve`. For a sequence of ridges, ``coef``, ``se``, and
        ``t`` gain a leading ridge axis and ``resid_var``, ``sigma2``, and
        ``r2`` become 1-d arrays (``n`` stays scalar). Ignored when ``path`` is
        set.
    ``path``
        ``None`` (default) runs ridge fits with :func:`coef_stats` diagnostics.
        Pass a dict of :func:`lars_path` options (``max_iter``, ``max_active``,
        ``penalty_weights``, or ``{}`` for defaults) to trace exact LARS-lasso
        paths instead. Deprecated key ``max_steps`` and unknown keys are
        refused.
    ``within``
        When ``True``, pool each subset within its parts (as
        ``merge(..., within=True)``): intercepts are ``nan`` and degrees of
        freedom deduct one per weighted part. Default ``False`` pools unions.
    ``target_signs``
        Optional 2-d ``(len(grams), n_draws)`` array of ``+1`` / ``-1`` signs
        (requires ``within=True``). Column ``d`` negates selected Grams'
        centered target cross-moments without re-merging co-moments, enabling
        sign-flip null runs across every subset. Default ``None``.
    ``threads``
        Optional positive integer thread count; default ``None`` uses the
        process thread pool. Results are invariant to thread count.
    ``jobs``
        Optional list of job dicts or Polars ``DataFrame`` specifying per-fit
        feature sets and weights, with keys ``"subset"`` (index in
        ``subsets``), ``"target"`` (name or index), ``"draw"`` (column index of
        ``target_signs``, required iff ``target_signs`` is set), optional
        ``"features"`` (overrides call-level ``features``), and optional
        ``"penalty_weights"`` (with ``path`` only). Mutually exclusive with
        ``targets``. Default ``None``.

    .. rubric:: Returns

    Nested list ``results[subset_idx][target_idx]`` (or
    ``results[draw_idx][subset_idx][target_idx]`` when ``target_signs`` is set;
    or flat ``results[job_idx]`` when ``jobs`` is set). Each ridge entry is a
    dict containing ``coef`` plus :func:`coef_stats` keys (``resid_var``,
    ``sigma2``, ``r2``, ``n``, ``se``, ``t``); each ``path`` entry is a
    :func:`lars_path` dict. Unfitted columns in ``jobs`` receive ``0.0`` for
    ``coef`` and ``nan`` for ``se`` / ``t``.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        Non-integer subset indices, non-sequence/frame ``jobs``, non-mapping
        job entry, or non-integer ``path`` limits.
    ``TypeError``
        Invalid ``threads`` type or deprecated ``max_steps`` in ``path``.
    ``KeyError``, ``IndexError``
        Unknown or out-of-range target or column name/position.
    ``ValueError``
        Empty ``grams`` or subset; mismatched columns/targets; out-of-range or
        duplicate subset indices; union pooling containing a within-pooled
        Gram; ``target_signs`` without ``within=True`` or invalid values;
        invalid ``path``, ``jobs``, ``ridge``, or ``threads``; or Grams missing
        required target moments.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"],
                               half_life=float("inf"), group="stock_id")
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        blocks = bank.gram("ridge")                     # one Gram per stock
        # A ridge fit in each block alone, and x0's t in each.
        each = rp.gram.solve_subsets(blocks, [[i] for i in range(len(blocks))], ridge=1e-6)
        print([round(float(fits[0]["t"][1]), 1) for fits in each])

    .. code-block:: text

        [38.8, 36.1, 37.8, 41.2]

    .. rubric:: See also

    - :func:`merge`, :func:`solve`, :func:`coef_stats`, and :func:`lars_path`,
      single-subset equivalents.
    - `docs/GRAM.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md>`__,
      `Select columns that hold across the weeks
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/select-columns-stably-over-weeks.md>`__,
      and `Pool within blocks to leave their levels out
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/fit-weekly-grams-in-one-pass.md#pool-within-blocks-to-leave-their-levels-out>`__.

    .. rubric:: Notes

    Paths over block pairs, sign-flip nulls, and per-job screens in one call:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"],
                               half_life=float("inf"), group="stock_id")
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        blocks = bank.gram("ridge")                     # one Gram per stock
        halves = rp.gram.solve_subsets(blocks, [[0, 1], [2, 3]], path={"max_active": 1})
        signs = np.random.default_rng(0).choice([-1.0, 1.0], size=(len(blocks), 20))
        null = rp.gram.solve_subsets(blocks, [[0, 1], [2, 3]], path={"max_active": 1},
                                     within=True, target_signs=signs)   # a list per draw
        jobs = [{"subset": 0, "draw": 0, "target": "y", "features": ["x0"]},
                {"subset": 1, "draw": 3, "target": "y", "features": ["x1", "x0"]}]
        screened = rp.gram.solve_subsets(blocks, [[0, 1], [2, 3]], path={"max_active": 1},
                                         within=True, target_signs=signs, jobs=jobs)
        print([h[0]["active"][-1] for h in halves],          # each half's first column
              len(null), len(null[0]),                       # 20 draws of 2 subsets
              [j["active"][-1] for j in screened])           # each job's first column

    .. code-block:: text

        [['x0'], ['x0']] 20 2 [['x0'], ['x0']]

    **Ridge statistics and factorization.** Ridge fits solve
    ``(A + ridge * I) b = r_t`` and compute ``resid_var``, ``sigma2`` (using
    ``n = target_n_kish`` and deducting degrees of freedom for active
    positive-variance features plus the intercept or ``target_within_parts``),
    ``se``, and ``t`` via Rust Cholesky (matching :func:`solve` and
    :func:`coef_stats` to condition-number rounding, with ``nan`` when a
    factorization fails or a column has zero variance; zero-variance columns
    use no degree of freedom).

    **Execution and sharing.** Input Grams are copied once into Rust; each
    subset merges only required columns, shares factorizations across targets
    (and across jobs sharing a subset, draw, and feature set), and matches
    :func:`merge` and :func:`lars_path` to the bit.
    """
    np = _np()
    threads = _check_threads(threads)
    parts = list(grams)
    who = "rheon.gram.solve_subsets"
    if not parts:
        msg = f"{who}: grams must hold at least one Gram, but it is empty. Pass the Grams to fit."
        raise ValueError(msg)
    for p in parts:
        _check_shapes(np, p, who)
    cols = _columns(parts[0], who)
    names = list(parts[0].get("targets") or [])
    for i, p in enumerate(parts[1:], 1):
        if _columns(p, who) != cols:
            msg = (
                f"{who}: every Gram must have the same columns, but Gram 0 has {_listed(cols)} "
                f"and Gram {i} has {_listed(_columns(p, who))}. Pass Grams of specs with the "
                "same features."
            )
            raise ValueError(msg)
        if list(p.get("targets") or []) != names:
            msg = (
                f"{who}: every Gram must have the same targets, but Gram 0 has {names} and Gram "
                f"{i} has {list(p.get('targets') or [])}. Pass Grams of specs with the same "
                "targets."
            )
            raise ValueError(msg)
    picked: list[list[int]] = []
    for s in subsets:
        # Whole numbers: `int` took `True` as 1 and `0.5` as 0 (review
        # 2026-11-23, MATH-6).
        if any(isinstance(i, bool) or not isinstance(i, numbers.Integral) for i in s):
            msg = (
                f"{who}: a subset's positions must be whole numbers, but subset {list(s)!r} "
                "holds one that is not. Name Grams by their position in grams, such as 0 or 1."
            )
            raise WrongTypeError(msg)
        idx = [operator.index(i) for i in s]
        if not idx:
            msg = (
                f"{who}: each subset must name at least one Gram, but one is empty. Give each "
                "subset the positions of the Grams to pool."
            )
            raise ValueError(msg)
        if any(not 0 <= i < len(parts) for i in idx):
            msg = (
                f"{who}: a subset's positions must be from 0 to {len(parts) - 1}, but subset "
                f"{list(s)!r} names one outside them. Name Grams by their position in grams."
            )
            raise ValueError(msg)
        if len(set(idx)) != len(idx):
            msg = (
                f"{who}: subset {list(s)!r} names a Gram twice, which would count its rows "
                "twice. Name each Gram once in a subset."
            )
            raise ValueError(msg)
        picked.append(idx)
        if not within and len(idx) > 1:
            _refuse_within_union(who, [parts[i] for i in idx])
    slots, icept = _feature_slots(parts[0], features, who)
    m = len(parts[0]["target_weights"])
    if jobs is not None and targets is not None:
        msg = (
            f"{who}: jobs and targets cannot both be set, since each job names its own target. "
            "Leave out targets, or jobs."
        )
        raise ValueError(msg)
    tidx = list(range(m)) if targets is None else [_target_index(parts[0], t, who) for t in targets]
    for gi, p in enumerate(parts):
        for key in ("means_by_target", "cross_centered"):
            v: Any = p.get(key)
            if m and (v is None or len(v) == 0):
                msg = (
                    f"{who}: every Gram must carry {key!r}, but Gram {gi} has none. Pass the Grams "
                    "as ModelBank.gram() returns them, or use rheon.gram.merge, then "
                    "rheon.gram.solve, which form it from cross_moments."
                )
                raise ValueError(msg)
    signs = _target_signs(np, target_signs, len(parts), within)
    if path is not None:
        if "max_steps" in path:
            msg = f"{who}: path has max_steps, which was renamed max_iter. Use max_iter."
            raise TypeError(msg)
        unknown = sorted(set(path) - set(_PATH_KEYS))
        if unknown:
            msg = (
                f"{who}: path takes the keys {list(_PATH_KEYS)}, but it has {unknown}. Remove "
                "the other keys."
            )
            raise ValueError(msg)
    work = (
        None
        if jobs is None
        else _subset_jobs(
            np,
            parts[0],
            jobs,
            n_subsets=len(picked),
            n_draws=len(signs),
            default=slots,
            path=path,
        )
    )
    native = [_native_gram(np, p, icept) for p in parts]
    ic = None if icept < 0 else icept
    k = len(cols)

    def per_draw(out: list[Any]) -> list[Any]:
        # One list per draw from the native call; without signs, its one.
        return out if target_signs is not None else out[0]

    def path_dict(pen: list[float], coef: Any, act: list[list[int]], stop: str) -> dict[str, Any]:
        return {
            "penalties": np.asarray(pen, dtype=float),
            "coef": np.frombuffer(coef, dtype=np.float64).reshape(len(pen), k),
            "active": [[cols[i] for i in a] for a in act],
            "stop": stop,
        }

    if path is not None:
        steps = _limit("max_iter", path.get("max_iter"), f"{who}: path")
        active = _limit("max_active", path.get("max_active"), f"{who}: path")
        if work is not None:
            set_slots, set_weights, native_jobs = work
            done = _native.gram_path_jobs(
                native,
                picked,
                set_slots,
                set_weights,
                native_jobs,
                ic,
                steps,
                active,
                bool(within),
                signs,
                threads,
            )
            return [path_dict(*p) for p in done]
        weights = _lars_weights(np, len(slots), path.get("penalty_weights"), f"{who}: path")
        out = _native.gram_path_subsets(
            native, picked, tidx, slots, ic, weights, steps, active, bool(within), signs, threads
        )
        return per_draw([[[path_dict(*p) for p in per] for per in draw] for draw in out])
    scalar = np.ndim(ridge) == 0
    ridges = [float(r) for r in np.atleast_1d(np.asarray(ridge, dtype=float))]
    if not ridges or not all(math.isfinite(r) and r >= 0.0 for r in ridges):
        msg = (
            f"{who}: ridge must be finite and at least 0, but it is "
            f"{ridges[0] if scalar and ridges else ridges!r}. Set ridge to 0 "
            "for no shrinkage, or to a finite positive value."
        )
        raise ValueError(msg)
    for p in parts:
        if p.get("target_vars") is None or p.get("target_n_kish") is None:
            msg = (
                f"{who}: a ridge fit's standard errors read each target's variance, but a Gram "
                "has no target_vars or no target_n_kish. Pass the Grams as ModelBank.gram() "
                "returns them, which carry both."
            )
            raise ValueError(msg)

    def ridge_dict(
        coef: Any, se: Any, t: Any, resid_var: float, sigma2: float, r2: float, n: float
    ) -> dict[str, Any]:
        return {
            "coef": np.frombuffer(coef, dtype=np.float64),
            "resid_var": resid_var,
            "sigma2": sigma2,
            "r2": r2,
            "n": n,
            "se": np.frombuffer(se, dtype=np.float64),
            "t": np.frombuffer(t, dtype=np.float64),
        }

    if work is not None:
        set_slots, _, native_jobs = work

        def fit_jobs(r: float) -> list[dict[str, Any]]:
            done = _native.gram_ridge_jobs(
                native,
                picked,
                set_slots,
                native_jobs,
                ic,
                r,
                bool(standardize),
                bool(within),
                signs,
                threads,
            )
            return [ridge_dict(*f) for f in done]

        if scalar:
            return fit_jobs(ridges[0])
        # A grid, stacked per job as below per fit.
        job_grids = [fit_jobs(r) for r in ridges]
        return [
            {
                key: (
                    first[key]
                    if key == "n"
                    else np.stack([g[j][key] for g in job_grids])
                    if key in ("coef", "se", "t")
                    else np.asarray([g[j][key] for g in job_grids], dtype=float)
                )
                for key in first
            }
            for j, first in enumerate(job_grids[0])
        ]

    def fit(r: float) -> list[Any]:
        fits = _native.gram_ridge_subsets(
            native, picked, tidx, slots, ic, r, bool(standardize), bool(within), signs, threads
        )
        return [[[ridge_dict(*f) for f in per] for per in draw] for draw in fits]

    if scalar:
        return per_draw(fit(ridges[0]))
    # A grid, as :func:`solve` takes one: each value fitted in turn, and each
    # number stacked with one row per value; `n` does not depend on the ridge.
    grids = [fit(r) for r in ridges]
    return per_draw(
        [
            [
                [
                    {
                        key: (
                            first[key]
                            if key == "n"
                            else np.stack([g[d][s][t][key] for g in grids])
                            if key in ("coef", "se", "t")
                            else np.asarray([g[d][s][t][key] for g in grids], dtype=float)
                        )
                        for key in first
                    }
                    for t, first in enumerate(per)
                ]
                for s, per in enumerate(draw)
            ]
            for d, draw in enumerate(grids[0])
        ]
    )


def _target_signs(np: Any, target_signs: Any, n_grams: int, within: bool) -> list[list[float]]:
    """``solve_subsets``' ``target_signs`` checked and turned to one list of
    signs per draw, or ``[]`` for none."""
    if target_signs is None:
        return []
    if not within:
        msg = (
            "rheon.gram.solve_subsets: target_signs needs within=True, but within is False, and "
            "pooled as a union a Gram's sign would move the gaps between the Grams' means too. "
            "Pass within=True, or leave out target_signs."
        )
        raise ValueError(msg)
    s = np.asarray(target_signs, dtype=float)
    if s.ndim != 2:
        msg = (
            "rheon.gram.solve_subsets: target_signs must be a 2-d array, a row for each Gram and "
            f"a column for each draw, but it has shape {s.shape}. Pass one row for each Gram, "
            "such as signs[:, None] for one draw."
        )
        raise ValueError(msg)
    if s.shape[0] != n_grams:
        msg = (
            f"rheon.gram.solve_subsets: target_signs must have a row for each of the {n_grams} "
            f"Grams and a column for each draw, but it has shape {s.shape}. Pass one row for "
            "each Gram."
        )
        raise ValueError(msg)
    if s.shape[1] < 1:
        msg = (
            "rheon.gram.solve_subsets: target_signs must have at least one draw, a column of "
            "signs, but it has none. Pass at least one column."
        )
        raise ValueError(msg)
    if not np.all((s == 1.0) | (s == -1.0)):
        bad = s[~((s == 1.0) | (s == -1.0))][0]
        msg = (
            f"rheon.gram.solve_subsets: each entry of target_signs must be 1 or -1, but one is "
            f"{float(bad)!r}. Set every entry to 1 or -1."
        )
        raise ValueError(msg)
    return [[float(v) for v in col] for col in s.T]


_JOB_KEYS = ("subset", "target", "draw", "features", "penalty_weights")


def _position(v: Any, n: int) -> int | None:
    """``v`` as a position in ``0..n-1`` -- a whole number, numpy's
    included, but not a bool -- or ``None``."""
    if isinstance(v, bool):
        return None
    try:
        i = operator.index(v)
    except TypeError:
        return None
    return i if 0 <= i < n else None


def _subset_jobs(
    np: Any,
    g: Gram,
    jobs: Any,
    *,
    n_subsets: int,
    n_draws: int,
    default: list[int],
    path: dict[str, Any] | None,
) -> tuple[list[list[int]], list[list[float]], list[tuple[int, int, int, int]]]:
    """``solve_subsets``' ``jobs`` checked and turned to what the native
    call reads: the distinct column sets (their slots, and a path's penalty
    weights, ``[]`` for every weight 1), and per job its subset, target,
    draw and set, each a position. ``default`` is the slots of the call's
    ``features``, a job's columns when it names none."""
    if not isinstance(jobs, Sequence):
        # A frame exists only once Polars is imported, so it is looked up
        # rather than imported: `rheon.gram` needs no Polars.
        pl = sys.modules.get("polars")
        if pl is None or not isinstance(jobs, pl.DataFrame):
            msg = (
                "rheon.gram.solve_subsets: jobs must be a list of mappings, one for each fit, or "
                f"a frame of them, but its type is {type(jobs).__name__}. Pass a list of dicts or "
                "a frame."
            )
            raise WrongTypeError(msg)
        jobs = jobs.to_dicts()
    names = _columns(g, "rheon.gram.solve_subsets")
    icept = names.index(INTERCEPT) if INTERCEPT in names else -1
    where: dict[str, int] = {}
    for i, name in enumerate(names):
        where.setdefault(name, i)
    path_weights = None if path is None else path.get("penalty_weights")
    sets: dict[tuple[tuple[int, ...], tuple[float, ...]], int] = {}
    set_slots: list[list[int]] = []
    set_weights: list[list[float]] = []
    out: list[tuple[int, int, int, int]] = []
    for n, job in enumerate(jobs):
        who, job_at = "rheon.gram.solve_subsets", f"jobs[{n}]"
        at = f"{who}: {job_at}"
        if not isinstance(job, Mapping):
            msg = (
                f"{who}: {job_at} must be a mapping of {list(_JOB_KEYS)}, but its type "
                f"is {type(job).__name__}. Pass each job as a dict."
            )
            raise WrongTypeError(msg)
        unknown = sorted(str(key) for key in job if key not in _JOB_KEYS)
        if unknown:
            msg = (
                f"{who}: {job_at} has the keys {unknown}, but a job takes only {list(_JOB_KEYS)}. "
                "Remove the other keys."
            )
            raise ValueError(msg)
        for needed in ("subset", "target"):
            if job.get(needed) is None:
                msg = (
                    f"{who}: {job_at} names no {needed!r}, but every job names its subset and its "
                    f"target. Give the job a {needed!r}."
                )
                raise ValueError(msg)
        subset = _position(job["subset"], n_subsets)
        if subset is None:
            msg = (
                f"{who}: the 'subset' of {job_at} must be a position in subsets, from 0 to "
                f"{n_subsets - 1}, but it is {job['subset']!r}. Set it to the position of a "
                "subset."
            )
            raise ValueError(msg)
        target = _target_index(g, job["target"], at)
        draw = job.get("draw")
        if n_draws == 0:
            if draw is not None:
                msg = (
                    f"{who}: {job_at} names draw {draw!r}, but target_signs is not set, and a "
                    "draw is a column "
                    "of target_signs. Leave out 'draw', or pass target_signs."
                )
                raise ValueError(msg)
            draw = 0
        elif draw is None:
            msg = (
                f"{who}: {job_at} names no 'draw', but with target_signs every job names its "
                "column of signs. "
                "Give the job a 'draw'."
            )
            raise ValueError(msg)
        else:
            column = _position(draw, n_draws)
            if column is None:
                msg = (
                    f"{who}: the 'draw' of {job_at} must be a column of target_signs, from 0 to "
                    f"{n_draws - 1}, but it is {draw!r}. Set it to the position of a column."
                )
                raise ValueError(msg)
            draw = column
        feats = job.get("features")
        if feats is None:
            slots = default
        elif isinstance(feats, str):
            msg = (
                f"{who}: the 'features' of {job_at} must be a list of columns, but it is the one "
                f"name {feats!r}. Pass it in a list, as [{feats!r}]."
            )
            raise ValueError(msg)
        else:
            try:
                slots = [where[c] for c in feats]
            except (KeyError, TypeError):
                slots = _col_index(g, feats, at)
            if icept in slots:
                msg = (
                    f"{who}: the 'features' of {job_at} name {INTERCEPT!r}, but it is the "
                    "intercept's constant column, "
                    "which the fit adds itself. Leave it out of 'features'."
                )
                raise ValueError(msg)
            twice = _repeated(names, slots)
            if twice is not None:
                msg = (
                    f"{who}: the 'features' of {job_at} name column {twice!r} twice, and a fit "
                    "given one column "
                    "twice has no single answer, so one coefficient would overwrite the other. "
                    "Name each column once."
                )
                raise ValueError(msg)
        own = job.get("penalty_weights")
        weights: list[float] = []
        if path is None:
            if own is not None:
                msg = (
                    f"{who}: {job_at} has 'penalty_weights', but only a path reads them, and path "
                    "is not set. Pass path={} for the lasso path, or leave out 'penalty_weights'."
                )
                raise ValueError(msg)
        else:
            if own is None and feats is not None and path_weights is not None:
                try:
                    shape = np.shape(path_weights)
                except ValueError:
                    shape = None
                if shape is not None and shape != (len(slots),):
                    entries = f"{shape[0]} entries" if len(shape) == 1 else f"shape {shape}"
                    msg = (
                        f"{who}: {job_at} names {len(slots)} columns in its 'features', but "
                        f"path's penalty_weights has {entries}. Give {job_at} its own "
                        f"'penalty_weights' of {len(slots)} entries, or leave out its 'features'."
                    )
                    raise ValueError(msg)
            weights = _lars_weights(np, len(slots), path_weights if own is None else own, at)
        columns = (tuple(slots), tuple(weights))
        set_id = sets.get(columns)
        if set_id is None:
            set_id = sets[columns] = len(set_slots)
            set_slots.append(list(slots))
            set_weights.append(weights)
        out.append((subset, target, draw, set_id))
    return set_slots, set_weights, out


def coef_stats(
    g: Gram,
    coef: Sequence[float],
    *,
    target: str | int = 0,
    features: Sequence[str | int] | None = None,
) -> dict[str, Any]:
    """Compute residual variance, standard errors, and ``t``-statistics for a fit from a Gram.

    Use it to evaluate any coefficient vector (such as one from :func:`solve`)
    without re-reading raw rows. To compute fits and statistics across many
    merged subsets at once, use :func:`solve_subsets`.

    .. rubric:: Parameters

    ``g``
        A :class:`Gram` carrying target moments (``target_vars`` and
        ``target_n_kish``, plus ``target_means`` if no intercept column is
        present).
    ``coef``
        Coefficient vector of length ``len(g["columns"])``, matching
        :func:`solve` output order.
    ``target``
        Target name or integer position. Default ``0``.
    ``features``
        Optional feature subset matching the fitted columns; unfitted columns
        are ignored and receive ``nan`` for ``se`` and ``t``. Default ``None``
        includes every non-intercept column.

    .. rubric:: Returns

    A ``dict`` with six keys:

    ``resid_var``, ``sigma2``, ``r2``
        Residual mean square, degrees-of-freedom-adjusted error variance
        ``resid_var * n / (n - p)``, and ``1 - resid_var / S_yy``.
    ``n``
        Kish's effective sample size ``target_n_kish[target]``.
    ``se``, ``t``
        Float64 arrays over ``g["columns"]``. Unfitted columns, zero-variance
        columns, and within-pooled intercepts receive ``nan``; any ``nan``
        entry in ``coef`` propagates ``nan`` across statistics.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``g`` is not a mapping.
    ``KeyError``, ``IndexError``
        As in :func:`solve`.
    ``ValueError``
        ``coef`` length does not match ``g["columns"]``; ``g`` lacks
        ``target_vars``, ``target_n_kish``, or (without intercept)
        ``target_means``; invalid ``features``; or mismatched Gram array sizes.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        g = bank.gram("ridge")[0]
        coef = rp.gram.solve(g, target="y")                 # least squares
        stats = rp.gram.coef_stats(g, coef, target="y")
        print(stats["se"].round(3), stats["t"].round(1), round(stats["r2"], 3))

    .. code-block:: text

        [0.031 0.033 0.032] [ 31.5  60.6 -31.7] 0.943

    .. rubric:: See also

    - :func:`solve`, to compute the coefficient vector.
    - :func:`solve_subsets`, batched fits and statistics over Gram subsets.
    - *A ridge and its t* in `docs/GRAM.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md>`__ and
      `Fit a ridge from a Gram
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/fit-a-ridge-from-a-gram.md>`__.

    .. rubric:: Notes

    With an intercept column, statistics read centered moments:

    .. code-block:: text

        resid_var = Var[y] - 2 b' Cov[X, y] + b' C b + (b_0 + m . b - ybar)**2
        sigma2    = resid_var * n / (n - p)                # n = target_n_kish
        se        = sqrt(diag(inv(C)) * sigma2 / n)
        se_0      = sqrt((1 + m' inv(C) m) * sigma2 / n)
        t         = b / se
        r2        = 1 - resid_var / Var[y]

    Zero-variance features use no degree of freedom and keep ``nan`` for ``se``
    and ``t``; on within-pooled Grams (``merge(within=True)``), ``p`` counts
    positive-variance features plus ``target_within_parts[target]`` and the
    intercept has ``nan`` error. Without an intercept column, statistics read
    raw second moments (``E[z z']``, ``E[z y]``, ``E[y**2]``), matching
    uncentered OLS through the origin.

    For ridge coefficients, ``inv(C)`` uses the unpenalized design inverse at
    the ridge fit's ``resid_var`` (ignoring ridge shrinkage variance reduction
    and bias). Because exponentially weighted rows are neither independent nor
    identically distributed, treat ``t`` as a relative scale rather than an
    exact p-value.
    """
    np = _np()
    _check_shapes(np, g, "rheon.gram.coef_stats")
    t = _target_index(g, target, "rheon.gram.coef_stats")
    slots, icept = _feature_slots(g, features, "rheon.gram.coef_stats")
    if g.get("target_vars") is None or g.get("target_n_kish") is None:
        msg = (
            "rheon.gram.coef_stats: the standard errors read the target's variance, but the "
            "Gram has no target_vars or no target_n_kish. Pass the Gram as ModelBank.gram() "
            "returns it, which carries both."
        )
        raise ValueError(msg)

    beta = np.asarray(coef, dtype=float)
    k = len(_columns(g, "rheon.gram.coef_stats"))
    if beta.shape != (k,):
        msg = (
            f"rheon.gram.coef_stats: coef must have one entry for each of the Gram's {k} columns, "
            f"but it has shape {beta.shape}. Pass the coefficients rheon.gram.solve returns."
        )
        raise ValueError(msg)
    b = beta[slots]
    cross = np.asarray(g["cross_moments"], dtype=float)[t]
    como = _comoments(np, g)
    c = como[np.ix_(slots, slots)]
    var_y = float(np.asarray(g["target_vars"], dtype=float)[t])
    n = float(np.asarray(g["target_n_kish"], dtype=float)[t])
    m = _means_of(np, g, t)
    if icept >= 0:
        # Centred cross-covariance over the target's rows, the pair
        # `comoments` is in, as the model holds it (N4).
        a = c
        rhs = _cross_centered(np, g, t, m, cross[icept])[slots]
        s_yy = var_y
    else:
        # Through the origin, the raw moments solve() reads: the residuals'
        # mean square, not their variance, and an uncentred R^2.
        if g.get("target_means") is None:
            msg = (
                "rheon.gram.coef_stats: a fit with no intercept reads the target's mean as well "
                "as its variance, but the Gram has no target_means. Pass the Gram as "
                "ModelBank.gram() returns it, or keep the intercept column among its columns."
            )
            raise ValueError(msg)
        means = np.asarray(g["means"], dtype=float)[slots]
        a = c + np.outer(means, means)
        rhs = cross[slots]
        ybar = float(np.asarray(g["target_means"], dtype=float)[t])
        s_yy = var_y + ybar * ybar

    resid_var = s_yy - 2.0 * b @ rhs + b @ a @ b
    resid_var = max(resid_var, 0.0)
    if icept >= 0 and not _is_within(g):
        # The residuals' mean square, not their variance: an intercept off
        # least squares' `ybar - m . b` adds its error squared, which is 0
        # to a rounding for `solve`'s coefficients (review 2026-11-23,
        # MATH-4: `[100, 2]` on `y = 2x` read r2 1 and sigma2 0).
        # The target's mean is its cross-moment with the intercept column.
        bias = float(beta[icept] + m[slots] @ b - cross[icept])
        resid_var += bias * bias
    # The columns with variance: one of none, such as a constant that
    # standardize dropped, has a coefficient of 0 by construction, spends no
    # degree of freedom, and is a zero row no inverse of the whole takes, so
    # it keeps its nan (task 270, review round 9 I-2).
    kept = np.flatnonzero(np.diag(a) > 0.0)
    # A Gram pooled within parts spent an intercept on each part, and has
    # none of its own (docs/PLAN.md task 240).
    if _is_within(g):
        absorbed = int(np.asarray(g["target_within_parts"])[t])
    else:
        absorbed = 1 if icept >= 0 else 0
    dof = n - (len(kept) + absorbed)
    sigma2 = resid_var * n / dof if dof > 0.0 else np.nan
    se = np.full(k, np.nan)
    tstat = np.full(k, np.nan)
    if np.isfinite(sigma2) and n > 0.0:
        a_kept = a[np.ix_(kept, kept)]
        try:
            inv = np.linalg.inv(a_kept)
        except np.linalg.LinAlgError:
            inv = np.full_like(a_kept, np.nan)
        se[np.asarray(slots, dtype=int)[kept]] = np.sqrt(
            np.clip(np.diag(inv), 0.0, None) * sigma2 / n
        )
        if icept >= 0 and not _is_within(g):
            # Least squares' inverse moment matrix at the intercept: ybar and
            # the slopes are uncorrelated, so Var[b_0] = Var[ybar] + m' Var[b] m.
            mt = m[slots][kept]
            se[icept] = np.sqrt((1.0 + mt @ inv @ mt) * sigma2 / n)
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = np.where(se > 0.0, beta / se, np.nan)
    return {
        "resid_var": resid_var,
        "sigma2": sigma2,
        "r2": 1.0 - resid_var / s_yy if s_yy > 0.0 else float("nan"),
        "n": n,
        "se": se,
        "t": tstat,
    }


def vif(g: Gram, *, features: Sequence[str | int] | None = None) -> Any:
    """Compute each feature's variance inflation factor from a Gram.

    Use it to spot features explained by linear combinations of the other
    features. To see which features share each near-dependency, use
    :func:`condition`; to inspect pairwise correlations directly, use
    :func:`correlation`.

    .. rubric:: Parameters

    ``g``
        A :class:`Gram` from :meth:`~rheon.polars.ModelBank.gram`,
        :func:`merge`, :func:`subset`, or :func:`from_row`.
    ``features``
        Optional feature names or positions to diagnose (default ``None``
        includes all non-intercept columns). Refuses ``"intercept"`` and
        duplicate columns.

    .. rubric:: Returns

    A 1-d float64 array ``1 / (1 - R2_j)`` over ``features``. Constant columns
    report ``inf``; values above roughly ``10`` indicate noticeable variance
    inflation and values above ``1e10`` indicate exact linear dependence (see
    Notes). Regularize affected designs with ridge or fit alternate feature
    subsets via :func:`rheon.spec.ewridge`'s ``feature_sets``.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``g`` is not a mapping.
    ``KeyError``, ``IndexError``
        Unknown or out-of-range column in ``features``.
    ``ValueError``
        ``"intercept"`` or duplicate column in ``features``, or mismatched Gram
        array sizes.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge(
            "ridge", targets=["y"], features=["x0", "x1", "x2"], half_life=100.0
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df.with_columns(x2=pl.col("x0") + 0.01 * pl.col("x2")))  # x2 nearly x0
        print([f"{v:.0f}" for v in rp.gram.vif(bank.gram("ridge")[0])])   # x0, x1, x2

    .. code-block:: text

        ['10432', '1', '10432']

    .. rubric:: See also

    - :func:`condition`, variance-decomposition proportions across columns.
    - *Is the fit determined?* in `docs/GRAM.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md>`__ and
      `Find the columns that leave a fit undetermined
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/fit-a-ridge-from-a-gram.md#find-the-columns-that-leave-a-fit-undetermined>`__.

    .. rubric:: Notes

    Computes the diagonal of ``R^-1`` from the correlation matrix
    eigendecomposition ``R = V diag(d) V'`` as ``VIF_j = sum_i V_ji^2 / d_i``.
    Any eigenvalue at or below ``d_max * k * eps`` marks a null direction, and
    any feature with squared loading above ``sqrt(eps)`` in the null space
    reports ``inf``. Rounding in moment accumulation can leave an exact linear
    combination just above rank tolerance (reporting ``~1e14`` instead of
    ``inf``), and a tiny-scale term in an exact dependency can load below
    ``sqrt(eps)`` and read near ``1``.
    """
    np = _np()
    _check_shapes(np, g, "rheon.gram.vif")
    slots, _ = _feature_slots(g, features, "rheon.gram.vif")
    r = correlation(g)[np.ix_(slots, slots)]
    out = np.full(len(slots), np.inf)
    # A constant column's correlations are NaN across its row and its
    # column, so its diagonal says which it is: a whole row's finiteness
    # left out every column beside it (review 6, C-4).
    ok = [i for i in range(len(slots)) if np.isfinite(r[i, i])]
    if not ok:
        return out
    d, v = np.linalg.eigh(r[np.ix_(ok, ok)])
    null = d <= d.max() * len(ok) * np.finfo(float).eps
    w = v**2
    inflated = (w[:, ~null] / d[~null]).sum(axis=1)
    inflated[w[:, null].sum(axis=1) > math.sqrt(np.finfo(float).eps)] = np.inf
    out[ok] = inflated
    return out


def condition(g: Gram, *, features: Sequence[str | int] | None = None) -> dict[str, Any]:
    """Compute Belsley's collinearity diagnostics for a Gram's design matrix.

    Use it to identify which columns share each near-dependency and how close
    the design is to singular. For per-column variance inflation alone, use
    :func:`vif`.

    .. rubric:: Parameters

    ``g``
        A :class:`Gram` from :meth:`~rheon.polars.ModelBank.gram`,
        :func:`merge`, :func:`subset`, or :func:`from_row`.
    ``features``
        Optional column names or positions to diagnose. Default ``None``
        includes every column in ``g``, including the intercept.

    .. rubric:: Returns

    A ``dict`` with five keys:

    ``columns``
        Diagnosed column names in order.
    ``singular_values``
        Singular values of the unit-column-scaled raw design, largest first.
    ``condition_indexes``
        ``s_max / s_j`` for each singular value ``s_j``.
    ``kappa``
        Largest condition index (``nan`` if ``columns`` is empty).
    ``proportions``
        Variance-decomposition proportions with shape ``(k, k)`` (rows are
        components, columns sum to ``1``). Belsley's rule of thumb flags any
        component with condition index above ``30`` and two or more column
        proportions above ``0.5``.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``g`` is not a mapping.
    ``KeyError``, ``IndexError``
        Unknown or out-of-range column in ``features``.
    ``ValueError``
        Duplicate column in ``features``, or mismatched Gram array sizes.

    .. rubric:: Examples

    This code reads ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        spec = rp.spec.ewridge(
            "ridge", targets=["y"], features=["x0", "x1", "x2"], half_life=100.0
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df.with_columns(x2=pl.col("x0") + 0.01 * pl.col("x2")))  # x2 nearly x0
        diag = rp.gram.condition(bank.gram("ridge")[0])
        print(round(diag["kappa"]), diag["proportions"][-1].round(2))  # the last component's

    .. code-block:: text

        208 [0. 1. 0. 1.]

    .. rubric:: See also

    - :func:`vif`, per-feature variance inflation factors.
    - *Is the fit determined?* in `docs/GRAM.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/GRAM.md>`__ and
      `Find the columns that leave a fit undetermined
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/fit-a-ridge-from-a-gram.md#find-the-columns-that-leave-a-fit-undetermined>`__.

    .. rubric:: Notes

    Following Belsley, columns are scaled to unit norm on the uncentered second-
    moment matrix ``comoments + outer(means, means)`` without centering, so
    near-constant columns collinear with the intercept are surfaced rather than
    masked.
    """
    np = _np()
    _check_shapes(np, g, "rheon.gram.condition")
    names = _columns(g, "rheon.gram.condition")
    slots = (
        list(range(len(names)))
        if features is None
        else _col_index(g, features, "rheon.gram.condition")
    )
    _refuse_repeated(names, slots, "rheon.gram.condition", "features")
    means = np.asarray(g["means"], dtype=float)
    como = _comoments(np, g)
    raw = (como + np.outer(means, means))[np.ix_(slots, slots)]
    scale = np.sqrt(np.clip(np.diag(raw), 0.0, None))
    scale = np.where(scale > 0.0, scale, 1.0)
    a = raw / np.outer(scale, scale)
    d, v = np.linalg.eigh(a)
    order = np.argsort(d)[::-1]
    d, v = np.clip(d[order], 0.0, None), v[:, order]
    sv = np.sqrt(d)
    with np.errstate(divide="ignore", invalid="ignore"):
        idx = np.where(sv > 0.0, sv[0] / sv, np.inf)
        # phi_{ji} = v_{ij}^2 / d_j, proportions normalized down each column.
        phi = (v.T**2) / np.where(d[:, None] > 0.0, d[:, None], np.nan)
        props = phi / np.nansum(phi, axis=0)
    return {
        "columns": [names[i] for i in slots],
        "singular_values": sv,
        "condition_indexes": idx,
        "kappa": float(idx[-1]) if len(idx) else float("nan"),
        "proportions": props,
    }
