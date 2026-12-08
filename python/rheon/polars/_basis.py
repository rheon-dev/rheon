"""Stateless basis-expansion operators as plain Polars expressions.

Four builders, each returning a list of ``pl.Expr`` that depend on each row's
own values alone: no state, no window, streaming and chunk-invariant in any
Polars query.

- :func:`bspline`: clamped B-spline basis of any degree at given knots,
  matching ``scipy.interpolate.BSpline.design_matrix`` and R's ``splines::bs``.
- :func:`natural_spline`: QR-projected natural cubic B-spline basis with zero
  second derivative at both boundary knots and exact linear extrapolation
  outside them, matching R's ``splines::ns``.
- :func:`hinge`: piecewise-linear hinge terms ``max(0, x - k)`` at given knots.
- :func:`interactions`: polynomial interaction products up to a given degree,
  matching scikit-learn's ``PolynomialFeatures`` beyond the degree-1 columns.

All basis construction (clamped knot vector, boundary derivatives, and the
Householder QR nullspace projection for natural splines) runs in pure Python
at expression-build time, with no NumPy dependency. A spline is a polynomial
on each knot span, so each column is built as one ``when/then`` over the
spans with Horner's rule in each: the polynomials' coefficients come from
the Cox-de Boor recursion run in exact rational arithmetic over the knots
and are rounded once.
"""

from __future__ import annotations

import itertools
import math
import numbers
import sys
from collections.abc import Sequence
from fractions import Fraction
from typing import Literal

import polars as pl

from rheon._errors import WrongTypeError

#: The extrapolation modes :func:`bspline` accepts.
_EXTRAPOLATION_MODES = ("constant", "linear", "null")

#: Upper bound on spline degree. A column is a polynomial of ``degree`` on
#: each of the ``degree + 1`` spans of its support, so its work a row grows
#: with the square of the degree.
_MAX_DEGREE = 10

#: Upper bound on interaction order to prevent accidental combinatorial blowup.
_MAX_INTERACTION_DEGREE = 6


def _resolve_input(
    input: str | pl.Expr,
    prefix: str | None,
    default_suffix: str,
    who: str,
) -> tuple[pl.Expr, str]:
    """Validate ``input`` and ``prefix`` and return ``(float64_expr, name_prefix)``."""
    if isinstance(input, str):
        if not input:
            raise ValueError(
                f"{who}: input must be a non-empty column name, but it is ''. "
                "Pass the name of a numeric column, or a Polars expression."
            )
        if pl.col(input).meta.has_multiple_outputs():
            raise ValueError(
                f"{who}: input {input!r} is a pattern that names several columns, but the "
                "basis is of one. Pass one column's name, or a single-column expression."
            )
        expr = pl.col(input).cast(pl.Float64)
        base_name = input
    elif isinstance(input, pl.Expr):
        if input.meta.has_multiple_outputs():
            raise ValueError(
                f"{who}: input must expand to a single column, but it has multiple outputs. "
                "Pass one column name or a single-column expression."
            )
        try:
            base_name = input.meta.output_name()
        except Exception as err:  # noqa: BLE001
            raise ValueError(
                f"{who}: input has no single output name ({err}). "
                "Name the expression with .alias(...) or pass prefix."
            ) from None
        expr = input.cast(pl.Float64)
    else:
        raise WrongTypeError(
            f"{who}: input must be a column name or a pl.Expr, but it is {input!r}. "
            "Pass a column name as a str, or a Polars expression."
        )

    if prefix is None:
        out_prefix = f"{base_name}_{default_suffix}"
    elif isinstance(prefix, str):
        if not prefix:
            raise ValueError(
                f"{who}: prefix must be a non-empty string, but it is ''. "
                "Pass a non-empty prefix, or leave prefix as None."
            )
        out_prefix = prefix
    else:
        raise WrongTypeError(
            f"{who}: prefix must be a str or None, but it is {prefix!r}. "
            "Pass a string prefix, or leave prefix as None."
        )
    return expr, out_prefix


def _validate_knots(
    knots: Sequence[float],
    *,
    min_count: int,
    who: str,
) -> tuple[float, ...]:
    """Validate strictly increasing finite knots and return them as floats."""
    if isinstance(knots, (str, bytes)) or not isinstance(knots, Sequence):
        raise WrongTypeError(
            f"{who}: knots must be a sequence of numbers, but it is {knots!r}. "
            "Pass a list or tuple of strictly increasing finite numbers."
        )
    if len(knots) < min_count:
        raise ValueError(
            f"{who}: knots must hold at least {min_count} values, but it has {len(knots)}. "
            f"Pass at least {min_count} strictly increasing finite knots."
        )
    vals: list[float] = []
    for i, raw in enumerate(knots):
        if isinstance(raw, bool) or not isinstance(raw, numbers.Real):
            raise WrongTypeError(
                f"{who}: knots[{i}] must be a real number, but it is {raw!r}. "
                "Pass finite numeric knot positions."
            )
        v = float(raw)
        if not math.isfinite(v):
            raise ValueError(
                f"{who}: knots[{i}] must be finite, but it is {raw!r}. "
                "Pass finite numeric knot positions."
            )
        if vals and v <= vals[-1]:
            raise ValueError(
                f"{who}: knots must be strictly increasing, but knots[{i}] is not above "
                f"knots[{i - 1}]. Sort and deduplicate the knot positions."
            )
        vals.append(v)
    return tuple(vals)


def _check_knot_spacing(knots: tuple[float, ...], who: str) -> None:
    """Refuse knots whose span or a gap between neighbors is not a normal double.

    The basis divides by the gaps (``1/gap`` is past the doubles below the
    least normal one) and reads ``x - k_0`` up to the span, which overflows
    where the knots run from near ``-1.8e308`` to near ``1.8e308``.
    """
    if len(knots) < 2:
        return
    span = knots[-1] - knots[0]
    gap = min(b - a for a, b in itertools.pairwise(knots))
    if not (math.isfinite(span) and gap >= sys.float_info.min):
        raise ValueError(
            f"{who}: knots {list(knots)!r} span {span!r} with a least gap of {gap!r}, and both "
            f"must be normal doubles, from {sys.float_info.min!r} to {sys.float_info.max!r}: "
            "the basis divides by the gaps and reads x - knots[0] across the span. Pass knots "
            "in the feature's own units, rescaled if need be."
        )


def _check_boundary_curvature(
    knots: tuple[float, ...], d2_lo: list[float], d2_hi: list[float], who: str
) -> None:
    """Refuse knots whose boundary second derivatives are not normal doubles.

    The natural spline's constraint is the cubic basis's second derivative
    at each boundary knot, of the size ``1/(gap * gap')``: over or under the
    doubles where the knots are under about ``1e-154`` apart or ``1e154``
    across. There the null space was taken from NaN (every value NaN) or
    from zeros (``ZeroDivisionError``), and from subnormal values short of
    their digits between the two.
    """
    for row in (d2_lo, d2_hi):
        bad = not any(row) or any(
            not math.isfinite(v) or (v != 0.0 and abs(v) < sys.float_info.min) for v in row
        )
        if bad:
            raise ValueError(
                f"{who}: knots {list(knots)!r} are too close together or too far apart for "
                "a natural spline: its constraint, the cubic basis's second derivative at "
                f"the boundary knots, is {row!r}, and every value of it "
                "must be 0 or a normal double. Pass knots in the feature's own units, "
                "rescaled if need be: gaps of more than about 1e-154, a span under about 1e154."
            )


def _check_bool(value: object, name: str, who: str) -> bool:
    if not isinstance(value, bool):
        raise WrongTypeError(
            f"{who}: {name} must be True or False, but it is {value!r}. "
            f"Pass {name}=True or {name}=False."
        )
    return value


def _check_int_range(value: object, name: str, lo: int, hi: int, who: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WrongTypeError(
            f"{who}: {name} must be an int, but it is {value!r}. Pass an integer from {lo} to {hi}."
        )
    if value < lo or value > hi:
        raise ValueError(
            f"{who}: {name} must be between {lo} and {hi}, but it is {value}. "
            f"Set {name} to an integer from {lo} to {hi}."
        )
    return value


def _clamped_knots(knots: tuple[float, ...], degree: int) -> tuple[float, ...]:
    """Full clamped knot vector with boundary multiplicity ``degree + 1``."""
    return (knots[0],) * degree + knots + (knots[-1],) * degree


#: A polynomial in the span's local variable ``u``, ascending coefficients, exact.
_Poly = list[Fraction]


def _poly_add_scaled(acc: _Poly, poly: _Poly, lin: tuple[Fraction, Fraction]) -> _Poly:
    """Return ``acc + poly * (lin[0] + lin[1] u)``, exactly."""
    out = acc + [Fraction(0)] * (len(poly) + 1 - len(acc))
    c0, c1 = lin
    for j, c in enumerate(poly):
        out[j] += c * c0
        out[j + 1] += c * c1
    return out


def _span_polys(knots: tuple[float, ...], degree: int) -> list[dict[int, _Poly]]:
    """The clamped B-spline basis on each knot span as exact polynomials.

    On span ``s``, ``[k_s, k_{s+1}]`` of width ``H``, write ``x = k_s + H u``
    with ``u`` in ``[0, 1]``. Only the ``degree + 1`` basis functions
    ``B_s .. B_{s+degree}`` are nonzero there, and each is a polynomial of
    ``u`` of degree ``degree``. The Cox-de Boor recursion run on these
    polynomials, in exact rational arithmetic over the knots (each a binary
    fraction), gives their coefficients exactly; the caller rounds them once.
    Returns, per span, ``{basis index: ascending coefficients in u}``.
    """
    t = [Fraction(v) for v in _clamped_knots(knots, degree)]
    out: list[dict[int, _Poly]] = []
    for s in range(len(knots) - 1):
        idx = degree + s
        a = t[idx]
        width = t[idx + 1] - a
        cur: dict[int, _Poly] = {idx: [Fraction(1)]}
        for p in range(1, degree + 1):
            nxt: dict[int, _Poly] = {}
            for i in range(idx - p, idx + 1):
                poly: _Poly = []
                d1 = t[i + p] - t[i]
                if d1 > 0 and i in cur:
                    # (x - t_i) / d1 = ((k_s - t_i) + H u) / d1
                    poly = _poly_add_scaled(poly, cur[i], ((a - t[i]) / d1, width / d1))
                d2 = t[i + p + 1] - t[i + 1]
                if d2 > 0 and (i + 1) in cur:
                    # (t_{i+p+1} - x) / d2 = ((t_{i+p+1} - k_s) - H u) / d2
                    poly = _poly_add_scaled(
                        poly, cur[i + 1], ((t[i + p + 1] - a) / d2, -width / d2)
                    )
                if poly:
                    nxt[i] = poly
            cur = nxt
        out.append(dict(cur))
    return out


def _to_float(value: Fraction) -> float:
    """Round an exact value to the nearest double, or to a signed infinity past the largest."""
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


#: A basis's value, first and second derivative at a boundary knot, one entry a basis.
_Jet = tuple[list[Fraction], list[Fraction], list[Fraction]]


def _boundary_jets(
    knots: tuple[float, ...], degree: int, polys: list[dict[int, _Poly]]
) -> tuple[_Jet, _Jet]:
    """Each basis's exact value, slope and curvature at ``k_0`` and at ``k_{K-1}``.

    ``k_0`` is ``u = 0`` of the first span and ``k_{K-1}`` is ``u = 1`` of the
    last; with ``x = k + H u``, the ``r``-th derivative in ``x`` is the ``r``-th
    in ``u`` over ``H^r``.
    """
    n_basis = len(knots) + degree - 1
    jets: list[_Jet] = []
    for poly_map, lo, hi, at_one in (
        (polys[0], knots[0], knots[1], False),
        (polys[-1], knots[-2], knots[-1], True),
    ):
        width = Fraction(hi) - Fraction(lo)
        vals = [Fraction(0)] * n_basis
        d1 = [Fraction(0)] * n_basis
        d2 = [Fraction(0)] * n_basis
        for i, c in poly_map.items():
            if at_one:
                vals[i] = sum(c, Fraction(0))
                d1[i] = sum((j * cj for j, cj in enumerate(c)), Fraction(0)) / width
                d2[i] = sum((j * (j - 1) * cj for j, cj in enumerate(c)), Fraction(0)) / width**2
            else:
                vals[i] = c[0]
                d1[i] = c[1] / width if len(c) > 1 else Fraction(0)
                d2[i] = 2 * c[2] / width**2 if len(c) > 2 else Fraction(0)
        jets.append((vals, d1, d2))
    return jets[0], jets[1]


def _factor_ends(poly: _Poly) -> tuple[int, int, _Poly]:
    """Split ``p(u) = u^a (1 - u)^b q(u)`` with ``q(0) != 0`` and ``q(1) != 0``, exactly.

    A B-spline vanishes to a high order at the ends of its support, where its
    power-form coefficients cancel: evaluated as ``u^a v^b q(u)`` with
    ``v = (k_{s+1} - x) / H``, each factor keeps its relative accuracy near
    the zero, as the Cox-de Boor recursion's positive terms do.
    """
    q = list(poly)
    while q and q[-1] == 0:
        q.pop()
    if not q:
        return 0, 0, []
    a = 0
    while q[0] == 0:
        q.pop(0)
        a += 1
    b = 0
    while len(q) > 1 and sum(q) == 0:
        # q(u) = (u - 1) r(u) by synthetic division, so q(u) = (1 - u) (-r(u)).
        r = [Fraction(0)] * (len(q) - 1)
        carry = Fraction(0)
        for j in range(len(q) - 1, 0, -1):
            carry += q[j]
            r[j - 1] = carry
        q = [-c for c in r]
        b += 1
    return a, b, q


def _shift_half(q: _Poly) -> _Poly:
    """Coefficients of ``q(u)`` in ``w = u - 1/2``, exactly (Taylor shift by ``1/2``).

    Over ``[0, 1]``, ``|w| <= 1/2``: Horner's rule in ``w`` sums terms a power of
    two smaller than in ``u``, and so loses less to cancellation.
    """
    c = list(q)
    n = len(c)
    half = Fraction(1, 2)
    for i in range(n - 1):
        for j in range(n - 2, i - 1, -1):
            c[j] += half * c[j + 1]
    return c


def _span_piece(x: pl.Expr, lo: float, hi: float, poly: _Poly) -> pl.Expr | float:
    """One span's polynomial as an expression of ``x``, or its value where it is constant.

    ``u = (x - lo) / h`` and ``v = (hi - x) / h`` with ``h = hi - lo``; the
    polynomial is ``u^a v^b q(u)`` (:func:`_factor_ends`), ``q`` by Horner's
    rule with its coefficients rounded once from their exact values.
    """
    a, b, q = _factor_ends(poly)
    if not q:
        return 0.0
    coefs = [_to_float(c) for c in _shift_half(q)]
    h = hi - lo
    u = (x - lo) / h
    factors = [u] * a + [(hi - x) / h] * b
    horner: pl.Expr | None = None
    if len(coefs) > 1:
        w = u - 0.5
        horner = w * coefs[-1] + coefs[-2]
        for c in reversed(coefs[:-2]):
            horner = horner * w + c
    if not factors:
        return coefs[0] if horner is None else horner
    out = factors[0]
    for f in factors[1:]:
        out = out * f
    if horner is not None:
        return out * horner
    return out if coefs[0] == 1.0 else out * coefs[0]


#: A branch of :func:`_basis_column`: an expression, a constant, or ``None`` (a null).
_Piece = pl.Expr | float | None


def _arm(x: pl.Expr, edge: float, val: float, slope: float) -> pl.Expr | float:
    """``val + (x - edge) * slope``, a constant where ``slope == 0`` (no ``0 * inf``)."""
    if slope == 0.0:
        return val
    if val == 0.0:
        return (x - edge) * slope
    return (x - edge) * slope + val


def _basis_column(
    x: pl.Expr,
    knots: tuple[float, ...],
    pieces: list[pl.Expr | float],
    below: _Piece,
    above: _Piece,
) -> pl.Expr:
    """One basis column: each row's span piece, or an arm outside the knots.

    ``pieces[s]`` is taken where ``k_s <= x < k_{s+1}`` (the last span closed at
    ``k_{K-1}``), ``below`` where ``x < k_0`` and ``above`` where ``x > k_{K-1}``,
    ``x = inf`` included. Polars orders NaN above every number, so the last
    test is ``x <= inf``, which NaN fails; NaN and null (which fails every
    test) reach the final branch, which is ``x`` itself. One ``when/then`` chain
    over ``x``, with neighboring branches that are the same constant (the zeros
    outside a B-spline's support) merged into one.
    """
    branches: list[tuple[pl.Expr, _Piece]] = [(x < knots[0], below)]
    branches += [(x < knots[s + 1], p) for s, p in enumerate(pieces[:-1])]
    branches.append((x <= knots[-1], pieces[-1]))
    branches.append((x <= math.inf, above))

    merged: list[tuple[pl.Expr, _Piece]] = []
    for cond, branch in branches:
        if (
            merged
            and not isinstance(branch, pl.Expr)
            and not isinstance(merged[-1][1], pl.Expr)
            and merged[-1][1] == branch
        ):
            merged[-1] = (cond, branch)
        else:
            merged.append((cond, branch))

    def lit(branch: _Piece) -> pl.Expr:
        if isinstance(branch, pl.Expr):
            return branch
        return pl.lit(branch, dtype=pl.Float64)

    out = x
    for cond, branch in reversed(merged):
        out = pl.when(cond).then(lit(branch)).otherwise(out)
    return out


def _nullspace_qr_2rows(row0: list[float], row1: list[float]) -> list[list[float]]:
    """Orthonormal basis ``Z`` (shape ``n x (n - 2)``) for ``ker([row0; row1])``.

    Pure-Python Householder QR of the normalized ``n x 2`` transpose ``C^T``:
    columns ``2 .. n - 1`` of ``Q = H_0 H_1`` span ``ker(C)`` and match
    LAPACK/R's ``qr.qty`` convention without importing NumPy.
    """
    n = len(row0)
    # Row-normalize so the QR is scale-invariant across extreme knot scales.
    n0 = math.hypot(*row0)
    n1 = math.hypot(*row1)
    a0 = [v / n0 for v in row0]
    a1 = [v / n1 for v in row1]

    # First Householder reflector H_0 eliminating a0[1:].
    norm0 = math.hypot(*a0)
    sign0 = 1.0 if a0[0] >= 0.0 else -1.0
    v0 = [a0[0] + sign0 * norm0, *a0[1:]]
    v0_norm_sq = math.hypot(*v0) ** 2
    beta0 = 2.0 / v0_norm_sq

    # Apply H_0 to a1.
    dot01 = math.fsum(v0[i] * a1[i] for i in range(n))
    a1_rot = [a1[i] - beta0 * dot01 * v0[i] for i in range(n)]

    # Second Householder reflector H_1 on a1_rot[1:].
    sub1 = a1_rot[1:]
    norm1 = math.hypot(*sub1)
    sign1 = 1.0 if sub1[0] >= 0.0 else -1.0
    v1 = [sub1[0] + sign1 * norm1, *sub1[1:]]
    v1_norm_sq = math.hypot(*v1) ** 2
    beta1 = 2.0 / v1_norm_sq

    # Form Z = Q[:, 2:] = H_0 (H_1 E[:, 2:]) column by column.
    cols: list[list[float]] = []
    for col_idx in range(2, n):
        e = [0.0] * n
        e[col_idx] = 1.0
        d1 = v1[col_idx - 1]
        if d1 != 0.0:
            scale1 = beta1 * d1
            for k in range(n - 1):
                if v1[k] != 0.0:
                    e[k + 1] -= scale1 * v1[k]
        d0 = math.fsum(v0[k] * e[k] for k in range(n))
        if d0 != 0.0:
            scale0 = beta0 * d0
            for k in range(n):
                if v0[k] != 0.0:
                    e[k] -= scale0 * v0[k]
        cols.append(e)

    # Return row-major Z[i][j] for i in range(n), j in range(n - 2).
    n_out = n - 2
    return [[cols[j][i] for j in range(n_out)] for i in range(n)]


def bspline(
    input: str | pl.Expr,
    knots: Sequence[float],
    *,
    degree: int = 3,
    include_bias: bool = False,
    extrapolation: Literal["constant", "linear", "null"] = "constant",
    prefix: str | None = None,
) -> list[pl.Expr]:
    """Clamped B-spline basis functions of a column, as plain Polars expressions.

    Use it to expand a numeric feature into smooth piecewise-polynomial columns
    for any linear or generalized linear model in a bank, such as a spline
    calibrator with ``rheon.spec.sgd`` or a smooth nonlinear effect with
    ``rheon.spec.ewridge``. Each column depends only on its own row's value, so
    it needs no state, streams natively, and gives identical output under any
    chunking.

    Given ``K >= 2`` strictly increasing knots ``k_0 < k_1 < ... < k_{K-1}``
    (the boundary knots ``k_0`` and ``k_{K-1}`` plus any interior knots) and
    degree ``d``, the clamped knot vector repeats both boundary knots with
    multiplicity ``d + 1``:

    .. code-block:: text

        t = [k_0, ..., k_0, k_1, ..., k_{K-2}, k_{K-1}, ..., k_{K-1}]
             |-- d + 1 ---|                    |------ d + 1 -------|

    Cox-de Boor recursion defines ``K + d - 1`` non-negative basis functions
    that sum to 1 everywhere on ``[k_0, k_{K-1}]``, matching
    ``scipy.interpolate.BSpline.design_matrix`` and R's ``splines::bs``. Under
    the default ``include_bias=False``, the first basis function is dropped so
    the remaining ``K + d - 2`` columns do not collinearize with a model's
    intercept:

    .. code-block:: text

        B_{i,0}(x) = 1 if t_i <= x < t_{i+1}, else 0
        B_{i,p}(x) = (x - t_i) / (t_{i+p} - t_i) B_{i,p-1}(x)
                   + (t_{i+p+1} - x) / (t_{i+p+1} - t_{i+1}) B_{i+1,p-1}(x)

    Each ``B_{i,d}`` is a polynomial of degree ``d`` on each knot span
    ``[k_s, k_{s+1}]``, nonzero on at most ``d + 1`` of them. A column is
    evaluated as that polynomial: with ``u = (x - k_s) / h_s`` and
    ``h_s = k_{s+1} - k_s``, the recursion is run once when the expression is
    built, in exact rational arithmetic over the knots, and gives each
    span's polynomial in ``u``; its zeros at the ends of the span are
    factored out as powers of ``u`` and ``v = (k_{s+1} - x) / h_s``, and the
    rest is evaluated by Horner's rule in ``u - 1/2`` on coefficients
    rounded once. The column is one ``when/then`` over the spans.

    .. rubric:: Parameters

    ``input``
        The feature to expand: a numeric column name or a single-column
        ``pl.Expr``.
    ``knots``
        Strictly increasing finite knot positions ``[k_0, ..., k_{K-1}]``
        (boundary knots and any interior knots), with at least two values.
    ``degree``
        Polynomial degree of the spline basis, an integer from 0 to 10.
        Default 3 (cubic). A column holds a polynomial of ``degree`` on each
        of up to ``degree + 1`` spans, so its cost a row grows with the
        square of the degree: over 12 knots on one thread, the whole basis
        takes about 100 ns a row at degree 3, 270 at 5, 490 at 7 and 1,060
        at 10.
    ``include_bias``
        Whether to keep all ``K + degree - 1`` basis columns (which sum to 1
        on ``[k_0, k_{K-1}]``). Default ``False`` drops the first basis column
        so the columns can sit beside a model's intercept without
        collinearity. scikit-learn's ``SplineTransformer`` defaults to
        ``True``; this default is ``False``, as patsy's ``bs``, because a
        model fits its own intercept.
    ``extrapolation``
        How values outside ``[k_0, k_{K-1}]`` are evaluated:

        - ``"constant"`` (default): clamp ``x`` to ``[k_0, k_{K-1}]`` so each
          basis holds its boundary value;
        - ``"linear"``: continue each basis linearly along its boundary
          tangent ``B(k) + (x - k) B'(k)``;
        - ``"null"``: emit null outside ``[k_0, k_{K-1}]``.
    ``prefix``
        Prefix for output column names, producing ``{prefix}_0``,
        ``{prefix}_1``, and so on. ``None`` (the default) uses ``{name}_bs``,
        where ``name`` is ``input`` or its output name.

    .. rubric:: Returns

    A list of ``pl.Expr``, one per basis column, named ``{prefix}_{i}``
    (0-based). Null inputs produce null outputs and NaN inputs produce NaN
    outputs.

    .. rubric:: Raises

    ``TypeError``
        ``input`` is not a ``str`` or ``pl.Expr``; ``knots`` is not a sequence
        of real numbers; ``degree`` is not an int; ``include_bias`` is not a
        bool; ``extrapolation`` is not a ``str``; or ``prefix`` is neither a
        ``str`` nor ``None``.
    ``ValueError``
        ``knots`` has fewer than two values, holds a non-finite value, or is
        not strictly increasing; their span, or a gap between neighbors, is
        not a normal double; ``degree`` is outside 0 to 10; ``degree=0``
        with two knots and ``include_bias=False`` (which leaves no basis
        column); ``extrapolation`` is not one of ``"constant"``, ``"linear"`` or
        ``"null"``; or ``input`` or ``prefix`` is empty.

    .. rubric:: Examples

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        rows = pl.DataFrame({"x": [0.0, 0.25, 0.5, 0.75, 1.0]})
        out = rows.select(rp.ops.bspline("x", [0.0, 0.5, 1.0], degree=1, include_bias=True))
        print(out.columns, out.row(2))

    .. code-block:: text

        ['x_bs_0', 'x_bs_1', 'x_bs_2'] (0.0, 1.0, 0.0)

    .. rubric:: See also

    - :func:`natural_spline`, a cubic spline basis constrained to be linear
      outside the boundary knots.
    - :func:`hinge`, piecewise-linear hinge terms at given knots.
    - :func:`interactions`, polynomial interaction products of columns.
    """
    who = "rp.ops.bspline"
    x, out_prefix = _resolve_input(input, prefix, "bs", who)
    knot_vals = _validate_knots(knots, min_count=2, who=who)
    _check_knot_spacing(knot_vals, who)
    deg = _check_int_range(degree, "degree", 0, _MAX_DEGREE, who)
    bias = _check_bool(include_bias, "include_bias", who)
    if not isinstance(extrapolation, str):
        raise WrongTypeError(
            f"{who}: extrapolation must be a str, but it is {extrapolation!r}. "
            'Set extrapolation to "constant", "linear" or "null".'
        )
    if extrapolation not in _EXTRAPOLATION_MODES:
        raise ValueError(
            f"{who}: extrapolation must be one of {', '.join(_EXTRAPOLATION_MODES)}, "
            f"but it is {extrapolation!r}. "
            'Set extrapolation to "constant", "linear" or "null".'
        )
    n_basis = len(knot_vals) + deg - 1
    start = 0 if bias else 1
    if n_basis - start < 1:
        raise ValueError(
            f"{who}: degree=0 with 2 knots and include_bias=False leaves 0 basis columns. "
            "Pass at least 3 knots, raise degree, or set include_bias=True."
        )

    k_lo, k_hi = knot_vals[0], knot_vals[-1]
    polys = _span_polys(knot_vals, deg)
    jet_lo, jet_hi = _boundary_jets(knot_vals, deg, polys)
    spans = list(itertools.pairwise(knot_vals))

    out: list[pl.Expr] = []
    for out_idx, b_idx in enumerate(range(start, n_basis)):
        pieces = [
            _span_piece(x, lo, hi, polys[s][b_idx]) if b_idx in polys[s] else 0.0
            for s, (lo, hi) in enumerate(spans)
        ]
        v_lo, v_hi = _to_float(jet_lo[0][b_idx]), _to_float(jet_hi[0][b_idx])
        below: _Piece
        above: _Piece
        if extrapolation == "constant":
            below, above = v_lo, v_hi
        elif extrapolation == "linear":
            below = _arm(x, k_lo, v_lo, _to_float(jet_lo[1][b_idx]))
            above = _arm(x, k_hi, v_hi, _to_float(jet_hi[1][b_idx]))
        else:
            below = above = None
        expr = _basis_column(x, knot_vals, pieces, below, above)
        out.append(expr.alias(f"{out_prefix}_{out_idx}"))
    return out


def natural_spline(
    input: str | pl.Expr,
    knots: Sequence[float],
    *,
    include_bias: bool = False,
    prefix: str | None = None,
) -> list[pl.Expr]:
    """QR-projected natural cubic B-spline basis of a column, as Polars expressions.

    Use it when a nonlinear feature must extrapolate linearly past its boundary
    knots without wild cubic tails, such as a probability calibrator or a
    yield-curve factor. Each column depends only on its own row's value, so it
    needs no state, streams natively, and gives identical output under any
    chunking.

    Starting from the clamped cubic B-spline basis ``B(x)`` on ``K >= 2``
    strictly increasing knots ``k_0 < ... < k_{K-1}`` (dropping ``B_0`` first
    when ``include_bias=False``), the boundary second-derivative constraint
    matrix ``C = [B''(k_0); B''(k_{K-1})]`` is factored by Householder QR,
    ``C^T = Q R``, and the orthonormal nullspace ``Z = Q[:, 2:]`` projects the
    basis onto the natural cubic spline space:

    .. code-block:: text

        N(x) = B(x) Z,     N''(k_0) = 0,     N''(k_{K-1}) = 0

    Each ``N_j`` is a cubic on each knot span, so ``B``'s polynomials there
    (see :func:`bspline`, exact over the knots) are folded with ``Z`` into
    one cubic a span when the expression is built: a column is one
    ``when/then`` over the spans with Horner's rule in each, not a sum of
    ``K`` B-spline columns. ``C`` is the second derivatives rounded once
    from their exact values.

    Outside ``[k_0, k_{K-1}]``, each basis function extrapolates linearly along
    its boundary tangent ``N(k) + (x - k) N'(k)``. This matches R's
    ``splines::ns`` and spans the exact natural cubic spline space of dimension
    ``K`` (``include_bias=True``) or ``K - 1`` (``include_bias=False``).

    .. rubric:: Parameters

    ``input``
        The feature to expand: a numeric column name or a single-column
        ``pl.Expr``.
    ``knots``
        Strictly increasing finite knot positions ``[k_0, ..., k_{K-1}]``
        (boundary knots and any interior knots), with at least two values.
    ``include_bias``
        Whether to include the intercept direction (returning ``K`` columns).
        Default ``False`` drops the first B-spline column before the QR
        projection (returning ``K - 1`` columns, each zero at ``k_0``) so the
        basis does not collinearize with a model's intercept, which a model
        here fits itself.
    ``prefix``
        Prefix for output column names, producing ``{prefix}_0``,
        ``{prefix}_1``, and so on. ``None`` (the default) uses ``{name}_ns``,
        where ``name`` is ``input`` or its output name.

    .. rubric:: Returns

    A list of ``pl.Expr``, one per natural spline basis column, named
    ``{prefix}_{i}`` (0-based). Null inputs produce null outputs and NaN inputs
    produce NaN outputs.

    .. rubric:: Raises

    ``TypeError``
        ``input`` is not a ``str`` or ``pl.Expr``; ``knots`` is not a sequence
        of real numbers; ``include_bias`` is not a bool; or ``prefix`` is
        neither a ``str`` nor ``None``.
    ``ValueError``
        ``knots`` has fewer than two values, holds a non-finite value, or is
        not strictly increasing; their span, or a gap between neighbors, is
        not a normal double, or the second derivative at a boundary knot,
        which the natural spline is held to, is not one (knots under about
        ``1e-154`` apart or ``1e154`` across); or ``input`` or ``prefix`` is
        empty.

    .. rubric:: Examples

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        rows = pl.DataFrame({"x": [-0.5, 0.0, 0.5, 1.0, 1.5]})
        out = rows.select(rp.ops.natural_spline("x", [0.0, 0.5, 1.0]))
        print(out.columns, len(out.columns))

    .. code-block:: text

        ['x_ns_0', 'x_ns_1'] 2

    .. rubric:: See also

    - :func:`bspline`, an unconstrained clamped B-spline basis of any degree.
    - :func:`hinge`, piecewise-linear hinge terms at given knots.
    """
    who = "rp.ops.natural_spline"
    x, out_prefix = _resolve_input(input, prefix, "ns", who)
    knot_vals = _validate_knots(knots, min_count=2, who=who)
    _check_knot_spacing(knot_vals, who)
    bias = _check_bool(include_bias, "include_bias", who)

    k_lo, k_hi = knot_vals[0], knot_vals[-1]
    polys = _span_polys(knot_vals, 3)
    (vals_lo, slopes_lo, d2_lo), (vals_hi, slopes_hi, d2_hi) = _boundary_jets(knot_vals, 3, polys)
    start = 0 if bias else 1
    c0 = [_to_float(v) for v in d2_lo[start:]]
    c1 = [_to_float(v) for v in d2_hi[start:]]
    _check_boundary_curvature(knot_vals, c0, c1, who)
    z_mat = _nullspace_qr_2rows(c0, c1)  # shape: n_b x (n_b - 2)
    n_b = len(c0)
    n_out = n_b - 2
    spans = list(itertools.pairwise(knot_vals))

    def project(column: list[Fraction], j: int) -> Fraction:
        """``sum_i column[start + i] Z[i][j]``, exactly, over the doubles in ``Z``."""
        return sum((column[start + i] * Fraction(z_mat[i][j]) for i in range(n_b)), Fraction(0))

    out: list[pl.Expr] = []
    for j in range(n_out):
        pieces: list[pl.Expr | float] = []
        for s, (lo, hi) in enumerate(spans):
            # N_j = sum_i B_{start+i} Z[i][j]: a cubic on the span, exact before rounding.
            poly: _Poly = [Fraction(0)] * 4
            for b_idx, b_poly in polys[s].items():
                if b_idx < start or z_mat[b_idx - start][j] == 0.0:
                    continue
                w = Fraction(z_mat[b_idx - start][j])
                for k, c in enumerate(b_poly):
                    poly[k] += c * w
            pieces.append(_span_piece(x, lo, hi, poly))
        below = _arm(x, k_lo, _to_float(project(vals_lo, j)), _to_float(project(slopes_lo, j)))
        above = _arm(x, k_hi, _to_float(project(vals_hi, j)), _to_float(project(slopes_hi, j)))
        expr = _basis_column(x, knot_vals, pieces, below, above)
        out.append(expr.alias(f"{out_prefix}_{j}"))
    return out


def hinge(
    input: str | pl.Expr,
    knots: Sequence[float],
    *,
    prefix: str | None = None,
) -> list[pl.Expr]:
    """Piecewise-linear hinge terms ``max(0, x - k)`` at given knots.

    Use it to let a linear model change slope at known thresholds without
    duplicating the linear column ``input`` itself. Only the hinge terms
    ``(x - k)_+`` are emitted; keep ``input`` in the model's features if you also
    want the baseline slope below the first knot. Each term depends only on its
    own row's value, so it needs no state and streams natively.

    .. code-block:: text

        h_i(x) = max(0, x - k_i),   i = 0 .. len(knots) - 1

    .. rubric:: Parameters

    ``input``
        The feature to expand: a numeric column name or a single-column
        ``pl.Expr``.
    ``knots``
        Strictly increasing finite knot positions, with at least one value.
    ``prefix``
        Prefix for output column names, producing ``{prefix}_0``,
        ``{prefix}_1``, and so on. ``None`` (the default) uses ``{name}_hinge``,
        where ``name`` is ``input`` or its output name.

    .. rubric:: Returns

    A list of ``pl.Expr``, one per knot, named ``{prefix}_{i}`` (0-based). Null
    inputs produce null outputs and NaN inputs produce NaN outputs.

    .. rubric:: Raises

    ``TypeError``
        ``input`` is not a ``str`` or ``pl.Expr``; ``knots`` is not a sequence
        of real numbers; or ``prefix`` is neither a ``str`` nor ``None``.
    ``ValueError``
        ``knots`` is empty, holds a non-finite value, or is not strictly
        increasing; or ``input`` or ``prefix`` is empty.

    .. rubric:: Examples

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        rows = pl.DataFrame({"x": [-1.0, 0.0, 0.5, 2.0]})
        out = rows.select(rp.ops.hinge("x", [0.0, 1.0]))
        print(out.columns, out["x_hinge_0"].to_list(), out["x_hinge_1"].to_list())

    .. code-block:: text

        ['x_hinge_0', 'x_hinge_1'] [0.0, 0.0, 0.5, 2.0] [0.0, 0.0, 0.0, 1.0]

    .. rubric:: See also

    - :func:`bspline`, smooth piecewise-polynomial B-spline basis terms.
    - :func:`natural_spline`, natural cubic spline basis with linear tails.
    """
    who = "rp.ops.hinge"
    x, out_prefix = _resolve_input(input, prefix, "hinge", who)
    knot_vals = _validate_knots(knots, min_count=1, who=who)
    return [
        (x - k).clip(lower_bound=0.0).alias(f"{out_prefix}_{i}") for i, k in enumerate(knot_vals)
    ]


def interactions(
    inputs: Sequence[str | pl.Expr],
    *,
    degree: int = 2,
    include_self: bool = False,
    separator: str = "_x_",
) -> list[pl.Expr]:
    """Polynomial interaction products of columns up to a given degree.

    Use it to add pairwise or higher-order product features to a frame before
    feeding a bank. Every interaction of order ``2`` through ``degree`` is
    emitted in lexicographic order, matching the nonlinear columns of
    scikit-learn's ``PolynomialFeatures(degree=degree,
    interaction_only=not include_self, include_bias=False)``. Each product
    depends only on its own row, so it needs no state and streams natively.

    .. rubric:: Parameters

    ``inputs``
        The columns to combine: a sequence of column names or single-column
        ``pl.Expr`` objects, with unique output names. At least two columns are
        required when ``include_self=False`` (and at least ``degree`` columns
        in total), or at least one column when ``include_self=True``.
    ``degree``
        Highest interaction order to include, an integer from 2 to 6. Default
        2 emits pairwise products; ``degree=3`` emits all 2-way and 3-way
        products.
    ``include_self``
        Whether a column may multiply itself (such as ``a_x_a`` for ``a^2``).
        Default ``False`` emits only cross-column products.
    ``separator``
        Separator joined between the factor names in each output column name.
        Default ``"_x_"`` (for example ``"a_x_b"``).

    .. rubric:: Returns

    A list of ``pl.Expr``, one per product term, named by joining the factor
    names with ``separator``. Null or NaN factors propagate to their products.

    .. rubric:: Raises

    ``TypeError``
        ``inputs`` is a string or not a sequence, or holds an item that is
        neither a ``str`` nor a ``pl.Expr``; ``degree`` is not an int;
        ``include_self`` is not a bool; or ``separator`` is not a ``str``.
    ``ValueError``
        ``inputs`` has too few items for ``degree`` and ``include_self``, has an
        empty or multi-output entry, or has duplicate factor names; ``degree``
        is outside 2 to 6; ``separator`` is empty; or two generated output names
        collide under ``separator``.

    .. rubric:: Examples

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        rows = pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0], "c": [5.0, 6.0]})
        out = rows.select(rp.ops.interactions(["a", "b", "c"]))
        print(out.columns, out.row(1))

    .. code-block:: text

        ['a_x_b', 'a_x_c', 'b_x_c'] (8.0, 12.0, 24.0)

    .. rubric:: See also

    - :func:`bspline`, :func:`natural_spline`, :func:`hinge`, single-column
      basis expansions that combine with ``interactions``.
    """
    who = "rp.ops.interactions"
    if isinstance(inputs, (str, bytes, pl.Expr)) or not isinstance(inputs, Sequence):
        raise WrongTypeError(
            f"{who}: inputs must be a sequence of column names or expressions, but it is "
            f"{inputs!r}. Pass a list or tuple of column names."
        )
    deg = _check_int_range(degree, "degree", 2, _MAX_INTERACTION_DEGREE, who)
    self_prod = _check_bool(include_self, "include_self", who)
    if not isinstance(separator, str):
        raise WrongTypeError(
            f"{who}: separator must be a str, but it is {separator!r}. "
            "Pass a non-empty string separator."
        )
    if not separator:
        raise ValueError(
            f"{who}: separator must be a non-empty string, but it is ''. "
            'Pass a non-empty separator such as "_x_".'
        )

    items: list[tuple[str, pl.Expr]] = []
    seen_inputs: set[str] = set()
    for i, item in enumerate(inputs):
        if isinstance(item, str):
            if not item:
                raise ValueError(
                    f"{who}: inputs[{i}] must be a non-empty column name, but it is ''. "
                    "Pass non-empty column names."
                )
            if pl.col(item).meta.has_multiple_outputs():
                raise ValueError(
                    f"{who}: inputs[{i}] is {item!r}, a pattern that names several columns. "
                    "Pass one column per entry."
                )
            name = item
            expr = pl.col(item).cast(pl.Float64)
        elif isinstance(item, pl.Expr):
            if item.meta.has_multiple_outputs():
                raise ValueError(
                    f"{who}: inputs[{i}] must expand to a single column, but it has multiple "
                    "outputs. Pass one column per entry."
                )
            try:
                name = item.meta.output_name()
            except Exception as err:  # noqa: BLE001
                raise ValueError(
                    f"{who}: inputs[{i}] has no single output name ({err}). "
                    "Name the expression with .alias(...)."
                ) from None
            expr = item.cast(pl.Float64)
        else:
            raise WrongTypeError(
                f"{who}: inputs[{i}] must be a column name or a pl.Expr, but it is {item!r}. "
                "Pass column names or single-column Polars expressions."
            )
        if name in seen_inputs:
            raise ValueError(
                f"{who}: duplicate column {name!r} in inputs. Remove duplicate entries from inputs."
            )
        seen_inputs.add(name)
        items.append((name, expr))

    min_cols = 1 if self_prod else deg
    if len(items) < min_cols:
        if self_prod:
            raise ValueError(
                f"{who}: inputs must hold at least 1 column, but it is empty. "
                "Pass at least one column."
            )
        raise ValueError(
            f"{who}: inputs holds {len(items)} column(s), fewer than degree={deg} with "
            f"include_self=False. Pass at least {deg} columns, lower degree, or set "
            "include_self=True."
        )

    combiner = itertools.combinations_with_replacement if self_prod else itertools.combinations
    out: list[pl.Expr] = []
    seen_outputs: set[str] = set()
    for order in range(2, deg + 1):
        for combo in combiner(items, order):
            out_name = separator.join(name for name, _ in combo)
            if out_name in seen_outputs or out_name in seen_inputs:
                raise ValueError(
                    f"{who}: output column name {out_name!r} collides under "
                    f"separator={separator!r} with "
                    f"{'an input' if out_name in seen_inputs else 'another output'}, which "
                    "with_columns would overwrite. Choose a separator that does not appear "
                    "inside the column names."
                )
            seen_outputs.add(out_name)
            prod = combo[0][1]
            for _, factor in combo[1:]:
                prod = prod * factor
            out.append(prod.alias(out_name))
    return out
