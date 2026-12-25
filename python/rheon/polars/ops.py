"""Window, cross-group, seasonal, basis, calendar, and root-finding Polars expressions.

Operators divide into two kinds:

- **Stateful stream operators**, evaluated in one pass by
  :func:`rheon.polars.stream.with_windows` (or as a spec's formula target
  for window operators): exponentially weighted (:func:`ewm_mean`,
  :func:`ewm_sum`, :func:`ewm_rate`, :func:`ewm_quantile`, :func:`ewm_var`,
  :func:`ewm_std`, :func:`ewm_moments`), unweighted rolling
  (:func:`rolling_max`, :func:`rolling_min`, :func:`rolling_quantile`,
  :func:`rolling_rank`), row-step and feed-health (:func:`increment`,
  :func:`tick_sign`, :func:`run_length`, :func:`clock_lag`,
  :func:`clock_drift`, :func:`clock_step`), cross-group (:func:`cross_mean`,
  :func:`cross_std`, :func:`cross_rank`, :func:`cross_quantile`,
  :func:`cross_ref`), seasonal (:func:`ewm_profile`, :func:`stl`,
  :func:`mstl`), and per-row root finding (:func:`invert`, :func:`unknown`,
  :func:`norm_cdf`).
- **Stateless Polars expressions**, usable directly in ``with_columns`` or
  ``select``: basis expansions (:func:`bspline`, :func:`natural_spline`,
  :func:`hinge`, :func:`interactions`), Fourier terms (:func:`fourier`,
  :func:`calendar_fourier`), and session calendars (:func:`active_time`,
  :func:`in_periods`).

Each operator returns a ``pl.Expr`` (or list of ``pl.Expr``) that composes
with Polars expressions where ``pl.col`` reads the current row. A forward
formula target (``reverse=True``) becomes known only after its window closes,
so the model bank learns it under an ``embargo`` of at least ``window_size``.
See `How a window operator weighs the rows near each row
<https://github.com/rheon-dev/rheon/blob/main/docs/WINDOWS.md>`_ for worked
definitions.

A *stamp* is a clock value shared by one or more rows. A *clock break* is a
gap past ``gap_cap`` or a session change, and a *stretch* is the rows between
two clock breaks. With ``tau_t`` row *t*'s clock since its stretch began and
``lam = 2 ** (-1 / half_life)``:

.. list-table::
   :header-rows: 1
   :widths: 22 44 34

   * - operator
     - defined as
     - verified against
   * - :func:`ewm_mean`
     - time-weighted mean by default (``adjust=None``): row *i*'s value is
       held over ``(t_{i-1}, t_i]`` and weighted by
       ``integral lam**(tau_t - s) ds`` inside ``(tau_t - w, tau_t]``. With
       ``adjust=True``, point weight ``lam**(tau_t - t_j)``
     - Polars' ``ewm_mean_by`` (default) and ``ewm_mean(adjust=True)`` (under
       ``adjust=True`` on a row-count clock)
   * - :func:`ewm_mean` with ``reverse=True``
     - value *j* held over ``[t_j, t_{j+1})`` and weighted by
       ``integral lam**(s - tau_t) ds`` inside ``(tau_t, tau_t + w]`` (default
       ``closed="right"`` excludes the row's own interval; ``"left"`` or
       ``"both"`` includes it)
     - reversed stream's :func:`ewm_mean`
   * - :func:`ewm_sum`
     - ``sum lam**|t_j - tau_t| * x_j`` over the window, backward or forward
     - Polars' ``ewm_sum_by`` on distinct stamps (at repeated stamps, every
       row holds the stamp's full total under ``ties="instant"``)
   * - :func:`ewm_rate`
     - :func:`ewm_sum` divided by decayed time
       ``half_life / ln 2 * (1 - 2 ** (-T / half_life))`` over window span
       ``T`` inside the stretch
     - sum and decayed mass directly
   * - :func:`ewm_var`, :func:`ewm_std`
     - variance about :func:`ewm_mean` using held-interval weights ``m_i``,
       multiplied by ``V1 ** 2 / (V1 ** 2 - V2)`` unless ``bias=True``
       (backward only)
     - Polars' ``ewm_var(adjust=False)`` and ``ewm_std(adjust=False)`` on a
       unit-step clock with no nulls
   * - :func:`ewm_moments`
     - decayed central, raw, standardized, or cumulant moment across one or
       more optionally lagged columns using held-interval weights ``m_i``
     - weighted moment definitions, SciPy ``moment`` / ``skew`` / ``kurtosis``
       / ``kstat``, and :func:`rheon.spec.ewm_moments`
   * - :func:`ewm_quantile`
     - smallest ``x`` with ``W(<= x) >= q W`` under :func:`ewm_sum` weights,
       using log-ratio buckets within 0.78% of ``|x - c|`` around anchor ``c``
     - NumPy's weighted ``inverted_cdf`` quantile
   * - :func:`rolling_max`, :func:`rolling_min`
     - unweighted maximum or minimum in the window, or since the last clock
       break / ``since`` event when ``window_size=None``
     - Polars' ``rolling_max_by`` and ``rolling_min_by`` to the bit (NaN and
       infinities treated as null)
   * - :func:`rolling_quantile`
     - exact order-statistic quantile under Polars' six ``interpolation``
       rules in bounded state
     - Polars' ``rolling_quantile_by`` to the bit
   * - :func:`rolling_rank`
     - exact rank of the row's value inside its window under Polars' four
       deterministic tie methods
     - Polars' ``rolling_rank_by`` to the bit (as ``Float64``)
   * - :func:`increment`
     - ``x_i - x_{i-1}`` within group and session (seconds on temporal inputs)
     - prior non-null row
   * - :func:`tick_sign`
     - sign of :func:`increment` (+1 or -1), carrying the last nonzero sign
       across zero steps
     - Lee-Ready tick rule and Polars ``diff().sign()`` forward-filled
   * - :func:`run_length`
     - count of consecutive unchanged rows ending at this row (nulls form
       their own run)
     - Polars' ``rle``
   * - :func:`clock_lag`, :func:`clock_drift`
     - exponentially weighted mean of ``arrival - event`` and weighted slope
       on ``arrival``
     - NumPy weighted mean and statsmodels ``WLS``
   * - :func:`clock_step`
     - exponentially weighted mean, variance, standard deviation, zero-step
       weight, or negative-step weight of consecutive steps
     - Polars ``ewm_*`` of ``diff()`` and statsmodels ``DescrStatsW``
   * - :func:`cross_mean`, :func:`cross_std`, :func:`cross_rank`,
       :func:`cross_quantile`, :func:`cross_ref`
     - cross-sectional weighted mean, std, rank, quantile, or reference value
       across groups at the current (``"right"``) or prior (``"left"``) stamp
     - Polars ``over(clock)`` and NumPy weighted ``inverted_cdf``
   * - :func:`ewm_profile`
     - decayed mean, variance, std, or quantile by periodic phase (binned or
       Fourier-fitted)
     - Polars ``group_by`` over phase, NumPy weighted quantile, and
       statsmodels ``WLS``
   * - :func:`stl`, :func:`mstl`
     - trend, seasonal, or residual component of STL / MSTL over the last
       ``window_rows`` learned rows, read ``lag`` rows back
     - statsmodels ``STL`` and ``MSTL``
   * - :func:`invert`
     - certified root in ``[lo, hi]`` of a monotone row equation in
       :func:`unknown`
     - SciPy ``brentq``

**Window boundaries match Polars' ``rolling_*_by``.** A window is a set of
timestamps, and ``closed`` controls endpoint inclusion:

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - ``closed``
     - looking back
     - looking ahead
   * - ``"right"`` (default)
     - ``(tau_t - w, tau_t]``: includes the row's stamp (waits for the next
       distinct stamp under ``ties="instant"``)
     - ``(tau_t, tau_t + w]``: excludes the row's stamp; includes ``tau_t + w``
   * - ``"left"``
     - ``[tau_t - w, tau_t)``: excludes the row's stamp (available immediately)
     - ``[tau_t, tau_t + w)``: includes the row's stamp
   * - ``"both"``
     - both ends included
     - both ends included
   * - ``"none"``
     - neither end included
     - neither end included

**``ties`` controls same-stamp visibility** when ``closed`` includes the
row's stamp. ``"instant"`` (default, matching Polars' ``rolling_*_by``) pools
all rows at the stamp so each gets the same window once the stamp closes.
``"prefix"`` includes only same-stamp rows up to the current row in arrival
order (or from the current row onward under ``reverse=True``), emitting
immediately without reading later same-stamp rows:

.. code-block:: python

    rows = pl.DataFrame({"t": [0, 1, 2, 2, 2, 3], "x": [1.0, 3.0, None, None, 9.0, None]})
    out = rp.stream.with_windows(
        rows,
        instant=rp.ops.ewm_mean("x", half_life=2.0),
        prefix=rp.ops.ewm_mean("x", half_life=2.0, ties="prefix"),
        clock="t", gap_cap=10.0,
    )
    print(out["instant"].round(4).to_list())
    print(out["prefix"].round(4).to_list())

.. code-block:: text

    [1.0, 1.5858, 3.7574, 3.7574, 3.7574, 3.7574]
    [1.0, 1.5858, 1.5858, 1.5858, 3.7574, 3.7574]

Window edges are evaluated from exact clock differences (exact nanoseconds on
temporal clocks). ``min_samples`` nulls windows with fewer valid values.
``NaN``, ±inf, and magnitudes above ``1e100`` count as null. At a null input
row, operators emit the window as it stands, where Polars' ``ewm_mean_by``
gives null.

**Weighted means are ratios of two sums.** A volume-weighted average price
(VWAP) is decayed notional over decayed volume, with ``min_samples=1`` in
filtered ``when/then`` sums so empty windows return null rather than ``0/0``.
This code reads ``trades`` from `Example data
<https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

.. code-block:: python

    notional = pl.col("price") * pl.col("quantity")
    buys = pl.when(pl.col("side") == "buy")
    out = rp.stream.with_windows(
        trades,
        mid_trend=rp.ops.ewm_mean("mid", half_life="5s", window_size="1m") - pl.col("mid"),
        fwd_vwap_vs_mid=rp.ops.ewm_sum(notional, half_life="10s", window_size="1m",
                                       reverse=True)
                        / rp.ops.ewm_sum("quantity", half_life="10s", window_size="1m",
                                         reverse=True)
                        - pl.col("mid"),
        buy_vwap=rp.ops.ewm_sum(buys.then(notional), half_life="10s", min_samples=1)
                 / rp.ops.ewm_sum(buys.then("quantity"), half_life="10s", min_samples=1),
        clock="ts", gap_cap="5m", group="symbol",
    )

**Feature z-scores** use ``closed="left"`` so a row is standardized against
prior history without capping extreme moves (`Scale a feature by its spread
<https://github.com/rheon-dev/rheon/blob/main/docs/how-to/scale-a-feature-by-its-spread.md>`_).
This code reads ``trades.parquet`` from `Example data
<https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

.. code-block:: python

    spread = {"half_life": "30m"}
    left = {**spread, "closed": "left"}
    z_mid = (pl.col("mid") - rp.ops.ewm_mean("mid", **left)) / rp.ops.ewm_std("mid", **left)
    zscored = pl.scan_parquet("trades.parquet").rheon.with_windows(
        z_mid=z_mid, clock="ts", gap_cap="5m", group="symbol"
    ).collect()

**Clock settings and partial windows.** ``clock``, ``gap_cap``, ``session``,
``session_gap``, ``restart_after_step_back``, ``on_step_back``, and ``group``
are passed once to :func:`rheon.polars.stream.with_windows` and shared across
all operators. A gap past ``gap_cap`` or a session change ends open windows
(under ``session_gap="reset"``, windows reset to null without dropping rows).
A backward window whose span reaches before its stretch's first row is
partial too, the stream's own start included:

.. list-table::
   :header-rows: 1
   :widths: 16 54 30

   * - ``partial``
     - value emitted for a cut window
     - default
   * - ``"keep"``
     - value computed over the available span
     - looking back
   * - ``"null"``
     - null
     - looking ahead
   * - ``"drop"``
     - row omitted from output
     -

``partial`` requires ``window_size``. Forward windows under ``group`` require
a ``clock`` column. Operator inputs must be element-wise expressions (plus
:func:`increment`, :func:`tick_sign`, or :func:`invert`) and may not nest
another window operator; chain two calls to compose nested windows.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import polars as pl

from rheon._errors import RefusedValueError
from rheon._renamed import renamed_function
from rheon.polars._basis import bspline, hinge, interactions, natural_spline
from rheon.polars._calendar import active_time, in_periods
from rheon.polars._formula import (
    UNKNOWN_COLUMN,
    invert_node,
    moments_operator,
    norm_cdf_node,
    operator,
    profile,
    row_operator,
    seasonal_decomposition,
)
from rheon.polars._fourier import calendar_fourier, fourier

if TYPE_CHECKING:
    from rheon._duration import Duration

__all__ = [
    "active_time",
    "bspline",
    "calendar_fourier",
    "cross_mean",
    "cross_std",
    "cross_rank",
    "cross_quantile",
    "cross_ref",
    "cross_min",
    "cross_max",
    "ewm_mean",
    "ewm_moments",
    "ewm_profile",
    "ewm_quantile",
    "ewm_rate",
    "ewm_std",
    "ewm_sum",
    "ewm_var",
    "fourier",
    "norm_cdf",
    "hinge",
    "in_periods",
    "increment",
    "interactions",
    "invert",
    "mstl",
    "natural_spline",
    "rolling_max",
    "rolling_min",
    "rolling_quantile",
    "rolling_rank",
    "stl",
    "tick_sign",
    "run_length",
    "clock_lag",
    "clock_drift",
    "clock_step",
    "unknown",
]


#: Sentinel for an omitted optional parameter in :func:`_window`.
_NO_CENTER: Any = object()


def _window(
    name: str,
    input: str | pl.Expr,
    *,
    half_life: float | Duration,
    window_size: float | Duration | None,
    closed: Literal["right", "left", "both", "none"],
    ties: Literal["instant", "prefix"],
    min_samples: int,
    partial: Literal["keep", "null", "drop"] | None,
    reverse: bool,
    quantile: float | None = None,
    adjust: bool | None = None,
    center: Any = _NO_CENTER,
) -> pl.Expr:
    """The mean, sum, rate or quantile ``name`` names, looking back, or ahead
    under ``reverse``: the operator over the rows after each row, which the
    tree keeps as ``r<name>``."""
    who = f"rp.ops.{name}"
    if not isinstance(reverse, bool):
        raise TypeError(
            f"{who}: reverse must be True or False, but it is {reverse!r}. "
            "Pass reverse=True to read the rows after each row, or reverse=False."
        )
    if reverse and window_size is None:
        raise RefusedValueError(
            f"{who}: reverse=True needs window_size, but it is not set, and the rows after a "
            "row have no end without it. Set window_size to the span to read ahead."
        )
    extra: dict[str, Any] = {}
    if center is not _NO_CENTER:
        extra["center"] = center
    return operator(
        f"r{name}" if reverse else name,
        input,
        half_life=half_life,
        window_size=window_size,
        closed=closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        quantile=quantile,
        adjust=adjust,
        who=f"rp.ops.{name}(reverse=True)" if reverse else None,
        **extra,
    )


def ewm_mean(
    input: str | pl.Expr,
    *,
    half_life: float | Duration,
    window_size: float | Duration | None = None,
    closed: Literal["right", "left", "both", "none"] = "right",
    ties: Literal["instant", "prefix"] = "instant",
    min_samples: int = 1,
    partial: Literal["keep", "null", "drop"] | None = None,
    reverse: bool = False,
    adjust: bool | None = None,
) -> pl.Expr:
    """Compute the exponentially weighted mean of a column over each row's window.

    Use it for a trailing or leading level of a series measured on the
    stream's clock (a bounded EWMA when ``window_size`` is set). For a
    decayed sum or rate per unit time, use :func:`ewm_sum` or
    :func:`ewm_rate`; for spread about this mean, use :func:`ewm_std`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr`` (including :func:`increment`,
        :func:`tick_sign`, or :func:`invert`; no nested window operators).
    ``half_life``
        Decay half-life in clock units (positive number on numeric clocks,
        duration such as ``"10s"`` on temporal clocks). ``float("inf")``
        weights the window evenly and requires ``window_size`` unless
        ``adjust=True``.
    ``window_size``
        Hard clock-time span of the window (same units as ``half_life``).
        ``None`` (default) covers all rows since the last clock break.
        Required when ``reverse=True``.
    ``closed``
        Endpoint inclusion: ``"right"`` (default), ``"left"``, ``"both"``, or
        ``"none"`` (see :mod:`rheon.polars.ops`).
    ``ties``
        Same-stamp handling when ``closed`` includes the current stamp:
        ``"instant"`` (default, pool all rows at the stamp) or ``"prefix"``
        (only rows up to the current row in arrival order).
    ``min_samples``
        Minimum valid rows required in the window (integer 1 to
        ``2**32 - 1``; default 1).
    ``partial``
        Handling of windows cut short by stream start or clock breaks:
        ``"keep"``, ``"null"``, or ``"drop"``; ``None`` (default) uses
        ``"keep"`` backward and ``"null"`` forward. Requires ``window_size``.
    ``reverse``
        If ``True``, look forward over the next ``window_size`` clock units
        instead of backward (default ``False``). As a spec formula target,
        requires an ``embargo`` of at least ``window_size``.
    ``adjust``
        ``None`` (default) computes the time-weighted mean matching Polars'
        ``ewm_mean_by``; ``True`` computes the point-mass EW mean matching
        Polars' ``ewm_mean(adjust=True, ignore_nulls=False)`` on a row-count
        clock and allowing ``half_life=float("inf")`` without ``window_size``.
        ``False`` is refused.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` or as
    a spec formula target. Emits null below ``min_samples``, on cut windows
    under ``partial="null"``, on incomplete forward windows, and after
    resets; on null inputs, emits the window as it stands.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid types for ``input``, ``half_life``, ``window_size``,
        ``min_samples``, ``reverse``, or ``adjust``.
    ``ValueError``, :class:`~rheon.RefusedValueError`
        Invalid ``half_life``, ``window_size``, ``closed``, ``ties``,
        ``min_samples``, ``partial``, or ``adjust``; ``partial`` or
        ``reverse=True`` without ``window_size``; or nested / non-element-wise
        ``input``.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
        out = rp.stream.with_windows(
            rows,
            back=rp.ops.ewm_mean("x", half_life=1.0),        # the rows at or before each row
            ahead=rp.ops.ewm_mean("x", half_life=1.0, window_size=2.0, reverse=True),  # next 2
            clock="t", gap_cap=10.0,
        )
        polars = rows.select(pl.col("x").ewm_mean_by(pl.col("t").cast(pl.Int64), half_life="1i"))
        print(out["back"].round(4).to_list(), polars["x"].round(4).to_list())   # equal
        print(out["ahead"].round(4).to_list())   # null where a window reaches past the input's end

    .. code-block:: text

        [1.0, 1.5, 2.25, 3.125, 4.0625] [1.0, 1.5, 2.25, 3.125, 4.0625]
        [2.0, 3.0, 4.0, None, None]

    .. rubric:: See also

    - :func:`ewm_std`, spread about this mean.
    - :func:`ewm_sum`, decayed sum (and ratio-of-sums weighted means).
    - :func:`rheon.polars.stream.with_windows`, streaming evaluator.
    - `How a window operator weighs the rows near each row
      <https://github.com/rheon-dev/rheon/blob/main/docs/WINDOWS.md>`_.

    .. rubric:: Notes

    Under default ``adjust=None``, backward mode follows Polars'
    ``ewm_mean_by`` recursion ``y_i = a_i x_i + (1 - a_i) y_{i-1}`` with
    ``a_i = 1 - lam ** (t_i - t_{i-1})`` and ``lam = 2 ** (-1 / half_life)``
    (holding each value over the interval ending at its row). Forward mode
    holds each value until the next row. For piecewise-constant quotes held
    forward until the next quote, the path-weighted backward average is
    ``ewm_mean(x - increment(x), ...)``.
    """
    return _window(
        "ewm_mean",
        input,
        half_life=half_life,
        window_size=window_size,
        closed=closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        reverse=reverse,
        adjust=adjust,
    )


def ewm_sum(
    input: str | pl.Expr,
    *,
    half_life: float | Duration,
    window_size: float | Duration | None = None,
    closed: Literal["right", "left", "both", "none"] = "right",
    ties: Literal["instant", "prefix"] = "instant",
    min_samples: int = 0,
    partial: Literal["keep", "null", "drop"] | None = None,
    reverse: bool = False,
) -> pl.Expr:
    """Compute the exponentially weighted sum of a column over each row's window.

    Use it for a decayed total (such as recent notional) or to build weighted
    means like VWAP as a ratio of two sums. For a time-weighted mean, use
    :func:`ewm_mean`; for a total per unit time, use :func:`ewm_rate`.

    .. rubric:: Parameters

    ``input``, ``half_life``, ``window_size``, ``closed``, ``ties``, ``partial``, ``reverse``
        As in :func:`ewm_mean` (``half_life=float("inf")`` is allowed without
        ``window_size``).
    ``min_samples``
        Minimum valid rows required in the window (integer 0 to
        ``2**32 - 1``; default 0, matching Polars' ``rolling_sum_by``, where
        an empty window sums to ``0.0``).

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` or as
    a spec formula target. Emits ``0.0`` on empty windows when
    ``min_samples=0``, or null below ``min_samples``, on cut windows under
    ``partial="null"``, on incomplete forward windows, and after resets.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid types for ``input``, ``half_life``, ``window_size``,
        ``min_samples``, or ``reverse``.
    ``ValueError``, :class:`~rheon.RefusedValueError`
        Invalid ``half_life``, ``window_size``, ``closed``, ``ties``,
        ``min_samples`` (below 0), or ``partial``; ``partial`` or
        ``reverse=True`` without ``window_size``; or nested / non-element-wise
        ``input``.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
        s = rp.ops.ewm_sum("x", half_life=1.0)
        out = rp.stream.with_windows(rows, s=s, clock="t", gap_cap=10)
        polars = rows.select(pl.col("x").ewm_sum_by(pl.col("t").cast(pl.Int64), half_life="1i"))
        print(out["s"].round(4).to_list(), polars["x"].round(4).to_list())   # the same as Polars'

    .. code-block:: text

        [1.0, 2.5, 4.25, 6.125, 8.0625] [1.0, 2.5, 4.25, 6.125, 8.0625]

    .. rubric:: See also

    - :func:`ewm_rate`, decayed sum per unit of clock time.
    - :func:`ewm_mean`, time-weighted mean.
    - :func:`rheon.polars.stream.with_windows`, streaming evaluator.
    - `Make a weighted mean, such as a VWAP
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/make-window-features.md#make-a-weighted-mean-such-as-a-vwap>`_.

    .. rubric:: Notes

    Computes ``sum lam ** |t_j - tau_t| * x_j`` with
    ``lam = 2 ** (-1 / half_life)``. Matches Polars' ``ewm_sum_by`` on
    distinct stamps; at repeated stamps under ``ties="instant"``, every row
    carries the stamp's full sum.
    """
    return _window(
        "ewm_sum",
        input,
        half_life=half_life,
        window_size=window_size,
        closed=closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        reverse=reverse,
    )


def ewm_rate(
    input: str | pl.Expr,
    *,
    half_life: float | Duration,
    window_size: float | Duration | None = None,
    closed: Literal["right", "left", "both", "none"] = "right",
    ties: Literal["instant", "prefix"] = "instant",
    min_samples: int = 1,
    partial: Literal["keep", "null", "drop"] | None = None,
    reverse: bool = False,
) -> pl.Expr:
    """Compute the exponentially weighted rate per unit of clock time over each row's window.

    Use it for arrival or volume rates (such as :func:`increment` of a
    cumulative volume divided by decayed time). For the unnormalized total,
    use :func:`ewm_sum`.

    .. rubric:: Parameters

    ``input``, ``half_life``, ``window_size``, ``closed``
        As in :func:`ewm_mean` (``half_life=float("inf")`` is allowed without
        ``window_size``).
    ``ties``, ``min_samples``, ``partial``, ``reverse``
        As in :func:`ewm_mean` (``min_samples`` defaults to 1).

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` or as
    a spec formula target. Emits null below ``min_samples``, when the window
    spans zero clock time (such as a stretch's first stamp), on cut windows
    under ``partial="null"``, on incomplete forward windows, and after resets.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`, ``ValueError``, :class:`~rheon.RefusedValueError`
        As in :func:`ewm_mean`.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
        # half_life=inf weighs the window evenly: the sum over the last 2 units, per unit.
        rate = rp.ops.ewm_rate("x", half_life=float("inf"), window_size=2.0)
        out = rp.stream.with_windows(rows, r=rate, clock="t", gap_cap=10.0)
        print(out["r"].round(4).to_list())   # null on row 0, whose window spans no time yet

    .. code-block:: text

        [None, 3.0, 2.5, 3.5, 4.5]

    .. rubric:: See also

    - :func:`ewm_sum`, the numerator total.
    - :func:`increment`, steps of a running total.
    - :func:`rheon.polars.stream.with_windows`, streaming evaluator.
    - `How a window operator weighs the rows near each row
      <https://github.com/rheon-dev/rheon/blob/main/docs/WINDOWS.md>`_.

    .. rubric:: Notes

    Divides :func:`ewm_sum` by ``half_life / ln 2 * (1 - 2 ** (-T / half_life))``,
    where ``T`` is the window's clock span inside the stretch. For Poisson
    arrivals, ``closed="left"`` is unbiased; on regular grids of step ``Δ``,
    point-mass weighting shifts steady-state rates by roughly
    ``± ln 2 * Δ / (2 * half_life)`` (use
    ``ewm_mean(pl.col("x") / increment("t"), ...)`` for exact grid interval
    rates).
    """
    return _window(
        "ewm_rate",
        input,
        half_life=half_life,
        window_size=window_size,
        closed=closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        reverse=reverse,
    )


def ewm_quantile(
    input: str | pl.Expr,
    *,
    quantile: float,
    half_life: float | Duration,
    window_size: float | Duration | None = None,
    closed: Literal["right", "left", "both", "none"] = "right",
    ties: Literal["instant", "prefix"] = "instant",
    min_samples: int = 1,
    partial: Literal["keep", "null", "drop"] | None = None,
    reverse: bool = False,
    center: float | Literal["first"] = "first",
) -> pl.Expr:
    """Compute the exponentially weighted quantile of a column over each row's window.

    Use it for a outlier-resistant level such as a rolling decayed median, or
    a robust MAD scale (see Notes). For an exact unweighted rolling quantile
    matching Polars' ``rolling_quantile_by``, use :func:`rolling_quantile`;
    for a mean or standard deviation, use :func:`ewm_mean` or :func:`ewm_std`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr`` (no nested window operators).
    ``quantile``
        Quantile level strictly in ``(0, 1)``, such as ``0.5`` for the median.
    ``half_life``, ``window_size``, ``closed``, ``ties``, ``min_samples``, ``partial``, ``reverse``
        As in :func:`ewm_mean` (``half_life=float("inf")`` is allowed without
        ``window_size``).
    ``center``
        Anchor ``c`` for the sketch's logarithmic buckets: ``"first"``
        (default) or a finite float. Observations are bucketed as ``x - c``
        and shifted back by ``+ c``, bounding error within 0.78% of
        ``|x - c|``. ``"first"`` anchors each stretch of each group at its
        first finite positive-weight observation (resetting across gaps past
        ``gap_cap``, session changes, and clock resets), keeping interval-scale
        series far from zero accurate. Pass ``center=0.0`` for ratio-scale
        quantities where relative accuracy near zero matters (volumes,
        durations, absolute residuals), or a finite constant near a known
        level when a series opens on an outlier or drifts far from its start.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` or as
    a spec formula target. Emits null below ``min_samples``, on cut windows
    under ``partial="null"``, on incomplete forward windows, and after resets.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid types for ``input``, ``quantile``, ``half_life``,
        ``window_size``, ``min_samples``, ``reverse``, or ``center``.
    ``ValueError``, :class:`~rheon.RefusedValueError`
        ``quantile`` outside ``(0, 1)``, ``center`` non-finite or a string
        other than ``"first"``, or any invalid window parameter as in
        :func:`ewm_mean`.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
        # The median of the last 3 units, weighed evenly.
        med = rp.ops.ewm_quantile("x", quantile=0.5, half_life=float("inf"), window_size=3.0)
        out = rp.stream.with_windows(rows, med=med, clock="t", gap_cap=10.0)
        print(out["med"].round(3).to_list())   # within 0.78% of |x - 1| from 1, 1, 2, 3, 4

    .. code-block:: text

        [1.0, 1.0, 2.008, 3.016, 4.016]

    .. rubric:: See also

    - :func:`rolling_quantile`, exact unweighted rolling quantile.
    - :func:`ewm_sum`, identical point-weight decay scheme.
    - :func:`rheon.polars.stream.with_windows`, streaming evaluator.
    - `Quantiles and a robust scale
      <https://github.com/rheon-dev/rheon/blob/main/docs/WINDOWS.md#quantiles-and-a-robust-scale>`_.

    .. rubric:: Notes

    Weights each row by ``w_j = lam ** |t_j - tau_t|`` with
    ``lam = 2 ** (-1 / half_life)`` and returns the smallest ``x`` with
    ``W(<= x) >= q W`` (NumPy's weighted ``inverted_cdf`` quantile), using
    log-ratio buckets of width ``e ** (1/64)`` so error stays within
    ``tanh(1/128) ≈ 0.78%`` of ``|x - c|``.

    **Robust MAD scale.** For a residual centered near zero, divide the
    median of ``|r|`` by ``Φ⁻¹(3/4) = 0.6744897501960817`` with
    ``center=0.0`` (and ``closed="left"`` to exclude the current row)::

        mad = rp.ops.ewm_quantile(
            pl.col("resid").abs(), quantile=0.5, half_life=500, center=0.0
        )
        scale = mad / 0.6744897501960817
    """
    return _window(
        "ewm_quantile",
        input,
        half_life=half_life,
        window_size=window_size,
        closed=closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        reverse=reverse,
        quantile=quantile,
        center=center,
    )


def _extremum(
    name: str,
    input: str | pl.Expr,
    *,
    window_size: float | Duration | None,
    closed: Literal["right", "left", "both", "none"],
    ties: Literal["instant", "prefix"],
    min_samples: int,
    partial: Literal["keep", "null", "drop"] | None,
    reverse: bool,
    since: str | pl.Expr | None,
    max_state_bytes: int | None,
) -> pl.Expr:
    """The maximum or minimum ``name`` names, looking back, or ahead under
    ``reverse``, which the tree keeps as ``r<name>``."""
    who = f"rp.ops.{name}"
    if not isinstance(reverse, bool):
        raise TypeError(
            f"{who}: reverse must be True or False, but it is {reverse!r}. "
            "Pass reverse=True to read the rows after each row, or reverse=False."
        )
    if reverse and window_size is None:
        raise RefusedValueError(
            f"{who}: reverse=True needs window_size, but it is not set, and the rows after a "
            "row have no end without it. Set window_size to the span to read ahead."
        )
    return operator(
        f"r{name}" if reverse else name,
        input,
        window_size=window_size,
        closed=closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        since=since,
        max_state_bytes=max_state_bytes,
        who=f"rp.ops.{name}(reverse=True)" if reverse else None,
    )


def rolling_max(
    input: str | pl.Expr,
    *,
    window_size: float | Duration | None = None,
    closed: Literal["right", "left", "both", "none"] = "right",
    ties: Literal["instant", "prefix"] = "instant",
    min_samples: int = 1,
    partial: Literal["keep", "null", "drop"] | None = None,
    reverse: bool = False,
    since: str | pl.Expr | None = None,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Compute the unweighted maximum of a column over each row's window.

    Use it for trailing or leading window highs on the stream's clock, or
    with ``since`` for a running high-water mark since an event (such as
    drawdown computation). For the minimum, use :func:`rolling_min`; for an
    exact order-statistic quantile, use :func:`rolling_quantile`. Without
    ``window_size``, covers every row since the last clock break or event in
    constant memory.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr`` (no nested window operators).
    ``window_size``
        Clock-time span of the window (positive finite number, duration, or
        row count without a clock). ``None`` (default) covers all rows since
        the last clock break or ``since`` event. Required when
        ``reverse=True``.
    ``closed``, ``ties``, ``min_samples``, ``partial``, ``reverse``
        As in :func:`ewm_mean`.
    ``since``
        Optional boolean column name or element-wise ``pl.Expr`` resetting
        the window at each stamp where it is true (null counts as false;
        per-group when ``group`` is set). Under ``ties="prefix"``, earlier
        rows at the same stamp read the window before the reset. Refused with
        ``reverse=True``.
    ``max_state_bytes``
        Per-group byte cap for the window buffer when ``window_size`` is set
        (default 256 KB; at most the run's ``max_total_bytes``). Each row
        inside the window uses a few dozen bytes; without ``window_size``,
        state is a few doubles per group.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated as ``Float64`` by
    :func:`rheon.polars.stream.with_windows` or as a spec formula target.
    Emits null below ``min_samples``, on cut windows under
    ``partial="null"``, on incomplete forward windows, after resets, or on an
    event's stamp under ``closed="left"`` / ``"none"``.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid types for ``input``, ``since``, ``window_size``,
        ``min_samples``, ``max_state_bytes``, or ``reverse``.
    ``ValueError``, :class:`~rheon.RefusedValueError`
        Invalid ``window_size``, ``closed``, ``ties``, ``min_samples``,
        ``partial``, or ``max_state_bytes``; ``reverse=True`` without
        ``window_size`` or combined with ``since``; or nested /
        non-element-wise expressions.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({
            "t": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "equity": [1.0, 3.0, 2.0, 4.0, 1.0, 2.0],
            "new_period": [False, False, False, False, True, False],
        })
        peak = rp.ops.rolling_max("equity", since="new_period")   # the high-water mark
        out = rp.stream.with_windows(
            rows,
            peak=peak,
            drawdown=pl.col("equity") - peak,
            last_3=rp.ops.rolling_max("equity", window_size=3.0),
            clock="t", gap_cap=10.0,
        )
        print(out["peak"].to_list())
        print(out["drawdown"].to_list())
        print(out["last_3"].to_list())

    .. code-block:: text

        [1.0, 3.0, 3.0, 4.0, 1.0, 2.0]
        [0.0, 0.0, -1.0, 0.0, 0.0, 0.0]
        [1.0, 3.0, 3.0, 4.0, 4.0, 4.0]

    .. rubric:: See also

    - :func:`rolling_min`, unweighted rolling minimum.
    - :func:`rolling_quantile`, exact rolling quantile.
    - :func:`rheon.polars.stream.with_windows`, streaming evaluator.
    - `How a window operator weighs the rows near each row
      <https://github.com/rheon-dev/rheon/blob/main/docs/WINDOWS.md>`_.

    .. rubric:: Notes

    Matches Polars' ``rolling_max_by`` to the bit on finite values (treating
    NaN, ±inf, and magnitudes above ``1e100`` as null, emitting the current
    window on null rows, and casting integers to ``Float64``). Drawdown is
    expressed directly as ``pl.col("equity") - rolling_max("equity", ...)``.
    """
    return _extremum(
        "rolling_max",
        input,
        window_size=window_size,
        closed=closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        reverse=reverse,
        since=since,
        max_state_bytes=max_state_bytes,
    )


def rolling_min(
    input: str | pl.Expr,
    *,
    window_size: float | Duration | None = None,
    closed: Literal["right", "left", "both", "none"] = "right",
    ties: Literal["instant", "prefix"] = "instant",
    min_samples: int = 1,
    partial: Literal["keep", "null", "drop"] | None = None,
    reverse: bool = False,
    since: str | pl.Expr | None = None,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Compute the unweighted minimum of a column over each row's window.

    Use it for trailing or leading window lows on the stream's clock, or with
    ``since`` for the minimum since an event. For the maximum, use
    :func:`rolling_max`; for an exact order-statistic quantile, use
    :func:`rolling_quantile`. Without ``window_size``, covers every row since
    the last clock break or event in constant memory.

    .. rubric:: Parameters

    ``input``, ``window_size``, ``closed``, ``ties``, ``min_samples``
        As in :func:`rolling_max`.
    ``partial``, ``reverse``, ``since``, ``max_state_bytes``
        As in :func:`rolling_max`.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated as ``Float64`` by
    :func:`rheon.polars.stream.with_windows` or as a spec formula target,
    with the same null semantics as :func:`rolling_max`.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`, ``ValueError``, :class:`~rheon.RefusedValueError`
        As in :func:`rolling_max`.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0, 1, 2, 3, 4], "x": [3.0, 1.0, 2.0, 5.0, 4.0]})
        out = rp.stream.with_windows(
            rows,
            low=rp.ops.rolling_min("x", window_size=2),
            ahead=rp.ops.rolling_min("x", window_size=2, reverse=True),
            clock="t", gap_cap=10,
        )
        polars = rows.select(pl.col("x").rolling_min_by("t", window_size="2i"))
        print(out["low"].to_list(), polars["x"].to_list())   # equal
        print(out["ahead"].to_list())   # null where a window was open at the input's end

    .. code-block:: text

        [3.0, 1.0, 1.0, 2.0, 4.0] [3.0, 1.0, 1.0, 2.0, 4.0]
        [1.0, 2.0, 4.0, None, None]

    .. rubric:: See also

    - :func:`rolling_max`, unweighted rolling maximum.
    - :func:`rolling_quantile`, exact rolling quantile.
    - :func:`rheon.polars.stream.with_windows`, streaming evaluator.
    - `How a window operator weighs the rows near each row
      <https://github.com/rheon-dev/rheon/blob/main/docs/WINDOWS.md>`_.

    .. rubric:: Notes

    Matches Polars' ``rolling_min_by`` to the bit on finite values, with the
    same null and precision rules as :func:`rolling_max`.
    """
    return _extremum(
        "rolling_min",
        input,
        window_size=window_size,
        closed=closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        reverse=reverse,
        since=since,
        max_state_bytes=max_state_bytes,
    )


def rolling_quantile(
    input: str | pl.Expr,
    *,
    quantile: float,
    window_size: float | Duration,
    interpolation: Literal[
        "nearest", "higher", "lower", "midpoint", "linear", "equiprobable"
    ] = "nearest",
    closed: Literal["right", "left", "both", "none"] = "right",
    ties: Literal["instant", "prefix"] = "instant",
    min_samples: int = 1,
    partial: Literal["keep", "null", "drop"] | None = None,
    reverse: bool = False,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Compute the exact unweighted quantile of a column over each row's window.

    Use it when you need an exact rolling quantile matching Polars'
    ``rolling_quantile_by`` under any of its six ``interpolation`` rules over
    a bounded window. For a decayed constant-memory quantile without a window
    cap, use :func:`ewm_quantile`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr`` (no nested window operators).
    ``quantile``
        Quantile level in ``[0.0, 1.0]`` (0.5 is the median).
    ``window_size``
        Clock-time span of the window (positive finite number, duration, or
        row count without a clock). Required to bound state.
    ``interpolation``
        Order-statistic rule matching Polars: ``"nearest"`` (default),
        ``"higher"``, ``"lower"``, ``"midpoint"``, ``"linear"``, or
        ``"equiprobable"``.
    ``closed``, ``ties``, ``min_samples``, ``partial``, ``reverse``
        As in :func:`ewm_mean`.
    ``max_state_bytes``
        Per-group byte cap for the window queue and order tree (default 256
        KB; at most the run's ``max_total_bytes``).

    .. rubric:: Returns

    A ``pl.Expr`` evaluated as ``Float64`` by
    :func:`rheon.polars.stream.with_windows` or as a spec formula target.
    Emits null below ``min_samples``; on null inputs, emits the window as it
    stands.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid types for ``input``, ``quantile``, ``window_size``,
        ``min_samples``, ``reverse``, or ``max_state_bytes``.
    ``ValueError``, :class:`~rheon.RefusedValueError`
        ``window_size`` missing or non-positive/infinite, ``quantile``
        outside ``[0.0, 1.0]``, or invalid ``interpolation``, ``closed``,
        ``ties``, ``min_samples``, ``partial``, or ``max_state_bytes``.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0, 1, 2, 3, 4], "x": [1.0, 4.0, 2.0, 5.0, 3.0]})
        q = rp.ops.rolling_quantile("x", quantile=0.5, window_size=3, interpolation="linear")
        out = rp.stream.with_windows(rows, med=q, clock="t", gap_cap=10)
        print(out["med"].to_list())

    .. code-block:: text

        [1.0, 2.5, 2.0, 4.0, 3.0]

    .. rubric:: See also

    - :func:`ewm_quantile`, decayed constant-memory quantile.
    - :func:`rolling_rank`, exact rank of each row inside its window.
    - :func:`rolling_max` and :func:`rolling_min`, unweighted rolling extrema.

    .. rubric:: Notes

    Over the ``n`` sorted window values ``v[0] <= ... <= v[n-1]`` with
    ``h = (n - 1) * q``: ``"nearest"`` reads ``v[round(h)]`` (half up),
    ``"lower"`` reads ``v[floor(h)]``, ``"higher"`` reads ``v[ceil(h)]``,
    ``"midpoint"`` averages those two, ``"linear"`` interpolates linearly,
    and ``"equiprobable"`` reads ``v[max(ceil(n * q) - 1, 0)]``, matching
    Polars' ``rolling_quantile_by`` (2.0+) to the bit.
    """
    who = "rp.ops.rolling_quantile"
    if not isinstance(reverse, bool):
        raise TypeError(
            f"{who}: reverse must be True or False, but it is {reverse!r}. "
            "Pass reverse=True to read the rows after each row, or reverse=False."
        )
    return operator(
        "rrolling_quantile" if reverse else "rolling_quantile",
        input,
        window_size=window_size,
        quantile=quantile,
        interpolation=interpolation,
        closed=closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        max_state_bytes=max_state_bytes,
        who=f"{who}(reverse=True)" if reverse else None,
    )


def rolling_rank(
    input: str | pl.Expr,
    *,
    window_size: float | Duration,
    method: Literal["average", "min", "max", "dense"] = "average",
    closed: Literal["right", "left", "both"] | None = None,
    ties: Literal["instant", "prefix"] = "instant",
    min_samples: int = 1,
    partial: Literal["keep", "null", "drop"] | None = None,
    reverse: bool = False,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Compute the exact rank of each row's value inside its rolling window.

    Use it for time-series percentile ranks matching Polars'
    ``rolling_rank_by`` under its four deterministic tie methods
    (``"average"``, ``"min"``, ``"max"``, ``"dense"``). For cross-sectional
    ranks across groups at one stamp, use :func:`cross_rank`; for an exact
    quantile value, use :func:`rolling_quantile`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr`` (no nested window operators).
    ``window_size``
        Clock-time span of the window (positive finite number, duration, or
        row count without a clock). Required to bound state.
    ``method``
        Deterministic tie method: ``"average"`` (default), ``"min"``,
        ``"max"``, or ``"dense"`` (``"random"`` and ``"ordinal"`` are
        refused).
    ``closed``
        Endpoint inclusion; must include the row's own stamp (``"right"`` or
        ``"both"`` backward; ``"left"`` or ``"both"`` forward). ``None``
        (default) selects ``"right"`` backward and ``"left"`` forward.
    ``ties``, ``min_samples``, ``partial``, ``reverse``
        As in :func:`ewm_mean`.
    ``max_state_bytes``
        Per-group byte cap for the window queue and order tree (default 256
        KB; at most the run's ``max_total_bytes``).

    .. rubric:: Returns

    A ``pl.Expr`` evaluated as ``Float64`` by
    :func:`rheon.polars.stream.with_windows` or as a spec formula target.
    Null when the row's own input is null or the window holds fewer than
    ``min_samples`` valid values.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid types for ``input``, ``window_size``, ``min_samples``,
        ``reverse``, or ``max_state_bytes``.
    ``ValueError``, :class:`~rheon.RefusedValueError`
        ``window_size`` missing or non-positive/infinite, ``closed`` excludes
        the row's own stamp, ``method`` is invalid (including ``"ordinal"``
        or ``"random"``), or invalid ``ties``, ``min_samples``, ``partial``,
        or ``max_state_bytes``.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0, 1, 2, 3, 4], "x": [1.0, 3.0, 2.0, 2.0, 5.0]})
        rk = rp.ops.rolling_rank("x", window_size=3, method="average")
        out = rp.stream.with_windows(rows, rk=rk, clock="t", gap_cap=10)
        print(out["rk"].to_list())

    .. code-block:: text

        [1.0, 2.0, 2.0, 1.5, 3.0]

    .. rubric:: See also

    - :func:`rolling_quantile`, exact rolling quantile.
    - :func:`cross_rank`, cross-sectional rank across groups at one stamp.

    .. rubric:: Notes

    With ``l`` values below ``x``, ``e`` values equal to ``x`` (including
    itself), and ``d`` distinct values below ``x``: ``"average"`` is
    ``l + (e + 1) / 2``, ``"min"`` is ``l + 1``, ``"max"`` is ``l + e``, and
    ``"dense"`` is ``d + 1``, matching Polars' ``rolling_rank_by`` (2.0+) to
    the bit as ``Float64``.
    """
    who = "rp.ops.rolling_rank"
    if not isinstance(reverse, bool):
        raise TypeError(
            f"{who}: reverse must be True or False, but it is {reverse!r}. "
            "Pass reverse=True to read the rows after each row, or reverse=False."
        )
    resolved_closed = ("left" if reverse else "right") if closed is None else closed
    return operator(
        "rrolling_rank" if reverse else "rolling_rank",
        input,
        window_size=window_size,
        method=method,
        closed=resolved_closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        max_state_bytes=max_state_bytes,
        who=f"{who}(reverse=True)" if reverse else None,
    )


#: The names the reversed operators had, which refuse the call naming the
#: ``reverse=True`` form that replaced them.
rewm_mean = renamed_function("rp.ops.rewm_mean", "rp.ops.ewm_mean(..., reverse=True)")
rewm_sum = renamed_function("rp.ops.rewm_sum", "rp.ops.ewm_sum(..., reverse=True)")
rewm_rate = renamed_function("rp.ops.rewm_rate", "rp.ops.ewm_rate(..., reverse=True)")


def ewm_var(
    input: str | pl.Expr,
    *,
    half_life: float | Duration,
    window_size: float | Duration | None = None,
    closed: Literal["right", "left", "both", "none"] = "right",
    ties: Literal["instant", "prefix"] = "instant",
    min_samples: int = 1,
    partial: Literal["keep", "null", "drop"] | None = None,
    bias: bool = False,
) -> pl.Expr:
    """Compute the exponentially weighted variance of a column over each row's window.

    Use it for trailing variance about :func:`ewm_mean` measured on the
    stream's clock. For its square root, use :func:`ewm_std`; for an
    outlier-resistant spread, use :func:`ewm_quantile`; for higher-order or
    cross moments, use :func:`ewm_moments`.

    .. rubric:: Parameters

    ``input``, ``half_life``, ``window_size``, ``closed``, ``ties``, ``min_samples``, ``partial``
        As in :func:`ewm_mean` (backward only; ``half_life=float("inf")``
        requires ``window_size``).
    ``bias``
        ``False`` (default) applies the unequal-weight Bessel correction
        ``V1² / (V1² - V2)``, matching Polars' ``ewm_var``; ``True`` omits
        the correction.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` or as
    a spec formula target. Emits null below ``min_samples``, on cut windows
    under ``partial="null"``, after resets, and when one row carries all the
    weight under ``bias=False`` (``0.0`` under ``bias=True``).

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`, ``ValueError``
        As in :func:`ewm_mean`, plus non-boolean ``bias``.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
        v = rp.ops.ewm_var("x", half_life=1.0)
        out = rp.stream.with_windows(rows, v=v, clock="t", gap_cap=10)
        polars = rows.select(pl.col("x").ewm_var(half_life=1.0, adjust=False))   # 1 a row
        print(out["v"].round(4).to_list(), polars["x"].round(4).to_list())   # the same as Polars'

    .. code-block:: text

        [None, 0.5, 1.1, 1.6905, 2.1588] [None, 0.5, 1.1, 1.6905, 2.1588]

    .. rubric:: See also

    - :func:`ewm_std`, square root of this variance.
    - :func:`ewm_mean`, mean about which variance is taken.
    - :func:`ewm_moments`, higher-order and lagged moments.
    - `Scale a feature by its spread
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/scale-a-feature-by-its-spread.md>`_.

    .. rubric:: Notes

    Computes ``sum m_i (x_i - mu)² / V1`` with held-interval weights ``m_i``
    from :func:`ewm_mean` (multiplied by ``V1² / (V1² - V2)`` when
    ``bias=False``). On a unit-step clock without nulls, matches Polars'
    ``ewm_var(half_life=..., adjust=False, bias=...)`` (Polars 1.44+); with
    nulls, follows :func:`ewm_mean` by holding the prior value across null
    steps.
    """
    return operator(
        "ewm_var",
        input,
        half_life=half_life,
        window_size=window_size,
        closed=closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        bias=bias,
    )


def ewm_std(
    input: str | pl.Expr,
    *,
    half_life: float | Duration,
    window_size: float | Duration | None = None,
    closed: Literal["right", "left", "both", "none"] = "right",
    ties: Literal["instant", "prefix"] = "instant",
    min_samples: int = 1,
    partial: Literal["keep", "null", "drop"] | None = None,
    bias: bool = False,
) -> pl.Expr:
    """Compute the exponentially weighted standard deviation over each row's window.

    Use it to standardize features in units of their trailing spread:
    ``(x - ewm_mean(x, closed="left")) / ewm_std(x, closed="left")``. For the
    variance itself, use :func:`ewm_var`; for an outlier-resistant MAD scale,
    use :func:`ewm_quantile`.

    .. rubric:: Parameters

    ``input``, ``half_life``, ``window_size``, ``closed``
        As in :func:`ewm_var`.
    ``ties``, ``min_samples``, ``partial``, ``bias``
        As in :func:`ewm_var`.

    .. rubric:: Returns

    A ``pl.Expr`` equal to the square root of :func:`ewm_var`, null wherever
    :func:`ewm_var` is null.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`, ``ValueError``
        As in :func:`ewm_var`.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
        z = (pl.col("x") - rp.ops.ewm_mean("x", half_life=1.0, closed="left")) / rp.ops.ewm_std(
            "x", half_life=1.0, closed="left"
        )
        sd = rp.ops.ewm_std("x", half_life=1.0)
        out = rp.stream.with_windows(rows, sd=sd, z=z, clock="t", gap_cap=10.0)
        polars = rows.select(pl.col("x").ewm_std(half_life=1.0, adjust=False))   # 1 a row
        print(out["sd"].round(4).to_list(), polars["x"].round(4).to_list())   # the same as Polars'
        print(out["z"].round(4).to_list())   # x in units of the spread of the rows before it

    .. code-block:: text

        [None, 0.7071, 1.0488, 1.3002, 1.4693] [None, 0.7071, 1.0488, 1.3002, 1.4693]
        [None, None, 2.1213, 1.6686, 1.4421]

    .. rubric:: See also

    - :func:`ewm_var`, variance whose square root this returns.
    - :func:`ewm_mean`, mean about which spread is computed.
    - `Scale a feature by its spread
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/scale-a-feature-by-its-spread.md>`_.

    .. rubric:: Notes

    Square root of :func:`ewm_var`, matching Polars'
    ``ewm_std(half_life=..., adjust=False, bias=...)`` on a unit-step clock
    without nulls (Polars 1.44+).
    """
    return operator(
        "ewm_std",
        input,
        half_life=half_life,
        window_size=window_size,
        closed=closed,
        ties=ties,
        min_samples=min_samples,
        partial=partial,
        bias=bias,
    )


def ewm_moments(
    legs: Mapping[str | tuple[str, float | Duration], int],
    *,
    half_life: float | Duration,
    kind: Literal["central", "raw", "standardized", "cumulant"] = "central",
    bias: bool | None = None,
    window_size: float | Duration | None = None,
    lag_tolerance: float | Duration | None = None,
    partial: Literal["keep", "null", "drop"] | None = None,
    ties: Literal["instant", "prefix"] = "instant",
) -> pl.Expr:
    """Compute one exponentially weighted moment or cumulant term over each row's window.

    Use it for trailing skewness (``{"x": 3}``), kurtosis (``{"x": 4}``),
    cumulants, co-moments (``{"x": 2, "y": 1}``), or lagged
    autocovariances/autocorrelations (``{"x": 1, "x@1": 1}``). For plain
    variance alone, use :func:`ewm_var`; to emit many moment terms inside a
    model bank with savable state, use :func:`rheon.spec.ewm_moments`.

    .. rubric:: Parameters

    ``legs``
        Mapping from each leg to its positive integer power (order equals the
        sum of powers). A leg is a column name, ``"col@lag"`` (with lag in
        clock units, duration text such as ``"x@5m"``, or rows without a
        clock), or a ``(column, lag)`` tuple for column names containing ``@``.
    ``half_life``
        Decay half-life in clock units (as in :func:`ewm_var`).
        ``float("inf")`` requires ``window_size``.
    ``kind``
        ``"central"`` (default, about weighted means), ``"raw"`` (about zero),
        ``"standardized"`` (divided by each leg's standard deviation to its
        power), or ``"cumulant"`` (single leg only).
    ``bias``
        ``True`` for plug-in weighted moments, ``False`` for Rimoldini (2014)
        unbiased reliability-weight moments (orders 2–4), or ``None``
        (default: unbiased for order-2 central/cumulant variance, plug-in
        otherwise, matching Polars).
    ``window_size``
        Optional hard clock-time span ``(tau_t - window_size, tau_t]``.
    ``lag_tolerance``
        Maximum distance before ``t - k`` accepted when matching a lag ``k``
        (defaults to ``k`` itself).
    ``partial``
        Handling of cut windows: ``"keep"`` (default), ``"null"``, or
        ``"drop"``. Requires ``window_size``.
    ``ties``
        Same-stamp handling: ``"instant"`` (default) or ``"prefix"``.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` under
    ``closed="right"``. Null before data or lagged pairs arrive, when a
    standardized leg has zero spread, when an unbiased denominator vanishes,
    on cut windows under ``partial="null"``, or after resets.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid types for ``legs``, powers, ``half_life``, ``bias``, or spans.
    ``ValueError``
        Non-positive power, negative lag, duplicate leg, unknown ``kind``,
        multi-leg cumulant, order-1 standardized moment, ``bias=False`` above
        order 4 outside ``"raw"``, ``half_life=inf`` or ``partial`` without
        ``window_size``, or invalid spans.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0, 4.0], "x": [1.0, 2.0, 4.0, 3.0, 7.0]})
        out = rp.stream.with_windows(
            rows,
            m2=rp.ops.ewm_moments({"x": 2}, half_life=1.0, bias=True),
            v=rp.ops.ewm_var("x", half_life=1.0, bias=True),
            ac1=rp.ops.ewm_moments({"x": 1, "x@1": 1}, half_life=2.0, kind="standardized"),
            clock="t",
            gap_cap=10.0,
        )
        for row in out.select(pl.all().exclude("t", "x").round(4)).rows():
            print(row)   # m2 is ewm_var's; ac1 a correlation of the lagged pairs

    .. code-block:: text

        (0.0, 0.0, None)
        (0.25, 0.25, None)
        (1.6875, 1.6875, 1.0)
        (0.8594, 0.8594, 0.1767)
        (4.6836, 4.6836, 0.201)

    .. rubric:: See also

    - :func:`ewm_var`, faster single-column variance with identical weights.
    - :func:`rheon.spec.ewm_moments`, bank model emitting multiple terms with
      savable state.
    - :func:`rheon.polars.stream.with_windows`, streaming evaluator.

    .. rubric:: Notes

    Uses held-interval weights ``m_i`` as in :func:`ewm_mean` and Pébay et
    al. (2016) centered one-pass merging so high-offset columns preserve
    fourth-moment precision and hard windows expire rows without subtraction.
    Rows at repeated stamps carry zero interval weight and are skipped.
    Lags pair each row at ``t`` with the latest learned row at or before
    ``t - k`` within ``lag_tolerance`` (matching backward ``join_asof``) and
    center pairs on their own weighted means. Unbiased weighted forms follow
    Rimoldini (2014).
    """
    return moments_operator(
        legs,
        half_life=half_life,
        kind=kind,
        bias=bias,
        window_size=window_size,
        lag_tolerance=lag_tolerance,
        partial=partial,
        ties=ties,
    )


def increment(input: str | pl.Expr) -> pl.Expr:
    """Compute the difference from the previous valid value within group and session.

    Use it to turn a running total (such as cumulative volume) into per-row
    increments before feeding :func:`ewm_sum` or :func:`ewm_rate`. For a
    difference that also emits null on the row immediately after a null, use
    Polars' ``diff()``.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr`` (no nested window operators).

    .. rubric:: Returns

    A ``pl.Expr`` of ``x_i - x_{i-1}`` (``Float64``, or seconds on temporal
    inputs) evaluated by :func:`rheon.polars.stream.with_windows` or as input
    to another window operator. Null on the first row of each group and
    session, on null inputs, and after a clock reset. It carries across a gap
    past ``gap_cap``, but starts over, null again, at a group's first row
    after the group closes under ``group_close``.

    .. rubric:: Raises

    ``TypeError``
        ``input`` is neither a column name nor a ``pl.Expr``.
    ``ValueError``
        ``input`` holds a window operator, is non-element-wise, or references
        an internal ``@po:`` column.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0], "x": [1.0, None, 3.0, 4.0]})
        out = rp.stream.with_windows(rows, d=rp.ops.increment("x"), clock="t", gap_cap=10.0)
        print(out["d"].to_list())   # the null row is skipped: 3 steps from 1, the last value

    .. code-block:: text

        [None, None, 2.0, 1.0]

    .. rubric:: See also

    - :func:`ewm_sum` and :func:`ewm_rate`, operators commonly fed increments.
    - :func:`tick_sign`, sign of the increment carrying across zero steps.
    - :func:`rheon.polars.stream.with_windows`, streaming evaluator.

    .. rubric:: Notes

    Null inputs emit null without overwriting the remembered last value, so
    ``[1, null, 3]`` yields ``[null, null, 2]``. Integer inputs subtract in
    exact integer arithmetic before casting to ``Float64``, preserving unit
    steps past ``2**53``. Pass increments directly into :func:`ewm_sum` or
    :func:`ewm_rate` rather than differencing decayed running totals to avoid
    catastrophic cancellation.
    """
    return operator("increment", input)


def tick_sign(input: str | pl.Expr) -> pl.Expr:
    """Classify trade direction by the tick rule, carrying the last nonzero sign.

    Use it to sign trades as buys (+1) or sells (-1) when a feed carries no
    trade side, then multiply by volume for signed order flow in
    :func:`ewm_sum` or imbalance bars in :func:`rheon.polars.stream.bars`.
    For the raw price step itself, use :func:`increment`.

    .. rubric:: Parameters

    ``input``
        Price column name or element-wise ``pl.Expr`` (no nested window
        operators, :func:`increment`, or :func:`tick_sign`).

    .. rubric:: Returns

    A ``pl.Expr`` evaluated as ``Float64`` (+1.0, -1.0, or null) by
    :func:`rheon.polars.stream.with_windows` or as input to another window
    operator. Null until the first nonzero price move in each group/session
    (and after clock resets), and null on rows with null input. The sign
    carries across a gap past ``gap_cap``, but starts over at a group's
    first row after the group closes under ``group_close``.

    .. rubric:: Raises

    ``TypeError``
        ``input`` is neither a column name nor a ``pl.Expr``.
    ``ValueError``
        ``input`` holds a window operator, is non-element-wise, or references
        an internal ``@po:`` column.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                             "p": [10.0, 10.0, 10.5, 10.5, 10.25, 10.25]})
        out = rp.stream.with_windows(rows, s=rp.ops.tick_sign("p"), clock="t", gap_cap=10.0)
        print(out["s"].to_list())   # no sign until the price first moves

    .. code-block:: text

        [None, None, 1.0, 1.0, -1.0, -1.0]

    .. rubric:: See also

    - :func:`increment`, raw step whose sign this classifies.
    - :func:`rheon.polars.stream.bars`, imbalance bars using signed volume.

    .. rubric:: Notes

    Implements the Lee-Ready (1991) tick test in constant state (last price
    and last sign per group): positive steps emit ``+1.0``, negative steps
    emit ``-1.0``, and zero steps carry the last nonzero sign. Matches
    ``pl.when(d != 0).then(d.sign()).forward_fill()`` (with
    ``d = pl.col("p").diff()``) to the bit on non-null frames; call
    ``.fill_null(1.0)`` to match Lee-Ready's +1 convention on the initial
    flat stretch.
    """
    return operator("tick_sign", input)


def cross_mean(
    input: str | pl.Expr,
    *,
    weight: str | pl.Expr | None = None,
    closed: Literal["right", "left"] = "right",
    neighbors: str | None = None,
    carry: bool = False,
    max_age: float | Duration | None = None,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Compute the cross-sectional mean across groups at each clock stamp.

    Use it to compute a cross-sectional level (such as the average return
    across symbols at each timestamp) broadcast back to every row. For
    cross-sectional dispersion, use :func:`cross_std`; for a robust median or
    quantile, use :func:`cross_quantile`; for a single leader's value, use
    :func:`cross_ref`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr`` (including :func:`increment`;
        no nested window or cross operators).
    ``weight``
        Optional non-negative weight column name or element-wise ``pl.Expr``
        (defaults to weight 1 per row; null, non-finite, or non-positive
        weights contribute nothing).
    ``closed``
        ``"right"`` (default) pools all rows at the current stamp (waiting
        until the stamp closes, matching ``pl.col(input).mean().over(clock)``);
        ``"left"`` reads the previous stamp so the result emits immediately.
    ``neighbors``
        Optional list-column name specifying per-row neighbor group keys to
        average instead of all groups (requires ``group`` on the call; each
        key counts once, and the row's own group is included only if listed).
        Not with ``carry``.
    ``carry``
        ``False`` (default) reads the rows at the stamp alone. ``True`` reads
        each group's latest row at or before the stamp (``"right"``) or
        before it (``"left"``), as an as-of join gives it: a group with no
        row at the stamp still counts with its last row's value. A group
        whose latest row has no value or no weight above 0 counts with
        nothing, where ``forward_fill`` on the values would fill it, so a
        value is never carried past a row of its group that says it is
        unknown. Every value leaves at a break of the stream's clock (a step
        past ``gap_cap`` or a reset), and a value older than ``gap_cap`` at
        the stamp leaves, as its group's own windows would start over. A
        session is a group's own: a group's new session replaces that
        group's value alone. Needs ``group`` on the call: without it every
        row is one group, so the cross-section never holds two values.
    ``max_age``
        With ``carry=True``, the age at which a carried value leaves, in
        clock units or as a duration such as ``"5m"``: a value of age
        ``max_age`` or more at the stamp counts with nothing. Default
        ``None`` keeps a value until it is older than ``gap_cap``.
    ``max_state_bytes``
        Byte cap for buffered stamp state (default 262,144; at most the run's
        ``max_total_bytes``). Under ``"right"``, warns once via
        :class:`~rheon.RheonWarning` past half the cap and refuses rows past
        the cap. With ``carry=True`` the state also holds about 104 bytes per
        group carried (152 for a rank, a quantile, a minimum or a maximum,
        whose values sit in an order tree), and up to about 2 KB of exact
        sums for a mean or a standard deviation, under either ``closed``:
        the default cap carries about 2,500 groups (1,700 ordered).

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` under
    a ``clock``. Null when fewer than two positive-weight valid rows exist at
    the stamp read (with ``carry=True``, fewer than two groups carry a
    value), or under ``"left"`` on the first stamp (and first stamp after a
    clock break).

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid types for ``input``, ``weight``, or ``max_state_bytes``.
    ``ValueError``
        Invalid ``closed``, nested operator in ``input`` / ``weight``,
        ``max_state_bytes < 1``, ``carry=True`` with ``neighbors``, or
        ``max_age`` without ``carry=True``.

    .. rubric:: Examples

    Each symbol's return less the mean return of every symbol at the same
    timestamp:

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        df = pl.DataFrame(
            {
                "t": [1, 1, 1, 2, 2, 2],
                "symbol": ["a", "b", "c", "a", "b", "c"],
                "r": [0.01, 0.03, -0.01, 0.02, 0.00, 0.01],
            }
        )
        out = rp.stream.with_windows(
            df,
            resid=pl.col("r") - rp.ops.cross_mean("r"),
            clock="t",
            gap_cap=10,
            group="symbol",
        )
        print(out["resid"].round(4).to_list())

    .. code-block:: text

        [0.0, 0.02, -0.02, 0.01, -0.01, 0.0]

    .. rubric:: See also

    - :func:`cross_std`, cross-sectional standard deviation at each stamp.
    - :func:`cross_quantile` and :func:`cross_rank`, cross-sectional quantile
      and rank.
    - :func:`cross_ref`, broadcast a single reference row at each stamp.

    .. rubric:: Notes

    Rows arrive in global clock order across groups, and stamp results are
    chunk-invariant. Computes ``sum w_i x_i / sum w_i`` via Welford
    accumulation, verified against ``pl.col(input).mean().over(clock)``.
    With ``carry=True`` the sums ``sum w_i`` and ``sum w_i x_i`` are held
    exactly (each product a whole integer product of the mantissas,
    accumulated without rounding), so a value that leaves takes away
    exactly what it added, however many groups come and go; the mean is
    their ratio, rounded once. It is checked against each group's latest
    row as Polars' as-of join gives it, and against exact rational
    arithmetic.
    Because cross-sections read every group at one stamp, streams sharded by
    group must be merged by clock first.
    """
    return operator(
        "cross_mean",
        input,
        closed=closed,
        weight=weight,
        neighbors=neighbors,
        carry=carry,
        max_age=max_age,
        max_state_bytes=max_state_bytes,
    )


def cross_std(
    input: str | pl.Expr,
    *,
    weight: str | pl.Expr | None = None,
    closed: Literal["right", "left"] = "right",
    bias: bool = False,
    neighbors: str | None = None,
    carry: bool = False,
    max_age: float | Duration | None = None,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Compute the cross-sectional standard deviation across groups at each clock stamp.

    Use it with :func:`cross_mean` to form cross-sectional z-scores across
    groups at each timestamp. For an outlier-resistant cross-sectional level,
    use :func:`cross_quantile`.

    .. rubric:: Parameters

    ``input``, ``weight``, ``closed``
        As in :func:`cross_mean`.
    ``bias``
        ``False`` (default) applies the unequal-weight Bessel correction
        ``V1² / (V1² - V2)`` (matching Polars' ``std(ddof=1)`` at equal
        weights); ``True`` omits the correction.
    ``neighbors``, ``carry``, ``max_age``, ``max_state_bytes``
        As in :func:`cross_mean`.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` under
    a ``clock``, with the same null semantics as :func:`cross_mean`.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`, ``ValueError``
        As in :func:`cross_mean`, plus non-boolean ``bias``.

    .. rubric:: Examples

    Each symbol's return in units of the spread of every symbol's return at
    the same timestamp:

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        df = pl.DataFrame(
            {
                "t": [1, 1, 1, 2, 2, 2],
                "symbol": ["a", "b", "c", "a", "b", "c"],
                "r": [0.01, 0.03, -0.01, 0.02, 0.00, 0.01],
            }
        )
        out = rp.stream.with_windows(
            df,
            z=(pl.col("r") - rp.ops.cross_mean("r")) / rp.ops.cross_std("r"),
            clock="t",
            gap_cap=10,
            group="symbol",
        )
        print(out["z"].round(3).to_list())

    .. code-block:: text

        [0.0, 1.0, -1.0, 1.0, -1.0, 0.0]

    .. rubric:: See also

    - :func:`cross_mean`, cross-sectional mean at each stamp.
    - :func:`cross_quantile` and :func:`cross_rank`, order-based
      cross-sectional operators.

    .. rubric:: Notes

    Computes ``sqrt((sum w_i (x_i - m)² / V1) * V1² / (V1² - V2))`` when
    ``bias=False`` (omitting the second factor when ``bias=True``), matching
    ``pl.col(input).std().over(clock)`` at equal weights. With
    ``carry=True`` the sums ``V1``, ``sum w_i x_i``, ``sum w_i x_i²`` and
    ``V2`` are held exactly, and the variance
    ``(V1 sum w_i x_i² - (sum w_i x_i)²) / (V1² - V2)`` is formed from them
    exactly and rounded once, so it is never negative and does not lose
    digits to cancellation however far the values sit from 0.
    """
    return operator(
        "cross_std",
        input,
        closed=closed,
        bias=bias,
        weight=weight,
        neighbors=neighbors,
        carry=carry,
        max_age=max_age,
        max_state_bytes=max_state_bytes,
    )


def cross_rank(
    input: str | pl.Expr,
    *,
    method: Literal["average", "min", "max", "dense", "ordinal"] = "average",
    descending: bool = False,
    closed: Literal["right", "left"] = "right",
    neighbors: str | None = None,
    carry: bool = False,
    max_age: float | Duration | None = None,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Compute each row's cross-sectional rank across groups at its clock stamp.

    Use it to rank symbols or entities against one another at each timestamp
    (1 is smallest unless ``descending=True``). For time-series rank within a
    group's own rolling window, use :func:`rolling_rank`; for a
    cross-sectional quantile value, use :func:`cross_quantile`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr``, as in :func:`cross_mean`.
    ``method``
        Tie-breaking rule matching Polars' ``rank``: ``"average"`` (default),
        ``"min"``, ``"max"``, ``"dense"``, or ``"ordinal"``.
    ``descending``
        If ``True``, rank the largest value 1 (default ``False``).
    ``closed``
        ``"right"`` (default) ranks within the row's own stamp (matching
        ``pl.col(input).rank(method, descending=descending).over(clock)``);
        ``"left"`` ranks the row in its group's place in the previous stamp:
        among the other groups' values there and the row, so ranks run from
        1 to the groups, and null where no other group has a value there.
        Ranked beside its group's earlier value instead, a group holding 1
        among groups holding 2 and 3 would rank 1.5 while its value held
        still and 2 once it rose a little: a time-series term inside a
        cross-sectional rank. Without a ``group`` there is no place to take,
        and the row is ranked as if appended to the previous stamp.
    ``neighbors``, ``max_state_bytes``
        As in :func:`cross_mean` (ranks store 16 bytes per row of the open
        stamp, or under ``"left"`` 16 bytes per distinct prior-stamp value,
        and with a ``group`` 8 bytes more per row of the open stamp and 16
        per prior-stamp row, kept by group).
    ``carry``, ``max_age``
        As in :func:`cross_mean`. Under ``"right"`` the row is ranked among
        the groups' latest values, its own among them; under ``"left"`` it is
        ranked among the values carried to the stamp before with its own
        group's earlier value replaced by the row, as a later row takes its
        group's place everywhere in a carried cross-section. Null where no
        other group carries a value. Not with ``method="ordinal"``: a
        carried cross-section keeps each group's value, not the order its
        tied values came in.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` under
    a ``clock``. Null when the row's input is null or the cross-section holds
    fewer than two valid rows.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        As in :func:`cross_mean`, or non-boolean ``descending``.
    ``ValueError``
        As in :func:`cross_mean`, or invalid ``method``, or
        ``method="ordinal"`` with ``carry=True``.

    .. rubric:: Examples

    Each symbol's rank by return among every symbol at the same timestamp:

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        df = pl.DataFrame(
            {
                "t": [1, 1, 1, 2, 2, 2],
                "symbol": ["a", "b", "c", "a", "b", "c"],
                "r": [0.01, 0.03, 0.01, 0.02, 0.00, 0.01],
            }
        )
        out = rp.stream.with_windows(
            df, rank=rp.ops.cross_rank("r"), clock="t", gap_cap=10, group="symbol"
        )
        print(out["rank"].to_list())

    .. code-block:: text

        [1.5, 3.0, 1.5, 3.0, 1.0, 2.0]

    .. rubric:: See also

    - :func:`rolling_rank`, exact rank within a single group's time window.
    - :func:`cross_quantile`, cross-sectional quantile value at each stamp.

    .. rubric:: Notes

    With ``l`` values ahead of the row's value, ``e`` tied rows (including
    itself), and 0-based tie position ``p``: ``"average"`` is
    ``l + (e + 1) / 2``, ``"min"`` is ``l + 1``, ``"max"`` is ``l + e``,
    ``"dense"`` is ``distinct_before + 1``, and ``"ordinal"`` is
    ``l + p + 1``. Verified against Polars' ``rank().over(clock)`` and
    SciPy's ``rankdata``.
    """
    return operator(
        "cross_rank",
        input,
        closed=closed,
        method=method,
        descending=descending,
        neighbors=neighbors,
        carry=carry,
        max_age=max_age,
        max_state_bytes=max_state_bytes,
    )


def cross_quantile(
    input: str | pl.Expr,
    quantile: float,
    *,
    interpolation: Literal["nearest", "higher", "lower", "midpoint", "linear", "equiprobable"]
    | None = None,
    weight: str | pl.Expr | None = None,
    closed: Literal["right", "left"] = "right",
    neighbors: str | None = None,
    carry: bool = False,
    max_age: float | Duration | None = None,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Compute a cross-sectional quantile across groups at each clock stamp.

    Use it for an outlier-resistant cross-sectional level (such as the median
    return across symbols at each timestamp) broadcast back to every row. For
    the cross-sectional mean, use :func:`cross_mean`; for ranks, use
    :func:`cross_rank`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr``, as in :func:`cross_mean`.
    ``quantile``
        Quantile level in ``[0.0, 1.0]`` (0.5 is the median).
    ``interpolation``
        Order-statistic rule matching Polars: ``"nearest"``, ``"higher"``,
        ``"lower"``, ``"midpoint"``, ``"linear"``, or ``"equiprobable"``.
        ``None`` (default) uses ``"nearest"`` when unweighted and
        ``"equiprobable"`` (the only weighted rule) when ``weight`` is set.
    ``weight``, ``closed``, ``neighbors``, ``max_state_bytes``
        As in :func:`cross_mean` (retains 16 bytes per row of the open stamp
        under either ``closed``).
    ``carry``, ``max_age``
        As in :func:`cross_mean`, without ``weight``: the quantile of the
        groups' latest values.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` under
    a ``clock``, with the same null semantics as :func:`cross_mean`.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        As in :func:`cross_mean`, or non-numeric ``quantile``.
    ``ValueError``
        As in :func:`cross_mean`, ``quantile`` outside ``[0, 1]``, invalid
        ``interpolation``, or ``interpolation != "equiprobable"`` with
        ``weight``.

    .. rubric:: Examples

    Each symbol's return less the median return of every symbol at the same
    timestamp:

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        df = pl.DataFrame(
            {
                "t": [1, 1, 1, 2, 2, 2],
                "symbol": ["a", "b", "c", "a", "b", "c"],
                "r": [0.01, 0.03, -0.01, 0.02, 0.00, 0.50],
            }
        )
        out = rp.stream.with_windows(
            df,
            resid=pl.col("r") - rp.ops.cross_quantile("r", 0.5),
            clock="t",
            gap_cap=10,
            group="symbol",
        )
        print(out["resid"].round(4).to_list())

    .. code-block:: text

        [0.0, 0.02, -0.02, 0.0, -0.02, 0.48]

    .. rubric:: See also

    - :func:`cross_mean` and :func:`cross_std`, cross-sectional mean and
      standard deviation.
    - :func:`cross_rank`, cross-sectional rank.
    - :func:`rolling_quantile`, quantile within one group's time window.

    .. rubric:: Notes

    Unweighted interpolation rules match Polars'
    ``pl.col(input).quantile(quantile, interpolation).over(clock)``; weighted
    ``"equiprobable"`` matches NumPy's
    ``quantile(method="inverted_cdf", weights=...)``.
    """
    return operator(
        "cross_quantile",
        input,
        closed=closed,
        quantile=quantile,
        interpolation=interpolation,
        weight=weight,
        neighbors=neighbors,
        carry=carry,
        max_age=max_age,
        max_state_bytes=max_state_bytes,
    )


def cross_min(
    input: str | pl.Expr,
    *,
    closed: Literal["right", "left"] = "right",
    neighbors: str | None = None,
    carry: bool = False,
    max_age: float | Duration | None = None,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Compute the cross-sectional minimum across groups at each clock stamp.

    Use it for the lowest value across symbols or entities at each
    timestamp, such as the best of several quotes, broadcast back to every
    row; with ``carry=True``, the lowest of every group's latest value. For
    the greatest value, use :func:`cross_max`; for any other level, use
    :func:`cross_quantile`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr``, as in :func:`cross_mean`.
    ``closed``, ``neighbors``, ``carry``, ``max_age``, ``max_state_bytes``
        As in :func:`cross_mean`. A minimum takes no ``weight``: a weight
        above 0 does not move the least value.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` under
    a ``clock``, with the same null semantics as :func:`cross_mean`: null
    below two values, as every cross-sectional statistic is. ``-0.0`` is
    below ``0.0``, as in Polars' ``min``.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`, ``ValueError``
        As in :func:`cross_mean`.

    .. rubric:: Examples

    The lowest return at each timestamp, and the lowest of every symbol's
    latest return: ``c`` has no row at ``t = 2``, and its ``-0.01`` still
    counts there with ``carry=True``:

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        df = pl.DataFrame(
            {
                "t": [1, 1, 1, 2, 2],
                "symbol": ["a", "b", "c", "a", "b"],
                "r": [0.01, 0.03, -0.01, 0.02, 0.00],
            }
        )
        out = rp.stream.with_windows(
            df,
            low=rp.ops.cross_min("r"),
            low_carried=rp.ops.cross_min("r", carry=True),
            clock="t",
            gap_cap=10,
            group="symbol",
        )
        print(out["low"].to_list())
        print(out["low_carried"].to_list())

    .. code-block:: text

        [-0.01, -0.01, -0.01, 0.0, 0.0]
        [-0.01, -0.01, -0.01, -0.01, -0.01]

    .. rubric:: See also

    - :func:`cross_max`, the greatest value at each stamp.
    - :func:`cross_quantile`, any other level of the cross-section.
    - :func:`rolling_min`, a group's own least value over a window.

    .. rubric:: Notes

    Matches ``pl.col(input).min().over(clock)`` at two or more values. With
    ``carry=True`` the values sit in an order tree, so a stamp reads its
    minimum in time logarithmic in the groups carried, and a value that
    leaves costs the same.
    """
    return operator(
        "cross_min",
        input,
        closed=closed,
        neighbors=neighbors,
        carry=carry,
        max_age=max_age,
        max_state_bytes=max_state_bytes,
    )


def cross_max(
    input: str | pl.Expr,
    *,
    closed: Literal["right", "left"] = "right",
    neighbors: str | None = None,
    carry: bool = False,
    max_age: float | Duration | None = None,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Compute the cross-sectional maximum across groups at each clock stamp.

    Use it for the highest value across symbols or entities at each
    timestamp, broadcast back to every row; with ``carry=True``, the highest
    of every group's latest value. For the least value, use
    :func:`cross_min`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr``, as in :func:`cross_mean`.
    ``closed``, ``neighbors``, ``carry``, ``max_age``, ``max_state_bytes``
        As in :func:`cross_min`.

    .. rubric:: Returns

    A ``pl.Expr``, as in :func:`cross_min`. ``0.0`` is above ``-0.0``, as
    in Polars' ``max``.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`, ``ValueError``
        As in :func:`cross_mean`.

    .. rubric:: Examples

    The highest of every symbol's latest return, a value leaving once it is
    2 clock units old:

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        df = pl.DataFrame(
            {
                "t": [1, 1, 1, 2, 3, 3],
                "symbol": ["a", "b", "c", "a", "a", "b"],
                "r": [0.01, 0.03, -0.01, 0.02, 0.00, 0.01],
            }
        )
        out = rp.stream.with_windows(
            df,
            high=rp.ops.cross_max("r", carry=True, max_age=2),
            clock="t",
            gap_cap=10,
            group="symbol",
        )
        print(out["high"].to_list())

    .. code-block:: text

        [0.03, 0.03, 0.03, 0.03, 0.01, 0.01]

    .. rubric:: See also

    - :func:`cross_min`, the least value at each stamp.
    - :func:`rolling_max`, a group's own greatest value over a window.

    .. rubric:: Notes

    Matches ``pl.col(input).max().over(clock)`` at two or more values.
    """
    return operator(
        "cross_max",
        input,
        closed=closed,
        neighbors=neighbors,
        carry=carry,
        max_age=max_age,
        max_state_bytes=max_state_bytes,
    )


def cross_ref(
    input: str | pl.Expr,
    where: pl.Expr,
    *,
    closed: Literal["right", "left"] = "right",
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Broadcast one reference row's value to every group at each clock stamp.

    Use it to read a benchmark or leader column (such as an index return) on
    every symbol's row at the same timestamp without an offline join. For an
    aggregate across all groups, use :func:`cross_mean` or
    :func:`cross_quantile`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr``, as in :func:`cross_mean`.
    ``where``
        Element-wise boolean (or nonzero numeric) ``pl.Expr`` selecting the
        single reference row at each stamp (such as
        ``pl.col("symbol") == "SPY"``).
    ``closed``
        ``"right"`` (default) broadcasts the current stamp's reference row
        once the stamp closes; ``"left"`` broadcasts the latest valid
        reference row from an earlier stamp immediately.
    ``max_state_bytes``
        Byte cap for buffered stamp state, as in :func:`cross_mean`.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows` under
    a ``clock``. Null where the stamp read has no valid reference row.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        As in :func:`cross_mean`, or missing/invalid ``where``.
    ``ValueError``
        As in :func:`cross_mean`; at runtime, raises if ``where`` matches
        more than one row at the same stamp.

    .. rubric:: Examples

    Each symbol's return less the index's return at the same timestamp:

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        df = pl.DataFrame(
            {
                "t": [1, 1, 1, 2, 2, 2],
                "symbol": ["a", "idx", "b", "idx", "a", "b"],
                "r": [0.01, 0.02, -0.01, 0.01, 0.03, 0.00],
            }
        )
        out = rp.stream.with_windows(
            df,
            excess=pl.col("r") - rp.ops.cross_ref("r", where=pl.col("symbol") == "idx"),
            clock="t",
            gap_cap=10,
            group="symbol",
        )
        print(out["excess"].round(4).to_list())

    .. code-block:: text

        [-0.01, 0.0, -0.03, 0.0, 0.02, -0.01]

    .. rubric:: See also

    - :func:`cross_mean`, cross-sectional mean across all groups.
    - :func:`cross_quantile` and :func:`cross_rank`, cross-sectional quantile
      and rank.

    .. rubric:: Notes

    Under ``"right"``, matches a left join on ``clock`` with the filtered
    reference rows; under ``"left"``, matches a strict backward ``join_asof``
    on valid reference rows. A clock break clears the previous stamp's
    reference value.
    """
    return operator("cross_ref", input, closed=closed, where=where, max_state_bytes=max_state_bytes)


def ewm_profile(
    input: str | pl.Expr,
    *,
    period: float | Duration,
    half_life: float | Duration,
    bins: int | None = None,
    harmonics: int | None = None,
    stat: Literal["mean", "var", "std", "quantile"] = "mean",
    quantile: float | None = None,
    center: float | Literal["first"] | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "left", "both", "none"] = "right",
    ties: Literal["instant", "prefix"] = "instant",
    offset: float | Duration | None = None,
    weight: str | pl.Expr | None = None,
    min_samples: int = 1,
    bias: bool | None = None,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Compute an exponentially weighted seasonal profile at each row's periodic phase.

    Use it for online seasonal adjustment (such as diurnal volatility or
    time-of-day latency) by composing ``x - profile`` or ``x / profile``,
    using ``closed="left"`` so each row reads only prior cycles. For
    stateless Fourier features fed to a regression model, use :func:`fourier`
    or :func:`calendar_fourier`; for lagged LOESS seasonal-trend
    decomposition, use :func:`stl` or :func:`mstl`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr`` (no nested window operators).
    ``period``
        Fixed cycle span: duration (such as ``"1d"`` or ``"1w"``) on temporal
        clocks, positive number on numeric clocks, or positive row count
        without a clock. Calendar units (``"1mo"``, ``"1q"``, ``"1y"``) are
        refused.
    ``half_life``
        Decay half-life in clock units across cycles (or ``float("inf")`` for
        no decay). Because decay cancels in a phase's ratio, unseen bins keep
        their last reading until ``window_size`` expires them.
    ``bins``
        Number of equal phase bins per period (such as 24 for hours of a day);
        pass exactly one of ``bins`` or ``harmonics``.
    ``harmonics``
        Number of Fourier harmonics (1 to 64, giving ``2 * harmonics + 1``
        terms) fitting a smooth periodic curve across all phases; pass
        exactly one of ``bins`` or ``harmonics``. Supports ``stat`` in
        ``{"mean", "var", "std"}``.
    ``stat``
        ``"mean"`` (default), ``"var"``, ``"std"``, or ``"quantile"`` (uses
        :func:`ewm_quantile`'s log-ratio sketch within 0.78%; binned mode
        only).
    ``quantile``
        Quantile level strictly in ``(0, 1)`` (required when
        ``stat="quantile"``; refused otherwise).
    ``center``
        For ``stat="quantile"`` only: the anchor ``c`` of each bin's sketch,
        a finite float (default ``0.0``) or ``"first"``. A bin's values are
        bucketed as ``x - c``, so its quantile is within 0.78% of
        ``|x - c|``. At the default that is a share of the values' level:
        a series at 100 is read to about 0.8 whatever its spread, and a
        profile finer than that comes out flat. **Pass a float near the level
        or** ``"first"`` **for a series far from 0 beside its spread.**
        ``"first"`` anchors each bin at its own first value (again once a
        window has emptied it), so the error is a share of the bin's spread
        about it; a float does the same with one anchor for every bin. Both
        hold more state, about 7 to 15 KB a bin where the default holds 0.5
        KB on such a series: raise ``max_state_bytes`` with them. A bin takes
        512 bytes for each halving of a value's distance from the anchor, and
        a double has 52 between a level and its last place, so about 27 KB on
        each side of the anchor is the most it comes to. Where a
        bin's level drifts far from its anchor the error grows with the
        distance.
    ``window_size``
        Optional hard clock-time cutoff beyond which older observations drop
        out of their phase (retaining per-row window state).
    ``closed``
        ``"right"`` (default), ``"left"``, ``"both"``, or ``"none"`` (as in
        :func:`ewm_mean`; ``"left"`` excludes the current stamp).
    ``ties``
        Same-stamp handling: ``"instant"`` (default) or ``"prefix"``.
    ``offset``
        Optional phase origin offset (such as ``"9h30m"`` for a 09:30 open;
        defaults to midnight, Monday for whole-week periods, or 0 on numeric
        clocks).
    ``weight``
        Optional non-negative weight column or element-wise ``pl.Expr``
        (defaults to 1 per row).
    ``min_samples``
        Minimum positive-weight rows required in the phase (or globally in
        harmonic mode) before emitting (default 1).
    ``bias``
        For ``stat="var"`` or ``"std"`` only: ``False`` (default) applies
        unbiased weighted correction; ``True`` omits it.
    ``max_state_bytes``
        Per-group byte cap (default 262,144; at most the run's
        ``max_total_bytes``). Binned mode holds 56 bytes per bin (plus
        80–104 bytes per windowed row). A quantile's sketch adds 512 bytes a
        bin for each power of two that ``|x - center|`` spans, on each side.
        A series that stays near 100 spans one at the default ``center``. With
        ``center`` among the values it spans more as the bin's rows grow, since
        some fall ever nearer to it: with ``"first"``, 24 bins of a series
        with a spread of 0.2 took 172,032 bytes at 80 rows a bin, 233,472 at
        400 and 294,400 at 2,000, the last past the default cap.
        Harmonic mode holds
        ``8 * (10 * harmonics + 6)`` bytes for mean or
        ``8 * (18 * harmonics + 7)`` for variance/std. Warns once via
        :class:`~rheon.RheonWarning` past half the cap and refuses rows past
        it.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows`, one
    profile per group. Null below ``min_samples``, in empty bins, when a
    harmonic fit is under-identified or extrapolates beyond observed phases,
    or when variance has zero degrees of freedom.

    .. rubric:: Raises

    ``TypeError``, :class:`~rheon.WrongTypeError`
        Invalid types for arguments, ``quantile`` or ``center`` without
        ``stat="quantile"``, or ``bias`` outside ``"var"`` / ``"std"``.
    ``ValueError``
        Non-positive spans, both or neither of ``bins`` and ``harmonics``,
        ``harmonics`` outside 1..64 or combined with ``stat="quantile"``,
        invalid ``stat`` / ``closed`` / ``quantile`` / ``center`` / ``min_samples`` /
        ``max_state_bytes``, or runtime state exceeding ``max_state_bytes``.

    .. rubric:: Examples

    The mean of each hour of the day, read at every row's own hour, with the
    hour before 09:00 seen on two days:

    .. code-block:: python

        from datetime import datetime

        import polars as pl
        from rheon import polars as rp

        df = pl.DataFrame(
            {
                "t": [
                    datetime(2026, 1, 5, 8, 30),
                    datetime(2026, 1, 5, 9, 30),
                    datetime(2026, 1, 6, 8, 15),
                    datetime(2026, 1, 6, 9, 45),
                ],
                "delay": [4.0, 1.0, 6.0, 2.0],
            }
        )
        out = rp.stream.with_windows(
            df,
            hourly=rp.ops.ewm_profile(
                "delay", period="1d", bins=24, half_life=float("inf")
            ),
            before=rp.ops.ewm_profile(
                "delay", period="1d", bins=24, half_life=float("inf"), closed="left"
            ),
            clock="t",
            gap_cap="7d",
        )
        print(out["hourly"].to_list(), out["before"].to_list())

    .. code-block:: text

        [4.0, 1.0, 5.0, 1.5] [None, None, 4.0, 1.0]

    .. rubric:: See also

    - :func:`fourier` and :func:`calendar_fourier`, stateless Fourier basis
      terms for regression specs.
    - :func:`stl` and :func:`mstl`, lagged LOESS seasonal-trend decomposition.

    .. rubric:: Notes

    Phases on zoned ``Datetime`` clocks use local wall time so diurnal bins
    stay aligned across DST transitions, and whole-week periods start on
    Monday. Profiles persist across gaps past ``gap_cap`` and session changes
    (since phase depends on absolute clock time) and reset on step-back
    resets or ``session_gap="reset"``, and when the group closes under
    ``group_close``.

    Binned mode keeps per-bin Welford moments (or two-stack windowed
    summaries so expiring rows never subtract), verified against Polars
    ``group_by`` over phase and NumPy weighted ``inverted_cdf``. Harmonic
    mode fits ``a_0 + sum_k (a_k cos 2pi*k*phi + b_k sin 2pi*k*phi)`` by
    weighted least squares and models variance from squared residuals on the
    same basis with hat-matrix debiasing when ``bias=False``, verified
    against statsmodels ``WLS``; unobserved phases where leverage variance
    exceeds one row (``c(phi) < -1e-12``) emit null.
    """
    return profile(
        input,
        period=period,
        bins=bins,
        harmonics=harmonics,
        half_life=half_life,
        stat=stat,
        quantile=quantile,
        center=center,
        window_size=window_size,
        closed=closed,
        ties=ties,
        offset=offset,
        weight=weight,
        min_samples=min_samples,
        bias=bias,
        max_state_bytes=max_state_bytes,
    )


def run_length(input: str | pl.Expr, *, abs_tol: float = 0.0) -> pl.Expr:
    """Count consecutive unchanged rows ending at each row.

    Use it to detect frozen feeds or stuck sensors as a streaming column. For
    the step difference between consecutive rows, use :func:`increment`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr`` (no nested operators).
    ``abs_tol``
        Maximum absolute difference between adjacent rows still counted as
        unchanged (default 0.0 for exact equality; in seconds on temporal
        inputs).

    .. rubric:: Returns

    A ``pl.Expr`` evaluated as ``Float64`` by
    :func:`rheon.polars.stream.with_windows`, giving each row's 1-based
    position in its current run (never null).

    .. rubric:: Raises

    ``TypeError``
        ``input`` is neither a column name nor a ``pl.Expr``, or ``abs_tol``
        is not a real number.
    ``ValueError``
        ``abs_tol`` is negative, NaN, or infinite; or ``input`` holds a
        nested operator, is non-element-wise, or references ``@po:``.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"x": [1.0, 1.0, None, None, 1.0, 0.0, -0.0, 2.0]})
        out = rp.stream.with_windows(rows, n=rp.ops.run_length("x"))
        print(out["n"].to_list())   # 0.0 and -0.0 are one value; two nulls are one run

    .. code-block:: text

        [1.0, 2.0, 1.0, 2.0, 1.0, 1.0, 2.0, 1.0]

    .. rubric:: See also

    - :func:`increment`, step from the last valid value.
    - :func:`clock_step`, cadence and repeated-stamp statistics.
    - :func:`rheon.polars.stream.with_windows`, streaming evaluator.

    .. rubric:: Notes

    Matches Polars' ``rle`` row by row: ``0.0`` and ``-0.0`` match, and
    nulls (including NaN, ±inf, and values past ``1e100``) form their own
    run. Resets on session changes, step-back resets and a close under
    ``group_close``, while persisting across gaps past ``gap_cap``. Integers
    compare exactly past ``2**53``.
    """
    return row_operator("run_length", input, abs_tol=abs_tol)


def clock_lag(
    arrival: str | pl.Expr,
    event: str | pl.Expr,
    *,
    half_life: float | Duration,
) -> pl.Expr:
    """Compute the exponentially weighted mean lag of arrival time behind event time.

    Use it to monitor feed latency when each row carries both an event
    timestamp and a delivery timestamp. Pair it with :func:`clock_drift` to
    detect whether latency is growing over time.

    .. rubric:: Parameters

    ``arrival``
        Arrival timestamp column name or element-wise ``pl.Expr`` (no nested
        operators).
    ``event``
        Event timestamp column name or element-wise ``pl.Expr`` in the same
        units as ``arrival`` (both temporal or both numeric).
    ``half_life``
        Decay half-life on the stream's clock in clock units (or
        ``float("inf")`` for equal weights).

    .. rubric:: Returns

    A ``pl.Expr`` evaluated as ``Float64`` (in seconds for temporal inputs)
    by :func:`rheon.polars.stream.with_windows`, computing
    ``sum w_i (arrival_i - event_i) / sum w_i`` with
    ``w_i = 2 ** (-(tau_t - tau_i) / half_life)``. Null until a row has both
    times valid.

    .. rubric:: Raises

    ``TypeError``
        ``arrival`` or ``event`` is neither a column name nor a ``pl.Expr``,
        or ``half_life`` is missing/wrong type.
    ``ValueError``
        ``half_life`` is non-positive or NaN, or an expression holds a nested
        operator, is non-element-wise, or references ``@po:``.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0], "e": [-0.5, 0.0, 0.5, 1.0]})
        out = rp.stream.with_windows(
            rows, lag=rp.ops.clock_lag("t", "e", half_life=float("inf")), clock="t", gap_cap=10.0
        )
        print(out["lag"].to_list())   # the running mean of lags 0.5, 1, 1.5, 2

    .. code-block:: text

        [0.5, 0.75, 1.0, 1.25]

    .. rubric:: See also

    - :func:`clock_drift`, exponentially weighted slope of lag on arrival
      time.
    - :func:`clock_step`, cadence and step-back statistics of a single clock.

    .. rubric:: Notes

    Weights decay on the call's ``clock`` (or row count without one) and
    reset at clock breaks (gaps past ``gap_cap``, session changes, or
    step-back resets). Rows missing either time emit the current mean without
    updating it. Temporal timestamps subtract in exact nanoseconds before
    converting to seconds.
    """
    return row_operator("clock_lag", arrival, event=event, half_life=half_life)


def clock_drift(
    arrival: str | pl.Expr,
    event: str | pl.Expr,
    *,
    half_life: float | Duration,
) -> pl.Expr:
    """Compute the exponentially weighted slope of arrival-event lag on arrival time.

    Use it alongside :func:`clock_lag` to distinguish steady feed latency
    from a consumer falling progressively behind or two clocks drifting
    apart.

    .. rubric:: Parameters

    ``arrival``, ``event``, ``half_life``
        As in :func:`clock_lag`.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated as ``Float64`` (dimensionless rate, e.g.,
    seconds of lag per second of arrival time) by
    :func:`rheon.polars.stream.with_windows`. Null while all valid rows share
    a single arrival time (including the first row).

    .. rubric:: Raises

    ``TypeError``, ``ValueError``
        As in :func:`clock_lag`.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0], "e": [-0.5, 0.0, 0.5, 1.0]})
        out = rp.stream.with_windows(
            rows,
            drift=rp.ops.clock_drift("t", "e", half_life=float("inf")),
            clock="t",
            gap_cap=10.0,
        )
        print(out["drift"].to_list())   # the lag grows half a unit a unit of arrival

    .. code-block:: text

        [None, 0.5, 0.5, 0.5]

    .. rubric:: See also

    - :func:`clock_lag`, exponentially weighted mean lag.
    - :func:`clock_step`, cadence and step-back statistics of a single clock.

    .. rubric:: Notes

    Computes the centered weighted least-squares slope
    ``sum w_i (a_i - a_bar)(d_i - d_bar) / sum w_i (a_i - a_bar)²`` with
    arrivals shifted relative to the stretch's first timestamp, verified
    against statsmodels ``WLS``. Reset and null behavior match
    :func:`clock_lag`.
    """
    return row_operator("clock_drift", arrival, event=event, half_life=half_life)


def clock_step(
    time: str | pl.Expr,
    *,
    half_life: float | Duration,
    stat: Literal["mean", "var", "std", "zeros", "backs"] = "mean",
    bias: bool | None = None,
) -> pl.Expr:
    """Compute an exponentially weighted statistic of consecutive timestamp steps.

    Use it to monitor stream cadence, arrival regularity, repeated stamps
    (``stat="zeros"``), or timestamps stepping back (``stat="backs"``) as a
    streaming column. For the raw difference between adjacent rows, use
    :func:`increment`; for lag between two clocks, use :func:`clock_lag` or
    :func:`clock_drift`.

    .. rubric:: Parameters

    ``time``
        Temporal or numeric column name or element-wise ``pl.Expr`` whose
        consecutive steps are measured (no nested operators).
    ``half_life``
        Decay half-life on the stream's clock in clock units (or
        ``float("inf")`` for equal weights).
    ``stat``
        Statistic to compute over ``s_i = t_i - t_{i-1}``: ``"mean"``
        (default), ``"var"``, ``"std"``, ``"zeros"`` (decayed weight of
        zero steps), or ``"backs"`` (decayed weight of negative steps).
    ``bias``
        For ``stat="var"`` or ``"std"`` only: ``False`` (default) applies
        unbiased weighted correction ``W² / (W² - sum w_i²)``; ``True`` omits
        it.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated as ``Float64`` (in seconds for temporal inputs)
    by :func:`rheon.polars.stream.with_windows`. Null on rows with missing
    ``time``, before any step for ``mean``/``var``/``std``, and while one
    step carries all weight under ``bias=False``; ``zeros`` and ``backs``
    emit ``0.0`` before any step.

    .. rubric:: Raises

    ``TypeError``
        Invalid types for ``time``, ``half_life``, or ``bias``, or ``bias``
        passed outside ``"var"`` / ``"std"``.
    ``ValueError``
        Non-positive ``half_life``, invalid ``stat``, or nested /
        non-element-wise ``time``.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 2.0, 5.0]})
        out = rp.stream.with_windows(
            rows,
            mean=rp.ops.clock_step("t", half_life=float("inf")),
            zeros=rp.ops.clock_step("t", half_life=float("inf"), stat="zeros"),
            clock="t",
            gap_cap=10.0,
        )
        print(out["mean"].round(3).to_list(), out["zeros"].to_list())   # steps 1, 1, 0, 3

    .. code-block:: text

        [None, 1.0, 1.0, 0.667, 1.25] [0.0, 0.0, 0.0, 1.0, 1.0]

    .. rubric:: See also

    - :func:`increment`, raw per-row step.
    - :func:`clock_lag` and :func:`clock_drift`, lag and drift between two
      clocks.

    .. rubric:: Notes

    Steps ``s_i = t_i - t_{i-1}`` are maintained per group about running
    weighted means (subtracting temporal values in exact nanoseconds before
    converting to seconds) and decay by ``2 ** (-(tau_t - tau_i) /
    half_life)`` on the stream's clock. Null timestamps emit null and reset
    step differencing at the next valid timestamp without bridging the gap;
    clock breaks and step-back resets clear state.
    """
    return row_operator("clock_step", time, half_life=half_life, stat=stat, bias=bias)


def invert(
    f: pl.Expr | Callable[[pl.Expr], pl.Expr],
    equals: str | float | pl.Expr,
    lo: str | float | pl.Expr,
    hi: str | float | pl.Expr,
    *,
    increasing: bool,
    abs_tol: float = 2e-12,
    rel_tol: float = 4 * 2.0**-52,
    detail: bool = False,
) -> pl.Expr:
    """Solve a monotone scalar equation row by row inside a bracket.

    Use it to invert a closed-form pricing or calibration formula per row in
    Rust (such as solving Black-76 with :func:`norm_cdf` for implied
    volatility) without calling Python per row. A root is emitted only when
    running error analysis certifies it to tolerance, and withheld as null
    otherwise rather than clipped to the bracket.

    .. rubric:: Parameters

    ``f``
        Left-hand side of ``f(x) = equals``: a ``pl.Expr`` containing
        :func:`unknown`, or a callable taking :func:`unknown` and returning
        one. Supported nodes: columns, literals, ``+ - * / **``, unary
        negation, ``abs``, ``exp``, ``log``, ``sqrt``, :func:`norm_cdf`, and
        ``cast(pl.Float64)``.
    ``equals``
        Target value ``f(x)`` must match: column name, float, or supported
        row expression without :func:`unknown`.
    ``lo``, ``hi``
        Bracket endpoints (column name, float, or supported expression
        without :func:`unknown`); may vary per row.
    ``increasing``
        Required: ``True`` if ``f`` rises over ``[lo, hi]``, ``False`` if it
        falls.
    ``abs_tol``
        Positive finite absolute tolerance in the unknown's units (default
        ``2e-12``).
    ``rel_tol``
        Finite relative tolerance at least ``4 * eps`` (default
        ``8.881784197001252e-16``).
    ``detail``
        If ``True``, return a record with ``root``, ``lo``, ``hi``,
        ``evaluations``, ``bound``, and ``withheld_reason`` instead of the
        scalar root (default ``False``).

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows`
    (composable with arithmetic or as input to window operators; not accepted
    by plain Polars ``with_columns`` or spec formula targets). Emits
    ``Float64`` (null when withheld), or a record of ``root``, ``lo``,
    ``hi``, ``evaluations``, ``bound`` (``UInt32``), and ``withheld_reason``
    (``Categorical``, null when a root is emitted) when ``detail=True``.

    .. rubric:: Raises

    ``TypeError``
        Invalid types for ``f``, ``equals``, ``lo``, ``hi``, ``increasing``,
        ``detail``, ``abs_tol``, or ``rel_tol``.
    ``ValueError``
        ``f`` omits :func:`unknown`; ``equals`` / ``lo`` / ``hi`` contains
        it; unsupported expression node or nested window operator; equation
        reads no column; constant ``lo >= hi``; or non-finite / out-of-range
        tolerances.

    .. rubric:: Examples

    .. code-block:: python

        rows = pl.DataFrame({"t": [0.0, 1.0, 2.0, 3.0], "a": [1.0, 2.0, 0.5, 1.0],
                             "y": [2.0, 3.0, None, 500.0]})
        x = rp.ops.unknown()
        cubic = x ** 3 + pl.col("a") * x   # rises with x where a >= 0
        out = rp.stream.with_windows(
            rows,
            x=rp.ops.invert(cubic, "y", -5.0, 5.0, increasing=True),
            d=rp.ops.invert(cubic, "y", -5.0, 5.0, increasing=True, detail=True),
            clock="t", gap_cap=10.0,
        )
        print(out["x"].round(9).to_list())
        print(out["d"].struct.field("withheld_reason").to_list())   # y null, and y past f(5) = 130

    .. code-block:: text

        [1.0, 1.0, None, None]
        [None, None, 'input_missing', 'above_range']

    .. rubric:: See also

    - :func:`unknown`, placeholder solved for in ``f``.
    - :func:`norm_cdf`, standard normal CDF node inside ``f``.
    - :func:`rheon.polars.stream.with_windows`, streaming evaluator.

    .. rubric:: Notes

    Solves ``h(x) = f(x) - equals`` (negated when ``increasing=False``) using
    the ITP method (Oliveira and Takahashi, 2021), matching
    ``scipy.optimize.brentq`` within tolerance while guaranteeing at most
    ``ceil(log2((hi - lo) / (2 * eps))) + 5`` evaluations. Running error
    analysis certifies sign changes against floating-point rounding and
    withholds uncertified roots with ``withheld_reason`` in
    ``{"input_missing", "bracket_invalid", "below_range", "above_range",
    "wrong_direction", "not_finite", "not_monotone", "not_determined"}``.
    Each row solves independently, so output is chunk-invariant and saved
    window state stores only the compiled equation.
    """
    return invert_node(
        f,
        equals,
        lo,
        hi,
        increasing=increasing,
        abs_tol=abs_tol,
        rel_tol=rel_tol,
        detail=detail,
    )


def unknown() -> pl.Expr:
    """Return the unknown placeholder expression solved for by :func:`invert`.

    Use it to write the left-hand side ``f`` of an equation passed to
    :func:`invert`, composing with columns, arithmetic, and supported
    element-wise functions such as :func:`norm_cdf`.

    .. rubric:: Returns

    A ``pl.Expr`` placeholder valid only inside ``f`` of :func:`invert`;
    passing it elsewhere to :func:`rheon.polars.stream.with_windows` or a
    spec is refused.

    .. rubric:: Examples

    .. code-block:: python

        x = rp.ops.unknown()
        rows = pl.DataFrame({"k": [1.0, 4.0, 9.0]})
        out = rp.stream.with_windows(
            rows,
            root=rp.ops.invert(x * x, "k", 0.0, 10.0, increasing=True),   # the square root
        )
        print(out["root"].round(9).to_list())

    .. code-block:: text

        [1.0, 2.0, 3.0]

    .. rubric:: See also

    - :func:`invert`, row-by-row root solver.
    """
    return pl.col(UNKNOWN_COLUMN)


def norm_cdf(x: str | float | pl.Expr) -> pl.Expr:
    """Build a standard normal CDF expression for use inside :func:`invert`.

    Use it inside pricing or probability equations (such as Black-76) handed
    to :func:`invert`.

    .. rubric:: Parameters

    ``x``
        Argument expression (containing :func:`unknown` and/or columns),
        column name, or float.

    .. rubric:: Returns

    A ``pl.Expr`` valid only inside :func:`invert`; using it outside
    :func:`invert` is refused when the query is built.

    .. rubric:: Raises

    ``TypeError``
        ``x`` is not a ``pl.Expr``, column name, or real number.

    .. rubric:: Examples

    .. code-block:: python

        import math

        rows = pl.DataFrame({"F": [100.0], "K": [100.0], "T": [0.5], "price": [8.447]})
        s = rp.ops.unknown()
        d1 = ((pl.col("F") / pl.col("K")).log() + s * s * pl.col("T") / 2) / (
            s * pl.col("T").sqrt()
        )
        d2 = d1 - s * pl.col("T").sqrt()
        black = pl.col("F") * rp.ops.norm_cdf(d1) - pl.col("K") * rp.ops.norm_cdf(d2)
        out = rp.stream.with_windows(
            rows, vol=rp.ops.invert(black, "price", 1e-4, 5.0, increasing=True)
        )
        print(round(out["vol"][0], 4))

    .. code-block:: text

        0.3

    .. rubric:: See also

    - :func:`invert`, row-by-row root solver.
    - :func:`unknown`, placeholder solved for in ``invert``.

    .. rubric:: Notes

    Computes ``0.5 * erfc(-x / sqrt(2))`` via ``libm::erfc`` and propagates
    a running rounding bound using the normal density ``phi`` so :func:`invert`
    certifies roots accurately in both tails.
    """
    return norm_cdf_node(x)


def stl(
    input: str | pl.Expr,
    *,
    period: int,
    seasonal: int = 7,
    component: Literal["trend", "seasonal", "resid"] = "trend",
    window_rows: int | None = None,
    lag: int | None = None,
    closed: Literal["left", "right"] = "left",
    trend: int | None = None,
    low_pass: int | None = None,
    seasonal_deg: int = 1,
    trend_deg: int = 1,
    low_pass_deg: int = 1,
    seasonal_jump: int = 1,
    trend_jump: int = 1,
    low_pass_jump: int = 1,
    robust: bool = False,
    inner_iter: int | None = None,
    outer_iter: int | None = None,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Extract a lagged STL seasonal-trend decomposition component over a rolling ring.

    Use it to decompose a regularly spaced single-season series into trend,
    seasonal, and residual components matching statsmodels' ``STL``, read
    ``lag`` rows back where the LOESS decomposition has stabilized. For
    multiple seasonal periods, use :func:`mstl`; for a zero-lag online
    seasonal profile, use :func:`ewm_profile`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr`` (no nested window operators).
    ``period``
        Season length in learned rows (integer >= 2, such as 24 for hourly
        daily seasonality).
    ``seasonal``
        Seasonal LOESS smoother span (odd integer >= 3; default 7).
    ``component``
        Component to emit: ``"trend"`` (default), ``"seasonal"``, or
        ``"resid"`` (``x - seasonal - trend``).
    ``window_rows``
        Ring size ``W`` of learned rows per decomposition (defaults to
        ``2 * h + 1`` where ``h = period * (seasonal - 1) // 2`` so the read
        position sits centered).
    ``lag``
        Learned rows back at which the component is read (defaults to ``h``,
        plus 1 under ``closed="left"``).
    ``closed``
        ``"left"`` (default) uses rows strictly before the current row (no
        target leakage); ``"right"`` includes the current row in the ring.
    ``trend``, ``low_pass``
        Trend and low-pass LOESS spans (odd integers above ``period``;
        ``None`` uses statsmodels' defaults).
    ``seasonal_deg``, ``trend_deg``, ``low_pass_deg``
        LOESS polynomial degrees, 0 or 1 (default 1).
    ``seasonal_jump``, ``trend_jump``, ``low_pass_jump``
        Step sizes between LOESS fits with linear interpolation in between
        (default 1, fitting every row).
    ``robust``, ``inner_iter``, ``outer_iter``
        Robust outlier down-weighting and inner/outer iteration counts
        (default 5 inner and 0 outer, or 2 inner and 15 outer when
        ``robust=True``; robust fits take roughly 7x longer than plain fits).
    ``max_state_bytes``
        Per-group byte cap for the ring buffer ``8 * W + 24`` (default
        262,144; at most the run's ``max_total_bytes``).

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows`: null
    until a group accumulates ``W`` valid learned rows, then the requested
    component at ``t - lag``.

    .. rubric:: Raises

    ``TypeError``
        Invalid type for ``input`` or any setting.
    ``ValueError``
        Invalid STL spans or degrees, ``window_rows < 2 * period``, ``lag``
        outside the window, or ring exceeding ``max_state_bytes``.

    .. rubric:: Examples

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        rows = pl.DataFrame({"t": range(40), "x": [float(i % 4 + i // 4) for i in range(40)]})
        out = rp.stream.with_windows(
            rows, rp.ops.stl("x", period=4).alias("trend"), clock="t", gap_cap=10.0
        )
        print(out["trend"].round(2).to_list()[-3:])

    .. code-block:: text

        [7.12, 7.38, 7.62]

    .. rubric:: See also

    - :func:`mstl`, multi-seasonal LOESS decomposition.
    - :func:`ewm_profile`, zero-lag online seasonal profile.

    .. rubric:: Notes

    Runs Cleveland et al. (1990) STL in the exact operation order of
    statsmodels' ``STL`` on the group's last ``W`` valid learned rows (null
    inputs do not enter the ring or advance lag; clock breaks, session
    changes, and resets clear the ring).
    """
    return seasonal_decomposition(
        input,
        periods=[period],
        windows=[seasonal],
        iterate=2,
        season=None,
        component=component,
        window_rows=window_rows,
        lag=lag,
        closed=closed,
        trend=trend,
        low_pass=low_pass,
        seasonal_deg=seasonal_deg,
        trend_deg=trend_deg,
        low_pass_deg=low_pass_deg,
        seasonal_jump=seasonal_jump,
        trend_jump=trend_jump,
        low_pass_jump=low_pass_jump,
        robust=robust,
        inner_iter=inner_iter,
        outer_iter=outer_iter,
        max_state_bytes=max_state_bytes,
        mstl=False,
        who="rp.ops.stl",
    )


def mstl(
    input: str | pl.Expr,
    *,
    periods: Sequence[int],
    windows: Sequence[int] | None = None,
    iterate: int = 2,
    component: Literal["trend", "seasonal", "resid"] = "trend",
    season: int | None = None,
    window_rows: int | None = None,
    lag: int | None = None,
    closed: Literal["left", "right"] = "left",
    trend: int | None = None,
    low_pass: int | None = None,
    seasonal_deg: int = 1,
    trend_deg: int = 1,
    low_pass_deg: int = 1,
    seasonal_jump: int = 1,
    trend_jump: int = 1,
    low_pass_jump: int = 1,
    robust: bool = False,
    inner_iter: int | None = None,
    outer_iter: int | None = None,
    max_state_bytes: int | None = None,
) -> pl.Expr:
    """Extract a lagged MSTL multi-seasonal decomposition component over a rolling ring.

    Use it to decompose a regularly spaced series with multiple seasonal
    periods (such as daily and weekly cycles in hourly data) matching
    statsmodels' ``MSTL``, read ``lag`` rows back. For a single season, use
    :func:`stl`; for a zero-lag online seasonal profile, use
    :func:`ewm_profile`.

    .. rubric:: Parameters

    ``input``
        Column name or element-wise ``pl.Expr`` (no nested window operators).
    ``periods``
        Sequence of season lengths in learned rows (such as ``[24, 168]``),
        each strictly below half of ``window_rows``.
    ``windows``
        Optional seasonal smoother spans matching ``periods`` (``None`` uses
        statsmodels' defaults: 11, 15, ... ordered by ascending period).
    ``iterate``
        Number of MSTL outer passes over the seasons (default 2).
    ``component``
        Component to emit: ``"trend"`` (default), ``"seasonal"``, or
        ``"resid"`` (series minus all seasons and trend).
    ``season``
        Required when ``component="seasonal"``: which period's seasonal
        component to emit (refused for other components).
    ``window_rows``, ``lag``, ``closed``, ``trend``, ``low_pass``
        As in :func:`stl` (default ``window_rows`` uses the maximum seasonal
        reach ``h = max_i periods[i] * (windows[i] - 1) // 2``).
    ``seasonal_deg``, ``trend_deg``, ``low_pass_deg``
        LOESS polynomial degrees, as in :func:`stl`.
    ``seasonal_jump``, ``trend_jump``, ``low_pass_jump``
        LOESS step sizes, as in :func:`stl`.
    ``robust``, ``inner_iter``, ``outer_iter``, ``max_state_bytes``
        Robustness iterations and per-group byte cap, as in :func:`stl`.

    .. rubric:: Returns

    A ``pl.Expr`` evaluated by :func:`rheon.polars.stream.with_windows`: null
    until a group accumulates ``W`` valid learned rows, then the requested
    component at ``t - lag``.

    .. rubric:: Raises

    ``TypeError``
        Invalid type for any setting, or ``season`` passed without
        ``component="seasonal"``.
    ``ValueError``
        As in :func:`stl`, plus any period not below half the window or
        ``season`` not present in ``periods``.

    .. rubric:: Examples

    .. code-block:: python

        import polars as pl
        from rheon import polars as rp

        x = [float(i % 3 + 2 * (i % 5) + i // 15) for i in range(80)]
        rows = pl.DataFrame({"t": range(80), "x": x})
        three = rp.ops.mstl("x", periods=[3, 5], component="seasonal", season=3)
        out = rp.stream.with_windows(rows, three.alias("s3"), clock="t", gap_cap=10.0)
        print(out["s3"].is_not_null().sum())

    .. code-block:: text

        9

    .. rubric:: See also

    - :func:`stl`, single-season LOESS decomposition.
    - :func:`ewm_profile`, zero-lag online seasonal profile.

    .. rubric:: Notes

    Implements Bandara, Hyndman, and Bergmeir (2021) matching statsmodels'
    ``MSTL``: iterates ``iterate`` times in ascending period order, refitting
    each seasonal component via :func:`stl` and taking the trend from the
    final STL pass. Ring buffering, null handling, and reset rules match
    :func:`stl`.
    """
    return seasonal_decomposition(
        input,
        periods=list(periods),
        windows=None if windows is None else list(windows),
        iterate=iterate,
        season=season,
        component=component,
        window_rows=window_rows,
        lag=lag,
        closed=closed,
        trend=trend,
        low_pass=low_pass,
        seasonal_deg=seasonal_deg,
        trend_deg=trend_deg,
        low_pass_deg=low_pass_deg,
        seasonal_jump=seasonal_jump,
        trend_jump=trend_jump,
        low_pass_jump=low_pass_jump,
        robust=robust,
        inner_iter=inner_iter,
        outer_iter=outer_iter,
        max_state_bytes=max_state_bytes,
        mstl=True,
        who="rp.ops.mstl",
    )
