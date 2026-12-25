"""The relative-accuracy quantile sketch's builder, :func:`ddsketch`: a part
of :mod:`rheon.spec`, split from ``_spec.py`` to keep it under the
repository's file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon import _rheon as _native
from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common

#: The default relative accuracy, ``tanh(1/128)``: ``gamma = e^(1/64)``,
#: the core's one definition, so the default is the same bits on every
#: platform whatever its math library's ``tanh``.
DDSKETCH_RELATIVE_ACCURACY: float = _native.DDSKETCH_RELATIVE_ACCURACY


@_checked
def ddsketch(
    name: str,
    *,
    targets: TargetList,
    quantiles: list[float],
    relative_accuracy: float = DDSKETCH_RELATIVE_ACCURACY,
    window_rows: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Relative-accuracy quantiles and expected shortfalls per target from a streaming DDSketch.

    Use it for quantiles and tail means of positive-scale quantities (latencies, sizes,
    or losses) where bounded relative value accuracy matters, or whenever you
    need decaying or hard-window sketches. Every level is read before learning the row so
    outputs stay out-of-sample. Use :func:`tdigest` for signed or zero-centered series
    with uniform rank accuracy, or :func:`dist_fit` for parametric tail fits.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``group``, and ``weight``) are
    documented in :mod:`rheon.spec`. ``half_life`` or ``lam`` decays buckets on the
    clock (refused alongside a hard window; when omitted, history never decays). Row
    ``weight`` sets bucket mass; weight-0 rows never enter clocks or windows, and null
    targets skip learning while still reading pre-row outputs. This model's own
    parameters:

    ``targets``
        One or more target columns, each maintaining its own sketch per group. Required.
    ``quantiles``
        Non-empty list of unique levels in ``(0, 1)`` emitting both ``q<level>_<t>`` and
        expected shortfall ``es<level>_<t>``. Levels below 0.5 integrate the lower tail;
        levels at or above 0.5 (including the median) integrate the upper tail. Required.
    ``relative_accuracy``
        Relative value accuracy ``alpha`` in ``[1e-6, 1)``: every emitted quantile lies
        within ``alpha`` of the exact quantile relatively. Default ``tanh(1/128)``
        (about ``0.0078``, 64 buckets per factor of ``e``); halving ``alpha`` doubles
        bucket count.
        The accuracy is relative to a value's distance from 0. So a level whose spread
        is a small share of it, such as a price or a yield, reads in steps of about
        1.57% of the level at the default. For such a series, use :func:`tdigest` under
        a ``half_life``, or the window operators ``rp.ops.rolling_quantile`` (exact,
        over a window) or ``rp.ops.ewm_quantile`` (its default ``center="first"``
        measures from the first value).
    ``window_rows``
        Hard window of the latest this many positive-weight rows (at least 1). Checked
        at spec build time against ``max_state_bytes`` (``window_rows * (8 + 4 * m)``
        bytes for ``m`` targets) and refused if too short to identify a requested level
        (``N >= 19`` for ``0.05``). Refused alongside ``window_size`` or finite decay.
        Default ``None``.
    ``window_size``
        Hard window spanning this duration, in clock units (or a duration on a temporal
        clock; finite and positive). Checked live against ``max_state_bytes``. Refused
        alongside ``window_rows`` or finite decay. Default ``None``.
    ``closed``
        Boundary inclusion for ``window_size``: ``"right"`` (default, excludes rows at
        exact age ``window_size``) or ``"both"`` (includes them). Refused without
        ``window_size``.
    ``max_state_bytes``
        Maximum state size per group in bytes (default ``262144``, 256 KB; at most the
        bank's ``max_total_bytes``). Issues a readiness warning past half; at the cap,
        the fullest sketch collapses its two smallest-magnitude buckets (preserving
        accuracy above the merged bucket and withholding collapsed levels with
        ``"level_collapsed"``), or fails if a ``window_size`` ring cannot fit even after
        collapse.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row.
    `docs/OUTPUTS.md#ddsketch
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#ddsketch>`_ lists every
    field's type and null conditions:

    ``q<level>_<t>``
        Per target and level: pre-row quantile. Null until Kish's effective count
        identifies the level, below ``min_weight``, or if the level lands in a collapsed
        bucket.
    ``es<level>_<t>``
        Per target and level: pre-row tail mean past ``q<level>_<t>`` (lower tail for
        levels ``< 0.5``, upper tail for levels ``>= 0.5``), keeping the target's own
        sign. Null wherever ``q<level>_<t>`` is null.
    ``weight_sum``
        Accumulated weight held by the sketches before the row (all history, decayed, or
        inside the hard window).
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`). Emits ``"level_beyond_sample"``
        when a level lies outside the sample extremes and ``"level_collapsed"`` when
        collapse at ``max_state_bytes`` covers a requested level or tail.

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``features`` is passed.
    - ``ValueError`` for empty, duplicate, or out-of-range ``quantiles``,
      ``relative_accuracy`` outside ``[1e-6, 1)``, ``window_rows < 1`` or too short to
      identify a level, non-positive or non-finite ``window_size``, both windows set
      together, ``closed="both"`` without ``window_size``, finite decay alongside a hard
      window, or fixed state exceeding ``max_state_bytes`` (or ``max_state_bytes == 0``).
      ``fit_predict`` raises if a ``window_size`` ring exceeds ``max_state_bytes``.

    .. rubric:: Update equation

    With ``gamma = (1 + relative_accuracy) / (1 - relative_accuracy)``, each positive
    value ``x`` maps to bucket ``k = ceil(log_gamma x)`` with representative
    ``r_k = 2 * gamma**k / (1 + gamma)`` (negative values use a mirrored store; values
    within ~``2.2e-308`` of 0 use a zero counter). For row value ``y`` and weight ``w``,
    tail mass ``m`` (``p * W_t`` below 0.5, ``(1 - p) * W_t`` at or above 0.5), bucket
    weights ``c_k``, and cumulative weight ``C``:

    .. code-block:: text

        q_{p,t}  = representative of first bucket in value order with cumulative weight >= p * W_t
        es_{p,t} = (sum_{k < j} c_k * r_k + (m - C_{j-1}) * r_j) / m
        D_t     <- D_t + (y, w)             (when w > 0 and y is present)
        W_t     <- W_t + w,   S_t <- S_t + w**2

    A level is withheld as ``"level_beyond_sample"`` while Kish's effective count
    ``n_t = W_t**2 / S_t`` satisfies ``p * (n_t + 1) < 1`` or ``p * (n_t + 1) > n_t``.

    .. rubric:: Examples

    This example streams 20,000 lognormal draws and prints the final 99% quantile and
    upper-tail expected shortfall:

    .. code-block:: python

        import numpy as np
        import polars as pl
        from rheon import polars as rp

        rng = np.random.default_rng(3)
        df = pl.DataFrame({"y": rng.lognormal(0.0, 1.0, 20_000)})

        model = rp.spec.ddsketch("d", targets=["y"], quantiles=[0.25, 0.99])
        out = rp.ModelBank([model]).fit_predict(df).unnest("d")
        last = out.row(-1, named=True)
        print(f"q0.99: {last['q0.99_y']:.2f}, es0.99: {last['es0.99_y']:.2f}")

    .. code-block:: text

        q0.99: 10.18, es0.99: 14.95

    .. rubric:: See also

    - :func:`tdigest`, for rank-uniform quantiles on zero-centered or signed values.
    - :func:`dist_fit`, for parametric quantiles and expected shortfall.
    - ``rp.ops.ewm_quantile``, for a decayed or hard-window quantile window operator.

    .. rubric:: Notes

    **Exact windows and rounded decay.** Under ``window_rows`` or ``window_size``,
    exiting rows subtract their weight from their bucket and trigger an exact rebuild
    from the ring whenever an exiting weight exceeds ``2**20`` times the remaining sum,
    preventing cancellation loss. Under finite ``half_life`` or ``lam``, each row
    multiplies all live buckets by the step factor before adding itself, holding exact
    decayed sums within ``2 * k * u / (1 - 2 * k * u)`` (``u = 2**-53``, about
    ``2.2e-12`` after 10,000 rows). Series-evaluated ``log_gamma`` and ``gamma**k`` keep
    bucket indices identical across platforms, while decayed factors follow platform math
    to the last bits.

    **Sample-size gating and state size.** Under unit weights, levels ``0.25``/``0.75``
    open on row 4, ``0.05``/``0.95`` on row 20, and ``0.01``/``0.99`` on row 100. Sparse
    stores keep only occupied buckets (20 bytes per bucket, or 24 under a window): values
    spanning ``1e-5`` to ``1e5`` take at most ~1,470 buckets per store at default
    accuracy. Both quantiles and tail means stay within ``relative_accuracy`` of exact
    values, matching Python's ``ddsketch`` package within 2 ulps.
    """
    model: dict[str, Any] = {
        "type": "ddsketch",
        "quantiles": list(quantiles),
        "relative_accuracy": None
        if relative_accuracy == DDSKETCH_RELATIVE_ACCURACY
        else relative_accuracy,
        "window_rows": window_rows,
        "window_size": window_size,
        "closed": None if closed == "right" else closed,
    }
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=[], **common)
