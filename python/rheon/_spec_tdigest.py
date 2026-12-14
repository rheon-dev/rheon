"""The streaming quantile sketch's builder, :func:`tdigest`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


@_checked
def tdigest(
    name: str,
    *,
    targets: TargetList,
    quantiles: list[float],
    compression: float = 100.0,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Rank-uniform quantiles and expected shortfalls per target from a merging t-digest.

    Use it for signed or zero-centered series (returns, residuals, spreads) where
    relative-accuracy sketches lose precision near zero. Every level is read before
    learning the row so outputs stay out-of-sample, accumulating all history without
    forgetting. Use :func:`ddsketch` for decaying or hard-window quantiles, or
    :func:`dist_fit` for parametric tail fits.

    .. rubric:: Parameters

    The shared stream parameters (such as ``group`` and ``weight``) are documented in
    :mod:`rheon.spec`. ``half_life`` and ``lam`` are refused because a merging digest
    neither subtracts exiting rows nor decays min/max endpoints. Row ``weight`` sets
    centroid mass; weight-0 rows and null targets emit pre-row fields without learning.
    This model's own parameters:

    ``targets``
        One or more target columns, each maintaining its own digest per group. Required.
    ``quantiles``
        Non-empty list of unique levels in ``(0, 1)`` emitting both ``q<level>_<t>`` and
        expected shortfall ``es<level>_<t>``. Levels below 0.5 integrate the lower tail;
        levels at or above 0.5 (including the median) integrate the upper tail. Levels
        closer to 0 or 1 than ``sin(pi / compression)**2 / 2`` are refused (increase
        ``compression`` to at least ``pi / asin(sqrt(2 * p))``). Required.
    ``compression``
        Digest scale factor ``delta >= 10``, trading state size for rank accuracy.
        Default ``100.0`` (roughly 14.5 KB per target, rank error at most ``2.0e-3`` on
        100,000-row benchmarks; ``200.0`` halves rank error for twice the state).
    ``max_state_bytes``
        Maximum state size per group in bytes, checked at spec creation against each
        target's full centroid table and buffer (default ``262144``, 256 KB; at most the
        bank's ``max_total_bytes``).

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row.
    `docs/OUTPUTS.md#tdigest
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#tdigest>`_ lists every
    field's type and null conditions:

    ``q<level>_<t>``
        Per target and level: pre-row quantile. Null until Kish's effective count
        identifies the level or below ``min_weight``.
    ``es<level>_<t>``
        Per target and level: pre-row tail mean past ``q<level>_<t>`` (lower tail below
        0.5, upper tail at or above 0.5), keeping the target's own sign. Null wherever
        ``q<level>_<t>`` is null.
    ``weight_sum``
        Cumulative weight learned before the current row (no decay).
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`). Emits ``"level_beyond_sample"``
        when a level lies beyond the sample extremes.

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``features`` is passed.
    - ``ValueError`` for empty, duplicate, or out-of-range ``quantiles``, levels closer
      to 0 or 1 than ``compression`` resolves, ``compression < 10``, passing
      ``half_life`` or ``lam``, or fixed state exceeding ``max_state_bytes`` (or
      ``max_state_bytes == 0``).

    .. rubric:: Update equation

    Each target ``t`` maintains a merging t-digest ``D_t`` (Dunning and Ertl 2019, scale
    function ``k(q) = delta / (2 * pi) * asin(2 * q - 1)``), total weight ``W_t``, and
    squared-weight sum ``S_t``. With centroid means ``c_i``, masses ``m_i``, cumulative
    mass ``M``, and tail mass ``m`` (``p * W_t`` below 0.5, ``(1 - p) * W_t`` at or above
    0.5):

    .. code-block:: text

        q_{p,t}  = D_t.quantile(p)                 (read before learning row)
        es_{p,t} = (sum_{i < j} m_i * c_i + (m - M_{j-1}) * min(c_j, q_{p,t})) / m   (lower)
        es_{p,t} = (sum_{i < j} m_i * c_i + (m - M_{j-1}) * max(c_j, q_{p,t})) / m   (upper)
        D_t     <- D_t + (y, w)                    (when w > 0 and y is present)
        W_t     <- W_t + w,   S_t <- S_t + w**2

    A level is withheld as ``"level_beyond_sample"`` while Kish's effective count
    ``n_t = W_t**2 / S_t`` satisfies ``p * (n_t + 1) < 1`` or ``p * (n_t + 1) > n_t``.

    .. rubric:: Examples

    This example streams 20,000 standard-normal draws and prints the final 5% quantile
    and lower-tail expected shortfall:

    .. code-block:: python

        import numpy as np
        import polars as pl
        from rheon import polars as rp

        rng = np.random.default_rng(3)
        df = pl.DataFrame({"y": rng.standard_normal(20_000)})

        model = rp.spec.tdigest("d", targets=["y"], quantiles=[0.05, 0.95])
        out = rp.ModelBank([model]).fit_predict(df).unnest("d")
        last = out.row(-1, named=True)
        print(f"q0.05: {last['q0.05_y']:.2f}, es0.05: {last['es0.05_y']:.2f}")

    .. code-block:: text

        q0.05: -1.63, es0.05: -2.05

    .. rubric:: See also

    - :func:`ddsketch`, for relative-accuracy quantiles supporting decay or hard windows.
    - :func:`dist_fit`, for parametric quantiles and expected shortfall.
    - :func:`ew_cov`, for decayed means and variances.

    .. rubric:: Notes

    **Accuracy and tail means.** Benchmarked over 20 seeds of 100,000 normal, lognormal,
    Student-t(3), and Pareto(2.5) rows at levels 0.01, 0.05, 0.5, 0.95, and 0.99:
    maximum rank error was ``2.0e-3`` at ``compression=100`` (bounded under ``3.8e-3``)
    and ``9.3e-4`` at ``compression=200`` (under ``1.8e-3``). Centroid tail means stayed
    within 4.3% of exact expected shortfall at ``100`` and 1.2% at ``200``. Clamping the
    boundary centroid at ``q_{p,t}`` guarantees ``E[X | X <= q] <= q`` (and
    ``E[X | X >= q] >= q`` in the upper tail).

    **Extreme levels and gating.** At ``compression=100``, levels within ``4.9e-4`` of 0
    or 1 fall in the outer half of an end centroid and are refused upfront (use
    ``compression=223`` for ``0.0001``). Under unit weights, levels ``0.25``/``0.75``
    open on row 4, ``0.05``/``0.95`` on row 20, and ``0.01``/``0.99`` on row 100.

    **State size and compute.** Each target holds at most ``delta + 1`` centroids and
    ``8 * delta`` buffered rows (16 bytes each, fixed at ~14.5 KB per target at
    ``delta = 100``). Before the first merge, queries read buffered rows directly;
    afterward, each per-row read merges a temporary copy of the buffer in
    ``O(delta * log delta)`` per target.
    """
    model: dict[str, Any] = {"type": "tdigest", "quantiles": list(quantiles)}
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if compression != 100.0:
        model["compression"] = compression
    return _common(name, model, targets=targets, features=[], **common)
