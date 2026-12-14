"""The isotonic regression's builder, :func:`isotonic`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


@_checked
def isotonic(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    increasing: bool = True,
    y_min: float | None = None,
    y_max: float | None = None,
    out_of_bounds: Literal["nan", "clip"] = "nan",
    window_rows: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Monotone isotonic regression of each target on a single feature.

    Use it as an online monotone calibrator (for example, mapping a raw score to
    a probability) matching scikit-learn's ``IsotonicRegression`` on prior rows.
    For a continuous feature, pass a hard window (``window_rows`` or
    ``window_size``) or round the feature beforehand with Polars (such as
    ``pl.col("score").round(3)``) so distinct values stay within
    ``max_state_bytes``. Use :func:`marginal` for a non-monotone 1D curve or
    :func:`ew_class` for multi-feature classification.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``lam``, ``gap_cap``,
    ``group``, ``weight``, ``min_weight``, and diagnostics) are documented in
    :mod:`rheon.spec`. Omitting ``half_life`` and ``lam`` weights every row
    equally (matching scikit-learn). Scaling all row weights changes only
    ``weight_sum``; weight-``0`` rows and null targets are predicted without
    learning or entering a hard window.

    ``targets``
        Target columns to calibrate independently against the feature.
    ``features``
        Single-element list naming the feature column each target is a monotone
        function of.
    ``increasing``
        Fit a non-decreasing function when ``True`` (the default) or a
        non-increasing function when ``False``.
    ``y_min``, ``y_max``
        Optional finite lower and upper bounds clamping fitted predictions,
        requiring ``y_min <= y_max``. Defaults to ``None`` (unclipped).
    ``out_of_bounds``
        Behavior when a row's feature lies outside the learned feature range:
        ``"nan"`` (the default, withholding the prediction as
        ``not_identified``) or ``"clip"`` (evaluating at the nearest fitted
        endpoint, usually preferred for calibration).
    ``window_rows``
        Hard window keeping only the last ``window_rows`` positive-weight rows.
        Size is checked against ``max_state_bytes`` when the spec is built.
        Refused beside ``window_size``. Defaults to ``None``.
    ``window_size``
        Hard window keeping rows within this age in clock units (rows without a
        ``clock``, or a duration on a temporal clock). May be combined with
        ``half_life`` to apply exponential decay inside the hard window. Checked
        live against ``max_state_bytes``. Refused beside ``window_rows``.
        Defaults to ``None``.
    ``closed``
        Boundary inclusion for ``window_size``, matching Polars
        ``rolling_sum_by(closed=)``: ``"right"`` (the default, excluding rows
        at exact age ``window_size``) or ``"both"`` (including them; refused
        without ``window_size``).
    ``max_state_bytes``
        Maximum state size per group in bytes, defaulting to ``262_144``
        (256 KB) and bounded by the bank's ``max_total_bytes``. Emits a
        readiness warning past half the cap and raises an error if a row would
        exceed it; resuming under a larger cap continues cleanly.

    .. rubric:: Output

    One output column named after the spec, containing these fields per row
    (see `docs/OUTPUTS.md#isotonic
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#isotonic>`_
    for full dtypes and null conditions):

    ``pred_<t>``
        Monotone prediction for target ``<t>`` evaluated before learning the
        row. Null before the first learned row, or outside the learned range
        under ``out_of_bounds="nan"``.
    ``resid_<t>``
        Observed target minus ``pred_<t>``.
    ``weight_sum``
        Accumulated weight of learned rows (or hard-window rows) before the row.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`). ``withheld_reason`` is
        ``"not_identified"`` when no rows are learned yet or an out-of-range
        feature is withheld under ``out_of_bounds="nan"``.

    .. rubric:: Raises

    Raises standard spec validation errors (:mod:`rheon.spec`), plus
    ``ValueError`` when ``features`` does not have length 1, ``y_min`` or
    ``y_max`` is non-finite or ``y_min > y_max``, ``out_of_bounds`` is neither
    ``"nan"`` nor ``"clip"``, ``window_rows < 1``, ``window_size`` is not
    finite and positive, both windows are set, ``closed="both"`` is set without
    ``window_size``, ``max_state_bytes < 1``, or ``window_rows`` exceeds
    ``max_state_bytes``. ``fit_predict`` raises if live state exceeds
    ``max_state_bytes``.

    .. rubric:: Update equation

    For target ``t`` and previously learned rows ``(x_i, y_i, w_i)`` with decay
    factors ``d_i`` (``1`` when decay is off):

    .. code-block:: text

        f_t  = argmin_f  sum_i w_i * d_i * (y_i - f(x_i))^2
               subject to f non-decreasing in x (or non-increasing if increasing=False)
        f_t  <- min(max(f_t, y_min), y_max)
        pred = f_t(x), linearly interpolated between the nearest fitted x values

    .. rubric:: Examples

    Calibrate a score whose true probability equals its square after 20,000
    rows:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        score = rng.uniform(0.0, 1.0, 20_000).round(2)
        y = (rng.uniform(0.0, 1.0, 20_000) < score**2).astype(float)
        frame = pl.DataFrame({"score": score, "y": y})
        frame.write_parquet("scores.parquet")

        model = rp.spec.isotonic(
            "cal", targets=["y"], features=["score"], out_of_bounds="clip"
        )
        bank = rp.ModelBank([model])
        bank.fit(pl.scan_parquet("scores.parquet"))
        probe = pl.DataFrame({"score": [0.2, 0.5, 0.9], "y": [None] * 3})
        out = bank.predict(probe).unnest("cal")
        print([round(p, 2) for p in out["pred_y"]])

    .. code-block:: text

        [0.05, 0.23, 0.8]

    .. rubric:: See also

    - :func:`marginal` for a non-monotone 1D relationship against a feature.
    - :func:`ew_class` for probability estimates from multiple features.
    - `docs/how-to/calibrate-a-score-with-isotonic-regression.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/calibrate-a-score-with-isotonic-regression.md>`_

    .. rubric:: Notes

    **Exact pooling and local repair.** Rows with identical feature values are
    pooled by summing weights and weighted targets (only exact ties are pooled,
    not values within ``1e-15``). Pool-adjacent-violators (PAV) merges adjacent
    blocks that violate monotonicity into their weighted mean, and predictions
    interpolate linearly between neighboring blocks (matching ``numpy.interp``
    and scikit-learn within a few ulps of block-sum rounding). On each new row,
    only the block containing the row's feature value is re-pooled and merged
    with neighbors as needed, leaving untouched blocks intact.

    **State layout and memory.** Without a hard window, each target stores one
    entry per distinct feature value (40 bytes each); rounding to 3 decimals on
    ``[0, 1]`` caps this at 1,001 entries. Under a hard window, the state stores
    the active window rows. Under decay, weights are scaled from a shifting clock
    origin moved every 128 half-lives so individual entries are never rescaled
    every row.
    """
    model: dict[str, Any] = {
        "type": "isotonic",
        "increasing": None if increasing else False,
        "y_min": y_min,
        "y_max": y_max,
        "out_of_bounds": None if out_of_bounds == "nan" else out_of_bounds,
        "window_rows": window_rows,
        "window_size": window_size,
        "closed": None if closed == "right" else closed,
    }
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)
