"""The robust regressions' builders, :func:`huber` and :func:`quantile`: a
part of :mod:`rheon._spec` in a file of its own, keeping that one
under ``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents them with the rest.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common


@_checked
def huber(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    huber_delta: float | None = None,
    huber_scale: Literal["mad", "rms"] | None = None,
    huber_scale_half_life: float | Duration | None = None,
    ridge: float | None = None,
    ridge_factor: float | None = None,
    standardize: bool = False,
    solve_every: float | Duration | None = None,
    max_rows_between_solves: int | None = None,
    feature_sets: dict[str, list[str]] | None = None,
    ridge_scale: Literal["mean", "sum"] = "mean",
    emit_huber_scale: bool = False,
    huber_refit_rows: int | None = None,
    huber_refit_span: float | Duration | None = None,
    refit_budget: float | None = None,
    norm: Literal["huber", "tukey", "andrews", "hampel", "ramsay"] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Robust M-estimation regression on running sums that down-weights large residuals.

    Use it instead of :func:`ewridge` when outliers would distort a
    least-squares fit. Use :func:`quantile` to estimate a conditional quantile,
    or :func:`sgd` with ``loss="huber"`` when you need O(k) per-row time instead
    of O(k²).

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``lam``, ``gap_cap``,
    ``min_weight``, ``group``, ``weight``, and diagnostics) are documented in
    :mod:`rheon.spec`. ``min_weight`` counts each target's own decayed raw row
    weights (not Huber-reweighted sums) and withholds output only; each target
    also waits for one learned row per coefficient of its largest feature set
    before its first solve.

    ``targets``
        Target columns to fit independently.
    ``features``
        Feature columns used for prediction.
    ``huber_delta``
        Robustness cutoff ``delta`` in units of the residual scale ``s`` (above
        ``0``). Defaults by ``norm``: ``1.345`` for ``"huber"`` (95% Gaussian
        efficiency, matching statsmodels ``HuberT``), ``4.685`` for ``"tukey"``,
        ``1.339`` for ``"andrews"``, ``2.0`` for ``"hampel"``, and ``0.3`` for
        ``"ramsay"``. Setting ``float("inf")`` disables down-weighting (least
        squares), except under ``"ramsay"`` where ``inf`` is refused.
    ``huber_scale``
        Residual scale estimator ``s``: ``"mad"`` (the default, EW median of
        ``|e|`` divided by ``0.6745``, holding up to 50% outlier weight) or
        ``"rms"`` (EW root mean square about zero, sensitive to single extreme
        rows).
    ``huber_scale_half_life``
        Decay half-life of the residual scale ``s``, in clock units (positive,
        or ``float("inf")`` for no decay). Defaults to the spec's ``half_life``.
        A shorter memory adapts faster after a level shift at the cost of
        widening sooner during outlier bursts.
    ``ridge``
        Explicit finite non-negative ridge penalty on the mean-form Gram (in
        squared feature units when ``standardize=False``, or dimensionless when
        ``standardize=True``). When omitted with ``standardize=False`` and
        ``ridge_scale="mean"``, each slope ``i`` receives variance-relative
        penalty ``ridge_factor * c_ii`` (default ``1e-6 * c_ii``) and constant
        columns receive coefficient ``0``. With ``ridge_factor`` omitted too,
        ``c_ii`` is the feature's variance over the rows at their Huber
        weights, so one wild feature value cannot raise the penalty, and the
        solution is refined once against it (Update equation below).
    ``ridge_factor``
        Dimensionless variance-relative penalty multiplier when ``ridge`` is
        omitted (finite and positive; default ``1e-6``). A value given,
        ``1e-6`` included, takes ``c_ii`` over every row at its full weight.
        Smaller values weaken collinearity protection; larger values shrink
        slopes further toward ``0``. Refused beside ``ridge``, ``standardize=True``, or
        ``ridge_scale="sum"``.
    ``standardize``
        Scale ridge penalties by each feature's variance as in :func:`ewridge`.
        Defaults to ``False``. Refused beside ``ridge_scale="sum"``.
    ``solve_every``
        Clock interval between solves, in clock units (non-negative; ``0``
        solves every row). Defaults to :func:`ewridge`'s weight-change schedule.
    ``max_rows_between_solves``
        Maximum positive-weight rows between solves (at least ``1``). Defaults
        to ``None``.
    ``feature_sets``
        Named subsets of ``features`` fitted from the same per-target running
        sums and emitted as ``pred_<t>__<set>``. The largest feature set (first
        on ties) sets every row's Huber weight and residual scale ``s`` for all
        sets. Refused if empty, containing empty/duplicate sets, or referencing
        unknown columns.
    ``ridge_scale``
        Penalty convention as in :func:`ewridge`: ``"mean"`` (the default,
        permanent mean-scale penalty) or ``"sum"`` (fading prior matching
        :func:`rls` when ``huber_delta=float("inf")``; refused beside
        ``standardize=True`` or two or more ``feature_sets``).
    ``emit_huber_scale``
        Emit out-of-sample ``huber_scale_<t>`` (residual scale ``s`` after the
        row's decay and before learning the row). Null until ``s > 0`` or on
        skipped rows. Defaults to ``False``.
    ``huber_refit_rows``
        Positive-weight learned rows per target buffered for a one-time exact
        IRLS refit before continuing online. When omitted (``None``, the
        default), the refit is adaptive: it tries at ``max(2k, 16)`` rows
        (``k`` coefficients) and at each doubling, keeping the first fit whose
        leverages (scaled by the M-estimate variance in units of ``s``) stay at
        most ``1/16`` (or at most ``1/32`` for 95% of rows), whose effective
        count reaches at least ``16 * k``, and whose split-half fits agree
        under a 5% chi-squared test—or the last try fitting inside
        ``max_state_bytes``. If ``max_state_bytes`` holds fewer than ``2 * k``
        rows, refit is disabled with a readiness warning. Explicit counts run
        up to ``2**20``; set ``0`` to disable buffering for lowest latency and
        memory. Refused beside ``huber_refit_span``, ``ridge_scale="sum"``, or
        ``huber_delta=float("inf")``.
    ``huber_refit_span``
        Clock-span counterpart to ``huber_refit_rows``, in clock units (finite
        and positive). Buffers rows from each target's first learned row through
        the first row at least ``huber_refit_span`` later (waiting if the buffer
        has zero residual scale) and checks memory live against
        ``max_state_bytes``. Refused beside ``huber_refit_rows``.
    ``refit_budget``
        Total memory cap in MiB across all groups' refit buffers (positive, or
        ``float("inf")`` for unlimited; default ``320``). Groups exceeding the
        cap keep one-pass learning (counted in ``bank.summary()``'s
        ``refit_given_up`` with one readiness warning).
    ``norm``
        M-estimator weight function of ``u = |e| / s``: ``"huber"`` (the
        default, monotone ``min(1, delta / u)``), or a redescending norm
        matching ``statsmodels.robust.norms``: ``"tukey"`` (biweight),
        ``"andrews"`` (wave), ``"hampel"`` (three-part), or ``"ramsay"``.
        Redescending norms warm-start refits from a Huber fit and reject extreme
        rows with zero weight while still feeding ``s``; pair them with a finite
        ``half_life`` or ``huber_scale_half_life`` if the level can shift.
    ``max_state_bytes``
        Maximum refit-buffer memory per group in bytes under
        ``huber_refit_span`` or the adaptive default (default ``262_144``, 256
        KB; bounded by the bank's ``max_total_bytes``). Under the span, emits a
        readiness warning past half the cap and raises an error past the cap.

    .. rubric:: Output

    One output column named after the spec, containing these fields per row
    (see `docs/OUTPUTS.md#huber
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#huber>`_ for
    full dtypes and null conditions):

    ``pred_<t>``, ``resid_<t>``
        Per-target out-of-sample prediction and ``y - pred_<t>`` (suffixed
        ``__<set>`` under multiple ``feature_sets``).
    ``weight_sum``
        Accumulated weight before the row and before its decay.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`).
    ``huber_scale_<t>``
        Emitted when ``emit_huber_scale=True``: pre-row residual scale ``s``.
    ``coef``
        Flat ``List(Float64)`` of coefficients per target (and feature set),
        intercept first when ``fit_intercept=True`` (:func:`coef_index`).
    ``support_coef``
        Per-coefficient data share ``1 - ridge * (S^-1)_jj`` on ``coef`` rows,
        or ``1 - ridge^2 * (S^-2)_jj`` at the default ridge, whose solve is
        refined (:mod:`rheon.spec`; null for features outside a feature set).

    Additional fields appear when diagnostic switches are enabled
    (:mod:`rheon.spec`).

    .. rubric:: Raises

    Raises standard spec validation errors (:mod:`rheon.spec`), plus
    ``ValueError`` for non-positive ``huber_delta`` (or ``inf`` under
    ``norm="ramsay"``), unknown ``norm`` or ``huber_scale``, non-positive
    ``huber_scale_half_life``, invalid ``ridge``/``ridge_factor``/``ridge_scale``
    combinations, negative ``solve_every``, ``max_rows_between_solves < 1``,
    invalid ``feature_sets``, invalid ``huber_refit_rows``/``huber_refit_span``
    (including positive refit beside ``ridge_scale="sum"`` or
    ``huber_delta=float("inf")``), or non-positive ``refit_budget``.

    .. rubric:: Update equation

    For each target and row with out-of-sample residual ``e = y - pred``,
    cutoff ``d = huber_delta``, pre-row residual scale ``s``, ``u = |e| / s``,
    and row weight ``w``:

    .. code-block:: text

        w_robust = 1              if |e| <= d * s   (for norm="huber")
                 = d * s / |e|    otherwise
        ewridge running-sums update for this target with weight w * w_robust

    Under redescending norms, ``w_robust`` is ``(1 - (u / d)^2)^2`` for
    ``"tukey"`` (``u <= d``), ``sin(u / d) / (u / d)`` for ``"andrews"``
    (``u <= pi * d``), three-part Huber-to-zero for ``"hampel"`` (cuts ``d``,
    ``2d``, ``4d``), and ``exp(-d * u)`` for ``"ramsay"``. Until ``s > 0``, no
    row is down-weighted.

    With both ``ridge`` and ``ridge_factor`` omitted and
    ``standardize=False``, a solve takes one step of iterative refinement
    against the penalty. ``C`` is the centered Gram in units of each feature's
    spread over the rows at weight ``w * w_robust``, ``r`` its cross-moment
    and ``f = 1e-6``:

    .. code-block:: text

        b1   = (C + f * I)^(-1) * r
        beta = b1 + f * (C + f * I)^(-1) * b1

    Such a solve also gives the size of its own error, as :func:`quantile`'s
    does. A residual within it counts as 0, and while the median one does, as
    on a target that repeats one value on most rows, no row is down-weighted.

    .. rubric:: Examples

    Compare :func:`huber` against :func:`ewridge` when 5% of rows carry +50
    one-sided outliers:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        x = rng.standard_normal(5_000)
        y = 1.0 + 2.0 * x + 0.5 * rng.standard_normal(5_000)
        y[(x > 0) & (rng.random(5_000) < 0.1)] += 50.0
        pl.DataFrame({"x": x, "y": y}).write_parquet("outliers.parquet")

        common = dict(targets=["y"], features=["x"], half_life=float("inf"))
        bank = rp.ModelBank([
            rp.spec.huber("hub", **common),
            rp.spec.ewridge("ls", **common),
        ])
        bank.fit(pl.scan_parquet("outliers.parquet"))
        print("the true slope: 2.00")
        for r in bank.coef().filter(pl.col("term") == "x").iter_rows(named=True):
            print(f"{r['spec']}: slope {r['coef']:.2f}")

    .. code-block:: text

        the true slope: 2.00
        hub: slope 2.05
        ls: slope 4.10

    .. rubric:: See also

    - :func:`ewridge` for ordinary least squares on running sums.
    - :func:`quantile` for conditional quantile regression sharing the same MAD
      scale sketch and refit design.
    - :func:`sgd` with ``loss="huber"`` for O(k) per-row Huber updates.
    - `docs/explanation/robust-scale.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/explanation/robust-scale.md>`_

    .. rubric:: Notes

    **MAD vs. RMS scale and level shifts.** Under default ``huber_scale="mad"``,
    ``s`` is tracked by a bounded DDSketch per target (at most 16 octaves
    around the median, ~9 KB per target, within 0.78% of the exact weighted
    median), providing a 50% breakdown point against one-sided outliers and
    matching statsmodels ``RLM`` closely. While the refit buffer waits, ``s``
    uses the exact weighted median and then anchors the sketch unit at the
    converged scale so rescaling targets leaves fits equivariant.
    ``huber_scale="rms"`` avoids sketch overhead at the cost of outlier
    sensitivity. Because a robust scale initially treats rows after an abrupt
    level shift as outliers, set a shorter ``huber_scale_half_life`` when fast
    adaptation to level shifts matters.

    **Dependent features.** A system whose diagonally scaled condition estimate
    reaches ``3 * k * gamma_{3k+1} * ||H^-1||_1 >= 1`` (``gamma_m = m u / (1 -
    m u)``, ``u = 2^-53``) keeps no digit. It is solved as ``A + eps *
    diag(A)`` for the first ``eps`` of ``1e-12, 1e-9, 1e-6, 1e-3`` inside that
    limit, and counted in :meth:`rheon.polars.ModelBank.solve_failures`, so an
    exact duplicate is fitted as one feature. Rows are withheld with
    ``withheld_reason = "ill_conditioned"`` where the raise moves the fit by
    more than a tenth of a standard error: one step of refinement ``d = (A +
    R)^-1 R beta``, ``R = eps * diag(A)``, lowers the weighted squares by
    ``rise = sum_i R_ii d_i (beta_i + d_i)``, and the target is withheld where
    ``rise * (n - p) > 0.01 * p * s^2``, ``n`` the Kish size of its rows,
    ``p`` the unknowns, and ``s`` the residual scale. The model keeps learning
    while it withholds.

    **Initial IRLS refit and memory.** Pure one-pass weights can lock in early
    outlier distortion when decay is off. When the adaptive check,
    ``huber_refit_rows``, or ``huber_refit_span`` finishes, IRLS refits the
    buffered rows with decayed weights until fitted values move by at most
    ``1e-10 * s`` (or 200 passes), then rebuilds the target's running sums and
    scale sketch. Pass ``huber_refit_rows=0`` to skip buffering altogether.
    Each buffered row takes ``(features + 10) * 8`` bytes under MAD
    (``(features + 4) * 8`` under RMS); against ``refit_budget``, each group
    reserves ``(features + 26) * 8`` bytes per row per target per instance
    under MAD. Under ``embargo`` or formula targets, each row's Huber weight is
    computed when the row is learned, keeping ``coef`` identical to an
    undelayed run shifted by the embargo.
    """
    model: dict[str, Any] = {
        "type": "huber",
        "huber_delta": huber_delta,
        "huber_scale": huber_scale,
        "huber_scale_half_life": huber_scale_half_life,
        "ridge": ridge,
        "ridge_factor": ridge_factor,
        "standardize": standardize,
        "solve_every": solve_every,
        "max_rows_between_solves": max_rows_between_solves,
        # `{}` is written as `[]`, which the Rust side refuses by name, as
        # `ewridge`'s is.
        "feature_sets": (
            [[k, list(v)] for k, v in feature_sets.items()] if feature_sets is not None else None
        ),
        # Written only away from their defaults, which the Rust spec skips.
        "ridge_scale": None if ridge_scale == "mean" else ridge_scale,
        "emit_huber_scale": True if emit_huber_scale else None,
        "huber_refit_rows": huber_refit_rows,
        "huber_refit_span": huber_refit_span,
        "refit_budget": refit_budget,
        "norm": norm,
    }
    # Written only when given: the Rust spec skips them when absent.
    skipped = _SKIPPED_WHEN_ABSENT["huber"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    return _common(name, model, targets=targets, features=features, **common)


@_checked
def quantile(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    quantile: float,
    ridge: float | None = None,
    ridge_factor: float | None = None,
    standardize: bool = False,
    solve_every: float | Duration | None = None,
    max_rows_between_solves: int | None = None,
    quantile_eps: float | None = None,
    quantile_refit_rows: int | None = None,
    quantile_refit_span: float | Duration | None = None,
    refit_budget: float | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Conditional quantile regression on running sums by smoothed check-loss Newton steps.

    Use it for a conditional median resistant to outliers or for conditional
    tails such as the 0.9 quantile of returns. Use :func:`huber` for a robust
    mean, :func:`expectile` for a tail weighted by exceedance magnitude, or
    :func:`sgd` with ``loss="quantile"`` for O(k) per-row time instead of O(k²).

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``lam``, ``gap_cap``,
    ``min_weight``, ``group``, ``weight``, and diagnostics) are documented in
    :mod:`rheon.spec`. ``min_weight`` checks each target's own decayed raw row
    weights (not band weight) and withholds output only; each target waits for
    two learned rows or so per coefficient, by Kish's size of their weights,
    before its first prediction (``not_identified`` until then).

    ``targets``
        Target columns to fit independently.
    ``features``
        Feature columns used for prediction.
    ``quantile``
        Target quantile level ``tau`` strictly in ``(0, 1)`` (required; ``0.5``
        fits the conditional median).
    ``ridge``
        Explicit finite non-negative ridge penalty on the mean-form Gram (in
        squared feature units when ``standardize=False``, or dimensionless when
        ``standardize=True``). When omitted with ``standardize=False``, each
        slope ``i`` receives variance-relative penalty ``ridge_factor * c_ii``
        (default ``1e-6 * c_ii``) and constant columns receive coefficient
        ``0``. With ``ridge_factor`` omitted too, ``c_ii`` is the feature's
        variance over the rows at the curvature each brings the fit, so one
        wild feature value cannot raise the penalty, and the solution is
        refined once against it (Update equation below).
    ``ridge_factor``
        Dimensionless variance-relative penalty multiplier when ``ridge`` is
        omitted (finite and positive; default ``1e-6``). A value given,
        ``1e-6`` included, takes ``c_ii`` over every row at its full weight.
        Smaller values weaken collinearity protection; larger values shrink
        slopes further toward ``0``. Refused beside ``ridge`` or ``standardize=True``.
    ``standardize``
        Scale ridge penalties by each feature's variance as in :func:`ewridge`.
        Defaults to ``False``.
    ``solve_every``
        Clock interval between solves, in clock units (non-negative; ``0``
        solves every row). Defaults to :func:`ewridge`'s weight-change schedule.
    ``max_rows_between_solves``
        Maximum positive-weight rows between solves (at least ``1``). Defaults
        to ``None``.
    ``quantile_eps``
        Explicit lower floor on the uniform-kernel smoothing band half-width in
        units of the centered MAD residual scale ``s`` (finite and positive).
        When omitted (``None``, the default), the band is as wide as the rows
        in hand call for and shrinks as they grow (Update equation below), with
        a numerical floor of ``1e-6``. Pass a positive value to hold a fixed
        smoothing floor.
    ``quantile_refit_rows``
        Positive-weight learned rows per target buffered for a one-time exact
        smoothed check-loss refit before continuing online. Unlike :func:`huber`'s
        adaptive default, defaults to ``max(500, 10 * features)`` up to 100
        features and off above 100. Explicit positive counts must be at least
        three rows per coefficient and at most ``2**20``; set ``0`` to disable
        buffering (faster startup, noisier early level estimates). Refused
        beside ``quantile_refit_span``.
    ``quantile_refit_span``
        Clock-span counterpart to ``quantile_refit_rows``, in clock units
        (finite and positive). Buffers rows from each target's first learned row
        through the first row at least ``quantile_refit_span`` later (once at
        least three rows per coefficient are collected) and checks memory live
        against ``max_state_bytes``. Refused beside ``quantile_refit_rows``.
    ``refit_budget``
        Total memory cap in MiB across all groups' refit buffers (positive, or
        ``float("inf")`` for unlimited; default ``320``). Groups exceeding the
        cap keep one-pass learning (counted in ``bank.summary()``'s
        ``refit_given_up`` with one readiness warning).
    ``max_state_bytes``
        Maximum refit-buffer memory per group in bytes under
        ``quantile_refit_span`` (default ``262_144``, 256 KB; bounded by the
        bank's ``max_total_bytes``). Emits a readiness warning past half the cap
        and raises an error past the cap.

    .. rubric:: Output

    One output column named after the spec, containing these fields per row
    (see `docs/OUTPUTS.md#quantile
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#quantile>`_
    for full dtypes and null conditions):

    ``pred_<t>``, ``resid_<t>``
        Per-target out-of-sample quantile prediction and signed residual
        ``y - pred_<t>``. Once converged, about a fraction ``tau`` of the
        residuals are negative on average over rows, not at each feature value
        where the noise's shape varies with the features.
    ``weight_sum``
        Accumulated weight before the row and before its decay.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`).
    ``coef``
        Flat ``List(Float64)`` of coefficients per target, intercept first when
        ``fit_intercept=True`` (:func:`coef_index`). The intercept includes the
        level the prediction is served with (below), which moves between solves
        too.
    ``support_coef``
        Per-coefficient data share ``1 - ridge * (S^-1)_jj`` on ``coef`` rows,
        or ``1 - ridge^2 * (S^-2)_jj`` at the default ridge, whose solve is
        refined (:mod:`rheon.spec`).

    Additional fields appear when diagnostic switches are enabled
    (:mod:`rheon.spec`).

    .. rubric:: Raises

    Raises standard spec validation errors (:mod:`rheon.spec`), ``TypeError`` if
    ``quantile`` is omitted, and ``ValueError`` for ``quantile`` outside
    ``(0, 1)``, non-positive or non-finite ``quantile_eps``,
    ``quantile_refit_rows`` below three rows per coefficient (other than ``0``)
    or above ``2**20``, invalid or conflicting ``quantile_refit_span``,
    non-positive ``refit_budget``, invalid ``ridge``/``ridge_factor``, negative
    ``solve_every``, or ``max_rows_between_solves < 1``.

    .. rubric:: Update equation

    One Newton step per row on the uniform-kernel smoothed check loss, using
    the fit's own out-of-sample residual ``e``, centered MAD residual scale
    ``s``, band half-width ``h = w_h * s``, band system ``A``, centered
    deviation ``u``, design vector ``z = [1, x]``, and score
    ``psi(e) = tau_h - 1{e < 0}``:

    .. code-block:: text

        |e| <  h:  least-squares row into band Gram at weight w / (2 * w_h)
                   with target y + 2h * (tau_h - 0.5)
        |e| >= h:  no weight added to band Gram; add w * s * psi(e) * z to
                   cross-moment (step capped at |e| / (1 + u' * A^(-1) * u))

    If a row outside the band moves a feature with no spread in the band, it
    enters the band Gram at weight ``w * s * |psi(e)| / |e|`` and target ``y``,
    and that target is solved immediately.

    With both ``ridge`` and ``ridge_factor`` omitted and
    ``standardize=False``, each row also has a curvature ``c``, the secant of
    its score from ``t0 = -2h * (tau_h - 0.5)``, where the smoothed score is
    0. ``W`` is the band Gram's weight:

    .. code-block:: text

        c = w / (2 * w_h)                |e| <  h
          = w * s * psi(e) / (e - t0)    |e| >= h

        the penalty's c_ii: each feature's variance over the rows at weight c
        c * (1 + u' * A^(-1) * u) / W > 1 with |e| >= h:  the row's own step
            would pass its target, so it enters the band Gram at weight c with
            target y - t0, and its target is solved immediately
        b1   = A^(-1) * r,  r the cross-moment in A's units,  f = 1e-6
        beta = b1 + f * A^(-1) * b1

    So a wild feature value enters the penalty only as far as the band Gram
    holds it, and the refinement leaves the square of the penalty's shrinkage.

    Each such solve also gives the size ``eps`` of its own error, for a row one
    scale ``s_i`` from the features' means ``m_i``. With ``d = beta - b1`` and
    ``u = 2^-53``, ``b_i`` and ``s_i`` in the features' own units:

    .. code-block:: text

        eps = |f * A^(-1) * d|_1 + (3k + 1) * u * |d|_1 / f
              + (2k + 2) * u * (|mean(y)| + sum |b_i| * (s_i + 2 * |m_i|))
        eps = 0  where  |f * A^(-1) * d|_1^2 > f * |d|_1^2:  the penalty shapes
                 the fit, and what it holds back is no rounding

    A residual within ``eps`` counts as 0, as those of a target that repeats
    one value on most rows do. Where ``s`` is no larger, it is read from the
    distance ``a`` between the fit and its level: next to nothing for ``|a| <=
    eps``, and ``|a| / w_h`` otherwise, at which the band reaches the level.
    The band is also drawn there while it holds fewer than about ``2k`` rows
    and ``|a|`` is past ``h`` and within the residuals' root mean square.

    With ``k`` coefficients, ``n = (sum v)^2 / sum v^2`` Kish's size of the
    rows' decayed weights ``v``, ``Phi`` and ``phi`` the standard normal's
    distribution and density, and ``q = Phi^-1(tau)``:

    .. code-block:: text

        w_h     = max(quantile_eps, min(1, w_n), w_need)
        w_n     = (3k / (q_e^2 * phi(q_e) * n))^(1/3),   q_e = max(|q|, sqrt(2))
        w_need  : n * (Phi(c + w) - Phi(c - w)) = rows a fit needs, about 2k
        c = c(w): the mean of Phi over [c - w, c + w] is tau
        tau_h   = the mean of Phi over [q - w_h, q + w_h]

    A row is an ordinary least-squares row instead while there is no such band:
    until the decayed count of rows reaches about ``2k``, while the band that
    holds its rows would shift the fit by more than two of its standard errors
    (``|c(w_need) - q| > 2 * sqrt(k * tau * (1 - tau) / n) / phi(q)``), while
    ``s == 0``, and whenever the band Gram holds fewer than one row per
    coefficient.

    The served prediction adds a residual level correction. While refit rows
    are buffered, the exact weighted residual quantile ``Q_tau`` over
    ``r_i = y_i - z_i' * beta`` (averaged over one row's weight ``2c`` around
    ``tau``) adjusts ``pred`` (with ``n > k + 1`` and matching sign on ``d``):

    .. code-block:: text

        pred   = z' * beta + share * Q_tau / (1 - k / n)
        share  = max(0, 1 - tau * (1 - tau) / (n * d^2)),   d = F(0) - tau
        Q_tau  = mean of weighted u-quantile of r_i over [tau - c, tau + c],
                 c = min(1 / (2n), tau, 1 - tau)

    After buffering finishes, a signed quantile sketch tracks shifted residuals
    ``e + omega`` (where ``omega`` accumulates ``(b0' - b0) + (b' - b)' * x_mean``
    at each solve) at leverage-capped weights ``v = w * min(1, 1 / (s * d2))``
    (``s = w / W_total``, ``d2 = sum_i (x_i - x_mean_i)^2 / Var(x_i)``),
    serving ``pred = z' * beta + Q_tau - omega`` while learning from
    ``z' * beta``. A martingale tracker ages the level sketch whenever the
    observed sign share departs from ``tau``:

    .. code-block:: text

        W <- max(1, W * (1 + u * (f - 1))),   u = v / max_v_kept
        f  = p_hat / p0  (if y < pred)  else  (1 - p_hat) / (1 - p0)
        p0 = (tau * m + 1/2) / (m + 1)
        when W > n / 0.05: age sketch weight to rows since W was last 1

    While the level is calibrated on independent signs, resets occur at most
    once in ``20 * n`` rows.

    .. rubric:: Examples

    Fit the 0.9 conditional quantile of a linear stream with standard normal
    noise (true intercept ``1 + 1.28 = 2.28``, true slope ``2.00``):

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(4)
        x = rng.standard_normal(20_000)
        y = 1.0 + 2.0 * x + rng.standard_normal(20_000)
        pl.DataFrame({"x": x, "y": y}).write_parquet("tail.parquet")

        q90 = rp.spec.quantile(
            "q90", targets=["y"], features=["x"], half_life=float("inf"), quantile=0.9
        )
        bank = rp.ModelBank([q90])
        bank.fit(pl.scan_parquet("tail.parquet"))
        print("the true line: intercept 2.28, slope 2.00")
        c = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
        print(f"found: intercept {c['intercept']:.2f}, slope {c['x']:.2f}")

    .. code-block:: text

        the true line: intercept 2.28, slope 2.00
        found: intercept 2.29, slope 1.98

    .. rubric:: See also

    - :func:`huber` for robust mean regression using unsigned MAD scale.
    - :func:`expectile` for asymmetric least-squares tail regression.
    - :func:`ewridge` for ordinary least squares on running sums.
    - :func:`sgd` with ``loss="quantile"`` for O(k) per-row updates.

    .. rubric:: Notes

    **Smoothed Newton step and scale.** Reweighting by check-loss secants
    ``psi(e) / e`` stalls near zero residuals, whereas the uniform-kernel
    smoothed loss provides constant curvature ``1 / (2h)`` inside ``|e| < h``
    and converges closely to ``statsmodels.QuantReg``. The centered MAD scale
    ``s = Q_0.5(|e - Q_0.5(e)|) / Phi^-1(3/4)`` is tracked by a bounded signed
    quantile sketch (exact while buffering), giving shift invariance at tail
    quantiles and a 50% breakdown point. Bandwidth ``w_n`` minimizes
    asymptotic squared prediction error (Kaplan and Sun 2017), ``w_need``
    keeps enough weight in the band for a non-singular Hessian, and ``tau_h``
    debiases the smoothed solution under Gaussian noise; dividing each row's
    Newton equation by ``2 * w_h`` keeps unit objective weight as ``w_h``
    shrinks.

    **Least-squares fallback, level correction, and regime shifts.** When
    decayed Kish size stays below the band minimum (for instance under a short
    ``half_life`` in a deep tail, where Kish size caps near
    ``2.9 * half_life / d`` and decayed count near ``1.44 * half_life / d``),
    rows update as ordinary least squares and the residual level correction
    delivers marginal ``tau`` coverage (yielding parallel lines across ``tau``
    if noise is heteroscedastic). With no ``half_life``, the martingale level
    reset still recovers from target level shifts within hundreds of rows; pass
    a finite ``half_life`` when slopes also drift. With ``fit_intercept=False``,
    ``pred_<t>`` includes the level correction while ``coef`` omits it.

    **Readiness and withheld rows.** Predictions are withheld as
    ``not_identified`` until Kish's size reaches about ``2k`` rows; a
    ``half_life`` below ``~0.71 * k`` rows warns via
    :class:`~rheon.ReadinessWarning` because it never reaches readiness. Under
    highly unequal weights, a single heavy row can briefly drop Kish's size
    below ``2k`` and emit a null row.

    **Dependent features.** A system whose diagonally scaled condition estimate
    reaches ``3 * k * gamma_{3k+1} * ||H^-1||_1 >= 1`` (``gamma_m = m u / (1 -
    m u)``, ``u = 2^-53``) keeps no digit. It is solved as ``A + eps *
    diag(A)`` for the first ``eps`` of ``1e-12, 1e-9, 1e-6, 1e-3`` inside that
    limit, and counted in :meth:`rheon.polars.ModelBank.solve_failures`, so an
    exact duplicate is fitted as one feature. Rows are withheld with
    ``withheld_reason = "ill_conditioned"`` where the raise moves the fit by
    more than a tenth of a standard error: one step of refinement ``d = (A +
    R)^-1 R beta``, ``R = eps * diag(A)``, lowers the weighted squares by
    ``rise = sum_i R_ii d_i (beta_i + d_i)``, and the target is withheld where
    ``rise * (n - p) > 0.01 * p * V``, ``n`` the Kish size of its rows and
    ``p`` the unknowns. ``V / n`` is a fitted value's variance per unit of
    leverage, ``V = tau * (1 - tau) / f^2`` and at least ``s^2``, with ``f``
    the residuals' density at the fit as the band reads it. The first rows are
    learned by least squares, whose variance is above ``s^2`` when errors are
    heavy-tailed, so until the initial refit nearly dependent features are
    then withheld more often than the errors require. The model keeps learning
    while it withholds.

    **Initial refit, sketch trade-off, and memory.** While rows are buffered,
    ``Q_tau`` is computed exactly by scanning the buffer on each prediction
    (slower per row until the refit fires); after the refit, a second signed
    quantile sketch tracks the level within ~2.2% of residual distance.
    Setting ``quantile_refit_rows=0`` skips the buffer scan for maximum
    throughput at the cost of noisier early level estimates. When
    ``quantile_refit_rows`` (or ``quantile_refit_span``) triggers, damped
    Newton steps minimize ``sum(v_i * rho_h(r_i))`` plus ridge to
    ``1e-10 * s`` (or 200 passes), falling back to a full-Gram majorizer step
    if the band has fewer than ``k`` rows, then rebuild the running sums and
    both signed sketches. Buffered rows take ``(features + 10) * 8`` bytes per
    target (``(features + 26) * 8`` reserved against ``refit_budget`` per
    target per instance).
    """
    model: dict[str, Any] = {
        "type": "quantile",
        "quantile": quantile,
        "ridge": ridge,
        "ridge_factor": ridge_factor,
        "standardize": standardize,
        "solve_every": solve_every,
        "max_rows_between_solves": max_rows_between_solves,
        "quantile_eps": quantile_eps,
        "quantile_refit_rows": quantile_refit_rows,
        "quantile_refit_span": quantile_refit_span,
        "refit_budget": refit_budget,
    }
    # Written only when given: the Rust spec skips them when absent.
    skipped = _SKIPPED_WHEN_ABSENT["quantile"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    return _common(name, model, targets=targets, features=features, **common)
