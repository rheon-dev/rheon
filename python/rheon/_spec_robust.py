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
        columns receive coefficient ``0``.
    ``ridge_factor``
        Dimensionless variance-relative penalty multiplier when ``ridge`` is
        omitted (finite and positive; default ``1e-6``). Smaller values weaken
        collinearity protection; larger values shrink slopes further toward
        ``0``. Refused beside ``ridge``, ``standardize=True``, or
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
        IRLS refit before continuing online. Unset, the refit is adaptive: it
        runs at ``max(2k, 16)`` rows (``k`` coefficients) and at each doubling,
        and the first run whose rows determine the fit is kept -- every row's
        leverage, times the M-estimate's variance in units of ``s``, at most
        1/16 (or all but one row in 20 at most 1/32), with an effective count
        of at least 16 rows a coefficient, and the rows before and since the
        last run, fit apart, agreeing within a chi-square test at 5% -- or
        the last the group's ``max_state_bytes`` holds. Off, with one readiness warning, where that
        is under two rows a coefficient. Maximum ``2**20``; set ``0`` to
        disable. Refused beside ``huber_refit_span``, ``ridge_scale="sum"``,
        or ``huber_delta=float("inf")``.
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
        Per-coefficient data share ``1 - ridge * (S^-1)_jj`` on ``coef`` rows
        (:mod:`rheon.spec`; null for features outside a feature set).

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

    **MAD scale sketch and accuracy.** Under ``huber_scale="mad"``, ``s`` is
    estimated via a bounded DDSketch per target (at most 16 octaves around the
    median, ~9 KB per target, 14–17 ns per row, within 0.78% of the exact
    weighted median). While a target's refit buffer waits, ``s`` is read as the
    exact weighted median of buffered residuals; the refit then anchors the
    sketch unit at the converged median so rescaling targets leaves fits
    equivariant. On ``y = 1000 + 2x + 0.5*eps`` over 20,000 rows with +50
    one-sided outliers (median slope across 5 seeds):

    .. list-table::
       :header-rows: 1

       * - outliers
         - least squares
         - ``"mad"``
         - ``"rms"``
         - statsmodels ``RLM``
       * - 1%
         - 2.415
         - 2.008
         - 2.057
         - 2.008
       * - 5%
         - 4.050
         - 2.040
         - 2.675
         - 2.039
       * - 12.5%
         - 6.975
         - 2.124
         - 4.882
         - 2.124

    **Level shifts.** A robust scale treats the first rows after a sharp shift
    as outliers until the median adapts. After a +20 shift (40 noise SDs) at
    ``half_life=500``, MAE over rows 200–400 post-shift was 13.3 (least
    squares), 15.1 (``"rms"``), 19.5 (``"mad"`` at ``half_life=500``), and 14.6
    (``"mad"`` with ``huber_scale_half_life=100``).

    **Initial IRLS refit and memory.** One-pass weights can lock in early
    outlier pull when decay is off. When ``huber_refit_rows`` (or
    ``huber_refit_span``) completes, IRLS refits the buffered rows with decayed
    weights until fitted values move by at most ``1e-10 * s`` (or 200 passes),
    then rebuilds the target's running sums and scale sketch. Each buffered row
    takes ``(features + 10) * 8`` bytes under MAD (``(features + 4) * 8`` under
    RMS); under ``refit_budget``, each group reserves ``(features + 26) * 8``
    bytes per row per target per instance under MAD (184 KB for 20 features and
    500 rows). Under ``embargo`` or formula targets, each row's Huber weight is
    computed when the row is learned, keeping ``coef`` identical to an undelayed
    run shifted by the embargo.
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
        ``0``.
    ``ridge_factor``
        Dimensionless variance-relative penalty multiplier when ``ridge`` is
        omitted (finite and positive; default ``1e-6``). Smaller values weaken
        collinearity protection; larger values shrink slopes further toward
        ``0``. Refused beside ``ridge`` or ``standardize=True``.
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
        smoothed check-loss refit before continuing online. Defaults to
        ``max(500, 10 * features)`` up to 100 features and off above 100.
        Explicit positive counts must be at least three rows per coefficient and
        at most ``2**20``; set ``0`` to disable. Refused beside
        ``quantile_refit_span``.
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
        Per-coefficient data share ``1 - ridge * (S^-1)_jj`` on ``coef`` rows
        (:mod:`rheon.spec`).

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

    The prediction adds to the fit the level its residuals say it is off by.
    While the refit's rows are held, the residuals are those of every held row
    at the fit as it now stands, ``r_i = y_i - z_i' * beta``:

    .. code-block:: text

        pred   = z' * beta + share * Q_tau / (1 - k / n)
        share  = max(0, 1 - tau * (1 - tau) / (n * d^2)),   d = F(0) - tau
        Q_tau  = mean of the weighted u-quantile of the r_i over u in
                 [tau - c, tau + c],   c = min(1 / (2n), tau, 1 - tau)
        F(0)   = share of the weight under 0

    with no level while ``n <= k + 1``; ``1 - k / n`` is what a fit shrinks its
    own rows' residuals by. ``Q_tau`` is over one row's worth of weight, so a
    row far out counts by its weight, and at equal weights it is the quantile
    that places each residual at the midpoint of its weight. ``F(0)`` spreads
    each residual evenly to either side of it by half the mean distance of the
    nearest ``1 / n`` of the weight at other values, since a step of the fit
    may leave a row at 0 to rounding. Where ``d`` says the fit is off to one
    side and ``Q_tau`` to the other, there is no level either.

    Once no row is held, each residual ``e`` is kept as it was scored, moved
    with the fit:

    .. code-block:: text

        omega += (b0' - b0) + (b' - b)' * x_mean     at each solve
        keep   e + omega
        pred   = z' * beta + Q_tau - omega

    with ``Q_tau`` of the values kept and ``x_mean`` the features' decayed
    means, so a residual is read against the fit that stands and not the one it
    was scored by. There is no level while ``omega`` is itself within ``c`` of
    the ``tau``-quantile. The fit learns from ``z' * beta``, without the level.

    A row far out in the features misses its prediction by the slopes' error,
    which says nothing of the level. ``Q_tau`` and ``x_mean`` take a row of
    weight ``w`` at the weight ``v``, whole up to a leverage of 1:

    .. code-block:: text

        v  = w * min(1, 1 / (s * d2)),   s = w / (weight learned, with w)
        d2 = sum_i (x_i - x_mean_i)^2 / Var(x_i)

    The values kept are let go once the targets fall on either side of the
    prediction in other shares than ``tau`` allows:

    .. code-block:: text

        W     <- max(1, W * (1 + u * (f - 1)))
        u      = v / (the heaviest v kept, this one with them)
        f      = p_hat / p0 under the prediction,
                 (1 - p_hat) / (1 - p0) over it
        p0     = (tau * m + 1/2) / (m + 1),   m rows kept
        W > n / 0.05:  age them all to the weight of the rows
                       since W was last 1

    with ``p_hat`` the share under the prediction since then and ``n`` the
    rows of the fit. While the level is right, and a row's side does not depend
    on the rows before it, that happens at most once in ``20 * n`` rows, though
    ``W`` is read at every one.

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

    **Smoothed Newton step vs. IRLS.** Reweighting by the check loss's secant
    ``psi(e) / e`` stalls on near-zero residuals because the weight diverges.
    The uniform-kernel smoothed loss has uniform curvature ``1 / (2h)`` inside
    ``|e| < h`` and constant slope outside, so the Newton steps close in on the
    exact fit: over 30 streams of 20,000 rows with exponential noise and no
    decay, the intercept ended a median 0.3 to 0.5 of its standard errors from
    ``statsmodels.QuantReg``'s and 2.0 at most, the slopes 0.2 and 0.5, at
    quantiles 0.5 and 0.9.

    **Scale, vanishing bandwidth, and band-Gram fallback.** ``s`` tracks the
    centered MAD ``Q_0.5(|e - Q_0.5(e)|) / Phi^-1(3/4)`` via a bounded signed
    quantile sketch (exact weighted centered MAD while the refit buffer waits),
    providing shift invariance at tail quantiles and a 50% breakdown point
    against one-sided outliers. ``w_n`` is the width with the least squared
    error of a typical prediction (Kaplan and Sun 2017) under normal noise, no
    wider than the scale. ``w_need`` keeps enough rows in the band for its
    Hessian where few targets lie near the quantile: a tail level under a short
    half-life. Smoothing over a band moves the solution, so the equation is run
    at ``tau_h``, whose solution under normal noise is the ``tau``-quantile;
    ``tau_h`` tends to ``tau`` as the band narrows. Dividing both sides of each
    row's Newton equation by ``2 * w_h`` keeps every row at unit weight in the
    smoothed objective even as ``w_h`` shrinks.

    **Least-squares rows, and how long they last.** At 11 coefficients a band
    is drawn from 22 rows by Kish's size at the median, 30 at the 0.9 level and
    186 at 0.99. That size levels off at about ``2.9 * half_life / d`` for rows
    ``d`` apart, so at those levels a half-life under about 16, 16 and 65 rows
    keeps every row a least-squares row for good (at the first two it is the
    decayed count, which levels off at ``1.44 * half_life / d``, that stays
    under ``2k``). A least-squares fit is of the conditional mean, and the
    level is what makes its predictions quantiles.

    **The level.** An exact quantile fit has a share ``tau`` of its own rows
    at or below it, whatever the slopes: that is the condition its intercept
    solves, and the level is what the intercept is short of it. While rows are
    held ``share`` is near 1 on least-squares rows at a tail and 0 wherever the
    residuals are within a standard error of their level, since those are the
    fit's own rows. After that the level is added whole. It is one number for every row: it
    gives the asked share of targets on average, and the shape of the fit is
    left as it is, so under noise whose spread varies with the features a
    least-squares fit's lines at every ``tau`` are parallel. Few rows cannot
    place an extreme level: past ``1 - 1 / (2n)`` it nears the largest
    residual.

    **After a change.** With no half-life the slopes weigh every row alike,
    and the level is read from the rows since the last jump. After one of the
    target's level the predictions are back on ``tau`` of the new rows once
    those before it are let go, within a hundred rows at the median and about
    five hundred in a tail, where an exact fit of every row stays off for thousands;
    and ``coef``'s intercept is not that fit's. Give a stream whose slopes
    change a half-life.

    **When predictions are null.** A fit is known to within the noise once
    Kish's size reaches about ``2k`` rows, and predictions are withheld as
    ``not_identified`` before that. A half-life below about ``0.71 * k`` rows
    never serves, which a :class:`~rheon.ReadinessWarning` says. Under very
    unequal weights one heavy row takes the size down, so single rows turn null
    in the middle of a stream. With ``fit_intercept=False`` the coefficients
    have no place for the level: ``pred_<t>`` includes it and ``coef`` does not.

    **Without the refit.** The level is exact while the refit's rows are held
    and read from a second signed sketch after it, within 2.2% of a residual's
    distance from it. With ``quantile_refit_rows=0`` no row is ever held, and
    the first rows' residuals are kept as fits on barely a row a coefficient
    scored them: the first predictions are worse, on single streams by
    several times in check loss. Keep the refit where the first rows matter.
    Its price is time: reading the held rows is a pass over them for every
    prediction, so until they are let go a row costs several times what a
    later one does.

    **Initial refit and memory.** At ``quantile_refit_rows`` (or
    ``quantile_refit_span``), Newton steps with backtracking line search
    minimize the smoothed check loss ``sum(v_i * rho_h(r_i))`` plus ridge to
    ``1e-10 * s`` (or 200 passes), falling back to a full-Gram majorizer step
    whenever the band holds fewer rows than coefficients, then rebuild the
    running sums and both signed sketches. Buffered rows take
    ``(features + 10) * 8`` bytes per target (``(features + 26) * 8`` reserved
    against ``refit_budget`` per target per instance).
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
