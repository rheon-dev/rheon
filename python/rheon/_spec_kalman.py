"""The Kalman filter's builder, :func:`kalman`: a part of :mod:`rheon.spec`,
split from ``_spec.py`` to keep it under the repository's file-size cap.
Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Literal, Unpack

from rheon._duration import Duration, duration_text
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common
from rheon._spec_words import quoted, words_refusal
from rheon._warnings import RheonWarning, _user_stacklevel

#: The doubles' unit roundoff, `2^-52`.
_EPS = 2.0**-52


@_checked
def kalman(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    coef_half_life: float | Duration | list[float | Duration] | None = None,
    q: list[float] | None = None,
    obs_var: float | None = None,
    p0: float | None = None,
    share_p: bool = False,
    revert_half_life: float | Duration | list[float | Duration] | None = None,
    standardize: bool = True,
    covariance_form: Literal["covariance", "square_root"] = "covariance",
    forecast_spans: list[float | Duration] | dict[str, float | Duration] | None = None,
    smooth_lag: int | None = None,
    smooth_span: float | Duration | None = None,
    emit_smoothed_se: bool = False,
    family: Literal["gaussian", "poisson", "binomial", "gamma", "tweedie"] = "gaussian",
    link: Literal["identity", "log", "logit", "inverse", "power"] | None = None,
    var_power: float | None = None,
    dispersion: float | None = None,
    filter: Literal["linear", "ekf", "ukf"] = "linear",
    ukf_rule: Literal["scalar_index", "merwe"] | None = None,
    ukf_alpha: float | None = None,
    ukf_beta: float | None = None,
    ukf_kappa: float | None = None,
    ukf_noise: Literal["expected", "plugin"] | None = None,
    coef_prior: list[list[float]] | None = None,
    emit_loglik: bool = False,
    emit_mahal: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Linear or nonlinear regression whose coefficients drift over time via a Kalman filter.

    Use it when coefficients drift at different speeds (one half-life per
    coefficient), revert toward zero without fresh observations
    (``revert_half_life``), or require fixed-lag smoothing or nonlinear EKF/UKF
    observation families. Use :func:`ewridge` for stationary coefficients over a
    single half-life, or :func:`rls` for an exact fit with a fading prior.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``lam``, ``gap_cap``,
    ``min_weight``, ``group``, ``weight``, and diagnostics) are documented in
    :mod:`rheon.spec`. Here ``half_life`` controls feature standardization and
    residual-noise estimation rather than coefficient drift. On a
    linear-Gaussian filter the noise gate is on by default, as a start gate:
    each target is served from the first row where

    .. code-block:: text

        sqrt(1 + e / (N - e - 1)) < max_error_inflation     default sqrt(2): N > 2 e + 1
        N = sum of min(1, w / w̄) over the target's rows since the filter started

    and stays open until a reset starts the filter again. ``N`` is not aged,
    so a short ``coef_half_life`` waits no longer than a long one; ``w̄`` is
    the decayed mean weight, so ``N`` is the count of rows at equal weights.
    It is at most the sum of ``min(w, w̄)`` over the mean weight now, so rows
    far lighter than those after them stop counting. Where Kish's size of the
    rows the fit holds is larger, as at weights that rise row by row, the
    gate reads that. Weights growing for good by more than about ``1 / e`` a
    row, less under a decay, never open it.
    ``e`` counts the coefficients the rows have determined, the prior's
    share taken off: each slope counts ``min(1, s₁ P_ii)``, its posterior
    variance in standardized units of the noise times the rows' weight
    ``s₁``, and the intercept and an unsized slope count 1. A ``p0`` of
    ``0.01`` is worth about 100 rows a slope, while the default ``p0 = 1``
    rarely moves the gate by a row. ``e`` is ``k_total`` without
    ``standardize``. The gate stands in for the default ``min_weight`` floor,
    whose weight fades at ``half_life`` and not at ``coef_half_life``, so a
    confident ``p0`` is served from the fourth row at the earliest.
    ``error_inflation_form = "per_row"`` gates on each row's own
    ``sqrt(1 + z' P⁻ z / R)`` instead, which counts the drift's variance as
    well as the estimate's.

    ``targets``
        Target columns to track independently (or sharing covariance when
        ``share_p=True``).
    ``features``
        Feature columns used for prediction.
    ``coef_half_life``
        Coefficient drift speed in clock units (scalar or list of length
        ``k_total`` with intercept first; positive, or ``float("inf")`` for a
        pinned constant coefficient). Over clock step ``d``, prior information
        for coefficient ``i`` scales by ``2 ** (-d / h_i)`` via positive-definite
        congruence ``F P F`` capped along each eigen-direction at ``p0`` so
        correlated directions continue forgetting while long silences stop at
        ``p0 * I``. Required unless ``q`` is given; refused beside ``q`` or
        non-Gaussian families.
        A list with different half-lives suits only coefficients whose
        estimates are uncorrelated. Where two features are correlated ``rho``
        and their coefficients forget at ``h1`` and ``h2``, the filter comes to
        treat the split between the two as known once ``|rho|`` exceeds
        ``2 * sqrt(h1 * h2) / (h1 + h2)``: 0.94 where one half-life is twice the
        other, 0.80 at 4 times, 0.39 at 24 times, and any correlation at all
        where one is ``inf``. Their ``se_coef`` then comes out too small, more so
        the longer the stream: at half-lives of 60 and 1,440 rows, after 600
        rows, the slower coefficient's errors were 2 times its ``se_coef`` at
        ``rho = 0.9`` and 8 times at ``rho = 0.99``. A long gap adds to it.
        Predictions suffer far less: their squared error is about 0.2% higher at
        ``rho = 0.9`` and 0.5% at 0.99. Give correlated features one finite
        half-life, or read ``se_coef`` as a lower bound. Under ``standardize=True`` the
        intercept is uncorrelated with the slopes and can keep its own.
    ``q``
        Explicit process-noise variance rate per coefficient per clock unit
        (list of length ``k_total``, intercept first, finite and ``>= 0``).
        Over clock step ``d``, random-walk slots add ``q_i * d`` and reverting
        slots add the exact Ornstein-Uhlenbeck variance
        ``q_i * (1 - phi_i**(2 * d)) / (1 - phi_i**2)`` with
        ``phi_i = 2 ** (-1 / kappa_i)``. Required for non-Gaussian or
        nonlinear filters; refused beside ``coef_half_life`` or on temporal
        clocks.
    ``obs_var``
        Fixed observation noise variance at unit weight (finite and positive).
        Defaults to ``None``, estimating per-target noise ``R_j`` from
        out-of-sample squared innovations divided by their predictive variance
        ``v``. Required for Gaussian ``"log"``/``"logit"`` links; refused on
        non-Gaussian families.
    ``p0``
        Prior coefficient variance in units of observation noise (finite and
        positive; default ``1.0``, equal to one unit-weight observation).
        Emits a :class:`~rheon.RheonWarning` from ``p0 >= 7e7`` under default
        ``covariance_form="covariance"``, recommending ``"square_root"``.
    ``share_p``
        Share one ``k_total x k_total`` covariance matrix ``P`` across all
        targets instead of one per target, cutting memory and matrix work
        across wide target panels. Defaults to ``False`` so targets with
        different null patterns keep independent memories. Matches per-target
        predictions when all targets are observed together (under ``q``, uses
        mean target noise); refused on nonlinear filters. Leave ``False`` when
        any target is frequently null or starts late beside denser targets: a
        shared ``P`` shrinks on every row any target observes, causing sparser
        targets to take undersized steps (especially under large or infinite
        ``coef_half_life``).
    ``revert_half_life``
        Mean-reversion half-life ``kappa_i`` in clock units (scalar or list of
        length ``k_total``, intercept first; positive, or ``float("inf")`` for
        no reversion). Defaults to ``float("inf")`` (random walk). Each clock
        step ``d`` shrinks coefficients toward ``0`` by ``2 ** (-d / kappa_i)``
        (in standardized coordinates when ``standardize=True``). On a row clock,
        a very small finite value that underflows ``2 ** (-2 / r)`` to ``0``
        emits a :class:`~rheon.RheonWarning` because state resets every row.
    ``standardize``
        Run the filter on EW-standardized features so ``coef_half_life`` and
        ``p0`` are scale-free while reporting ``coef`` in original units.
        Defaults to ``True``. Without an intercept, scales by RMS without
        centering. Setting ``False`` with ``q=0``, fixed ``obs_var``, and no
        reversion yields exact Bayesian linear regression.
    ``covariance_form``
        Numerical representation of ``P``: ``"covariance"`` (the default,
        rounding near ``u * p0``) or ``"square_root"`` (Carlson triangular
        factor ``C`` with ``P = C C'``, rounding near ``u * sqrt(p0)``). Use
        ``"square_root"`` for vague priors (``p0 >= 1e8``); refused beside
        smoothers or nonlinear filters.
    ``forecast_spans``
        Horizons in clock units (list of up to 64 non-negative finite spans, or
        dict mapping names not starting with ``"sum"`` to spans) at which to
        extrapolate predictions, integrals, and variances holding current
        features fixed. Defaults to ``None``. Refused on nonlinear filters.
    ``smooth_lag``
        Fixed-lag Rauch-Tung-Striebel smoother depth ``L >= 1`` counted in
        positive-weight target observations (not clock units). Emits smoothed
        coefficients for observation ``t - L`` once observation ``t`` arrives,
        never feeding back into predictions. Under ``embargo`` or formula
        targets, smoothed fields become parallel lists per releasing row.
        Refused beside ``smooth_span`` or ``covariance_form="square_root"``.
        Defaults to ``None``.
    ``smooth_span``
        Clock-span fixed-lag smoother horizon ``D`` in clock units (finite and
        positive). Emits smoothed coefficients for each observation ``n`` on
        the first positive-weight row at least ``D`` clock units later (using
        the model's capped clock, before predicting that row), writing
        unpadded per-target list fields ``smoothed_coef_<t>``,
        ``smoothed_se_coef_<t>``, and ``smoothed_for_<t>``. On a row clock,
        ``smooth_span=D`` matches ``smooth_lag=D - 1`` one row later whenever
        every row of weight above 0 has its target. Under ``embargo=E``,
        requires ``D > E``. Checked live against ``max_state_bytes``. Refused
        beside ``smooth_lag``, ``label_clock``, formula targets, or
        ``covariance_form="square_root"``. Defaults to ``None``.
    ``emit_smoothed_se``
        Emit smoothed coefficient standard errors in ``smoothed_se_coef`` (or
        ``smoothed_se_coef_<t>`` under ``smooth_span``). Defaults to ``False``.
        Requires ``smooth_lag`` or ``smooth_span``.
    ``family``
        Observation distribution: ``"gaussian"`` (the default), ``"poisson"``,
        ``"binomial"``, ``"gamma"``, or ``"tweedie"``. Non-Gaussian families
        require ``filter="ekf"`` or ``"ukf"`` and explicit ``q``, and refuse
        ``coef_half_life``, ``obs_var``, ``share_p``, and ``forecast_spans``.
    ``link``
        Link function from ``eta = z' * b`` to mean ``mu``: ``"identity"``
        (Gaussian default), ``"log"`` (Poisson, Gamma, Tweedie default),
        ``"logit"`` (binomial default), ``"inverse"`` (Gamma only), or
        ``"power"`` (Tweedie only). ``"inverse"`` and ``"power"`` require
        ``fit_intercept=True`` and withhold predictions as ``not_identified``
        whenever prior ``eta <= 0``. ``"log"`` and ``"logit"`` hold ``eta`` to
        ``+-30``: a target whose best ``eta`` is there or past it says only
        that, and leaves the coefficients' variance as it was.
    ``var_power``
        Tweedie variance power ``p`` (finite, ``> 1``, ``!= 2``; default
        ``1.5``). Refused for other families.
    ``dispersion``
        Fixed positive observation dispersion ``phi`` for non-Gaussian families
        (``Var(y | mu) = phi * V(mu) / w``; default ``1.0``). Refused for
        Gaussian.
    ``filter``
        Filtering algorithm: ``"linear"`` (the default, exact Gaussian identity
        Kalman filter), ``"ekf"`` (iterated extended Kalman filter, O(k²) per
        row), or ``"ukf"`` (unscented Kalman filter). ``"ekf"`` and ``"ukf"``
        require a non-Gaussian family or nonlinear link and refuse
        ``covariance_form="square_root"``.
    ``ukf_rule``
        Quadrature rule for ``filter="ukf"``: ``"scalar_index"`` (the default,
        3-point Gauss-Hermite along ``eta``, O(k²) and feature-order invariant)
        or ``"merwe"`` (``2k + 1`` Cholesky sigma points, O(k³)). Refused
        unless ``filter="ukf"``.
    ``ukf_alpha``, ``ukf_beta``, ``ukf_kappa``
        Scaled sigma-point parameters for ``ukf_rule="merwe"`` (defaults
        ``1.0``, ``2.0``, ``0.0``; requires ``ukf_alpha > 0``,
        ``ukf_beta >= 0``, and ``k + ukf_kappa > 0``). Refused unless
        ``filter="ukf"`` and ``ukf_rule="merwe"``.
    ``ukf_noise``
        Observation variance formula for ``filter="ukf"``: ``"expected"`` (the
        default, sigma-point expectation of ``phi * V(zeta) / w``) or
        ``"plugin"`` (evaluated at the prior mean). Refused unless
        ``filter="ukf"``.
    ``coef_prior``
        Optional finite prior coefficient means of shape
        ``(n_targets, k_total)`` in original feature units (intercept first
        when ``fit_intercept=True``). Defaults to ``None`` (zero slopes). The
        intercept entry is ignored when the intercept prior is diffuse.
        ``revert_half_life`` still pulls toward ``0``, not toward
        ``coef_prior``.
    ``emit_loglik``
        Emit out-of-sample Gaussian innovation log-likelihood ``loglik_<t>``
        before learning each row. Defaults to ``False``. Linear Gaussian only.
    ``emit_mahal``
        Emit out-of-sample unsigned innovation Mahalanobis distance
        ``mahal_<t> = |nu| / sqrt(S)`` before learning each row. Defaults to
        ``False``. Linear Gaussian only.
    ``max_state_bytes``
        Maximum smoother buffer memory per group in bytes (default ``262_144``,
        256 KB; bounded by the bank's ``max_total_bytes``). Requires
        ``smooth_lag`` (checked upfront) or ``smooth_span`` (checked live).

    .. rubric:: Output

    One output column named after the spec, containing these fields per row
    (see `docs/OUTPUTS.md#kalman
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#kalman>`_ for
    full dtypes and null conditions):

    ``pred_<t>``, ``resid_<t>``
        Per-target out-of-sample prediction and ``y - pred_<t>``.
    ``weight_sum``
        Accumulated weight before the row and before its decay.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`). Every null prediction
        carries a non-null ``withheld_reason``, including ``below_warm_rows``
        on row 0 even when ``min_weight=0`` until a target's prior is sized.
    ``coef``
        Flat ``List(Float64)`` of filtered coefficients in original units after
        the row (:func:`coef_index`).
    ``forecast_<h>_<t>``, ``forecast_sum_<h>_<t>``, ``forecast_var_<h>_<t>``
        Emitted when ``forecast_spans`` is set: horizon-``h`` prediction,
        integral, and variance for target ``<t>``.
    ``loglik_<t>``, ``mahal_<t>``
        Emitted when ``emit_loglik`` / ``emit_mahal`` are enabled: pre-row
        Gaussian innovation log-likelihood and unsigned Mahalanobis distance.
    ``smoothed_coef``, ``smoothed_se_coef``, ``smoothed_for_<t>``
        Emitted under ``smooth_lag`` on rows completing a lag (parallel lists
        under ``embargo`` or formula targets).
    ``smoothed_coef_<t>``, ``smoothed_se_coef_<t>``, ``smoothed_for_<t>``
        Emitted under ``smooth_span`` as unpadded per-target ``List(...)``
        fields (``smoothed_se_coef_<t>`` only with ``emit_smoothed_se=True``).
        Read remaining unclosed tail observations with
        :meth:`rheon.polars.ModelBank.smoothed_tail`.

    Additional fields appear when diagnostic switches are enabled
    (:mod:`rheon.spec`).

    .. rubric:: Raises

    Raises standard spec validation errors (:mod:`rheon.spec`), plus
    ``ValueError`` for neither or both of ``coef_half_life`` and ``q``,
    mismatched or non-positive ``coef_half_life`` / ``revert_half_life``,
    invalid ``q``, non-positive ``obs_var`` or ``p0``, invalid ``coef_prior``
    shape or non-finite entries, ``emit_robust_se=True``, ``emit_loglik`` or
    ``emit_mahal`` on nonlinear filters, invalid or conflicting ``smooth_lag`` /
    ``smooth_span`` / ``emit_smoothed_se`` / ``max_state_bytes`` (including
    ``smooth_span <= embargo`` or ``smooth_span`` under ``label_clock`` or
    formula targets), or unsupported ``(family, link, filter, ukf_*)``
    combinations.

    .. rubric:: Update equation

    For target ``j`` on a positive-weight row with capped clock step ``d``,
    weight ``w``, standardized design vector ``z``, and reversion half-lives
    ``kappa_i``:

    .. code-block:: text

        b_j <- Phi * b_j                   Phi = diag(2 ** (-d / kappa_i))
        P_j <- F * P_j * F                 coef_half_life: F_ii = 2 ** (d / (2 * h_i)),
                                           eigen-directions capped at cap = p0 / w_bar
        P_j <- Phi * P_j * Phi + Q * ou(d) explicit q: ou_i(d) = d (random walk) or
                                           (1 - phi_i^(2*d)) / (1 - phi_i^2) (OU)
        v    = z' * P_j * z + 1 / w        innovation variance in units of R_j
        g    = (P_j * z) / v               Kalman gain
        b_j <- b_j + g * (y_j - z' * b_j)
        P_j <- P_j - g * z' * P_j

    With fixed ``obs_var``, ``P_j`` and ``cap`` scale by ``obs_var`` and
    ``v = z' * P_j * z + obs_var / w``. Under ``filter="ekf"``, each row solves
    the scalar penalized deviance along ``P^- * z`` by damped Newton steps;
    under ``filter="ukf"``, sigma points propagate through ``g^(-1)`` (falling
    back to EKF if Cholesky or link bounds fail). Fixed-lag smoothing runs the
    Rauch-Tung-Striebel recursion
    ``G_n = P_n * F' * (P^-_{n+1})^(-1)`` backward across the lag ring using a
    PSD majorizer for non-uniform discount steps.

    .. rubric:: Examples

    Track a slope that steps from ``1`` to ``3`` at row 2,000:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        x = rng.standard_normal(4_000)
        slope = np.where(np.arange(4_000) < 2_000, 1.0, 3.0)
        y = slope * x + 0.2 * rng.standard_normal(4_000)
        pl.DataFrame({"x": x, "y": y}).write_parquet("step.parquet")

        k = rp.spec.kalman(
            "k", targets=["y"], features=["x"], half_life=200.0,
            coef_half_life=20.0,
            coef_every=0,
        )
        out = pl.scan_parquet("step.parquet").rheon.fit_predict([k]).collect()
        coef = out["k"].struct.field("coef")
        for row in (1_999, 2_010, 2_100):
            print(f"row {row}: true slope {slope[row]:.0f}, found {coef[row][1]:.2f}")

    .. code-block:: text

        row 1999: true slope 1, found 0.96
        row 2010: true slope 3, found 1.52
        row 2100: true slope 3, found 2.97

    .. rubric:: See also

    - :func:`ewridge` for stationary coefficients over a single half-life.
    - :func:`rls` for exact recursive least squares with a fading prior.
    - :meth:`rheon.polars.ModelBank.smoothed_tail` for unclosed smoother rows.
    - `docs/how-to/choose-a-kalman-drift-speed.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/choose-a-kalman-drift-speed.md>`_
    - `docs/how-to/filter-counts-or-probabilities-with-kalman.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/filter-counts-or-probabilities-with-kalman.md>`_

    .. rubric:: Notes

    **Drift, null targets, and correlated features.** State ageing depends on
    the positive-weight row's clock step ``d`` alone, so runs of null targets
    age ``P`` identically to an equal clock gap while zero-weight rows do not
    advance the clock or age state. Under ``coef_half_life``, capping
    eigen-directions at ``p0`` lets well-observed linear combinations of
    correlated features keep forgetting at ``coef_half_life`` (matching
    :func:`rls`) while returning ``P`` to ``p0 * I`` after long silences.

    **Noise calibration and weight equivariance.** Row weight ``w`` acts as
    precision ``w / R_j``. ``R_j`` tracks the EW mean of
    ``(y_j - z' * b_j)^2 / v`` so ``R_j * v`` stays calibrated regardless of
    row leverage or weight scale. Under ``coef_half_life``, ``R_j`` cancels out
    of the Kalman gain and scales only ``se_coef`` and innovation diagnostics;
    the prior and discount scale with the EW mean weight per clock instant so
    rescaling all weights leaves predictions unchanged. Without ``obs_var``,
    the intercept uses a diffuse prior initialized on the target's first
    observation.

    **Standardizing anchor and square-root accuracy.** Under
    ``standardize=True``, the filter holds state in anchored coordinates and
    re-maps ``b <- A b``, ``P <- A P A'`` only when moments shift by more than
    2x (or 1 anchor SD in mean), avoiding prediction drift from finite-memory
    moment wander. Under ``covariance_form="square_root"``, Carlson triangular
    updates bound rounding near ``u * sqrt(p0)`` rather than ``u * p0``,
    preserving accuracy under very vague priors (``p0 >= 1e8``) at higher
    per-row factorization cost.

    **UKF quadrature and smoother cost.** ``ukf_rule="scalar_index"`` runs in
    ``O(k^2)`` per row and is invariant to feature order, whereas
    ``ukf_rule="merwe"`` uses ``2k + 1`` Cholesky sigma points in ``O(k^3)``
    and depends slightly on feature ordering. Fixed-lag smoothing costs
    ``O(k^3)`` per observation for Cholesky gain storage and ``O(L * k^2)`` per
    emitted row for smoothed means—rising to ``O(L * k^3)`` when
    ``emit_smoothed_se=True``, so leave ``emit_smoothed_se=False`` unless
    smoothed standard errors are needed.
    """
    model: dict[str, Any] = {
        "type": "kalman",
        "coef_half_life": coef_half_life,
        "q": q,
        "obs_var": obs_var,
        "p0": p0,
        "share_p": share_p,
        "revert_half_life": revert_half_life,
        "standardize": standardize,
        "covariance_form": covariance_form,
    }
    words = ("covariance", "square_root")
    if covariance_form not in words:
        raise ValueError(
            words_refusal(f"spec {quoted(name)}", "covariance_form", covariance_form, words)
        )
    # Written only where it is not the default, as the Rust spec skips it there.
    if covariance_form == "covariance":
        del model["covariance_form"]
    # The smoother's settings likewise, so a spec without them is as it was.
    if smooth_lag is not None:
        model["smooth_lag"] = smooth_lag
    if smooth_span is not None:
        model["smooth_span"] = duration_text(smooth_span, f"spec {quoted(name)}", "smooth_span")
    if emit_smoothed_se:
        model["emit_smoothed_se"] = True
    if forecast_spans is not None:
        # A dict is `[name, span]` pairs, as the Rust spec reads them.
        who = f"spec {quoted(name)}"
        model["forecast_spans"] = (
            [[k, duration_text(v, who, "forecast_spans")] for k, v in forecast_spans.items()]
            if isinstance(forecast_spans, dict)
            else list(forecast_spans)
        )
    # Nonlinear observation and filter settings: written only when given /
    # non-default so linear Gaussian specs keep their exact wire shape.
    if family != "gaussian":
        model["family"] = family
    if link is not None:
        model["link"] = link
    if var_power is not None:
        model["var_power"] = var_power
    if dispersion is not None:
        model["dispersion"] = dispersion
    if filter != "linear":
        model["filter"] = filter
    if ukf_rule is not None:
        model["ukf_rule"] = ukf_rule
    if ukf_alpha is not None:
        model["ukf_alpha"] = ukf_alpha
    if ukf_beta is not None:
        model["ukf_beta"] = ukf_beta
    if ukf_kappa is not None:
        model["ukf_kappa"] = ukf_kappa
    if ukf_noise is not None:
        model["ukf_noise"] = ukf_noise
    if coef_prior is not None:
        model["coef_prior"] = coef_prior
    if emit_loglik:
        model["emit_loglik"] = True
    if emit_mahal:
        model["emit_mahal"] = True
    spec = _common(name, model, targets=targets, features=features, **common)
    # The covariance form rounds at `u * p0` against a posterior of order 1:
    # past half the doubles' digits it is told at the call, with the form
    # that keeps them (the spec's own checks first, so a refused spec is
    # not warned of).
    if (
        covariance_form == "covariance"
        and filter == "linear"
        and isinstance(p0, int | float)
        and p0 * _EPS >= math.sqrt(_EPS)
    ):
        warnings.warn(
            RheonWarning(
                f"spec {quoted(name)}: p0={p0:g} holds the covariance P at {p0:g} times the "
                "noise, and the default covariance_form rounds at that size, losing about "
                f"{math.log10(p0):.0f} of the doubles' 16 digits in the coefficients (at "
                "p0=1e15 its predictions were 0.78 off statsmodels' exact diffuse filter). Set "
                'covariance_form="square_root", which holds P as its square root and rounds '
                "at sqrt(p0), or lower p0."
            ),
            stacklevel=_user_stacklevel(),
        )
    # On a row clock (step = 1), warn immediately when any finite
    # `revert_half_life` underflows `2 ** (-2 / r)` to 0: every reverting slot
    # then forgets all state on every row.
    if common.get("clock") is None and revert_half_life is not None:
        rev_entries = revert_half_life if isinstance(revert_half_life, list) else [revert_half_life]
        underflow = next(
            (
                float(r)
                for r in rev_entries
                if isinstance(r, int | float)
                and not isinstance(r, bool)
                and math.isfinite(r)
                and r > 0.0
                and 2.0 ** (-2.0 / float(r)) == 0.0
            ),
            None,
        )
        if underflow is not None:
            warnings.warn(
                RheonWarning(
                    f"spec {quoted(name)}: revert_half_life={underflow:g} underflows "
                    "2 ** (-2 / r) to 0 on unit row steps, so reverting coefficients forget "
                    "all state on every row (and under explicit q without obs_var can keep "
                    "the prior unsized under below_warm_rows). Raise revert_half_life, or "
                    "set revert_half_life=float('inf') for a random walk."
                ),
                stacklevel=_user_stacklevel(),
            )
    return spec
