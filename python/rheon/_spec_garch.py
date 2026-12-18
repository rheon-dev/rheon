"""The volatility model's builder, :func:`garch`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


@_checked
def garch(
    name: str,
    *,
    targets: TargetList,
    features: list[str] | None = None,
    vol: Literal["garch", "gjr", "egarch", "figarch"] = "garch",
    dist: Literal["normal", "t", "skewt"] = "normal",
    truncation: int | None = None,
    variance_targeting: bool = False,
    warm_rows: int | None = None,
    warm_span: float | Duration | None = None,
    forecast_rows: list[int] | dict[str, int] | None = None,
    max_forecast_work: int | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Conditional variance from the GARCH family fitted online by recursive QML.

    Use it on returns or zero-mean residuals whose magnitude clusters in time, giving
    out-of-sample variance predictions and multi-step variance projections per target.
    Each target fits its own parameters from an identified startup buffer and steps one
    row at a time thereafter. Use :func:`ew_cov` for fixed-decay variance, :func:`dcc`
    for dynamic correlations, or :func:`hawkes` for event-time clustering.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``min_weight``, and ``group``) are
    documented in :mod:`rheon.spec`. Without ``half_life`` or ``lam`` every learned row
    weighs alike in the likelihood; with one, a row's evidence decays with its age, so
    the parameters follow a process that changes (see Notes; a half-life under about
    100 learned rows never identifies the fit). ``window_size`` is not taken: a row
    leaving a window would leave a likelihood that every later variance reads. Row
    ``weight`` scales likelihood evidence; weight-0 rows and null targets emit pre-row
    fields without advancing lags or learning. This model's own parameters:

    ``targets``
        One or more return or residual columns fitted independently. Required.
    ``features``
        Up to 8 exogenous inputs entering the variance equation as ``pi' x_t`` (GARCH-X),
        read on the current row (lag prior-period inputs beforehand). Under
        ``"garch"`` and ``"gjr"``, ``pi >= 0`` and negative inputs withhold output with
        ``"feature_negative"`` and skip learning; under ``"egarch"``, any sign is valid.
        Refused on ``"figarch"`` and with ``variance_targeting=True``. Default ``None``.
    ``vol``
        Volatility process: ``"garch"`` (default, GARCH(1,1)), ``"gjr"`` (asymmetric
        leverage for negative returns), ``"egarch"`` (log-variance recursion), or
        ``"figarch"`` (fractionally integrated long-memory variance).
    ``dist``
        Innovation distribution: ``"normal"`` (default), ``"t"`` (Student's t with
        learned degrees of freedom, on ``"garch"`` and ``"gjr"``), or ``"skewt"``
        (Hansen's skewed t, on ``"garch"`` only). Use ``"t"`` or ``"skewt"`` on
        heavy-tailed or outlier-prone series (see Notes).
    ``truncation``
        Number of squared-return lags kept by ``"figarch"`` (at least 1; 8 bytes per lag
        per group). Default ``None`` uses 1,000, matching ``arch``. Refused on other
        processes.
    ``variance_targeting``
        Fix ``omega = v_bar * (1 - alpha - beta)`` from the running mean square and fit
        only ``alpha`` and ``beta`` with a Huber-clipped score. Supported only for
        ``vol="garch"`` with ``dist="normal"`` and no ``features``; requires finite
        fourth moments and often predicts worse on persistent series than unconstrained
        ``omega``. Default ``False``.
    ``warm_rows``
        Rows buffered per target before the first startup fit attempt (at least 1).
        Default ``None`` starts at ``max(64, next_power_of_two(8 * n_free))`` rows (64
        without inputs) and doubles until identification and convergence gates pass (see
        Notes). Refused alongside ``warm_span``.
    ``warm_span``
        Startup span replacing ``warm_rows``, in clock units (or a duration such as
        ``"1d"`` on a temporal clock). Closes at the first row reaching the span,
        checked live against ``max_state_bytes``, and retries by doubling on failed
        identification. Refused alongside ``warm_rows``. Default ``None``.
    ``forecast_rows``
        Multi-step row horizons ``h >= 1`` (up to 64) for single-step variance
        ``var_<label>_<t>`` and cumulative ``h``-row variance ``var_sum_<label>_<t>``
        (horizon 1 equals ``var_<t>``). Accepts a list (labeling horizons ``h<h>``) or a
        dict of custom names not starting with ``"sum"``. Always counts learned rows,
        not clock units. Default ``None``.
    ``max_forecast_work``
        Maximum multiply-adds per target per row allowed for ``forecast_rows``, up to
        ``2**30`` (4 per step for ``"garch"``/``"gjr"``, ``truncation + 2`` for
        ``"figarch"``, 164 for ``"egarch"``). Default ``None`` caps at ``2**20``
        (``1048576``).
    ``max_state_bytes``
        Maximum state size per group in bytes, including startup buffers and FIGARCH lag
        rings (default ``262144``, 256 KB; at most the bank's ``max_total_bytes``).
        ``warm_span`` checks live, issuing a readiness warning past half and failing
        before exceeding the cap.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row.
    `docs/OUTPUTS.md#garch
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#garch>`_ lists every
    field's type and null conditions:

    ``var_<t>``
        Per target: pre-row conditional variance prediction. Null before startup
        identification or below ``min_weight``.
    ``zscore_<t>``
        Per target: standardized residual ``e_t / sqrt(var_<t>)``. Null when either
        value is null.
    ``var_<h>_<t>``
        Per target and horizon in ``forecast_rows``: projected variance ``h - 1`` rows
        ahead from pre-row state, holding exogenous inputs at their learned weighted
        mean.
    ``var_sum_<h>_<t>``
        Per target and horizon in ``forecast_rows``: cumulative variance over the ``h``
        rows starting at the current row.
    ``weight_sum``
        Total learned weight before the current row and its decay (including startup
        rows; decayed under ``half_life`` or ``lam``).
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`). Startup emits
        ``"below_warm_rows"``, ``"not_identified"``, or ``"not_converged"``; under a
        decay, ``"not_identified"`` also marks a started fit whose decayed evidence no
        longer localizes its parameters (see Notes).
    ``coef``
        Post-row parameters per target: ``omega``, process dynamics (``alpha``, optional
        ``gamma``, ``beta``, or FIGARCH ``omega``, ``phi``, ``d``, ``beta``), exogenous
        ``pi_<f>``, and shape parameters (``nu``, ``lambda``). Named by
        :func:`coef_index`.

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`), ``ValueError`` for
    unknown ``vol`` or ``dist``, unsupported ``vol``/``dist``/``features``/``truncation``
    or ``variance_targeting`` combinations, more than 8 ``features``, ``truncation < 1``,
    invalid or conflicting ``warm_rows``/``warm_span``, invalid ``forecast_rows`` (below
    1, duplicate, over 64, or name starting with ``"sum"``), work exceeding
    ``max_forecast_work`` (or out-of-range cap), or state exceeding
    ``max_state_bytes``.

    .. rubric:: Update equation

    With conditional variance ``s_t``, return ``e_t``, standardized residual
    ``z_t = e_t / sqrt(s_t)``, and optional exogenous inputs ``x_t``:

    .. code-block:: text

        garch    s_t    = omega + pi' x_t + alpha * e_{t-1}**2 + beta * s_{t-1}
        gjr      s_t    = omega + pi' x_t + alpha * e_{t-1}**2
                          + gamma * 1[e_{t-1} < 0] * e_{t-1}**2 + beta * s_{t-1}
        egarch   ln s_t = omega + pi' x_t + alpha * (|z_{t-1}| - sqrt(2 / pi))
                          + gamma * z_{t-1} + beta * ln s_{t-1}
        figarch  s_t    = omega / (1 - beta) + sum_{j=1..M} lam_j * e_{t-j}**2
                 lam_1  = phi - beta + d,   lam_j = beta * lam_{j-1} + delta_j - phi * delta_{j-1}
                 delta_j = d * prod_{i=2..j} (i - 1 - d) / i

    After startup MLE, each learned row of weight ``w_t`` steps ``theta`` along the
    log-likelihood score ``g_t = 0.5 * w * d(ln s_t)/d(theta)`` (``w = z**2 - 1`` under
    normal innovations, bounded under t) with ``H``-metric projection ``Proj_H`` onto
    the admissible set (persistence at most ``1 - 1e-4``):

    .. code-block:: text

        W_t = d_t * W_{t-1} + w_t     (learned weight including startup; d_t = 1 undecayed)
        a_t = w_t / W_t
        H  <- H + a_t * (I_t - H)     (I_t = 0.5 * (d ln s)(d ln s)' or score outer product)
        theta <- Proj_H(theta + a_t * H**(-1) * g_t)

    Under ``half_life`` (or ``lam``), ``d_t = 0.5 ** (age_t / half_life)`` for the
    clock's step ``age_t`` since the last learned row, and the same gain ``a_t`` drives
    every running mean (``e**2``, the targeted score's centering and slope, the inputs'
    ``x_bar``, EGARCH's news bins, and ``z**4``), so each weighs a row by
    ``w * 0.5 ** (age / half_life)``. Kish's effective count reads the decayed sums:

    .. code-block:: text

        V_t = d_t**2 * V_{t-1} + w_t**2
        n_t = W_t**2 / V_t            (about 2.885 * half_life rows at unit weights)

    Multi-step horizons project recursively from ``f_1 = s_t`` (holding future inputs at
    their weighted mean ``x_bar`` via ``omega_bar = omega + pi' x_bar``):

    .. code-block:: text

        garch, gjr  f_h = omega_bar + (alpha + gamma / 2 + beta) * f_{h-1}
        egarch      L_h = omega_bar + beta * L_{h-1},
                    f_h = exp(L_h) * prod_{j=1..h-1} M(beta**(j-1))
        figarch     f_h = omega / (1 - beta) + sum_{j=1..M} lam_j * e_{t + h - 1 - j}**2
        sum         F_h = f_1 + ... + f_h

    .. rubric:: Examples

    This example simulates 20,000 GARCH(1,1) returns at ``(0.05, 0.08, 0.90)`` and
    prints the learned online coefficients:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        e, s, r = 0.0, 2.5, []
        for z in rng.standard_normal(20_000):
            s = 0.05 + 0.08 * e * e + 0.9 * s
            e = np.sqrt(s) * z
            r.append(e)
        pl.DataFrame({"r": r}).write_parquet("returns.parquet")

        model = rp.spec.garch("g", targets=["r"])
        bank = rp.ModelBank([model])
        bank.fit(pl.scan_parquet("returns.parquet"))
        coef = {row["term"]: row["coef"] for row in bank.coef().iter_rows(named=True)}
        print(f"alpha: true 0.08, found {coef['alpha']:.2f}")
        print(f"beta: true 0.90, found {coef['beta']:.2f}")

    .. code-block:: text

        alpha: true 0.08, found 0.07
        beta: true 0.90, found 0.91

    .. rubric:: See also

    - :func:`dcc`, for multivariate dynamic conditional correlation with GARCH margins.
    - :func:`ew_cov`, for fixed-decay exponentially weighted variance.
    - :func:`hawkes`, for self-exciting event clustering.

    .. rubric:: Notes

    **Startup identification and Gaussian QML gates.** Before handing off to online
    steps, projected Newton fits the startup buffer to a projected Newton gain of at
    most ``1e-6`` nats (``"not_converged"`` otherwise) and requires a likelihood-ratio
    test against constant variance spending ``0.001 / (j * (j + 1))`` on try ``j``
    (2 restrictions for GARCH, 3 for GJR/EGARCH/FIGARCH, plus 1 per input). Under
    ``dist="normal"`` (Gaussian QML), the score variance is ``(kappa - 1) / 2`` times
    expected information (Bollerslev and Wooldridge 1992). The gate computes
    ``c_z = max(1, (kappa_hat_z - 1) / 2)`` from fitted standardized residuals
    ``y / sqrt(s)``, divides the LRT by ``max(c_z, c_satt)`` where ``c_satt`` is the
    Kent (1982) Satterthwaite QML factor on the dynamics parameters, and multiplies
    expected-Fisher localization standard errors by ``sqrt(c_z)``. This holds false
    starts within ``3x`` nominal even down to ``t(3)`` while leaving ``dist="t"`` and
    ``"skewt"`` (factor 1) unchanged. Because ``dist="normal"`` divides by the fourth
    moment of standardized residuals, heavy-tailed series or even a single extreme
    return (inflating the divisor roughly by ``z**4 / n``) can lengthen startup wait;
    use ``dist="t"`` or ``"skewt"`` on heavy-tailed or outlier-prone series.

    **Localization and retries.** Startup parameters must satisfy Fisher localization
    bounds (``1 / (2 * Phi_inv(0.9995)) ≈ 0.152`` of domain width, halved on default
    starts without explicit ``warm_rows``/``warm_span``, plus ``1e-10`` Cholesky pivot
    conditioning on GARCH-X inputs). Active boundary optima are exempt from zero tests.
    Failed tries double the buffer up to each target's share of ``max_state_bytes``,
    then slide indefinitely. Very persistent interior processes (0.999) can exceed the
    default buffer cap under default cuts; pass explicit ``warm_rows`` to start sooner.

    **Stability guards and accuracy.** Pre-sample lags initialize to ``arch``'s
    ``0.94**i`` backcast of the first 75 squared returns. Student's t steps in
    ``ln(nu - 2)`` so ``nu > 2``. EGARCH holds ``0 <= alpha <= 1``, ``|gamma| <= 1``,
    ``0 <= beta < 1``, clamps variance within ``[1e-6, 1e6]`` of the running mean square
    (logarithmic growth above), and backtracks any step breaking the empirical Lyapunov
    contraction condition ``mean(ln |beta - (alpha * |z| + gamma * z) / 2|) < 0``.
    EGARCH horizons evaluate Nelson's (1991) exact closed-form normal news MGF. Across
    50 simulated 10,000-row series per form against ``arch``, all parameters fell within
    two standard errors on 46–50 series. Fixed state takes
    ``8 * (2k + q + m + n*(n + 1)/2 + 9)`` bytes per target (+ 512 bytes for EGARCH,
    ``8 * M`` for FIGARCH, + 16 bytes under a decay).

    **Decay.** The decayed recursion is first-order to the exact weighted QML fit of
    the same decayed rows: on simulated GARCH(1,1) series it lands a quarter to three
    quarters of a standard error from it, as near the true parameters as the exact
    fit. The start buffers its rows at their decayed weights and fits them as an
    undecayed start fits its rows, under the explicit start's (full-width) localization
    cuts whether or not ``warm_rows`` is given. Once started, each report reads the
    start's localization cuts at the held information ``H``, Kish's count ``n_t`` and
    ``c_z`` (from the running mean of ``z**4``): standard errors
    ``sqrt(c_z * (H**-1)_ii / n_t)``. Where they fail the row withholds
    ``"not_identified"`` while the parameters keep stepping. Measured on simulated
    GARCH(1,1) series, a fit is identified on none of the rows at half-lives of 25 to
    50 rows, about 10% at 100, 80% at 250 and all from 500; at 250 rows 10 to 16% of
    rows flicker between reported and withheld, under 2% at 500 and under 0.1% from
    1,000. For a shorter memory use :func:`ew_cov`, whose decayed mean square is an
    IGARCH with no constant. A started target whose decayed weight, the row's own
    included, falls under ``n_free`` times the row's weight (``n_free`` the fit's free
    parameters; after a gap of many half-lives) has too little evidence to determine
    its parameters, and goes back to its start.
    """
    model: dict[str, Any] = {"type": "garch"}
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if vol != "garch":
        model["vol"] = vol
    if dist != "normal":
        model["dist"] = dist
    if truncation is not None:
        model["truncation"] = truncation
    if variance_targeting:
        model["variance_targeting"] = True
    if warm_rows is not None:
        model["warm_rows"] = warm_rows
    if warm_span is not None:
        model["warm_span"] = warm_span
    if forecast_rows is not None:
        model["forecast_rows"] = (
            [[k, h] for k, h in forecast_rows.items()]
            if isinstance(forecast_rows, dict)
            else list(forecast_rows)
        )
    if max_forecast_work is not None:
        model["max_forecast_work"] = max_forecast_work
    return _common(name, model, targets=targets, features=list(features or []), **common)
