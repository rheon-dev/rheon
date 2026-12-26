"""The seasonal ARIMA builder, :func:`sarima`: a part of :mod:`rheon.spec`,
split from ``_spec.py`` to keep it under the repository's file-size cap.
Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


@_checked
def sarima(
    name: str,
    *,
    targets: TargetList,
    order: tuple[int, int, int] | list[int],
    seasonal_order: tuple[int, int, int, int] | list[int] | None = None,
    features: list[str] | None = None,
    enforce_stationarity: bool = True,
    enforce_invertibility: bool = True,
    max_se: float = 0.1,
    spacing: float | Duration | None = None,
    params: list[list[float]] | list[float] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Online seasonal ARIMA model with optional exogenous features.

    Use it to predict a series one slot ahead when non-seasonal or seasonal
    differencing and moving-average error terms matter, or to filter online
    from fixed parameters fitted offline. Use :func:`ar` for decaying pure
    autoregression without moving-average terms, or :func:`holt` for level,
    trend, and seasonal smoothing.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``gap_cap``, ``min_weight``,
    ``weight``, and ``group`` live in :mod:`rheon.spec`. Without ``half_life``
    or ``lam`` every learned row counts equally in the estimate; with one, a
    row's weight decays with its age, so estimated parameters follow a process
    that changes (see Notes). A decay is refused beside ``params``, which
    nothing estimates. ``window_size`` is not taken.
    ``fit_intercept`` has no effect (matching statsmodels'
    ``SARIMAX(..., trend="n")``): add a column of ones in ``features`` for a
    mean when ``d = D = 0``, or difference a series with a level so it does not
    read as a unit root (``on_bound``). Null targets hold their slot so
    seasonal lags stay aligned; zero-weight rows advance no clock on a row
    clock.

    ``targets``
        One or more numeric target columns, each fitted independently.
    ``order``
        Non-seasonal ``(p, d, q)`` orders for autoregression, differencing, and
        moving average, counted in slots. Required.
    ``seasonal_order``
        Optional seasonal ``(P, D, Q, s)`` orders and period ``s`` in slots
        (with ``s >= 2`` whenever ``P``, ``D``, or ``Q`` is positive). Default
        ``None`` (``(0, 0, 0, 0)``).
    ``features``
        Optional exogenous feature columns shared across targets, differenced
        alongside each target as statsmodels' ``exog``. Default ``None``.
    ``enforce_stationarity``
        Keep autoregressive polynomials inside the stationary region via
        statsmodels' ``SARIMAX`` transform. Default ``True``.
    ``enforce_invertibility``
        Keep moving-average polynomials inside the invertible region via
        statsmodels' ``SARIMAX`` transform. Default ``True``. Off, the fit
        is still kept invertible, because the predictions filter by the
        moving-average polynomial's inverse, which outside the region grows
        without bound: a startup fit outside is withheld (``on_bound``), a
        step that would leave the region is not taken, and a saved target
        found outside goes back to its startup. What the setting changes is
        the coordinates the fit is made in. ``SARIMAX`` with it off can
        return a non-invertible fit because its Kalman filter does not invert
        the polynomial; the conditional recursion here does.
    ``max_se``
        Maximum coefficient standard error required to accept the startup fit
        (and enforced by the running gate under decay), finite and above ``0``
        (default ``0.1``). Smaller values wait longer for tighter estimates.
        Checks raw standard errors for ARMA terms (``sigma2`` is unchecked) and
        innovation-standardized level and slope errors for exogenous features
        (see *Notes*). Collinear features remain ``not_identified``. Because a
        constant or slowly moving feature needs roughly ``1 / max_se**2`` rows
        by Kish's count (100 at the default) while decay holds at most
        ``~2.885 * half_life`` rows, half-lives below ``~35`` rows require
        raising ``max_se`` to at least ``1 / (2.8 * half_life) ** 0.5``. The
        startup buffer holds at most its share of ``max_state_bytes``.
    ``spacing``
        Duration of one slot in clock units (a number of clock units, or a
        duration such as ``"1h"`` on a temporal clock). Steps of ``n`` slots
        advance the series ``n`` slots with intermediate slots unobserved,
        carrying sub-slot remainders so jitter up to half a slot stays aligned.
        Default ``None`` (``1.0`` on numeric clocks; required on temporal
        clocks).
    ``params``
        Optional fixed parameter vector per target in statsmodels'
        ``SARIMAX(...).param_names`` order (features, ``ar``, ``ma``, ``ar.S``,
        ``ma.S``, then ``sigma2``), or one list for a single target. Runs the
        exact stationary Kalman filter with no warm-up buffer or gate. Default
        ``None`` (estimate online).
    ``max_state_bytes``
        Maximum packed state bytes per group, covering the startup buffer
        before acceptance and the online filter state afterward. Default
        ``262144`` (256 KiB), at most the bank's ``max_total_bytes``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row. See `docs/OUTPUTS.md#sarima
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#sarima>`_
    for types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: pre-row one-slot prediction and ``y - pred`` when the
        target is present. Null until the startup fit is accepted, below
        ``min_weight``, or when differencing needs an unobserved slot or
        feature.
    ``weight_sum``
        Accumulated weight across all rows before this row and its decay
        (decayed under ``half_life`` or ``lam``).
    ``settled_frac``, ``withheld_reason``
        Shared readiness fields (:mod:`rheon.spec`). ``withheld_reason`` may
        also read ``below_warm_rows`` while buffering or missing lags,
        ``not_converged``, ``on_bound`` (unit root or boundary coefficient),
        ``not_identified`` (standard error past ``max_se`` or canceling ARMA
        pair), or ``above_max_state_bytes``; under a decay the last three
        also after the start, from the running gate (see Notes).
    ``coef``
        Post-row parameters per target in statsmodels' order: features,
        ``ar.L1``..., ``ma.L1``..., ``ar.S.L<s>``..., ``ma.S.L<s>``..., then
        ``sigma2``. Named by :func:`coef_index`; null until startup succeeds.

    Optional diagnostic switches add their fields as documented in
    :mod:`rheon.spec`.

    .. rubric:: Raises

    ``TypeError``
        For invalid shared parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For ``half_life`` or ``lam`` beside ``params``, orders past the lag
        ceiling, seasonal
        period ``s < 2`` with positive seasonal orders, non-positive or
        non-finite ``spacing`` or ``max_se``, missing ``spacing`` on a temporal
        clock, or state exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    Let ``B`` be the one-slot backshift operator,
    ``w_t = (1 - B)^d (1 - B^s)^D y_t`` the differenced target, and ``xw_t``
    the differenced exogenous features:

    .. code-block:: text

        phi(B) Phi(B^s) (w_t - xw_t' b) = theta(B) Theta(B^s) e_t,   e_t ~ (0, sigma2)

    Once the startup fit in unconstrained coordinates is accepted, each
    learned row of weight ``w`` steps directly in the parameters' own
    coordinates ``par = (b, phi, theta, Phi, Theta)`` by Ljung and
    Söderström's recursive prediction error with ``psi = -de/dpar``:

    .. code-block:: text

        pred_t  = xw_t' b - sum_i A_i z_{t-i} + sum_j C_j e_{t-j},   z = w - xw' b
        V'      = f * V + w,   a = w / V'
        R'      = R + a * (psi psi' - R)
        cand    = par + a * R'^-1 psi e_t,   par' = cand if inside the region else par
        sigma2' = sigma2 + a * (e_t**2 - sigma2)
        V2'     = f**2 * V2 + w**2,          n = V**2 / V2   (under a decay)

    Here ``A`` and ``C`` are the non-leading coefficients of
    ``phi(B) Phi(B^s)`` and ``theta(B) Theta(B^s)``, and ``pred`` inverts
    differencing back to the original level of ``y_t``. ``f`` is the row's
    decay factor, ``0.5 ** (age / half_life)`` for its clock step ``age``
    (``1`` without a decay). A candidate ``cand`` that leaves the stable region
    (any non-invertible moving-average factor, or any non-stationary
    autoregressive factor when ``enforce_stationarity=True``) is not taken.
    On accepted undecayed steps, any moving-average (``q > 0``) or seasonal
    moving-average (``Q > 0``) block of ``R`` is rescaled by the exact
    Levinson-Szegő Fisher-metric congruence ``R <- T R T'``
    (``T = W(new)^-1 W(old)``, scalar ``sqrt((1 - old**2) / (1 - new**2))`` for
    ``q = 1``), while pure autoregressions reduce to exact recursive weighted
    least squares.

    .. rubric:: Examples

    Simulate an AR(1) with a seasonal moving average of period 4 and inspect
    the estimated coefficients after 3,000 rows:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        e = rng.standard_normal(3_004)
        u = [0.0] * 4
        for t in range(4, 3_004):
            u.append(0.6 * u[-1] + e[t] - 0.5 * e[t - 4])
        pl.DataFrame({"y": u[4:]}).write_parquet("series.parquet")

        model = rp.spec.sarima("s", targets=["y"], order=(1, 0, 0), seasonal_order=(0, 0, 1, 4))
        bank = rp.ModelBank([model])
        bank.fit(pl.scan_parquet("series.parquet"))
        coef = {row["term"]: row["coef"] for row in bank.coef().iter_rows(named=True)}
        print(f"ar.L1: true 0.6, found {coef['ar.L1']:.1f}")
        print(f"ma.S.L4: true -0.5, found {coef['ma.S.L4']:.1f}")

    .. code-block:: text

        ar.L1: true 0.6, found 0.6
        ma.S.L4: true -0.5, found -0.5

    .. rubric:: See also

    - :func:`ar`, for decaying autoregression without moving-average terms.
    - :func:`holt`, for level, trend, and seasonal exponential smoothing.
    - :func:`garch`, for conditional variance rather than conditional mean.

    .. rubric:: Notes

    **Startup and running identification gate.** Each target buffers differenced
    slots until Kish's effective count ``(sum w)² / sum w²`` exceeds the
    parameter count plus ``d + s * D``, then maximizes the concentrated
    conditional log-likelihood ``-(W / 2) ln(S / W)``. Acceptance requires
    convergence strictly off stationarity and invertibility bounds (including
    ``|par| + 2 se < 1`` for one-coefficient factors), every coefficient
    standard error at most ``max_se``, and a chi-squared(2) likelihood-ratio
    test at spent level ``0.001 / (j * (j + 1))`` on try ``j`` confirming that
    no AR/MA pair cancels (such as ``(1, 0, 1)`` on white noise). Rejected
    startups retry whenever Kish's count grows by 50%; once accepted, the
    buffer replays into the online filter and is freed. Under decay, the gate
    also runs on every post-startup row using the decayed Kish count,
    withholding targets whose factor hits a bound (``on_bound``), exceeds
    ``max_se``, or fails the Wald form of the canceling-pair test
    (``not_identified``) while continuing to step (the ``|par| + 2 se < 1``
    startup margin is omitted once projected online).

    **Features and the level.** With ``n`` Kish's count, ``C`` the
    coefficients' covariance over ``sigma2``, ``H`` the per-row information
    (``C = H^-1 / n``), ``m`` and ``r`` the differenced features' means and
    root mean squares, and ``g = |A(1) / C(1)|`` the level pass-through of the
    ARMA filter, each feature's error ``Q`` and the level are held to
    ``max_se``:

    .. code-block:: text

        lambda^2 = m' C m                               the level's variance
        a        = r_i |(C m)_i| / lambda               (0 where lambda = 0)
        Y^2      = max(0, r_i^2 C_ii - a^2) + max(0, a - lambda)^2
        l        = r_i^2 / (n H_ii)
        Q^2      = max(0, Y^2 - l) + min(l, 1 / n)
        level    = min(g lambda, 1 / sqrt(n))

    Passing guarantees at most ``lambda + 2 (l + max_se^2)^(1/2)`` innovations
    of error when one feature moves alone, rejecting collinear features or
    nearly constant columns beside an intercept. Because features are measured
    from zero, subtract large means from exogenous features to avoid prolonged
    startup waits beside a constant column.

    **Decay and regime shifts.** Under ``half_life`` or ``lam``, estimation
    tracks the decayed conditional likelihood ``sum_t w_t f(age_t) e_t**2``.
    At unit weights, Kish's count approaches ``2.885 * half_life``, ``V``
    approaches ``half_life / ln 2``, and the step gain approaches
    ``ln 2 / half_life``; half-lives too short to meet ``max_se`` stay
    withheld. Stepping directly in natural coordinates avoids boundary
    overshoots, leaving ``par`` unchanged (while stepping ``R`` and ``sigma2``)
    if a candidate leaves the invertible or stationary region. If decayed
    weight (including the current row) drops below ``n * w`` after a long gap,
    that target re-enters startup. After an abrupt parameter jump, the online
    recursion lags an exact weighted batch refit for several half-lives while
    staying accurate in one-step prediction.

    **Reference parity, outliers, and clock breaks.** Passing ``params`` runs
    the exact stationary Kalman filter; online estimation uses the conditional
    recursion so memory stays linear in ``s`` while matching statsmodels
    ``SARIMAX.fit`` closely without decay. Because ``sarima`` uses squared
    loss, clean extreme spikes upstream (without decay, a single gross outlier
    can distort ARMA estimates for thousands of rows). Session changes or gaps
    past ``gap_cap`` reset differencing and lag buffers while preserving fitted
    parameters.

    **State sizing.** Before startup, each buffered slot takes ``9 * (2 + k)``
    bytes for ``k`` features (oldest slots roll off at ``max_state_bytes``).
    After startup, each target holds
    ``9 * (n + 2 + n² + L * (6 + 2 * k))`` bytes with
    ``n = k + p + q + P + Q`` and ``L = max(p + s * P, q + s * Q, 1)``. Decay
    adds 25 bytes for the setting plus 17 bytes per buffering target, or
    ``12 + 18 * k + 4`` bytes per started target.
    """
    model: dict[str, Any] = {
        "type": "sarima",
        "order": list(order),
        "enforce_stationarity": enforce_stationarity,
        "enforce_invertibility": enforce_invertibility,
        "max_se": max_se,
    }
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if seasonal_order is not None:
        model["seasonal_order"] = list(seasonal_order)
    if spacing is not None:
        model["spacing"] = spacing
    if params is not None:
        flat: list[Any] = list(params)
        model["params"] = (
            [[float(v) for v in p] for p in flat]
            if flat and isinstance(flat[0], (list, tuple))
            else [[float(v) for v in flat]]
        )
    return _common(name, model, targets=targets, features=features or [], **common)
