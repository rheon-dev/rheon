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
        Maximum coefficient standard error required to accept the initial
        startup fit, finite and above ``0``. Default ``0.1``; smaller values
        wait longer for tighter startup estimates. Checks raw standard errors
        for ARMA terms (``sigma2`` is unchecked) and, in units of the
        innovations' standard deviation, what a prediction one slot ahead
        reads of the level the features carry and of each feature's
        coefficient (see Notes). Across a gap a prediction reads more of the
        level, and nothing is promised of that. Features the rows cannot tell
        apart stay ``not_identified``. A constant or slowly changing feature
        needs ``1 / max_se ** 2`` rows by Kish's count, 100 at the default,
        and a ``half_life`` holds about ``2.9 * half_life``: under 35 rows it
        is never served at the default. Give ``max_se`` of at least
        ``1 / (2.9 * half_life) ** 0.5`` there. A start is tried on the rows
        its buffer holds, at most its share of ``max_state_bytes``.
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

    **Startup identification gate.** Each target buffers differenced slots
    until Kish's effective count ``(sum w)² / sum w²`` exceeds the parameter
    count plus ``d + s * D``, then maximizes the concentrated conditional
    log-likelihood ``-(W / 2) ln(S / W)``. Acceptance requires convergence
    strictly off stationarity and invertibility bounds (including
    ``|par| + 2 se < 1`` for one-coefficient factors), every coefficient
    standard error at most ``max_se``, and a chi-squared(2) likelihood-ratio
    test at spent level ``0.001 / (j * (j + 1))`` on try ``j`` confirming that
    each AR/MA pair does not cancel (such as ``(1, 0, 1)`` on white noise).
    Standardized feature checks reject collinear exogenous columns (at
    correlation ``0.99995``, polynomial SE hit ``0.044`` while feature SE
    remained ``3.7``). Rejected startups retry whenever Kish's count grows by
    50%; once accepted, the buffer replays into the online filter and is freed.

    **Features and the level.** With ``n`` Kish's count, ``C`` the
    coefficients' covariance over ``sigma2``, ``H`` the information a row
    gives (``C = H^-1 / n``), ``m`` and ``r`` the differenced features' means
    and root mean squares, and ``g = |A(1) / C(1)|`` the share of a level that
    the two polynomials' filter passes to a prediction (``0.2`` for an
    autoregression of ``0.8``), each feature's ``Q`` and the level are held to
    ``max_se``:

    .. code-block:: text

        lambda^2 = m' C m                               the level's variance
        a        = r_i |(C m)_i| / lambda               (0 where lambda = 0)
        Y^2      = max(0, r_i^2 C_ii - a^2) + max(0, a - lambda)^2
        l        = r_i^2 / (n H_ii)
        Q^2      = max(0, Y^2 - l) + min(l, 1 / n)
        level    = min(g lambda, 1 / sqrt(n))

    ``r_i^2 C_ii`` is the error on a row where the feature alone moves by its
    own size. ``Y`` leaves out the level's own error, once, and ``l`` is what
    the feature's rows leave of its coefficient, read no larger than the
    prediction reads it. What is left is what the other features add, held in
    full: two features that are nearly equal, or one that is nearly constant
    beside a constant, are predicted well until one of them moves alone, and
    are then off by hundreds of innovations. A fit that passes is off by at
    most ``lambda + 2 (l + max_se^2)^(1/2)`` innovations on such a row. A feature
    is read by its distance from 0, so one whose mean is many deviations
    away waits longer beside a constant (with a mean of 5 deviations, to row
    1,065, and of 29, past row 8,000, at an autoregression of 0.8): subtract
    its mean.

    **Reference parity and outliers.** Across five specs and eight seeds at
    10,000 rows, default ``max_se=0.1`` kept final parameters within ``0.4``
    statsmodels ``SARIMAX.fit`` standard errors (versus ``4.5`` to ``8`` off at
    ``0.15``–``0.2`` on near-canceling seasons). Online predictions use the
    conditional recursion so state stays linear in ``s``; passing ``params``
    runs the exact Kalman filter instead. Because ``sarima`` has no bounded
    loss, clean gross outliers before the bank: without a decay a single
    ``100``-sigma spike on an ARMA(1, 1) can flip the autoregressive sign for
    thousands of rows (under a decay it leaves at the decay's rate).

    **Decay.** Under ``half_life`` (or ``lam``) the estimate is that of the
    decayed conditional likelihood ``sum_t w_t f(age_t) e_t**2``. The start
    buffers its slots at their decayed weights and fits them as an undecayed
    start fits its slots, under the same gate; Kish's count tends to about
    ``2.885 * half_life`` rows at unit weights, so a half-life too short for
    the standard errors to pass ``max_se`` never starts. Once started, ``V``
    tends to ``half_life / ln 2`` rows and the gain to
    ``ln 2 / half_life``. The region is every moving-average factor
    invertible (the filters ``1 / C(B)`` the gradient runs through diverge
    outside it) and every autoregressive one stationary where
    ``enforce_stationarity`` is on; a step that would leave it is not taken
    (its parameters stay; ``R`` and ``sigma2`` step). Both undecayed and
    decayed runs step in the parameters' own coordinates so boundary stretching
    of the unconstrained startup transforms cannot overshoot the region. A
    started target whose decayed
    weight, the row's own included, falls under ``n`` times the row's weight
    (``n`` the parameters stepped; after a gap of many half-lives) holds too
    little evidence to determine its step, and goes back to its start.

    **The running gate.** Under a decay the evidence can shrink after the
    start: after a gap the rows that follow are fitted from a handful, and a
    series that turns to white noise lets a factor pair walk the ridge where
    it cancels. So before every report the start's checks are read again at
    the running fit with Kish's count of the decayed weights: a factor on its
    bound (``on_bound``), a standard error past ``max_se`` and a factor pair
    the evidence does not support, by the Wald form of the start's
    likelihood-ratio test (``not_identified``). A failing target is withheld
    while its steps go on. The start's check of a one-coefficient factor
    within two standard errors of its bound is not read again, since the
    step's projection holds the run inside: an AR(1) at 0.99 is withheld
    ``on_bound`` on 0.2% of rows at a half-life of 250 and none at 1,000.

    **After a change.** The recursion is not the decayed likelihood's exact
    maximum for some half-lives after an abrupt change: an ARMA(1, 1) moved
    from ``(0.5, 0.4)`` to ``(-0.3, 0.6)`` under a half-life of 300 sat 0.5,
    1.2, 1.4, 2.9 and 1.3 of the exact fit's standard errors from it at 0.5,
    1, 2, 4 and 8 half-lives after, its predictions as good as the exact
    fit's. A path through a ridge where a factor pair cancels sat 8 to 38
    standard errors off at two half-lives and within 1.3 at eight.

    **Clock breaks and state sizing.** Session changes or gaps past ``gap_cap``
    reset the differencing and lag buffers while keeping fitted parameters.
    Before startup, each buffered slot takes ``9 * (2 + k)`` bytes for ``k``
    features (oldest slots roll off at the cap); after startup, each target
    holds ``9 * (n + 2 + n² + L * (6 + 2 * k))`` bytes with
    ``n = k + p + q + P + Q`` and ``L = max(p + s * P, q + s * Q, 1)``. A
    decay adds its setting (25 bytes for a half-life); each target, while it
    buffers, a forward scale (17 bytes), and once started ``V2`` (12 bytes)
    and each feature's decayed mean and mean square (18 bytes a feature, and
    4 for the list).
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
