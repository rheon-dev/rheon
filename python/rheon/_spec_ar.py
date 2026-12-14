"""The time-series builders, :func:`ar` and :func:`spectral`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import them from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


@_checked
def ar(
    name: str,
    *,
    targets: TargetList,
    lags: int | list[int],
    features: list[str] | None = None,
    ridge: float | None = None,
    select: Literal["aic", "aicc", "bic", "hqic"] | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    snapshot_every: float | Duration | None = None,
    max_rows_between_snapshots: int | None = None,
    window_budget: dict[Literal["thin", "refuse"], float] | None = None,
    spacing: float | Duration | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Exponentially weighted autoregression on each target's own past values.

    Use it to predict each series one step ahead from its recent lags and
    optional exogenous features without building lag columns in your query.
    Use :func:`vector_ar` when multiple series lead one another, :func:`sarima`
    when moving-average terms or differencing are needed, or :func:`holt` for
    a feature-free level-and-trend baseline.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``half_life``, ``lam``,
    ``gap_cap``, ``min_weight``, ``group``, and residual diagnostics live in
    :mod:`rheon.spec`. ``half_life`` or ``lam`` controls decay in clock units,
    and ``fit_intercept`` controls the constant ``c`` (matching statsmodels'
    ``trend="c"`` vs. ``trend="n"``). Without ``spacing``, zero-weight rows and
    null targets are predicted without entering the lag buffer; ``embargo`` is
    refused.

    ``targets``
        One or more numeric target columns, each fitted with its own lag buffer
        and regression state.
    ``lags``
        Autoregressive order ``p`` for lags ``1`` through ``p``, or a strictly
        increasing list of positive lags such as ``[1, 2, 24]``. Required.
        Without ``spacing``, lags count learned rows, not clock units; session
        changes or gaps past ``gap_cap`` empty the lag buffer while keeping the
        fitted moments.
    ``features``
        Optional exogenous feature columns shared across targets, placed after
        the lags in ``coef``. Default ``None`` (pure autoregression).
    ``ridge``
        Non-negative finite ridge penalty on lag and feature slopes on the
        weighted-mean scale of ``z zᵀ``, never applied to the intercept.
        Default ``None`` (``0.0``, ordinary least squares). Must be ``0`` when
        ``select`` is set.
    ``select``
        Online lag-order selector evaluated after each learned row: ``"aic"``,
        ``"aicc"``, ``"bic"``, or ``"hqic"`` picks ``q`` in ``0..p`` minimizing
        the criterion using Kish's effective count ``n = (sum w)² / sum w²``.
        ``"aicc"`` applies the Hurvich-Tsai correction
        ``n ln(RSS) + 2 K n / (n - K - 1)`` (with ``K`` counting mean
        parameters plus ``1`` for innovation variance) and skips orders where
        ``n - K - 1 <= 0``. Prefer ``"aicc"`` or ``"bic"`` under finite
        ``half_life`` because bounded effective counts cause uncorrected
        ``"aic"`` to overfit. Requires integer ``lags`` and ``ridge=0``;
        default ``None`` (use all lags).
    ``window_size``
        Hard window cutoff in clock units (rows without a clock, or a duration
        on a temporal clock), as in :func:`ewridge`. Rows older than
        ``window_size`` carry zero weight, though a row inside the window may
        still read lags from earlier values. Default ``None``.
    ``closed``
        Hard window boundary rule: ``"right"`` (default) excludes rows at exact
        age ``window_size``, while ``"both"`` includes them.
    ``snapshot_every``
        Snapshot spacing in clock units for hard-window subtraction, as in
        :func:`ewridge`. Default ``None``.
    ``max_rows_between_snapshots``
        Maximum rows between hard-window snapshots, as in :func:`ewridge`.
        Default ``None``.
    ``window_budget``
        Per-group snapshot memory limit in MiB across all targets, thinning or
        refusing past the cap as in :func:`ewridge`. Default
        ``{"refuse": 256}``.
    ``spacing``
        Slot spacing in clock units (a duration such as ``"1h"`` on a temporal
        clock) for calendar-aligned lags as in :func:`sarima`. Missing slots
        and null targets leave holes, and any row whose lag hits a hole is
        withheld with ``below_warm_rows`` instead of shifting lags backward.
        Default ``None`` (lags count learned rows).
    ``max_state_bytes``
        Fixed per-group state byte cap, checked when the spec is built. Default
        ``262144`` (256 KiB), at most the bank's ``max_total_bytes``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row. See `docs/OUTPUTS.md#ar
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#ar>`_ for
    types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: pre-row prediction from the target's lags and row features,
        and ``y - pred`` when the target is present. Null while the lag buffer
        refills, while the fit is not identified, past ``max_error_inflation``,
        or below ``min_weight``.
    ``weight_sum``
        Accumulated weight across all rows before this row and before its
        decay, including the opening ``max(lags)`` rows.
    ``settled_frac``, ``withheld_reason``
        Shared readiness fields (:mod:`rheon.spec`). ``withheld_reason`` reads
        ``below_warm_rows`` while lags refill, ``not_identified`` while the
        Gram is singular, or ``above_max_error_inflation`` at the noise gate.
    ``coef``
        Post-row coefficients per target: ``intercept`` (when fitted),
        ``lag1``, ``lag2``, and so on in order, then exogenous features. Lags
        above the chosen ``select`` order report ``0``. Named by
        :func:`coef_index`; null until the target has a fit.

    Optional diagnostic switches add their fields as documented in
    :mod:`rheon.spec`.

    .. rubric:: Raises

    ``TypeError``
        For invalid shared parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For empty, zero, or non-increasing ``lags``, lags past ``2**20`` when
        ``max_state_bytes`` is omitted, negative or non-finite ``ridge``,
        ``select`` with list ``lags`` or positive ``ridge``, ``embargo``, or
        fixed state exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    For target ``y`` with lags ``l_1 < ... < l_q``, row ``t`` forms design
    vector ``z_t = (y_{t-l_1}, ..., y_{t-l_q}, x_t)`` from the target's most
    recent learned values. Let ``lam = 0.5 ** (d_clock / half_life)``, ``w`` be
    the row weight, ``W`` the shared weight, and ``W_y`` the target's own
    learned weight:

    .. code-block:: text

        pred_t = c + b · z_t                   from the fit before the row
        W'     = lam * W + w                   weight_sum reads W
        W_y'   = lam * W_y + w                 learned row of target only
        S'     = (lam * W_y * S + w * z zᵀ) / W_y'   centered weighted mean
        r'     = (lam * W_y * r + w * z y) / W_y'    centered weighted mean
        b      = (S + ridge * I)⁻¹ r           solved after each learned row
        c      = y_bar - b · z_bar             weighted means

    A row learns into a target when ``w > 0`` and the target is non-null. It
    enters ``S`` and ``r`` once ``max(lags)`` prior learned values fill the
    buffer; earlier rows and null targets only decay existing sums by ``lam``.

    .. rubric:: Examples

    Simulate ``y = 2 + 0.6 y_{-1} - 0.3 y_{-2} + e`` and recover the lag
    coefficients after 20,000 rows:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        y = [5.0, 5.0]
        for e in rng.standard_normal(20_000):
            y.append(2.0 + 0.6 * y[-1] - 0.3 * y[-2] + e)
        pl.DataFrame({"y": y}).write_parquet("series.parquet")

        model = rp.spec.ar("a", targets=["y"], lags=2, half_life=float("inf"))
        bank = rp.ModelBank([model])
        bank.fit(pl.scan_parquet("series.parquet"))
        coef = {row["term"]: row["coef"] for row in bank.coef().iter_rows(named=True)}
        print(f"lag1: true 0.6, found {coef['lag1']:.2f}")
        print(f"lag2: true -0.3, found {coef['lag2']:.2f}")

    .. code-block:: text

        lag1: true 0.6, found 0.60
        lag2: true -0.3, found -0.31

    .. rubric:: See also

    - :func:`vector_ar`, for coupled lags across multiple targets and Granger
      tests.
    - :func:`sarima`, for differencing and moving-average error terms.
    - :func:`ewridge`, for least squares on custom lag columns made in a query.
    - :func:`holt`, for level-and-trend smoothing without autoregressive lags.
    - :func:`garch`, for conditional variance rather than conditional mean.

    .. rubric:: Notes

    **Reference parity.** With decay off and ``ridge=0``, coefficients match
    statsmodels' ``AutoReg(y, lags, trend="c", exog=x).fit()`` within ``1e-9``
    relative on well-conditioned streams over 20,000 rows. Under finite decay,
    coefficients match weighted least squares with weights ``w * lam**age``.

    **Identification and warm-up gates.** A target emits predictions once
    ``S + ridge * I`` is positive definite (every Cholesky pivot above
    ``1e-10`` of its diagonal, checked on every learned row and every window
    trim) and the noise gate ``sqrt(1 + edf / (n_kish - edf - 1)) <=
    max_error_inflation`` passes (default ``sqrt(2)``, using the selected
    order's ``edf`` under ``select``). Because both conditions guard early
    rows, ``min_weight`` defaults to ``0``. Under ``select``, orders with
    residual degrees of freedom below ``1`` are excluded so exact interpolations
    never win, and ``"hqic"`` waits until ``n > 1``.

    **Coefficient standard errors.** ``emit_se_coef=True`` computes per-term
    standard errors from the fit's inverse Gram factor times the deflated noise
    standard deviation ``sqrt(S)`` under the default
    ``error_inflation_form="bound"`` (removing warm-up leverage inflation while
    keeping ``sigma``, ``zscore``, drift, and conformal intervals on predictive
    scale ``eps * sqrt(S)``). Under ``select``, standard errors read the
    leading block of the chosen order and emit null for lags above it.

    **Trends, seasonality, and state sizing.** ``ar`` omits built-in trend or
    seasonal flags because ``gap_cap`` shortens long gaps inside the model and
    would drift an internal phase counter. Compute trend or Fourier terms from
    the raw clock column with Polars' ``with_columns`` before the bank and pass
    them in ``features``. Per-target state takes ``8 * max(lags)`` bytes for
    the lag buffer plus at most ``8 * (4 * k**2 + 17 * k + 64)`` bytes for the
    fit with ``k`` coefficients.
    """
    model: dict[str, Any] = {
        "type": "ar",
        "lags": lags,
        "window_size": window_size,
        "closed": closed,
        "snapshot_every": snapshot_every,
        "max_rows_between_snapshots": max_rows_between_snapshots,
        "window_budget": window_budget,
    }
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if ridge is not None:
        model["ridge"] = ridge
    if select is not None:
        model["select"] = select
    if spacing is not None:
        model["spacing"] = spacing
    return _common(name, model, targets=targets, features=features or [], **common)


@_checked
def spectral(
    name: str,
    *,
    targets: TargetList,
    periods: list[float | Duration],
    spacing: float | Duration | None = None,
    method: Literal["dft", "lomb_scargle"] = "dft",
    scaling: Literal["density", "spectrum"] | None = None,
    detrend: bool = True,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    snapshot_every: float | Duration | None = None,
    max_rows_between_snapshots: int | None = None,
    window_budget: dict[Literal["thin", "refuse"], float] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Exponentially weighted Fourier and Lomb-Scargle spectral power at chosen periods.

    Use it to track the strength of known cycles online, such as daily load
    rhythms or sensor harmonics, on regular or irregular clocks. Use :func:`ar`
    to predict a series from its own lags, or :func:`ew_cov` for overall
    variance without decomposing into cycle periods.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``half_life``, ``lam``,
    ``gap_cap``, ``weight``, and ``group`` live in :mod:`rheon.spec`. A row's
    ``weight`` scales its transform amplitude, zero-weight rows and null
    targets add nothing while still reading power, and session changes or gaps
    past ``gap_cap`` clear the transform because phase continuity breaks.
    ``features`` is refused.

    ``targets``
        One or more numeric target columns, each transformed independently.
    ``periods``
        Up to 4,096 finite positive periods to evaluate, in clock units (or
        durations on a temporal clock). Under ``method="dft"``, every period
        must be at least ``2 * spacing`` (the Nyquist limit);
        ``method="lomb_scargle"`` accepts any finite positive period. Required.
    ``spacing``
        Expected clock units between consecutive rows, matching scipy's
        ``1 / fs`` to set the Nyquist limit and ``"density"`` scale. Default
        ``None`` (``1.0``, one clock unit per row).
    ``method``
        Spectral estimator: ``"dft"`` (default) for the exponentially weighted
        discrete Fourier transform, or ``"lomb_scargle"`` for generalized
        Lomb-Scargle power in ``[0, 1]`` on irregular clocks (the weighted
        variance share explained by ``a cos + b sin``, matching scipy's
        ``lombscargle(normalize=True, floating_mean=detrend)``).
    ``scaling``
        Normalization for ``method="dft"``: ``"density"`` (default when
        ``None``, ``c * |X|² * spacing / sum(a²)``) or ``"spectrum"``
        (``c * |X|² / (sum a)²``), with ``c = 1`` at zero and Nyquist
        frequencies and ``2`` elsewhere. Refused when ``method="lomb_scargle"``.
    ``detrend``
        Whether to subtract the weighted mean before evaluating power, matching
        scipy's ``detrend="constant"`` and ``floating_mean=True``. Default
        ``True``.
    ``window_size``
        Hard window cutoff in clock units (rows without a clock, or a duration
        on a temporal clock) for sliding-window power over recent rows. Session
        changes and capped gaps clear the window. Default ``None``.
    ``closed``
        Hard window boundary rule: ``"right"`` (default) excludes rows at exact
        age ``window_size``, while ``"both"`` includes them.
    ``snapshot_every``
        Block-closing cadence in clock units under ``window_size``, as in
        :func:`ewridge`. Default ``None``.
    ``max_rows_between_snapshots``
        Maximum rows per closed block under ``window_size``, as in
        :func:`ewridge`. Default ``None``.
    ``window_budget``
        Per-group memory limit in MiB for hard-window blocks, thinning adjacent
        blocks or refusing past the cap as in :func:`ewridge`. Default
        ``{"refuse": 256}``.
    ``max_state_bytes``
        Maximum packed state bytes per group, checked when the spec is built.
        Default ``262144`` (256 KiB), at most the bank's ``max_total_bytes``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row. See `docs/OUTPUTS.md#spectral
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#spectral>`_
    for types and full null rules:

    ``power_p<k>_<t>``
        Pre-row power for target ``<t>`` at period index ``<k>`` in
        ``periods``. Null before the target's first row, and under
        ``method="lomb_scargle"`` while observed phases cannot yet separate
        cosine from sine or the target has not varied.
    ``weight_sum``
        Accumulated weight before learning the row and before the row's decay.
    ``settled_frac``, ``withheld_reason``
        Shared readiness fields (:mod:`rheon.spec`).

    .. rubric:: Raises

    ``TypeError``
        For ``features`` (not accepted by this model) or invalid shared
        parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For empty ``periods``, more than 4,096 periods, non-finite or
        non-positive periods, periods below ``2 * spacing`` under
        ``method="dft"``, non-positive ``spacing``, unknown ``method`` or
        ``scaling``, ``scaling`` beside ``method="lomb_scargle"``, or state
        exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    For each row with clock step ``d``, weight ``w``, target value ``x``,
    decay ``lam = 0.5 ** (d / half_life)``, frequency ``f = 1 / period``, and
    phase rotation ``r = exp(2 * pi * i * f * d)``:

    .. code-block:: text

        X <- lam * r * X + w * x       U <- lam * r * U + w
        A <- lam * A + w               B <- lam * B + w * x      Q <- lam**2 * Q + w**2
        P = c * |X - m * U|**2 * spacing / Q      (density; m = B / A with detrend)

    ``X`` is the exponentially weighted Fourier sum at amplitudes
    ``w * lam**age`` referenced to the current clock, ``U`` is the amplitude
    transform that removes mean ``m``, and ``c`` equals ``1`` at zero and
    Nyquist frequencies and ``2`` elsewhere. Under ``method="lomb_scargle"``,
    two additional sums ``V`` (at frequency ``2 * f``) and ``S`` (weighted
    ``x**2``) yield the normalized variance share:

    .. code-block:: text

        V <- lam * r**2 * V + w        S <- lam * S + w * x**2
        CC = (A + Re V) / 2            SS = (A - Re V) / 2       CS = Im V / 2
        YC = Re X                      YS = Im X                 YY = S
        P  = (SS * YC**2 - 2 * CS * YC * YS + CC * YS**2) / ((CC * SS - CS**2) * YY)

    Under ``detrend=True``, each Lomb-Scargle sum is centered by ``U`` and
    ``B / A`` before evaluating ``P``.

    .. rubric:: Examples

    Detect a 24-hour cycle buried in unit-variance noise:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(1)
        t = np.arange(24 * 60, dtype=float)
        y = np.sin(2 * np.pi * t / 24) + rng.standard_normal(t.size)
        pl.DataFrame({"y": y}).write_parquet("hourly.parquet")

        spec = rp.spec.spectral("s", targets=["y"], periods=[24.0, 10.0], half_life=float("inf"))
        out = pl.scan_parquet("hourly.parquet").rheon.fit_predict([spec]).collect()
        last = out["s"][-1]
        print(f"24 h: {last['power_p0_y']:.1f}, 10 h: {last['power_p1_y']:.1f}")

    .. code-block:: text

        24 h: 684.0, 10 h: 1.4

    .. rubric:: See also

    - :func:`ar`, to predict a series from its own autoregressive lags.
    - :func:`ew_cov`, for running variance without cycle decomposition.

    .. rubric:: Notes

    **Reference parity and platform precision.** Without decay on an evenly
    spaced clock, ``method="dft"`` matches scipy's ``periodogram`` to ``1e-9``
    and ``method="lomb_scargle"`` matches scipy's ``lombscargle`` to ``1e-9``.
    All ``sin`` and ``cos`` evaluations use a portable implementation so phase
    rotations match to the bit across platforms; rotations are cached whenever
    the clock step stays constant. Under ``method="lomb_scargle"``, sums anchor
    automatically around large nonzero means so series centered at ``1e8``
    retain accuracy.

    **Hard-window blocks and state sizing.** Under ``window_size``, rows group
    into blocks referred to each block's opening clock, rotated once onto a
    reference origin that refreshes every two windows so power stays within
    ``1e-12`` of the direct sum over ten million rows even on clocks near
    ``2**40``. A whole block drops as soon as its first row ages past
    ``window_size``. Per-target state takes ``8 * (4 * F + 3)`` bytes for ``F``
    periods under ``"dft"``, ``8 * (6 * F + 4)`` under ``"lomb_scargle"``, and
    ``8 * (6 * F + 5)`` with ``detrend=True``; each hard-window block for ``n``
    targets takes ``8 * (4 + n * (4 * F + 3))`` bytes (``6 * F + 4`` for
    Lomb-Scargle).
    """
    model: dict[str, Any] = {
        "type": "spectral",
        "periods": periods,
        "spacing": spacing,
        "method": method,
        "scaling": scaling,
        "detrend": detrend,
        "max_state_bytes": None,
        "window_size": window_size,
        "closed": closed,
        "snapshot_every": snapshot_every,
        "max_rows_between_snapshots": max_rows_between_snapshots,
        "window_budget": window_budget,
    }
    return _common(name, model, targets=targets, features=[], **common)
