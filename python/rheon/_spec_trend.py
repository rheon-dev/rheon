"""The trend model's builder, :func:`holt`: a part of
:mod:`rheon._spec` in a file of its own, keeping that one under
``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents it with the rest.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration, duration_text
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


@_checked
def holt(
    name: str,
    *,
    targets: TargetList,
    trend_half_life: float | Duration | None = None,
    trend: bool = True,
    forecast_spans: list[float | Duration] | dict[str, float | Duration] | None = None,
    seasonal: Literal["add", "mul"] | None = None,
    seasonal_periods: int | None = None,
    period: float | Duration | None = None,
    seasonal_half_life: float | Duration | None = None,
    damping_half_life: float | Duration | None = None,
    start: Literal["warm", "known", "heuristic"] | None = None,
    initial_level: float | list[float] | None = None,
    initial_trend: float | list[float] | None = None,
    initial_seasonal: list[float] | list[list[float]] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Exponentially weighted Holt linear trend and seasonal Holt-Winters smoothing.

    Use it as a fast feature-free baseline that extrapolates each target's own
    level, slope, and optional seasonal cycle. Run it alongside a regression
    such as :func:`ewridge` with ``emit_sigma=True`` or compare both with
    :func:`seqtest` to verify that features earn their place. Use :func:`ar`
    or :func:`sarima` when autoregressive lags or moving-average errors matter.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``half_life``, ``lam``,
    ``gap_cap``, ``min_weight``, ``group``, and residual diagnostics live in
    :mod:`rheon.spec`. ``half_life`` or ``lam`` controls level decay in clock
    units (``inf`` disables decay), and ``level_half_life`` is refused.
    ``fit_intercept`` has no effect because the level acts as the intercept,
    and ``features`` is refused.

    ``targets``
        One or more numeric target columns, each fitted independently.
    ``trend_half_life``
        Decay half-life of the slope in clock units, finite and above ``0`` or
        ``float("inf")``. Defaults to four times the level ``half_life`` so the
        trend adapts more slowly than the level. ``float("inf")`` estimates the
        whole-history drift rather than pinning the trend to zero. Refused when
        ``trend=False``.
    ``trend``
        Whether to estimate a slope alongside the level. Default ``True``. Set
        ``False`` for simple exponential smoothing, which holds the slope at
        zero and emits the exponentially weighted mean of each target.
    ``forecast_spans``
        Optional horizons ahead of each row, in clock units (rows without a
        clock, or a duration such as ``"30d"`` on a temporal clock), at which
        to extrapolate the pre-row level and slope and their integral over the
        span. Pass a list of up to 64 finite non-negative spans (named
        ``h<span_value>`` or by duration text) or a dict mapping custom names
        not starting with ``"sum"`` to spans. Default ``None``. Supported on
        ``start="warm"`` and on ``start="known"`` without ``seasonal`` or
        ``damping_half_life``; refused beside ``seasonal``,
        ``damping_half_life``, or ``start="heuristic"``.
    ``seasonal``
        Seasonal component kind: ``"add"`` adds a seasonal offset to the level
        and ``"mul"`` multiplies the level by a positive seasonal factor.
        Default ``None`` (no seasonality). Requires ``seasonal_periods``,
        ``seasonal_half_life``, and ``start`` set to ``"known"`` or
        ``"heuristic"``.
    ``seasonal_periods``
        Number of seasonal phases ``m`` per cycle, an integer at least ``2``.
        Required with ``seasonal``; default ``None``.
    ``period``
        Length ``P`` of one seasonal cycle in clock units (a duration on a
        temporal clock), divided into ``m`` equal phase buckets of width
        ``P / m``. Defaults to ``seasonal_periods``, giving one phase per clock
        unit.
    ``seasonal_half_life``
        Decay half-life of each seasonal phase in clock units, above ``0`` or
        ``float("inf")`` to hold initial seasonal factors fixed. Required with
        ``seasonal``; default ``None``.
    ``damping_half_life``
        Trend damping half-life ``h`` in clock units, scaling the slope by
        ``0.5 ** (1 / h)`` per clock unit so multi-step extrapolations level
        off. Default ``None`` (undamped, equivalent to ``float("inf")``).
        Requires ``trend=True`` and ``start`` set to ``"known"`` or
        ``"heuristic"``.
    ``start``
        Initialization rule. ``"warm"`` (default) starts from zero weight with
        adaptive line-fit warm-up and supports non-seasonal, undamped fits
        only. ``"known"`` starts from ``initial_level``, ``initial_trend``, and
        ``initial_seasonal``, read as the state of a fit that has run for a
        long time on rows like the ones to come. A level that is a guess is
        kept for a half-life: use ``"warm"`` or ``"heuristic"`` for one.
        ``"heuristic"`` buffers each target's opening rows (10 without a
        season, or 5 seasons) to estimate starting states before replaying
        them, withholding those rows as ``below_min_weight`` when
        ``min_weight > 0`` or ``below_warm_rows`` otherwise. The estimates are
        weighed as the rows they came from, so its gains begin larger than a
        known start's and settle to the same ones.
    ``initial_level``
        Starting level under ``start="known"``, one unit of the clock before
        the first row (a second on a temporal clock), or one season bucket
        under ``seasonal``: one float for a single target or one per target.
        Default ``None``.
    ``initial_trend``
        Starting slope per unit of the clock, at the same moment as
        ``initial_level``, under ``start="known"``: one float for a single
        target or one per target. Default ``None``.
    ``initial_seasonal``
        Starting seasonal values under ``start="known"`` with ``seasonal``: a
        list of ``seasonal_periods`` floats starting at phase 0 (or one list
        per target). Default ``None``.
    ``max_state_bytes``
        Maximum packed state bytes per group, including any buffered
        ``start="heuristic"`` buckets. Default ``262144`` (256 KiB), at most
        the bank's ``max_total_bytes``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row. See `docs/OUTPUTS.md#holt
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#holt>`_ for
    types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: pre-row prediction and ``y - pred`` when the target is
        present. A target's first observation sets its initial level, so
        ``pred_<t>`` is null on that row.
    ``weight_sum``
        Accumulated weight before learning the row and before the row's decay.
    ``settled_frac``
        Progress toward steady state under decay before the row, or null when
        decay is off.
    ``withheld_reason``
        Reason predictions were withheld, or null when emitted. Multiplicative
        seasons also tag non-positive rows with ``target_not_positive`` while
        keeping their pre-row prediction.
    ``forecast_<h>_<t>``, ``forecast_sum_<h>_<t>``
        Present when ``forecast_spans`` is set: extrapolated value at horizon
        ``h`` ahead of the row and its integral over ``[0, h]``, read before
        learning. Null whenever ``pred_<t>`` is null.
    ``coef``
        Post-row ``[level, trend]`` per target, followed by ``seasonal_0``
        through ``seasonal_<m-1>`` when seasonal. Named by :func:`coef_index`.
        Null for targets not yet observed; ``trend`` is ``0`` when
        ``trend=False``.

    Optional diagnostic switches add their fields as documented in
    :mod:`rheon.spec`.

    .. rubric:: Raises

    ``TypeError``
        For ``features`` (not accepted by this model), ``level_half_life`` (use
        ``half_life``), or invalid shared parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For non-positive ``trend_half_life``, ``trend_half_life`` beside
        ``trend=False``, invalid ``forecast_spans`` (negative, non-finite,
        duplicate, more than 64 entries, a name starting with ``"sum"``, or
        paired with ``seasonal``, ``damping_half_life``, or
        ``start="heuristic"``), invalid seasonal or start combinations, or
        state exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    For each row and target, let ``s`` be the elapsed clock since the target's
    previous observation (each step capped at ``gap_cap`` or set to
    ``session_gap`` at a session change), ``w`` the row weight, ``e = y - pred``
    the residual, ``l`` the level, ``b`` the slope, ``W`` the level's decayed
    weight, and ``V`` the decayed clock the slope was measured over. Decay factors are
    ``lam_l = 0.5 ** (s / half_life)`` and
    ``lam_b = 0.5 ** (s / trend_half_life)``. A slope measured over the step
    counts the clock ``c = min(s, sqrt(3) / log(2) * trend_half_life)``, which
    is ``s`` up to 2.5 trend half-lives. The warm-start form also tracks
    undecayed line-fit sums ``S0`` (weight), ``a`` (mean age), and ``Q``
    (age sum of squares):

    .. code-block:: text

        pred = l + b * s                          extrapolate s clock units ahead
        textbook:  g_t = w / (lam_l * W + w)      W' = lam_l * W + w
                   h_t = g * (c / s) / (lam_b * V + c)
                                                  V' = lam_b * V + c
        line fit:  S0' = S0 + w
                   a'  = S0 * (a + s) / S0'
                   Q'  = Q + S0 * w * (a + s)**2 / S0'
                   g_f = w * (1 / S0' + a'**2 / Q')
                   h_f = w * a' / Q'
        l' = pred + g * e      g = g_f under half_life = inf, else max(g_f, g_t)
        b' = b + h * e         h = h_f under trend_half_life = inf,
                               else max(h_f, h_t)

    Multi-horizon extrapolations project the pre-row level and trend across
    span ``delta`` without decaying over the span:

    .. code-block:: text

        f(delta) = l + b * (s + delta)            f(0) = pred
        F(delta) = delta * (l + b * (s + delta / 2))

    Under ``trend=False``, ``g = g_t`` for every half-life and ``b = 0``. A
    target's first observation sets ``l = y``, ``W = S0 = w``, ``a = Q = 0``,
    and ``b = 0`` without emitting a prediction.

    .. rubric:: Examples

    Fit a noisy series starting at 10 and rising 0.5 per row, then inspect the
    estimated level and slope:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        t = np.arange(2_000)
        y = 10.0 + 0.5 * t + rng.standard_normal(2_000)
        pl.DataFrame({"y": y}).write_parquet("trend.parquet")

        holt = rp.spec.holt("holt", targets=["y"], half_life=200.0)  # no features
        bank = rp.ModelBank([holt])
        bank.fit(pl.scan_parquet("trend.parquet"))  # learn every row, keep no output
        coef = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
        print(f"level: true {10.0 + 0.5 * t[-1]:.1f}, found {coef['level']:.1f}")
        print(f"trend: true 0.50, found {coef['trend']:.2f}")

    .. code-block:: text

        level: true 1009.5, found 1009.5
        trend: true 0.50, found 0.50

    .. rubric:: See also

    - :func:`seqtest`, to test whether a feature model predicts closer than
      this baseline.
    - :func:`ewridge`, a feature regression to benchmark against :func:`holt`.
    - :func:`ar`, for autoregressive lags under exponential decay.
    - :func:`sarima`, for differencing and moving-average terms.
    - :meth:`rheon.polars.ModelBank.predict`, which extrapolates the saved
      level and trend to new clock values.

    .. rubric:: Notes

    **Adaptive warm-start gains.** Each warm-start row takes the larger of the
    textbook gain and the exact weighted least-squares line-fit gain. When
    ``half_life=float("inf")``, the line-fit gain always wins and reproduces
    statsmodels' ``WLS`` on ``(1, t)`` to ``1e-15`` (when ``Q = 0`` because
    every row shares one clock value, ``g_f = w / S0'`` and ``h_f = 0``). When
    ``trend_half_life=float("inf")`` beside a finite level half-life, the slope
    learns from residuals against the decaying level and lands within 0.2% to
    1% of the full-history line slope at level half-life 5 over 3,000 rows.
    Under finite half-lives, line-fit gains decay as ``1 / n`` and ``1 / n**2``
    so textbook gains take over within a few half-lives and match statsmodels'
    ``Holt``. Without line-fit gains, ``1 / n`` warm-up pins the trend to the
    first observation, accumulating ``ln n`` noise drift (up to 11 on a flat
    40,000-row stream with noise 0.5 across 50 seeds).

    **Uneven steps.** A slope measured over a step ``s`` counts ``s``, so
    once the textbook gains take over the trend is the level's total move over
    its total clock, each step's share decayed by its age. A short step carries
    mostly noise divided by a small ``s`` and so moves the trend little. A
    row's weight counts in how far it moves the level and nowhere else. A row
    at the last row's clock (``s = 0``) adds what it moves the level by to the
    total move and nothing to the clock. While every row so far shares one
    clock there is no slope, and ``b`` stays ``0``. On a clock of even steps
    the step cancels and the recursion is the textbook's.

    **Very long gaps.** A slope measured over a stretch ``s`` is the mean slope
    over it, and differs from the slope at its end for two reasons. The slope
    itself drifted meanwhile, with a variance that grows as ``s``. The level
    wandered too, which blurs the slope by a variance that falls as ``1 / s``.
    So a longer stretch tells more, up to a length where the two balance, and
    less past it. For any two half-lives that length is at most ``sqrt(3) /
    log(2)``, about 2.5, trend half-lives. A slope over a longer step counts
    that much clock and no more. Counted at its whole step, one gap of 1,000
    half-lives would hold the gap's mean slope for ten half-lives after it.

    **Simple exponential smoothing.** With ``trend=False``, the level equals
    the weighted mean of observations at weights ``w * 0.5 ** (age /
    half_life)``, matching pandas' ``ewm(adjust=True)`` at unit weights.

    **Horizon extrapolations.** ``forecast_spans`` uses clock units rather than
    row counts because the trend is per clock unit and future arrival times are
    unknown. No analytical horizon variance is emitted because textbook
    exponential-smoothing variance assumes fixed gains on evenly spaced,
    equal-weight rows and ``holt`` stores no noise variance of its own.

    **Seasons, damping, and fixed starts.** Under ``start="known"``, the start
    is read as the state of a fit that has run for a long time on rows like
    the ones to come. The first learned row moves the
    level by ``u = 1 - 0.5 ** (T / half_life)`` of its error whatever its
    weight, ``T`` the clock since the start stood, one clock unit (a season
    bucket under ``seasonal``) before the first row. From then on the level is
    a weighted mean of weight ``A / u``, ``A`` the decayed weight of the rows
    learned since the start: they have filled the share ``u`` of the span a
    steady-state weight covers. The slope counts ``c`` here too, from the
    steady-state ``V = c / (1 - lam_b)``. So

    - every weight times a constant changes no forecast;
    - rows of weight 1 at the start's own step match statsmodels'
      ``ExponentialSmoothing`` operation for operation, and at another even
      step reach its constant gain as ``(n - 1) / n`` at row ``n``;
    - the first rows set the unit of weight: a first row 100 times lighter or
      heavier than the rest costs about 1.7 times the error over the next ten
      rows, gone after about 50;
    - on rows much closer than one clock unit the first row is taken at a large
      gain and the start is mostly given up (2.6 times the error over ten rows
      at 60 rows a unit): give the clock in a unit near the rows' spacing;
    - rows at one clock value are taken in the order they come until the start
      is forgotten, which moves a forecast by up to 0.5 noise standard
      deviations early on, and a row of weight 2 is only near the row twice.

    Under ``start="heuristic"``, the start is an estimate from the rows it
    held, and is weighed as one. The states are those of statsmodels'
    heuristic, and the held rows are replayed from them as a known start would
    learn them. So on rows of weight 1 a step apart the first forecast served
    is that of statsmodels' ``ExponentialSmoothing``. From there:

    - the level weighs what the held rows do (``u = 1``);
    - the slope's ``V`` is at most the clock its line was fitted over, ten
      values;
    - a seasonal value weighs at most what its phase's held rows do.

    So the gains begin larger than the constant ones and settle to them over a
    few half-lives. A line through ten rows is a poor history, and the longer
    the half-lives, the longer a fit that takes it for one stays wrong. For
    statsmodels' whole recursion from its heuristic states, pass those states
    to ``start="known"``.

    Under a known start, a seasonal value starts as the level does. At its
    phase's first learned row its weight ``W_p`` begins at
    ``b / (1 - 0.5 ** (P / seasonal_half_life))``. Here
    ``b = (A / u) * (1 - 0.5 ** (P / m / half_life))`` is the weight one bucket
    carries at the rate the level has seen. A weighted mean of the phase's rows
    goes on from it. One row of weight 1 a bucket is the constant gain, and
    several rows a bucket each count from the first season. Without a level
    ``half_life`` each phase's first row sets its own unit. Every phase is
    taken to get the same share of the rows: one whose rows weigh ten times or
    a tenth of the others' has up to 1.15 times the error, for about three
    seasonal half-lives. A first row 100 times lighter than the rest gives its
    phase's starting value up (3 to 5 times the error in that phase for two or
    three seasons), and one 100 times heavier slows the phases first seen after
    it (1.2 times the error, for a few seasonal half-lives).

    Let
    ``phi = 0.5 ** (1 / damping_half_life)``,
    ``phi_s = phi * (1 - phi ** s) / (1 - phi)`` (``s`` undamped),
    ``L = l + phi_s * b``, ``alpha = w * u / A``,
    ``beta = c / (lam_b * V + c)``, and
    ``gamma = w / (lam_g * W_p + w)`` where ``lam_g`` decays over elapsed clock
    since phase ``p`` was last learned:

    .. code-block:: text

        pred  = L + S[p]                        (add)     L * S[p]   (mul)
        l'    = alpha * (y - S[p]) + (1 - alpha) * L      (add)
        l'    = alpha * (y / S[p]) + (1 - alpha) * L      (mul)
        l'    = alpha * y + (1 - alpha) * L               (no season)
        b'    = beta * (l' - l) * phi ** s / phi_s + (1 - beta) * phi ** s * b
        S'[p] = gamma * (y - L) + (1 - gamma) * S[p]      (add)
        S'[p] = gamma * (y / L) + (1 - gamma) * S[p]      (mul)

    Phase index ``floor(m * (c - c0) / P) mod m`` uses the raw clock ``c``
    (unclipped by ``gap_cap`` or ``session_gap``), anchored at ``0`` for
    numeric clocks, Monday ``1970-01-05`` for whole-week temporal periods (as
    :func:`rheon.ops.fourier` does), or row 0 without a clock column. Under
    ``start="heuristic"``, rows sharing a ``P / m`` bucket collapse to their
    weighted mean, unvisited phases (such as weekends on a 7-day cycle) start
    at ``0`` (``"add"``) or ``1`` (``"mul"``), and the moving-average trend is
    fitted against clock values rather than row indices. As an alternative to
    seasonal smoothing, you can build a phase column with Polars'
    ``with_columns`` before the bank and pass it as ``group=``.

    **Tied clocks, null targets, and non-positive values.** Two rows at the
    same clock value are both learned, under every start: each moves the level
    as a row of its weight, and the slope by that move over the clock behind
    it. Under ``"warm"`` their order changes neither beyond what rounding and
    the change from the line fit's gains to the textbook's leave. Null targets
    leave ``l`` and ``b`` unchanged, preserve
    seasonal phase position, carry elapsed clock forward, and still count in
    ``weight_sum``. Zero-weight rows never advance any clock or phase; use a
    null target to hold a phase slot on a row clock. Under ``seasonal="mul"``,
    any row whose target, new level, or new seasonal factor would be ``<= 0``
    keeps its pre-row prediction without learning and sets ``withheld_reason``
    to ``target_not_positive``. Seasonal factors are not renormalized.

    **State sizing and serving.** Seasonal values take 27 bytes per phase per
    target, heuristic warm-up buffers take 41 bytes per held bucket per target
    until fitted, and field metadata takes 2 KiB.
    :meth:`rheon.polars.ModelBank.predict` extrapolates across the elapsed
    clock since the last learned row, capped by ``gap_cap``.
    """
    model: dict[str, Any] = {
        "type": "holt",
        "trend_half_life": trend_half_life,
    }
    if not trend:
        # Absent when on, as the Rust spec leaves it out, so a bank reports
        # the dict this made (`ModelBank.specs`).
        model["trend"] = False
    if forecast_spans is not None:
        # A dict is `[name, span]` pairs, each span a number or a duration's
        # text, as the Rust spec reads them.
        who = f"spec {name!r}"
        model["forecast_spans"] = (
            [[k, duration_text(v, who, "forecast_spans")] for k, v in forecast_spans.items()]
            if isinstance(forecast_spans, dict)
            else list(forecast_spans)
        )
    # The fixed forms' keys, each absent when not given, as the Rust spec
    # leaves them out.
    for key, value in (
        ("seasonal", seasonal),
        ("seasonal_periods", seasonal_periods),
        ("period", period),
        ("seasonal_half_life", seasonal_half_life),
        ("damping_half_life", damping_half_life),
        ("start", start),
        ("initial_level", initial_level),
        ("initial_trend", initial_trend),
        ("initial_seasonal", initial_seasonal),
    ):
        if value is not None:
            model[key] = value
    return _common(name, model, targets=targets, features=[], **common)
