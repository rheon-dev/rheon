"""The gradient builders, :func:`sgd`, :func:`ftrl` and :func:`pa`: parts of
:mod:`rheon._spec` in a file of their own, keeping that one under
``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents them with the rest.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Unpack

from rheon import _rheon as _native
from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common
from rheon._spec_words import quoted, refusal

#: The default of ``sgd`` and ``pa``, from its one definition, the Rust side's.
EPS_OUTLIER_THRESHOLD: float = _native.EPS_OUTLIER_THRESHOLD
#: The ``sgd`` builder's default, from its one definition, the Rust side's.
SGD_START_OUTLIER_THRESHOLD: float = _native.SGD_START_OUTLIER_THRESHOLD


@_checked
def sgd(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    loss: Literal[
        "squared", "huber", "quantile", "epsilon_insensitive", "poisson", "logistic"
    ] = "squared",
    huber_delta: float | None = None,
    huber_scale: Literal["mad", "rms"] | None = None,
    huber_scale_half_life: float | Duration | None = None,
    huber_refit_rows: int | None = None,
    huber_refit_span: float | Duration | None = None,
    refit_budget: float | None = None,
    quantile: float | None = None,
    eps: float | None = None,
    eps_outlier_threshold: float = EPS_OUTLIER_THRESHOLD,
    start_outlier_threshold: float = SGD_START_OUTLIER_THRESHOLD,
    learning_rate: float | None = None,
    schedule: Literal["constant", "inv_scaling", "adagrad", "optimal"] | None = None,
    power: float | None = None,
    l1: float | None = None,
    l2: float | None = None,
    clip_gradient: float | None = None,
    standardize: bool = True,
    coef_min: float | list[float] | None = None,
    coef_max: float | list[float] | None = None,
    coef_sum: float | None = None,
    strict_binary: bool = False,
    average: bool = False,
    invariant: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Fit a regression or binary classifier by stochastic gradient descent with one step per row.

    Reach for ``sgd`` when you need an O(k) per-row update across squared,
    Huber, quantile, epsilon-insensitive, Poisson, or logistic losses, or when
    slopes must satisfy box or simplex constraints. Use :func:`ewridge` for an
    exact quadratic fit on running sums, :func:`huber` or :func:`quantile` for
    robust or quantile fits solved on running sums, :func:`ftrl` for L1-sparse
    logistic or linear fits, and :func:`pa` for margin steps with no learning
    rate to tune.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, ``group``, and diagnostic switches) are documented in
    :mod:`rheon.spec`. Here ``min_weight`` counts decayed weight on rows where
    the target is present, while ``weight_sum`` counts all rows, so null
    targets never warm up coefficients they did not move. Under
    ``loss = "huber"``, the residual scale still learns from rows withheld by
    ``min_weight`` so the fitted state is identical at any ``min_weight``.

    ``loss``
        Loss function minimized by each gradient step: ``"squared"``
        (default, conditional mean), ``"huber"`` (robust mean), ``"quantile"``
        (conditional quantile), ``"epsilon_insensitive"`` (dead-zone tube),
        ``"poisson"`` (count rate with log link), or ``"logistic"`` (0/1
        probability with logit link). Because ``"epsilon_insensitive"`` has a
        sign-valued subgradient that oscillates at a constant step size, pair
        it with ``schedule = "inv_scaling"``. Under ``"poisson"``, negative
        targets are refused with a ``ValueError`` before learning (``-0.0``
        counts as 0).
    ``huber_delta``
        Huber cutoff in units of the residual scale ``s``, as in
        :func:`huber`. Must be above 0; ``inf`` disables clipping and reduces
        to squared loss. Default ``1.345``. Refused outside
        ``loss = "huber"``.
    ``huber_scale``
        Residual scale estimator ``s`` for ``loss = "huber"``: ``"mad"``
        (default, EW median absolute residual over 0.6745) or ``"rms"`` (EW
        root mean square residual). Refused outside ``loss = "huber"``.
    ``huber_scale_half_life``
        Half-life for the Huber residual scale ``s``, in clock units. Must be
        above 0; defaults to the spec's ``half_life`` (or ``lam``). Use roughly
        one fifth of ``half_life`` or shorter when the target level can shift
        abruptly. Refused outside ``loss = "huber"``.
    ``huber_refit_rows``
        Number of learned rows after which each target's initial rows are
        refit once to their converged Huber solution. Unset, the refit is
        adaptive, as ``huber``'s: tried at each doubling from ``max(2k, 16)``
        rows and kept once its rows determine the fit and its rows before
        and since the last try, fit apart, agree, or at the most rows
        ``max_state_bytes`` holds; off, with a one-time warning, where that
        is under two rows a coefficient. Must be in ``[0, 2 ** 20]``;
        ``0`` keeps the pure one-pass fit. Refused when ``huber_delta = inf``
        (if above 0), beside ``huber_refit_span``, or outside
        ``loss = "huber"``.
    ``huber_refit_span``
        Initial refit window measured in clock units (or rows when no clock is
        configured, or a duration string such as ``"1h"`` on a temporal clock)
        instead of a fixed row count. Must be finite and above 0. Each target
        buffers learned rows from its first learned row until the span is
        reached and there are more rows than coefficients; buffers grow
        dynamically and are bounded by the shared ``max_state_bytes`` cap
        (default 256 KB, warning at half capacity and raising an error if
        exceeded). Refused beside ``huber_refit_rows`` or outside
        ``loss = "huber"``.
    ``refit_budget``
        Total memory cap in MiB across all groups' Huber refit buffers, as in
        :func:`huber`. Must be above 0, or ``inf`` for no cap; default
        ``320.0``. Groups whose reservation would exceed the cap keep the
        one-pass fit and emit a readiness warning. Refused outside
        ``loss = "huber"``.
    ``quantile``
        Target quantile level in ``(0, 1)`` for ``loss = "quantile"``.
        Required under ``"quantile"`` and refused beside any other loss.
    ``eps``
        Half-width of the dead-zone tube in units of the target's EW standard
        deviation ``s_y``. Must be at least 0; default ``0.01`` (residuals
        below 1% of ``s_y`` take zero step). Refused outside
        ``loss = "epsilon_insensitive"``. A far target widens the tube, and
        nothing is learned inside it: the model holds a few by itself (Notes,
        *Far targets and the tube*), and ``outlier_threshold`` is for a
        stream where they keep coming.
    ``eps_outlier_threshold``
        The least distance at which a far target is held in ``s_y``, the
        spread ``eps`` is a multiple of: this many running standard deviations
        of the target from its running mean. Above 0; default ``4.8``, exactly
        ``sqrt(1 + 2 / 0.3**2)``. The bound stands ``sqrt(W / w)`` of them out
        where that is farther, ``W`` being the decayed weight with the row in
        and ``w`` the row's own. So it moves out as the memory grows, to 38 at
        a half-life of 1,000 rows, and a value of 1 or less changes nothing
        more. ``inf`` holds no target, and the state then keeps nothing for
        it: without decay one target ``1e6`` off stops the fit. Raise it, to
        about 30, for a target that rests near one value without repeating it
        exactly: the default takes such a target's tube toward 0. A far target
        then widens the tube for longer. Refused outside
        ``loss = "epsilon_insensitive"``.
    ``start_outlier_threshold``
        Under ``"quantile"`` and ``"epsilon_insensitive"``, how far from the
        median of a target's first rows a row may lie and still count in full
        in the start of the intercept, in robust standard deviations. Above 0;
        default ``2.0``. Past it a row counts for less, and past four times it
        not at all, so a wild target among the first rows does not set the
        level. ``inf`` starts at the rows' weighted mean, which one wild
        target can move for good. Try 4 to 8 for a quantile in the long tail of
        a skewed target, which learns more slowly from a lower setting
        (*Target level initialization* below). Refused under any other loss and
        with ``fit_intercept = False``.
    ``learning_rate``
        Base step size per gradient coordinate, finite and above 0. In
        standardized coordinates (when ``standardize = True``), units are
        inverse squared feature units for squared, Huber, Poisson, and
        logistic losses, target over squared feature units for quantile and
        epsilon-insensitive losses, and coefficient units under
        ``"adagrad"``. Defaults to ``1.0`` when both ``schedule`` and
        ``learning_rate`` are omitted under a finite ``half_life`` (or
        ``lam < 1``), and ``0.01`` otherwise. Refused beside
        ``schedule = "optimal"``.
    ``schedule``
        Step-size schedule: ``"constant"`` (fixed ``lr``), ``"inv_scaling"``
        (``lr / (1 + lam * weight_sum / u) ** power``, ``u`` the weights'
        own size below), ``"adagrad"``
        (per-coordinate ``lr / (sqrt(G_i) + eps_ada)``), or ``"optimal"``
        (Bottou's ``1 / (alpha * (t0 + t))`` with ``alpha = l1 + l2 > 0``).
        When both ``schedule`` and ``learning_rate`` are omitted, defaults to
        ``"inv_scaling"`` (with ``learning_rate = 1.0``, ``power = 1.0``)
        under a finite ``half_life`` (or ``lam < 1``) so steady-state gain
        matches ``1 - lam`` under ``loss="squared"``, and ``"constant"`` (``learning_rate = 0.01``)
        without decay. Supplying ``learning_rate`` alone keeps
        ``schedule = "constant"``.
    ``power``
        Decay exponent for ``schedule = "inv_scaling"``, at least 0. Defaults
        to ``1.0`` when ``"inv_scaling"`` is selected automatically under
        finite decay, and ``0.5`` when ``schedule = "inv_scaling"`` is passed
        explicitly. Refused beside any other schedule.
    ``l1``
        Cumulative L1 penalty on slopes (intercept unpenalized), applied via
        Tsuruoka et al.'s lazy clipping. Under ``standardize = True``, acts on
        standardized slopes ``s_i * b_i``. Finite and at least 0; default
        ``0.0``.
    ``l2``
        L2 penalty on slopes (intercept unpenalized). Under
        ``standardize = True``, acts on standardized slopes ``s_i * b_i``.
        At least 0; default ``0.0``.
    ``clip_gradient``
        Per-coordinate clamp on the unweighted loss gradient (and L2 term when
        applicable), above 0 or ``inf`` for no clamp. Default ``1e3``. Under
        ``"squared"`` and ``"huber"``, the clamp scales with ``s_y``
        (``+/- clip_gradient * s_y``) so behavior is invariant to target scale;
        under other losses it is ``+/- clip_gradient``.
    ``standardize``
        Standardize features with running EW moments so one learning rate
        suits columns on different scales. Default ``True``. With an
        intercept, features are centered and scaled (``(x_i - m_i) / s_i``);
        without an intercept, they are scaled by their running RMS
        (``x_i / s_i``). Once moment estimates stabilize, coefficients are
        held in raw feature units so later moment drift does not perturb
        predictions.
    ``coef_min``, ``coef_max``, ``coef_sum``
        Box bounds and linear sum constraint on slopes (the intercept stays
        unconstrained). Default ``None`` (unconstrained). ``coef_min`` and
        ``coef_max`` accept a scalar or a list with one entry per feature
        (``-inf`` / ``inf`` for open sides); ``coef_sum`` fixes the slope sum
        (for example, ``coef_min = 0.0, coef_sum = 1.0`` enforces the
        simplex). Projected onto the feasible set in Euclidean norm after
        every step and at initialization.
    ``strict_binary``
        Under ``loss = "logistic"``, refuse chunks containing any target
        outside ``{0, 1}`` with a ``ValueError`` before learning. Default
        ``False`` (clamps out-of-range targets into ``[0, 1]``). Refused
        outside ``loss = "logistic"``.
    ``average``
        Serve a decay-weighted Polyak-Ruppert running average of the iterates
        instead of the latest iterate. Default ``False``.
    ``invariant``
        Use Karampatziakis and Langford's importance-weight-invariant step
        ``-expm1(-lr * w * ||z||^2) / ||z||^2``, preventing overshoot at any
        weight ``w`` or step size. Valid only under ``loss = "squared"`` and
        non-AdaGrad schedules. Default ``False``.

    .. rubric:: Output

    One output column named after the spec containing a struct with the fields
    below. See `docs/OUTPUTS.md#sgd
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#sgd>`_ for
    exact types and null rules:

    ``pred_<t>``, ``resid_<t>``
        Per-target out-of-sample prediction (probability under ``"logistic"``,
        rate under ``"poisson"``) and residual ``y - pred`` where the target
        is non-null.
    ``weight_sum``
        Total decayed weight seen before the current row and before the
        current row's decay.
    ``settled_frac``
        Fraction of steady-state weight reached under decay before the row.
    ``withheld_reason``
        Reason predictions were withheld on this row, or null when served
        (for example, ``below_min_weight`` during warm-up; see
        :mod:`rheon.spec`).
    ``coef``
        Per-target coefficients in the caller's units after the row update
        (intercept first when enabled, then features; see :func:`coef_index`),
        satisfying any slope constraints.

    Enabled diagnostic switches append their shared fields (:mod:`rheon.spec`).
    Under ``"logistic"``, ``emit_metrics`` scores probabilities against 0/1
    targets. Under ``"poisson"``, ``hit_rate_<t>`` is always null because
    rates and counts are non-negative.

    .. rubric:: Raises

    In addition to the shared builder checks (:mod:`rheon.spec`), raises
    ``ValueError`` for:

    - an unknown ``loss`` or ``schedule``;
    - ``learning_rate`` not finite or ``<= 0``, or supplied beside
      ``schedule = "optimal"``;
    - ``clip_gradient <= 0``, ``l1`` not finite or ``< 0``, ``l2 < 0``,
      ``eps < 0``, ``eps_outlier_threshold <= 0``, ``power < 0``,
      ``start_outlier_threshold <= 0``, or
      ``schedule = "optimal"`` with ``l1 + l2 == 0``;
    - ``invariant = True`` outside ``loss = "squared"`` or beside
      ``schedule = "adagrad"``;
    - ``huber_delta <= 0``, ``huber_scale_half_life <= 0``,
      ``huber_refit_span`` not finite or ``<= 0``, ``refit_budget <= 0``, or
      ``quantile`` missing or outside ``(0, 1)`` under ``loss = "quantile"``;
    - ``huber_refit_rows`` passed beside ``huber_refit_span``, above 0 beside
      ``huber_delta = inf``, or above ``2 ** 20``;
    - any loss- or schedule-specific parameter passed under an incompatible
      ``loss`` or ``schedule`` (including ``max_state_bytes`` outside
      ``loss = "huber"`` when ``emit_conformal_p`` is off);
    - invalid ``coef_min``, ``coef_max``, or ``coef_sum`` (wrong length,
      ``NaN``, non-finite sum, floor above ceiling, unreachable sum);
    - a formula target under ``"logistic"`` or ``"poisson"``.

    At runtime, calls that learn (or ``predict`` on a chunk containing the
    target) raise ``ValueError`` on a negative target under ``"poisson"``, a
    target outside ``{0, 1}`` under ``strict_binary = True``, or a
    ``huber_refit_span`` buffer exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    Let ``z`` be the feature vector (with leading ``1`` for an intercept, and
    standardized when ``standardize = True``), ``b`` the coefficients, ``w``
    the row weight, ``y`` the target, ``eta = z . b``, ``p = link(eta)``, and
    ``d = dL / d eta``:

    .. list-table::
       :header-rows: 1

       * - ``loss``
         - Link
         - Prediction ``p``
         - Derivative ``d``
       * - ``"squared"``
         - identity
         - ``eta``
         - ``p - y``
       * - ``"huber"``
         - identity
         - ``eta``
         - ``clamp(p - y, +/- delta * s)``
       * - ``"quantile"``
         - identity
         - ``eta``
         - ``1{y < p} - tau``
       * - ``"epsilon_insensitive"``
         - identity
         - ``eta``
         - ``0`` if ``|y - p| <= eps * s_y`` else ``sign(p - y)``
       * - ``"poisson"``
         - log
         - ``exp(clamp(eta, +/- 30))``
         - ``p - y``
       * - ``"logistic"``
         - logit
         - ``sigmoid(eta)``
         - ``p - clamp(y, 0, 1)``

    Here ``delta`` is ``huber_delta``, ``tau`` is ``quantile``, ``s`` is the
    Huber residual scale, ``s_y`` is the target EW standard deviation, and
    ``lr_i`` is coordinate ``i``'s scheduled rate. With ``standardize = False``
    (``z = [1, x]``), the gradient step is:

    .. code-block:: text

        clip = clip_gradient * s_y   (squared, huber; else clip_gradient)
        u    = sum(λ^a w) / sum(λ^a)       (the weights' own size, the row in)
        g_i  = clamp(d * z_i, +/- clip) * w / u + clamp(l2 * b_i, +/- clip)
        g_0  = clamp(d, +/- clip) * w / u
        b_i -= lr_i * g_i

    ``u`` is the rows' mean weight, each row counted by its decay since
    (``λ^a``), over the rows that carried the target:
    one row's weight of the stream, 1 at weights of 0 and 1. A row's weight
    is read over it wherever the step reads it, the inverse-scaling rate's
    ``lr / (1 + λ * weight_sum / u) ** power`` included, so ``l2``, ``l1``
    and the rate mean the same, and the fit is the same, at weights times
    any constant.

    After moment warm-up under ``standardize = True``, coefficients live in
    raw feature units and each standardized step maps back via the row's EW
    means ``m_i`` and scales ``s_i``:

    .. code-block:: text

        eta  = b_0 + sum_i b_i * x_i
        g_i  = clamp(d * z_i, +/- clip) * w / u + clamp(l2 * s_i * b_i, +/- clip)
        g_0  = clamp(d, +/- clip) * w / u
        b_i -= lr_i * g_i / s_i
        b_0 -= lr_0 * g_0 - sum_i m_i * lr_i * g_i / s_i

    When ``l1 > 0``, ``schedule = "optimal"``, or ``invariant = True``, the
    clamp applies to the unweighted loss gradient ``d * z_i`` alone, ``l2``
    acts as multiplicative shrinkage ``max(0, 1 - lr_i * l2)``, ``l1`` applies
    Tsuruoka et al.'s cumulative clipping, and ``invariant`` replaces
    ``lr * w / u`` with ``-expm1(-lr * w / u * ||z||^2) / ||z||^2``.

    .. rubric:: Examples

    Fit simplex-constrained mixing weights on three features where ``c`` is
    noise:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(6)
        a, b, c = rng.standard_normal((3, 20_000))
        y = 0.7 * a + 0.3 * b + 0.1 * rng.standard_normal(20_000)  # c plays no part
        pl.DataFrame({"a": a, "b": b, "c": c, "y": y}).write_parquet("mix.parquet")

        mix = rp.spec.sgd(
            "mix", targets=["y"], features=["a", "b", "c"], half_life=float("inf"),
            learning_rate=0.01,
            coef_min=0.0, coef_sum=1.0,           # slopes on the simplex
        )
        bank = rp.ModelBank([mix])
        bank.fit(pl.scan_parquet("mix.parquet"))  # learn every row, keep no output
        for r in bank.coef().filter(pl.col("term") != "intercept").iter_rows(named=True):
            print(f"{r['term']}: {r['coef']:.2f}")

    .. code-block:: text

        a: 0.70
        b: 0.30
        c: 0.00

    .. rubric:: See also

    - :func:`ewridge` — exact exponentially weighted ridge regression on running sums.
    - :func:`huber` and :func:`quantile` — robust and quantile fits solved on running sums.
    - :func:`ftrl` — L1-sparse logistic and linear regression with per-coordinate rates.
    - :func:`pa` — passive-aggressive updates with no learning rate and the same constraints.

    .. rubric:: Notes

    **Schedules and decay.** Coefficients themselves do not decay toward zero;
    ``half_life`` decays ``weight_sum``, ``min_weight``, the feature scaler,
    ``s``, ``s_y``, and AdaGrad's squared-gradient sums ``G_i``. Under
    ``"constant"``, memory is roughly ``1 / (lr * E[z^2])`` rows regardless of
    clock spacing. Under a finite ``half_life`` with both ``schedule`` and
    ``learning_rate`` omitted, the default ``inv_scaling`` with
    ``learning_rate = 1.0`` and ``power = 1.0`` gives a row of weight ``w`` the
    gain ``(w / u) / (1 + lam * weight_sum / u) = w / (u + lam * weight_sum)``,
    the running mean's ``1 / t`` at weights all equal, whatever their size,
    and ``1 - lam`` in steady state on uncorrelated standardized features under
    ``loss="squared"``. The step is not divided by the loss's curvature
    (``p * (1 - p)`` under ``"logistic"``, the rate under ``"poisson"``), so under
    those two losses the fit's memory is not the half-life. Use :func:`glm`
    (``family="binomial"`` or ``"poisson"``) for them under a half-life. On
    strongly correlated features with a long half-life, weak directions still
    converge slowly (roughly ``1 / ((1 - lam) * eigenvalue)`` rows); use
    :func:`ewridge` when fast convergence along correlated directions matters.
    Under ``"adagrad"``, ``lr_i = lr / (sqrt(G_i) + 1e-8 * s_y)`` for squared
    and Huber losses and ``lr / (sqrt(G_i) + 1e-8)`` for other losses (zero if
    the denominator is zero). Under ``"optimal"``, ``alpha = l1 + l2`` and
    ``t0 = 1 / (alpha * sqrt(1 / sqrt(alpha)))``, matching scikit-learn's
    ``SGDRegressor(learning_rate="optimal")``.

    **Step-size cap.** For squared, Huber, Poisson, and logistic losses under
    a shared rate (not ``"adagrad"`` or ``invariant``), a row's local
    overshoot factor is ``q = lr * (w * c * ||z||^2 + l2)``, where ``c`` is
    the largest curvature between ``p`` and ``y`` (``1`` for squared and
    Huber, ``max(p, y)`` for Poisson, and ``p * (1 - p)`` at the endpoint
    nearer ``0.5``—or ``0.25`` if they straddle ``0.5``—for logistic).
    Whenever ``q > 1``, the step rate is capped to ``1 / (w * c * ||z||^2 + l2)``
    (normalized LMS), preventing divergence when a large learning rate or a
    newly active feature produces a large ``||z||``. While the intercept takes
    the running-mean level step with gain ``a``, slope gain is capped at
    ``1 - a``. Older saved states without the step cap continue uncapped and
    withhold predictions under ``unstable_rate`` if recent gains turn
    unstable.

    **Target level initialization.** Starting from zero coefficients puts the
    entire target mean into the first residuals, which can corrupt slopes on
    high-level targets. Under identity-link losses with an intercept, the
    intercept takes the unweighted running-mean step ``a = w / W`` (``W``
    undecayed target weight including the current row) while ``s_y`` is still
    uncertain (``(n_kish - 1) * 0.3^2 < 2``, roughly the first 23 equal-weight
    rows), and also while ``lr * W < 1`` under squared or Huber loss. On the
    first learned row of a target, the intercept absorbs the full residual and
    slopes do not move.

    Under ``"quantile"`` and ``"epsilon_insensitive"`` the intercept steps to
    a mean of those first rows that leaves out the far ones, each row ``e``
    read as its target less the slopes' part of its prediction. Every later
    step of these losses is at most the learning rate, so a wild target in a
    plain mean would stay in the fit: one 1e6 off among 23 rows leaves the
    mean about 43,000 off. With ``m`` the rows' weighted median and ``s`` their
    median absolute deviation from it over 0.6745, the intercept is::

        sum(w * h * e) / sum(w * h)    h = Hampel's weight of |e - m| / s

    With ``u`` that distance and ``d`` the ``start_outlier_threshold``, ``h``
    is 1 up to ``d``, ``d / u`` up to ``2 * d``, ``(4 * d - u) / (2 * u)`` up
    to ``4 * d``, and 0 past it. Where ``s`` is 0 the intercept is ``m``. The
    weighted median is the mean of the rows' quantile function over the
    middle ``sum(w**2) / sum(w)**2`` of the weight, the usual median at equal
    weights. Rows far out are left out while their share of the weight is
    under ``(1 - sum(w**2) / sum(w)**2) / 2``: 11 of 23 rows at equal weights.

    It is the start at every ``quantile``, since the 0.99 quantile of 23 rows
    is their largest, which one wild row is.

    The protection has a cost on a skewed target. Its start lies nearer the
    bulk of the rows than their mean does, because 23 rows cannot tell a long
    tail from a few wild values. So a quantile in the long tail learns more
    slowly at first, and the other quantiles faster. The long tail is the upper
    one of a right-skewed or mostly zero target, and the lower one of a
    left-skewed target. On counts of doctor visits the 0.9 quantile's excess
    loss at row 1,000 is 29% higher than from the mean, and the 0.1 quantile's
    44% lower. Raise ``start_outlier_threshold`` to 4 to keep about half of
    that cost, or to 8 to keep about a fifth. Either still leaves out targets
    many times farther off. Set ``inf`` only where no wild target can come
    among the first rows. To choose, fit the candidates side by side on many short stretches of your
    data, and compare their loss over the early rows, as `the model guide
    <https://github.com/rheon-dev/rheon/blob/main/docs/models/regression.md#sgd--stochastic-gradient-descent>`_
    shows.

    The state keeps the rows while the level is young, at most 24
    pairs of numbers a target. Past 24 the lightest row's weight goes to the
    nearer of its neighbors. They are dropped once the learning rate takes
    over. A group whose weights never bring ``n_kish`` to about 23, because it
    is short or because its weights keep growing, keeps them.

    **Residual scale and dead-zone tube.** ``s`` updates after each row that
    has a target, positive weight, and prediction, and ages on every row;
    until ``s > 0``, Huber behaves like squared loss. ``s_y`` tracks the EW
    standard deviation of ``y`` around its EW mean; until two distinct
    weighted targets arrive, ``eps * s_y`` is zero and the gradient clamp
    under squared/Huber is inactive. Because the Huber gradient is clipped at
    ``huber_delta * s``, an abrupt level shift under ``"mad"`` moves at most
    ``lr * huber_delta * s`` per row until the median crosses; setting
    ``huber_scale_half_life`` to about one fifth of ``half_life`` recovers
    much faster. For ``"epsilon_insensitive"``, the tube width in noise
    standard deviations is ``eps / sqrt(1 - R^2)`` (about ``2.2`` at
    ``eps = 0.01`` and ``R^2 = 0.99998``); a wide tube freezes updates once
    residuals fall inside it.

    **Far targets and the tube.** For ``"epsilon_insensitive"``, a far target's
    part of ``s_y`` is held to what the rows before it add up to, or to ``t``
    of their standard deviations where that is more, ``t`` being
    ``eps_outlier_threshold``. With ``v`` the variance ``s_y^2`` and ``m`` the
    mean before the row, ``W`` the decayed weight with it, and ``b = w / W``:

    .. code-block:: text

        d  = clamp(y - m, +/- sqrt(v * max(1 / b, t^2)))
        v <- (1 - b) * v + b * (1 - b) * d^2,    m <- m + b * d

    So one row at most doubles the sum of squares where the memory is long,
    however far out it is, and takes ``v`` to at most 6.3 times itself at a
    half-life just above a row. The clamp stands 5 standard deviations out on
    the 25th row, farther with each later one, and with a half-life up to 38 at
    1,000 rows and ``t`` itself at 16 or less. The default ``t`` of 4.8 is the
    square root of 23.2, ``1 + 2 / 0.3^2``, the rows at which a normal variance
    is known to a relative error of 0.3: nearer than that, a memory of a few
    rows would hold ordinary targets too and the tube would read narrow. On
    streams without far targets the
    fit's error stayed within 1.5% of what it is with no clamp, and rose by at
    most 0.5%, at half-lives from 1 row to 100. A real change of scale or level
    doubles its way in, a millionfold one in some 40 rows.

    The clamp starts once about 23 rows of equal weight say what the target's
    spread is. Until then rows count as they come, at most 24 are kept, and at
    the end they are read again from their median outward, so a far target
    among them widens the tube only that long. A row that weighs as much as all
    the rows before it starts this over and is itself believed whole: the first
    after a long gap, one far heavier than the rest, and every row at a
    half-life of 1 or less. Under a half-life of 8 rows or less, or at very
    uneven weights, there are never enough rows: the 24 kept are then read
    again as soon as there are 24, with no one of them half their weight. That
    is the limit of what is stored, not a sign that the spread is known.

    This covers a number of far targets, not a stream of them. Without decay
    each doubles the sum for good: at ``eps = 0.1`` the fit still learns after
    6 and has stopped by 14. Where the noise is strongly skewed, 10 leave it
    with five to eight times the error. With a half-life of 16 rows or more,
    far targets more than one half-life apart are absorbed, and closer ones add
    up. Under 16 rows they must come farther apart: the fit is close to a clean
    stream's from about 16 rows apart at a half-life of 10, 12 at 5, 10 at 3 and
    6 just above 1, and nearly as far off as with no clamp at 12, 10, 8 and 4.
    Set ``outlier_threshold`` where they keep coming: it judges each target by
    the model's own prediction, and a far one is learned at almost no weight.

    Neither covers a target that has held one value so far. Its spread is 0,
    which gives nothing to judge a row by, so the first row to differ is
    believed whole. If that one is far, it widens the tube until the decay
    forgets it, and without decay for good.

    A target that mostly repeats one value is not clamped. Each repeat takes
    ``v`` down by the decay, and the few other rows, held, would bring back
    less, so the tube would fall toward 0 and every row teach, as at
    ``eps = 0``. So while the rows that repeat the value before them exactly
    have more than half the decayed weight, each row counts whole, a far one
    too. For rows at random that is a value on about 71% of them. A feed that
    stands still does the same to any target: about one half-life of exact
    repeats (11 rows at 10, 99 at 100, and without decay more than all the rows
    before) turns the clamp off, until almost a half-life after they end.

    Two targets slip past that count. Under uneven weights one heavy row off
    the value outweighs the repeats: at log-normal weights the error was about
    1.1 times that of no clamp at ``eps = 1``, up to 1.01 times at 0.1, and
    1.001 at the default. And one that stays near a value without repeating it
    exactly does lose its tube. The error was up to 1.8 times that of no clamp
    at ``eps = 1``, 1.5 at 0.1 and 1.08 at the default, these two with 99% or
    more of the rows near the value and a half-life of 100 rows or more, or
    none. Raise
    ``eps_outlier_threshold`` for such a target. At 30 it keeps its tube at
    half-lives of 10 and 30 rows, with 95% and 98% of the rows near the value.
    A target ``1e6`` off then leaves the tube over twice as wide for 44 and 92
    rows, where the default leaves it so for none and ``inf`` for 341 and 981.
    Rounding the target helps only at a step of three times its jitter or
    more, where most rows do repeat.

    **Initial Huber refit and memory.** Starting from zero slopes makes early
    Huber steps vulnerable to a cluster of outliers inflating ``s``. When a
    target reaches ``huber_refit_rows`` (or ``huber_refit_span`` with more
    rows than coefficients and non-zero residual spread), Rheon runs damped
    IRLS on the buffered rows (up to 200 passes, stopping when every fitted
    value moves by less than ``1e-10 * s``, with a ``1e-6 * s_i^2`` slope
    ridge matching :func:`huber`), replaces the target's coefficients,
    projects onto any constraints, and rebuilds ``s`` while keeping AdaGrad
    sums intact. Buffers hold ``(features + 10) * 8`` bytes per learned row
    under ``"mad"`` (``(features + 4) * 8`` under ``"rms"``); null-target
    aging intervals are run-length encoded at 32 bytes each, and if runs
    exceed four per buffered learned row, the target drops the refit and keeps
    the one-pass fit. Under ``refit_budget``, each new group reserves
    ``(features + 26) * 8`` bytes per target per refit row under ``"mad"``
    (``(features + 20) * 8`` under ``"rms"``) per grid point, releasing it
    when the refit completes or the group closes; groups that exceed the
    budget keep the one-pass fit and increment ``refit_given_up`` in
    ``bank.summary()``.

    **Standardization and long gaps.** Each row is admitted to the EW feature
    moments at the stream's unit weight ``w1 = W / N`` (the decayed mean row
    weight) so scaling all weights by a power of two leaves the scaler
    identical. Until every active feature's variance relative standard error
    drops below ``0.3`` (at least 24 equal-weight rows, longer for
    heavy-tailed features), coefficients stay in standardized coordinates and
    are mapped to raw units on readout. Once warm, coefficients convert once
    to raw units so moment drift never alters predictions, and the scaler
    history retains at least weight ``w1`` across gaps
    (``max(lam, min(1, w1 / W))``), keeping post-gap slope steps bounded.

    **Slope constraints.** Box and sum constraints project onto the feasible
    set via ``b_i = clamp(b_i - mu, lo_i, hi_i)`` (or
    ``clamp(b_i - mu / s_i^2, lo_i, hi_i)`` in raw units after scaler
    warm-up), solving for the exact multiplier ``mu`` by sorting the ``2k``
    bound breakpoints. The intercept shifts by ``sum_i m_i * (b_i - b_i')``
    so predictions remain centered.
    """
    model: dict[str, Any] = {
        "type": "sgd",
        "loss": loss,
        "huber_delta": huber_delta,
        "huber_scale": huber_scale,
        "huber_scale_half_life": huber_scale_half_life,
        "huber_refit_rows": huber_refit_rows,
        "huber_refit_span": huber_refit_span,
        "refit_budget": refit_budget,
        "quantile": quantile,
        "eps": eps,
        "eps_outlier_threshold": None
        if eps_outlier_threshold == EPS_OUTLIER_THRESHOLD
        else eps_outlier_threshold,
        "start_outlier_threshold": None
        if start_outlier_threshold == SGD_START_OUTLIER_THRESHOLD
        else start_outlier_threshold,
        "learning_rate": learning_rate,
        "schedule": schedule,
        "power": power,
        "l1": l1,
        "l2": l2,
        "clip_gradient": clip_gradient,
        "standardize": standardize,
        "coef_min": coef_min,
        "coef_max": coef_max,
        "coef_sum": coef_sum,
        "strict_binary": strict_binary,
        "average": True if average else None,
        "invariant": True if invariant else None,
    }
    skipped = _SKIPPED_WHEN_ABSENT["sgd"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    spec = _common(name, model, targets=targets, features=features, **common)
    # A parameter of a loss or a schedule the spec does not use is refused, as
    # a switch that is off is; each was taken and ignored (review 2026-10-05,
    # YA8). After the Rust side's checks, so an unknown loss is named first.
    resolved_schedule = schedule
    if resolved_schedule is None:
        hl = common.get("half_life")
        lam = common.get("lam")
        has_finite = False
        if lam is not None:
            has_finite = lam != 1.0
        elif hl is not None:
            vals = hl if isinstance(hl, list) else [hl]
            has_finite = any(
                (isinstance(v, str) and v != "inf")
                or (isinstance(v, (int, float)) and math.isfinite(v))
                for v in vals
            )
        resolved_schedule = "inv_scaling" if (learning_rate is None and has_finite) else "constant"
    problems: list[Exception] = []
    for key, value, what, owner, chosen in (
        ("huber_delta", huber_delta, "loss", "huber", loss),
        ("huber_scale", huber_scale, "loss", "huber", loss),
        ("huber_scale_half_life", huber_scale_half_life, "loss", "huber", loss),
        ("huber_refit_rows", huber_refit_rows, "loss", "huber", loss),
        ("huber_refit_span", huber_refit_span, "loss", "huber", loss),
        (
            "max_state_bytes",
            None if common.get("emit_conformal_p") else common.get("max_state_bytes"),
            "loss",
            "huber",
            loss,
        ),
        ("refit_budget", refit_budget, "loss", "huber", loss),
        ("quantile", quantile, "loss", "quantile", loss),
        ("eps", eps, "loss", "epsilon_insensitive", loss),
        ("power", power, "schedule", "inv_scaling", resolved_schedule),
    ):
        if value is not None and chosen != owner:
            problems.append(
                ValueError(
                    f"spec {quoted(name)}: {key} applies only under {what}="
                    f'"{owner}", but {what} is {quoted(chosen)}, which does not use it. '
                    f'Leave {key} out, or set {what}="{owner}".'
                )
            )
    if problems:
        raise refusal(f"spec {quoted(name)}", problems)
    return spec


@_checked
def ftrl(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    alpha: float | None = None,
    beta: float | None = None,
    l1: float | None = None,
    l2: float | None = None,
    strict_binary: bool = False,
    loss: Literal["logistic", "squared"] = "logistic",
    standardize: bool | None = None,
    max_step: float | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Fit a logistic or sparse linear model with per-coordinate learning rates by FTRL-proximal.

    Reach for ``ftrl`` on 0/1 targets or wide linear streams when you want an
    L1 penalty that zeroes weak slopes in O(k) time per row. Use :func:`lasso`
    for an L1 penalty on the mean scale that stays invariant to row density,
    and :func:`sgd` for other losses or slope constraints.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, ``group``, and diagnostic switches) are documented in
    :mod:`rheon.spec`. Here ``min_weight`` counts decayed weight on rows where
    the target is present and learned, while ``weight_sum`` counts all rows.
    Under ``standardize = True`` (the default), ``alpha``, ``beta``, ``l1``,
    and ``l2`` act in units of feature spread; under ``standardize = False``
    they act in raw feature units.

    ``alpha``
        Learning-rate scale in coefficient units (log-odds or target units per
        feature unit; standardized when ``standardize = True``). Finite and
        above 0; default ``0.1``. Larger values adapt faster after a break at
        the cost of higher steady-state variance.
    ``beta``
        Learning-rate smoothing in gradient units, seeding the initial
        proximal rate at ``beta / alpha`` before the first learned row. Finite
        and at least 0; default ``1.0``. Larger values damp early steps; under
        a finite ``half_life``, ``beta / alpha`` ages with the running sums so
        it leaves no permanent steady-state bias.
    ``l1``
        Fixed-mass L1 penalty on slopes in summed-gradient units (intercept
        unpenalized), zeroing any slope whose summed evidence stays within
        ``+/- l1``. Finite and at least 0; default ``0.0``. Larger values
        produce sparser slopes; because ``l1`` is fixed mass, heavier streams
        outweigh it sooner.
    ``l2``
        Fixed-mass L2 penalty on slopes in squared feature units (dimensionless
        when ``standardize = True``; intercept unpenalized). Finite and at
        least 0; default ``0.0`` because the proximal terms already keep the
        fit well-determined and a positive fixed-mass ``l2`` under decay adds
        permanent slope shrinkage.
    ``strict_binary``
        Under ``loss = "logistic"``, refuse chunks containing any target
        outside ``{0, 1}`` with a ``ValueError`` before learning. Default
        ``False`` (clamps out-of-range targets into ``[0, 1]``). Refused
        beside ``loss = "squared"``.
    ``loss``
        Loss function: ``"logistic"`` (default, probability prediction for 0/1
        targets) or ``"squared"`` (linear prediction for continuous targets).
        ``"logistic"`` clamps targets into ``[0, 1]`` (or enforces
        ``strict_binary``) and refuses formula targets.
    ``standardize``
        Standardize features by their running EW moments so ``alpha``,
        ``beta``, ``l1``, and ``l2`` act in units of feature spread. Default
        ``True``. Under ``loss = "squared"``, the target is also scaled by its
        running EW spread ``s_y`` (centered at its EW mean when
        ``fit_intercept = True``, or RMS when ``fit_intercept = False``) so
        predictions are equivariant to both feature and target scaling. Set
        ``standardize = False`` for raw coordinates or exact parity with
        unscaled implementations.
    ``max_step``
        Per-coordinate bound on a single learned row's working coefficient
        move ``|Δb_i|`` (in standardized units when ``standardize = True``).
        Above 0, or ``inf`` for no cap. Defaults to ``1.0`` under
        ``loss = "logistic"`` with a finite ``half_life`` so rare positive
        events cannot cause oversized jumps, and ``inf`` otherwise.

    .. rubric:: Output

    One output column named after the spec containing a struct with the fields
    below. See `docs/OUTPUTS.md#ftrl
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#ftrl>`_ for
    exact types and null rules:

    ``pred_<t>``, ``resid_<t>``
        Per-target out-of-sample prediction (probability under ``"logistic"``)
        and residual ``y - pred`` where the target is non-null.
    ``weight_sum``
        Total decayed weight seen before the current row and before the
        current row's decay.
    ``settled_frac``
        Fraction of steady-state weight reached under decay before the row.
    ``withheld_reason``
        Reason predictions were withheld on this row, or null when served
        (for example, ``below_min_weight`` during warm-up; see
        :mod:`rheon.spec`).
    ``coef``
        Per-target coefficients in the caller's units after the row update
        (intercept first when enabled, then features; see :func:`coef_index`).

    Enabled diagnostic switches append their shared fields (:mod:`rheon.spec`).
    Under ``"logistic"``, ``emit_metrics`` reports classification metrics:
    ``hit_rate_<slot>`` is accuracy at threshold ``0.5``, ``r2_<slot>`` is
    Brier skill score, and ``ic_<slot>`` is point-biserial correlation.

    .. rubric:: Raises

    In addition to the shared builder checks (:mod:`rheon.spec`), raises
    ``ValueError`` for:

    - a ``loss`` other than ``"logistic"`` or ``"squared"``;
    - ``alpha`` not finite or ``<= 0``, ``beta``, ``l1``, or ``l2`` not finite
      or ``< 0``, or ``max_step <= 0``;
    - ``strict_binary = True`` beside ``loss = "squared"``;
    - a formula target under ``loss = "logistic"``.

    At runtime, calls that learn (or ``predict`` on a chunk containing the
    target) raise ``ValueError`` if ``strict_binary = True`` and any target is
    outside ``{0, 1}``.

    .. rubric:: Update equation

    Let ``z`` be the feature vector (standardized when ``standardize = True``,
    with leading ``1`` under ``fit_intercept``), ``w`` the row weight, ``y``
    the target, and ``zz``, ``n``, ``d`` the per-coordinate running sums
    (``d`` seeded at ``beta / alpha`` under a finite half-life). Let
    ``λ = 0.5 ** (Δclock / half_life)`` (or ``lam ** Δclock``) be the decay
    since the last learned row for this target, with each step capped at
    ``gap_cap`` (or ``session_gap`` at a session change):

    .. code-block:: text

        b_0   = -zz_0 / r_0                                    (intercept, unpenalized)
        b_i   = 0 if |zz_i| <= l1 else -(zz_i - sign(zz_i) l1) / (r_i + l2)   (slopes)
        r_i   = d_i                           (finite half_life; d_i starts at beta / alpha)
              = (beta + sqrt(n_i)) / alpha    (infinite half_life)
        p     = sigmoid(clamp(z . b, +/- 30))   (m_y + s_y * (z . b) for squared + standardize)
        n_i   <- λ^2 * n_i ;  zz_i <- λ * zz_i ;  d_i <- λ * d_i
        u     = sum(λ^a w) / sum(λ^a)           (the weights' own size, the row in)
        g_i   = (p - y) * z_i * w / u           (divided by s_y for squared + standardize)
        v_i   = p * (1 - p) * (z_i * w / u)^2   (decayed logistic: predictable Fisher)
              = g_i^2                           (otherwise: squared gradient)
        s_i   = (sqrt(n_i + v_i) - sqrt(n_i)) / alpha
        g_i   = clamp(g_i, +/- max_step * (r_i' + l2_i))       (when max_step is finite)
        zz_i += g_i - s_i * b_i ;  n_i += v_i ;  d_i += s_i

    Here ``b`` holds the working coefficients, ``p`` is the out-of-sample
    prediction before learning, and ``r_i' = r_i + s_i`` is the updated rate
    (with ``l2_0 = 0`` on the intercept). ``u`` is the rows' mean weight, each
    row counted by its decay since (``λ^a``), over the rows that taught the
    target: one row's weight of the stream, 1 at weights of 0 and 1. A row's
    weight is read over it, so ``beta``, ``l1`` and ``l2`` are worth the same
    number of rows at weights times any constant, and the fit is the same.

    .. rubric:: Examples

    Fit a logistic regression with an L1 penalty that zeroes the noise feature
    ``x1``:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(4)
        x0, x1 = rng.standard_normal(20_000), rng.standard_normal(20_000)
        p = 1.0 / (1.0 + np.exp(-(0.5 + 1.5 * x0)))  # x1 plays no part
        y = (rng.random(20_000) < p).astype(float)
        pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("clicks.parquet")

        click = rp.spec.ftrl(
            "click", targets=["y"], features=["x0", "x1"], half_life=float("inf"),
            l1=50.0,                              # zeroes a coefficient with weak evidence
        )
        bank = rp.ModelBank([click])
        bank.fit(pl.scan_parquet("clicks.parquet"))  # learn every row, keep no output
        coef = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
        print(f"intercept {coef['intercept']:.2f}, x0 {coef['x0']:.2f}")
        print(f"x1 is exactly 0: {coef['x1'] == 0.0}")

    .. code-block:: text

        intercept 0.49, x0 1.52
        x1 is exactly 0: True

    .. rubric:: See also

    - :func:`lasso` — L1-penalized regression on the mean scale solved on running sums.
    - :func:`sgd` — stochastic gradient descent with other losses and slope constraints.
    - :func:`glm` — second-order IRLS logistic, Poisson, and Tweedie regression.

    .. rubric:: Notes

    **Discounted objective and Fisher variance.** Under a finite half-life,
    round 0's proximal prior ``(beta / alpha) ||b||^2 / 2`` and every row's
    linearized loss age together by ``λ``, while ``l1`` and ``l2`` stay fixed
    mass on slopes only. Because ``beta / alpha`` ages out and the intercept
    is unpenalized, rare-event base rates and non-zero levels do not suffer
    permanent shrinkage toward ``0.5`` or ``0``. Clamping log-odds ``z . b``
    to ``+/- 30`` keeps logistic probabilities strictly inside ``(0, 1)`` so
    gradients never underflow on separable windows. Under decayed logistic
    loss, accumulating predictable Fisher information ``p(1 - p)(z_i w)^2``
    instead of realized ``g_i^2`` removes denominator-label correlation so
    rare-event probabilities remain unbiased. Without decay, setting
    ``fit_intercept = False`` and ``standardize = False`` (or ``l1 = l2 = 0``
    and ``standardize = False``) matches ``river``'s ``FTRLProximal`` row for
    row to ``1e-12``.

    **Tracking breaks.** Because ``n`` decays by ``f^2`` alongside ``d``
    decaying by ``f`` (one-row decay factor), once large post-break gradients
    fill ``n`` a coefficient moves roughly ``alpha * sqrt(2 * (1 - f))`` per
    row (up to ``alpha`` on the first rows right after the break). A shift of
    size ``D`` therefore takes roughly ``D / (alpha * sqrt(2 * (1 - f)))``
    rows to follow.

    **Skipped rows and gaps.** Rows with a null target, zero weight, or an
    overflowing squared gradient leave ``zz``, ``n``, and ``d`` untouched.
    Zero-weight rows do not advance the clock. On the next learned row, ``zz``
    and ``d`` decay together across the elapsed gap so the intercept and
    unpenalized slopes hold their values instead of collapsing toward zero;
    if a huge gap empties the sums, the next coordinate step is at most
    ``alpha``.

    **Weights and penalties.** Row weights act as importance weights (as in
    Vowpal Wabbit), scaling gradients against fixed-mass penalties. On the
    slopes, ``l1`` and ``l2`` are a prior of fixed
    mass against evidence that grows with weight and density, which FTRL's
    regret bound rests on. Under a finite half-life holding total weight
    ``W``, the effective mean-scale L1 penalty is ``l1 / W`` and the effective
    mean-scale L2 ridge is ``(1 - f) * l2``, so heavier or denser streams
    outweigh both penalties sooner. For a mean-scale L1 penalty invariant to
    both, use :func:`lasso`.

    **Units and standardization.** Under ``standardize = False`` with
    ``fit_intercept = False``, scaling every feature by ``c`` yields the exact
    same fit under ``alpha / c``, ``beta * c``, ``l1 * c``, and
    ``l2 * c ** 2``. Under ``standardize = True`` (the default), updates stay
    in standardized coordinates and ``coef`` maps them to raw feature units on
    readout (``b_i = beta_i / s_i``, ``b_0 = beta_0 - sum_i m_i b_i``) so a
    zeroed slope is zero in both coordinate systems. Because FTRL recomputes
    coefficients in closed form from ``zz`` and ``d`` on every row, running
    moment drift under a short half-life moves predictions slightly even when
    no target arrives; set ``standardize = False`` and scale features upstream
    if exact invariance on very high-R² streams is needed.
    """
    model: dict[str, Any] = {
        "type": "ftrl",
        "alpha": alpha,
        "beta": beta,
        "l1": l1,
        "l2": l2,
        "strict_binary": strict_binary,
        "loss": loss,
        "standardize": standardize,
        "max_step": max_step,
    }
    skipped = _SKIPPED_WHEN_ABSENT["ftrl"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    return _common(name, model, targets=targets, features=features, **common)


@_checked
def pa(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    mode: Literal["pa", "pa1", "pa2"] = "pa1",
    c: float | None = None,
    eps: float | None = None,
    eps_outlier_threshold: float = EPS_OUTLIER_THRESHOLD,
    coef_min: float | list[float] | None = None,
    coef_max: float | list[float] | None = None,
    coef_sum: float | None = None,
    standardize: bool = True,
    average: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Fit a linear regression by passive-aggressive updates that enforce a residual margin.

    Reach for ``pa`` when you want an O(k) per-row linear update with no
    learning rate to tune. Rows inside the margin leave the fit untouched,
    while rows outside move it by the smallest step that closes the gap,
    capped under ``"pa1"`` or damped under ``"pa2"`` (Crammer et al. 2006).
    Use :func:`sgd` for other losses or explicit schedules, and :func:`ewridge`
    for an exact quadratic fit on running sums.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, ``group``, and diagnostic switches) are documented in
    :mod:`rheon.spec`. Here ``min_weight`` counts decayed weight on rows where
    the target is present, while ``weight_sum`` counts all rows. In the
    update, a row's weight is read over the stream's own size ``u`` (below):
    a lighter row scales the step by ``w / u`` and a heavier one is capped at
    a whole step so it cannot overshoot the margin constraint
    (``weight_sum``, the scaler, and ``sigma`` use the weight itself).
    ``half_life`` does not fade the coefficients: it ages ``weight_sum``, the
    feature scaler, ``sigma`` and the ``average``.

    ``mode``
        Passive-aggressive variant: ``"pa"`` (unbounded), ``"pa1"`` (default,
        step capped at ``c``), or ``"pa2"`` (step damped by ``1 / (2c)``).
        Prefer ``"pa1"`` or ``"pa2"`` when outliers are possible because plain
        ``"pa"`` jumps as far as needed to satisfy a single bad row.
    ``c``
        Aggressiveness parameter, above 0 or ``inf`` for unbounded updates
        (equivalent to ``"pa"``). Default ``1.0``. Under ``"pa1"``, ``c`` caps
        ``tau`` in target units over squared feature length (target units alone
        under ``standardize = True``); under ``"pa2"``, ``1 / (2c)`` damps the
        denominator independently of target scale. So under ``"pa1"`` rescale
        ``c`` with the target. Refused beside
        ``mode = "pa"``.
    ``eps``
        Half-width of the dead-zone margin in units of ``sigma``, the target's
        EW standard deviation. Finite and at least 0; default ``0.01``
        (residuals below 1% of ``sigma`` leave the fit unchanged). On very
        high-R² streams, a wide margin spans multiple noise standard
        deviations and can freeze updates early. A far target widens it too:
        the model holds a few by itself (Notes, *Far targets and the
        margin*), and ``outlier_threshold`` is for a stream where they keep
        coming.
    ``eps_outlier_threshold``
        The least distance at which a far target is held in ``sigma``, as
        under :func:`sgd`'s ``"epsilon_insensitive"``: this many running
        standard deviations of the target from its running mean. Above 0;
        default ``4.8``, exactly ``sqrt(1 + 2 / 0.3**2)``. The bound stands
        ``sqrt(W / w)`` of them out where that is farther, ``W`` being the
        decayed weight with the row in and ``w`` the row's own, so it moves out
        as the memory grows. ``inf`` holds no target, and the state then keeps
        nothing for it. Raise it, to about 30, for a target that rests near one
        value without repeating it exactly: the default takes such a target's
        margin toward 0.
    ``coef_min``, ``coef_max``, ``coef_sum``
        Box bounds and linear sum constraint on slopes (the intercept stays
        unconstrained), exactly as in :func:`sgd`. Default ``None``. Each
        step is projected onto the feasible set in Euclidean norm; if the true
        coefficients lie outside the feasible set, use a small ``c`` to keep
        boundary steps small.
    ``standardize``
        Standardize features using :func:`sgd`'s EW scaler and warm-up rule so
        ``q`` and ``c`` are not distorted by differing feature scales. Default
        ``True``. Once moment estimates stabilize, coefficients are held in
        raw feature units so later moment drift does not perturb predictions.
    ``average``
        Serve a decay-weighted Polyak-Ruppert running average of the iterates
        instead of the latest iterate. Default ``False``. Set it on a noisy
        target: the latest iterate steps toward each row outside the margin,
        noise included. The average smooths those steps, and follows a change
        more slowly.

    .. rubric:: Output

    One output column named after the spec containing a struct with the fields
    below. See `docs/OUTPUTS.md#pa
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#pa>`_ for
    exact types and null rules:

    ``pred_<t>``, ``resid_<t>``
        Per-target out-of-sample prediction and residual ``y - pred`` where
        the target is non-null.
    ``weight_sum``
        Total decayed weight seen before the current row and before the
        current row's decay.
    ``settled_frac``
        Fraction of steady-state weight reached under decay before the row.
    ``withheld_reason``
        Reason predictions were withheld on this row, or null when served
        (for example, ``below_min_weight`` during warm-up; see
        :mod:`rheon.spec`).
    ``coef``
        Per-target coefficients in the caller's units after the row update
        (intercept first when enabled, then features; see :func:`coef_index`),
        satisfying any slope constraints.

    Enabled diagnostic switches append their shared fields (:mod:`rheon.spec`).

    .. rubric:: Raises

    In addition to the shared builder checks (:mod:`rheon.spec`), raises
    ``ValueError`` for:

    - a ``mode`` other than ``"pa"``, ``"pa1"``, or ``"pa2"``;
    - ``c <= 0``, or any ``c`` passed beside ``mode = "pa"``;
    - ``eps`` not finite or ``< 0``, or ``eps_outlier_threshold <= 0``;
    - invalid ``coef_min``, ``coef_max``, or ``coef_sum`` (same checks as
      :func:`sgd`).

    .. rubric:: Update equation

    Let ``z`` be the feature vector (with leading ``1`` for an intercept, and
    standardized when ``standardize = True``), ``b`` the coefficients, ``w``
    the row weight, ``p = z . b`` the prediction, ``sigma`` the target's EW
    standard deviation before the row,
    ``loss = max(0, |y - p| - eps * sigma)``, and ``q = ||z||^2``:

    .. code-block:: text

        pa    tau = loss / q                 (unbounded)
        pa1   tau = min(c, loss / q)         (capped at c)
        pa2   tau = loss / (q + 1 / (2c))    (damped by c)
        u     = sum(lam^a w) / sum(lam^a)        (the weights' own size, the row in)
        b    += min(w / u, 1) * tau * sign(y - p) * z

    ``u`` is the rows' mean weight, each row counted by its decay since
    (``lam^a``), over the rows that carried the
    target: one row's weight of the stream, 1 at weights of 0 and 1. A row
    of that size takes its whole step, a lighter one its share ``w / u``,
    and a heavier one counts as one of it, so weights times any constant
    give the same fit.

    After moment warm-up under ``standardize = True``, coefficients live in
    raw feature units, ``p = [1, x] . b``, and the step maps back via the
    row's EW means ``m_i`` and scales ``s_i``:

    .. code-block:: text

        step = min(w / u, 1) * tau * sign(y - p)
        b_i += step * z_i / s_i
        b_0 += step - sum_i m_i * step * z_i / s_i

    .. rubric:: Examples

    Fit a plane with step size capped at ``0.1`` and print the final
    coefficients:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(5)
        x0, x1 = rng.standard_normal(5_000), rng.standard_normal(5_000)
        y = 1.0 + 2.0 * x0 - 0.5 * x1 + 0.3 * rng.standard_normal(5_000)
        pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("pa.parquet")

        pa = rp.spec.pa(
            "pa", targets=["y"], features=["x0", "x1"], half_life=200.0,
            mode="pa1", c=0.1,                    # cap each step at c
        )
        bank = rp.ModelBank([pa])
        bank.fit(pl.scan_parquet("pa.parquet"))  # learn every row, keep no output
        for r in bank.coef().iter_rows(named=True):
            print(f"{r['term']}: {r['coef']:.2f}")

    .. code-block:: text

        intercept: 0.89
        x0: 2.04
        x1: -0.56

    .. rubric:: See also

    - :func:`sgd` — gradient steps with a learning rate, more losses, and the same constraints.
    - :func:`ewridge` — exact exponentially weighted ridge regression on running sums.
    - `pa in docs/models/regression.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/models/regression.md#pa--passive-aggressive-regression>`_
      — worked recipes on known data.

    .. rubric:: Notes

    **Margin scale and target units.** ``sigma`` tracks the target's EW
    standard deviation around its EW mean over positive-weight rows with a
    target; before two distinct target values arrive, the margin has zero
    width. In noise standard deviations, the margin width is
    ``eps / sqrt(1 - R^2)`` (about ``0.067`` at ``R^2 = 0.978`` and ``2.2``
    at ``R^2 = 0.99998`` for ``eps = 0.01``). Under ``"pa"`` and ``"pa2"``,
    scaling the target by ``a`` scales predictions and coefficients by ``a``
    exactly; under ``"pa1"``, ``c`` sits in target units over ``q``, so target
    scaling is equivariant only while the cap does not bind.

    **Far targets and the margin.** A far target's part of ``sigma^2`` is held
    to what the rows before it add up to, as under :func:`sgd`'s
    ``"epsilon_insensitive"`` (its Notes, *Far targets and the tube*, give the
    equations). Under a long memory one row at most doubles the sum of squares.
    That covers a number of far targets, not a stream of them: without decay
    the fit still learns after 6 at ``eps = 0.1`` and has all but stopped by
    14, and with a half-life of 16 rows or more they are absorbed where they
    come more than one half-life apart. ``outlier_threshold`` is for the rest.
    It also keeps a far target from moving the coefficients, which the margin
    does not. A target that mostly repeats one value is not held, nor is any
    target just after a run of exact repeats, and one that stays near a value
    without repeating it exactly can lose its margin, as there.
    ``eps_outlier_threshold`` sets how near the bound may stand.

    **Drifting levels.** Because coefficients start at zero and ``"pa1"`` caps
    intercept moves near ``c`` per row, a drifting target level lags when
    ``c`` is small or ``eps * sigma`` is inflated by the trend. Increase ``c``
    or difference the target and drifting features (``y - y.shift(1)``) so the
    model predicts changes rather than levels.

    **Decay and standardization.** Coefficients keep no running sums and do
    not decay; ``half_life`` decays ``weight_sum``, ``min_weight``, the
    feature scaler, and ``sigma``. Standardization uses :func:`sgd`'s warm-up
    criterion (relative standard error of feature variance below ``0.3``) and
    post-gap history floor (retaining at least one stream-unit row weight
    ``w1``), converting coefficients once to raw units after warm-up so later
    moment drift does not move predictions and long gaps keep error within
    1.1x of a gap-free stream.
    """
    model: dict[str, Any] = {
        "type": "pa",
        "mode": mode,
        "c": c,
        "eps": eps,
        "eps_outlier_threshold": None
        if eps_outlier_threshold == EPS_OUTLIER_THRESHOLD
        else eps_outlier_threshold,
        "coef_min": coef_min,
        "coef_max": coef_max,
        "coef_sum": coef_sum,
        "standardize": standardize,
        "average": True if average else None,
    }
    skipped = _SKIPPED_WHEN_ABSENT["pa"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    return _common(name, model, targets=targets, features=features, **common)
