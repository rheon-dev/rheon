"""The gradient builders, :func:`sgd`, :func:`ftrl` and :func:`pa`: parts of
:mod:`rheon._spec` in a file of their own, keeping that one under
``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents them with the rest.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common
from rheon._spec_words import quoted, refusal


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
    """Stochastic gradient descent under a choice of losses, with one gradient step a row.

    Use it for a cheap fit, O(k) a row for ``k`` features, count targets
    (``loss = "poisson"``, where :func:`glm` takes a Newton step in O(k³))
    included, and for coefficients that must be bounded, sum to a constant
    or lie on the simplex, as portfolio and mixing weights do. Use
    :func:`ewridge` for an exact fit in O(k²) a row, :func:`huber` or
    :func:`quantile` for a robust or quantile fit solved on running sums,
    and :func:`pa` for steps with no learning rate to tune.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``half_life``, ``gap_cap``, ``min_weight``, ``group`` and the
    diagnostics, are in :mod:`rheon.spec`. Here ``min_weight``
    counts the rows the target was present on, at their weights, decayed,
    where ``weight_sum`` counts every row, so rows with a null target do not
    warm up coefficients they never moved. It withholds the output alone:
    under ``loss = "huber"`` the residual scale learns from the prediction
    the fit made on a row the gate withholds, from the first row, so the fit
    is the same at any ``min_weight``. This model's own:

    ``loss``
        The loss the steps descend. It decides what the prediction is: a
        mean under ``"squared"``, a robust mean under ``"huber"``, a quantile
        under ``"quantile"``, a fit that ignores residuals inside a tube under
        ``"epsilon_insensitive"``, a rate of counts under ``"poisson"`` and a
        probability of a 0/1 target under ``"logistic"``. *The update*'s
        table gives each one's link and gradient. Default ``"squared"``.
        ``epsilon_insensitive`` has a sign-valued subgradient, so a constant
        rate oscillates in a band around the optimum. Use
        ``schedule = "inv_scaling"`` with it. ``poisson`` takes counts: a
        call that reads the target (a call that learns, or ``predict`` on a
        chunk holding the target column) refuses a chunk with a negative
        target, naming the row, before any model learns from it, as scikit-learn's
        ``PoissonRegressor`` refuses one. Taken as it stands, a negative
        target's ``p - y`` would drive the prediction down to the link's
        floor, ``e ** -30``, and hold it there. ``-0.0`` is the count 0.
    ``huber_delta``
        The Huber cut, in units of ``s``, the residuals' scale, as for
        :func:`huber`. Default 1.345, as there. Above 0. ``inf`` clips
        nothing, which is the squared loss.
    ``huber_scale``
        The scale ``s`` of the residuals, as for :func:`huber`: ``"mad"``
        (the default) or ``"rms"``. ``loss = "huber"`` only, and refused
        beside another loss.
    ``huber_scale_half_life``
        The scale's own memory, as for :func:`huber`: a half-life, in clock
        units, above 0, defaulting to the spec's ``half_life`` (or ``lam``).
        On a stream whose level can change, give it about a fifth of
        ``half_life``, or shorter (*The residuals' scale* in Notes).
        ``loss = "huber"`` only, and refused beside another loss.
    ``huber_refit_rows``
        The learned rows after which each target's first rows are refit to
        their converged Huber fit, once (*The refit of the first rows* in
        Notes). Default ``max(500, 10 * features)`` under ``loss = "huber"``
        up to 100 features, and off above 100, which the bank says once in a
        warning. A count above 0 is taken at
        any number of features. It is at most ``2 ** 20``, since each
        target's buffer is allocated at its full size at its first learned
        row. ``0`` turns the refit off, leaving
        the one-pass fit of the steps. The rows' memory, and when a target
        gives its refit up, are in *The refit's memory* in Notes. Beside an
        infinite ``huber_delta``, the squared loss, the refit is off by
        default and a count above 0 is refused.
        ``loss = "huber"`` only, and refused beside another loss.
    ``huber_refit_span``
        The same refit over a span of the clock in place of a count of rows:
        each target's rows from its first learned row through the first row
        at least ``huber_refit_span`` after it, once they hold more rows than
        coefficients, and while their fit leaves no residual scale (rows that
        lie on it to the rounding) it waits and tries again at twice the rows.
        A number of the clock's units, or of rows where the spec has no clock, or a
        duration such as ``"1h"`` on a temporal clock; finite and above 0.
        The span is read off the rows' exact stamps, and a row of weight 0
        is no row of it, so on a clock of one unit a row it holds
        ``huber_refit_span + 1`` rows: the refit of
        ``huber_refit_rows = huber_refit_span + 1``, to the bit.
        Its buffers grow as the rows come rather than being held at a
        count's full size, and are held to ``max_state_bytes`` as they
        fill. Refused beside ``huber_refit_rows``.
    ``max_state_bytes``
        The bytes a group's refit buffers may hold. Under
        ``huber_refit_span`` the data decides how many rows the buffers hold, so they
        are checked as they fill: the first row to take a group past half of
        it raises a warning, once for the group, naming the group and the
        bytes, and the row that would take it past the cap stops the run
        with an error naming the group and the bytes, the bank having
        learned part of the chunk. Default 256 KB, ``262144``; at most
        the bank's ``max_total_bytes``.
        ``loss = "huber"`` only, and refused beside another loss.
    ``refit_budget``
        A bound in MiB on the refit buffers of all the spec's groups
        together, as for :func:`huber`: above 0, or ``inf`` for none.
        Default 320. Each new group reserves its buffers when it first
        appears, and returns them on the row its refit runs, unless the spec
        can start a group's model over, and when the group is dropped or
        closed under ``group_close="monotone"``. A new group whose
        reservation would take those held at its first row past the bound
        keeps its one-pass fit (*The refit's memory* in Notes). ``loss =
        "huber"`` only, and refused beside another loss.
    ``quantile``
        The level for ``loss = "quantile"``, in ``(0, 1)``. Required for it,
        and refused beside another loss.
    ``eps``
        The half-width of the insensitive tube, in units of ``s_y``, the
        target's own standard deviation. At least 0. Default 0.01: residuals
        under 1% of the target's own spread do not move the fit. Inside the
        tube the gradient is zero, so a tube many noise standard deviations
        wide holds the fit wherever it first lands inside it (*The tube* in
        Notes). ``loss = "epsilon_insensitive"`` only, and refused beside
        another loss.
    ``learning_rate``, ``schedule``, ``power``
        The rate and its schedule. The rate is per gradient coordinate: a
        step is ``lr * g_i``, so ``lr`` is in the coefficient's units over
        the gradient's, in standardized units under ``standardize``. That
        is one over the feature squared for the squared, Huber, Poisson and
        logistic losses (whose gradient is a residual, a count's residual or
        a probability's), and the target over the
        feature squared for the sign-valued quantile and epsilon-insensitive
        ones. Under ``"adagrad"``, which divides the gradient by the root of
        its summed squares, ``lr`` is in the coefficient's units.
        ``learning_rate`` must be finite and above 0.

        When both ``schedule`` and ``learning_rate`` are left out:

        - Under a finite ``half_life`` (or ``lam < 1``), the defaults are
          ``schedule = "inv_scaling"``, ``power = 1.0``, and
          ``learning_rate = 1.0``, giving the step gain
          ``1 / (1 + lam * weight_sum)``: ``1 / t`` over the first rows and
          ``1 - lam`` in steady state, matching the decay's memory on
          uncorrelated standardized features. On strongly correlated
          features with a long half-life, first-order steps converge slowly
          along weak directions (``1 / ((1 - lam) * eigenvalue)`` rows);
          use :func:`ewridge` when correlated features need fast
          convergence.
        - Without decay (``half_life = inf`` or ``lam = 1``), the defaults
          are ``schedule = "constant"`` and ``learning_rate = 0.01``
          (scikit-learn's ``SGDRegressor`` ``eta0``).
        - Giving ``learning_rate`` without ``schedule`` keeps
          ``schedule = "constant"`` at that rate, so an explicit rate keeps
          its step-size units. Giving ``schedule = "inv_scaling"``
          explicitly defaults ``learning_rate = 0.01`` and ``power = 0.5``.

        A larger ``learning_rate`` or smaller ``power`` tracks shifts
        sooner at the cost of higher steady-state variance; a smaller rate
        or larger ``power`` reduces noise at the cost of slower adaptation.
        The schedule is one of these:

        .. list-table::
           :header-rows: 1

           * - ``schedule``
             - the rate a row
           * - ``"constant"``
             - ``lr`` (default without decay or when ``learning_rate`` is
               given; ``lr = 0.01`` when unset)
           * - ``"inv_scaling"``
             - ``lr / (1 + lam * weight_sum) ** power``, ``lam`` the row's
               decay factor and ``power`` at least 0 (default under a finite
               decay when both ``schedule`` and ``learning_rate`` are unset,
               with ``lr = 1.0`` and ``power = 1.0``; when ``schedule`` is
               given explicitly, ``lr = 0.01`` and ``power = 0.5``; ``power``
               is refused beside any other schedule)
           * - ``"adagrad"``
             - ``lr / (sqrt(G_i) + 1e-8 * s_y)`` under the squared and
               Huber losses and ``lr / (sqrt(G_i) + 1e-8)`` under the
               others, ``G_i`` the coefficient's sum of squared gradients.
               The step is 0 where the denominator is.
           * - ``"optimal"``
             - Bottou's schedule ``1 / (alpha * (t0 + t))`` with
               ``alpha = l1 + l2 > 0`` and ``t0 = 1 / (alpha * sqrt(1 / sqrt(alpha)))``,
               matching scikit-learn's ``SGDRegressor(learning_rate="optimal")``.
               Refuses an explicit ``learning_rate``. The first rate is
               ``1 / (alpha * t0)``, which is 10 at ``alpha = 1e-4``, past
               the stability bound of any fit, and the rate falls under 0.26,
               the bound at five standardized features, only after about
               ``1 / (alpha * 0.26)`` rows, 38,000 at ``alpha = 1e-4``. Over
               those rows each step is capped (below).

        A rate past a stability bound would diverge, so under the squared,
        Huber, Poisson and logistic losses each row's rate is capped so that
        its step cannot overshoot its own row (*The step's cap* in Notes).
        The coefficients themselves do not decay (*Decay and the rate* in
        Notes).
    ``l1``
        Cumulative L1 penalty on the slopes (intercept unconstrained), using
        Tsuruoka et al.'s lazy clipping matching scikit-learn's
        ``SGDRegressor(penalty="l1"/"elasticnet")``. Under ``standardize`` it
        is on the slope in the row's standardized coordinates, ``s_i * b_i``,
        as ``l2`` is. Default 0.0, finite and at least 0.
    ``l2``
        A ridge on every step, on the slopes only: the intercept is not
        penalized. Under ``standardize`` it is on the slope in the row's
        standardized coordinates, ``s_i * b_i``. Default 0.0, no ridge, and
        at least 0.
    ``clip_gradient``
        A cap on each coordinate of the gradient, which clamps each ``g_i``:
        a box, not a cap on the gradient's norm. Under ``squared`` and
        ``huber``, whose gradient is in the target's units, the box is
        ``+/- clip_gradient * s_y``, and there is none before the target has
        a spread. Under the other losses, whose gradient is a sign, a
        count's residual or a probability's, it is ``+/- clip_gradient``.
        Either way the cap is the same at every scale of the target
        (*The gradient's cap* in Notes). Default ``1e3``, not off. Under
        ``poisson``, ``p = exp(eta)``, so a row that pushes ``eta`` up makes
        the next gradient exponentially larger; the step's own cap (*The
        step's cap* in Notes) now holds such a fit at a shared rate, and the
        clip still bounds ``"adagrad"``'s gradients. It does not bind at
        ordinary scales for an identity-link fit. Above 0. ``inf`` clips
        nothing.
    ``standardize``
        Take the step in standardized coordinates, so that one learning rate
        suits every column. Default ``True``, as for :func:`kalman`: without
        it, features 100 times larger put the default rate past its
        stability bound (*Standardizing* in Notes). Each row is standardized
        against the running moments with the row admitted at one row's
        weight of the stream (*Decay and the rate*), as scikit-learn's
        ``StandardScaler.partial_fit`` then ``transform`` do:
        ``z_i = (x_i - m_i) / s_i``, ``m_i`` and ``s_i`` the exponentially
        weighted (EW) mean and standard deviation, and ``s_i = 1`` for a
        feature with no spread yet. Without an intercept the row is scaled
        by each column's root mean square and not centered,
        ``z_i = x_i / s_i``, as for :func:`ewridge`. Once the scaler has
        warmed up (*Standardizing* in Notes), a change in the moments moves
        no prediction.
    ``coef_min``, ``coef_max``, ``coef_sum``
        Constraints on the slopes. The intercept is always free. Default: no
        constraint. ``coef_min`` and ``coef_max`` bound each slope (one
        number for every feature, or a list with one entry per feature;
        ``-inf`` / ``inf`` for no bound), and ``coef_sum`` fixes the slopes'
        total. After each step the slopes are replaced by the nearest point
        of the feasible set, the Euclidean projection (*Constraints* in
        Notes). ``coef_min = 0, coef_sum = 1`` puts the slopes on the
        simplex: portfolio weights, mixing weights, an ensemble over
        predictions. The starting point (all zero) is projected too, so a
        simplex starts uniform. The reported coefficients satisfy the
        constraint in the caller's units after every learned row.
    ``strict_binary``
        Under ``loss = "logistic"``, make a call that reads the target (a
        call that learns, or ``predict`` on a chunk holding the target
        column) refuse a chunk whose target is not 0 or 1, naming the row, before any model learns
        from it, as :func:`ftrl` does. Default ``False``: such a target is
        clamped into ``[0, 1]``, since a target of 5 taken as it stands
        would push the linear prediction ``eta`` up on every row forever.
        Refused beside another loss.
    ``average``
        Serve a decay-weighted Polyak-Ruppert running average of the live
        iterates instead of the latest iterate (matching scikit-learn's
        ``SGDRegressor(average=True)`` under ``half_life = inf``). Default
        ``False``.
    ``invariant``
        Use Karampatziakis and Langford's importance-weight-invariant step
        ``-expm1(-eta * w * ||z||**2) / ||z||**2`` (matching Vowpal Wabbit's
        ``--invariant``), which never overshoots regardless of weight ``w`` or
        step size. Squared loss and non-AdaGrad schedules only; default
        ``False``.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields. `docs/OUTPUTS.md#sgd
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#sgd>`_
    gives each field's type and when it is null:

    ``pred_<t>``, ``resid_<t>``
        Per target: the prediction, a probability under ``"logistic"`` and a
        rate under ``"poisson"``, and ``y - pred`` where the target is not
        null.
    ``weight_sum``
        The weight the model has accumulated before the row and before the
        row's own decay.
    ``settled_frac``
        How far the model had come toward its steady state under decay
        before the row.
    ``withheld_reason``
        Why the row's predictions were withheld, null where they were not:
        a reason of the shared gates (:mod:`rheon.spec`), such as
        ``below_min_weight`` on the first rows under the default
        ``min_weight``.
    ``coef``
        Per target, the intercept then one entry per feature, in the caller's
        units, after the row is learned, the constraints satisfied
        (:func:`coef_index`).

    plus the fields of the diagnostics switched on, as
    :mod:`rheon.spec` describes them. ``emit_metrics`` reads a
    logistic fit as probabilities against the 0/1 targets. A Poisson fit's
    ``hit_rate_<t>`` is null: a rate is positive and a count is never
    negative, so there is no sign to hit, and a sign test about zero would
    read 1.0 whatever the fit.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), and ``ValueError``
    naming the problem for:

    - a ``loss`` or ``schedule`` not one of its words;
    - a ``learning_rate`` or ``clip_gradient`` not above 0, a
      ``learning_rate`` of ``inf`` or given beside ``schedule = "optimal"``,
      an ``l1``, ``l2``, ``eps`` or ``power`` below 0, a non-finite ``l1``,
      ``schedule = "optimal"`` without ``l1 + l2 > 0``, ``invariant = True``
      beside a loss other than ``"squared"`` or ``schedule = "adagrad"``,
      a ``huber_delta`` or ``huber_scale_half_life`` not above 0, and a
      ``quantile`` outside ``(0, 1)``;
    - no ``quantile`` under ``loss = "quantile"``;
    - ``huber_delta``, ``huber_scale``, ``huber_scale_half_life``,
      ``huber_refit_rows`` or ``refit_budget`` beside a loss other than
      ``"huber"``, ``quantile`` beside one other than ``"quantile"``,
      ``eps`` beside one other than ``"epsilon_insensitive"``,
      ``strict_binary`` beside one other than ``"logistic"``, and ``power``
      beside a ``schedule`` other than ``"inv_scaling"``: each is refused,
      not ignored;
    - a ``huber_refit_rows`` above 0 beside an infinite ``huber_delta``, or
      past ``2 ** 20``, and a ``refit_budget`` not above 0;
    - a ``coef_min`` or ``coef_max`` list without one entry per feature, or
      with a ``NaN``; a ``coef_sum`` not finite, or one the bounds cannot
      reach; a floor above a cap; an infinite bound on the wrong side;
    - under ``"logistic"`` and ``"poisson"``, a formula target, since the
      model reads a 0/1 target or a count.

    And, from a call that learns or ``predict`` on a chunk holding the
    target column, ``ValueError`` for a chunk with a negative
    target under ``"poisson"``, or a target other than 0 or 1 under
    ``strict_binary``, naming the row.

    .. rubric:: The update

    With ``z`` the row's features, the intercept's 1 in front, ``b`` the
    coefficients, ``w`` the row's weight, ``y`` the target,
    ``eta = z . b``, ``p = link(eta)`` the prediction and
    ``d = dL / d eta``:

    .. list-table::
       :header-rows: 1

       * - loss
         - link
         - ``p``
         - ``d``
       * - ``squared``
         - identity
         - ``eta``
         - ``p - y``
       * - ``huber``
         - identity
         - ``eta``
         - ``clamp(p - y, +/- delta * s)``
       * - ``quantile``
         - identity
         - ``eta``
         - ``1{y < p} - tau``
       * - ``epsilon_insensitive``
         - identity
         - ``eta``
         - 0 within ``eps * s_y`` of ``y``, else ``sign(p - y)``
       * - ``poisson``
         - log
         - ``exp(clamp(eta, +/- 30))``
         - ``p - y``
       * - ``logistic``
         - logit
         - ``sigmoid(eta)``
         - ``p - clamp(y, 0, 1)``

    then:

    .. code-block:: text

        g_i  = clamp(d * z_i, +/- clip) * w + clamp(l2 * b_i, +/- clip)  (slope)
        g_0  = clamp(d, +/- clip) * w                                    (intercept, unpenalized)
                                             clip = clip_gradient, times s_y
                                             under the squared and Huber losses
        b_i -= lr_i * g_i

    ``delta`` is ``huber_delta``, ``tau`` the ``quantile``, and ``lr_i`` the
    rate ``schedule`` gives coefficient ``i`` on the row. ``s`` is the scale
    of the target's out-of-sample residuals ``y - p`` as the row arrives, as
    for :func:`huber`. Under ``huber_scale = "mad"``, the default, it is the
    EW median of ``|y - p|`` over 0.6745, and under ``"rms"`` the EW root
    mean square of ``y - p``. ``s_y`` is the target's own EW standard
    deviation as the row arrives. The Poisson link clamps ``eta`` to
    ``+/- 30`` before the ``exp``, so a Poisson prediction never exceeds
    ``e ** 30``, about ``1.07e13``.

    That is the step with ``standardize=False``, where ``z = [1, x]`` and
    ``b`` is in the caller's units. Under ``standardize``, the default,
    ``z`` is the row standardized. Once the scaler has warmed up, the step
    is mapped into the caller's units by the row's own ``m_i`` and ``s_i``:

    .. code-block:: text

        eta   = b_0 + sum_i b_i * x_i
        g_i   = clamp(d * z_i, +/- clip) * w + clamp(l2 * s_i * b_i, +/- clip)
        g_0   = clamp(d, +/- clip) * w
        b_i  -= lr_i * g_i / s_i
        b_0  -= lr_0 * g_0 - sum_i m_i * lr_i * g_i / s_i

    Under an identity link with an intercept, the intercept takes the
    running mean's step in place of its gradient's: under the squared and
    Huber losses while that is the larger or the mean is not yet known, and
    under the quantile and epsilon-insensitive losses while the mean is not
    known alone (*The target's level* in Notes). Under the squared, Huber,
    Poisson and logistic losses and a shared rate, ``lr`` is capped so that
    the step cannot overshoot its own row (*The step's cap* in Notes).

    With ``l1 > 0``, ``schedule = "optimal"`` or ``invariant``, the clip is
    on the unweighted loss gradient alone and ``l2`` is a shrink factor, as
    scikit-learn's is: ``b_i = b_i * max(0, 1 - lr_i * l2) - lr_i *
    clamp(d * z_i) * w``, then under ``l1`` Tsuruoka et al.'s clipping of
    the cumulative penalty; under ``invariant`` the step's ``lr * w`` is
    ``-expm1(-lr * w * |z|^2) / |z|^2``.

    .. rubric:: Example

    This code plants mixing weights of 0.7 and 0.3 on ``a`` and ``b``, and
    none on ``c``, fits them with the slopes held on the simplex, and prints
    each weight found:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(6)
        a, b, c = rng.standard_normal((3, 20_000))
        y = 0.7 * a + 0.3 * b + 0.1 * rng.standard_normal(20_000)  # c plays no part
        pl.DataFrame({"a": a, "b": b, "c": c, "y": y}).write_parquet("mix.parquet")

        mix = rp.spec.sgd(
            "mix", targets=["y"], features=["a", "b", "c"], half_life=float("inf"),
            learning_rate=0.01,
            coef_min=0.0, coef_sum=1.0,           # the slopes on the simplex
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

    - :func:`huber` and :func:`quantile`, the robust and quantile fits
      solved on running sums.
    - :func:`pa`, steps with no learning rate, and the same scaler and
      constraints.
    - :func:`ftrl`, a logistic or linear fit whose L1 penalty zeroes
      coefficients.

    .. rubric:: Notes

    **The residuals' scale.** ``s`` learns from the rows with the target, a
    weight above 0 and a prediction, each joining after its own step, and
    ages on every row. ``s_y`` is the spread of ``y`` around its EW mean,
    over the rows with the target and a weight above 0, whatever the fit.
    Until the target has an ``s`` above 0 the Huber row is a squared-loss
    row. Until it has an ``s_y`` above 0, which takes two weighted rows of
    different values, the tube has no width. A cut and a tube in the
    target's own units would fit one scale and fail the others: a target in
    thousandths would never leave a tube of 0.1, so it would never be
    learned, and the cut would never bind on it. With ``s`` and ``s_y``, the
    squared and Huber losses fit a target scaled by ``c`` as the unscaled
    one, scaled by ``c``.

    The cut and the tube are in different units because the fit starts from
    zero coefficients, so a residual's spread can carry the target's level.
    Beyond the cut the Huber gradient is clipped, not zero, so a cut those
    residuals widen still lets every row move the fit, and the median scale
    forgets them once the fit has the level. The intercept takes the level
    from the first row (*The target's level* in Notes), so the root mean
    square no longer keeps it, but the outliers still inflate it. Take
    ``y = 1000 + 2x + 0.5ε`` with +50 on 5% of the rows, all with ``x > 0``,
    and no decay. The median slope over five seeds is 3.751 under the
    squared loss, 2.557 under ``"rms"`` with the default refit, and 2.013
    under ``"mad"`` with or without it. Over 40 seeds of 20,000 rows at 5%,
    every stream stayed more than 0.05 from statsmodels' converged ``RLM``
    under ``"rms"``. With the default refit, 36 of the 40 stayed more than
    0.25 from it (a median gap of 0.60).

    Inside the tube the gradient is zero. On a target at 1,000 with a
    spread of 2, the first residuals put the residual's standard deviation
    near 1,000, so a tube of ``eps = 0.1`` drawn in it would be about 100
    wide and hold every row. Without decay it would never narrow, and the
    fit would stop where it stood.

    The gradient is clipped at ``huber_delta * s``, so under ``"mad"`` a
    change of level many times the noise is followed at most
    ``learning_rate * huber_delta * s`` a row until the median has crossed.
    With a fit half-life of 500 rows and a +20 shift, the mean absolute
    error 200-400 rows after it was 17.33 under ``"mad"`` at the fit's
    memory, 2.45 under ``"rms"``, 2.99 with ``huber_scale_half_life = 100``
    and 1.41 with 20.

    **The refit of the first rows.** The first steps start from zero
    slopes, so a share of outliers captures the Huber fit. They pull the
    first steps, ``s`` learns the pulled fit's residuals, the cut
    ``delta * s`` is wide, and the outliers keep moving the fit at nearly
    full weight. Over 2,000 rows at 20% one-sided outliers with no decay, 29
    of 40 streams ended more than 0.05 in slope from statsmodels' converged
    ``RLM`` in one pass, the worst by 3.9. At 10%, 3 of 40 did, the worst
    by 0.070. So on the row a target's count of learned rows reaches
    ``huber_refit_rows``, those rows' converged Huber fit replaces its
    coefficients:

    .. code-block:: text

        v_i = w_i * (the decay factors of the rows after i), v_i' the same
              by the scale's clock (huber_scale_half_life)
        b   = weighted least squares of the rows at v_i
        r_i = y_i - z_i'b,  s = weighted median of |r_i| at v_i', over 0.6745
                            (under "rms", s = sqrt(sum(v_i' * r_i^2) / sum(v_i')))
        b   = weighted least squares at v_i * min(1, delta * s / |r_i|)
        repeated until no row's fit z_i'b moves by over 1e-10 of s, or 200 passes

    The fit is the minimum of

    .. code-block:: text

        sum(v_i * rho(r_i / s)) + l2 / 2 * sum(s_i^2 * b_i^2) * sum(c_i)

    with ``c_i`` each row counted once and decayed as its weight is, so ``l2``
    acts as the steps apply it, once a row. A ridge of ``1e-6 * s_i^2`` sits on
    each slope's diagonal of the normal equations the refit solves, each sum
    divided by the weight, too, ``s_i`` the feature's scale under
    ``standardize`` and 1 without. Under ``standardize`` that is 1e-6 on the
    standardized slopes, as ``huber``'s is, so a feature's units do not move the
    fit. The intercept is penalized by neither. ``s`` is then rebuilt from the
    fit's residuals.

    The fit is set in the coordinates the coefficients are held in: the
    caller's units, or, while the scaler still warms up, its moments'
    coordinates as they stand (``b_i * s_i`` and ``b_0 + sum(m_i * b_i)``).
    So the coefficients read out as the fit. A constraint projects it as it
    projects a step. AdaGrad's sums of squared gradients stay, so the step
    sizes are the ones the rows set. Emptied, they would make the next steps
    throw the fit off. ``inv_scaling`` reads the weight, which the refit
    does not move.

    With the refit, over 2,000 rows, 2 of the 40 streams at 10% were more
    than 0.05 from ``RLM``, the worst by 0.075. At 20%, 8 of the 40 were,
    none more than 0.25. With 200 rows of refit at 20%, 16 were more than
    0.05 off and 3 more than 0.25.
    Over 20,000 rows at 20%, one pass leaves 31 of 40 streams more than 0.05
    off, the worst by 1.6, and the refit 24, none more than 0.25. A constant
    learning rate's own wander is about 0.03 at every share. The refit
    takes 0.06 to 7.2 ms once, for 1 to 50 features and 200 to 1,000 rows
    (an Apple M4 Pro under other load, best of 9).

    **The refit's memory.** A target's rows are held until its refit, at
    ``(features + 10) * 8`` bytes a learned row under the MAD, whose scale
    is read exactly from their residuals until then. Under ``"rms"`` it is
    ``(features + 4) * 8``. Rows that only aged the target (its value
    null) are held as runs of 32 bytes, and consecutive such
    rows at one clock step share one run. Where the runs pass 4 for each
    learned row of the count, as on a target present on fewer than about
    one row in five under an irregular clock, the target gives its refit up
    and keeps its one-pass fit.

    Under ``refit_budget``, each new group reserves ``(features + 26) * 8``
    bytes for each target and each row of the count, in each instance of
    the model. An instance is the part of the model that fits one
    half-life, so a half-life grid reserves once per value. Under ``"rms"`` it is
    ``(features + 20) * 8``, returned on the row its refit runs unless the
    spec can start a group's model over, and when the group is dropped or
    closed under ``group_close="monotone"`` (as for :func:`huber`). A new group
    whose reservation would take those held at its first row past the bound
    keeps its one-pass fit, with a readiness warning and
    ``bank.summary()``'s ``refit_given_up``.

    **The target's level.** The coefficients start at 0, so the first
    residuals are the target's level. Left to the steps, the level moves
    every slope by about ``learning_rate`` times the level. Measured under
    ``"inv_scaling"`` at a rate of 2 with power 1, on two features and 50
    seeds, the worst stream was 2.49 off least squares after 8,000 rows at a
    level of 1,000, against 0.0096 at a level of 0. A level of a million,
    which the clip lets the steps learn at only the rate times
    ``1e3 * s_y`` a row, was still 980,000 off. So under an identity link (every loss but
    ``poisson`` and ``logistic``) with an intercept, the intercept takes the
    running mean's step in place of its gradient's, as the block gives:

    .. code-block:: text

        W = the target's learned weight, undecayed, this row's in it;  a = w / W
        squared, huber:  b_0 += -a * d        while lr * W < 1, or (n - 1) * 0.3 ** 2 < 2
        quantile, epsilon_insensitive:  b_0 += a * (y - p)        while (n - 1) * 0.3 ** 2 < 2

    ``lr`` is the row's rate, ``learning_rate`` under ``"constant"`` and the
    rate as it has fallen under ``"inv_scaling"``, so ``lr * W < 1`` says the
    running mean's gain on the intercept, ``a``, is above the rate's,
    ``lr * w``: the larger of the two is taken, at every scale of the
    weights. ``"adagrad"`` has no rate shared by the coefficients, so there
    the level's step is taken while the spread is not yet known alone. ``d``
    is the loss's gradient (the residual, clipped at the Huber cut), ``n``
    Kish's effective sample size of the rows, ``W ** 2 / sum(w ** 2)``, and
    ``(n - 1) * 0.3 ** 2 < 2``, about 23 rows, says the target's own spread,
    in which the clip and the tube are drawn, is not yet known to a relative
    standard error of 0.3 under the normal law. The sign-valued losses'
    gradient is not in the target's units, so they take the residual's
    running mean while the spread is not known alone. Once neither holds the
    level is done for good, and the rate's step tracks it. On the
    target's first learned row the step is its whole residual, and nothing
    else moves.
    AdaGrad's sum learns the intercept's gradient either way. With the
    running mean's step, a level of 1,000 adds nothing to the error: 0.0077
    at either level.
    The quantile loss at a level of 3 is 0.043 off with it, against 0.21
    with the gradient's step alone. A target with no level loses nothing
    measurable: 200-row groups of a zero-mean target, 20 features and a
    constant rate of 0.01 reach R² 0.46 at rows 25-50, against 0.45 with the
    gradient's step alone. At a level of 10 per group they reach 0.44,
    against -47,000.

    **The step's cap.** A step multiplies its own row's residual by
    ``1 - q``, with

    .. code-block:: text

        q = lr * (w * c * |z|^2 + l2)

    ``lr`` is the row's rate from the schedule, and ``z`` the row the step
    is taken on (the intercept's 1 in it). ``c`` is the loss's largest
    curvature between the prediction and the target: 1 for ``squared`` and
    ``huber``, ``max(p, y)`` for ``poisson``, and for ``logistic`` ``p * (1
    - p)`` at whichever of ``p`` and ``y`` is nearer 1/2, or 1/4 where they
    lie on either side of it. Past ``q = 1`` the step moves the row's own
    prediction past its target, and past 2 it leaves it further off than it
    found it. So under a shared rate (not ``"adagrad"``) and those losses, a
    row whose ``q`` would pass 1 takes the rate ``1 / (w * c * |z|^2 +
    l2)``, normalized least mean squares' step, which converges at any
    rate, and every other row the rate itself, to the bit. While the
    intercept takes the level's step (*The target's level*), whose gain on
    the residual is ``a``, the slopes' gain is capped at ``1 - a``.

    On standardized independent normal features with an intercept, a
    constant rate past ``2 * (k + 1) / (k ** 2 + 4 * k + 1)`` for ``k``
    features (0.261 at five) diverges without the cap: past it the fit
    diverged until ``clip_gradient`` held it, finite and wrong, and at 0.5
    the last 1,000 of 20,000 rows' error was 36,000 times the target's
    variance. Capped, it converges. The cap also holds where no measure of
    the rate's recent steps can see the trouble: a feature with no spread
    for its first rows, long after the warm-up, reads its first active row
    at ``z = sqrt(lam * W / w)``, 35.5 at a half-life of 1,000 rows, a gain
    of 12.6 on that row and above 2 on the rows after. Uncapped, its slope
    went to 11.8 for a truth of 1, and the first 50 rows' squared error was
    377 times the target's variance. Capped, the slope stays within 1.21 of
    the truth and that error under 0.03, at a half-life of 300, 1,000 or
    none. ``"adagrad"`` moves a coefficient at most the rate a row (under
    ``standardize``, a slope at most ``sqrt(2)`` rates of its feature's
    spread, across any gap: *Decay and the rate*), ``invariant``'s step is
    capped by its own form, and the quantile and epsilon-insensitive steps
    are a sign times the rate, so none of them is capped. A state saved
    before the cap goes on as it was saved, uncapped and under the check it
    had then: while a target's recent steps' gains have a mean square above
    twice their mean, its predictions are withheld as ``unstable_rate``.

    **Decay and the rate.** A sign-valued step moves the fit's level by the
    rate times the row's weight. So at the default 0.01, a level the target
    moves to by 1,000 is 100,000 unit-weight rows away. Under
    ``"inv_scaling"`` at a rate of 0.5, without decay, it is about 1,000,000
    rows away. The level it starts at is the running mean of its first rows
    (*The target's level* in Notes). AdaGrad's sum of squared gradients and
    ``weight_sum`` both decay on the model's clock, so an annealed or
    adapted rate opens up again after a long gap instead of staying frozen,
    up to the rate and no further.
    The coefficients themselves do not decay: every row's step moves them,
    so under ``"constant"`` their memory is in rows, about
    ``1 / (lr * E[z**2])`` of them, whatever the clock between rows.
    ``half_life`` reaches ``weight_sum`` and ``min_weight``, the scaler, the
    scales ``s`` and ``s_y``, and AdaGrad's sum, not the coefficients.

    Under ``standardize`` the scaler reads every row in the stream's own
    unit of weight, one row's: ``w1 = W / N``, the scaler's weight over its
    weighted rows, each decayed by the scaler's own factor, so the mean
    weight of a row its moments hold. It is exactly 1 when every weight is
    1, a gap or a row of weight 0 leaves it where it was, and it follows
    the weights' level. While the scaler warms up a row is
    read at ``w1`` and the history keeps at least ``n / (n + 1)`` of it,
    ``n`` Kish's count; once the coefficients are held in the caller's
    units a row is read at its own weight, at most ``w1``, and the history
    keeps at least ``w1``: with ``W`` its weight before the row, it decays by
    ``max(lam, min(1, w1 / W))`` in place of ``lam``. A step is taken in the
    row's standardized coordinates and divided by the row's scale to reach
    the caller's units. After a gap that leaves the history a share ``a`` of
    the moments the row is read against, that scale is ``sqrt(a)`` times the
    feature's spread, so without the floor a step at most the rate in
    ``z`` moved a slope by ``lr / sqrt(a)`` of its spread: 2e8 rates after a
    gap of 60 half-lives, and the rows after the gap were read against a
    scaler of one or two rows. With it the share is at least 1/2, and
    ``"adagrad"`` moves a slope by at most ``sqrt(2) * lr`` of the scaler's
    spread before the row, whatever the gap. Measured on streams of 2 and 8
    features with spreads from 0.03 to 30 and a half-life of 20 rows, over
    rows 6 to 100 after a gap of 30 half-lives or more: a constant rate's
    and :func:`pa`'s error at the 99th percentile over seeds was up to 185
    and 6,000 times that of the same stream with no gap, and is now within
    1.1 times of it, and AdaGrad's about 3 times. A row read at weight 1
    against moments in the weights' units was a share of them that grew as
    the weights shrank: at weights of 1/8, AdaGrad on 8 features scored
    1,140 noise variances of error where weights of 1 score 0.18, and on
    weights falling 100-fold over the stream it scored 4,176. In the
    stream's own unit, weights all scaled by a power of two are read as the
    unscaled ones, to the bit, and both score as weights of 1 do. The floor
    binds only where the history's decayed weight is below one row's: at a
    half-life of 20 rows after a gap of more than about 5 half-lives, and at
    a half-life of a row or two now and then.

    **The tube.** In units of the noise, on a target a fit predicts to R²,
    the tube is ``eps / sqrt(1 - R²)`` noise standard deviations wide: at
    0.01, 0.067 of them at R² 0.978 and 2.2 at 0.99998. Measured (one
    feature, no decay; the out-of-sample error above the noise, in noise
    variances, median over seeds):

    .. list-table::
       :header-rows: 1

       * - R²
         - ``inv_scaling`` at a rate of 0.5, ``eps`` 0.01
         - at 0.1
         - ``constant`` at a rate of 0.01, ``eps`` 0.01
         - at 0.1
       * - 0.978
         - 0.015
         - 0.010
         - 0.042
         - 0.027
       * - 0.99998
         - 0.20
         - 24 (0.7 to 214)
         - 0.81
         - 17 (3.4 to 30)

    At 0.1 a fit of a target predicted to within 1% of its spread stopped as
    soon as every residual was inside the tube, about 0.08 off the truth in
    intercept and slope together.

    **The gradient's cap.** A cap that is a constant in the target's units
    clips every gradient of a target in the millions at the default, and
    leaves that fit 0.59 to 6.5 of its spread off the unscaled fit, scaled.
    The cap in units of ``s_y`` is the same at every scale of the target.

    **Standardizing.** Admitting the row to the moments is not a leak: the
    rule is about the target, and the features of the row being predicted
    are known. Against the moments from before the row, a variance a few
    rows old can be tiny by chance, and one step throws a coefficient the
    rest of a short group never brings back. Admitted at weight ``u``, the
    row's standardized value is at most ``sqrt(lam * W / u)``, ``W`` the
    scaler's weight, at least ``w1`` (*Decay and the rate*), before the row:
    ``u`` is ``w1`` while the scaler warms up and ``min(w1, w)`` after it,
    so a light row can read further out. Add 1 under the root without an
    intercept. The bound is reached by a feature with no spread before the
    row, which is no protection: the step's cap is (*The step's cap*).
    Without ``standardize``, features 100 times larger put the default rate
    past its stability bound, and the cap then holds every row's step at
    normalized least mean squares', so the fit converges at the pace the
    features' scale allows.

    The moments warm up before the coefficients are held in the caller's
    units. Until every feature's variance is known to a relative standard
    error of 0.3, the coefficients are held in the standardized
    coordinates. Each feature's variance is read from the rows' own terms
    of it, ``t = w * a * d ** 2``, ``d`` the row's deviation from the mean
    before it and ``a`` the history's share of the moments with the row in
    (``w * x ** 2`` without an intercept), summed undecayed with their
    squares. With ``n`` Kish's effective sample size of the rows,
    ``(sum w) ** 2 / sum w ** 2``, and ``n_t = (sum t) ** 2 / sum t ** 2``
    the terms' own, the variance's relative variance is ``(n / n_t - 1) /
    (n - 1)``, which must be at most ``0.3 ** 2``. It is read as no less
    than the normal law's ``2 / (n - 1)``, since over the first rows the
    terms are too few to read a tail from, so the switch comes on row 24 at
    the earliest, and on heavy-tailed features later: at a kurtosis of 30 a
    fixed 22 rows left the scale's relative error at 1.15. A feature with no
    spread yet holds nothing up, but some feature must have one. The same
    standardized row serves the prediction and the step, and the
    coefficients are read out in the caller's units through the moments as
    they stand. On the row every scale is known, the coefficients are
    converted to the caller's units once, and from then on held there, the
    step taken in ``z`` mapped into them by the row's own ``m_i`` and
    ``s_i``, as *The update* shows. So a step moves the row's own prediction
    as the step in ``z`` does, and one learning rate suits every column.
    The prediction reads no moment, so a change in the moments moves none of
    it.

    The alternative, a fit read through the moments as they stand, lets a
    finite half-life's own wander in the moments move every prediction. At
    a half-life of 10 and R² 0.978 its slope came out 3.03 for a truth of 2.
    At a half-life of 50 and R² 0.99998 its out-of-sample error was 248
    noise variances above the noise, where the fit without ``standardize``
    had 0.010. The warm-up is there because a step taken in the caller's
    units against a scale a few rows old is kept for good. Held in the
    caller's units from the first row, short groups lost everything: R²
    -207 at rows 25-50 of 200-row groups.

    **Constraints.** The projection is ``b_i = clamp(b_i - mu, lo_i, hi_i)``.
    ``mu`` is 0 for a box alone and, with a sum, the one value at which the
    sum holds, found exactly by sorting the ``2k`` breakpoints where a
    coefficient meets a bound. With ``standardize`` the step and the
    projection are taken in standardized coordinates with the bounds and the
    sum carried over exactly. Past the scaler's warm-up the coefficients are
    held in the caller's units and the projection is the same one written in
    them, ``b_i = clamp(b_i - mu / s_i ** 2, lo_i, hi_i)``, the bounds met
    exactly. The intercept keeps its standardized value, taking
    ``sum_i m_i * (b_i - b_i')`` from the slopes' move. Floors of
    ``[0.1, 0.2, 0.3]`` accept a sum of ``0.6`` although they add up to
    ``0.6000000000000001``.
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
    """Logistic regression for a 0/1 target, or a sparse linear regression, by FTRL-proximal.

    Use it for a 0/1 target, or where an L1 penalty should zero the
    coefficients of features with too little evidence: it is McMahan et
    al.'s (2013) algorithm, the standard for click prediction, with a
    learning rate per coefficient. Use :func:`lasso` for an L1 penalty on
    the mean scale, which more rows or heavier ones do not outweigh, and
    :func:`sgd` for other losses.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``half_life``, ``gap_cap``, ``min_weight``, ``group`` and the
    diagnostics, are in :mod:`rheon.spec`. Under ``standardize = True`` (the
    default), ``alpha``, ``beta``, ``l1`` and ``l2`` act in each feature's
    units of spread; under ``standardize = False`` they act in raw feature
    units (*Units* in Notes). This model's own:

    ``alpha``
        The learning-rate scale, in a coefficient's units: the target
        (log-odds, under the logistic loss) per unit of the feature
        (standardized when ``standardize = True``). Default 0.1, which keeps
        a coefficient's first step under 0.1 in those units. Finite and
        above 0. A larger ``alpha`` follows a break sooner, and moves more
        from row to row once the fit has reached its steady state (*Breaks*
        in Notes).
    ``beta``
        The learning rate's smoothing, which damps early steps toward zero
        by seeding the proximal sum at ``beta / alpha`` before the first
        learned row, in a gradient's units: the target times the feature.
        Default 1.0, the value McMahan et al. suggest. Finite and at least 0.
        A larger ``beta`` damps early steps more strongly; under a finite
        ``half_life``, ``beta / alpha`` ages with the sums so it leaves no
        permanent bias in steady state.
    ``l1``
        The L1 penalty on the slopes, which zeroes a slope whose summed
        evidence is below it, in the summed gradient's units. The intercept
        is not penalized. Default 0.0, no L1 penalty. Finite and at least 0.
        A larger ``l1`` yields sparser slopes at the cost of stronger
        shrinkage on weak signals; it weighs against the rows' summed
        evidence, not a mean (*Weights and the penalties* in Notes).
    ``l2``
        The L2 penalty on the slopes, which shrinks each slope toward zero
        as a ridge does, in the feature's squared units (dimensionless under
        ``standardize = True``). The intercept is not penalized. Default
        0.0: the proximal terms already keep the fit determined, and a
        non-zero fixed-mass ``l2`` under decay acts as a permanent ridge
        that biases slopes toward zero (especially on rare binary events).
        Finite and at least 0. A larger ``l2`` trades stronger slope
        shrinkage for lower variance on noisy or wide feature sets.
    ``strict_binary``
        Under ``loss = "logistic"``, make a call that reads the target (a call that
        learns, or ``predict``) refuse a chunk whose target is not 0 or 1, naming
        the row, before any model learns from it. Default ``False``: such a target
        is clamped into ``[0, 1]``. Refused beside ``"squared"``, which reads the
        target as it stands.
    ``loss``
        ``"logistic"`` (the default) for a 0/1 target: ``pred`` is a
        probability. ``"squared"`` for a continuous target: ``pred`` is the
        linear prediction, and the model is a sparse linear regression with
        no solves and the L1 support :func:`ewridge` does not have. The two
        differ in the link, and in how the target is read: ``"logistic"``
        clamps it into ``[0, 1]``, takes ``strict_binary`` and refuses a
        formula target. The gradient is ``(p - y) * z`` either way.
    ``standardize``
        Run the update on the features standardized against their running
        moments, so that ``l1``, ``l2``, ``alpha`` and ``beta`` act on every
        feature in units of its spread, and ``l1`` zeroes a slope whose
        evidence in those units is below it. Each row is standardized
        against the exponentially weighted (EW) moments with the row
        admitted at one row's weight of the stream, as for :func:`sgd`:
        ``z_i = (x_i - m_i) / s_i``, ``s_i = 1`` for a feature with no
        spread yet, and without an intercept ``z_i = x_i / s_i``, ``s_i``
        the column's root mean square. Under ``loss = "squared"``, the
        target is also scaled by its running EW spread ``s_y`` (centered at
        its EW mean when ``fit_intercept = True``, or by its root mean
        square when ``fit_intercept = False``), so ``alpha`` acts in
        dimensionless units of target standard deviations and predictions
        are equivariant to target scaling as well as feature scaling.
        ``coef`` is read out in the caller's units with the moments as they
        stand. Default ``True``: predictions are equivariant to feature
        scale and shift, matching :func:`sgd` and :func:`pa`. Set
        ``standardize = False`` to operate on raw features and raw targets
        (required for exact parity with unscaled implementations or to avoid
        moment wander on ultra-high-R² streams under short half-lives;
        *Standardizing* in Notes).
    ``max_step``
        Per-coordinate bound on how far a single learned row may move any
        working coefficient ``|Δb_i|`` (in standardized coordinates when
        ``standardize = True``). Above 0, or ``inf`` for no cap. Default
        ``1.0`` under ``loss = "logistic"`` with a finite ``half_life``,
        where ``n`` accumulates predictable Fisher information
        ``p(1 - p) * (z * w)^2`` and a rare positive event would otherwise
        take an oversized jump; default ``inf`` (unbounded) when
        ``half_life = inf`` or ``loss = "squared"``.

    ``min_weight`` counts the rows the target was present on, at their
    weights, decayed, where ``weight_sum`` counts every row. So rows with a
    null target do not warm up coefficients they never moved, and neither
    does a row the model does not learn from because its squared gradient
    would overflow.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields. `docs/OUTPUTS.md#ftrl
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#ftrl>`_
    gives each field's type and when it is null:

    ``pred_<t>``, ``resid_<t>``
        Per target: the prediction, a probability under ``"logistic"``, and
        ``y - pred`` where the target is not null.
    ``weight_sum``
        The weight the model has accumulated before the row and before the
        row's own decay.
    ``settled_frac``
        How far the model had come toward its steady state under decay
        before the row.
    ``withheld_reason``
        Why the row's predictions were withheld, null where they were not:
        a reason of the shared gates (:mod:`rheon.spec`), such as
        ``below_min_weight`` on the first rows under the default
        ``min_weight``.
    ``coef``
        Per target, the intercept (unless ``fit_intercept=False``) then one
        entry per feature, after the row is learned (:func:`coef_index`).

    plus the fields of the diagnostics switched on, as
    :mod:`rheon.spec` describes them. Under ``"logistic"``,
    ``emit_metrics`` reads the fit as probabilities against the 0/1 targets,
    in its own fields: ``hit_rate_<slot>`` is the accuracy at 0.5,
    ``r2_<slot>`` the Brier skill score and ``ic_<slot>`` the
    point-biserial correlation.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), and ``ValueError``
    naming the problem for:

    - a ``loss`` other than ``"logistic"`` or ``"squared"``;
    - an ``alpha`` not finite or not above 0, a ``beta``, ``l1`` or ``l2``
      not finite or below 0, and a ``max_step`` not above 0;
    - ``strict_binary`` beside ``"squared"``;
    - under ``"logistic"``, a formula target: the model fits a probability
      to a 0/1 target.

    And, from a call that learns or ``predict``, ``ValueError`` for a chunk
    with a target other than 0 or 1 under ``strict_binary``, naming the
    row.

    .. rubric:: The update

    Here ``z`` is the row's features (standardized when ``standardize`` is
    on), with the intercept's 1 in front under ``fit_intercept``, ``w`` its
    weight, ``y`` the target, and ``zz``, ``n`` and ``d`` the sums kept per
    coefficient ``i`` (with ``d`` seeded at ``beta / alpha`` under a
    half-life). ``λ = 0.5 ** (Δclock / half_life)`` (``lam ** Δclock``
    under ``lam``) is the decay since the last row the target was learned
    from, ``Δclock`` the clock's step since then, each step capped at
    ``gap_cap`` (or ``session_gap`` at a session change):

    .. code-block:: text

        b_0   = -zz_0 / r_0                                    (intercept, unpenalized)
        b_i   = 0 if |zz_i| <= l1 else -(zz_i - sign(zz_i) l1) / (r_i + l2)   (slopes)
        r_i   = d_i                           (under a half-life; d_i starts at beta / alpha)
              = (beta + sqrt(n_i)) / alpha    (without one: river's closed form)
        p     = sigmoid(clamp(z . b, +/- 30))   (m_y + s_y * (z . b) under squared + standardize)
        n_i   <- λ^2 * n_i ;  zz_i <- λ * zz_i ;  d_i <- λ * d_i
                                                (on a row the target is learned from)
        g_i   = (p - y) * z_i * w               (divided by s_y under squared + standardize)
        v_i   = p * (1 - p) * (z_i * w)^2       (decayed logistic: Fisher information)
              = g_i^2                           (otherwise: AdaGrad squared gradient)
        s_i   = (sqrt(n_i + v_i) - sqrt(n_i)) / alpha
        g_i   = clamp(g_i, +/- max_step * (r_i' + l2_i))       (when max_step is finite)
        zz_i += g_i - s_i * b_i ;  n_i += v_i ;  d_i += s_i

    ``b`` holds the coefficients, ``p`` is the prediction made before the
    row is learned, ``r_i`` is coefficient ``i``'s rate, and ``r_i'`` is
    the updated rate after adding ``s_i`` (with ``l2_0 = 0`` on the
    intercept). Clamping the log-odds ``z . b`` to ``+/- 30`` before the
    sigmoid keeps logistic predictions strictly inside ``(0, 1)`` so
    gradients never underflow on separable windows. Under decayed logistic
    loss, accumulating predictable Fisher information ``p(1 - p)(z_i w)^2``
    rather than the realized ``g_i^2`` removes the denominator's correlation
    with the row's own label so rare-event probabilities stay unbiased.

    .. rubric:: Example

    This code fits a logistic regression to 0/1 targets drawn with an
    intercept of 0.5, a slope of 1.5 on ``x0`` and none on ``x1``, and
    prints the coefficients found. The L1 penalty zeroes ``x1``'s:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(4)
        x0, x1 = rng.standard_normal(20_000), rng.standard_normal(20_000)
        p = 1.0 / (1.0 + np.exp(-(0.5 + 1.5 * x0)))  # x1 plays no part
        y = (rng.random(20_000) < p).astype(float)
        pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("clicks.parquet")

        click = rp.spec.ftrl(
            "click", targets=["y"], features=["x0", "x1"], half_life=float("inf"),
            l1=50.0,                              # zeroes a coefficient whose evidence is below it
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

    - :func:`lasso`, an L1 penalty on the mean scale, solved on running
      sums.
    - :func:`sgd`, gradient steps under other losses.

    .. rubric:: Notes

    **Under a half-life.** The sums decay on the model's clock like every
    other model's. The fit after a row the target is learned from minimizes
    FTRL's discounted objective: round 0's proximal term ``(beta / alpha) |b|^2 / 2``
    and every row's linearized loss and proximal step are each weighted by
    their age on the clock, while ``l1`` and ``l2`` act at fixed mass on the
    slopes alone. Because ``beta / alpha`` ages out and the intercept is not
    penalized, rare-event rates and non-zero levels do not suffer permanent
    shrinkage toward 0.5 or 0. An explicit ``l2 > 0`` acts on the slopes as
    a steady-state mean-scale ridge of ``(1 - f) * l2``, ``f`` the decay
    factor over one row's clock. Without a half-life, with
    ``fit_intercept = False`` and ``standardize = False`` (or ``l1 = l2 = 0``
    and ``standardize = False``), the fit is the ``FTRLProximal`` of the
    Python library river, to 1e-12 row for row.

    **Breaks.** Under a half-life the fit follows a break at the pace of its
    steps, not of its half-life. A coefficient steps by its gradient over
    the root of its recent squared gradients. Because ``n`` decays by ``f²``
    alongside ``d`` decaying by ``f``, once those sums hold the break's large
    gradients a coefficient closes on the break at about
    ``alpha * sqrt(2 * (1 - f))`` a row, ``f`` the decay factor over one row's
    clock, however large the error. Just after the break, before the sums
    have grown, it moves faster, by up to ``alpha`` in one row. So
    ``D / (alpha * sqrt(2 * (1 - f)))`` estimates the rows a break that moves
    a coefficient by ``D`` takes to follow, and is not a bound. The large
    gradients just after a break increase the sums that divide every step for
    about a half-life; a larger ``alpha`` follows a break sooner and moves
    more from row to row at its steady state.

    **Rows the target is not learned from.** The model learns nothing
    about the target from some rows: a row where it is absent, a row of
    weight 0, and a row whose squared gradient would overflow. Each
    leaves the sums as the last row the target was learned from left them.
    So the fit does not move, as :func:`ewridge`'s does not, and a row of
    weight 0 leaves the clock where it was, as in every model. The next row the
    target is learned from is predicted with that fit, then ages the sums by
    the whole clock since and learns. Because ``zz`` and ``d`` age together,
    the intercept and any unpenalized slope stand across a gap rather than
    collapsing toward zero, and after a gap that empties the sums the next
    step is at most ``alpha`` a coordinate.

    **Weights and the penalties.** A row's weight is an importance weight,
    as in the learner Vowpal Wabbit: the gradient carries it, against
    penalties in absolute weight. So a heavier stream overcomes ``l1`` and
    ``l2`` sooner. On the slopes, ``l1`` and ``l2`` are a prior of fixed
    mass against evidence that grows with weight and density, which FTRL's
    regret bound rests on. So under a half-life the effective slope penalty
    is ``l1 / W`` for the weight ``W`` the half-life holds, and more rows in
    a half-life, or heavier ones, outweigh it sooner. For a penalty on the
    mean scale, invariant to both, use :func:`lasso`.

    **Units.** A slope is ``zz_i`` over ``r_i + l2``, and ``g_i`` is the
    target (a probability, under the logistic loss) times the feature, at
    the row's weight. With ``standardize = False``, ``beta`` is in the units
    of ``sqrt(n_i)``, a gradient, ``alpha`` in the coefficient's, the target
    per unit of the feature, ``l1`` in the summed gradient's, and ``l2`` in
    ``r_i``'s, the feature squared; with ``fit_intercept = False``, every
    feature scaled by ``c`` fits the same model at ``alpha / c``,
    ``beta * c``, ``l1 * c`` and ``l2 * c**2``. With ``standardize = True``
    (the default), every feature enters in units of its running spread, so
    predictions are equivariant to per-feature scaling and shifts.

    **Standardizing.** ``l1`` zeroes a slope in the units it is learned in,
    and the per-coefficient rate does not make the fit invariant to a
    feature's scale. On raw features (``standardize = False``), the scale
    decides which coefficients survive: a feature measured in thousandths
    has gradients a thousandth the size of the same feature measured in
    units, and a feature at a level ``L`` carries its coefficient error at
    ``L`` times its size. Under ``standardize = True`` (the default), the
    update of *The update* runs unchanged on ``z = [1, z_1, ...]``, the row
    standardized, and the fit stays in those coordinates, where ``l1`` and
    ``l2`` act on the slopes. ``coef`` reads it out in the features' own
    units with the moments as they stand: ``b_i = beta_i / s_i`` and the
    intercept ``beta_0 - sum_i m_i b_i``, so a slope ``l1`` zeroes is 0 in
    either. The fit is not moved to the features' own units once the moments
    settle, as :func:`sgd`'s is: FTRL's coefficients are a closed form of its
    running sums, recomputed every row, with no coefficients of their own to
    carry into those units. The trade-off is that under a finite half-life
    the moments keep moving, and a prediction moves with them though no row
    was learned (248 noise variances of out-of-sample error at R² 0.99998
    and a half-life of 50 in :func:`sgd` before its fit was held); set
    ``standardize = False`` and scale features upstream when that matters.
    Without a half-life the moments settle, and the fit is FTRL on the
    standardized features.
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
    coef_min: float | list[float] | None = None,
    coef_max: float | list[float] | None = None,
    coef_sum: float | None = None,
    standardize: bool = True,
    average: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Passive-aggressive regression, which moves the fit by the smallest step that
    brings each row within a margin of its target.

    Use it for a fit in O(k) time a row, ``k`` the number of features, with no
    learning rate to tune. A row whose prediction is within ``eps`` standard
    deviations of its target moves nothing, and any other row moves the fit
    toward it by the smallest change, capped by ``c`` under ``pa1`` and damped
    under ``pa2`` (Crammer et al. 2006). Use :func:`sgd` for other losses or a
    learning rate, and :func:`ewridge` for an exact fit on running sums.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``half_life``, ``gap_cap``, ``min_weight``, ``group`` and the
    diagnostics, are in :mod:`rheon.spec`. This model's own:

    ``mode``
        ``"pa"``, ``"pa1"`` (the default) or ``"pa2"``. Prefer the bounded
        modes when outliers are possible: plain ``"pa"`` moves the fit as far
        as it takes to satisfy a single bad row.
    ``c``
        Under ``pa1``, the cap on the step size ``tau``. It is in the
        target's units over the units of ``q``, the row's squared length:
        the features' squared units, or none under ``standardize``, where
        ``c`` is in the target's units alone. So what the cap does depends
        on the target's scale (*c and the target's units* in Notes). Under
        ``pa2``, ``c`` sets the damping ``1 / (2c)`` added to ``q``, in
        ``q``'s units and free of the target's. Default 1.0, which caps a
        step of ``pa1`` at one unit of the target per unit of ``q``. Above
        0. ``inf`` caps nothing, so either bounded mode is then ``"pa"``.
        ``"pa"`` reads no ``c`` and refuses one.
    ``eps``
        The margin, in units of ``sigma``, the target's own exponentially
        weighted (EW) standard deviation: a row whose prediction is inside it
        moves nothing. Finite and at least 0. Default 0.01: residuals under 1%
        of the target's own spread do not move the fit. On a target a fit
        predicts closely, the default margin can be many noise standard
        deviations wide (*The margin* in Notes).
    ``coef_min``, ``coef_max``, ``coef_sum``
        Constraints on the slopes, exactly as for :func:`sgd`. Default: no
        constraint. The projection follows each step, so the step does not
        meet the row's margin exactly: it is the closest feasible
        coefficient to the one that would. A truth outside the feasible set
        is never reached, so the model keeps stepping against the walls. A
        small ``c`` keeps those steps small.
    ``standardize``
        Take the step in standardized coordinates, with :func:`sgd`'s scaler,
        its rule and its warm-up. Each row is standardized against the
        running moments with the row admitted, ``z_i = (x_i - m_i) / s_i``
        (``z_i = x_i / s_i``, the root mean square, without an intercept),
        and a box or a sum is projected with its bounds carried over. Default
        ``True``. Without it, ``q`` and ``c`` are in the features' units, so
        one feature in thousands makes every step tiny and one in
        thousandths makes the cap bind on most steps. Once the scaler has
        warmed up, a change in the moments moves no prediction
        (*Standardizing* in Notes).
    ``average``
        Serve a decay-weighted Polyak-Ruppert running average of the live
        iterates instead of the latest iterate (matching scikit-learn's
        ``SGDRegressor(average=True)`` under ``half_life = inf``). Default
        ``False``.

    ``min_weight`` counts the rows the target was present on, at their
    weights, decayed, where ``weight_sum`` counts every row, so rows with a
    null target do not warm up coefficients they never moved.

    A row's weight below 1 scales ``tau``, so a half-weight row moves the
    fit half as far. In the step, a weight above 1 counts as 1, though
    ``weight_sum``, each target's weight, the scaler and ``sigma`` take the
    full weight. In a model that keeps running sums, a row of weight 2
    counts as two rows of weight 1. Here the step aims at the row's
    constraint, so a weight past 1 would overshoot. A constant weight of 2
    would make the plain ``"pa"`` step oscillate without settling. The
    coefficients do not decay, so one very heavy row would move the fit with
    no way back.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields. `docs/OUTPUTS.md#pa
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#pa>`_
    gives each field's type and when it is null:

    ``pred_<t>``, ``resid_<t>``
        Per target: the prediction, and ``y - pred`` where the target is not
        null.
    ``weight_sum``
        The weight the model has accumulated before the row and before the
        row's own decay.
    ``settled_frac``
        How far the model had come toward its steady state under decay
        before the row.
    ``withheld_reason``
        Why the row's predictions were withheld, null where they were not:
        a reason of the shared gates (:mod:`rheon.spec`), such as
        ``below_min_weight`` on the first rows under the default
        ``min_weight``.
    ``coef``
        Per target, the intercept (unless ``fit_intercept=False``) then one
        entry per feature, after the row is learned (:func:`coef_index`).

    plus the fields of the diagnostics switched on, as
    :mod:`rheon.spec` describes them.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), and ``ValueError``
    naming the problem for:

    - a ``mode`` other than ``"pa"``, ``"pa1"`` or ``"pa2"``;
    - a ``c`` not above 0, and any ``c`` beside ``mode="pa"``, which reads
      none;
    - an ``eps`` not finite or below 0;
    - ``coef_min``, ``coef_max`` and ``coef_sum``, checked as for
      :func:`sgd`.

    .. rubric:: The update

    Here ``z`` is the row's features, the intercept's 1 inside it, ``b``
    the coefficients, ``w`` the row's weight and ``p = z . b`` the
    prediction. ``sigma`` is the target's own EW standard deviation as the
    row arrives, ``loss = max(0, |y - p| - eps * sigma)`` and
    ``q = ||z||^2``:

    .. code-block:: text

        pa    tau = loss / q                 (unbounded)
        pa1   tau = min(c, loss / q)         (capped at c)
        pa2   tau = loss / (q + 1 / (2c))    (damped by c)
        b    += min(w, 1) * tau * sign(y - p) * z

    That is the step with ``standardize=False``, ``z = [1, x]``. Under
    ``standardize``, the default, ``z`` is the row standardized. Once the
    scaler has warmed up, the coefficients are held in the caller's units,
    the prediction is ``p = [1, x] . b``, and the step is mapped into the
    caller's units by the row's own means ``m_i`` and standard deviations
    ``s_i``:

    .. code-block:: text

        step  = min(w, 1) * tau * sign(y - p)
        b_i  += step * z_i / s_i
        b_0  += step - sum_i m_i * step * z_i / s_i

    .. rubric:: Example

    This code fits a plane with an intercept of 1 and slopes of 2 and -0.5,
    each step capped at 0.1, and prints the coefficients found at the last
    row:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(5)
        x0, x1 = rng.standard_normal(5_000), rng.standard_normal(5_000)
        y = 1.0 + 2.0 * x0 - 0.5 * x1 + 0.3 * rng.standard_normal(5_000)
        pl.DataFrame({"x0": x0, "x1": x1, "y": y}).write_parquet("pa.parquet")

        pa = rp.spec.pa(
            "pa", targets=["y"], features=["x0", "x1"], half_life=200.0,
            mode="pa1", c=0.1,                    # each step is capped at c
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

    - :func:`sgd`, gradient steps with a learning rate, under several
      losses, with the same scaler and constraints.
    - :func:`ewridge`, an exact fit on running sums.
    - `pa in docs/models/regression.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/models/regression.md#pa--passive-aggressive-regression>`_:
      recipes on data whose answer is known.

    .. rubric:: Notes

    **The margin's scale.** The margin, ``eps * sigma`` on each side of the
    prediction, is a tube, as :func:`sgd`'s is. ``sigma`` is the target's
    own EW standard deviation as the row arrives. It is the
    spread of ``y`` around its EW mean, over the rows with the target and a
    weight above 0, whatever the fit, each ``y`` joining after its own row
    is judged. Before the target has a ``sigma`` above 0, which takes two
    weighted rows of different values, the tube has no width and every row
    moves the fit. A tube of 0.1 in the target's own units would hold a
    target in hundredths on every row: passive forever, every prediction
    0.0 and R² -0.05, where the same target unscaled reached 0.96.

    ``sigma`` is not a scale of the residuals, such as the one
    :func:`huber`'s cut is drawn in. The fit starts from zero coefficients, so its first residuals
    are the target's whole level. On a target at 1,000 with a spread of 2
    they put the residual's standard deviation near 1,000, so a tube of
    ``eps = 0.1`` drawn in it would be about 100 wide and hold every row.
    Without decay it would never narrow: R² -52 at a half-life of 1e9.

    **c and the target's units.** ``pa1``'s ``tau`` is in the target's
    units over ``q``'s, so a cap of 1 caps every step of a target in
    thousands and none of a target in thousandths. The figures in *The
    margin* are for a target of spread about 2.
    ``pa2``'s ``c`` is added to ``q`` as ``1 / (2c)``, in ``q``'s units, so
    it is free of the target's. Under ``"pa"`` and ``"pa2"`` a target scaled
    by ``a`` fits as the unscaled one, scaled by ``a``. Under ``"pa1"`` it does
    so only while the cap does not bind.

    **The margin.** In units of the noise, on a target a fit predicts to
    R², ``sigma`` is the noise's standard deviation over ``sqrt(1 - R²)``,
    so the tube is ``eps / sqrt(1 - R²)`` noise standard deviations wide. At
    the default 0.01:

    .. list-table::
       :header-rows: 1

       * - R²
         - 0.5
         - 0.978
         - 0.9975
         - 0.9998
         - 0.99998
       * - the tube, in noise standard deviations
         - 0.014
         - 0.067
         - 0.20
         - 0.71
         - 2.2

    A tube well inside the noise damps nothing: every row outside it is
    projected onto its edge, and only a cap that binds damps then. A wider
    tube damps too, while the cap does not bind: the fit moves only on the
    rows in the noise's tails, and they keep pulling it back. But a tube
    many noise standard deviations wide holds the fit wherever it first
    lands inside it. Measured (``pa1``, one feature, a target of spread
    about 2, no decay; the out-of-sample error above the noise, in noise
    variances, median over seeds):

    .. list-table::
       :header-rows: 1

       * - R²
         - the defaults
         - ``c = 0.1``
         - ``eps = 0.1``
         - ``eps = 0.5``
       * - 0.978
         - 1.16
         - 0.34
         - 0.59
         - 0.07
       * - 0.99998
         - 0.14
         - 0.14
         - 36 (21 to 335)
         - 1,195

    At R² 0.978 the default tube, 0.067 noise standard deviations, damps
    nothing, and a cap of 1 binds on few rows of a target of spread 2: a cap
    of 0.1 or a wider tube damps more. At R² 0.99998 the default tube is 2.2
    noise standard deviations and no cap binds. A tube of 0.1 (22 of them)
    or 0.5 holds the fit wherever it first lands, from 21 to 335 noise
    variances over 20 seeds at 0.1. Over 108 streams and the three modes,
    the default had the smallest worst regret (R² from 0.5 to 0.99998, a
    level of 0 or plus or minus 1,000, a half-life of 50, 500 or none, one
    feature or five). The default was also measured against a tube drawn
    in the residuals' spread, capped by the target's spread. Without decay,
    that spread kept the large residuals of the first rows forever: under
    ``pa2`` it left a target at a level of 1,000 at R² 0.76 to 0.80.

    **On a level that moves, give a larger c or difference the target.**
    The fit starts from zero coefficients, and a ``pa1`` cap of 1 moves the
    intercept about one unit a row. On a target falling from 1,000 to -1,000
    at 0.5 a row (half-life 200, noise 0.3), the intercept stood at 51.6 at
    row 50 and 401 at row 400, and met the level near row 680. With the
    level as a feature too, the capped steps, mapped into the caller's units
    through the scaler, swung the fit far past the level instead. A drift
    that the intercept carries alone keeps a lag at any ``c``: 2.2 on
    average over rows 800 to 1,600 at ``c = 1000``. About half of it is the
    tube, ``eps * sigma``, whose ``sigma`` holds the drift (97 to 135 here).
    With ``eps = 0`` the lag was 1.1. Differencing the target and the moving
    features, ``y - y.shift(1)``, takes the level out of the fit: the level
    is then the last row's ``y`` plus the predicted change, and the change
    carries noise of 0.42 here. Measured as ``pred - y``:

    .. list-table::
       :header-rows: 1

       * - the run
         - row 800
         - row 1,600
         - every row within 3 from row
       * - the defaults, the level a feature
         - 1,402
         - -2.6
         - 2,541
       * - ``c = 10``, the level a feature
         - 0.70
         - 1.1
         - 467
       * - ``c = 1000``, the level a feature
         - -0.51
         - -0.61
         - 11
       * - the defaults, the level the intercept's alone
         - 1.3
         - 2.1
         - never: 2.7 rms over rows 800 to 1,600
       * - differenced, the level read back
         - -0.73
         - -0.05
         - 12

    **Decay.** The coefficients keep no running sums, so there is nothing in
    them for the clock to decay: each step moves the fit toward the current row
    and keeps nothing else, and older rows survive only through the coefficients
    they left behind. The clock decays ``weight_sum`` and each target's own
    weight, which ``min_weight`` reads, so ``min_weight`` means the same thing
    as in every model. It decays the scaler and ``sigma`` too. The coefficients
    have no half-life.

    **Standardizing.** Until every feature's variance is known to a relative
    standard error of 0.3, read from the rows' own terms of it as for
    :func:`sgd`, the coefficients are held in the standardized coordinates
    and read back in the caller's units through the moments as they stand.
    On the row every scale is known, the coefficients are
    converted to the caller's units once, and from then on held there, the
    step mapped into them as *The update* shows. The step still puts the
    row where the update's equations say. The row's change of prediction is
    ``step * ||z||^2``, so an uncapped step at weight 1 leaves it on the
    tube's edge, and one at weight ``w < 1`` goes that fraction of the way.
    The prediction reads no moment, so a change in the moments moves none
    of it. The alternative, a fit read through the moments as they stand,
    lets a finite half-life's own wander in the moments move every
    prediction. At a half-life of 50 and R² 0.99998 that cost 31.8 noise
    variances of out-of-sample error above the noise, where the fit without
    ``standardize`` had 0.18. Past the warm-up a box or a sum bounds the
    coefficients in the caller's units and is projected as for :func:`sgd`.
    The scaler reads each row in the stream's own unit of weight, one
    row's of the stream, and its history keeps at least that weight into
    any row, as for :func:`sgd` (*Decay and the rate* there). The step is
    divided by the row's scale, and after a long gap a history decayed to
    almost nothing read the row against a scale of one row: over rows 6 to
    100 after a gap of 30 half-lives or more the error at the 99th
    percentile over seeds was up to 6,000 times that of the same stream
    with no gap, and is now within 1.1 times of it. At weights of 1/8 on 8
    features the row, read at weight 1, was too large a share of the
    moments, and the error was 1,720 noise variances; read in the stream's
    unit it is 0.097, and at constant weights of 1 or more every prediction
    is the one at weights of 1, to the bit.
    """
    model: dict[str, Any] = {
        "type": "pa",
        "mode": mode,
        "c": c,
        "eps": eps,
        "coef_min": coef_min,
        "coef_max": coef_max,
        "coef_sum": coef_sum,
        "standardize": standardize,
        "average": True if average else None,
    }
    skipped = _SKIPPED_WHEN_ABSENT["pa"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    return _common(name, model, targets=targets, features=features, **common)
