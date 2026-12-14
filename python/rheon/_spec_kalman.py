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
    """A regression whose coefficients drift, tracked by a Kalman filter.

    Use it where a coefficient moves at a drift rate of its own, faster
    than one half-life for the whole fit can follow, or where a coefficient
    no row supports should be forgotten (``revert_half_life``). Use
    :func:`ewridge` for coefficients that hold still over a half-life, and
    :func:`rls` for an exact fit whose prior fades.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``half_life``, ``gap_cap``, ``min_weight``, ``group`` and the
    diagnostics, are in :mod:`rheon.spec`. Here ``half_life`` drives
    the standardization and the residual variance, not the coefficients'
    drift. This model's own:

    ``coef_half_life``
        How fast a coefficient may drift, as a half-life in clock units, on
        standardized features: over clock step ``d``, the information held
        about coefficient ``i`` is discounted by ``2 ** (-d / h_i)`` — that
        is, ``P`` is inflated by congruence ``F P F`` with
        ``F_ii = 2 ** (d / (2 * h_i))``, capped along each eigen-direction
        at the prior variance ``p0`` (keeping every eigenvalue already at or
        above ``p0`` fixed and capping ``lambda_m * f ** 2`` at ``p0`` so
        correlated directions continue forgetting at their half-life while
        ``P`` stays positive definite and returns to ``p0 * I`` after a long
        silence). The half-life is exact across irregular spacing, split
        gaps, and runs of null targets, matching exponentially weighted
        least squares and :func:`rls` on the same clock (*The drift* in
        Notes). A scalar, or one value per coefficient with the intercept
        first where there is one, each above 0.
        ``inf`` gives that coefficient no drift: the filter takes it as
        constant and goes on learning it from every row. Required unless
        ``q`` is
        given, and refused beside it. Under ``standardize`` the discount and
        prior cap act in standardized coordinates (per standard deviation of
        each feature). The diagnostics' statistics read
        the fit's memory as the shortest finite entry (the model's
        ``half_life`` where every entry is ``inf``), and their readiness
        waits for the longer of the longest finite entry and ``half_life``.
        The CUSUM under ``emit_breaks``
        reads the intercept's entry as the memory at which a level in the
        target is absorbed, and ``inf`` there leaves the CUSUM a plain sum.
    ``q``
        The process noise given outright, ``q_i`` per coefficient per unit
        of clock, in place of the discount form from ``coef_half_life``.
        Over clock step ``d``, a random-walk coefficient adds ``q_i * d``
        to its variance, and a reverting coefficient adds the exact
        Ornstein-Uhlenbeck step variance
        ``q_i * (1 - phi_i ** (2 * d)) / (1 - phi_i ** 2)`` with
        ``phi_i = 2 ** (-1 / kappa_i)`` (additive over any split of a gap,
        equal to ``q_i`` at ``d = 1``). One value per coefficient, the
        intercept first where there is one, each finite and at least 0.
        Exactly one of ``q`` and
        ``coef_half_life`` is given. Its units are a coefficient's squared
        per clock unit. Under ``standardize`` a slope is in the
        target's units per standard deviation of its feature, so ``q_i`` is
        in the target's squared units per clock unit. Without it, a
        slope's ``q_i`` is in the target's units over the feature's, squared,
        per clock unit. The intercept's is the target's squared
        units per clock unit either way. ``q`` is measured against
        the noise estimate, ``q_i / R_j``, which is how the estimate reaches
        the gain under ``q`` (*The noise* in Notes).
    ``obs_var``
        A fixed observation noise in place of the estimated one: the
        variance of the target about its prediction, in the target's squared
        units at a weight of 1, finite and above 0. Default none, which
        estimates it from the target's out-of-sample residuals, each squared
        over its own predictive variance (*The noise* in Notes). It scales
        ``se_coef``. Under ``coef_half_life`` the gain
        does not depend on its value, and under ``q`` it is the ``R_j`` that
        ``q`` is measured against. ``P`` is then absolute, and starts at
        ``p0 * obs_var`` on the intercept, and on each slope too where
        ``standardize=False``. Under ``standardize`` each slope's prior waits
        for its feature's scale (*The prior* in Notes).
    ``p0``
        The prior variance of each slope, in units of the noise: a ratio,
        with no units under ``standardize``. Without ``standardize`` a
        slope's prior ``p0 * R`` carries its feature's units, so ``p0`` is in
        one over the feature's squared units there. Default 1.0, a prior as
        uncertain as one observation at the stream's own weight scale, the
        exponentially weighted (EW) mean of the rows' weights. Finite and
        above 0. The default ``covariance_form`` rounds at ``p0`` times the
        doubles' unit, so from ``p0`` of about 7e7, half their digits, it
        warns at the call (:class:`rheon.RheonWarning`), naming
        ``"square_root"``, which keeps them (*The square root* in Notes).
    ``share_p``
        Keep one ``P`` for every target, where by default each target has its
        own. Targets observed on the same rows would each carry the same
        ``P``, so one update of the ``n x n`` matrix a row then serves every
        target, ``n`` the number of coefficients. Every prediction is then
        the per-target filter's, to the bit, except under ``q``, which the
        shared ``P`` measures against the targets' mean noise. Default
        ``False``, so that each target's memory follows its own rows: where
        a target is null on rows another is present on, the shared ``P``
        takes those rows too (*A shared P* in Notes).
    ``revert_half_life``
        A reversion half-life ``kappa_i`` per coefficient, in clock units,
        above 0: between observations the coefficient shrinks toward zero by
        ``2 ** (-d / kappa_i)``, so the filter forgets a coefficient no row
        has supported for a while, where a random walk would carry it
        unchanged. Default ``inf``, the random walk, which adds nothing. A
        scalar applies to every coefficient, the intercept included. A list
        gives one per coefficient, intercept first, and ``[inf, h, h]``
        leaves the intercept a random walk. Under ``standardize`` the pull is
        toward zero in the standardized coordinates: a slope toward "no
        effect", the intercept toward "the target averages zero". A
        reverting coefficient's uncertainty stays bounded across a run of
        rows that observe nothing (*Reversion* in Notes).
    ``standardize``
        Run the filter on standardized features, so ``coef_half_life`` and
        ``p0`` mean the same thing whatever the columns' scale. Default
        ``True``. Each row is standardized against the EW means ``m_i`` and
        standard deviations ``s_i`` of the rows before it,
        ``z_i = (x_i - m_i) / s_i``. Without an intercept the features are
        scaled by their root mean square and not centered, as for
        :func:`ewridge`. The reported coefficients are in the original units
        either way, and the moments' changes move no prediction
        (*Standardizing* in Notes). With ``standardize=False``, ``q`` all
        zeros, no ``revert_half_life`` and a fixed ``obs_var``, the filter is
        exactly Bayesian linear regression. For a coefficient per current standard deviation, which
        moves with the scale, z-score the column in the query before the bank
        and give it with ``standardize = False``. `Scale a feature by its
        spread
        <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/scale-a-feature-by-its-spread.md>`_
        builds the column with :func:`rheon.polars.ops.ewm_mean
        <rheon.polars.ops.ewm_mean>` and :func:`rheon.polars.ops.ewm_std
        <rheon.polars.ops.ewm_std>`.
    ``covariance_form``
        How the filter holds ``P``. ``"covariance"``, the default, holds
        ``P`` and updates it as ``P_j <- P_j - g z' P_j``, which subtracts two
        numbers of ``P``'s size to leave one of the posterior's, so it
        rounds at ``u * p0``, ``u`` the unit roundoff. ``"square_root"``
        holds a triangular ``C`` with ``P = C C'`` and updates ``C``, which
        rounds at ``u * sqrt(p0)`` (*The square root* in Notes). Use it for
        a vague prior, ``p0`` of about 1e8 or more. It costs time on every
        row: 1.14 to 1.72 times the covariance form's with no drift, and
        2.4 to 16 times under ``coef_half_life`` or ``q``, at 5 to 50
        coefficients on arm64, since each row's drift then updates the
        factor once per coefficient. At ``p0 = 1`` the two agree to about
        1e-9 of a prediction.
    ``forecast_spans``
        The forecasts to report, each a span of the clock ``Δ`` past the
        row read: a number of clock units (rows without a clock), or a
        duration such as ``"30d"`` on a temporal clock. Each is the
        prediction a row of this row's features would get at the row's
        clock plus ``Δ``, with no row between, as the filter would make it:
        its mean, its integral over the span and its variance. At ``Δ = 0``
        the mean is ``pred_<t>`` itself. The features are held at the row's:
        the forecast is the regression's at them. Under the default random
        walk the mean does not move with ``Δ``, and the variance grows by
        the drift the span adds; ``revert_half_life`` moves the mean too. A
        list labels each horizon's fields ``h<Δ>`` for a number and by the
        duration as written; a dict names them. They are spans of the clock,
        never counts of rows: the filter's drift and reversion are per clock
        unit. At most 64, each finite and 0 or more; a name must not begin
        with ``"sum"``. Default none.
    ``smooth_lag``
        A fixed-lag smoother of ``L`` observations, an integer of at least 1:
        on the row that completes ``L`` observations of a target after an
        earlier one, the coefficients at that earlier observation estimated
        from every row up to this one, which the filter's ``coef`` could only
        estimate from the rows up to it (*The smoother* in Notes). Default
        none, no smoother. An observation is a row on which the target is
        present at a weight above 0, so a row of weight 0 or a null target
        counts in no lag. The smoothed value is never fed back: every
        prediction is the filter's, to the bit. Under ``embargo`` or a formula
        target, one arriving row can release zero, one or many held rows, so
        the smoothed fields become parallel lists (one element per emitting
        release in release order, null when zero releases emitted). Refused
        under ``covariance_form="square_root"``.
    ``smooth_span``
        The fixed-lag smoother on the clock, a span ``D`` of the clock (a
        number of clock units, or a duration on a temporal clock) in place
        of ``smooth_lag``. Each observation ``n``, at clock ``p(n)``, gets
        the coefficients at ``n`` given every row learned before the clock
        reached ``p(n) + D``: the same whole-prefix smoother, stopped at that
        time rather than ``L`` observations on. The value is written once,
        on the first row of weight above 0 whose clock is at least ``D``
        past ``p(n)`` (the difference checked exactly), and is read before
        that row is predicted, so it never holds that row's target and the
        row that carries it does not change it. A row may close no
        observation's span or many, so each target ``<t>`` gets its own list
        fields ``smoothed_coef_<t>``, ``smoothed_se_coef_<t>`` and
        ``smoothed_for_<t>`` on every row: one inner list of that target's
        ``k`` coefficients per closed span in the order they closed, null where
        none closed. A reset (``session_gap="reset"``, a step-back reset or a
        drift reset) closes every observation still open before starting over
        and writes them out without discarding them. ``D`` counts the clock the
        model ages by, not the clock column's: each step counts at most
        ``gap_cap``, and a session change counts ``session_gap``. A gap past
        ``gap_cap`` does not close the open
        observations, so the value of an observation before such a gap is
        written ``D`` of the model's clock later, at a stamp that may be much
        more than ``D`` past ``p(n)`` on the column: with a gap of 1,000 on a
        unit clock after clock 49, ``gap_cap = 10`` and ``smooth_span = 50``,
        the value of clock 49 is written on the 41st row past the gap, at clock
        1,089. On a row clock ``smooth_span = D`` gives the values of
        ``smooth_lag = D - 1``, each one row later, where every row of weight
        above 0 has its target: ``smooth_lag`` counts observations and the
        row clock counts rows, so beside null targets the two differ. Under ``embargo = E`` a
        value holds the rows known before ``p(n) + D``, so ``D`` must be
        longer than ``E``; ``label_clock`` and formula targets are refused.
        The ring holds the observations of the last ``D``, a number the data
        decides, so it is checked as rows go in against ``max_state_bytes``:
        a warning past half of it, and the call refused past it. One
        observation of one target, standardized, takes 345 bytes at 3
        coefficients, 1,649 at 11 (2,243 with ``emit_smoothed_se``) and
        25,449 at 51, its stamp included, so the default cap holds 759, 158
        (116) and 10 observations in a span, and a cap of 64 MiB about 194,500,
        40,700 (29,900) and 2,640.
        Refused under ``covariance_form="square_root"``.
    ``emit_smoothed_se``
        The smoothed coefficients' standard errors beside them, in
        ``smoothed_se_coef`` (or ``smoothed_se_coef_<t>`` under
        ``smooth_span``). Default ``False``. Only with ``smooth_lag`` or
        ``smooth_span``.
    ``max_state_bytes``
        The bytes a group's smoothers may hold in a state file, for every
        target and every ``half_life`` of a grid: default 262144 (256 KB), at
        most the bank's ``max_total_bytes``. The ring holds ``L`` slots of
        ``k ** 2`` numbers and more a covariance, ``k`` the coefficients, so
        its size is known from the settings, and a spec past the cap is refused
        before a row is read, naming the bytes. One target with 21 coefficients
        and ``L = 100`` takes about 600 KB with the standard errors. Only with
        ``smooth_lag`` or ``smooth_span``; under ``smooth_span`` the ring's
        size is not known from the settings, and is checked against it as the
        rows go in (``smooth_span``).
    ``family``
        The observation distribution: ``"gaussian"`` (the default),
        ``"poisson"`` (counts, ``y >= 0``), ``"binomial"`` (proportions or
        0/1 outcomes, ``0 <= y <= 1``), ``"gamma"`` (positive amounts,
        ``y > 0``), or ``"tweedie"`` (power variance ``mu ** p``, with
        ``var_power``). Non-Gaussian families require ``filter="ekf"`` or
        ``filter="ukf"`` and an explicit ``q``; ``coef_half_life``,
        ``obs_var``, ``share_p`` and ``forecast_spans`` are refused there.
        Target values outside the family's support are refused with the row
        named.
    ``link``
        How the observation mean ``mu`` is read from the linear index
        ``eta = z' b``: ``"identity"`` (``mu = eta``), ``"log"``
        (``mu = exp(eta)``), ``"logit"`` (``mu = 1 / (1 + exp(-eta))``),
        ``"inverse"`` (``mu = 1 / eta``, Gamma only, requires ``eta > 0``)
        or ``"power"`` (``mu = eta ** (1 / (1 - p))``, Tweedie only,
        requires ``eta > 0``). Default is the family's own: ``"identity"``
        for Gaussian, ``"logit"`` for binomial, and ``"log"`` for Poisson,
        Gamma and Tweedie. Gaussian accepts ``"identity"``, ``"log"`` or
        ``"logit"``; ``"log"`` and ``"logit"`` with Gaussian require a fixed
        ``obs_var`` and ``filter="ekf"`` or ``filter="ukf"``. Under
        ``"inverse"`` and ``"power"``, ``fit_intercept=True`` is required,
        and a row where the prior's ``eta <= 0`` withholds its prediction
        (``withheld_reason`` ``"not_identified"``) and still teaches the
        filter.
    ``var_power``
        The Tweedie family's variance power ``p``, finite, above 1 and not 2.
        Default 1.5 when ``family="tweedie"``. Refused for other families.
    ``dispersion``
        The fixed observation dispersion ``phi > 0`` for non-Gaussian
        families, so ``Var(y | mu) = phi * V(mu) / w``. Default 1.0. Refused
        under ``family="gaussian"`` (use ``obs_var`` instead).
    ``filter``
        The filtering recursion: ``"linear"`` (the default, exact Kalman
        filter for ``family="gaussian"`` with ``link="identity"``),
        ``"ekf"`` (extended Kalman filter using the closed-form link
        Jacobian at the clipped prior mean, ``O(k ** 2)`` per row), or
        ``"ukf"`` (unscented Kalman filter using sigma points). Both are
        refused with ``family="gaussian"`` and ``link="identity"``: that
        observation is linear in the coefficients, so ``"linear"`` is exact
        there and needs no linearization.
        Refused under ``covariance_form="square_root"``.
    ``ukf_rule``
        The sigma-point quadrature rule for ``filter="ukf"``:
        ``"scalar_index"`` (the default) or ``"merwe"``. Refused when
        ``filter != "ukf"``.

        ``"scalar_index"`` applies the 3-point Gauss-Hermite rule
        (``0, +-sqrt(3) * s``, weights ``2/3, 1/6, 1/6``) directly along the
        scalar linear index ``eta ~ N(z' b⁻, z' P⁻ z)`` in ``O(k ** 2)``
        time with 3 link calls per row. ``"merwe"`` draws the full
        ``2k + 1`` Wan and van der Merwe scaled sigma points via Cholesky in
        ``O(k ** 3)`` time with ``2k + 1`` link calls per row. Measured
        against the exact filtering posterior (a ``k = 2`` grid filter across
        9 Poisson, binomial and Gamma streams, a 50,000-particle filter at
        ``k = 5``, and statsmodels' static MAP at ``k = 2, 5, 20``),
        ``"scalar_index"`` is closer on 8 of 9 grid settings (up to 2.4x
        closer on binomial), 7 of 9 static MAP settings and the ``k = 5``
        Poisson particle filter; it is also invariant to feature ordering
        (maximum prediction shift ``1.7e-15`` when reversing 20 features,
        against ``7.6%`` for Poisson, ``4.9%`` for Gamma and ``1.8%`` for
        binomial under ``"merwe"``).
    ``ukf_alpha``, ``ukf_beta``, ``ukf_kappa``
        Sigma-point parameters for ``filter="ukf"`` with ``ukf_rule="merwe"``
        (refused otherwise). Defaults ``ukf_alpha=1.0``, ``ukf_beta=2.0``,
        ``ukf_kappa=0.0`` (``ukf_alpha > 0``, all finite, and
        ``k + ukf_kappa > 0``). ``ukf_beta = 2`` is Wan and van der Merwe's
        Gaussian optimum. ``ukf_alpha = 1`` is used instead of their small
        ``1e-3`` because at ``ukf_alpha = 1e-3`` the center weight
        ``1 - 1 / ukf_alpha ** 2`` is roughly ``-1e6`` at every ``k``, costing
        about six digits to cancellation and collapsing the sigma points onto
        the mean; at ``ukf_alpha = 1, ukf_kappa = 0`` the center weight is 0
        with no negative weights. A negative weight lets the quadrature give
        what no distribution has, and each row where it does reads the
        extended filter instead, as a failed Cholesky does: a mean outside
        the link's range (a probability of -17 at ``ukf_alpha = 0.1``) or a
        negative expected variance gives the EKF's prediction, variance and
        step; an update whose posterior covariance ``P - C C' / s`` would not
        be positive definite takes the iterated step and reads the EKF's
        predictive variance. That cannot happen while ``ukf_kappa >= 0`` and
        ``ukf_beta >= 0``, since ``s`` then exceeds ``C' P^-1 C`` by at least
        ``ukf_beta * (mu_0 - zeta_bar) ** 2``, so a new bank refuses
        ``ukf_beta < 0`` (a state saved with one still loads).
    ``ukf_noise``
        How ``filter="ukf"`` forms the observation variance ``R``:
        ``"expected"`` (the default, the sigma-point expectation
        ``phi * sum(Wm_i * V(zeta_i)) / w``) or ``"plugin"``
        (``phi * V(g^-1(eta)) / w`` at the prior mean, as in the EKF).
        Refused when ``filter != "ukf"``.
    ``coef_prior``
        Prior coefficient mean, shaped ``(n_targets, k_total)`` in the
        original feature units (intercept first when ``fit_intercept=True``),
        every entry finite. Default none, which starts the slopes at 0.
        Applies to both linear and nonlinear (``filter="ekf"`` / ``"ukf"``)
        filters. The prior is the function ``c_0 + sum_i c_i x_i`` in the
        caller's units, and no change of coordinates moves it: under
        ``standardize=True`` a slope's prior acts on the raw feature until
        that feature's scale first becomes usable, and is then carried into
        the standardized coordinates with the intercept taking ``c_i m_i``
        at the feature's mean ``m_i``, so the prior's prediction does not
        move. Where the intercept's prior is diffuse (``fit_intercept=True``
        on the linear filter with no ``obs_var``, and on every nonlinear
        filter), the intercept entry is not read because the target's first
        observation sets the level directly. Note that
        ``revert_half_life`` continues to pull coefficients toward 0, not
        toward ``coef_prior``.
    ``emit_loglik``
        Emit ``loglik_<t>``: each target's out-of-sample one-step-ahead
        Gaussian innovation log-likelihood
        ``-0.5 * (ln(2 * pi) + ln(S) + nu ** 2 / S)`` computed strictly
        before the row's update, with innovation ``nu = y - z' b⁻`` and
        innovation variance ``S = z' P⁻ z + R / w``. Default ``False``.
        Linear Gaussian filter only (refused under ``filter="ekf"``,
        ``filter="ukf"``, or any non-Gaussian family / non-identity link).
    ``emit_mahal``
        Emit ``mahal_<t>``: each target's out-of-sample innovation
        Mahalanobis distance ``|nu| / sqrt(S)`` (the unsigned distance in
        standard deviations, not its square), computed from the same
        pre-update ``nu`` and ``S`` as ``emit_loglik``. Default ``False``.
        Linear Gaussian filter only (refused under ``filter="ekf"``,
        ``filter="ukf"``, or any non-Gaussian family / non-identity link).

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields. `docs/OUTPUTS.md#kalman
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#kalman>`_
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
        Why the row's predictions were withheld, null where they were not.
        It reads a reason of the shared gates (:mod:`rheon.spec`),
        such as ``below_min_weight`` on the first rows under the default
        ``min_weight``. It reads ``below_warm_rows`` while no coefficient of
        the target has its prior set yet (*The prior* in Notes), as without
        an intercept before a feature's scale is usable. A target's first row
        has no prediction, since the model has learned nothing to predict
        from: with ``min_weight=0``, ``pred_<t>``
        and ``withheld_reason`` both read null there.
    ``forecast_<h>_<t>``, ``forecast_sum_<h>_<t>``, ``forecast_var_<h>_<t>``
        Per target and horizon: the prediction ``Δ`` past the row at the
        row's features, ``z' T(Δ) b``, its integral over the span, and its
        variance, from ``T(Δ) P T(Δ)'`` and the drift of the clock since the
        target's last observation plus ``Δ``, scaled as ``pred_<t>``'s noise
        is (*The update*). Null where ``pred_<t>`` is, and the variance
        before there is a noise.
    ``coef``
        Per target, the intercept (unless ``fit_intercept=False``) then one
        entry per feature, in the original units, after the row is learned (:func:`coef_index`).
    ``loglik_<t>``
        Under ``emit_loglik``: each target's out-of-sample Gaussian
        innovation log-likelihood before the row's update. Null while
        withheld, on a zero-weight row, when the target is null (or a
        formula target), on a diffuse intercept's first observation, while
        ``P`` is unsized, or before the target has a positive pre-row noise
        variance (when ``obs_var`` is not set).
    ``mahal_<t>``
        Under ``emit_mahal``: each target's out-of-sample innovation
        Mahalanobis distance ``|nu| / sqrt(S)`` before the row's update.
        Null wherever ``loglik_<t>`` is.

    With ``smooth_lag``, on the rows that complete a lag (null on every other
    row):

    ``smoothed_coef``
        The smoothed coefficients, laid out like ``coef``, in the original
        units; null in a target's place where this row completed no lag of
        it, where the filter's ``min_weight`` gate withheld the described
        row's prediction, and for a coefficient the filter had not yet
        sized at the described row. Under ``embargo`` or a formula target,
        this field has type ``List(List(Float64))`` with one inner list per
        emitting release on that row in release order, and null when zero
        releases emitted.
    ``smoothed_se_coef``
        Under ``emit_smoothed_se``, their standard errors, laid out the same
        way (``List(List(Float64))`` under ``embargo`` or a formula target).
    ``smoothed_for_<t>``
        The clock of the row the target's smoothed value describes, in the
        clock column's own type, or its row index in the group with no clock
        column; null where the row completed no lag of the target. Under
        ``embargo`` or a formula target, this field has type ``List(<clock>)``
        parallel to ``smoothed_coef`` (null on rows with zero emitting
        releases, with inner null where an emitting release completed no lag
        of ``<t>``).

    With ``smooth_span``, each target ``<t>`` gets its own parallel list
    fields on every row (null where no span of ``<t>`` closed on that row):

    ``smoothed_coef_<t>``
        ``List(List(Float64))``: one inner list of ``<t>``'s ``k`` smoothed
        coefficients per span closed on this row, in closing order (null
        entries where withheld or unsized; no padding for other targets).
    ``smoothed_se_coef_<t>``
        Under ``emit_smoothed_se``, ``List(List(Float64))``: their standard
        errors, laid out the same way.
    ``smoothed_for_<t>``
        ``List(<clock>)`` parallel to ``smoothed_coef_<t>``, holding the clock
        of each closed observation of ``<t>``.

    The last ``L`` observations of each target, whose lags no row has yet
    completed, are read from the state with
    :meth:`rheon.polars.ModelBank.smoothed_tail`.

    plus the fields of the diagnostics switched on, as
    :mod:`rheon.spec` describes them. ``se_coef`` and
    ``error_inflation`` read the filter's own covariance, and are exact only
    under the model (*Standard errors* in Notes).

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), and ``ValueError``
    naming the problem for:

    - neither or both of ``coef_half_life`` and ``q``;
    - a ``coef_half_life`` or ``revert_half_life`` whose list is neither one
      value nor one per coefficient, or with a value not above 0;
    - a ``q`` whose list is not one value per coefficient, or with a value
      below 0 or not finite;
    - an ``obs_var`` or ``p0`` not finite or not above 0;
    - a ``coef_prior`` whose shape is not ``(n_targets, k_total)`` or with
      a value that is not finite;
    - ``emit_loglik`` or ``emit_mahal`` on a nonlinear filter
      (``filter != "linear"``, ``family != "gaussian"``, or
      ``link != "identity"``);
    - ``emit_robust_se``: the filter's covariance is its own posterior,
      which ``emit_se_coef`` reports;
    - a ``smooth_lag`` of 0, a ``smooth_span`` not positive or finite,
      both ``smooth_lag`` and ``smooth_span``, ``smooth_span`` no longer than
      ``embargo`` or under ``label_clock`` or a formula target,
      ``emit_smoothed_se`` or ``max_state_bytes`` without ``smooth_lag`` or
      ``smooth_span``, ``smooth_lag`` or ``smooth_span`` under
      ``covariance_form="square_root"``, a ``max_state_bytes`` not above 0, and
      a smoother whose bytes pass ``max_state_bytes``;
    - an unsupported ``(family, link)`` pair, ``filter="linear"`` on a
      nonlinear observation, ``coef_half_life``, ``share_p`` or
      ``forecast_spans`` on a nonlinear observation, missing ``obs_var`` on
      Gaussian with a log or logit link, ``obs_var`` on a non-Gaussian
      family, ``dispersion`` on Gaussian or not above 0, ``var_power`` off
      Tweedie or not above 1 or equal to 2, ``fit_intercept=False`` on an
      inverse or power link, ``covariance_form="square_root"`` with
      ``filter != "linear"``, UKF options with ``filter != "ukf"``, or
      ``ukf_alpha`` / ``ukf_beta`` / ``ukf_kappa`` without ``ukf_rule="merwe"``.

    .. rubric:: The update

    Per target ``j``, per row, ``d`` is the row's clock step, the clock's
    step since the last row the model did not skip, capped at ``gap_cap``
    (or ``session_gap`` at a session change). ``w`` is the row's weight,
    ``z`` its standardized features with the intercept in front, ``y_j`` the
    target, ``b_j`` the coefficients and ``kappa_i`` the
    ``revert_half_life``:

    .. code-block:: text

        b_j <- Phi b_j                     Phi = diag(2 ** (-d / kappa_i)), every row
        P_j <- F P_j F                     F_ii = min(2 ** (d / (2 h_i)), sqrt(cap / P_ii))
                                           under coef_half_life, every row
        P_j <- Phi P_j Phi + Q * ou(d)     ou_i(d) = d or (1 - phi_i ** (2 d)) / (1 - phi_i ** 2)
                                           under explicit q, every row
        v    = z' P_j z + 1 / w            the innovation's variance
        g    = P_j z / v                   the gain
        b_j <- b_j + g (y_j - z' b_j)
        P_j <- P_j - g z' P_j

    ``P_j`` is the coefficients' covariance in units of the observation
    noise ``R_j``, so the covariance itself is ``R_j * P_j``. Under
    ``coef_half_life``, ``F`` discounts each sized coefficient's information
    by ``2 ** (-d / h_i)`` (taking ``Phi_ii`` on pinned slots where
    ``h_i = inf``) and caps its variance at ``cap = p0 / w_bar`` (leaving
    slots already at or above ``cap`` at factor 1), with ``w_bar`` the EW
    mean weight of the clock instants the target was observed at, the rows
    of one instant summed (1 without a weight column and with one row an
    instant), so weight ``k`` is the row repeated ``k`` times at one
    instant. Under ``q``, ``Q_i = q_i / R_j`` per clock unit (``q_i`` when
    ``obs_var`` is fixed), and on a reverting slot ``phi_i = 2 ** (-1 / kappa_i)``
    so ``ou_i(d) = (1 - phi_i ** (2 d)) / (1 - phi_i ** 2)`` (the exact
    Ornstein-Uhlenbeck discretization, equal to 1 at ``d = 1`` and
    approaching ``d`` as ``kappa_i -> inf``). ``R_j`` is the noise of a
    row of weight 1, the EW mean of ``(y_j - z' b_j) ** 2 / v`` over the
    rows the target was predicted on, or ``obs_var``. Under ``obs_var`` the
    filter runs on the covariance itself: ``P_j`` and ``cap`` are ``R_j``
    times the above, and ``v`` is ``z' P_j z + R_j / w``.

    Under ``filter="ekf"`` or ``filter="ukf"`` the transition is the same
    linear step above, with ``P`` held on the absolute ``eta`` scale (prior
    ``p0`` on each slope) and explicit ``q``. The intercept's prior is
    diffuse: a target's first observation ``y`` starts the level at
    ``eta = g(mu_0)``, ``mu_0 = y`` where it lies inside the link's domain,
    and for a count of 0 or an outcome of 0 or 1 the Jeffreys posterior mean
    given it, ``1 / (2 w)`` or ``(w y + 1/2) / (w + 1)``, with the variance
    ``phi * V(mu_0) / (w * m ** 2)`` of that reading. The row reads ``b``
    only through ``eta = z' b``, so its posterior mode lies along ``P⁻ z``.
    The EKF solves that scalar problem by Newton's method on the row's own
    curvature (Fisher scoring where it is not positive) to the index's
    rounding, with a line search that never leaves the link's domain (the
    iterated EKF), with ``m = d mu / d eta``, ``R = phi * V(mu) / w`` and
    ``d`` the unit deviance:

    .. code-block:: text

        v = z' P⁻ z
        delta = argmin  delta ** 2 / (2 v) + w * d(y, g^-1(eta + delta)) / (2 phi)
        s = m ** 2 * v + R,  K = (m / s) * (P⁻ z)       at the mode
        b <- b⁻ + (delta / v) * (P⁻ z)
        P <- P⁻ - s * K K'

    Its first step is the single linearized step, which from a start of 0
    put the first prediction on counts of mean 50 at 4.4e10 and left the
    inverse link at ``eta <= 0`` for good. The UKF propagates sigma points
    through ``g^-1(clip(.))`` to form the predicted mean ``zeta_bar``,
    innovation variance ``s``, and cross-covariance ``C``, then updates
    ``b <- b⁻ + K * (y - zeta_bar)`` and ``P <- P⁻ - s * K K'`` with
    ``K = C / s``. If Cholesky fails on ``P⁻``, a sigma point crosses
    ``eta <= 0`` under the inverse or power link, or the posterior's index
    has no mean or is less likely under the row than the prior's, that row
    takes the EKF's iterated step on the same state without adding jitter.

    With ``smooth_lag = L``, on the row of observation ``t`` of a target,
    after its update, the Rauch-Tung-Striebel recursion runs back over the
    ``L`` observations before it. With ``b_n``, ``P_n`` the filtered pair
    after observation ``n``, ``b⁻``, ``P⁻`` the prior observation ``n + 1``'s
    update starts from, and ``F`` the map the filter applies to the
    coefficients between the two (each row's ``Phi``, and each change of the
    standardizer's coordinates):

    .. code-block:: text

        G_n = P_n F' (P⁻_{n+1})^-1
        m   <- b_n + G_n (m - b⁻_{n+1})          from m = b_t
        V   <- P_n + G_n (V - P⁻_{n+1}) G_n'     from V = P_t
        smoothed_coef  = m at n = t - L, in the original units
        smoothed_se    = sqrt(diag(V)) * sqrt(R_j), likewise

    .. rubric:: Example

    This code fits a slope that steps from 1 to 3 at row 2,000, and prints
    the slope the filter found just before the step, 10 rows after it and
    100 rows after it:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        x = rng.standard_normal(4_000)
        slope = np.where(np.arange(4_000) < 2_000, 1.0, 3.0)  # the true slope
        y = slope * x + 0.2 * rng.standard_normal(4_000)
        pl.DataFrame({"x": x, "y": y}).write_parquet("step.parquet")

        k = rp.spec.kalman(
            "k", targets=["y"], features=["x"], half_life=200.0,
            coef_half_life=20.0,                  # how fast a coefficient may drift, in rows
            coef_every=0,                         # write coef on every row
        )
        out = pl.scan_parquet("step.parquet").rheon.fit_predict([k]).collect()
        coef = out["k"].struct.field("coef")
        for row in (1_999, 2_010, 2_100):
            print(f"row {row}: true slope {slope[row]:.0f}, found {coef[row][1]:.2f}")

    .. code-block:: text

        row 1999: true slope 1, found 0.96
        row 2010: true slope 3, found 1.52
        row 2100: true slope 3, found 2.95

    .. rubric:: See also

    - :func:`ewridge`, for coefficients that hold still over a half-life.
    - :func:`rls`, the fit this filter gives with no drift, a fixed noise,
      ``standardize=False``, no ``revert_half_life`` and ``half_life=inf``,
      at ``delta = 1 / p0``.
    - :meth:`rheon.polars.ModelBank.predict`, which moves the coefficients
      by ``Phi`` over the clock since the last learned row.

    .. rubric:: Notes

    **The noise.** ``R_j`` is per target, and its weight ages on every row
    the filter sees, a row with no prediction included. It learns from the
    filter's own prediction on every row the filter predicts, whether or not
    ``min_weight`` lets that prediction out. ``min_weight`` withholds the
    output alone, so the fit, the variance and a ``q`` read against it are
    the same at any ``min_weight``. A row with no prediction, before the
    filter has sized the target's coefficients, still moves them and adds
    to the target's weight. Only the residual variance learns nothing from
    it. A row whose target is null ages the target's weight and learns
    nothing for it. A row of weight 0 counts in no clock: it ages nothing
    and adds no process noise, and the next row decays as if it were not
    there.

    A weight is a precision: a row of weight ``w`` has the noise
    ``R_j / w``, as the gain reads it. The estimate of ``R_j`` is the EW
    mean of each row's squared innovation over its own predictive variance
    ``v`` in units of the noise, a row counting once, so the prediction's
    variance ``R_j * v`` is calibrated whatever the row's leverage and
    weight. The EW variance of the residuals that a state saved before this
    estimate keeps read the noise too large by the mean leverage, 1.85
    times at 20 coefficients and ``coef_half_life=20``, and under a weight
    column read the noise of a row at the mean weight where the gain read a
    precision, which put the mean squared ``mahal`` at 50.7 for weights of 1
    or 100. The drift and the prior are measured at the stream's own weight
    scale, so multiplying a weight column by a constant moves no
    prediction: at a weight of 1 throughout, a step in the truth is half
    learned in 51 rows at ``coef_half_life=50``, and at 100 throughout in 51
    too, where read against a weight of 1 it took 6. A row's
    ``error_inflation``, and the gate ``max_error_inflation`` reads, take
    the noise of that row at its own weight; a row of weight 0 and the
    forecasts' variances take the noise of a row at the mean row weight. So
    several rows at one clock instant each read one row's noise: with 100
    unit-weight rows at one instant, a row at ``x = 3`` reads an
    ``error_inflation`` of 1.05, where read against the instant's summed
    weight it read 3.35 and was withheld at ``max_error_inflation=2``.

    Under ``coef_half_life`` the noise is a scale, not a weight: the gain
    never reads the noise estimate. The model's noise is one constant per
    target. The prior (``p0`` times it) and the multiplicative discount
    factor leave the ratio ``P_j / R_j`` independent of ``R_j``, so it
    cancels from the gain. The estimate scales only ``se_coef``: ``error_inflation``
    and its gate read ``P`` in units of the noise, and wait only until the
    target has a residual variance. Under ``q`` the estimate
    reaches the gain only through ``q_i / R_j``. A filter with the estimate
    inside the gain weighs each row by the inverse of the noise as it stood
    before the row, so a burst of large residuals inflates it and the rows
    after count for less than the burst did. In a run of that filter with
    no drift, a fifth of the first 500 rows 50 too high held the slopes at
    ``[-25.5, 33.6]``, where least squares on the same rows gives
    ``[4.1, -1.4]``. The residual variance starts at the target's first
    prediction. Under ``q``, before a target's first residual the row's own
    squared innovation stands in for the noise, and a row whose innovation
    is exactly 0 adds no drift. Scaling a target by ``c`` scales its
    predictions by ``c``, at any ``p0``, when ``obs_var`` and ``q``, where
    given, are scaled by ``c ** 2``.

    **States saved with the estimate in the gain.** A state saved by a
    release that put the noise estimate inside the gain goes on as it was
    fitted, with the estimate in the gain.

    **The drift.** Ageing depends on the clock step ``d`` alone and runs on
    every row — observed rows, null-target rows, and zero-weight rows alike
    — so a gap split into smaller steps gives the exact same state as the
    gap whole, and a run of null targets ages ``P`` identically to a clock
    gap of the same length. Under ``coef_half_life = h`` the discount step
    ``P <- F P F`` multiplies the information held about coefficient ``i``
    by ``2 ** (-d / h_i)`` across any spacing ``d`` and caps variance at
    ``p0`` so a long silence stops at the prior instead of growing
    unboundedly. With a scalar ``coef_half_life = h``, ``standardize=False``
    and a wide prior ``p0``, the filter matches exponentially weighted least
    squares (and :func:`rls` at ``half_life = h``) to rounding on arbitrary
    irregular clocks. Under explicit ``q``, ``q_i * d`` (or its exact
    Ornstein-Uhlenbeck form when reverting) is likewise additive over any
    split of a gap.

    **Correlated features.** Because multiplicative discounting acts
    direction by direction — uniformly below the ``p0`` cap, and capping
    individual eigen-directions rather than coordinate diagonals once the
    cap binds — well-observed combinations of strongly correlated features
    continue forgetting at ``coef_half_life = h`` (matching :func:`rls`)
    while poorly observed combinations stay bounded at ``p0``. After a long
    silence every finite-half-life direction returns to ``p0`` with zero
    stale correlations. When different slots have different half-lives or
    explicit ``q`` is used, directions forget at rates set by their
    per-slot speeds. Under ``coef_half_life`` the gain reads no noise
    estimate, so a step in the truth is learned at that memory however much
    it inflates the residual variance.

    **The prior.** Without ``obs_var`` the intercept's prior is diffuse. The
    first row that observes the target fills the intercept with its whole
    innovation, ``b_0 = y - z' b``, at a variance of ``z' P z + 1 / w``.
    That is the limit of a prior that knows nothing of the level. So a level
    in the target moves every prediction by the level, to the rounding of a
    number of its size, from the first. It needs neither ``p0`` nor a noise:
    with no process noise the filter is least squares with the ridge
    ``1 / p0`` on each slope and none on the intercept, the noise's estimate
    playing no part. Unstandardized, each slope's prior is ``p0`` from the
    start. Standardized, it is ``p0`` from the first row that observes the
    target on which its feature's scale is usable, and until then the slope
    is 0 and takes no correction. While no coefficient is sized the target
    is not predicted, and with an intercept every row after the first has
    one sized. With ``obs_var`` given, unstandardized and with no process
    noise, the filter is the ridge regression with penalty ``1 / p0``. A
    covariance whose diagonal goes below 0 is sized again at ``p0``.

    **The smoother.** The step back from ``n + 1`` to ``n`` reads only
    observation ``n``'s filtered pair and the smoothed pair at ``n + 1``, so
    ``L`` steps from ``t`` are the smoother of every row up to ``t``, read at
    ``t - L``, exactly. Measured against the same recursion written from the
    filter's own pairs with gains by an independent solve, within ``2.3e-15``
    on a random walk and ``1.6e-13`` under ``share_p``. A larger ``L`` brings
    the value closer to the smoother of the whole stream, at the cost of the
    delay: the remaining revision shrinks with the product of the ``L``
    gains, a memory of about ``sqrt(R / (q x ** 2))`` observations on one
    feature. Each observation keeps its gain ``G_n``, computed once with the
    next observation's prior by a Cholesky factorization of ``P⁻`` on its
    sized coefficients, and the pass runs on the rows that emit. Where the
    filter does not continue itself, the step back does not cross: a
    covariance sized again, a change of coordinates the standardizer
    refused, or a ``P⁻`` whose factorization fails. The observation before
    such a break keeps its filtered value, and the ones before it are
    smoothed with the rows up to it. A session change or a capped gap is no
    break: the filter continues through both. The value is written on the
    line of the row that completed the lag, named for the row it describes,
    and never on the described row's own line: used as a target for that
    row, it needs an ``embargo`` on a downstream spec at least the lag's
    span.

    **The smoother's cost.** With ``k`` coefficients, a row that observes the
    target costs ``O(k ** 3)`` for its gain (the Cholesky factorization of
    ``P⁻`` and two triangular solves for each of ``k`` rows), and a row that
    emits ``O(L k ** 2)`` a target for the means, or ``O(L k ** 3)`` with
    ``emit_smoothed_se``. With no ``smooth_lag`` the filter does none of it.
    Measured on an x86-64 machine with rustc 1.97 by ``cargo run --release
    -p rheon-bench --example smooth_bench``, the median of 7 blocks of
    20,000 rows after 2,000 rows of warm-up, one target, a lag of 10, at a
    load of about 2, over two runs: at 6 coefficients 0.21 µs a row for the
    filter alone, 1.07 to 1.20 with the smoothed means and 2.7 to 3.0 with
    their standard errors; at 21 coefficients 0.69, 11.3 to 11.6 and 50.7 to
    51.2.

    **The square root.** Under ``covariance_form="square_root"`` the filter
    holds ``C``, upper triangular with ``P_j = C C'``. A row with ``f = C'
    z``, ``a_0 = 1 / w`` (``R_j / w`` under ``obs_var``) and ``a_j =
    a_(j-1) + f_j ** 2`` updates each
    column ``C_j`` of ``C`` in turn (Carlson 1973), to the factor of the
    posterior, with nothing subtracted at ``P``'s size:

    .. code-block:: text

        C_j <- sqrt(a_(j-1) / a_j) C_j - f_j / sqrt(a_(j-1) a_j) * sum_(i<j) C_i f_i

    The drift, a slope's prior and the reversion each update ``C`` by plane
    rotations. Against the posterior solved directly, on 300 rows of three
    features with unlike means and scales, unstandardized and with no
    drift: at ``p0 = 1e12`` the covariance form was 6.7e-5 off in a
    coefficient and the square root 1.0e-13; at 1e15, 1.3e-2 against
    9.6e-14. Through the bank, the square root's predictions at ``p0`` of
    1e8, 1e10 and 1e12 came within 2.4e-9, 2.4e-11 and 2.4e-13 of those at
    1e14, the ``1 / p0`` the prior's own weight moves them by; the
    covariance form's stayed up to 0.19 apart at every one.

    **Standardizing.** The filter's state is held in the coordinates of an
    *anchor*, the moments at its last re-map, and maps the process noise and
    the priors, defined in the moments as they stand, into them exactly.
    When the moments drift from the anchor (a scale by more than twice or
    less than half, a mean by more than the anchor's scale), the state
    follows them to their new coordinates, ``b <- A b`` and
    ``P <- A P A'``:

    .. code-block:: text

        A_00 = 1,    A_0i = (m_i - m^a_i) / s^a_i,    A_ii = s_i / s^a_i

    with ``m^a``, ``s^a`` the anchor and ``m``, ``s`` the moments after the
    row. So a change in the moments moves no prediction, no predictive
    variance and no coefficient in the original units, from the first row.
    A feature reaches the filter only through its standardized value
    ``z``, so features scaled by a power of two predict the same to the
    bit. A filter read
    through the moments as they stand, the alternative, lets a finite
    half-life's own wander in the moments move every prediction. It was
    measured on ``y = 2 x + e`` with one feature ``x ~ N(0, 1)``, R²
    0.99998, 30,000 rows and both half-lives 50. Over rows 10,000 to 30,000
    its out-of-sample error stood 223 noise variances above the noise (the
    median of seeds 0 to 4, which ranged from 212 to 244). This filter stands 0.014 above it
    there, as the unstandardized one does. The anchor gives the same filter,
    to rounding, as a re-map on every row, and is a fifth cheaper a row at
    ten features (221 against 277 nanoseconds). A re-map past what a stretch
    of data makes (a scale by more than 1024 times either way, or a mean by
    more than 1024 of the anchor's scale) is not followed, and the state is
    read in the new coordinates.

    **Reversion.** Under explicit ``q``, a reverting coefficient follows an
    exact Ornstein-Uhlenbeck transition over clock step ``d``: its mean
    shrinks by ``phi_i ** d`` (with ``phi_i = 2 ** (-1 / kappa_i)``) and its
    variance adds ``Q_i * (1 - phi_i ** (2 * d)) / (1 - phi_i ** 2)``. That
    equals ``Q_i`` on a unit clock step ``d = 1``, approaches ``Q_i * d`` as
    ``kappa_i -> inf``, is exact under any split of a gap, and converges to
    the stationary variance ``Q_i / (1 - phi_i ** 2)`` across long runs of
    null targets or long gaps. Under ``coef_half_life``, the mean still
    shrinks by ``phi_i ** d`` on every row while the discount step keeps
    ``P`` bounded by the prior ``p0``. The reversion runs on every row, a
    row that observes nothing included, being the same over a gap however
    it is cut. A prediction propagates the state by the same ``Phi`` over
    the row's clock gap. :meth:`rheon.polars.ModelBank.predict` moves the
    coefficients by ``Phi`` over the clock distance from the last learned
    row, capped by ``gap_cap``. So however far past the data, a coefficient
    has shrunk by ``2 ** (-gap_cap / kappa_i)`` at most, and the prediction
    is the intercept alone only where ``gap_cap`` spans several of the
    slopes' reversion half-lives and the intercept's is ``inf``.

    **A shared P.** ``P``'s recursion reads neither the targets nor the
    noise, since it is held in units of the noise. Every target observed on
    a row takes its gain from ``P`` as the row finds it, and ``P`` takes the
    row once, so the order of the targets moves no prediction. Where a
    target is null on rows another is present on, that target's memory
    follows the others' rows. A target first seen after the others has its
    intercept filled by its first innovation, as the diffuse prior fills
    each target's. Under ``q`` the shared ``P`` measures it against the mean
    noise over the targets that have one. A target's ``se_coef`` reads ``P``
    times its own noise.

    **Standard errors.** ``se_coef`` reads the filter's own covariance
    ``R_j * P_j``, and ``error_inflation`` is ``sqrt(1 + z' P⁻ z)``, with
    ``P⁻`` the covariance in units of the noise that the row's update starts
    from, after the reversion and the drift. Both are exact *under the
    model*, which says the coefficients walk at the noise
    ``coef_half_life`` implies. On a truth that does not move, that walk is
    variance the coefficients do not have. The standard errors then come
    out about ``sqrt(2)`` too large: a mean squared error over
    ``se_coef ** 2`` of 0.47 to 0.50 at ``coef_half_life`` 50 and 200,
    against 0.95 to 1.06 on a walk of the implied variance. The noise ``R``
    is the EW mean of each row's squared innovation over its own predictive
    variance (the paragraph on weights above), so the prediction's
    variance counts the estimation error once: on a walk of the implied
    variance the mean squared ``mahal`` is 1.00 at 10 and 20 coefficients
    and ``coef_half_life`` 20 and 50. On a truth that does not move ``R``
    reads below the noise, since the walk's variance the truth lacks is
    counted as the coefficients'.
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
