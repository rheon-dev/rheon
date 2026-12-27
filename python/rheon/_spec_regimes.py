"""The regime and realized-covariance builders, :func:`hmm` and :func:`rcov`:
a part of :mod:`rheon._spec` moved to a file of its own, keeping
that one under ``tests/test_repo_hygiene.py``'s 250 KB cap for a source
file. :mod:`rheon.spec` documents them with the rest.
"""

from __future__ import annotations

import os
from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _checked, _common, _mirror_target, _who

#: The package's directory: the warning skips its frames, so it names the
#: caller's line.
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


@_checked
def hmm(
    name: str,
    *,
    features: list[str],
    n_components: int,
    precision_prior: float,
    covariance_type: Literal["full", "tied", "diag", "spherical"] = "full",
    learn: bool | None = None,
    transition_prior: float | None = None,
    transition: list[float] | None = None,
    means: list[float] | None = None,
    covs: list[float] | None = None,
    warm_rows: int | None = None,
    init: Literal["first", "farthest", "k-means++", "lloyd"] | None = None,
    seed: int | None = None,
    exog_tvtp: str | None = None,
    tvtp_coef: list[list[float]] | None = None,
    prior_rows: float | None = None,
    warm_span: float | Duration | None = None,
    smooth_lag: int | None = None,
    smooth_span: float | Duration | None = None,
    params: str | None = None,
    means_weight: float | None = None,
    covariance_prior: float | list[float] | None = None,
    covariance_weight: float | None = None,
    init_metric: Literal["raw", "spread"] | None = None,
    target: str | None = None,
    order: int | None = None,
    switching_trend: bool | None = None,
    switching_exog: bool | None = None,
    switching_ar: bool | None = None,
    switching_variance: bool | None = None,
    coefs: list[float] | None = None,
    variances: list[float] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Filter latent Gaussian regimes row by row with a hidden Markov model.

    Use this model when a stream cycles among a fixed number of recurring hidden
    regimes with sticky transitions. Use :func:`ew_class` when a column provides
    observed classes, or :func:`bocpd` when you want regime age without a fixed
    set of states. Given a ``target``, it is a Markov-switching regression: each
    regime regresses the target on the features (and the target's own lags
    under ``order``) with its own coefficients and variance, as statsmodels'
    ``MarkovRegression`` does.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group`` are documented in :mod:`rheon.spec`. Without a
    ``target`` this model reads ``features`` as the regimes' Gaussian
    observations and ignores ``fit_intercept``. It refuses residual diagnostics
    and ``emit_feature_health``, and uses ``min_weight`` only to withhold output
    without halting filtering.

    ``target``
        Optional column regressed within each regime (a Markov-switching
        regression); the model takes no ``targets``. Its terms are an intercept
        (``fit_intercept``, default on), the ``features`` (may be empty), and
        ``order`` lags of the target. A ``covariance_type`` other than
        ``"full"``, ``means``, ``covs``, ``init``, ``init_metric``, ``seed``,
        ``params``, ``means_weight``, ``covariance_prior``, and
        ``covariance_weight`` are refused beside it.
    ``order``
        Lags of the target among the terms (default ``0``): the
        Markov-switching intercept autoregression ``y_t = nu_s + sum_i phi_i,s *
        y_(t-i) + e_t``. A row waits (``withheld_reason`` ``below_warm_rows``)
        until it has ``order`` lags since the stream's start or a break (a
        session change or a capped gap); a null target is a missing lag.
    ``switching_trend``, ``switching_exog``, ``switching_ar``
        Whether the intercept, the features' coefficients and the lags'
        coefficients differ by regime (each default ``True``); a coefficient
        that does not switch is shared by every regime.
    ``switching_variance``
        Whether each regime has its own residual variance (default ``False``,
        as statsmodels).
    ``coefs``, ``variances``
        Optional parameters given together: ``coefs`` holds ``n_components``
        rows of the terms' coefficients (intercept, features, lags),
        flattened row-major, and ``variances`` one positive variance per regime.
        The model then filters from the first row; with ``learn=False`` it
        filters at them, unchanged. Without them it holds ``warm_rows`` (or
        ``warm_span``) learned rows and fits them by batch EM to convergence
        before its first output.

    ``n_components``
        Number of hidden states, from ``2`` to ``1_024`` (required).
    ``precision_prior``
        Positive ridge on state covariances in feature squared units (required,
        finite and above ``0``). Acts as the decaying ridge under ``"tied"`` or
        ``learn=False``, and as the fallback scale when every pooled feature
        variance is ``0`` under stabilized forgetting. Keep small relative to
        feature variance so fixed covariances are not distorted. With a
        ``target``, instead the ridge on each regime's coefficients, in rows:
        it pulls the slopes, and the level at the regime's mean, toward the
        prior's as that many rows on the prior's line would, whatever the
        features' units (the Notes give its form).
    ``covariance_type``
        Covariance parameterization: ``"full"`` (default, captures cross-feature
        correlations per regime), ``"tied"`` (shared full covariance),
        ``"diag"`` (per-state variances), or ``"spherical"`` (one isotropic
        variance per state).
    ``learn``
        Whether state parameters and transition counts adapt to incoming rows.
        Defaults to ``True`` (or ``False`` when ``params=""``). Refused as
        ``False`` unless ``means`` and ``covs`` are supplied.
    ``transition_prior``, ``transition``
        Dirichlet pseudo-count per cell (default ``1.0``, finite and ``>= 0``)
        and optional ``n_components x n_components`` row-stochastic prior
        transition matrix (flattened row-major). Unvisited rows fall back to
        ``transition`` (or uniform). Keep ``transition_prior > 0`` when learning
        so an early unfavored state stays reachable. Both are refused beside
        ``tvtp_coef``.
    ``means``, ``covs``
        Optional initial state parameters supplied together, skipping warm-up:
        ``means`` has length ``n_components * d`` and ``covs`` holds
        ``n_components`` symmetric positive-definite ``d x d`` blocks (or
        ``n_components`` positive scalars under ``"spherical"``), flattened
        row-major. Under ``learn=True`` with ``"full"``, ``"diag"``, or
        ``"spherical"``, supplied ``covs`` also act as each state's permanent
        covariance prior worth ``prior_rows`` rows. Pass these when regimes
        differ only in covariance.
    ``warm_rows``, ``init``, ``seed``
        Data-driven seeding controls when ``means`` and ``covs`` are omitted
        (refused beside supplied states). Holds the first ``warm_rows`` learned
        rows (default ``max(1_000, n_components)``, at least ``n_components``),
        runs :func:`kmeans` ``init`` (``"lloyd"`` default, or ``"first"``,
        ``"farthest"``, ``"k-means++"``) with non-negative ``seed`` (default
        ``0``; ``None`` equals ``0``), and replays held rows via hard
        assignments. Held rows must contain every regime.
    ``init_metric``
        The units the seeding measures distances in (refused beside supplied
        states, and with a ``target``, whose regimes start from fits of it).
        ``"raw"`` (default) takes the features as they are, so the one in the
        largest unit decides the states. ``"spread"`` divides each by its
        weighted standard deviation over the held rows, so no unit matters;
        a feature that is constant there counts for nothing.

        Choose ``"spread"`` when features are in different units: beside a
        noise feature three times as wide, a regime shift of 3 standard
        deviations was found in 0 of 16 streams under ``"raw"`` (0.51 of
        rows in their true regime, where 0.5 is chance) and in all 16 under
        ``"spread"`` (0.96). Keep ``"raw"`` when they already share one:
        dividing by the spread takes away the width a feature has because it
        tells the regimes apart. Beside nine noise features in the same unit
        accuracy fell from 0.96 to 0.67, and beside a 0/1 feature that tells
        nothing from 0.96 to 0.52. Scaling the features yourself before the
        bank, by what you know of them, serves both.
    ``exog_tvtp``, ``tvtp_coef``
        Optional exogenous transition driver supplied together. ``exog_tvtp``
        names a column (read by ``fit``, ``fit_predict``, and ``predict``) whose
        value ``z_t`` drives ``Pi_kl(t) = softmax_l(A_kl + B_kl * z_t)`` using
        fixed ``tvtp_coef = [A, B]`` (two ``n_components x n_components``
        flattened matrices). Null or non-finite ``z_t`` uses ``z = 0``. Disables
        count-based transition learning and refuses ``transition``,
        ``transition_prior``, and ``"t"`` in ``params``.
    ``prior_rows``
        With a ``target``: the weight in rows of each regime's prior variance
        (default ``1.0``), the given ``variances`` or the start's fit, which
        keeps a regime the rows have left from a variance of ``0``. Without:
        weight in rows of each state's stabilized covariance prior under
        ``"full"``, ``"diag"``, or ``"spherical"`` with ``learn=True`` (default
        ``d``, finite and above ``0``). Larger values pull covariances harder
        toward the pooled or given prior. Refused under ``"tied"``,
        ``learn=False``, or beside ``covariance_prior`` / ``covariance_weight``.
    ``warm_span``
        Clock-based warm-up span in clock units (rows without a clock, or a
        duration such as ``"1h"`` on a temporal clock; finite and above ``0``)
        replacing ``warm_rows``. Holds learned rows from the first through the
        first row at least ``warm_span`` later (requiring at least
        ``n_components`` learned rows), capped by ``max_state_bytes``. Refused
        beside ``warm_rows`` or supplied states.
    ``smooth_lag``
        Optional fixed-lag smoother depth in learned rows (integer ``>= 1``).
        Adds ``smoothed_state<j>`` and ``smoothed_for`` without feeding smoothed
        posteriors back into filtering. Under ``embargo``, one row may release
        zero, one, or many observations, turning smoothed fields into lists.
        Refused beside ``smooth_span``.
    ``smooth_span``
        Optional fixed-lag smoothing horizon ``D`` in clock units (rows without
        a clock, or a duration such as ``"10m"`` on a temporal clock; finite and
        above ``0``), replacing ``smooth_lag``. Each learned row ``n`` at clock
        ``p(n)`` receives smoothed probabilities ``gamma_n`` given all rows
        learned before clock ``p(n) + D``, emitted once on the first
        positive-weight row at least ``D`` later (list-typed on every row, null
        when no span closes). Measures the aged clock (capped by ``gap_cap`` and
        stepped by ``session_gap``), flushes open rows on resets, must exceed
        ``embargo`` when embargoed, and is bounded dynamically by
        ``max_state_bytes``. Refused beside ``smooth_lag``.
    ``params``
        Optional subset of ``"tmc"`` selecting which components learn: ``"t"``
        transitions, ``"m"`` means, ``"c"`` covariances, or ``""`` for frozen
        filtering. ``"s"`` is refused because initial state probabilities stay
        uniform ``1 / n_components``. Refused when conflicting with ``learn``,
        and ``"t"`` is refused beside ``tvtp_coef``.
    ``means_weight``
        Prior weight in rows on supplied ``means`` when learning means (default
        ``1.0``, finite and above ``0``; ``0`` is refused so the first row
        cannot erase supplied means). Requires supplied ``means`` and ``covs``.
    ``covariance_prior``, ``covariance_weight``
        Conjugate covariance prior and its weight in rows (matching
        ``hmmlearn``'s Gaussian M-step at infinite ``half_life``). Requires
        covariance learning and is mutually exclusive with ``prior_rows``.
    ``max_state_bytes``
        Maximum state bytes per group for smoother rings and ``warm_span``
        buffers (default ``262_144``, at most ``max_total_bytes``).

    .. rubric:: Output

    One output column, named after the spec, holding a record of these fields.
    Every field except ``coef`` is computed before learning the row so it is
    safe as a feature on that same row. See `docs/OUTPUTS.md#hmm
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#hmm>`_ for
    types and null rules:

    ``filtered_state<j>``, ``predicted_state<j>``
        Previous row's filtered state probabilities (uniform before row 0) and
        one-step predicted probabilities for this row.
    ``state``
        Most probable hidden state under ``predicted_state<j>``.
    ``loglik``
        Row log-likelihood under the predicted mixture (of the target under
        ``target``; it reads the row's target, null where it is null).
    ``pred``
        With a ``target``: its prediction, ``sum_l p1_l * z'beta_l``, the
        regime means weighted by ``predicted_state<j>``.
    ``smoothed_state<j>``, ``smoothed_for``
        Emitted when ``smooth_lag`` or ``smooth_span`` is set: smoothed state
        probabilities and the clock stamp they belong to (list-typed under
        ``smooth_span`` or ``embargo``).
    ``weight_sum``
        Accumulated weight before this row and before its decay.
    ``settled_frac``
        Progress toward steady state under decay before this row; null when
        nothing decays.
    ``withheld_reason``
        Null when active; ``below_min_weight`` (takes precedence) or
        ``below_warm_rows`` while rows are held for seeding.
    ``coef``
        Post-row state means flattened state by state (:func:`coef_index`), zero
        on held rows before the final seeding row. With a ``target``: each
        regime's coefficients then its variance.

    Before seeding completes, all fields except ``weight_sum``,
    ``settled_frac``, ``withheld_reason``, and ``coef`` are null. Rows whose
    densities cannot be evaluated (and seeding runs hitting their iteration cap)
    increment :meth:`rheon.polars.ModelBank.solve_failures` without moving the
    filter.

    .. rubric:: Raises

    Raises ``TypeError`` if ``targets`` is passed, and ``ValueError`` for:

    - ``n_components`` outside ``2..1_024``, non-positive ``precision_prior`` or
      ``prior_rows``, or negative ``transition_prior``;
    - ``prior_rows`` under ``"tied"``, ``learn=False``, or beside conjugate
      covariance priors;
    - unknown ``covariance_type``, ``init`` or ``init_metric``, or
      ``learn=False`` without supplied states;
    - invalid ``params`` (including ``"s"``), conflicts between ``params`` and
      ``learn`` or ``tvtp_coef``, or ``means_weight <= 0`` / without supplied
      states;
    - ``means`` without ``covs`` (or vice versa), wrong shapes, non-finite
      entries, or non-positive-definite ``covs`` blocks;
    - malformed or non-stochastic ``transition`` rows;
    - ``warm_rows < n_components``, ``warm_span <= 0``, both ``warm_rows`` and
      ``warm_span``, negative ``seed``, or seeding arguments beside supplied
      states;
    - ``exog_tvtp`` without ``tvtp_coef`` (or vice versa), malformed
      ``tvtp_coef``, or ``transition`` / ``transition_prior`` beside
      ``tvtp_coef``;
    - invalid ``smooth_lag`` (``< 1``) or ``smooth_span`` (``<= 0`` or
      ``<= embargo``), both set together, or smoother ring exceeding
      ``max_state_bytes``;
    - any residual diagnostic switch or ``emit_feature_health``;
    - with a ``target``: a Gaussian state's setting,
      ``coefs`` without ``variances`` (or vice versa), wrong shapes, a
      non-positive variance, different values for a coefficient or variance
      that does not switch, ``learn=False`` without them, or no term to regress on;
      without one: any of ``order``, ``switching_*``, ``coefs`` or
      ``variances``.

    .. rubric:: Update equation

    Hamilton's forward filter steps one row at a time from previous filtered
    probabilities ``p`` using state means ``mu_l``, covariances ``Sigma_l``, and
    transition matrix ``Pi``:

    .. code-block:: text

        p1_l   = sum_k p_k * Pi_kl                     (predicted state)
        f_l    = N(x | mu_l, Sigma_l)                  (state density)
        loglik = log sum_l p1_l * f_l                  (row log-likelihood)
        p_l   <- p1_l * f_l / sum_j (p1_j * f_j)       (filtered state)

    With row decay ``lambda = 0.5 ** (dt / half_life)`` (``lam ** dt`` under
    ``lam``), Dirichlet pseudo-counts ``tau_kl`` (``transition_prior``, or
    ``transition_prior * n_components * transition_kl`` when ``transition`` is
    given), and row weight ``w``, transition counts and state moments step by:

    .. code-block:: text

        N_kl  <- lambda * N_kl
        Pi_kl  = (N_kl + tau_kl) / sum_j (N_kj + tau_kj)
        xi_kl  = p_k(t - 1) * Pi_kl * f_l / sum_{a,b} p_a(t - 1) * Pi_ab * f_b
        N_kl  <- N_kl + w * xi_kl

        W_l   <- lambda * W_l
        Sigma_l = (W_l * M_l + P0 * Psi) / (W_l + P0)  ("full"/"diag"/"spherical", learn=True)
        W_l   <- W_l + w * p_l,   a = W_l_old / W_l,   b = w * p_l / W_l
        M_l   <- a * M_l + a * b * delta * delta'      (delta = x - mu_l)

    where ``P0 = prior_rows`` and ``Psi`` is the stabilized covariance prior
    (pooled within-state covariance or rescaled given ``covs``). Under ``"tied"``
    or ``learn=False``, ``Sigma_l = M_l + omega_l * I`` uses the decaying
    ``precision_prior`` ridge. Fixed-lag smoothing runs one backward pass
    ``beta_{s-1} ~ Pi_s * (f_s * beta_s)`` and ``gamma_n ~ alpha_n * beta_n``.

    With a ``target`` the density is the regime's regression,
    ``f_l = N(y | z'beta_l, sigma2_l)`` with ``z`` the terms, and the
    parameters are an online EM's (Cappe 2011). The row's complete-data
    statistic ``s = w * (z z', z y, y**2, 1)`` for its regime, and ``w`` for the
    transition into it, is kept as its decayed sum's expectation given the
    regime now, ``rho(k)``:

    .. code-block:: text

        r(i | k)  = p_i * Pi_ik / p1_k                 (the regime before, given k)
        rho(k)   <- sum_i r(i | k) * lambda * rho(i) + s(i, k, y)
        S         = sum_k p_k * rho(k)                 (G_l, b_l, c_l, n_l per regime)
        RSS_l     = c_l - 2 beta_l' b_l + beta_l' G_l beta_l
        pull_l    = r [(zbar_l' (beta_l - beta0_l))^2 + sum_slopes v_j (beta_lj - beta0_lj)^2]
        beta      = argmin sum_l [RSS_l + pull_l]
        sigma2_l  = (RSS_l + P0 * psi_l) / (n_l + P0)
        Pi_kl     = (S_kl + tau_kl) / sum_j (S_kj + tau_kj)

    with ``r = precision_prior`` a ridge toward the prior's coefficients
    ``beta0`` and ``P0 = prior_rows`` rows of a prior variance ``psi`` (the
    given parameters, or the start's fit), both in rows of the stream's mean
    weight. ``zbar_l`` is the mean of the terms in regime ``l``, 1 for the
    intercept, so the ridge pulls the regime's level at its own mean and moving
    a feature's zero changes only the intercepts, unless an intercept the
    regimes share stands beside a slope that switches: their lines then cross at
    the feature's 0, which is part of the model. With ``fit_intercept=False``
    the line passes through 0, and only the sum over the slopes is left. ``v_j``
    is feature (or lag) ``j``'s weighted variance about each regime's mean,
    pooled over the regimes and decayed as the fit is, or its mean square with
    ``fit_intercept=False``. So a feature times 1,000 has slopes 1,000 times
    smaller and the same predictions, and a slope on its own, over ``n`` rows as
    spread as ``v_j``, is ``n / (n + r)`` of the way from ``beta0`` to the least
    squares'. A feature with no spread keeps ``beta0``. The sums are about each
    feature's (or lag's) middle value in the start, its first learned value
    where ``coefs`` are given, and the intercept takes the shift up, so an epoch
    clock keeps its slope. Under given ``coefs`` the first learned row should be an
    ordinary one. If its value of a feature is more than about a million of that
    feature's spreads from the rest, the feature's slope stays at the given one for
    the life of the stream. The sums' origin is 0 with ``fit_intercept=False`` and
    for a slope that switches beside a shared intercept; keep those features
    within about ``1e5`` of their own spreads of 0, past which rounding shows in
    the predictions. Where a feature's variance in a regime is under
    ``(16 + 4 N) * 2.2e-16`` of its mean square about the origin, ``N`` the rows
    whose rounding the sums carry, it is not told from a constant's and the
    slope stays at ``beta0``: 1.6 million spreads away under a ``half_life`` of
    300 rows, and without decay 34,000 after a million rows, for a regime that
    learned them all. ``N`` is the decayed count of rows the regime learned.
    Every row with a null target, or one the model could not read, adds one more
    until as many learned rows have come. Where some coefficients are shared and
    the variances switch, ``RSS_l + pull_l`` is weighted by ``1 / sigma2_l`` at the
    variances in force. The variance is the spread about the fit, so it leaves
    ``pull_l`` out. At fixed parameters ``rho`` is the exact smoothed
    expectation of the decayed statistic given every row so far; the online fit
    reads each row's statistic at the parameters in force when it came, so it
    approaches statsmodels' batch maximum likelihood only under slow decay, and
    like any EM it finds a local optimum, its regimes in either order.

    .. rubric:: Examples

    Recover two switching Gaussian regimes at ``-2`` and ``+2`` (switching 1 row
    in 50) after 500 warm-up rows:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        regime = np.zeros(5_000, dtype=int)
        for t in range(1, 5_000):                          # switches 1 row in 50
            regime[t] = regime[t - 1] if rng.random() > 0.02 else 1 - regime[t - 1]
        x = np.where(regime == 1, 2.0, -2.0) + rng.standard_normal(5_000)
        pl.DataFrame({"x": x, "regime": regime}).write_parquet("regimes.parquet")

        h = rp.spec.hmm(
            "hmm", features=["x"], half_life=float("inf"),
            n_components=2,
            precision_prior=1e-2,                          # required: a state starts with no spread
            warm_rows=500,                                 # seeds the states from 500 rows
        )
        out = pl.scan_parquet("regimes.parquet").rheon.fit_predict([h]).collect()
        found = out["hmm"].struct.field("state")[500:].to_numpy()
        true = out["regime"][500:].to_numpy()
        share = max(np.mean(found == true), np.mean(found != true))   # the states may be swapped
        print(f"rows in their true regime: {share:.2f}")

    .. code-block:: text

        rows in their true regime: 0.97

    .. rubric:: See also

    - :func:`ew_class`, the same Gaussian densities with observed classes.
    - :func:`kmeans`, which provides the ``init`` seeding rules.
    - :func:`bocpd`, posterior regime age without a fixed number of states.
    - `docs/REGIMES.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/REGIMES.md>`_,
      regime recovery benchmarks.

    .. rubric:: Notes

    **Clock behavior.** ``Pi`` steps once per row regardless of elapsed clock
    time, while transition counts ``N_kl`` decay on the clock and grow by ``w``
    per row. After a long gap that decays counts to zero, ``Pi`` reverts to the
    prior mean. Zero-weight rows are predicted without learning or advancing the
    clock.

    **Stabilized covariance forgetting and winsorized scale.** Under ``"full"``,
    ``"diag"``, and ``"spherical"`` with ``learn=True``, stabilized forgetting
    (Kulhavy and Zarrop 1993) prevents an absent state's covariance from
    collapsing onto its first returning row. Under ``"full"``, ``Psi`` is the
    pooled within-state covariance ``diag(sqrt(psi)) * R * diag(sqrt(psi))``
    (Friedman's regularized discriminant analysis), preserving shared
    correlations that a diagonal target would shrink away. The pooled scale
    ``psi`` and correlation ``R`` track Huber-winsorized deviations (clip
    ``c = 5.646``, consistency factor ``kappa = 0.96862``) at ten times the
    model half-life, with
    ``R_ij = (V / (V + P0)) * S_ij / sqrt(psi_i * psi_j)`` keeping ``R``
    positive definite and insulating ``psi`` from isolated outliers.

    With supplied ``means`` and ``covs``, each state forgets toward its own
    rescaled matrix ``diag(sqrt(psi)) * G_l * diag(sqrt(psi))`` (unless every
    given block is the same multiple of the identity, which falls back to the
    pooled target). Because ``G_l`` carries weight ``prior_rows`` permanently,
    wrong-shape given covariances hurt returning states.

    **Cholesky fast path (13+ features).** Under ``"full"`` with ``d >= 13``
    (when learning both means and covariances without conjugate
    ``covariance_prior`` / ``covariance_weight``), each state stores its
    Cholesky factor ``s * L * L'`` and steps via ``O(d**2)`` plane rotations
    instead of ``O(d**3)`` refactorization, refitting every ``~0.135 * h`` rows
    whenever any cached prior variance drifts past ``1/16`` or cumulative
    ``w / V`` reaches ``1/64``. Below 13 features, exact factorization is
    faster and always used.

    **Smoother ring memory.** Under ``smooth_lag``, each group's ring holds
    ``8 * k * (2 * lag + 2) + 16 * lag`` bytes (plus ``8 * k**2 * lag`` under
    ``tvtp_coef``). Under ``smooth_span``, each buffered row takes
    ``16 * k + 40`` bytes (plus ``8 * k**2`` under ``tvtp_coef``).

    **Transition prior, seeding, outliers, and covariance-only regimes.**
    Because learned counts come from filtered joints read through ``Pi``
    itself, large ``transition_prior`` values pull harder than raw
    pseudo-counts suggest (while remaining consistent as rows grow), whereas
    ``transition_prior=0`` risks permanently starving an unfavored initial
    state. Held warm-up rows age with ``weight_sum``, so rare regimes absent
    from warm-up receive no state. A single extreme row can still capture a
    state's mean even though winsorizing protects the shared prior; clip
    extreme outliers upstream or pass fixed states with ``learn=False``.
    Zero-mean regimes differing only in covariance cannot be separated by
    k-means seeding; pass ``means`` and ``covs`` or include a location-shifting
    feature.
    """
    regression = target is not None
    model: dict[str, Any] = {
        "type": "hmm",
        "n_components": n_components,
        # The default says nothing to a regression's regimes; another value
        # is refused beside a target.
        "covariance_type": None if regression and covariance_type == "full" else covariance_type,
        "precision_prior": precision_prior,
        "learn": learn if learn is not None else (params != ""),
        "transition_prior": transition_prior,
        "transition": transition,
        "means": means,
        "covs": covs,
        "warm_rows": warm_rows,
        "init": init,
        "seed": seed,
        "exog_tvtp": exog_tvtp,
        "tvtp_coef": tvtp_coef,
        "prior_rows": prior_rows,
    }
    # Written only when given, as the Rust spec leaves them out when absent.
    for key, val in (
        ("warm_span", warm_span),
        ("smooth_lag", smooth_lag),
        ("smooth_span", smooth_span),
        ("params", params),
        ("means_weight", means_weight),
        ("covariance_prior", covariance_prior),
        ("covariance_weight", covariance_weight),
        ("init_metric", init_metric),
        ("order", order),
        ("switching_trend", switching_trend),
        ("switching_exog", switching_exog),
        ("switching_ar", switching_ar),
        ("switching_variance", switching_variance),
        ("coefs", coefs),
        ("variances", variances),
    ):
        if val is not None:
            model[key] = val
    if target is not None:
        if "targets" in common:
            raise TypeError(
                f'spec "{name}": hmm() takes no targets: the column it regresses is its '
                "target. Leave out targets."
            )
        model["target"] = target
        slot = [target] + ([exog_tvtp] if exog_tvtp is not None else [])
        return _common(name, model, targets=slot, features=features, **common)
    mirror = _mirror_target(name, "hmm", features, common, "its hidden states are over")
    slot = [exog_tvtp] if exog_tvtp is not None else mirror
    return _common(name, model, targets=slot, features=features, **common)


@_checked
def rcov(
    name: str,
    *,
    features: list[str],
    kind: Literal["kernel", "preavg", "plain"] = "kernel",
    kernel: Literal["parzen"] = "parzen",
    bandwidth: int | None = None,
    jitter: int | None = None,
    theta: float | None = None,
    psd: bool = True,
    block_rows: int | None = None,
    max_bandwidth: int | None = None,
    preavg_rows: int | None = None,
    noise_stride: int | None = None,
    iv_stride: int | None = None,
    iv_floor: float | None = None,
    spot_bandwidth: float | Duration | None = None,
    spot_kind: Literal["plain", "lag1"] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Estimate noise-robust realized covariance of feature returns over each closed block.

    Use this model for return covariance over discrete blocks such as trading
    days, where microstructure noise biases a plain sum of return products. With
    ``spot_bandwidth`` it also reports, at every row, the covariance per unit of
    clock just before that row. Use :func:`ew_cov` for exponentially weighted
    moments of columns that are not returns.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``gap_cap``, and ``min_weight``
    are documented in :mod:`rheon.spec`. This model reads ``features`` whose rows
    are returns (for example ``.diff().over(by)`` after
    :func:`rheon.polars.stream.refresh_time`) and takes no ``targets``. It
    requires ``group`` and ``group_close`` (emitting each estimate when its block
    closes) unless ``spot_bandwidth`` is set, refuses ``half_life``, ``lam``,
    ``embargo`` and ``label_clock``, restricts ``weight`` to ``0`` or ``1``,
    ignores ``fit_intercept``, and refuses residual diagnostics and
    ``emit_feature_health``.

    ``kind``, ``kernel``
        Estimator kind: ``"kernel"`` (default, Parzen realized kernel),
        ``"preavg"`` (modulated pre-averaging), or ``"plain"`` (plain sum of
        return outer products). ``kernel`` accepts only ``"parzen"``.
    ``bandwidth``
        Fixed kernel lag depth ``H`` under ``kind="kernel"`` (default ``None``,
        chosen automatically from each block using ``block_rows``). Refused
        under other kinds or above ``block_rows``.
    ``jitter``
        Observations averaged at each block end under ``kind="kernel"`` (default
        ``2``, ``1`` disables jittering). Refused under other kinds.
    ``theta``
        Positive window scale factor for ``kind="preavg"`` (default ``1.0``),
        setting ``k_n = ceil(theta * block_rows**0.6)`` under ``psd=True`` or
        ``floor(theta * sqrt(block_rows))`` under ``psd=False``. Refused under
        other kinds or beside ``preavg_rows``.
    ``psd``
        When ``True`` (default), clips any negative eigenvalue of the block
        estimate (reporting ``rcov_psd_repaired``) and selects the longer
        positive semi-definite window without bias subtraction under
        ``kind="preavg"``. Setting ``psd=False`` selects the balanced
        bias-corrected pre-averaging estimator and skips eigenvalue clipping.
    ``block_rows``
        Expected return count per block, used to size the lag ring under
        automatic ``"kernel"`` bandwidth or derive the ``"preavg"`` window.
        A sizing hint rather than a hard limit: longer blocks run with bandwidth
        clipped to the ring depth (reported in ``rcov_bandwidth_used``).
    ``max_bandwidth``
        Explicit ring depth ceiling under ``kind="kernel"`` (default
        ``ceil(3.5134 * block_rows**(3/5))`` under automatic bandwidth). Must be
        at least any fixed ``bandwidth`` and at most ``block_rows``. Lagged
        products ``(ring + 1) * k**2`` doubles are capped at ``256 MiB`` (or
        ``max_state_bytes`` if larger). Refused under other kinds.
    ``preavg_rows``
        Explicit pre-averaging window length ``k_n`` under ``kind="preavg"``
        (at least ``2``, or ``3`` under ``psd=False``; at most ``block_rows``
        when given). Refused under other kinds or beside ``theta``.
    ``noise_stride``, ``iv_stride``, ``iv_floor``
        Subsampling grid strides for noise variance ``rcov_omega2`` (default
        ``1``) and sparse integrated variance ``rcov_iv_sparse`` (default
        ``20``), both ``>= 1`` and reported under every kind. Under ``"kernel"``
        with automatic bandwidth, ``iv_stride`` must exceed ``noise_stride``.
        When ``iv_floor`` is omitted (default), automatic bandwidth starts from
        the small-sample two-scale debiased variance floored at ``rcov_omega2``
        and refines ``IV`` twice via the Parzen-kernel diagonal on lagged
        products in state. Passing ``iv_floor`` in ``(0, 1]`` replaces that
        kernel pilot with the fractional floor ``iv_floor * rcov_iv_sparse``
        (or raw ``rcov_iv_sparse`` at ``1.0``). ``iv_floor`` is refused under
        other kinds or beside an explicit ``bandwidth``.
    ``spot_bandwidth``
        Turns on the covariance at every row, and sets its kernel's bandwidth
        ``h`` in clock units or as a duration: a return ``h`` old counts
        ``1/e`` of a new one. Finite and above ``0``; ``None`` (default)
        reports blocks alone. No value is chosen for you, because the best one
        depends on how fast the covariance moves (see Notes). Without
        ``group_close`` no block is estimated, and the parameters of the
        block's estimate, from ``bandwidth`` to ``iv_floor``, are refused.
        With it, each block starts its rows' covariance afresh.
    ``spot_kind``
        ``"plain"`` sums each return's own products. ``"lag1"`` adds the
        products of neighboring returns, which cancel price noise, at two to
        three times the variance. ``None`` (default) is ``"plain"`` under
        ``kind="plain"`` and ``"lag1"`` otherwise. Under ``"lag1"``, ``psd``
        also clips the negative eigenvalues of each row's matrix. Refused
        without ``spot_bandwidth``.

    .. rubric:: Output

    One output column, named after the spec, holding ``weight_sum`` alone per
    row. See `docs/OUTPUTS.md#rcov
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#rcov>`_ for
    types. With ``spot_bandwidth`` each row also holds:

    ``spot_cov_<a>_<b>``
        Covariance per unit of clock of features ``a`` and ``b``, one field per
        pair of the upper triangle, ``spot_cov_<a>_<a>`` the variance. Read from
        the returns before the row, never its own.
    ``spot_psd_repaired``
        Under ``"lag1"`` with ``psd=True``: whether a negative eigenvalue was
        clipped; null when withheld or when the repair could not run.
    ``weight_sum``, ``settled_frac``, ``withheld_reason``
        ``weight_sum`` is then the decayed count of returns behind the row's
        covariance. ``min_weight`` is compared with it on each row, and with
        the block's count of returns when the block closes.

    Each closed block's full estimate appears in
    :meth:`rheon.polars.ModelBank.closed_groups`:

    ``rcov``, ``rcorr``
        Estimated covariance and correlation matrices packed row-wise as the
        upper triangle (for two features: ``[var0, cov01, var1]``). Null if the
        block is too short or has fewer than ``min_weight`` returns.
    ``rcov_n``, ``rcov_kind``, ``rcov_bandwidth_used``
        Effective return count, estimator kind, and realized bandwidth ``H``.
    ``rcov_omega2``, ``rcov_iv_sparse``
        Per-feature microstructure noise variance and sparse integrated variance
        from the ``noise_stride`` and ``iv_stride`` grids.
    ``rcov_iq``
        Per-feature sparse realized quarticity ``(n / 3) * sum(x**4)`` averaged
        across ``iv_stride`` offsets.
    ``rcov_psd_repaired``
        Whether any negative eigenvalue was clipped; null when repair cannot run
        due to non-finite entries or failed eigendecomposition.

    .. rubric:: Raises

    Raises ``TypeError`` if ``targets`` is passed, and ``ValueError`` for:

    - any ``half_life``, ``lam``, ``embargo`` or ``label_clock``, or missing
      ``group`` / ``group_close`` without ``spot_bandwidth``;
    - ``spot_bandwidth`` not finite and above ``0``, ``spot_kind`` without it, or
      a parameter of the block's estimate where no ``group_close`` makes blocks;
    - unknown ``kind`` or ``kernel`` other than ``"parzen"``;
    - automatic ``"kernel"`` bandwidth without ``block_rows``, or ``"preavg"``
      with neither ``block_rows`` nor ``preavg_rows``;
    - zero ``block_rows``, ``jitter``, or strides; ``iv_stride <= noise_stride``
      under automatic ``"kernel"`` bandwidth; non-positive ``theta``; or
      ``iv_floor`` outside ``(0, 1]``;
    - ``max_bandwidth < bandwidth``, ``iv_floor`` beside explicit ``bandwidth``,
      ``theta`` beside ``preavg_rows``, or ``preavg_rows`` below ``2`` (``3``
      under ``psd=False``);
    - ``bandwidth``, ``max_bandwidth``, ``preavg_rows``, or derived pre-average
      window exceeding ``block_rows``;
    - ring, window, ``jitter``, or stride above ``2**20``, or lagged products
      exceeding ``256 MiB`` (or larger ``max_state_bytes``);
    - kind-specific parameters passed to the wrong ``kind``, residual
      diagnostics, or ``emit_feature_health``;
    - at fit time, any row ``weight`` other than ``0`` or ``1``.

    .. rubric:: Update equation

    Each return vector ``x`` enters lag cross-products inside its open block,
    and block close evaluates the chosen estimator:

    .. code-block:: text

        "plain":   sum_j x_j x_j'
        "kernel":  K = sum_{h=-H}^{H} k(h / (H + 1)) * Gamma_h,   Gamma_h = sum_j x_j x'_{j-h}
        "preavg":  Ybar_i = sum_{j=1}^{k_n - 1} g(j / k_n) * x_{i+j},   g(u) = min(u, 1 - u)
                   MRC = (n / (rcov_n * psi2 * k_n)) * sum_i Ybar_i Ybar_i'
                   psd=True:   MRC
                   psd=False:  (MRC - b * sum_j x_j x_j') / (1 - b),   b = psi1 / (2 * psi2 * k_n^2)

    where ``k`` is the Parzen kernel, ``Gamma_{-h} = Gamma_h'``, ``n`` is the
    block's return count, and ``psi1``, ``psi2`` are the finite-sample tent
    constants (limiting to ``1`` and ``1/12``).

    Under ``spot_bandwidth`` ``h``, with ``x`` the row's return, ``p`` the return
    before it, ``dt`` the clock step from the row before, and ``d`` the clock
    since the last learned row, each row reads ``S / D`` and then learns:

    .. code-block:: text

        lam = exp(-d / h)
        "plain":  S <- lam * S + x x'
        "lag1":   S <- lam * S + x x' + (1 + lam) / 2 * (x p' + p x')
        D <- lam * D + dt
        V <- lam^2 * V + 2 * dt^2 + (1 + lam)^2 * dt * dt_prev     ("plain": no last term)

    A row is withheld until ``V < D^2``.

    .. rubric:: Examples

    Compare the default realized kernel against the plain sum on 5,000-tick
    blocks with additive price noise (true variance ``0.50``, correlation
    ``0.50``):

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(8)
        n = 20_000                                            # 4 blocks of 5,000 ticks
        a, b = rng.standard_normal(n), rng.standard_normal(n)
        p0 = np.cumsum(0.01 * a)                              # two prices, correlated 0.5
        p1 = np.cumsum(0.01 * (0.5 * a + np.sqrt(0.75) * b))
        noise = 0.01 * rng.standard_normal((2, n))            # noise on each price
        block = np.arange(n) // 5_000
        prices = pl.DataFrame({"p0": p0 + noise[0], "p1": p1 + noise[1], "block": block})
        prices.write_parquet("ticks_noisy.parquet")

        returns = pl.scan_parquet("ticks_noisy.parquet").with_columns(
            pl.col("p0", "p1").diff().over("block")          # rows are returns
        ).drop_nulls()
        common = dict(
            features=["p0", "p1"], group="block", group_close="monotone", block_rows=5_000,
        )
        bank = rp.ModelBank([
            rp.spec.rcov("rk", **common),                     # the kernel, the default
            rp.spec.rcov("plain", kind="plain", **common),    # the plain sum, for comparison
        ])
        bank.fit(returns)                                     # each estimate comes at its close
        print("the first block's truth: variance 0.50, correlation 0.50")
        for r in bank.closed_groups().filter(pl.col("group") == "0").iter_rows(named=True):
            print(f"{r['spec']}: variance {r['rcov'][0]:.2f}, correlation {r['rcorr'][1]:.2f}")

    .. code-block:: text

        the first block's truth: variance 0.50, correlation 0.50
        rk: variance 0.51, correlation 0.46
        plain: variance 1.50, correlation 0.17

    .. rubric:: See also

    - :func:`ew_cov`, running moments reported on every row.
    - :func:`rheon.polars.stream.refresh_time`, tick alignment before taking
      returns.
    - :meth:`rheon.polars.ModelBank.closed_groups`, which extracts closed-block
      estimates.

    .. rubric:: Notes

    **Why plain sums fail on noisy ticks.** Additive price noise inflates
    squared tick returns linearly with tick count while asynchronous trading
    attenuates cross-products. ``"plain"`` matches ``n`` times
    ``ew_cov(lam=1)``'s uncentered second moment to the bit and serves as a
    baseline. The Parzen kernel is positive definite (0.97 asymptotic efficiency
    vs 0.93 for quadratic spectral), so ``K`` is positive semi-definite up to
    floating-point rounding.

    **Automatic bandwidth and two-step Parzen pilot.** When ``bandwidth`` is
    omitted, ``H = ceil(c* * xi**(4/5) * n**(3/5))`` with ``c* = 3.5134`` is
    averaged over features (defaulting to ``1`` if degenerate). With ``iv_floor``
    omitted, initial ``H_0`` uses ``xi**2 = omega2 / max(iv_ts, omega2)`` from
    the small-sample two-scale variance
    ``iv_ts = (iv_sparse - 2 * n_sparse * omega2) / (1 - n_sparse / n_dense)``
    (where ``n_sparse`` and ``n_dense`` are mean completed step counts per live
    offset), then refines twice via the diagonal of the Parzen kernel already in
    state: ``IV_1 = diag(K(H_0)) -> H_1`` and ``IV_2 = diag(K(H_1)) -> H_2``.
    Explicit ``iv_floor`` in ``(0, 1]`` uses
    ``max(iv_ts, iv_floor * iv_sparse)`` directly (or raw ``iv_sparse`` at
    ``1.0``). Varying ``jitter`` between 1 and 4 moves estimates by under 0.5%.

    **Pre-averaging bias correction.** ``theta`` sets ``k_n`` alone; the bias
    correction reads ``k_n / sqrt(n)`` over the block's actual ``n`` rows.
    Dividing by ``1 - b`` restores the ``b`` fraction of integrated covariance
    removed alongside noise (without it, estimates average ``0.84x`` truth at
    ``k_n = 6``).

    **Clock breaks inside a block.** Gaps past ``gap_cap`` and session changes
    split a block into independent stretches so no lagged product or subsampled
    grid crosses a break (under ``session_gap="reset"``, a session change starts
    the block over). Each stretch forms jittered endpoints only from observations
    already in state: ``2 * jitter`` returns yield both ends, ``2 * jitter - 1``
    yield one combined return, and shorter stretches yield none. ``rcov_n``
    totals effective returns across stretches (``n - 2 * jitter + 2`` per
    kernel stretch, ``n - k_n + 2`` per pre-averaging stretch).

    **What each row's covariance measures.** ``S / D`` is Kristensen's (2010)
    kernel estimate of the spot covariance with a one-sided exponential kernel.
    ``x x'`` has mean ``C * dt`` when the covariance is ``C`` per unit of clock,
    so ``D``, the clock the returns cover, makes ``S / D`` unbiased on any
    spacing. The relative variance of a variance is ``V / D^2``, near ``q / h``
    under ``"plain"`` and ``(q + 2 * m) / h`` under ``"lag1"``, where ``m`` is
    the mean step and ``q`` the mean squared step over ``m``.

    **Price noise at each row.** A price observed with an error of variance
    ``w`` adds ``2 * w / m`` to a ``"plain"`` variance. The lagged products of
    ``"lag1"`` (Zhou, 1996) take out all but the newest observation's error,
    which leaves about ``w / h``. Lengthen ``h`` or thin the ticks where that is
    not small: at a fixed ``h``, ever more frequent ticks add noise and do not
    make ``"lag1"`` more accurate.

    **Choosing the bandwidth.** A longer bandwidth averages more
    returns and lags further behind. If the log variance moves by ``v`` per
    square root of a clock unit, the squared error is least near
    ``h = sqrt(2 * q) / v`` under ``"plain"`` and
    ``h = sqrt(2 * (q + 2 * m)) / v`` under ``"lag1"``, and it is flat around
    there. The rule of Figueroa-Lopez and Wu (2024) estimates the same trade-off
    from a first pass over the period. A stream has no such pass, and an estimate
    of ``v`` from one pass moved the bandwidth by a factor of ten either way with
    the pilot it started from, so the value is yours to give. To compare several,
    put one spec per bandwidth in the bank and score each row's covariance
    against that row's own return.

    **What is withheld.** ``V < D^2`` asks that a variance's standard error be
    smaller than the variance. It fails on the first rows, on the rows after a
    gap many bandwidths long, and always when ``spot_bandwidth`` is about one
    step (``"plain"``) or two steps (``"lag1"``) or less on a regular clock.
    ``withheld_reason`` is then ``not_identified``.

    **Which returns enter.** The first return of a stream or group, and the
    first after a clock break or a late row that was skipped, covers an unknown
    length of clock, so it is left out. A row skipped for a null return still
    dates the next one, and is paired with nothing. Rows at one stamp add their
    products and no clock. To drop one return, set it to null: a row of weight
    ``0`` counts as absent, so the next return is read as covering its step too.

    **Clipping at each row.** ``"lag1"``'s matrix can have negative eigenvalues,
    especially with many features and a short bandwidth. Clipping them
    (``psd=True``) improves the matrix as a whole while biasing diagonal
    variances upward when bandwidth is short relative to dimension; with many
    features, prefer a longer ``spot_bandwidth``, ``spot_kind="plain"``, or
    ``psd=False`` if unbiased diagonals matter more than positive
    semi-definiteness.
    """
    model: dict[str, Any] = {
        "type": "rcov",
        "kind": kind,
        "kernel": kernel,
        "bandwidth": bandwidth,
        "jitter": jitter,
        "theta": theta,
        "psd": psd,
        "block_rows": block_rows,
        "max_bandwidth": max_bandwidth,
        "preavg_rows": preavg_rows,
        "noise_stride": noise_stride,
        "iv_stride": iv_stride,
        "iv_floor": iv_floor,
    }
    # Written only when given, as the Rust spec leaves them out when absent.
    if spot_bandwidth is not None:
        model["spot_bandwidth"] = spot_bandwidth
    if spot_kind is not None:
        model["spot_kind"] = spot_kind
    targets = _mirror_target(name, "rcov", features, common, "its covariance is of")
    out = _common(name, model, targets=targets, features=features, **common)
    if theta is not None and preavg_rows is not None:
        # Inert, since the window is all `theta` sets: it was accepted and
        # ignored through 1.x, and is refused.
        raise ValueError(
            f"{_who(name)}: theta={theta!r} has no effect beside preavg_rows, which fixes the "
            "pre-averaging span theta would set. Leave theta out."
        )
    return out
