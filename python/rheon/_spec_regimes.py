"""The regime and realised-covariance builders, :func:`hmm` and :func:`rcov`:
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
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """A Gaussian hidden Markov model of the features, filtered one row at a time.

    Use it to ask which regime the stream is in: a transition matrix carries
    what the rows before have shown into each row's answer. Use
    :func:`ew_class` instead to ask which labeled class a row looks like, when
    a column names each row's class.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``half_life``, ``gap_cap``, ``min_weight`` and ``group``, are in
    :mod:`rheon.spec`. This model reads ``features`` and takes no
    ``targets``. ``fit_intercept`` has nothing to act on, as there is no
    regression, and each switch that reads residuals is refused, as is
    ``emit_feature_health``. ``min_weight``
    withholds what is reported, never what is learned: a row below it moves
    the filter and shows nulls. This model's own:

    ``n_components``
        The number of hidden states, from 2 to 1,024, and required.
    ``precision_prior``
        A ridge on every state's covariance, in the features' squared units,
        finite and above 0. It is required here as it is for
        :func:`ew_class`: a state's centered co-moments start at zero, a zero
        matrix has no density, and every row is predicted through each
        state's inverse. Under ``covariance_type`` ``"full"``, ``"diag"`` or
        ``"spherical"`` with ``learn = True`` each state's covariance forgets
        toward a prior instead (``prior_rows``), and this ridge stands in for
        that prior only where every feature's pooled variance is 0. Under ``"tied"``, and with
        ``learn = False``, it is the ridge. Keep it small against the data's
        scale: with states given and not learned, a ridge of 1.0 on data whose
        variance is about 1.0 halves every correlation.
    ``covariance_type``
        ``"full"`` (the default, the one shape that sees a regime's
        correlation between features), ``"tied"``, ``"diag"`` or
        ``"spherical"`` (one scalar isotropic variance per state).
    ``learn``
        Whether the states and the transition counts move with the rows.
        Defaults to ``True`` (or ``False`` when ``params=""``). ``False``
        with no states given is refused: there would be nothing to filter
        with.
    ``params``
        Subset of ``"tmc"`` naming which components learn on each row:
        ``"t"`` for transitions, ``"m"`` for state means, ``"c"`` for state
        covariances, or ``""`` to learn nothing. ``'s'`` is refused because
        the initial state distribution is fixed uniform (``1 / n_components``).
        Refused when conflicting with ``learn``, and ``'t'`` is refused beside
        ``tvtp_coef``.
    ``means_weight``
        Prior weight in rows on given ``means`` (finite and above 0,
        default 1.0). Requires given ``means`` and ``covs`` with means
        learning enabled. With given means ``m0`` each state's mean is
        ``(means_weight * m0 + sum(gamma * x)) / (means_weight +
        sum(gamma))``, ``gamma`` the state's posterior weight on each row,
        so at 0 the first learned row would replace every state's mean:
        hmmlearn's batch default of 0 is refused here.
    ``covariance_prior``, ``covariance_weight``
        Conjugate covariance prior and its weight in rows (matching
        ``hmmlearn``'s Gaussian M-step at ``half_life = float("inf")``).
        Mutually exclusive with ``prior_rows`` and requires covariance
        learning enabled.
    ``smooth_lag``, ``max_state_bytes``
        Enable fixed-lag smoothing at lag ``smooth_lag`` learned rows (at
        least 1), adding ``smoothed_state<j>`` and ``smoothed_for`` (clock
        dtype) to the output struct without feeding smoothed states back into
        filtering. Under ``embargo``, one arriving row can release zero, one
        or many held rows, so ``smoothed_state<j>`` becomes ``List(Float64)``
        and ``smoothed_for`` becomes ``List(<clock>)``, holding one element
        per emitting release in release order (null when zero releases
        emitted). ``max_state_bytes`` caps a group's smoother bytes
        (default 262,144, at most the bank's ``max_total_bytes``), which are
        ``8 * k * (2 * lag + 2) + 16 * lag``, and ``8 * k**2 * lag`` more under
        ``tvtp_coef``, whose ring keeps each row's matrix. It caps a
        ``warm_span``'s rows as well: one cap for every part of a group's
        state.
    ``smooth_span``
        Fixed-lag smoothing on the clock, a span ``D`` of clock units (a
        duration on a temporal clock) in place of ``smooth_lag``: each
        learned row ``n``, at clock ``p(n)``, gets the smoothed state
        probabilities ``gamma_n`` given every row learned before the clock
        reached ``p(n) + D``, by one backward pass from the newest of them,
        ``beta_{s-1} ~ Pi_s (f_s * beta_s)`` and ``gamma_n ~ alpha_n *
        beta_n``. A value is written once, on the first row of weight above 0
        at least ``D`` past ``p(n)``, read before that row, so
        ``smoothed_state<j>`` and ``smoothed_for`` are lists on every row,
        null where no span closed. ``D`` counts the clock the model ages by,
        not the clock column's: each step counts at most ``gap_cap``, and a
        session change counts ``session_gap``. On a row clock it gives
        ``smooth_lag = D - 1``'s values one row later. A break or reset
        (``session_gap="reset"`` or a step-back reset) closes the rows still
        open and writes them with the rows learned so far. Under ``embargo``
        ``D`` must be longer than the embargo. The ring is checked against
        ``max_state_bytes`` as rows go in, ``16 * k + 40`` bytes a row (and
        ``8 * k**2`` more under ``tvtp_coef``), a row's stamp included: about
        2,977 rows of three states under the default cap.
    ``transition_prior``, ``transition``
        The Dirichlet pseudo-count per cell (default 1, finite and at least
        0), and an ``n_components x n_components`` matrix whose rows are
        distributions, to spread that mass over instead of flat, so the given
        matrix is the prior mean. A row with no counts is that mean, the
        given matrix or uniform, ``transition_prior = 0`` included. The prior
        pulls harder than its count suggests, and under
        ``transition_prior = 0`` a state the first rows do not favor can get
        no count (*The transition prior* in Notes). Both are refused beside
        ``tvtp_coef``, which learns no count.
    ``means``, ``covs``
        The states given outright: ``means`` is ``n_components x d`` and
        ``covs`` is ``n_components`` matrices of ``d x d`` (``d`` the number
        of features), both flattened row-major, finite, and given together;
        under ``"spherical"`` ``covs`` is ``n_components`` positive variances,
        one a state.
        With them there is no warm-up. Each ``covs`` block must be symmetric
        and positive definite, and the pair enters at one row's weight. So
        under ``learn = True`` the stream washes the given means out as it
        would one row, within about one half-life, and under
        ``learn = False`` the states are held exactly. Under ``"full"``,
        ``"diag"`` and ``"spherical"`` with ``learn = True`` the given
        covariances are also each state's prior, worth ``prior_rows`` rows for as long as the model
        runs (*The update* below). Pass them where the regimes differ in
        their covariance alone (*A regime in the covariance alone* in
        Notes).
    ``warm_rows``, ``init``, ``seed``
        Without given states, the first ``warm_rows`` learned rows (default
        1,000, or ``n_components`` where that is more, and at least
        ``n_components``) are held to seed the states from.
        :func:`kmeans`' ``init`` (``"lloyd"`` by default, or ``"first"``,
        ``"farthest"`` or ``"k-means++"``) chooses centers among them with
        ``seed`` (default 0, at least 0). ``None`` is 0, so a run seeds the
        same states every time. The held rows are then replayed through
        those centers as hard assignments. A group with fewer rows than that
        never seeds, and every field but ``weight_sum``, ``settled_frac``,
        ``withheld_reason`` and ``coef`` stays null. The held rows must hold every
        regime, several times over (*Seeding* in Notes). With ``means`` and
        ``covs`` given nothing is seeded, and the three are refused.
    ``warm_span``
        The warm-up over a span of the clock in place of ``warm_rows``: the
        learned rows from the first through the first row at least
        ``warm_span`` after it, once they are at least ``n_components``. A
        number of the clock's units, or of rows where the spec has no
        clock, or a duration such as ``"1h"`` on a temporal clock; finite
        and above 0. The span is read off the rows' exact stamps, and a row
        of weight 0 is no row of it, so on a clock of one unit a row it holds
        ``warm_span + 1`` rows: the seeding of ``warm_rows = warm_span + 1``,
        to the bit. The data decides how many rows that is, so they are held
        to ``max_state_bytes`` (256 KiB where not given) as they come: past
        half of it a warning, once a group, and a chunk whose rows would
        pass it is refused whole, naming the group and the bytes. Refused
        beside ``warm_rows`` and beside given states.
    ``prior_rows``
        How many rows of weight the prior each state's covariance forgets
        toward is worth, under ``covariance_type`` ``"full"``, ``"diag"`` or
        ``"spherical"`` with ``learn = True``: finite and above 0, by default
        the number of features. The prior is the features' pooled
        within-state covariance under ``"full"``, their pooled variances under
        ``"diag"`` and ``"spherical"``, or, with ``covs`` given, each state's
        given covariance (*The update* below). A larger value pulls every state's
        covariance harder toward it, and a returning state's first rows read
        it the more. Refused under ``"tied"`` and with ``learn = False``,
        which take no prior.
    ``exog_tvtp``, ``tvtp_coef``
        A column named by this parameter, as ``weight`` is, which need not
        be in ``features``, whose value ``z_t`` drives the matrix instead: ``Pi_kl(t) =
        softmax_l(A_kl + B_kl z_t)`` from the fixed ``tvtp_coef = [A, B]``, each
        ``n_components x n_components`` flattened row-major. The two are given
        together. The count-based learning is off under it, and ``A`` and ``B`` are
        fitted elsewhere. A row whose ``exog_tvtp`` is null or not finite is
        filtered with ``z = 0``, the base transition, and is otherwise an ordinary
        row. :meth:`rheon.polars.ModelBank.predict` reads the column too.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields, all but ``coef`` read before the row is learned,
    so they are safe as features for that same row. `docs/OUTPUTS.md#hmm
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#hmm>`_
    gives each field's type and when it is null:

    ``filtered_state<j>``, ``predicted_state<j>``
        The filtered probability of each state the rows before left (uniform
        before the first), and the probability predicted for this row from
        it.
    ``state``
        The most likely state under the predicted probabilities.
    ``loglik``
        The row's log-likelihood under the predicted mixture: low on a
        surprising row.
    ``weight_sum``
        The weight the model has accumulated before the row and before the
        row's own decay.
    ``settled_frac``
        How far the model had come toward its steady state under decay
        before the row, null where nothing decays.
    ``withheld_reason``
        Why the row's fields were withheld, null where they were not:
        ``below_warm_rows`` on the rows held to seed the states from, and
        ``below_min_weight`` on a row whose ``weight_sum`` is below
        ``min_weight``, which takes precedence where both hold.
    ``coef``
        The state means after the row is learned, one row per state, each
        one entry per feature (:func:`coef_index`). It reads zeros on the
        held rows before the last. The last held row reads the seeded means,
        since the states are seeded when it is learned.

    Until the states are seeded, every field but ``weight_sum``,
    ``settled_frac``, ``withheld_reason`` and ``coef`` is null. A row whose
    state densities cannot be evaluated is counted in
    :meth:`rheon.polars.ModelBank.solve_failures` and leaves the filter where
    it stands. Each seeding run that stopped at its iteration cap is counted
    there too.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), ``TypeError`` for
    ``targets``, and ``ValueError`` naming the problem for:

    - an ``n_components`` outside 2 to 1,024, a ``precision_prior`` or a
      ``prior_rows`` not finite or not above 0, and a ``transition_prior``
      below 0 or not finite;
    - ``prior_rows`` under ``covariance_type = "tied"`` or with
      ``learn = False``;
    - a ``covariance_type`` other than ``"full"``, ``"tied"``, ``"diag"`` or
      ``"spherical"``, and an ``init`` other than its four words;
    - ``learn = False`` without states;
    - ``means`` without ``covs`` or the reverse, either of the wrong shape or
      not finite, or a ``covs`` block that is not symmetric and positive
      definite;
    - a ``transition`` that is not ``n_components x n_components`` or has a
      row that is not a distribution;
    - a ``warm_rows`` below ``n_components``, and a ``seed`` below 0;
    - ``exog_tvtp`` without ``tvtp_coef`` or the reverse, and a
      ``tvtp_coef`` whose ``A`` and ``B`` are not
      ``n_components x n_components`` or hold a value that is not finite;
    - ``transition`` or ``transition_prior`` beside ``tvtp_coef``, and
      ``warm_rows``, ``init`` or ``seed`` beside given states;
    - a switch that reads residuals, such as ``emit_sigma``,
      ``emit_metrics`` or ``conformal``, and ``emit_feature_health``.

    .. rubric:: The update

    Hamilton's filter, one row at a time. Before the row, from the filtered
    ``p`` the previous row left (uniform before the first), with ``mu_l`` and
    ``Sigma_l`` state ``l``'s mean and the covariance the row reads, ``Pi``
    the transition matrix and ``x`` the row's features:

    .. code-block:: text

        p1_l   = sum_k p_k * Pi_kl                     the predicted state
        f_l    = N(x | mu_l, Sigma_l)                  the state's density
        loglik = log sum_l p1_l f_l                    the row's log-likelihood
        p_l   <- p1_l f_l / sum                        the filtered state

    Each state's running sums then take the row at weight ``w * p_l``, ``w`` the
    row's weight. The responsibilities sum to ``w``, so ``weight_sum`` follows
    the same recursion as in every model. The transition matrix is learned from
    the filtered joint of consecutive states. ``tau_kl`` is cell ``kl``'s
    Dirichlet pseudo-count: ``transition_prior``, or
    ``transition_prior * n_components * transition_kl`` with
    ``transition`` given. So a never-visited row of ``Pi`` is still a
    distribution, and a row with no counts and no pseudo-count
    (``transition_prior = 0``) reads ``transition``, or a uniform row
    without it.
    ``λ = 0.5 ** (Δclock / half_life)`` is the row's decay (``lam ** Δclock``
    under ``lam``). ``Δclock`` is the clock's step since the last row the
    model did not skip, capped at ``gap_cap``, or
    ``session_gap`` at a session change:

    .. code-block:: text

        N_kl <- λ * N_kl                               the row's decay, before the read
        Pi_kl = (N_kl + tau_kl) / sum_l (N_kl + tau_kl)   the matrix the row reads
        xi_kl = p_k(t-1) Pi_kl f_l / sum over all pairs
        N_kl <- N_kl + w * xi_kl

    Each state keeps its weight ``W_l``, its means and its mean-form
    co-moments ``M_l``, which take the row as :func:`ew_cov`'s do, with
    ``a = W_l / (W_l + w p_l)``, ``b = w p_l / (W_l + w p_l)`` and ``delta``
    the row's deviation from the state's mean before the row:
    ``M_l <- a M_l + a b delta delta'``, ``W_l <- W_l + w p_l``.

    Under ``"tied"``, and with ``learn = False``, the states' weights and
    co-moments decay with the row before it is learned, and ``Sigma_l =
    M_l + omega_l I``, with ``omega_l`` the ``precision_prior`` ridge as it
    has decayed with the state's data (``"tied"`` pools the states' ``M_l``
    by weight).

    Under ``"full"``, ``"diag"`` and ``"spherical"`` with ``learn = True``,
    each state's covariance forgets toward a prior instead: stabilized
    forgetting (Kulhavý and Zarrop, "On a general concept of forgetting",
    1993), which flattens the posterior toward a prior where exponential
    forgetting flattens it toward nothing. With ``P0 = prior_rows`` and
    ``Psi`` the prior's target:

    .. code-block:: text

        W_l    <- λ * W_l                              the row's decay, before the read
        Sigma_l = (W_l M_l + P0 Psi) / (W_l + P0)
        W_l    <- W_l + w p_l,  M_l <- a M_l + a b delta delta'   the row learned

    A prior worth ``P0`` rows stays worth ``P0`` rows, so a state that has
    won no rows for a while reads a broad density near ``Psi``, where under
    the decaying ridge it collapsed onto its first row back. A zero weight
    row and the gap it sits in read alike. With no decay ``Sigma_l`` is
    scikit-learn QDA's ``reg_param`` shrinkage toward ``Psi``, with
    ``reg_param = P0 / (W_l + P0)``.

    Under ``"full"`` ``Psi`` is the features' pooled within-state
    covariance, ``diag(sqrt(psi)) R diag(sqrt(psi))``, with ``psi`` their
    pooled variances and ``R`` their pooled correlation: Friedman's
    regularized discriminant analysis (1989), the matrix ``"tied"`` reads,
    and scikit-learn's ``BayesianGaussianMixture`` ``covariance_prior``. A
    diagonal target shrank every correlation by the prior's share, the one
    all regimes share (a common factor) included. On two regimes in 8
    features correlated at 0.8 within each, apart along the contrast and
    seeded at their true labels, ten streams of 4,000 rows at a half-life of
    30 put 0.93 of the rows in their true state, where the diagonal target
    put 0.51; with the features independent the two are the same. Under
    ``"diag"`` ``Psi = diag(psi)``, and under ``"spherical"`` ``psi I``,
    ``psi`` one variance for every feature.

    ``psi`` and ``R`` follow the rows' deviations from the states' means
    before the row, weighted by the filtered state, at ten times the
    half-life (``s`` and ``S`` start at the seeded states' variances and
    covariances pooled by weight, and ``V`` at their total weight). Each
    deviation is clipped at ``sqrt(c psi_i)``:

    .. code-block:: text

        e_i   = sum_l p_l (x_i - mu_li)^2,   E_ij = sum_l p_l (x_i - mu_li)(x_j - mu_lj)
        r_i   = min(1, sqrt(c psi_i / e_i))               c = 5.646
        V    <- λ^(1/10) V + w
        s_i  <- s_i + (w / V) (r_i^2 e_i / κ - s_i)        κ = 0.96862
        S_ij <- S_ij + (w / V) (r_i r_j E_ij / κ - S_ij)   under "full"
        psi_i = max(s_i, 2^-100 max_j s_j)                precision_prior where every s_i is 0
        R_ij  = V / (V + P0) * S_ij / sqrt(psi_i psi_j)

    The scale is shared by every state and remembered ten times longer than
    the data, so one row may move it by at most ``c psi`` a feature: Huber's
    winsorized scale, ``c`` where a winsorized normal variance keeps 95% of
    its efficiency and ``κ = E[min(Z^2, c)]`` making it consistent. One row
    at ``(1000, 1000)`` among rows of variance 1 took ``psi`` to 500 without
    the clip and to 0.95 with it. A sudden lasting change of scale is taken
    up the slower for it, a factor of at most ``1 + (c/κ - 1) w/V`` a row.
    ``R`` is itself an estimate from ``V`` rows of weight, and a matrix read
    from fewer rows than features is singular: the factor ``V / (V + P0)``
    keeps it positive definite, as the states' own prior keeps theirs.

    With ``means`` and ``covs`` given, each state's prior is the covariance
    it was given, ``G_l``, every feature rescaled by how far the rows have
    moved from it:

    .. code-block:: text

        Sigma_l = (W_l M_l + P0 diag(sqrt(psi)) G_l diag(sqrt(psi))) / (W_l + P0)
        e_i     = sum_l p_l (x_i - mu_li)^2 / G_l,ii    in units of the given variances

    with ``s`` started at 1, so a state reads ``G_l`` on the first row, and
    again, at the scale the rows have by then, when it has no data left.
    Given covariances that are the same multiple of the identity for every
    state take the pooled target, as seeded states do. The same diagonal with variances
    that differ keeps its shape, so a variance more than ``2^100`` below the
    largest is read as given rather than lifted to the floor of ``psi``.
    What they say about each regime's shape is
    trusted at ``prior_rows`` rows for as long as the model runs, so given
    covariances of the wrong shape cost a returning state its first rows.

    Under ``"full"`` with 13 features or more, unless ``covariance_prior``
    or ``covariance_weight`` is given (with the covariances learned) or
    ``params`` leaves out ``"m"`` or ``"c"``, each state keeps the
    Cholesky factor of ``Sigma_l`` in place of its co-moments, as
    ``s * L L'`` with the scalar ``s`` kept between 1/4 and 1, and the row
    moves the factor by plane rotations, in time ``d^2``, where the
    co-moments are factorized afresh, in time ``d^3``. The prior's share of
    ``Sigma_l`` changes with ``W_l``, a matrix of full rank no rotation
    adds, so the factor holds the prior as factored, ``F = diag(sqrt(f))
    R_f diag(sqrt(f))``, with ``R_f`` the correlation as factored (``I``
    under ``"diag"``'s target, the given shape with ``covs``). ``f`` decays
    with the data, and both are moved back, every coordinate at once by one
    factorization of each state, whenever any coordinate is more than 1/16
    from its target, or the steps ``w/V`` that move ``R`` have summed to
    1/64 since the last move. With ``W'`` the weight after the row:

    .. code-block:: text

        Sigma_l = s L L' = (W_l M_l + F) / (W_l + P0)
        f_i    <- λ f_i                                every row, with W_l
        f_i    <- (1 + 1/32) P0 psi_i, R_f <- R        when any f_i leaves [15/16, 17/16] P0 psi_i
        s'      = s (W_l + P0) / (W' + P0)             the row learned
        L' L''  = L L' + (a w p_l) / ((W' + P0) s') delta delta'   by plane rotations

    Under ``diag(psi)`` the factor form reads ``Sigma_l`` within 1/16 of the
    prior's share of it: a quadratic form within a factor ``16/15`` of the
    exact one's, and the bound is reached only by a state with no data.
    Under the pooled target each feature's scale is within ``sqrt(1 +/-
    1/16)`` of its target, which is no such bound: where features are
    strongly correlated a thin direction's variance moves more. Over 200
    rows at a half-life of 30 across 13 to 20 features, states correlated
    as the oracle test draws them, filtered posteriors parted from the
    exact recursion by up to 0.27 (by up to 0.050 under
    ``diag(psi)``), and a near log-density by up to 0.33 nats; over 2,000
    rows by up to 0.009. Each move costs a factorization and a layout, and
    at a half-life of ``h`` rows they come about every ``0.135 h`` rows.
    Measured on arm64 with two states, against the exact form at the same
    width, a row of the factor form took 1.12 to 1.26 of its time at a
    half-life of 20 rows at 13 to 32 features, 0.84 to 0.97 at 50, and 0.57
    to 0.83 at 500 and more. Below 13 features the factorization is the
    faster at every half-life, and is kept, and reads the exact recursion.

    .. rubric:: Example

    This code plants two regimes, at -2 and +2, between which a chain
    switches once in 50 rows on average, and prints the share of the rows
    after the warm-up whose ``state`` is their true regime:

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

    - :func:`ew_class`, the same Gaussian densities against labeled classes.
    - :func:`kmeans`, whose ``init`` seeds the states.
    - `docs/REGIMES.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/REGIMES.md>`_,
      regime models measured on streams whose regimes are known.

    .. rubric:: Notes

    **Which regime are we in.** :func:`ew_class` classifies a row against
    labeled Gaussians. This does the same arithmetic with no labels: the
    state is hidden, and a transition matrix carries information from one
    row to the next. That is the difference between "which regime does this
    row look like" and "which regime are we in", and the second is usually
    the question. The densities are Gaussian, as :func:`ew_class`'s are;
    under ``"tied"`` they carry the same decaying ``precision_prior`` ridge,
    and under ``"full"``, ``"diag"`` and ``"spherical"`` a stabilized prior
    in its place (*The update*).

    **The clock.** ``Pi`` applies once per row whatever the clock between
    rows, so a weekend between two rows moves the chain one step. The counts
    decay on the clock but grow by ``w`` per row, so the staying probability
    rises with the rows' density. A row reads ``Pi`` from the counts its own
    clock has decayed, so after a gap that takes them to nothing it reads the
    prior's mean. A row of weight 0 is predicted, learns nothing and moves
    no clock, as in every model.

    **The transition prior.** The prior pulls harder than its count
    suggests. The counts are the filtered joint of consecutive states, read
    through the matrix being learned. A matrix pulled toward the prior mean
    is less sticky, so the filter credits more switches, and the counts
    follow it. The pull was measured on a sticky two-state chain, the states three
    noise standard deviations apart and learned from their true values. At
    ``transition_prior = 10``, 4,000 rows left the matrix 0.088 from the
    truth (the 95th percentile over 50 streams), where the pseudo-counts
    alone would move it about 0.006. The pull still fades with the rows, so
    the estimate is consistent. At the default the 95th percentile was 0.035,
    0.016 and 0.0066 at 4,000, 16,000 and 64,000 rows, about halving with
    each fourfold increase.

    One limit is accepted: under ``transition_prior = 0``
    and ``learn = True`` the counts are only what the rows put there. A state
    the first rows do not favor can get no count, and the learned matrix then
    keeps it out. That needs no extreme separation: on the same chain, 7
    streams of 50 left a state under 10% of the counts, where the chain spends
    a third of its rows in it. None did at 0.1 or above. A prior above 0
    keeps every move possible.

    **Seeding.** The held rows age as ``weight_sum`` does, so the states
    start at the weight ``weight_sum`` says, not at the rows' raw weights. The
    seeding places the states where the held rows are, so a regime absent
    from them gets no state. Merging a regime with a few percent of the
    held rows into another regime's state adds less to the k-means inertia
    than splitting a larger regime removes, so k-means gives the larger
    regime the spare state and the small regime shares one. Learning does not move a
    misplaced state out. Measured on three regimes three noise standard
    deviations apart, each lasting 50 rows on average, over 50 seeds of 5,000
    rows: the worst share of rows in their true state was 0.95 from 1,000
    rows, 0.81 from 500 and 0.46 from 50. The model holds ``warm_rows`` rows
    of ``d`` values until the states are seeded, and the rows it holds report
    nothing.

    **Limits.** A single extreme row can be captured by one state, moving its
    mean far from the data. A state's means are weighted means, which a row
    of zero responsibility leaves as they are, so a state that stops winning
    keeps its mean, and its covariance broadens toward the prior as its
    weight decays (under ``"tied"`` it keeps its spread too). The clip keeps
    such a row out of the other states' prior, not out of the state that
    takes it, and ``prior_rows`` acts on covariances, not on the mean the row
    drags: at 2, 20 and 200 it left the same share of rows in their true
    state. To guard against a captured state, clip the features in the query
    before the bank, or give the states with ``learn = False``.

    **A regime in the covariance alone.** A regime that lives only in the
    covariance needs the covariances to start from. The default seeding is k-means over
    the rows, and zero-mean states differ in nothing k-means can see, so it
    splits the rows by direction and the filter never recovers. On streams
    that stay in one of two zero-mean states, it puts 55% of the rows in the
    true state, the rows before seeding counted as right, and about half of
    the rows after seeding. The same filter given the true ``covs`` put 98%
    there, without learning and when it went on learning alike: each given
    state forgets toward the covariance it was given, so a state that wins
    no rows goes on reading its own regime (`docs/REGIMES.md
    <https://github.com/rheon-dev/rheon/blob/main/docs/REGIMES.md>`_
    §1). Pass ``means`` and ``covs``, or a feature in which the regime is a
    shift in location.
    """
    model: dict[str, Any] = {
        "type": "hmm",
        "n_components": n_components,
        "covariance_type": covariance_type,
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
    ):
        if val is not None:
            model[key] = val
    mirror = _mirror_target(name, "hmm", features, common, "its hidden states are over")
    targets = [exog_tvtp] if exog_tvtp is not None else mirror
    return _common(name, model, targets=targets, features=features, **common)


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
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """A block's realized covariance of the features, robust to microstructure noise.

    Use it for the covariance of returns over each block of a tick stream,
    such as a trading day, where the noise in each price biases a plain
    realized covariance. Use :func:`ew_cov` for running moments that decay
    and are read on every row.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``gap_cap`` and ``min_weight``, are in :mod:`rheon.spec`. This
    model reads ``features``, whose rows are returns: compute them with
    Polars' ``diff()`` in the query before the bank (``.diff().over(by)``
    after :func:`rheon.polars.stream.refresh_time`). It takes no
    ``targets``, and ``fit_intercept`` has nothing to act on, as there is no
    regression. It requires ``group`` and ``group_close``, since the
    estimate rides in the row the close emits. It refuses ``half_life`` and
    ``lam``, since ``group_close`` ends each block and no decay applies.
    ``weight`` is taken only as 0 or 1, since a sum over returns has no
    fractional row, and a zero-weight row moves no clock and enters no ring
    (the recent returns the model keeps to form its lagged products).
    Each switch that reads residuals is refused, as is
    ``emit_feature_health``. This model's own:

    ``kind``, ``kernel``
        The estimator: ``"plain"``, ``"kernel"`` (the default) or
        ``"preavg"``, as *The update* gives them. ``kernel`` takes only
        ``"parzen"``.
    ``bandwidth``, ``block_rows``, ``max_bandwidth``
        ``bandwidth`` is a fixed ``H``. Left out, it is chosen from the
        block, as *Bandwidth* in Notes says, and it needs ``block_rows``: the
        ring has to be sized before the first row, and a block's length is
        known only at the close. ``block_rows`` is a sizing hint, not a
        limit: a longer block runs, its bandwidth clipped to the ring, and
        reports
        ``rcov_bandwidth_used``. ``max_bandwidth`` fixes the ring depth
        itself (default ``ceil(c* block_rows^(3/5))``, ``c* = 3.5134`` the
        Parzen kernel's constant, under the automatic
        bandwidth, the depth at which the noise equals the block's integrated
        variance), and must not cap the ring below a fixed ``bandwidth``. The
        ring's lagged products, ``(ring + 1) * k^2`` doubles for ``k``
        features, are held to 256 MiB before the first row, or to
        ``max_state_bytes`` where that is more. ``bandwidth`` and
        ``max_bandwidth`` apply under ``"kernel"`` alone, and are refused
        under the other kinds. ``block_rows`` also sizes ``"preavg"``'s window.
    ``jitter``
        Observations averaged at each end. Default 2, and ``1`` is no
        jitter. ``jitter`` values from 1 to 4, which Barndorff-Nielsen,
        Hansen, Lunde and Shephard try, move the estimate by under 0.5%.
        ``"kernel"`` only: the other kinds read no ends, and refuse it.
    ``theta``, ``psd``, ``preavg_rows``
        ``"preavg"``'s window scale (default 1.0, finite and above 0), form
        and override. ``theta`` and ``preavg_rows`` are refused under the
        other kinds, which read no window. Under ``"preavg"``,
        ``psd = False`` is the balanced, bias-corrected form (optimal rate,
        not guaranteed positive semi-definite), and ``psd = True`` (the
        default) the longer window ``k_n = ceil(theta * block_rows^0.6)``
        without the bias term. Under every kind, ``psd = True`` clips any
        negative eigenvalue of the estimate, reporting
        ``rcov_psd_repaired``. ``preavg_rows`` fixes ``k_n`` instead of
        deriving it from ``block_rows``: at least 2, and at least 3 under
        ``psd = False``, where a window of 2 leaves nothing once the bias is
        subtracted. A window ``theta`` derives is at least 2, at least 3
        under ``psd = False``, and no longer than ``block_rows``. Beside
        ``preavg_rows``, which fixes the window, ``theta`` has no effect, so it
        is refused there.
    ``noise_stride``, ``iv_stride``, ``iv_floor``
        The strides of two subsampled grids, defaults 1 (every return) and
        20, each at least 1. Under ``"kernel"`` with automatic bandwidth,
        ``iv_stride`` must be greater than ``noise_stride`` so the sparse grid
        is coarser than the dense noise grid and the two grids separate signal
        from noise. The dense grid gives the noise variance ``rcov_omega2``,
        deliberately biased upward as Barndorff-Nielsen, Hansen, Lunde and
        Shephard accept, and the sparse grid gives the integrated variance
        ``rcov_iv_sparse``, each averaged over the stride's offsets. Both are
        reported under every kind. Under automatic bandwidth with ``iv_floor``
        left out (the default), the bandwidth starts from the two-scale
        de-biased variance
        ``(rcov_iv_sparse - 2 * n_sparse * rcov_omega2) / (1 - n_sparse /
        n_dense)`` floored at ``rcov_omega2`` (matching the ring's
        ``xi <= 1`` bound), then refines ``IV`` twice by evaluating the
        non-negative Parzen kernel diagonal on the lagged products already in
        state (*Bandwidth* in Notes). Passing an explicit ``iv_floor`` in
        ``(0, 1]`` replaces that kernel pilot with the fractional floor
        ``max((rcov_iv_sparse - 2 * n_sparse * rcov_omega2) / (1 - n_sparse /
        n_dense), iv_floor * rcov_iv_sparse)`` (or raw ``rcov_iv_sparse`` when
        ``iv_floor = 1.0``). ``iv_floor`` applies only under ``"kernel"`` with
        automatic bandwidth, and is refused under other kinds or beside an
        explicit ``bandwidth``.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record holding ``weight_sum`` alone. `docs/OUTPUTS.md#rcov
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#rcov>`_
    gives its type. The estimate is in the row
    :meth:`rheon.polars.ModelBank.closed_groups` returns when the group
    closes:

    ``rcov``, ``rcorr``
        The covariance and correlation estimates, as the upper triangle,
        row by row: for two features, ``[var0, cov01, var1]``.
    ``rcov_n``, ``rcov_kind``, ``rcov_bandwidth_used``
        The effective returns, the estimator, and the ``H`` used. The
        effective returns are the returns under ``"plain"``; the jittered
        returns under ``"kernel"``, ``n - 2 * jitter + 2`` of a block of
        ``n`` with no clock break; and the pre-averaged terms under ``"preavg"``,
        ``n - k_n + 2`` per stretch.
    ``rcov_omega2``, ``rcov_iv_sparse``
        The noise variance and the sparse integrated variance, per feature,
        from the grids ``noise_stride`` and ``iv_stride`` set. An automatic
        bandwidth reads them.
    ``rcov_iq``
        Per feature, the realized quarticity ``(n / 3) * sum(x**4)`` on the
        sparse grid of ``iv_stride``, averaged over its offsets, with ``n``
        the grid's returns: a proxy for the integrated quarticity, and named
        as one.
    ``rcov_psd_repaired``
        Whether a negative eigenvalue was clipped. Null where the repair
        could not run, an entry that is not finite or an eigendecomposition
        that failed. The matrix is then reported as it stands.

    For a block too short to estimate from, ``rcov`` and ``rcorr`` are null,
    and the other fields say what the block held. ``min_weight`` (default 0)
    withholds them the same way from a block with fewer returns than
    ``min_weight``. A row's
    weight is 0 or 1, so the block's ``weight_sum`` is its count of returns:
    a block of 40 returns under ``min_weight=50`` reports null ``rcov``
    and ``rcorr`` beside its ``rcov_n`` and the noise fields.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), ``TypeError`` for
    ``targets``, and ``ValueError`` naming the problem for:

    - ``half_life`` or ``lam``, and a missing ``group`` or ``group_close``;
    - a ``kind`` other than its three words, and a ``kernel`` other than
      ``"parzen"``;
    - an automatic bandwidth without ``block_rows``, and ``"preavg"`` with
      neither ``block_rows`` nor ``preavg_rows``;
    - a ``block_rows``, ``jitter`` or stride of 0, an ``iv_stride`` at or
      below ``noise_stride`` under an automatic bandwidth, a ``theta`` that is
      not finite or not above 0, and an ``iv_floor`` that is not finite, not
      above 0 or above 1;
    - a ``max_bandwidth`` below a fixed ``bandwidth``, an ``iv_floor`` beside
      a fixed ``bandwidth``, and a ``preavg_rows`` below 2, or below 3 under
      ``psd = False``;
    - a ``bandwidth``, ``max_bandwidth`` or ``preavg_rows`` above
      ``block_rows``, and a ``theta`` whose window is longer than
      ``block_rows``;
    - a ring, window, ``jitter`` or stride above 2^20 (1,048,576), the most
      this model sizes a ring where no ``max_state_bytes`` is written (8
      bytes a return under one), and lagged products past 256 MiB or the
      written cap where that is more;
    - ``bandwidth``, ``max_bandwidth``, ``jitter`` or ``iv_floor`` under a
      kind other than ``"kernel"``, and ``theta`` or ``preavg_rows`` under one
      other than ``"preavg"``;
    - a switch that reads residuals, such as ``emit_sigma``, and
      ``emit_feature_health``.

    And, from a call that learns, ``ValueError`` for a ``weight`` other than
    0 or 1, naming the row.

    .. rubric:: The update

    Each row's returns ``x`` enter the block's sums over lags, and at the
    close the estimator reads them. ``"plain"`` is ``sum(x x')``, which at
    close equals ``n`` times the uncentered second moment of an
    ``ew_cov(lam=1)``, to the bit: the cross-check, and the reference the
    other two are measured against.

    ``"kernel"`` (the default) is Barndorff-Nielsen, Hansen, Lunde and
    Shephard's multivariate realized kernel, with the Parzen weight ``k``
    and bandwidth ``H``:

    .. code-block:: text

        K = sum_{h=-H}^{H} k(h / (H + 1)) * Gamma_h
        Gamma_h = sum_j x_j x'_{j-h},  Gamma_{-h} = Gamma_h'

    The end points are jittered by averaging the first and last ``jitter``
    observations.

    ``"preavg"`` is Christensen, Kinnebrock and Podolskij's modulated
    realized covariance: the returns are pre-averaged over ``k_n`` rows with
    ``g(x) = min(x, 1 - x)``, which averages the noise away. By default
    (``psd = True``) the window is the longer
    ``k_n = ceil(theta * block_rows^0.6)`` and no bias term is subtracted,
    their positive semi-definite form. ``psd = False`` is the balanced
    ``k_n = floor(theta * sqrt(block_rows))`` with the residual bias
    subtracted, and rescaled as their footnote 1 says. Over the block's ``n``
    returns and its ``rcov_n`` pre-averaged terms, with their finite-sample
    ``psi1`` and ``psi2`` (1 and 1/12 in the limit):

    .. code-block:: text

        Ybar_i = sum_{j=1}^{k_n - 1} g(j / k_n) x_{i+j}
        MRC = n / rcov_n / (psi2 k_n) * sum_i Ybar_i Ybar_i'
        b = psi1 / (2 psi2 k_n^2)
        psd = True:   MRC
        psd = False:  (MRC - b * sum_j x_j x_j') / (1 - b)

    .. rubric:: Example

    This code plants two prices whose returns have a variance of 1e-4 a tick
    and a correlation of 0.5, and adds noise to each price. Over the first
    block of 5,000 ticks, whose true variance is 0.5, it prints what the
    default kernel and the plain sum find:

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

    - :func:`ew_cov`, running moments that decay, read before each row.
    - :func:`rheon.polars.stream.refresh_time`, to put the prices of
      several series on one grid before taking returns.
    - :meth:`rheon.polars.ModelBank.closed_groups`, which returns each
      block's estimate.

    .. rubric:: Notes

    **Why it is not the plain sum.** A plain realized covariance over ticks
    is biased by noise (each price is the efficient one plus an error, and
    the error's variance accumulates with every tick) and attenuated by
    asynchrony. Both are estimated away by published estimators that are
    sums over lags, which is exactly what a stream can accumulate. There is
    no decay and no output on a row but ``weight_sum``, because the estimate
    describes a whole block and exists only once the block closes.

    **The kernel.** The Parzen kernel is a positive-definite function, so
    ``K`` is positive semi-definite up to rounding, and 0.97 efficient
    against the quadratic spectral's 0.93. The Bartlett kernel is not
    consistent here and is not offered.

    **Bandwidth.** Left out, ``bandwidth`` is Barndorff-Nielsen, Hansen,
    Lunde and Shephard's
    ``H = ceil(c* xi^(4/5) n^(3/5))`` with ``c* = 3.5134``, averaged over the
    features (and 1 where no feature has one). By default (``iv_floor`` left
    out), an initial bandwidth ``H_0`` is computed from
    ``xi^2 = omega2 / max(iv_ts, omega2)`` using the small-sample two-scale
    variance ``iv_ts = (iv_sparse - 2 * n_sparse * omega2) / (1 - n_sparse /
    n_dense)`` (where ``n_sparse`` and ``n_dense`` are the mean completed step
    counts per live offset of the sparse and dense grids), then refined twice
    by reading the diagonal of the non-negative Parzen kernel already held in
    state: ``IV_1 = diag(K(H_0))`` gives ``H_1`` from
    ``omega2 / max(IV_1, omega2)``, and ``IV_2 = diag(K(H_1))`` gives the
    final ``H``. Passing an explicit ``iv_floor`` in ``(0, 1]`` uses
    ``iv_eff = max(iv_ts, iv_floor * iv_sparse)`` directly (or raw
    ``iv_sparse`` at ``iv_floor = 1.0``).

    **Pre-averaging.** ``theta`` sets the window and nothing else: the bias
    term and its rescaling read theta from the window actually run,
    ``k_n / sqrt(n)`` over the block's own ``n`` rows (the paper's Eq. 7).
    ``sum(x x')`` holds the block's integrated covariance as well as the
    noise, so subtracting ``b`` of it removes ``b`` of the covariance too.
    Dividing by ``1 - b`` restores it, where the undivided estimate averages
    0.84 of the covariance at ``k_n = 6``.

    **Clock breaks in a block.** A gap over ``gap_cap``, or a session change,
    splits the block into stretches: the returns on either side of it are
    not adjacent, and a covariance of adjacent returns is the whole
    statistic. Each stretch is closed as the last one is (leading jitter,
    interior, trailing jitter), and the lagged sums add over stretches, so no
    product pairs two returns across the clock break. The two subsampled
    grids start again at the clock break as well, so no step of ``omega2``,
    ``iv_sparse`` or ``iq`` sums returns across it either. Under
    ``session_gap = "reset"`` a session change starts the block over
    instead, and drops the returns before it. A stretch's leading jittered
    return waits until the stretch has ``2 * jitter`` returns: a stretch of
    one fewer closes with the one jittered return its two jitters make
    together, and a shorter one has none, so a stretch reads the same
    backwards. ``rcov_n`` says how many effective returns there were in
    total. Nothing
    reads a future row: the jittered end point is formed at close from
    observations already in the state.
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
