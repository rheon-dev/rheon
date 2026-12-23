"""The generalized linear model's builder, :func:`glm`: a part of
:mod:`rheon._spec` in a file of its own, keeping that one under
``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents it with the rest.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


@_checked
def glm(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    family: Literal[
        "poisson", "gamma", "binomial", "tweedie", "negative_binomial", "inverse_gaussian"
    ] = "poisson",
    link: (
        Literal["log", "logit", "probit", "cloglog", "inverse", "power", "identity", "sqrt"] | None
    ) = None,
    var_power: float | None = None,
    alpha: float | None = None,
    ridge: float | None = None,
    refit_rows: int | None = None,
    refit_span: float | Duration | None = None,
    max_step: float | None = None,
    refit_budget: float | None = None,
    standardize: bool | None = True,
    solve_every: float | Duration | None = None,
    max_rows_between_solves: int | None = None,
    max_se: float = 1.0,
    se_gate: Literal["log_odds", "probability"] = "log_odds",
    dispersion_confidence: float = 0.95,
    emit_se_eta: bool = False,
    offset: str | None = None,
    exposure: str | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Generalized linear model fitted online by iteratively reweighted least squares.

    Use it when target variance grows with the mean or targets have natural
    bounds: counts (``family="poisson"``), positive amounts (``"gamma"``),
    probabilities or 0/1 targets (``"binomial"``), and non-negative amounts with
    exact zeros such as claims or rainfall (``"tweedie"``). Use :func:`ewridge`
    for ordinary linear mean regression, or :func:`sgd` with ``loss="poisson"``
    or ``"logistic"`` for O(k) per-row gradient steps instead of O(k²) Newton
    steps.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``lam``, ``gap_cap``,
    ``min_weight``, ``group``, ``weight``, and diagnostics) are documented in
    :mod:`rheon.spec`. Each row is one observation from the family, whatever
    its weight; the weight says how much it counts beside the other rows. The
    fit weighs each row's deviance by it, and the standard errors (the ones
    ``max_se`` gates on, ``se_eta``, the error inflation) are the weighted
    fit's own sampling error, which has ``sum(w**2)`` in it: the rows read at
    their weights over their own mean ``u = sum(w**2) / sum(w)`` (decayed),
    so they sum to Kish's size, as in ``ewridge`` and ``rls``, and ``ridge``
    is ``R`` pseudo-rows of that same size. Multiplying every weight by a
    constant therefore moves no fit, no standard error and no gate.
    Two limits follow. A row that stands for ``w`` observations (a proportion
    of ``w`` trials) is still read as one, so its standard errors read about
    ``sqrt(u)`` too wide and the gate opens later; a count over an exposure
    goes in ``exposure``, not the weight, for that reason. And weights that
    vary with the features are read through the one number ``u``: the error
    of a direction the heavy rows favor reads somewhat low.
    ``min_weight`` counts each target's own valid rows.

    ``targets``
        Target columns to fit independently. Any non-null value outside the
        family's valid domain refuses the chunk.
    ``features``
        Feature columns used for prediction.
    ``family``
        Target distribution family: ``"poisson"`` (the default, counts ``>= 0``),
        ``"gamma"`` (amounts ``> 0``), ``"binomial"`` (values in ``[0, 1]``),
        ``"tweedie"`` (``>= 0`` when ``1 < var_power < 2``, ``> 0`` when
        ``var_power > 2``), ``"negative_binomial"`` (counts ``>= 0`` whose
        variance ``mu + alpha * mu^2`` grows faster than the Poisson's, at the
        ``alpha`` given), or ``"inverse_gaussian"`` (amounts ``> 0`` of
        variance ``phi * mu^3``: the Tweedie family at ``var_power = 3``).
    ``link``
        Link function relating ``eta = x' * beta`` to mean ``mu``: ``"log"``
        (default for every family but the binomial), ``"logit"`` (the
        binomial's default), ``"probit"`` (binomial, ``mu = Phi(eta)``, the
        standard normal's distribution function), ``"cloglog"`` (binomial,
        ``mu = 1 - exp(-exp(eta))``: the chance that a Poisson count of mean
        ``exp(eta)`` is not 0, the discrete-time hazard of a proportional-hazards
        model), ``"inverse"`` (Gamma canonical link, ``mu = 1 / eta``),
        ``"power"`` (Tweedie and inverse Gaussian canonical link,
        ``mu = eta^(1 / (1 - p))``, the inverse Gaussian's ``mu = eta^(-1/2)``),
        ``"identity"`` (``mu = eta``, offered for ``"poisson"``, ``"gamma"``,
        ``"binomial"``, ``"negative_binomial"`` and ``"inverse_gaussian"``, or
        ``"tweedie"`` at ``var_power=3``), or ``"sqrt"`` (``mu = eta^2``,
        offered for ``"poisson"``). ``"inverse"``, ``"power"``, ``"identity"``
        and ``"sqrt"`` require ``fit_intercept=True`` and an active refit, and
        withhold predictions whenever ``eta`` leaves the link's open domain
        (``eta <= 0``, or ``eta <= 0`` / ``eta >= 1`` for binomial identity).
    ``var_power``
        Tweedie variance exponent ``p`` (``V(mu) = mu^p``), strictly greater
        than ``1`` and not equal to ``2``. Defaults to ``1.5`` (compound-Poisson
        exact-zero regime). Refused for non-Tweedie families.
    ``alpha``
        The negative binomial's overdispersion ``alpha > 0`` in ``Var(y) = mu +
        alpha * mu^2`` (NB2), given, not fitted: required with
        ``family="negative_binomial"`` and refused for every other family. A
        fit to past data (statsmodels' ``NegativeBinomial``) estimates it.
    ``ridge``
        Positive finite slope penalty ``R`` adding ``sum(R * s_i * beta_i^2 / 2)``
        to the half-deviance (intercept unpenalized), with ``s_i`` chosen by
        ``standardize``, in rows of the weights' own mean size
        ``sum(w**2) / sum(w)`` (decayed alike, so ``R`` itself at weights of
        1). Defaults to ``1.0`` (one pseudo-row per feature). Under
        ``"inverse"`` and ``"power"`` links, ``beta`` scales with ``1 / mu`` or
        ``mu^(1 - p)``, so rescale targets near order 1 or lower ``ridge``.
    ``refit_rows``
        Positive-weight learned rows per target buffered for a one-time exact
        penalized IRLS refit before continuing one-pass Newton updates. When
        both ``refit_rows`` and ``refit_span`` are omitted, an adaptive doubling
        refit runs whenever ``max_state_bytes`` holds at least ``2 * k`` rows
        per target (falling back to ``max_step=1`` otherwise). Set ``0`` to
        disable refitting (refused for ``"inverse"``, ``"power"``,
        ``"identity"`` and ``"sqrt"`` links).
        Explicit counts must fit inside ``max_state_bytes`` upfront. Refused
        beside ``refit_span``.
    ``refit_span``
        Clock-span counterpart to ``refit_rows``, in clock units (rows without a
        ``clock``, or a duration on a temporal clock; finite and positive).
        Buffers rows from the first learned row through the first row at least
        ``refit_span`` later (once at least one row per coefficient is seen) and
        checks memory live against ``max_state_bytes``. Refused beside
        ``refit_rows``. Defaults to ``None``.
    ``max_step``
        Maximum change in ``eta`` permitted on a single learned row (positive,
        or ``float("inf")`` for uncapped). Defaults to uncapped after a refit
        (where the exact penalized-deviance guard still bounds upward log-link
        steps) and ``1.0`` while no refit runs. Setting ``max_step=1.0`` beside
        a refit bounds single-outlier influence on extreme targets.
    ``refit_budget``
        Total memory cap in MiB across all groups' refit buffers (positive, or
        ``float("inf")`` for unlimited; default ``320``). Groups exceeding the
        cap skip refitting (counted in ``bank.summary()``'s ``refit_given_up``)
        and keep a step cap of ``1.0`` under log/logit links. Once all refits of
        a group finish under a finite budget, that group returns its reservation
        so newly arriving groups can refit; if a target in a grouped spec later
        resets after a long clock gap, it starts over with level identification
        and the ``1.0`` step cap rather than re-taking a returned reservation
        (preserving chunk-invariant parallel admission across groups). Pass
        ``refit_budget=float("inf")`` on a grouped spec if you want targets that
        reset after long gaps to arm a fresh refit buffer.
    ``standardize``
        Scale used for each slope's penalty ``s_i``: ``True`` (the default,
        weighted feature variance about the mean, or mean square without an
        intercept, giving shift and scale equivariance plus link-scale
        identification gating on log/logit intercept fits), ``False`` (raw
        squared feature units, matching scikit-learn and statsmodels), or
        ``None`` (uncentered feature mean square, scale-invariant but sensitive
        to uncentered shifts). Constant features take unit penalty ``R`` until
        they vary.
    ``solve_every``
        Clock interval between Fisher-scoring solves, in clock units
        (non-negative; ``0`` steps on every row, ``inf`` never triggers on the
        clock). Defaults to every row. Between solves, rows accumulate curvature
        and guarded scores and trigger an early solve if cumulative leverage
        reaches ``k / 16``. Refused under ``"inverse"``, ``"power"``,
        ``"identity"`` and ``"sqrt"`` links.
    ``max_rows_between_solves``
        Maximum positive-weight rows between solves (at least ``1``). Defaults
        to ``None``.
    ``max_se``
        Maximum allowed link-scale standard error ``SE(eta_hat)`` on a row under
        the identification gate (active when ``standardize=True``,
        ``fit_intercept=True``, and link is ``"log"`` or ``"logit"``). Positive,
        or ``float("inf")`` to disable. Defaults to ``1.0``. Rows exceeding
        ``max_se`` are withheld as ``not_identified`` while still learned,
        unless ``se_gate="probability"`` serves them.
    ``se_gate``
        What decides a row past ``max_se`` of a binomial fit with the logit
        link: ``"log_odds"`` (the default) withholds it, and
        ``"probability"`` serves it where the expected error of its
        probability is under what a log-odds of 0 has at ``max_se`` (0.0937
        nats at ``1.0``; see Notes). It serves more rows whose probability is
        near 0 or 1, and serves many of them wrongly for about three
        half-lives after a signal dies. The probability emitted is the same
        under both. Refused under any other family or link, and where
        ``max_se`` withholds nothing (without ``standardize=True`` beside an
        intercept).
    ``dispersion_confidence``
        One-sided confidence level strictly in ``(0, 1)`` for the chi-square
        upper dispersion bound used by the ``max_se`` gate on Gamma and Tweedie
        families. Defaults to ``0.95``. Higher values reduce early-row
        under-coverage at the cost of longer warm-up withholding.
    ``emit_se_eta``
        Emit ``se_eta_<t>`` containing the link-scale standard error
        ``sqrt(phi * s^2)`` evaluated by the ``max_se`` gate before learning,
        above ``max_se`` on a row ``se_gate="probability"`` serves past it.
        Defaults to ``False``. Refused when the ``max_se`` gate is inactive.
    ``offset``
        Column added to each row's linear index, ``eta = x_tilde' * beta +
        offset``, with its coefficient held at 1: a known part of the row's
        mean on the link's scale. Read as a feature is: a null skips the row
        (all-null outputs, nothing learned, no clock moved). It is known before
        the row's target, so the row's own prediction includes it. Taken under
        every link. Defaults to ``None``.
    ``exposure``
        Column of exposures above ``0`` (time at risk, population, trials of a
        rate) whose log is added to each row's linear index, so under the
        ``"log"`` link the row's mean is ``exposure * exp(x_tilde' * beta)``.
        Read as ``offset`` is, beside it if both are given; a value not above
        ``0`` refuses the chunk. A rate passed as a target over an exposure
        passed as ``weight`` is read as one observation of that weight, and its
        standard errors read about ``sqrt(exposure)`` too wide; as an exposure
        the count is read as a count. Defaults to ``None``.
    ``max_state_bytes``
        Maximum refit-buffer memory per group in bytes (default ``262_144``,
        256 KB; bounded by the bank's ``max_total_bytes``). Fixed ``refit_rows``
        buffers are checked upfront; ``refit_span`` emits a readiness warning
        past half the cap and raises an error past the cap.

    .. rubric:: Output

    One output column named after the spec, containing these fields per row
    (see `docs/OUTPUTS.md#glm
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#glm>`_ for
    full dtypes and null conditions):

    ``pred_<t>``, ``resid_<t>``
        Per-target out-of-sample predicted mean ``mu`` on the target's scale and
        ``y - mu``.
    ``weight_sum``
        Accumulated weight before the row and before its decay.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`). ``withheld_reason`` emits
        ``"not_identified"`` while the level or link-scale SE gate withholds a
        row (or while a fallback start waits for full algebraic rank) and
        ``"outside_link_range"`` if ``eta`` exceeds the link domain.
    ``se_eta_<t>``
        Emitted when ``emit_se_eta=True``: pre-row link-scale standard error
        ``SE(eta_hat)``.
    ``coef``
        Flat ``List(Float64)`` of coefficients on the link scale per target
        (intercept first when ``fit_intercept=True``; :func:`coef_index`).

    Additional fields appear when diagnostic switches are enabled
    (:mod:`rheon.spec`).

    .. rubric:: Raises

    Raises standard spec validation errors (:mod:`rheon.spec`), plus
    ``ValueError`` for invalid ``family``/``link`` pairs, invalid ``var_power``
    (or ``var_power`` outside Tweedie), ``alpha`` missing, not above 0 or
    outside the negative binomial, non-positive or non-finite ``ridge``,
    non-positive ``max_step`` or ``max_se``, ``dispersion_confidence`` outside
    ``(0, 1)``, ``emit_se_eta=True`` without the SE gate,
    ``se_gate="probability"`` outside the binomial logit or without the SE
    gate, invalid or conflicting
    ``refit_rows``/``refit_span`` (including disabled refit or
    ``fit_intercept=False`` on ``"inverse"``/``"power"``/``"identity"``/``"sqrt"``
    links), non-positive ``max_state_bytes`` or ``refit_budget``, negative
    ``solve_every``, ``max_rows_between_solves < 1``, positive ``solve_every``
    on ``"inverse"``/``"power"``/``"identity"``/``"sqrt"`` links, or a target
    outside the family's domain.

    .. rubric:: Update equation

    For each row and target, let ``x_tilde = [1, x]`` (or ``x`` without an
    intercept), ``w`` be row weight, ``lam = 0.5 ** (delta / half_life)``,
    ``V`` the family variance, ``g`` the link, and ``D`` the diagonal slope
    penalty ``R * s_i`` (``0`` on the intercept), and ``o`` the row's
    ``offset`` plus ``ln(exposure)`` (``0`` without either):

    .. code-block:: text

        eta = x_tilde' * beta + o                  (clipped to +/-30 on log/logit)
        mu  = g^(-1)(eta)                          out-of-sample prediction
        W   = 1 / (g'(mu)^2 * V(mu))               Fisher weight
        z   = eta + (y - mu) * g'(mu)              working value
        G   = lam * G + w * W * (x_tilde * x_tilde')
        beta <- beta + (G + D)^(-1) * w * W * (z - eta) * x_tilde

    Under the log link after refitting, any upward step that would push ``eta``
    past ``ln(y)`` is scaled to the exact root ``u in (eta, ln(y)]`` of the
    row's penalized deviance
    ``u - eta + w * q * exp((1 - p) * u) * (exp(u) - y) = 0`` with
    ``q = x_tilde' * (lam * G + D)^(-1) * x_tilde``. The negative binomial's
    upward rows solve theirs,
    ``u - eta - w * q * (y - exp(u)) / (1 + alpha * exp(u)) = 0``. Under
    ``"inverse"``,
    ``"power"``, ``"identity"`` and ``"sqrt"`` links, each post-refit row
    solves its exact proximal global minimum ``u`` inside the link's open
    domain (using pooled deviance when ``w / (w + n) <= 1/16``, ``min(W(eta),
    W(u))`` curvature updates, and curvature rescaling where ``W`` is a power
    of ``eta``) so ``eta`` never steps outside the domain.

    Under the log link of the Poisson, the Tweedie and the inverse Gaussian,
    once a target's start is over, each learned row re-reads the past rows'
    curvature at the fit its step moves to, before the step is solved: every
    row's ``W`` is ``mu^(2 - p)``, and the step moves ``eta`` on the rows'
    Fisher-weighted mean by ``a = s / G'[0, 0]`` (``s`` the row's score, ``G'
    = lam * G`` with the row in it), so ``G <- (1 + a)^(2 - p) * G'`` and the
    step is taken at the penalty over that scale. For the Poisson ``G[0, 0]``
    is then the decayed sum of the targets. The one-pass fit follows the
    decayed maximum-likelihood fit (statsmodels' ``GLM`` with ``freq_weights =
    0.5 ** (age / half_life)``) under a drifting level, where each row's
    curvature kept at the fit that scored it put it several of that fit's
    standard errors away at long half-lives. It is exact for a moving level
    and first order for a moving slope, which keeps a gap of about two of
    those standard errors under a slope that drifts by 1 over four
    half-lives; at short half-lives and low counts, where the term it removes
    is tiny, it adds a little of the level's noise. The Gamma's ``W`` does not
    move with the mean, and the binomial's and the negative binomial's are no
    power of it; theirs stay as each row set them.

    A target whose rows, aged to the row about to teach it, weigh less than one
    of their own and less than that row (after a long gap, or a long run of
    null targets) starts again on that row as a new stream starts, its refit
    armed again where its budget allows, once its start can have served a fit
    and its rows have weighed more than one of their own aged to a later row;
    the row is still predicted from the fit it held. So a stream's first rows
    never start it again, nor any row of a regular stream at a half-life of a
    row or less, whose history never weighs one row. A target started again
    counts its own weight from that row, so the next rows are withheld as
    ``below_min_weight`` until it meets the floor, while ``weight_sum``, which
    the targets share, goes on (``emit_target_weight=True`` writes the
    target's own).

    .. rubric:: Examples

    Fit a Poisson regression with true log-mean ``0.5 + 0.3 * x`` without decay:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(5)
        x = rng.standard_normal(20_000)
        y = rng.poisson(np.exp(0.5 + 0.3 * x)).astype(float)
        pl.DataFrame({"x": x, "y": y}).write_parquet("counts.parquet")

        glm = rp.spec.glm("pois", targets=["y"], features=["x"], half_life=float("inf"))
        bank = rp.ModelBank([glm])
        bank.fit(pl.scan_parquet("counts.parquet"))
        coef = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
        print("true: intercept 0.50, x 0.30")
        print(f"found: intercept {coef['intercept']:.2f}, x {coef['x']:.2f}")

    .. code-block:: text

        true: intercept 0.50, x 0.30
        found: intercept 0.50, x 0.30

    .. rubric:: See also

    - :func:`sgd` with ``loss="poisson"`` or ``"logistic"`` for O(k) gradient steps.
    - :func:`ftrl` for sparse online logistic regression.
    - :func:`ewridge` for linear Gaussian regression.
    - `docs/how-to/fit-a-generalized-linear-model.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/fit-a-generalized-linear-model.md>`_

    .. rubric:: Notes

    **Identification gate and dispersion bounds.** Under ``standardize=True``
    with an intercept and log or logit link, the gate computes
    ``s^2 = rho * x_tilde' * A * x_tilde + (1 - rho) * x_tilde' * A * P * A * x_tilde``
    where ``A = (G + P)^(-1)`` and ``rho = d / weight_sum`` is the decay
    variance share (preserving the prior term under decay so null-target rows
    never open the gate; unseen shifts off a constant feature stay withheld).
    For Poisson and binomial (``phi = 1``), small-count plug-in Fisher
    information is bounded by observed weighted event counts via the trigamma
    variance (``1 / (m - 0.5)`` for Poisson;
    ``1 / (m_1 - 0.5) + 1 / (m_0 - 0.5)`` for binomial) so inflated mean
    estimates cannot understate ``SE(eta_hat)``. For Gamma and Tweedie, ``phi``
    uses the one-sided chi-square upper bound at ``dispersion_confidence`` over
    weighted unit deviances (floored by Pearson dispersion on precise rows, and
    by the exact compound-Poisson zero-fraction dispersion bound when
    ``1 < p < 2``; Tweedie waits for its first positive target).

    **The gate on the probability.** A probability near 0 or 1 hardly moves
    with its log-odds, so it can be well determined where its log-odds is not.
    Under ``se_gate="probability"`` a row with ``s = SE(eta_hat)`` above
    ``max_se`` is served if and only if

    .. code-block:: text

        E[KL(F(Z) || F(eta_hat))] <= R(max_se),   Z ~ N(mu, s^2)
        mu = m + c * (eta_hat - m),   m = A1 / A0,   c = max(0, 1 - A0 / A2)
        A0 <- lam * A0 + w,   A1 <- lam * A1 + w * eta_hat
        A2 <- lam * A2 + w * z^2,   z = (eta_hat - m) / s

    where ``F`` is the logistic function, ``KL`` the excess log loss of serving
    ``F(eta_hat)`` when the true log-odds is ``Z``, and ``R(max_se)`` the same
    expectation at ``eta_hat = mu = 0``, ``s = max_se``. The sums run over the
    rows that teach the target, ``m`` in ``z`` being the mean before the row.
    The pull ``c`` toward the mean is there because extreme log-odds from a thin
    fit are mostly its own error. Measured on simulated streams of 4,000 rows
    whose true probabilities are known (24 a setting; 1 to 10 features,
    half-lives from 5 rows up to none), as the mean excess log loss of the rows
    served:

    - Where the true log-odds spread widely or sit away from 0, it added 2% to
      43% of all rows, at 0.002 to 0.035 nats, against 0.019 to 0.047 for the
      rows the default served.
    - Where the signal is weak and the classes even, it added under 0.5% of
      rows, at 0.11 to 0.17 nats, above the limit.
    - For three half-lives after every slope fell to 0, the rows it added were
      10% to 16% of rows at 1.9 to 2.2 nats, against 0.10 to 0.14 for the rows
      the default served: the fit still holds the old signal, and its extreme
      probabilities are the ones this rule trusts.

    **Algebraic-rank start, fallback withholding, and adaptive refit.** While
    the initial buffer fills on log/logit intercept fits, each target waits
    until its level ``g(y_bar)`` is identified within ``max_se``, then starts
    penalized IRLS as soon as buffered rows reach algebraic rank ``k_total``. If
    the start falls back to a bounded one-pass step (before full rank or when a
    step clips), predictions remain withheld as ``not_identified`` under finite
    ``max_se`` until clean IRLS installs or the refit commits. Adaptive doubling
    checks at ``max(16, 2 * k)`` rows and doubles until ``n_kish >= 16 * edf``,
    ``max_i h_i <= 1/16`` (or 95% at ``<= 1/32``), penalty shares are at most
    ``1/16``, and link-scale errors are within ``0.25`` (plus Pregibon
    leave-one-out stability ``<= 0.25`` on ``"inverse"``/``"power"`` links), or
    until decay drops prior weight below 7.5%, a fade spread over the rows since
    the last check rather than one gap in the clock, or ``max_state_bytes``
    fills.

    **Batch agreement and second-order correction.** Without decay, Poisson and
    binomial subtract the second-order curvature correction
    ``0.5 * mu''(eta) * v`` (clamped to ``v <= 1/16``) from ``y`` to cancel
    frozen-weight Fisher bias. Against statsmodels ``GLM`` and glum across 20
    coefficients, worst gaps were 0.10–0.15 standard errors at 10,000 rows and
    0.023–0.058 at 100,000 rows. Under ``solve_every=25`` on 20 features,
    runtime dropped from 3,674 to 832 ns per row (M4 Pro, two threads) while
    staying within 0.02 standard errors of per-row updates at 10,000 rows.
    """
    model: dict[str, Any] = {
        "type": "glm",
        "family": family,
        "link": link,
        "var_power": var_power,
        "ridge": ridge,
        "refit_rows": refit_rows,
        "max_step": max_step,
        "refit_budget": refit_budget,
    }
    # Written only when given, as the Rust spec leaves them out when absent.
    if alpha is not None:
        model["alpha"] = alpha
    if refit_span is not None:
        model["refit_span"] = refit_span
    # `None`, the first release's penalty, is the key left out, as a spec
    # written then has it.
    if standardize is not None:
        model["standardize"] = standardize
    if solve_every is not None:
        model["solve_every"] = solve_every
    if max_rows_between_solves is not None:
        model["max_rows_between_solves"] = max_rows_between_solves
    # The gate's settings, written only away from their defaults, so a spec
    # (and a bank file) at them is the one written before they existed.
    if max_se != 1.0:
        model["max_se"] = max_se
    if se_gate != "log_odds":
        model["se_gate"] = se_gate
    if dispersion_confidence != 0.95:
        model["dispersion_confidence"] = dispersion_confidence
    if emit_se_eta:
        model["emit_se_eta"] = True
    if offset is not None:
        model["offset"] = offset
    if exposure is not None:
        model["exposure"] = exposure
    return _common(name, model, targets=targets, features=features, **common)
