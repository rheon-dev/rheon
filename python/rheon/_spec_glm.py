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
    family: Literal["poisson", "gamma", "binomial", "tweedie"] = "poisson",
    link: Literal["log", "logit", "inverse", "power"] | None = None,
    var_power: float | None = None,
    ridge: float | None = None,
    refit_rows: int | None = None,
    refit_span: float | Duration | None = None,
    max_step: float | None = None,
    refit_budget: float | None = None,
    standardize: bool | None = True,
    solve_every: float | Duration | None = None,
    max_rows_between_solves: int | None = None,
    max_se: float = 1.0,
    dispersion_confidence: float = 0.95,
    emit_se_eta: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """A generalized linear model, fitted one row at a time by reweighted least squares.

    Use it for a target whose spread grows with its mean, or that has a
    floor or a ceiling: counts (``family="poisson"``), positive amounts
    such as prices, sizes and durations (``"gamma"``), proportions and 0/1
    outcomes (``"binomial"``), and amounts with an exact zero, such as an
    insurance claim or a day's rainfall (``"tweedie"``). The prediction is
    the mean on the target's own scale, so it stays inside the family's
    range. :func:`ewridge` fits the mean as a straight line, and
    :func:`sgd` with ``loss="poisson"`` fits the same Poisson model by a
    gradient step in O(k) time, where this model takes O(k²) a row and a
    Newton step.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``half_life``, ``gap_cap``, ``min_weight``, ``group`` and the
    diagnostics, are in :mod:`rheon.spec`. A row's ``weight`` counts the
    row that many times in the likelihood, as statsmodels' ``freq_weights``
    does, and ``min_weight`` counts each target's own rows in the family's
    range.

    This model's own parameters:

    ``family``
        The target's distribution: ``"poisson"`` (counts, the default),
        ``"gamma"`` (amounts above 0), ``"binomial"`` (values from 0 to 1)
        or ``"tweedie"`` (amounts with an exact zero, at ``var_power``
        between 1 and 2; amounts above 0 above 2). A target value outside
        the family's range is refused with the row named.
    ``link``
        How the mean ``μ`` is read from ``η = x'β``:
        ``"log"`` (``μ = e^η``), ``"logit"`` (the binomial's), ``"inverse"``
        (``μ = 1/η``, the Gamma family's canonical link) or ``"power"``
        (``μ = η^(1/(1 - p))``, the Tweedie family's canonical link). Each
        family takes its own: the Poisson the log, the Gamma the log or the
        inverse, the binomial the logit and the Tweedie the log or the power.
        Default the log, and the logit for the binomial. The inverse and
        power links give a mean only where ``η > 0``: elsewhere the row is
        not predicted. They need the refit and ``fit_intercept``, since
        every coefficient at 0 gives no mean. After the refit each row is
        learned by an exact step that lands its own ``η`` above 0 (*The
        update*).
    ``var_power``
        The Tweedie family's power ``p``, the exponent of its variance
        ``μ^p``: above 1 and not 2. Default 1.5, the middle of the range 1 to 2
        where a Tweedie reads amounts with exact zeros. statsmodels' ``Tweedie``
        defaults to 1.0, the Poisson variance, which ``family="poisson"`` is here.
        Refused for another family.
    ``ridge``
        ``R``, the penalty ``Σ R s_i β_i²/2`` on the slopes beside the sum of
        the rows' half deviances, ``s_i`` each feature's weighted spread
        about its mean over the rows that carry the target (``standardize``
        says which measure), decayed as ``weight_sum`` is, each target its
        own: above 0. So ``R`` is ``R`` pseudo-rows of each feature's own
        size, and the fit of ``x``, of ``1000 * x`` and of ``x + 10_000``
        predict the same. Default 1: one
        pseudo-row, beside a few hundred rows a small share of a standard
        error; it keeps every solve defined before the coefficients are
        determined. The intercept is not penalized, as in glum and
        scikit-learn: a penalty on it pulls a rare event's rate toward 1/2.
        Under the inverse
        and power links the penalty is
        not free of the target's units: ``β`` is on the scale of ``1/μ`` (or
        ``μ^(1 - p)``), so a target in units a hundredth as large has
        coefficients a hundred times as large (``100^(p - 1)`` times under
        the power link), which the same ``R`` pulls toward 0 far harder: at
        3,000 rows of a Gamma, 0.06 standard errors from the unpenalized
        fit with ``η`` near 0.5, 1.1 near 5 and 36 near 50. Scale such a
        target so that ``η`` is of order 1, or lower ``ridge``.
    ``standardize``
        What each slope's penalty is measured in, as :func:`ewridge`'s
        ``standardize``: ``True`` (the default) the feature's weighted
        spread about its mean (its mean square without an intercept), so
        neither a feature's scale nor its level moves the fit; ``False``
        the raw units, ``R`` on every slope, scikit-learn's and
        statsmodels' penalty, which a feature's scale moves. ``None`` is
        this model's first release's penalty, kept so a fit made then
        goes on the same: each feature's mean square about 0, free of its
        scale but not of its level (a feature at ``10_000 ± 1`` is held
        ``10⁸`` times too hard, so center such a feature); a spec written
        as a dict, JSON or TOML without the key, and a bank saved by that
        release, have this form. A feature constant over the rows so far
        has no spread, and its slope takes the unit penalty ``R``, as in
        raw units, until it varies. Under ``True`` the refit's batch fit of
        ``x`` and of ``x + c`` agreed to 5e-14 of a coefficient at shifts up
        to ``10⁴`` spreads (Poisson, 400 rows). The one pass after it
        agreed to 2e-8 of a coefficient at shifts up to ``10⁴`` spreads
        over 3,000 rows, matching ``False`` (4e-8, the uncentered Gram's
        digits): each row solves the fit again at the penalty its features
        moved, leaving the intercept unheld whenever the Gram's intercept
        curvature keeps normal precision.

        Under ``True`` beside an intercept with the log or logit link, a
        prediction is withheld with ``withheld_reason`` ``not_identified``,
        the row still learned, where the fit does not determine it: where
        ``η̂``, its prediction on the link's scale, has a standard error at
        the row above ``max_se``, 1 by default (past
        that, under the log link, the predicted mean's own expectation is off
        by a factor above 1.6487, and its RMS relative error exceeds
        2.2565). The error is read as ``φ s²``, with

        ``s² = ρ x̃'A x̃ + (1 - ρ) x̃'A P A x̃``, ``A = (G + P)⁻¹``,

        ``G`` the rows' information, ``P`` the penalty and ``ρ = d /
        weight_sum`` the share of ``A`` that is sampling variance under decay
        (``d`` the weights' sum with their decay squared; 1 without decay).
        The second term is the penalty's own prior, which answers the
        directions no row has moved: a feature at 3 for 25 rows queried at
        100 reads about ``97² / R``, a guess and not an estimate. Decay does
        not shrink that term, so rows with a null target, which teach
        nothing, never open the gate. A feature with no spread over the
        target's rows has no scale, so a row off its one value is withheld
        whatever ``R``, and a row at it is not. ``φ`` is 1 for the Poisson
        and the binomial; when observed event counts are small, the gate
        bounds plug-in Fisher information by the observed weighted event
        count (using the trigamma variance ``1 / (m - 1/2)`` for Poisson
        and ``1 / (m_1 - 1/2) + 1 / (m_0 - 1/2)`` for binomial) so an
        upward-biased mean estimate cannot understate its own standard
        error. For the Gamma and the Tweedie it is estimated, since
        a limit at ``φ = 1`` would mean another thing on every stream (and
        under the Tweedie depend on the target's units). The estimate is the
        family's own, from each row's unit deviance at the fit before it,
        ``d(y, μ̂) / (1 + W s²)``, each row weighed by the noise's share of
        its predictive variance, ``1 / (1 + W s²)``: a row whose variance is
        mostly the fit's own error, as at the start, says little about the
        noise, and counted whole its low draws read the noise low. The sums
        decay as ``weight_sum`` does and start from the refit's (or the
        level's) own statistic: the Tweedie's mean
        deviance, and the Gamma's ``1/a``, ``a`` its shape's likelihood
        estimate (``ln a - ψ(a) = D/2``, in a closed form). The deviance
        carries what the rows say about ``φ``; a mean of a few squared
        residuals of a heavy-tailed family mostly falls far below its mean.
        Since the gate decides on the estimate, the rows it serves are those
        where the estimate came out low, so it reads the estimate's one-sided
        upper bound, ``φ̃ ν / χ²(ν, 1 - c)`` on the rows' Kish count ``ν``
        at the confidence ``c = dispersion_confidence``, 0.95 by default,
        which grows without limit as ``ν`` falls: no count of rows is waited
        for. Pearson's estimate, ``(y - μ̂)² / (V(μ̂) (1 + W s²))`` over the
        rows whose fit was precise (``φ_U s² ≤ 1/16``), is a floor
        under it: it is consistent where the family's shape is wrong, and it
        sees one far target's damage to the fit, which the deviance does not.
        Measured over 4,000 streams of 120 rows, the bound alone fell under
        the true ``φ`` on at most 1.4% of the rows at any count for the
        Gamma at a coefficient of variation of 2, 2.6% at 1 and 3.6% at 0.5
        (4.5% at 0.90 against its 10%), so it holds its stated confidence
        from the first rows on. On a sparse compound-Poisson Tweedie
        (``1 < p < 2``), where the mean saddlepoint deviance understates
        ``φ`` when zeros dominate, the gate also computes the exact
        compound-Poisson zero-fraction dispersion estimate and its
        chi-square upper bound at ``dispersion_confidence``, taking the
        larger of the deviance bound and the zero-fraction bound. A
        Tweedie's dispersion starts at its first positive target: zeros
        alone fix ``μ^(2 - p) / φ``, not ``φ``, and their deviance falls
        to 0 as the fit follows them down. Until a positive target its rows
        are withheld, and a refit whose rows hold none does not start the
        sums.
        ``max_error_inflation`` and ``emit_error_inflation`` read the first-order
        (delta-method) per-row factor ``sqrt(1 + W(η̂(x)) s²)`` (off by default;
        accurate well inside the link-scale cut, where higher-order log-link
        terms remain small); ``max_se``, ``dispersion_confidence`` and
        ``emit_se_eta`` set and show the gate.
    ``solve_every``, ``max_rows_between_solves``
        How often the fit is solved, as :func:`ewridge`'s: ``solve_every``
        in clock units, or a duration on a temporal clock, at least 0,
        where ``0`` steps the fit on every row and ``inf`` never solves on
        the clock; ``max_rows_between_solves`` the most rows with weight
        between two solves, at least 1. Default: every row, the update
        below. On a schedule the coefficients are held between solves:
        each row is predicted and scored at the last solve's fit, adds its
        curvature to ``G`` and its step, held by ``max_step`` and the log
        link's exact step as on every row but read from the last solve's
        system, to the next solve's. A solve solves the fit again at the
        penalty the features have moved it to and takes the rows' summed
        step: one Fisher-scoring pass over the rows since the last (*The
        solve schedule* in Notes). The schedule starts for a target once
        its level is identified and its refit has run or been given up;
        before that each row steps the fit, as without it. A given
        ``solve_every`` above 0 and below ``1e18`` starts with a first
        period that also solves by weight, as :func:`ewridge`'s does.
        Refused under the inverse and power links, whose row step keeps the
        fit where it gives a mean.
    ``refit_rows``
        The learned rows (each of positive weight, with its target in the
        family's range) after which each target's first rows are fitted to
        convergence, once, as a batch fit does (*The start* in Notes).
        When neither ``refit_rows`` nor ``refit_span`` is given, the model
        uses an adaptive doubling refit whenever ``max_state_bytes`` holds
        at least ``2 * k`` rows per target (``k`` the coefficients, with no
        feature-count cliff): it checks at ``max(16, 2 * k)`` rows and
        doubles until the converged IRLS fit is determined by the rows --
        ``n_kish ≥ 16 * edf`` with ``max_i h_i ≤ 1/16`` (or at least 95% of
        rows at ``h_i ≤ 1/32`` whose information alone gives at least half of
        ``edf``), no penalty's pseudo-row holding more than 1/16 of its own
        coefficient, and under the log and logit links each row's ``η``
        known to within a quarter of a unit (the Poisson's and binomial's
        dispersion 1, Pearson's estimate otherwise) -- or until the rows of
        the last check have kept at most 7.5% of their weight under decay,
        or until the rows ``max_state_bytes`` holds, then commits and frees
        the buffer. Under the inverse and power links no check short of
        that cap commits while one row owns its fit: while dropping the row
        that moves the fit most would move some row's ``ln μ`` by more than
        1/4. A check that does not commit installs its fit, so the
        rows until the next check are learned from it. When ``max_state_bytes`` holds fewer than
        ``2 * k`` rows per target, the default refit is off and ``max_step =
        1`` stands in. ``0`` turns the refit off: each target's level then
        waits, its predictions null and ``withheld_reason``
        ``not_identified``, until its rows identify it -- the targets' mean
        known to a standard error of a quarter on the log scale (the
        log-odds for the binomial), at the Poisson's and binomial's
        dispersion of 1 or at an upper bound of the rows' own -- and the fit
        starts from it by one Fisher-scoring pass of those rows, which a
        refit's start already is. An explicit ``refit_rows``
        holds ``8 * targets * refit_rows * (features + 2)`` bytes until the
        refit runs, at most ``max_state_bytes``: a count past that is
        refused, naming the bytes.
    ``refit_span``
        The same refit over a span of the clock in place of a count of rows:
        each target's rows from its first learned row through the first row
        at least ``refit_span`` after it, once they hold a row per
        coefficient. A number of the clock's units, or of rows where the
        spec has no clock, or a duration such as ``"1h"`` on a temporal
        clock; finite and above 0. The span is read off the rows' exact
        stamps (integer nanoseconds on a temporal clock), and a row of
        weight 0 is no row of it, so on a clock of one unit a row it holds
        ``refit_span + 1`` rows: the refit of ``refit_rows = refit_span +
        1``, to the bit. How many rows a span holds the data decides, so the
        buffers are checked against ``max_state_bytes`` as they fill.
        Refused beside ``refit_rows``. Default none.
    ``max_state_bytes``
        The bytes a group's refit buffers may hold, a count's when the spec is built. Under
        ``refit_span`` the data decides how many rows the buffers hold, so they
        are checked as they fill: the first row to take a group past half of
        it raises a warning, once for the group, naming the group and the
        bytes, and the row that would take it past the cap stops the run
        with an error naming the group and the bytes, the bank having
        learned part of the chunk. Default 256 KB, ``262144``; at most
        the bank's ``max_total_bytes``.
    ``max_step``
        The most one learned row may move its own ``η``, above
        0, or ``inf`` for no cap. Default: none where the refit runs, and 1
        where it does not (*The start* in Notes). ``max_step=1`` beside the
        refit bounds what one far target can do to the fit, at no cost on
        calm data (*A cap after the refit* in Notes).
    ``refit_budget``
        A bound in MiB on the refit buffers of all the spec's groups
        together, above 0, or ``inf`` for none. Default 320. Each new group
        reserves the most its targets' buffers can hold when it first
        appears, and returns it on the row its refit runs, when the buffers
        are freed, or when the group leaves the bank with its refit still
        waiting: dropped by ``drop_groups``, or closed under
        ``group_close="monotone"`` on the next key's first row. A new group
        whose reservation would take those held at its first row past the
        bound gives its refit up and keeps its one-pass fit, which
        ``bank.summary()``'s ``refit_given_up`` counts. Under
        ``restart_after_step_back``, ``session_gap="reset"``,
        ``group_close="session"`` or ``drift_action="reset"``, which can
        start a group's model over and so its refit, a reservation is kept
        while its group is in the bank, and returned when the group is
        dropped or closed, since a group that has left cannot start over.
        Either way which groups refit depends on the order of the rows
        alone, not on the chunking. Under the log and
        logit links such a group's rows are held to the start's step cap of
        1 (or ``max_step``, where smaller) for good; under the inverse and
        power links the exact step learns them from every coefficient at 0,
        held to ``max_step`` alone.
    ``max_se``
        The gate's limit (under ``standardize=True`` beside an intercept,
        with the log or logit link): the largest standard error of ``η̂``,
        the prediction on the link's scale, at the row at which a
        prediction is served; above it the row is withheld as
        ``not_identified`` and still learned. Above 0, or ``inf`` for no
        limit. Default 1. It bounds the prediction's own error, where the
        common ``max_error_inflation`` bounds the error's share of the
        prediction error, ``sqrt(1 + W s²)`` (off by default): a standard
        error of 1 on the log scale puts the predicted mean's expectation
        off by a factor of ``e^½ ≈ 1.6487`` and its RMS relative error at
        ``2.2565``. A smaller limit serves fewer
        rows, each better determined; a larger one serves rows whose mean
        is barely known. ``emit_se_eta`` shows what it reads.
    ``dispersion_confidence``
        The one-sided confidence, strictly between 0 and 1, of the upper
        bound the gate reads the Gamma's and the Tweedie's dispersion at
        (``φ_U`` in ``standardize``'s account). Default 0.95. The gate
        decides on an estimate, so the rows it serves are those where the
        estimate came out low; a bound at a higher confidence undoes more of
        that selection, so the first rows' readings stay true to their
        error, at the price of withholding more of them until their count
        grows. On Gamma amounts at a coefficient of variation of 2 (4,000
        streams of 120 rows), the rows served at a count of 2 to 5 realized
        1.03 times their reading at 0.95 and 1.20 at 0.90, and those at 5
        to 10 0.85 and 0.97, while 0.90 served 2% more of the rows a gate
        knowing ``φ`` serves (90.5% against 88.4%) and served 324 of the
        53,433 rows it withholds, against 85. Past a few hundred rows the
        bound's factor is near 1 at any confidence.
    ``emit_se_eta``
        Emit ``se_eta_<t>``, the standard error of ``η̂`` the gate reads at
        the row, ``sqrt(φ s²)`` (``standardize``'s account), beside each
        prediction served under the gate. Refused without the gate. Default
        ``False``.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields. `docs/OUTPUTS.md#glm
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#glm>`_
    gives each field's type and when it is null:

    ``pred_<t>``, ``resid_<t>``
        Per target: the predicted mean ``μ``, on the target's scale, and
        ``y - μ`` where the target is not null.
    ``weight_sum``
        The weight the model has accumulated before the row and before the
        row's own decay.
    ``settled_frac``
        How far the model had come toward its steady state under decay
        before the row.
    ``withheld_reason``
        Why the row's predictions were withheld, null where they were not.
    ``se_eta_<t>``
        Under ``emit_se_eta``, per target: the standard error of ``η̂``, the
        prediction on the link's scale, at the row, read before the row is
        learned; null where ``pred_<t>`` is, and where the
        prediction is served before the gate reads the row (while the
        target's level waits).
    ``coef``
        Per target, the intercept (unless ``fit_intercept=False``) then one
        entry per feature (:func:`coef_index`), on the link's scale: under
        the log link a coefficient is the log of the factor a unit of its
        feature multiplies the mean by.

    plus the fields of the diagnostics switched on, as
    :mod:`rheon.spec` describes them.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), and ``ValueError``
    naming the problem for:

    - a ``family`` or ``link`` that is not one of its words, or a link the
      family does not take;
    - a ``var_power`` not above 1, or of 2, and one given for a family other
      than the Tweedie;
    - a ``ridge`` not above 0 or not finite, and a ``max_step`` or
      ``max_se`` not above 0;
    - a ``dispersion_confidence`` not strictly between 0 and 1, and
      ``emit_se_eta`` without the gate (``standardize=True`` beside an
      intercept, the log or logit link);
    - a ``refit_rows`` whose buffers would pass ``max_state_bytes``, and the
      inverse or power link with
      ``refit_rows=0`` (and no ``refit_span``) or ``fit_intercept=False``;
    - a ``refit_span`` not finite and above 0, and one beside ``refit_rows``;
    - a ``max_state_bytes`` of 0, and a ``refit_span``
      whose rows pass it, as the rows go in;
    - a ``refit_budget`` not above 0;
    - a ``solve_every`` below 0, a ``max_rows_between_solves`` below 1, and
      a ``solve_every`` above 0 under the inverse or power link;
    - a target value outside the family's range, as the chunk is read.

    .. rubric:: The update

    Per row and target, ``x̃`` is ``[1, x]`` (``x`` without an intercept),
    ``w`` the row's weight, ``λ = 0.5 ** (Δ / half_life)`` the decay over
    the row's clock step ``Δ``, ``V`` the family's variance, ``g`` the
    link and ``D`` the penalty's diagonal, 0 on the intercept and ``R s_i``
    on slope ``i`` (the ``s_i`` of ``ridge``):

    .. code-block:: text

        η = x̃'β                     the fit before the row
        μ = g⁻¹(η)                   the prediction, before the update
        W = 1 / (g'(μ)² V(μ))        the Fisher weight
        z = η + (y - μ) g'(μ)        the working response
        G = λ G + w W x̃x̃'
        β = β + (G + D)⁻¹ w W (z - η) x̃

    ``G`` is per target, since ``W`` depends on the target. Under the log
    and logit links ``η`` is clipped to ``±30`` before ``μ`` is formed.

    Under the log link, on each row the start's cap does not hold (no
    refit, or once it has run), an upward step that would carry the row's
    own ``η`` past ``ln y`` is scaled, as ``max_step`` scales one, so that
    ``η`` lands instead on the one root ``u`` in ``(η, ln y]`` of the row's
    own penalized deviance, ``w f(u) + (u - η)²/(2q)``, ``f`` the half unit
    deviance at ``μ = e^u``, ``p`` the variance power (1 for the Poisson, 2
    for the Gamma) and ``δ`` the step's move of ``η``:

    .. code-block:: text

        h(u) = u - η + w q e^((1-p)u) (e^u - y) = 0
        q = x̃'(λG + D)⁻¹x̃                        before the row
        β = β + ((u - η)/δ) (G + D)⁻¹ w W (z - η) x̃

    Where ``max_step`` scales the same step, the smaller scale wins. Every
    other row takes the step above unchanged.

    Under the inverse and power links, once the refit has run or been given
    up, each row instead minimises its own penalized deviance exactly, ``β =
    argmin w d(y, μ(x̃'b))/2 + (b - β)'(G + D)(b - β)/2`` (``G`` decayed,
    ``d`` the family's unit deviance, and ``D`` holding the intercept by
    ``R`` as well, since this penalty is a pull toward the fit before the
    row, not toward 0). With ``P = (G + D)⁻¹``, ``q =
    x̃'P x̃`` and ``m = 1/(p - 1)`` (``p = 2`` for the Gamma), the row's
    ``η`` moves to the one root ``u > 0`` of ``u - η + (w q/(p - 1)) (y -
    u^(-m)) = 0``:

    .. code-block:: text

        β₁ = β + ((u - η)/q) P x̃
        γ  = (β' (λ G) β / β₁' (λ G) β₁)^(p / (2 (p - 1)))   where w/(w + n) ≤ 1/16, else 1
        G  = γ (λ G) + w min(W(η), W(u)) x̃x̃'                 W(u) alone where η ≤ 0

    Rescaling ``λ G`` by ``γ`` on pooled steps (where the fit knows the
    row's mean, ``w/(w + n) ≤ 1/16``) re-reads the past rows' curvature
    ``W(η) ∝ η^(-p/(p - 1))`` at the new fit ``β₁`` -- preserving the
    Gamma identity ``β' G(β) β = Σ v_i`` -- so a level shift or a diluting
    early outlier after the refit does not lag behind the batch fit.

    The root lies between ``η`` and the link at ``y``, so the step never
    passes the target, and it is above 0 from any ``η``: a target far from
    its mean cannot push the fit out of the link's domain, where the rows
    after it would have no mean and teach nothing. For the Gamma ``u = (a +
    √(a² + 4wq))/2``, ``a = η - w q y``; for the Tweedie it is found by
    Newton's method. ``max_step`` holds ``|u - η|``.

    That pull toward ``β`` is a quadratic in ``η``, and it stays one where
    the fit before the row gives no mean or ``G`` was not built at a batch
    fit of the rows. Where it was (the refit's fit, or an adaptive check's)
    and the fit gives a mean ``μ₀``, the rows' part of the pull, a share
    ``ρ = x̃'PGPx̃/q`` of ``q``, is taken under the family's own deviance,
    as ``n = ρ/(q W(η))`` rows at ``μ₀``, and the penalty's part, ``1 -
    ρ``, as the quadratic it is:

    .. code-block:: text

        u = argmin  w d(y, μ(u))/2 + n d(μ₀, μ(u))/2 + (1 - ρ)(u - η)²/(2q)

    which is the root above at the pooled target ``ȳ = (w y + n μ₀)/(w +
    n)``, with ``w q/(1 - ρ)`` in place of ``w q`` (where ``ρ = 1``, the
    link at ``ȳ``). This form holds only where the row's share of the
    pooled weight is at most a sixteenth, ``w/(w + n) ≤ 1/16``, and ``n`` is
    finite; elsewhere the step is the quadratic's. The quadratic lets the
    curvature ``W(η) = μ^p/(p - 1)²``, which grows without bound as ``η``
    falls, carry one far target's row and the whole fit to the edge of the
    link's domain; the deviance's form moves the row's mean as ``n`` rows
    at the fit's mean allow.

    .. rubric:: Example

    This code fits a count whose log mean is ``0.5 + 0.3 x``, and prints
    the coefficients this model finds beside the truth:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(5)
        x = rng.standard_normal(20_000)
        y = rng.poisson(np.exp(0.5 + 0.3 * x)).astype(float)
        pl.DataFrame({"x": x, "y": y}).write_parquet("counts.parquet")

        glm = rp.spec.glm("pois", targets=["y"], features=["x"], half_life=float("inf"))
        bank = rp.ModelBank([glm])
        bank.fit(pl.scan_parquet("counts.parquet"))  # learn every row, keep no output
        coef = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
        print("true: intercept 0.50, x 0.30")
        print(f"found: intercept {coef['intercept']:.2f}, x {coef['x']:.2f}")

    .. code-block:: text

        true: intercept 0.50, x 0.30
        found: intercept 0.50, x 0.30

    .. rubric:: See also

    - :func:`sgd` with ``loss="poisson"`` or ``"logistic"``, a gradient
      step on the same likelihood in O(k) time a row.
    - :func:`ftrl`, a sparse logistic regression.
    - :func:`ewridge`, the least-squares fit, for a target whose spread does
      not grow with its mean.

    .. rubric:: Notes

    **What the fit is.** Each row takes one Fisher-scoring step on the
    penalized likelihood of every row so far, each past row's curvature
    ``W`` frozen at the fit that scored it. Without decay that is the
    penalized batch fit's IRLS, one row at a time: measured over 5 seeds at
    20 coefficients, the largest gap to statsmodels' ``GLM`` and to glum on
    the same rows, ridge matched, was 0.10, 0.15 and 0.11 standard errors at
    10,000 rows (Poisson, Gamma of shape 2, Tweedie at ``p = 1.5`` and
    dispersion 2) and 0.023, 0.057 and 0.058 at 100,000. Frozen weights
    leave a bias: rows scored while the fit was high carry more weight, so
    each row's expected score is off by ``½ μ''(η) v``, ``v`` the fit's
    variance at the row, and summed over a stream the intercept drifts from
    the batch fit by about ``k ln(n/n₀)/(2 μ̄ n)`` (``k`` coefficients, ``μ̄``
    the mean, ``n₀`` the row the refit committed at). Under the Poisson and
    the binomial, whose dispersion is 1, each row is scored against that
    expected mean instead, ``y − ½ μ''(η) v`` (the second-order term of the
    extended Kalman filter), ``v`` read from the solve the step already
    makes and held to 1/16: at 20 coefficients the Poisson's worst gap fell
    from 0.23 to 0.10 standard errors at 10,000 rows and from 0.13 to 0.023
    at 100,000, and on a stream at 3 coefficients the intercept's mean
    signed gap times ``n`` from 2.88 to about 0 at 8,000 rows. It buys
    agreement with the batch fit and fitted totals that match the observed,
    not a smaller error against the true coefficients, which equals the
    batch fit's either way. The Gamma and the Tweedie take no such term
    (their ``v`` needs the dispersion, which the fit does not keep), so a
    Poisson and a Tweedie at a power just above 1 differ by it. What else
    sets the gap is the curvature of the rows before the refit commits,
    which is why the default refit waits until the rows determine the fit
    (a rare-event stream committed at its first 16 rows stayed 5 to 7
    standard errors off for good).
    Under decay ``G`` decays and the ridge does not: each step's penalty is
    in part one toward 0 that ages as the first row does, and in part a
    pull toward the fits before the row, which vanishes as the fit stops
    moving. So a row of weight 0 moves no
    coefficient, and the fit tends to the decayed likelihood's maximum,
    unpenalized: statsmodels' ``GLM`` with the decayed weights as
    ``freq_weights``. The refit fits its rows at their decayed weights
    under the whole ridge.

    **The start.** Before about ``k`` rows the fit is underdetermined and
    one row can move ``η`` by tens. With no remedy the recursion then runs
    away (a Gamma row scored at a very negative ``η`` has a step of order
    ``y e^|η|``) or sticks (a Poisson row scored at a too-large mean enters
    ``G`` with that mean's weight, and without decay starves its direction
    for good): 34 and 23 of 50 seeds at 20 coefficients. The refit keeps
    each target's first ``refit_rows`` learned rows, fits them to
    convergence by penalized IRLS with step halving from the intercept at
    the link of their mean, and rebuilds ``G`` at that fit. The buffer is
    then freed. While it fills under the log and logit links beside an
    intercept, each target first waits until its rows identify its level
    ``g(ȳ)`` to within ``max_se`` (1 by default, requiring at least two
    effective events for Poisson/binomial counts, so a target in large or
    small units starts at its own scale rather than at ``η = 0``). Once
    identified, penalized IRLS starts from the buffered rows as soon as full
    algebraic rank is reached; if the start falls back to a bounded one-pass
    step (before full rank or when the start clips), predictions are
    withheld as ``not_identified`` under a finite ``max_se`` until a clean
    IRLS start installs or the refit commits. During the wait the recursion
    runs held to a step cap of 1 on its own ``η`` (or ``max_step``, where
    smaller); a row following a step cut by that cap is withheld as
    ``not_identified`` while the refit is pending. The refit replaces
    whatever those rows left. The
    step cap needs no buffer and held every seed too, but without decay its
    capped rows' weights stay in ``G``: its largest gap at 100,000 rows was
    2.9 times the refit's for the Poisson family and 1.8 times for the
    Gamma. Under decay the two are the same.

    **The exact step under the log link.** A downward Fisher step moves
    ``η`` by less than 1, but an upward one grows as ``y μ^(1-p)`` without
    bound as ``μ`` falls, and passes the row's own optimum ``ln y``. So
    once the refit has run, an upward row's ``η`` lands on the root of the
    row's own penalized deviance in ``(η, ln y]``, the step's direction
    kept: the exact minimiser of that row's part of the objective, found by
    a few Newton passes (one ``exp`` and one ``expm1`` each, four or five
    on average). At a variance power of at most 2 every upward row takes
    it, so a row's move rises with its target, where a guard that switched
    on only past ``ln y`` moved a Poisson row by 1.255 for a target of
    3.509 and by 0.945 for one of 3.516; above 2 the row's deviance is not
    convex in ``η`` and only a row whose step would pass ``ln y`` takes it.
    With neither the refit nor a cap, over 100 seeded streams of 300 rows
    at 3 coefficients, the Fisher step passed ``|β|`` 10 on 1, 19, 2, 9, 22,
    38 and 56 of them (Poisson, Gamma, Tweedie at ``p`` 1.2, 1.5, 1.8, 2.5
    and 3); after the default refit, one target 1000 times its draw did on
    23 to 43 of 100. With the exact step none did. It is a floor, not a
    remedy: without a refit the first rows' curvature stays in ``G``, and
    the refit or a cap of 1 is what makes the fit accurate. The logit link
    needs no such step: its score is ``w (y - μ)``, so a step moves ``η``
    by less than the row's own leverage over its weight either way, and
    over 960 seeded streams down to means of ``e^-7`` it passed 10 on
    none.

    **A cap after the refit.** Once the refit has run, nothing caps a
    row's step by default: the target guard keeps any step from passing the
    row's own optimum, and the fit is then the recursion whose answer a
    batch GLM computes. ``max_step=1`` adds a bound on how far any one row
    moves its own ``η``. Under the log link a row's Fisher step moves it
    by that row's own leverage ``h`` times ``y/μ - 1`` (the exact step by
    less), so a row far out in the features or a target many times its
    mean (a count of 1 at a mean of 0.05 is 20 times it) can step past 1;
    the leverages the refit checked are its buffered rows', not later
    ones'. Calm data never meets the cap: over 20
    seeded streams of 4,000 rows at 3 features under the log link, not one
    prediction changed under the Poisson or the Gamma family, and a real
    shift of the mean, 20 times under a half-life of 200 rows, was followed
    as fast, since it arrives as many small steps. Where the cap binds it
    changes what is estimated. With one target 1000 times its draw at row
    2,000, the mean error of ``log μ`` over the next 200 rows fell from 1.08
    to 0.32 (Poisson) and from 0.95 to 0.32 (Gamma), medians over the
    seeds: nearer the truth without the outlier. But the batch fit of the
    rows given, outlier included, is another answer, and at 4,000 rows the
    capped fit was a median 24 standard errors from it where the uncapped
    one was 15 (Poisson), and 0.86 where it was 2.6 (Gamma). Of the caps
    0.25 to 4, the nearest to that fit was 1 or 2 for the Gamma and 2 or 4
    for the Poisson, as the rows after the outlier went on. So the cap is a
    robustness choice with a constant to tune, a bounded influence for each
    row, and not the default.

    **The inverse and power links after the refit.** Each row's exact step
    keeps its own ``η`` above 0, so a target far from its mean no longer
    leaves the rows after it without a mean. Against statsmodels' ``GLM``
    on 16 adversarial streams of 3,000 rows, 20 seeds each, the median seed
    was 0.03 to 0.21 standard errors off on the streams without a far
    target (0.58 at 20 features), and the worst 0.11 to 0.86. With one
    target 1000 times its mean the median seed was 0.8 to 1.6 off and the
    worst 6.2, with at most 16 null predictions after the refit, where the
    Fisher step left 58 standard errors and up to 933 null predictions.
    The recursion keeps each row's curvature at the fit that scored it, so
    a fit that one far row owns lags the batch fit by about ``½ ln(N/n₀)``
    in ``ln μ`` as later rows dilute that row (``n₀`` the rows committed).
    So under these links an adaptive refit commits only while no row owns
    its fit: deleting its most influential row (Cook's distance without the
    dispersion), by Pregibon's one-step deletion, must move no buffered
    row's ``ln μ`` by more than 1/4. On a 3,000-row Gamma stream whose first
    target is 1e6, over 20 seeds, the lag fell from 1.6 at the median and
    14.4 at worst to 0.21. A stream that never stops being owned commits at
    the buffer's cap, and lags from there.

    **The state** is ``k(k+1)/2 + k + 1`` numbers a target, ``features +
    1`` more a target for its features' mean squares and, until a target's
    refit runs, ``features + 2`` numbers a buffered row: ``refit_rows``
    rows, or under the adaptive default as many as ``max_state_bytes``
    holds (256 KB a group by default, all targets together). The buffers are the one part whose size
    is not the model's shape. Each group reserves its cap against
    ``refit_budget`` as the bank first sees it and returns it as its refit
    runs, so the default budget of 320 MiB lets 1,280 groups wait on their
    refits at a time; the rest give theirs up. There is no window: a window
    needs each row in it, stored with the weight it was scored at, refit
    on every row at a cost of passes times rows times ``k²``; statsmodels'
    ``GLM`` on the window's rows would check it. It is left out for that
    cost.

    **The solve schedule.** Without ``solve_every`` each row is a Newton
    step: two factorizations of the ``k × k`` system a row, the fit solved
    again at the penalty the row's features move and the row's own step. On a
    schedule a row costs two triangular solves against the last solve's
    factor and the update of ``G``, and a solve the two factorizations:

    .. code-block:: text

        e = λ e + κ s x̃              each row, s its score at the held fit, κ its guards' scale
        (G + P + H) β' = (G + P_last + H) β       at a solve: the moved penalty
        β = β' + (G + P)⁻¹ e,  e = 0              and the rows' summed step

    ``H`` holds the intercept where ``standardize`` is not ``True`` (or
    where the Gram's intercept curvature has decayed below normal
    precision), and is 0 otherwise, as on every row. Each row's guards read ``q =
    x̃'(G_last + P_last)⁻¹x̃`` from the last solve's factor, the variance of
    the fit that scored it, so the second-order term reads the right one and
    the step caps hold each row as if it stepped alone. The rows' leverages
    there, ``Σ c q``, count the fit's information the rows since the last
    solve hold, in units of which the whole fit holds about ``k``; once they
    reach ``k/16``, a sixteenth of the fit (the adaptive refit's line for a
    determined fit), a solve comes due whatever the clock, as the first
    period's solves by weight do. Without it a burst of 3,000 rows at ``e``
    times the stream's mean inside one period of 50 clock units carried a
    Poisson intercept 0.4 past the truth in one step; with it the intercept
    stood within 0.009 of the per-row path's. Measured against statsmodels'
    batch fit (Poisson, Gamma, and Tweedie at 1.5, 2.5 and 3), a solve every
    5, 25 or 100 rows stood within 0.02 standard errors of the per-row path's
    own gap at 10,000 rows and within 0.004 at 100,000, and on streams with
    a target 1000 times its draw no coefficient passed 10 in 100 seeds a
    family at any cadence, as on every row. The line also bounds the
    rows between solves: at 20 features and a half-life of 1,000 rows it
    falls about every 90 rows. There, at 20 features and a solve every
    25 clock units (about 20 rows), a row took 832 ns where every row took
    3,674 (an M4 Pro, two threads).

    **The spans.** ``half_life``, ``gap_cap``, ``solve_every`` and ``refit_span`` take a
    number (rows, with no clock) or a clock duration, as every spec's do.
    ``refit_rows`` counts rows of positive weight. A count's buffer has a
    size known when the spec is built, and is held to its cap there; a
    span's holds the rows the data puts in it, and is held to the cap as
    they come.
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
    if dispersion_confidence != 0.95:
        model["dispersion_confidence"] = dispersion_confidence
    if emit_se_eta:
        model["emit_se_eta"] = True
    return _common(name, model, targets=targets, features=features, **common)
