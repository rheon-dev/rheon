"""The dynamic correlation model's builder, :func:`dcc`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common

# Every model key of `dcc`'s is skipped when absent (`_SKIPPED_WHEN_ABSENT`),
# kept here rather than in `_spec.py`, which stands at the size a source file
# is held to.
_SKIPPED_WHEN_ABSENT["dcc"] = frozenset(
    {
        "asymmetric",
        "margins",
        "vol",
        "dist",
        "truncation",
        "variance_targeting",
        "margin_warm_rows",
        "margin_warm_span",
        "alpha",
        "beta",
        "gamma",
        "warm_rows",
        "warm_span",
        "max_state_bytes",
    }
)


@_checked
def dcc(
    name: str,
    *,
    targets: TargetList,
    asymmetric: bool = False,
    margins: Literal["garch", "none"] = "garch",
    vol: Literal["garch", "gjr", "egarch", "figarch"] = "garch",
    dist: Literal["normal", "t", "skewt"] = "normal",
    truncation: int | None = None,
    variance_targeting: bool = False,
    margin_warm_rows: int | None = None,
    margin_warm_span: float | Duration | None = None,
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
    warm_rows: int | None = None,
    warm_span: float | Duration | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """The full correlation matrix of several return series, moving every
    row, with the parameters that drive it given or learned online.

    It is dynamic conditional correlation, DCC, or its asymmetric form,
    ADCC. Use it on returns whose correlations change with time, and rise after
    joint falls: each series is standardized by its own GARCH variance,
    and the correlation of each pair is forecast from the rows before it.
    The two or three numbers that drive the recursion are learned one row
    at a time by quasi-likelihood, from a start fitted on the first rows.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``min_weight`` and ``group``, are in :mod:`rheon.spec`. ``half_life``
    or ``lam`` is required, ``half_life="inf"`` for no decay: a decay acts
    on the clock, on the targets ``Q̄`` and ``N̄``, the weight and the
    estimator's gain, so the model tracks a correlation level that drifts.
    The recursion itself steps once per row, however long the gap before
    it. A row's ``weight`` scales its evidence. A row of weight 0, or with
    any target null, steps nothing, and is still read.

    This model's own parameters:

    ``asymmetric``
        The asymmetric model (ADCC), whose correlations also answer joint
        negative returns, through a third parameter ``gamma``. Default False.
    ``margins``
        ``"garch"``, the default: each target is a return series,
        standardized by its own GARCH model (the parameters below, as
        :func:`garch` takes them). ``"none"``: the targets are standardized
        residuals already, from margins fitted elsewhere.
    ``vol``, ``dist``, ``truncation``, ``variance_targeting``
        The margins' process, innovations, FIGARCH lags and variance
        targeting, as :func:`garch` takes them. Refused with
        ``margins="none"``.
    ``margin_warm_rows``, ``margin_warm_span``
        The margins' start, as :func:`garch`'s ``warm_rows`` and
        ``warm_span``. Adaptive doubling from 64 rows by default.
    ``alpha``, ``beta``, ``gamma``
        The parameters, given: held rather than learned. Give ``alpha`` and
        ``beta``, and ``gamma`` for the asymmetric model, or none of them.
        ``alpha + beta`` must be at most ``1 - 1e-4``; with ``gamma``, the
        model holds ``α + β + δ γ`` at that bound as the targets move (see
        the update).
    ``warm_rows``
        The rows the correlation's start buffers before its first fit
        attempt, after the margins' start: the targets are their means, and
        the parameters their batch quasi-likelihood's maximum. They report
        no correlation. At least 1. Default ``max(64,
        next_power_of_two(2 * k))`` rows for ``k`` series, more rows than
        series as a positive definite ``Q̄`` needs. The start requires
        Kish's effective count of the rows above ``k`` with a positive
        definite ``Q̄``; for learned parameters its fit is withheld
        (``withheld_reason`` ``not_identified``) until its likelihood-ratio
        statistic against constant correlation reaches χ² of its
        restrictions at the try's share of a level of 0.001 spent over all
        the tries, ``0.001 / (j (j + 1))`` at try ``j`` (15.2 for
        ``alpha`` and ``beta`` and 17.7 with ``gamma`` at the first try)
        and its parameters are localized. A try that passes both but whose
        projected Newton gain is above ``10⁻⁶`` nats, short of its optimum,
        waits as the start's own warm-up (``below_warm_rows``), and while a
        margin's start is short of its optimum the model reads
        ``not_converged``. The test of localization depends on this
        parameter. Given, it reads the expected
        Fisher standard errors at Kish's count: ``alpha``, ``beta`` (and
        ``δ γ``) each within ``1 / (2 √χ²₁(0.999)) ≈ 0.152``, the shock
        feedback ``α + δ γ`` above 0, and ``SE(ln(1 - P)) ≤ 2``. Left out,
        the start reads the conservative Bollerslev-Wooldridge sandwich
        instead, with the tighter cuts in the Notes, so heavy tails wait for
        the rows they need. A start that fails any check keeps its rows and
        fits again once as many new rows have come as it held: twice its
        rows while ``max_state_bytes`` holds them, then the latest rows it
        holds. No count of tries ends the wait. Under a decay give a
        half-life several times these rows: the rows' weights decay to the
        last, so the evidence a buffer holds stops growing. Refused beside
        ``warm_span``.
    ``warm_span``
        The correlation's start as a span of the clock in place of
        ``warm_rows``: a number of the clock column's units, or a duration
        such as ``"1d"`` on a temporal clock. It closes at the first row at
        or past the span from its first row; a refit waits, as under
        ``warm_rows``, for as many new rows as the try before held.
    ``max_state_bytes``
        The bytes a group's state may hold, both starts' buffers included.
        A spec whose state is past it is refused; a first span is checked as
        the rows go in, warned of once past half of it, and stopped at it.
        A start that waits after a try keeps at most the rows it holds.
        Default 256 KB, ``262144``; at most the bank's ``max_total_bytes``.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields
    in each row. `docs/OUTPUTS.md#dcc
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#dcc>`_
    gives each field's type and when it is null:

    ``var_<t>``
        With margins, per target: the GARCH variance of the row's return
        given the rows before it. Null before the margin's start, and for a
        margin whose start finds no variance process on all the rows
        ``max_state_bytes`` holds of it: that series is then
        standardized by its constant variance, the mean of its squared
        returns before the row, so its pairs' correlations still report.
        If the margin later finds its process, the correlation starts
        afresh after that row, so no fit reads a series standardized two
        ways. A margin whose later try does not converge standardizes
        neither way, and the correlation learns nothing until that
        margin's next try.
    ``corr_<a>_<b>``
        Per pair of targets: their correlation given the rows before the
        row, read before the row is learned. Null before the correlation's
        start, and below ``min_weight``.
    ``loglik``
        The row's Gaussian log-density of its standardized residuals under
        that correlation; null where a target is.
    ``weight_sum``
        Every row's weight before the row, decayed, a row with a null
        target's included (with ``margins="none"`` it steps nothing).
    ``settled_frac``, ``withheld_reason``
        As every model reports them (:mod:`rheon.spec`).
    ``coef``
        After the row: ``alpha``, ``beta`` and, for the asymmetric model, ``gamma``.
        Null before the start of a learned model. :func:`coef_index` names
        them.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`); ``TypeError`` for
    ``features``, which this model does not take; and ``ValueError`` naming
    the problem for fewer than two targets, ``margins`` not one of the words
    above or ``"none"`` beside a margin's parameter, a margin's parameter
    :func:`garch` refuses, some of ``alpha``, ``beta`` and ``gamma`` but not all,
    ``gamma`` without ``asymmetric``, a negative parameter or ``alpha + beta`` past
    ``1 - 1e-4``, a start below its floor or given both ways, and a state
    past ``max_state_bytes``.

    .. rubric:: The update

    With ``z_t`` the row's standardized residuals and ``n_t`` their negative
    parts (``z`` where it is below 0, else 0):

    .. code-block:: text

        Q_{t+1} = (1 - α - β) Q̄ - γ N̄ + α z_t z_tᵀ + γ n_t n_tᵀ + β Q_t
        R_t     = diag(Q_t)^(-1/2) Q_t diag(Q_t)^(-1/2)
        Q̄ ← Q̄ + (w/W) (z zᵀ - Q̄),   N̄ ← N̄ + (w/W) (n nᵀ - N̄),   W ← λ W + w

    ``γ = 0`` is DCC(1,1). The parameters are held in ``α, β, γ ≥ 0`` and
    ``α + β + δ γ ≤ 1 - 1e-4``, ``δ`` the largest eigenvalue of
    ``Q̄^(-1/2) N̄ Q̄^(-1/2)``: exactly where the intercept ``(1 - α - β) Q̄ -
    γ N̄`` is positive semi-definite, so every ``Q_t`` is positive definite,
    and where a covariance-stationary ``Q_t`` exists given innovations with
    a finite fourth moment. A GARCH margin with Student-t degrees of freedom
    at or below 4 has none, and the bank says so once. Learned, each row of
    weight ``w`` steps the parameters by the score of its quasi-log-
    likelihood ``l_t = -½ (ln |R_t| + z_tᵀ R_t⁻¹ z_t)``:

    .. code-block:: text

        r = w / W
        H ← H + r (I_t - H)          I_t = ½ tr(R⁻¹ ∂R_i R⁻¹ ∂R_j)
        θ ← Proj_H(θ + r H⁻¹ g_t)    g_t = ½ (uᵀ ∂R_i u - tr(R⁻¹ ∂R_i)),  u = R⁻¹ z

    with ``∂R`` from ``∂Q``, which its own recursion carries, and
    ``Proj_H`` the nearest point of the set in ``H``'s metric. The state is
    ``32 k² + 96`` bytes for DCC and ``48 k² + 144`` for ADCC, learned, for
    ``k`` series (``16 k² + 64`` and ``24 k² + 72`` given), and the margins'
    168 bytes a series, plus each start's buffer until it is fitted:
    ``8 (k + 2)`` bytes a row of the correlation's, 16 a row a series of the
    margins'.

    .. rubric:: Example

    This code simulates two series whose correlation follows a DCC at
    ``(alpha, beta) = (0.04, 0.93)``, and prints the fit after 20,000 rows:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        alpha, beta, qbar = 0.04, 0.93, np.array([[1.0, 0.5], [0.5, 1.0]])
        q, rows = qbar.copy(), []
        for _ in range(20_000):
            d = np.sqrt(np.diag(q))
            z = np.linalg.cholesky(q / np.outer(d, d)) @ rng.standard_normal(2)
            q = (1 - alpha - beta) * qbar + alpha * np.outer(z, z) + beta * q
            rows.append(z)
        z = np.array(rows)
        pl.DataFrame({"x": z[:, 0], "y": z[:, 1]}).write_parquet("z.parquet")

        model = rp.spec.dcc(
            "c", targets=["x", "y"], margins="none", half_life="inf"
        )
        bank = rp.ModelBank([model])
        bank.fit(pl.scan_parquet("z.parquet"))
        coef = {row["term"]: row["coef"] for row in bank.coef().iter_rows(named=True)}
        print(f"alpha: true 0.04, found {coef['alpha']:.2f}")
        print(f"beta: true 0.93, found {coef['beta']:.2f}")

    .. code-block:: text

        alpha: true 0.04, found 0.04
        beta: true 0.93, found 0.93

    .. rubric:: See also

    - :func:`garch`, for each series' variance alone.
    - :func:`deco`, for one average correlation across many series, at
      ``O(k)`` a row where this model's is ``O(k³)``.
    - :func:`ew_cov`, for an exponentially weighted correlation with a
      fixed decay rather than a fitted recursion.

    .. rubric:: Notes

    **The estimator.** It is the recursive prediction-error method on the
    second stage's quasi-likelihood: with the gain ``1/W`` and a batch
    start its estimate agrees with the batch fit of the same rows to first
    order. The batch fit it is held to is the one Engle's definition gives,
    the margins and their residuals fixed, ``Q̄`` and ``N̄`` the sample
    means, maximized by a general optimizer.

    **The long-run target is Engle's.** ``Q̄`` is the mean of ``z zᵀ``, and
    ``N̄`` of ``n nᵀ``, over the rows learned. Under the recursion that mean
    is the average of the correlation ``R_t``, not of ``Q_t``, and ``R_t`` is
    ``Q_t`` rescaled to a unit diagonal, so the mean is not the long-run
    ``Q̄`` the recursion itself is built on (Aielli's corrected form
    rescales each ``z zᵀ`` by the diagonal of ``Q`` to close that gap, and
    this model does not). The gap grows with ``α`` and with persistence. On
    simulated pairs with a long-run correlation of 0.7, the mean of
    ``z₁ z₂`` was about 0.69 at ``(α, β) = (0.02, 0.97)``, 0.66 at ``(0.05,
    0.94)`` and 0.58 at ``(0.10, 0.89)``. A reported correlation moves by
    only ``(1 - α - β) / (1 - β)`` of the gap, since the row's own product
    dominates the recursion, but the fitted ``α`` and ``β`` and any
    long-run level read from ``Q̄`` carry it.

    **Two stages.** As in the batch method, the margins' estimation error
    is not carried into the correlation's: the quasi-likelihood is the
    second stage's alone.

    **The default start's cuts.** With neither ``warm_rows`` nor
    ``warm_span`` given, the start reads the conservative
    Bollerslev-Wooldridge sandwich standard errors and holds them to
    ``max_se ≤ 1 / (4 √χ²₁(0.999)) ≈ 0.076``, ``SE(ln(α + δ γ)) ≤ 1 /
    Φ⁻¹(0.95) ≈ 0.608`` and ``SE(ln(1 - P)) ≤ 2``: half the ``α = 0.001``
    cut a parameter's own estimate is read at, because the start is the
    point the recursion steps from, and the sandwich because under heavy
    tails the scores vary more than the information says. ``garch``'s
    default start, held to the plain cuts, left its online estimate two to
    seven times as far from the batch fit at 10,000 and 100,000 rows. A
    given ``warm_rows`` keeps the plain cuts, so a short half-life, whose
    buffer's evidence stops growing, can still start.
    """
    model: dict[str, Any] = {"type": "dcc"}
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if asymmetric:
        model["asymmetric"] = True
    if margins != "garch":
        model["margins"] = margins
    if vol != "garch":
        model["vol"] = vol
    if dist != "normal":
        model["dist"] = dist
    if truncation is not None:
        model["truncation"] = truncation
    if variance_targeting:
        model["variance_targeting"] = True
    if margin_warm_rows is not None:
        model["margin_warm_rows"] = margin_warm_rows
    if margin_warm_span is not None:
        model["margin_warm_span"] = margin_warm_span
    for key, value in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
        if value is not None:
            model[key] = value
    if warm_rows is not None:
        model["warm_rows"] = warm_rows
    if warm_span is not None:
        model["warm_span"] = warm_span
    return _common(name, model, targets=targets, features=[], **common)
