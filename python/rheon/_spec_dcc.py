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
    """Dynamic conditional correlation matrix of return series with fixed or online parameters.

    Use it on return series whose pairwise correlations move over time or rise after
    joint sell-offs (``asymmetric=True``, ADCC), predicting each pair's correlation
    out-of-sample after GARCH standardization. Use :func:`deco` for a single ``O(k)``
    average correlation across many series, :func:`ew_cov` for fixed-decay correlations,
    or :func:`garch` for univariate conditional variance.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``min_weight``, and ``group``) are
    documented in :mod:`rheon.spec`. Either ``half_life`` or ``lam`` is required
    (``half_life="inf"`` disables decay); decay acts on the clock for the correlation
    targets ``Q_bar`` and ``N_bar``, weight ``W``, and step gain, while the correlation
    recursion steps once per learned row. Row ``weight`` scales evidence; weight-0 rows and
    rows with any null target emit pre-row fields without learning. Keep ``weight`` of the
    order of 1: the startup search stops on a gain measured against ``1 + |log
    likelihood|``, so very light rows can stop it a step early and move the correlations
    slightly. This model's own parameters:

    ``targets``
        At least two return series (or pre-standardized residuals under
        ``margins="none"``). Required. Both stages read returns about zero, so a
        constant level counts as a move on every row: subtract each series' mean first,
        taken from past rows.
    ``asymmetric``
        Enable asymmetric DCC (ADCC) with a third parameter ``gamma`` responding to
        joint negative shocks. Default ``False``.
    ``margins``
        Marginal variance stage: ``"garch"`` (default, standardizing each target with
        its own :func:`garch` model) or ``"none"`` (targets are already standardized
        residuals).
    ``vol``, ``dist``, ``truncation``, ``variance_targeting``
        Marginal GARCH process, innovation law, FIGARCH lag count, and variance
        targeting passed to each margin, matching :func:`garch`. Refused when
        ``margins="none"``.
    ``margin_warm_rows``
        Rows buffered per margin before its first startup fit attempt (matching
        :func:`garch`'s ``warm_rows``). Default ``None`` doubles adaptively from 64
        rows. Refused when ``margins="none"`` or alongside ``margin_warm_span``.
    ``margin_warm_span``
        Startup span for each margin replacing ``margin_warm_rows``, in clock units (or
        a duration such as ``"1d"`` on a temporal clock). Checked live against
        ``max_state_bytes``. Refused when ``margins="none"`` or alongside
        ``margin_warm_rows``. Default ``None``.
    ``alpha``, ``beta``, ``gamma``
        Fixed scalar DCC parameters held constant rather than learned online. Supply
        ``alpha`` and ``beta`` (plus ``gamma`` when ``asymmetric=True``) together, or
        omit all to learn them. Must be non-negative with ``alpha + beta <= 1 - 1e-4``
        (and projected onto the admissible set if ``alpha + beta + delta * gamma``
        crosses that bound). Default ``None``.
    ``warm_rows``
        Rows buffered for the correlation stage after margins open (at least 1). Default
        ``None`` doubles from ``max(64, next_power_of_two(2 * k))`` rows for ``k``
        series until ``Q_bar`` is positive definite and (for learned parameters)
        identification and sandwich localization checks pass (see Notes). Refused
        alongside ``warm_span``.
    ``warm_span``
        Correlation-stage startup span replacing ``warm_rows``, in clock units (or a
        duration such as ``"1d"`` on a temporal clock). Closes at the first row reaching
        the span, checked live against ``max_state_bytes``, and retries by doubling on
        failed identification. Refused alongside ``warm_rows``. Default ``None``.
    ``max_state_bytes``
        Maximum state size per group in bytes, including both startup buffers (default
        ``262144``, 256 KB; at most the bank's ``max_total_bytes``). Fixed sizes are
        checked at spec creation; span buffers check live, issuing a readiness warning
        past half and failing before exceeding the cap.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row.
    `docs/OUTPUTS.md#dcc
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#dcc>`_ lists every
    field's type and null conditions:

    ``var_<t>``
        Under ``margins="garch"``, per target: pre-row marginal GARCH variance. Null
        before margin startup or when a margin falls back to constant-variance
        standardization after filling its startup buffer (see Notes).
    ``corr_<a>_<b>``
        Per target pair: pre-row conditional correlation prediction. Null before
        correlation startup or below ``min_weight``.
    ``loglik``
        Row Gaussian log-density of standardized residuals under the predicted
        correlation matrix. Null if any target or correlation is null.
    ``weight_sum``
        Decayed accumulated weight before the current row (including rows with null
        targets under ``margins="garch"``).
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`). Emits ``"below_warm_rows"``,
        ``"not_identified"``, or ``"not_converged"`` during startup.
    ``coef``
        Post-row correlation parameters: ``alpha``, ``beta``, and (when
        ``asymmetric=True``) ``gamma``. Null before startup of a learned fit. Named by
        :func:`coef_index`.

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``features`` is passed.
    - ``ValueError`` for fewer than two targets, invalid ``margins``, margin options
      passed under ``margins="none"`` or refused by :func:`garch`, partially specified
      ``alpha``/``beta``/``gamma``, ``gamma`` without ``asymmetric=True``, negative
      parameters or ``alpha + beta > 1 - 1e-4``, invalid or conflicting startup spans,
      or state exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    With standardized residuals ``z_t`` and negative parts ``n_t = min(z_t, 0)``, step
    decay ``λ = 0.5 ** (Δclock / half_life)``, and row weight ``w``:

    .. code-block:: text

        Q_{t+1} = (1 - alpha - beta) * Q_bar - gamma * N_bar
                  + alpha * z_t z_t' + gamma * n_t n_t' + beta * Q_t
        R_t     = diag(Q_t)**(-1/2) * Q_t * diag(Q_t)**(-1/2)
        W      <- λ * W + w,   r = w / W
        Q_bar  <- Q_bar + r * (z_t z_t' - Q_bar)
        N_bar  <- N_bar + r * (n_t n_t' - N_bar)

    Standard DCC(1,1) sets ``gamma = 0``. Admissibility enforces ``alpha, beta, gamma >= 0``
    and ``alpha + beta + delta * gamma <= 1 - 1e-4``, where ``delta`` is the largest
    eigenvalue of ``Q_bar**(-1/2) * N_bar * Q_bar**(-1/2)``. When parameters are learned,
    each row steps along the second-stage quasi-log-likelihood
    ``l_t = -0.5 * (ln |R_t| + z_t' R_t**(-1) z_t)``:

    .. code-block:: text

        u  = R**(-1) * z
        g_i = 0.5 * (u' * dR_i * u - tr(R**(-1) * dR_i))
        I_ij = 0.5 * tr(R**(-1) * dR_i * R**(-1) * dR_j)
        H  <- H + r * (I_t - H)
        theta <- Proj_H(theta + r * H**(-1) * g_t)

    .. rubric:: Examples

    This example simulates 20,000 standardized bivariate DCC(1,1) rows at
    ``(0.04, 0.93)`` and prints the online estimates:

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

    - :func:`garch`, for univariate conditional variance.
    - :func:`deco`, for a single average correlation across many series at ``O(k)`` cost.
    - :func:`ew_cov`, for fixed-decay pairwise correlations without fitted dynamics.

    .. rubric:: Notes

    **Engle correlation targeting.** ``dcc`` uses Engle's (2002) correlation targeting,
    setting ``Q_bar`` to the weighted mean of ``z z'`` and ``N_bar`` to that of
    ``n n'``. Because ``R_t`` rescales ``Q_t`` to unit diagonal, ``E[z z']`` equals
    ``E[R_t]`` rather than ``E[Q_t]`` (Aielli's cDCC rescaling is not applied); the
    resulting attenuation grows with ``alpha`` and persistence, shifting one-step
    correlations by ``(1 - alpha - beta) / (1 - beta)`` of the gap.

    **Two-stage estimation and margin fallback.** Margin estimation error is not
    propagated into the correlation quasi-likelihood. If a margin fills its share of
    ``max_state_bytes`` without identifying conditional variance, that series falls back
    to constant-variance standardization so correlations can still emit; if it later
    identifies GARCH dynamics, the correlation stage resets to avoid mixing regimes. A
    Student-t margin with ``df <= 4`` lacks a finite fourth moment and issues a one-time
    readiness warning.

    **Startup gates.** Learned starts require positive-definite ``Q_bar``, Kish count
    above ``k``, a likelihood-ratio test against constant correlation spending
    ``0.001 / (j * (j + 1))`` at try ``j`` (first-try cut 15.2 for DCC, 17.7 for ADCC),
    projected Newton gain ``<= 1e-6`` nats, and parameter localization. Explicit
    ``warm_rows``/``warm_span`` starts check expected-Fisher standard errors
    (``<= 1 / (2 * sqrt(chi2_1(0.999))) ≈ 0.152`` and ``SE(ln(1 - P)) <= 2``), while
    default starts use Bollerslev-Wooldridge sandwich errors with halved cuts
    (``<= 0.076`` and ``SE(ln(alpha + delta * gamma)) <= 0.608``) so heavy tails wait
    long enough. Under finite decay, pick ``half_life`` several times longer than the
    startup sample so buffer evidence does not plateau before opening.

    **State size and cost.** Steady state uses ``32 * k**2 + 96`` bytes for learned DCC
    and ``48 * k**2 + 144`` for ADCC (``16 * k**2 + 64`` and ``24 * k**2 + 72`` fixed),
    plus 168 bytes per GARCH margin and temporary startup buffers (``8 * (k + 2)`` bytes
    per correlation row, 16 bytes per margin row). Per-row compute scales as
    ``O(p * k**3)``; passing fixed ``alpha``/``beta`` (and ``gamma``) skips online
    score/Hessian updates, and ``margins="none"`` skips marginal GARCH filtering.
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
