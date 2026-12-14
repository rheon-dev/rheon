"""The equicorrelation model's builder, :func:`deco`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _checked, _common, _mirror_target


@_checked
def deco(
    name: str,
    *,
    features: list[str],
    dynamics: Literal["ew", "linear"] = "ew",
    alpha: float | None = None,
    beta: float | None = None,
    blocks: dict[str, list[str]] | None = None,
    level: Literal["ratio", "bounded"] = "ratio",
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Engle and Kelly's dynamic equicorrelation over a set of feature columns.

    Use it to track average correlation across many series at ``O(n)`` cost per row when
    tracking all ``n(n - 1) / 2`` pairs is too expensive. Pass ``blocks`` to track one
    correlation per feature group and per pair of groups. Use :func:`ew_cov` for full
    pairwise correlations or :func:`corrchange` to test for correlation breaks.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group``) are documented in :mod:`rheon.spec`. Either
    ``half_life`` or ``lam`` is required and decays both the standardizer and the
    correlation level. This model takes no ``targets``, ignores ``fit_intercept``, and
    refuses residual diagnostics and ``emit_feature_health``. This model's own
    parameters:

    ``features``
        At least two feature columns whose equicorrelation is tracked. Required.
    ``dynamics``
        Recursion driving the correlation level: ``"ew"`` (default, exponentially
        weighted ratio on the clock with no extra tuning) or ``"linear"`` (per-row
        correlation-targeted recursion requiring ``alpha`` and ``beta``).
    ``alpha``
        Weight on the current row under ``dynamics="linear"``, non-negative with
        ``alpha + beta < 1``. Default ``None``; required under ``"linear"`` and refused
        under ``"ew"``.
    ``beta``
        Persistence weight on the previous level under ``dynamics="linear"``,
        non-negative with ``alpha + beta < 1``. Default ``None``; required under
        ``"linear"`` and refused under ``"ew"``.
    ``blocks``
        Optional mapping from block names to disjoint subsets of ``features`` of size at
        least 2, partitioning every feature. Estimates one correlation per block and one
        per pair of blocks. Default ``None`` puts all features in one block.
    ``level``
        Estimator for each single-block correlation level: ``"ratio"`` (default, ratio
        of weighted averages ``Abar / Vbar``, Gaussian maximum likelihood) or
        ``"bounded"`` (inverts the exact elliptical expectation ``g_n(rho) = E[u]`` so
        outliers have bounded leverage). Block pairs always use the ratio form. See
        Notes for heavy-tail comparisons.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row. All
    fields except ``coef`` are read before learning the row, so they remain
    out-of-sample. `docs/OUTPUTS.md#deco
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#deco>`_ lists every
    field's type and null conditions:

    ``u``
        Single-row equicorrelation estimate, biased toward 0. Null when fewer than two
        columns in the block have positive variance or all standardized values are 0.
    ``rho``
        Pre-row equicorrelation estimate. Null until the level's own weight after
        standardizer warm-up reaches ``min_weight``.
    ``loglik``
        Row Gaussian log-density in standardized coordinates under ``rho``. Null if any
        column lacks positive variance or the block levels fail to form a well-conditioned
        correlation matrix.
    ``weight_sum``
        Decayed accumulated weight of the standardizer before the row and before its own
        decay.
    ``settled_frac``
        Progress toward steady state under decay before the row, or null without decay.
    ``withheld_reason``
        Reason predictions are withheld: ``"below_min_weight"`` before ``weight_sum``
        reaches ``min_weight``, ``"below_warm_rows"`` while the standardizer warms up or
        no level meets ``min_weight``, or null when ready.
    ``coef``
        Post-row correlation levels in the same order as the ``rho`` fields.

    With ``K`` named blocks, ``u`` and ``rho`` expand to ``u_<A>`` and ``rho_<A>`` per
    block followed by ``u_<A>_<B>`` and ``rho_<A>_<B>`` per pair, with one shared
    ``loglik``.

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``targets`` is passed.
    - ``ValueError`` for fewer than two features, missing ``half_life`` and ``lam``,
      unknown ``dynamics`` or ``level``, ``alpha`` or ``beta`` passed under ``"ew"``,
      missing or negative ``alpha``/``beta`` or ``alpha + beta >= 1`` under ``"linear"``,
      invalid ``blocks`` (empty mapping, omitted or duplicate features, unknown column,
      or block smaller than 2), or refused switches such as ``emit_sigma`` and
      ``emit_feature_health``.

    .. rubric:: Update equation

    Each row is standardized against pre-row exponentially weighted means ``m_i`` and
    variances ``v_i`` as ``zeta_i = (x_i - m_i) / sqrt(v_i)``. With ``S1 = sum(zeta)``
    and ``S2 = sum(zeta * zeta)`` over ``n`` active columns (Engle and Kelly, eq. 20):

    .. code-block:: text

        u = A / V,   A = (S1**2 - S2) / (n * (n - 1))   = mean_{i != j} zeta_i * zeta_j
                     V = S2 / n                          = mean_i zeta_i**2

    Between blocks ``A`` and ``B``, ``C_AB = S1_A * S1_B / (n_A * n_B)`` and
    ``u_AB = C_AB / sqrt(V_A * V_B)``. With row weight ``w`` and step decay
    ``λ = 0.5 ** (Δclock / half_life)``:

    .. code-block:: text

        W' = λ * W + w,   b = w / W'
        Abar' = Abar + b * (A - Abar),   Vbar' = Vbar + b * (V - Vbar)
        "ew":      rho = Abar / Vbar
        "linear":  N' = (1 - alpha - beta) * Abar' + alpha * A + beta * N
                   D' = (1 - alpha - beta) * Vbar' + alpha * V + beta * D
                   rho = N / D           (N = A, D = V on first learned row; held at w = 0)

    Block pairs replace ``Abar`` with ``Cbar`` and divide by ``sqrt(Vbar_A * Vbar_B)``
    (or ``sqrt(D_A * D_B)``). Both forms stay within ``[-1 / (n - 1), 1]``.

    .. rubric:: Examples

    This example generates eight series whose true equicorrelation jumps from 0.2 to 0.6
    after 10,000 rows and prints ``rho`` at the end of each regime:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(6)
        c = np.repeat([0.2, 0.6], 10_000)               # the pairs' correlation, row by row
        common = rng.standard_normal(20_000)
        cols = {
            f"r{i}": np.sqrt(c) * common + np.sqrt(1 - c) * rng.standard_normal(20_000)
            for i in range(8)
        }
        pl.DataFrame(cols).write_parquet("returns.parquet")

        eq = rp.spec.deco("eq", features=list(cols), half_life=500.0)
        out = pl.scan_parquet("returns.parquet").rheon.fit_predict([eq]).collect().unnest("eq")
        print(f"correlation 0.2: rho {out['rho'][9_999]:.2f}")
        print(f"correlation 0.6: rho {out['rho'][-1]:.2f}")

    .. code-block:: text

        correlation 0.2: rho 0.22
        correlation 0.6: rho 0.60

    .. rubric:: See also

    - :func:`ew_cov`, for every pair's correlation at ``O(n²)`` cost per row.
    - :func:`dcc`, for dynamic conditional correlations across pairs.
    - :func:`corrchange`, for testing structural breaks in correlations.

    .. rubric:: Notes

    **Ratio versus bounded level.** Because ``u = A / V`` is a single-row ratio, its
    average is biased toward 0 even for Gaussian data (about 0.41 at true 0.6 across
    many series). ``level="ratio"`` averages ``A`` and ``V`` first and divides once,
    yielding the Gaussian maximum-likelihood estimate, but requires a finite fourth
    moment because ``A`` and ``V`` scale quadratically with row magnitude.
    ``level="bounded"`` averages ``u`` in ``[-1 / (n - 1), 1]`` and inverts the exact
    one-dimensional Beta integral ``g_n(rho) = E[u]`` (identical across all elliptical
    distributions) via 841-point quadrature and Newton steps on each learned row.
    Measured across 30 streams of 6,000 rows (10 series, true 0.5, half-life 100, rows
    1,000 onward):

    .. list-table::
       :header-rows: 1
       :widths: 44 28 28

       * - distribution
         - ratio RMSE / max error
         - bounded RMSE / max error
       * - Gaussian
         - 0.025 / 0.086
         - 0.031 / 0.134
       * - multivariate t(4)
         - 0.043 / 0.231
         - 0.030 / 0.120
       * - multivariate t(3)
         - 0.073 / 0.501
         - 0.031 / 0.132
       * - persistent common volatility
         - 0.051 / 0.357
         - 0.036 / 0.264

    **Clock and row weights.** ``"ew"`` dynamics decay on the clock, while ``"linear"``
    steps once per positive-weight row with only ``Abar`` and ``Vbar`` decaying on the
    clock. Under ``"linear"``, positive row weights affect ``Abar`` and ``Vbar`` while
    every positive-weight row steps ``N`` and ``D`` by the same ``alpha`` share. Weight-0
    rows move neither state.

    **Standardizer warm-up.** Standardized coordinates ``zeta_i`` follow Student's t with
    ``n_e - 1`` degrees of freedom under Gaussian data, where
    ``n_e = (sum w)**2 / sum(w**2)`` is Kish's effective count. Fourth moments
    exist only past 4 degrees of freedom, so correlation levels learn only when
    ``n_e > 5`` (row 7 onward with unit weights and no decay). Half-lives under 1.71
    rows never exceed ``n_e = 5`` and remain withheld with ``"below_warm_rows"``.

    **Departures from Engle and Kelly (2008).** Rather than fitting an unconstrained
    intercept and ``alpha + beta >= 1`` offline (NYU FIN-08-038, eq. 21), streaming
    ``"linear"`` dynamics average numerator and denominator with correlation targeting
    ``(1 - alpha - beta)`` and enforce ``alpha + beta < 1``. Compared with the
    ``O(n²)`` entry-wise average of DCC correlations, this ``O(n)`` form differs by
    0.001 to 0.003 on equicorrelated Gaussian streams of 3 to 30 series.

    **Constant columns and block conditioning.** Columns with zero variance are omitted
    from their block's sums. A block with fewer than two active columns (or ``S2 == 0``)
    emits null ``u`` and skips learning without decaying its weight ``W``. ``loglik``
    requires every column to have positive variance and the ``K x K`` block correlation
    matrix to factor cleanly without diagonal jitter or severe ill-conditioning.
    """
    model: dict[str, Any] = {
        "type": "deco",
        "dynamics": dynamics,
        "alpha": alpha,
        "beta": beta,
        # `{}` as `[]`, refused by name as `feature_sets={}` is (YA5).
        "blocks": [[k, list(v)] for k, v in blocks.items()] if blocks is not None else None,
    }
    if level != "ratio":
        model["level"] = level
    targets = _mirror_target(name, "deco", features, common, "its equicorrelation is over")
    return _common(name, model, targets=targets, features=features, **common)
