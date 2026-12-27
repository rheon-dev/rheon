"""The dynamic factor model builder, :func:`dynamic_factor`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


@_checked
def dynamic_factor(
    name: str,
    *,
    targets: TargetList,
    n_factors: int,
    factor_order: int = 1,
    smooth_lag: int | None = None,
    params: list[float] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Dynamic factor model: many series driven by a few common factors.

    Use it when a panel of series moves together because of a few unobserved
    drivers, to predict each series one row ahead from them and to read the
    drivers themselves, filtered on every row and smoothed a fixed number of
    rows later. Use :func:`vector_ar` when each series' own lags predict the
    others, or :func:`pca` for the directions of most variance with no
    dynamics.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``gap_cap``, ``min_weight``,
    ``weight``, ``session`` and ``group`` live in :mod:`rheon.spec`. Without
    ``half_life`` or ``lam`` every learned row counts equally in the estimate,
    as in statsmodels' fit; with one, a row's weight decays with its age on
    the clock, so the estimate follows parameters that change. Give one where
    the loadings may change: without it the estimate averages the old loadings
    with the new. After a long gap the decay stops short, so the fit is kept
    (Notes, "A long gap"). A decay is refused beside ``params``, which nothing
    estimates. ``fit_intercept`` (default ``True``) gives each series an
    intercept. Turn it off only for series already centered on a level you
    know. No ``features``. Delayed
    learning (``embargo``, ``label_clock``, a formula target) is refused: the
    factors step once a learned row, so a row learned late would step them
    past rows that came after it. A null target leaves that series out of
    the row's step and keeps the row's place.

    ``targets``
        Two or more numeric series sharing the factors.
    ``n_factors``
        The number of common factors ``r``, at least ``1`` and fewer than the
        targets. Required.
    ``factor_order``
        The order ``p`` of the factors' VAR, at least ``1``, in learned rows.
        Default ``1``.
    ``smooth_lag``
        A fixed-lag smoother of ``L`` learned rows: each learned row also
        writes the factors of the row ``L`` learned rows back, given every row
        up to this one. Default ``None`` (no smoother).
    ``params``
        Fixed parameters, statsmodels' flat
        ``DynamicFactor(endog, k_factors=r, factor_order=p, exog=ones).params``
        (the loadings a series at a time, each series' constant with
        ``fit_intercept``, the idiosyncratic variances, then the VAR a
        factor's equation at a time; without ``fit_intercept``, no ``exog``).
        The VAR must be stationary. The filter runs at them with no start.
        Default ``None`` (estimate online).
    ``max_state_bytes``
        Maximum packed state bytes per group, the start's buffer included.
        Default ``262144`` (256 KiB), at most the bank's ``max_total_bytes``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row. See `docs/OUTPUTS.md#dynamic_factor
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#dynamic_factor>`_
    for types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per series: the prediction from the factors predicted before the row,
        and ``y - pred`` when the series is present. Null until the start is
        accepted, or below ``min_weight``.
    ``factor<j>``
        Filtered latent factor ``j`` on the row. When target columns are
        present and at least one is non-null, this is **post-target** (the
        updated state ``a_t`` incorporating the row's observed targets—including
        during :meth:`ModelBank.predict <rheon.polars.ModelBank.predict>` if
        the input frame carries target columns, without mutating bank state).
        When target columns are omitted during ``ModelBank.predict`` (or all
        targets on the row are null), ``factor<j>`` falls back to the
        **pre-target** predicted state ``a⁻_t``. With ``fit_intercept=True``,
        factors are centered at their weighted mean over learned rows (see
        *Notes*).
    ``smoothed_factor<j>``, ``smoothed_for``
        With ``smooth_lag``: on a learned row, the factors of the row
        ``smooth_lag`` learned rows back given every row up to this one, and
        that row's clock; null until ``smooth_lag`` learned rows have
        followed the start or a break, and on rows not learned. Post-target.
    ``weight_sum``
        Accumulated weight across all learned rows before this row and its
        decay. After a long gap it stops where the statistics' decay does.
    ``settled_frac``, ``withheld_reason``
        Shared readiness fields (:mod:`rheon.spec`). ``withheld_reason`` reads
        ``below_warm_rows`` while the start buffers, ``not_identified`` while
        its rows are too few to span the series or its fit's predictions
        have not yet beaten each series' own mean and variance,
        ``series_fitted_exactly`` while the factors fit one series exactly
        (its variance left four residual degrees of freedom or fewer; Notes,
        "A total beside its parts"), ``not_converged`` when its EM runs out of
        iterations, or ``on_bound`` when its fit's VAR is not stable.
    ``coef``
        Post-row parameters per series: ``intercept`` (with
        ``fit_intercept``), ``loading.f<j>``, then ``sigma2``. Named by
        :func:`coef_index`; null until the start is accepted. The factors are
        identified up to a rotation, so a loading's sign and mix can differ
        from another fit's while the common component ``Λ f`` agrees.

    .. rubric:: Raises

    ``ValueError``
        For fewer than two targets, ``n_factors`` outside ``1`` to the targets
        less one, ``factor_order < 1``, ``smooth_lag < 1``, ``features``,
        delayed learning, ``params`` of the wrong length or with a
        non-stationary VAR or a variance not above ``0``, a decay beside
        ``params``, or a state past ``max_state_bytes``.

    .. rubric:: Update equation

    The model, statsmodels' ``DynamicFactor`` with a diagonal idiosyncratic
    covariance:

    .. code-block:: text

        y_t = μ + Λ f_t + ε_t,                     ε_t ~ N(0, diag σ²)
        f_t = A_1 f_{t-1} + … + A_p f_{t-p} + η_t, η_t ~ N(0, I)

    With the state ``α_t = [f_t, …, f_{t-p}]`` started from its stationary
    distribution, the Kalman filter collapses each row's observed series ``O``
    to ``r`` numbers (Jungbacker and Koopman 2015), so a row costs
    ``O(n r²)`` in the series, never ``n²``:

    .. code-block:: text

        a⁻ = T a,   P⁻ = T P Tᵀ + Q                predict: the VAR, lags shifted
        pred_i = μ_i + Λ_iᵀ a⁻_f                   before the row's targets
        C = Σ_O Λ_i Λ_iᵀ / σ²_i,   u = Σ_O Λ_i (y_i − pred_i) / σ²_i
        S = (P⁻_ff)⁻¹ + C,   G = P⁻_{·f} (P⁻_ff)⁻¹
        a = a⁻ + G S⁻¹ u,    P = P⁻ − G (P⁻_ff − S⁻¹) Gᵀ

    Estimated, the parameters follow online EM on decayed sufficient
    statistics of the filtered moments (``E[α αᵀ] = a aᵀ + P``). A row of
    weight ``w`` whose clock step decays by ``d`` multiplies every sum by
    ``d``, then adds to the factors' sums and to those of each series it
    observes. The filter's own step above does not read ``w``: a row of any
    weight above ``0`` moves the factors as a full row does. A series' sums
    are taken about its own weighted means ``ȳ_i`` and ``f̄_i``:

    .. code-block:: text

        S   ← d S + w E[z zᵀ],   z = [1, α_t],   its corner the weight V
        V_i ← d V_i + w,   g = (V_i − w) / V_i,   u = y_i − ȳ_i,   v = a_f − f̄_i
        C_i ← d C_i + w g u v,   M_i ← d M_i + w g u²,   G_i ← d G_i + w (g v vᵀ + P_ff)
        ȳ_i ← ȳ_i + (w / V_i) u,   f̄_i ← f̄_i + (w / V_i) v
        e_i = y_i − μ_i − Λ_iᵀ a_f,   h_i = Λ_iᵀ P_ff Λ_i / σ²_i
        R_i ← d R_i + w e_i²,   H_i ← d H_i + w h_i

    The M-step moves the factors' origin to their weighted mean ``δ``, fits
    the VAR, and regresses each series on a constant and the factors:

    .. code-block:: text

        δ = S_f / V,   then S, f̄_i and a less δ
        A = S_fx S_xx⁻¹,   Q = (S_ff − A S_fxᵀ) / V
        Λ_i = G_i⁻¹ C_i,   μ_i = ȳ_i − Λ_iᵀ f̄_i,   σ²_i = R_i / (V_i − H_i)

    then rotates the factors so that ``Q = I``. A row whose ``A`` is not
    stable takes no part of the step. Without an intercept the means and
    ``δ`` are ``0`` and ``g`` is ``1``.

    .. rubric:: Examples

    Simulate eight series on two factors, then read why the first rows are
    withheld and how many rows each factor field is null on:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        n, r, rows = 8, 2, 3_000
        lam = rng.normal(0, 0.8, (n, r))
        f = np.zeros(r)
        ys = []
        for _ in range(rows):
            f = 0.6 * f + rng.standard_normal(r)
            ys.append(lam @ f + rng.normal(0, 0.5, n))
        # The panel saved as parquet, one column a series.
        cols = {f"y{i}": np.array(ys)[:, i] for i in range(n)}
        pl.DataFrame(cols).write_parquet("panel.parquet")

        model = rp.spec.dynamic_factor("d", targets=list(cols), n_factors=2, smooth_lag=5)
        out = pl.scan_parquet("panel.parquet").rheon.fit_predict([model]).collect()
        d = out["d"].struct.unnest()
        print(d["withheld_reason"].drop_nulls().unique().sort().to_list())
        print(d.select("factor0", "factor1", "smoothed_factor0").null_count().row(0))

    .. code-block:: text

        ['below_warm_rows', 'not_identified', 'series_fitted_exactly']
        (26, 26, 30)

    .. rubric:: See also

    - :func:`vector_ar`, for series that predict one another through their
      own lags.
    - :func:`pca`, for the directions of most variance without dynamics.
    - :func:`kalman`, for regression coefficients that drift.

    .. rubric:: Notes

    **Start buffer and Ville trial.** Zero loadings are a fixed point of EM, so
    the first rows are buffered and fitted by batch EM (Kalman filter plus
    Rauch-Tung-Striebel smoother, initialized from buffer-correlation PCA) once
    Kish's count exceeds the per-series or VAR parameter count, retrying at
    each doubling of rows. A candidate fit must converge (standardized
    log-likelihood change below ``1e-6`` within 500 iterations, matching
    statsmodels' ``DynamicFactorMQ.fit``), have a full-rank buffer Gram, have a
    stationary VAR, and leave every series more than four residual degrees of
    freedom (so ``1 / σ²_i`` stays well-behaved). Accepted candidates enter an
    out-of-sample trial on subsequent rows, multiplying an evidence process by
    ``(q_t / p_t) ** min(1, w_t Σω / Σω²)`` where ``q_t`` is the model's
    one-step density and ``p_t`` is an independent per-series Student-t
    baseline (each ``j``-th candidate resets its share by ``1 / (j (j + 1))``).
    Crossing ``1000`` refits once on the buffer (falling back to the trial fit
    if a check fails) and starts online EM. By Ville's inequality, independent
    normal series start with probability at most ``0.1%`` regardless of weights,
    decay, or missingness; heavy-tailed outliers or strongly autocorrelated
    independent series can still start (a factor loading on a single series
    acts as that series' own AR component). The buffer holds what
    ``max_state_bytes`` leaves past the fixed state, dropping the oldest rows
    when full.

    **Post-target factors during predict.** Predictions ``pred_<t>`` are always
    pre-target (``μ + Λ a⁻_t``). Filtered factors ``factor<j>`` use the
    row's own targets when present (``a_t``), even inside
    :meth:`ModelBank.predict <rheon.polars.ModelBank.predict>` (leaving bank
    state untouched), and fall back to ``a⁻_t`` when target columns are omitted
    or all null on the row.

    **Collinear series and level centering.** A series that is an exact sum or
    copy of others drives its idiosyncratic variance toward ``0``, so the panel
    never starts and ``withheld_reason`` stays ``series_fitted_exactly``; omit
    redundant totals and sum component predictions instead (or add one factor
    for near-copies with shared noise). Because shifting ``f`` and ``μ`` leaves
    ``μ + Λ f`` unchanged, each M-step recenters factors at their weighted mean
    ``δ`` over learned rows; ``factor<j>`` is therefore measured relative to
    that mean, and ``μ_i`` equals series ``i``'s weighted mean when fully
    observed.

    **Variance guard and long-gap decay floor.** Residual degrees of freedom
    are ``V_i − H_i``; ``R_i`` is capped at the series' spread ``M_i`` once
    ``V₂ᵢ / V_i ≤ H_i`` so isolated spikes cannot inflate ``σ²_i`` permanently.
    Under decay on an estimated model (not while buffering or with fixed
    ``params``), a long clock gap floors the decay factor ``d`` so Kish's count
    does not drop below the startup threshold ``K`` (or the pre-row count):

    .. code-block:: text

        d ← max(d, f),   (f V + w)² / (f² V₂ + w²) = min(K, V² / V₂),   V₂ = Σ w²

    This prevents a single post-gap row from collapsing loadings toward zero
    while letting a handful of new rows re-establish the fit.

    **Reference parity and online EM approximation.** With fixed ``params``,
    predictions, filtered factors, and log-likelihoods match statsmodels'
    ``DynamicFactor(...).filter(params)`` (and smoothed factors match
    ``.smooth(params)`` at lag ``smooth_lag``). Online EM uses filtered rather
    than smoothed moments and regresses each series on its own observed rows,
    handling missing entries natively.

    **Cost and memory.** Each row costs ``O(n r²)`` via the collapsed Kalman
    filter (avoiding ``O(n²)`` covariance updates). With ``n`` series, ``r``
    factors, order ``p``, and ``m = r (p + 1)``, steady state takes
    ``8 (n r + 2 n + r² p + m + m² + n + 2 + (m + 1)² + n (2 r + 6 + r (r + 1) / 2) + 1)``
    bytes (roughly 20 KB at ``n = 100``, ``r = 3``, ``p = 2``), plus
    ``8 L (m + m² + 3)`` bytes with ``smooth_lag=L``, and ``8 (3 n + 1)`` plus
    ``8 (n + 3)`` per buffered row during startup.
    """
    model: dict[str, Any] = {"type": "dynamic_factor", "n_factors": n_factors}
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if factor_order != 1:
        model["factor_order"] = factor_order
    if smooth_lag is not None:
        model["smooth_lag"] = smooth_lag
    if params is not None:
        model["params"] = [float(v) for v in params]
    return _common(name, model, targets=targets, features=[], **common)
