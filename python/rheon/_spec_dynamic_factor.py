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
    factors: int,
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
    ``factors``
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
        The filtered factors after the row's update, read from the row's own
        series: post-target. With ``fit_intercept`` they are measured from
        their own weighted mean over the learned rows, which moves a little
        each row (Notes, "The level").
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
        have not yet beaten each series' own mean and variance, ``series_fitted_exactly`` while the
        factors fit one series exactly (its variance left four residual
        degrees of freedom or fewer; Notes, "A total beside its parts"),
        ``not_converged`` when its EM runs out of
        iterations, or ``on_bound`` when its fit's VAR is not stable.
    ``coef``
        Post-row parameters per series: ``intercept`` (with
        ``fit_intercept``), ``loading.f<j>``, then ``sigma2``. Named by
        :func:`coef_index`; null until the start is accepted. The factors are
        identified up to a rotation, so a loading's sign and mix can differ
        from another fit's while the common component ``Λ f`` agrees.

    .. rubric:: Raises

    ``ValueError``
        For fewer than two targets, ``factors`` outside ``1`` to the targets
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
    observes. A series' sums are taken about its own weighted means ``ȳ_i``
    and ``f̄_i``:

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

        model = rp.spec.dynamic_factor("d", targets=list(cols), factors=2, smooth_lag=5)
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

    **The start.** Online EM from loadings near zero does not find the
    factors: zero loadings are a fixed point of EM, and a factor read from too
    few rows collapses and stays collapsed. So the first rows are buffered
    and fitted by batch EM (each E-step the filter and the Rauch-Tung-Striebel
    smoother over the buffer), started from the principal components of the
    buffer's correlation. A fit must converge (the standardized series'
    log-likelihood moving by under ``1e-6`` of itself, within 500 iterations,
    statsmodels' ``DynamicFactorMQ.fit`` rule), and then goes on trial: the
    model starts once its predictions of the rows after it have beaten each
    series' own mean and variance. The first try comes once Kish's count of the buffered rows passes
    the parameters of one series' equation or of the VAR's; each later one
    once the rows seen have doubled. A try whose buffer does not span the series
    (its standardized rows' Gram not positive definite) is not fitted, since
    EM there drives a series' variance to its floor; a fit whose VAR is not
    stable is not accepted, nor is one that leaves some series' variance four
    residual degrees of freedom or fewer: the filter weighs a series by ``1 /
    σ²_i``, whose own variance is finite only past four, and in practice a
    factor has been spent on that one series. The buffer holds what ``max_state_bytes``
    leaves past the model's fixed part, its oldest row leaving as each new one
    comes.

    **The trial.** A fit explains the rows it was fitted to better than
    independent series do, the more so the fewer they are, so it is judged on
    the rows after it. It runs on them unreported, and each multiplies the
    evidence by ``(q_t / p_t) ** min(1, w_t Σω / Σω²)``: ``q_t`` the row's
    density under the fit's one-step prediction, ``p_t`` its density with each
    series predicted from its own past alone, by Student's t, and ``ω`` the
    weights of the rows before it, decayed to it. The ``j``-th fit
    adds ``1 / (j (j + 1))`` and goes on with what the earlier ones showed. At
    ``1000`` the buffer, the last row included, is fitted once more and that
    fit starts the model, or the one on trial where it fails a condition. For
    independent normal series the evidence averages at most 1 on every row, so
    by Ville's inequality at most 0.1% of such streams ever start, whatever
    the weights, the decay and the nulls, if they do not depend on the series'
    values. No bound is proved for other tails: with 2% of the values at 20
    standard deviations 2.8% of streams started within 1,000 rows. Nor does a
    start say that the factors are common. Eight independent autoregressions
    of coefficient 0.9 always started, one factor following one series, at
    0.90 times the squared error of the series' running means. A factor that
    loads on one series is that series' own.

    **A total beside its parts.** A series that is a sum or a copy of others is
    fitted exactly, so its variance goes to ``0`` and the filter would read the
    factors from it alone. Such a panel never starts, and ``withheld_reason``
    stays ``series_fitted_exactly``. Leave the total out of ``targets`` and sum
    the parts' predictions; leave a copy out. A near copy may start: its shared
    noise is a factor of its own, so give ``factors`` one more, or leave it out.

    **The level.** Adding a constant to a factor and taking ``Λ`` times it
    from the intercepts leaves every ``μ + Λ f`` as it was. Only the factors'
    pull toward their mean tells the two apart. It fixes a factor's mean to
    about ``1 / ((1 − φ) √T)`` after ``T`` rows at a VAR coefficient ``φ``,
    and not at all for a random walk. The forecast does not need it. So the
    model fixes it by a rule: each M-step puts the factors' origin at their
    weighted mean over the learned rows, and moves the statistics, the filter
    and the intercepts with it, which changes no prediction. ``factor<j>`` is
    therefore a distance from that mean, and under a short ``half_life`` a
    persistent factor reads as its distance from its recent mean. A series'
    intercept is its weighted mean when every row observes it.

    **The variance.** ``h_i`` is the share of a series' own observation in its
    fitted value, so ``V_i − H_i`` counts the series' residual degrees of
    freedom, and ``σ²_i`` is the root of its score equation. EM's own step
    moves toward that root ever more slowly as the variance nears ``0``, and
    never leaves ``0``. It is taken only where no degree of freedom is left.
    A step holds ``R_i`` to at most ``M_i``, the series' spread about its own
    mean, so one wild value does not leave the series a variance it never had.
    The bound is read only where ``V₂ᵢ / V_i ≤ H_i``, with ``V₂ᵢ`` the decayed
    sum of the series' squared weights: a series back after a long absence has
    a spread near ``0`` on its first rows.

    **A long gap.** Decay scales every sum alike and moves no fit, but where a
    gap leaves nothing beside the row after it, that row's M-step takes the
    loadings to near ``0``, and EM stays there. So a step's decay ``d`` stops
    where Kish's count of the rows held, the new one of weight ``w`` among
    them, would fall under ``K``, the count a start is first tried on (or
    under the count held before the step, if that is less). It stops only once
    the model has started with estimated parameters, never while the start
    buffers rows or at given ``params``:

    .. code-block:: text

        d ← max(d, f),   (f V + w)² / (f² V₂ + w²) = min(K, V² / V₂),   V₂ = Σ w²

    The old rows then weigh ``√K − 1`` of one new row together, so a few new
    rows decide the fit again. Evenly spaced rows of equal weight never meet
    it.

    **Reference parity.** At given ``params``, the predictions, the filtered
    factors and each row's log-likelihood are statsmodels'
    ``DynamicFactor(...).filter(params)`` to rounding, and the smoothed
    factors its ``.smooth(params)`` at the lag. Estimated, the common
    component is held against ``DynamicFactorMQ.fit()`` without decay.

    **Approximation.** Online EM reads filtered moments where batch EM reads
    smoothed ones, each row's at the parameters it was filtered at. Each
    series is regressed on the factors over its own rows, so nulls and series
    that come and go are fitted exactly as a full panel is.

    **State.** With ``n`` series, ``r`` factors, order ``p`` and ``m = r (p +
    1)``: the parameters ``8 (n r + 2 n + r² p)`` bytes, the filter ``8 (m +
    m²)``, the weights ``8 (n + 2)``, the statistics ``8 ((m + 1)² + n (2 r +
    6 + r (r + 1) / 2) + 1)``, a smoother ``8 L (m + m² + 3)``, and until the
    start is accepted its test ``8 (3 n + 1)`` and the buffer, ``8 (n + 3)`` a
    row. At ``n = 100``, ``r =
    3``, ``p = 2``: about 20 KB.
    """
    model: dict[str, Any] = {"type": "dynamic_factor", "factors": factors}
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if factor_order != 1:
        model["factor_order"] = factor_order
    if smooth_lag is not None:
        model["smooth_lag"] = smooth_lag
    if params is not None:
        model["params"] = [float(v) for v in params]
    return _common(name, model, targets=targets, features=[], **common)
