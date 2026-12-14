"""The vector autoregression builder, :func:`vector_ar`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


def _names(v: str | list[str]) -> list[str]:
    return [v] if isinstance(v, str) else list(v)


@_checked
def vector_ar(
    name: str,
    *,
    targets: TargetList,
    lags: int,
    features: list[str] | None = None,
    ridge: float | None = None,
    select: Literal["aic", "aicc", "bic", "hqic", "fpe"] | None = None,
    causality: list[dict[str, Any]] | None = None,
    causality_kind: Literal["f", "wald", "ssr_f", "ssr_chi2", "lr"] | None = None,
    solve_every: float | Duration | None = None,
    max_rows_between_solves: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    snapshot_every: float | Duration | None = None,
    max_rows_between_snapshots: int | None = None,
    window_budget: dict[Literal["thin", "refuse"], float] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Exponentially weighted vector autoregression with online Granger causality tests.

    Use it when multiple series predict one another across lags or when you
    need per-row Granger tests, impulse responses, or variance decompositions
    via :meth:`ModelBank.vector_ar`. Use :func:`ar` when targets evolve
    independently, go null on different rows, or number in the dozens, or use
    :func:`ewridge` for custom lag columns built in a query.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``half_life``, ``lam``,
    ``gap_cap``, ``min_weight``, ``group``, and residual diagnostics live in
    :mod:`rheon.spec`. ``half_life`` or ``lam`` decays the joint running sums
    in clock units, and ``fit_intercept`` controls the constant ``c`` (matching
    statsmodels' ``trend="c"`` vs. ``trend="n"``). Zero-weight rows and rows
    with any null target skip learning and do not enter the lag buffer (though
    rows with null targets still emit predictions); ``embargo`` is refused.

    ``targets``
        One or more numeric target columns fitted jointly in one VAR system.
    ``lags``
        Autoregressive order ``p >= 1`` applying lags ``1`` through ``p`` of
        every target. Required. Lags count learned rows, not clock units;
        session changes or gaps past ``gap_cap`` empty the lag buffer while
        keeping fitted moments.
    ``features``
        Optional exogenous feature columns included in every equation, ordered
        before the lags in ``coef`` to match statsmodels' ``params``. Default
        ``None``.
    ``ridge``
        Non-negative finite ridge penalty on lag and feature slopes on the
        weighted-mean scale of ``z zᵀ``, never applied to the intercept.
        Default ``None`` (``0.0``, least squares). Refused beside ``select``,
        ``causality``, and ``emit_se_coef``, and disables least-squares tables
        on :meth:`ModelBank.vector_ar`.
    ``select``
        Online lag-order selector evaluated at each solve: ``"aic"``,
        ``"aicc"``, ``"bic"``, ``"hqic"``, or ``"fpe"`` chooses ``q`` in
        ``0..p`` minimizing the criterion using Kish's effective count
        ``n = (sum w)² / sum w²``. ``"aicc"`` applies the Bedrick-Tsai
        finite-sample multivariate correction (reducing to Hurvich-Tsai for one
        series) and skips orders with ``n - m - k - 1 <= 0`` (``m``
        coefficients per equation, ``k`` targets). Prefer ``"aicc"`` or
        ``"bic"`` under finite ``half_life`` because bounded effective counts
        cause uncorrected ``"aic"`` to overfit. Requires ``ridge=0``; default
        ``None``.
    ``causality``
        List of Granger causality test dicts ``{"caused": ..., "causing": ...}``
        naming disjoint sets of target columns (omitting ``"causing"`` tests
        all remaining targets). Test ``i`` writes ``causality<i>_stat`` and
        ``causality<i>_p``. Requires ``ridge=0``; default ``None``.
    ``causality_kind``
        Test statistic and reference law for every entry in ``causality``, from
        Wald statistic ``W_stat``, ``q`` restrictions, residual degrees of
        freedom ``df``, and Kish count ``n``: ``"f"`` (default, ``W_stat / q``
        against ``F(q, k * df)``), ``"wald"`` (``W_stat`` against ``chi2(q)``),
        ``"ssr_f"`` (``W_stat / q`` against ``F(q, df)``), ``"ssr_chi2"``
        (``n * W_stat / df`` against ``chi2(q)``), or ``"lr"``
        (``n * ln(1 + W_stat / df)`` against ``chi2(q)``). The last three
        accept only a single caused series.
    ``solve_every``
        Solve cadence in clock units (or a duration on a temporal clock), as in
        :func:`ewridge`. Coefficients, order selection, tests, and standard
        errors refresh on each solve and hold between solves. Default ``None``.
    ``max_rows_between_solves``
        Maximum rows between solves, as in :func:`ewridge`. Default ``None``.
    ``window_size``
        Hard window cutoff in clock units (rows without a clock, or a duration
        on a temporal clock), as in :func:`ewridge`. Rows older than
        ``window_size`` drop from the fit, though a row inside the window may
        read earlier lags. Default ``None``.
    ``closed``
        Hard window boundary rule: ``"right"`` (default) excludes rows at exact
        age ``window_size``, while ``"both"`` includes them.
    ``snapshot_every``
        Snapshot spacing in clock units for hard-window subtraction, as in
        :func:`ewridge`. Default ``None``.
    ``max_rows_between_snapshots``
        Maximum rows between hard-window snapshots, as in :func:`ewridge`.
        Default ``None``.
    ``window_budget``
        Per-group memory limit in MiB for hard-window snapshots, thinning or
        refusing past the cap as in :func:`ewridge`. Default
        ``{"refuse": 256}``.
    ``max_state_bytes``
        Fixed per-group state byte cap, verified with checked 64-bit arithmetic
        before allocating when the spec is built. Default ``262144`` (256 KiB),
        at most the bank's ``max_total_bytes``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row. See `docs/OUTPUTS.md#vector_ar
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#vector_ar>`_
    for types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: pre-row prediction from all targets' lags and row features,
        and ``y - pred`` when the target is present. Null while lags refill,
        while the fit is not identified, past ``max_error_inflation``, or below
        ``min_weight``.
    ``weight_sum``
        Accumulated weight across all rows before this row and before its
        decay, including the opening ``p`` rows and rows with null targets.
    ``settled_frac``, ``withheld_reason``
        Shared readiness fields (:mod:`rheon.spec`). ``withheld_reason`` reads
        ``below_warm_rows`` while lags refill, ``not_identified`` while moments
        are singular, or ``above_max_error_inflation`` at the noise gate.
    ``coef``
        Post-row coefficients per target matching statsmodels' ``params``:
        ``intercept`` (when fitted), exogenous features, then ``lag1_<s>``,
        ``lag2_<s>``, and so on across targets ``<s>``. Named by
        :func:`coef_index`; null until the fit is identified.
    ``causality<i>_stat``, ``causality<i>_p``
        Present for each test in ``causality``: statistic and p-value from the
        latest solve before the row. Null until the fit is identified with
        ``df > 0`` and ``min_weight`` is met.
    ``order``
        Present when ``select`` is set: chosen lag order from the latest solve.

    Optional diagnostic switches add their fields as documented in
    :mod:`rheon.spec`. ``emit_se_coef=True`` emits statsmodels' ``bse``.

    .. rubric:: Raises

    ``TypeError``
        For invalid shared parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For ``lags < 1``, ``lags`` past ``2**20`` when ``max_state_bytes`` is
        omitted, negative or non-finite ``ridge``, positive ``ridge`` beside
        ``select``, ``causality``, or ``emit_se_coef``, malformed or
        overlapping ``causality`` dicts, single-equation ``causality_kind`` on
        multi-target tests, ``embargo``, or fixed state overflowing 64-bit byte
        counts or exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    Let ``z_t = [x_t, y_{t-1}, ..., y_{t-p}]`` (length ``d = e + k * p``) and
    ``v_t = [z_t, y_t]``:

    .. code-block:: text

        y_t    = c + B_x x_t + A_1 y_{t-1} + ... + A_p y_{t-p} + u_t
        pred_t = c + B' z_t                        from the fit before the row
        W'     = lam * W + w                       weight_sum reads W
        W_y'   = lam * W_y + w                     learned row only (all targets non-null)
        M'     = (lam * W_y * M + w * v vᵀ) / W_y' centered weighted mean of [z, y]
        B      = (S_zz + ridge * I)⁻¹ S_zy         at each solve
        c      = y_bar - B' z_bar
        SSE    = S_yy - S_zyᵀ B                    residual co-moments

    From one Cholesky factor ``S_zz = L Lᵀ`` and Kish's count
    ``n = W_y² / sum w²``, each solve computes residual covariance and Granger
    Wald statistics without refitting restricted models:

    .. code-block:: text

        df     = n - (d + 1)
        Sigma  = SSE * n / df
        W_stat = df * tr(SSE_E⁻¹ * B_REᵀ * G⁻¹ * B_RE)

    where ``R`` selects the causing series' lag columns, ``E`` selects the
    caused equations, ``G = (S_zz⁻¹)_RR``, and ``B_RE = B[R, E]``.

    .. rubric:: Examples

    Simulate two series where ``a`` drives ``b`` at lag 1 and check Granger
    p-values in both directions after 5,000 rows:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(4)
        a, b = [0.0], [0.0]
        for _ in range(5_000):
            a.append(0.5 * a[-1] + rng.standard_normal())
            b.append(0.3 * b[-1] + 0.4 * a[-2] + rng.standard_normal())
        pl.DataFrame({"a": a, "b": b}).write_parquet("pair.parquet")

        model = rp.spec.vector_ar(
            "v",
            targets=["a", "b"],
            lags=2,
            causality=[{"caused": "b", "causing": "a"}, {"caused": "a", "causing": "b"}],
            half_life=float("inf"),
        )
        out = pl.scan_parquet("pair.parquet").rheon.fit_predict([model]).collect()
        last = out["v"][-1]
        print(f"a -> b: p = {last['causality0_p']:.0e}")
        print(f"b -> a: p = {last['causality1_p']:.2f}")

    .. code-block:: text

        a -> b: p = 1e-190
        b -> a: p = 0.98

    .. rubric:: See also

    - :func:`ar`, for independent per-target autoregressions.
    - :meth:`ModelBank.vector_ar`, for impulse responses, variance
      decompositions, companion roots, long-run means, order tables, and
      post-hoc Granger tests.
    - :func:`ewridge`, for least squares on custom lag columns built in a
      query.

    .. rubric:: Notes

    **Choosing between ar and vector_ar.** Per-row work is ``(k * p + e + k)²``
    on one shared Gram versus ``k * (p + e)²`` in :func:`ar`, and any null
    target skips learning for the whole VAR system. With one target and no
    features, both produce identical fits to rounding.

    **Reference parity.** Without decay and at ``ridge=0``, coefficients,
    ``Sigma``, standard errors, and causality tests match statsmodels'
    ``VAR(y, exog).fit(p)`` within ``1e-12`` of the largest coefficient, and
    ``select`` criteria, impulse responses, and variance decompositions match
    ``select_order``, ``irf``, and ``fevd``. Under decay, coefficients match
    weighted least squares at weights ``w * lam**age``.

    **Identification and warm-up gates.** Predictions open once
    ``S_zz + ridge * I`` is positive definite (every Cholesky pivot above
    ``1e-10`` of its diagonal, rechecked at every solve under ``window_size``)
    and :func:`ewridge`'s noise gate passes. That gate requires
    ``sqrt(1 + edf / (n_kish - edf - 1)) <= max_error_inflation`` (default
    ``sqrt(2)``), so ``min_weight`` defaults to ``0``. Under ``select``, orders
    must pass positive definiteness and keep at least ``k`` residual degrees of
    freedom so ``SSE`` stays non-singular.

    **Standard errors and test size under decay.** Under decay, covariance
    ``(S_zz⁻¹ / n) ⊗ Sigma`` uses Kish's effective count ``n``. On 1,000 null
    2-series VAR(1) streams of 2,000 rows, the 5% ``"f"`` test rejected 4.4% at
    ``lam=0.99`` (199 effective rows) and 3.6% at ``lam=0.95`` (39 effective
    rows), holding nominal size once memory spans a few hundred rows and
    staying conservative below that. Tests and standard errors emit null while
    ``df <= 0``.

    **State sizing and on-demand reads.** With ``k`` targets, ``e`` features,
    ``d = e + k * p``, ``K = d + k + 1``, and ``T`` causality tests, per-group
    state uses ``8 * k * p`` bytes for lags,
    ``8 * (4 * K² + 17 * K + 64) + 8 * (k - 1) * (4 * K + 16)`` for moments,
    ``8 * (2 * k * (d + 1) + T + 10)`` for the latest solve, and 2 KiB of
    metadata. The default 256 KiB cap fits up to 41 lags of 2 targets, 15 of 5,
    or 7 of 10 (10 targets at 10 lags take 462,088 bytes). Each hard-window
    snapshot holds about ``K² / 2 + k * K`` numbers.
    :meth:`ModelBank.vector_ar` computes impulse responses, variance
    decompositions, stability roots, and ad-hoc tests on demand without adding
    per-row state.
    """
    model: dict[str, Any] = {
        "type": "vector_ar",
        "lags": lags,
        "window_size": window_size,
        "closed": closed,
        "snapshot_every": snapshot_every,
        "max_rows_between_snapshots": max_rows_between_snapshots,
        "window_budget": window_budget,
    }
    # Each absent when not given, as the Rust spec leaves it out, so a bank
    # reports the dict this made (`ModelBank.specs`).
    if ridge is not None:
        model["ridge"] = ridge
    if select is not None:
        model["select"] = select
    if causality is not None:
        tests: list[dict[str, Any]] = []
        for t in causality:
            if "caused" not in t:
                msg = (
                    f"spec {name!r}: each causality test is a dict with a 'caused' key, the "
                    f"series whose equations it reads, but one is {t!r}. Add 'caused'."
                )
                raise ValueError(msg)
            one: dict[str, Any] = {"caused": _names(t["caused"])}
            causing = t.get("causing")
            if causing is not None:
                one["causing"] = _names(causing)
            tests.append(one)
        model["causality"] = tests
    if causality_kind is not None:
        model["causality_kind"] = causality_kind
    if solve_every is not None:
        model["solve_every"] = solve_every
    if max_rows_between_solves is not None:
        model["max_rows_between_solves"] = max_rows_between_solves
    return _common(name, model, targets=targets, features=features or [], **common)
