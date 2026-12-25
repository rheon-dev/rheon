"""The contextual bandit builder, :func:`bandit`: a part of
:mod:`rheon._spec` in a file of its own, keeping that one under
``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents it with the rest.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _checked, _common
from rheon._spec_words import _SKIPPED_WHEN_ABSENT, quoted


@_checked
def bandit(
    name: str,
    *,
    features: list[str],
    arm: str,
    arms: list[str],
    reward: str,
    policy: Literal["linucb", "lints", "epsilon_greedy"] = "linucb",
    alpha: float | Literal["auto"] | None = None,
    confidence: float | None = None,
    epsilon: float | None = None,
    ridge: float = 1.0,
    seed: int | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Disjoint linear contextual bandit over a logged arm and reward stream.

    Use it to recommend an arm from context features and evaluate LinUCB,
    linear Thompson sampling, or epsilon-greedy online over logged feedback.
    Use :func:`rls` for exponentially weighted regression without arm
    selection, or :func:`ew_class` for supervised classification over labeled
    classes.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``half_life``, ``lam``,
    ``gap_cap``, ``min_weight``, ``embargo``, and ``group`` live in
    :mod:`rheon.spec`. ``reward`` and ``arm`` take the place of ``targets``,
    and residual-based diagnostic switches are refused. Zero-weight rows and
    rows with null ``arm`` or ``reward`` emit recommendations without modifying
    any arm's fit.

    ``features``
        One or more numeric context feature columns read on every row.
    ``arm``
        Column holding each row's logged arm, read as text.
    ``arms``
        At least two unique, non-empty arm names in the order ``score_<arm>``
        fields and per-arm coefficients are written. Any non-null logged arm
        outside ``arms`` is refused, naming the row.
    ``reward``
        Numeric column holding each row's logged reward for the logged ``arm``.
    ``policy``
        Arm-selection rule:

        .. list-table::
           :header-rows: 1
           :widths: 22 78

           * - ``policy``
             - selection rule
           * - ``"linucb"`` (default)
             - upper confidence bound
               ``m_r + u' theta_a + alpha * sigma_hat * sqrt(u' A_a^-1 u)``,
               deterministic given the state
           * - ``"lints"``
             - linear Thompson sampling drawing
               ``theta_tilde_a ~ N(theta_a, (alpha * sigma_hat)^2 A_a^-1)``
               from Philox and picking ``argmax_a (m_r + u' theta_tilde_a)``
           * - ``"epsilon_greedy"``
             - uniformly random arm with probability ``epsilon`` and greedy arm
               ``argmax_a (m_r + u' theta_a)`` with probability
               ``1 - epsilon``; writes the exact propensity in ``p_arm``
    ``alpha``
        Non-negative finite exploration multiplier in posterior standard
        deviations, or ``"auto"`` for ``policy="linucb"``. Defaults to
        ``"auto"`` for ``"linucb"`` (simultaneous Student-t upper quantile
        ``t_{nu}(1 - (1 - confidence) / (2 * K))`` across ``K = len(arms)``
        arms with ``nu = max(1, W - sum_a df_a)``) and ``1.0`` for ``"lints"``
        (exact posterior sampling). ``0.0`` gives pure greedy scoring;
        ``"auto"`` is refused under ``"lints"``, and ``alpha`` is refused under
        ``"epsilon_greedy"``.
    ``confidence``
        Simultaneous two-sided confidence level in ``(0, 1)`` for
        ``policy="linucb"`` when ``alpha`` is omitted or ``"auto"``. Default
        ``None`` (``0.95``). Refused beside an explicit numeric ``alpha`` or
        under other policies.
    ``epsilon``
        Uniform exploration probability in ``[0, 1]`` for
        ``policy="epsilon_greedy"``. Default ``None`` (``0.1``); refused under
        ``"linucb"`` and ``"lints"``.
    ``ridge``
        Positive finite per-arm prior precision in pseudo-rows, each of the
        learned rows' own decayed mean weight, applied as ``ridge * I`` in
        pooled standardized context coordinates and never decayed. Default ``1.0``.
    ``seed``
        Non-negative integer seed for the counter-based Philox draw stream used
        by ``"lints"`` and ``"epsilon_greedy"``. Default ``None`` (``0``).
    ``max_state_bytes``
        Fixed per-group state byte cap, checked when the spec is built. Default
        ``262144`` (256 KiB), at most the bank's ``max_total_bytes``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, all except ``coef`` read before learning. See
    `docs/OUTPUTS.md#bandit
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#bandit>`_ for
    types and full null rules:

    ``arm``
        Recommended arm as an ``Enum`` of ``arms`` in their declared order.
    ``score``
        Score of the recommended arm.
    ``score_<arm>``
        Per-arm UCB score (``"linucb"``), Thompson draw (``"lints"``), or
        greedy mean reward (``"epsilon_greedy"``) in ``arms`` order.
    ``p_arm``
        Present only under ``policy="epsilon_greedy"``: exact selection
        propensity (``1 - epsilon + epsilon / K`` for the greedy arm,
        ``epsilon / K`` for an exploratory arm).
    ``weight_sum``
        Accumulated weight across all positive-weight rows before this row and
        before its decay. ``min_weight`` checks only decayed weight from rows
        with both logged ``arm`` and ``reward``.
    ``settled_frac``, ``withheld_reason``
        Shared readiness fields (:mod:`rheon.spec`).
    ``coef``
        Post-row per-arm linear coefficients in raw feature coordinates
        flattened in ``arms`` order (``[intercept] + features`` when
        ``fit_intercept=True``, else ``features``). Features with no spread yet
        carry slope ``0.0``. Mapped by :func:`coef_index`.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` (pass ``reward`` and ``arm`` instead) or invalid shared
        parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For fewer than two ``arms`` or duplicate/empty arm names, unknown
        ``policy``, policy-mismatched ``alpha`` / ``confidence`` / ``epsilon``,
        out-of-range numeric settings, ``reward`` or ``arm`` overlapping
        ``features`` or each other, list-valued ``min_weight``,
        ``emit_target_weight=True``, residual diagnostic switches, or fixed
        state exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    The model tracks pooled exponentially decayed context moments ``(m, v)``
    (or raw second moments ``raw`` when ``fit_intercept=False``), pooled mean
    reward ``m_r`` (``0`` when ``fit_intercept=False``), and each arm's
    decayed centered reward sum of squares ``S_yy,a``, read strictly before
    each row. Over active coordinates with positive spread, let
    ``u = [1, (x_j - m_j) / sqrt(v_j)]`` (or ``[x_j / sqrt(raw_j)]`` without an
    intercept), with undecayed prior ``ridge * I`` and per-arm decayed data
    moments ``(D_a, d_a)`` centered on ``m_r``. Each row's weight ``w`` is read
    over ``w_bar``, the decayed mean weight of the rows that taught any arm, in
    ``D_a``, ``d_a``, ``S_yy,a`` and ``W``. ``W`` then counts rows, as ``ridge``
    and ``df_a`` do, and multiplying every weight by one constant changes no
    score. ``w_bar`` is exactly 1 while every weight is 0 or 1:

    .. code-block:: text

        w_bar     = (sum lam^age * w) / (sum lam^age)      over learned rows
        A_a       = ridge * I + D_a,            theta_a = A_a^-1 d_a
        RSS_a     = max(0, S_yy,a - d_a' A_a^-1 d_a - ridge * ||theta_a||^2)
        df_a      = dim(u) - ridge * tr(A_a^-1)
        sigma_hat = sqrt((sum_a RSS_a) / (W - sum_a df_a))
        width_a   = sigma_hat * sqrt(u' A_a^-1 u)
        LinUCB:          score_a = m_r + u' theta_a + alpha * width_a
        LinTS:           score_a = m_r + u' theta_tilde_a,
                         theta_tilde_a ~ N(theta_a, (alpha * sigma_hat)^2 A_a^-1)
        epsilon_greedy:  score_a = m_r + u' theta_a

    After predicting a positive-weight row ``w > 0`` with logged ``(a*, r)``,
    ``(x, r)`` folds into the pooled moments and into arm ``a*``'s decayed sums
    and ``S_yy,a*``, while unpulled arms decay by ``lam``.

    .. rubric:: Examples

    Recommend arms from context ``x0`` where arm ``"a"`` pays ``x0`` and arm
    ``"b"`` pays ``-x0``:

    .. code-block:: python

        import polars as pl
        import rheon.polars as rp

        df = pl.DataFrame({
            "x0": [1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0],
            "arm": ["a", "a", "b", "b", "a", "b", "a", "b"],
            "reward": [1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0],
        })
        spec = rp.spec.bandit(
            "b",
            features=["x0"],
            arm="arm",
            arms=["a", "b"],
            reward="reward",
            policy="linucb",
            alpha=0.5,
            half_life=50.0,
        )
        out = rp.ModelBank([spec]).fit_predict(df)
        # Arm a pays x0 and arm b pays -x0: the last two rows go to the arm
        # the data favors for their x0.
        print(out["b"].struct.field("arm").to_list()[-2:])

    .. code-block:: text

        ['a', 'b']

    .. rubric:: See also

    - :func:`rls`, exponentially weighted recursive least squares without arm
      selection.
    - :func:`ew_class`, streaming Gaussian classification over labeled classes.

    .. rubric:: Notes

    **Scale equivariance and exact per-arm ridge RSS.** Because the undecayed
    prior ``ridge * I`` lives in pooled standardized coordinates, the intercept
    prior centers on ``m_r``, and exploration widths multiply by ``sigma_hat``,
    recommendations are invariant to positive reward scaling, constant reward
    shifts (when ``fit_intercept=True``), and per-feature affine transforms. A row
    before any reward is learned differs: every arm scores 0 there whatever the
    rewards' level, so do not read that score as a reward.
    Computing ``sigma_hat`` directly from each arm's ridge RSS ``S_yy,a``
    rather than pre-row recursive residuals keeps a shared context effect from
    inflating ``sigma_hat``. Before ``W - sum_a df_a > 0`` and ``sigma_hat >
    0`` (or while no feature has spread under ``fit_intercept=False``),
    exploratory policies pull arms in turn starting with the least decayed
    learned weight. Under finite decay, unpulled arms lose data at the decay
    rate and revert toward an average arm (mean ``m_r`` and prior width
    ``sigma_hat * ||u|| / sqrt(ridge)``) instead of staying locked out.

    **Deterministic draws and platforms.** Stochastic policies (``"lints"`` and
    ``"epsilon_greedy"``) read from a counter-based Philox4x64-10 draw stream
    keyed by ``(seed, group)`` and spec name, indexed by prior positive-weight
    learned rows plus preceding unlearned evaluation rows (in
    :meth:`~rheon.polars.ModelBank.predict` or under ``embargo``). Every
    decision draws afresh, zero-weight rows share the next row's draw, and
    one-row ``predict`` matches the next learning step to the bit. Without
    decay, portable IEEE arithmetic and ``libm`` special functions make outputs
    identical to the bit across platforms; under decay, platform ``lam`` math
    agrees to its last bits.
    """
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: bandit() takes no targets, since reward and arm name "
            "the reward and logged-arm columns. Pass those columns as reward and arm, and "
            "leave out targets."
        )
        raise TypeError(msg)
    model: dict[str, Any] = {
        "type": "bandit",
        "arms": arms,
        "policy": policy,
        "alpha": alpha,
        "confidence": confidence,
        "epsilon": epsilon,
        "ridge": ridge,
        "seed": seed,
    }
    skipped = _SKIPPED_WHEN_ABSENT["bandit"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    return _common(name, model, targets=[reward, arm], features=features, **common)
