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
    alpha: float | None = None,
    epsilon: float | None = None,
    ridge: float = 1.0,
    seed: int | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Disjoint linear contextual bandit over a logged arm and reward stream.

    Use it to recommend an arm from context features and evaluate linear
    bandit policies online over logged bandit feedback: LinUCB
    (``policy="linucb"``), linear Thompson sampling (``policy="lints"``), or
    linear epsilon-greedy (``policy="epsilon_greedy"``). Each arm keeps its own
    exponentially weighted ridge regression whose data decays and whose ridge
    prior does not, so an arm that stops being logged returns to the prior.
    Every row's recommendation is read strictly before the row is learned.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``half_life``, ``lam``, ``gap_cap``, ``min_weight``, ``embargo`` and
    ``group``, are in :mod:`rheon.spec`. ``reward`` and ``arm`` take the
    place of ``targets``. No diagnostic that reads regression residuals
    applies, and each such switch is refused by name. This model's own:

    ``features``
        Context feature columns read on every row.
    ``arm``
        The column that holds each row's logged arm, read as text (any dtype
        with a string form). On a row whose ``arm`` or ``reward`` is null,
        the model recommends an arm and scores every arm without updating any
        arm's fit.
    ``arms``
        Every arm name the bandit chooses among, in the order the
        ``score_<arm>`` fields and per-arm coefficients are written.
        Required, at least two, each unique and non-empty. A non-null logged
        arm not listed in ``arms`` is refused, naming the row.
    ``reward``
        The numeric column that holds each row's logged reward for the logged
        ``arm``.
    ``policy``
        The arm-selection rule:

        .. list-table::
           :header-rows: 1
           :widths: 22 78

           * - ``policy``
             - selection rule
           * - ``"linucb"`` (default)
             - upper confidence bound ``x' theta_a + alpha * sqrt(x' A_a^-1 x)``;
               deterministic given the state
           * - ``"lints"``
             - linear Thompson sampling drawing ``theta_tilde_a ~ N(theta_a,
               alpha^2 A_a^-1)`` from the counter-based Philox draw stream
               and choosing ``argmax_a x' theta_tilde_a``
           * - ``"epsilon_greedy"``
             - chooses a uniformly random arm with probability ``epsilon``
               and the greedy arm ``argmax_a x' theta_a`` with probability
               ``1 - epsilon``; emits the exact selection probability in
               ``p_arm``
    ``alpha``
        Exploration multiplier (at least 0) for ``"linucb"`` and ``"lints"``.
        Default ``1.0`` for those policies; ``0.0`` recovers pure greedy
        scoring. Refused under ``policy="epsilon_greedy"``.
    ``epsilon``
        Uniform exploration probability in ``[0, 1]`` for
        ``policy="epsilon_greedy"``. Default ``0.1``. Refused under
        ``policy="linucb"`` and ``policy="lints"``.
    ``ridge``
        Per-arm ridge prior precision ``ridge > 0``: ``A_a = ridge * I`` before
        any data, never decayed. Default ``1.0``.
    ``seed``
        Non-negative integer seed for the counter-based Philox4x64-10 draw
        stream used by ``"lints"`` and ``"epsilon_greedy"``. Default ``None``, which is 0, so a run
        draws the same stream every time.
    ``max_state_bytes``
        The most bytes a group may hold, at most the bank's
        ``max_total_bytes``: per arm the data's information matrix, right-hand
        side and decay, and the Cholesky factor read from them, all fixed by
        the number of arms and features. Default 256 KiB (``262_144``). Checked
        when the spec is built.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields, all but ``coef`` read before the row is learned.
    `docs/OUTPUTS.md#bandit
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#bandit>`_
    gives each field's type and when it is null:

    ``arm``
        The recommended arm, an ``Enum`` of ``arms`` in their order.
    ``score``
        The score of the recommended arm.
    ``score_<arm>``
        One per arm in ``arms`` order: the arm's UCB score (``"linucb"``),
        Thompson sample (``"lints"``), or greedy mean reward
        (``"epsilon_greedy"``).
    ``p_arm``
        Present only under ``policy="epsilon_greedy"``: the probability this
        row's own draw gave the recommended arm (``1 - epsilon + epsilon / K``
        for the greedy arm, ``epsilon / K`` for a non-greedy exploratory arm).
        Every row of positive weight draws afresh, so it is each row's
        propensity.
    ``weight_sum``
        The accumulated weight of every row of positive weight, before the
        row and before its decay. ``min_weight`` is checked instead against
        the weight of the rows that taught an arm (a logged arm and reward),
        since a row with no reward teaches nothing.
    ``settled_frac``
        How far the model had come toward its steady state under decay before
        the row, null where nothing decays.
    ``withheld_reason``
        Why the row's fields were withheld, null where they were not.
    ``coef``
        Per-arm linear coefficients after the row is learned, flattened in
        ``arms`` order, each holding ``[intercept] + features`` (or
        ``features`` when ``fit_intercept=False``). :func:`coef_index` maps
        each position to ``(arm, term)``.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), ``TypeError`` for ``targets``,
    since this model takes ``reward`` and ``arm``, and ``ValueError`` naming
    the problem for:

    - fewer than two ``arms``, a duplicate arm, or an empty arm name;
    - a ``policy`` other than ``"linucb"``, ``"lints"`` or ``"epsilon_greedy"``;
    - ``alpha`` given with ``policy="epsilon_greedy"``, or ``epsilon`` given with
      ``policy="linucb"`` or ``"lints"``;
    - ``alpha < 0``, ``epsilon`` outside ``[0, 1]``, or ``ridge <= 0``;
    - ``reward`` or ``arm`` also listed in ``features``, or equal to each
      other;
    - a list-valued ``min_weight``, ``emit_target_weight=True``, or a
      residual-based switch such as ``emit_sigma``;
    - a configuration whose fixed state exceeds ``max_state_bytes``.

    .. rubric:: The update

    Each arm ``a`` keeps its data's information ``D_a`` and right-hand side
    ``d_a``, decayed, apart from its ridge prior, and ``g_a``, the decay since
    the arm was last logged. With ``z = [1, x]`` (when ``fit_intercept=True``)
    and decay ``λ`` from ``half_life`` or ``lam``:

    .. code-block:: text

        A_a = ridge I + g_a D_a,       theta_a = A_a^-1 (g_a d_a)
        width_a = sqrt(z' A_a^-1 z)                 (at most ||z|| / sqrt(ridge))
        LinUCB:          score_a = z' theta_a + alpha * width_a
        LinTS:           score_a = z' theta_tilde_a,  theta_tilde_a ~ N(theta_a, alpha^2 A_a^-1)
        epsilon_greedy:  score_a = z' theta_a

    A row is read at ``g_a`` decayed over its own step, so a clock gap widens
    that row's exploration. Then, on every row, ``g_a <- λ g_a`` for every
    arm, and on a row of weight ``w > 0`` with non-null
    ``(reward, arm) = (r, a*)``:

    .. code-block:: text

        D_a* <- g_a* D_a* + w z z',   d_a* <- g_a* d_a* + w r z,   g_a* <- 1
        weight_sum <- λ weight_sum + w

    An arm no longer logged loses its data at the decay's pace and reads, in
    the limit, as a fresh arm: mean 0 and width ``||z|| / sqrt(ridge)``.

    .. rubric:: Example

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

    - :func:`rls`, exponentially weighted recursive least squares for a
      numeric target without arm selection.
    - :func:`ew_class`, streaming Gaussian classification over labeled
      classes.

    .. rubric:: Notes

    **Deterministic draws.** Stochastic policies (``"lints"`` and
    ``"epsilon_greedy"``) draw from a counter-based Philox4x64-10 stream keyed by
    ``(seed, group)`` and the spec name. A decision's draws sit at the count of
    rows of positive weight stepped before it, plus, for a row only scored, the
    rows of positive weight scored ahead of it that the model has not learned
    yet (a :meth:`~rheon.polars.ModelBank.predict` call's earlier rows, the rows
    an ``embargo`` holds). So every decision draws afresh, a zero-weight row
    draws with the next row of weight, as if it were absent, a one-row
    ``predict`` equals the next step to the last bit, and outputs are
    invariant to chunking, saving and restoring.

    **Platforms.** The draws and every read use IEEE arithmetic and ``sqrt``
    alone, so with no decay a bandit gives the same bits on every platform;
    under decay the factor ``λ`` comes from the platform's math library, and
    the outputs agree across platforms to its last bits.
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
        "epsilon": epsilon,
        "ridge": ridge,
        "seed": seed,
    }
    skipped = _SKIPPED_WHEN_ABSENT["bandit"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    return _common(name, model, targets=[reward, arm], features=features, **common)
