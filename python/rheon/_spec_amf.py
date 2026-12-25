"""Aggregated Mondrian forest builders, :func:`amf_classifier` and
:func:`amf_regressor`: a part of :mod:`rheon.spec`, split from ``_spec.py``
to keep it under the repository's file-size cap. Import them from
:mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common
from rheon._spec_words import quoted

_SKIPPED_WHEN_ABSENT["amf_classifier"] = frozenset(
    {
        "n_estimators",
        "step",
        "use_aggregation",
        "dirichlet",
        "split_pure",
        "max_nodes",
        "seed",
        "max_state_bytes",
    }
)

_SKIPPED_WHEN_ABSENT["amf_regressor"] = frozenset(
    {
        "n_estimators",
        "step",
        "step_scale",
        "use_aggregation",
        "max_nodes",
        "seed",
        "max_state_bytes",
    }
)


@_checked
def amf_classifier(
    name: str,
    *,
    features: list[str],
    label: str,
    classes: list[str],
    n_estimators: int = 10,
    step: float = 1.0,
    use_aggregation: bool = True,
    dirichlet: float = 0.5,
    split_pure: bool = False,
    max_nodes: int | None = None,
    seed: int = 0,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Online aggregated Mondrian forest classifier with Context Tree Weighting.

    Use it for nonlinear classification with calibrated class probabilities
    from the opening rows and no grace period or split test to tune. Use
    :func:`hoeffding_tree_classifier` for a single compact tree under a tight
    memory budget, or :func:`ew_class` for Gaussian classes or exponential
    decay.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``, and
    ``min_weight`` live in :mod:`rheon.spec`. ``label`` takes the place of
    ``targets``; ``half_life``, ``lam``, ``min_settled_frac``, residual
    diagnostics, and ``emit_feature_health`` are refused because Mondrian trees
    accumulate all rows without exponential decay. Zero-weight rows and null
    labels emit predictions without modifying any tree. Put features on
    comparable scales because cut rates depend on raw feature range extensions. The
    scale of ``weight`` matters too: a node's log-weights add ``weight`` times the log
    loss, and its class counts meet the ``dirichlet`` prior, so heavier rows trust deep
    nodes sooner. Divide ``weight`` by a typical value, so that it is about 1.

    ``features``
        One or more numeric feature columns routed down every tree.
    ``label``
        Column holding each row's class, read as text (for example
        ``["0", "1"]`` for integers or ``["true", "false"]`` for booleans).
    ``classes``
        At least two unique, non-empty class names in the order ``p_<class>``
        fields are written. Any non-null value outside ``classes`` is refused,
        naming the row.
    ``n_estimators``
        Number of Mondrian trees in the forest, integer at least ``1``. Default
        ``10``.
    ``step``
        Positive finite learning rate ``eta`` for Context Tree Weighting
        log-weights over prunings; larger values trust deeper nodes sooner.
        Default ``1.0`` (Bayesian log-loss weighting).
    ``use_aggregation``
        When ``True`` (default), predicts the exact posterior average over all
        prunings of each tree; when ``False``, predicts from the reached leaf
        alone.
    ``dirichlet``
        Positive finite Dirichlet prior count ``alpha`` added to each class at
        every node. Default ``0.5`` (Jeffreys' prior).
    ``split_pure``
        Whether a node that has seen only one class may be cut. Default
        ``False`` (matches river's ``AMFClassifier``).
    ``max_nodes``
        Optional maximum nodes per tree, integer at least ``1``. Default
        ``None`` (set by ``max_state_bytes``).
    ``seed``
        Non-negative integer seed for the counter-based Philox cut draw stream,
        keyed by seed, spec name, and group. Default ``0``.
    ``max_state_bytes``
        Maximum packed state bytes per group, at least one root node per tree
        and at most the bank's ``max_total_bytes`` (1 GiB by default;
        ``float("inf")`` lifts it). Default ``67108864`` (64 MiB), larger than
        other models' 256 KiB because forest accuracy on long streams depends
        on tree depth. The cap is an upper bound, not an upfront allocation;
        loading a saved forest requires ``max_state_bytes`` at least as large
        as the saved bytes.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, all read before learning. See `docs/OUTPUTS.md#amf_classifier
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#amf_classifier>`_
    for types and full null rules:

    ``class``
        Predicted class with the largest probability (earliest in ``classes``
        on a tie), an ``Enum`` of ``classes``. Null before ``min_weight`` or
        before any labeled row is learned.
    ``p_<class>``
        Predicted probability for each class in ``classes`` order (mean across
        trees), summing to ``1``.
    ``weight_sum``
        Total weight accepted by the model before this row.
    ``settled_frac``
        Always null because no exponential decay applies.
    ``withheld_reason``
        Reason predictions were withheld, or null when emitted.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` (pass ``label`` instead) or invalid shared parameter
        types (:mod:`rheon.spec`).
    ``ValueError``
        For fewer than two ``classes``, duplicate or empty class names,
        ``half_life``, ``lam``, or ``min_settled_frac``, ``label`` listed in
        ``features``, out-of-range hyperparameters, or ``max_state_bytes``
        below one root node per tree (or above ``max_total_bytes`` when
        building the bank).

    .. rubric:: Update equation

    Each node ``v`` stores feature box ``[l_v, u_v]``, split time ``tau_v``,
    class counts ``n_v``, and two Context Tree Weighting log-weights. For row
    ``x`` of weight ``w`` and class ``c`` walking down each tree:

    .. code-block:: text

        eta(x) = sum_j max(0, x_j - u_vj) + max(0, l_vj - x_j)
        E ~ Exp(eta(x))
        if tau_v + E < tau_child(v) and budget allows:
            cut feature j with probability (extension_j / eta(x))
            uniformly in the gap between [l_vj, u_vj] and x_j
        p_v(c) = (n_v(c) + alpha) / (sum n_v + alpha * C)      before learning
        log_weight(v) <- log_weight(v) + step * w * ln p_v(c)
        n_v(c)        <- n_v(c) + w;   extend [l_v, u_v] to x

    Back up the path from leaf to root:

    .. code-block:: text

        log_weight_tree(leaf) = log_weight(leaf)
        log_weight_tree(v)    = ln(0.5 * exp(log_weight(v))
                                   + 0.5 * exp(log_weight_tree(left) + log_weight_tree(right)))

    Each tree averages predictions along ``x``'s path, stopping at node ``v``
    with probability ``0.5 * exp(log_weight(v) - log_weight_tree(v))`` (``1``
    at the leaf), and the forest averages its trees.

    .. rubric:: Examples

    Learn a quadrant XOR boundary and print tail accuracy:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        x0 = rng.uniform(-1.0, 1.0, 4_000)
        x1 = rng.uniform(-1.0, 1.0, 4_000)
        lab = np.where(x0 * x1 > 0, "pos", "neg")
        frame = pl.DataFrame({"x0": x0, "x1": x1, "lab": lab})

        forest = rp.spec.amf_classifier(
            "forest", features=["x0", "x1"], label="lab", classes=["neg", "pos"],
        )
        out = rp.fit_predict(frame, [forest]).unnest("forest")
        acc = (out["class"].tail(1_000).cast(pl.String) == frame["lab"].tail(1_000)).mean()
        print(f"tail accuracy: {acc:.2f}")

    .. code-block:: text

        tail accuracy: 1.00

    .. rubric:: See also

    - :func:`amf_regressor`, the regression forest counterpart.
    - :func:`hoeffding_tree_classifier`, a single incremental classification
      tree with a Hoeffding split test.
    - :func:`ew_class`, exponentially weighted Gaussian classification.
    - `Choose a forest's memory cap
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/choose-a-forests-memory-cap.md>`_,
      sizing ``max_state_bytes`` and ``n_estimators``.

    .. rubric:: Notes

    **Node budget and post-saturation box stretching.** Each node takes
    ``56 + 16 * k + 8 * C`` bytes for ``k`` features and ``C`` classes, giving
    total packed state ``64 + n_estimators * (16 + N * (56 + 16 * k + 8 * C))``
    bytes for ``N`` nodes per tree. Each cut adds two nodes, so a tree of
    budget ``N`` makes ``(N - 1) / 2`` cuts (at 64 MiB with 10 trees and 2
    classes: 64,527 nodes per tree at 2 features, 28,926 at 10, and 7,695 at
    50; 22,671 at 10 classes and 10 features). When a tree first hits its node
    budget, the bank emits a one-time :class:`~rheon.ReadinessWarning` and
    stops cutting; incoming rows still adjust class counts, pruning weights,
    and continue stretching existing leaf boxes ``[l_v, u_v]`` to enclose new
    points. Because saturated leaf boxes keep stretching, raising
    ``max_state_bytes`` later on a saturated forest allows new splits only in
    newly reached regions outside those stretched boxes—start with a larger cap
    when deeper trees are needed.

    **Accuracy, memory, and throughput against river.** On a 3-of-10-feature
    ball with 5% flipped classes over three seeds (evaluated on the final
    quarter), tail log-loss relative to unbounded river 0.26.1
    ``AMFClassifier`` was +29% at 256 KiB, +13.5% at 4 MiB, +4.7% at 32 MiB,
    and +2.3% at 64 MiB after 200,000 rows (within seed spread). At equal tight
    memory (4 MiB, 20,000 rows), 5 trees beat 10 (log-loss 0.545 vs. 0.553) by
    growing deeper; at 32 MiB, 10 beat 5 (0.521 vs. 0.538). Nodes use 104 to
    232 bytes versus river's 760 to 1,180 bytes in Python, running at 4.4 us
    per row (256 KiB) to 22 us (64 MiB) versus river's 530 us on Apple M4 Pro.
    """
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: amf_classifier() takes no targets, since label names the "
            "column of its classes. Pass that column as label, and leave out targets."
        )
        raise TypeError(msg)
    model: dict[str, Any] = {
        "type": "amf_classifier",
        "classes": classes,
        "n_estimators": None if n_estimators == 10 else n_estimators,
        "step": None if step == 1.0 else step,
        "use_aggregation": None if use_aggregation else False,
        "dirichlet": None if dirichlet == 0.5 else dirichlet,
        "split_pure": True if split_pure else None,
        "max_nodes": max_nodes,
        "seed": None if seed == 0 else seed,
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=[label], features=list(features), **common)


@_checked
def amf_regressor(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    n_estimators: int = 10,
    step: float = 1.0,
    step_scale: Literal["residual", "target", "absolute"] = "residual",
    use_aggregation: bool = True,
    max_nodes: int | None = None,
    seed: int = 0,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Online aggregated Mondrian forest for regression with Context Tree Weighting.

    Use it for smooth or interacting nonlinear regression without tuning a
    grace period or split threshold, with optional residual diagnostics and
    multiple targets. Use :func:`hoeffding_tree_regressor` for linear leaves or
    per-leaf prediction intervals under a smaller memory budget, or
    :func:`krls` for kernel ridge regression.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``min_weight``, and residual diagnostics live in :mod:`rheon.spec`.
    ``half_life``, ``lam``, ``min_settled_frac``, and linear-only switches
    (``max_error_inflation``, ``emit_error_inflation``, ``emit_influence``,
    ``emit_se_coef``, ``emit_robust_se``, ``emit_support_coef``) are refused
    because trees accumulate all rows without exponential decay. Zero-weight
    rows predict without learning, and null targets skip learning only for that
    target's forest. Put features on comparable scales because cut rates depend
    on raw feature range extensions. The scale of ``weight`` matters too: a node's
    log-weights add ``weight`` times the scaled loss, so heavier rows trust deep nodes
    sooner. Divide ``weight`` by a typical value, so that it is about 1.

    ``targets``
        One or more numeric target columns, each fitted with its own forest.
    ``features``
        One or more numeric feature columns routed down every tree.
    ``n_estimators``
        Number of Mondrian trees per target, integer at least ``1``. Default
        ``10``.
    ``step``
        Positive finite learning rate ``eta`` for Context Tree Weighting
        log-weights over prunings, measured in ``step_scale`` units. Default
        ``1.0``.
    ``step_scale``
        Variance denominator dividing each node's squared loss before weighting
        by ``step``: ``"residual"`` (default, the forest's running pre-row mean
        squared error, matching a Gaussian likelihood free of target units),
        ``"target"`` (the target's running weighted variance), or
        ``"absolute"`` (``1.0``, matching river's ``AMFRegressor`` on raw
        squared target units). Node weights do not move until the scale is
        positive.
    ``use_aggregation``
        When ``True`` (default), predicts the exact posterior average over all
        prunings of each tree; when ``False``, predicts from the reached leaf
        alone.
    ``max_nodes``
        Optional maximum nodes per tree, integer at least ``1``. Default
        ``None`` (set by ``max_state_bytes``).
    ``seed``
        Non-negative integer seed for the counter-based Philox cut draw stream,
        keyed by seed, spec name, and group. Default ``0``.
    ``max_state_bytes``
        Maximum packed state bytes per group, shared equally across targets and
        trees, at least one root node per tree and at most the bank's
        ``max_total_bytes`` (1 GiB by default; ``float("inf")`` lifts it).
        Default ``67108864`` (64 MiB), larger than other models' 256 KiB
        because forest accuracy on long streams depends on tree depth. The cap
        is an upper bound, not an upfront allocation; loading a saved forest
        requires ``max_state_bytes`` at least as large as the saved bytes.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, read before learning. See `docs/OUTPUTS.md#amf_regressor
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#amf_regressor>`_
    for types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: pre-row mean across trees of each tree's pruning average,
        and ``y - pred_<t>`` when the target is present. Null before
        ``min_weight`` or before the target's first non-null observation.
    ``weight_sum``
        Total weight accepted by the model before this row.
    ``settled_frac``
        Always null because no exponential decay applies.
    ``withheld_reason``
        Reason predictions were withheld, or null when emitted.

    Optional residual diagnostics add their fields as documented in
    :mod:`rheon.spec`.

    .. rubric:: Raises

    ``TypeError``
        For invalid shared parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For ``half_life``, ``lam``, or ``min_settled_frac``, linear-only
        diagnostics, out-of-range hyperparameters, or ``max_state_bytes`` below
        one root node per tree (or above ``max_total_bytes`` when building the
        bank).

    .. rubric:: Update equation

    Each target's trees grow as in :func:`amf_classifier` (cutting a node box
    when ``tau_v + Exp(eta(x)) < tau_child(v)`` and budget allows). Each node
    keeps the weighted mean ``mu_v`` of its rows' target. For row ``(x, y)`` of
    weight ``w`` and pre-row scale ``s^2`` selected by ``step_scale``:

    .. code-block:: text

        log_weight(v) <- log_weight(v) - step * w * 0.5 * (mu_v - y)^2 / s^2
        mu_v          <- mu_v + (w / (W_v + w)) * (y - mu_v);   W_v <- W_v + w
        extend [l_v, u_v] to x;   log_weight_tree via Context Tree Weighting

        "residual": s^2 = sum w_r (y_r - pred_r)^2 / sum w_r   (pre-row errors)
        "target":   s^2 = sum w_r (y_r - y_bar)^2 / sum w_r    (prior targets)
        "absolute": s^2 = 1

    Each tree mixes node means along ``x``'s path, stopping at ``v`` with
    probability ``0.5 * exp(log_weight(v) - log_weight_tree(v))`` (``1`` at the
    leaf), and the forest averages its trees.

    .. rubric:: Examples

    Fit a quadrant interaction and print tail MAE over the last 1,000 rows:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(11)
        x0 = rng.uniform(-2.0, 2.0, 4_000)
        x1 = rng.uniform(-2.0, 2.0, 4_000)
        y = np.where(x0 > 0, 2.0 * x1, -2.0 * x1) + 0.1 * rng.standard_normal(4_000)
        frame = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

        reg = rp.spec.amf_regressor("reg", targets=["y"], features=["x0", "x1"])
        out = rp.fit_predict(frame, [reg]).unnest("reg")
        mae = out["resid_y"].tail(1_000).abs().mean()
        print(f"tail MAE: {mae:.2f}")

    .. code-block:: text

        tail MAE: 0.12

    .. rubric:: See also

    - :func:`amf_classifier`, the classification forest counterpart.
    - :func:`hoeffding_tree_regressor`, a single incremental regression tree
      with linear leaves and leaf intervals.
    - :func:`krls`, online kernel ridge regression.
    - `Choose a forest's memory cap
      <https://github.com/rheon-dev/rheon/blob/main/docs/how-to/choose-a-forests-memory-cap.md>`_,
      sizing ``max_state_bytes`` and ``n_estimators``.

    .. rubric:: Notes

    **Target-scale invariance.** Under ``step_scale="absolute"`` with
    ``step=1``, rescaling a target by 0.1 multiplies squared loss weights by
    100 (raising error 2.7x on a smooth target of sd 0.33 and 5x at a tenth of
    that scale). Across 60 test cells (three target functions, five noise
    levels, two caps, two lengths), default ``"residual"`` beat ``"target"`` in
    47 cells while adding only 16 bytes per target. Error fell by up to 23% and
    rose by at most 3.2% (0.164 vs. 0.200 and river's 0.204 on a low-noise
    smooth target).

    **Node budget and post-saturation box stretching.** Each node takes
    ``64 + 16 * k`` bytes for ``k`` features, giving packed state
    ``64 + T * (48 + n_estimators * (16 + N * (64 + 16 * k)))`` bytes for
    ``T`` targets and ``N`` nodes per tree. Each cut adds two nodes, so a tree
    deepens for roughly ``N / 2`` distinct rows. At 64 MiB with 10 trees and 1
    target, that is 69,904 nodes per tree at 2 features, 29,959 at 10, and
    7,767 at 50 (7,489 with 4 targets at 10 features, or 2,995 with 100 trees).
    When a tree first hits its node budget, the bank emits a one-time
    :class:`~rheon.ReadinessWarning` and stops cutting; incoming rows still
    adjust node means, pruning weights, and continue stretching existing leaf
    boxes ``[l_v, u_v]`` to enclose new points. Because saturated leaf boxes
    keep stretching, raising ``max_state_bytes`` later on a saturated forest
    allows new splits only in newly reached regions outside those stretched
    boxes—start with a larger cap when deeper trees are needed.

    **Accuracy, memory, and throughput against river.** On a smooth
    unit-variance target of 5 of 10 uniform features plus 0.1 Gaussian noise
    over three seeds (evaluated on the final quarter), tail RMSE relative to
    unbounded river 0.26.1 ``AMFRegressor`` at 20,000 rows was +60% at 256 KiB,
    +21% at 4 MiB, +8% at 16 MiB, +2% at 32 MiB, and -3% at 64 MiB. After
    200,000 rows, RMSE fell from 0.734 at 256 KiB to 0.414 at 64 MiB (where
    river required over 5 GB). At equal tight memory (4 MiB, 20,000 rows), 5
    trees beat 10 (0.545 vs. 0.556); at 32 MiB, 10 beat 5 (0.470 vs. 0.492).
    Nodes use 96 to 224 bytes versus river's 870 to 1,190 bytes in Python,
    running at 2.9 us per row (256 KiB) to 18 us (64 MiB) versus river's
    390 us on Apple M4 Pro.
    """
    model: dict[str, Any] = {
        "type": "amf_regressor",
        "n_estimators": None if n_estimators == 10 else n_estimators,
        "step": None if step == 1.0 else step,
        "step_scale": None if step_scale == "residual" else step_scale,
        "use_aggregation": None if use_aggregation else False,
        "max_nodes": max_nodes,
        "seed": None if seed == 0 else seed,
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)
