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
    """Online aggregated Mondrian forest classifier.

    A forest of Mondrian trees grown online, each one's prediction an exact
    average over every pruning of the tree (Mourtada, Gaïffas and Scornet,
    2021). A Mondrian tree needs no split test and no grace period: each row
    that lands outside a node's box of the features seen so far may cut it,
    at a random time and place, so the trees grow with the data, and the
    weights over the prunings decide how deep the prediction reads. The
    class probabilities are smoothed counts, so they are calibrated from the
    first rows, and the forest learns nonlinear boundaries and interactions.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``, ``group``,
    ``weight`` and ``min_weight``, are in :mod:`rheon.spec`. A ``label``
    column takes the place of ``targets``. Neither ``half_life``, ``lam``
    nor ``min_settled_frac`` applies: the trees and their weights
    accumulate every row alike, without exponential decay. A row of weight
    ``w`` adds ``w`` to the class counts of every node on its path and
    ``w`` times its log-loss to their weights. A row of weight 0 is scored
    without changing a tree, and a row with a null label is scored without
    learning. No residual diagnostic or ``emit_feature_health`` applies.
    The cuts' rate is the features' raw extent, so a feature on a scale
    many times the others' takes most of the cuts: give features of
    comparable spread.

    This model's own parameters, river's ``forest.AMFClassifier``'s names:

    ``label``
        The column that holds each row's class, read as a key: any dtype
        with a string form, so ``["0", "1"]`` for an integer column and
        ``["true", "false"]`` for a boolean one.
    ``classes``
        Every value the label can hold, in the order the ``p_<class>``
        fields are written. Required, at least two, each named once and
        none ``""``. A value outside ``classes`` is refused, naming the row.
    ``n_estimators``
        The number of trees, at least 1. Default ``10``.
    ``step``
        The step ``eta`` of the exponential weights over the prunings,
        finite and above 0: larger trusts deep nodes sooner. Default
        ``1.0``, the paper's for the log-loss.
    ``use_aggregation``
        Average over the prunings (default ``True``). ``False`` predicts
        from the leaf each tree routes the row to.
    ``dirichlet``
        The prior count ``alpha`` added to each class at every node,
        finite and above 0. Default ``0.5``, Jeffreys' prior.
    ``split_pure``
        Let a node that has seen one class only be cut (default
        ``False``, river's).
    ``max_nodes``
        The most nodes a tree keeps, at least 1; ``None`` (default) leaves
        the count to ``max_state_bytes``.
    ``seed``
        The seed of the cuts' draws (default ``0``). The draws are a
        counter-based stream keyed by the seed, the spec's name and the
        group, so the same rows give the same forest in any chunking, on
        any platform, and two groups draw apart.
    ``max_state_bytes``
        Per-group packed state cap in bytes. Default ``262144`` (256 KB),
        ceiling ``67108864`` (64 MiB), refused below one root node a tree.
        A node takes ``56 + 16 k + 8 C`` bytes for ``k`` features and ``C``
        classes, and the cap sets each tree's node budget: at the default
        cap with 10 trees and 2 classes, a tree holds 251 nodes at 2
        features (125 cuts, roughly 126 impure rows of deepening), 112
        nodes at 10 features (55 cuts), and 30 nodes at 50 features (14
        cuts); with 10 classes and 10 features, 88 nodes (43 cuts). When a
        tree first reaches its budget, the bank emits a one-time warning,
        stops cutting, and goes on learning in the nodes it has. Loading a
        saved forest under a smaller cap than its held bytes is refused:
        pass ``max_state_bytes`` at least as large as the saved forest.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields, all read before the row is learned.
    `docs/OUTPUTS.md#amf_classifier
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#amf_classifier>`_
    gives each field's type and when it is null:

    ``class``
        The class with the largest predicted probability (earliest in
        ``classes`` on a tie), an ``Enum`` of ``classes`` in their order.
        Null before ``min_weight`` and before any labeled row is learned.
    ``p_<class>``
        One per class in ``classes`` order: the forest's probability, the
        mean of its trees', summing to 1.
    ``weight_sum``
        Total weight accepted by the model before the row.
    ``settled_frac``
        Always null (no exponential decay).
    ``withheld_reason``
        Why the row's prediction was withheld, or null.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), ``TypeError`` for
    ``targets`` (pass ``label`` instead), and ``ValueError`` for fewer than
    two ``classes``, duplicate or empty class names, ``half_life``, ``lam``
    or ``min_settled_frac``, out-of-range hyperparameters, ``label`` listed
    in ``features``, or ``max_state_bytes`` below one root node a tree or
    above 64 MiB.

    .. rubric:: The update

    Each node ``v`` keeps the box ``[l_v, u_v]`` of the features its rows
    had, a split time ``tau_v``, class counts ``n_v``, and two log-weights.
    A row ``x`` of weight ``w`` and class ``c`` walks each tree from the
    root:

    .. code-block:: text

        eta(x) = sum_j max(0, x_j - u_vj) + max(0, l_vj - x_j)
        E ~ Exp(eta(x))
        if tau_v + E < tau_child(v):        (always at a leaf)
            cut feature j with probability (its extension) / eta(x),
            at a threshold uniform in the gap between the box and x_j;
            the old node becomes one child, a new leaf the other
        p_v(c) = (n_v(c) + alpha) / (sum n_v + alpha C)     before the row
        log_weight(v)  <- log_weight(v) - step * w * (-ln p_v(c))
        n_v(c) <- n_v(c) + w;  extend the box to x

    and then back up the path (Context Tree Weighting)

    .. code-block:: text

        log_weight_tree(leaf) = log_weight(leaf)
        log_weight_tree(v)    = ln(0.5 exp(log_weight(v))
                                   + 0.5 exp(log_weight_tree(left) + log_weight_tree(right)))

    The tree's prediction mixes the nodes on the row's path down from the
    root, stopping at ``v`` with probability ``0.5 exp(log_weight(v) -
    log_weight_tree(v))`` (1 at the leaf): the exact posterior average over
    every pruning. The forest's is the mean of its trees'. Packed state size
    per group is ``64 + n_estimators (16 + N (56 + 16 k + 8 C))`` bytes for
    ``N`` nodes a tree.

    .. rubric:: Example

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
    - :func:`hoeffding_tree_classifier`, one tree whose splits a Hoeffding
      bound decides.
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
    """Online aggregated Mondrian forest for regression.

    A forest of Mondrian trees grown online for each target, each tree's
    prediction an exact average over every pruning of it (Mourtada, Gaïffas
    and Scornet, 2021): a nonlinear regression with interactions and no
    split test, whose depth the data decide through the weights over the
    prunings. It supports multiple targets and formula targets, and the
    residual diagnostics (``emit_sigma``, ``conformal``, ``emit_metrics``,
    ``emit_drift``, ``resid_quantiles``).

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``, ``group``,
    ``weight``, ``min_weight`` and residual diagnostics, are in
    :mod:`rheon.spec`. Neither ``half_life``, ``lam`` nor
    ``min_settled_frac`` applies: the trees and their weights accumulate
    every row alike, without exponential decay. A row of weight 0 is scored
    without changing a tree, and a null target skips learning on that
    target's forest alone. Linear-only readings (``max_error_inflation``,
    ``emit_error_inflation``, ``emit_influence``, ``emit_se_coef``,
    ``emit_robust_se``, ``emit_support_coef``) are refused. The cuts' rate
    is the features' raw extent, so give features of comparable spread.

    This model's own parameters, river's ``forest.AMFRegressor``'s names
    where it has them:

    ``n_estimators``
        The number of trees for each target, at least 1. Default ``10``.
    ``step``
        The step ``eta`` of the exponential weights over the prunings,
        finite and above 0, in the units ``step_scale`` names. Default
        ``1.0``.
    ``step_scale``
        What a node's squared loss is divided by before ``step`` weighs it:

        - ``"residual"`` (default): the forest's own mean squared
          out-of-sample error for the target over the rows before, each
          row's error that of the prediction made before the row was
          learned. The weights are then a Gaussian likelihood's at the
          noise the forest measures, and free of the target's units.
        - ``"target"``: the target's own weighted variance over the rows
          before. Also free of the target's units; at a target of unit
          variance it is river's form.
        - ``"absolute"``: nothing, river's and the paper's form. The loss is
          then in the target's units squared, so one ``step`` weighs
          evidence 100 times as heavily once the target is in units 10
          times smaller: with ``step=1`` on a smooth target of standard
          deviation 0.33, the aggregated forest's error was 2.7 times the
          unaggregated one's, and 5 times at a tenth of the scale.

        Until the scale is above 0, no node's weight moves. On a grid of
        three signals and five noise levels at two caps and two lengths (60
        cells), ``"residual"`` had the lower error than ``"target"`` in 47,
        up to 23% lower and at most 3.2% higher; on a smooth target with
        little noise its error was 0.164 against ``"target"``'s 0.200 and
        river's 0.204 (``"absolute"`` at unit variance). The residual
        scale keeps 16 bytes a target, and reuses the row's own prediction.
    ``use_aggregation``
        Average over the prunings (default ``True``). ``False`` predicts
        from the leaf each tree routes the row to.
    ``max_nodes``
        The most nodes a tree keeps, at least 1; ``None`` (default) leaves
        the count to ``max_state_bytes``.
    ``seed``
        The seed of the cuts' draws (default ``0``). The draws are a
        counter-based stream keyed by the seed, the spec's name and the
        group, so the same rows give the same forest in any chunking, on
        any platform, and two groups draw apart.
    ``max_state_bytes``
        Per-group packed state cap in bytes, shared equally across targets.
        Default ``262144`` (256 KB), ceiling ``67108864`` (64 MiB), refused
        below one root node a tree. A node takes ``64 + 16 k`` bytes for
        ``k`` features, and the cap sets each tree's node budget: at the
        default cap with 10 trees and 1 target, each tree holds 272 nodes
        at 2 features (136 rows of deepening), 116 nodes at 10 features (58
        rows), and 30 nodes at 50 features (15 rows); 4 targets at 10
        features hold 29 nodes a tree (15 rows). When a tree first reaches
        its budget, the bank emits a one-time warning, stops cutting, and
        goes on learning in the nodes it has. Loading a saved forest under
        a smaller cap than its held bytes is refused: pass
        ``max_state_bytes`` at least as large as the saved forest.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields, read before the row is learned.
    `docs/OUTPUTS.md#amf_regressor
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#amf_regressor>`_
    gives each field's type and when it is null:

    ``pred_<t>``
        The forest's prediction before learning the row: the mean of its
        trees' averages over their prunings. Null before the target's
        weight reaches ``min_weight`` or before its first non-null
        observation.
    ``resid_<t>``
        Target minus ``pred_<t>``.
    ``weight_sum``
        Total weight accepted by the model before the row.
    ``settled_frac``
        Always null (no exponential decay).
    ``withheld_reason``
        Why the row's prediction was withheld, or null.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), and ``ValueError`` for
    ``half_life``, ``lam`` or ``min_settled_frac``, out-of-range
    hyperparameters, linear-only diagnostics, or ``max_state_bytes`` below
    one root node a tree or above 64 MiB.

    .. rubric:: The update

    Each target's trees grow as :func:`amf_classifier`'s do (a cut where a
    row extends a node's box, at a time ``Exp(eta(x))`` after the node's).
    Each node keeps the weighted mean ``mu_v`` of its rows' target. A row
    ``(x, y)`` of weight ``w``, with ``s^2`` the scale ``step_scale`` names,
    read before the row:

    .. code-block:: text

        log_weight(v) <- log_weight(v) - step * w * 0.5 (mu_v - y)^2 / s^2
        mu_v <- mu_v + (w / (W_v + w)) (y - mu_v);  W_v <- W_v + w
        log_weight_tree as in amf_classifier (Context Tree Weighting)

        "residual": s^2 = sum w_r (y_r - pred_r)^2 / sum w_r   over rows predicted before
        "target":   s^2 = sum w_r (y_r - ybar)^2 / sum w_r     over rows learned before
        "absolute": s^2 = 1

    A tree's prediction mixes the means on the row's path, stopping at
    ``v`` with probability ``0.5 exp(log_weight(v) - log_weight_tree(v))``;
    the forest's is the mean of its trees'. Packed state size per group is
    ``64 + T (48 + n_estimators (16 + N (64 + 16 k)))`` bytes for ``T``
    targets and ``N`` nodes a tree.

    .. rubric:: Example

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

        tail MAE: 0.38

    .. rubric:: See also

    - :func:`amf_classifier`, the classification forest counterpart.
    - :func:`hoeffding_tree_regressor`, one tree whose splits a Hoeffding
      bound decides, with linear leaves.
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
