"""Adaptive Random Forest builders, :func:`arf_classifier` and
:func:`arf_regressor`: a part of :mod:`rheon.spec`, split from ``_spec.py``
to keep it under the repository's file-size cap. Import them from
:mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common
from rheon._spec_words import quoted

_FOREST_KEYS = frozenset(
    {
        "n_models",
        "max_features",
        "lambda_value",
        "weighted_vote",
        "adwin_delta",
        "warning_delta",
        "grace_period",
        "delta",
        "tau",
        "merit_preprune",
        "max_depth",
        "seed",
        "max_state_bytes",
    }
)

_SKIPPED_WHEN_ABSENT["arf_classifier"] = _FOREST_KEYS | frozenset(
    {
        "emit_n_replaced",
        "split_criterion",
        "leaf_prediction",
        "nb_threshold",
        "n_splits",
        "min_branch_fraction",
        "max_share_to_split",
    }
)

_SKIPPED_WHEN_ABSENT["arf_regressor"] = _FOREST_KEYS | frozenset(
    {
        "emit_n_replaced",
        "aggregation",
        "radius",
        "max_slots",
        "min_child_weight",
        "leaf_prediction",
        "leaf_model",
        "leaf_learning_rate",
        "leaf_l2",
        "leaf_ridge",
        "leaf_standardize",
        "leaf_selector_decay",
    }
)

MaxFeatures = Literal["sqrt", "log2", "all"] | int | float


def _forest_keys(
    *,
    n_models: int,
    max_features: MaxFeatures,
    lambda_value: float,
    adwin_delta: float,
    warning_delta: float,
    grace_period: float,
    delta: float,
    tau: float,
    merit_preprune: bool,
    max_depth: int | None,
    seed: int,
) -> dict[str, Any]:
    """The keys both forests share, each left out at its default."""
    return {
        "n_models": None if n_models == 10 else n_models,
        "max_features": None if max_features == "sqrt" else max_features,
        "lambda_value": None if lambda_value == 6.0 else lambda_value,
        "adwin_delta": None if adwin_delta == 0.001 else adwin_delta,
        "warning_delta": None if warning_delta == 0.01 else warning_delta,
        "grace_period": None if grace_period == 50.0 else grace_period,
        "delta": None if delta == 0.01 else delta,
        "tau": None if tau == 0.05 else tau,
        "merit_preprune": None if merit_preprune else False,
        "max_depth": max_depth,
        "seed": None if seed == 0 else seed,
    }


@_checked
def arf_classifier(
    name: str,
    *,
    features: list[str],
    label: str,
    classes: list[str],
    n_models: int = 10,
    max_features: MaxFeatures = "sqrt",
    lambda_value: float = 6.0,
    weighted_vote: bool = True,
    adwin_delta: float = 0.001,
    warning_delta: float = 0.01,
    grace_period: float = 50.0,
    delta: float = 0.01,
    tau: float = 0.05,
    split_criterion: Literal["info_gain", "gini", "hellinger"] = "info_gain",
    leaf_prediction: Literal["adaptive", "naive_bayes", "majority"] = "adaptive",
    nb_threshold: float = 0.0,
    n_splits: int = 10,
    min_branch_fraction: float = 0.01,
    max_share_to_split: float = 0.99,
    merit_preprune: bool = True,
    max_depth: int | None = None,
    seed: int = 0,
    emit_n_replaced: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Adaptive Random Forest classifier: Hoeffding trees bagged online, each replaced on drift.

    Use it for nonlinear classification on a stream whose class boundaries
    move: each tree learns from a ``Poisson`` resample of the rows and splits
    on a random subset of the features, watches its own error rate, grows a
    background tree when that rate starts to rise, and is replaced by it
    when the rise is confirmed. Use :func:`hat_classifier` for a single tree
    that regrows its branches, or :func:`amf_classifier` for calibrated
    probabilities on a stationary stream.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``, and
    ``min_weight`` live in :mod:`rheon.spec`. ``label`` takes the place of
    ``targets``; ``half_life``, ``lam``, ``min_settled_frac``, residual
    diagnostics, and ``emit_feature_health`` are refused because the trees
    accumulate every row alike and forget a past concept by being replaced.
    Zero-weight rows and null labels emit predictions without modifying the
    forest, its detectors, or its draws.

    ``features``
        One or more numeric feature columns routed down the trees.
    ``label``
        Column holding each row's class, read as text.
    ``classes``
        At least two unique, non-empty class names in the order ``p_<class>``
        fields are written. Any non-null value outside ``classes`` is refused,
        naming the row.
    ``n_models``
        Trees in the forest, integer at least ``1``. Default ``10``.
    ``max_features``
        Features each new leaf draws to split on: ``"sqrt"`` (default,
        ``round(sqrt(k))``), ``"log2"`` (``round(log2(k))``), ``"all"``, a
        count from ``1`` to ``k``, or a share in ``(0, 1]`` of the ``k``
        features (``round(share * k)``); each is at least ``1``.
    ``lambda_value``
        Mean of the ``Poisson`` draw that weighs each row for each tree,
        finite and above ``0``. Default ``6.0``.
    ``weighted_vote``
        Whether each tree's vote is weighted by its accuracy since it was
        last replaced. Default ``True``.
    ``adwin_delta``
        Confidence of each tree's drift detector in ``(0, 1)``; a confirmed
        rise in the tree's error replaces it. ``0`` turns the drift and
        warning detectors off. Default ``0.001``.
    ``warning_delta``
        Confidence of each tree's warning detector in ``(0, 1)``, at least
        ``adwin_delta``; a rise starts a background tree. ``0`` turns it
        off, and a replaced tree then starts from a single leaf. Default
        ``0.01``.
    ``grace_period``
        Weight a leaf takes between split attempts, finite and above ``0``.
        Default ``50.0``.
    ``delta``
        Split confidence level in ``(0, 1)``. Default ``0.01``.
    ``tau``
        Non-negative tie-breaking threshold on the Hoeffding bound. Default
        ``0.05``.
    ``split_criterion``
        ``"info_gain"`` (default), ``"gini"``, or ``"hellinger"`` (two classes
        only).
    ``leaf_prediction``
        ``"adaptive"`` (default, naive Bayes where it has beaten the majority
        class at the leaf), ``"naive_bayes"``, or ``"majority"``.
    ``nb_threshold``
        Leaf weight before ``"naive_bayes"`` leaves the majority class.
        Default ``0.0``.
    ``n_splits``
        Candidate thresholds a feature is cut at, integer at least ``1``.
        Default ``10``.
    ``min_branch_fraction``
        Least share of a leaf's weight on each side of a cut, in ``[0, 0.5)``.
        Default ``0.01``.
    ``max_share_to_split``
        Majority share past which a leaf stops trying to split, in
        ``(0, 1]``. Default ``0.99``.
    ``merit_preprune``
        Whether the null split competes with the best cut. Default ``True``.
    ``max_depth``
        Optional maximum depth, integer at least ``1``. Default ``None``.
    ``seed``
        Non-negative integer seed of the ``Poisson`` draws and the feature
        subsets, keyed by seed, spec name, and group. Default ``0``.
    ``max_state_bytes``
        Maximum packed state bytes per group, shared equally across the
        trees, at least one active leaf a tree and at most the bank's
        ``max_total_bytes``. Default ``262144`` (256 KiB).
    ``emit_n_replaced``
        Whether to add ``n_replaced``: the trees replaced on a drift before the
        row. Default ``False``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, all read before learning. See `docs/OUTPUTS.md#arf_classifier
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#arf_classifier>`_
    for types and full null rules:

    ``class``
        Predicted class with the largest probability (earliest in ``classes``
        on a tie), an ``Enum`` of ``classes``. Null before ``min_weight`` or
        before any labeled row is learned.
    ``p_<class>``
        Predicted probability for each class in ``classes`` order.
    ``n_replaced``
        Present when ``emit_n_replaced=True`` (``Int64``): the trees replaced
        on a drift before the row, as the state stood when the row was
        predicted. Never null.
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
        ``half_life``, ``lam``, or ``min_settled_frac``, out-of-range
        hyperparameters, a ``warning_delta`` below ``adwin_delta``, or
        ``max_state_bytes`` below one active leaf a tree.

    .. rubric:: Update equation

    Each tree ``i`` grows as :func:`hoeffding_tree_classifier`'s does, but a
    new leaf draws ``m`` of the ``k`` features without replacement and
    observes and splits on those alone. For row ``x`` of weight ``w`` and
    class ``c``:

    .. code-block:: text

        e_i     = 1 if tree i's pre-row class differs from c else 0
        W_i.add(e_i)    a rise in mean(e) at warning_delta: start background tree B_i
        D_i.add(e_i)    a rise in mean(e) at adwin_delta:
                            tree i <- B_i (or a new leaf), W_i, D_i, a_i start again
        a_i     = accuracy of tree i since it last started (w-weighted)
        k_i     ~ Poisson(lambda_value)
        tree i and B_i  <- learn (x, c) at weight k_i w

    A detector cut to a lower error is the tree converging, not a change: the
    detector starts again and the tree stays. A prediction is
    ``p(c) = sum_i a_i p_i(c) / sum_i a_i`` (``a_i = 1`` without
    ``weighted_vote``), over the trees that have learned a row.

    .. rubric:: Examples

    Learn a boundary that turns over halfway and print the tail accuracy:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        n = 6_000
        x = rng.uniform(-1.0, 1.0, (n, 4))
        flip = np.arange(n) >= n // 2
        lab = np.where((x[:, 0] + x[:, 1] > 0) ^ flip, "pos", "neg")
        frame = pl.DataFrame({f"x{j}": x[:, j] for j in range(4)} | {"lab": lab})

        forest = rp.spec.arf_classifier(
            "forest", features=["x0", "x1", "x2", "x3"], label="lab", classes=["neg", "pos"],
        )
        out = rp.fit_predict(frame, [forest]).unnest("forest")
        acc = (out["class"].tail(1_000).cast(pl.String) == frame["lab"].tail(1_000)).mean()
        print(f"tail accuracy: {acc:.2f}")

    .. code-block:: text

        tail accuracy: 0.97

    .. rubric:: See also

    - :func:`arf_regressor`, the regression forest counterpart.
    - :func:`hat_classifier`, a single tree that regrows its branches on drift.
    - :func:`amf_classifier`, an aggregated Mondrian forest.

    .. rubric:: Notes

    **Detectors.** Only a statistically significant *rise* in a tree's error
    triggers a warning or replacement (matching the original ARF algorithm); a
    drop indicates the tree is converging and resets the detector without
    discarding the tree. Setting ``adwin_delta=0`` disables both detectors and
    their memory overhead on stationary streams.

    **State size and cost.** Each tree takes ``max_state_bytes / n_models``,
    shared with its background tree. Each tree reserves ``1,040`` bytes per
    ADWIN detector (at most ``2048`` errors in exponential buckets; none at
    ``adwin_delta=0``), ``20`` bytes per branch, ``35 + 4 * m + 8 * C`` per
    leaf, and ``40 * m * C + 8 * C`` per active leaf's observers for ``m``
    drawn features and ``C`` classes. At the cap, leaves of least promise drop
    their observers and stop splitting (and no background tree starts) while
    continuing to update class counts and detectors. Larger ``grace_period`` or
    ``leaf_prediction="majority"`` reduces per-row cost.
    """
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: arf_classifier() takes no targets, since label names the "
            "column of its classes. Pass that column as label, and leave out targets."
        )
        raise TypeError(msg)
    model: dict[str, Any] = {
        "type": "arf_classifier",
        "emit_n_replaced": True if emit_n_replaced else None,
        "classes": classes,
        "weighted_vote": None if weighted_vote else False,
        "split_criterion": None if split_criterion == "info_gain" else split_criterion,
        "leaf_prediction": None if leaf_prediction == "adaptive" else leaf_prediction,
        "nb_threshold": None if nb_threshold == 0.0 else nb_threshold,
        "n_splits": None if n_splits == 10 else n_splits,
        "min_branch_fraction": None if min_branch_fraction == 0.01 else min_branch_fraction,
        "max_share_to_split": None if max_share_to_split == 0.99 else max_share_to_split,
        **_forest_keys(
            n_models=n_models,
            max_features=max_features,
            lambda_value=lambda_value,
            adwin_delta=adwin_delta,
            warning_delta=warning_delta,
            grace_period=grace_period,
            delta=delta,
            tau=tau,
            merit_preprune=merit_preprune,
            max_depth=max_depth,
            seed=seed,
        ),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=[label], features=list(features), **common)


@_checked
def arf_regressor(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    n_models: int = 10,
    max_features: MaxFeatures = "sqrt",
    lambda_value: float = 6.0,
    aggregation: Literal["median", "mean"] = "median",
    weighted_vote: bool = False,
    adwin_delta: float = 0.001,
    warning_delta: float = 0.01,
    grace_period: float = 50.0,
    delta: float = 0.01,
    tau: float = 0.05,
    radius: float | Literal["auto"] | None = None,
    max_slots: int = 32,
    min_child_weight: float = 5.0,
    merit_preprune: bool = True,
    max_depth: int | None = None,
    leaf_prediction: Literal["mean", "model", "adaptive"] = "adaptive",
    leaf_model: Literal["perceptron", "ridge"] = "perceptron",
    leaf_learning_rate: float = 0.01,
    leaf_l2: float = 0.0,
    leaf_ridge: float = 1.0,
    leaf_standardize: bool = True,
    leaf_selector_decay: float = 0.95,
    seed: int = 0,
    emit_n_replaced: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Adaptive Random Forest regression: Hoeffding trees bagged online, each replaced on drift.

    Use it for nonlinear regression on a stream whose relationship moves:
    each tree learns from a ``Poisson`` resample of the rows and splits on a
    random subset of the features, watches its own absolute error, grows a
    background tree when that error starts to rise, and is replaced by it
    when the rise is confirmed. The forest predicts the median of its trees.
    Use :func:`hat_regressor` for a single tree that regrows its branches,
    or :func:`amf_regressor` for a stationary stream.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``min_weight``, and residual diagnostics live in :mod:`rheon.spec`.
    ``half_life``, ``lam``, ``min_settled_frac``, and linear-only switches are
    refused. Zero-weight rows predict without learning, and a null target
    skips learning for that target's forest alone. Multiplying every row's
    ``weight`` by a positive constant leaves splits and leaf models invariant
    (each linear leaf normalizes step sizes and ridge penalties by its running
    mean single-row weight).

    ``targets``
        One or more numeric target columns, each fitted with its own forest.
    ``features``
        One or more numeric feature columns routed down each tree.
    ``n_models``, ``max_features``, ``lambda_value``
        The forest, as :func:`arf_classifier` takes them. Defaults ``10``,
        ``"sqrt"``, ``6.0``.
    ``aggregation``
        How the trees' predictions are pooled: ``"median"`` (default) or
        ``"mean"``.
    ``weighted_vote``
        Whether each tree is weighted by how much lower its mean squared
        error since it last started is than the other trees'. Default
        ``False``.
    ``adwin_delta``, ``warning_delta``
        The drift and warning detectors on each tree's absolute error, as
        :func:`arf_classifier` takes them. Defaults ``0.001``, ``0.01``.
    ``grace_period``, ``delta``, ``tau``, ``merit_preprune``, ``max_depth``
        The split test, as :func:`hoeffding_tree_regressor` takes it.
        Defaults ``50.0``, ``0.01``, ``0.05``, ``True``, ``None``.
    ``radius``, ``max_slots``, ``min_child_weight``
        The observers, as :func:`hoeffding_tree_regressor` takes them.
        Defaults ``None`` (each feature's spread sets the bucket width),
        ``32``, ``5.0``.
    ``leaf_prediction``
        ``"adaptive"`` (default, the lower faded error of the mean and the
        leaf model), ``"model"``, or ``"mean"``.
    ``leaf_model``, ``leaf_learning_rate``, ``leaf_l2``
        The leaves' linear model, as :func:`hoeffding_tree_regressor` takes
        them. Defaults ``"perceptron"``, ``0.01``, ``0.0``.
    ``leaf_ridge``, ``leaf_standardize``, ``leaf_selector_decay``
        The ridge leaf's penalty, the leaves' standardizing, and the
        ``"adaptive"`` selector's error decay. Defaults ``1.0``, ``True``,
        ``0.95``.
    ``seed``
        Non-negative integer seed of the ``Poisson`` draws and the feature
        subsets, keyed by seed, spec name, and group. Default ``0``.
    ``max_state_bytes``
        Per-group packed state cap in bytes, shared equally across targets
        and then trees, at least one active leaf a tree and at most
        ``max_total_bytes``. Default ``262144`` (256 KiB).
    ``emit_n_replaced``
        Whether to add ``n_replaced_<t>``: target ``<t>``'s trees replaced on a
        drift before the row. Default ``False``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, read before learning. See `docs/OUTPUTS.md#arf_regressor
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#arf_regressor>`_
    for types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: the pre-row prediction and ``y - pred_<t>`` when the
        target is present. Null before ``min_weight`` or before the target's
        first non-null observation.
    ``n_replaced_<t>``
        Present when ``emit_n_replaced=True`` (``Int64``): target ``<t>``'s
        trees replaced on a drift before the row, as the state stood when the
        row was predicted. Never null.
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
        diagnostics, out-of-range hyperparameters, a ``warning_delta`` below
        ``adwin_delta``, or ``max_state_bytes`` below one active leaf a tree.

    .. rubric:: Update equation

    Each target's trees grow as :func:`hoeffding_tree_regressor`'s do, but a
    new leaf draws ``m`` of the ``k`` features without replacement and
    observes and splits on those alone; the leaf model reads all ``k``. For
    row ``x`` of weight ``w`` and target ``y``:

    .. code-block:: text

        e_i     = |y - y_hat_i|                 tree i's pre-row prediction
        W_i.add(e_i)    a rise in mean(e) at warning_delta: start background tree B_i
        D_i.add(e_i)    a rise in mean(e) at adwin_delta:
                            tree i <- B_i (or a new leaf), W_i, D_i, MSE_i start again
        MSE_i   = w-weighted mean of e_i^2 since tree i last started
        k_i     ~ Poisson(lambda_value)
        tree i and B_i  <- learn (x, y) at weight k_i w

    A detector cut to a lower error is the tree converging: the detector
    starts again and the tree stays. A prediction is the median (or mean)
    of ``y_hat_i`` over the trees that have learned a row; under
    ``weighted_vote``, the weighted median (or mean) with weights
    ``v_i = sum_j MSE_j - MSE_i``, normalized to sum to ``1``.

    .. rubric:: Examples

    Fit a relationship whose sign flips halfway and print the tail MAE:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(11)
        n = 6_000
        x0 = rng.uniform(-2.0, 2.0, n)
        x1 = rng.uniform(-2.0, 2.0, n)
        sign = np.where(np.arange(n) < n // 2, 1.0, -1.0)
        y = sign * np.where(x0 > 0, 2.0 + x1, -1.0 - x1) + 0.1 * rng.standard_normal(n)
        frame = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

        forest = rp.spec.arf_regressor("forest", targets=["y"], features=["x0", "x1"])
        out = rp.fit_predict(frame, [forest]).unnest("forest")
        mae = out["resid_y"].tail(1_000).abs().mean()
        print(f"tail MAE: {mae:.2f}")

    .. code-block:: text

        tail MAE: 0.12

    .. rubric:: See also

    - :func:`arf_classifier`, the classification forest counterpart.
    - :func:`hat_regressor`, a single tree that regrows its branches on drift.
    - :func:`amf_regressor`, an aggregated Mondrian regression forest.

    .. rubric:: Notes

    **Detectors.** Only a statistically significant *rise* in a tree's absolute
    error triggers a warning or replacement; a drop indicates convergence and
    resets the detector without replacing the tree (see :func:`arf_classifier`).
    Setting ``adwin_delta=0`` disables detectors on stationary streams.

    **State size and cost.** Each target's forest takes
    ``max_state_bytes / n_targets``, split equally across its ``n_models``
    trees (each sharing its budget with its background tree). Each tree
    reserves ``1,976`` bytes per ADWIN detector (none at ``adwin_delta=0``),
    ``20`` bytes per branch, ``51 + 4 * m`` plus its linear model per leaf, and
    :func:`hoeffding_tree_regressor`'s observers for its ``m`` drawn features.
    At the cap, leaves of least promise drop their observers and stop splitting
    while continuing to update leaf sums, leaf models, and detectors. Larger
    ``grace_period``, ``aggregation="mean"``, or ``leaf_prediction="mean"``
    reduces per-row cost.
    """
    radius_val = None if radius == "auto" else radius
    model: dict[str, Any] = {
        "type": "arf_regressor",
        "emit_n_replaced": True if emit_n_replaced else None,
        "aggregation": None if aggregation == "median" else aggregation,
        "weighted_vote": True if weighted_vote else None,
        "radius": radius_val,
        "max_slots": None if max_slots == 32 else max_slots,
        "min_child_weight": None if min_child_weight == 5.0 else min_child_weight,
        "leaf_prediction": None if leaf_prediction == "adaptive" else leaf_prediction,
        "leaf_model": None if leaf_model == "perceptron" else leaf_model,
        "leaf_learning_rate": None if leaf_learning_rate == 0.01 else leaf_learning_rate,
        "leaf_l2": None if leaf_l2 == 0.0 else leaf_l2,
        "leaf_ridge": None if leaf_ridge == 1.0 else leaf_ridge,
        "leaf_standardize": None if leaf_standardize else False,
        "leaf_selector_decay": None if leaf_selector_decay == 0.95 else leaf_selector_decay,
        **_forest_keys(
            n_models=n_models,
            max_features=max_features,
            lambda_value=lambda_value,
            adwin_delta=adwin_delta,
            warning_delta=warning_delta,
            grace_period=grace_period,
            delta=delta,
            tau=tau,
            merit_preprune=merit_preprune,
            max_depth=max_depth,
            seed=seed,
        ),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)
