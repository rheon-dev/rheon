"""Hoeffding adaptive tree builders, :func:`hat_classifier` and
:func:`hat_regressor`: a part of :mod:`rheon.spec`, split from ``_spec.py``
to keep it under the repository's file-size cap. Import them from
:mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common
from rheon._spec_words import quoted

_DRIFT_KEYS = frozenset(
    {
        "grace_period",
        "delta",
        "tau",
        "merit_preprune",
        "max_depth",
        "bootstrap_sampling",
        "drift_window_threshold",
        "adwin_delta",
        "switch_significance",
        "seed",
        "max_state_bytes",
    }
)

_SKIPPED_WHEN_ABSENT["hat_classifier"] = _DRIFT_KEYS | frozenset(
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

_SKIPPED_WHEN_ABSENT["hat_regressor"] = _DRIFT_KEYS | frozenset(
    {
        "emit_n_replaced",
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


def _drift_keys(
    *,
    grace_period: float,
    delta: float,
    tau: float,
    merit_preprune: bool,
    max_depth: int | None,
    bootstrap_sampling: bool,
    drift_window_threshold: int,
    adwin_delta: float,
    switch_significance: float,
    seed: int,
) -> dict[str, Any]:
    """The keys both trees share, each left out at its default."""
    return {
        "grace_period": None if grace_period == 200.0 else grace_period,
        "delta": None if delta == 1e-7 else delta,
        "tau": None if tau == 0.05 else tau,
        "merit_preprune": None if merit_preprune else False,
        "max_depth": max_depth,
        "bootstrap_sampling": None if bootstrap_sampling else False,
        "drift_window_threshold": (
            None if drift_window_threshold == 300 else drift_window_threshold
        ),
        "adwin_delta": None if adwin_delta == 0.002 else adwin_delta,
        "switch_significance": None if switch_significance == 0.05 else switch_significance,
        "seed": None if seed == 0 else seed,
    }


@_checked
def hat_classifier(
    name: str,
    *,
    features: list[str],
    label: str,
    classes: list[str],
    grace_period: float = 200.0,
    delta: float = 1e-7,
    tau: float = 0.05,
    split_criterion: Literal["info_gain", "gini", "hellinger"] = "info_gain",
    leaf_prediction: Literal["adaptive", "naive_bayes", "majority"] = "adaptive",
    nb_threshold: float = 0.0,
    n_splits: int = 10,
    min_branch_fraction: float = 0.01,
    max_share_to_split: float = 0.99,
    merit_preprune: bool = True,
    max_depth: int | None = None,
    bootstrap_sampling: bool = True,
    drift_window_threshold: int = 300,
    adwin_delta: float = 0.002,
    switch_significance: float = 0.05,
    seed: int = 0,
    emit_n_replaced: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Hoeffding adaptive tree classifier: a Hoeffding tree that regrows a branch on drift.

    Use it for nonlinear classification on a stream whose class boundaries
    move: each branch watches its own error rate, grows an alternate subtree
    when that rate rises, and swaps the alternate in once it is significantly
    better. Use :func:`hoeffding_tree_classifier` for a stationary stream, or
    :func:`amf_classifier` for calibrated probabilities from a forest.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``, and
    ``min_weight`` live in :mod:`rheon.spec`. ``label`` takes the place of
    ``targets``; ``half_life``, ``lam``, ``min_settled_frac``, residual
    diagnostics, and ``emit_feature_health`` are refused because the tree
    accumulates every row alike and forgets a past concept by its drift
    detectors. Zero-weight rows and null labels emit predictions without
    modifying the tree, its detectors, or its draws.

    ``features``
        One or more numeric feature columns routed down the tree.
    ``label``
        Column holding each row's class, read as text.
    ``classes``
        At least two unique, non-empty class names in the order ``p_<class>``
        fields are written. Any non-null value outside ``classes`` is refused,
        naming the row.
    ``grace_period``
        Weight a leaf takes between split attempts, finite and above ``0``.
        Default ``200.0``.
    ``delta``
        Split confidence level in ``(0, 1)``. Default ``1e-7``.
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
    ``bootstrap_sampling``
        Whether each leaf update is weighted by a ``Poisson(1)`` draw, as
        online bagging does. Default ``True``.
    ``drift_window_threshold``
        Rows both a subtree and its alternate must have seen before they are
        compared, integer at least ``1``. Default ``300``.
    ``adwin_delta``
        Confidence of each node's ADWIN detector in ``(0, 1)``; smaller
        values need stronger evidence of a rise in error. Default ``0.002``.
        The detector counts every row whose weight is above ``0`` as one whole
        row, however small the weight: give a row you distrust a weight of
        ``0``.
    ``switch_significance``
        Level of the test that swaps an alternate in or prunes it, in
        ``(0, 1)``. Default ``0.05``.
    ``seed``
        Non-negative integer seed of the bootstrap draws, keyed by seed, spec
        name, and group. Default ``0``.
    ``max_state_bytes``
        Maximum packed state bytes per group, at least one active leaf and at
        most the bank's ``max_total_bytes``. Default ``262144`` (256 KiB).
    ``emit_n_replaced``
        Whether to add ``n_replaced``: the subtrees replaced by their
        alternates before the row. Default ``False``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, all read before learning. See `docs/OUTPUTS.md#hat_classifier
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#hat_classifier>`_
    for types and full null rules:

    ``class``
        Predicted class with the largest probability (earliest in ``classes``
        on a tie), an ``Enum`` of ``classes``. Null before ``min_weight`` or
        before any labeled row is learned.
    ``p_<class>``
        Predicted probability for each class in ``classes`` order.
    ``n_replaced``
        Present when ``emit_n_replaced=True`` (``Int64``): the subtrees
        replaced by their alternates before the row, as the state stood when
        the row was predicted. Never null.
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
        hyperparameters, or ``max_state_bytes`` below one active leaf.

    .. rubric:: Update equation

    The tree grows as :func:`hoeffding_tree_classifier`'s does, from the
    leaves' class counts and Gaussian observers. For row ``x`` of weight
    ``w`` and class ``c``, every node ``v`` on its path, main and alternate,
    is updated with the draw ``k ~ Poisson(1)`` (``k = 1`` without
    ``bootstrap_sampling``):

    .. code-block:: text

        e_v    = 1 if v's pre-row class differs from c else 0
        ADWIN_v.add(e_v)                         a rise in mean(e) at adwin_delta
        if ADWIN_v detects a rise and v has no alternate:
            grow an alternate leaf at v
        if both n_v and n_alt exceed drift_window_threshold:
            p     = (n_v e_v_bar + n_alt e_alt_bar) / (n_v + n_alt)
            bound = sqrt(2 p (1 - p) ln(2 / switch_significance) (1 / n_v + 1 / n_alt))
            swap the alternate in  if e_v_bar  - e_alt_bar > bound
            prune the alternate    if e_alt_bar - e_v_bar  > bound
        leaf counts  n_L(c) <- n_L(c) + k w

    A prediction combines every leaf the row reaches, main and alternate,
    each class distribution weighted by ``1 / clamp(e_L_bar, 0.01, 1)^2``.

    .. rubric:: Examples

    Learn a boundary that turns over halfway and print the tail accuracy:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        n = 6_000
        x0 = rng.uniform(-1.0, 1.0, n)
        x1 = rng.uniform(-1.0, 1.0, n)
        flip = np.arange(n) >= n // 2
        lab = np.where((x0 > 0) ^ flip, "pos", "neg")
        frame = pl.DataFrame({"x0": x0, "x1": x1, "lab": lab})

        tree = rp.spec.hat_classifier(
            "tree", features=["x0", "x1"], label="lab", classes=["neg", "pos"],
            grace_period=50.0, delta=1e-4,
        )
        out = rp.fit_predict(frame, [tree]).unnest("tree")
        acc = (out["class"].tail(1_000).cast(pl.String) == frame["lab"].tail(1_000)).mean()
        print(f"tail accuracy: {acc:.2f}")

    .. code-block:: text

        tail accuracy: 0.99

    .. rubric:: See also

    - :func:`hat_regressor`, the regression tree counterpart.
    - :func:`hoeffding_tree_classifier`, the tree without drift adaptation.
    - :func:`amf_classifier`, an aggregated Mondrian forest.

    .. rubric:: Notes

    **State size and cost.** Each node reserves ``1,040`` bytes for its ADWIN
    detector (at most ``2048`` errors in exponential buckets), ``48`` bytes per
    branch, ``51 + 8 * C`` per leaf, and ``40 * k * C + 8 * C`` per active
    leaf's observers for ``k`` features and ``C`` classes. At the cap, leaves
    of least promise drop their observers and stop splitting (and no alternate
    grows) while continuing to update class counts and detectors. Larger
    ``grace_period`` or ``leaf_prediction="majority"`` reduces per-row cost.
    """
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: hat_classifier() takes no targets, since label names the "
            "column of its classes. Pass that column as label, and leave out targets."
        )
        raise TypeError(msg)
    model: dict[str, Any] = {
        "type": "hat_classifier",
        "emit_n_replaced": True if emit_n_replaced else None,
        "classes": classes,
        "split_criterion": None if split_criterion == "info_gain" else split_criterion,
        "leaf_prediction": None if leaf_prediction == "adaptive" else leaf_prediction,
        "nb_threshold": None if nb_threshold == 0.0 else nb_threshold,
        "n_splits": None if n_splits == 10 else n_splits,
        "min_branch_fraction": None if min_branch_fraction == 0.01 else min_branch_fraction,
        "max_share_to_split": None if max_share_to_split == 0.99 else max_share_to_split,
        **_drift_keys(
            grace_period=grace_period,
            delta=delta,
            tau=tau,
            merit_preprune=merit_preprune,
            max_depth=max_depth,
            bootstrap_sampling=bootstrap_sampling,
            drift_window_threshold=drift_window_threshold,
            adwin_delta=adwin_delta,
            switch_significance=switch_significance,
            seed=seed,
        ),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=[label], features=list(features), **common)


@_checked
def hat_regressor(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    grace_period: float = 200.0,
    delta: float = 1e-7,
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
    bootstrap_sampling: bool = True,
    drift_window_threshold: int = 300,
    adwin_delta: float = 0.002,
    switch_significance: float = 0.05,
    seed: int = 0,
    emit_n_replaced: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Hoeffding adaptive regression tree: a Hoeffding tree that regrows a branch on drift.

    Use it for nonlinear regression on a stream whose relationship moves:
    each branch watches its own absolute error, grows an alternate subtree
    when that error rises, and swaps the alternate in once a test finds it
    better. Use :func:`hoeffding_tree_regressor` for a stationary stream, or
    :func:`amf_regressor` for a forest.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``min_weight``, and residual diagnostics live in :mod:`rheon.spec`.
    ``half_life``, ``lam``, ``min_settled_frac``, and linear-only switches are
    refused. Zero-weight rows predict without learning, and a null target
    skips learning for that target's tree alone. Multiplying every row's
    ``weight`` by a positive constant leaves splits and leaf models invariant
    (each linear leaf normalizes step sizes and ridge penalties by its running
    mean single-row weight).

    ``targets``
        One or more numeric target columns, each fitted with its own tree.
    ``features``
        One or more numeric feature columns routed down each tree.
    ``grace_period``, ``delta``, ``tau``, ``merit_preprune``, ``max_depth``
        The split test, as :func:`hoeffding_tree_regressor` takes it.
        Defaults ``200.0``, ``1e-7``, ``0.05``, ``True``, ``None``.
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
    ``bootstrap_sampling``
        Whether each leaf update is weighted by a ``Poisson(1)`` draw.
        Default ``True``.
    ``drift_window_threshold``
        Rows both a subtree and its alternate must have seen before they are
        compared, integer at least ``1``. Default ``300``.
    ``adwin_delta``
        Confidence of each node's ADWIN detector in ``(0, 1)``. Default
        ``0.002``. The detector counts every row whose weight is above ``0``
        as one whole row, however small the weight: give a row you distrust a
        weight of ``0``.
    ``switch_significance``
        Level of the two-sided test that swaps an alternate in or prunes it,
        in ``(0, 1)``. Default ``0.05``.
    ``seed``
        Non-negative integer seed of the bootstrap draws, keyed by seed, spec
        name, and group. Default ``0``.
    ``max_state_bytes``
        Per-group packed state cap in bytes, shared equally across targets, at
        least one active root leaf per target and at most
        ``max_total_bytes``. Default ``262144`` (256 KiB).
    ``emit_n_replaced``
        Whether to add ``n_replaced_<t>``: target ``<t>``'s subtrees replaced
        by their alternates before the row. Default ``False``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, read before learning. See `docs/OUTPUTS.md#hat_regressor
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#hat_regressor>`_
    for types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: the pre-row prediction and ``y - pred_<t>`` when the
        target is present. Null before ``min_weight`` or before the target's
        first non-null observation.
    ``n_replaced_<t>``
        Present when ``emit_n_replaced=True`` (``Int64``): target ``<t>``'s
        subtrees replaced by their alternates before the row, as the state
        stood when the row was predicted. Never null.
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
        diagnostics, out-of-range hyperparameters, or ``max_state_bytes``
        below one active root leaf per target.

    .. rubric:: Update equation

    Each target's tree grows as :func:`hoeffding_tree_regressor`'s does. For
    row ``x`` of weight ``w`` and target ``y``, every node ``v`` on its path,
    main and alternate, is updated with the draw ``k ~ Poisson(1)``
    (``k = 1`` without ``bootstrap_sampling``):

    .. code-block:: text

        e_v    = |y - y_hat_v|                      v's pre-row prediction
        ADWIN_v.add(e_v)                            a rise in mean(e) at adwin_delta
        if ADWIN_v detects a rise and v has no alternate:
            grow an alternate leaf at v
        if both n_v and n_alt exceed drift_window_threshold:
            z = |e_alt_bar - e_v_bar| / sqrt(s2_alt / n_alt + s2_v / n_v)
            if 2 Phi(-z) <= switch_significance:
                swap the alternate in if e_alt_bar < e_v_bar, else prune it
        leaf sums and leaf model  <- updated with weight k w

    A zero standard error with unequal means counts as significant, and with
    equal means as not. A prediction averages every leaf the row reaches,
    main and alternate.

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

        reg = rp.spec.hat_regressor(
            "reg", targets=["y"], features=["x0", "x1"], grace_period=50.0, delta=1e-4,
        )
        out = rp.fit_predict(frame, [reg]).unnest("reg")
        mae = out["resid_y"].tail(1_000).abs().mean()
        print(f"tail MAE: {mae:.2f}")

    .. code-block:: text

        tail MAE: 0.12

    .. rubric:: See also

    - :func:`hat_classifier`, the classification tree counterpart.
    - :func:`hoeffding_tree_regressor`, the tree without drift adaptation.
    - :func:`amf_regressor`, an aggregated Mondrian regression forest.

    .. rubric:: Notes

    **State size and cost.** Each target's tree takes
    ``max_state_bytes / n_targets``. Nodes store
    :func:`hoeffding_tree_regressor`'s state plus ``1,976`` bytes per ADWIN
    detector (at most ``2048`` errors in exponential buckets). At the cap,
    leaves of least promise drop their observers and stop splitting (and no
    alternate grows) while continuing to update leaf sums, leaf models, and
    detectors. Larger ``grace_period`` or ``leaf_prediction="mean"`` reduces
    per-row cost.
    """
    radius_val = None if radius == "auto" else radius
    model: dict[str, Any] = {
        "type": "hat_regressor",
        "emit_n_replaced": True if emit_n_replaced else None,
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
        **_drift_keys(
            grace_period=grace_period,
            delta=delta,
            tau=tau,
            merit_preprune=merit_preprune,
            max_depth=max_depth,
            bootstrap_sampling=bootstrap_sampling,
            drift_window_threshold=drift_window_threshold,
            adwin_delta=adwin_delta,
            switch_significance=switch_significance,
            seed=seed,
        ),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)
