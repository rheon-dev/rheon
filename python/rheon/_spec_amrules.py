"""Adaptive model rules builder, :func:`amrules`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the
repository's file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common

#: ``-ln(1 + e^0.75)``, the core's default to the bit: river's ``-0.75`` on
#: the log-odds of a deviation, read as a bound on its log-probability.
_ANOMALY_THRESHOLD = -1.1368710061148999

_SKIPPED_WHEN_ABSENT["amrules"] = frozenset(
    {
        "emit_n_dropped",
        "n_min",
        "delta",
        "tau",
        "pred_type",
        "pred_model",
        "pred_learning_rate",
        "pred_l2",
        "pred_ridge",
        "pred_standardize",
        "fading_factor",
        "min_samples_split",
        "radius",
        "max_slots",
        "adwin_delta",
        "anomaly_threshold",
        "m_min",
        "ordered_rule_set",
        "max_rules",
        "max_state_bytes",
    }
)


@_checked
def amrules(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    n_min: float = 200.0,
    delta: float = 1e-7,
    tau: float = 0.05,
    pred_type: Literal["mean", "model", "adaptive"] = "adaptive",
    pred_model: Literal["perceptron", "ridge"] = "perceptron",
    pred_learning_rate: float = 0.01,
    pred_l2: float = 0.0,
    pred_ridge: float = 1.0,
    pred_standardize: bool = True,
    fading_factor: float = 0.95,
    min_samples_split: float = 5.0,
    radius: float | Literal["auto"] | None = None,
    max_slots: int = 32,
    adwin_delta: float = 0.002,
    anomaly_threshold: float = _ANOMALY_THRESHOLD,
    m_min: float = 30.0,
    ordered_rule_set: bool = True,
    max_rules: int | None = None,
    emit_n_dropped: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Adaptive model rules: a set of conjunctive rules, each with its own model.

    Use it for nonlinear regression you want to read as rules: each rule is
    a conjunction of thresholds on the features and predicts with its own
    mean or linear model, a rule whose error rises past a drift test is
    dropped, and rows that look anomalous to a rule do not teach it. Use
    :func:`hoeffding_tree_regressor` for a tree, or :func:`hat_regressor`
    for a tree that regrows its branches on drift.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``min_weight``, and residual diagnostics live in :mod:`rheon.spec`.
    ``half_life``, ``lam``, ``min_settled_frac``, and linear-only switches are
    refused. Zero-weight rows predict without learning, and a null target
    skips learning for that target's rules alone. Multiplying every row's
    ``weight`` by a positive constant leaves rule expansions and linear
    consequents invariant (each linear model normalizes step sizes and ridge
    penalties by its running mean single-row weight).

    ``targets``
        One or more numeric target columns, each with its own rule set.
    ``features``
        One or more numeric feature columns the rules test.
    ``n_min``
        Weight a rule takes between expansion attempts, finite and above
        ``0``. Default ``200.0``.
    ``delta``
        Error probability of the Hoeffding bound that decides an expansion,
        in ``(0, 1)``. Default ``1e-7``.
    ``tau``
        Tie-breaking threshold, at least ``0``. Default ``0.05``.
    ``pred_type``
        ``"adaptive"`` (default, the lower faded error of the mean and the
        rule's model), ``"model"``, or ``"mean"``.
    ``pred_model``, ``pred_learning_rate``, ``pred_l2``
        Each rule's linear model, ``"perceptron"`` or ``"ridge"``, and the
        perceptron's learning rate and L2 decay. Defaults ``"perceptron"``,
        ``0.01``, ``0.0``.
    ``pred_ridge``, ``pred_standardize``
        The ridge model's penalty and whether the models standardize their
        inputs. Defaults ``1.0``, ``True``.
    ``fading_factor``
        ``"adaptive"``'s fading factor for each predictor's error, in
        ``(0, 1]``. Default ``0.95`` (adapts faster to piecewise regime shifts
        than river's ``0.99``).
    ``min_samples_split``
        Least weight on each side of a candidate threshold, at least ``1``.
        Default ``5.0``.
    ``radius``, ``max_slots``
        The quantization bin width (``None`` or ``"auto"``, the default, for
        each feature's spread) and the most bins a feature keeps (at least
        ``2``; default ``32``).
    ``adwin_delta``
        Confidence of each rule's ADWIN detector on its absolute error, in
        ``[0, 1)``; ``0`` detects nothing, so no rule is dropped. Default
        ``0.002``. The detector counts every row whose weight is above ``0``
        as one whole row, so a run of bad rows can drop a rule however small
        their weights: give such rows a weight of ``0``.
    ``outlier_threshold``
        As in :mod:`rheon.spec`, with one gap: a wild target on the row that
        opens a new rule can still pass (1 of 600 wild targets, each tried
        alone, did).
    ``anomaly_threshold``
        The anomaly score below which a row teaches no rule; ``-inf`` skips
        none. Default ``-ln(1 + e^0.75)``, about ``-1.137``.
    ``m_min``
        Weight a rule takes before it skips anomalies, at least ``0``.
        Default ``30.0``.
    ``ordered_rule_set``
        ``True`` (default): the first rule a row matches predicts and learns;
        ``False``: every match learns, and their predictions are averaged.
    ``max_rules``
        Most rules a target keeps besides its default rule, at least ``1``,
        or ``None`` (default) for as many as ``max_state_bytes`` holds.
    ``max_state_bytes``
        Per-group packed state cap in bytes, shared equally across targets,
        at least one active default rule per target and at most
        ``max_total_bytes``. Default ``262144`` (256 KiB).
    ``emit_n_dropped``
        Whether to add ``n_dropped_<t>``: target ``<t>``'s rules dropped on a
        drift before the row, the default rule among them. Default
        ``False``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, read before learning. See `docs/OUTPUTS.md#amrules
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#amrules>`_
    for types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: the pre-row prediction and ``y - pred_<t>`` when the
        target is present. Null before ``min_weight`` or before the target's
        first non-null observation.
    ``n_dropped_<t>``
        Present when ``emit_n_dropped=True`` (``Int64``): target ``<t>``'s
        rules dropped on a drift before the row, the default rule among them,
        as the state stood when the row was predicted. Never null.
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
        below one active default rule per target.

    .. rubric:: Update equation

    Each target keeps rules ``R_1, ..., R_m`` and a default rule ``D``. For
    row ``x`` of weight ``w`` and target ``y``, the rules ``x`` matches (the
    first under ``ordered_rule_set``, else all; ``D`` if none) each:

    .. code-block:: text

        score  = mean over features j with d_j^2 > v_j of ln(2 v_j / (v_j + d_j^2))
                 d_j = x_j - mu_j, mu_j and v_j the rule's weighted mean and
                 variance of x_j (0 when no feature is beyond one sd)
        if the rule's Kish weight > m_min and score < anomaly_threshold:
            skip the row
        ADWIN.add(|y - y_hat|)       a rise drops the rule (D starts again)
        mean, model, bins of x_j     <- updated with weight w
        every n_min of Kish weight n = W^2 / W2, per feature and threshold:
            VR  = 1 - (W_L / W)(v_L / v) - (W_R / W)(v_R / v)
            eps = sqrt(ln(1 / delta) / (2 n))
            if VR_best > 0 and (VR_best - VR_second > eps or eps < tau):
                add x_f <= t or x_f > t (the side of lower variance)

    When ``D`` expands, the literal starts a new rule carrying ``D``'s model,
    and ``D`` starts again. A prediction is the first matching rule's, the
    mean of every match's, or ``D``'s when none matches.

    .. rubric:: Examples

    Fit a piecewise-linear target and print the tail MAE:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(11)
        n = 6_000
        x0 = rng.uniform(-2.0, 2.0, n)
        x1 = rng.uniform(-2.0, 2.0, n)
        y = np.where(x0 > 0, 2.0 + x1, -1.0 - x1) + 0.1 * rng.standard_normal(n)
        frame = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

        rules = rp.spec.amrules(
            "rules", targets=["y"], features=["x0", "x1"], n_min=50.0, delta=0.01,
        )
        out = rp.fit_predict(frame, [rules]).unnest("rules")
        mae = out["resid_y"].tail(1_000).abs().mean()
        print(f"tail MAE: {mae:.2f}")

    .. code-block:: text

        tail MAE: 0.29

    .. rubric:: See also

    - :func:`hoeffding_tree_regressor`, a tree of the same split test.
    - :func:`hat_regressor`, a tree that regrows its branches on drift.

    .. rubric:: Notes

    **State size.** Each target's rules take ``max_state_bytes /
    n_targets``. Each rule holds ``64`` bytes, ``16`` a literal, ``32`` a
    feature for its anomaly moments, its linear model, and ``1,976`` for its
    ADWIN detector (none at ``adwin_delta=0``); a rule that can still expand
    adds up to ``11 + 48 * max_slots`` bytes a feature for its bins. At the
    cap the rules with the most literals, and among them the least spread in
    their target, give up their bins and stop expanding, and no rule is
    added; the rules go on learning their models, moments, and detectors.
    """
    radius_val = None if radius == "auto" else radius
    model: dict[str, Any] = {
        "type": "amrules",
        "emit_n_dropped": True if emit_n_dropped else None,
        "n_min": None if n_min == 200.0 else n_min,
        "delta": None if delta == 1e-7 else delta,
        "tau": None if tau == 0.05 else tau,
        "pred_type": None if pred_type == "adaptive" else pred_type,
        "pred_model": None if pred_model == "perceptron" else pred_model,
        "pred_learning_rate": None if pred_learning_rate == 0.01 else pred_learning_rate,
        "pred_l2": None if pred_l2 == 0.0 else pred_l2,
        "pred_ridge": None if pred_ridge == 1.0 else pred_ridge,
        "pred_standardize": None if pred_standardize else False,
        "fading_factor": None if fading_factor == 0.95 else fading_factor,
        "min_samples_split": None if min_samples_split == 5.0 else min_samples_split,
        "radius": radius_val,
        "max_slots": None if max_slots == 32 else max_slots,
        "adwin_delta": None if adwin_delta == 0.002 else adwin_delta,
        "anomaly_threshold": (
            None if anomaly_threshold == _ANOMALY_THRESHOLD else anomaly_threshold
        ),
        "m_min": None if m_min == 30.0 else m_min,
        "ordered_rule_set": None if ordered_rule_set else False,
        "max_rules": max_rules,
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)
