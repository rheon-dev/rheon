"""Stochastic gradient tree builders, :func:`sgt_classifier` and
:func:`sgt_regressor`: a part of :mod:`rheon.spec`, split from ``_spec.py``
to keep it under the repository's file-size cap. Import them from
:mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common
from rheon._spec_words import quoted

_SGT_KEYS = frozenset(
    {
        "delta",
        "grace_period",
        "init_pred",
        "max_depth",
        "lambda_value",
        "gamma",
        "radius",
        "std_prop",
        "max_bins",
        "max_state_bytes",
    }
)

_SKIPPED_WHEN_ABSENT["sgt_classifier"] = _SGT_KEYS
_SKIPPED_WHEN_ABSENT["sgt_regressor"] = _SGT_KEYS


def _sgt_keys(
    *,
    delta: float,
    grace_period: float,
    init_pred: float | None,
    max_depth: int | None,
    lambda_value: float,
    gamma: float,
    radius: float | Literal["auto"] | None,
    std_prop: float,
    max_bins: int,
) -> dict[str, Any]:
    """The keys both trees share, each left out at its default."""
    return {
        "delta": None if delta == 1e-7 else delta,
        "grace_period": None if grace_period == 200.0 else grace_period,
        "init_pred": init_pred,
        "max_depth": max_depth,
        "lambda_value": None if lambda_value == 0.1 else lambda_value,
        "gamma": None if gamma == 1.0 else gamma,
        "radius": None if radius in (None, "auto") else radius,
        "std_prop": None if std_prop == 0.25 else std_prop,
        "max_bins": None if max_bins == 32 else max_bins,
    }


@_checked
def sgt_classifier(
    name: str,
    *,
    features: list[str],
    label: str,
    classes: list[str],
    delta: float = 1e-7,
    grace_period: float = 200.0,
    init_pred: float = 0.0,
    max_depth: int | None = None,
    lambda_value: float = 0.1,
    gamma: float = 1.0,
    radius: float | Literal["auto"] | None = None,
    std_prop: float = 0.25,
    max_bins: int = 32,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Stochastic gradient tree classifier: one tree of Newton steps on the log-loss.

    Use it for nonlinear classification when you want the loss itself, not a
    proxy such as information gain, to decide each split: every leaf keeps
    the gradient and Hessian of the log-loss at the rows it has seen, and a
    leaf splits, or moves its value, once an F-test finds the step lowers the
    loss. Two classes take one tree of logits; more take one tree a class
    under a softmax. Use :func:`hoeffding_tree_classifier` for a tree of
    class counts, or :func:`amf_classifier` for a forest.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``, and
    ``min_weight`` live in :mod:`rheon.spec`. ``label`` takes the place of
    ``targets``; ``half_life``, ``lam``, ``min_settled_frac``, residual
    diagnostics, and ``emit_feature_health`` are refused because the tree
    accumulates every row alike. Zero-weight rows and null labels emit
    predictions without modifying the tree.

    ``features``
        One or more numeric feature columns routed down the tree.
    ``label``
        Column holding each row's class, read as text.
    ``classes``
        At least two unique, non-empty class names in the order ``p_<class>``
        fields are written. Any non-null value outside ``classes`` is refused,
        naming the row.
    ``delta``
        Significance level of the one-sided F-test that a step of a leaf's
        value lowers the loss, and that a split lowers it further, in
        ``(0, 1)``; a split's is divided by the cuts scored. It is the level
        of one test, and a leaf tests every ``grace_period``. A split also
        needs about as many rows on its smaller side as the F value the level
        asks for, about 40 at the defaults, however clean the cut. Default
        ``1e-7``.
    ``grace_period``
        Rows a leaf takes between tests, finite and above ``0``, counted by
        Kish's ``W^2 / sum(w^2)``, so a factor on the weights leaves it
        alone. Default ``200.0``.
    ``init_pred``
        The root leaf's starting logit, finite. Default ``0.0``.
    ``max_depth``
        Optional maximum depth, integer at least ``1``. Default ``None``.
    ``lambda_value``
        The Newton step's L2 penalty, at least ``0``, against the mean
        Hessian. Under ``0.05`` for two classes, and ``0.11`` for more, a leaf
        all but certain of a class steps by a larger Hessian than its rows',
        so that the steps do not raise the log-loss. Default ``0.1``.
    ``gamma``
        The penalty a split pays, at least ``0``: it must lower a row's
        log-loss by more than ``2 * gamma / n``, ``n`` the leaf's rows by
        Kish's count: Akaike's price for the two values it adds. At a small
        ``delta`` the F-test asks for more, and on most streams ``gamma``
        decides nothing until it is several times its default. Default
        ``1.0``.
    ``radius``
        The root's quantization bin width, finite and above ``0``, or
        ``None`` or ``"auto"`` (default) for each feature's spread to set it.
    ``std_prop``
        Share of a feature's standard deviation a child's bin width takes,
        at least ``0``; ``0`` keeps ``radius``. Default ``0.25``.
    ``max_bins``
        Most quantization bins a feature keeps at an active leaf, integer at
        least ``2``. Default ``32``.
    ``max_state_bytes``
        Maximum packed state bytes per group, at least one active leaf a
        tree and at most the bank's ``max_total_bytes``. Default ``262144``
        (256 KiB).

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, all read before learning. See `docs/OUTPUTS.md#sgt_classifier
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#sgt_classifier>`_
    for types and full null rules:

    ``class``
        Predicted class with the largest probability (earliest in ``classes``
        on a tie), an ``Enum`` of ``classes``. Null before ``min_weight`` or
        before any labeled row is learned.
    ``p_<class>``
        Predicted probability for each class in ``classes`` order.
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
        hyperparameters, or ``max_state_bytes`` below one active leaf a tree.

    .. rubric:: Update equation

    For row ``x`` of weight ``w`` and class ``c``, with ``p`` the pre-row
    probabilities (a sigmoid of the one logit for two classes, a softmax of
    the ``C`` logits for more), each tree ``j`` takes at the leaf ``L`` the
    row reaches the gradient and Hessian of the log-loss in its logit:

    .. code-block:: text

        g = p_j - [c = j]       h = p_j (1 - p_j)
        m = logit_j - ln(sum of the other classes' exp(logit))
        c = tanh(m / 2) / (2 m)
        two classes:   h = c    where h + lambda_value < c / 2
        more classes:  q = the mean of (h where v takes m away from 0, else c)
                       mean_h = 2 q - mean_h in v where mean_h + lambda_value < q,
                       and in dL
        L.stats  <- W, sum(w^2), the weighted means of g and h, and their
                    variances and covariance under the weights w^2
        L.bins_f <- the same, by quantization bin of x_f, for each feature f
        every grace_period of n at L, with n = W^2 / sum(w^2) and
        v0 = -g_bar / (h_bar + lambda_value) the leaf's own Newton step:
            for each cut of a feature, sides j of steps v_j found alike:
                dL = sum_j (W_j / W) ((v_j - v0) g_j + (v_j^2 - v0^2) h_j / 2)
            split at the cut of least dL if dL + 2 gamma / n < 0 and the
                tests of d = (v_j - v0)(g + v0 h) pass at delta / cuts
            else move L's value by v0, and start L.stats again, if the test
                of d = v0 g, on L.stats alone, passes at delta
        test:   mean(d) < 0 and P(F_{1, n-1} > mean(d)^2 / Var(mean(d))) < level
                Var(mean(d)) = sum(w^2 (d - mean(d))^2) / (W^2 (1 - 1/n))
        one law, for a cut also: P(F_{1, n-2} > mean(d)^2 / V) < level
                V = s^2 sum_j sum_j(w^2) (v_j - v0)^2 / W^2
                s^2 = sum(w^2 ((g + v0 h) - its side's mean)^2) / (sum(w^2) (1 - 2/n))

    ``W``, the means and ``n`` of a cut are those of the rows in the bins.
    ``d`` is the slope of a row's loss at the start of the change under test.

    A cut has two tests because each fails alone on a side of few rows. The
    first takes each row's own squared deviation, so it is right whether or
    not a weight or a side tells of a row's noise, but few rows that happen to
    be alike look certain. The second takes the scatter of both sides as one,
    so few rows that are the noisier look certain. The leaf's step has only the
    first, so a leaf whose rows are so far all alike moves to near their mean.

    A step of the leaf's value moves both sides of a cut alike, so the bins
    outlast it: their gradients are moved to the new value (``g`` by the
    change of ``p``; under a softmax by ``v0 h``, the change to first order in
    the leaf's own logit alone). They start again only where the rows since the
    last test differ in mean gradient from the leaf's earlier ones, at ``delta``
    by both Welch's test and the two-sample test of equal variances.

    Two of these rules are not the published algorithm's. It tests a split
    against leaving the leaf as it is, so once the leaf's value is
    significantly off, a cut that adds nothing passes. And it tests the change
    of loss, whose mean is half its slope's at a fitted step, so it asks for
    twice the ``t`` that ``delta`` names. A constant factor on the weights
    changes no output.

    A prediction is the sum of the step values on the row's path from
    ``init_pred``, as a logit.

    .. rubric:: Examples

    Learn a round boundary of two classes and print the tail accuracy:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        n = 6_000
        x0 = rng.uniform(-1.0, 1.0, n)
        x1 = rng.uniform(-1.0, 1.0, n)
        lab = np.where(x0**2 + x1**2 < 0.5, "in", "out")
        frame = pl.DataFrame({"x0": x0, "x1": x1, "lab": lab})

        tree = rp.spec.sgt_classifier(
            "tree", features=["x0", "x1"], label="lab", classes=["in", "out"],
            grace_period=50.0,
        )
        out = rp.fit_predict(frame, [tree]).unnest("tree")
        acc = (out["class"].tail(1_000).cast(pl.String) == frame["lab"].tail(1_000)).mean()
        print(f"tail accuracy: {acc:.2f}")

    .. code-block:: text

        tail accuracy: 0.94

    .. rubric:: See also

    - :func:`sgt_regressor`, the regression tree counterpart.
    - :func:`hoeffding_tree_classifier`, a tree of class counts.
    - :func:`amf_classifier`, an aggregated Mondrian forest.

    .. rubric:: Notes

    **State size.** The trees share ``max_state_bytes`` (one tree for two
    classes, ``C`` for more). Each active leaf keeps, for each feature, at
    most ``max_bins`` bins of gradient and Hessian statistics. At the cap
    the leaves of least promise give up their bins and stop splitting, and
    go on moving their values.
    """
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: sgt_classifier() takes no targets, since label names the "
            "column of its classes. Pass that column as label, and leave out targets."
        )
        raise TypeError(msg)
    model: dict[str, Any] = {
        "type": "sgt_classifier",
        "classes": classes,
        **_sgt_keys(
            delta=delta,
            grace_period=grace_period,
            init_pred=None if init_pred == 0.0 else init_pred,
            max_depth=max_depth,
            lambda_value=lambda_value,
            gamma=gamma,
            radius=radius,
            std_prop=std_prop,
            max_bins=max_bins,
        ),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=[label], features=list(features), **common)


@_checked
def sgt_regressor(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    delta: float = 1e-7,
    grace_period: float = 200.0,
    init_pred: float | None = None,
    max_depth: int | None = None,
    lambda_value: float = 0.1,
    gamma: float = 1.0,
    radius: float | Literal["auto"] | None = None,
    std_prop: float = 0.25,
    max_bins: int = 32,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Stochastic gradient regression tree: one tree of Newton steps on the squared error.

    Use it for nonlinear regression when you want the loss itself to decide
    each split: every leaf keeps the gradient of the squared error at the
    rows it has seen, and a leaf splits, or moves its value, once an F-test
    finds the step lowers the loss. Each target has its own tree. Use
    :func:`hoeffding_tree_regressor` for a tree with linear leaves or
    intervals, or :func:`amf_regressor` for a forest.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``min_weight``, and residual diagnostics live in :mod:`rheon.spec`.
    ``half_life``, ``lam``, ``min_settled_frac``, and linear-only switches are
    refused. Zero-weight rows predict without learning, and a null target
    skips learning for that target's tree alone.

    ``targets``
        One or more numeric target columns, each fitted with its own tree.
    ``features``
        One or more numeric feature columns routed down each tree.
    ``delta``
        Significance level of the one-sided F-test that a step of a leaf's
        value lowers the loss, and that a split lowers it further, in
        ``(0, 1)``; a split's is divided by the cuts scored. It is the level
        of one test, and a leaf tests every ``grace_period``. A split also
        needs about as many rows on its smaller side as the F value the level
        asks for, about 40 at the defaults, however clean the cut. Default
        ``1e-7``.
    ``grace_period``
        Rows a leaf takes between tests, finite and above ``0``, counted by
        Kish's ``W^2 / sum(w^2)``, so a factor on the weights leaves it
        alone. Default ``200.0``.
    ``init_pred``
        The root leaf's starting prediction, finite and in the target's unit,
        or ``None`` (default) for the weighted mean of its rows so far, until
        it splits.
    ``max_depth``
        Optional maximum depth, integer at least ``1``. Default ``None``.
    ``lambda_value``
        The Newton step's L2 penalty, at least ``0``, against a Hessian of
        1: a step goes ``1 / (1 + lambda_value)`` of the way to its rows'
        mean. Default ``0.1``.
    ``gamma``
        The penalty a split pays, at least ``0``: it must lower a row's loss
        by more than ``2 * gamma / n`` times the leaf's variance of ``y``,
        ``n`` its rows by Kish's count, so it has no unit: Akaike's price for
        the two values it adds. At a small ``delta`` the F-test asks for
        more, and on most streams ``gamma`` decides nothing until it is
        several times its default. Default ``1.0``.
    ``radius``
        The root's quantization bin width, finite and above ``0``, or
        ``None`` or ``"auto"`` (default) for each feature's spread to set it.
    ``std_prop``
        Share of a feature's standard deviation a child's bin width takes,
        at least ``0``; ``0`` keeps ``radius``. Default ``0.25``.
    ``max_bins``
        Most quantization bins a feature keeps at an active leaf, integer at
        least ``2``. Default ``32``.
    ``max_state_bytes``
        Maximum packed state bytes per group, shared equally by the targets'
        trees, at least one active root leaf a target and at most the bank's
        ``max_total_bytes``. Default ``262144`` (256 KiB).

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, read before learning. See `docs/OUTPUTS.md#sgt_regressor
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#sgt_regressor>`_
    for types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: the pre-row prediction and ``y - pred_<t>`` when the
        target is present. Null before ``min_weight`` or before the target's
        first non-null observation.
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

    For row ``x`` of weight ``w`` with target ``y`` and pre-row prediction
    ``y_hat``, the leaf ``L`` of the target's tree that the row reaches takes
    the gradient and Hessian of the squared error ``(y_hat - y)^2 / 2``:

    .. code-block:: text

        g = y_hat - y           h = 1
        L.stats  <- W, sum(w^2), the weighted mean of g, and its variance
                    under the weights w^2
        L.bins_f <- the same, by quantization bin of x_f, for each feature f
        every grace_period of n at L, with n = W^2 / sum(w^2), s^2 = var(g),
        and v0 = -g_bar / (1 + lambda_value) the leaf's own Newton step:
            for each cut of a feature, sides j of steps v_j found alike:
                dL = sum_j (W_j / W) ((v_j - v0) g_j + (v_j^2 - v0^2) / 2)
            split at the cut of least dL if dL + 2 gamma s^2 / n < 0 and the
                tests of d = (v_j - v0)(g + v0) pass at delta / cuts
            else move L's value by v0, and start L.stats again, if the test
                of d = v0 g, on L.stats alone, passes at delta
        test:   mean(d) < 0 and P(F_{1, n-1} > mean(d)^2 / Var(mean(d))) < level
                Var(mean(d)) = sum(w^2 (d - mean(d))^2) / (W^2 (1 - 1/n))
        one law, for a cut also: P(F_{1, n-2} > mean(d)^2 / V) < level
                V = s^2 sum_j sum_j(w^2) (v_j - v0)^2 / W^2
                s^2 = sum(w^2 (g - its side's mean)^2) / (sum(w^2) (1 - 2/n))

    ``W``, the means and ``n`` of a cut are those of the rows in the bins.
    ``d`` is the slope of a row's loss at the start of the change under test. At
    unit weights the leaf's test is the ``t`` test that its mean error is 0, and
    the second test of a cut the two-sample ``t`` test of its sides' errors.

    A cut has two tests because each fails alone on a side of few rows. The
    first takes each row's own squared deviation, so it is right whether or
    not a weight or a side tells of a row's noise, but few rows that happen to
    be alike look certain. The second takes the scatter of both sides as one,
    so few rows that are the noisier look certain. The leaf's step has only the
    first, so a leaf whose rows are so far all alike moves to near their mean.

    A step of the leaf's value moves both sides of a cut alike, so the bins
    outlast it, every gradient in them moved by ``v0``. They start again only
    where the rows since the last test differ in mean error from the leaf's
    earlier ones, at ``delta`` by both Welch's test and the two-sample test of
    equal variances.

    Two of these rules are not the published algorithm's. It tests a split
    against leaving the leaf as it is, so once the leaf's value is
    significantly off, a cut that adds nothing passes. And it tests the change
    of loss, whose mean is half its slope's at a fitted step, so it asks for
    twice the ``t`` that ``delta`` names.

    A constant factor on the weights changes no output. A factor on a target,
    or a shift of it, carries to that target's predictions and changes no
    split (a shift needs ``init_pred`` left out).

    A prediction is the sum of the step values on the row's path from the
    root's starting prediction.

    .. rubric:: Examples

    Fit a smooth nonlinear target and print the tail MAE:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(11)
        n = 6_000
        x0 = rng.uniform(-2.0, 2.0, n)
        x1 = rng.uniform(-2.0, 2.0, n)
        y = np.sin(x0) + 0.5 * x1 * (x0 > 0) + 0.1 * rng.standard_normal(n)
        frame = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

        tree = rp.spec.sgt_regressor(
            "tree", targets=["y"], features=["x0", "x1"], grace_period=50.0
        )
        out = rp.fit_predict(frame, [tree]).unnest("tree")
        mae = out["resid_y"].tail(1_000).abs().mean()
        print(f"tail MAE: {mae:.2f}")

    .. code-block:: text

        tail MAE: 0.11

    .. rubric:: See also

    - :func:`sgt_classifier`, the classification tree counterpart.
    - :func:`hoeffding_tree_regressor`, a tree with linear leaves.
    - :func:`amf_regressor`, an aggregated Mondrian regression forest.

    .. rubric:: Notes

    **State size.** Each target's tree takes ``max_state_bytes / n_targets``.
    Each active leaf keeps, for each feature, at most ``max_bins`` bins of
    gradient and Hessian statistics. At the cap the leaves of least promise
    give up their bins and stop splitting, and go on moving their values.
    """
    model: dict[str, Any] = {
        "type": "sgt_regressor",
        **_sgt_keys(
            delta=delta,
            grace_period=grace_period,
            init_pred=init_pred,
            max_depth=max_depth,
            lambda_value=lambda_value,
            gamma=gamma,
            radius=radius,
            std_prop=std_prop,
            max_bins=max_bins,
        ),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)
