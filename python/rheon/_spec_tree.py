"""Online Hoeffding tree builders, :func:`hoeffding_tree_classifier` and
:func:`hoeffding_tree_regressor`: a part of :mod:`rheon.spec`, split from
``_spec.py`` to keep it under the repository's file-size cap. Import them
from :mod:`rheon.spec`.
"""

from __future__ import annotations

import warnings
from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common
from rheon._spec_words import quoted
from rheon._warnings import ReadinessWarning, _user_stacklevel

_DEFAULT_MAX_STATE_BYTES = 262_144
#: The fewest leaves whose observers a regressor's cap should hold at once.
_FEW_ACTIVE_LEAVES = 4

_SKIPPED_WHEN_ABSENT["hoeffding_tree_classifier"] = frozenset(
    {
        "grace_period",
        "delta",
        "tau",
        "split_criterion",
        "leaf_prediction",
        "nb_threshold",
        "n_splits",
        "min_branch_fraction",
        "max_share_to_split",
        "merit_preprune",
        "max_depth",
        "max_state_bytes",
        "nb_prior",
        "nb_prior_odds",
        "split_test",
    }
)

_SKIPPED_WHEN_ABSENT["hoeffding_tree_regressor"] = frozenset(
    {
        "grace_period",
        "delta",
        "tau",
        "radius",
        "max_slots",
        "min_child_weight",
        "merit_preprune",
        "max_depth",
        "max_state_bytes",
        "leaf_prediction",
        "leaf_model",
        "leaf_learning_rate",
        "leaf_l2",
        "leaf_ridge",
        "leaf_standardize",
        "leaf_selector_decay",
        "leaf_interval",
        "leaf_relative_accuracy",
        "leaf_max_bins",
        "leaf_interval_kind",
        "leaf_conformal_window_rows",
    }
)


@_checked
def hoeffding_tree_classifier(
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
    nb_prior: Literal["laplace", "two_part"] = "laplace",
    nb_prior_odds: float | None = None,
    split_test: Literal["class_means", "hoeffding"] | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Online Hoeffding tree classifier.

    Fits an incremental Very Fast Decision Tree (VFDT) for streaming
    classification with nonlinear decision boundaries and feature interactions
    when linear discriminant boundaries (:func:`ew_class`) are too restrictive.
    Each active leaf tracks per-feature, per-class running Gaussian statistics (mean, variance,
    minimum, maximum) and splits once the Hoeffding bound guarantees that
    the best split beats the runner-up (or a tie falls below ``tau``).

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``, ``group``,
    ``weight`` and ``min_weight``, are in :mod:`rheon.spec`. A ``label``
    column takes the place of ``targets``. Neither ``half_life``, ``lam``
    nor ``min_settled_frac`` applies: Hoeffding-bound splits accumulate leaf
    statistics without exponential decay or hard windows. A row of weight
    ``w`` adds ``w`` to its leaf's class counts; what it adds toward
    ``grace_period``, ``nb_threshold`` and a split's evidence is set by
    ``merit_preprune`` (below). A row of weight 0 is scored without changing
    the tree or any counter, and a row with a null label is scored without
    learning. No
    residual diagnostic or ``emit_feature_health`` applies.

    This model's own parameters:

    ``label``
        The column that holds each row's class, read as a key: any dtype
        with a string form, so ``["0", "1"]`` for an integer column and
        ``["true", "false"]`` for a boolean one.
    ``classes``
        Every value the label can hold, in the order the ``p_<class>``
        fields are written. Required, at least two, each named once and
        none ``""``. A value outside ``classes`` is refused, naming the row.
    ``grace_period``
        Minimum effective size a leaf must accumulate between split attempts:
        incremental Kish's ``(W - W_at)² / (Σw² - Σw_at²)`` of the rows
        observed since the last attempt under ``merit_preprune`` (so rescaling
        every weight by a constant leaves splits invariant to floating-point
        rounding, and growing weights keep triggering attempts), or raw weight
        without it. Default ``200.0``, finite and above 0.
    ``delta``
        Hoeffding bound confidence level in ``(0, 1)``: smaller values
        demand stronger evidence before splitting. Default ``1e-7``.
    ``tau``
        Tie-breaking threshold, finite and at least 0: split when the
        Hoeffding bound falls below ``tau`` even if the top two features
        remain close. A tie with not splitting is no reason to split (under
        ``merit_preprune``). Default ``0.05``.
    ``split_criterion``
        Merit function used to score candidate splits:

        - ``"info_gain"`` (default): Shannon information gain, range
          ``log2(C)``.
        - ``"gini"``: Gini impurity reduction, the parent's impurity less
          the children's weighted impurity (0 for not splitting), range
          ``1 - 1 / C`` under ``merit_preprune`` (``1.0`` without it).
        - ``"hellinger"``: Hellinger distance (binary classification only,
          refused when ``len(classes) != 2``), range ``sqrt(2)``, a perfect
          split's.
    ``leaf_prediction``
        How each active leaf produces class probabilities:

        - ``"adaptive"`` (default): Naive Bayes Adaptive. Under
          ``merit_preprune`` each leaf predicts its majority shares ``s``
          and Naive Bayes ``b`` mixed, ``s + a (b − s)``, with
          ``a = clamp(A / B, 0, 1)``, ``A = Σ w ⟨b − s, e_y − s⟩`` and
          ``B = Σ w |b − s|²`` over the rows it predicted, each read
          before the row is learned (``e_y`` the row's class as a one-hot
          vector; ``a = 0`` while ``B = 0``). That ``a`` is the lean that
          minimises the leaf's prequential Brier score
          ``Σ w Σ_c (p_c − [c = y])²``: a leaf with no evidence predicts
          its shares, the lean grows with the evidence, and the class is
          the argmax of the mixture. The Brier score rewards calibrated
          probabilities, not only the right class: an overconfident Naive
          Bayes that is right as often as the majority class takes only
          the share of the leaf its calibration earns. Without
          ``merit_preprune``, river's rule: the cumulative correct weight
          of each, ties to Naive Bayes.
        - ``"naive_bayes"``: Gaussian Naive Bayes once the leaf's observed
          effective size (Kish's ``W² / Σw²`` under ``merit_preprune``, raw
          leaf weight without it) reaches ``nb_threshold``, majority class
          before then.
        - ``"majority"``: leaf class proportions.

        Inactive (cap-deactivated) leaves always predict from their class
        counts.
    ``nb_threshold``
        Minimum leaf effective size before ``leaf_prediction="naive_bayes"``
        switches from majority class to Gaussian Naive Bayes: Kish's
        ``W² / Σw²`` of the leaf's observed rows under ``merit_preprune``,
        raw leaf weight without it. Default ``0.0``, finite and at least 0.
    ``n_splits``
        Number of evenly spaced candidate thresholds evaluated per feature
        at a leaf. Under ``merit_preprune`` they span the pooled
        ``mean ± 3 sd`` clipped to the feature's observed ``[min, max]``
        (keeping usable cuts after an outlier); without ``merit_preprune``
        they span the observed ``[min, max]`` directly. Default ``10``,
        at least 1.
    ``min_branch_fraction``
        Minimum weight share required on each side of a candidate split, in
        ``[0, 0.5)``. Default ``0.01``.
    ``max_share_to_split``
        Maximum majority-class share at which a leaf attempts a split, in
        ``(0, 1]``: past it the attempt is skipped and the leaf tries again
        after its next grace period, as river's does in effect. Default
        ``0.99``.
    ``merit_preprune``
        When ``True`` (default), the no-split null candidate at merit
        ``0.0`` competes on every split attempt: a split fires only when the
        best feature beats the null candidate (by ``split_test``) and either
        beats the runner-up (``best - second > eps`` or ``eps < tau``) or the
        runner-up itself fails to beat the null, so ties on uninformative
        features do not split once ``eps < tau`` while a single informative
        feature alongside noise features splits without waiting for ``tau``.
        Incoming feature values entering class observers are causally clipped
        to the finite-sample Student-t prediction span matching pooled
        ``mean ± 4 sd`` (converging to ``±4 sd`` as effective sample size
        grows, once at least two classes have usable spread) so an isolated
        gross outlier or heavy-tailed draw cannot inflate one class's variance
        into a phantom split. A
        leaf whose test finds nothing tries again after its next grace
        period; no leaf is deactivated for good. The bound's ``n`` and
        ``nb_threshold`` read Kish's effective sample size ``W² / Σw²`` of
        the rows the leaf's observers saw, while ``grace_period`` reads the
        incremental Kish size since the last attempt; Gini's range is
        ``1 - 1 / C`` and Hellinger's range is ``sqrt(2)``. Candidate
        thresholds span pooled ``mean ± 3 sd`` clipped to observed
        ``[min, max]``. Hoeffding's bound for a weighted mean of bounded terms
        holds at exactly that ``n``, so multiplying every weight by a
        constant moves no split or prediction, and at unit weights ``n`` is
        the row count. Each class's Gaussian variance is the
        reliability-weights form ``S / (W − Σw² / W)``, numpy's
        ``cov(aweights=...)``. Naive Bayes then scores a feature only where
        every class with weight has a variance on it, so every class's sum
        is over the same terms (a class of one row otherwise scored at its
        prior alone, and won on enough features). A feature on which a leaf
        has seen both an exact zero and a nonzero value is scored as a
        hurdle: the chance it is nonzero, at Laplace's rate ``(n₊ + 1) / (n
        + 2)`` (scikit-learn's ``BernoulliNB(alpha=1)``), times, for a
        nonzero value, the Gaussian of the class's nonzero values, with 5
        rows of the leaf's pooled nonzero variance added to its own (weights
        counted in rows of the class's mean weight). The plain Gaussian reads
        a sparse feature's spread as its zeros', so a nonzero value is scored
        by a variance of the order of its firing rate and a rare class can
        win by tens of nats on noise. Where every nonzero value is one
        constant, as a 0/1 indicator's, the rate alone is the factor. These
        statistics take ``24 C + 4`` bytes for each feature a leaf sees mix
        the two kinds of value, allocated when it first does; a stream with
        no exact zero never allocates them. ``False`` is river's rule,
        for parity with river's ``HoeffdingTreeClassifier``: weights as
        counts (the bound's ``n`` the leaf's whole weight, variances ``S /
        (W − 1)``), no null candidate, min-max thresholds, Gini and Hellinger
        range 1, and naive Bayes leaving a class's density out of its own
        sum where it is not finite.
    ``max_depth``
        Optional maximum tree depth (``>= 0``; 0 never splits). ``None``
        (default) leaves depth unbounded up to the memory cap.
    ``nb_prior``
        Bernoulli prior on a mixed (zero-inflated) feature's nonzero firing
        rate in the hurdle naive Bayes leaf (active under
        ``merit_preprune=True`` with ``leaf_prediction`` in ``"adaptive"``
        or ``"naive_bayes"``):

        - ``"laplace"`` (default): Laplace smoothing ``(n₊ + d) / (n + 2d)``
          (``(n₊ + 1) / (n + 2)`` at unit weights, matching
          ``BernoulliNB(alpha=1)``).
        - ``"two_part"``: spike-and-slab prior mixing the leaf's pooled
          nonzero rate ``q̂ = (N₊ + d_leaf) / (W + 2 d_leaf)`` (``H₀``)
          against a class-specific ``Beta(1, 1)`` rate (``H₁``) by their
          exact marginal likelihood ratio weighted by ``nb_prior_odds``,
          using effective class counts ``k₊ = n₊ / d`` and
          ``k₀ = (n − n₊) / d`` in rows of the class's mean weight
          ``d = Σw² / n``. Keeps predictions near-invariant to sparse
          uninformative columns on unbalanced streams without adding per-leaf
          state; dense streams with no exact zero are bit-identical to plain
          Gaussian Naive Bayes.

        Refused when ``merit_preprune=False`` or
        ``leaf_prediction="majority"``.
    ``nb_prior_odds``
        Prior odds ``P(H₀) / P(H₁)`` of the pooled-rate spike against the
        class-specific ``Beta(1, 1)`` slab when ``nb_prior="two_part"``.
        Default ``None`` (``1.0``); finite and above 0. Larger values shrink
        class rates more strongly toward the leaf pool; smaller values move
        toward Laplace. Refused when ``nb_prior="laplace"``.
    ``split_test``
        Null-split test used when ``merit_preprune=True`` to confirm that the
        best feature beats not splitting:

        - ``"class_means"`` (default): one-way ANOVA F-test across observed
          class means from the feature's Gaussian observers using per-class
          Kish effective counts ``n_c = W_c² / Σw_c²`` (``F(m - 1, Σ(n_c - 1))``
          tested at Bonferroni-adjusted level ``delta / k`` across ``k``
          features), with Hoeffding's bound ``best > eps`` as a fallback for
          splits whose signal is in class spreads rather than means. Finds
          weak location splits an order of magnitude sooner than Hoeffding
          alone while holding the false-split level on heavy-tailed noise.
        - ``"hoeffding"``: Hoeffding's bound ``best > eps`` alone, which
          waits much longer on weak location splits in exchange for a pure
          distribution-free bounded-merit bound.

        Refused when ``merit_preprune=False``.
    ``max_state_bytes``
        Per-group packed state cap in bytes. Default ``262144`` (256 KB),
        at most the bank's ``max_total_bytes``, refused below the bytes needed
        for one active root leaf. When splitting would exceed the cap, the tree
        stops growing and deactivates the lowest-promise leaves (dropping
        their Gaussian observers while continuing to update their class
        counts and predict from them), re-ranking leaves while capped every
        ``ceil(grace_period) * max(1, active_leaves)`` learned rows, and when
        a leaf's first row mixing zeros and nonzeros on a feature grows it
        past the cap.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields, all read before the row is learned.
    `docs/OUTPUTS.md#hoeffding_tree_classifier
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#hoeffding_tree_classifier>`_
    gives each field's type and when it is null:

    ``class``
        The class with the largest predicted probability (earliest in
        ``classes`` on a tie), an ``Enum`` of ``classes`` in their order.
        Null before ``min_weight`` and before any labeled row is learned.
    ``p_<class>``
        One per class in ``classes`` order: its predicted probability,
        summing to 1.
    ``weight_sum``
        Total weight accepted by the model before the row.
    ``settled_frac``
        Always null (no exponential decay).
    ``withheld_reason``
        Why the row's prediction was withheld (``"below_min_weight"`` until
        labeled weight reaches ``min_weight``), or null.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), ``TypeError`` for
    ``targets`` (pass ``label`` instead), and ``ValueError`` for fewer than
    two ``classes``, duplicate or empty class names, ``split_criterion=
    "hellinger"`` with more than two classes, ``half_life``, ``lam`` or
    ``min_settled_frac``, out-of-range hyperparameters, ``label`` listed in
    ``features``, or ``max_state_bytes`` below one active root leaf or above
    the bank's ``max_total_bytes``.

    .. rubric:: The update

    Each row is routed from the root through internal threshold tests
    ``x[f] <= threshold`` to a leaf ``L`` and scored out-of-sample before
    updating. If the row has positive weight ``w`` and a non-null label
    ``c``:

    .. code-block:: text

        count[L, c] <- count[L, c] + w
        if L is active:
            update per-(feature, class) Gaussian observer (n, mean, M2, min, max)
            and, on a feature L has seen mix 0 and nonzero, the class's
            nonzero-value statistics (n, mean, M2)
            if n_obs(L) - last_attempt(L) >= grace_period:
                evaluate n_splits thresholds per feature via Gaussian CDF split
                eps = sqrt(R^2 * ln(1 / delta) / (2 * n_obs))   n_obs = W^2 / sum w^2 observed
                split if beats_null and ((best - second_best > eps) or (eps < tau))
                enforce max_state_bytes by ranking leaves on promise = n_L - max_c count[L, c]

    Packed state size per group is
    ``40 + 8 * C + 20 * B + (27 + 8 * C) * L + (40 * k + 8) * C * L_active
    + (24 * C + 4) * M`` bytes for ``k`` features, ``C`` classes, ``B``
    branches, ``L`` leaves, ``L_active`` active leaves and ``M`` features
    mixing zeros and nonzeros, counted over the active leaves (at most ``k``
    a leaf, 0 on a stream with no exact zero).

    .. rubric:: Example

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        x0 = rng.standard_normal(4_000)
        x1 = rng.standard_normal(4_000)
        lab = np.where((x0 > 0.35) == (x1 > 0.35), "pos", "neg")
        frame = pl.DataFrame({"x0": x0, "x1": x1, "lab": lab})

        tree = rp.spec.hoeffding_tree_classifier(
            "tree", features=["x0", "x1"], label="lab", classes=["neg", "pos"],
            grace_period=50.0, delta=1e-4,
        )
        out = rp.fit_predict(frame, [tree]).unnest("tree")
        acc = (out["class"].tail(1_000).cast(pl.String) == frame["lab"].tail(1_000)).mean()
        print(f"tail accuracy: {acc:.2f}")

    .. code-block:: text

        tail accuracy: 0.99

    .. rubric:: See also

    - :func:`hoeffding_tree_regressor`, the regression tree counterpart.
    - :func:`ew_class`, for exponentially weighted Gaussian classification
      with drift decay and hard windows.
    """
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: hoeffding_tree_classifier() takes no targets, since label "
            "names the column of its classes. Pass that column as label, and leave out targets."
        )
        raise TypeError(msg)
    model: dict[str, Any] = {
        "type": "hoeffding_tree_classifier",
        "classes": classes,
        "grace_period": None if grace_period == 200.0 else grace_period,
        "delta": None if delta == 1e-7 else delta,
        "tau": None if tau == 0.05 else tau,
        "split_criterion": None if split_criterion == "info_gain" else split_criterion,
        "leaf_prediction": None if leaf_prediction == "adaptive" else leaf_prediction,
        "nb_threshold": None if nb_threshold == 0.0 else nb_threshold,
        "n_splits": None if n_splits == 10 else n_splits,
        "min_branch_fraction": None if min_branch_fraction == 0.01 else min_branch_fraction,
        "max_share_to_split": None if max_share_to_split == 0.99 else max_share_to_split,
        "merit_preprune": None if merit_preprune else False,
        "max_depth": max_depth,
        "nb_prior": None if nb_prior == "laplace" else nb_prior,
        "nb_prior_odds": nb_prior_odds,
        "split_test": split_test,
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=[label], features=list(features), **common)


@_checked
def hoeffding_tree_regressor(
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
    leaf_interval: float | list[float] | None = None,
    leaf_relative_accuracy: float | None = None,
    leaf_max_bins: int = 128,
    leaf_interval_kind: Literal["quantile", "conformal"] = "quantile",
    leaf_conformal_window_rows: int | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Online Hoeffding tree for regression.

    Fits one FIMT-DD regression tree per target with bounded quantization
    observers, for streaming nonlinear regression with interaction effects and
    piecewise-constant predictions (or piecewise-linear ones, with a linear
    model in each leaf), supporting multiple targets and formula
    targets alongside residual diagnostics (``emit_sigma``, ``conformal``,
    ``emit_metrics``, ``emit_drift``, ``resid_quantiles``). Each target
    maintains its own tree; active leaves summarize each numeric feature in
    a bounded quantization observer and split using variance reduction and
    the Hoeffding bound on the runner-up-to-best ratio.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``, ``group``,
    ``weight``, ``min_weight`` and residual diagnostics, are in
    :mod:`rheon.spec`. Neither ``half_life``, ``lam`` nor
    ``min_settled_frac`` applies: Hoeffding-bound splits accumulate leaf
    statistics without exponential decay or hard windows. A row of weight
    ``w`` adds ``w`` to its leaf's weight; what it adds toward
    ``grace_period`` and a split's evidence is set by ``merit_preprune``
    (below). A row of weight 0 is scored without updating any
    tree or counter, and a null target skips learning on that target alone.
    Linear-only readings (``max_error_inflation``, ``emit_error_inflation``,
    ``emit_influence``, ``emit_se_coef``, ``emit_robust_se``,
    ``emit_support_coef``) are refused.

    This model's own parameters:

    ``grace_period``
        Minimum effective size accumulated in a leaf between split attempts:
        incremental Kish's ``(W - W_at)² / (Σw² - Σw_at²)`` of the rows
        observed since the last attempt under ``merit_preprune`` (so rescaling
        every weight by a constant leaves splits invariant to floating-point
        rounding, and growing weights keep triggering attempts), or raw weight
        without it. Default ``200.0``, finite and above 0.
    ``delta``
        Hoeffding bound confidence level in ``(0, 1)``. Default ``1e-7``.
    ``tau``
        Tie-breaking threshold, finite and at least 0: split when the
        Hoeffding bound falls below ``tau``. Default ``0.05``.
    ``radius``
        Quantization bucket width for each feature's observer, finite and
        above 0, in the feature's own units, or ``None`` (default, identical to
        ``"auto"``) to size
        each feature automatically to the nearest power of two to
        ``(8 / max_slots) * (q84 - q16) / 2`` (``0.25 * sd`` for a Gaussian at
        ``max_slots=32``, with ~16% breakdown against early outliers). While a
        leaf collects rows before its first split attempt, each feature stays
        on a nested provisional grid that merges without buffering raw rows
        and freezes at that attempt; below the root, each child starts from
        the same quantile scale of its share of the parent's buckets on the
        split feature and the parent's buckets on every other feature. A
        feature that has not varied keeps no radius and is not scored until it
        varies. Multiplying any feature by a power of two leaves the tree and
        its predictions bit-identical. Pass an explicit positive float (such
        as ``0.25``) to fix an absolute bucket width across all features and
        leaves.
    ``max_slots``
        Maximum number of quantization buckets retained per feature per
        active leaf (at least 2). Once full, new observations merge into
        the nearest existing bucket. Default ``32``.
    ``min_child_weight``
        Minimum effective size required on each side of a candidate split
        (finite and at least 1): Kish's ``W² / Σw²`` under
        ``merit_preprune``, the side's weight without it. Default ``5.0``.
    ``merit_preprune``
        When ``True`` (default), a split must beat not splitting: the best
        cut's two sides' means must differ by the two-sample ``t`` at their
        pooled spread, ``t² = (n_l n_r / n)(ȳ_l − ȳ_r)² / ((S_l n_l / W_l +
        S_r n_r / W_r) / (n − 2))``, at level ``delta`` over the cuts scored
        (Bonferroni), each side counted by Kish's effective sample size
        ``n = W² / Σw²`` and ``n = n_l + n_r``. The variance-reduction ratio
        then chooses between features, its variances ``S / (W − Σw² / W)``
        (numpy's ``cov(aweights=...)``) and its bound's ``n`` and
        ``grace_period`` Kish's too: a weight is an importance, so
        multiplying every weight by a constant moves no split, and at unit
        weights each ``n`` is the row count.
        ``False`` reads weights as river's counts (``n = W``, ``S / (W −
        1)``). Without the test, the ratio alone split pure noise at its
        first attempt. The test
        cannot start an interaction no single cut shows (``y = sign(x0) *
        x1``: at the root neither feature's cut moves the mean), which the
        ratio alone, ``False``, learns from the noise's first split.
    ``max_depth``
        Optional maximum tree depth (``>= 0``; 0 never splits). ``None``
        (default) leaves depth unbounded up to the memory cap.
    ``max_state_bytes``
        Per-group packed state cap in bytes, shared equally across targets
        when multiple targets are named. Default ``262144`` (256 KB),
        at most the bank's ``max_total_bytes``, refused below the bytes
        required for one active root leaf per target. A leaf's observers take
        up to ``k (11 + 48 max_slots)`` bytes for ``k`` features under the
        adaptive default ``radius=None`` (``k (2 + 48 max_slots)`` when
        ``radius`` is set explicitly); where the cap a target leaves holds
        fewer than four leaves' observers at once, a
        :class:`~rheon.ReadinessWarning` names how many it holds and the
        ``max_state_bytes`` or ``max_slots`` that holds four.
        At the cap, the tree stops growing and deactivates the
        lowest-promise leaves (ranked by leaf sum of squared deviations
        ``S``), continuing to update leaf means and re-ranking while capped
        every ``ceil(grace_period) * max(1, active_leaves)`` learned rows.
        A leaf model and a leaf sketch are counted in the cap: each leaf
        carries ``80 + 24 k`` bytes for the standardized perceptron, ``64 +
        8 k`` unstandardized, ``72 + 32 k + 4 k (k + 1)`` for ridge, and up to
        ``64 + 20 leaf_max_bins`` for its sketch. Under
        ``leaf_interval_kind="conformal"``, each target tree instead reserves
        ``48 + 16 leaf_conformal_window_rows`` bytes for its normalized score
        window (zero bytes per leaf).
    ``leaf_prediction``
        What a leaf predicts, river's names: ``"mean"``, the weighted mean
        of the leaf's targets; ``"model"``, its linear model (the mean until
        the model has learned a row); ``"adaptive"`` (default, river's),
        whichever of the two has the lower faded squared error on the
        leaf's rows, each scored before it learns the row. A spec written as
        a dict, JSON or TOML without the key means ``"mean"``, the first
        release's leaves, so a bank saved by 2.1.0 loads with the specs it
        was saved with and continues to the bit.
    ``leaf_model``
        The leaves' linear model under ``"model"`` or ``"adaptive"``:
        ``"perceptron"`` (default), a step of stochastic gradient descent a
        row, ``O(k)``; or ``"ridge"``, the exact weighted ridge fit of the
        leaf's rows, ``O(k²)`` a row. A new leaf starts from its parent's
        model: the perceptron's weights, or the ridge fit as the prior its
        own penalty shrinks toward.
    ``leaf_learning_rate``
        The perceptron's step size, finite and above 0. Default ``0.01``.
    ``leaf_l2``
        The perceptron's L2 penalty, finite and at least 0. Default ``0``.
    ``leaf_ridge``
        The ridge leaf's penalty, finite and above 0. Default ``1``.
    ``leaf_standardize``
        When ``True`` (default), the leaf model is fitted on the features
        (and, for the perceptron, the target) standardized by their running
        weighted means and spreads in that leaf, so its predictions do not
        move when a feature or the target is shifted or rescaled, and
        ``leaf_learning_rate`` means the same at any scale. ``False`` fits the raw values: the
        perceptron is then river's ``LinearRegression`` with an ``SGD``
        optimizer, and ridge is the batch ridge fit with an unpenalized
        intercept.
    ``leaf_selector_decay``
        ``"adaptive"``'s fading factor ``rho`` in ``(0, 1]`` for the squared
        error of the mean and of the model. Default ``0.95``, river's.
    ``leaf_interval``
        A coverage in ``(0, 1)``, or an ascending list of them, emitted as
        ``leaf_lo_<t>`` and ``leaf_hi_<t>`` (``leaf_lo_c<lvl>_<t>`` and
        ``leaf_hi_c<lvl>_<t>`` for a list). Under the default
        ``leaf_interval_kind="quantile"``, each leaf keeps a DDSketch of at
        most ``leaf_max_bins`` buckets of its out-of-sample residuals and
        reads ``[pred + q(alpha / 2), pred + q(1 - alpha / 2)]`` where
        ``alpha = 1 - coverage``; a leaf's sketch starts empty at its split
        and describes the leaf's residual distribution without a coverage
        guarantee. Bounds are null until the leaf has a residual or whenever a
        requested quantile falls inside a collapsed bucket. Under
        ``leaf_interval_kind="conformal"``, each target
        calibrates locally scaled normalized conformal scores
        ``|y - pred| / s(leaf)`` over a sliding window of
        ``leaf_conformal_window_rows`` positive-weight rows, where ``s(leaf)``
        is the leaf's reliability-weighted residual standard deviation
        ``sqrt(S / (W - Σw² / W))``, and emits
        ``[pred - q_hat * s(leaf), pred + q_hat * s(leaf)]`` with the
        finite-sample conformal quantile ``q_hat``: exact at equal weights
        while the scores are exchangeable, and at unequal weights the
        weighted quantile with the next row at the window's mean weight,
        exact only for a row of that weight. Bounds are null whenever
        ``s(leaf)`` is undefined or zero, or before the window holds enough
        scores to identify the requested coverage. Default ``None``.
    ``leaf_relative_accuracy``
        The sketch's relative accuracy, at least ``1e-6`` and below 1, or
        ``None`` (default) for ``0.02``. Only with ``leaf_interval`` under
        ``leaf_interval_kind="quantile"``.
    ``leaf_max_bins``
        The most buckets a leaf's sketch keeps, at least 4. Past it, extreme
        buckets outside the requested ``leaf_interval`` coverage band (beyond
        ``(1 + max(leaf_interval)) / 2`` in either tail and inside the gap
        between ``(1 - min(leaf_interval)) / 2`` and
        ``(1 + min(leaf_interval)) / 2``) merge first so requested levels stay
        resolved; a level whose quantile still lands in a collapsed bucket is
        reported as null. Default ``128``. Only with ``leaf_interval`` under
        ``leaf_interval_kind="quantile"``.
    ``leaf_interval_kind``
        How ``leaf_interval`` constructs its bounds: ``"quantile"`` (default,
        per-leaf residual sketch) or ``"conformal"`` (locally scaled
        normalized conformal intervals). Only with ``leaf_interval``.
    ``leaf_conformal_window_rows``
        Number of recent positive-weight scored rows retained by each
        target's normalized conformal window under
        ``leaf_interval_kind="conformal"``. Default ``None`` (``1000`` rows);
        must be large enough to identify every requested coverage
        (``coverage * (window + 1) <= window``). Only with
        ``leaf_interval_kind="conformal"``.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields, read before the row is learned.
    `docs/OUTPUTS.md#hoeffding_tree_regressor
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#hoeffding_tree_regressor>`_
    gives each field's type and when it is null:

    ``pred_<t>``
        The prediction of the leaf the row routes to before learning: its
        mean, its linear model's, or the one ``"adaptive"`` picks.
        Null before the target's weight reaches ``min_weight`` or before
        its first non-null observation.
    ``resid_<t>``
        Target minus ``pred_<t>``.
    ``leaf_lo_<t>``, ``leaf_hi_<t>``
        With ``leaf_interval``, the bounds of the leaf's interval about
        ``pred_<t>``; ``leaf_lo_c<lvl>_<t>`` and ``leaf_hi_c<lvl>_<t>``,
        one pair per level, when ``leaf_interval`` is a list. Null where
        ``pred_<t>`` is, while the leaf's sketch is empty under
        ``"quantile"``, or while the leaf scale is undefined or the window is
        too short to identify the level under ``"conformal"``.
    ``weight_sum``
        Total weight accepted by the model before the row.
    ``settled_frac``
        Always null (no exponential decay).
    ``withheld_reason``
        Why the row's prediction was withheld, or null.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), and ``ValueError`` for
    ``half_life``, ``lam`` or ``min_settled_frac``, out-of-range
    hyperparameters (including ``max_slots < 2`` or ``radius <= 0``),
    linear-only diagnostics, or ``max_state_bytes`` below one active root
    leaf per target or above the bank's ``max_total_bytes``.

    .. rubric:: The update

    Each target ``j`` owns an independent tree. Before updating, ``pred_j``
    reads the mean ``mu_L`` of the leaf ``L`` reached by ``x``. For a
    non-null ``y_j`` with positive weight ``w``:

    .. code-block:: text

        update leaf Welford stats (W_L, mu_L, S_L, W2_L) with (y_j, w)
        if L is active:
            update each feature's quantization observer (bucket = floor(x / radius_f))
            if n_obs(L) - last_attempt(L) >= grace_period:
                VR = var(S_obs) - (W_left/W_obs) var(left) - (W_right/W_obs) var(right)
                eps = sqrt(ln(1 / delta) / (2 * n_obs))   n_obs = W^2 / sum w^2 observed
                split if best_VR > 0 and (second_VR / best_VR < 1 - eps or eps < tau)
                      and (not merit_preprune or the best cut's t-test passes)
                enforce per-target cap by ranking leaves on promise = S_L

    The leaf ``L``'s prediction and its leaf model, under ``"model"`` and
    ``"adaptive"`` (``z`` the row's features, standardized by the leaf's
    running means and spreads under ``leaf_standardize``, and ``y`` the
    target likewise; ``eta = leaf_learning_rate``, ``l2 = leaf_l2``,
    ``rho = leaf_selector_decay``):

    .. code-block:: text

        perceptron:  y_hat = b + w'z
                     a = 2 eta w_row / (1 + 2 eta w_row (1 + |z|^2))
                     b <- b + a (y - y_hat)
                     w <- (w + a (y - y_hat) z) / (1 + 2 eta l2)
                     (leaf_standardize=False, river's SGD step on the raw values:
                      b <- b + 2 eta w_row (y - y_hat),
                      w <- w + eta (2 w_row (y - y_hat) x - l2 w))
        ridge:       (C_xx + (leaf_ridge / W_L) I) beta = C_xy + (leaf_ridge / W_L) beta_parent
                     y_hat = mean_y + beta'(x - mean_x)
                     (C_xx, C_xy the leaf's weighted mean-form covariances, W_L
                      its weight, beta_parent the parent's fit at the split, 0
                      at the root; under leaf_standardize the same system with
                      each feature scaled to unit spread, so the penalty is on
                      the standardized slopes)
        adaptive:    e_mean  <- rho e_mean  + w_row (y - mu_L)^2
                     e_model <- rho e_model + w_row (y - y_hat)^2
                     predict y_hat when e_model <= e_mean, else mu_L

    Both errors are of the predictions before the row; a child inherits its
    parent's model and errors at a split. The perceptron's step is the
    implicit (proximal) one, so no learning rate makes it diverge.

    Packed state size per target tree is
    ``40 + 20 * B + 43 * L + k * (11 + 48 * max_slots) * L_active`` bytes
    worst-case under the adaptive default ``radius=None`` (``2 + 48 *
    max_slots`` per feature with an explicit ``radius``) for ``k`` features,
    ``B`` branches, ``L`` leaves and ``L_active`` active leaves.

    .. rubric:: Example

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(11)
        x0 = rng.uniform(-2.0, 2.0, 4_000)
        x1 = rng.uniform(-2.0, 2.0, 4_000)
        y = np.where(x0 > 0, 2.0 * x1, -2.0 * x1) + 0.1 * rng.standard_normal(4_000)
        frame = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

        # An interaction no single cut shows: no split beats none at the
        # root, so the test against none (the default) never starts the
        # tree; the ratio alone, FIMT-DD's rule, finds it.
        reg = rp.spec.hoeffding_tree_regressor(
            "reg", targets=["y"], features=["x0", "x1"],
            grace_period=50.0, delta=1e-4, merit_preprune=False,
        )
        out = rp.fit_predict(frame, [reg]).unnest("reg")
        mae = out["resid_y"].tail(1_000).abs().mean()
        print(f"tail MAE: {mae:.2f}")

    .. code-block:: text

        tail MAE: 0.13

    .. rubric:: See also

    - :func:`hoeffding_tree_classifier`, the classification tree
      counterpart.
    - :func:`isotonic`, for 1-D monotone nonparametric regression with
      decay or sliding windows.
    """
    radius_val = None if radius == "auto" else radius
    model: dict[str, Any] = {
        "type": "hoeffding_tree_regressor",
        "grace_period": None if grace_period == 200.0 else grace_period,
        "delta": None if delta == 1e-7 else delta,
        "tau": None if tau == 0.05 else tau,
        "radius": radius_val,
        "max_slots": None if max_slots == 32 else max_slots,
        "min_child_weight": None if min_child_weight == 5.0 else min_child_weight,
        "merit_preprune": None if merit_preprune else False,
        "max_depth": max_depth,
        "leaf_prediction": None if leaf_prediction == "mean" else leaf_prediction,
        "leaf_model": None if leaf_model == "perceptron" else leaf_model,
        "leaf_learning_rate": None if leaf_learning_rate == 0.01 else leaf_learning_rate,
        "leaf_l2": None if leaf_l2 == 0.0 else leaf_l2,
        "leaf_ridge": None if leaf_ridge == 1.0 else leaf_ridge,
        "leaf_standardize": None if leaf_standardize else False,
        "leaf_selector_decay": None if leaf_selector_decay == 0.95 else leaf_selector_decay,
        "leaf_interval": leaf_interval,
        "leaf_relative_accuracy": leaf_relative_accuracy,
        "leaf_max_bins": None if leaf_max_bins == 128 else leaf_max_bins,
        "leaf_interval_kind": None if leaf_interval_kind == "quantile" else leaf_interval_kind,
        "leaf_conformal_window_rows": leaf_conformal_window_rows,
    }
    model = {k: v for k, v in model.items() if v is not None}
    spec = _common(name, model, targets=targets, features=list(features), **common)
    _msb = common.get("max_state_bytes")
    cap = _DEFAULT_MAX_STATE_BYTES if _msb is None else _msb
    # How many leaves can hold their observers at once: the cap a target
    # leaves over one leaf's observers, `k (obs_hdr + 48 max_slots)` bytes.
    n_targets = max(1, len(targets) if isinstance(targets, list) else 1)
    obs_hdr = 11 if radius_val is None else 2
    per_leaf = len(features) * (obs_hdr + 48 * max_slots)
    leaves = cap // n_targets // max(1, per_leaf)
    if leaves < _FEW_ACTIVE_LEAVES:
        want_bytes = _FEW_ACTIVE_LEAVES * per_leaf * n_targets
        want_slots = max(
            2, ((cap // n_targets // _FEW_ACTIVE_LEAVES) // max(1, len(features)) - obs_hdr) // 48
        )
        warnings.warn(
            ReadinessWarning(
                f"spec {quoted(name)}: hoeffding_tree_regressor's max_state_bytes={cap} holds "
                f"the observers of {leaves} leaves at once ({len(features)} features at "
                f"max_slots={max_slots}, {n_targets} target(s)), so leaves stop splitting early. "
                f"Raise max_state_bytes to at least {want_bytes}, or lower max_slots to "
                f"{want_slots}."
            ),
            stacklevel=_user_stacklevel(),
        )
    return spec
