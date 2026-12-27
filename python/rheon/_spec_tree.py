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
        "alternate_share",
        "alternate_delta",
        "switch_significance",
        "emit_n_replaced",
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
        "alternate_share",
        "alternate_delta",
        "switch_significance",
        "emit_n_replaced",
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
    alternate_share: float | None = None,
    alternate_delta: float | None = None,
    switch_significance: float | None = None,
    emit_n_replaced: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Incremental Hoeffding decision tree classifier with bounded per-group memory.

    Use it for streaming classification with nonlinear decision boundaries or
    feature interactions inside a compact per-group memory cap. Use
    :func:`ew_class` for Gaussian classes or exponential decay, or
    :func:`amf_classifier` for an ensemble of Mondrian trees that needs no
    grace period or split test.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``, and
    ``min_weight`` live in :mod:`rheon.spec`. ``label`` takes the place of
    ``targets``; ``half_life``, ``lam``, ``min_settled_frac``, residual
    diagnostics, and ``emit_feature_health`` are refused because Hoeffding
    leaves accumulate statistics without exponential decay or hard windows.
    Zero-weight rows and null labels emit predictions without modifying the
    tree.

    ``features``
        One or more numeric feature columns routed down the tree on every row.
    ``label``
        Column holding each row's class, read as text (for example ``["0", "1"]``
        for integers or ``["true", "false"]`` for booleans).
    ``classes``
        At least two unique, non-empty class names in the order ``p_<class>``
        fields are written. Any non-null value outside ``classes`` is refused,
        naming the row.
    ``grace_period``
        Minimum effective size a leaf must accumulate between split attempts,
        finite and above ``0``. Default ``200.0``. Uses incremental Kish size
        ``(W - W_at)² / (sum w² - sum w_at²)`` since the last attempt under
        ``merit_preprune=True``, or raw leaf weight when ``False``.
    ``delta``
        Split confidence level in ``(0, 1)``; smaller values require stronger
        evidence before splitting. Default ``1e-7``.
    ``tau``
        Non-negative finite tie-breaking threshold: split when the Hoeffding
        bound falls below ``tau`` and the best feature passes the null check.
        Default ``0.05``.
    ``split_criterion``
        Split merit function: ``"info_gain"`` (default, range ``log2(C)``),
        ``"gini"`` (range ``1 - 1 / C`` under ``merit_preprune=True``, ``1.0``
        when ``False``), or ``"hellinger"`` (binary classification only, range
        ``sqrt(2)`` under ``merit_preprune=True``).
    ``leaf_prediction``
        How active leaves emit probabilities: ``"adaptive"`` (default, Brier-
        optimal mixture of majority class shares and Gaussian Naive Bayes under
        ``merit_preprune=True``, or river's accuracy selector when ``False``),
        ``"naive_bayes"`` (Gaussian Naive Bayes once leaf effective size
        reaches ``nb_threshold``), or ``"majority"`` (class proportions).
        Cap-deactivated leaves always emit class proportions.
    ``nb_threshold``
        Non-negative minimum leaf effective size before
        ``leaf_prediction="naive_bayes"`` switches from majority shares to
        Gaussian Naive Bayes (cumulative Kish ``W² / sum w²`` under
        ``merit_preprune=True``, raw weight when ``False``). Default ``0.0``.
    ``n_splits``
        Number of evenly spaced thresholds evaluated per feature at a leaf,
        integer at least ``1``. Default ``10``. Spans pooled ``mean ± 3 sd``
        clipped to observed ``[min, max]`` under ``merit_preprune=True``, or
        raw ``[min, max]`` when ``False``.
    ``min_branch_fraction``
        Minimum weight share required on each side of a split, in ``[0, 0.5)``.
        Default ``0.01``.
    ``max_share_to_split``
        Maximum majority-class share in ``(0, 1]`` at which a leaf attempts a
        split; purer leaves wait until their next grace period. Default
        ``0.99``.
    ``merit_preprune``
        When ``True`` (default), enables null-split prepruning (using
        ``split_test`` and the null-beating runner-up rule), causal ``±4 sd``
        Student-t observer clipping once two classes have spread, importance-
        weight Kish effective counts, hurdle scoring for zero-inflated
        features, and Brier-optimal adaptive leaf mixing. Set ``False`` for
        exact parity with river's ``HoeffdingTreeClassifier`` rules.
    ``max_depth``
        Optional maximum tree depth (integer ``>= 0``; ``0`` never splits).
        Default ``None`` (bounded only by ``max_state_bytes``).
    ``nb_prior``
        Bernoulli prior on a mixed zero-inflated feature's nonzero rate in
        hurdle Naive Bayes leaves: ``"laplace"`` (default, matching
        ``BernoulliNB(alpha=1)`` at unit weights) or ``"two_part"`` (spike-and-
        slab prior shrinking sparse uninformative features toward the leaf's
        pooled nonzero rate without adding leaf state). Refused when
        ``merit_preprune=False`` or ``leaf_prediction="majority"``.
    ``nb_prior_odds``
        Positive finite prior odds ``P(H_0) / P(H_1)`` of the pooled-rate spike
        against the class-specific ``Beta(1, 1)`` slab when
        ``nb_prior="two_part"``. Default ``None`` (``1.0``). Refused when
        ``nb_prior="laplace"``.
    ``split_test``
        Null-split test confirming that the best feature beats not splitting
        under ``merit_preprune=True``: ``"class_means"`` (default when
        ``None``, one-way ANOVA F-test across class means at Bonferroni level
        ``delta / k`` with Hoeffding fallback for spread-only splits) or
        ``"hoeffding"`` (Hoeffding bound ``best > eps`` alone). Refused when
        ``merit_preprune=False``.
    ``alternate_share``
        Drift adaptation: the share of ``max_state_bytes``, in ``(0, 1)``,
        that alternate subtrees may hold together. A node whose error rises
        grows an alternate beside it, which the read follows while it leads
        and which takes the node's place once it is better on the same rows.
        Default ``None`` (no alternates: a tree that never forgets).
    ``alternate_delta``
        Level of one look of the drift flag on a node's error, in ``(0, 1)``.
        Default ``None`` (``0.002``). Refused without ``alternate_share``.
    ``switch_significance``
        Level, in ``(0, 1)``, of the test that swaps an alternate in or prunes
        it, held over the alternate's whole life. Default ``None``
        (``0.05``). Refused without ``alternate_share``.
    ``emit_n_replaced``
        When ``True``, emit ``n_replaced`` (``Int64``), the cumulative count of
        subtrees replaced by their alternates before each row. Default
        ``False``. Refused without ``alternate_share``.
    ``max_state_bytes``
        Per-group packed state cap in bytes, at least one active root leaf and
        at most the bank's ``max_total_bytes``. Default ``262144`` (256 KiB).
        Past the cap, splits pause and lowest-promise leaves drop their
        observers while still counting classes.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, all read before learning. See
    `docs/OUTPUTS.md#hoeffding_tree_classifier
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#hoeffding_tree_classifier>`_
    for types and full null rules:

    ``class``
        Predicted class with the largest probability (earliest in ``classes``
        on a tie), an ``Enum`` of ``classes``. Null below ``min_weight`` or
        before any labeled row is learned.
    ``p_<class>``
        Predicted probability for each class in ``classes`` order, summing to
        ``1``.
    ``weight_sum``
        Total weight accepted by the model before this row.
    ``n_replaced``
        Present when ``emit_n_replaced=True``: cumulative subtrees replaced by
        their alternates before this row (``Int64``, never null).
    ``settled_frac``
        Always null because no exponential decay applies.
    ``withheld_reason``
        Reason predictions were withheld (such as ``below_min_weight``), or
        null when emitted.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` (pass ``label`` instead) or invalid shared parameter
        types (:mod:`rheon.spec`).
    ``ValueError``
        For fewer than two ``classes``, duplicate or empty class names,
        ``split_criterion="hellinger"`` with more than two classes,
        ``half_life``, ``lam``, or ``min_settled_frac``, ``label`` listed in
        ``features``, incompatible ``nb_prior`` / ``nb_prior_odds`` /
        ``split_test`` combinations, ``alternate_delta``,
        ``switch_significance``, or ``emit_n_replaced=True`` without
        ``alternate_share``, an ``alternate_share`` too small for one alternate
        leaf, out-of-range hyperparameters, or
        ``max_state_bytes`` below one active root leaf or above
        ``max_total_bytes``.

    .. rubric:: Update equation

    Each row routes from the root via ``x[f] <= threshold`` to leaf ``L`` and
    emits pre-row predictions. For positive weight ``w`` and non-null class
    ``c``:

    .. code-block:: text

        count[L, c] <- count[L, c] + w
        if L is active:
            fold (x, w) into per-(feature, class) Gaussian observer (causally clipped to +-4 sd)
            fold nonzero hurdle stats on features seen mixing 0 and nonzero values
            if inc_kish(L) >= grace_period:
                evaluate n_splits thresholds per feature via Gaussian CDF cuts
                eps = sqrt(R^2 * ln(1 / delta) / (2 * n_obs))       n_obs = W^2 / sum w^2
                split if beats_null(best) and (
                    not beats_null(second) or best - second > eps or eps < tau
                )
                enforce max_state_bytes by ranking leaves on promise = n_L - max_c count[L, c]

    .. rubric:: Examples

    Separate a 2-D quadrant checkerboard boundary and print tail accuracy:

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
    - :func:`amf_classifier`, for an aggregated Mondrian classification forest.
    - :func:`ew_class`, for exponentially weighted Gaussian classification with
      decay and hard windows.

    .. rubric:: Notes

    **Importance weights, null prepruning, and observer clipping.** Under
    ``merit_preprune=True``, Hoeffding bounds and ``nb_threshold`` use Kish's
    cumulative count ``W² / sum w²``, while split attempts use the incremental
    Kish count ``(W - W_at)² / (sum w² - sum w_at²)``. Class variances use the
    reliability-weight form ``S / (W - sum w² / W)`` so uniform weight
    rescaling moves no split or prediction. Once at least two classes have
    usable spread on a feature, incoming values entering class observers are
    causally clipped to the pre-row pooled mean plus or minus its predictive
    Student-t span (converging to ``±4 sd``). That prevents isolated
    heavy-tailed spikes from creating phantom splits. The nonzero statistics
    of a feature that mixes zeros and nonzeros take each nonzero value clipped
    to the same span of the nonzero values before it. Under
    ``split_test="class_means"``, ``beats_null`` tests one-way ANOVA
    ``F(m - 1, sum(n_c - 1))`` at Bonferroni level ``delta / k`` using
    per-class Kish counts ``n_c = W_c² / sum w_c²``, falling back to
    ``best > eps`` for variance-only splits. A single informative feature
    alongside noise splits immediately once the runner-up fails ``beats_null``.
    Failed split attempts retry after the next grace period without permanently
    deactivating the leaf.

    **Adaptive leaf mixing and zero-inflated hurdle features.** Under
    ``merit_preprune=True`` and ``leaf_prediction="adaptive"``, each leaf
    predicts ``s + a * (b - s)`` mixing majority shares ``s`` and Naive Bayes
    ``b`` by ``a = clamp(A / B, 0, 1)``, where ``A = sum w <b - s, e_y - s>``
    and ``B = sum w |b - s|²`` minimize the leaf's pre-row Brier score. Naive
    Bayes evaluates only features with positive variance in every seen class.
    When a leaf sees both exact zeros and nonzeros on a feature, it models that
    feature as a hurdle: a Bernoulli nonzero rate times a regularized nonzero
    Gaussian (with 5 rows of pooled nonzero variance), or the rate alone for
    constant nonzeros like 0/1 indicators. That stops sparse features from
    overwhelming dense ones. ``nb_prior="two_part"`` mixes the pooled nonzero
    rate ``q_hat = (N_+ + d_leaf) / (W + 2 d_leaf)`` against a class-specific
    ``Beta(1, 1)`` slab by marginal likelihood ratio weighted by
    ``nb_prior_odds``, using effective counts ``k_+ = n_+ / d`` and
    ``k_0 = (n - n_+) / d`` where ``d = sum w² / n``.

    **Memory cap and leaf reactivation.** Packed state per group is
    ``40 + 8 * C + 20 * B + (27 + 8 * C) * L + (40 * k + 8) * C * L_active +
    (24 * C + 4) * M`` bytes for ``k`` features, ``C`` classes, ``B`` branches,
    ``L`` leaves, ``L_active`` active leaves, and ``M`` active mixed-zero
    feature observers (``0`` on streams with no exact zero). While capped,
    leaves re-rank by error weight every
    ``ceil(grace_period) * max(1, active_leaves)`` learned rows (and whenever a
    new hurdle observer pushes state past the cap), reactivating leaves whose
    promise rises back into budget. All split transcendentals use portable
    ``libm`` so trees match across platforms.

    **Drift adaptation by capped alternate subtrees.** A Hoeffding tree never
    forgets: after a change of concept its leaves keep the old rows' weight,
    and a split made under the old concept stays. With ``alternate_share``,
    each node, branches and leaves, watches the error of the read from below
    it on the rows that pass it. The rows it keeps are cut where the earlier
    part's error plus its Hoeffding radius is lowest, and the later part's
    error is compared with the earlier part's by Hoeffding's inequality for
    the difference of two weighted means, each part counted by its Kish
    size. ``alternate_delta`` is the level of one look at a given cut; the
    cut is looked at again on every row, so a long stationary stream flags
    now and then by chance. A mirror cut, where the earlier part's error
    minus its radius is highest, forgets the rows up to it once the later
    rows fall below it by the same bound, so a node's learning phase does
    not hide a later rise. A rise grows an alternate subtree beside the
    node, from one empty leaf, and the flag's fall drops it. Both read each
    later row before learning it. On the rows where exactly one is right
    (McNemar's discordant rows), the alternate is right half the time when
    the two err alike, so it is swapped in once its share ``q`` of them
    passes ``1/2 + eps_t`` and pruned below ``1/2 - eps_t``, with
    ``eps_t = sqrt(ln(2 t (t + 1) / switch_significance) / (2 n))`` at the
    ``t``-th discordant row of Kish size ``n``. The levels
    ``switch_significance / (t (t + 1))`` sum to ``switch_significance``,
    so where the two err alike a swap or prune happens with at most that
    probability over the alternate's life, and no row count is waited for.
    A prune starts the node's watch again; a swap starts again the races of
    the alternates above it. The read follows each race's leader: along the
    row's path, bottom-up, a node whose alternate is ahead (``q > 1/2`` so
    far) reads the alternate in place of the read from below it, so the
    class emitted can come from an alternate not yet swapped in. That read is
    taken again on every row and moves nothing, so it needs no significance.
    Sides that are equal, such as a race with half its weight won, are read
    as a tie within the rounding of their sums, so multiplying every weight
    by one constant changes no decision here.
    The alternates together hold at most
    ``alternate_share * max_state_bytes`` bytes. Their leaves' observers come
    out of the main tree's budget, so the tree stays within
    ``max_state_bytes``. Each node's watch adds ``73`` bytes, each live
    alternate ``36`` beside its nodes, and the counters ``24``.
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
        "alternate_share": alternate_share,
        "alternate_delta": alternate_delta,
        "switch_significance": switch_significance,
        "emit_n_replaced": True if emit_n_replaced else None,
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
    alternate_share: float | None = None,
    alternate_delta: float | None = None,
    switch_significance: float | None = None,
    emit_n_replaced: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Incremental Hoeffding regression tree with adaptive linear leaves and intervals.

    Use it for streaming nonlinear regression with sharp threshold splits,
    feature interactions, optional leaf-level linear models, and optional
    per-leaf prediction intervals inside a fixed memory cap. Use :func:`ewridge`
    for linear relationships, :func:`krls` for smooth kernel surfaces, or
    :func:`amf_regressor` for an ensemble of Mondrian trees without split tests.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``min_weight``, and residual diagnostics live in :mod:`rheon.spec`.
    ``half_life``, ``lam``, ``min_settled_frac``, and linear-only switches
    (``max_error_inflation``, ``emit_error_inflation``, ``emit_influence``,
    ``emit_se_coef``, ``emit_robust_se``, ``emit_support_coef``) are refused.
    Zero-weight rows predict without learning, and null targets skip learning
    only for that target's tree.

    ``targets``
        One or more numeric target columns, each fitted with its own tree.
    ``features``
        One or more numeric feature columns routed down each tree on every row.
    ``grace_period``
        Minimum effective size accumulated in a leaf between split attempts,
        finite and above ``0``. Default ``200.0``. Uses incremental Kish size
        ``(W - W_at)² / (sum w² - sum w_at²)`` since the last attempt under
        ``merit_preprune=True``, or raw leaf weight when ``False``.
    ``delta``
        Split confidence level in ``(0, 1)``; smaller values require stronger
        evidence before splitting. Default ``1e-7``.
    ``tau``
        Non-negative finite tie-breaking threshold: split when the Hoeffding
        bound falls below ``tau`` and the best cut passes prepruning. Default
        ``0.05``.
    ``radius``
        Quantization bucket width per feature observer, finite and above ``0``,
        or ``None`` (default, identical to ``"auto"``) to adapt each feature's
        bucket width to the nearest power of two to
        ``(8 / max_slots) * (q84 - q16) / 2`` (``0.25 * sd`` on a Gaussian at
        ``max_slots=32``). When exact distinct values fit within ``max_slots``
        at the first split attempt, the frozen width caps at
        ``pow2_floor(min_gap)`` so distinct ordinal levels stay separate while
        preserving power-of-two scale equivariance.
    ``max_slots``
        Maximum quantization buckets kept per feature per active leaf, integer
        at least ``2``. Default ``32``. Overflow observations merge into the
        nearest existing bucket.
    ``min_child_weight``
        Minimum effective size required on each side of a split, finite and at
        least ``1`` (Kish ``W² / sum w²`` under ``merit_preprune=True``, raw
        weight when ``False``). Default ``5.0``.
    ``merit_preprune``
        When ``True`` (default), proposed splits must pass a Bonferroni-
        adjusted two-sample t-test at level ``delta`` across tested cuts so
        pure noise does not split, and counts use importance-weight Kish
        effective sizes. Set ``False`` for FIMT-DD / river parity, where
        weights act as counts and tie-breaks can split pure parity interactions
        such as ``y = sign(x0) * x1`` at the root.
    ``max_depth``
        Optional maximum tree depth (integer ``>= 0``; ``0`` never splits).
        Default ``None`` (bounded only by ``max_state_bytes``).
    ``leaf_prediction``
        Leaf prediction rule: ``"adaptive"`` (default, picks the lower faded
        pre-row squared error between mean and linear model), ``"model"``
        (linear leaf model, falling back to mean until learned), or ``"mean"``
        (weighted target mean). Spec dicts, JSON, or TOML omitting this key
        default to ``"mean"`` to match earlier saved states.
    ``leaf_model``
        Linear model inside each leaf under ``"model"`` or ``"adaptive"``:
        ``"perceptron"`` (default, ``O(k)`` proximal SGD step) or ``"ridge"``
        (``O(k²)`` exact weighted ridge shrinking toward the parent leaf's fit).
    ``leaf_learning_rate``
        Positive finite step size for the leaf perceptron. Default ``0.01``.
    ``leaf_l2``
        Non-negative finite L2 penalty for the leaf perceptron. Default ``0.0``.
    ``leaf_ridge``
        Positive finite ridge penalty for ``leaf_model="ridge"``. Default
        ``1.0``.
    ``leaf_standardize``
        When ``True`` (default), standardizes features (and target for
        ``"perceptron"``) by each leaf's running weighted moments for shift
        and scale invariance. Set ``False`` to fit raw values (matching river's
        ``LinearRegression`` SGD step or raw ridge with unpenalized intercept).
    ``leaf_selector_decay``
        Fading factor ``rho`` in ``(0, 1]`` for ``leaf_prediction="adaptive"``
        pre-row squared errors. Default ``0.95``.
    ``leaf_interval``
        Optional coverage level in ``(0, 1)``, or ascending list of levels,
        emitting per-leaf ``leaf_lo_<t>`` and ``leaf_hi_<t>`` (or
        ``leaf_lo_c<lvl>_<t>`` and ``leaf_hi_c<lvl>_<t>``). Default ``None``.
    ``leaf_relative_accuracy``
        Relative accuracy in ``[1e-6, 1)`` for per-leaf DDSketch residual
        sketches under ``leaf_interval_kind="quantile"``, or ``None`` (default)
        resolving to ``0.02``. Refused without ``leaf_interval`` or under
        ``leaf_interval_kind="conformal"``.
    ``leaf_max_bins``
        Maximum DDSketch buckets per leaf under
        ``leaf_interval_kind="quantile"``, integer at least ``4``. Default
        ``128``. Past the cap, buckets outside the requested ``leaf_interval``
        quantile band collapse first by Bernoulli KL margin so requested levels
        stay finite and resolved; levels landing in a collapsed bucket emit
        null. Refused without ``leaf_interval`` or under ``"conformal"``.
    ``leaf_interval_kind``
        Interval method when ``leaf_interval`` is set: ``"quantile"`` (default,
        per-leaf DDSketch of out-of-sample residuals) or ``"conformal"``
        (locally scaled normalized conformal scores ``|y - pred| / s(leaf)``
        over a per-target window). Refused without ``leaf_interval``.
    ``leaf_conformal_window_rows``
        Positive-weight rows kept in each target's normalized conformal window
        under ``leaf_interval_kind="conformal"``. Default ``None`` (``1000``);
        must satisfy ``coverage * (window + 1) <= window`` for every requested
        level. Refused without ``leaf_interval_kind="conformal"``.
    ``alternate_share``
        Drift adaptation: the share of each target's state budget, in
        ``(0, 1)``, that alternate subtrees may hold together. A node whose
        error rises grows an alternate beside it, which the read follows while
        it leads and which takes the node's place once it beats the main
        subtree on the same rows. Default ``None`` (no alternates: a tree that
        never forgets).
    ``alternate_delta``
        Level of one look of the drift flag on a node's binary residual-scale
        exceedance rate, in ``(0, 1)``. Default ``None`` (``0.002``). Refused
        without ``alternate_share``.
    ``switch_significance``
        Level, in ``(0, 1)``, of the test that swaps an alternate in or prunes
        it, held over the alternate's whole life. Default ``None``
        (``0.05``). Refused without ``alternate_share``.
    ``emit_n_replaced``
        When ``True``, emit ``n_replaced_<t>`` (``Int64``), each target's
        cumulative count of subtrees replaced by their alternates before each
        row. Default ``False``. Refused without ``alternate_share``.
    ``max_state_bytes``
        Per-group packed state cap in bytes, shared equally across targets, at
        least one active root leaf per target and at most ``max_total_bytes``.
        Default ``262144`` (256 KiB). Emits a :class:`~rheon.ReadinessWarning`
        at build time if a target's share holds fewer than four active leaves'
        observers.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, read before learning. See
    `docs/OUTPUTS.md#hoeffding_tree_regressor
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#hoeffding_tree_regressor>`_
    for types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: pre-row prediction of the reached leaf and ``y - pred_<t>``
        when the target is present. Null before ``min_weight`` or before the
        target's first non-null observation.
    ``leaf_lo_<t>``, ``leaf_hi_<t>``
        Present when ``leaf_interval`` is set (``leaf_lo_c<lvl>_<t>`` and
        ``leaf_hi_c<lvl>_<t>`` for a list of levels): per-leaf interval bounds
        around ``pred_<t>``. Null when ``pred_<t>`` is null, while a leaf
        sketch is empty or collapsed at the requested quantile, or when
        ``s(leaf)`` is undefined or the conformal window is too short.
    ``weight_sum``
        Total weight accepted by the model before this row.
    ``n_replaced_<t>``
        Present when ``emit_n_replaced=True``: each target's cumulative
        subtrees replaced by their alternates before this row (``Int64``, never
        null).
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
        diagnostics, out-of-range hyperparameters (such as ``max_slots < 2``,
        ``radius <= 0``, invalid ``leaf_interval`` or
        ``leaf_conformal_window_rows``), interval-only options without
        ``leaf_interval``, ``alternate_delta``, ``switch_significance``, or
        ``emit_n_replaced=True`` without ``alternate_share``, an
        ``alternate_share`` too small for one alternate leaf per target, or
        ``max_state_bytes`` below one active root leaf per target or above
        ``max_total_bytes``.

    .. rubric:: Update equation

    Each target owns an independent tree. After routing row ``x`` to leaf ``L``
    and emitting its pre-row prediction, a non-null ``y`` of positive weight
    ``w`` steps ``L``'s Welford sums ``(W_L, mu_L, S_L, W2_L)`` and active
    quantization observers:

    .. code-block:: text

        if L is active:
            insert x_f into bucket floor(x_f / radius_f) for each feature f
            if inc_kish(L) >= grace_period:
                VR  = var(S_obs) - (W_l / W_obs) * var(l) - (W_r / W_obs) * var(r)
                eps = sqrt(ln(1 / delta) / (2 * n_obs))            n_obs = W^2 / sum w^2
                split if best_VR > 0 and (second_VR / best_VR < 1 - eps or eps < tau)
                      and (not merit_preprune or Bonferroni t-test passes)
                enforce per-target cap by ranking leaves on promise = S_L

    Under ``leaf_prediction="model"`` or ``"adaptive"`` (with standardized
    features ``z`` and target ``y`` when ``leaf_standardize=True``,
    ``eta = leaf_learning_rate``, ``l2 = leaf_l2``, and
    ``rho = leaf_selector_decay``):

    .. code-block:: text

        perceptron:  y_hat = b + w' z
                     a     = 2 * eta * w_row / (1 + 2 * eta * w_row * (1 + ||z||^2))
                     b    <- b + a * (y - y_hat)
                     w    <- (w + a * (y - y_hat) * z) / (1 + 2 * eta * l2)
        ridge:       (C_xx + (leaf_ridge / W_L) * I) beta = C_xy + (leaf_ridge / W_L) * beta_parent
                     y_hat = mean_y + beta' (x - mean_x)
        adaptive:    e_mean  <- rho * e_mean  + w_row * (y - mu_L)^2
                     e_model <- rho * e_model + w_row * (y - y_hat)^2
                     predict y_hat if e_model <= e_mean else mu_L

    Children inherit their parent's leaf model (as a prior for ``"ridge"``) and
    selector errors on split.

    .. rubric:: Examples

    Fit a quadrant interaction and print tail MAE over the last 1,000 rows:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(11)
        x0 = rng.uniform(-2.0, 2.0, 4_000)
        x1 = rng.uniform(-2.0, 2.0, 4_000)
        y = np.where(x0 > 0, 2.0 * x1, -2.0 * x1) + 0.1 * rng.standard_normal(4_000)
        frame = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

        # Pure sign interaction has zero root main effect, so turn off merit_preprune.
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

    - :func:`hoeffding_tree_classifier`, the classification tree counterpart.
    - :func:`amf_regressor`, for an aggregated Mondrian regression forest.
    - :func:`krls`, for smooth nonlinear kernel regression.
    - :func:`isotonic`, for 1-D monotone nonparametric regression with decay or
      hard windows.

    .. rubric:: Notes

    **Adaptive quantization observers and exact ordinal freeze.** Under
    ``radius=None``, each root feature observer keeps exact distinct values up
    to ``max_slots`` before coarsening on nested power-of-two grids, freezing
    at the first split attempt to ``(8 / max_slots) * (q84 - q16) / 2`` (capped
    at ``pow2_floor(min_gap)`` whenever exact distinct values fit within
    ``max_slots`` so ordinal levels never merge). Child leaves inherit the
    quantile scale of their share of the parent's buckets on the split feature
    and the parent's buckets on all other features; constant features stay
    unscored until they vary. Multiplying any feature by a power of two leaves
    the grown tree and predictions identical to the bit.

    **Importance-weight splits and leaf models.** Under ``merit_preprune=True``,
    variances use the reliability-weight form ``S / (W - sum w² / W)`` and the
    Bonferroni t-test uses ``t² = (n_l n_r / n) (y_bar_l - y_bar_r)² /
    ((S_l n_l / W_l + S_r n_r / W_r) / (n - 2))`` with ``n = n_l + n_r`` in
    Kish counts. Linear leaves normalize each row's weight ``w`` by the leaf's
    running mean single-row weight ``m`` (``w_rel = w / m``, equal to ``w`` at
    unit weights), so multiplying every weight by a positive constant leaves
    both perceptron and ridge fits invariant. The standardized perceptron uses
    an implicit proximal step that never diverges for any learning rate;
    ``leaf_standardize=False`` uses river's explicit raw SGD step
    ``b <- b + 2 eta w_rel (y - y_hat)``,
    ``w <- w + eta (2 w_rel (y - y_hat) x - l2 w)``.

    **Band-bounded leaf sketches and normalized conformal intervals.** Under
    ``leaf_interval_kind="quantile"``, each leaf starts an empty DDSketch on
    split and reads ``[pred + q(alpha / 2), pred + q(1 - alpha / 2)]`` where
    ``alpha = 1 - coverage``. Past ``leaf_max_bins``, extreme outer-tail
    buckets beyond ``(1 + max(leaf_interval)) / 2`` and unqueried center
    buckets inside ``((1 - min(leaf_interval)) / 2, (1 + min(leaf_interval)) /
    2)`` merge first by largest Bernoulli KL-divergence (Sanov) margin so
    requested bands stay resolved over long or heavy-tailed streams. Under
    ``leaf_interval_kind="conformal"``, each target keeps one sliding window of
    normalized scores ``|y - pred| / s(leaf)`` with
    ``s(leaf) = sqrt(S / (W - sum w² / W))`` and emits
    ``[pred - q_hat * s(leaf), pred + q_hat * s(leaf)]``; coverage is exact
    under exchangeability at equal weights, and uses weighted conformal
    quantiles (at the window's mean weight) under unequal weights.

    **State sizing and leaf deactivation.** Per-target tree state takes
    ``40 + 20 * B + 51 * L + k * (obs_hdr + 48 * max_slots) * L_active`` bytes
    (``obs_hdr = 11`` under ``radius=None``, ``2`` under explicit ``radius``),
    plus per-leaf model bytes (``80 + 24 * k`` standardized perceptron,
    ``64 + 8 * k`` raw perceptron, ``72 + 32 * k + 4 * k * (k + 1)`` ridge)
    and either up to ``64 + 20 * leaf_max_bins`` bytes per leaf sketch or
    ``48 + 16 * leaf_conformal_window_rows`` bytes per target conformal window.
    A linear leaf's mean row weight, 8 bytes that a saved state holds only where
    it is not 1, is not counted, so that a full tree is the same in every unit of
    weight: at most 3.6% of what is counted at three features, 5.6% at one.
    At the cap, trees pause splitting and rank leaves by ``S_L`` every
    ``ceil(grace_period) * max(1, active_leaves)`` learned rows, dropping
    lowest-promise observers while continuing to step leaf means.

    **Drift adaptation by capped alternate subtrees.** With
    ``alternate_share`` set, every branch and leaf in each target's tree
    watches the scale-free binary indicator ``e = 1`` if
    ``|y - pred_below| > scale_below`` else ``0``, where ``(pred_below,
    scale_below)`` comes from the actual leader leaf emitted below that node
    (the leaf model's out-of-sample residual standard deviation when linear
    leaves are active, falling back to the leaf's target standard deviation,
    or ``0.0`` once a noiseless leaf has more than one effective row). Because
    ``e`` stays in ``{0, 1}``, Hoeffding's weighted two-mean drift test
    (``alternate_delta``, default ``0.002``) needs no target-scale tuning and
    resists isolated gross outliers. A flagged rise grows an alternate subtree
    beside the node from one empty leaf; the flag's fall drops it. Each
    alternate races the read from below on rows where
    ``|y - pred_alt| != |y - pred_below|`` by more than the rounding of the
    two predictions, via the exact McNemar sign test
    (``switch_significance``, default ``0.05``) using Kish effective sizes,
    swapping in or pruning without waiting for a fixed row count. Along a
    row's path bottom-up, any leading alternate controls the emitted
    prediction (and leaf interval when configured) before it is swapped in.
    Each comparison that can tie is read within its rounding, so multiplying
    every weight by one constant changes no decision here.
    Alternates per target hold at most
    ``alternate_share * (max_state_bytes / n_targets)`` bytes, drawing their
    active leaves' observers from the target's cap so total state stays within
    ``max_state_bytes``. Each node's watch adds ``73`` bytes, each live
    alternate ``36`` beside its nodes, and each target's counters ``24``.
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
        # Written always: a table without the key reads adaptive leaves, and
        # one saved before that default moved reads mean ones.
        "leaf_prediction": leaf_prediction,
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
        "alternate_share": alternate_share,
        "alternate_delta": alternate_delta,
        "switch_significance": switch_significance,
        "emit_n_replaced": True if emit_n_replaced else None,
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
