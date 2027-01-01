"""Online bagging and boosting builders, :func:`online_bagging_classifier`,
:func:`online_bagging_regressor` and :func:`online_boosting_classifier`, and
:func:`online_bagging` and :func:`online_boosting`, which wrap a finished
spec: a part of :mod:`rheon.spec`, split from ``_spec.py`` to keep it under
the repository's file-size cap. Import them from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack, cast

from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common, _decode
from rheon._spec_words import quoted

_WRAPPER_KEYS = frozenset(
    {"method", "n_models", "adwin_delta", "seed", "max_state_bytes", "emit_n_replaced"}
)

_SKIPPED_WHEN_ABSENT["online_bagging_classifier"] = _WRAPPER_KEYS | frozenset(
    {"leveraging_rule", "lambda_value", "calibration"}
)
_SKIPPED_WHEN_ABSENT["online_bagging_regressor"] = _WRAPPER_KEYS | frozenset(
    {"leveraging_rule", "lambda_value", "aggregation"}
)
_SKIPPED_WHEN_ABSENT["online_boosting_classifier"] = _WRAPPER_KEYS | frozenset(
    {"error_bound", "calibration"}
)


def _base_table(who: str, base: dict[str, Any]) -> dict[str, Any]:
    """``base`` as a model table: a dict with a ``type``. A whole spec, which
    has a ``model``, is refused: its columns and stream settings would be
    written twice. The word ``"inf"`` where a number belongs is that number,
    as a loaded bank reports it."""
    if not isinstance(base, dict):
        msg = (
            f"{who}: base must be a model table, a dict with a type, but it is "
            f"{type(base).__name__}. Pass a dict such as "
            '{"type": "hoeffding_tree_classifier"}.'
        )
        raise TypeError(msg)
    if "model" in base:
        msg = (
            f"{who}: base is a whole spec, whose columns and stream settings the wrapper "
            'writes itself. Pass its model table, base=spec["model"], or wrap the spec with '
            "rheon.spec.online_bagging(spec) or rheon.spec.online_boosting(spec)."
        )
        raise ValueError(msg)
    return cast("dict[str, Any]", _decode(base))


def _wrapper_keys(
    *,
    method: str,
    n_models: int,
    adwin_delta: float,
    seed: int,
    emit_n_replaced: bool,
) -> dict[str, Any]:
    """The keys every wrapper shares, each left out at its default."""
    return {
        "method": None if method == "oza" else method,
        "n_models": None if n_models == 10 else n_models,
        "adwin_delta": None if adwin_delta == 0.002 else adwin_delta,
        "seed": None if seed == 0 else seed,
        "emit_n_replaced": True if emit_n_replaced else None,
    }


@_checked
def online_bagging_classifier(
    name: str,
    *,
    features: list[str],
    label: str,
    classes: list[str],
    base: dict[str, Any],
    method: Literal["oza", "adwin", "leveraging"] = "oza",
    leveraging_rule: Literal["bag", "me", "half", "wt", "subag"] | None = None,
    n_models: int = 10,
    lambda_value: float | None = None,
    adwin_delta: float = 0.002,
    seed: int = 0,
    calibration: bool = True,
    emit_n_replaced: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Online bagging of a base classifier: each member learns a ``Poisson`` resample of the rows.

    Use it to make a single classifier steadier, or to follow a stream whose
    class boundaries move: each of ``n_models`` copies of the base learns
    each row a ``Poisson`` number of times, so the members differ as
    bootstrap resamples do, and the emitted probabilities are their mean,
    calibrated. Under ``method="adwin"`` or ``"leveraging"`` each member
    watches its own error, and the worst is replaced by a fresh copy of the
    base when one confirms a rise. Use :func:`arf_classifier` for a forest
    whose trees also split on random feature subsets, and
    :func:`online_boosting_classifier` to fit each member to the rows the
    members before it missed. :func:`online_bagging` builds the same spec
    from a base's finished spec.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``half_life`` and ``min_weight`` live in :mod:`rheon.spec`, and are the
    members' as well as the wrapper's: the members are the spec with its
    model replaced by ``base``. ``label`` takes the place of ``targets``.
    Zero-weight rows and null labels emit predictions without modifying the
    members, their detectors or their draws.

    ``features``
        One or more numeric feature columns.
    ``label``
        Column holding each row's class, read as text.
    ``classes``
        At least two unique, non-empty class names in the order ``p_<class>``
        fields are written, handed to the base.
    ``base``
        The base model's table, as a spec's ``model`` would be for the base
        alone: ``{"type": "hoeffding_tree_classifier", "grace_period":
        50.0}``. Its ``type`` is ``ew_class``, ``hoeffding_tree_classifier``,
        ``hat_classifier``, ``sgt_classifier``, or on two classes ``sgd`` or
        ``ftrl`` under ``"loss": "logistic"`` or ``glm`` under ``"family":
        "binomial"``. It sets no ``classes``, ``max_state_bytes`` or
        ``window_size``; what else a ``glm`` base leaves out is under Notes.
    ``method``
        ``"oza"`` (default, Oza and Russell's bagging, no detectors),
        ``"adwin"`` (a drift detector on each member) or ``"leveraging"``
        (Bifet's leveraging bagging: detectors and a heavier resample).
    ``leveraging_rule``
        Under ``"leveraging"``: ``"bag"`` (default, ``Poisson(lambda_value)``
        weights), ``"me"`` (weight 1 where the member errs, else its error
        odds), ``"half"`` (each row to half the members), ``"wt"`` (``1 +
        Poisson(1)``) or ``"subag"`` (``Poisson(1) > 0``).
    ``n_models``
        Members, integer from ``1`` to ``256``. Default ``10``.
    ``lambda_value``
        Mean of the ``Poisson`` draw that weighs each row for each member,
        finite, above ``0`` and at most ``10000``. Default ``1.0``, and
        ``6.0`` under ``"leveraging"``.
    ``adwin_delta``
        Confidence of each member's drift detector in ``(0, 1)``, under
        ``"adwin"`` and ``"leveraging"``. Default ``0.002``.
    ``seed``
        Non-negative integer seed of the draws, keyed by seed, spec name and
        group. Default ``0``.
    ``calibration``
        Whether the pooled probabilities are calibrated before they are
        emitted. Default ``True``.
    ``max_state_bytes``
        Maximum packed state bytes per group, split equally among the
        members after the wrapper's own. Default ``262144`` (256 KiB).
    ``emit_n_replaced``
        Whether to add ``n_replaced``: the members replaced on a drift
        before the row. Default ``False``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, all read before learning. See
    `docs/OUTPUTS.md#online_bagging_classifier
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#online_bagging_classifier>`_
    for types and full null rules:

    ``class``
        Predicted class with the largest pooled probability (earliest in
        ``classes`` on a tie), an ``Enum`` of ``classes``. Null before
        ``min_weight`` or before any member reads.
    ``p_<class>``
        Calibrated pooled probability for each class in ``classes`` order.
    ``n_replaced``
        Present when ``emit_n_replaced=True`` (``Int64``): the members
        replaced on a drift before the row. Never null.
    ``weight_sum``
        The stream's weight before this row, decayed as the base's is: what
        the base alone would report, whatever the members' draws.
    ``settled_frac``
        How far the decay had come toward its steady state, or null where
        nothing decays.
    ``withheld_reason``
        Reason predictions were withheld, or null when emitted.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` (pass ``label`` instead), a ``base`` that is not a
        dict, or invalid shared parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For a ``base`` that is a whole spec, of a kind the wrapper does not
        hold, or that sets a key a member cannot hold (``base`` above, and
        Notes); and for out-of-range settings.

    .. rubric:: Update equation

    Each member ``i`` is a copy of the base. For row ``x`` of weight ``w``,
    class ``c`` and clock step ``d``, after the row's prediction:

    .. code-block:: text

        W       <- f(d) W + w                   f the base's decay factor
        e_i     = 1 if member i's pre-row class differs from c else 0
        D_i.add(e_i)    a rise in mean(e) at adwin_delta: member i <- a copy of the base
        k_i     ~ Poisson(lambda_value)          ("bag"; the other rules above)
        member i <- learn (x, c) at weight w, k_i times

    A prediction is ``p(c) = mean_i p_i(c)`` over the members that read,
    calibrated by a Bayes mixture over a grid of power-and-ceiling maps
    (``q_k`` proportional to ``p_k^b``, with a floor ``g / K``). ``W`` is
    ``weight_sum``.

    .. rubric:: Examples

    Bag a tree under ADWIN on a boundary that turns over halfway, and print
    the tail accuracy beside one tree's:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        n = 6_000
        x = rng.uniform(-1.0, 1.0, (n, 4))
        flip = np.arange(n) >= n // 2
        lab = np.where((x[:, 0] + x[:, 1] > 0) ^ flip, "pos", "neg")
        frame = pl.DataFrame({f"x{j}": x[:, j] for j in range(4)} | {"lab": lab})

        kw = dict(features=["x0", "x1", "x2", "x3"], label="lab", classes=["neg", "pos"])
        tree = rp.spec.hoeffding_tree_classifier("tree", **kw)
        bag = rp.spec.online_bagging_classifier(
            "bag", base={"type": "hoeffding_tree_classifier"}, method="adwin", **kw
        )
        out = rp.fit_predict(frame, [tree, bag])
        for name in ("tree", "bag"):
            got = out[name].struct.field("class").tail(1_000).cast(pl.String)
            print(f"{name}: tail accuracy {(got == frame['lab'].tail(1_000)).mean():.2f}")

    .. code-block:: text

        tree: tail accuracy 0.97
        bag: tail accuracy 0.98

    .. rubric:: See also

    - :func:`online_bagging`, the same spec from a base's finished spec.
    - :func:`online_boosting_classifier`, members fitted to the rows the
      members before them missed.
    - :func:`arf_classifier`, a forest that also draws feature subsets.

    .. rubric:: Notes

    **Bases that draw.** ``hat_classifier`` weights each row at its leaf by
    a draw of its own unless ``bootstrap_sampling`` is off. Every member
    starts as a copy of the base, so each draws from a separate stream, and
    a member's replacement takes a stream none has used: no two members
    share a draw, nor does a member share one with the wrapper. The base's
    ``seed`` is the wrapper's unless its table sets one.

    **Bases that refit their first rows.** A ``glm`` base holds its first
    rows until its refit runs, and a wrapper holds those rows inside each
    member's share of ``max_state_bytes``, where the model alone takes the
    whole cap: a smaller room, whose refit reads fewer rows. The table so
    sets no ``refit_budget``, no ``refit_span``, whose rows the clock
    counts, and no ``offset``, ``exposure`` or ``emit_se_eta``, columns a
    member is not handed or does not emit. A ``refit_rows`` whose rows do
    not fit a member's share is refused with the bytes the members need.

    **State size and cost.** The wrapper holds ``64`` bytes, the base once as
    the copy a replacement starts from, ``8`` bytes per member beside each
    member's own state (plus ``1,040`` bytes per detector when enabled), and
    ``864`` bytes for probability calibration (set ``calibration=False`` to
    skip calibration overhead when raw mean probabilities suffice). Remaining
    ``max_state_bytes`` are split equally among members.
    """
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: online_bagging_classifier() takes no targets, since label "
            "names the column of its classes. Pass that column as label, and leave out targets."
        )
        raise TypeError(msg)
    model: dict[str, Any] = {
        "type": "online_bagging_classifier",
        "classes": classes,
        "base": _base_table(f"spec {quoted(name)}", base),
        "leveraging_rule": leveraging_rule,
        "lambda_value": lambda_value,
        "calibration": None if calibration else False,
        **_wrapper_keys(
            method=method,
            n_models=n_models,
            adwin_delta=adwin_delta,
            seed=seed,
            emit_n_replaced=emit_n_replaced,
        ),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=[label], features=list(features), **common)


@_checked
def online_bagging_regressor(
    name: str,
    *,
    features: list[str],
    targets: TargetList,
    base: dict[str, Any],
    method: Literal["oza", "adwin", "leveraging"] = "oza",
    leveraging_rule: Literal["bag", "half", "wt", "subag"] | None = None,
    n_models: int = 10,
    lambda_value: float | None = None,
    aggregation: Literal["mean", "median"] = "mean",
    adwin_delta: float = 0.002,
    seed: int = 0,
    emit_n_replaced: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Online bagging of a regression model: each member learns a ``Poisson`` resample of the rows.

    Use it to make a single regression model steadier, or to follow a stream whose
    relation moves: each of ``n_models`` copies of the base learns each row
    a ``Poisson`` number of times, so the members differ as bootstrap
    resamples do, and the emitted predictions are their mean (or median).
    Under ``method="adwin"`` or ``"leveraging"`` each member watches its own
    absolute error, and the worst is replaced by a fresh copy of the base
    when one confirms a rise. Use :func:`arf_regressor` for a forest whose
    trees also split on random feature subsets. :func:`online_bagging`
    builds the same spec from a base's finished spec.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``half_life`` and ``min_weight`` live in :mod:`rheon.spec`, and are the
    members' as well as the wrapper's: the members are the spec with its
    model replaced by ``base``. Zero-weight rows and rows with no target
    emit predictions without modifying the members, their detectors or
    their draws.

    ``features``
        One or more numeric feature columns.
    ``targets``
        One or more numeric target columns, each predicted by every member.
    ``base``
        The base model's table, as a spec's ``model`` would be for the base
        alone: ``{"type": "ewridge"}``. Its ``type`` is ``ewridge``, ``rls``,
        ``lasso``, ``ftrl`` or ``sgd`` under a loss other than
        ``"logistic"``, ``glm`` under a family other than ``"binomial"``,
        ``pa``, ``huber``, ``quantile``, ``expectile``, ``isotonic``,
        ``krls``, ``amrules``, ``hoeffding_tree_regressor``,
        ``hat_regressor`` or ``sgt_regressor``. It sets no
        ``max_state_bytes`` or ``window_size``; what else some kinds leave
        out is under Notes. Each member gives one prediction a target, so
        an ``ewridge`` base takes one ``ridge`` and at most one feature set,
        a ``lasso`` base one of ``penalties``, and a ``huber`` base at most
        one feature set.
        A key it leaves out takes the base's own default:
        a tree without ``leaf_prediction`` grows adaptive leaves, whose
        linear models normalize steps and ridge penalties by each leaf's
        running mean single-row weight.
    ``method``
        ``"oza"`` (default, Oza and Russell's bagging, no detectors),
        ``"adwin"`` (a drift detector on each member) or ``"leveraging"``
        (detectors and a heavier resample).
    ``leveraging_rule``
        Under ``"leveraging"``: ``"bag"`` (default, ``Poisson(lambda_value)``
        weights), ``"half"`` (each row to half the members), ``"wt"`` (``1 +
        Poisson(1)``) or ``"subag"`` (``Poisson(1) > 0``).
    ``n_models``
        Members, integer from ``1`` to ``256``. Default ``10``.
    ``lambda_value``
        Mean of the ``Poisson`` draw that weighs each row for each member,
        finite, above ``0`` and at most ``10000``. Default ``1.0``, and
        ``6.0`` under ``"leveraging"``.
    ``aggregation``
        ``"mean"`` (default) or ``"median"`` of the members' predictions.
        Over ``quantile`` and ``expectile`` bases that is the mean (or
        median) of the members' own levels, each at the base's ``quantile``
        or ``expectile``, and not a level of the members' pooled
        distribution.
    ``adwin_delta``
        Confidence of each member's drift detector in ``(0, 1)``, under
        ``"adwin"`` and ``"leveraging"``. Default ``0.002``.
    ``seed``
        Non-negative integer seed of the draws, keyed by seed, spec name and
        group. Default ``0``.
    ``max_state_bytes``
        Maximum packed state bytes per group, split equally among the
        members after the wrapper's own. Default ``262144`` (256 KiB).
    ``emit_n_replaced``
        Whether to add ``n_replaced``: the members replaced on a drift
        before the row. Default ``False``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, all read before learning. See
    `docs/OUTPUTS.md#online_bagging_regressor
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#online_bagging_regressor>`_
    for types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: the members' pooled prediction and ``y - pred_<t>`` when
        the target is present. Null before ``min_weight`` or before any
        member reads.
    ``n_replaced``
        Present when ``emit_n_replaced=True`` (``Int64``): the members
        replaced on a drift before the row. Never null.
    ``weight_sum``
        The stream's weight before this row, decayed as the base's is: what
        the base alone would report, whatever the members' draws.
    ``settled_frac``
        How far the decay had come toward its steady state, or null where
        nothing decays.
    ``withheld_reason``
        Reason predictions were withheld, or null when emitted.

    .. rubric:: Raises

    ``TypeError``
        For a ``base`` that is not a dict, or invalid shared parameter types
        (:mod:`rheon.spec`).
    ``ValueError``
        For a ``base`` that is a whole spec, of a kind the wrapper does not
        hold, or that sets a key a member cannot hold (``base`` above, and
        Notes); and for out-of-range settings.

    .. rubric:: Update equation

    Each member ``i`` is a copy of the base. For row ``x`` of weight ``w``,
    targets ``y`` and clock step ``d``, after the row's prediction:

    .. code-block:: text

        W       <- f(d) W + w                   f the base's decay factor
        e_i     = mean over targets of |y_t - member i's pre-row pred_t|
        D_i.add(e_i)    a rise in mean(e) at adwin_delta: member i <- a copy of the base
        k_i     ~ Poisson(lambda_value)          ("bag"; the other rules above)
        member i <- learn (x, y) at weight w, k_i times

    A prediction is the mean (or median) over the members that read. ``W``
    is ``weight_sum``.

    .. rubric:: Examples

    Bag the same tree under ADWIN on a relationship whose sign flips
    halfway, and print the tail MAE beside the one tree's:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(5)
        n = 6_000
        x0, x1 = rng.uniform(-2.0, 2.0, (2, n))
        sign = np.where(np.arange(n) < n // 2, 1.0, -1.0)
        y = sign * np.where(x0 > 0.0, 2.0 + x1, -1.0 - x1) + 0.1 * rng.standard_normal(n)
        frame = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

        kw = dict(targets=["y"], features=["x0", "x1"])
        tree = rp.spec.hoeffding_tree_regressor("tree", **kw)
        bag = rp.spec.online_bagging_regressor("bag", base=tree["model"], method="adwin", **kw)
        out = rp.fit_predict(frame, [tree, bag])
        for name in ("tree", "bag"):
            mae = out[name].struct.field("resid_y").tail(1_000).abs().mean()
            print(f"{name}: tail MAE {mae:.3f}")

    .. code-block:: text

        tree: tail MAE 0.282
        bag: tail MAE 0.151

    .. rubric:: See also

    - :func:`online_bagging`, the same spec from a base's finished spec.
    - :func:`arf_regressor`, a forest that also draws feature subsets.

    .. rubric:: Notes

    **Bases that draw.** ``hat_regressor`` weights each row at its leaf by
    a draw of its own unless ``bootstrap_sampling`` is off. Every member
    starts as a copy of the base, so each draws from a separate stream, and
    a member's replacement takes a stream none has used: no two members
    share a draw, nor does a member share one with the wrapper. The base's
    ``seed`` is the wrapper's unless its table sets one.

    **Bases that refit their first rows.** ``glm``, ``huber``, ``quantile``,
    ``expectile`` and ``sgd`` under ``loss="huber"`` hold their first rows
    until a refit runs, and a wrapper holds those rows inside each member's
    share of ``max_state_bytes``, where the model alone takes the whole cap:
    a smaller room, whose refit reads fewer rows. ``quantile``'s 500 rows
    are cut to what the share holds, and its refit is off where that is
    under three rows a coefficient. Raise ``max_state_bytes`` for longer
    refits. A row count the table sets is refused, with the bytes the
    members need, where it does not fit. The table sets no ``refit_budget``
    and no ``refit_span`` (``huber_refit_span``, ``quantile_refit_span``),
    whose rows the clock counts; ``glm`` sets no ``offset``, ``exposure`` or
    ``emit_se_eta`` and ``huber`` no ``emit_huber_scale``, columns a member
    is not handed or does not emit.

    **A krls base** keeps the most atoms its members' shares hold, up to the
    ``100`` of :func:`krls` alone, unless the table sets ``max_atoms``. On
    ``k`` features and ``T`` targets a member keeps the largest ``m`` with

    .. code-block:: text

        9/8 (1024 + 8 (m^2 + m (k + 2T + 3) + 4T) + s) <= share
        s      = 128 + 32 k, or 0 where the table sets gamma
        share  = (max_state_bytes - 64 - the base's own bytes) / n_models
                 - 8 - 1040 under a detector

    which is 49 atoms for ten members of two features under the default
    ``max_state_bytes``, and ``100`` under 1 MiB. The count is fixed when the
    bank is built and saved with it; inspect :func:`krls` with
    ``emit_n_atoms=True`` to see how many atoms a stream needs, and raise
    ``max_state_bytes`` if members saturate early. An explicit ``max_atoms`` in
    the table is never reduced: if it exceeds a member's share, the bank
    refuses it and reports both the needed bytes and the fitting count. Before
    its first atom a member also estimates kernel width (~5 KB per feature), so
    wide feature sets need a larger ``max_state_bytes`` or an explicit
    ``gamma``.

    **An isotonic base** keeps one point a distinct ``x``, so the rows size
    it. A member past its share would learn nothing more, so the bank
    refuses the run there, as it does for ``isotonic`` alone at its cap:
    round the feature, or raise ``max_state_bytes``. Under
    ``out_of_bounds="nan"`` a member gives no prediction outside the ``x``
    it drew, and the mean is over the members that do. ``isotonic``,
    ``expectile`` and ``krls`` bases set no ``window_rows``: each member's
    window would hold the last rows it drew, a different set for each, and
    ``weight_sum`` could be the weight of none of them.

    **State size.** The wrapper holds ``64`` bytes, the base once as the
    copy a replacement starts from, and per member ``8`` bytes beside the
    member's own and, under a detector, its detector's. The rest of
    ``max_state_bytes`` is split equally among the members.
    """
    model: dict[str, Any] = {
        "type": "online_bagging_regressor",
        "base": _base_table(f"spec {quoted(name)}", base),
        "leveraging_rule": leveraging_rule,
        "lambda_value": lambda_value,
        "aggregation": None if aggregation == "mean" else aggregation,
        **_wrapper_keys(
            method=method,
            n_models=n_models,
            adwin_delta=adwin_delta,
            seed=seed,
            emit_n_replaced=emit_n_replaced,
        ),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)


@_checked
def online_boosting_classifier(
    name: str,
    *,
    features: list[str],
    label: str,
    classes: list[str],
    base: dict[str, Any],
    method: Literal["oza", "adwin", "bole"] = "oza",
    n_models: int = 10,
    error_bound: float = 0.5,
    adwin_delta: float = 0.002,
    seed: int = 0,
    calibration: bool = True,
    emit_n_replaced: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Online boosting of a base classifier: each member learns the rows those before it missed.

    Use it to lift a weak classifier: member ``i`` learns each row a
    ``Poisson(lambda)`` number of times, where ``lambda`` grows on the rows
    the members before it misclassified and shrinks on the rows they got
    right, and each member's vote is weighted by the log odds of its
    accuracy. Under ``method="adwin"`` each member watches its own error,
    and the worst is replaced by a fresh copy of the base when one confirms
    a rise; ``"bole"`` (boosting-like online learning) orders the members by
    accuracy and bounds each one's error. Use
    :func:`online_bagging_classifier` for members that learn independent
    resamples. :func:`online_boosting` builds the same spec from a base's
    finished spec.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``half_life`` and ``min_weight`` live in :mod:`rheon.spec`, and are the
    members' as well as the wrapper's: the members are the spec with its
    model replaced by ``base``. ``label`` takes the place of ``targets``.
    Zero-weight rows and null labels emit predictions without modifying the
    members, their detectors or their draws.

    ``features``
        One or more numeric feature columns.
    ``label``
        Column holding each row's class, read as text.
    ``classes``
        At least two unique, non-empty class names in the order ``p_<class>``
        fields are written, handed to the base.
    ``base``
        The base model's table, as for :func:`online_bagging_classifier`.
    ``method``
        ``"oza"`` (default, Oza and Russell's boosting), ``"adwin"`` (a drift
        detector on each member) or ``"bole"`` (members visited in order of
        accuracy, each vote bounded by ``error_bound``).
    ``n_models``
        Members, integer from ``1`` to ``256``. Default ``10``.
    ``error_bound``
        The weighted error at or above which a member's vote is ``0``, above
        ``0`` and at most ``1 - 1 / len(classes)``. Default ``0.5``.
    ``adwin_delta``
        Confidence of each member's drift detector in ``(0, 1)``, or ``0``
        for none under ``"bole"``. Default ``0.002``.
    ``seed``
        Non-negative integer seed of the draws, keyed by seed, spec name and
        group. Default ``0``.
    ``calibration``
        Whether the pooled probabilities are calibrated before they are
        emitted. Default ``True``.
    ``max_state_bytes``
        Maximum packed state bytes per group, split equally among the
        members after the wrapper's own. Default ``262144`` (256 KiB).
    ``emit_n_replaced``
        Whether to add ``n_replaced``: the members replaced on a drift
        before the row. Default ``False``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, all read before learning. See
    `docs/OUTPUTS.md#online_boosting_classifier
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#online_boosting_classifier>`_
    for types and full null rules:

    ``class``
        Predicted class with the largest pooled probability (earliest in
        ``classes`` on a tie), an ``Enum`` of ``classes``. Null before
        ``min_weight`` or before any member reads.
    ``p_<class>``
        Calibrated pooled probability for each class in ``classes`` order.
    ``n_replaced``
        Present when ``emit_n_replaced=True`` (``Int64``): the members
        replaced on a drift before the row. Never null.
    ``weight_sum``
        The stream's weight before this row, decayed as the base's is: what
        the base alone would report, whatever the members' draws.
    ``settled_frac``
        How far the decay had come toward its steady state, or null where
        nothing decays.
    ``withheld_reason``
        Reason predictions were withheld, or null when emitted.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` (pass ``label`` instead), a ``base`` that is not a
        dict, or invalid shared parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For a ``base`` that is a whole spec, of a kind the wrapper does not
        hold, or that sets a key a member cannot hold
        (:func:`online_bagging_classifier`); and for out-of-range settings.

    .. rubric:: Update equation

    Each member ``i`` is a copy of the base. For row ``x`` of weight ``w``,
    class ``c`` and clock step ``d``, after the row's prediction, with
    ``lambda = 1``:

    .. code-block:: text

        W, C_i, E_i <- f(d) W, f(d) C_i, f(d) E_i     f the base's decay factor
        W       <- W + w
        k_i     ~ Poisson(lambda)
        member i <- learn (x, c) at weight w, k_i times
        right:  C_i += lambda w,  lambda <- lambda (C_i + E_i) / (2 C_i)
        wrong:  E_i += lambda w,  lambda <- lambda (C_i + E_i) / (2 E_i)

    Right or wrong is member ``i``'s class after it learns the row. Member
    ``i`` votes with ``log((1 - e_i) / e_i) + log(K - 1)`` for ``K``
    classes, ``e_i = E_i / (C_i + E_i)``, and not at all at ``e_i >=
    error_bound``; a prediction is the vote-weighted mean of the members'
    probabilities, calibrated as :func:`online_bagging_classifier`'s is.
    ``W`` is ``weight_sum``.

    .. rubric:: Examples

    Boost a tree on a curved boundary, and print the tail accuracy beside
    one tree's:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(11)
        n = 6_000
        x = rng.uniform(-1.0, 1.0, (n, 2))
        lab = np.where(np.sin(3.0 * x[:, 0]) > x[:, 1], "up", "down")
        frame = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "lab": lab})

        kw = dict(features=["x0", "x1"], label="lab", classes=["down", "up"])
        tree = rp.spec.hoeffding_tree_classifier("tree", **kw)
        boost = rp.spec.online_boosting_classifier(
            "boost", base={"type": "hoeffding_tree_classifier"}, **kw
        )
        out = rp.fit_predict(frame, [tree, boost])
        for name in ("tree", "boost"):
            got = out[name].struct.field("class").tail(1_000).cast(pl.String)
            print(f"{name}: tail accuracy {(got == frame['lab'].tail(1_000)).mean():.2f}")

    .. code-block:: text

        tree: tail accuracy 0.94
        boost: tail accuracy 0.97

    .. rubric:: See also

    - :func:`online_boosting`, the same spec from a base's finished spec.
    - :func:`online_bagging_classifier`, members that learn independent
      resamples.

    .. rubric:: Notes

    **Bases that draw.** ``hat_classifier`` weights each row at its leaf by
    a draw of its own unless ``bootstrap_sampling`` is off. Every member
    starts as a copy of the base, so each draws from a separate stream, and
    a member's replacement takes a stream none has used: no two members
    share a draw, nor does a member share one with the wrapper. The base's
    ``seed`` is the wrapper's unless its table sets one.

    **State size and cost.** The wrapper holds ``64`` bytes, the base once as
    the copy a replacement starts from, ``32`` bytes per member beside each
    member's own state and optional detector, and ``864`` bytes for probability
    calibration (set ``calibration=False`` to skip calibration). Remaining
    ``max_state_bytes`` are split equally among members.
    """
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: online_boosting_classifier() takes no targets, since label "
            "names the column of its classes. Pass that column as label, and leave out targets."
        )
        raise TypeError(msg)
    model: dict[str, Any] = {
        "type": "online_boosting_classifier",
        "classes": classes,
        "base": _base_table(f"spec {quoted(name)}", base),
        "error_bound": None if error_bound == 0.5 else error_bound,
        "calibration": None if calibration else False,
        **_wrapper_keys(
            method=method,
            n_models=n_models,
            adwin_delta=adwin_delta,
            seed=seed,
            emit_n_replaced=emit_n_replaced,
        ),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=[label], features=list(features), **common)


def _unwrapped(
    fn: str, spec: dict[str, Any]
) -> tuple[str, dict[str, Any], list[str] | None, int | None]:
    """A finished spec's name, its model table without ``classes`` and
    ``max_state_bytes``, its classes (``None`` for a regression model) and its
    byte cap (``None`` where it sets none), both of which are a wrapper's."""
    if not isinstance(spec, dict) or not isinstance(spec.get("model"), dict):
        who = f"rheon.spec.{fn}"
        msg = (
            f"{who}: spec must be a spec a builder returned, a dict with a model, "
            f"but it is {type(spec).__name__}. Build the base's spec first, as "
            "rheon.spec.hoeffding_tree_classifier(...)."
        )
        raise TypeError(msg)
    model = dict(spec["model"])
    classes = model.pop("classes", None)
    cap = model.pop("max_state_bytes", None)
    return str(spec.get("name")), model, classes, cap


def online_bagging(
    spec: dict[str, Any],
    *,
    method: Literal["oza", "adwin", "leveraging"] = "oza",
    leveraging_rule: Literal["bag", "me", "half", "wt", "subag"] | None = None,
    n_models: int = 10,
    lambda_value: float | None = None,
    aggregation: Literal["mean", "median"] = "mean",
    adwin_delta: float = 0.002,
    seed: int = 0,
    max_state_bytes: int | None = None,
    calibration: bool = True,
    emit_n_replaced: bool = False,
) -> dict[str, Any]:
    """The spec of online bagging over a finished spec's model.

    Use it to bag a model you have already specified: the spec's name,
    columns, clock, weight, decay and ``min_weight`` are kept, its model
    becomes the base of :func:`online_bagging_classifier` (where the model
    lists ``classes``) or :func:`online_bagging_regressor`, and its
    ``classes`` and ``max_state_bytes`` move to the wrapper. The keyword
    arguments are the wrapper's, as those builders document them;
    ``aggregation`` is a regression model's and ``calibration`` a classifier's.

    .. rubric:: Parameters

    ``spec``
        A spec a builder of :mod:`rheon.spec` returned. Its model becomes the
        base; its other keys stay the wrapper's.
    the keyword arguments
        The wrapper's settings, as :func:`online_bagging_classifier` and
        :func:`online_bagging_regressor` document them.

    .. rubric:: Returns

    The wrapper's spec dict, under the spec's name.

    .. rubric:: Raises

    ``TypeError``
        For a ``spec`` that is not a dict with a ``model``.
    ``ValueError``
        For a regression model's ``calibration`` or a classifier's
        ``aggregation``. The spec's checks (the base's kind and settings,
        the wrapper's settings) run where every spec is checked.

    .. rubric:: Examples

    Bag a tree's finished spec under ADWIN, and print the wrapper's kind, its
    base's, its method and its members:

    .. code-block:: python

        tree = rp.spec.hoeffding_tree_classifier(
            "tree", features=["x0", "x1"], label="lab", classes=["down", "up"],
            grace_period=50.0,
        )
        bag = rp.spec.online_bagging(tree, method="adwin", n_models=5)
        m = bag["model"]
        print(bag["name"], m["type"], m["base"]["type"], m["method"], m["n_models"])

    .. code-block:: text

        tree online_bagging_classifier hoeffding_tree_classifier adwin 5

    .. rubric:: See also

    - :func:`online_bagging_classifier`, :func:`online_bagging_regressor`,
      the wrappers it builds.
    - :func:`online_boosting`, the boosting counterpart.
    """
    name, base, classes, cap = _unwrapped("online_bagging", spec)
    who = f"spec {quoted(name)}"
    if classes is None and not calibration:
        msg = (
            f"{who}: calibration is a classifier's setting, and the spec's model is a "
            "regression model. Leave calibration out."
        )
        raise ValueError(msg)
    if classes is not None and aggregation != "mean":
        msg = (
            f"{who}: aggregation is a regression model's setting, and the spec's model classifies. "
            "Leave aggregation out."
        )
        raise ValueError(msg)
    model: dict[str, Any] = {
        "type": "online_bagging_classifier" if classes is not None else "online_bagging_regressor",
        "classes": classes,
        "base": base,
        "leveraging_rule": leveraging_rule,
        "lambda_value": lambda_value,
        "aggregation": None if aggregation == "mean" else aggregation,
        "calibration": None if calibration else False,
        "max_state_bytes": max_state_bytes if max_state_bytes is not None else cap,
        **_wrapper_keys(
            method=method,
            n_models=n_models,
            adwin_delta=adwin_delta,
            seed=seed,
            emit_n_replaced=emit_n_replaced,
        ),
    }
    return {**spec, "model": {k: v for k, v in model.items() if v is not None}}


def online_boosting(
    spec: dict[str, Any],
    *,
    method: Literal["oza", "adwin", "bole"] = "oza",
    n_models: int = 10,
    error_bound: float = 0.5,
    adwin_delta: float = 0.002,
    seed: int = 0,
    max_state_bytes: int | None = None,
    calibration: bool = True,
    emit_n_replaced: bool = False,
) -> dict[str, Any]:
    """The spec of online boosting over a finished classifier spec's model.

    Use it to boost a classifier you have already specified: the spec's
    name, columns, clock, weight, decay and ``min_weight`` are kept, its
    model becomes the base of :func:`online_boosting_classifier`, and its
    ``classes`` and ``max_state_bytes`` move to the wrapper. The keyword
    arguments are the wrapper's, as that builder documents them.

    .. rubric:: Parameters

    ``spec``
        A spec a builder of :mod:`rheon.spec` returned. Its model becomes the
        base; its other keys stay the wrapper's.
    the keyword arguments
        The wrapper's settings, as :func:`online_boosting_classifier` documents them.

    .. rubric:: Returns

    The wrapper's spec dict, under the spec's name.

    .. rubric:: Raises

    ``TypeError``
        For a ``spec`` that is not a dict with a ``model``.
    ``ValueError``
        For a spec whose model lists no ``classes``. The spec's checks (the
        base's kind and settings, the wrapper's settings) run where every
        spec is checked.

    .. rubric:: Examples

    Boost a decaying Gaussian classifier's finished spec, and print the
    wrapper's kind, its base's and the ``half_life`` the base kept:

    .. code-block:: python

        gauss = rp.spec.ew_class(
            "gauss", features=["x0", "x1"], label="lab", classes=["down", "up"],
            precision_prior=1e-3, half_life=500.0,
        )
        boost = rp.spec.online_boosting(gauss, n_models=5)
        model = boost["model"]
        print(boost["name"], model["type"], model["base"]["type"], boost["half_life"])

    .. code-block:: text

        gauss online_boosting_classifier ew_class 500.0

    .. rubric:: See also

    - :func:`online_boosting_classifier`, the wrapper it builds.
    - :func:`online_bagging`, the bagging counterpart.
    """
    name, base, classes, cap = _unwrapped("online_boosting", spec)
    if classes is None:
        msg = (
            f"spec {quoted(name)}: online_boosting() boosts a classifier, and the spec's model "
            f"{base.get('type')!r} lists no classes. Pass a classifier's spec, or bag a "
            "regression model with rheon.spec.online_bagging."
        )
        raise ValueError(msg)
    model: dict[str, Any] = {
        "type": "online_boosting_classifier",
        "classes": classes,
        "base": base,
        "error_bound": None if error_bound == 0.5 else error_bound,
        "calibration": None if calibration else False,
        "max_state_bytes": max_state_bytes if max_state_bytes is not None else cap,
        **_wrapper_keys(
            method=method,
            n_models=n_models,
            adwin_delta=adwin_delta,
            seed=seed,
            emit_n_replaced=emit_n_replaced,
        ),
    }
    return {**spec, "model": {k: v for k, v in model.items() if v is not None}}
