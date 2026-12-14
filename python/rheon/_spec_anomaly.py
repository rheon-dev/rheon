"""The streaming anomaly detector builders, :func:`half_space_trees` and
:func:`random_cut_forest`: a part of :mod:`rheon._spec` in a file of its own,
keeping that one under ``tests/test_repo_hygiene.py``'s 250 KB cap for a
source file. :mod:`rheon.spec` documents them with the rest.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _checked, _common, _mirror_target
from rheon._spec_words import _SKIPPED_WHEN_ABSENT, quoted


@_checked
def half_space_trees(
    name: str,
    *,
    features: list[str],
    n_trees: int = 10,
    height: int = 8,
    window_rows: int | None = None,
    window_size: float | Duration | None = None,
    limits: Mapping[str, Sequence[float] | Literal["learned"]] | Literal["learned"] | None = None,
    seed: int | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Streaming Half-Space Trees unsupervised anomaly detector.

    Use it for fast, constant-memory anomaly scoring over numeric streams
    where each row's score is read from the previous tumbling reference window
    before the row is recorded in the latest window. Feature bounds are
    learned from the withheld first window by default; use
    :func:`random_cut_forest` when feature ranges drift continuously after the
    first window or when multi-step shingled subsequences matter.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``gap_cap``, ``min_weight``, ``weight`` and ``group``, are in
    :mod:`rheon.spec`. This model takes ``features`` and no ``targets``;
    ``half_life`` and ``lam`` are refused because Half-Space Trees forgets by
    tumbling its reference and latest windows every ``window_rows`` learned
    rows, or every ``window_size`` of the clock. This model's own:

    ``features``
        Numeric feature columns scored on every row.
    ``n_trees``
        Number of random half-space trees in the ensemble. Default ``10``.
    ``height``
        Depth of every full binary tree, ``1`` or more. Default ``8``. Each
        level doubles a tree's nodes, so ``max_state_bytes`` bounds it.
    ``window_rows``
        Number of positive-weight rows in each tumbling window. After every
        ``window_rows`` learned rows, the latest-window mass profile becomes
        the reference profile and the latest profile resets to zero. Scores
        during the first window are withheld with ``below_warm_rows``.
        Default ``250`` where ``window_size`` is not given. Refused beside
        ``window_size``.
    ``window_size``
        The tumbling window on the clock in place of a row count: a number of
        the clock column's units (rows without a clock), or a duration such
        as ``"1h"`` on a temporal clock. The first window starts at the first
        learned row's stamp. A row stamped at least ``window_size`` past that
        start finds the window closed, exactly (a row exactly one window on
        has left it, the right edge every window here reads, decided on the
        exact stamps): the latest profile becomes the reference before the
        row is scored, the row is learned into the new latest profile, and
        its stamp starts the next window. A gap of several windows is one
        swap, so the reference then holds the last window that had rows. A
        row of weight 0 counts in no clock: it is scored against the profile
        its stamp finds and neither starts a window nor closes one. With no
        clock column each row is one unit, and ``window_size=n`` swaps on the
        same rows as ``window_rows=n``, scores to the bit. Adds no state
        beyond the window's start stamp. Refused beside ``window_rows``, or
        if not finite and above 0.
    ``limits``
        Optional mapping from feature column name to a ``(lo, hi)`` workspace
        interval with ``lo < hi`` or ``"learned"``, or the string ``"learned"``
        to learn every feature's bounds. Default ``None`` (identical to
        ``"learned"``): every omitted or ``"learned"`` feature
        learns robust weighted quantile bounds from the positive-weight rows
        of the withheld first window, centered at ``(q05 + q95) / 2`` with
        half-width ``1.7 * (q95 - q05)`` (falling back to the observed span or
        a scale-equivariant symmetric box when ``q95 == q05``), so the bulk
        support sits near the middle of the workspace while up to 5% gross
        early outliers cannot blow up the box. When the first window closes,
        trees are built on the unit hypercube ``[0, 1]^k`` and mapped linearly
        onto each feature's resolved bounds, giving per-feature shift and
        positive-scale equivariance, and the bounded first-window buffer is
        replayed into the reference profile and freed so scores begin from the
        second window onward. Passing explicit ``limits`` fixes domain bounds
        immediately with no first-window row buffer and preserves exact
        ``river.anomaly.HalfSpaceTrees`` parity at unit weights, at the trade
        of inverted or collapsed scores if a material share of feature values
        fall outside those bounds; when more than 10% of an explicit feature's
        first-window weight falls outside its configured ``limits``, a
        one-time :class:`~rheon.ReadinessWarning` is emitted reporting that
        share. Keys not present in ``features`` are refused.
    ``seed``
        Non-negative integer seed for the counter-based Philox4x64-10 draw
        stream that builds the trees. Default ``None``, which is 0, so a run draws
        the same trees every time.
    ``max_state_bytes``
        Maximum state bytes per group, a nominal count by formula (the
        saved file and the memory are larger), at most the bank's
        ``max_total_bytes``. Default 256 KB (``262_144``), every model's: the
        default forest of 10 trees of height 8 counts 81,785 bytes; a taller
        forest names its cap. Enforced eagerly from
        ``n_trees * (2 ** (height + 1) - 1)``.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields, read before the row is learned.
    `docs/OUTPUTS.md#half_space_trees
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#half_space_trees>`_
    gives each field's type and when it is null:

    ``score``
        Normalized anomaly score in ``[0, 1]`` where values near ``1`` denote
        sparse (anomalous) regions and values near ``0`` denote dense regions.
        Null during the first tumbling window (``below_warm_rows``) or below
        ``min_weight``.
    ``weight_sum``
        The accumulated weight before the row.
    ``settled_frac``
        Always null (Half-Space Trees forgets by tumbling windows, not decay).
    ``withheld_reason``
        Why the row's score was withheld (``below_warm_rows`` during the
        first window, ``below_min_weight`` below ``min_weight``), or null.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), ``TypeError`` for ``targets``,
    and ``ValueError`` naming the problem for:

    - ``half_life`` or ``lam`` given;
    - ``n_trees < 1``, ``height`` below 1 or past 58, ``window_rows < 1``, or
      ``window_size`` that is not finite and above 0;
    - ``window_rows`` and ``window_size`` together;
    - a ``limits`` key not in ``features``, an entry that is neither a pair
      ``(lo, hi)`` nor ``"learned"``, or bounds with ``lo >= hi`` or
      non-finite values;
    - a forest whose mass-profile state exceeds ``max_state_bytes``;
    - ``coef_every`` or any residual-based diagnostic switch.

    .. rubric:: The update

    Each tree partitions a random workspace box over ``limits`` into a full
    binary tree of depth ``height``. For each node ``v``, ``r[v]`` holds the
    reference-window mass and ``l[v]`` holds the latest-window mass. Before
    updating on row ``x`` (once the first window has tumbled), each tree
    starts at the root (depth ``0``) and sums ``r[v] * 2^depth(v)`` over every
    visited node along ``x``'s path, stopping after visiting the first node
    with ``r[v] < 0.1 * ref_mass`` or upon reaching depth ``height``:

    .. code-block:: text

        ref_mass   = r[tree 0, root]
        size_limit = 0.1 * ref_mass
        S_t(x)     = sum_{d=0}^{d_t(x)} r[t, node_d(t, x)] * 2^d
        score      = 1 - (sum_t S_t(x)) / (n_trees * ref_mass * (2^(height + 1) - 1))

    where ``d_t(x)`` is the stopping depth (the first visited node with
    ``r[v] < size_limit``, or ``height``). Then for every tree ``t``,
    ``l[v] += w`` along the root-to-leaf path of ``x``; every ``window_rows``
    positive-weight rows (or, under ``window_size``, when the row's stamp is
    at least ``window_size`` past the window's start, before the row is
    scored), ``r <- l`` and ``l <- 0``.

    .. rubric:: Example

    .. code-block:: python

        import polars as pl
        import rheon.polars as rp

        xs = [0.5] * 30 + [0.99]
        df = pl.DataFrame({"x0": xs})
        spec = rp.spec.half_space_trees(
            "hst", features=["x0"], n_trees=5, height=4, window_rows=20, seed=7
        )
        out = rp.ModelBank([spec]).fit_predict(df)
        scores = out["hst"].struct.field("score").to_list()
        print(scores[0], scores[-1] > scores[-2])

    .. code-block:: text

        None True

    .. rubric:: See also

    - :func:`random_cut_forest`, adaptive-range anomaly detection with
      optional shingling and no required feature bounds.
    - :func:`ew_cov`, Mahalanobis distance under exponentially weighted
      Gaussian moments.

    .. rubric:: Notes

    **Weight scale invariance.** Because ``size_limit`` and the normalization
    denominator both scale with the reference window's total mass, scaling
    every row's weight by a positive constant leaves ``score`` invariant, and
    at unit weights the score matches the standard mass-profile definition
    bit-for-bit.
    """
    targets = _mirror_target(name, "half_space_trees", features, common, "it scores")
    if limits is not None and limits != "learned":
        checked_limits: dict[str, list[float]] = {}
        for col, bounds in limits.items():
            if bounds == "learned":
                if col not in features:
                    raise ValueError(
                        f"spec {quoted(name)}: half_space_trees: limits names {quoted(col)}, "
                        f"which is not in features {features!r}. "
                        "Name only feature columns in limits."
                    )
                continue
            if len(bounds) != 2:
                raise ValueError(
                    f"spec {quoted(name)}: limits[{quoted(col)}] must hold two bounds (lo, hi), "
                    f"but it has {len(bounds)}. Pass a pair (lo, hi) for each bounded feature."
                )
            checked_limits[col] = [float(bounds[0]), float(bounds[1])]
        limits_out: dict[str, list[float]] | None = checked_limits or None
    else:
        limits_out = None
    model: dict[str, Any] = {
        "type": "half_space_trees",
        "n_trees": n_trees,
        "height": height,
        "window_rows": window_rows if window_rows is not None or window_size is not None else 250,
        "window_size": window_size,
        "limits": limits_out,
        "seed": seed,
    }
    skipped = _SKIPPED_WHEN_ABSENT["half_space_trees"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    return _common(name, model, targets=targets, features=features, **common)


@_checked
def random_cut_forest(
    name: str,
    *,
    features: list[str],
    n_trees: int = 40,
    tree_size: int = 256,
    shingle_size: int = 1,
    seed: int | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Streaming Robust Random Cut Forest unsupervised anomaly detector.

    Use it to score anomalies on numeric streams without pre-specifying
    feature bounds, with optional shingling over consecutive rows
    (``shingle_size > 1``) to detect temporal pattern shifts. Each tree holds
    a bounded FIFO window of ``tree_size`` points and scores each incoming
    point by its average collusive displacement (CoDisp) before inserting it.
    Use :func:`half_space_trees` when feature ranges are known and higher
    throughput or fractional row weights are needed.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``gap_cap``, ``min_weight``, ``weight``, ``session`` and ``group``, are
    in :mod:`rheon.spec`. This model takes ``features`` and no ``targets``;
    ``half_life`` and ``lam`` are refused because each tree forgets by
    evicting its oldest point once it holds ``tree_size`` points. When a
    ``weight`` column is given, usable weights must be ``0`` (score-only) or
    ``1`` (insert). This model's own:

    ``features``
        Numeric feature columns scored on every row.
    ``n_trees``
        Number of random cut trees in the forest. Default ``40``.
    ``tree_size``
        Maximum number of points held in each tree's FIFO ring (at least 2).
        Default ``256``. Every tree holds the same last ``tree_size`` rows, a
        sliding window, its cuts alone differing; the paper's forest gives
        each tree its own reservoir sample, a longer memory.
    ``shingle_size``
        Number of consecutive learned rows concatenated into each point
        (at least 1). Default ``1`` (no shingling). When ``shingle_size > 1``,
        a session change or a clock gap past ``gap_cap`` clears the shingle
        buffer and scores are withheld with ``below_warm_rows`` until
        ``shingle_size`` consecutive rows are present.
    ``seed``
        Non-negative integer seed for the counter-based Philox4x64-10 draw
        stream that samples cuts. Default ``None``, which is 0, so a run draws
        the same cuts every time.
    ``max_state_bytes``
        Maximum state bytes per group, a nominal count by formula (the saved
        file and the memory are larger), at most the bank's
        ``max_total_bytes``. Default: the larger of 256 KiB and the default
        forest's bytes at this width, so the default forest always builds and
        one raised past it names its bytes; the default forest of 40 trees of
        256 points counts 0.58 MB at one feature and 1.1 MB at four. Checked
        eagerly from ``n_trees``,
        ``tree_size`` and the shingled dimension
        ``len(features) * shingle_size``.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields, read before the row is learned.
    `docs/OUTPUTS.md#random_cut_forest
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#random_cut_forest>`_
    gives each field's type and when it is null:

    ``score``
        Mean collusive displacement (CoDisp) across the forest, non-negative
        and at most ``tree_size`` (larger values indicate stronger anomalies; ``0``
        before any point is inserted). Null while fewer than ``shingle_size``
        consecutive rows are available (``below_warm_rows``) or below
        ``min_weight``.
    ``weight_sum``
        The count of inserted points before the row.
    ``settled_frac``
        Always null (each tree forgets by FIFO eviction at ``tree_size``).
    ``withheld_reason``
        Why the row's score was withheld (``below_warm_rows`` while filling
        the shingle buffer, ``below_min_weight`` below ``min_weight``), or
        null.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), ``TypeError`` for ``targets``,
    and ``ValueError`` naming the problem for:

    - ``half_life`` or ``lam`` given;
    - ``n_trees < 1``, ``tree_size < 2``, or ``shingle_size < 1``;
    - a configuration whose bounded forest state exceeds ``max_state_bytes``;
    - ``coef_every`` or any residual-based diagnostic switch.

    And, from a call that learns with a ``weight`` column, a compute error
    naming the row for any usable weight other than ``0`` or ``1``.

    .. rubric:: The update

    Each tree partitions its active points recursively by drawing a cut
    coordinate proportional to each dimension's bounding-box span and a cut
    value uniformly across that span, maintaining strict separation
    (``left <= cut < right``) on every internal node. Before inserting a
    point ``x`` into each tree, the score is the mean across trees of the
    collusive displacement ``x`` would induce if inserted without mutating
    the tree:

    .. code-block:: text

        CoDisp_t(x) = max_{u on path from x to root}  mass(sibling(u)) / mass(u)
        score(x)    = (1 / n_trees) * sum_t CoDisp_t(x)

    On a row of weight ``1``, each tree inserts ``x`` using the same
    counter-based cut draws, the row's score being read as above, and then
    evicts its oldest point if it holds more than ``tree_size``.

    .. rubric:: Example

    .. code-block:: python

        import polars as pl
        import rheon.polars as rp

        xs = [0.0, 0.1, -0.1, 0.05, -0.05] * 6 + [25.0]
        df = pl.DataFrame({"x0": xs})
        spec = rp.spec.random_cut_forest(
            "rcf", features=["x0"], n_trees=10, tree_size=32, seed=7
        )
        out = rp.ModelBank([spec]).fit_predict(df)
        scores = out["rcf"].struct.field("score").to_list()
        print(scores[-1] > scores[-2])

    .. code-block:: text

        True

    .. rubric:: See also

    - :func:`half_space_trees`, fixed-grid mass-profile anomaly detection
      supporting arbitrary non-negative row weights.
    - :func:`ew_cov`, Mahalanobis distance under exponentially weighted
      Gaussian moments.

    .. rubric:: Notes

    **Evict-after-score and zero-weight rows.** Because each tree evaluates
    CoDisp against the current tree without evicting first and zero-weight
    rows do not advance the Philox counter or shingle buffer, scoring via
    :meth:`~rheon.polars.ModelBank.predict` matches the next step's score to
    the last bit and zero-weight rows leave the state byte-identical.
    """
    targets = _mirror_target(name, "random_cut_forest", features, common, "it scores")
    model: dict[str, Any] = {
        "type": "random_cut_forest",
        "n_trees": n_trees,
        "tree_size": tree_size,
        "shingle_size": shingle_size,
        "seed": seed,
    }
    skipped = _SKIPPED_WHEN_ABSENT["random_cut_forest"]
    model = {k: v for k, v in model.items() if v is not None or k not in skipped}
    return _common(name, model, targets=targets, features=features, **common)
