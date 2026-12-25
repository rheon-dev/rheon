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

    Use it for fast, weight-scale-invariant anomaly detection in ``[0, 1]`` on
    multimodal numeric streams with automatic first-window feature bounds. Use
    :func:`random_cut_forest` when feature ranges drift continuously after the
    first window or when shingled multi-row sequences matter, or :func:`ew_cov`
    for unimodal Mahalanobis distances.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``gap_cap``, ``min_weight``,
    ``weight``, and ``group`` live in :mod:`rheon.spec`. This model takes
    ``features`` and refuses ``targets``, ``half_life``, ``lam``,
    ``coef_every``, and residual diagnostics because it forgets by tumbling its
    reference and latest mass profiles every ``window_rows`` learned rows or
    every ``window_size`` of the clock.

    ``features``
        One or more numeric feature columns evaluated on every row.
    ``n_trees``
        Number of random half-space trees in the ensemble, integer at least
        ``1``. Default ``10``.
    ``height``
        Depth of every full binary tree, integer from ``1`` to ``58``. Default
        ``8``. Each extra level doubles node count, bounded by
        ``max_state_bytes``.
    ``window_rows``
        Number of positive-weight learned rows per tumbling mass window,
        integer at least ``1``. Default ``250`` when ``window_size`` is
        omitted; scores during the first window withhold with
        ``below_warm_rows``. Refused beside ``window_size``.
    ``window_size``
        Tumbling mass window length in clock units (rows without a clock, or a
        duration such as ``"1h"`` on a temporal clock). Swaps the latest
        profile into the reference profile before evaluating any row stamped at
        least ``window_size`` past the window's start; zero-weight rows never
        start or close a window. Refused beside ``window_rows`` or if
        non-positive or non-finite.
    ``limits``
        Optional mapping from feature name to ``(lo, hi)`` with ``lo < hi`` or
        ``"learned"``, or ``"learned"`` for all features. Default ``None``
        (identical to ``"learned"``): learns weighted ``(q05, q95)`` bounds
        from the positive-weight rows of the withheld first window, then
        replays a bounded first-window buffer into the reference profile and
        frees it. Learned bounds center at ``(q05 + q95) / 2`` with half-width
        ``1.7 * (q95 - q05)``, falling back to observed span or a symmetric box
        when ``q95 == q05``. Explicit ``limits`` preserve exact
        ``river.anomaly.HalfSpaceTrees`` parity at unit weights and emit a
        one-time :class:`~rheon.ReadinessWarning` if more than 10% of a
        feature's first-window weight falls outside its bounds. Unknown keys
        are refused.
    ``seed``
        Non-negative integer seed for the counter-based Philox draw stream that
        builds the trees. Default ``None`` (``0``).
    ``max_state_bytes``
        Maximum packed state bytes per group, verified at build time with
        checked 64-bit arithmetic and fallible allocations, at most the bank's
        ``max_total_bytes``. Default ``262144`` (256 KiB); default 10 trees of
        height 8 take 81,785 bytes with explicit limits. Over-1-GiB refusals
        name both ``max_state_bytes`` and ``max_total_bytes``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, read before learning. See `docs/OUTPUTS.md#half_space_trees
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#half_space_trees>`_
    for types and full null rules:

    ``score``
        Normalized anomaly score in ``[0, 1]`` where values near ``1`` mark
        sparse regions and values near ``0`` mark dense regions. Null during
        the first tumbling window (``below_warm_rows``) or below
        ``min_weight``.
    ``weight_sum``
        Weight of the reference window the row is scored against, which
        ``min_weight`` reads; in the first window, the weight learned so far.
    ``settled_frac``
        Always null because Half-Space Trees forgets by tumbling windows rather
        than exponential decay.
    ``withheld_reason``
        Reason the score was withheld (``below_warm_rows`` during the first
        window, ``below_min_weight`` below ``min_weight``), or null.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` or invalid shared parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For ``half_life`` or ``lam``, ``n_trees < 1``, ``height`` outside
        ``1..58``, ``window_rows < 1``, non-positive or non-finite
        ``window_size``, both ``window_rows`` and ``window_size`` together,
        invalid ``limits`` keys or bounds, ``coef_every`` or residual
        diagnostic switches, or state overflowing 64-bit byte counts or
        exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    Each tree divides a random workspace box over the resolved feature bounds
    into a full binary tree of depth ``height``. Every node ``v`` holds
    reference-window mass ``r[v]`` and latest-window mass ``l[v]``. After the
    first window tumbles, each tree walks row ``x`` from root (depth ``0``) and
    sums ``r[v] * 2^d`` over visited nodes until the first node with
    ``r[v] < 0.1 * ref_mass`` or depth ``height`` (stopping depth
    ``d_t(x)``):

    .. code-block:: text

        ref_mass   = r[tree 0, root]
        size_limit = 0.1 * ref_mass
        S_t(x)     = sum_{d=0}^{d_t(x)} r[t, node_d(t, x)] * 2^d
        score      = 1 - (sum_t S_t(x)) / (n_trees * ref_mass * (2^(height + 1) - 1))

    Positive-weight rows then add ``w`` to ``l[v]`` along every root-to-leaf
    path. Whenever ``window_rows`` learned rows accumulate (or a row arrives at
    least ``window_size`` past the window start, before evaluating that row),
    ``r <- l`` and ``l <- 0``.

    .. rubric:: Examples

    Flag an extreme jump at the end of a constant stream:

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

    - :func:`random_cut_forest`, unbounded streaming anomaly detection with
      optional sequence shingling.
    - :func:`ew_cov`, Mahalanobis distance under exponentially weighted
      Gaussian moments.

    .. rubric:: Notes

    **Learned bounds and scale equivariance.** When ``limits`` omits a feature,
    trees are drawn on ``[0, 1]^k`` once the first window closes and mapped
    linearly onto each feature's learned ``(lo, hi)`` bounds, keeping scores
    invariant to per-feature shifts and positive rescaling while tolerating up
    to 5% early outliers. Under ``window_size``, a multi-window gap triggers
    one swap so the reference holds the last populated window; without a clock
    column, ``window_size=n`` matches ``window_rows=n`` to the bit.

    **Weight-scale invariance and compact state.** Because ``size_limit`` and
    the score denominator both scale linearly with ``ref_mass``, multiplying
    every row's weight by a positive constant leaves ``score`` unchanged. Split
    geometry reconstructs deterministically from ``(seed, group, spec,
    limits)`` on restore, so packed state holds only mass arrays
    ``16 * n_trees * (2^(height + 1) - 1)`` bytes plus counters, optional clock
    stamp (64 bytes), and ``16 * k`` bytes for learned limits (the temporary
    first-window buffer stays strictly within ``max_state_bytes`` and is freed
    after the first swap).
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

    Use it to detect anomalies on multimodal or continuously drifting numeric
    streams without specifying feature bounds, or across consecutive rows with
    shingling (``shingle_size > 1``). Use :func:`half_space_trees` when
    fractional row weights or higher throughput on bounded ranges are needed,
    or :func:`ew_cov` for unimodal Mahalanobis distances.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``gap_cap``, ``min_weight``,
    ``weight``, ``session``, and ``group`` live in :mod:`rheon.spec`. This
    model takes ``features`` and refuses ``targets``, ``half_life``, ``lam``,
    ``coef_every``, and residual diagnostics because each tree forgets by
    evicting its oldest point past ``tree_size``. Usable row weights must be
    ``0`` (evaluate only) or ``1`` (insert).

    ``features``
        One or more numeric feature columns evaluated on every row. They are not
        rescaled: a tree cuts a column in proportion to its raw range, so a column in
        small units is rarely cut and an outlier in it scores little. Put the columns on
        comparable scales first.
    ``n_trees``
        Number of random cut trees in the forest, integer at least ``1``.
        Default ``40``.
    ``tree_size``
        Maximum number of recent points held in each tree's FIFO ring, integer
        at least ``2``. Default ``256``. Every tree holds the same sliding
        window of ``tree_size`` points and differs only in its random cuts.
    ``shingle_size``
        Number of consecutive learned rows stacked into each point, integer at
        least ``1``. Default ``1`` (row-by-row points). When
        ``shingle_size > 1``, session changes or clock gaps past ``gap_cap``
        clear the shingle buffer and withhold scores with ``below_warm_rows``
        until ``shingle_size`` consecutive rows accumulate.
    ``seed``
        Non-negative integer seed for the counter-based Philox draw stream that
        samples cuts. Default ``None`` (``0``).
    ``max_state_bytes``
        Maximum packed state bytes per group, checked at build time from
        ``n_trees``, ``tree_size``, and shingled width
        ``len(features) * shingle_size``. When omitted, defaults to the larger
        of 256 KiB and the default 40-tree / 256-point forest size at this
        width, capped at 64 MiB (0.58 MB at 1 feature, 1.1 MB at 4); passing an
        explicit cap lifts that bound up to the bank's ``max_total_bytes``.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row, read before learning. See `docs/OUTPUTS.md#random_cut_forest
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#random_cut_forest>`_
    for types and full null rules:

    ``score``
        Mean collusive displacement (CoDisp) across the forest in
        ``[0, tree_size]`` where larger values mark stronger anomalies (``0``
        before any point is inserted). Null while filling the shingle buffer
        (``below_warm_rows``) or below ``min_weight``.
    ``weight_sum``
        Count of inserted points before this row.
    ``settled_frac``
        Always null because each tree forgets by FIFO eviction at
        ``tree_size``.
    ``withheld_reason``
        Reason the score was withheld (``below_warm_rows`` while filling the
        shingle buffer, ``below_min_weight`` below ``min_weight``), or null.

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` or invalid shared parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For ``half_life`` or ``lam``, ``n_trees < 1``, ``tree_size < 2``,
        ``shingle_size < 1``, ``coef_every`` or residual diagnostic switches,
        or a forest whose state exceeds ``max_state_bytes``.
    ``ComputeError``
        During learning with a ``weight`` column when any usable weight is
        neither ``0`` nor ``1``, naming the offending row.

    .. rubric:: Update equation

    Each tree divides its active points recursively by drawing a cut dimension
    proportional to each coordinate's bounding-box span and a cut value
    uniformly across that span with strict separation
    (``left <= cut < right``). Before mutating any tree, the anomaly score of
    point ``x`` is its mean collusive displacement across all trees:

    .. code-block:: text

        CoDisp_t(x) = max_{u on path from x to root}  mass(sibling(u)) / mass(u)
        score(x)    = (1 / n_trees) * sum_t CoDisp_t(x)

    On a row of weight ``1``, each tree inserts ``x`` using the identical
    counter-based cut draws and then evicts its oldest point whenever the ring
    exceeds ``tree_size``.

    .. rubric:: Examples

    Flag an extreme jump at the end of a tight stream:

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

    - :func:`half_space_trees`, tumbling-window mass-profile anomaly detection
      supporting continuous non-negative row weights.
    - :func:`ew_cov`, Mahalanobis distance under exponentially weighted
      Gaussian moments.

    .. rubric:: Notes

    **Evict-after-evaluate and zero-weight rows.** Because each tree evaluates
    CoDisp against its current points before evicting and zero-weight rows do
    not advance the Philox counter or shingle buffer,
    :meth:`~rheon.polars.ModelBank.predict` matches the next learning row to
    the bit and zero-weight rows leave state byte-identical. Unlike reservoir-
    sampled RCF, sharing one FIFO ring across trees gives deterministic sliding-
    window forgetting.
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
