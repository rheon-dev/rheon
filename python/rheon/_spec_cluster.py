"""The clustering builders, :func:`kmeans`, :func:`gmm` and :func:`micro`: a part of
:mod:`rheon._spec` in a file of its own, keeping that one under
``tests/test_repo_hygiene.py``'s 250 KB cap for a source file.
:mod:`rheon.spec` documents them with the rest.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _checked, _common, _mirror_target
from rheon._spec_words import quoted


@_checked
def kmeans(
    name: str,
    *,
    features: list[str],
    n_clusters: int | None = None,
    warm_rows: int | None = None,
    init: Literal["first", "farthest", "k-means++", "lloyd"] | None = None,
    seed: int | None = None,
    update_every_rows: int | None = None,
    split_merge: float | None = None,
    split_merge_every_rows: int | None = None,
    dead_frac: float | None = None,
    standardize: bool | None = None,
    scale_floor: float | None = None,
    warm_span: float | Duration | None = None,
    update_every: float | Duration | None = None,
    split_merge_every: float | Duration | None = None,
    centers: list[list[float]] | None = None,
    learn: bool | None = None,
    emit_distances: bool = False,
    emit_inertia: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Exponentially weighted k-means over the feature columns.

    Use it to assign each row to one of a fixed number of clusters whose
    centers follow the stream, with the cluster read before the row is
    learned, so it is out-of-sample like every prediction. Use
    :func:`micro` where the number of clusters is not known, and
    :func:`hmm` where a row's cluster depends on the one before it.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``half_life``, ``gap_cap``, ``min_weight`` and ``group``, are in
    :mod:`rheon.spec`. This model takes ``features`` and no
    ``targets``. ``fit_intercept`` has nothing to act on, as there is no
    regression. No diagnostic that reads residuals applies, and each such
    switch is refused by name: ``emit_sigma``, ``emit_metrics``,
    ``conformal``, drift and the rest. This model's own:

    ``n_clusters``
        The number of centers. Required unless ``centers`` is given (where it
        defaults to ``len(centers)``), at least 1, and at most 65,536 (2^16):
        every row is compared with every center.
    ``centers``, ``learn``
        Fixed centers to score against without fitting: a list of
        ``n_clusters`` rows, each with one finite coordinate per feature.
        Given ``centers`` are frozen (``learn=False`` by default; ``learn=True``
        beside ``centers`` is refused, and ``learn=False`` without ``centers``
        is refused). With ``centers``, ``standardize`` defaults to ``False``
        so Euclidean distances match ``KMeans.transform(X)`` directly unless
        ``standardize=True`` is explicitly requested, ``min_weight`` defaults
        to ``0``, and seeding or update parameters (``warm_rows``, ``warm_span``,
        ``init``, ``seed``, ``update_every_rows``, ``update_every``,
        ``split_merge``, ``split_merge_every_rows``, ``split_merge_every``,
        ``dead_frac``) are refused.
    ``emit_distances``
        When ``True``, also emit ``dist_0`` through ``dist_<n_clusters - 1>``,
        the distance from the row to each center in the active metric. Default
        ``False``.
    ``emit_inertia``
        When ``True``, also emit ``inertia``, the exponentially weighted sum of
        squared distances to the nearest center, each row's distance to the
        centers as they stood before that row, read before the row folds in:
        a prequential sum, each row's distance read before the row moves the centers. It equals
        ``-KMeans.score(X, sample_weight=w)`` only with fixed ``centers``, no
        decay and ``standardize=False``; while the centers learn it is above
        the inertia against the final centers, and under ``standardize`` it is
        in a metric that moves. Default ``False``.
    ``warm_rows``, ``init``, ``seed``
        Seeding. The first ``warm_rows`` learned rows are held, at least
        ``n_clusters``: a smaller value is refused. Default 500, or
        ``n_clusters`` where that is more. The rows held are bounded at
        256 MiB, or at ``max_state_bytes`` where that is more, each row its
        values, its weight and 24 bytes besides (48 bytes a row at two
        features): the refusal names the largest
        ``warm_rows`` that fits. Then the centers are placed by ``init``:

        .. list-table::
           :header-rows: 1
           :widths: 24 76

           * - ``init``
             - the centers
           * - ``"lloyd"`` (the default)
             - the best, by inertia, of ten ``"k-means++"`` starts, each
               followed by weighted Lloyd passes over the rows held until no
               row changes center
           * - ``"k-means++"``
             - greedy k-means++, scikit-learn's: each center after the first
               is the best of ``2 + floor(ln n_clusters)`` rows drawn by their
               squared distance from the centers so far, the one that leaves
               the least inertia
           * - ``"farthest"``
             - Gonzalez, from the first row
           * - ``"first"``
             - the first ``n_clusters`` distinct rows

        ``seed``, at least 0, drives the two random rules: the same seed
        gives the same centers. Default 0 (``None`` is 0), so a run draws the
        same centers every time. The rows held are replayed into the centers
        and freed, so from the row that completes seeding, memory grows with
        the model's state alone. Outputs are withheld until seeding and until ``weight_sum``
        reaches ``min_weight``. *Seeding* in Notes gives its timing and the
        rules at its edges.
    ``update_every_rows``
        How many learned rows the model gathers, each into its nearest
        center's batch, before it moves the centers by them, at least 1.
        Default 1, plain sequential k-means. Set it above 1 for mini-batch
        k-means: the centers then move once every that many rows.
    ``warm_span``
        The warm-up over a span of the clock in place of ``warm_rows``: the
        learned rows from the first through the first row at least
        ``warm_span`` after it, once they are at least ``n_clusters``. A
        number of the clock's units, or of rows where the spec has no
        clock, or a duration such as ``"1h"`` on a temporal clock; finite
        and above 0. The span is read off the rows' exact stamps, and a row
        of weight 0 is no row of it, so on a clock of one unit a row it holds
        ``warm_span + 1`` rows: the seeding of ``warm_rows = warm_span + 1``,
        to the bit. The data decides how many rows that is, so they are held
        to ``max_state_bytes`` (256 KiB where not given) as they come: past
        half of it a warning, once a group, and a chunk whose rows would
        pass it is refused whole, naming the group and the bytes. Refused
        beside ``warm_rows``.
    ``update_every``, ``split_merge_every``
        The same two cadences on the clock: the centers move, or the
        split-merge check runs, every this long, as well as every
        ``update_every_rows`` or ``split_merge_every_rows`` learned rows,
        whichever comes first, counted from the seeding. Each is a number of
        the clock's units (rows where the spec has no clock) or a duration,
        at least 0, ``0`` every row. Given alone, the count beside it is
        none. On a clock of one unit a row, ``update_every = n`` is
        ``update_every_rows = n`` to the bit.
    ``split_merge``, ``split_merge_every_rows``
        Move a center to a cluster that appears after seeding. Every
        ``split_merge_every_rows`` learned rows (default 100, at least 1),
        the two closest centers are merged where their distance is under
        ``split_merge`` times the sum of their radii and enough far rows
        have gathered. The freed center is placed at the mean of the far
        rows of the cluster that has gathered the most of them.
        ``split_merge`` is finite and at least 0, default 0.5. ``0`` turns
        off the merge and the far rows both, so every row is learned. *Far
        rows, split and merge* in Notes gives the rule.
    ``dead_frac``
        Re-place a center whose weight has decayed below ``dead_frac *
        weight_sum / n_clusters`` the same way, on whatever far rows there
        are. Default 0.05, and ``0`` disables it. At least 0 and below 0.5:
        at 0.5 the re-placed center starts at the floor itself. A center
        whose cluster vanished is re-placed ``log2(1 / dead_frac)``
        half-lives later (4.3 at the default, 2 at 0.25). The rule runs at a
        split-merge check, so beside ``split_merge = 0``, which runs none,
        the default is 0 and a value above 0 is refused. *Dead centers* in
        Notes gives the measurements.
    ``standardize``
        Measure distances in units of each feature's exponentially weighted
        standard deviation, tracked alongside the centers. The coordinates
        themselves are never rescaled, so the centers stay in the features'
        units. Default ``True``. ``False`` measures in the features' own
        units.
    ``scale_floor``
        Under ``standardize``, floor the metric's variance at this fraction
        of the feature's long-run variance, so a feature that goes quiet and
        then moves again is not infinitely far from every center. Default
        ``0.1``, and ``0`` is the exponentially weighted variance alone.
        Finite and at least 0. Refused beside ``standardize=False``, which
        reads no variance to floor. *The scale floor* in Notes gives the
        rule.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields. `docs/OUTPUTS.md#kmeans
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#kmeans>`_
    gives each field's type and when it is null:

    ``cluster``
        The nearest center's index (``i64``), before the row is learned;
        null until seeding, and while the row is withheld.
    ``dist``, ``dist_second``
        The distance to that center, and to the runner-up, the second-nearest
        (null when ``n_clusters == 1``), so ``dist_second - dist`` is the
        margin. Under ``standardize`` it is in units of each feature's
        exponentially weighted (EW) standard deviation, and otherwise in the
        features' own units.
    ``dist_<j>``
        Under ``emit_distances=True``, the distance to center ``j`` for each
        ``j`` in ``0 .. n_clusters - 1``.
    ``inertia``
        Under ``emit_inertia=True``, the exponentially weighted sum of squared
        distances to the nearest center accumulated before the row.
    ``weight_sum``
        The weight the model has accumulated before the row and before the
        row's own decay.
    ``settled_frac``
        How far the model had come toward its steady state under decay
        before the row, null where nothing decays.
    ``withheld_reason``
        Why the row's fields were withheld, null where they were not:
        ``below_min_settled_frac`` first of all, while ``settled_frac`` is
        below ``min_settled_frac`` where that is set, then
        ``below_min_weight`` on the first rows under the default
        ``min_weight``, then ``below_warm_rows`` on the rest of the rows held
        to seed the centers from.
    ``coef``
        The centers: ``n_clusters`` rows of ``len(features)``, flattened
        cluster-major. :func:`coef_index` lays it out, with ``cluster``
        reading ``0``, ``1``, ... and ``term`` the feature whose coordinate
        the position holds.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), ``TypeError`` for
    ``targets``, which this model does not take, and ``ValueError`` naming
    the problem for:

    - an empty ``features``;
    - an ``n_clusters`` of 0 or past 2^16, a ``warm_rows`` below
      ``n_clusters``, and held rows past 256 MiB, or past
      ``max_state_bytes`` where that is more;
    - an ``init`` not in the list, and a ``seed`` below 0;
    - an ``update_every_rows`` or ``split_merge_every_rows`` of 0, an
      ``update_every`` or ``split_merge_every`` below 0, a ``warm_span`` not
      finite and above 0, and a ``warm_span`` beside ``warm_rows``;
    - a ``split_merge``, ``dead_frac`` or ``scale_floor`` below 0 or not
      finite, a ``dead_frac`` of 0.5 or more, a ``dead_frac`` above 0
      beside ``split_merge = 0``, and ``scale_floor`` beside
      ``standardize=False``;
    - a switch of a diagnostic that reads residuals.

    .. rubric:: The update

    Per row, ``w`` is the row's weight, ``λ = 0.5 ** (Δclock / half_life)``
    its decay (``lam ** Δclock`` under ``lam``), ``x`` the features, and
    ``c_j`` and ``n_j`` center ``j`` and its decayed weight. ``Δclock`` is
    the clock's step since the last row the model did not skip, capped at
    ``gap_cap``, or ``session_gap`` at a session change. Each center is the
    decayed weighted mean of the rows assigned to it (:func:`ew_cov`'s
    mean, per cluster):

    .. code-block:: text

        j*   = argmin_j |x - c_j|^2          in the units of dist
        n'_i = λ * n_i                                for every center i
        n'_j = λ * n_j + w
        c'_j = (λ * n_j * c_j + w * x) / n'_j         for the nearest j

    The distance is in units of each feature's EW standard deviation under
    ``standardize``, floored by ``scale_floor``, and in the features' own
    units without it. A far row (*Far rows, split and merge* in Notes)
    moves neither ``n_j`` nor ``c_j``.

    Alongside each center the model keeps its exponentially weighted squared
    radius ``r2_j``, the mean of ``|x - c_j|^2`` over the rows assigned
    there, which the split-merge rule reads. Rows are folded into
    per-center batches and applied every ``update_every_rows`` learned rows.

    .. rubric:: Example

    This code clusters rows drawn around two planted centers and prints
    each beside the center the model found:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(5)
        centers = np.array([[-2.0, 0.0], [3.0, 1.0]])       # the two planted centers
        pick = rng.integers(0, 2, 4_000)
        xy = centers[pick] + 0.5 * rng.standard_normal((4_000, 2))
        pl.DataFrame({"a": xy[:, 0], "b": xy[:, 1]}).write_parquet("blobs.parquet")

        km = rp.spec.kmeans(
            "km", features=["a", "b"], half_life=float("inf"),
            n_clusters=2,
            warm_rows=100,                                    # seed the centers from 100 rows
        )
        bank = rp.ModelBank([km])
        bank.fit(pl.scan_parquet("blobs.parquet"))           # learn every row, keep no output
        found = bank.coef().pivot(on="term", index="cluster", values="coef").sort("a")
        for (pa, pb), r in zip(centers, found.iter_rows(named=True)):
            print(f"planted ({pa:g}, {pb:g}): found ({r['a']:.2f}, {r['b']:.2f})")

    .. code-block:: text

        planted (-2, 0): found (-2.00, 0.02)
        planted (3, 1): found (3.02, 1.00)

    .. rubric:: See also

    - :func:`micro`, density clustering that finds the number of clusters.
    - :func:`hmm`, Gaussian states whose next state depends on the last.
    - :func:`ew_class`, Gaussian classes, one for each value of the column
      ``label=`` names.

    .. rubric:: Notes

    **Seeding.** Seeding under ``"lloyd"``, ten starts, runs once per
    group: 56 to 91 ms at 400 features and 8 centers, against 3.9 ms for
    ``"k-means++"``, its placement and the replay of the 500 rows. A
    ``"lloyd"`` start that is still moving rows after 300 passes stops there
    and is counted in :meth:`rheon.polars.ModelBank.solve_failures`; the
    starts measured on 500 rows needed at most 54. Under ``"first"``,
    seeding waits past ``warm_rows`` if it must for ``n_clusters`` distinct
    rows, holding up to ``max(warm_rows, 1000)`` rows.

    **Far rows, split and merge.** A row farther from its center than a
    blob of the typical radius produces (about four standard deviations of
    ``|x - c|^2`` above it) is far. It is predicted, but summarized instead
    of learned, so it neither drags the center nor widens the radius. At
    each check the two closest centers are compared, where there are at
    least three. If their distance is under ``split_merge`` times the sum of
    their radii, and enough far rows have gathered somewhere (at least
    three, and five percent of the weight learned since the last check),
    they are merged. The freed center is placed at the mean of the far
    rows of the cluster that has gathered the most of them. So a
    cluster that appears after seeding gets a center without a reset. Far
    rows still count in the radius at each check as if they sat at the cut,
    so a cut the data has outgrown widens until the rows are learned again.

    **Dead centers.** The freed center takes half the weight of the
    cluster it is split from, which keeps the other half (a dead center
    holding the most far rows itself is moved onto them with their
    weight), so from a cluster at an equal share both halves start at
    ``weight_sum / (2 n_clusters)``:
    the floor itself at 0.5. Each check then re-places one of them on the
    far rows, and the clustering is lost. Over 50 streams with a check every
    25 rows, a center whose blob vanished was re-placed once on every stream
    at 0.45 and below; 3 streams cascaded at 0.5, 29 at 0.6 and all 50 at
    0.9. A cluster lighter than ``dead_frac / n_clusters`` of the stream
    loses its center whenever any row is far.

    **The scale floor.** ``1 / var`` alone grows as ``2^Q`` over ``Q``
    half-lives of a feature going quiet (a flag that stops firing, a sensor
    at rest): a million at twenty, and the row on which the feature moves
    again is then infinitely far from every center. Floored, the weight
    grows as ``2^(Q/8) / scale_floor``, about 57 at twenty. The long-run
    variance is tracked at eight times the half-life, a feature at a time.
    Each row's weight and deviation are clipped against it, and its start
    is the medians of the feature's first five rows, so a row at the input
    bound moves it by a factor of 26 at most, which a few of its half-lives
    undo.
    """
    if n_clusters is None:
        if centers is not None:
            n_clusters = len(centers)
        else:
            msg = (
                f"spec {quoted(name)}: n_clusters is required unless centers is given. "
                "Set n_clusters to the number of clusters to fit, or pass centers."
            )
            raise ValueError(msg)
    std_val = (centers is None) if standardize is None else standardize
    model: dict[str, Any] = {
        "type": "kmeans",
        "n_clusters": n_clusters,
        "warm_rows": warm_rows,
        "init": init,
        "seed": seed,
        "update_every_rows": update_every_rows,
        "split_merge": split_merge,
        "split_merge_every_rows": split_merge_every_rows,
        "dead_frac": dead_frac,
        "standardize": std_val,
        "scale_floor": scale_floor,
    }
    # Written only when given, as the Rust spec leaves them out when absent.
    for key, value in [
        ("warm_span", warm_span),
        ("update_every", update_every),
        ("split_merge_every", split_merge_every),
        ("centers", centers),
        ("learn", learn),
    ]:
        if value is not None:
            model[key] = value
    if emit_distances is not False:
        model["emit_distances"] = emit_distances
    if emit_inertia is not False:
        model["emit_inertia"] = emit_inertia
    targets = _mirror_target(name, "kmeans", features, common, "its clusters are over")
    return _common(name, model, targets=targets, features=features, **common)


@_checked
def gmm(
    name: str,
    *,
    features: list[str],
    n_components: int,
    covariance_type: Literal["full", "diag", "spherical", "tied"] = "full",
    reg_covar: float | Literal["scale"] = "scale",
    delta_bic: float = 10.0,
    n_init: int = 1,
    seed: int | None = None,
    max_iter: int = 100,
    tol: float = 1e-3,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """A Gaussian mixture over the feature columns, learned one row at a time.

    Use it where each row comes from one of a fixed number of Gaussian
    clusters that may differ in size, spread and orientation: each row's
    responsibilities, its log-density under the mixture and its most
    responsible component are read before the row is learned, so a
    log-density is an out-of-sample anomaly score. Use :func:`kmeans` where
    a distance to the nearest center is enough, and :func:`hmm` where a
    row's cluster depends on the one before it.

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``,
    ``half_life``, ``gap_cap``, ``min_weight`` and ``group``, are in
    :mod:`rheon.spec`. This model takes ``features`` and no ``targets``.
    ``fit_intercept`` has nothing to act on, as there is no regression. No
    diagnostic that reads residuals applies, and each such switch is refused
    by name: ``emit_sigma``, ``emit_metrics``, ``conformal``, drift and the
    rest. ``min_weight`` defaults to 0: the start (*The start* in Notes) is
    the gate. This model's own, named as scikit-learn's
    ``GaussianMixture`` names them:

    ``n_components``
        The number of components. Required, at least 1.
    ``covariance_type``
        ``"full"`` (the default), a whole covariance matrix a component;
        ``"diag"``, its diagonal alone; ``"spherical"``, one variance a
        component; or ``"tied"``, one covariance matrix every component
        shares.
    ``reg_covar``
        Floor added to the diagonal of each covariance to keep a component
        whose rows lie near a line or plane positive definite: ``"scale"``
        (the default) or a finite positive number. Under ``"scale"``, the
        floor is ``1e-6`` times each feature's own variance in the start
        buffer for ``"diag"``, ``"tied"`` and ``"full"`` (a diagonal matrix
        fixed at the start), and ``1e-6`` times the mean feature variance
        for ``"spherical"``. That keeps the start and assignments equivariant
        to per-feature rescaling, and condition 1 asks that each component's
        standard deviation stay above a thousandth of its feature's. Passing
        a positive number keeps scikit-learn's absolute variance meaning in
        the features' squared units (``reg_covar=1e-6`` reproduces
        scikit-learn's default). Larger values guard ill-conditioned
        covariances more strongly at the cost of widening narrow components
        and tightening condition 1's identifiability check; smaller values
        admit narrower components at the cost of less protection against
        singular covariances.
    ``delta_bic``
        The strength of evidence the start needs that ``n_components``
        clusters are there: the fit with ``n_components`` must beat the fit
        with one fewer by this much BIC. At least 0; default 10, which Kass
        and Raftery (1995) call very strong evidence. 6 is strong, 2
        positive.
    ``n_init``, ``seed``
        The seeded k-means++ starts each try of the start runs batch EM
        from, the best kept, at least 1 (default 1), and their seed
        (default ``None``, which is 0).
    ``max_iter``, ``tol``
        The start's batch EM stops after ``max_iter`` iterations (at least
        1, default 100) or once the mean log-likelihood moves by less than
        ``tol`` (finite and above 0, default 1e-3).
    ``max_state_bytes``
        The bytes a group's state may hold before the start: the components'
        parameters and the start's two kept fits (``24 * (3 K + K k + c)``
        bytes for ``K`` components of ``k`` features and ``c`` covariance
        numbers), then the buffer, ``8 * (k + 1)`` bytes a row. Default
        262,144 (256 KB), at most the bank's ``max_total_bytes``. A cap whose
        buffer cannot hold the rows condition 1 needs (``K`` times one more
        than ``k + c / K``) is refused, naming the cap that can. A full buffer
        keeps its newest rows (under a decay, first letting go of those whose
        weight is under the rounding of the buffer's total) and goes on trying
        the start each time as many rows have come as it holds, so it is never
        forced to start and never stops trying.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields, read before the row is learned:

    ``cluster``
        The most responsible component, an integer from 0.
    ``loglik``
        The row's log-density under the mixture, ``log f(x)``.
    ``dist``
        The row's Mahalanobis distance to ``cluster``'s component.
    ``p_<j>``
        Component ``j``'s responsibility for the row, from 0; they sum to 1.
    ``weight_sum``
        The weight the model has accumulated before the row and before the
        row's own decay.
    ``settled_frac``
        How far the model had come toward its steady state under decay
        before the row.
    ``withheld_reason``
        Why the row's fields are null, null where they are not:
        ``"below_warm_rows"`` before the start is first tried,
        ``"not_identified"``, ``"not_separated"`` and ``"not_converged"``
        for the condition of the start that failed (*The start* in Notes),
        and ``"above_max_state_bytes"`` for a buffer at its cap with no
        start.

    ``coef`` holds one position a component, ``component<j>``: its weight,
    its mean (one term a feature), then its covariance with ``reg_covar``,
    ``cov_<a>_<b>`` over the upper triangle by rows under ``"full"``,
    ``var_<a>`` under ``"diag"``, ``var`` under ``"spherical"``, and the
    shared ``cov_<a>_<b>`` on every component under ``"tied"``.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), ``TypeError`` for
    ``targets``, which this model does not take, and ``ValueError`` naming the
    problem for:

    - an ``n_components`` of 0;
    - a ``covariance_type`` other than the four;
    - a ``reg_covar`` other than ``"scale"`` or a finite number above 0, a
      ``tol`` not finite or not above 0, or a ``delta_bic`` not finite or
      below 0;
    - an ``n_init`` or ``max_iter`` of 0;
    - a ``max_state_bytes`` above the bank's ``max_total_bytes``, or one whose
      buffer could never
      hold the rows the start needs;
    - a switch that reads residuals, such as ``emit_sigma``.

    .. rubric:: The update

    Per row, ``w`` is the row's weight, ``λ = 0.5 ** (Δclock / half_life)``
    its decay (``lam ** Δclock`` under ``lam``), and ``x`` the row's
    features. Each component ``j`` keeps its weight ``W_j``, its mean
    ``μ_j`` and its covariance ``C_j``, the mean form of online EM (Cappé
    and Moulines, 2009). The row is read first, from the components before
    it, then learned at weight ``w r_j`` by each:

    .. code-block:: text

        π_j   = W_j / Σ_l W_l            Σ_j = C_j + reg_covar * I
        log ρ_j = log π_j - (k log 2π + log det Σ_j + (x - μ_j)' Σ_j^-1 (x - μ_j)) / 2
        r_j   = exp(log ρ_j) / Σ_l exp(log ρ_l)
        log f = log Σ_l exp(log ρ_l)
        W_j'  = λ W_j + w r_j            d = x - μ_j
        μ_j'  = μ_j + (w r_j / W_j') d
        C_j'  = (λ W_j / W_j') (C_j + (w r_j / W_j') d d')

    ``C_j`` is the covariance about the component's own mean, the batch
    M-step's ``Σ_i r_ij (x_i - μ_j)(x_i - μ_j)' / N_j``. ``"diag"`` keeps
    its diagonal. ``"spherical"`` keeps the diagonal too and reads one
    variance, its mean, as scikit-learn's M-step does:
    ``Σ_j = (tr C_j / k + reg_covar) I``. ``"tied"`` keeps each component's
    weight and mean, and one covariance, the M-step's
    ``Σ_j Σ_i r_ij (x_i - μ_j)(x_i - μ_j)' / N``: the components'
    covariances summed at their weights, ``C_W = Σ_j W_j C_j / W`` with
    ``W = Σ_j W_j``. The step above is linear in each component's scatter
    ``W_j C_j``, so their sum takes every component's step at once, with no
    ``C_j`` kept:

    .. code-block:: text

        C_W' = (λ W / W') C_W + Σ_j (λ W_j / W_j') (w r_j / W') d_j d_j'
        W'   = Σ_j W_j'          d_j = x - μ_j          Σ = C_W + reg_covar * I

    Each term is a weight times a square, so nothing cancels however far
    apart the components are; read as every row's moments less the
    components' spread about the overall mean, it would keep only about
    ``(separation / σ)**2 * 2.2e-16`` of the covariance.

    .. rubric:: Example

    This code plants two clusters of two columns, 65 and 35 percent of
    the rows, and prints each component's weight and mean at the end:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(1)
        n = 4_000
        far = rng.random(n) < 0.65
        x = rng.standard_normal((n, 2)) * 0.5 + np.where(far[:, None], [4.0, 3.0], [0.0, 0.0])
        pl.DataFrame(x, schema=["a", "b"]).write_parquet("pair.parquet")

        gm = rp.spec.gmm("gm", features=["a", "b"], n_components=2, half_life=float("inf"))
        bank = rp.ModelBank([gm])
        bank.fit(pl.scan_parquet("pair.parquet"))
        found = bank.coef().pivot(on="term", index="cluster", values="coef").sort("cluster")
        for r in found.iter_rows(named=True):
            a, b = round(r["a"], 1) + 0.0, round(r["b"], 1) + 0.0  # + 0.0: no "-0.0"
            print(f"weight {r['weight']:.2f} at ({a}, {b})")

    .. code-block:: text

        weight 0.66 at (4.0, 3.0)
        weight 0.34 at (0.0, 0.0)

    .. rubric:: See also

    - :func:`kmeans`, hard assignments to centers by distance.
    - :func:`hmm`, Gaussian states whose next state depends on the last.
    - :func:`ew_class`, Gaussian classes named by a label column.

    .. rubric:: Notes

    **The start.** Online EM needs a start, and the start's weight decides
    the fit, so the model holds its learned rows in a buffer and fits batch
    EM to it each time the buffer doubles, and once more on the row that
    fills it. Every row is withheld until three conditions hold together;
    no count of rows is the gate:

    1. every component is identified: Kish's effective count of the rows'
       responsibilities, ``(Σ r)**2 / Σ r**2``, is above the parameters the
       component carries, and its covariance is positive definite without
       ``reg_covar``'s help (``"not_identified"``);
    2. ``n_components`` clusters are told apart: the fit beats the fit with
       one fewer by ``delta_bic`` (``"not_separated"``). The likelihood
       ratio of a mixture against one fewer component is not chi-squared,
       as the smaller model sits on the boundary of the larger, while BIC
       picks the number of components consistently. So a stream with fewer
       clusters than ``n_components`` never starts. BIC is asymptotic in
       the rows over the parameters, and a buffer of half again as many
       rows as parameters can pass it with a component pinned to a few
       rows, a singularity of the likelihood that BIC rewards. So the two
       fits must also be told apart on rows they were not fitted to: the
       last try's fits with ``n_components`` and with one fewer, scored on
       the rows added since, must differ by ``delta_bic / 2`` in log
       density summed over those rows (at their Kish size), twice which is
       a prequential log Bayes factor on BIC's own scale, valid at any count
       of rows;
    3. the fit has stopped moving: the rows added since the last try score
       under the new fit at most ``3 p / n`` above their score under the
       last try's, for ``p`` free parameters and a buffer of Kish size
       ``n`` (``"not_converged"``). On the new rows, which it was not fitted
       to, a converged fit from half the rows loses about ``p / n``, and the
       new fit, fitted to them, gains ``p / (2 n)`` of optimism, so a
       converged fit gains about
       ``3 p / (2 n)``; one still moving gains a constant a row, which no
       bound of that order admits as ``n`` grows.

    The tries' fits are ranked by whether condition 1 identifies them, then
    by likelihood: a likelihood is unbounded at a component its rows do not
    identify, so it cannot rank such a fit against one that passes. A
    missing fit with one fewer component is no evidence for condition 2,
    and a fit whose EM ran to ``max_iter`` has not stopped moving. Each
    try runs EM from the last try's identified fit beside the seeded
    starts, each start's rows each given to their nearest seed (where
    scikit-learn's ``init_params="k-means++"`` gives its seeds alone). The
    fit then enters at its rows' weight, with its components in a fixed
    order, largest weight first, ties by the first coordinate of the mean.
    A label keeps its meaning for the rest of the run: online EM moves each
    component a row's worth at a time, so components do not switch.
    Measured on two clusters 5 apart at unit spread, the start came at
    128 rows; one component on stationary rows started at 32. The rows the
    start needs grow with the features: under ``"full"`` each component
    carries ``k + k (k + 1) / 2`` parameters, so three components of ten
    features need over 195 rows of weight, and BIC's penalty more; at 20
    features and two components the default buffer (1,560 rows) is short
    of what BIC needs, and at 50 features of what condition 1 does.

    **Forgetting.** Under ``half_life=inf`` every row stays in the sums at
    weight ``1/n``, so a row assigned to the wrong component early leaves
    an error that fades as ``1/n``. Under a decay each component forgets at
    the same rate,
    so a cluster that stops getting rows loses weight and its ``π_j`` falls
    toward 0; it is still scored, and takes rows again if they return near
    it. A history decayed below the smallest normal double is forgotten:
    the model starts over from an empty buffer. So does a model whose
    covariance with ``reg_covar`` no longer factorizes, against which no
    row can be scored: that row is withheld as ``"ill_conditioned"``, and
    the rows after it for the start's own reasons. Before the start, under a
    half-life of ``h`` rows the buffer's Kish size cannot pass ``(1 + λ) /
    (1 − λ)``, about ``2.9 h``, so condition 1 needs that ceiling past the
    rows it asks for.

    **Cost.** A row costs ``O(n_components * k**3)`` under ``"full"``, each
    covariance factorized afresh from its moments, ``O(k**3 + n_components
    * k**2)`` under ``"tied"``, its one factor a row, and ``O(n_components
    * k)`` under ``"diag"`` and ``"spherical"``. After the start the state
    is each component's mean and covariance, ``8 * n_components * (k + k (k
    + 1) / 2)`` bytes under ``"full"``, ``8 * n_components * 2 k`` under
    ``"diag"`` and ``"spherical"``, and ``8 * (n_components * 2 k + k (k +
    1) / 2)`` under ``"tied"``, with a few numbers a component beside
    them; before it, the buffer, at most ``max_state_bytes``.
    """
    model: dict[str, Any] = {
        "type": "gmm",
        "n_components": n_components,
        "covariance_type": covariance_type,
    }
    # Written only when it differs from its default, as the Rust spec leaves
    # each out when absent.
    for key, value, default in [
        ("reg_covar", reg_covar, "scale"),
        ("delta_bic", delta_bic, 10.0),
        ("n_init", n_init, 1),
        ("seed", seed, None),
        ("max_iter", max_iter, 100),
        ("tol", tol, 1e-3),
    ]:
        if value != default:
            model[key] = value
    targets = _mirror_target(name, "gmm", features, common, "its components are over")
    return _common(name, model, targets=targets, features=features, **common)


@_checked
def micro(
    name: str,
    *,
    features: list[str],
    eps: float,
    beta_mu: float | None = None,
    max_clusters: int | None = None,
    prune_every: float | Duration | None = None,
    max_rows_between_prunes: int | None = None,
    macro_link: float | None = None,
    standardize: bool = True,
    scale_floor: float | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Density-based clustering over the feature columns, by small decayed summaries
    linked into clusters.

    Use it where the number of clusters is not known, their shapes are not
    round (moons, rings), rows that belong to no cluster should be reported,
    or clusters appear and vanish as the stream moves. Use :func:`kmeans`
    for a fixed number of clusters.

    .. rubric:: Parameters

    The model keeps a bounded set of small summaries (DenStream's
    micro-clusters), each a decayed weight, center and radius, and reads
    clusters off them as the chains of established summaries (those that
    have reached ``beta_mu``) whose centers lie within a link distance of
    each other.
    The stream parameters every builder takes, such as ``clock``,
    ``half_life``, ``gap_cap``, ``min_weight`` and ``group``, are in
    :mod:`rheon.spec`. This model takes ``features`` and no
    ``targets``. ``fit_intercept`` has nothing to act on, as there is no
    regression. No diagnostic that reads residuals applies, and each such
    switch is refused by name: ``emit_sigma``, ``emit_metrics``,
    ``conformal``, ``emit_drift`` and the rest. This model's own:

    ``eps``
        The bound on one summary's root-mean-square radius, per standardized
        coordinate (in the features' own units under ``standardize=False``):
        a summary takes a row only while its radius stays within
        ``eps * sqrt(p)`` for ``p`` features, so one value means the same at
        any ``p``. Required, finite and above 0. About 0.07 for
        two-dimensional shapes, 0.3 for well-separated Gaussians in twenty
        dimensions. Both ways to get it wrong show in the outputs:

        .. list-table::
           :header-rows: 1
           :widths: 34 36 30

           * - what you see
             - what it means
             - what to do
           * - nearly every row is an ``outlier`` and ``cluster`` stays null
             - ``eps`` is too small: no summary reaches ``beta_mu`` before it
               is pruned
             - increase ``eps``
           * - ``n_micro`` is about the number of clusters
             - ``eps`` is too coarse: the derived link, set from the
               summaries' spacing, then bridges them
             - lower ``eps``, or set ``macro_link=2``, which links only
               summaries that touch
    ``beta_mu``
        The weight at which a summary is established (DenStream's potential
        micro-cluster), in rows of the
        stream's mean weight. Default 3, finite and above 0. It is
        DenStream's point density (DBSCAN's ``MinPts``), so it is set against
        the arrival rate. With half-life ``h`` and ``v`` rows in each unit of
        the clock the stream's steady-state weight is about ``1.44 * v * h``.
        So a summary meant to hold a share ``s`` of the stream needs
        ``beta_mu`` of about ``1.44 * s * v * h``.
    ``max_clusters``
        The cap on live summaries, at least 1. Default 200.
    ``prune_every``, ``max_rows_between_prunes``
        A prune, which drops light summaries and links the rest, comes every
        ``prune_every`` clock units or every ``max_rows_between_prunes``
        learned rows (at least 1), whichever comes first, as
        ``solve_every`` and ``max_rows_between_solves`` schedule a
        regression's solve. With neither, every 100 learned rows.
        ``prune_every`` is finite and at least 0: a number of the clock's
        units, a duration on a temporal clock (``"10m"``), or ``0`` for every
        row. *The prune schedule* in Notes gives the rules.
    ``macro_link``
        The link distance ``L`` as a multiple of ``eps * sqrt(p)``: ``0``
        links nothing, so each summary is its own cluster,
        and ``2`` links summaries that touch. Finite and at least 0. Left
        out, ``L`` is derived at each prune from the spacing the
        summaries already show (*The link* in Notes).
    ``standardize``
        Measure in units of each feature's exponentially weighted standard
        deviation. Default ``True``. ``False`` measures in the features' own
        units.
    ``scale_floor``
        Under ``standardize``, floor the metric's variance at this fraction
        of the feature's long-run variance, so a feature that goes quiet and
        then moves again is not infinitely far from every center. Default
        ``0.1``, and ``0`` is the exponentially weighted variance alone.
        Finite and at least 0. Refused beside ``standardize=False``, which
        reads no variance to floor. *The scale floor* in Notes gives the
        rule.

    .. rubric:: Output

    One output column, named after the spec, whose value in each row is a
    record of these fields, all read before the row is learned.
    `docs/OUTPUTS.md#micro
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#micro>`_
    gives each field's type and when it is null:

    ``cluster``
        The label of the nearest established summary (``i64``), null while
        there is none.
    ``dist``
        The distance to that summary's center, in units of each feature's
        EW standard deviation under ``standardize``, and otherwise in the
        features' own units.
    ``micro_id``
        The id of the summary this row goes to (``i64``), the one it opens
        when none can take it.
    ``outlier``
        Whether no established summary takes it (``bool``).
    ``n_clusters``, ``n_micro``
        Live clusters and live summaries (``i64``), so churn is visible
        without comparing labels.
    ``weight_sum``
        The weight the model has accumulated before the row and before the
        row's own decay.
    ``settled_frac``
        How far the model had come toward its steady state under decay
        before the row, null where nothing decays.
    ``withheld_reason``
        Why the row's fields were withheld: ``below_min_settled_frac`` while
        ``settled_frac`` is below ``min_settled_frac``, where that is set,
        then ``below_min_weight`` while ``weight_sum`` is below
        ``min_weight``, and null after. A row before any summary is established is not withheld:
        its ``cluster`` and ``dist`` are null and ``outlier`` is true.
    ``coef``
        The established summaries, one ``[id, label, n, radius, c_1, ...,
        c_p]`` row each, flattened, as many rows as there are, so
        :func:`coef_index` does not apply.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`), ``TypeError`` for
    ``targets``, which this model does not take, and ``ValueError`` naming
    the problem for:

    - an empty ``features``;
    - an ``eps`` or ``beta_mu`` not finite or not above 0;
    - a ``max_clusters`` or ``max_rows_between_prunes`` of 0;
    - a ``prune_every``, ``macro_link`` or ``scale_floor`` below 0 or not
      finite, and ``scale_floor`` beside ``standardize=False``;
    - a switch of a diagnostic that reads residuals.

    .. rubric:: The update

    A summary is ``(n, c, nu2)``: its decayed weight, its center, and the
    exponentially weighted (EW) mean squared distance of its rows from the
    center (DenStream's radius, with the fading function being the decay).
    Distances are measured in the metric ``mw_i = 1 / var_i`` under
    ``standardize``, ``var_i`` feature ``i``'s EW variance floored at
    ``scale_floor`` times its long-run variance (*The scale floor* in
    Notes), and ``mw_i = 1`` under ``standardize=False``. So ``eps`` is a
    bound per standardized coordinate (or per unit without
    ``standardize``), and the bound on a summary's squared radius in the
    metric is ``E = eps**2 * p``. ``x`` is the row's features, ``w`` the
    row's weight, ``w_bar`` the EW mean
    weight of the rows learned, and ``λ = 0.5 ** (Δclock / half_life)`` the
    row's decay (``lam ** Δclock`` under ``lam``). ``Δclock`` is the clock's
    step since the last row the model did not skip, capped at ``gap_cap``,
    or ``session_gap`` at a session change. Each row:

    .. code-block:: text

        n_i  <- λ n_i                                          every summary
        j    =  the nearest established summary, if r2(j, w_bar) <= E
                else the nearest summary not yet established, if r2(j, w_bar) <= E
                else none: a new summary opens at x with weight w and the next id
        r2(j, v) = a nu2_j + a b |x - c_j|^2,   a = n_j / (n_j + v),  b = v / (n_j + v)
        nu2_j <- min(r2(j, w), E)                              c_j the center before the row
        c_j  <- c_j + w / (n_j + w) * (x - c_j)
        n_j  <- n_j + w

    A summary is established once ``n >= beta_mu * w_bar``, and is never
    demoted: it stays established until a prune drops it. Established
    between two prunes, it takes the label of the nearest established
    summary within ``L``, else its own id. A new summary is
    opened at the cap ``max_clusters`` by evicting the lightest summary not
    yet established, else the lightest established one. At each prune the
    model drops the light summaries (*Pruning* in Notes), then links the
    established summaries by single linkage: centers within ``L`` of each
    other share a label.

    A row of weight ``w`` is admitted where a row of the mean weight would
    be and absorbed with its full weight, so a constant multiple of every
    weight moves nothing. A zero-weight row is predicted, learns nothing
    and moves no clock.

    .. rubric:: Example

    This code clusters rows drawn around two planted centers, with a third
    that appears at row 3,000, and prints the clusters the model reads
    before and after it, and the share of rows it called outliers at the
    end:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(6)
        centers = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]])
        pick = rng.integers(0, 2, 6_000)                  # two blobs from the start
        pick[3_000:] = rng.integers(0, 3, 3_000)          # a third appears at row 3,000
        xy = centers[pick] + 0.3 * rng.standard_normal((6_000, 2))
        pl.DataFrame({"a": xy[:, 0], "b": xy[:, 1]}).write_parquet("blobs3.parquet")

        mc = rp.spec.micro(
            "mc", features=["a", "b"], half_life=1_000.0,
            eps=0.1,                                        # the spread one summary holds
        )
        out = pl.scan_parquet("blobs3.parquet").rheon.fit_predict([mc]).collect()
        out = out.unnest("mc")
        for row in [2_999, 5_999]:
            print(f"row {row}: {out['n_clusters'][row]} clusters")
        print(f"outliers in the last 1,000 rows: {out['outlier'][-1_000:].mean():.1%}")

    .. code-block:: text

        row 2999: 2 clusters
        row 5999: 3 clusters
        outliers in the last 1,000 rows: 0.0%

    .. rubric:: See also

    - :func:`kmeans`, a fixed number of clusters whose centers follow the
      stream.
    - :func:`hmm`, Gaussian states whose next state depends on the last.

    .. rubric:: Notes

    **Pruning.** A prune drops an established summary lighter than
    ``beta_mu * w_bar``, and a summary not yet established lighter than
    DenStream's ``xi(age) * w_bar``. ``age`` is the clock that has passed
    since the summary opened, and ``h`` is the half-life:

    .. code-block:: text

        xi(age) = (2 ** (-(age + Tp) / h) - 1) / (2 ** (-Tp / h) - 1)
                = sum_{i <= age / Tp} 2 ** (-i Tp / h)        where age / Tp is whole
        Tp      = h log2(beta_mu / (beta_mu - 1))

    That is the weight of a summary that had taken one row of the mean
    weight every ``Tp`` clock units since it opened. DenStream rounds
    ``Tp`` up to a whole timestamp; here it is not rounded, so the
    horizon is the same in any clock unit, and an old summary is held to
    ``beta_mu`` rows. Both count rows, as
    DenStream's do: a stream with more rows to a clock unit fills its
    summaries faster. With no decay, or with ``beta_mu`` at most 1, where
    ``Tp`` has no value, no summary that is not yet established is pruned.
    An established summary is still dropped below ``beta_mu * w_bar``, as
    ``w_bar`` rises. Ids are monotone and never reused. A label is the
    smallest id in its chain, so it survives everything but the loss of that
    summary.

    **The prune schedule.** Without a clock column the clock is the
    row's number, the first row being 1, so ``prune_every=n`` prunes on
    the rows ``max_rows_between_prunes=n`` does while every row has weight.
    A row of weight zero is in no clock, so it neither prunes nor brings a
    prune nearer; on a clock column the next row's step reaches back to the
    last row of weight, so a quiet spell of the clock still prunes on time,
    and a gap capped at ``gap_cap`` counts as the cap. DenStream
    checks every ``Tp`` clock units (*Pruning*): give ``prune_every`` that
    to follow the paper.

    **The link.** Left out, ``macro_link`` derives ``L`` at each prune
    as 1.5 times the 90th percentile of the established summaries'
    nearest-neighbor
    distance, never below ``2 * eps * sqrt(p)``. So a chain along a shape holds
    without a constant that fragments one shape and bridges another. The
    spacing must be the summaries' own: where each cluster is one summary,
    the nearest neighbor of each is another cluster, and the derived ``L``
    links them all. A finer ``eps``, or ``macro_link`` given, keeps them
    apart.

    **The scale floor.** ``1 / var`` alone grows as ``2^Q`` over ``Q``
    half-lives of a feature going quiet (a flag that stops firing, a sensor
    at rest): a million at twenty, and the row on which the feature moves
    again is then infinitely far from every center. Floored, the weight
    grows as ``2^(Q/8) / scale_floor``, about 57 at twenty. The long-run
    variance is tracked at eight times the half-life, a feature at a time.
    Each row's weight and deviation are clipped against it, and its start
    is the medians of the feature's first five rows, so a row at the input
    bound moves it by a factor of 26 at most, which a few of its half-lives
    undo.
    """
    model: dict[str, Any] = {
        "type": "micro",
        "eps": eps,
        "beta_mu": beta_mu,
        "max_clusters": max_clusters,
        "prune_every": prune_every,
        "max_rows_between_prunes": max_rows_between_prunes,
        "macro_link": macro_link,
        "standardize": standardize,
        "scale_floor": scale_floor,
    }
    targets = _mirror_target(name, "micro", features, common, "its clusters are over")
    return _common(name, model, targets=targets, features=features, **common)
