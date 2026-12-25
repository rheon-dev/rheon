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
    emit_radius: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Exponentially weighted k-means clustering over numeric feature columns.

    Use it to assign each row out-of-sample to one of a fixed number of roughly
    spherical clusters whose centers track the stream. Use :func:`gmm` for elliptical
    clusters with soft probabilities, :func:`micro` for arbitrary shapes or unknown
    cluster counts, and :func:`hmm` when regime membership depends on the prior row.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group``) are documented in :mod:`rheon.spec`. This model takes
    ``features`` and no ``targets``, ignores ``fit_intercept``, and refuses residual
    diagnostics. This model's own parameters:

    ``features``
        Non-empty list of numeric feature columns to cluster. Required.
    ``n_clusters``
        Number of cluster centers, from 1 to 65,536. Required unless ``centers`` is
        passed (which sets ``n_clusters = len(centers)``).
    ``warm_rows``
        Learned rows buffered before seeding centers (at least ``n_clusters``; default
        ``max(500, n_clusters)``). Buffered rows are capped at 256 MiB by default, or
        replaced directly by an explicit ``max_state_bytes`` (whether smaller or larger).
        Refused alongside ``warm_span`` or fixed ``centers``.
    ``init``
        Seeding algorithm run once warm-up ends: ``"lloyd"`` (default, best of 10
        weighted ``"k-means++"`` starts refined by Lloyd passes), ``"k-means++"``
        (greedy k-means++ matching scikit-learn), ``"farthest"`` (Gonzalez), or
        ``"first"`` (first ``n_clusters`` distinct rows). Refused with fixed ``centers``.
    ``seed``
        Non-negative random seed for ``"lloyd"`` and ``"k-means++"``. Default ``None``
        uses ``0``. Refused with fixed ``centers``.
    ``update_every_rows``
        Learned rows accumulated into per-center sums before moving centers (at least
        1). Default ``1`` steps sequentially on every row; larger values apply periodic
        grouped center moves. Refused with fixed ``centers``.
    ``split_merge``
        Merge threshold as a multiple of summed center radii (finite and non-negative;
        default ``0.5``) allowing a redundant center to reallocate onto new clusters of
        far rows. Setting ``0`` disables both split-merge and outlier holding. Refused
        with fixed ``centers``.
    ``split_merge_every_rows``
        Learned rows between split-merge and dead-center checks (at least 1; default
        ``100``). Refused with fixed ``centers``.
    ``dead_frac``
        Weight threshold in ``[0, 0.5)`` for reallocating vanished clusters whose weight
        falls below ``dead_frac * weight_sum / n_clusters`` (default ``0.05``, or ``0``
        when ``split_merge=0``; positive values refused when ``split_merge=0``). Refused
        with fixed ``centers``.
    ``standardize``
        Measure distances in units of each feature's exponentially weighted standard
        deviation while keeping center coordinates in raw feature units. Defaults to
        ``True`` when fitting, and ``False`` when fixed ``centers`` are supplied.
    ``scale_floor``
        Minimum variance floor as a fraction of each feature's long-run variance under
        ``standardize=True`` (finite and non-negative; default ``0.1``, ``0`` disables).
        Refused when ``standardize=False``.
    ``warm_span``
        Warm-up span replacing ``warm_rows`` (requiring at least ``n_clusters`` learned
        rows), in clock units (or a duration such as ``"1h"`` on a temporal clock).
        Checked live against ``max_state_bytes`` (default 256 KiB when omitted). Refused
        alongside ``warm_rows`` or fixed ``centers``. Default ``None``.
    ``update_every``
        Clock cadence for moving centers alongside ``update_every_rows`` (whichever
        arrives first), in clock units (or a duration on a temporal clock; ``0`` every
        row). Refused with fixed ``centers``. Default ``None``.
    ``split_merge_every``
        Clock cadence for split-merge checks alongside ``split_merge_every_rows``
        (whichever arrives first), in clock units (or a duration on a temporal clock;
        ``0`` every row). Refused with fixed ``centers``. Default ``None``.
    ``centers``
        Fixed finite coordinates (``n_clusters`` rows of ``len(features)``) used to
        assign rows without learning. Implies ``learn=False``, defaults ``standardize``
        to ``False`` and ``min_weight`` to ``0``, and refuses all seeding and learning
        options. Default ``None``.
    ``learn``
        Must be ``False`` (or omitted) when ``centers`` is given, and cannot be
        ``False`` without ``centers``. Default ``None``.
    ``emit_distances``
        Emit per-center distances ``dist_0`` through ``dist_<n_clusters - 1>`` in the
        active metric. Default ``False``.
    ``emit_inertia``
        Emit ``inertia``, the pre-row exponentially weighted sum of squared distances to
        the nearest center (matching ``-KMeans.score`` only with fixed ``centers``,
        no decay, and ``standardize=False``). Default ``False``.
    ``emit_radius``
        Emit ``radius``, ``cluster_weight``, ``dist_scaled`` and ``far``, which read the
        row's distance against the spread of its cluster and of the typical cluster. Default
        ``False``.
    ``max_state_bytes``
        Optional per-group byte cap. Under ``warm_rows``, explicitly setting
        ``max_state_bytes`` replaces the 256 MiB default warm-up cap directly (both
        above and below 256 MiB); under ``warm_span``, it replaces the 256 KiB default.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row.
    `docs/OUTPUTS.md#kmeans
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#kmeans>`_ lists every
    field's type and null conditions:

    ``cluster``
        Nearest center index (``i64``) read before learning the row, or null while
        seeding or withheld.
    ``dist``, ``dist_second``
        Distance to the nearest and second-nearest centers (``dist_second`` null when
        ``n_clusters == 1``), in standardized units under ``standardize=True`` or raw
        feature units otherwise.
    ``dist_<j>``
        Emitted when ``emit_distances=True``: distance to each center ``j``.
    ``inertia``
        Emitted when ``emit_inertia=True``: pre-row exponentially weighted sum of
        squared distances to the nearest center.
    ``radius``, ``cluster_weight``
        Emitted when ``emit_radius=True``: the radius of the row's cluster ``r_j``, the
        root of its exponentially weighted mean squared distance from its center (in the
        units of ``dist``), and the weight ``n_j`` of the rows it was learned from, before
        the row and before its decay, as ``weight_sum`` is.
    ``dist_scaled``
        Emitted when ``emit_radius=True``: ``dist / radius``, the row's distance in its
        own cluster's radii; null where the cluster has no spread (``radius`` 0: one row,
        identical rows, or fixed ``centers``, which learn none).
    ``far``
        Emitted when ``emit_radius=True``: whether the row is beyond the cut that keeps a
        row out of its cluster, which reads the typical cluster's radius rather than the
        row's own. Null while there is no cut: until a cluster has learned 10 rows with a
        spread, and throughout under ``split_merge=0``, which holds no row out.
    ``weight_sum``
        Decayed accumulated weight before the current row and before its decay.
    ``settled_frac``
        Progress toward steady state under decay before the row, or null without decay.
    ``withheld_reason``
        Standard readiness field (:mod:`rheon.spec`), reporting
        ``"below_min_settled_frac"``, ``"below_min_weight"``, or ``"below_warm_rows"``
        until ready.
    ``coef``
        Post-row center coordinates flattened cluster-major (``n_clusters * len(features)``).
        Named by :func:`coef_index` with ``cluster`` and ``term``.

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``targets`` is passed.
    - ``ValueError`` for empty ``features``; missing or out-of-range ``n_clusters``
      (outside ``1..65536``); ``warm_rows < n_clusters`` or exceeding the warm-up byte
      cap; unknown ``init`` or negative ``seed``; invalid cadences, ``warm_span``,
      ``split_merge``, ``dead_frac``, or ``scale_floor``; conflicting ``centers`` /
      ``learn`` / seeding options; or refused residual diagnostics.

    .. rubric:: Update equation

    With feature vector ``x``, row weight ``w``, step decay
    ``λ = 0.5 ** (Δclock / half_life)``, and each center ``(c_j, n_j)``:

    .. code-block:: text

        j*    = argmin_j ||x - c_j||**2             (standardized or raw metric)
        n'_i  = λ * n_i                             (every center i != j*)
        n'_j* = λ * n_j* + w
        c'_j* = (λ * n_j* * c_j* + w * x) / n'_j*

    Far rows are held for split-merge without moving ``c_j*`` or ``n_j*``. When
    ``update_every_rows > 1`` or ``update_every`` is set, per-center weight and sum
    buffers accumulate until the cadence fires.

    Each cluster keeps a radius², the weighted mean of its learned rows' squared
    distances ``d²`` (each to the center before that row), and ``emit_radius`` reads it
    with the cut against the typical radius² ``R̃``, the mean of the clusters' radii²
    leaving out the largest:

    .. code-block:: text

        r2'_j*       = r2_j* + (w / n'_j*) * (d² - r2_j*)     (a row that is not far)
        radius       = sqrt(r2_j*)
        dist_scaled  = dist / radius                          (null where r2_j* = 0)
        far          = d² > (1 + 4 * sqrt(2 / p)) * R̃         (p features)

    ``dist_scaled`` reads the cluster's own radius and ``far`` the typical one. For a
    round Gaussian cluster in the active metric, ``dist_scaled**2`` is close to an
    ``F(p, p·m)`` draw: the row's ``χ²_p / p`` over the radius' own ``χ²_{p·m} / (p·m)``,
    where ``m`` is the cluster's effective number of rows, ``(Σw)² / Σw²``. That is
    ``cluster_weight`` itself for unit weights without decay, and about ``(1 + λ)``
    times it under a per-row decay ``λ``, near twice it at long half-lives. So
    ``scipy.stats.f.sf(dist_scaled**2, p, p * m)`` is the row's tail probability, which
    carries the radius' own uncertainty: a cluster of few rows is read against a wide
    ``F``, not withheld. On Gaussian mixtures of 2 to 5 features the share of rows
    below a level of 0.01, 0.05 or 0.1 is 1.03 to 1.13 times the level. Over a
    cluster's first few rows its radius runs short, since the row that placed the
    center added no distance, and ``F(p, p·(m - 1))`` is the closer reference there.

    .. rubric:: Examples

    This example clusters 4,000 rows drawn around two planted centers and prints each
    recovered center beside the truth:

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

    - :func:`gmm`, for elliptical Gaussian clusters with soft responsibilities.
    - :func:`micro`, for density clustering with unknown cluster count and noise flags.
    - :func:`hmm`, for temporal Gaussian regimes.
    - :func:`ew_class`, for supervised Gaussian classification.

    .. rubric:: Notes

    **Warm-up cap and lazy ageing.** Each buffered warm-up row stores its feature values,
    weight, and 24 bytes of metadata (48 bytes per row at 2 features). Without
    ``max_state_bytes``, ``warm_rows`` buffers cap at 256 MiB (and ``warm_span`` at
    256 KiB); setting ``max_state_bytes`` explicitly replaces that cap whether smaller
    or larger. Up to 512 buffered warm-up rows, decayed buffer weights multiply directly
    per row; past 512 warm-up rows, weight ageing switches to ``O(1)`` per-row lazy
    cumulative scaling flushed at seeding or save so large warm-ups avoid quadratic
    work. Once seeding finishes, the buffer is freed and steady-state memory stays
    ``O(n_clusters * len(features))``.

    **Seeding details.** ``"lloyd"`` runs 10 starts once per group (56–91 ms at 400
    features and 8 centers versus 3.9 ms for ``"k-means++"``), stopping any start at 300
    passes and recording it in :meth:`rheon.polars.ModelBank.solve_failures`.
    ``"first"`` waits past ``warm_rows`` if needed (up to ``max(warm_rows, 1000)`` rows)
    to collect ``n_clusters`` distinct rows.

    **Split-merge, dead centers, and scale floor.** Rows more than about four standard
    deviations of squared radius beyond their center are held as far rows rather than
    dragging centers. At each check, if ``n_clusters >= 3``, the closest pair sits
    within ``split_merge`` times their summed radii, and at least 3 far rows carrying 5%
    of recent weight have accumulated, the pair merges and the freed center moves to the
    far-row mean. Dead centers below ``dead_frac * weight_sum / n_clusters`` reallocate
    after ``log2(1 / dead_frac)`` half-lives (4.3 at ``0.05``); ``dead_frac`` stays below
    ``0.5`` to prevent cascading splits. Under ``standardize=True``, flooring variance
    at ``scale_floor`` times a feature's 8x-half-life variance prevents a quiet feature
    from producing unbounded distances when it moves again.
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
    if emit_radius is not False:
        model["emit_radius"] = emit_radius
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
    """Gaussian mixture model fitted one row at a time via online expectation-maximization.

    Use it when rows come from a fixed number of Gaussian clusters differing in weight,
    spread, or covariance orientation, emitting out-of-sample responsibilities and
    mixture log-density per row. Use :func:`kmeans` for hard spherical distances,
    :func:`micro` for arbitrary shapes, or :func:`hmm` when regimes persist across rows.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group``) are documented in :mod:`rheon.spec`. This model takes
    ``features`` and no ``targets``, ignores ``fit_intercept``, refuses residual
    diagnostics, and defaults ``min_weight`` to 0 because startup gates readiness (see
    Notes). Parameters follow scikit-learn's ``GaussianMixture``:

    ``features``
        Non-empty list of numeric feature columns to model. Required.
    ``n_components``
        Number of Gaussian mixture components (at least 1). Required.
    ``covariance_type``
        Component covariance form: ``"full"`` (default, full covariance per component),
        ``"diag"`` (diagonal variances per component), ``"spherical"`` (one scalar
        variance per component), or ``"tied"`` (one shared full covariance).
    ``reg_covar``
        Diagonal covariance floor keeping components positive definite: ``"scale"``
        (default) or a finite positive float (``None`` is refused). Under ``"scale"``,
        each feature gets ``1e-6`` times its startup buffer variance (or mean variance
        under ``"spherical"``), keeping startup and assignments equivariant to
        per-feature rescaling. A float uses scikit-learn's absolute units (``1e-6``
        matches scikit-learn's default).
    ``delta_bic``
        Minimum BIC improvement over ``n_components - 1`` required before startup opens
        (finite and non-negative; default ``10.0``, Kass and Raftery's very strong
        evidence; 6 is strong, 2 positive).
    ``n_init``
        Number of seeded k-means++ initializations run on each startup EM attempt,
        keeping the best identified fit (at least 1; default ``1``).
    ``seed``
        Non-negative random seed for startup k-means++ draws. Default ``None`` uses ``0``.
    ``max_iter``
        Maximum EM iterations per startup attempt (at least 1; default ``100``).
    ``tol``
        Startup EM convergence tolerance on mean log-likelihood change (finite and
        positive; default ``1e-3``).
    ``max_state_bytes``
        Maximum state size per group in bytes during startup (default ``262144``,
        256 KB; at most the bank's ``max_total_bytes``). Refused if the remaining buffer
        cannot hold the minimum rows needed to identify ``n_components`` components.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row,
    read before learning the row. `docs/OUTPUTS.md#gmm
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#gmm>`_ lists every
    field's type and null conditions:

    ``cluster``
        Index of the most responsible component (``i64`` from 0).
    ``loglik``
        Row log-density ``log f(x)`` under the mixture.
    ``dist``
        Mahalanobis distance from the row to ``cluster``'s component.
    ``p_<j>``
        Posterior responsibility of component ``j`` for the row, summing to 1.
    ``weight_sum``
        Decayed accumulated weight before the current row and before its decay.
    ``settled_frac``
        Progress toward steady state under decay before the row, or null without decay.
    ``withheld_reason``
        Standard readiness field (:mod:`rheon.spec`), reporting ``"below_warm_rows"``,
        ``"not_identified"``, ``"not_separated"``, ``"not_converged"``,
        ``"above_max_state_bytes"``, or ``"ill_conditioned"`` when withheld.
    ``coef``
        Post-row parameters per ``component<j>``: weight, feature means, and regularized
        covariance entries (``cov_<a>_<b>`` for ``"full"``/``"tied"``, ``var_<a>`` for
        ``"diag"``, ``var`` for ``"spherical"``). Named by :func:`coef_index`.

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``targets`` is passed.
    - ``ValueError`` for ``n_components < 1``, unknown ``covariance_type``, ``reg_covar``
      other than ``"scale"`` or a finite positive float (including ``None``), negative
      or non-finite ``delta_bic``, non-positive ``tol``, ``n_init < 1``, ``max_iter < 1``,
      ``max_state_bytes`` too small for the startup buffer or above ``max_total_bytes``,
      or refused residual diagnostics.

    .. rubric:: Update equation

    With feature vector ``x``, row weight ``w``, step decay
    ``λ = 0.5 ** (Δclock / half_life)``, and per-component weight ``W_j``, mean ``mu_j``,
    and covariance ``C_j`` (Cappé and Moulines 2009, mean form):

    .. code-block:: text

        pi_j      = W_j / sum_l W_l            Sigma_j = C_j + reg_covar_mat
        d2_j      = (x - mu_j)' Sigma_j**(-1) (x - mu_j)
        log rho_j = log pi_j - 0.5 * (k * log(2 * pi) + log det Sigma_j + d2_j)
        r_j       = exp(log rho_j) / sum_l exp(log rho_l)
        log f     = log sum_l exp(log rho_l)
        W'_j      = λ * W_j + w * r_j          d_j = x - mu_j
        mu'_j     = mu_j + (w * r_j / W'_j) * d_j
        C'_j      = (λ * W_j / W'_j) * (C_j + (w * r_j / W'_j) * d_j d_j')

    ``"diag"`` keeps only the diagonal, ``"spherical"`` uses ``tr(C_j) / k``, and
    ``"tied"`` maintains the pooled scatter directly without subtraction cancellation:

    .. code-block:: text

        W'   = sum_j W'_j
        C'_W = (λ * W / W') * C_W + sum_j (λ * W_j / W'_j) * (w * r_j / W') * d_j d_j'

    .. rubric:: Examples

    This example simulates two bivariate Gaussian clusters (65% and 35% weights) and
    prints the learned component weights and means:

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

    - :func:`kmeans`, for hard spherical assignments by distance.
    - :func:`hmm`, for Gaussian regimes with Markov transitions.
    - :func:`ew_class`, for supervised Gaussian classification.

    .. rubric:: Notes

    **Startup gates.** Before online EM starts, rows buffer up to ``max_state_bytes``
    and run offline EM whenever the buffer doubles (and when full, sliding newest rows
    and retrying each full buffer). Online stepping opens only when three checks pass
    simultaneously (no fixed row floor):

    1. *Identification* (``"not_identified"``): each component's Kish effective
       responsibility count ``(sum r)**2 / sum(r**2)`` exceeds its parameter count, and
       its covariance is positive definite without ``reg_covar``.
    2. *Separation* (``"not_separated"``): the ``n_components`` fit beats the
       ``n_components - 1`` fit by at least ``delta_bic`` on the buffer and by at least
       ``delta_bic / 2`` in out-of-sample log-density on rows added since the prior try.
    3. *Convergence* (``"not_converged"``): EM finishes below ``max_iter`` and the new
       fit improves on unseen rows since the prior try by at most ``3 * p / n`` for
       ``p`` free parameters and buffer Kish size ``n``.

    Once opened, components are ordered by descending weight (ties by first mean
    coordinate) and keep stable indices thereafter. If a decayed history underflows or
    a regularized covariance fails to factorize (``"ill_conditioned"``), the model
    resets to an empty buffer.

    **Memory and per-row cost.** Before startup, memory holds the parameters plus two
    kept fits (``24 * (3 * K + K * k + c)`` bytes) and buffered rows (``8 * (k + 1)``
    bytes each) within ``max_state_bytes``; high-dimensional ``"full"`` mixtures (for
    example, 20+ features) need a larger ``max_state_bytes`` for the startup buffer.
    After startup, per-row work is ``O(K * k**3)`` for ``"full"``,
    ``O(k**3 + K * k**2)`` for ``"tied"``, and ``O(K * k)`` for ``"diag"`` and
    ``"spherical"``.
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
    """Density-based clustering over numeric features by linking decayed micro-cluster summaries.

    Use it when the cluster count is unknown, cluster shapes are non-convex (rings,
    moons), outliers should be flagged, or clusters appear and fade over time. Use
    :func:`kmeans` for a fixed number of spherical clusters, or :func:`gmm` for soft
    elliptical mixtures.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group``) are documented in :mod:`rheon.spec`. This model takes
    ``features`` and no ``targets``, ignores ``fit_intercept``, and refuses residual
    diagnostics. This model's own parameters:

    ``features``
        Non-empty list of numeric feature columns to cluster. Required.
    ``eps``
        Maximum RMS radius per standardized coordinate (or raw unit when
        ``standardize=False``) for a micro-cluster summary; a summary absorbs a row only
        while its radius stays within ``eps * sqrt(p)`` for ``p`` features. Required,
        finite and positive (near ``0.07`` for 2D shapes, ``0.3`` for 20D Gaussians; see
        Notes to diagnose values that are too small or too large).
    ``beta_mu``
        Weight threshold establishing a summary (DenStream's potential micro-cluster),
        in multiples of the stream's mean row weight (finite and positive; default
        ``3.0``). Because this is DenStream's point density (DBSCAN's ``MinPts``), scale
        it with arrival rate: at half-life ``h`` and ``v`` rows per unit of the clock, a
        summary holding share ``s`` of the stream needs about ``1.44 * s * v * h``.
    ``max_clusters``
        Maximum number of live micro-cluster summaries kept per group (at least 1;
        default ``200``).
    ``prune_every``
        Clock cadence for dropping light summaries and relinking established summaries,
        in clock units (or a duration such as ``"10m"`` on a temporal clock; ``0`` every
        row). Runs alongside ``max_rows_between_prunes``, whichever arrives first.
        Default ``None``.
    ``max_rows_between_prunes``
        Maximum learned rows between prune-and-link passes (at least 1). Default ``100``
        when ``prune_every`` is omitted.
    ``macro_link``
        Single-linkage threshold ``L`` as a multiple of ``eps * sqrt(p)`` (finite and
        non-negative: ``0`` links nothing, ``2`` links touching summaries). Default
        ``None`` derives ``L`` at each prune from summary nearest-neighbor spacing (see
        Notes).
    ``standardize``
        Measure distances in units of each feature's exponentially weighted standard
        deviation. Default ``True``; ``False`` uses raw feature units. Until a feature
        has a variance, its distances are divided by 1, a number in its own units, so a
        second row in very small units joins the first row's summary. Rescale such
        features to the order of 1 if the opening rows matter.
    ``scale_floor``
        Minimum variance floor as a fraction of each feature's long-run variance under
        ``standardize=True`` (finite and non-negative; default ``0.1``, ``0`` disables).
        Refused when ``standardize=False``.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row, all
    read before learning the row. `docs/OUTPUTS.md#micro
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#micro>`_ lists every
    field's type and null conditions:

    ``cluster``
        Cluster ID (``i64``) of the nearest established summary, or null when no
        established summary accepts the row.
    ``dist``
        Distance to that summary's center (in standardized units under
        ``standardize=True``, or raw feature units otherwise).
    ``micro_id``
        Monotone ID (``i64``) of the micro-cluster summary receiving the row (or opened
        by it).
    ``outlier``
        ``True`` when no established summary accepts the row, ``False`` otherwise.
    ``n_clusters``, ``n_micro``
        Current counts of live linked clusters and live micro-cluster summaries
        (``i64``).
    ``weight_sum``
        Decayed accumulated weight before the current row and before its decay.
    ``settled_frac``
        Progress toward steady state under decay before the row, or null without decay.
    ``withheld_reason``
        Standard readiness field (:mod:`rheon.spec`), reporting
        ``"below_min_settled_frac"`` or ``"below_min_weight"`` when withheld. Rows before
        any summary is established are not withheld (``cluster`` is null and ``outlier``
        is ``True``).
    ``coef``
        Established summaries flattened as ``[id, label, n, radius, c_1, ..., c_p]`` per
        summary (variable length, so :func:`coef_index` does not apply).

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``targets`` is passed.
    - ``ValueError`` for empty ``features``; non-positive or non-finite ``eps`` or
      ``beta_mu``; ``max_clusters < 1`` or ``max_rows_between_prunes < 1``; negative or
      non-finite ``prune_every``, ``macro_link``, or ``scale_floor``; ``scale_floor``
      passed with ``standardize=False``; or refused residual diagnostics.

    .. rubric:: Update equation

    Each summary ``(n, c, nu2)`` tracks decayed weight, center, and mean squared radius
    against bound ``E = eps**2 * p`` using row features ``x``, weight ``w``, EW mean
    weight ``w_bar``, and decay ``λ = 0.5 ** (Δclock / half_life)``:

    .. code-block:: text

        n_i      <- λ * n_i                                        (every summary)
        r2(j, v)  = a * nu2_j + a * b * ||x - c_j||**2,   a = n_j / (n_j + v),  b = v / (n_j + v)
        j*        = nearest established summary with r2(j, w_bar) <= E,
                    else nearest non-established summary with r2(j, w_bar) <= E,
                    else open a new summary at x (evicting lightest if at max_clusters)
        nu2_j*   <- min(r2(j*, w), E)
        c_j*     <- c_j* + (w / (n_j* + w)) * (x - c_j*)
        n_j*     <- n_j* + w

    A summary becomes established once ``n >= beta_mu * w_bar`` and remains established
    until pruned. Admitting on ``w_bar`` keeps assignments invariant to uniform weight
    rescaling; weight-0 rows never learn or advance the clock.

    .. rubric:: Examples

    This example streams two blobs and adds a third at row 3,000, printing the
    discovered cluster counts before and after row 3,000 plus the late outlier rate:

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

    - :func:`kmeans`, for a fixed number of spherical clusters.
    - :func:`gmm`, for soft elliptical Gaussian mixtures.
    - :func:`hmm`, for temporal Gaussian regimes.

    .. rubric:: Notes

    **Diagnosing ``eps``.** If nearly every row flags ``outlier=True`` and ``cluster``
    stays null, ``eps`` is too small for summaries to reach ``beta_mu`` before pruning;
    increase ``eps``. If ``n_micro`` drops near the cluster count and separate clusters
    merge, ``eps`` is too coarse for the derived link distance; lower ``eps`` or set
    ``macro_link=2.0`` to link only touching summaries.

    **Pruning and single-linkage.** At each prune pass, established summaries below
    ``beta_mu * w_bar`` are dropped, and non-established summaries below
    ``xi(age) * w_bar`` are dropped using unrounded ``Tp = h * log2(beta_mu / (beta_mu - 1))``
    and ``xi(age) = (2**(-(age + Tp) / h) - 1) / (2**(-Tp / h) - 1)`` (skipped when
    decay is off or ``beta_mu <= 1``). Established summaries within distance ``L`` merge
    by single linkage and take the smallest summary ID in their chain as their cluster
    ID. When ``macro_link`` is omitted, ``L`` equals ``max(2 * eps * sqrt(p), 1.5 * q90)``,
    where ``q90`` is the 90th percentile nearest-neighbor distance among established
    summaries.

    **Scale floor.** As in :func:`kmeans`, flooring standardized variance at
    ``scale_floor`` times an 8x-half-life variance prevents a quiet feature from
    producing unbounded distances when activity resumes.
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
