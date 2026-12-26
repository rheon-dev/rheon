"""The k-nearest-neighbor builders, :func:`knn_regressor` and
:func:`knn_classifier`: a part of :mod:`rheon.spec`, split from ``_spec.py``
to keep it under the repository's file-size cap. Import them from
:mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import _SKIPPED_WHEN_ABSENT, TargetList, _checked, _common
from rheon._spec_words import quoted

_WINDOW_KEYS = frozenset(
    {
        "n_neighbors",
        "weights",
        "metric",
        "scale",
        "window_rows",
        "window_size",
        "closed",
        "max_state_bytes",
    }
)

_SKIPPED_WHEN_ABSENT["knn_regressor"] = _WINDOW_KEYS | {
    "aggregation",
    "kernel",
    "epsilon",
    "degree",
    "smoothing",
}
_SKIPPED_WHEN_ABSENT["knn_classifier"] = _WINDOW_KEYS


def _window(
    n_neighbors: int,
    weights: str,
    metric: str,
    scale: list[float] | None,
    window_rows: int | None,
    window_size: float | Duration | None,
    closed: str,
) -> dict[str, Any]:
    """The settings both builders share, each absent at its default."""
    return {
        "n_neighbors": None if n_neighbors == 5 else n_neighbors,
        "weights": None if weights == "uniform" else weights,
        "metric": None if metric == "euclidean" else metric,
        "scale": None if scale is None else [float(s) for s in scale],
        "window_rows": window_rows,
        "window_size": window_size,
        "closed": None if closed == "right" else closed,
    }


@_checked
def knn_regressor(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    n_neighbors: int = 5,
    weights: Literal["uniform", "distance"] = "uniform",
    metric: Literal["euclidean", "manhattan"] = "euclidean",
    scale: list[float] | None = None,
    aggregation: Literal["mean", "rbf"] = "mean",
    kernel: Literal[
        "linear",
        "thin_plate_spline",
        "cubic",
        "quintic",
        "multiquadric",
        "inverse_multiquadric",
        "inverse_quadratic",
        "gaussian",
    ]
    | None = None,
    epsilon: float | None = None,
    degree: int | None = None,
    smoothing: float | None = None,
    window_rows: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """k nearest neighbors regression over a window of learned rows.

    Use it for a nonlinear, local estimate that adapts as fast as its window
    turns over: each target is the weighted mean of its ``n_neighbors``
    nearest rows in the window, or the radial basis interpolant through
    them (``aggregation="rbf"``). Each row's estimate equals scikit-learn's
    ``KNeighborsRegressor`` fitted on the window's rows before it, and
    river's ``KNNRegressor`` over a row window. A window, which bounds the
    state and the search, is required; use :func:`krls` for a smooth kernel
    fit of every row, or :func:`ewridge` for a linear one.

    .. rubric:: Parameters

    Shared stream parameters (``clock``, ``half_life``, ``lam``, ``gap_cap``,
    ``group``, ``weight``, ``min_weight``, and diagnostics) are documented in
    :mod:`rheon.spec`. Omitting ``half_life`` and ``lam`` weighs every row in
    the window alike, as scikit-learn does; a ``half_life`` multiplies each
    neighbor's weight by its decay. Weight-``0`` rows and null targets are
    predicted without entering the window (a row whose targets are all null
    takes a slot, and is no neighbor of any target).

    ``targets``
        Target columns, each estimated from its own neighbors: the rows of
        the window where it is not null.
    ``features``
        Feature columns the distance is taken on, at least one.
    ``n_neighbors``
        The neighbors an estimate reads, at least ``1``. A target with fewer
        rows in the window is withheld as ``below_warm_rows``. Default ``5``.
    ``weights``
        ``"uniform"`` (the default) weighs each neighbor by its row weight;
        ``"distance"`` also by the inverse of its distance, and a neighbor at
        distance ``0`` takes the whole estimate (scikit-learn's rule).
    ``metric``
        ``"euclidean"`` (the default) or ``"manhattan"``, on the scaled
        features.
    ``scale``
        One positive scale a feature, its difference divided by it. Default
        ``None``: each feature's weighted standard deviation over the window,
        read at the row (``1`` for a feature constant in the window), so a
        feature in large units does not decide the neighbors alone.
    ``aggregation``
        ``"mean"`` (the default) or ``"rbf"``: scipy's
        ``RBFInterpolator(neighbors=n_neighbors)`` on the scaled features,
        refused beside ``weights="distance"`` or ``metric="manhattan"``.
    ``kernel``
        The RBF's kernel, scipy's names: ``"thin_plate_spline"`` (the
        default), ``"linear"``, ``"cubic"``, ``"quintic"``,
        ``"multiquadric"``, ``"inverse_multiquadric"``,
        ``"inverse_quadratic"`` or ``"gaussian"``. Only with
        ``aggregation="rbf"``, as are the three below.
    ``epsilon``
        The kernel's shape parameter, positive. Required for the last four
        kernels; default ``1`` for the first four, which it does not change.
    ``degree``
        The degree of the polynomial added to the kernel, at least the
        kernel's least (``1`` for the thin-plate spline and cubic, ``2`` for
        quintic, ``0`` for linear and multiquadric, ``-1``, none, for the
        rest). Default that least, or ``0`` where it is ``-1``.
    ``smoothing``
        Non-negative ridge on the kernel's diagonal; ``0`` (the default)
        interpolates every neighbor. A neighbor's smoothing is divided by
        its weight relative to the neighbors' mean.
    ``window_rows``
        Keep the last ``window_rows`` rows of positive weight, at least
        ``n_neighbors``. The window's bytes are checked against
        ``max_state_bytes`` when the spec is built. One of ``window_rows`` and
        ``window_size`` is required, not both.
    ``window_size``
        Keep the rows within this age in clock units (rows without a
        ``clock``, or a duration on a temporal clock). Checked live against
        ``max_state_bytes``. Under ``label_clock`` a row learned late sits
        in the window at its own time.
    ``closed``
        ``"right"`` (the default, a row exactly ``window_size`` old has left)
        or ``"both"`` (it is kept), as Polars' ``rolling_mean_by(closed=)``;
        refused without ``window_size``.
    ``max_state_bytes``
        Maximum state size per group in bytes, default ``262_144`` (256 KB),
        at most the bank's ``max_total_bytes``. Under ``window_size`` a row
        past half of it is warned of once, and a row that would pass it is
        refused, naming the cap; resuming under a larger cap goes on.

    .. rubric:: Output

    One output column named after the spec, holding these fields per row,
    all read before the row is learned (see `docs/OUTPUTS.md#knn_regressor
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#knn_regressor>`_
    for types and null rules):

    ``pred_<t>``
        The estimate of target ``<t>``. Null while the window holds fewer than
        ``n_neighbors`` rows with the target, or where the RBF's system has no
        single solution (two neighbors at one point without smoothing).
    ``resid_<t>``
        Observed target minus ``pred_<t>``.
    ``weight_sum``
        The window's weight before the row, decayed to it.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`): ``"below_warm_rows"`` with
        too few neighbors, ``"not_identified"`` for a singular RBF system.

    .. rubric:: Raises

    Raises standard spec validation errors (:mod:`rheon.spec`), plus
    ``ValueError`` when no window or both windows are given,
    ``n_neighbors < 1``, ``window_rows < n_neighbors``, ``scale`` does not hold
    one positive finite value a feature, an RBF setting is given without
    ``aggregation="rbf"``, ``epsilon`` is missing for a kernel that needs it,
    ``degree`` is below the kernel's least, the RBF has more polynomial terms
    than neighbors, or the window's bytes pass ``max_state_bytes``.

    .. rubric:: Update equation

    For the row's features ``x``, the window's rows ``(x_i, y_i, w_i)`` of age
    ``a_i``, and scales ``s_j``:

    .. code-block:: text

        omega_i = w_i * 0.5 ** (a_i / half_life)          (w_i without a decay)
        d_i     = sqrt(sum_j ((x_j - x_ij) / s_j) ** 2)     (sum_j |x_j - x_ij| / s_j, manhattan)
        N       = the n_neighbors rows of least d_i where y_it is present,
                  ties to the row earlier in the window
        v_i     = 1 (uniform), 1 / d_i (distance; 1 at d_i = 0 and 0 elsewhere then)
        pred_t  = sum_{i in N} omega_i v_i y_it / sum_{i in N} omega_i v_i

    Under ``aggregation="rbf"``, with ``z = x / s``, ``phi`` the kernel,
    ``p_l`` the monomials up to ``degree`` of the neighbors' features
    centered on their midrange and divided by their half range:

    .. code-block:: text

        [K + diag(lambda)  P] [c]   [y]      K_ik = phi(epsilon * ||z_i - z_k||)
        [P'                0] [b] = [0]      lambda_i = smoothing * mean(omega) / omega_i
        pred_t  = sum_i c_i phi(epsilon * ||z - z_i||) + sum_l b_l p_l(z)

    .. rubric:: Examples

    A ring a linear fit cannot follow, read by its five nearest rows in a
    window of 2,000:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(5)
        x0, x1 = rng.uniform(-2.0, 2.0, (2, 20_000))
        y = np.sin(x0**2 + x1**2) + rng.normal(0.0, 0.1, 20_000)
        frame = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

        knn = rp.spec.knn_regressor(
            "knn", targets=["y"], features=["x0", "x1"], window_rows=2_000
        )
        out = rp.ModelBank([knn]).fit_predict(frame).unnest("knn")
        rmse = out["resid_y"].tail(10_000).pow(2).mean() ** 0.5
        print(f"tail RMSE: {rmse:.3f}")

    .. code-block:: text

        tail RMSE: 0.131

    .. rubric:: See also

    - :func:`knn_classifier` for classes.
    - :func:`krls` for a kernel regression of every row.
    - :func:`marginal` for a curve of one feature.

    .. rubric:: Notes

    **Cost and memory.** Each row scans the ``W`` window rows in ``O(W p)``
    time (including two passes for window standard deviations when
    ``scale=None``; passing explicit ``scale=[...]`` avoids those passes) and
    selects each target's neighbors in ``O(W)``. Default ``aggregation="mean"``
    averages neighbors in ``O(n_neighbors)``, whereas ``aggregation="rbf"``
    adds a dense ``O((n_neighbors + m)^3)`` solve for the ``m`` polynomial
    terms. State stores ``8 (p + t + 1)`` bytes per window row for ``t``
    targets, plus 32 bytes per row for timestamps under ``window_size`` (192 KB
    or 256 KB for 2,000 rows, 10 features, and 1 target).
    """
    model: dict[str, Any] = {
        "type": "knn_regressor",
        **_window(n_neighbors, weights, metric, scale, window_rows, window_size, closed),
        "aggregation": None if aggregation == "mean" else aggregation,
        "kernel": kernel,
        "epsilon": epsilon,
        "degree": degree,
        "smoothing": smoothing,
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)


@_checked
def knn_classifier(
    name: str,
    *,
    features: list[str],
    label: str,
    classes: list[str],
    n_neighbors: int = 5,
    weights: Literal["uniform", "distance"] = "uniform",
    metric: Literal["euclidean", "manhattan"] = "euclidean",
    scale: list[float] | None = None,
    window_rows: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """k nearest neighbors classification over a window of learned rows.

    Use it for class probabilities that follow a boundary of any shape and
    adapt as fast as the window turns over: each class's share of the
    ``n_neighbors`` nearest labeled rows' weight. Each row's estimate equals
    scikit-learn's ``KNeighborsClassifier`` fitted on the window's rows
    before it. A window is required; use :func:`ew_class` for Gaussian
    classes, or :func:`amf_classifier` for a forest over every row.

    .. rubric:: Parameters

    Shared stream parameters are documented in :mod:`rheon.spec`; ``label``
    takes the place of ``targets``. Omitting ``half_life`` and ``lam`` weighs
    every row in the window alike. Weight-``0`` rows are predicted without
    entering the window; a row with a null label takes a slot and is no
    neighbor.

    ``features``
        Feature columns the distance is taken on, at least one.
    ``label``
        Column holding each row's class, read as text.
    ``classes``
        At least two unique, non-empty class names, in the order the
        ``p_<class>`` fields are written. A value outside them is refused,
        naming the row.
    ``n_neighbors``, ``weights``, ``metric``, ``scale``
        As :func:`knn_regressor`'s: the neighbors read (default ``5``), their
        distance weight (``"uniform"`` or ``"distance"``), the metric
        (``"euclidean"`` or ``"manhattan"``), and the features' scales
        (default the window's own standard deviations).
    ``window_rows``, ``window_size``, ``closed``, ``max_state_bytes``
        The window and its cap, as :func:`knn_regressor`'s.

    .. rubric:: Output

    One output column named after the spec, holding these fields per row,
    read before the row is learned (see `docs/OUTPUTS.md#knn_classifier
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#knn_classifier>`_):

    ``class``
        The class of the largest share (the earliest in ``classes`` on a
        tie), an ``Enum`` of ``classes``. Null while the window holds fewer
        than ``n_neighbors`` labeled rows.
    ``p_<class>``
        Each class's share of the neighbors' weight, summing to ``1``.
    ``weight_sum``
        The window's weight before the row, decayed to it.
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`).

    .. rubric:: Raises

    ``TypeError``
        For ``targets`` (pass ``label`` instead) or invalid shared parameter
        types (:mod:`rheon.spec`).
    ``ValueError``
        For fewer than two ``classes``, duplicate or empty class names, no
        window or both, ``window_rows < n_neighbors``, a ``scale`` that does
        not hold one positive value a feature, or a window whose bytes pass
        ``max_state_bytes``.

    .. rubric:: Update equation

    With ``omega_i``, ``d_i``, ``v_i`` and the neighbors ``N`` (the labeled
    rows of least distance) as :func:`knn_regressor` defines them:

    .. code-block:: text

        p_c   = sum_{i in N, y_i = c} omega_i v_i / sum_{i in N} omega_i v_i
        class = argmax_c p_c, the first in classes on a tie

    .. rubric:: Examples

    Two interleaved half-moons, read by their seven nearest rows:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(11)
        t = rng.uniform(0.0, np.pi, 20_000)
        upper = rng.uniform(0.0, 1.0, 20_000) < 0.5
        x0 = np.where(upper, np.cos(t), 1.0 - np.cos(t)) + rng.normal(0.0, 0.15, 20_000)
        x1 = np.where(upper, np.sin(t), 0.5 - np.sin(t)) + rng.normal(0.0, 0.15, 20_000)
        lab = np.where(upper, "upper", "lower")
        frame = pl.DataFrame({"x0": x0, "x1": x1, "lab": lab})

        knn = rp.spec.knn_classifier(
            "knn", features=["x0", "x1"], label="lab", classes=["lower", "upper"],
            n_neighbors=7, window_rows=2_000,
        )
        out = rp.ModelBank([knn]).fit_predict(frame).unnest("knn")
        hit = out["class"].cast(pl.String).tail(10_000) == pl.Series(lab[-10_000:])
        print(f"tail accuracy: {hit.mean():.3f}")

    .. code-block:: text

        tail accuracy: 0.988

    .. rubric:: See also

    - :func:`knn_regressor` for numbers, and the cost and memory of both.
    - :func:`ew_class` for Gaussian classes under a decay.
    """
    if "targets" in common:
        msg = (
            f"spec {quoted(name)}: knn_classifier() takes no targets, since label names the "
            "column of its classes. Pass that column as label, and leave out targets."
        )
        raise TypeError(msg)
    model: dict[str, Any] = {
        "type": "knn_classifier",
        "classes": classes,
        **_window(n_neighbors, weights, metric, scale, window_rows, window_size, closed),
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=[label], features=list(features), **common)
