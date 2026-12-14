"""The online kernel recursive least squares builder, :func:`krls`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common


@_checked
def krls(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    kernel: Literal["rbf", "laplacian", "poly", "linear"] = "rbf",
    gamma: float | None = None,
    scale_precision: float | None = None,
    scale_drift_factor: float | None = None,
    degree: int | None = None,
    coef0: float | None = None,
    ridge: float = 1.0,
    max_atoms: int | None = None,
    ald_threshold: float | None = None,
    window_rows: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    emit_n_atoms: bool = False,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Online kernel ridge regression in a reproducing kernel Hilbert space,
    fitted one row at a time.

    Use it when the relationship between the features and the target is smooth
    and nonlinear -- interactions, curves, radial patterns -- and a linear
    model such as :func:`ewridge` or :func:`rls` leaves structure in the
    residuals. Each row is predicted from the state before it arrives, then
    learned, so the row's own target never enters its own prediction.

    Two forgetting modes are supported:

    - **ALD dictionary mode** (the default, when neither ``window_rows`` nor
      ``window_size`` is set): keeps a bounded dictionary of up to
      ``max_atoms`` representative rows admitted by Engel's approximate linear
      dependence (ALD) criterion, and solves kernel ridge regression in the
      whitened subspace spanned by those atoms, optionally with exponential
      forgetting (``half_life`` or ``lam``).
    - **Sliding-window mode** (``window_rows`` or ``window_size``): keeps
      every positive-weight learned row inside the window and solves exact
      kernel ridge regression on those rows via a Givens-updated Cholesky
      factor, matching scikit-learn's ``KernelRidge(alpha=ridge)`` on the
      window's rows wherever the solve keeps a digit (*The digit limit*,
      below).

    .. rubric:: Parameters

    The stream parameters every builder takes, such as ``clock``, ``group``,
    ``weight``, ``fit_intercept``, ``embargo``, ``label_clock`` and the
    residual diagnostics, are in :mod:`rheon.spec`. ``half_life`` or ``lam``
    defaults to ``inf`` (no decay) when omitted; finite decay is supported in
    ALD mode and refused beside ``window_rows`` or ``window_size``.
    ``fit_intercept`` defaults to ``True``: the intercept is unpenalized,
    centered over the weighted rows in ALD mode and eliminated exactly in
    sliding-window mode. ``ridge`` is on the sum scale (matching
    ``sklearn.kernel_ridge.KernelRidge(alpha=ridge)``), so scaling every row
    weight by ``c`` scales the data term relative to ``ridge`` just as in
    ``KernelRidge(sample_weight=...)``. A row of weight 0 counts in no clock,
    adds no dictionary atom and enters no window, while still being scored.

    This model's own parameters:

    ``features``
        One or more feature columns. When ``gamma`` is left unset on a
        non-linear kernel, each feature is standardized by its own frozen
        spread so mixed feature units do not collapse the kernel; an explicit
        ``gamma`` acts in the features' raw units.
    ``kernel``
        Kernel family:

        - ``"rbf"`` (default): ``exp(-gamma * ||x - y||²)``
        - ``"laplacian"``: ``exp(-gamma * ||x - y||_1)``
        - ``"poly"``: ``(gamma * x'y + coef0) ** degree``
        - ``"linear"``: ``x'y``
    ``gamma``
        Inverse length scale for ``"rbf"`` and ``"laplacian"``, or inner
        product scale for ``"poly"``; finite and above 0. An explicit
        ``gamma`` acts in the features' raw units (matching scikit-learn's
        ``KernelRidge(gamma=gamma)``). Left unset, ``krls`` uses
        ``gamma = 1 / len(features)`` on per-feature standardized coordinates:
        ``(x_j - y_j) / s_j`` for ``"rbf"`` and ``"laplacian"`` and centered
        ``(x_j - c_j) / s_j`` for ``"poly"``, where ``c_j`` and ``s_j`` are
        each feature's frozen robust median and spread. Scales are learned
        from the opening positive-weight rows and frozen permanently once
        every non-constant feature meets ``scale_precision`` (a constant
        feature beside varying ones freezes with inverse scale ``0``),
        keeping the dictionary's kernel matrix consistent over the rest of the
        stream. Refused when ``kernel="linear"`` or beside ``scale_precision``
        or ``scale_drift_factor``.
    ``scale_precision``
        Target standard error of ``ln s_j`` at which per-feature scales freeze
        when ``gamma`` is unset; finite and above 0, default ``0.25``. During
        warm-up, each feature keeps bounded robust quantile sketches across
        dyadic blocks and freezes once the block-jackknife and serial-dependence
        uncertainty in ``ln s_j`` falls to ``scale_precision``. Using robust
        quantiles resists early outliers and rare indicator columns while
        waiting on persistent features until their stationary spread stabilizes.
        Opening rows before the freeze withhold predictions
        (``not_identified``, zero atoms admitted). Refused beside an explicit
        ``gamma`` or when ``kernel="linear"``.
    ``scale_drift_factor``
        Post-freeze feature variance-ratio threshold above which ``krls``
        emits a one-time :class:`~rheon.ReadinessWarning` when ``gamma`` is
        unset; above ``1.0`` or ``float("inf")`` to disable the warning,
        default ``4.0``. After scales freeze, a slow variance tracker monitors
        each active feature and warns once if any feature's tracked variance
        grows or shrinks past ``scale_drift_factor`` relative to its frozen
        scale. Refused beside an explicit ``gamma`` or when
        ``kernel="linear"``.
    ``degree``
        Polynomial degree for ``kernel="poly"``; integer at least 1, default
        ``3``. Refused for any other kernel.
    ``coef0``
        Non-negative polynomial offset for ``kernel="poly"``; finite and at
        least 0, default ``1.0``. Refused for any other kernel.
    ``ridge``
        Positive sum-scale ridge penalty ``r > 0`` (finite, default ``1.0``).
        Matches ``alpha`` in ``sklearn.kernel_ridge.KernelRidge``.
    ``max_atoms``
        Maximum number of dictionary atoms kept in ALD mode (integer at least
        1, default ``100``). Checked against ``max_state_bytes`` when the spec
        is built. Refused beside ``window_rows`` or ``window_size``.
    ``ald_threshold``
        Relative approximate linear dependence threshold in ``[0, 1)``
        (default ``1e-3``). A new row is admitted to the dictionary when the
        squared projection residual in kernel space exceeds
        ``ald_threshold * k(x, x)`` (a threshold of 0 is read as ``1e-12``)
        and its own rounding (*The digit limit*, below), and the dictionary
        has fewer than ``max_atoms`` atoms. Once it is
        full no row is admitted, and under a decay a stream that moves to a
        region no atom covers is fitted there by its projection on the old
        atoms, near the intercept under a radial kernel: set ``max_atoms``
        for the region the stream spans, or a window. A gap that forgets the
        whole history forgets the dictionary with it. Refused beside
        ``window_rows`` or ``window_size``.
    ``window_rows``
        Sliding window of the last this many positive-weight rows (integer at
        least 1). Checked against ``max_state_bytes`` when the spec is built.
        Refused beside ``window_size``, ``max_atoms``, ``ald_threshold``, or
        finite ``half_life`` / ``lam < 1``.
    ``window_size``
        Sliding window of the rows of the last this long on the clock: a
        finite positive number of the clock column's units (rows when the spec
        has no clock), or a duration on a temporal clock. Rows leave when they
        reach ``window_size`` old on the decayed clock (exact stamps). Because
        the data decides how many rows fall inside the span, state bytes are
        checked as rows arrive (see ``max_state_bytes``). Refused beside
        ``window_rows``, ``max_atoms``, ``ald_threshold``, or finite
        ``half_life`` / ``lam < 1``.
    ``closed``
        Which edge of ``window_size`` holds a row exactly that old, in Polars'
        words (``rolling_sum_by(closed=)``). ``"right"`` (default) keeps rows
        strictly less than ``window_size`` old; ``"both"`` keeps rows at most
        ``window_size`` old and is refused without ``window_size``.
    ``emit_n_atoms``
        When ``True``, add ``n_atoms`` (``Int64``) to the output struct: the
        dictionary size (or window size) before the row is learned. Default
        ``False`` (field omitted).
    ``max_state_bytes``
        Maximum bytes a group's state may hold. Default 256 KB (``262144``);
        at most the bank's ``max_total_bytes``. Checked at build time for ALD
        mode and
        ``window_rows``; checked per row under ``window_size``, raising one
        notice past half the cap and stopping with an error before exceeding
        the cap.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields
    in each row. `docs/OUTPUTS.md#krls
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#krls>`_
    gives each field's type and when it is null:

    ``pred_<t>``, ``resid_<t>``
        Per target: the kernel ridge prediction from the rows before this one,
        and ``y - pred_<t>`` where the target is present. Null before the
        first learned row (including opening rows teaching feature scales when
        ``gamma`` is unset), under ``window_size`` when every learned row has
        aged out of the window, and where the solve keeps no digit.
    ``weight_sum``
        Accumulated weight before the row (decayed in ALD mode, or the sum of
        weights inside the window).
    ``settled_frac``, ``withheld_reason``
        As every model reports them (:mod:`rheon.spec`); ``withheld_reason``
        is ``"not_identified"`` while feature scales are warming up (unset
        ``gamma``), before the first learned row, or when a clock window is
        empty, and ``"ill_conditioned"`` where the solve is past the digit
        limit (below).
    ``n_atoms``
        Added when ``emit_n_atoms=True`` (``Int64``): number of dictionary
        atoms or window rows before the row is learned; null on skipped rows.

    Plus any residual diagnostics switched on (``emit_sigma``,
    ``emit_zscore``, ``emit_metrics``, ``conformal``, ``resid_quantiles``,
    ``emit_autocorr``, ``emit_drift``, ``emit_calibration``, ``emit_breaks``,
    ``emit_specification``, ``emit_tails``, ``emit_feature_health``,
    ``emit_clocks``, ``emit_target_weight``, and ``emit_selected`` /
    ``emit_averaged`` over a ``half_life`` grid). ``krls`` has no linear
    ``coef`` vector, so ``coef_every``, ``emit_se_coef``, ``emit_robust_se``,
    ``emit_influence``, ``emit_error_inflation`` and ``max_error_inflation``
    are refused.

    .. rubric:: Raises

    As every builder does (:mod:`rheon.spec`); and ``ValueError`` naming the
    problem for an unknown ``kernel``, ``gamma`` / ``scale_precision`` /
    ``scale_drift_factor`` / ``degree`` / ``coef0`` on a kernel that does not
    take them, ``scale_precision`` or ``scale_drift_factor`` beside an explicit
    ``gamma``, non-positive or non-finite ``ridge``, ``gamma``, or
    ``scale_precision``, ``scale_drift_factor <= 1`` or ``NaN``,
    ``degree < 1``,
    ``coef0 < 0``, ``max_atoms < 1``, ``ald_threshold`` outside ``[0, 1)``,
    ``window_rows < 1``, non-positive or non-finite ``window_size``, both
    windows together, ``closed="both"`` without ``window_size``, ALD
    parameters or finite decay beside a window, ``max_state_bytes`` of 0, or a
    fixed configuration whose state exceeds ``max_state_bytes``.

    .. rubric:: The update

    **ALD mode** maintains a dictionary ``D = {d_1, ..., d_m}`` of at most
    ``max_atoms`` rows and the lower Cholesky factor ``L_D L_D' = K_DD`` of
    their Gram matrix. Every row ``x`` is mapped to whitened Nystrom
    coordinates ``psi(x) = L_D^-1 k_D(x)``. The squared residual norm in the
    RKHS is ``delta = k(x, x) - ||psi(x)||²``; when ``m < max_atoms`` and
    ``delta > ald_threshold * k(x, x)``, ``x`` is
    appended to ``D``, extending ``L_D`` by one row with diagonal
    ``sqrt(delta)`` and padding ``psi`` by one entry without dividing by
    ``delta``. The regularized normal equations in the whitened basis are:

    .. code-block:: text

        fit_intercept=False:  (S + r I) theta = b,    pred(x) = psi(x)' theta
        fit_intercept=True:   (S_c + r I) theta = b_c,
                              pred(x) = y_bar + (psi(x) - psi_bar)' theta

    where ``S = sum w_i psi_i psi_i'`` and ``b = sum w_i psi_i y_i`` (with
    weighted centering ``S_c = S - W psi_bar psi_bar'`` and
    ``b_c = b - W psi_bar y_bar``). A row learned before an atom joined has
    0 in that atom's coordinate (Engel's approximation, off by at most
    ``sqrt(ald_threshold · k(x, x))`` a coordinate). Without decay, the
    lower Cholesky factor ``L_s`` of ``S_c + r I`` is updated in ``O(m²)``
    per row by Givens rotations, with or without the intercept; under
    exponential decay ``S`` and ``b`` decay by ``d`` each step and refactor
    in ``O(m³/3)`` when needed. A factorization that fails (with a
    positive ridge, an overflow) withholds the prediction.

    **Sliding-window mode** maintains the exact lower Cholesky factor
    ``L_W L_W' = K_WW + r W^{-1}``, ``W`` the rows' weights, over the ``w`` rows
    currently inside the window. Dropping the oldest row performs a row/column
    deletion via orthogonal Givens rotations (an exact positive rank-1 update
    with no subtraction drift) in ``O(w²)``; appending a new row extends
    ``L_W`` by one row in ``O(w²)``. With ``fit_intercept=True``, the
    unpenalized intercept is eliminated via the exact Schur complement on
    the ones vector before solving for the dual weights.

    **The digit limit.** A solve is read only where it keeps a digit. With
    ``m`` the system's order (the window's rows, or the atoms under a
    decay) and ``H`` the system scaled to a unit diagonal (``K_WW + r
    W^{-1}`` in a window, ``S + r I`` under a decay), the prediction is
    withheld where ``3 m γ_{3m+1} ‖H⁻¹‖₁ ≥ 1``, ``γ_n = n u / (1 − n u)``,
    ``u = 2⁻⁵³``: the condition at which a Cholesky solve's forward-error
    bound reaches the size of the solution, ``3.8e12`` at 16 rows and
    ``1.0e11`` at 100, the limit :func:`ewridge` reads too. ``‖H⁻¹‖₁`` is
    estimated from the factor by Hager's method, after two cheaper tests:
    the ridge alone holds a window inside the limit where every row's ``r /
    w`` is above ``2 √m / limit`` of its ``k(x, x) + r / w`` (and above the
    factor's own rounding), and a pivot at the limit's reciprocal of its
    diagonal is past it. Past the limit the prediction is null and
    ``withheld_reason`` is ``"ill_conditioned"``: the number would be noise,
    as the dual coefficients ``(y − fit) / r`` cancel against kernel values
    of ``k(x, x)``'s size (a linear kernel on a feature near ``1e10`` at
    ridge 1 read ``1e4`` standard deviations off). It happens where kernel
    values dwarf the ridge and the rows are nearly dependent, as for a
    linear or polynomial kernel on unscaled features (a linear kernel at
    the default ridge from features of a few times ``1e5`` over 100 rows):
    standardize the features, raise ``ridge``, fit a linear kernel with
    :func:`rls` or :func:`ewridge`, or leave out the window. A window's
    pivot at most ``4ε`` of its diagonal ``a = k(x, x) + r / w`` (``ε =
    2u``) carries no digit and is stored as ``max(r / w, 4ε a)``, its row
    scaled to that diagonal, so the row is kept and the window is withheld
    until a later drop lifts the pivot. In ALD mode a row is admitted only
    where ``delta`` also stands above its own rounding, ``max(64, m + 8) ε
    λ²``, with ``λ = sqrt(k(x, x)) + Σ_j |a_j| sqrt(k(d_j, d_j))`` and ``a =
    L_D^-T psi(x)``; a row it refuses is learned by its projection, and at
    the default threshold no admission moves.

    .. rubric:: Example

    This code fits a nonlinear sine-plus-quadratic surface online and compares
    its held-out predictions against the true values:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(0)
        n = 400
        x0 = rng.uniform(-2.0, 2.0, n)
        x1 = rng.uniform(-2.0, 2.0, n)
        y = np.sin(x0) + 0.5 * x1**2
        frame = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

        model = rp.spec.krls("k", targets=["y"], features=["x0", "x1"], ridge=0.01)
        out = rp.ModelBank([model]).fit_predict(frame).unnest("k")
        err = (out["resid_y"].tail(100) ** 2).mean()
        print(round(float(err), 4))

    .. code-block:: text

        0.0001

    .. rubric:: See also

    - :func:`ewridge`, for linear ridge regression with full coefficient
      diagnostics and leverage gates.
    - :func:`isotonic`, for nonparametric monotone calibration on one feature.
    - :func:`marginal`, for binned univariate curves per feature.
    """
    model: dict[str, Any] = {
        "type": "krls",
        "kernel": None if kernel == "rbf" else kernel,
        "gamma": gamma,
        "scale_precision": scale_precision,
        "scale_drift_factor": scale_drift_factor,
        "degree": degree,
        "coef0": coef0,
        "ridge": None if ridge == 1.0 else ridge,
        "max_atoms": max_atoms,
        "ald_threshold": ald_threshold,
        "window_rows": window_rows,
        "window_size": window_size,
        "closed": None if closed == "right" else closed,
        "emit_n_atoms": True if emit_n_atoms else None,
    }
    # Each absent when at its default, as the Rust spec skips it, so a bank
    # reports back the dict this made (`ModelBank.specs`).
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=list(features), **common)
