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
    """Online kernel ridge regression in a reproducing kernel Hilbert space.

    Use it when the target follows a smooth nonlinear function or interaction
    across several features that linear models such as :func:`ewridge` or
    :func:`rls` leave in residuals. Use :func:`hoeffding_tree_regressor` or
    :func:`amf_regressor` for sharp axis-aligned splits, or :func:`isotonic`
    for a monotone curve on one feature.

    .. rubric:: Parameters

    Shared stream parameters such as ``clock``, ``group``, ``weight``,
    ``fit_intercept``, ``embargo``, ``label_clock``, and residual diagnostics
    live in :mod:`rheon.spec`. ``half_life`` or ``lam`` defaults to
    ``float("inf")`` (no decay) and applies only in ALD dictionary mode, never
    beside ``window_rows`` or ``window_size``. ``fit_intercept`` defaults to
    ``True`` (unpenalized), zero-weight rows predict without learning or
    entering any dictionary or window, and any null target skips learning on
    all targets because they share one kernel factor.

    ``targets``
        One or more numeric target columns sharing one dictionary or window
        factor.
    ``features``
        One or more numeric feature columns. When ``gamma`` is omitted on a
        nonlinear kernel, each feature is standardized by its frozen robust
        spread; an explicit ``gamma`` acts in raw feature units.
    ``kernel``
        Kernel family: ``"rbf"`` (default, ``exp(-gamma * ||x - y||²)``),
        ``"laplacian"`` (``exp(-gamma * ||x - y||_1)``), ``"poly"``
        (``(gamma * x'y + coef0) ** degree``), or ``"linear"`` (``x'y``).
    ``gamma``
        Positive finite kernel scale in raw feature units (matching
        scikit-learn's ``KernelRidge(gamma=gamma)``), or ``None`` (default) to
        set ``gamma = 1 / len(features)`` on frozen robust standardized
        coordinates (``(x_j - y_j) / s_j`` for ``"rbf"`` and ``"laplacian"``,
        and median-centered ``(x_j - c_j) / s_j`` for ``"poly"``). Refused for
        ``kernel="linear"`` or beside ``scale_precision`` or
        ``scale_drift_factor``.
    ``scale_precision``
        Target standard error of ``ln s_j`` at which automatic per-feature
        scales freeze when ``gamma`` is omitted, finite and above ``0``.
        Default ``None`` (``0.25``). Opening rows before the freeze withhold
        predictions with ``not_identified`` and admit zero atoms; constant
        features beside varying ones pass through with inverse scale ``0``.
        Refused beside an explicit ``gamma`` or ``kernel="linear"``.
    ``scale_drift_factor``
        Post-freeze feature variance-ratio threshold above which ``krls`` emits
        a one-time :class:`~rheon.ReadinessWarning` when ``gamma`` is omitted.
        Must exceed ``1.0`` (pass ``float("inf")`` to disable); default
        ``None`` (``4.0``). Refused beside an explicit ``gamma`` or
        ``kernel="linear"``.
    ``degree``
        Polynomial degree for ``kernel="poly"``, integer at least ``1``.
        Default ``None`` (``3``); refused for other kernels.
    ``coef0``
        Non-negative finite offset for ``kernel="poly"``. Default ``None``
        (``1.0``); refused for other kernels.
    ``ridge``
        Positive finite sum-scale ridge penalty matching ``alpha`` in
        scikit-learn's ``KernelRidge``. Default ``1.0``.
    ``max_atoms``
        Maximum dictionary atoms kept in ALD mode, integer at least ``1``.
        Default ``None`` (``100``), checked against ``max_state_bytes`` when
        built. Refused beside ``window_rows`` or ``window_size``.
    ``ald_threshold``
        Relative approximate linear dependence threshold in ``[0, 1)`` for
        admitting new dictionary atoms in ALD mode (``0`` reads as ``1e-12``).
        Default ``None`` (``1e-3``). Refused beside ``window_rows`` or
        ``window_size``.
    ``window_rows``
        Exact sliding window holding the last this many positive-weight learned
        rows (integer at least ``1``), checked against ``max_state_bytes`` when
        built. Refused beside ``window_size``, ``max_atoms``,
        ``ald_threshold``, or finite decay.
    ``window_size``
        Exact sliding window in clock units (rows without a clock, or a
        duration on a temporal clock), expiring rows by exact clock stamps.
        State bytes are checked per row against ``max_state_bytes``. Refused
        beside ``window_rows``, ``max_atoms``, ``ald_threshold``, or finite
        decay.
    ``closed``
        Boundary rule for ``window_size``: ``"right"`` (default) keeps rows
        strictly younger than ``window_size``, while ``"both"`` includes rows
        at exact age ``window_size`` and is refused without ``window_size``.
    ``emit_n_atoms``
        When ``True``, add ``n_atoms`` (``Int64``) reporting pre-row dictionary
        or window size. Default ``False`` (omitted).
    ``max_state_bytes``
        Maximum packed state bytes per group. Default ``262144`` (256 KiB), at
        most the bank's ``max_total_bytes``. Checked at build time for ALD and
        ``window_rows``; checked per row under ``window_size``, warning once
        past half the cap and refusing before exceeding it.

    .. rubric:: Output

    One output column named after the spec holds a record of these fields on
    every row. See `docs/OUTPUTS.md#krls
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#krls>`_ for
    types and full null rules:

    ``pred_<t>``, ``resid_<t>``
        Per target: pre-row kernel ridge prediction and ``y - pred_<t>`` when
        the target is present. Null while scales warm up (omitted ``gamma``),
        before the first learned row, on an empty clock window, or when
        ill-conditioned.
    ``weight_sum``
        Accumulated weight before learning the row (decayed in ALD mode, or
        total weight inside the active window).
    ``settled_frac``, ``withheld_reason``
        Shared readiness fields (:mod:`rheon.spec`). ``withheld_reason`` reads
        ``not_identified`` during scale warm-up, before the first learned row,
        or on an empty window, and ``ill_conditioned`` past the conditioning
        limit.
    ``n_atoms``
        Present when ``emit_n_atoms=True`` (``Int64``): dictionary or window
        size before the row is learned; null on skipped rows.

    Residual diagnostics documented in :mod:`rheon.spec` apply (including
    ``emit_selected`` and ``emit_averaged`` over a ``half_life`` grid). Because
    ``krls`` has no linear ``coef`` vector, ``coef_every``, ``emit_se_coef``,
    ``emit_robust_se``, ``emit_influence``, ``emit_error_inflation``, and
    ``max_error_inflation`` are refused.

    .. rubric:: Raises

    ``TypeError``
        For invalid shared parameter types (:mod:`rheon.spec`).
    ``ValueError``
        For an unknown ``kernel``, kernel-specific parameters passed to an
        incompatible kernel, ``scale_precision`` or ``scale_drift_factor``
        beside an explicit ``gamma``, out-of-range numeric hyperparameters,
        both ``window_rows`` and ``window_size`` together, ``closed="both"``
        without ``window_size``, ALD options or finite decay beside a window,
        linear-only switches, or fixed state exceeding ``max_state_bytes``.

    .. rubric:: Update equation

    In **ALD dictionary mode**, let ``D = {d_1, ..., d_m}`` hold at most
    ``max_atoms`` rows with Cholesky factor ``L_D L_D' = K_DD``. Each row
    ``x`` maps to whitened Nystrom coordinates ``psi(x) = L_D^-1 k_D(x)`` with
    RKHS residual ``delta = k(x, x) - ||psi(x)||²``. When ``m < max_atoms`` and
    ``delta > max(ald_threshold, 1e-12) * k(x, x)`` (clearing floating-point
    roundoff), ``x`` joins ``D`` by extending ``L_D`` with diagonal
    ``sqrt(delta)``. With ``S = sum w_i psi_i psi_i'``,
    ``b = sum w_i psi_i y_i``, and weighted centered forms ``S_c``, ``b_c``:

    .. code-block:: text

        fit_intercept=False:  (S + r * I) theta = b,     pred(x) = psi(x)' theta
        fit_intercept=True:   (S_c + r * I) theta = b_c,
                              pred(x) = y_bar + (psi(x) - psi_bar)' theta

    In **sliding-window mode** (``window_rows`` or ``window_size``), the model
    maintains exact lower Cholesky factor ``L_W L_W' = K_WW + r * W^-1`` over
    the active positive-weight rows, appending new rows and evicting expiring
    rows via drift-free Givens rotations in ``O(w²)`` per row (eliminating an
    unpenalized intercept via Schur complement when ``fit_intercept=True``).

    .. rubric:: Examples

    Fit a nonlinear sine-plus-quadratic surface online and inspect tail MSE:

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

        0.0004

    .. rubric:: See also

    - :func:`ewridge`, for linear ridge regression with coefficient diagnostics
      and leverage gates.
    - :func:`hoeffding_tree_regressor`, for axis-aligned regression trees with
      linear leaves.
    - :func:`amf_regressor`, for aggregated Mondrian forests.
    - :func:`isotonic`, for 1-D monotone calibration.
    - :func:`marginal`, for binned univariate curves per feature.

    .. rubric:: Notes

    **Dyadic quantile scale freeze and drift check.** When ``gamma`` is
    omitted, each feature tracks up to 16 contiguous dyadic blocks of compact
    ``MiniDigest`` centroid sketches plus a consecutive-difference sketch
    (bounded ``O(k)`` state). Scales freeze permanently once every active
    feature's combined block-jackknife, lag-1 serial-dependence, and
    multi-scale horizon error in ``ln s_j`` drops to ``scale_precision``,
    using ``c_j = q50`` (centering ``"poly"``) and IQR-consistent
    ``s_j = (q75 - q25) / 1.34898`` (falling back to ``q95 - q05`` or median
    absolute deviation on sparse indicators). Constant features beside varying
    ones freeze with inverse scale ``0.0``; an all-constant stream stays
    ``not_identified``. Once frozen, sketches drop and a slow EWMA variance
    tracker monitors each active feature, emitting one
    :class:`~rheon.ReadinessWarning` if any feature's variance ratio exceeds
    ``scale_drift_factor``.

    **ALD steps and dictionary saturation.** Without decay, ALD advances the
    Cholesky factor of ``S_c + r * I`` in ``O(m²)`` per row by Givens
    rotations; under decay, ``S`` and ``b`` decay multiplicatively and refactor
    in ``O(m³ / 3)``. Once ``max_atoms`` fills, no new atom joins, so a
    drifting stream moving outside existing atoms projects near the intercept
    under radial kernels; increase ``max_atoms`` or use a sliding window. A gap
    that forgets all history clears the dictionary too.

    **Conditioning safeguard.** Every solve checks that the unit-diagonal
    scaled system ``H`` of order ``m`` satisfies
    ``3 * m * gamma_{3m+1} * ||H^-1||_1 < 1`` (matching :func:`ewridge`'s
    forward-error ceiling: ``3.8e12`` at 16 rows, ``1.0e11`` at 100),
    withholding as ``ill_conditioned`` past it. This mainly arises on
    ``"linear"`` or ``"poly"`` kernels with unscaled features whose kernel
    values dwarf ``ridge``; standardize features, increase ``ridge``, or use
    :func:`ewridge` / :func:`rls` for linear fits. In ALD mode, admission also
    requires ``delta`` to exceed ``max(64, m + 8) * eps * lam_norm²``.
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
