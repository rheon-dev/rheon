"""The streaming principal components' builder, :func:`pca`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from typing import Any, Literal, Unpack

from rheon._kwargs import CommonKwargs
from rheon._spec import _checked, _common, _mirror_target


@_checked
def pca(
    name: str,
    *,
    features: list[str],
    n_components: int | None = None,
    method: Literal["svd", "ccipca", "oja"] = "svd",
    learning_rate: float | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Principal components of feature columns learned one row at a time.

    Use it to track leading directions, explained variances, and row projections when
    keeping a full ``k x k`` covariance matrix per group is too large. Each row's
    components and projections are computed before learning that row, so they remain
    out-of-sample. Use :func:`ew_cov` with ``pca`` for exact components on a few hundred
    columns or under a hard window.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``half_life``, ``gap_cap``,
    ``min_weight``, and ``group``) are documented in :mod:`rheon.spec`. This model takes
    no ``targets``, ignores ``fit_intercept``, and refuses residual diagnostics and
    coefficient switches (``coef_every``, ``max_rows_between_coefs``). ``min_weight``
    defaults to 0 because each direction waits for a gap test of its own (see Notes).
    This model's own parameters:

    ``features``
        Columns whose principal components are tracked. Required and non-empty. They are
        not standardized: the components are of the covariance, so a column in large
        units dominates them. Scale the columns to comparable units first.
    ``n_components``
        Number of components to emit, between 1 and ``len(features)``. Default ``None``,
        which chooses 2 components (or 1 for a single feature). One extra internal
        direction is kept when room permits to test separation against the last emitted
        component.
    ``method``
        Streaming algorithm: ``"svd"`` (default, incremental SVD exact while data rank
        stays within kept directions), ``"ccipca"`` (candid covariance-free incremental
        PCA), or ``"oja"`` (Oja's stochastic rule). The last two approximate the
        subspace at a rate governed by eigenvalue gaps.
    ``learning_rate``
        Step-size gain for ``method="oja"``, finite and positive. Default ``None``
        (resolves to ``4.0`` under ``"oja"``). Refused under ``"svd"`` and ``"ccipca"``.
        Wider streams need a larger gain so the convergence gate in Notes can pass.
    ``max_state_bytes``
        Maximum state size per group in bytes, checked when building the spec (at least
        1 and at most the bank's ``max_total_bytes``). Default ``262144`` (256 KB); see
        Notes for the exact byte formula.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields per row,
    read before learning that row. `docs/OUTPUTS.md#pca
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#pca>`_ lists every
    field's type and null conditions. For each component ``j`` starting at 0:

    ``pc<j>_var``
        Explained variance along component ``j``, scaled by Bessel's correction
        ``n / (n - 1)`` using Kish's effective count ``n`` (matching scikit-learn's
        ``explained_variance_`` at unit weights). Written once ``n > j + 1``, the
        effective rows that a ``j``-th variance above 0 takes.
    ``pc<j>_share``
        Component ``j``'s share of total column variance, written with ``pc<j>_var``.
    ``pc<j>_loading_<feature>``
        Unit loading of component ``j`` on each feature, written while the component is
        told apart from its neighbors (see Notes).
    ``pc<j>_score``
        Row projection ``e_j . (x - m)`` computed from the pre-row mean and loading,
        written with the loadings.
    ``weight_sum``
        Decayed accumulated weight before the current row and before its own decay.
    ``settled_frac``
        Progress toward steady state under decay before the row, or null without decay.
    ``withheld_reason``
        Why any field is null on the row: ``"not_separated"`` when a component is not
        told apart from a neighbor, ``"below_min_weight"`` under ``min_weight``, or null
        when every field is written.

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`):

    - ``TypeError`` if ``targets`` is passed.
    - ``ValueError`` for ``n_components`` outside ``1..len(features)``, an unknown
      ``method``, a non-positive or non-finite ``learning_rate`` or one passed to
      ``"svd"`` or ``"ccipca"``, ``max_state_bytes == 0`` or smaller than the fixed
      state size, or residual/coefficient switches such as ``emit_sigma`` or
      ``coef_every``.

    .. rubric:: Update equation

    Each row with feature vector ``x``, weight ``w``, and step decay
    ``λ = 0.5 ** (Δclock / half_life)`` advances total weight ``W``, squared-weight sum
    ``Q``, mean ``m``, and covariance trace ``tr`` without storing the full covariance
    ``C``:

    .. code-block:: text

        W'   = λ * W + w           Q' = λ**2 * Q + w**2
        a    = λ * W / W'          b  = w / W'
        d    = x - m               m' = m + b * d
        C'   = a * C + a * b * d d'            (implied, not stored)
        tr'  = a * tr + a * b * |d|**2

    ``"svd"`` maintains ``q`` unit rows ``V`` with singular values ``s``
    (``C ≈ V' diag(s**2) V``), appends the scaled residual row, and applies one-sided
    Jacobi rotations to orthogonalize ``S`` and retain the ``q`` longest rows (the
    row-by-row mean-form equivalent of scikit-learn's ``IncrementalPCA`` with weights
    and decay):

    .. code-block:: text

        S = [ sqrt(a) * diag(s) V ]      (q rows)
            [ sqrt(a * b) * d'    ]      (1 row)

    ``"ccipca"`` tracks variance-scaled vectors ``v_i = l_i e_i`` and deflates ``d``
    across components (Weng, Zhang, and Hwang 2003):

    .. code-block:: text

        u_0     = d
        v_i'    = a * v_i + a * b * (u_i . e_i) * u_i
        u_{i+1} = u_i - (u_i . e_i') * e_i'

    ``"oja"`` steps ``V`` toward ``d`` and re-orthonormalizes via Gram-Schmidt
    (Oja 1982):

    .. code-block:: text

        eta  = learning_rate * b / tr'
        V'   = GramSchmidt(V + eta * (V d) d')
        l_i' = a * l_i + a * b * (e_i . d)**2

    Any uninitialized direction starts from the residual left unexplained by earlier
    directions.

    .. rubric:: Examples

    This example generates five columns dominated by one latent factor and prints the
    leading component's explained variance share on the final row:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(3)
        z = rng.standard_normal((20_000, 5)) * [3.0, 1.0, 0.5, 0.5, 0.5]
        x = z @ np.linalg.qr(rng.standard_normal((5, 5)))[0]
        cols = [f"x{i}" for i in range(5)]
        pl.DataFrame(x, schema=cols).write_parquet("five.parquet")

        pc = rp.spec.pca("pc", features=cols, half_life=float("inf"), n_components=2)
        out = pl.scan_parquet("five.parquet").rheon.fit_predict([pc]).collect().unnest("pc")
        last = out.row(-1, named=True)
        print("planted share: 0.84")
        print(f"found share: {last['pc0_share']:.2f}")

    .. code-block:: text

        planted share: 0.84
        found share: 0.84

    .. rubric:: See also

    - :func:`ew_cov`, whose ``pca`` computes exact components of the ``k x k``
      covariance, including under a hard window.

    .. rubric:: Notes

    **When a direction is written.** Two components with equal eigenvalues are
    identified only up to rotation, so component ``j``'s loadings and score are written
    only while it is told apart from the component above it and the one below. For
    variances ``l >= m`` two conditions must hold, both at the 99th percentile of the
    chi-squared distribution with two degrees of freedom:

    .. code-block:: text

        (n - 1) * ln(((l + m) / 2)**2 / (l * m)) > 9.21       (Anderson 1963)
        n * g**2 / V > 9.21,   g = l - m,
        V = F_l + F_m - (2/3) * sqrt(F_l * F_m) - g**2

    ``n = W**2 / Q`` is Kish's effective count, and ``F_j`` is the decayed mean of the
    rows' fourth powers along component ``j`` (under ``"svd"`` carried through each turn
    of the directions, approximately). The second condition divides the gap by its
    own sampling error, read from the rows, so it holds on heavy tails, where the first
    alone passes too often. One row cannot pass it: a row that holds nearly all the
    variance has ``n * g**2 / V`` near 1 at any size. On tied multivariate ``t(5)`` rows
    (4,000 trials of 200 rows) a direction was written on 0.2% of trials, and on 0.65% for
    normal rows. A component beside one of no variance needs the second condition, which
    normal rows meet at ``n = 18.4``. ``n`` stops near ``(1 + λ) / (1 - λ)``, so a
    half-life under about 6 rows writes no direction there. Under ``"oja"``, every
    field of a component also requires ``learning_rate * gap / tr > 1/2`` against both
    neighbors, so convergence lag is not mistaken for separation. On three columns with
    variances 100, 1, and 0.5 (no decay), the leading direction is first written on row 16
    to 42 over eight seeds. On 5,000 isotropic rows, none is.

    **Heavy tails and far rows.** Heavier tails make the gap's own error larger, so a
    direction waits for more rows or, under a decay, for a longer half-life: ``n`` stops
    growing there. The variances and shares do not wait. A row far outside the
    others withholds every direction until decay has forgotten its fourth power, which
    takes about twice as many half-lives as its variance: 33 for a row 10,000 times the
    others at ``half_life=250``. Without decay it can withhold them for good. Clip such
    rows before they reach the model.

    **What the test does not catch.** When a far row's own variance falls slowly past a
    component's, as it does without decay and can under a long half-life, the two
    directions turn into each other over many rows. The far row's can be written
    meanwhile, and the component can stay withheld long after the row has gone. Without
    decay, under ``"svd"`` with fewer components than columns, the last kept direction's
    variance reads low, so a tie between it and the last component can be written.

    **Order and sign.** ``"svd"`` orders components by descending variance; ``"ccipca"``
    and ``"oja"`` keep deflation order, which matches descending variance after
    convergence. Each new direction starts with its largest-magnitude loading positive,
    and subsequent rows stay within 90° of the previous vector so projections never flip
    sign abruptly. Compare loadings with other libraries up to sign.

    **Exactness and hard windows.** With ``n_components == len(features)``, ``"svd"``
    matches the exact eigendecomposition of the decayed covariance up to rounding. With
    fewer components, ``"svd"`` is exact while rank stays within kept directions and
    discards residual variance otherwise. ``"ccipca"`` and ``"oja"`` approach the true
    subspace as rows arrive without decay, and plateau at a steady error floor set by
    ``half_life`` under decay. None of the three algorithms can subtract exited rows, so
    ``pca`` takes no ``window_size``; use :func:`ew_cov` for components under a hard
    window.

    **Memory and per-row cost.** Fixed state takes ``8 * (2 + 3k + q*k + 2q)`` bytes for
    ``k`` features and ``q`` kept directions (256,224 bytes for 2,000 features and 12
    components). Per-row work is ``O(q * k)`` for ``"ccipca"``, ``O(q**2 * k)`` for
    ``"oja"``, and a few ``O(q**2 * k)`` Jacobi passes for ``"svd"``.
    """
    model: dict[str, Any] = {"type": "pca", "method": method}
    # Written only when given, as the Rust spec leaves each out when absent.
    if n_components is not None:
        model["n_components"] = n_components
    if learning_rate is not None:
        model["learning_rate"] = learning_rate
    targets = _mirror_target(name, "pca", features, common, "its components are over")
    return _common(name, model, targets=targets, features=features, **common)
