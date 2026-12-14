"""Read, repair, summarize, and score correlation matrices.

While :mod:`rheon.gram` solves and diagnoses regression designs, this module
operates on correlation matrices (plain arrays, :class:`~rheon.gram.Gram`
mappings, or :meth:`~rheon.polars.ModelBank.closed_groups` rows):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Task
     - Functions
   * - Extract from a Gram
     - :func:`rheon.gram.correlation` and :func:`rheon.gram.from_row`
   * - Repair
     - :func:`nearest` (Higham nearest correlation matrix); :func:`shrink`
       (Ledoit-Wolf shrinkage toward constant correlation or scaled identity)
   * - Summarize
     - :func:`equicorr`, :func:`equicorr_row`, :func:`equicorr_loglik`;
       :func:`block_means`, :func:`from_blocks`; :func:`spectral`,
       :func:`from_spectral`; :func:`absorption`, :func:`absorption_shift`
   * - Separate signal from noise
     - :func:`mp_edge`, :func:`mp_density` (Marchenko-Pastur);
       :func:`signal_share`; :func:`fisher_se`, :func:`to_z`, :func:`from_z`
   * - Score a predicted matrix
     - :func:`loss`
   * - Undo Epps attenuation
     - :func:`epps_invert`

Every matrix-taking function accepts a 2-d array, a :class:`~rheon.gram.Gram`
from :meth:`~rheon.polars.ModelBank.gram`, or a one-row frame/dict from
:meth:`~rheon.polars.ModelBank.closed_groups`. **Grams are always read without
the ``"intercept"`` row and column** (since a constant column has undefined
correlation); any non-intercept feature with zero variance is refused by name
(subset it out with :func:`rheon.gram.subset`).

Requires the optional ``numpy`` extra (``pip install rheon[numpy]``); needs
neither scipy nor scikit-learn.

.. warning::
    This module is considered **unstable**: its function names, keywords, and
    results may change in any release without counting as a breaking change.
    Under ``RHEON_WARN_UNSTABLE=1``, each call issues
    :class:`rheon.UnstableWarning` once per top-level call.
"""

from __future__ import annotations

import math
import numbers
import operator
import warnings
from collections.abc import Sequence
from typing import Any

from rheon._errors import WrongTypeError
from rheon._renamed import renamed_function
from rheon._warnings import _user_stacklevel, unstable

__all__ = [
    "Z_CLIP",
    "absorption",
    "absorption_shift",
    "block_means",
    "epps_invert",
    "equicorr",
    "equicorr_loglik",
    "equicorr_row",
    "fisher_se",
    "from_blocks",
    "from_spectral",
    "from_z",
    "loss",
    "mp_density",
    "mp_edge",
    "nearest",
    "shrink",
    "signal_share",
    "spectral",
    "to_z",
]

#: Fisher's transform is infinite at ±1, and a degenerate block gives
#: exactly that. Inputs are clipped here, so ``to_z(1.0)`` is about 7.25
#: rather than ``inf``. The round trip through :func:`from_z` is then not
#: quite the identity at the ends: it gives back ``±Z_CLIP``, to rounding,
#: for ``±1``.
Z_CLIP = 1.0 - 1e-6


def _np() -> Any:
    try:
        import numpy as np
    except ModuleNotFoundError as e:  # pragma: no cover - exercised by a stub
        msg = (
            "rheon.corr: it works in numpy arrays, but numpy is not installed. "
            "Install it with `pip install numpy` or `pip install rheon[numpy]`."
        )
        raise ModuleNotFoundError(msg) from e
    return np


def _matrix(obj: Any, who: str = "rheon.corr", param: str = "r") -> Any:
    """The ``k x k`` correlation matrix of whatever this is, as a float array:
    what every function here reads its matrix argument through.

    An array is returned as a float array; a mapping from
    :meth:`~rheon.polars.ModelBank.gram` or :func:`rheon.gram.from_row`
    gives its ``comoments`` scaled, without the intercept's row and column;
    a one-row frame from :meth:`~rheon.polars.ModelBank.closed_groups` is
    read through :func:`rheon.gram.from_row` first. ``ValueError``
    for an array that is not square, and for a Gram column other than the
    intercept with no variance, named.
    """
    np = _np()
    if hasattr(obj, "to_dicts") or (
        isinstance(obj, dict) and "columns" in obj and "comoments" in obj
    ):
        return _gram_matrix(np, obj, who, param)
    m = np.asarray(obj, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        msg = (
            f"{who}: {param} must be a square matrix, a Gram or a row of "
            f"ModelBank.closed_groups(), but it has shape {m.shape}. Pass a k by k correlation "
            "matrix, one of the Grams ModelBank.gram() returns, or a one-row frame of "
            "ModelBank.closed_groups()."
        )
        raise ValueError(msg)
    return m


def _gram_matrix(np: Any, obj: Any, who: str, param: str) -> Any:
    """A Gram's correlation matrix without its intercept: the intercept is a
    constant column, whose correlations are nan, so every function here
    reads the Gram as :func:`rheon.gram.subset` without it would
    give it, as :func:`rheon.gram.vif` does by default (task 352,
    then 359 for every function). A feature with no variance has no
    correlation either, and is refused by name."""
    from rheon import gram as _gram

    g: Any = obj if isinstance(obj, dict) and "means" in obj else _gram.from_row(obj)
    cols = _gram._columns(g, who)
    keep = [i for i, c in enumerate(cols) if c != _gram.INTERCEPT]
    x = _gram.correlation(g)[np.ix_(keep, keep)]
    dead = [cols[keep[i]] for i in range(len(keep)) if not np.isfinite(x[i, i])]
    if dead:
        which = f"{dead[0]!r} has" if len(dead) == 1 else f"{', '.join(map(repr, dead))} have"
        msg = (
            f"{who}: every column of {param}'s Gram but the intercept must vary, so that it "
            f"has a correlation, but {which} no variance. Pass the Gram without those "
            "columns, as rheon.gram.subset(g, columns) returns it."
        )
        raise ValueError(msg)
    return x


matrix = renamed_function(
    "rheon.corr.matrix",
    "rheon.gram.correlation",
    " for a Gram or a closed row's from_row, and every rheon.corr function takes the array, the "
    "Gram or the closed row itself",
)


# --- Fisher's transform ------------------------------------------------------


def to_z(rho: Any) -> Any:
    """Apply Fisher's transform ``z = atanh(rho)`` elementwise.

    Use it to map correlations onto an approximately normal scale (variance
    ``1 / (n - 3)``) before averaging, differencing, or testing. Use
    :func:`from_z` to invert.

    .. rubric:: Parameters

    ``rho``
        Scalar or array of correlations. Values are clipped to
        ``[-Z_CLIP, Z_CLIP]`` (:data:`Z_CLIP` = ``1 - 1e-6``) so ``±1`` maps to
        about ``±7.254`` rather than ``±inf``.

    .. rubric:: Returns

    Float or float64 array matching ``rho``'s shape.

    .. rubric:: Examples

    .. code-block:: python

        print(rp.corr.to_z([0.0, 0.5, 1.0]).round(3))

    .. code-block:: text

        [0.    0.549 7.254]

    .. rubric:: See also

    - :func:`from_z`, inverse transform.
    - :func:`fisher_se`, sampling standard error on the ``z`` scale.

    .. rubric:: Notes

    Because inputs are clipped at :data:`Z_CLIP`, ``from_z(to_z(±1.0))``
    returns ``±Z_CLIP`` to rounding rather than exact ``±1.0``.
    """
    np = _np()
    return np.arctanh(np.clip(np.asarray(rho, dtype=float), -Z_CLIP, Z_CLIP))


def from_z(z: Any) -> Any:
    """Map Fisher's ``z`` back to correlations via ``tanh(z)`` elementwise.

    Use it to return averages, differences, or confidence bounds computed on
    the ``z`` scale back to ``[-1, 1]``; inverse of :func:`to_z` away from its
    clip.

    .. rubric:: Parameters

    ``z``
        Scalar or array of Fisher ``z`` values.

    .. rubric:: Returns

    Float or float64 array matching ``z``'s shape, with entries in ``[-1, 1]``.

    .. rubric:: Examples

    .. code-block:: python

        z = rp.corr.to_z([0.2, 0.6])
        print(rp.corr.from_z(z.mean()).round(3))     # the mean correlation on the z scale

    .. code-block:: text

        0.42

    .. rubric:: See also

    - :func:`to_z`, forward Fisher transform.
    """
    np = _np()
    return np.tanh(np.asarray(z, dtype=float))


# --- repair ------------------------------------------------------------------


def nearest(
    a: Any, w: Any = None, *, tol: float = 1e-8, max_iter: int | None = None
) -> tuple[Any, float, int]:
    """Find the nearest correlation matrix via Higham's alternating projections.

    Use it to project a non-positive-semidefinite "almost-correlation" matrix
    (such as one built from separate pairwise estimates) onto the correlation
    cone with minimal perturbation. To shrink estimation noise toward a
    structured matrix instead, use :func:`shrink`.

    .. rubric:: Parameters

    ``a``
        Square finite matrix (symmetrized on input), :class:`~rheon.gram.Gram`,
        or :meth:`~rheon.polars.ModelBank.closed_groups` row. **Grams are read
        without their intercept column**; non-intercept constant columns are
        refused (subset them out with :func:`rheon.gram.subset`).
    ``w``
        Optional positive finite length-``k`` weight vector (diagonal of
        weighting matrix ``W``). Default ``None`` uses unit weights.
    ``tol``
        Positive convergence tolerance on Higham's infinity-norm stopping rule
        (see Notes). Default ``1e-8``.
    ``max_iter``
        Optional positive integer iteration cap; default ``None`` sets
        ``max(100, 4 * k)`` for a ``k x k`` matrix. Higher values allow more
        iterations to reach ``tol`` on large or ill-conditioned matrices; lower
        values cap work while risking stopping short (issuing a
        ``RuntimeWarning`` with the final relative change if ``tol`` is not
        met).

    .. rubric:: Returns

    Tuple ``(X, dist, iters)``: the repaired ``k x k`` float64 matrix, weighted
    Frobenius distance ``||W^1/2 (A - X) W^1/2||_F``, and iterations executed.
    ``X`` is symmetric, positive semidefinite, and has an exact unit diagonal;
    whenever ``a`` required repair, ``X`` is singular by construction (see
    Notes).

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``max_iter`` is neither ``None`` nor an integer (e.g., ``10.0`` or
        ``True``).
    ``ValueError``
        Non-finite entry in ``a``, non-square ``a``, zero-variance Gram column,
        invalid ``w``, ``max_iter < 1``, or ``tol <= 0``.

    .. rubric:: Examples

    .. code-block:: python

        almost = np.array([[1.0, 0.9, 0.7], [0.9, 1.0, 0.3], [0.7, 0.3, 1.0]])   # not PSD
        fixed, dist, iters = rp.corr.nearest(almost)
        print(fixed.round(3), round(dist, 4), iters)

    .. code-block:: text

        [[1.    0.895 0.697]
         [0.895 1.    0.303]
         [0.697 0.303 1.   ]] 0.0097 17

    .. rubric:: See also

    - :func:`shrink`, shrinkage toward a positive definite structured matrix.

    .. rubric:: Notes

    Implements Higham's (2002) Algorithm 3.3 (alternating projections with
    Dykstra's correction) with infinity-norm stopping criterion (4.1):

    .. code-block:: text

        dS_0 = 0,  Y_0 = A
        R_k  = Y_{k-1} - dS_{k-1}
        X_k  = P_S(R_k)                    # positive semidefinite cone projection
        dS_k = X_k - R_k
        Y_k  = P_U(X_k)                    # unit diagonal projection

    Convergence is linear: the relative change drops by a factor of 2.4 per
    iteration on Higham's 3 x 3 example and 2.7 on his 4 x 4 example from
    ``tol=1e-4`` to ``1e-10``.

    After stopping, the last positive semidefinite iterate ``X_k`` is rescaled
    by congruence ``Z = D^-1/2 X_k D^-1/2`` (``D = diag(X_k)``) to an exact
    unit diagonal while keeping eigenvalues ``>= 0`` up to float64 rounding.
    Because ``X_k`` lies on the cone boundary, ``Z`` is singular whenever ``a``
    was not already positive semidefinite; add small diagonal jitter (e.g.,
    ``1e-12 * I``) before Cholesky or use :func:`shrink`.
    """
    np = _np()
    # A Gram is read without its intercept, and a constant feature refused
    # by name, in `_matrix`.
    x = _matrix(a, "rheon.corr.nearest", "a")
    k = x.shape[0]
    # A NaN propagates through the eigendecomposition and comes back as a
    # matrix of NaNs with a NaN distance -- an answer, and a wrong one
    # (docs/REVIEW-E54-E64.md K1).
    if not np.all(np.isfinite(x)):
        msg = (
            "rheon.corr.nearest: every entry of a must be finite, but one is NaN or infinite. "
            "Replace the entries that are not finite before the repair."
        )
        raise ValueError(msg)
    # Scale the unset cap with the matrix width so wide matrices still reach
    # `tol` at default settings (review 2026-12-11, CEN-03).
    if max_iter is None:
        limit = max(100, 4 * k)
    else:
        if isinstance(max_iter, bool) or not isinstance(max_iter, numbers.Integral):
            msg = (
                "rheon.corr.nearest: max_iter must be a whole number of at least 1, "
                f"but it is {max_iter!r}. Set max_iter to 1 or more, or leave it out for "
                "the size-scaled limit."
            )
            raise WrongTypeError(msg)
        limit = operator.index(max_iter)
        if limit < 1:
            msg = (
                f"rheon.corr.nearest: max_iter must be at least 1, but it is {limit}. "
                "Set max_iter to 1 or more, or leave it out for the size-scaled limit."
            )
            raise ValueError(msg)
    # A relative change is never below 0, so a `tol` at or below it is never
    # met, and the run went on to `max_iter` with nothing said (review
    # fable2, Y5).
    if not tol > 0.0:
        msg = (
            f"rheon.corr.nearest: tol must be above 0, but it is {tol!r}. Set tol to the "
            "relative change to stop at, such as the default 1e-8."
        )
        raise ValueError(msg)
    x = 0.5 * (x + x.T)
    if w is None:
        wv = np.ones(k)
    else:
        wv = np.asarray(w, dtype=float).reshape(-1)
        if wv.shape != (k,):
            msg = (
                f"rheon.corr.nearest: w must hold {k} weights, one for each column, but it "
                f"holds {wv.size}. Pass {k} weights, or leave w out to weigh every column "
                "alike."
            )
            raise ValueError(msg)
        # An infinite weight passed `> 0` and made the projection's scaling
        # inf * 0 = nan (task 352).
        bad = np.flatnonzero(~(np.isfinite(wv) & (wv > 0.0)))
        if bad.size:
            msg = (
                "rheon.corr.nearest: every weight in w must be finite and above 0, but "
                f"w[{int(bad[0])}] is {float(wv[bad[0]])!r}. Pass finite weights above 0, or "
                "leave w out to weigh every column alike."
            )
            raise ValueError(msg)
    root = np.sqrt(wv)
    inv_root = 1.0 / root

    def project_psd(m: Any) -> Any:
        scaled = root[:, None] * m * root[None, :]
        vals, vecs = np.linalg.eigh(0.5 * (scaled + scaled.T))
        clipped = (vecs * np.clip(vals, 0.0, None)) @ vecs.T
        return inv_root[:, None] * clipped * inv_root[None, :]

    def project_unit(m: Any) -> Any:
        out = m.copy()
        np.fill_diagonal(out, 1.0)
        return out

    def norm(m: Any) -> float:
        # The infinity norm, the largest absolute row sum, as Higham's (4.1)
        # has it; the largest entry stopped his 4x4 a step after his 19
        # (review round 4, YB7).
        return float(np.abs(m).sum(axis=1).max())

    def rel(new: Any, old: Any) -> float:
        # Each change relative to the new iterate, as (4.1) has it: the
        # old one's norm read a change from 0 as none, and on a negative
        # definite input, whose first projection is 0, the run stopped at
        # its second iteration with the identity.
        change = norm(new - old)
        d = norm(new)
        if d > 0.0:
            return change / d
        return float("inf") if change > 0.0 else 0.0

    ds = np.zeros((k, k))
    y = x.copy()
    x_prev = y.copy()
    y_prev = y.copy()
    xk = y.copy()
    iters = 0
    converged = False
    change = 0.0
    for iters in range(1, limit + 1):  # noqa: B007 - the count is returned
        r = y - ds
        xk = project_psd(r)
        ds = xk - r
        y = project_unit(xk)
        change = max(rel(xk, x_prev), rel(y, y_prev), rel(y, xk))
        if change < tol:
            converged = True
            break
        x_prev, y_prev = xk.copy(), y.copy()
    if not converged:
        warnings.warn(
            f"rheon.corr.nearest: alternating projections did not reach tol={tol:.3g} within "
            f"max_iter={limit} iterations (last relative change {change:.3g}), so the returned "
            "matrix may not have reached the nearest correlation matrix within tol. Raise "
            "max_iter, or widen tol if a coarser repair is acceptable.",
            RuntimeWarning,
            stacklevel=_user_stacklevel(),
        )
    # Rescale the last PSD iterate `X_k` symmetrically to exact unit diagonal:
    # `Z = D^{-1/2} X_k D^{-1/2}` is congruent to PSD `X_k` (so eigenvalues
    # stay >= 0 up to rounding, within O(tol) of `Y` in distance) and singular
    # by construction when `a` was repaired (review 2026-12-11, PY-06).
    diag_x = np.diag(xk)
    pos = diag_x > 0.0
    if np.all(pos):
        inv_s = 1.0 / np.sqrt(diag_x)
        out = inv_s[:, None] * xk * inv_s[None, :]
    else:
        inv_s = np.where(pos, 1.0 / np.sqrt(np.where(pos, diag_x, 1.0)), 0.0)
        out = inv_s[:, None] * xk * inv_s[None, :]
    out = 0.5 * (out + out.T)
    np.fill_diagonal(out, 1.0)
    diff = root[:, None] * (x - out) * root[None, :]
    return out, float(np.linalg.norm(diff, "fro")), iters


def shrink(
    r: Any, target: str = "constant", alpha: float | None = None, x: Any = None
) -> tuple[Any, float]:
    """Shrink a correlation or covariance matrix toward a structured target via Ledoit-Wolf.

    Use it to regularize noisy or rank-deficient sample matrices as
    ``(1 - alpha) R + alpha F``, trading bias for variance in closed form. To
    project a non-PSD matrix onto the correlation cone with minimal change
    instead, use :func:`nearest`.

    .. rubric:: Parameters

    ``r``
        ``k x k`` correlation or covariance matrix, :class:`~rheon.gram.Gram`,
        or :meth:`~rheon.polars.ModelBank.closed_groups` row (Grams are read
        without the intercept; constant features are refused).
    ``target``
        Shrinkage target ``F``: ``"constant"`` (default) uses Ledoit and Wolf's
        constant-correlation target (equicorrelation at the mean off-diagonal
        correlation ``rbar`` on a correlation matrix); ``"identity"`` uses the
        scaled identity ``mu * I`` where ``mu`` is the mean diagonal entry.
    ``alpha``
        Optional shrinkage intensity in ``[0, 1]``. Default ``None`` estimates
        Ledoit-Wolf's optimal intensity from ``x`` (one of ``alpha`` or ``x``
        is required).
    ``x``
        Optional ``T x k`` sample array (``T >= 2``, finite) used to estimate
        the optimal intensity when ``alpha is None``—standardized rows for a
        correlation matrix or raw rows for a covariance matrix. **Must be the
        exact sample that produced ``r``** (see Notes).

    .. rubric:: Returns

    Tuple ``(shrunk, alpha)``: the ``k x k`` shrunk float64 matrix and the
    float intensity used. Positive definite whenever the target is positive
    definite and ``alpha > 0``.

    .. rubric:: Raises

    ``ValueError``
        Invalid ``target``; ``alpha`` outside ``[0, 1]``; neither ``alpha`` nor
        ``x`` supplied; invalid, non-finite, or overflowing ``x``; non-square
        ``r``; or zero-variance Gram column.

    .. rubric:: Examples

    .. code-block:: python

        rng = np.random.default_rng(0)
        x = rng.standard_normal((20, 30))                 # fewer rows than columns
        r = np.corrcoef(x, rowvar=False)                  # singular
        shrunk, alpha = rp.corr.shrink(r, x=(x - x.mean(0)) / x.std(0))
        print(round(alpha, 3), np.linalg.eigvalsh(shrunk).min() > 0)

    .. code-block:: text

        0.867 True

    .. rubric:: See also

    - :func:`nearest`, minimal-perturbation projection onto the correlation
      cone.
    - :func:`equicorr`, the ``rbar`` behind ``target="constant"``.

    .. rubric:: Notes

    Optimal intensity follows Ledoit and Wolf (2004):
    ``alpha = clip((pi - rho) / (gamma * T), 0, 1)``, where ``pi`` and ``rho``
    depend on sample fourth moments of ``x`` (hence ``x`` is required when
    ``alpha is None``). Under ``target="identity"``, ``rho = 0`` (matching
    ``sklearn.covariance.ledoit_wolf``). Because ``gamma`` compares ``F``
    against the unweighted sample covariance of ``x``, passing a decayed or
    mismatched ``r`` produces a valid shrunk matrix but not the MSE-optimal
    intensity for ``r``; pass ``alpha`` explicitly in that case.
    """
    np = _np()
    s = _matrix(r, "rheon.corr.shrink")
    k = s.shape[0]
    off = ~np.eye(k, dtype=bool)
    sd = np.sqrt(np.clip(np.diag(s), 0.0, None))
    if target == "constant":
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = s / np.outer(sd, sd)
        rbar = float(np.nanmean(corr[off])) if k > 1 else 0.0
        f = rbar * np.outer(sd, sd)
        np.fill_diagonal(f, np.diag(s))
    elif target == "identity":
        rbar = 0.0
        f = np.eye(k) * np.mean(np.diag(s))
    else:
        msg = (
            f'rheon.corr.shrink: target must be "constant" or "identity", but it is {target!r}. '
            "Set target to one of those words."
        )
        raise ValueError(msg)

    if alpha is None:
        if x is None:
            msg = (
                "rheon.corr.shrink: neither x nor alpha is given, and the shrinkage intensity "
                "cannot be estimated from the matrix alone, since it reads the rows' fourth "
                "moments. Pass x, the sample of rows by columns, or set alpha."
            )
            raise ValueError(msg)
        xa = np.asarray(x, dtype=float)
        if xa.ndim != 2 or xa.shape[1] != k:
            msg = (
                f"rheon.corr.shrink: x must have one column for each of the matrix's {k} "
                f"columns, but it has shape {xa.shape}. Pass the sample as a 2-d array of "
                f"rows by {k} columns."
            )
            raise ValueError(msg)
        t = xa.shape[0]
        if t < 2:
            msg = (
                f"rheon.corr.shrink: x needs at least 2 rows to estimate the shrinkage intensity, "
                f"but it has {t}. Pass more rows, or set alpha."
            )
            raise ValueError(msg)
        if not np.isfinite(xa).all():
            # A NaN made `gamma` NaN, which `gamma <= 0` and `min` both
            # passed over: the intensity read 0 and the matrix came back
            # unshrunk, with no word.
            bad = int((~np.isfinite(xa)).sum())
            msg = (
                f"rheon.corr.shrink: x holds {bad} values that are not finite numbers (NaN or "
                "infinite), from which no shrinkage intensity can be estimated. Drop or fill "
                "those rows, or set alpha."
            )
            raise ValueError(msg)
        d = xa - xa.mean(axis=0)
        # `s_ij` as the paper defines it, over the same rows.
        sam = d.T @ d / t
        prod = d[:, :, None] * d[:, None, :]  # (T, k, k)
        pi_ij = ((prod - sam) ** 2).mean(axis=0)
        pi = float(pi_ij.sum())
        if target == "identity":
            # Ledoit and Wolf (2004, JMVA): the target's diagonal is `mu`, so
            # it shares no estimation error with the sample's, and there is
            # no `rho`. The constant-correlation target's `sum_i pi_ii` was
            # kept here, 16-36% below scikit-learn (review round 4, YB4).
            rho = 0.0
        else:
            var = np.diagonal(prod, axis1=1, axis2=2)  # (T, k)
            # theta[i, j] = theta_ii,ij
            theta = ((var[:, :, None] - np.diag(sam)[None, :, None]) * (prod - sam)).mean(axis=0)
            sd_s = np.sqrt(np.clip(np.diag(sam), 0.0, None))
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = np.outer(1.0 / sd_s, sd_s)  # ratio[i, j] = sqrt(s_jj / s_ii)
            cross = (rbar / 2.0) * (ratio * theta + ratio.T * theta.T)
            rho = float(np.diag(pi_ij).sum() + np.nan_to_num(cross)[off].sum())
        gamma = float(((f - sam) ** 2).sum())
        if not (math.isfinite(pi) and math.isfinite(rho) and math.isfinite(gamma)):
            msg = (
                "rheon.corr.shrink: the shrinkage intensity's sums of fourth moments of x are "
                f"not finite numbers (pi={pi}, rho={rho}, gamma={gamma}): the values of x are too "
                "large to square twice, or r holds a value that is not a number. Scale x, or "
                "set alpha."
            )
            raise ValueError(msg)
        alpha = 0.0 if gamma <= 0.0 else max(0.0, min((pi - rho) / gamma / t, 1.0))
    if not 0.0 <= alpha <= 1.0:
        msg = (
            f"rheon.corr.shrink: alpha must be from 0 to 1, but it is {alpha}. "
            "Set alpha from 0 (no shrinkage) to 1 (the target alone)."
        )
        raise ValueError(msg)
    return (1.0 - alpha) * s + alpha * f, float(alpha)


# --- summaries ---------------------------------------------------------------


def equicorr(r: Any) -> float:
    """Compute the mean off-diagonal correlation of a matrix.

    Use it to summarize a correlation matrix by a single equicorrelation
    (matching what :func:`rheon.spec.deco` tracks online). For a single
    standardized row, use :func:`equicorr_row`; for block-level averages, use
    :func:`block_means`.

    .. rubric:: Parameters

    ``r``
        ``k x k`` correlation matrix, :class:`~rheon.gram.Gram`, or
        :meth:`~rheon.polars.ModelBank.closed_groups` row (Grams are read
        without the intercept). ``nan`` off-diagonal entries are excluded.

    .. rubric:: Returns

    Float mean of finite off-diagonal entries, or ``nan`` when ``k < 2`` or all
    off-diagonal entries are ``nan``.

    .. rubric:: Raises

    ``ValueError``
        Non-square array, or zero-variance Gram column.

    .. rubric:: Examples

    .. code-block:: python

        r = np.array([[1.0, 0.4, 0.2], [0.4, 1.0, 0.3], [0.2, 0.3, 1.0]])
        print(round(rp.corr.equicorr(r), 3))

    .. code-block:: text

        0.3

    .. rubric:: See also

    - :func:`equicorr_row` and :func:`equicorr_loglik`, single-row DECO
      equicorrelation estimate and log-density.
    - :func:`block_means`, within- and between-block correlation averages.
    """
    np = _np()
    m = _matrix(r, "rheon.corr.equicorr")
    k = m.shape[0]
    if k < 2:
        return float("nan")
    off = ~np.eye(k, dtype=bool)
    return float(np.nanmean(m[off]))


def equicorr_row(row: Any) -> float:
    """Estimate common equicorrelation from one standardized row in closed form.

    Use it to compute offline the single-row DECO statistic underlying
    :func:`rheon.spec.deco`. For a full correlation matrix, use
    :func:`equicorr`.

    .. rubric:: Parameters

    ``row``
        1-d sequence or array of ``n`` standardized values.

    .. rubric:: Returns

    Float ``(S1**2 - S2) / ((n - 1) * S2)`` with ``S1 = sum(x)`` and
    ``S2 = sum(x * x)``, or ``nan`` when ``n < 2`` or ``S2 == 0``.

    .. rubric:: Examples

    .. code-block:: python

        print(round(rp.corr.equicorr_row([1.2, 0.8, 1.0, -0.2]), 3))

    .. code-block:: text

        0.504

    .. rubric:: See also

    - :func:`equicorr`, matrix-level mean off-diagonal correlation.
    - :func:`equicorr_loglik`, Gaussian log-density of one row under an
      equicorrelation matrix.

    .. rubric:: Notes

    Implements Engle and Kelly (2012) equation (20). Because the single-row
    ratio is noisy and biased toward zero when averaged directly,
    :func:`rheon.spec.deco` exponentially averages numerator and denominator
    separately before dividing.
    """
    np = _np()
    v = np.asarray(row, dtype=float).reshape(-1)
    n = v.size
    if n < 2:
        return float("nan")
    s1, s2 = float(v.sum()), float((v * v).sum())
    return (s1 * s1 - s2) / ((n - 1) * s2) if s2 > 0.0 else float("nan")


def equicorr_loglik(row: Any, rho: float) -> float:
    """Compute the Gaussian log-density of one standardized row under an equicorrelation matrix.

    Use it to evaluate offline the per-row ``loglik`` emitted by
    :func:`rheon.spec.deco`. To estimate the common correlation from the row,
    use :func:`equicorr_row`.

    .. rubric:: Parameters

    ``row``
        1-d sequence or array of ``n`` standardized values.
    ``rho``
        Common off-diagonal correlation; positive definite strictly inside
        ``(-1 / (n - 1), 1)``.

    .. rubric:: Returns

    Float closed-form log-density, or ``nan`` when ``n < 2`` or ``rho`` lies
    outside ``(-1 / (n - 1), 1)``.

    .. rubric:: Examples

    .. code-block:: python

        row = [1.2, 0.8, 1.0, -0.2]
        independent = rp.corr.equicorr_loglik(row, 0.0)
        common = rp.corr.equicorr_loglik(row, 0.4)
        print(round(independent, 3), round(common, 3))

    .. code-block:: text

        -5.236 -4.716

    .. rubric:: See also

    - :func:`equicorr_row`, single-row common-correlation estimator.

    .. rubric:: Notes

    With ``S1 = sum(x)`` and ``S2 = sum(x * x)``:

    .. code-block:: text

        det R    = (1 - rho)**(n - 1) * (1 + (n - 1) rho)
        x'R^-1 x = (S2 - rho * S1**2 / (1 + (n - 1) rho)) / (1 - rho)
        loglik   = -0.5 * (n log(2 pi) + log det R + x'R^-1 x)
    """
    np = _np()
    v = np.asarray(row, dtype=float).reshape(-1)
    n = v.size
    if n < 2 or not (-1.0 / (n - 1) < rho < 1.0):
        return float("nan")
    s1, s2 = float(v.sum()), float((v * v).sum())
    log_det = (n - 1) * np.log1p(-rho) + np.log1p((n - 1) * rho)
    quad = (s2 - rho * s1 * s1 / (1.0 + (n - 1) * rho)) / (1.0 - rho)
    return float(-0.5 * (n * np.log(2 * np.pi) + log_det + quad))


def absorption(r: Any, k: int) -> float:
    """Compute the absorption ratio, the variance share of the top ``k`` eigenvectors.

    Use it to measure systemic co-movement across series. To compare a fast
    ratio against a slow baseline, use :func:`absorption_shift`; to inspect the
    leading eigenpairs themselves, use :func:`spectral`.

    .. rubric:: Parameters

    ``r``
        ``n x n`` correlation matrix, :class:`~rheon.gram.Gram`, or
        :meth:`~rheon.polars.ModelBank.closed_groups` row (Grams are read
        without the intercept).
    ``k``
        Integer number of largest eigenvalues to sum, in ``1..n``.

    .. rubric:: Returns

    Float ``sum_{i<=k} lam_i / sum_i lam_i`` over sorted eigenvalues
    (symmetrized ``r``), or ``nan`` if the eigenvalues sum to ``0``.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``k`` is not an integer (e.g., ``2.0`` or ``True``).
    ``ValueError``
        ``k`` outside ``1..n``, non-square ``r``, or zero-variance Gram column.
    ``numpy.linalg.LinAlgError``
        ``r`` contains ``nan`` entries preventing eigensolver convergence.

    .. rubric:: Examples

    .. code-block:: python

        r = np.array([[1.0, 0.8, 0.7], [0.8, 1.0, 0.75], [0.7, 0.75, 1.0]])
        print(round(rp.corr.absorption(r, 1), 3))

    .. code-block:: text

        0.834

    .. rubric:: See also

    - :func:`absorption_shift`, standardized shift between fast and slow
      absorption ratios.
    - :func:`spectral`, leading eigenpairs.

    .. rubric:: Notes

    Implements the absorption ratio of Kritzman, Li, Page, and Rigobon (2011).
    """
    np = _np()
    # A count, as `spectral`'s `k` is: `True` ran as 1 and `2.0` failed in
    # numpy's slicing (review fable2, Y5).
    if isinstance(k, bool) or not isinstance(k, numbers.Integral):
        msg = (
            f"rheon.corr.absorption: k must be a whole number, but it is {k!r}. Set k to the "
            "number of leading eigenvalues to sum, such as 1."
        )
        raise WrongTypeError(msg)
    k = operator.index(k)
    # `eigvalsh` reads the lower triangle alone: the symmetric part, as
    # `nearest` reads it, so the upper half counts (review 2026-11-23,
    # MATH-6).
    m = _matrix(r, "rheon.corr.absorption")
    vals = np.linalg.eigvalsh(0.5 * (m + m.T))[::-1]
    total = float(vals.sum())
    if not 1 <= k <= vals.size:
        msg = (
            f"rheon.corr.absorption: k must be from 1 to the matrix's {vals.size} columns, but it "
            f"is {k}. Set k to the number of leading eigenvalues to sum, from 1 to {vals.size}."
        )
        raise ValueError(msg)
    return float(vals[:k].sum() / total) if total > 0.0 else float("nan")


def absorption_shift(ar_fast: Any, ar_slow: Any, *, scale: float | None = None) -> Any:
    """Compute the standardized shift between fast and slow absorption-ratio series.

    Use it to detect surges in co-movement by comparing a short-window
    :func:`absorption` series against a long-window baseline in units of the
    baseline's spread.

    .. rubric:: Parameters

    ``ar_fast``, ``ar_slow``
        Aligned sequences or arrays of short-window and long-window absorption
        ratios with identical shape.
    ``scale``
        Optional positive divisor; default ``None`` uses the population
        standard deviation ``np.std(ar_slow)``.

    .. rubric:: Returns

    Float64 array ``(ar_fast - ar_slow) / scale``, or all ``nan`` when
    ``scale <= 0``.

    .. rubric:: Raises

    ``ValueError``
        ``ar_fast`` and ``ar_slow`` have differing shapes.

    .. rubric:: Examples

    .. code-block:: python

        fast = np.array([0.60, 0.62, 0.70, 0.80])
        slow = np.array([0.60, 0.61, 0.63, 0.66])
        print(rp.corr.absorption_shift(fast, slow).round(2))

    .. code-block:: text

        [0.   0.44 3.06 6.11]

    .. rubric:: See also

    - :func:`absorption`, single-matrix absorption ratio.

    .. rubric:: Notes

    Follows Kritzman, Li, Page, and Rigobon (2011). The retired name ``shift``
    raises ``TypeError`` naming this function to avoid confusion with Polars'
    lag operator.
    """
    np = _np()
    fast = np.asarray(ar_fast, dtype=float)
    slow = np.asarray(ar_slow, dtype=float)
    if fast.shape != slow.shape:
        msg = (
            f"rheon.corr.absorption_shift: ar_fast and ar_slow must have the same shape, but they "
            f"have {fast.shape} and {slow.shape}. Pass two series aligned row by row."
        )
        raise ValueError(msg)
    s = float(np.std(slow)) if scale is None else float(scale)
    return (fast - slow) / s if s > 0.0 else np.full_like(fast, np.nan)


#: Renamed :func:`absorption_shift` before 1.0, since Polars' ``shift`` is a
#: lag: the old name is refused, and the error names the new one.
shift = renamed_function("rheon.corr.shift", "rheon.corr.absorption_shift")


def spectral(r: Any, k: int) -> tuple[Any, Any]:
    """Compute the top ``k`` eigenpairs of a symmetric matrix in decreasing order.

    Use it to extract leading correlation factors or rebuild a low-rank
    denoised matrix with :func:`from_spectral`. For the variance share
    explained by the top ``k`` factors, use :func:`absorption`.

    .. rubric:: Parameters

    ``r``
        ``n x n`` symmetric matrix (symmetrized on input),
        :class:`~rheon.gram.Gram`, or
        :meth:`~rheon.polars.ModelBank.closed_groups` row (Grams are read
        without the intercept).
    ``k``
        Positive integer number of eigenpairs to keep (capped at ``n``).

    .. rubric:: Returns

    Tuple ``(values, vectors)``: length-``min(k, n)`` eigenvalues in decreasing
    order and ``(min(k, n), n)`` row eigenvectors, each oriented so its entry
    of largest magnitude is positive.

    .. rubric:: Raises

    :class:`~rheon.WrongTypeError`
        ``k`` is not an integer.
    ``ValueError``
        ``k < 1``, non-square ``r``, or zero-variance Gram column.
    ``numpy.linalg.LinAlgError``
        ``r`` contains ``nan`` entries preventing eigensolver convergence.

    .. rubric:: Examples

    .. code-block:: python

        r = np.array([[1.0, 0.8, 0.7], [0.8, 1.0, 0.75], [0.7, 0.75, 1.0]])
        values, vectors = rp.corr.spectral(r, 1)
        print(values.round(3), vectors.round(3))

    .. code-block:: text

        [2.501] [[0.578 0.59  0.564]]

    .. rubric:: See also

    - :func:`from_spectral`, reconstruct a correlation matrix from eigenpairs.
    - :func:`absorption`, variance share explained by the leading ``k``
      eigenpairs.

    .. rubric:: Notes

    The sign convention matches :func:`rheon.spec.pca` on its first refresh;
    later streaming refreshes track sign continuity and decompose covariance
    rather than correlation unless features have equal variance.
    """
    np = _np()
    wrong_type = isinstance(k, bool) or not isinstance(k, numbers.Integral)
    if wrong_type or operator.index(k) < 1:
        msg = (
            f"rheon.corr.spectral: k must be a whole number of at least 1, but it is {k!r}. Set k "
            "to the number of eigenpairs to keep, 1 or more."
        )
        raise WrongTypeError(msg) if wrong_type else ValueError(msg)
    k = operator.index(k)
    m = _matrix(r, "rheon.corr.spectral")
    # The symmetric part, as `absorption` reads it: `eigh` reads the lower
    # triangle alone.
    vals, vecs = np.linalg.eigh(0.5 * (m + m.T))
    order = np.argsort(vals)[::-1][:k]
    out_vals = vals[order]
    out_vecs = vecs[:, order].T.copy()
    for row in out_vecs:
        j = int(np.argmax(np.abs(row)))
        if row[j] < 0.0:
            row *= -1.0
    return out_vals, out_vecs


def from_spectral(vals: Any, vecs: Any, *, unit_diag: bool = True) -> Any:
    """Reconstruct a matrix from leading eigenpairs, optionally restoring a unit diagonal.

    Use it to turn leading factors from :func:`spectral` (for instance,
    eigenvalues above :func:`mp_edge`'s upper noise edge) into a denoised
    correlation matrix.

    .. rubric:: Parameters

    ``vals``
        1-d array or sequence of ``k`` eigenvalues.
    ``vecs``
        ``k x n`` array of row eigenvectors as returned by :func:`spectral`.
    ``unit_diag``
        When ``True`` (default), add ``1 - diag(V' diag(vals) V)`` to the
        diagonal so the result has unit diagonal. When ``False``, return
        ``V' diag(vals) V`` directly.

    .. rubric:: Returns

    ``n x n`` float64 matrix ``V' diag(vals) V`` (with diagonal set to ``1``
    when ``unit_diag=True``).

    .. rubric:: Raises

    ``ValueError``
        ``vecs`` is not 2-d or its row count does not match ``vals``.

    .. rubric:: Examples

    .. code-block:: python

        r = np.array([[1.0, 0.8, 0.7], [0.8, 1.0, 0.75], [0.7, 0.75, 1.0]])
        top = rp.corr.from_spectral(*rp.corr.spectral(r, 1))   # the one-factor matrix
        print(top.round(3))

    .. code-block:: text

        [[1.    0.852 0.815]
         [0.852 1.    0.832]
         [0.815 0.832 1.   ]]

    .. rubric:: See also

    - :func:`spectral`, extract the leading eigenpairs.
    - :func:`mp_edge`, Marchenko-Pastur upper noise edge.

    .. rubric:: Notes

    When ``vals`` and ``vecs`` are the leading eigenpairs of a correlation
    matrix, the discarded tail is positive semidefinite, so
    ``1 - diag(V' diag(vals) V) >= 0`` and restoring unit diagonal keeps the
    reconstructed matrix positive semidefinite.
    """
    np = _np()
    lam = np.asarray(vals, dtype=float).reshape(-1)
    v = np.asarray(vecs, dtype=float)
    if v.ndim != 2 or v.shape[0] != lam.size:
        msg = (
            f"rheon.corr.from_spectral: {lam.size} eigenvalues need {lam.size} eigenvectors, one "
            f"for each row of vecs, but vecs has shape {v.shape}. Pass vecs with one row for "
            "each entry of vals, as rheon.corr.spectral returns them."
        )
        raise ValueError(msg)
    m = v.T @ (lam[:, None] * v)
    if unit_diag:
        m = m + np.diag(1.0 - np.diag(m))
    return m


def block_means(r: Any, labels: Sequence[Any]) -> tuple[Any, Any]:
    """Compute mean correlations within and between labeled column blocks.

    Use it to summarize a correlation matrix by group (such as sector) or feed
    :func:`from_blocks`. For a single global mean correlation, use
    :func:`equicorr`.

    .. rubric:: Parameters

    ``r``
        ``k x k`` correlation matrix, :class:`~rheon.gram.Gram`, or
        :meth:`~rheon.polars.ModelBank.closed_groups` row (Grams are read
        without the intercept).
    ``labels``
        Length-``k`` sequence of block labels (any equality-comparable type).

    .. rubric:: Returns

    Tuple ``(B, counts)`` of shape ``(n_blocks, n_blocks)`` ordered by first
    label appearance. ``B[a, b]`` is the mean of finite off-diagonal entries
    between blocks ``a`` and ``b`` (``nan`` if ``counts[a, b] == 0``, such as a
    singleton block's diagonal), and ``counts[a, b]`` is the number of finite
    off-diagonal entries averaged.

    .. rubric:: Raises

    ``ValueError``
        ``len(labels) != k``, non-square ``r``, or zero-variance Gram column.

    .. rubric:: Examples

    .. code-block:: python

        r = np.array([[1.0, 0.6, 0.1, 0.0],
                      [0.6, 1.0, 0.2, 0.1],
                      [0.1, 0.2, 1.0, 0.5],
                      [0.0, 0.1, 0.5, 1.0]])
        means, counts = rp.corr.block_means(r, ["a", "a", "b", "b"])
        print(means, counts.tolist())

    .. code-block:: text

        [[0.6 0.1]
         [0.1 0.5]] [[2, 4], [4, 2]]

    .. rubric:: See also

    - :func:`from_blocks`, expand block means back into a ``k x k`` matrix.
    - :func:`equicorr`, single mean off-diagonal correlation.
    """
    np = _np()
    m = _matrix(r, "rheon.corr.block_means")
    lab = list(labels)
    if len(lab) != m.shape[0]:
        msg = (
            f"rheon.corr.block_means: labels must name a block for each of the matrix's "
            f"{m.shape[0]} columns, but it holds {len(lab)} labels. Pass one label for each column."
        )
        raise ValueError(msg)
    names: list[Any] = []
    for value in lab:
        if value not in names:
            names.append(value)
    idx = [np.array([i for i, v in enumerate(lab) if v == name]) for name in names]
    nb = len(names)
    b = np.full((nb, nb), np.nan)
    counts = np.zeros((nb, nb), dtype=np.int64)
    for a in range(nb):
        for c in range(nb):
            block = m[np.ix_(idx[a], idx[c])]
            mask = np.ones(block.shape, dtype=bool)
            if a == c:
                np.fill_diagonal(mask, False)
            vals = block[mask]
            vals = vals[np.isfinite(vals)]
            counts[a, c] = vals.size
            if vals.size:
                b[a, c] = float(vals.mean())
    return b, counts


def from_blocks(b: Any, labels: Sequence[Any]) -> Any:
    """Expand a symmetric block-correlation table into a full block-equicorrelation matrix.

    Use it to turn :func:`block_means` output (or a custom block table) into a
    structured correlation matrix or prediction. The result has an exact unit
    diagonal; if the block table yields an indefinite matrix, project it with
    :func:`nearest`.

    .. rubric:: Parameters

    ``b``
        Symmetric ``n_blocks x n_blocks`` table of block correlations (within
        ``1e-12`` symmetry tolerance; ``nan`` matches ``nan``) ordered by first
        label appearance in ``labels``.
    ``labels``
        Length-``k`` sequence assigning each output column to a block.

    .. rubric:: Returns

    ``k x k`` float64 array with ``1.0`` on the diagonal and
    ``b[block(i), block(j)]`` off the diagonal.

    .. rubric:: Raises

    ``ValueError``
        ``b`` shape does not match the number of distinct labels, or ``b`` is
        asymmetric beyond ``1e-12``.

    .. rubric:: Examples

    .. code-block:: python

        b = np.array([[0.6, 0.1], [0.1, 0.5]])
        print(rp.corr.from_blocks(b, ["a", "a", "b", "b"]))

    .. code-block:: text

        [[1.  0.6 0.1 0.1]
         [0.6 1.  0.1 0.1]
         [0.1 0.1 1.  0.5]
         [0.1 0.1 0.5 1. ]]

    .. rubric:: See also

    - :func:`block_means`, summarize a matrix into a block table.
    - :func:`nearest`, project a non-PSD block matrix onto the correlation
      cone.
    """
    np = _np()
    bm = np.asarray(b, dtype=float)
    lab = list(labels)
    names: list[Any] = []
    for value in lab:
        if value not in names:
            names.append(value)
    if bm.shape != (len(names), len(names)):
        msg = (
            f"rheon.corr.from_blocks: labels name {len(names)} blocks, so b must be a "
            f"{len(names)} by {len(names)} matrix, but it has shape {bm.shape}. Pass one row "
            "and one column of b for each block, in the order the labels first name them."
        )
        raise ValueError(msg)
    if not np.allclose(bm, bm.T, rtol=0.0, atol=1e-12, equal_nan=True):
        # The first pair that fails the check: a NaN against a number is
        # one, which `nanargmax` skipped for the largest of the others
        # (review 2026-11-23, MATH-6).
        bad = ~np.isclose(bm, bm.T, rtol=0.0, atol=1e-12, equal_nan=True)
        i, j = (int(v) for v in np.argwhere(bad)[0])
        msg = (
            f"rheon.corr.from_blocks: b must be symmetric, but b[{i}, {j}] is {bm[i, j]:.3g} and "
            f"b[{j}, {i}] is {bm[j, i]:.3g}. Pass a symmetric table, such as (b + b.T) / 2."
        )
        raise ValueError(msg)
    of = np.array([names.index(v) for v in lab])
    m = bm[np.ix_(of, of)]
    np.fill_diagonal(m, 1.0)
    return m


# --- the noise floor ---------------------------------------------------------


def mp_edge(n: int, m: int, sigma2: float = 1.0) -> tuple[float, float]:
    """Compute the Marchenko-Pastur lower and upper eigenvalue noise edges.

    Use it to distinguish signal eigenvalues above the upper edge from bulk
    noise eigenvalues between the edges. For the bulk density curve itself, use
    :func:`mp_density`.

    .. rubric:: Parameters

    ``n``
        Finite positive observation count.
    ``m``
        Finite positive series count.
    ``sigma2``
        Finite positive noise variance. Default ``1.0`` (correlation matrices).

    .. rubric:: Returns

    Tuple ``(lam_minus, lam_plus)`` of floats:
    ``sigma2 * (1 - 1 / sqrt(Q))**2`` and ``sigma2 * (1 + 1 / sqrt(Q))**2``
    with ``Q = n / m``.

    .. rubric:: Raises

    ``ValueError``
        Non-positive or non-finite ``n``, ``m``, or ``sigma2``.

    .. rubric:: Examples

    .. code-block:: python

        lo, hi = rp.corr.mp_edge(n=400, m=100)
        print(round(lo, 3), round(hi, 3))

    .. code-block:: text

        0.25 2.25

    .. rubric:: See also

    - :func:`mp_density`, bulk density between the edges.
    - :func:`spectral`, empirical eigenvalues to compare against ``lam_plus``.

    .. rubric:: Notes

    Eigenvalues of an i.i.d. noise correlation matrix concentrate inside
    ``[lam_minus, lam_plus]`` as ``n, m -> inf`` with ``n / m = Q`` (Laloux,
    Cizeau, Bouchaud, and Potters, 1999).
    """
    return _mp_edge(n, m, sigma2, "rheon.corr.mp_edge")


def _mp_edge(n: int, m: int, sigma2: float, who: str) -> tuple[float, float]:
    """:func:`mp_edge`, its refusal naming ``who``, the call the reader made."""
    # NaN passed `n <= 0` and made NaN edges; an infinite count, edges that
    # bound nothing (review 2026-11-23, MATH-6).
    if not (0 < n < float("inf") and 0 < m < float("inf")):
        msg = (
            f"{who}: n and m must be finite numbers above 0, but they are {n} and {m}. "
            "Set n to the number of rows and m to the number of columns."
        )
        raise ValueError(msg)
    # A variance is above 0: a negative one put the lower edge above the
    # upper, and 0 or NaN edges that bound nothing (review fable2, Y5).
    if not 0.0 < sigma2 < float("inf"):
        msg = (
            f"{who}: sigma2 must be a finite number above 0, but it is {sigma2!r}. Set sigma2 "
            "to the noise variance, 1 for a correlation matrix, or leave it out."
        )
        raise ValueError(msg)
    q = n / m
    root = (1.0 / q) ** 0.5
    return sigma2 * (1.0 - root) ** 2, sigma2 * (1.0 + root) ** 2


def mp_density(lam: Any, n: int, m: int, sigma2: float = 1.0) -> Any:
    """Evaluate the Marchenko-Pastur eigenvalue density at ``lam``.

    Use it to overlay the theoretical noise spectrum against empirical
    eigenvalues from :func:`spectral`. For the support bounds alone, use
    :func:`mp_edge`.

    .. rubric:: Parameters

    ``lam``
        Scalar or array of eigenvalues.
    ``n``, ``m``, ``sigma2``
        As in :func:`mp_edge`.

    .. rubric:: Returns

    Float64 array of ``lam``'s shape, equal to
    ``(Q / (2 pi sigma2)) * sqrt((lam_plus - lam) * (lam - lam_minus)) / lam``
    strictly inside ``(max(0, lam_minus), lam_plus)`` and ``0.0`` outside.

    .. rubric:: Raises

    ``ValueError``
        As in :func:`mp_edge`.

    .. rubric:: Examples

    .. code-block:: python

        print(rp.corr.mp_density([0.1, 1.0, 3.0], n=400, m=100).round(3))

    .. code-block:: text

        [0.    0.616 0.   ]

    .. rubric:: See also

    - :func:`mp_edge`, support edges ``(lam_minus, lam_plus)``.
    """
    np = _np()
    lo, hi = _mp_edge(n, m, sigma2, "rheon.corr.mp_density")
    x = np.asarray(lam, dtype=float)
    q = n / m
    inside = (x > lo) & (x < hi) & (x > 0.0)
    out = np.zeros_like(x)
    with np.errstate(invalid="ignore"):
        out = np.where(
            inside,
            q / (2.0 * np.pi * sigma2) * np.sqrt(np.clip((hi - x) * (x - lo), 0.0, None)) / x,
            0.0,
        )
    return out


def signal_share(z_blocks: Any, n_kish_blocks: Any) -> Any:
    """Estimate the fraction of across-block correlation variance exceeding sampling noise.

    Use it to check whether block-by-block correlations genuinely vary over
    time or fluctuate within their sampling variance; ``0.0`` indicates all
    observed variation is consistent with noise.

    .. rubric:: Parameters

    ``z_blocks``
        Fisher-``z`` correlations (:func:`to_z`) across ``B`` blocks: shape
        ``(B,)`` for one pair or ``(B, p)`` for ``p`` pairs.
    ``n_kish_blocks``
        Length-``B`` sequence of per-block sample sizes: Kish's effective
        sample size ``n_kish`` from :meth:`~rheon.polars.ModelBank.gram` (not
        ``weight_sum``) or raw block row counts.

    .. rubric:: Returns

    Scalar float (for 1-d ``z_blocks``) or length-``p`` array:
    ``clip(1 - mean_b(1 / (n_b - 3)) / var_b(z_b), 0, 1)`` using ``ddof=1``.
    Returns ``nan`` when ``B < 2`` or any block has ``n_b <= 3``.

    .. rubric:: Raises

    ``ValueError``
        ``len(n_kish_blocks)`` does not match the number of blocks in
        ``z_blocks``.

    .. rubric:: Examples

    .. code-block:: python

        z = rp.corr.to_z(np.array([0.10, 0.35, 0.05, 0.40]))   # one pair's weekly correlations
        print(round(rp.corr.signal_share(z, [200, 200, 200, 200]), 3))

    .. code-block:: text

        0.855

    .. rubric:: See also

    - :func:`fisher_se`, sampling standard error for a single correlation.

    .. rubric:: Notes

    Because Fisher's ``z`` has approximate sampling variance ``1 / (n - 3)``,
    ``mean_b(1 / (n_b - 3)) / var_b(z_b)`` estimates the noise variance share
    and one minus that ratio estimates the signal share.
    """
    np = _np()
    z = np.asarray(z_blocks, dtype=float)
    n = np.asarray(n_kish_blocks, dtype=float).reshape(-1)
    flat = z.ndim == 1
    zz = z.reshape(-1, 1) if flat else z
    if zz.shape[0] != n.size:
        msg = (
            f"rheon.corr.signal_share: n_kish_blocks must hold one sample size for each of the "
            f"{zz.shape[0]} blocks (rows) of z_blocks, but it holds {n.size}. Pass one sample "
            "size for each row of z_blocks."
        )
        raise ValueError(msg)
    with np.errstate(divide="ignore", invalid="ignore"):
        floor = np.mean(np.where(n > 3.0, 1.0 / (n - 3.0), np.nan))
        observed = np.var(zz, axis=0, ddof=1) if zz.shape[0] > 1 else np.full(zz.shape[1], np.nan)
        share = np.clip(1.0 - floor / observed, 0.0, 1.0)
    return float(share[0]) if flat else share


# --- scoring a forecast ------------------------------------------------------


def loss(
    fcst: Any, real: Any, kind: str = "qlike", *, mu: Any = None, n: int | None = None
) -> float:
    """Score a predicted correlation or covariance matrix against a realized matrix.

    Use it to compare competing matrix predictions (such as two
    :func:`rheon.spec.ew_cov` specs against a subsequent period's realized
    matrix); lower values are better.

    .. rubric:: Parameters

    ``fcst``
        Predicted ``k x k`` matrix ``F``, :class:`~rheon.gram.Gram`, or
        :meth:`~rheon.polars.ModelBank.closed_groups` row (Grams are read
        without the intercept).
    ``real``
        Realized ``k x k`` matrix ``R`` in any accepted form with the same
        shape as ``fcst``.
    ``kind``
        Loss rule: ``"qlike"`` (default, Gaussian quasi-likelihood shifted so
        ``loss(R, R) == 0``), ``"z_mse"`` (variance-scaled squared Fisher-``z``
        error; requires ``n``), or ``"minvar"`` (Engle-Colacito realized
        variance of the minimum-variance portfolio built from ``F``).
    ``mu``
        Optional length-``k`` finite expected-return vector for ``"minvar"``.
        Default ``None`` uses a vector of ones.
    ``n``
        Sample size strictly above ``3`` required when ``kind="z_mse"``.

    .. rubric:: Returns

    Float loss:

    .. code-block:: text

        qlike   tr(F^-1 R) - log det(F^-1 R) - k
        z_mse   sum_{i<j} (z_ij(F) - z_ij(R))**2 * (n - 3)
        minvar  w' R w,    w = F^-1 mu / (mu' F^-1 mu)

    Returns ``nan`` when undefined (non-positive-definite ``F``; non-positive-
    definite ``R`` under ``"qlike"``; indefinite ``R`` under ``"minvar"``; or
    zero denominator).

    .. rubric:: Raises

    ``ValueError``
        Invalid ``kind``, mismatched shapes, missing or invalid ``n`` under
        ``"z_mse"``, invalid ``mu``, non-square array, or zero-variance Gram
        column.

    .. rubric:: Examples

    .. code-block:: python

        real = np.array([[1.0, 0.5], [0.5, 1.0]])
        good = np.array([[1.0, 0.4], [0.4, 1.0]])
        flat = np.eye(2)
        print(round(rp.corr.loss(good, real), 4), round(rp.corr.loss(flat, real), 4))

    .. code-block:: text

        0.0181 0.2877

    .. rubric:: See also

    - :func:`to_z`, Fisher transform used by ``kind="z_mse"``.

    .. rubric:: Notes

    Both ``"qlike"`` and ``"minvar"`` (Engle and Colacito, 2006) are minimized
    at ``F = R``, making them proper scoring rules for covariance prediction.
    """
    np = _np()
    f = _matrix(fcst, "rheon.corr.loss", "fcst")
    r = _matrix(real, "rheon.corr.loss", "real")
    if f.shape != r.shape:
        msg = (
            f"rheon.corr.loss: fcst and real must have the same shape, but they have {f.shape} "
            f"and {r.shape}. Pass two matrices of the same columns."
        )
        raise ValueError(msg)
    k = f.shape[0]

    def eigs(m: Any) -> Any:
        return np.linalg.eigvalsh(0.5 * (m + m.T))

    if kind == "qlike":
        # Both must be positive definite: two matrices with the same count
        # of negative eigenvalues give `det(F^-1 R) > 0`, and `-I` scored
        # better against `I` than `I` did.
        if not (eigs(f).min() > 0.0 and eigs(r).min() > 0.0):
            return float("nan")
        try:
            m = np.linalg.solve(f, r)
        except np.linalg.LinAlgError:
            # A forecast with no inverse, such as `nearest` returns on
            # Higham's own examples: undefined, as the docstring says, where
            # numpy's error came through (review round 4, YB13).
            return float("nan")
        sign, logdet = np.linalg.slogdet(m)
        if sign <= 0.0:
            return float("nan")
        return float(np.trace(m) - logdet - k)
    if kind == "z_mse":
        if n is None:
            msg = (
                'rheon.corr.loss: kind="z_mse" needs n, the sample size behind the correlations, '
                "but it is not set. Set n to the number of rows the correlations were computed "
                "from."
            )
            raise ValueError(msg)
        # The z's sampling variance is `1 / (n - 3)`: `n` a number above 3,
        # not a bool, which Python reads as 1.
        if (
            isinstance(n, bool)
            or not isinstance(n, (int, float, np.integer, np.floating))
            or not (math.isfinite(n) and n > 3)
        ):
            msg = (
                f'rheon.corr.loss: kind="z_mse" needs n above 3, the fewest rows at which the '
                f"z's sampling variance is defined, but it is {n!r}. Set n to the number of rows "
                "the correlations were computed from."
            )
            raise ValueError(msg)
        iu = np.triu_indices(k, 1)
        d = to_z(f[iu]) - to_z(r[iu])
        return float((d * d).sum() * (n - 3))
    if kind == "minvar":
        m = np.ones(k) if mu is None else np.asarray(mu, dtype=float).reshape(-1)
        if m.shape != (k,) or not np.isfinite(m).all():
            some = "" if np.isfinite(m).all() else ", not all finite"
            msg = (
                f"rheon.corr.loss: mu must hold one finite expected return for each of the {k} "
                f"columns, but it has {m.size} values{some}. Pass a vector of one expected return "
                "per column."
            )
            raise ValueError(msg)
        # A forecast that is not positive definite holds no minimum-variance
        # portfolio, and a realized matrix with a negative eigenvalue gives
        # some portfolio a negative variance.
        ev_r = eigs(r)
        if not (eigs(f).min() > 0.0 and ev_r.min() >= -1e-12 * max(abs(ev_r).max(), 1.0)):
            return float("nan")
        try:
            w = np.linalg.solve(f, m)
        except np.linalg.LinAlgError:
            return float("nan")
        denom = float(m @ w)
        if denom == 0.0:
            return float("nan")
        w = w / denom
        return float(w @ r @ w)
    msg = (
        f'rheon.corr.loss: kind must be "qlike", "z_mse" or "minvar", but it is {kind!r}. '
        "Set kind to one of those words."
    )
    raise ValueError(msg)


# --- undoing the Epps attenuation --------------------------------------------


def epps_invert(gram_or_row: Any, *, lags: int) -> Any:
    """Undo Epps attenuation over ``lags`` rows using lagged co-moments.

    Use it to recover coarse-interval correlation from fine-interval
    :func:`rheon.spec.ew_cov` lagged co-moments when asynchronous updates bias
    contemporaneous correlations toward zero. To align asynchronous ticks
    before fitting instead, use :func:`rheon.polars.stream.refresh_time`.

    .. rubric:: Parameters

    ``gram_or_row``
        A :class:`~rheon.gram.Gram` from :meth:`~rheon.polars.ModelBank.gram`
        or a :meth:`~rheon.polars.ModelBank.closed_groups` row containing
        ``lags`` and ``lag_comoments`` for every lag ``1 .. lags - 1`` (built
        with ``rp.spec.ew_cov(..., lags=list(range(1, lags)))``).
    ``lags``
        Coarser horizon in rows, at least ``1`` (``lags=1`` returns the
        contemporaneous correlation).

    .. rubric:: Returns

    ``k x k`` float64 correlation matrix at horizon ``lags`` over non-intercept
    columns, with ``nan`` on the row and column of any series whose implied
    long-run variance at ``lags`` is non-positive.

    .. rubric:: Raises

    ``ValueError``
        ``lags < 1`` or any lag in ``1 .. lags - 1`` is missing from
        ``gram_or_row``.

    .. rubric:: Examples

    This code reads ``trades`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        quotes = trades.filter(pl.col("price").is_null()).with_columns(
            ret=pl.col("mid").diff().over("symbol")
        )
        pair = quotes.pivot(on="symbol", index="ts", values="ret").fill_null(0.0)
        spec = rp.spec.ew_cov("cov", features=["AAA", "BBB"], half_life=float("inf"), lags=[1, 2])
        bank = rp.ModelBank([spec])
        bank.fit_predict(pair)
        g = bank.gram("cov")[0]
        print(round(float(rp.corr.epps_invert(g, lags=1)[0, 1]), 3),
              round(float(rp.corr.epps_invert(g, lags=3)[0, 1]), 3))

    .. code-block:: text

        -0.001 0.418

    .. rubric:: See also

    - :func:`rheon.gram.correlation`, contemporaneous single-row correlation.
    - :func:`rheon.polars.stream.refresh_time`, tick alignment before fitting.

    .. rubric:: Notes

    Implements Toth and Kertesz equation (12) with triangular Bartlett weights
    over lags ``x = -(L - 1) .. (L - 1)`` (``L = lags`` and
    ``C_{-x}[a, b] = C_x[b, a]``):

    .. code-block:: text

        rho_L[a, b] = sum_x (L - |x|) C_x[a, b]
                      / sqrt(sum_x (L - |x|) C_x[a, a] * sum_x (L - |x|) C_x[b, b])
    """
    np = _np()
    from rheon import gram as _gram

    g = gram_or_row
    if not (isinstance(g, dict) and "comoments" in g):
        g = _gram.from_row(gram_or_row)
    if lags < 1:
        msg = (
            f"rheon.corr.epps_invert: lags must be at least 1, but it is {lags}. "
            "Set lags to 1 or more."
        )
        raise ValueError(msg)
    # Whatever form `gram()` handed it over in, packed or float32.
    c0 = _gram._comoments(np, g)
    k = c0.shape[0]
    have = list(g.get("lags") or [])
    lag_c = g.get("lag_comoments")
    need = list(range(1, lags))
    missing = [ell for ell in need if ell not in have]
    if missing:
        msg = (
            f"rheon.corr.epps_invert: lags = {lags} needs the lags {need}, but lag {missing[0]} is "
            f"not in the input, which has {have or 'none'}. Fit the ew_cov spec with "
            f"lags=list(range(1, {lags})), or lower lags."
        )
        raise ValueError(msg)
    num = float(lags) * c0
    for ell in need:
        cl = np.asarray(lag_c[have.index(ell)], dtype=float)
        num = num + (lags - ell) * (cl + cl.T)
    auto = np.diag(num)
    # A long-run variance the lags make 0 or negative has no square root:
    # its column correlates with nothing. Two negative ones multiply to a
    # positive number, which read a finite correlation, as large as 1.56.
    ok = auto > 0.0
    s = np.sqrt(np.where(ok, auto, np.nan))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / np.outer(s, s)
    out[~np.isfinite(out)] = np.nan
    np.fill_diagonal(out, np.where(ok, 1.0, np.nan))
    assert out.shape == (k, k)
    # Without the intercept, as every function here reads a Gram.
    cols = _gram._columns(g, "rheon.corr.epps_invert")
    keep = [i for i, c in enumerate(cols) if c != _gram.INTERCEPT]
    return out[np.ix_(keep, keep)]


def fisher_se(
    n: float, rho: float | None = None, phi_a: float | None = None, phi_b: float | None = None
) -> float:
    """Compute the standard error of Fisher's ``z`` or of a sample correlation ``rho``.

    Use it to evaluate whether a correlation differs from zero or from another
    estimate beyond sampling noise, optionally inflated for AR(1)
    autocorrelation in both series.

    .. rubric:: Parameters

    ``n``
        Number of observations (or Kish effective sample size).
    ``rho``
        Optional correlation in ``[-1, 1]``. Default ``None`` returns the
        standard error of Fisher's ``z``; setting ``rho`` multiplies by
        ``1 - rho**2`` (delta-method standard error of ``rho``).
    ``phi_a``, ``phi_b``
        Optional pair of AR(1) coefficients (must be passed together with
        ``-1 < phi_a * phi_b < 1``) inflating the standard error for linear
        serial dependence (see Notes).

    .. rubric:: Returns

    Float standard error:

    .. code-block:: text

        se = 1 / sqrt(n - 3)                                  # of z
           * (1 - rho**2)                                     # with rho
           * sqrt((1 + phi_a phi_b) / (1 - phi_a phi_b))      # with both phi

    Returns ``nan`` when ``n <= 3``.

    .. rubric:: Raises

    ``ValueError``
        ``rho`` outside ``[-1, 1]``, only one of ``phi_a`` / ``phi_b`` given,
        or ``phi_a * phi_b`` outside ``(-1, 1)``.

    .. rubric:: Examples

    .. code-block:: python

        print(round(rp.corr.fisher_se(103), 4), round(rp.corr.fisher_se(103, rho=0.5), 4),
              round(rp.corr.fisher_se(103, phi_a=0.5, phi_b=0.5), 4))

    .. code-block:: text

        0.1 0.075 0.1291

    .. rubric:: See also

    - :func:`to_z`, Fisher ``z`` transform.
    - :func:`signal_share`, block-level variance share above sampling noise.

    .. rubric:: Notes

    The AR(1) inflation follows Bartlett's formula under zero true cross-
    correlation and linear dependence; under ARCH-type conditional
    heteroskedasticity, fourth-moment effects widen true sampling variance
    beyond this formula.
    """
    if rho is not None and not -1.0 <= rho <= 1.0:
        msg = (
            f"rheon.corr.fisher_se: rho must be a correlation, from -1 to 1, but it is {rho!r}. "
            "Set rho to the correlation whose error you want, or leave it out for the error "
            "of Fisher's z."
        )
        raise ValueError(msg)
    if (phi_a is None) != (phi_b is None):
        msg = (
            "rheon.corr.fisher_se: phi_a and phi_b must be given together, since the inflation "
            "reads both series, but only one is set. Set both, or neither."
        )
        raise ValueError(msg)
    p = None if phi_a is None or phi_b is None else phi_a * phi_b
    if p is not None and not -1.0 < p < 1.0:
        msg = (
            f"rheon.corr.fisher_se: the product of phi_a and phi_b must be above -1 and below "
            f"1, but it is {p:.3g}. Set each to an AR(1) coefficient above -1 and below 1."
        )
        raise ValueError(msg)
    if n <= 3:
        return float("nan")
    se = (n - 3.0) ** -0.5
    if rho is not None:
        se *= 1.0 - rho * rho
    if p is not None:
        se *= ((1.0 + p) / (1.0 - p)) ** 0.5
    return float(se)


def _label_unstable() -> None:
    """Wrap every public callable in ``__all__`` with :func:`unstable`.

    Under ``RHEON_WARN_UNSTABLE=1``, each top-level call raises
    :class:`rheon.UnstableWarning` once even if it invokes sibling functions;
    non-callable constants in ``__all__`` are left unchanged.
    """
    here = globals()
    for name in __all__:
        if callable(here[name]):
            here[name] = unstable(f"rheon.corr.{name}")(here[name])


_label_unstable()
