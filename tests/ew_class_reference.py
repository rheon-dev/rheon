"""``ew_class``'s posteriors from its classes' moments, scipy's densities.

A class is scored by the density its rows predict for the next one: the
posterior predictive of a Gaussian whose precision has a Wishart prior and
whose mean has a flat one, as Murphy (2007), *Conjugate Bayesian analysis of
the Gaussian distribution*, sections 8 and 9, gives it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import special, stats


def size_of(n: float, t: float) -> float:
    """A class's mean variance over the pool's, ``t`` from ``n`` rows, under a
    normal prior at 0 on its log worth 3 rows: ``exp(u)`` at the root of
    ``n t exp(-u) - (n - 1) - 3 u``. With ``v = u + (n - 1) / 3`` that is
    ``v + ln v = ln(n t / 3) + (n - 1) / 3``, Wright's omega function."""
    if t == 0:
        return np.exp(-(n - 1) / 3)
    return np.exp(special.wrightomega(np.log(n * t / 3) + (n - 1) / 3) - (n - 1) / 3)


def posteriors(
    x: np.ndarray,
    weights: Sequence[float],
    squares: Sequence[float],
    means: Sequence[np.ndarray],
    covs: Sequence[np.ndarray],
    ridges: Sequence[float],
    shape: str,
    *,
    shrunk: Sequence[np.ndarray] | None = None,
    pooled: np.ndarray | None = None,
) -> np.ndarray:
    """Every class's probability at ``x``. ``weights`` and ``squares`` are each
    class's sums of its rows' weights and of their squares, ``means`` and
    ``covs`` its weighted moments with no correction for the mean, ``ridges``
    what is added to each diagonal; a class of weight 0 is not yet seen.
    ``shrunk`` are the classes' covariances after shrinkage (``"full"``), and
    ``pooled`` the pooled one after it, its ridge left out (``"tied"``)."""
    w, q = np.asarray(weights, float), np.asarray(squares, float)
    x, k = np.asarray(x, float), len(x)
    seen = np.flatnonzero(w > 0)
    pi, total = w / w.sum(), w.sum() ** 2 / q[seen].sum()
    rows = np.zeros(len(w))
    rows[seen] = w[seen] ** 2 / q[seen]
    share = (total * pi + 1 / len(w)) / (total + 1)

    eye = np.eye(k)
    ridge = sum(pi[c] * ridges[c] for c in seen) * eye
    raw = sum(pi[c] * np.asarray(covs[c]) for c in seen)
    means_est = sum(pi[d] * total / rows[d] for d in seen)
    tied = shape == "tied"
    debias = 1.0 if tied else total / max(total - means_est, 1.0)
    whole = (raw * debias if pooled is None else pooled) + ridge
    dim = 1 if shape == "diag" else k
    prior_rows = (k + 2) if tied else (dim + 1)
    keep = 0.0 if shape == "diag" else total / (total + prior_rows)
    prior = keep * whole + (1 - keep) * np.diag(np.diag(whole))
    vary = np.diag(raw) > 0

    log_p = np.full(len(w), -np.inf)
    for c in seen:
        n, widen = rows[c], 1 + 1 / rows[c]
        if tied:
            df = max(total - means_est + 3, 3)
            matrix = (total + prior_rows) * prior * widen / df
        else:
            # The prior's centre at the class's own mean variance.
            df = max(n + dim + 2, dim + 3)
            tau = 1.0
            if vary.any():
                tau = size_of(n, (np.diag(covs[c])[vary] / np.diag(raw)[vary]).mean())
            own = (covs[c] if shrunk is None else shrunk[c]) + ridges[c] * eye
            matrix = (n * own + prior_rows * tau * prior) * widen / df
        if shape == "diag":
            scale = np.sqrt(np.diag(matrix))
            density = stats.t.logpdf(x, df, means[c], scale).sum()
        else:
            density = stats.multivariate_t.logpdf(x, means[c], matrix, df)
        log_p[c] = np.log(share[c]) + density
    p = np.exp(log_p - log_p.max())
    # A class not seen has its share, and the others divide the rest.
    return np.where(w > 0, share[seen].sum() * p / p.sum(), share)
