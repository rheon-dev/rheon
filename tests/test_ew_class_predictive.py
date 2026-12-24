"""``ew_class``'s probabilities against scipy's ``multivariate_t``.

A class is scored by the density its rows predict for the next one: the
posterior predictive of a Gaussian whose precision has a Wishart prior and
whose mean has a flat one, as Murphy (2007), *Conjugate Bayesian
analysis of the Gaussian distribution*, sections 8 and 9, gives it. Here each
class's moments are numpy's over the rows themselves, and the density and its
constant are scipy's.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats

from rheon import polars as rp

TIER = "essential"

CLASSES = ["a", "b", "c"]
PRECISION_PRIOR = 0.1


def stream(k: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Three correlated Gaussian classes; the third is first seen at row 40."""
    r = np.random.default_rng(seed)
    y = r.choice(3, n, p=[0.5, 0.3, 0.2])
    y = np.where((y == 2) & (np.arange(n) < 40), 0, y)
    mix = r.normal(size=(k, k)) / np.sqrt(k) + np.eye(k)
    return 0.8 * y[:, None] + r.normal(size=(n, k)) @ mix, y


def predictive(x, xs, ys, shape):
    """The three probabilities at ``x`` after the rows ``xs`` of classes ``ys``."""
    k, total = len(x), len(ys)
    counts = np.array([(ys == c).sum() for c in range(3)])
    seen = [c for c in range(3) if counts[c]]
    share = (counts + 1 / 3) / (total + 1)

    def scatter(c):
        d = xs[ys == c] - xs[ys == c].mean(axis=0)
        return d.T @ d

    ridge = PRECISION_PRIOR * np.eye(k)
    pooled = sum(scatter(c) + ridge for c in seen) / total
    prior_rows = 3 if shape == "diag" else k + 2
    keep = 0.0 if shape == "diag" else total / (total + prior_rows)
    prior = keep * pooled + (1 - keep) * np.diag(np.diag(pooled))
    spread = np.diag(sum(scatter(c) for c in seen)) / total
    vary = spread > 1e-14
    log_p = np.full(3, -np.inf)
    for c in seen:
        n = counts[c]
        centre, widen = xs[ys == c].mean(axis=0), 1 + 1 / n
        if shape == "tied":
            df = total - len(seen) + 3
            matrix = (total + prior_rows) * prior * widen / df
        else:
            # The prior's centre at the class's own mean variance.
            df = n + 2
            size = np.diag(scatter(c))[vary] / n / spread[vary]
            tau = (n * size.mean() + 3) / (n + 2) if vary.any() else 1.0
            matrix = (scatter(c) + ridge + prior_rows * tau * prior) * widen / df
        if shape == "diag":
            density = stats.t.logpdf(x, df, centre, np.sqrt(np.diag(matrix))).sum()
        else:
            density = stats.multivariate_t.logpdf(x, centre, matrix, df)
        log_p[c] = np.log(share[c]) + density
    p = np.exp(log_p - log_p.max())
    # A class not seen has its share, and the others divide the rest.
    return np.where(counts > 0, share[seen].sum() * p / p.sum(), share)


@pytest.mark.parametrize("shape", ["full", "tied", "diag"])
@pytest.mark.parametrize("k", [2, 5])
def test_the_probabilities_are_scipys_multivariate_t(shape, k):
    n = 160
    xs, ys = stream(k, n, seed=k)
    names = [f"x{i}" for i in range(k)]
    df = pl.DataFrame({m: xs[:, i] for i, m in enumerate(names)}).with_columns(
        y=pl.Series([CLASSES[c] for c in ys])
    )
    spec = rp.spec.ew_class(
        "m",
        features=names,
        label="y",
        classes=CLASSES,
        half_life=float("inf"),
        precision_prior=PRECISION_PRIOR,
        covariance_type=shape,
        min_weight=1.0,
    )
    out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
    got = out.select([f"p_{c}" for c in CLASSES]).to_numpy()
    assert np.isnan(got[0].astype(float)).all()
    want = np.array([predictive(xs[i], xs[:i], ys[:i], shape) for i in range(1, n)])
    np.testing.assert_allclose(got[1:].astype(float), want, rtol=1e-9)
    # Before the third class comes, it has its share whatever the row.
    share = 1 / 3 / np.arange(2, 41)
    np.testing.assert_allclose(got[1:40, 2].astype(float), share, rtol=1e-12)
