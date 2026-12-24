"""``ew_class``'s probabilities against scipy's ``multivariate_t``.

A class is scored by the density its rows predict for the next one: the
posterior predictive of a Gaussian whose precision has a Wishart prior and
whose mean has one row of prior, as Murphy (2007), *Conjugate Bayesian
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
    grand = xs.mean(axis=0)

    def scatter(c):
        rows = xs[ys == c]
        if len(rows) == 0:
            return np.zeros((k, k))
        d = rows - rows.mean(axis=0)
        return d.T @ d + PRECISION_PRIOR * np.eye(k)

    pooled = sum(scatter(c) for c in range(3)) / total
    prior_rows = 3 if shape == "diag" else k + 2
    keep = 0.0 if shape == "diag" else total / (total + prior_rows)
    prior = keep * pooled + (1 - keep) * np.diag(np.diag(pooled))
    log_p = np.empty(3)
    for c, n in enumerate(counts):
        own = xs[ys == c].sum(axis=0)
        centre = (own + grand) / (n + 1)
        widen = 1 + 1 / (n + 1)
        if shape == "tied":
            df = total + 3
            matrix = (total + prior_rows) * prior * widen / df
        else:
            df = n + 3
            matrix = (scatter(c) + prior_rows * prior) * widen / df
        if shape == "diag":
            density = stats.t.logpdf(x, df, centre, np.sqrt(np.diag(matrix))).sum()
        else:
            density = stats.multivariate_t.logpdf(x, centre, matrix, df)
        log_p[c] = np.log((n + 1 / 3) / (total + 1)) + density
    p = np.exp(log_p - log_p.max())
    return p / p.sum()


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
    # Before the third class comes, it has a share.
    assert (got[1:40, 2].astype(float) > 0).all()
