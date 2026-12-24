"""``ew_class``'s probabilities against scipy's ``multivariate_t``.

Each class's moments are numpy's over the rows themselves; the density, its
constant and the shares are ``ew_class_reference``'s, over scipy.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from ew_class_reference import posteriors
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
    k, counts = len(x), np.array([(ys == c).sum() for c in range(3)])
    means, covs = [np.zeros(k)] * 3, [np.zeros((k, k))] * 3
    for c in np.flatnonzero(counts):
        rows = xs[ys == c]
        means[c] = rows.mean(axis=0)
        covs[c] = (rows - means[c]).T @ (rows - means[c]) / len(rows)
    ridges = PRECISION_PRIOR / np.maximum(counts, 1)
    return posteriors(x, counts, counts, means, covs, ridges, shape)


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
