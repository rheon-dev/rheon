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


@pytest.mark.parametrize("shape", ["full", "tied", "diag"])
@pytest.mark.parametrize("half_life", [15.0, float("inf")])
def test_a_window_scores_by_the_rows_inside_it(shape, half_life):
    """Over a window of the clock, with weights and an uneven clock, every
    probability is that of the rows of age under the window alone."""
    k, n, window = 3, 160, 30.0
    r = np.random.default_rng(11)
    xs, ys = stream(k, n, seed=4)
    t = np.cumsum(r.choice([0.5, 1.0, 2.0], n))
    t[90:] += 20.0  # a gap that takes most of the window with it
    w = r.uniform(0.2, 2.0, n)
    names = [f"x{i}" for i in range(k)]
    df = pl.DataFrame({m: xs[:, i] for i, m in enumerate(names)}).with_columns(
        y=pl.Series([CLASSES[c] for c in ys]), t=pl.Series(t), w=pl.Series(w)
    )
    spec = rp.spec.ew_class(
        "m",
        features=names,
        label="y",
        classes=CLASSES,
        clock="t",
        gap_cap=100.0,
        weight="w",
        half_life=half_life,
        window_size=window,
        precision_prior=PRECISION_PRIOR,
        covariance_type=shape,
        min_weight=0.0,
    )
    bank = rp.ModelBank([spec])
    out = pl.concat(bank.fit_predict(df[a : a + 37])["m"].struct.unnest() for a in range(0, n, 37))
    got = out.select([f"p_{c}" for c in CLASSES]).to_numpy().astype(float)
    single = 0
    for i in range(1, n):
        age = t[i] - t[:i]
        inside = age < window
        weight = np.where(inside, w[:i] * 0.5 ** (age / half_life), 0.0)
        sums = [weight[ys[:i] == c] for c in range(3)]
        means, covs, ridges = [np.zeros(k)] * 3, [np.zeros((k, k))] * 3, [0.0] * 3
        for c in range(3):
            mine = weight * (ys[:i] == c)
            if mine.sum() > 0:
                first = np.flatnonzero(mine)[0]
                # About its first row, so that one row alone has no spread.
                away = xs[:i] - xs[first]
                centre = mine @ away / mine.sum()
                means[c] = xs[first] + centre
                covs[c] = (away.T * mine) @ away / mine.sum() - np.outer(centre, centre)
                ridges[c] = PRECISION_PRIOR * mine[first] / mine.sum()
                single += (mine > 0).sum() == 1
        want = posteriors(
            xs[i],
            [s.sum() for s in sums],
            [(s**2).sum() for s in sums],
            means,
            covs,
            ridges,
            shape,
        )
        np.testing.assert_allclose(got[i], want, rtol=1e-8, err_msg=f"row {i}")
    assert single > 10  # the window held classes of one row


def test_complement_nb_norm_one_feature_is_finite_and_uniform():
    """Single-feature ``likelihood="complement", norm=True`` must emit uniform
    finite ties across seen classes instead of silent ``0 / 0 = NaN``."""
    df = pl.DataFrame({"x": [2.0, 5.0, 3.0, 4.0], "y": ["a", "b", "c", "a"]})
    s_norm = rp.spec.ew_class(
        "m",
        features=["x"],
        label="y",
        classes=CLASSES,
        covariance_type="diag",
        likelihood="complement",
        norm=True,
        half_life=float("inf"),
        min_weight=0.0,
    )
    s_plain = rp.spec.ew_class(
        "m",
        features=["x"],
        label="y",
        classes=CLASSES,
        covariance_type="diag",
        likelihood="complement",
        norm=False,
        half_life=float("inf"),
        min_weight=0.0,
    )
    out_norm = rp.ModelBank([s_norm]).fit_predict(df)["m"].struct.unnest()
    out_plain = rp.ModelBank([s_plain]).fit_predict(df)["m"].struct.unnest()
    assert out_norm.equals(out_plain, null_equal=True)
    probs = out_norm.select([f"p_{c}" for c in CLASSES]).to_numpy()
    np.testing.assert_allclose(probs[1], [1.0, 0.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(probs[2], [0.5, 0.5, 0.0], atol=1e-15)
    np.testing.assert_allclose(probs[3], [1 / 3, 1 / 3, 1 / 3], atol=1e-15)
    assert out_norm["class"].null_count() == 1  # only row 0 before any data


@pytest.mark.parametrize("shape", ["full", "tied", "diag"])
@pytest.mark.parametrize(
    "priors",
    [
        [1e-7, 0.5, 0.500_000_4],  # sum = 1.0000005 (valid): 1 - unseen < 0
        [1e-17, 0.5, 0.5],  # sum = 1.0: 1 - unseen == 0.0
        [1e-7, 0.5, 0.499_999_4],  # sum = 0.9999995: 6x tolerance distortion
    ],
)
def test_fixed_priors_with_unseen_classes_avoid_cancellation_and_nan(shape, priors):
    """Valid fixed ``priors`` with unseen classes must preserve exact normalized
    shares without ``(1 - unseen).ln()`` cancellation, ``-inf``, or ``NaN``."""
    df = pl.DataFrame(
        {
            "x0": [1.0, 1.5, 1.2],
            "x1": [-1.0, -0.5, -0.8],
            "y": ["a", "a", "a"],
        }
    )
    s = rp.spec.ew_class(
        "m",
        features=["x0", "x1"],
        label="y",
        classes=CLASSES,
        covariance_type=shape,
        precision_prior=PRECISION_PRIOR,
        priors=priors,
        half_life=float("inf"),
        min_weight=0.0,
    )
    out = rp.ModelBank([s]).fit_predict(df)["m"].struct.unnest()
    want = np.asarray(priors, float) / sum(priors)
    got = out.select([f"p_{c}" for c in CLASSES]).to_numpy()[2]
    assert np.all(np.isfinite(got))
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert out["class"][2] is not None


def test_full_p50_unbalanced_identical_classes_no_dimension_penalty():
    """At p=50 on two identical N(0, I_50) classes (n0=5, n1=500, equal priors),
    the small class is scored as wide as the pool, not 8 times wider."""
    rng = np.random.default_rng(2026)
    p = 50
    features = [f"x{i}" for i in range(p)]
    x_train = rng.standard_normal((505, p))
    labels = ["small"] * 5 + ["large"] * 500
    train_df = pl.DataFrame({f: x_train[:, i] for i, f in enumerate(features)}).with_columns(
        pl.Series("y", labels)
    )
    x_eval = rng.standard_normal((200, p))
    eval_df = pl.DataFrame({f: x_eval[:, i] for i, f in enumerate(features)}).with_columns(
        pl.Series("y", [None] * len(x_eval), dtype=pl.String)
    )
    spec = rp.spec.ew_class(
        "m",
        features=features,
        label="y",
        classes=["small", "large"],
        covariance_type="full",
        precision_prior=1e-6,
        priors=[0.5, 0.5],
        half_life=float("inf"),
        min_weight=0.0,
    )
    bank = rp.ModelBank([spec])
    bank.fit(train_df)
    out = bank.predict(eval_df)["m"].struct.unnest()
    p_small = out["p_small"].to_numpy()
    p_large = out["p_large"].to_numpy()
    log_odds = np.log(p_small / p_large)
    # Exact known-Sigma Bayes mean-uncertainty penalty is -25 * ln(1.2/1.002) = -4.51 nats;
    # degrees of freedom that do not grow with p give ~-15 nats (p_small < 1e-3).
    assert log_odds.mean() > -7.5
    assert p_small.mean() > 0.05


def test_full_and_diag_agree_identically_at_p1():
    """With 1 feature, 'full' and 'diag' are one prior (nu0=3, h=3) and agree."""
    rng = np.random.default_rng(7)
    labels = rng.choice(CLASSES, size=40)
    shifts = {"a": -1.0, "b": 0.0, "c": 1.2}
    x = np.array([shifts[c] + rng.standard_normal() * 0.6 for c in labels])
    df = pl.DataFrame({"x0": x, "y": labels.tolist(), "w": rng.uniform(0.5, 2.0, size=40)})
    outs = {}
    for shape in ("full", "diag"):
        s = rp.spec.ew_class(
            "m",
            features=["x0"],
            label="y",
            classes=CLASSES,
            weight="w",
            covariance_type=shape,
            precision_prior=PRECISION_PRIOR,
            half_life=15.0,
            min_weight=2.0,
        )
        outs[shape] = rp.ModelBank([s]).fit_predict(df)["m"].struct.unnest()
    for col in [f"p_{c}" for c in CLASSES]:
        np.testing.assert_allclose(
            outs["full"][col].to_numpy(),
            outs["diag"][col].to_numpy(),
            rtol=1e-12,
            atol=1e-13,
            equal_nan=True,
        )
