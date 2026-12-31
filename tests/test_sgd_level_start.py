"""The start of ``sgd``'s level under the losses whose gradient is a sign,
``quantile`` and ``epsilon_insensitive`` (PLAN 985): the median of the first
rows, as numpy computes it, through the bank: late labels, groups, weights,
chunks, a save and a load."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import rheon.polars as rp

TIER = "essential"

SIGNED = [
    {"loss": "quantile", "quantile": 0.5},
    {"loss": "quantile", "quantile": 0.9},
    {"loss": "epsilon_insensitive"},
]


def _spec(**kw):
    kw = {"targets": ["y"], "features": ["x"], "half_life": 30.0, "min_weight": 0.0} | kw
    kw.setdefault("coef_every", 0.0)
    return rp.spec.sgd("m", **kw)


def _intercepts(frame: pl.DataFrame, spec) -> np.ndarray:
    out = rp.ModelBank([spec]).fit_predict(frame)
    return out["m"].struct.field("coef").list.get(0).to_numpy()


@pytest.mark.parametrize("loss", SIGNED)
def test_the_intercept_is_numpys_median_of_the_rows_so_far(loss):
    """With a feature that never varies no slope moves, so the intercept is the
    whole fit: ``numpy.median`` of the targets learned, wild ones among them,
    until the 24th row takes the rate's step."""
    rng = np.random.default_rng(985)
    y = rng.standard_t(1.5, 40) * 10 + 100
    y[[2, 9]] = [1e6, -1e7]
    frame = pl.DataFrame({"x": np.ones(40), "y": y})
    b0 = _intercepts(frame, _spec(learning_rate=0.05, schedule="constant", **loss))
    want = [np.median(y[: i + 1]) for i in range(23)]
    np.testing.assert_allclose(b0[:23], want, rtol=0, atol=1e-8)
    assert np.all(np.abs(np.diff(b0[22:])) <= 0.05 + 1e-9)


@pytest.mark.parametrize("loss", SIGNED)
def test_equal_weights_of_any_size_and_numpys_weighted_median(loss):
    """Whole-number weights are repeated rows as far as the order goes: the
    half of the weight falls inside the row numpy's inverted CDF names, or on
    the straight line from it to a neighbour."""
    rng = np.random.default_rng(7)
    y, w = rng.normal(size=20), rng.integers(1, 4, 20).astype(float)
    x = np.ones(20)
    kw = dict(learning_rate=0.05, schedule="constant", weight="w", **loss)
    b0 = _intercepts(pl.DataFrame({"x": x, "y": y, "w": w}), _spec(**kw))
    far = _intercepts(pl.DataFrame({"x": x, "y": y, "w": w * 1024.0}), _spec(**kw))
    np.testing.assert_array_equal(b0, far)
    for i in range(2, 20):
        s = np.sort(y[: i + 1])
        at = np.quantile(y[: i + 1], 0.5, method="inverted_cdf", weights=w[: i + 1])
        k = int(np.searchsorted(s, at))
        assert s[max(k - 1, 0)] - 1e-12 <= b0[i] <= s[min(k + 1, i)] + 1e-12


@pytest.mark.parametrize("loss", SIGNED)
def test_a_wild_target_in_each_group_leaves_no_lasting_error(loss):
    """Three groups, the fifth target of each 1e6 off, labels that come 7 rows
    late: rows 2,000 to 3,000 of each are predicted about as well as with no
    wild value. The mean of the first rows left 43,000."""
    rng = np.random.default_rng(1)
    n, groups = 3000, 3
    x = rng.normal(size=n * groups)
    y = 1.0 + x + 0.5 * rng.normal(size=n * groups)
    row = np.repeat(np.arange(n), groups)
    base = pl.DataFrame({"t": row.astype(float), "g": np.tile(np.arange(groups), n), "x": x})
    base = base.with_columns(known=pl.col("t") + 7.0)

    def error(target):
        spec = _spec(group="g", clock="t", label_clock="known", gap_cap=50.0, **loss)
        out = rp.ModelBank([spec]).fit_predict(base.with_columns(y=target))
        p = out["m"].struct.field("pred_y").to_numpy()
        late = row >= 2000
        centre = 1.0 + x
        if loss.get("quantile") == 0.9:
            centre = centre + 0.5 * 1.2815515655446004
        return np.abs(p - centre)[late].mean()

    wild = y.copy()
    wild[row == 4] += 1e6
    clean = error(y)
    assert error(wild) < clean + 0.1, clean


def test_chunks_and_a_save_among_the_first_rows_change_nothing():
    """One chunk, single rows, and a save and load after every row up to the
    40th: the same bits. A file written among the first rows holds them and one
    written after the level settles does not."""
    rng = np.random.default_rng(3)
    n = 60
    frame = pl.DataFrame(
        {
            "g": np.tile(["a", "b"], n // 2),
            "x": rng.normal(size=n),
            "y": rng.normal(size=n) * np.where(np.arange(n) == 6, 1e9, 1.0),
            "w": np.where(np.arange(n) % 9 == 5, 0.0, 1.0 + np.arange(n) % 3),
        }
    )
    spec = _spec(loss="quantile", quantile=0.3, group="g", weight="w")
    whole = rp.ModelBank([spec]).fit_predict(frame)
    rows, saved = rp.ModelBank([spec]), rp.ModelBank([spec])
    a, b = [], []
    for i in range(n):
        a.append(rows.fit_predict(frame[i : i + 1]))
        if i < 40:
            saved = rp.ModelBank.load_bytes(saved.save_bytes())
        b.append(saved.fit_predict(frame[i : i + 1]))
    assert pl.concat(a).equals(whole)
    assert pl.concat(b).equals(whole)
    assert rows.save_bytes() == saved.save_bytes()
