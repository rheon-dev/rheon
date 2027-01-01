"""The start of ``sgd``'s level under the losses whose gradient is a sign,
``quantile`` and ``epsilon_insensitive`` (PLAN 985): the centre of the first
rows, as scipy and statsmodels compute it, through the bank: weights, late
labels, groups, chunks, a save and a load."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats
from statsmodels.robust.norms import Hampel

import rheon.polars as rp

TIER = "essential"

INF = float("inf")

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


def _median(e: np.ndarray, w: np.ndarray) -> float:
    """scipy's trimmed mean of the rows repeated ``2 W w`` times, ``W**2 -
    sum(w**2)`` cut from each side: what is left is the middle ``sum(w**2) / W``
    of the weight, exactly, at whole-number weights. ``numpy.median`` at equal
    ones."""
    total = int(w.sum())
    rows = np.repeat(e, 2 * total * w)
    cut = total**2 - int((w * w).sum())
    return float(stats.trim_mean(rows, (cut + 0.25) / len(rows)))


def _centre(e: np.ndarray, w: np.ndarray, d: float = 2.0) -> float:
    """The mean of ``e`` under statsmodels' ``Hampel`` weights at the cuts ``(d,
    2 d, 4 d)``, about their median at the scale of their median absolute
    deviation; at ``inf``, their mean."""
    if d == INF:
        return float(np.average(e, weights=w))
    m = _median(e, w)
    s = _median(np.abs(e - m), w) / stats.norm.ppf(0.75)
    return (
        float(np.average(e, weights=w * Hampel(d, 2 * d, 4 * d).weights((e - m) / s)))
        if s > 0
        else m
    )


@pytest.mark.parametrize("loss", SIGNED)
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("cut", [None, 0.8, 4.0, INF])
def test_the_intercept_is_scipys_and_statsmodels_centre_of_the_rows_so_far(loss, weighted, cut):
    """With a feature that never varies no slope moves, so the intercept is the
    whole fit: the centre of the targets learned, wild ones and ties among
    them, until the row that settles the level takes the rate's step."""
    rng = np.random.default_rng(985)
    n = 40
    y = np.round(rng.standard_t(1.5, n) * 10 + 100)
    y[[2, 9]] = [1e6, -1e7]
    w = rng.integers(1, 5, n) if weighted else np.ones(n, dtype=int)
    frame = pl.DataFrame({"x": np.ones(n), "y": y, "w": w.astype(float)})
    kw = dict(learning_rate=0.05, schedule="constant", weight="w", **loss)
    if cut is not None:
        kw["start_outlier_threshold"] = cut
    b0 = _intercepts(frame, _spec(**kw))
    far = _intercepts(frame.with_columns(pl.col("w") * 1024.0), _spec(**kw))
    np.testing.assert_array_equal(b0, far)
    if not weighted:
        assert _median(y[:9], w[:9]) == np.median(y[:9])
    kish = np.cumsum(w) ** 2 / np.cumsum(w * w)
    young = (kish - 1.0) * 0.3**2 < 2.0
    # At most 24 rows are held apart; more are merged.
    young[24:] = False
    assert 22 < young.sum() < 25
    d = 2.0 if cut is None else cut
    want = [_centre(y[: i + 1], w[: i + 1], d) for i in np.flatnonzero(young)]
    np.testing.assert_allclose(b0[young], want, rtol=0, atol=1e-8)
    settled = np.flatnonzero((kish - 1.0) * 0.3**2 >= 2.0)[0]
    assert np.all(np.abs(np.diff(b0[settled - 1 :])) <= 0.05 * w.max() + 1e-8)


def test_on_rows_with_none_far_out_the_start_is_as_sure_as_their_mean():
    """Over 4,000 groups of 23 normal rows the start's variance is within 6% of
    their mean's (measured 3%), where the median's is 1.55 times it: a noisy
    start is paid for at the 0.1 and 0.9 quantiles for thousands of rows."""
    n, groups = 23, 4000
    y = np.random.default_rng(23).normal(size=(n, groups))
    g = np.tile(np.arange(groups), n)
    frame = pl.DataFrame({"x": np.ones(n * groups), "y": y.ravel(), "g": g})
    b0 = _intercepts(frame, _spec(group="g", **SIGNED[0]))[-groups:]
    mean = y.mean(0).var()
    assert mean < b0.var() < 1.06 * mean
    assert np.median(y, 0).var() > 1.4 * mean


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


@pytest.mark.parametrize("cut", [2.0, 4.0, INF])
def test_chunks_and_a_save_among_the_first_rows_change_nothing(cut):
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
    spec = _spec(loss="quantile", quantile=0.3, group="g", weight="w", start_outlier_threshold=cut)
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


def _excess(y: np.ndarray, x: np.ndarray, quantile: float, **kw) -> float:
    """The mean pinball loss of the fits of rows 50 to 1,000, one a group."""
    n, groups = y.shape
    frame = pl.DataFrame(
        {"x": x.ravel(), "y": y.ravel(), "g": np.tile(np.arange(groups), n)},
    )
    spec = _spec(group="g", half_life=INF, loss="quantile", quantile=quantile, **kw)
    p = rp.ModelBank([spec]).fit_predict(frame)["m"].struct.field("pred_y").to_numpy()
    r = (y.ravel() - p).reshape(n, groups)[50:]
    return float(np.maximum(quantile * r, (quantile - 1.0) * r).mean())


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_a_wider_cut_gives_back_what_a_skewed_targets_long_tail_lost(side):
    """On a lognormal target that the feature hardly moves, the quantile in the
    long tail (0.9, and 0.1 of the mirrored target) learns more slowly from the
    default start than from the mean and the other two faster, and a cut of 4
    lies between: both sides of the setting. Then a wild target in each group,
    which 4 keeps out as 2 does and the mean does not."""
    rng = np.random.default_rng(9852)
    shape = (1000, 400)
    x = rng.normal(size=shape)
    y = side * (0.1 * x + np.exp(rng.normal(size=shape)))
    tail, middle, other = (0.9, 0.5, 0.1) if side > 0 else (0.1, 0.5, 0.9)
    cuts = (2.0, 4.0, INF)
    two, four, mean = (_excess(y, x, tail, start_outlier_threshold=d) for d in cuts)
    assert mean < four < two < 1.05 * mean
    for quantile in (middle, other):
        two, four, mean = (_excess(y, x, quantile, start_outlier_threshold=d) for d in cuts)
        assert two < four < mean
    clean = _excess(y, x, 0.5)
    y[7] += 1e6
    two, four, mean = (_excess(y, x, 0.5, start_outlier_threshold=d) for d in cuts)
    # The wild row is not scored: it is before row 50.
    assert max(two, four) < 1.05 * clean < 1e-3 * mean


def test_the_cut_is_refused_where_it_does_nothing_and_where_it_is_no_cut():
    """Above 0 or ``inf``; no null, which might be read as off; and only where
    the intercept has such a start."""
    quantile = {"loss": "quantile", "quantile": 0.5}
    for bad in (0, -1.0):
        with pytest.raises(ValueError, match=r"start_outlier_threshold must be above 0, but it is"):
            _spec(**quantile, start_outlier_threshold=bad)
    with pytest.raises(ValueError, match=r"start_outlier_threshold must be a number.*NaN"):
        _spec(**quantile, start_outlier_threshold=float("nan"))
    with pytest.raises(TypeError, match=r"start_outlier_threshold must be a number.*None"):
        _spec(**quantile, start_outlier_threshold=None)
    for loss in ("squared", "huber", "poisson", "logistic"):
        for d in (4.0, INF):
            with pytest.raises(ValueError, match=r'applies only under loss="quantile" or'):
                _spec(loss=loss, start_outlier_threshold=d)
    with pytest.raises(ValueError, match=r"but fit_intercept is False"):
        _spec(**quantile, start_outlier_threshold=4.0, fit_intercept=False)
    # A spec written by hand, as a TOML file or a dict, is held to the same.
    spec = _spec(**quantile, start_outlier_threshold=4.0)
    for bad, said in ((None, "invalid type: null"), (0.0, "must be above 0")):
        spec["model"]["start_outlier_threshold"] = bad
        with pytest.raises(ValueError, match=said):
            rp.ModelBank([spec])


def test_the_default_cut_is_2_and_is_left_out_of_the_spec():
    """One number, the Rust side's, which the spec does not repeat: a spec that
    names the default is the spec that leaves it out, and a bank reports the
    dict it was given."""
    loss = {"loss": "quantile", "quantile": 0.5}
    plain = _spec(**loss)
    assert "start_outlier_threshold" not in plain["model"]
    assert _spec(**loss, start_outlier_threshold=2.0) == plain
    for d in (4.0, INF):
        spec = _spec(**loss, start_outlier_threshold=d)
        assert spec["model"]["start_outlier_threshold"] == d
        assert rp.ModelBank([spec]).specs[0] == spec
