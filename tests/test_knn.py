"""`knn_regressor` and `knn_classifier` against their definitions.

Each row's estimate is read from the window's learned rows before it: the
``n_neighbors`` nearest at the window's own weighted standard deviations,
ties to the earlier row, each weighed by its row weight, its decay and,
under ``weights="distance"``, its inverse distance. These tests hold that on
clock windows (``closed`` both ways), under a decay, with per-target nulls,
weights of 0, ``label_clock``, chunking, a save part-way, the state cap and
the refusals. scikit-learn, river and scipy hold the arithmetic on row
windows in ``test_second_opinion_knn.py``.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


def _frame(n: int, seed: int, p: int = 2) -> pl.DataFrame:
    """A nonlinear target of ``p`` features on an uneven clock, with weights."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p)) * np.linspace(1.0, 4.0, p)
    y = np.sin(x[:, 0]) + 0.2 * x[:, -1] + 0.1 * rng.normal(size=n)
    t = np.cumsum(rng.choice([0.5, 1.0, 2.0], size=n))
    w = rng.uniform(0.5, 2.0, size=n)
    lab = np.where(y > 0.0, "up", "down")
    cols = {f"x{j}": x[:, j] for j in range(p)}
    return pl.DataFrame({**cols, "y": y, "t": t, "w": w, "lab": lab})


def _reference(
    df: pl.DataFrame,
    k: int,
    window: float,
    closed: str,
    half_life: float | None,
    weights: str,
    target: str = "y",
) -> np.ndarray:
    """Each row's estimate by the definition, row by row, from the rows of
    weight above 0 learned before it whose age is inside the window."""
    feats = [c for c in df.columns if c.startswith("x")]
    x = df.select(feats).to_numpy()
    y = df[target].to_numpy().astype(float)
    t = df["t"].to_numpy()
    w = df["w"].to_numpy()
    out = np.full(df.height, np.nan)
    for i in range(df.height):
        age = t[i] - t[:i]
        inside = (age <= window) if closed == "both" else (age < window)
        rows = np.flatnonzero(inside & (w[:i] > 0))
        if rows.size == 0:
            continue
        om = w[rows] if half_life is None else w[rows] * 0.5 ** (age[rows] / half_life)
        mean = (om[:, None] * x[rows]).sum(0) / om.sum()
        sd = np.sqrt((om[:, None] * (x[rows] - mean) ** 2).sum(0) / om.sum())
        sd[sd == 0.0] = 1.0
        have = rows[~np.isnan(y[rows])]
        if have.size < k:
            continue
        d = np.sqrt((((x[i] - x[have]) / sd) ** 2).sum(1))
        near = have[np.argsort(d, kind="stable")[:k]]
        a = w[near] if half_life is None else w[near] * 0.5 ** ((t[i] - t[near]) / half_life)
        if weights == "distance":
            dn = np.sort(d, kind="stable")[:k]
            a = np.where(dn == 0.0, 1.0, 0.0) * a if (dn == 0.0).any() else a / dn
        out[i] = (a * y[near]).sum() / a.sum()
    return out


@pytest.mark.parametrize("closed", ["right", "both"])
@pytest.mark.parametrize("half_life", [None, 6.0])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_a_clock_window_reads_the_definition(
    closed: str, half_life: float | None, weights: str
) -> None:
    """On an uneven clock with weights and absent targets: the rows inside
    the window at the row's own stamp, scaled by their own weighted spread,
    each neighbor by its weight and decay."""
    df = _frame(150, seed=3)
    y = df["y"].to_numpy().copy()
    y[[5, 30, 31, 90]] = np.nan
    df = df.with_columns(pl.Series("y", y))
    kw: dict[str, Any] = {} if half_life is None else {"half_life": half_life}
    spec = rp.spec.knn_regressor(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        n_neighbors=4,
        weights=weights,
        window_size=12.0,
        closed=closed,
        clock="t",
        gap_cap=1e9,
        weight="w",
        **kw,
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("k")
    got = out["pred_y"].to_numpy()
    want = _reference(df, 4, 12.0, closed, half_life, weights)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-12, atol=1e-12)
    # Too few rows with the target: withheld by the model's own reason.
    reasons = out.filter(pl.col("pred_y").is_null())["withheld_reason"].cast(pl.String)
    assert set(reasons.to_list()) == {"below_warm_rows"}


def test_the_classifier_reads_the_definition_with_null_labels() -> None:
    """Each class's share of its neighbors' weight, a null label a row that
    is no neighbor, on a clock window under a decay."""
    df = _frame(150, seed=4)
    lab = df["lab"].to_list()
    for i in (3, 40, 41, 77):
        lab[i] = None
    df = df.with_columns(pl.Series("lab", lab))
    spec = rp.spec.knn_classifier(
        "k",
        features=["x0", "x1"],
        label="lab",
        classes=["down", "up"],
        n_neighbors=5,
        window_size=15.0,
        clock="t",
        gap_cap=1e9,
        weight="w",
        half_life=8.0,
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("k")
    up = df.with_columns(
        y=pl.when(pl.col("lab") == "up").then(1.0).when(pl.col("lab") == "down").then(0.0)
    )
    want = _reference(up, 5, 15.0, "right", 8.0, "uniform")
    got = out["p_up"].to_numpy()
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    ok = ~np.isnan(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out["p_down"].to_numpy()[ok], 1.0 - want[ok], atol=1e-12)
    cls = out["class"].cast(pl.String).to_numpy()[ok]
    assert (cls == np.where(want[ok] > 0.5, "up", "down")).all()


@pytest.mark.parametrize(
    "kw",
    [
        {"window_rows": 25},
        {"window_rows": 25, "weights": "distance", "metric": "manhattan", "half_life": 9.0},
        {"window_size": 20.0, "closed": "both", "half_life": 9.0},
        {"window_size": 20.0, "n_neighbors": 8, "aggregation": "rbf", "smoothing": 0.01},
    ],
    ids=["rows", "rows_decayed", "clock", "rbf_clock"],
)
def test_chunking_a_save_and_weights_of_zero(kw: dict[str, Any]) -> None:
    """One chunk or many, a save part-way, and rows of weight 0 left out of
    the stream: the same numbers to the bit (hard rules 3 and 9)."""
    df = _frame(140, seed=5)
    w = df["w"].to_numpy().copy()
    w[[0, 9, 26, 27, 80, 139]] = 0.0
    df = df.with_columns(pl.Series("w", w))
    spec = rp.spec.knn_regressor(
        "k", targets=["y"], features=["x0", "x1"], clock="t", gap_cap=1e9, weight="w", **kw
    )
    whole = rp.ModelBank([spec]).fit_predict(df)
    bank = rp.ModelBank([spec])
    parts = [bank.fit_predict(df.slice(i, 17)) for i in range(0, df.height, 17)]
    assert pl.concat(parts).equals(whole, null_equal=True)
    b1 = rp.ModelBank([spec])
    b1.fit_predict(df.head(60))
    b2 = rp.ModelBank.load_bytes(b1.save_bytes(), specs=[spec])
    tail = df.tail(df.height - 60)
    assert b1.fit_predict(tail).equals(b2.fit_predict(tail), null_equal=True)
    pos = df.filter(pl.col("w") > 0)
    assert whole.filter(pl.col("w") > 0).equals(
        rp.ModelBank([spec]).fit_predict(pos), null_equal=True
    )


def test_a_late_label_sits_in_the_window_at_its_own_time() -> None:
    """Under ``label_clock`` a row is learned when its label comes and held
    in the window by its own stamp: each row's estimate reads the rows whose
    labels came by then, scaled and ranked as if learned in stamp order."""
    df = _frame(120, seed=6)
    t = df["t"].to_numpy()
    rng = np.random.default_rng(7)
    lc = t + rng.choice([0.0, 1.0, 3.0, 6.0], size=df.height)
    df = df.with_columns(pl.Series("lc", lc))
    spec = rp.spec.knn_regressor(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        n_neighbors=3,
        window_size=15.0,
        clock="t",
        gap_cap=1e9,
        label_clock="lc",
    )
    got = rp.ModelBank([spec]).fit_predict(df).unnest("k")["pred_y"].to_numpy()
    x = df.select("x0", "x1").to_numpy()
    y = df["y"].to_numpy()
    for i in range(df.height):
        rows = np.flatnonzero((lc[:i] <= t[i]) & (t[i] - t[:i] < 15.0))
        if rows.size < 3:
            assert np.isnan(got[i]), i
            continue
        sd = x[rows].std(0)
        sd[sd == 0.0] = 1.0
        d = np.sqrt((((x[i] - x[rows]) / sd) ** 2).sum(1))
        near = rows[np.argsort(d, kind="stable")[:3]]
        assert got[i] == pytest.approx(y[near].mean(), rel=1e-12, abs=1e-12), i


def test_two_neighbors_at_one_point_withhold_the_interpolant() -> None:
    """The RBF through two rows at one point has no single solution without
    smoothing: that row is withheld as ``not_identified``, and smoothing
    reads it."""
    x = np.array([0.0, 1.0, 1.0, 2.0, 3.0, 1.0])
    df = pl.DataFrame({"x0": x, "y": [0.0, 1.0, 2.0, 0.5, 0.2, 0.0]})
    kw: dict[str, Any] = dict(
        targets=["y"],
        features=["x0"],
        n_neighbors=4,
        aggregation="rbf",
        kernel="linear",
        window_rows=10,
        scale=[1.0],
    )
    out = rp.ModelBank([rp.spec.knn_regressor("k", **kw)]).fit_predict(df).unnest("k")
    assert out["pred_y"][5] is None
    assert out["withheld_reason"].cast(pl.String)[5] == "not_identified"
    smooth = rp.spec.knn_regressor("k", smoothing=0.1, **kw)
    assert rp.ModelBank([smooth]).fit_predict(df).unnest("k")["pred_y"][5] is not None


def test_the_clock_window_warns_at_half_the_cap_and_refuses_past_it() -> None:
    """Under ``window_size`` the state grows with the rows inside the window:
    a warning once past half of ``max_state_bytes``, a refusal naming the cap
    before passing it."""
    n = 80
    df = _frame(n, seed=8).with_columns(t=pl.Series(np.arange(n, dtype=float)))
    spec = rp.spec.knn_regressor(
        "k",
        targets=["y"],
        features=["x0", "x1"],
        window_size=1000.0,
        clock="t",
        gap_cap=10.0,
        max_state_bytes=2_000,
    )
    bank = rp.ModelBank([spec])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bank.fit_predict(df.head(20))
    assert any("max_state_bytes" in str(w.message) for w in caught)
    with pytest.raises(ValueError, match="max_state_bytes"):
        bank.fit_predict(df.tail(n - 20))


def test_the_window_of_rows_is_checked_against_the_cap_when_built() -> None:
    with pytest.raises(ValueError, match="max_state_bytes"):
        rp.spec.knn_regressor(
            "k", targets=["y"], features=["x0"], window_rows=10_000, max_state_bytes=4_096
        )


@pytest.mark.parametrize(
    ("kw", "word"),
    [
        ({}, "window"),
        ({"window_rows": 10, "window_size": 10.0}, "window"),
        ({"window_rows": 3, "n_neighbors": 5}, "window_rows"),
        ({"window_rows": 10, "n_neighbors": 0}, "n_neighbors"),
        ({"window_rows": 10, "closed": "both"}, "closed"),
        ({"window_rows": 10, "scale": [1.0]}, "scale"),
        ({"window_rows": 10, "scale": [1.0, 0.0]}, "scale"),
        ({"window_rows": 10, "kernel": "cubic"}, "kernel"),
        ({"window_rows": 10, "smoothing": 0.1}, "smoothing"),
        ({"window_rows": 10, "aggregation": "rbf", "weights": "distance"}, "weights"),
        ({"window_rows": 10, "aggregation": "rbf", "metric": "manhattan"}, "metric"),
        ({"window_rows": 10, "aggregation": "rbf", "kernel": "gaussian"}, "epsilon"),
        ({"window_rows": 10, "aggregation": "rbf", "degree": 0}, "degree"),
        ({"window_rows": 10, "aggregation": "rbf", "smoothing": -1.0}, "smoothing"),
        ({"window_rows": 10, "aggregation": "rbf", "n_neighbors": 2}, "degree"),
    ],
)
def test_the_regressor_refuses(kw: dict[str, Any], word: str) -> None:
    with pytest.raises((ValueError, TypeError), match=word):
        rp.spec.knn_regressor("k", targets=["y"], features=["x0", "x1"], **kw)


@pytest.mark.parametrize(
    ("kw", "word"),
    [
        ({"classes": ["a"], "window_rows": 10}, "classes"),
        ({"classes": ["a", "a"], "window_rows": 10}, "classes"),
        ({"classes": ["a", "b"]}, "window"),
        ({"classes": ["a", "b"], "window_rows": 10, "aggregation": "rbf"}, "aggregation"),
    ],
)
def test_the_classifier_refuses(kw: dict[str, Any], word: str) -> None:
    with pytest.raises((ValueError, TypeError), match=word):
        rp.spec.knn_classifier("k", features=["x0"], label="lab", **kw)


def test_a_label_outside_the_classes_is_refused_by_its_row() -> None:
    spec = rp.spec.knn_classifier(
        "k", features=["x0"], label="lab", classes=["a", "b"], window_rows=10
    )
    df = pl.DataFrame({"x0": [0.0, 1.0, 2.0], "lab": ["a", "c", "b"]})
    with pytest.raises(ValueError, match="row"):
        rp.ModelBank([spec]).fit_predict(df)


def test_window_rows_with_label_clock_orders_and_evicts_by_feature_stamp() -> None:
    """Under ``window_rows`` + ``label_clock``, a late-maturing older row must
    neither evict a newer-stamped row from a full window nor invert feature-time
    ordering, for both regressor and classifier."""
    # Exact 3-row late-release regression: Row B (t=6, tl=15) must NOT evict Row C (t=14, tl=14).
    df_reg = pl.DataFrame(
        {
            "t": [5.0, 6.0, 14.0, 16.0],
            "tl": [5.0, 15.0, 14.0, 16.0],
            "x0": [0.0, 0.0, 0.0, 0.0],
            "y": [10.0, 20.0, 30.0, 40.0],
        }
    )
    spec_reg = rp.spec.knn_regressor(
        "k",
        targets=["y"],
        features=["x0"],
        n_neighbors=1,
        window_rows=1,
        scale=[1.0],
        clock="t",
        label_clock="tl",
        gap_cap=100.0,
        min_weight=0.0,
    )
    out_reg = rp.ModelBank([spec_reg]).fit_predict(df_reg).unnest("k")
    assert out_reg["pred_y"][3] == pytest.approx(30.0)

    df_clf = pl.DataFrame(
        {
            "t": [5.0, 6.0, 14.0, 16.0],
            "tl": [5.0, 15.0, 14.0, 16.0],
            "x0": [0.0, 0.0, 0.0, 0.0],
            "lab": ["a", "b", "c", "a"],
        }
    )
    spec_clf = rp.spec.knn_classifier(
        "k",
        features=["x0"],
        label="lab",
        classes=["a", "b", "c"],
        n_neighbors=1,
        window_rows=1,
        scale=[1.0],
        clock="t",
        label_clock="tl",
        gap_cap=100.0,
        min_weight=0.0,
    )
    out_clf = rp.ModelBank([spec_clf]).fit_predict(df_clf).unnest("k")
    assert out_clf["p_c"][3] == pytest.approx(1.0)
    assert out_clf["p_b"][3] == pytest.approx(0.0)

    # Randomized out-of-order label_clock oracle over 60 rows (window_rows=5, k=3).
    rng = np.random.default_rng(2026)
    n, w_cap, k = 60, 5, 3
    t_arr = np.cumsum(rng.uniform(0.5, 2.0, n))
    delays = rng.uniform(0.0, 12.0, n)
    tl_arr = t_arr + delays
    x_arr = rng.integers(-2, 3, size=n).astype(float)
    y_arr = rng.normal(10.0, 5.0, size=n)
    df_rand = pl.DataFrame({"t": t_arr, "tl": tl_arr, "x0": x_arr, "y": y_arr})
    spec_rand = rp.spec.knn_regressor(
        "k",
        targets=["y"],
        features=["x0"],
        n_neighbors=k,
        window_rows=w_cap,
        scale=[1.0],
        clock="t",
        label_clock="tl",
        gap_cap=1000.0,
        min_weight=0.0,
    )
    got = rp.ModelBank([spec_rand]).fit_predict(df_rand).unnest("k")["pred_y"].to_numpy()

    # Exact feature-stamp oracle: at row i, learned rows are {j < i : tl[j] <= t[i]},
    # keeping the w_cap largest feature stamps t[j], ordered by t[j] ascending for ties.
    for i in range(n):
        released = [j for j in range(i) if tl_arr[j] <= t_arr[i]]
        released.sort(key=lambda j: (t_arr[j], j))
        win = released[-w_cap:]
        if len(win) < k:
            assert np.isnan(got[i]), f"row {i}: expected NaN"
        else:
            # Stable sort by distance preserves ascending feature-stamp tie order.
            nearest = sorted(win, key=lambda j: abs(x_arr[i] - x_arr[j]))[:k]
            want = float(np.mean([y_arr[j] for j in nearest]))
            assert got[i] == pytest.approx(want, rel=1e-12, abs=1e-12), f"row {i}"


def test_window_size_with_label_clock_preserves_frontier_for_live_predict() -> None:
    """Under ``window_size`` + ``label_clock``, an out-of-order late release
    must not pull the window frontier backwards for a subsequent live
    ``bank.predict`` call (regressor and classifier)."""
    # Row 0 (t=6, tl=15) releases AFTER Row 1 (t=14, tl=14).
    # At live predict t=16, right-closed window of width 10 is (6, 16]: Row 0 has expired.
    train_reg = pl.DataFrame(
        {
            "t": [6.0, 14.0, 15.0],
            "tl": [15.0, 14.0, 20.0],
            "x0": [0.0, 10.0, 5.0],
            "y": [20.0, 30.0, 40.0],
        }
    )
    spec_reg = rp.spec.knn_regressor(
        "k",
        targets=["y"],
        features=["x0"],
        n_neighbors=1,
        window_size=10.0,
        scale=[1.0],
        clock="t",
        label_clock="tl",
        gap_cap=100.0,
        min_weight=0.0,
    )
    bank_reg = rp.ModelBank([spec_reg])
    bank_reg.fit_predict(train_reg)
    live = pl.DataFrame({"t": [16.0], "x0": [0.0]})
    out_reg = bank_reg.predict(live).unnest("k")
    assert out_reg["pred_y"][0] == pytest.approx(30.0)

    train_clf = pl.DataFrame(
        {
            "t": [6.0, 14.0, 15.0],
            "tl": [15.0, 14.0, 20.0],
            "x0": [0.0, 10.0, 5.0],
            "lab": ["old", "new", "held"],
        }
    )
    spec_clf = rp.spec.knn_classifier(
        "k",
        features=["x0"],
        label="lab",
        classes=["old", "new", "held"],
        n_neighbors=1,
        window_size=10.0,
        scale=[1.0],
        clock="t",
        label_clock="tl",
        gap_cap=100.0,
        min_weight=0.0,
    )
    bank_clf = rp.ModelBank([spec_clf])
    bank_clf.fit_predict(train_clf)
    out_clf = bank_clf.predict(live).unnest("k")
    assert out_clf["p_new"][0] == pytest.approx(1.0)
    assert out_clf["p_old"][0] == pytest.approx(0.0)
