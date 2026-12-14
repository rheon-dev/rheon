"""End-to-end robustness tests for Hoeffding trees, Half-Space Trees, and
Page-Hinkley drift calibration through ``rheon.polars.ModelBank``.

Covers:
- Robust quantile-based adaptive bucket radius in ``hoeffding_tree_regressor``
  under early gross feature outliers.
- Robust quantile-based learned limits, cached zero-weight clock scoring,
  non-dyadic weight-scale invariance, and 10% out-of-range warning threshold
  in ``half_space_trees``.
- Incremental Kish effective sample size split scheduling under exponentially
  growing weights and non-dyadic constant weight scaling across Hoeffding
  regressor and classifier trees.
- Causal pooled-span clipping of class observers against outliers and heavy
  tails, plus null-beating runner-up filtering in ``hoeffding_tree_classifier``.
- Derived default Page-Hinkley threshold scaling with ``drift_delta`` and
  ``cap`` at the baseline Gaussian null false-alarm rate.
"""

from __future__ import annotations

import json
import math
import time
import warnings

import numpy as np
import polars as pl
import pytest

import rheon
from rheon import _rheon as native
from rheon import _spec
from rheon import polars as rp

TIER = "essential"


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true]
    neg = scores[~y_true]
    assert len(pos) > 0 and len(neg) > 0
    diffs = pos[:, None] - neg[None, :]
    return float((np.sum(diffs > 0.0) + 0.5 * np.sum(diffs == 0.0)) / (len(pos) * len(neg)))


def _resolved(spec: dict) -> dict:
    return json.loads(native.resolved_defaults(_spec._json(spec)))


def test_regressor_adaptive_radius_resists_early_gross_outlier() -> None:
    """One gross outlier in the first grace period must not freeze a huge
    bucket radius and trap ``hoeffding_tree_regressor`` as a one-leaf stump."""
    rng = np.random.default_rng(7)
    n = 4_000
    u0 = rng.standard_normal(n)
    x0 = 5.0 + u0
    x1 = rng.standard_normal(n)
    y = np.sin(2.0 * u0) + 0.1 * rng.standard_normal(n)

    x0_out = x0.copy()
    x0_out[50] = 1_000.0

    spec = rp.spec.hoeffding_tree_regressor(
        "t",
        targets=["y"],
        features=["x0", "x1"],
        leaf_prediction="mean",
        grace_period=200.0,
        delta=1e-4,
    )
    out_clean = (
        rp.ModelBank([spec])
        .fit_predict(pl.DataFrame({"x0": x0, "x1": x1, "y": y}))
        .unnest("t")
        .tail(1_000)
    )
    out_outlier = (
        rp.ModelBank([spec])
        .fit_predict(pl.DataFrame({"x0": x0_out, "x1": x1, "y": y}))
        .unnest("t")
        .tail(1_000)
    )

    rmse_clean = float(np.sqrt(np.mean(out_clean["resid_y"].to_numpy() ** 2)))
    rmse_outlier = float(np.sqrt(np.mean(out_outlier["resid_y"].to_numpy() ** 2)))
    stump_rmse = float(np.std(y[-1_000:]))
    assert rmse_clean < 0.35, rmse_clean
    assert rmse_outlier < 0.35, (
        f"early gross outlier collapsed adaptive radius: rmse={rmse_outlier:.3f} "
        f"(stump={stump_rmse:.3f}, clean={rmse_clean:.3f})"
    )
    assert out_outlier["pred_y"].n_unique() > 5

    # Power-of-two rescaling of a feature leaves adaptive tree predictions identical.
    out_pow2 = (
        rp.ModelBank([spec])
        .fit_predict(pl.DataFrame({"x0": x0_out * 16.0, "x1": x1 * 0.125, "y": y}))
        .unnest("t")
        .tail(1_000)
    )
    np.testing.assert_allclose(
        out_outlier["pred_y"].to_numpy(),
        out_pow2["pred_y"].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("name", "level", "early_val", "anom_val"),
    [
        ("clean_gaussian", 0.0, None, -6.0),
        ("level_100_early_zero", 100.0, 0.0, 94.0),
        ("gross_early_outlier", 0.0, -999.0, -6.0),
    ],
)
def test_hst_learned_limits_resist_early_gross_outliers(
    name: str, level: float, early_val: float | None, anom_val: float
) -> None:
    """Learned limits from weighted first-window quantiles hold high anomaly
    AUC even when a gross outlier lands inside the first tumbling window."""
    rng = np.random.default_rng(1211)
    n, w = 2_000, 250
    X = level + rng.standard_normal((n, 2))
    if early_val is not None:
        X[20, 0] = early_val
    is_anom = np.zeros(n, dtype=bool)
    anom_idx = rng.choice(np.arange(w, n), size=20, replace=False)
    is_anom[anom_idx] = True
    X[anom_idx, 0] = anom_val

    spec = rp.spec.half_space_trees("h", features=["x0", "x1"], window_rows=w, seed=7)
    scores = (
        rp.ModelBank([spec])
        .fit_predict(pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1]}))
        .unnest("h")["score"]
        .to_numpy()
    )
    auc = _roc_auc(is_anom[w:], scores[w:])
    assert auc >= 0.95, (name, auc)


def test_hst_clock_window_zero_weight_scoring_is_cached_and_invariant() -> None:
    """Repeated zero-weight reads after a clock window closes must cache the
    pending learned forest instead of rebuilding per row, while preserving
    zero-weight immutability."""
    rng = np.random.default_rng(42)
    w = 250
    n_zero = 2_000
    x_warm = rng.standard_normal((w, 2))
    x_zero = rng.standard_normal((n_zero, 2))

    df_warm = pl.DataFrame(
        {
            "t": np.arange(w, dtype=np.float64),
            "x0": x_warm[:, 0],
            "x1": x_warm[:, 1],
            "w": np.ones(w),
        }
    )
    df_zero = pl.DataFrame(
        {
            "t": np.full(n_zero, float(w + 10)),
            "x0": x_zero[:, 0],
            "x1": x_zero[:, 1],
            "w": np.zeros(n_zero),
        }
    )

    spec = rp.spec.half_space_trees(
        "h",
        features=["x0", "x1"],
        clock="t",
        gap_cap=1e6,
        weight="w",
        window_size=float(w),
        seed=13,
    )
    bank = rp.ModelBank([spec])
    bank.fit_predict(df_warm)
    ref_bank = rp.ModelBank([spec])
    ref_bank.fit_predict(df_warm)

    t0 = time.perf_counter()
    scored_zero = bank.fit_predict(df_zero).unnest("h")["score"].to_numpy()
    elapsed = time.perf_counter() - t0

    assert np.all(np.isfinite(scored_zero))
    # Without caching, 2,000 full forest rebuilds + warm_buf replays take ~0.7s+.
    # Cached scoring should finish well under 0.25s even on a busy machine.
    assert elapsed < 0.25, f"zero-weight scoring took {elapsed:.3f}s (expected cached < 0.25s)"

    # Bit-identical to Bank.predict on the same zero-weight frame.
    pred_only = bank.predict(df_zero).unnest("h")["score"].to_numpy()
    assert np.array_equal(scored_zero, pred_only)

    # Zero-weight rows must leave future learned rows bit-identical to never seeing them.
    x_next = rng.standard_normal((40, 2))
    df_next = pl.DataFrame(
        {
            "t": np.arange(w + 20, w + 60, dtype=np.float64),
            "x0": x_next[:, 0],
            "x1": x_next[:, 1],
            "w": np.ones(40),
        }
    )
    after_zero = bank.fit_predict(df_next).unnest("h")["score"].to_numpy()
    without_zero = ref_bank.fit_predict(df_next).unnest("h")["score"].to_numpy()
    assert np.array_equal(after_zero, without_zero)


def test_hst_uniform_non_dyadic_weight_scaling_is_invariant() -> None:
    """Multiplying every weight by a non-dyadic constant (0.1) must leave
    ``half_space_trees`` scores invariant under both learned and explicit limits."""
    rng = np.random.default_rng(77)
    n, w = 600, 60
    X = rng.uniform(0.0, 1.0, (n, 3))

    for limits in (None, {"x0": (0.0, 1.0), "x1": (0.0, 1.0), "x2": (0.0, 1.0)}):
        spec = rp.spec.half_space_trees(
            "h",
            features=["x0", "x1", "x2"],
            weight="w",
            window_rows=w,
            limits=limits,
            seed=19,
        )
        s1 = (
            rp.ModelBank([spec])
            .fit_predict(
                pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2], "w": np.ones(n)})
            )
            .unnest("h")["score"]
            .slice(w)
            .to_numpy()
        )
        s01 = (
            rp.ModelBank([spec])
            .fit_predict(
                pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2], "w": np.full(n, 0.1)})
            )
            .unnest("h")["score"]
            .slice(w)
            .to_numpy()
        )
        np.testing.assert_allclose(s1, s01, rtol=0.0, atol=1e-12)


def test_hst_explicit_limits_warning_ignores_isolated_outliers_and_reports_share() -> None:
    """An isolated out-of-range outlier in explicit-limits ``half_space_trees``
    must not trigger ``ReadinessWarning``; >10% out-of-range weight must warn
    and report the share."""
    rng = np.random.default_rng(91)
    n, w = 400, 200
    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)

    spec = rp.spec.half_space_trees(
        "h",
        features=["x0", "x1"],
        window_rows=w,
        limits={"x0": (0.0, 1.0), "x1": (0.0, 1.0)},
        seed=5,
    )

    # 1 outlier in 200 (0.5%) -> silent.
    x0_one = x0.copy()
    x0_one[10] = 50.0
    with warnings.catch_warnings(record=True) as caught_one:
        warnings.simplefilter("always")
        rp.ModelBank([spec]).fit_predict(pl.DataFrame({"x0": x0_one, "x1": x1}))
    assert not [m for m in caught_one if issubclass(m.category, rheon.ReadinessWarning)]

    # 30 outliers in 200 (15.0%) -> warns once, naming x0 and 15.0%.
    x0_many = x0.copy()
    x0_many[:30] = 5.0
    with warnings.catch_warnings(record=True) as caught_many:
        warnings.simplefilter("always")
        rp.ModelBank([spec]).fit_predict(pl.DataFrame({"x0": x0_many, "x1": x1}))
    warns = [m for m in caught_many if issubclass(m.category, rheon.ReadinessWarning)]
    assert len(warns) == 1, warns
    msg = str(warns[0].message)
    assert "x0" in msg and "15.0%" in msg, msg


def test_trees_keep_splitting_under_exponentially_growing_weights() -> None:
    """Under exponentially growing row weights where whole-leaf Kish size
    saturates, incremental Kish scheduling must keep releasing split attempts
    once signal appears, and non-dyadic constant weight scaling must stay exact."""
    rng = np.random.default_rng(2026)
    n = 3_000
    t = np.arange(n, dtype=np.float64)
    # Whole-leaf Kish size saturates near 2 * 300 = 600, while incremental Kish
    # over each 200-row block stays ~195 so splits keep firing after row 1200.
    w_grow = np.exp(t / 300.0)
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    # Pure noise for the first 1,000 rows (enough for Kish to saturate), then strong step signal.
    signal = np.where(t < 1_000, 0.0, np.where(x0 > 0.0, 3.0, -3.0))
    y_reg = signal + 0.2 * rng.standard_normal(n)
    y_clf = np.where(y_reg > 0.0, "pos", "neg")

    reg_spec = rp.spec.hoeffding_tree_regressor(
        "r",
        targets=["y"],
        features=["x0", "x1"],
        weight="w",
        leaf_prediction="mean",
        grace_period=100.0,
        delta=1e-4,
    )
    clf_spec = rp.spec.hoeffding_tree_classifier(
        "c",
        label="cls",
        classes=["neg", "pos"],
        features=["x0", "x1"],
        weight="w",
        leaf_prediction="majority",
        grace_period=100.0,
        delta=1e-4,
    )
    df_grow = pl.DataFrame({"x0": x0, "x1": x1, "y": y_reg, "cls": y_clf, "w": w_grow})
    out = rp.ModelBank([reg_spec, clf_spec]).fit_predict(df_grow).tail(500)

    reg_rmse = float(np.sqrt(np.mean(out["r"].struct.field("resid_y").to_numpy() ** 2)))
    clf_acc = float(
        np.mean(out["c"].struct.field("class").cast(pl.String).to_numpy() == y_clf[-500:])
    )
    assert reg_rmse < 1.0, f"regressor stopped splitting under growing weights: rmse={reg_rmse:.3f}"
    assert clf_acc > 0.85, f"classifier stopped splitting under growing weights: acc={clf_acc:.3f}"

    # Non-dyadic constant weight scaling (0.1 vs 1.0) is invariant for both models.
    df_1 = pl.DataFrame(
        {
            "x0": x0[:1_000],
            "x1": x1[:1_000],
            "y": np.where(x0[:1_000] > 0, 2.0, -2.0),
            "cls": np.where(x0[:1_000] > 0, "pos", "neg"),
            "w": np.ones(1_000),
        }
    )
    df_01 = df_1.with_columns(pl.lit(0.1).alias("w"))
    out_1 = rp.ModelBank([reg_spec, clf_spec]).fit_predict(df_1)
    out_01 = rp.ModelBank([reg_spec, clf_spec]).fit_predict(df_01)
    np.testing.assert_allclose(
        out_1["r"].struct.field("pred_y").to_numpy(),
        out_01["r"].struct.field("pred_y").to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        out_1["c"].struct.field("p_pos").to_numpy(),
        out_01["c"].struct.field("p_pos").to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_classifier_outlier_and_heavy_tail_noise_do_not_cause_false_splits() -> None:
    """Under ``merit_preprune=True``, a single extreme feature outlier or
    heavy-tailed t(2) noise must not inflate one class variance and cause
    spurious splits on pure noise."""
    for seed in range(5):
        rng = np.random.default_rng(500 + seed)
        n = 1_200
        x0 = rng.standard_normal(n)
        x0[40] = 200.0
        x1 = rng.standard_t(2.0, size=n)
        y = np.where(rng.integers(0, 2, size=n) == 1, "b", "a")

        spec = rp.spec.hoeffding_tree_classifier(
            "c",
            label="y",
            classes=["a", "b"],
            features=["x0", "x1"],
            leaf_prediction="majority",
            grace_period=200.0,
            delta=1e-4,
        )
        out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"x0": x0, "x1": x1, "y": y}))
        p_b = out["c"].struct.field("p_b").to_numpy()
        # A single-leaf majority tree predicts exact cumulative share of class "b";
        # any spurious split causes predictions to diverge sharply from cumulative share.
        cum_b = np.concatenate([[0.5], np.cumsum(y[:-1] == "b") / np.arange(1, n)])
        max_dev = float(np.max(np.abs(p_b[1:] - cum_b[1:])))
        assert max_dev < 1e-12, f"seed {seed} had a spurious split on noise: max_dev={max_dev:.4f}"


def test_classifier_multi_feature_informative_leaf_splits_without_waiting_for_tau() -> None:
    """When one feature beats the null split and other features are pure noise,
    the informative winner should split without waiting for ``eps < tau``."""
    rng = np.random.default_rng(1234)
    n = 1_500
    x0 = rng.standard_normal(n)
    noise = rng.standard_normal((n, 4))
    logits = 1.1 * x0
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = np.where(rng.random(n) < probs, "pos", "neg")

    df = pl.DataFrame(
        {
            "x0": x0,
            "x1": noise[:, 0],
            "x2": noise[:, 1],
            "x3": noise[:, 2],
            "x4": noise[:, 3],
            "y": y,
        }
    )
    # With delta=1e-5 and tau=0.01, eps < tau wouldn't trigger until n > 57,000 rows!
    # At n=400, eps ~= 0.120 while G(x0) ~= 0.14 - 0.19 and noise features have G < 0.02
    # (failing null), so null-beating runner-up filtering lets x0 split cleanly
    # without waiting for eps < tau.
    spec = rp.spec.hoeffding_tree_classifier(
        "c",
        label="y",
        classes=["neg", "pos"],
        features=["x0", "x1", "x2", "x3", "x4"],
        leaf_prediction="majority",
        grace_period=200.0,
        delta=1e-5,
        tau=0.01,
    )
    out = rp.ModelBank([spec]).fit_predict(df)
    p_pos = out["c"].struct.field("p_pos").to_numpy()
    cum_pos = np.concatenate([[0.5], np.cumsum(y[:-1] == "pos") / np.arange(1, n)])
    # Must have split well before row 600 (long before eps < tau).
    assert float(np.max(np.abs(p_pos[200:600] - cum_pos[200:600]))) > 0.1
    acc = float(
        np.mean(out.tail(500)["c"].struct.field("class").cast(pl.String).to_numpy() == y[-500:])
    )
    assert acc >= 0.68, f"expected early split without waiting for eps < tau, got acc={acc:.3f}"


def test_page_hinkley_default_threshold_scales_with_delta_and_cap() -> None:
    """Page-Hinkley derives its default threshold from ``(drift_delta, cap)``:
    exact ``8.0`` at ``(0.5, 4.0)``, scaling up sharply when ``drift_delta`` is
    lowered so healthy Gaussian streams stay quiet."""
    base = rp.spec.ewridge("m", targets=["y"], features=["x0"], half_life=100.0, emit_drift=True)
    small_delta = rp.spec.ewridge(
        "m", targets=["y"], features=["x0"], half_life=100.0, emit_drift=True, drift_delta=0.1
    )
    small_cap = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0"],
        half_life=100.0,
        emit_drift=True,
        drift_options={"cap": 2.0},
    )
    uncapped = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0"],
        half_life=100.0,
        emit_drift=True,
        drift_options={"cap": float("inf")},
    )

    h_base = _resolved(base)["stream"]["drift_threshold"]
    h_small_delta = _resolved(small_delta)["stream"]["drift_threshold"]
    h_small_cap = _resolved(small_cap)["stream"]["drift_threshold"]
    h_uncapped = _resolved(uncapped)["stream"]["drift_threshold"]

    assert h_base == 8.0
    assert 29.0 < h_small_delta < 32.0, h_small_delta
    assert 4.5 < h_small_cap < 6.0, h_small_cap
    assert 8.0 < h_uncapped < 8.2, h_uncapped

    # At drift_delta=0.1, old fixed threshold=8.0 false-flagged every ~1,900 rows on
    # healthy Gaussian data; the derived threshold stays silent over 10,000 rows.
    rng = np.random.default_rng(202612)
    n = 10_000
    x0 = rng.standard_normal(n)
    y = 1.0 + 2.0 * x0 + rng.standard_normal(n)
    flags = (
        rp.ModelBank([small_delta])
        .fit_predict(pl.DataFrame({"x0": x0, "y": y}))["m"]
        .struct.field("drift_y")
        .fill_null(False)
        .sum()
    )
    assert flags == 0, f"expected 0 false alarms at drift_delta=0.1, got {flags}"
    assert math.isfinite(h_small_delta)
