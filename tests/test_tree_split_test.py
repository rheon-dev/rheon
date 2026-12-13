"""Classifier split tests (review 2026-12-11, TREE-01, TREE-04, TREE-05):
null-split competition past ``eps < tau``, one-way ANOVA class-means null test
against ``scipy.stats.f_oneway``, Gini range ``1 - 1/C``, pooled
``mean ± 3 sd`` candidate cuts, ``split_test`` keyword & pinning, and river
mode parity.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import stats

from rheon import polars as rp

TIER = "essential"


def _find_htc(obj: Any) -> dict[str, Any]:
    if isinstance(obj, dict):
        if "HoeffdingTreeClassifier" in obj:
            return obj["HoeffdingTreeClassifier"]
        for v in obj.values():
            r = _find_htc(v)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_htc(v)
            if r:
                return r
    return {}


def _n_leaves(bank: rp.ModelBank) -> int:
    return len(_find_htc(json.loads(bank.write_json()))["leaves"])


def _first_split_row(df: pl.DataFrame, spec: dict[str, Any], *, step: int = 200) -> int | None:
    bank = rp.ModelBank([spec])
    for start in range(0, df.height, step):
        bank.fit_predict(df.slice(start, step))
        if _n_leaves(bank) > 1:
            return start + step
    return None


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize("n_features", [1, 3])
def test_class_means_anova_matches_scipy_f_oneway_to_1e9(n_classes: int, n_features: int) -> None:
    """Pin the internal one-way ANOVA F-statistic and F-survival p-value
    against ``scipy.stats.f_oneway`` to 1e-9 relative by straddling the exact
    Bonferroni-adjusted ``delta = k * p_scipy`` threshold."""
    rng = np.random.default_rng(1200 + 10 * n_classes + n_features)
    n = 200
    y_idx = rng.integers(0, n_classes, size=n)
    # Weak mean shift so info gain stays well below Hoeffding's eps at n=200
    # while F-test p-value sits cleanly in (1e-6, 1e-2).
    x0 = rng.standard_normal(n) + 0.35 * y_idx
    cols: dict[str, Any] = {"x0": x0}
    for j in range(1, n_features):
        # Noise features with smaller separation so x0 always wins best merit.
        cols[f"x{j}"] = rng.standard_normal(n) * 1.0
    classes = [f"c{c}" for c in range(n_classes)]
    cols["y"] = [classes[i] for i in y_idx]
    df = pl.DataFrame(cols)

    groups = [x0[y_idx == c] for c in range(n_classes)]
    res = stats.f_oneway(*groups)
    p_scipy = float(res.pvalue)
    p_bonf = p_scipy * n_features
    assert 1e-10 < p_bonf < 0.2, f"unexpected p_bonf={p_bonf}"

    # Verify x0 wins merit and is below Hoeffding's eps at p_bonf, while
    # tau=1.0 isolates beats_null (ANOVA) from the feature-ranking tie rule.
    feats = [f"x{j}" for j in range(n_features)]
    spec_below = rp.spec.hoeffding_tree_classifier(
        "m",
        features=feats,
        label="y",
        classes=classes,
        grace_period=float(n),
        delta=p_bonf * (1.0 - 1e-8),
        tau=1.0,
        min_branch_fraction=0.0,
        split_test="class_means",
    )
    spec_above = rp.spec.hoeffding_tree_classifier(
        "m",
        features=feats,
        label="y",
        classes=classes,
        grace_period=float(n),
        delta=p_bonf * (1.0 + 1e-8),
        tau=1.0,
        min_branch_fraction=0.0,
        split_test="class_means",
    )
    b_below = rp.ModelBank([spec_below])
    b_below.fit_predict(df)
    b_above = rp.ModelBank([spec_above])
    b_above.fit_predict(df)

    # Confirm Hoeffding alone would NOT pass at this delta.
    spec_hf = rp.spec.hoeffding_tree_classifier(
        "m",
        features=feats,
        label="y",
        classes=classes,
        grace_period=float(n),
        delta=p_bonf * (1.0 + 1e-8),
        tau=1.0,
        min_branch_fraction=0.0,
        split_test="hoeffding",
    )
    b_hf = rp.ModelBank([spec_hf])
    b_hf.fit_predict(df)

    assert _n_leaves(b_hf) == 1, "Hoeffding alone should not split at this weak signal"
    assert _n_leaves(b_below) == 1, f"split below scipy boundary (p_bonf={p_bonf})"
    assert _n_leaves(b_above) == 2, f"did not split above scipy boundary (p_bonf={p_bonf})"


@pytest.mark.parametrize("dist", ["normal", "t3"])
@pytest.mark.parametrize("k", [1, 2, 5])
def test_pure_noise_zero_splits_by_20k_rows(dist: str, k: int) -> None:
    """TREE-01 & TREE-04: pure noise streams (1, 2, 5 features; normal and
    t(3); 20,000 rows) produce zero false splits past ``eps < tau``."""
    rng = np.random.default_rng(1500 + 100 * k + (0 if dist == "normal" else 50))
    n = 20_000
    x = rng.standard_normal((n, k)) if dist == "normal" else rng.standard_t(3, size=(n, k))
    y = np.where(rng.integers(0, 2, size=n) == 1, "b", "a")
    feats = [f"x{i}" for i in range(k)]
    df = pl.DataFrame({**{f"x{i}": x[:, i] for i in range(k)}, "y": y})

    for stest in ("class_means", "hoeffding"):
        spec = rp.spec.hoeffding_tree_classifier(
            "m", features=feats, label="y", classes=["a", "b"], split_test=stest
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        assert _n_leaves(bank) == 1, f"noise split on {dist} k={k} split_test={stest}"


def test_location_split_0_03_bits_found_by_1000_rows_both_sides() -> None:
    """TREE-04: a ~0.032-bit location split is found by 1,000 rows under
    ``split_test="class_means"`` and waits far longer under ``"hoeffding"``."""
    for seed in range(5):
        rng = np.random.default_rng(2000 + seed)
        n = 1_000
        yb = rng.integers(0, 2, size=n)
        x = rng.standard_normal(n) + 0.53 * yb
        df = pl.DataFrame({"x0": x, "y": np.where(yb == 1, "b", "a")})
        spec_cm = rp.spec.hoeffding_tree_classifier(
            "m", features=["x0"], label="y", classes=["a", "b"], grace_period=100.0, delta=1e-7
        )
        spec_hf = rp.spec.hoeffding_tree_classifier(
            "m",
            features=["x0"],
            label="y",
            classes=["a", "b"],
            grace_period=100.0,
            delta=1e-7,
            split_test="hoeffding",
        )
        r_cm = _first_split_row(df, spec_cm, step=100)
        r_hf = _first_split_row(df, spec_hf, step=100)
        assert r_cm is not None and r_cm <= 1_000, f"seed {seed}: class_means split at {r_cm}"
        assert r_hf is None, f"seed {seed}: hoeffding should not split by 1,000 rows (got {r_hf})"


def test_spread_only_split_still_found_via_hoeffding_fallback() -> None:
    """TREE-04 fallback: identical class means with distinct spreads still
    split via the Hoeffding fallback under ``split_test="class_means"``."""
    rng = np.random.default_rng(3001)
    n = 6_000
    yb = rng.integers(0, 2, size=n)
    x = rng.standard_normal(n) * np.where(yb == 1, 2.5, 1.0)
    df = pl.DataFrame({"x0": x, "y": np.where(yb == 1, "b", "a")})
    spec = rp.spec.hoeffding_tree_classifier(
        "m", features=["x0"], label="y", classes=["a", "b"], grace_period=200.0, delta=1e-7
    )
    r = _first_split_row(df, spec, step=200)
    assert r is not None and r <= 6_000


def test_both_sides_of_tau_on_tied_signal_and_tied_noise() -> None:
    """TREE-01: ``tau`` breaks ties between two informative features (splits
    when ``eps < tau``, waits when ``tau = 0``), while tied pure-noise
    features never split even when ``eps < tau``."""
    rng = np.random.default_rng(3500)
    n = 4_000
    yb = rng.integers(0, 2, size=n)
    # Identical informative features: best - second == 0, beats_null passes via ANOVA.
    sig = rng.standard_normal(n) + 0.6 * yb
    df_sig = pl.DataFrame({"x0": sig, "x1": sig, "y": np.where(yb == 1, "b", "a")})

    b_break = rp.ModelBank(
        [
            rp.spec.hoeffding_tree_classifier(
                "m", features=["x0", "x1"], label="y", classes=["a", "b"], tau=0.1, delta=1e-7
            )
        ]
    )
    b_break.fit_predict(df_sig)
    assert _n_leaves(b_break) >= 2, "tied signal should split once eps < tau"

    b_wait = rp.ModelBank(
        [
            rp.spec.hoeffding_tree_classifier(
                "m", features=["x0", "x1"], label="y", classes=["a", "b"], tau=0.0, delta=1e-7
            )
        ]
    )
    b_wait.fit_predict(df_sig)
    assert _n_leaves(b_wait) == 1, "tied signal should not split when tau == 0"

    # Tied pure noise with huge tau=0.5 (eps < tau from the very first grace period):
    noise = rng.standard_normal(n)
    df_noise = pl.DataFrame({"x0": noise, "x1": noise, "y": np.where(yb == 1, "b", "a")})
    b_noise = rp.ModelBank(
        [
            rp.spec.hoeffding_tree_classifier(
                "m", features=["x0", "x1"], label="y", classes=["a", "b"], tau=0.5, delta=1e-7
            )
        ]
    )
    b_noise.fit_predict(df_noise)
    assert _n_leaves(b_noise) == 1, "tied noise must not split even when eps < tau"


def test_gini_range_is_one_minus_inv_c_under_merit_preprune() -> None:
    """TREE-04: under ``merit_preprune=True``, binary Gini's Hoeffding range is
    ``1 - 1/2 = 0.5`` (not 1.0), so ``split_test="hoeffding"`` splits once
    ``best_gini > eps(R=0.5)`` even while ``best_gini < eps(R=1.0)``."""
    rng = np.random.default_rng(3800)
    n = 400
    yb = rng.integers(0, 2, size=n)
    # Separation giving Gini gain around ~0.13: at n=400, delta=1e-4,
    # eps(R=0.5) = sqrt(0.25 * ln(1e4) / 800) = 0.0537,
    # eps(R=1.0) = 0.1073. Tune shift so gain is in (0.06, 0.10).
    x = rng.standard_normal(n) + 1.2 * yb
    df = pl.DataFrame({"x0": x, "y": np.where(yb == 1, "b", "a")})
    delta = 1e-4
    eps_half = math.sqrt(0.25 * math.log(1.0 / delta) / (2.0 * n))
    eps_one = math.sqrt(1.0 * math.log(1.0 / delta) / (2.0 * n))
    # Confirm sample Gini gain at optimal cut sits strictly between eps_half and eps_one.
    med = float(np.median(x))
    left = yb[x <= med]
    right = yb[x > med]
    p_all = yb.mean()
    g_parent = 1.0 - (p_all**2 + (1.0 - p_all) ** 2)
    pl_ = left.mean()
    pr_ = right.mean()
    g_gain = g_parent - (
        (len(left) / n) * (1.0 - pl_**2 - (1.0 - pl_) ** 2)
        + (len(right) / n) * (1.0 - pr_**2 - (1.0 - pr_) ** 2)
    )
    assert eps_half < g_gain < eps_one, f"g_gain={g_gain}, eps_half={eps_half}, eps_one={eps_one}"

    bank = rp.ModelBank(
        [
            rp.spec.hoeffding_tree_classifier(
                "m",
                features=["x0"],
                label="y",
                classes=["a", "b"],
                grace_period=float(n),
                delta=delta,
                split_criterion="gini",
                split_test="hoeffding",
            )
        ]
    )
    bank.fit_predict(df)
    assert _n_leaves(bank) == 2, "binary Gini should split using R = 0.5"


def test_tree_05_outlier_preserves_usable_cuts_and_splits() -> None:
    """TREE-05: a single extreme outlier leaves usable cuts inside
    ``mean ± 3 sd`` under ``merit_preprune=True`` so a real split still fires."""
    for seed in range(5):
        rng = np.random.default_rng(4000 + seed)
        n = 1_000
        yb = rng.integers(0, 2, size=n)
        x = rng.standard_normal(n) + 0.8 * yb
        x[5] = 50.0
        df = pl.DataFrame({"x0": x, "y": np.where(yb == 1, "b", "a")})
        spec = rp.spec.hoeffding_tree_classifier(
            "m", features=["x0"], label="y", classes=["a", "b"], grace_period=200.0, delta=1e-4
        )
        r = _first_split_row(df, spec, step=200)
        assert r is not None and r <= 400, f"seed {seed}: outlier blocked split (got {r})"


def test_river_mode_remains_bit_identical_to_river() -> None:
    """``merit_preprune=False`` is untouched by TREE-01/04/05 and matches
    ``river.tree.HoeffdingTreeClassifier`` on info_gain, gini, and outliers."""
    from river.tree import HoeffdingTreeClassifier as RiverHTC
    from river.tree.splitter import GaussianSplitter

    rng = np.random.default_rng(5123)
    n = 600
    x = rng.standard_normal((n, 3))
    x[10, 0] = 40.0  # outlier: river mode must keep min-max cuts!
    y_idx = ((x[:, 0] > 0.2) ^ (x[:, 1] > -0.3)).astype(int)
    y_idx[0], y_idx[1] = 0, 1
    classes = ["c0", "c1"]
    df = pl.DataFrame(
        {"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": [classes[i] for i in y_idx]}
    )

    for crit in ("info_gain", "gini"):
        spec = rp.spec.hoeffding_tree_classifier(
            "m",
            features=["x0", "x1", "x2"],
            label="y",
            classes=classes,
            grace_period=50.0,
            delta=1e-4,
            split_criterion=crit,
            leaf_prediction="majority",
            merit_preprune=False,
            max_share_to_split=1.0,
        )
        out = rp.ModelBank([spec]).fit_predict(df)["m"]
        got_p = np.column_stack([out.struct.field(f"p_{c}").to_numpy() for c in classes])

        rt = RiverHTC(
            grace_period=50,
            delta=1e-4,
            tau=0.05,
            split_criterion=crit,
            leaf_prediction="mc",
            splitter=GaussianSplitter(n_splits=10),
            merit_preprune=False,
            stop_mem_management=True,
            max_share_to_split=1.0,
        )
        want_p = np.full((n, 2), np.nan)
        for i in range(n):
            row_x = {f"x{j}": float(x[i, j]) for j in range(3)}
            probs = rt.predict_proba_one(row_x)
            if probs:
                for ci, c in enumerate(classes):
                    want_p[i, ci] = float(probs.get(c, 0.0))
            rt.learn_one(row_x, classes[int(y_idx[i])])

        assert np.allclose(got_p[1:], want_p[1:], atol=1e-12, rtol=1e-12)


def test_weight_scale_invariance_and_class_skewed_weights() -> None:
    """Scaling all weights by any positive constant leaves splits and
    probabilities identical under both ``split_test`` modes; class-skewed
    weights hold the null on pure noise."""
    rng = np.random.default_rng(6100)
    n = 1_200
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    yb = ((x0 > 0.35) == (x1 > 0.35)).astype(int)
    w = rng.uniform(0.2, 3.0, size=n)
    y = np.where(yb == 1, "b", "a")

    for stest in ("class_means", "hoeffding"):
        df1 = pl.DataFrame({"x0": x0, "x1": x1, "y": y, "w": w})
        spec = rp.spec.hoeffding_tree_classifier(
            "m",
            features=["x0", "x1"],
            label="y",
            classes=["a", "b"],
            weight="w",
            grace_period=50.0,
            delta=1e-4,
            split_test=stest,
        )
        ref = rp.ModelBank([spec]).fit_predict(df1)["m"]
        ref_p = ref.struct.field("p_b").to_numpy()
        for scale in (0.03, 7.3):
            dfs = pl.DataFrame({"x0": x0, "x1": x1, "y": y, "w": w * scale})
            got = rp.ModelBank([spec]).fit_predict(dfs)["m"]
            got_p = got.struct.field("p_b").to_numpy()
            assert np.allclose(got_p[1:], ref_p[1:], atol=1e-12, rtol=1e-12)

    # Class-skewed weights (10x on class b) on 10,000 rows of pure noise -> 0 splits.
    n_noise = 10_000
    xn = rng.standard_normal((n_noise, 2))
    yn = rng.integers(0, 2, size=n_noise)
    wn = np.where(yn == 1, 10.0, 1.0)
    dfn = pl.DataFrame({"x0": xn[:, 0], "x1": xn[:, 1], "y": np.where(yn == 1, "b", "a"), "w": wn})
    bank = rp.ModelBank(
        [
            rp.spec.hoeffding_tree_classifier(
                "m", features=["x0", "x1"], label="y", classes=["a", "b"], weight="w"
            )
        ]
    )
    bank.fit_predict(dfn)
    assert _n_leaves(bank) == 1


def test_split_test_refusals_chunk_invariance_and_pinned_load() -> None:
    """Invalid ``split_test`` words and ``split_test`` beside
    ``merit_preprune=False`` are refused naming ``split_test``; both modes are
    chunk-invariant and pinned across save/load."""
    base: dict[str, Any] = dict(features=["x0", "x1"], label="y", classes=["a", "b"])
    with pytest.raises(ValueError, match="split_test"):
        rp.spec.hoeffding_tree_classifier("m", **base, split_test="g_test")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="split_test"):
        rp.spec.hoeffding_tree_classifier(
            "m", **base, merit_preprune=False, split_test="class_means"
        )
    with pytest.raises(ValueError, match="split_test"):
        rp.spec.hoeffding_tree_classifier("m", **base, merit_preprune=False, split_test="hoeffding")

    rng = np.random.default_rng(7200)
    n = 600
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    y = np.where((x0 > 0.35) == (x1 > 0.35), "b", "a")
    df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

    for stest in (None, "class_means", "hoeffding"):
        spec = rp.spec.hoeffding_tree_classifier(
            "m", **base, grace_period=40.0, delta=1e-4, split_test=stest
        )
        whole = rp.ModelBank([spec]).fit_predict(df)
        chunked_bank = rp.ModelBank([spec])
        parts = [chunked_bank.fit_predict(df.slice(i, 7)) for i in range(0, n, 7)]
        assert whole.equals(pl.concat(parts), null_equal=True)

    # Pinned default round-trip: save unset, load spelled "class_means" OK, "hoeffding" refused.
    spec_unset = rp.spec.hoeffding_tree_classifier("m", **base, grace_period=40.0, delta=1e-4)
    spec_cm = rp.spec.hoeffding_tree_classifier(
        "m", **base, grace_period=40.0, delta=1e-4, split_test="class_means"
    )
    spec_hf = rp.spec.hoeffding_tree_classifier(
        "m", **base, grace_period=40.0, delta=1e-4, split_test="hoeffding"
    )
    b = rp.ModelBank([spec_unset])
    b.fit_predict(df.slice(0, 300))
    raw = b.save_bytes()
    want = b.fit_predict(df.slice(300, 300))

    b_spelled = rp.ModelBank.load_bytes(raw, [spec_cm])
    assert b_spelled.fit_predict(df.slice(300, 300)).equals(want, null_equal=True)
    with pytest.raises(ValueError, match="split_test"):
        rp.ModelBank.load_bytes(raw, [spec_hf])
