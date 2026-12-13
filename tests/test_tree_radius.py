"""Adaptive per-feature quantization observer radius for ``hoeffding_tree_regressor``.

Verifies scale equivariance across orders of magnitude, exact bit-identity of
trees and predictions under power-of-two feature rescaling, constant/late-varying
features, explicit fixed-radius overrides, river ``QOSplitter`` parity at scaled
radii, provisional/child save-resume, and refusals.
"""

from __future__ import annotations

import json
import math
import pathlib
import tempfile

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


def _tree_json(bank: rp.ModelBank) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "bank.json"
        bank.write_json(path)
        raw = json.loads(path.read_text(encoding="utf-8"))

    def find_htr(obj: object) -> dict | None:
        if isinstance(obj, dict):
            if "HoeffdingTreeRegressor" in obj:
                return obj["HoeffdingTreeRegressor"]
            for v in obj.values():
                hit = find_htr(v)
                if hit is not None:
                    return hit
        elif isinstance(obj, list):
            for v in obj:
                hit = find_htr(v)
                if hit is not None:
                    return hit
        return None

    found = find_htr(raw)
    assert found is not None, "expected HoeffdingTreeRegressor in saved bank JSON"
    return found


def _scale_stream(n: int = 8_000, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    u0 = rng.standard_normal(n)
    u1 = rng.standard_normal(n)
    y = np.abs(u0) + (u1 > 0.5).astype(np.float64) + 0.1 * rng.standard_normal(n)
    return u0, u1, y


@pytest.mark.parametrize("leaf_prediction", ["mean", "adaptive"])
def test_pow2_scaling_is_bit_identical(leaf_prediction: str) -> None:
    """Multiplying features by powers of two from 2^-14 to 2^14 leaves tree
    structure, predictions, and leaf counts bit-identical (thresholds scale
    by the exact power of two)."""
    u0, u1, y = _scale_stream(n=3_000, seed=17)
    rng = np.random.default_rng(18)
    w = rng.uniform(0.4, 2.5, size=len(y))

    def run(s0: float, s1: float) -> tuple[np.ndarray, dict]:
        df = pl.DataFrame({"x0": u0 * s0, "x1": u1 * s1, "y": y, "w": w})
        spec = rp.spec.hoeffding_tree_regressor(
            "t",
            targets=["y"],
            features=["x0", "x1"],
            weight="w",
            grace_period=50.0,
            delta=1e-4,
            leaf_prediction=leaf_prediction,
        )
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(df)["t"].struct.field("pred_y").fill_null(np.nan).to_numpy()
        return out, _tree_json(bank)

    base_pred, base_tree = run(1.0, 1.0)
    base_branches = base_tree["trees"][0]["branches"]
    assert len(base_branches) >= 4, "tree should split multiple times"

    # Uniform power-of-two scaling across 2^-14..2^14 and mixed per-feature powers of two.
    pairs = [
        (2.0**-14, 2.0**-14),
        (2.0**-7, 2.0**-7),
        (2.0**-1, 2.0**-1),
        (2.0**7, 2.0**7),
        (2.0**14, 2.0**14),
        (2.0**-12, 2.0**11),
        (2.0**13, 2.0**-9),
    ]
    for s0, s1 in pairs:
        pred, tree = run(s0, s1)
        np.testing.assert_array_equal(
            pred.view(np.uint64),
            base_pred.view(np.uint64),
            err_msg=f"predictions differed at scales ({s0}, {s1}) for {leaf_prediction}",
        )
        branches = tree["trees"][0]["branches"]
        assert len(branches) == len(base_branches)
        scales = (s0, s1)
        for got_b, want_b in zip(branches, base_branches, strict=True):
            assert got_b["feature"] == want_b["feature"]
            assert got_b["left"] == want_b["left"]
            assert got_b["right"] == want_b["right"]
            want_thr = want_b["threshold"] * scales[want_b["feature"]]
            assert got_b["threshold"] == want_thr, (s0, s1, got_b, want_b)


def test_scale_equivariance_across_eight_orders_of_magnitude() -> None:
    """Adaptive default radius tracks the same tail RMSE and leaf count across
    s in [1e-4 .. 1e4], whereas fixed radius=0.25 collapses on small scales."""
    u0, u1, y = _scale_stream(n=12_000, seed=0)
    rmses: dict[float, float] = {}
    leaves: dict[float, int] = {}
    for s in (1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e4):
        df = pl.DataFrame({"x0": u0 * s, "x1": u1 * s, "y": y})
        spec = rp.spec.hoeffding_tree_regressor(
            "t",
            targets=["y"],
            features=["x0", "x1"],
            grace_period=100.0,
            delta=1e-4,
            leaf_prediction="mean",
        )
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(df)["t"].struct.field("pred_y").to_numpy()
        tail_rmse = float(np.sqrt(np.mean((y[-3_000:] - out[-3_000:]) ** 2)))
        rmses[s] = tail_rmse
        leaves[s] = len(_tree_json(bank)["trees"][0]["leaves"])

    assert max(rmses.values()) < 0.22, f"adaptive RMSE degraded at some scale: {rmses}"
    assert max(rmses.values()) - min(rmses.values()) < 0.04, rmses
    assert min(leaves.values()) >= 15, f"adaptive tree stalled at some scale: {leaves}"

    # Verify fixed radius=0.25 fails on s=1e-4 (confirming the test detects scale collapse).
    df_small = pl.DataFrame({"x0": u0 * 1e-4, "x1": u1 * 1e-4, "y": y})
    fixed_spec = rp.spec.hoeffding_tree_regressor(
        "t",
        targets=["y"],
        features=["x0", "x1"],
        grace_period=100.0,
        delta=1e-4,
        radius=0.25,
        leaf_prediction="mean",
    )
    fixed_bank = rp.ModelBank([fixed_spec])
    fixed_out = fixed_bank.fit_predict(df_small)["t"].struct.field("pred_y").to_numpy()
    fixed_rmse = float(np.sqrt(np.mean((y[-3_000:] - fixed_out[-3_000:]) ** 2)))
    assert fixed_rmse > 0.60 and len(_tree_json(fixed_bank)["trees"][0]["leaves"]) <= 3


def test_constant_and_late_varying_features_never_divide_by_zero() -> None:
    """Constant features stay un-scored with zero radius, never divide by zero,
    and activate cleanly if they start varying after the first split attempt."""
    rng = np.random.default_rng(99)
    n = 2_000
    x_const = np.full(n, 42.0)
    x_zero = np.zeros(n)
    x_sig = rng.standard_normal(n) * 1e-3
    # Feature that stays constant through the first several grace periods, then varies.
    x_late = np.zeros(n)
    x_late[600:] = rng.standard_normal(n - 600) * 1e3
    y = (
        np.where(x_sig > 0.0, 2.0, -2.0)
        + np.where(x_late > 0.0, 4.0, 0.0)
        + 0.1 * rng.normal(size=n)
    )

    df = pl.DataFrame({"c": x_const, "z": x_zero, "s": x_sig, "late": x_late, "y": y})
    spec = rp.spec.hoeffding_tree_regressor(
        "t",
        targets=["y"],
        features=["c", "z", "s", "late"],
        grace_period=50.0,
        delta=1e-3,
        leaf_prediction="mean",
    )
    bank = rp.ModelBank([spec])
    out = bank.fit_predict(df)["t"].struct.field("pred_y").to_numpy()
    assert np.isfinite(out[1:]).all()
    tail_rmse = float(np.sqrt(np.mean((y[-500:] - out[-500:]) ** 2)))
    assert tail_rmse < 0.60, f"failed to split on late-varying feature: rmse={tail_rmse}"
    branches = _tree_json(bank)["trees"][0]["branches"]
    used_features = {b["feature"] for b in branches}
    assert 0 not in used_features and 1 not in used_features, used_features
    assert 2 in used_features and 3 in used_features, used_features

    # All-constant features stay finite and predict the running mean without splitting.
    df_all_const = pl.DataFrame({"c": np.full(500, 7.0), "y": rng.normal(3.0, 1.0, 500)})
    spec_const = rp.spec.hoeffding_tree_regressor(
        "m", targets=["y"], features=["c"], grace_period=20.0, delta=1e-2, leaf_prediction="mean"
    )
    bank_const = rp.ModelBank([spec_const])
    pred_const = bank_const.fit_predict(df_all_const)["m"].struct.field("pred_y").to_numpy()
    assert np.isfinite(pred_const[1:]).all()
    assert len(_tree_json(bank_const)["trees"][0]["branches"]) == 0


def test_early_outlier_and_extreme_magnitudes_stay_accurate_and_finite() -> None:
    """An outlier on row 2 does not crush the provisional grid; extreme feature
    magnitudes (1e-100, 1e90) stay finite and split accurately."""
    rng = np.random.default_rng(77)
    n = 5_000
    x = rng.standard_normal(n)
    y = np.where(x > 0.0, 3.0, -3.0) + 0.1 * rng.standard_normal(n)
    x_out = x.copy()
    x_out[1] = 1e6  # row-2 outlier while still in exact-points phase

    for label, vals in [
        ("clean", x),
        ("row2_outlier", x_out),
        ("1e-100", x * 1e-100),
        ("1e90", x * 1e90),
    ]:
        df = pl.DataFrame({"x": vals, "y": y})
        spec = rp.spec.hoeffding_tree_regressor(
            "t",
            targets=["y"],
            features=["x"],
            grace_period=50.0,
            delta=1e-3,
            leaf_prediction="mean",
        )
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(df)["t"].struct.field("pred_y").to_numpy()
        assert np.isfinite(out[1:]).all(), label
        tail_rmse = float(np.sqrt(np.mean((y[-500:] - out[-500:]) ** 2)))
        assert tail_rmse < 0.45, f"{label}: tail_rmse={tail_rmse}"


def test_provisional_and_child_save_resume_and_chunk_invariance(tmp_path) -> None:
    """Saving during exact-points phase, dyadic provisional phase, and right
    after a split (pending child radii) resumes bit-identically."""
    u0, u1, y = _scale_stream(n=1_200, seed=55)
    df = pl.DataFrame({"x0": u0 * 1e-3, "x1": u1 * 1e3, "y": y})
    spec = rp.spec.hoeffding_tree_regressor(
        "t",
        targets=["y"],
        features=["x0", "x1"],
        grace_period=100.0,
        delta=1e-3,
        max_slots=16,
    )
    whole = rp.ModelBank([spec]).fit_predict(df)["t"]

    # Cutpoints: 10 (exact-points phase), 50 (dyadic provisional phase), 100 (at first split),
    # 250 (after splits with child radii).
    for cut in (10, 50, 100, 250):
        bank = rp.ModelBank([spec])
        first = bank.fit_predict(df.slice(0, cut))["t"]
        path = tmp_path / f"cut_{cut}.state"
        bank.save(path)
        second = rp.ModelBank.load(path).fit_predict(df.slice(cut))["t"]
        assert whole.equals(pl.concat([first, second]), null_equal=True), f"cut={cut}"


def test_river_qo_parity_at_scaled_radius() -> None:
    """Adaptive default at arbitrary scale matches river's HoeffdingTreeRegressor
    given QOSplitter(radius=0.25 * s) on the scaled stream."""
    from river.tree import HoeffdingTreeRegressor
    from river.tree.splitter import QOSplitter

    u0, u1, y = _scale_stream(n=6_000, seed=42)
    s = 1e-3
    x0, x1 = u0 * s, u1 * s
    df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

    spec = rp.spec.hoeffding_tree_regressor(
        "t",
        targets=["y"],
        features=["x0", "x1"],
        grace_period=100.0,
        delta=1e-4,
        leaf_prediction="mean",
    )
    got = rp.ModelBank([spec]).fit_predict(df)["t"].struct.field("pred_y").to_numpy()
    rmse_rheon = float(np.sqrt(np.mean((y[-1_500:] - got[-1_500:]) ** 2)))

    tree = HoeffdingTreeRegressor(
        grace_period=100,
        delta=1e-4,
        leaf_prediction="mean",
        splitter=QOSplitter(radius=0.25 * s),
        stop_mem_management=True,
    )
    river_preds = np.empty(len(y), dtype=np.float64)
    for i in range(len(y)):
        xi = {"x0": float(x0[i]), "x1": float(x1[i])}
        river_preds[i] = float(tree.predict_one(xi))
        tree.learn_one(xi, float(y[i]))
    rmse_river = float(np.sqrt(np.mean((y[-1_500:] - river_preds[-1_500:]) ** 2)))

    assert rmse_rheon <= rmse_river * 1.15, (rmse_rheon, rmse_river)


@pytest.mark.parametrize("bad", [0.0, -0.25, math.nan, math.inf, -math.inf])
def test_invalid_radius_refused_with_remedy(bad: float) -> None:
    with pytest.raises(ValueError, match=r"radius must be .+\. Set radius to "):
        rp.spec.hoeffding_tree_regressor("t", targets=["y"], features=["x0"], radius=bad)
