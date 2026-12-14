"""Locally scaled normalized conformal intervals (Lei et al. 2018, section 5.2)
on ``hoeffding_tree_regressor`` (``leaf_interval_kind="conformal"``).

Covers:
1. Exact hand-computed Lei et al. (2018) §5.2 oracle on a fixed leaf partition
   (normalized scores ``|r_i| / s(leaf_i)``, finite-sample weighted conformal
   quantile ``q_hat``, and bounds ``pred ± q_hat * s(leaf)`` to ``< 1e-12``).
2. Two-noise-level heteroscedastic stream from
   ``docs/models/forecasting-and-trees.md``: global ``conformal`` over-covers
   the quiet side and under-covers the noisy side, whereas locally scaled
   normalized conformal achieves near-nominal coverage on both sides with
   locally adapted widths.
3. Edge cases: chunk invariance, save/load round-trip, unequal weights,
   weight-scale invariance, zero-weight rows, unready/zero-spread leaves,
   byte-cap accounting, and config validation refusals.
"""

from __future__ import annotations

import math
import re
import warnings
from collections import deque
from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp
from rheon._warnings import ReadinessWarning

TIER = "essential"


def _hand_reliability_sd(vals: list[float], weights: list[float]) -> float:
    """Exact reliability-weighted SD matching numpy.cov(aweights=...)."""
    if len(vals) < 2:
        return math.nan
    arr = np.asarray(vals, dtype=float)
    w = np.asarray(weights, dtype=float)
    w_sum = float(np.sum(w))
    w2_sum = float(np.sum(w * w))
    denom = w_sum - w2_sum / w_sum
    if denom <= 0.0:
        return math.nan
    mean = float(np.average(arr, weights=w))
    s = float(np.sum(w * (arr - mean) ** 2))
    v = s / denom
    return math.sqrt(v) if (v > 0.0 and math.isfinite(v)) else math.nan


def _hand_lei2018_quantile(entries: list[tuple[float, float]], coverage: float) -> float:
    """Exact Lei et al. (2018) §5.2 finite-sample weighted conformal quantile."""
    n = len(entries)
    if n == 0:
        return math.nan
    rank = coverage * (n + 1)
    if rank > n:
        return math.nan
    ordered = sorted(entries, key=lambda e: (e[0], e[1]))
    if all(e[1] == ordered[0][1] for e in ordered):
        k = max(1, min(n, math.ceil(rank)))
        return ordered[k - 1][0]
    total_w = math.fsum(e[1] for e in ordered)
    target = rank * total_w
    cum = 0.0
    for sc, wt in ordered:
        cum += wt
        if n * cum >= target - 1e-13 * total_w:
            return sc
    return ordered[-1][0]


class TestLei2018NormalizedConformalOracle:
    """Exact hand-computed Lei et al. (2018) §5.2 oracle on fixed leaf
    partitions, verifying normalized scores, finite-sample quantile, sliding
    window eviction, and emitted bounds to ``< 1e-12``."""

    @pytest.mark.parametrize("weighted", [False, True])
    def test_fixed_single_leaf_exact_lei2018_oracle(self, weighted: bool) -> None:
        rng = np.random.default_rng(6961 if weighted else 6960)
        n, win = 80, 20
        x0 = rng.normal(size=n)
        y = 3.0 + 1.4 * rng.normal(size=n)
        w = rng.uniform(0.3, 2.5, size=n) if weighted else np.ones(n)
        df = pl.DataFrame({"x0": x0, "y": y, "w": w})

        spec = rp.spec.hoeffding_tree_regressor(
            "m",
            targets=["y"],
            features=["x0"],
            weight="w",
            max_depth=0,
            leaf_prediction="mean",
            leaf_interval=[0.5, 0.9],
            leaf_interval_kind="conformal",
            leaf_conformal_window_rows=win,
        )
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
        pred = out["pred_y"].to_numpy()
        lo50, hi50 = out["leaf_lo_c0.5_y"].to_numpy(), out["leaf_hi_c0.5_y"].to_numpy()
        lo90, hi90 = out["leaf_lo_c0.9_y"].to_numpy(), out["leaf_hi_c0.9_y"].to_numpy()

        ys_seen: list[float] = []
        ws_seen: list[float] = []
        cal: deque[tuple[float, float]] = deque(maxlen=win)
        checked_50 = 0
        checked_90 = 0

        for i in range(n):
            want_pred = float(np.average(ys_seen, weights=ws_seen)) if ys_seen else math.nan
            want_scale = _hand_reliability_sd(ys_seen, ws_seen)
            if math.isnan(want_pred):
                assert np.isnan(pred[i])
            else:
                assert abs(pred[i] - want_pred) < 1e-12, i

            for cov, lo_arr, hi_arr in ((0.5, lo50, hi50), (0.9, lo90, hi90)):
                q = _hand_lei2018_quantile(list(cal), cov)
                if math.isnan(want_pred) or math.isnan(want_scale) or math.isnan(q):
                    assert np.isnan(lo_arr[i]) and np.isnan(hi_arr[i]), (i, cov)
                else:
                    want_lo = want_pred - q * want_scale
                    want_hi = want_pred + q * want_scale
                    assert abs(lo_arr[i] - want_lo) < 1e-12, (i, cov, lo_arr[i], want_lo)
                    assert abs(hi_arr[i] - want_hi) < 1e-12, (i, cov, hi_arr[i], want_hi)
                    if cov == 0.5:
                        checked_50 += 1
                    else:
                        checked_90 += 1

            # Update hand oracle out-of-sample.
            if not math.isnan(want_pred) and not math.isnan(want_scale) and want_scale > 0.0:
                cal.append((abs(float(y[i]) - want_pred) / want_scale, float(w[i])))
            ys_seen.append(float(y[i]))
            ws_seen.append(float(w[i]))

        # Row 0: no mean; row 1: 1 row -> scale NaN; row 2: 2 rows -> first score enters
        # calibration after row 2, so row 3 has n=1 score (0.5 ready, 0.9 needs n=9 -> row 11).
        assert checked_50 == n - 3
        assert checked_90 == n - 11

    @pytest.mark.parametrize("weighted", [False, True])
    def test_fixed_two_leaf_partition_exact_lei2018_oracle(self, weighted: bool) -> None:
        """Two-leaf partition fixed after one clean split at x0 = 0 (quiet left
        vs noisy right): hand-compute each leaf's weighted mean and reliability
        SD and exact normalized conformal quantile across BOTH leaves combined."""
        rng = np.random.default_rng(6963 if weighted else 6962)
        # Warm-up 40 rows force a single split at x0 = 0, then max_depth = 1
        # freezes the 2-leaf partition forever; stream 120 more rows so the
        # 25-row conformal window holds only post-split scores from the fixed
        # 2-leaf partition.
        n_warm, n_post, win = 40, 120, 25
        n = n_warm + n_post
        side = np.arange(n) % 2  # 0 = left (quiet), 1 = right (noisy)
        x0 = np.where(side == 1, 1.0, -1.0)
        y = np.where(side == 1, 8.0, -8.0) + np.where(side == 1, 2.0, 0.2) * rng.normal(size=n)
        w = rng.uniform(0.4, 2.2, size=n) if weighted else np.ones(n)
        df = pl.DataFrame({"x0": x0, "y": y, "w": w})

        spec = rp.spec.hoeffding_tree_regressor(
            "m",
            targets=["y"],
            features=["x0"],
            weight="w",
            grace_period=12.0,
            delta=0.05,
            min_child_weight=3.0,
            max_depth=1,
            leaf_prediction="mean",
            leaf_interval=[0.5, 0.9],
            leaf_interval_kind="conformal",
            leaf_conformal_window_rows=win,
        )
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
        pred = out["pred_y"].to_numpy()
        lo50, hi50 = out["leaf_lo_c0.5_y"].to_numpy(), out["leaf_hi_c0.5_y"].to_numpy()
        lo90, hi90 = out["leaf_lo_c0.9_y"].to_numpy(), out["leaf_hi_c0.9_y"].to_numpy()

        # Verify the tree has split by row n_warm: left predicts near -8, right near +8.
        assert pred[n_warm] < -5.0 and pred[n_warm + 1] > 5.0

        # From row 0, because x0 takes only -1.0 and +1.0, each side's inherited
        # split stats equal the exact cumulative stats of that side from row 0!
        side_y: list[list[float]] = [[], []]
        side_w: list[list[float]] = [[], []]
        cal: deque[tuple[float, float]] = deque(maxlen=win)

        for i in range(n):
            s = int(side[i])
            if i >= n_warm:
                want_pred = float(np.average(side_y[s], weights=side_w[s]))
                want_scale = _hand_reliability_sd(side_y[s], side_w[s])
                assert abs(pred[i] - want_pred) < 1e-12, i
                # Once win post-split rows have filled the ring, every entry in
                # `cal` came strictly from the fixed 2-leaf partition.
                if i >= n_warm + win:
                    for cov, lo_arr, hi_arr in ((0.5, lo50, hi50), (0.9, lo90, hi90)):
                        q = _hand_lei2018_quantile(list(cal), cov)
                        want_lo = want_pred - q * want_scale
                        want_hi = want_pred + q * want_scale
                        assert abs(lo_arr[i] - want_lo) < 1e-12, (i, cov, lo_arr[i], want_lo)
                        assert abs(hi_arr[i] - want_hi) < 1e-12, (i, cov, hi_arr[i], want_hi)
                cal.append((abs(float(y[i]) - want_pred) / want_scale, float(w[i])))
            side_y[s].append(float(y[i]))
            side_w[s].append(float(w[i]))


class TestTwoNoiseLevelStreamOracle:
    """Two-noise-level heteroscedastic stream from
    ``docs/models/forecasting-and-trees.md``: quiet side (sigma = 0.05) vs
    noisy side (sigma = 0.50)."""

    @staticmethod
    def _two_noise_frame(seed: int = 21, n: int = 6_000) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        x0, x1 = rng.uniform(-1.0, 1.0, (2, n))
        noise = np.where(x0 > 0, 0.5, 0.05) * rng.standard_normal(n)
        y = np.where(x0 > 0, 2.0 - 3.0 * x1, -1.0 + 2.0 * x1) + noise
        return pl.DataFrame({"x0": x0, "x1": x1, "y": y})

    @pytest.mark.parametrize("mode", ["mean", "adaptive"])
    def test_local_conformal_covers_both_sides_where_global_undercovers_noisy(
        self, mode: str
    ) -> None:
        # 1. Exact seed-21 stream from docs/models/forecasting-and-trees.md.
        df21 = self._two_noise_frame(seed=21, n=6_000)
        spec = rp.spec.hoeffding_tree_regressor(
            "tree",
            targets=["y"],
            features=["x0", "x1"],
            leaf_prediction=mode,  # type: ignore[arg-type]
            leaf_interval=0.9,
            leaf_interval_kind="conformal",
            conformal=0.9,
        )
        out21 = rp.ModelBank([spec]).fit_predict(df21).unnest("tree").tail(2_000)
        left21 = out21.filter(pl.col("x0") <= 0.0)
        right21 = out21.filter(pl.col("x0") > 0.0)
        g21_l = left21.select(pl.col("y").is_between("lo_y", "hi_y").mean()).item()
        g21_r = right21.select(pl.col("y").is_between("lo_y", "hi_y").mean()).item()
        l21_all = out21.select(pl.col("y").is_between("leaf_lo_y", "leaf_hi_y").mean()).item()
        l21_r = right21.select(pl.col("y").is_between("leaf_lo_y", "leaf_hi_y").mean()).item()
        l21_lw = (left21["leaf_hi_y"] - left21["leaf_lo_y"]).mean()
        l21_rw = (right21["leaf_hi_y"] - right21["leaf_lo_y"]).mean()
        g21_lw = (left21["hi_y"] - left21["lo_y"]).mean()
        assert g21_l > 0.98 and g21_r < 0.81, (mode, g21_l, g21_r)
        assert 0.88 <= l21_all <= 0.92, (mode, l21_all)
        assert l21_r > g21_r + 0.04, (mode, l21_r, g21_r)
        assert l21_lw < 0.65 * g21_lw and l21_rw > 1.7 * l21_lw, (mode, l21_lw, l21_rw, g21_lw)

        # 2. Multi-seed oracle (10 seeds): global conformal over-covers quiet
        #    side (> 0.98) and under-covers noisy side (< 0.82), while locally
        #    scaled normalized conformal achieves near-nominal coverage on BOTH
        #    sides with locally scaled widths.
        gl, gr, ll, lr, lwl, lwr, gwl = [], [], [], [], [], [], []
        for seed in range(10):
            df = self._two_noise_frame(seed=seed, n=6_000)
            out = rp.ModelBank([spec]).fit_predict(df).unnest("tree").tail(2_000)
            left = out.filter(pl.col("x0") <= 0.0)
            right = out.filter(pl.col("x0") > 0.0)
            gl.append(left.select(pl.col("y").is_between("lo_y", "hi_y").mean()).item())
            gr.append(right.select(pl.col("y").is_between("lo_y", "hi_y").mean()).item())
            ll.append(left.select(pl.col("y").is_between("leaf_lo_y", "leaf_hi_y").mean()).item())
            lr.append(right.select(pl.col("y").is_between("leaf_lo_y", "leaf_hi_y").mean()).item())
            lwl.append(float((left["leaf_hi_y"] - left["leaf_lo_y"]).mean()))
            lwr.append(float((right["leaf_hi_y"] - right["leaf_lo_y"]).mean()))
            gwl.append(float((left["hi_y"] - left["lo_y"]).mean()))

        assert np.mean(gl) > 0.98 and np.mean(gr) < 0.82, (mode, np.mean(gl), np.mean(gr))
        assert 0.87 <= np.mean(ll) <= 0.93 and 0.87 <= np.median(ll) <= 0.93, (mode, ll)
        assert 0.87 <= np.mean(lr) <= 0.93 and 0.87 <= np.median(lr) <= 0.93, (mode, lr)
        assert np.mean(lwl) < 0.5 * np.mean(gwl), (mode, np.mean(lwl), np.mean(gwl))
        assert np.mean(lwr) > 2.5 * np.mean(lwl), (mode, np.mean(lwl), np.mean(lwr))


class TestLocalConformalEdgeCasesAndContracts:
    """Chunk invariance, save/load, zero weights, weight-scale invariance,
    degenerate zero-spread leaves, byte-cap enforcement, and refusals."""

    def _spec(self, **kw: Any) -> dict[str, Any]:
        return rp.spec.hoeffding_tree_regressor(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            weight="w",
            grace_period=30.0,
            delta=1e-2,
            max_slots=16,
            **kw,
        )

    def test_defaults_unchanged_and_fields_match_leaf_interval_grammar(self) -> None:
        base = self._spec(leaf_interval=0.9)
        assert "leaf_interval_kind" not in base["model"]
        assert "leaf_conformal_window_rows" not in base["model"]
        explicit_q = self._spec(leaf_interval=0.9, leaf_interval_kind="quantile")
        assert base == explicit_q

        conf_single = self._spec(leaf_interval=0.9, leaf_interval_kind="conformal")
        assert conf_single["model"]["leaf_interval_kind"] == "conformal"
        assert "leaf_conformal_window_rows" not in conf_single["model"]
        assert [f for f in rp.spec.output_fields(conf_single) if f.startswith("leaf_")] == [
            "leaf_lo_y",
            "leaf_hi_y",
        ]

        conf_multi = self._spec(
            leaf_interval=[0.5, 0.9],
            leaf_interval_kind="conformal",
            leaf_conformal_window_rows=64,
        )
        assert [f for f in rp.spec.output_fields(conf_multi) if f.startswith("leaf_")] == [
            "leaf_lo_c0.5_y",
            "leaf_hi_c0.5_y",
            "leaf_lo_c0.9_y",
            "leaf_hi_c0.9_y",
        ]
        idx = rp.spec.output_index(conf_multi)
        rows = idx.filter(pl.col("kind").is_in(["leaf_lo", "leaf_hi"]))
        assert rows["coverage"].to_list() == [0.5, 0.5, 0.9, 0.9]

    @pytest.mark.parametrize("leaf_prediction", ["mean", "adaptive"])
    def test_chunks_save_load_and_zero_weights(self, leaf_prediction: str, tmp_path: Any) -> None:
        rng = np.random.default_rng(6969)
        n = 500
        x0, x1 = rng.uniform(-1.0, 1.0, (2, n))
        y = np.where(x0 > 0, 3.0 - x1, -3.0 + x1) + np.where(x0 > 0, 0.8, 0.1) * rng.normal(size=n)
        w = rng.uniform(0.2, 2.0, size=n)
        df = pl.DataFrame({"x0": x0, "x1": x1, "y": y, "w": w})

        spec = self._spec(
            leaf_prediction=leaf_prediction,
            leaf_interval=[0.5, 0.9],
            leaf_interval_kind="conformal",
            leaf_conformal_window_rows=64,
        )
        whole = rp.ModelBank([spec]).fit_predict(df)["m"]
        unnest = whole.struct.unnest()
        both90 = unnest.select("leaf_lo_c0.9_y", "leaf_hi_c0.9_y").drop_nulls()
        assert both90.height > 450
        assert (both90["leaf_lo_c0.9_y"] <= both90["leaf_hi_c0.9_y"]).all()
        # Non-crossing nesting on every row where both levels are emitted.
        nested = unnest.select(
            "leaf_lo_c0.5_y", "leaf_hi_c0.5_y", "leaf_lo_c0.9_y", "leaf_hi_c0.9_y"
        ).drop_nulls()
        assert (nested["leaf_lo_c0.9_y"] <= nested["leaf_lo_c0.5_y"]).all()
        assert (nested["leaf_hi_c0.5_y"] <= nested["leaf_hi_c0.9_y"]).all()

        # Chunk invariance.
        bank = rp.ModelBank([spec])
        chunked = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, n, 37)])
        assert whole.equals(chunked, null_equal=True)

        # Save / load round-trip bit-identity.
        bank = rp.ModelBank([spec])
        p1 = bank.fit_predict(df.slice(0, 241))["m"]
        bank.save(tmp_path / "lc.state")
        p2 = rp.ModelBank.load(tmp_path / "lc.state").fit_predict(df.slice(241))["m"]
        assert whole.equals(pl.concat([p1, p2]), null_equal=True)

        # Zero-weight rows leave subsequent rows bit-identical.
        rows = []
        for i in range(250):
            rows.append(df.row(i, named=True))
            if i % 13 == 4:
                rows.append({"x0": 1e5, "x1": -1e5, "y": 1e8, "w": 0.0})
        a = rp.ModelBank([spec]).fit_predict(df.head(250))["m"]
        b = rp.ModelBank([spec]).fit_predict(pl.DataFrame(rows)).filter(pl.col("w") > 0.0)["m"]
        assert a.equals(b, null_equal=True)

    def test_constant_target_withholds_cleanly_and_mean_leaf_is_weight_scale_invariant(
        self,
    ) -> None:
        # Constant target -> zero leaf variance -> bounds stay null cleanly.
        const_df = pl.DataFrame(
            {"x0": [1.0] * 30, "x1": [0.0] * 30, "y": [4.0] * 30, "w": [1.0] * 30}
        )
        spec = self._spec(
            leaf_prediction="mean",
            leaf_interval=0.9,
            leaf_interval_kind="conformal",
            leaf_conformal_window_rows=32,
        )
        out = rp.ModelBank([spec]).fit_predict(const_df)["m"].struct.unnest()
        assert out["leaf_lo_y"].null_count() == 30
        assert out["leaf_hi_y"].null_count() == 30

        # Weight-scale invariance on mean leaf (w vs 64 * w bit-identical).
        rng = np.random.default_rng(77)
        n = 300
        x0, x1 = rng.uniform(-1.0, 1.0, (2, n))
        y = np.where(x0 > 0, 2.0, -2.0) + 0.5 * rng.normal(size=n)
        w = rng.uniform(0.3, 1.8, size=n)
        a = (
            rp.ModelBank([spec])
            .fit_predict(pl.DataFrame({"x0": x0, "x1": x1, "y": y, "w": w}))["m"]
            .struct.unnest()
            .drop("weight_sum")
        )
        b = (
            rp.ModelBank([spec])
            .fit_predict(pl.DataFrame({"x0": x0, "x1": x1, "y": y, "w": 64.0 * w}))["m"]
            .struct.unnest()
            .drop("weight_sum")
        )
        assert a.equals(b, null_equal=True)

    def test_cap_accounts_for_conformal_window_and_refuses_bad_configs(self) -> None:
        # Exact minimum bytes for 1 root leaf (k=2, max_slots=16, adaptive radius)
        # plus the 64-entry conformal ring (48 + 16*64).
        need = 40 + 51 + 2 * (11 + 48 * 16) + (48 + 16 * 64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ReadinessWarning)
            self._spec(
                leaf_prediction="mean",
                leaf_interval=0.9,
                leaf_interval_kind="conformal",
                leaf_conformal_window_rows=64,
                max_state_bytes=need,
            )
            with pytest.raises(ValueError, match="max_state_bytes"):
                self._spec(
                    leaf_prediction="mean",
                    leaf_interval=0.9,
                    leaf_interval_kind="conformal",
                    leaf_conformal_window_rows=64,
                    max_state_bytes=need - 1,
                )

        bad_cases: list[tuple[dict[str, Any], str]] = [
            (
                dict(leaf_interval=0.9, leaf_interval_kind="bogus"),
                'leaf_interval_kind must be "quantile" or "conformal"',
            ),
            (dict(leaf_interval_kind="conformal"), "leaf_interval is not set"),
            (dict(leaf_conformal_window_rows=32), "leaf_interval is not set"),
            (
                dict(leaf_interval=0.9, leaf_conformal_window_rows=32),
                'applies only when leaf_interval_kind is "conformal"',
            ),
            (
                dict(leaf_interval=0.9, leaf_interval_kind="conformal", leaf_max_bins=64),
                'apply only when leaf_interval_kind is "quantile"',
            ),
            (
                dict(
                    leaf_interval=0.9,
                    leaf_interval_kind="conformal",
                    leaf_relative_accuracy=0.02,
                ),
                'apply only when leaf_interval_kind is "quantile"',
            ),
            (
                dict(
                    leaf_interval=0.9, leaf_interval_kind="conformal", leaf_conformal_window_rows=0
                ),
                "leaf_conformal_window_rows must be at least 1",
            ),
            (
                dict(
                    leaf_interval=0.9,
                    leaf_interval_kind="conformal",
                    leaf_conformal_window_rows=-5,
                ),
                "leaf_conformal_window_rows",
            ),
            (
                dict(
                    leaf_interval=0.9, leaf_interval_kind="conformal", leaf_conformal_window_rows=8
                ),
                "too short to identify coverage 0.9",
            ),
        ]
        for kw, msg in bad_cases:
            with pytest.raises(ValueError, match=re.escape(msg)):
                self._spec(**kw)
