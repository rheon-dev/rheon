"""Streaming Half-Space Trees anomaly detector (`rp.spec.half_space_trees`).

What is held, and why:

- **Exact scoring formula against ``river.anomaly.HalfSpaceTrees``** (Tan, Ting
  and Liu 2011): both share the padded mass-profile tree algorithm (0.15
  padding, tumbling mass pivot every ``window_rows`` learned rows,
  ``0.1 * ref_mass`` stop threshold, and ``1 - sum / max_score``). Rheon uses
  Philox4x64-10 rather than Python's Mersenne Twister, so individual trees
  differ while the forest anomaly ranking and ROC-AUC agree closely across
  seeds; additionally, a direct single-feature and multi-feature check verifies
  the exact score bounds, tumbling window pivot, and weight-scale invariance.
- **First tumbling window withholding**: rows ``0..window_rows`` emit ``null``
  with ``withheld_reason == "below_warm_rows"``, and row ``window_rows`` onward
  emits finite scores in ``[0, 1]``.
- **Streaming & Philox guarantees**: ``predict == step`` to the bit,
  weight-scale invariance under arbitrary positive scaling, zero-weight rows do
  not advance the tumbling window counter and leave state byte-identical,
  chunk and save/restore invariance (trees rebuilt from seed), and distinct
  trees across seeds, groups and spec names.
- **Refusals**: ``targets=``, ``half_life``/``lam``, invalid ``limits``,
  out-of-range ``height``/``n_trees``/``window_rows``, ``max_state_bytes``,
  ``coef_every``, and residual diagnostics.
- **Fifty-seed oracle grid** (``half_space_trees.river``) held against
  ``river.anomaly.HalfSpaceTrees``.
"""

from __future__ import annotations

import io
import random
import re
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from river.anomaly import HalfSpaceTrees as RiverHST

import ledger
import rheon
from rheon import polars as rp

TIER = "mixed"


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact Mann-Whitney ROC-AUC with mid-rank tie handling."""
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=float)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    assert n_pos > 0 and n_neg > 0
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j + 1)
        i = j
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _anomaly_frame(
    n: int,
    seed: int,
    *,
    k: int = 3,
    window_rows: int = 100,
    anomaly_rate: float = 0.05,
    scale: tuple[float, float] = (0.0, 1.0),
) -> tuple[pl.DataFrame, np.ndarray]:
    """Normal cluster near the center of ``scale`` with planted corner anomalies
    after the first tumbling window."""
    rng = np.random.default_rng(507_100 + seed)
    lo, hi = scale
    span = hi - lo
    center = lo + 0.5 * span
    X = np.clip(
        center + 0.06 * span * rng.standard_normal((n, k)), lo + 0.01 * span, hi - 0.01 * span
    )
    is_anom = np.zeros(n, dtype=bool)
    n_anom = max(1, int((n - window_rows) * anomaly_rate))
    anom_idx = rng.choice(np.arange(window_rows, n), size=n_anom, replace=False)
    is_anom[anom_idx] = True
    corners = rng.choice([lo + 0.03 * span, hi - 0.03 * span], size=(n_anom, k))
    X[anom_idx] = corners + rng.uniform(-0.01 * span, 0.01 * span, size=(n_anom, k))
    df = pl.DataFrame(
        {
            "t": np.arange(1, n + 1, dtype=float),
            **{f"x{j}": X[:, j] for j in range(k)},
        }
    )
    return df, is_anom


def _river_scores(
    df: pl.DataFrame,
    *,
    features: list[str],
    n_trees: int,
    height: int,
    window_rows: int,
    limits: dict[str, tuple[float, float]] | None,
    seed: int,
) -> np.ndarray:
    hst = RiverHST(
        n_trees=n_trees,
        height=height,
        window_size=window_rows,
        limits=limits,
        seed=seed,
    )
    cols = {f: df[f].to_list() for f in features}
    scores = np.empty(len(df), dtype=float)
    for i in range(len(df)):
        row = {f: cols[f][i] for f in features}
        scores[i] = float(hst.score_one(row))
        hst.learn_one(row)
    return scores


class TestBehaviorAndInvariants:
    def test_first_window_withheld_then_scores_in_unit_interval(self) -> None:
        w = 40
        df, is_anom = _anomaly_frame(200, seed=1, window_rows=w)
        spec = rp.spec.half_space_trees(
            "h",
            features=["x0", "x1", "x2"],
            n_trees=15,
            height=6,
            window_rows=w,
            seed=7,
        )
        out = rp.ModelBank([spec]).fit_predict(df).unnest("h")
        assert out["score"].slice(0, w).null_count() == w
        assert all(r == "below_warm_rows" for r in out["withheld_reason"].slice(0, w).to_list())
        tail = out["score"].slice(w, len(df) - w)
        assert tail.null_count() == 0
        assert all(r is None for r in out["withheld_reason"].slice(w, len(df) - w).to_list())
        arr = tail.to_numpy()
        assert np.all((arr >= 0.0) & (arr <= 1.0))
        auc = _roc_auc(is_anom[w:], arr)
        assert auc >= 0.98, auc

    def test_limits_partial_and_custom_scale(self) -> None:
        w = 50
        df, is_anom = _anomaly_frame(220, seed=2, k=2, window_rows=w, scale=(-100.0, 100.0))
        # Put x1 back on [0, 1] to verify partial limits defaults unspecified features to (0, 1).
        df = df.with_columns(((pl.col("x1") + 100.0) / 200.0).alias("x1"))
        spec = rp.spec.half_space_trees(
            "h",
            features=["x0", "x1"],
            n_trees=20,
            height=6,
            window_rows=w,
            limits={"x0": (-100.0, 100.0)},
            seed=3,
        )
        out = rp.ModelBank([spec]).fit_predict(df).unnest("h")
        auc = _roc_auc(is_anom[w:], out["score"].slice(w, len(df) - w).to_numpy())
        assert auc >= 0.98, auc

    def test_weight_scale_invariance(self) -> None:
        w = 30
        df, _ = _anomaly_frame(120, seed=3, window_rows=w)
        rng = np.random.default_rng(507_2)
        wt = rng.uniform(0.2, 2.5, size=len(df))
        s1 = rp.spec.half_space_trees(
            "h",
            features=["x0", "x1", "x2"],
            weight="w",
            n_trees=10,
            height=5,
            window_rows=w,
            seed=5,
        )
        o1 = rp.ModelBank([s1]).fit_predict(df.with_columns(pl.Series("w", wt))).unnest("h")
        o2 = rp.ModelBank([s1]).fit_predict(df.with_columns(pl.Series("w", wt * 100.0))).unnest("h")
        a1 = o1["score"].slice(w, len(df) - w).to_numpy()
        a2 = o2["score"].slice(w, len(df) - w).to_numpy()
        assert np.max(np.abs(a1 - a2)) <= 1e-14

    def test_predict_matches_step_and_zero_weight_leaves_state_identical(self) -> None:
        w = 25
        df, _ = _anomaly_frame(90, seed=4, window_rows=w)
        spec = rp.spec.half_space_trees(
            "h",
            features=["x0", "x1", "x2"],
            weight="w",
            n_trees=8,
            height=5,
            window_rows=w,
            seed=19,
        )
        bank = rp.ModelBank([spec])
        bank.fit_predict(df.slice(0, 1).with_columns(pl.lit(1.0).alias("w")))
        for i in range(1, 60):
            row = df.slice(i, 1).with_columns(pl.lit(1.0).alias("w"))
            p = bank.predict(row).unnest("h")["score"][0]
            s = bank.fit_predict(row).unnest("h")["score"][0]
            assert p == s
        buf = io.BytesIO()
        bank.save(buf)
        saved = buf.getvalue()
        zeros = df.slice(60, 10).with_columns(pl.lit(0.0).alias("w"))
        out_z = bank.fit_predict(zeros).unnest("h")
        pred_z = bank.predict(zeros).unnest("h")
        assert np.array_equal(out_z["score"].to_numpy(), pred_z["score"].to_numpy())
        assert np.array_equal(out_z["weight_sum"].to_numpy(), pred_z["weight_sum"].to_numpy())
        # Subsequent rows match a bank restored before the zero-weight rows bit-for-bit.
        tail = df.slice(70, 20).with_columns(pl.lit(1.0).alias("w"))
        restored = rp.ModelBank.load(io.BytesIO(saved))
        t1 = bank.fit_predict(tail).unnest("h")
        t2 = restored.fit_predict(tail).unnest("h")
        assert np.array_equal(t1["score"].to_numpy(), t2["score"].to_numpy())
        assert np.array_equal(t1["weight_sum"].to_numpy(), t2["weight_sum"].to_numpy())

    def test_chunk_and_save_restore_invariance(self) -> None:
        """Trees are rebuilt deterministically from seed on restore."""
        w = 30
        df, _ = _anomaly_frame(110, seed=5, window_rows=w)
        spec = rp.spec.half_space_trees(
            "h",
            features=["x0", "x1", "x2"],
            n_trees=12,
            height=6,
            window_rows=w,
            seed=42,
        )
        one = rp.ModelBank([spec]).fit_predict(df).unnest("h")["score"].to_list()
        bank = rp.ModelBank([spec])
        parts = []
        for start in range(0, len(df), 13):
            parts.append(bank.fit_predict(df.slice(start, 13)).unnest("h"))
            if start in (26, 52):
                buf = io.BytesIO()
                bank.save(buf)
                buf.seek(0)
                bank = rp.ModelBank.load(buf)
        many = pl.concat(parts)["score"].to_list()
        assert one == many

    def test_philox_stream_isolates_seed_group_and_spec_name(self) -> None:
        w = 25
        df, _ = _anomaly_frame(70, seed=6, window_rows=w)
        base = dict(features=["x0", "x1", "x2"], n_trees=10, height=5, window_rows=w)
        o0 = (
            rp.ModelBank([rp.spec.half_space_trees("h0", seed=0, **base)])
            .fit_predict(df)
            .unnest("h0")["score"]
            .slice(w, len(df) - w)
            .to_numpy()
        )
        o1 = (
            rp.ModelBank([rp.spec.half_space_trees("h0", seed=1, **base)])
            .fit_predict(df)
            .unnest("h0")["score"]
            .slice(w, len(df) - w)
            .to_numpy()
        )
        on = (
            rp.ModelBank([rp.spec.half_space_trees("h_other", seed=0, **base)])
            .fit_predict(df)
            .unnest("h_other")["score"]
            .slice(w, len(df) - w)
            .to_numpy()
        )
        assert not np.allclose(o0, o1)
        assert not np.allclose(o0, on)

        df_g = pl.concat(
            [df.with_columns(pl.lit("g1").alias("g")), df.with_columns(pl.lit("g2").alias("g"))]
        )
        og = (
            rp.ModelBank([rp.spec.half_space_trees("hg", group="g", seed=0, **base)])
            .fit_predict(df_g)
            .unnest("hg")
        )
        g1 = og.filter(pl.col("g") == "g1")["score"].slice(w, len(df) - w).to_numpy()
        g2 = og.filter(pl.col("g") == "g2")["score"].slice(w, len(df) - w).to_numpy()
        assert not np.allclose(g1, g2)

    def test_refusals(self) -> None:
        with pytest.raises(TypeError, match="targets"):
            rp.spec.half_space_trees("h", targets=["y"], features=["x0"])  # type: ignore[call-arg]
        with pytest.raises(ValueError, match="half_life"):
            rp.spec.half_space_trees("h", features=["x0"], half_life=10.0)
        with pytest.raises(ValueError, match="n_trees"):
            rp.ModelBank([rp.spec.half_space_trees("h", features=["x0"], n_trees=0)])
        with pytest.raises(ValueError, match="height"):
            rp.ModelBank([rp.spec.half_space_trees("h", features=["x0"], height=0)])
        with pytest.raises(ValueError, match="height"):
            rp.ModelBank([rp.spec.half_space_trees("h", features=["x0"], height=17)])
        with pytest.raises(ValueError, match="window_rows"):
            rp.ModelBank([rp.spec.half_space_trees("h", features=["x0"], window_rows=0)])
        with pytest.raises(ValueError, match="limits"):
            rp.ModelBank(
                [rp.spec.half_space_trees("h", features=["x0"], limits={"unknown": (0.0, 1.0)})]
            )
        with pytest.raises(ValueError, match="limits"):
            rp.ModelBank(
                [rp.spec.half_space_trees("h", features=["x0"], limits={"x0": (1.0, 1.0)})]
            )
        with pytest.raises(ValueError, match="limits"):
            rp.ModelBank(
                [rp.spec.half_space_trees("h", features=["x0"], limits={"x0": (2.0, 1.0)})]
            )
        with pytest.raises(ValueError, match="max_state_bytes"):
            rp.ModelBank(
                [
                    rp.spec.half_space_trees(
                        "h", features=["x0"], n_trees=10, height=8, max_state_bytes=128
                    )
                ]
            )
        with pytest.raises(ValueError, match="coef_every"):
            rp.ModelBank([rp.spec.half_space_trees("h", features=["x0"], coef_every=1)])
        with pytest.raises(ValueError, match="emit_sigma"):
            rp.ModelBank([rp.spec.half_space_trees("h", features=["x0"], emit_sigma=True)])


class TestLearnedLimitsAndWarnings:
    """Learned default limits, scale equivariance, edge cases, and explicit-limits
    out-of-range warnings (review 2026-12-11, TREE-08 and RUN-09)."""

    @pytest.mark.parametrize("k", [1, 2, 4])
    def test_zscored_gaussian_outliers_score_above_inliers_at_default_limits(self, k: int) -> None:
        rng = np.random.default_rng(1211 + k)
        n, w = 2000, 250
        X = rng.standard_normal((n, k))
        is_anom = np.zeros(n, dtype=bool)
        anom_idx = rng.choice(np.arange(w, n), size=int((n - w) * 0.01), replace=False)
        is_anom[anom_idx] = True
        X[anom_idx] = -6.0
        df = pl.DataFrame({f"x{j}": X[:, j] for j in range(k)})
        spec = rp.spec.half_space_trees(
            "h", features=[f"x{j}" for j in range(k)], window_rows=w, seed=7
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scores = rp.ModelBank([spec]).fit_predict(df).unnest("h")["score"].to_numpy()
        assert not [m for m in caught if issubclass(m.category, rheon.ReadinessWarning)]
        inlier_med = float(np.median(scores[w:][~is_anom[w:]]))
        outlier_med = float(np.median(scores[w:][is_anom[w:]]))
        assert outlier_med > inlier_med, (k, outlier_med, inlier_med)
        assert _roc_auc(is_anom[w:], scores[w:]) >= 0.98

    def test_per_feature_scale_and_shift_equivariance_under_default_limits(self) -> None:
        rng = np.random.default_rng(2026_12)
        n, w = 800, 100
        X = rng.standard_normal((n, 3))
        df_base = pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2]})
        df_scaled = pl.DataFrame(
            {
                "x0": 1e-4 * X[:, 0] - 50.0,
                "x1": 1.0 * X[:, 1] + 0.3,
                "x2": 1e4 * X[:, 2] + 25_000.0,
            }
        )
        spec = rp.spec.half_space_trees("h", features=["x0", "x1", "x2"], window_rows=w, seed=11)
        s_base = rp.ModelBank([spec]).fit_predict(df_base).unnest("h")["score"].slice(w).to_numpy()
        s_scaled = (
            rp.ModelBank([spec]).fit_predict(df_scaled).unnest("h")["score"].slice(w).to_numpy()
        )
        assert np.max(np.abs(s_base - s_scaled)) <= 1e-12

    def test_explicit_limits_preserve_river_parity(self) -> None:
        w = 60
        df, is_anom = _anomaly_frame(300, seed=17, k=3, window_rows=w, scale=(0.0, 1.0))
        explicit = {"x0": (0.0, 1.0), "x1": (0.0, 1.0), "x2": (0.0, 1.0)}
        spec = rp.spec.half_space_trees(
            "h",
            features=["x0", "x1", "x2"],
            n_trees=20,
            height=6,
            window_rows=w,
            limits=explicit,
            seed=17,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rheon_scores = (
                rp.ModelBank([spec]).fit_predict(df).unnest("h")["score"].slice(w).to_numpy()
            )
        assert not [m for m in caught if issubclass(m.category, rheon.ReadinessWarning)]
        river_scores = _river_scores(
            df,
            features=["x0", "x1", "x2"],
            n_trees=20,
            height=6,
            window_rows=w,
            limits=explicit,
            seed=17,
        )[w:]
        assert (
            abs(_roc_auc(is_anom[w:], rheon_scores) - _roc_auc(is_anom[w:], river_scores)) <= 0.01
        )

    def test_explicit_limits_warn_once_when_out_of_range_and_not_in_range(self) -> None:
        rng = np.random.default_rng(702)
        n, w = 200, 50
        df_z = pl.DataFrame({"x0": rng.standard_normal(n), "x1": rng.standard_normal(n)})
        df_u = pl.DataFrame({"x0": rng.uniform(0.0, 1.0, n), "x1": rng.uniform(0.0, 1.0, n)})
        spec_exp = rp.spec.half_space_trees(
            "h",
            features=["x0", "x1"],
            window_rows=w,
            limits={"x0": (0.0, 1.0), "x1": (0.0, 1.0)},
            seed=3,
        )
        # Out-of-range z-scored stream emits exactly one ReadinessWarning across chunks + save/load.
        bank = rp.ModelBank([spec_exp])
        with warnings.catch_warnings(record=True) as w1:
            warnings.simplefilter("always")
            bank.fit_predict(df_z.slice(0, 25))
        assert not [m for m in w1 if issubclass(m.category, rheon.ReadinessWarning)]
        buf = io.BytesIO()
        bank.save(buf)
        buf.seek(0)
        bank = rp.ModelBank.load(buf)
        with warnings.catch_warnings(record=True) as w2:
            warnings.simplefilter("always")
            bank.fit_predict(df_z.slice(25, 50))
        readiness = [m for m in w2 if issubclass(m.category, rheon.ReadinessWarning)]
        assert len(readiness) == 1, readiness
        msg = str(readiness[0].message)
        assert "limits" in msg and "x0" in msg, msg
        # No repeat warning on later windows.
        with warnings.catch_warnings(record=True) as w3:
            warnings.simplefilter("always")
            bank.fit_predict(df_z.slice(75))
        assert not [m for m in w3 if issubclass(m.category, rheon.ReadinessWarning)]

        # In-range [0, 1] stream emits zero warnings.
        with warnings.catch_warnings(record=True) as w_in:
            warnings.simplefilter("always")
            rp.ModelBank([spec_exp]).fit_predict(df_u)
        assert not [m for m in w_in if issubclass(m.category, rheon.ReadinessWarning)]

        # Partial limits: warns on out-of-range explicit x0 while learning x1.
        spec_partial = rp.spec.half_space_trees(
            "h", features=["x0", "x1"], window_rows=w, limits={"x0": (0.0, 1.0)}, seed=3
        )
        with warnings.catch_warnings(record=True) as w_part:
            warnings.simplefilter("always")
            rp.ModelBank([spec_partial]).fit_predict(df_z)
        part_warns = [m for m in w_part if issubclass(m.category, rheon.ReadinessWarning)]
        assert len(part_warns) == 1 and "x0" in str(part_warns[0].message)

        # Multi-group: only the out-of-range group warns.
        df_g = pl.concat(
            [
                df_z.with_columns(pl.lit("z").alias("g")),
                df_u.with_columns(pl.lit("u").alias("g")),
            ]
        )
        spec_g = rp.spec.half_space_trees(
            "h",
            features=["x0", "x1"],
            group="g",
            window_rows=w,
            limits={"x0": (0.0, 1.0), "x1": (0.0, 1.0)},
            seed=3,
        )
        with warnings.catch_warnings(record=True) as w_grp:
            warnings.simplefilter("always")
            rp.ModelBank([spec_g]).fit_predict(df_g)
        grp_warns = [m for m in w_grp if issubclass(m.category, rheon.ReadinessWarning)]
        assert len(grp_warns) == 1
        assert '"z"' in str(grp_warns[0].message) and '"u"' not in str(grp_warns[0].message)

    def test_constant_feature_leading_zero_weights_and_chunk_restore_across_window_1(self) -> None:
        # Constant feature across first window: finite scores and departure stands out.
        for c, spike in [(0.0, 1.0), (0.5, 0.99), (1e4, 2e4)]:
            df_c = pl.DataFrame({"x0": [c] * 30 + [spike]})
            spec_c = rp.spec.half_space_trees(
                "h", features=["x0"], n_trees=5, height=4, window_rows=20, seed=7
            )
            sc = rp.ModelBank([spec_c]).fit_predict(df_c).unnest("h")["score"].to_list()
            assert sc[0] is None and sc[-1] is not None and sc[-2] is not None
            assert sc[-1] > sc[-2], (c, sc[-1], sc[-2])

        # Leading zero-weight rows with extreme values leave learned limits untouched.
        rng = np.random.default_rng(909)
        n, w = 100, 25
        base_df = pl.DataFrame(
            {
                "x0": rng.standard_normal(n) * 50.0 + 100.0,
                "x1": rng.standard_normal(n) * 0.01 - 2.0,
                "w": np.ones(n),
            }
        )
        lead_zeros = pl.DataFrame({"x0": [-1e9, 1e9, 0.0], "x1": [1e9, -1e9, 0.0], "w": [0.0] * 3})
        df_with_zeros = pl.concat([lead_zeros, base_df])
        spec = rp.spec.half_space_trees(
            "h", features=["x0", "x1"], weight="w", n_trees=8, height=5, window_rows=w, seed=5
        )
        plain = rp.ModelBank([spec]).fit_predict(base_df).unnest("h")["score"].to_list()
        with_z = rp.ModelBank([spec]).fit_predict(df_with_zeros).unnest("h")["score"].to_list()
        assert with_z[:3] == [None, None, None]
        assert with_z[3:] == plain

        # Chunking and save/load right inside Window 1 and across the boundary match whole frame.
        bank = rp.ModelBank([spec])
        parts = []
        for start in range(0, len(df_with_zeros), 9):
            parts.append(bank.fit_predict(df_with_zeros.slice(start, 9)).unnest("h"))
            if start in (9, 18, 27):
                buf = io.BytesIO()
                bank.save(buf)
                buf.seek(0)
                bank = rp.ModelBank.load(buf)
        assert pl.concat(parts)["score"].to_list() == with_z


# --- fifty-seed oracle grid (oracles.toml: half_space_trees.river) ----------

GRID_SEEDS = range(50)
GRID_ROWS = 300
GRID_WINDOW = 60


def _grid_outputs(seed: int) -> tuple[pl.DataFrame, np.ndarray, pl.Series]:
    df, is_anom = _anomaly_frame(GRID_ROWS, 200 + seed, k=3, window_rows=GRID_WINDOW)
    spec = rp.spec.half_space_trees(
        "h",
        features=["x0", "x1", "x2"],
        n_trees=20,
        height=6,
        window_rows=GRID_WINDOW,
        seed=seed,
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("h")["score"]
    return df, is_anom, out


ledger.guard(
    "river",
    lambda: [_grid_outputs(seed)[2] for seed in GRID_SEEDS],
    oracles=["river"],
)


class TestFiftySeeds:
    """Fifty seeds against ``river.anomaly.HalfSpaceTrees`` on planted anomalies,
    recorded in ``oracles.toml`` as ``half_space_trees.river.*``."""

    @pytest.mark.oracle_grid(
        reason=(
            "50 seeds holding half_space_trees ROC-AUC and parity against "
            "river.anomaly.HalfSpaceTrees"
        )
    )
    def test_fifty_seeds_against_river(self) -> None:
        rheon_aucs: list[float] = []
        auc_gaps: list[float] = []
        for seed in GRID_SEEDS:
            df, is_anom, out = _grid_outputs(seed)
            rheon_scores = out.slice(GRID_WINDOW, GRID_ROWS - GRID_WINDOW).to_numpy()
            river_scores = _river_scores(
                df,
                features=["x0", "x1", "x2"],
                n_trees=20,
                height=6,
                window_rows=GRID_WINDOW,
                limits=None,
                seed=seed,
            )[GRID_WINDOW:]
            auc_rheon = _roc_auc(is_anom[GRID_WINDOW:], rheon_scores)
            auc_river = _roc_auc(is_anom[GRID_WINDOW:], river_scores)
            rheon_aucs.append(auc_rheon)
            auc_gaps.append(abs(auc_rheon - auc_river))
        ledger.record("river", "roc_auc", rheon_aucs, ideal=1.0)
        ledger.record("river", "auc_gap", auc_gaps, ideal=0.0, floor=0.01)
        assert min(rheon_aucs) >= 0.95, min(rheon_aucs)
        assert max(auc_gaps) <= 0.05, max(auc_gaps)


class _SharedUniforms(random.Random):
    """``random()`` returns ``u_i = ((i * 0x9E3779B97F4A7C15 mod 2**64) >> 11)
    * 2**-53`` from ``i = 1``, the sequence the Rust test
    ``builds_and_scores_as_river_does_on_shared_uniforms`` builds rheon's trees
    from, so river's ``choices`` and ``uniform`` read the same draws."""

    def __init__(self) -> None:
        super().__init__(0)
        self.i = 0

    def random(self) -> float:
        self.i += 1
        return (((self.i * 0x9E3779B97F4A7C15) % 2**64) >> 11) * 2.0**-53


def test_river_on_shared_uniforms_gives_the_rust_tests_constants() -> None:
    """River's trees and scores on the shared uniforms are the constants the
    Rust test holds rheon's construction and scoring to, to the bit: together
    the two say rheon builds and scores as river does on the same draws."""
    src = (Path(__file__).parents[1] / "crates/rheon-core/src/hst.rs").read_text(encoding="utf-8")
    body = src.split("const RIVER_SPLITS")[1]
    splits_src, scores_src = body.split("const RIVER_SCORES")
    want_splits = [
        (int(f), float(t))
        for f, t in re.findall(r"\((\d+), (-?[0-9.e+-]+)\)", splits_src.split("];")[0])
    ]
    want_scores = [
        float(v) for v in re.findall(r"^\s+(-?[0-9.e+-]+),$", scores_src.split("];")[0], re.M)
    ]
    limits = {0: (0.0, 1.0), 1: (-2.0, 3.0), 2: (10.0, 10.5)}
    h = RiverHST(n_trees=3, height=3, window_size=8, limits=limits, seed=0)
    h.rng = _SharedUniforms()
    s = 12345
    scores = []
    for _ in range(40):
        x = {}
        for f, (a, b) in limits.items():
            s = (s * 6364136223846793005 + 1442695040888963407) % 2**64
            x[f] = a + (b - a) * ((s >> 11) * 2.0**-53)
        scores.append(h.score_one(x) if h.trees else 0.0)
        h.learn_one(x)
    got_splits = [
        (n.feature, n.threshold) for t in h.trees for n in t.iter_dfs() if hasattr(n, "feature")
    ]
    assert len(want_splits) == 21 and len(want_scores) == 32
    assert got_splits == want_splits
    assert scores[8:] == want_scores
