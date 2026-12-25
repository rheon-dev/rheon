"""Scale-free default kernel width and condition-based scale freeze for ``krls``.

Tests default ``krls`` (``gamma=None``) across arbitrary feature scales
(``1e-3``, ``1.0``, ``1e3``, and mixed ``[1e-3, 1.0, 1e3]``), condition-based
freeze timing on Gaussian, heavy-tailed, binary, and constant features, the
``scale_precision`` parameter and its refusals, third-party oracle parity with
``sklearn.kernel_ridge.KernelRidge`` on columns standardized by the frozen
scales, chunk invariance and save/load across both sides of the freeze, and
zero-weight invariance.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import polars as pl
import pytest
from sklearn.kernel_ridge import KernelRidge

import rheon
from rheon import polars as rp
from test_krls import _window_sized

TIER = "essential"


def _friedman_scaled(
    n: int,
    scales: tuple[float, ...],
    seed: int = 101,
    *,
    shift: float = 0.0,
) -> pl.DataFrame:
    """Smooth nonlinear target on Gaussian features scaled by ``scales``."""
    rng = np.random.default_rng(seed)
    k = len(scales)
    z = rng.standard_normal((n, k))
    y = (
        np.sin(z[:, 0])
        + 0.5 * z[:, 1 % k] ** 2
        - 0.4 * np.cos(z[:, 0] * z[:, -1])
        + 0.05 * rng.standard_normal(n)
    )
    data: dict[str, Any] = {
        "t": np.arange(n, dtype=float),
        "w": np.ones(n, dtype=float),
        "y": y,
    }
    for j, s in enumerate(scales):
        data[f"x{j}"] = z[:, j] * s + shift
    return pl.DataFrame(data)


def _first_served_row(out: pl.DataFrame) -> int | None:
    preds = out["pred_y"].to_list()
    for i, v in enumerate(preds):
        if v is not None:
            return i
    return None


class TestKrlsScaleInvariance:
    @pytest.mark.parametrize("kernel", ["rbf", "laplacian"])
    def test_atoms_and_tail_rmse_equal_across_scales_and_mixed_units(self, kernel: str) -> None:
        """Default ``krls`` gives matching atom counts and tail RMSE across
        ``1e-3``, ``1.0``, ``1e3``, and mixed ``[1e-3, 1.0, 1e3]`` scales
        instead of collapsing to the target mean."""
        n = 350
        feats = ["x0", "x1", "x2"]
        configs = [
            (1.0, 1.0, 1.0),
            (1e-3, 1e-3, 1e-3),
            (1e3, 1e3, 1e3),
            (1e-3, 1.0, 1e3),
        ]
        results: list[tuple[int, float, int]] = []
        for scales in configs:
            df = _friedman_scaled(n, scales, seed=77)
            spec = rp.spec.krls(
                "k",
                targets=["y"],
                features=feats,
                kernel=kernel,
                ridge=0.05,
                max_atoms=80,
                emit_n_atoms=True,
            )
            out = rp.ModelBank([spec]).fit_predict(df).unnest("k")
            y = df["y"].to_numpy()
            mean_rmse = float(np.sqrt(np.mean((y[-100:] - np.mean(y[:-100])) ** 2)))
            resid = out["resid_y"].tail(100).to_numpy()
            assert np.all(np.isfinite(resid)), (kernel, scales)
            rmse = float(np.sqrt(np.mean(resid**2)))
            n_atoms = int(out["n_atoms"][-1])
            first = _first_served_row(out)
            assert first is not None
            # Must substantially beat predicting the mean at every scale.
            assert rmse < 0.35 * mean_rmse, (kernel, scales, rmse, mean_rmse)
            results.append((n_atoms, rmse, first))

        ref_atoms, ref_rmse, ref_first = results[0]
        for scales, (atoms, rmse, first) in zip(configs[1:], results[1:], strict=True):
            assert first == ref_first, (kernel, scales, first, ref_first)
            assert atoms == ref_atoms, (kernel, scales, atoms, ref_atoms)
            assert rmse == pytest.approx(ref_rmse, rel=1e-9, abs=1e-12), (
                kernel,
                scales,
                rmse,
                ref_rmse,
            )

    def test_shift_invariance_for_rbf(self) -> None:
        df0 = _friedman_scaled(350, (1e-2, 1e2), seed=88, shift=0.0)
        df1 = _friedman_scaled(350, (1e-2, 1e2), seed=88, shift=1e4)
        spec = rp.spec.krls(
            "k",
            targets=["y"],
            features=["x0", "x1"],
            ridge=0.05,
            max_atoms=80,
            emit_n_atoms=True,
        )
        o0 = rp.ModelBank([spec]).fit_predict(df0).unnest("k")
        o1 = rp.ModelBank([spec]).fit_predict(df1).unnest("k")
        y = df0["y"].to_numpy()
        mean_rmse = float(np.sqrt(np.mean((y[-100:] - np.mean(y[:-100])) ** 2)))
        rmse0 = float(np.sqrt(np.mean(o0["resid_y"].tail(100).to_numpy() ** 2)))
        assert rmse0 < 0.35 * mean_rmse, (rmse0, mean_rmse)
        assert _first_served_row(o0) == _first_served_row(o1)
        assert o0["n_atoms"].to_list() == o1["n_atoms"].to_list()
        p0 = o0["pred_y"].drop_nulls().to_numpy()
        p1 = o1["pred_y"].drop_nulls().to_numpy()
        assert np.max(np.abs(p0 - p1)) < 1e-8

    def test_poly_kernel_scale_and_shift_invariance(self) -> None:
        n = 250
        feats = ["x0", "x1"]
        outs = []
        for scales, shift in [((1.0, 1.0), 0.0), ((1e-3, 1e3), 0.0), ((1.0, 1.0), 1e6)]:
            df = _friedman_scaled(n, scales, seed=91, shift=shift)
            spec = rp.spec.krls(
                "k",
                targets=["y"],
                features=feats,
                kernel="poly",
                degree=2,
                coef0=1.0,
                ridge=0.2,
                window_rows=20,
                emit_n_atoms=True,
            )
            outs.append(rp.ModelBank([spec]).fit_predict(df).unnest("k"))
        for idx, out in enumerate(outs[1:], start=1):
            assert _first_served_row(outs[0]) == _first_served_row(out), idx
            assert outs[0]["n_atoms"].to_list() == out["n_atoms"].to_list(), idx
            p0 = outs[0]["pred_y"].drop_nulls().to_numpy()
            pi = out["pred_y"].drop_nulls().to_numpy()
            assert np.max(np.abs(p0 - pi)) < 1e-7, idx


class TestKrlsScaleFreezeCondition:
    def test_gaussian_heavy_tailed_and_precision_freeze_timing(self) -> None:
        """Robust quantile freeze settles promptly on Gaussian and heavy-tailed
        i.i.d. data, and ``scale_precision=0.125`` waits roughly 3x-4x longer
        than ``0.25``."""
        gauss_025: list[int] = []
        gauss_0125: list[int] = []
        heavy_025: list[int] = []
        for seed in range(25):
            rng = np.random.default_rng(300 + seed)
            n = 800
            xg = rng.standard_normal(n)
            # Symmetric two-scale sequence with exact kurtosis 9.00
            # (5% at +/- 3.08, 95% at +/- 0.5 => E[X^2]=0.7118, E[X^4]=4.5590, kappa=9.00).
            xh = np.where((np.arange(n) + seed) % 20 == 0, 3.08, 0.5) * rng.choice([-1.0, 1.0], n)
            yg = np.sin(xg)
            yh = np.sin(xh)

            df_g = pl.DataFrame({"x0": xg, "y": yg})
            df_h = pl.DataFrame({"x0": xh, "y": yh})

            out_g25 = (
                rp.ModelBank(
                    [
                        rp.spec.krls(
                            "k",
                            targets=["y"],
                            features=["x0"],
                            scale_precision=0.25,
                            emit_n_atoms=True,
                        )
                    ]
                )
                .fit_predict(df_g)
                .unnest("k")
            )
            out_g125 = (
                rp.ModelBank(
                    [
                        rp.spec.krls(
                            "k",
                            targets=["y"],
                            features=["x0"],
                            scale_precision=0.125,
                            emit_n_atoms=True,
                        )
                    ]
                )
                .fit_predict(df_g)
                .unnest("k")
            )
            out_h25 = (
                rp.ModelBank(
                    [
                        rp.spec.krls(
                            "k",
                            targets=["y"],
                            features=["x0"],
                            scale_precision=0.25,
                            emit_n_atoms=True,
                        )
                    ]
                )
                .fit_predict(df_h)
                .unnest("k")
            )

            f_g25 = _first_served_row(out_g25)
            f_g125 = _first_served_row(out_g125)
            f_h25 = _first_served_row(out_h25)
            assert f_g25 is not None and f_g125 is not None and f_h25 is not None

            # Every row before freeze admits 0 atoms and withholds `not_identified`.
            assert all(a == 0 for a in out_g25["n_atoms"].to_list()[:f_g25])
            assert all(
                r == "not_identified"
                for r in out_g25["withheld_reason"].cast(pl.String).to_list()[:f_g25]
            )
            assert out_g25["n_atoms"][f_g25] == 1

            gauss_025.append(f_g25)
            gauss_0125.append(f_g125)
            heavy_025.append(f_h25)

        med_g25 = float(np.median(gauss_025))
        med_g125 = float(np.median(gauss_0125))
        med_h25 = float(np.median(heavy_025))
        assert 30 <= med_g25 <= 60, med_g25
        assert 100 <= med_g125 <= 220, med_g125
        assert 2.2 <= med_g125 / med_g25 <= 5.0, (med_g125, med_g25)
        assert 30 <= med_h25 <= 90, med_h25

    def test_constant_and_binary_features_handled_cleanly(self) -> None:
        """An all-constant stream stays ``not_identified``; a constant feature
        beside a varying feature passes through with zero inverse scale and
        does not stall the model; an alternating binary feature freezes cleanly."""
        n = 160
        # All-constant stays withheld forever.
        df_all_const = pl.DataFrame(
            {"x0": np.full(n, 5.0), "x1": np.full(n, -2.0), "y": np.zeros(n)}
        )
        spec = rp.spec.krls("k", targets=["y"], features=["x0", "x1"], emit_n_atoms=True)
        out_ac = rp.ModelBank([spec]).fit_predict(df_all_const).unnest("k")
        assert _first_served_row(out_ac) is None
        assert all(a == 0 for a in out_ac["n_atoms"].to_list())
        assert all(
            r == "not_identified" for r in out_ac["withheld_reason"].cast(pl.String).to_list()
        )

        # Constant feature beside a varying Gaussian feature freezes promptly
        # and predicts accurately instead of holding the model silent.
        rng = np.random.default_rng(77)
        x1 = rng.standard_normal(n)
        y = np.sin(x1) + 0.3 * x1**2
        df_mixed = pl.DataFrame({"x0": np.full(n, 5.0), "x1": x1, "y": y})
        out_m = rp.ModelBank([spec]).fit_predict(df_mixed).unnest("k")
        first_m = _first_served_row(out_m)
        assert first_m is not None and first_m < 90, first_m
        rmse_m = float(np.sqrt(np.mean(out_m["resid_y"].tail(60).to_numpy() ** 2)))
        assert rmse_m < 0.2, rmse_m

        # Clean alternating binary feature {0, 1}: must not freeze at row 2 or divide by zero.
        df_bin = pl.DataFrame(
            {
                "x0": np.array([float(i % 2) for i in range(n)]),
                "y": np.array([float(i % 2) for i in range(n)]),
            }
        )
        out_b = (
            rp.ModelBank([rp.spec.krls("k", targets=["y"], features=["x0"], emit_n_atoms=True)])
            .fit_predict(df_bin)
            .unnest("k")
        )
        first_b = _first_served_row(out_b)
        assert first_b is not None and first_b >= 10, first_b
        assert np.all(np.isfinite(out_b["pred_y"].slice(first_b).to_numpy()))

    def test_persistent_ar1_tail_rmse_matches_explicit_gamma(self) -> None:
        """On strongly persistent AR(1) features (phi=0.95 and 0.995), default
        ``krls`` waits until the stationary spread settles and matches explicit
        ``gamma=0.5`` tail RMSE over 10,000 rows."""
        n = 10_000
        for phi in (0.0, 0.95, 0.995):
            innov = float(np.sqrt(1.0 - phi * phi))
            for seed in (60, 61, 62, 63):
                rng = np.random.default_rng(seed)
                x = np.zeros((n, 2))
                e = rng.standard_normal((n, 2)) * innov
                x[0] = rng.standard_normal(2)
                for i in range(1, n):
                    x[i] = phi * x[i - 1] + e[i]
                y = np.sin(x[:, 0]) + 0.5 * x[:, 1] ** 2 + 0.1 * rng.standard_normal(n)
                df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y})

                s_auto = rp.spec.krls(
                    "k", targets=["y"], features=["x0", "x1"], ridge=0.1, max_atoms=60
                )
                s_pin = rp.spec.krls(
                    "k",
                    targets=["y"],
                    features=["x0", "x1"],
                    gamma=0.5,
                    ridge=0.1,
                    max_atoms=60,
                )
                o_auto = rp.ModelBank([s_auto]).fit_predict(df).unnest("k")
                o_pin = rp.ModelBank([s_pin]).fit_predict(df).unnest("k")

                first = _first_served_row(o_auto)
                assert first is not None and first < n - 1000, (phi, seed, first)
                if phi >= 0.99:
                    assert first >= 400, (phi, seed, first)
                rmse_auto = float(np.sqrt(np.mean(o_auto["resid_y"].tail(1000).to_numpy() ** 2)))
                rmse_pin = float(np.sqrt(np.mean(o_pin["resid_y"].tail(1000).to_numpy() ** 2)))
                assert rmse_auto < 0.20 and rmse_auto <= 1.65 * rmse_pin, (
                    phi,
                    seed,
                    first,
                    rmse_auto,
                    rmse_pin,
                )

    def test_early_outlier_and_rare_indicator_do_not_stall_freeze(self) -> None:
        """A single M=100 early outlier or a rare 1% indicator column beside a
        Gaussian feature does not lock up scale warm-up."""
        rng = np.random.default_rng(515)
        n = 250
        x0 = rng.standard_normal(n)
        x0[5] = 100.0
        x1 = rng.standard_normal(n)
        y = np.sin(np.clip(x0, -5.0, 5.0)) + 0.5 * x1**2 + 0.05 * rng.standard_normal(n)
        df_out = pl.DataFrame({"x0": x0, "x1": x1, "y": y})
        spec = rp.spec.krls("k", targets=["y"], features=["x0", "x1"], ridge=0.1, max_atoms=60)
        out = rp.ModelBank([spec]).fit_predict(df_out).unnest("k")
        first = _first_served_row(out)
        assert first is not None and first <= 100, first
        rmse = float(np.sqrt(np.mean(out["resid_y"].tail(100).to_numpy() ** 2)))
        assert rmse < 0.25, rmse

        # Rare 1% indicator beside Gaussian: freezes promptly instead of ~16/p = 1600 rows,
        # and does not emit a false contraction drift warning.
        flag = np.zeros(n)
        flag[17] = 1.0
        flag[140] = 1.0
        df_rare = pl.DataFrame({"x0": flag, "x1": x1, "y": 1.5 * flag + np.sin(x1)})
        with warnings.catch_warnings(record=True) as w_rare:
            warnings.simplefilter("always")
            out_r = rp.ModelBank([spec]).fit_predict(df_rare).unnest("k")
        first_r = _first_served_row(out_r)
        assert first_r is not None and first_r <= 100, first_r
        assert not [w for w in w_rare if issubclass(w.category, rheon.ReadinessWarning)]

    def test_post_freeze_scale_drift_warning_and_disable(self) -> None:
        """A sustained variance jump or drop past ``scale_drift_factor`` emits
        one ``ReadinessWarning``; save/load preserves the latch, a single gross
        outlier does not false-alarm, and ``scale_drift_factor=inf`` silences it."""
        rng = np.random.default_rng(909)
        n_warm = 120
        n_shift = 350
        x0_w = rng.standard_normal(n_warm)
        x1_w = rng.standard_normal(n_warm)
        df_warm = pl.DataFrame({"x0": x0_w, "x1": x1_w, "y": np.sin(x0_w) + 0.3 * x1_w})

        x0_up = rng.standard_normal(n_shift) * float(np.sqrt(6.0))
        x1_up = rng.standard_normal(n_shift)
        df_up = pl.DataFrame({"x0": x0_up, "x1": x1_up, "y": np.sin(x0_up) + 0.3 * x1_up})

        spec = rp.spec.krls("k", targets=["y"], features=["x0", "x1"], max_atoms=40)
        bank = rp.ModelBank([spec])
        with warnings.catch_warnings(record=True) as w_warm:
            warnings.simplefilter("always")
            bank.fit_predict(df_warm)
        assert not [w for w in w_warm if issubclass(w.category, rheon.ReadinessWarning)]

        with warnings.catch_warnings(record=True) as w_up:
            warnings.simplefilter("always")
            bank.fit_predict(df_up)
        drift_w = [w for w in w_up if issubclass(w.category, rheon.ReadinessWarning)]
        assert len(drift_w) == 1
        assert "x0" in str(drift_w[0].message)
        assert "scale_drift_factor" in str(drift_w[0].message)

        # Save/load preserves the one-time warning latch.
        reloaded = rp.ModelBank.load_bytes(bank.save_bytes(), specs=[spec])
        with warnings.catch_warnings(record=True) as w_after:
            warnings.simplefilter("always")
            reloaded.fit_predict(df_up)
        assert not [w for w in w_after if issubclass(w.category, rheon.ReadinessWarning)]

        # Single post-freeze gross outlier must NOT false-alarm.
        bank_spike = rp.ModelBank([spec])
        bank_spike.fit_predict(df_warm)
        x0_sp = rng.standard_normal(120)
        x0_sp[0] = 1e4
        x1_sp = rng.standard_normal(120)
        df_sp = pl.DataFrame({"x0": x0_sp, "x1": x1_sp, "y": np.sin(x1_sp)})
        with warnings.catch_warnings(record=True) as w_sp:
            warnings.simplefilter("always")
            bank_spike.fit_predict(df_sp)
        assert not [w for w in w_sp if issubclass(w.category, rheon.ReadinessWarning)]

        # `scale_drift_factor=float("inf")` disables warnings completely.
        spec_inf = rp.spec.krls(
            "k", targets=["y"], features=["x0", "x1"], max_atoms=40, scale_drift_factor=float("inf")
        )
        bank_inf = rp.ModelBank([spec_inf])
        with warnings.catch_warnings(record=True) as w_inf:
            warnings.simplefilter("always")
            bank_inf.fit_predict(pl.concat([df_warm, df_up]))
        assert not [w for w in w_inf if issubclass(w.category, rheon.ReadinessWarning)]


class TestKrlsStandardizedOracle:
    @pytest.mark.parametrize("kernel", ["rbf", "laplacian", "poly"])
    def test_window_matches_sklearn_kernel_ridge_on_frozen_standardized_columns(
        self, kernel: str
    ) -> None:
        """In sliding-window mode with unset ``gamma``, predictions after the
        scale freeze match ``sklearn.kernel_ridge.KernelRidge(gamma=1/k)`` on
        the columns divided by the frozen standard deviations."""
        scales = (1e-3, 1.0, 1e3)
        df = _friedman_scaled(90, scales, seed=404)
        rng = np.random.default_rng(405)
        w = rng.uniform(0.4, 2.0, df.height)
        df = df.with_columns(pl.Series("w", w))
        win = 15
        ridge = 0.25
        kw: dict[str, Any] = {"degree": 2, "coef0": 1.0} if kernel == "poly" else {}
        spec = rp.spec.krls(
            "k",
            targets=["y"],
            features=["x0", "x1", "x2"],
            kernel=kernel,
            ridge=ridge,
            window_rows=win,
            fit_intercept=False,
            emit_n_atoms=True,
            weight="w",
            **kw,
        )
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(df).unnest("k")
        first = _first_served_row(out)
        assert first is not None and first >= 20, first
        # Freeze occurred on row `freeze = first - 1` (using rows `0..=freeze`).
        freeze = first - 1
        assert out["n_atoms"][freeze] == 0
        assert out["n_atoms"][first] == 1

        # Read the frozen per-feature inverse scales and centers from state JSON.
        def _find_frozen(obj: Any) -> dict[str, Any] | None:
            if isinstance(obj, dict):
                frozen_val = obj.get("Frozen")
                if isinstance(frozen_val, dict) and "inv_sd" in frozen_val:
                    return frozen_val
                for val in obj.values():
                    found = _find_frozen(val)
                    if found is not None:
                        return found
            elif isinstance(obj, list):
                for item in obj:
                    found = _find_frozen(item)
                    if found is not None:
                        return found
            return None

        frozen = _find_frozen(json.loads(bank.write_json()))
        assert frozen is not None
        inv_sd = np.asarray(frozen["inv_sd"], dtype=float)
        center = np.asarray(frozen["center"], dtype=float)

        x = df.select(["x0", "x1", "x2"]).to_numpy()
        y = df["y"].to_numpy()
        xs = (x - center) * inv_sd if kernel == "poly" else x * inv_sd

        # The ridge is `ridge` rows of the window's mean weight (task 788),
        # from the first row the window learns, the freeze's.
        sized = _window_sized(w[freeze:], ridge, rows=win)
        worst = 0.0
        for i in range(first, df.height):
            lo = max(freeze, i - win)
            assert out["n_atoms"][i] == i - lo
            kr_kw: dict[str, Any] = {
                "alpha": ridge * sized[i - freeze],
                "kernel": kernel,
                "gamma": 1.0 / 3.0,
            }
            if kernel == "poly":
                kr_kw.update(kw)
            kr = KernelRidge(**kr_kw).fit(xs[lo:i], y[lo:i], sample_weight=w[lo:i])
            want = float(kr.predict(xs[i : i + 1])[0])
            got = float(out["pred_y"][i])
            worst = max(worst, abs(got - want) / (1.0 + abs(want)))
        assert worst < 1e-10, (kernel, worst)


class TestKrlsScaleContractsAndRefusals:
    @pytest.mark.parametrize(
        "kw",
        [
            {"max_atoms": 25, "emit_n_atoms": True},
            {"kernel": "laplacian", "max_atoms": 25, "half_life": 15.0, "emit_n_atoms": True},
            {"window_rows": 15, "emit_n_atoms": True},
            {"window_size": 20.0, "closed": "both", "emit_n_atoms": True},
        ],
        ids=["ald", "ald_decayed", "window_rows", "window_clock"],
    )
    def test_chunk_invariance_save_load_both_sides_and_zero_weight(
        self, kw: dict[str, Any]
    ) -> None:
        df = _friedman_scaled(120, (1e-3, 1e3), seed=505)
        w = np.ones(df.height, dtype=float)
        w[[0, 5, 15, 31, 32, 60, 119]] = 0.0
        df = df.with_columns(pl.Series("w", w))
        spec = rp.spec.krls(
            "k",
            targets=["y"],
            features=["x0", "x1"],
            clock="t",
            gap_cap=50.0,
            weight="w",
            **kw,
        )
        whole = rp.ModelBank([spec]).fit_predict(df)
        u = whole.unnest("k")
        first = _first_served_row(u)
        assert first is not None and first > 20, first

        # Chunk invariance straddling the freeze boundary.
        bank_c = rp.ModelBank([spec])
        parts = [bank_c.fit_predict(df.slice(i, 7)) for i in range(0, df.height, 7)]
        assert pl.concat(parts).equals(whole, null_equal=True)

        # Save/load BEFORE freeze and AFTER freeze both continue to the bit.
        for split in (15, first + 15):
            b1 = rp.ModelBank([spec])
            b1.fit_predict(df.head(split))
            b2 = rp.ModelBank.load_bytes(b1.save_bytes(), specs=[spec])
            tail = df.tail(df.height - split)
            assert b1.fit_predict(tail).equals(b2.fit_predict(tail), null_equal=True)

        # Zero-weight rows do not move scale moments or freeze row.
        pos = df.filter(pl.col("w") > 0)
        out_pos = rp.ModelBank([spec]).fit_predict(pos)
        assert whole.filter(pl.col("w") > 0).equals(out_pos, null_equal=True)

    def test_rows_too_light_to_move_the_weight_leave_a_state_that_loads(self) -> None:
        """Weights of 0.3, 0.2 and 0.1 and then rows of ``1e-20``: rounding in
        the sum of the weights stopped a feature's scale sketch from merging
        its points, and from row 128 the bank refused the state it had saved.
        Every save loads, and goes on to the bit."""
        i = np.arange(400)
        x = np.where(i < 3, 2.0 - i, i).astype(float)
        w = np.where(i < 3, 0.1 * (3.0 - i), 1e-20)
        df = pl.DataFrame({"x": x, "y": np.sin(x), "w": w})
        spec = rp.spec.krls("k", targets=["y"], features=["x"], kernel="rbf", weight="w")
        bank = rp.ModelBank([spec])
        for at in range(0, df.height - 16, 16):
            bank.fit_predict(df.slice(at, 16))
            saved = bank.save_bytes()
            rest = df.slice(at + 16, 48)
            went_on, kept = (rp.ModelBank.load_bytes(saved, specs=[spec]) for _ in range(2))
            assert kept.save_bytes() == saved, at
            for j in range(0, rest.height, 16):
                kept.fit_predict(rest.slice(j, 16))
            went_on.fit_predict(rest)
            assert went_on.save_bytes() == kept.save_bytes(), at

    def test_scale_precision_refusals(self) -> None:
        base: dict[str, Any] = {"targets": ["y"], "features": ["x0", "x1"]}
        for bad in (0.0, -0.25, float("inf"), float("-inf"), float("nan")):
            with pytest.raises(ValueError, match="scale_precision"):
                rp.spec.krls("m", **base, scale_precision=bad)
        for bad_bool in (True, False):
            with pytest.raises((TypeError, ValueError), match="scale_precision"):
                rp.spec.krls("m", **base, scale_precision=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="scale_precision"):
            rp.spec.krls("m", **base, gamma=0.5, scale_precision=0.25)
        with pytest.raises(ValueError, match="scale_precision"):
            rp.spec.krls("m", **base, kernel="linear", scale_precision=0.25)

    def test_scale_drift_factor_refusals(self) -> None:
        base: dict[str, Any] = {"targets": ["y"], "features": ["x0", "x1"]}
        for bad in (1.0, 0.5, 0.0, -2.0, float("-inf"), float("nan")):
            with pytest.raises(ValueError, match="scale_drift_factor"):
                rp.spec.krls("m", **base, scale_drift_factor=bad)
        for bad_bool in (True, False):
            with pytest.raises((TypeError, ValueError), match="scale_drift_factor"):
                rp.spec.krls("m", **base, scale_drift_factor=bad_bool)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="scale_drift_factor"):
            rp.spec.krls("m", **base, gamma=0.5, scale_drift_factor=4.0)
        with pytest.raises(ValueError, match="scale_drift_factor"):
            rp.spec.krls("m", **base, kernel="linear", scale_drift_factor=4.0)
        # Positive finite > 1 and +inf are accepted.
        rp.spec.krls("m", **base, scale_drift_factor=2.5)
        rp.spec.krls("m", **base, scale_drift_factor=float("inf"))

    def test_pinned_default_spelled_out_and_moved(self) -> None:
        df = _friedman_scaled(80, (1e-2, 1e2), seed=606)
        plain = rp.spec.krls("k", targets=["y"], features=["x0", "x1"], max_atoms=20)
        spelled = rp.spec.krls(
            "k", targets=["y"], features=["x0", "x1"], max_atoms=20, scale_precision=0.25
        )
        other_p = rp.spec.krls(
            "k", targets=["y"], features=["x0", "x1"], max_atoms=20, scale_precision=0.125
        )
        other_g = rp.spec.krls("k", targets=["y"], features=["x0", "x1"], max_atoms=20, gamma=0.5)
        b = rp.ModelBank([plain])
        b.fit_predict(df.head(50))
        saved = b.save_bytes()
        went_on = b.fit_predict(df.tail(30))

        loaded = rp.ModelBank.load_bytes(saved, specs=[spelled])
        assert loaded.fit_predict(df.tail(30)).equals(went_on, null_equal=True)
        with pytest.raises(ValueError, match="scale_precision"):
            rp.ModelBank.load_bytes(saved, specs=[other_p])
        with pytest.raises(ValueError, match="gamma"):
            rp.ModelBank.load_bytes(saved, specs=[other_g])

    def test_explicit_gamma_uses_absolute_coordinates_without_scale_warmup(self) -> None:
        """Explicit ``gamma`` (and ``kernel="linear"``) keeps absolute feature
        coordinates with no scale warm-up and no scale state across every kernel."""
        df = _friedman_scaled(120, (1.0, 1.0, 1.0), seed=77)
        feats = ["x0", "x1", "x2"]
        cases: list[tuple[str, dict[str, Any], float | None]] = [
            ("rbf", {"gamma": 1.0 / 3.0}, 100.0),
            ("laplacian", {"gamma": 1.0 / 3.0}, 10.0),
            ("poly", {"gamma": 1.0 / 3.0, "degree": 2, "coef0": 1.0}, 100.0),
            ("linear", {}, None),
        ]
        df10 = df.with_columns([pl.col(c) * 10.0 for c in feats])
        for kernel, extra, gamma_div in cases:
            spec = rp.spec.krls(
                "k",
                targets=["y"],
                features=feats,
                kernel=kernel,
                ridge=0.25,
                max_atoms=30,
                **extra,
            )
            bank = rp.ModelBank([spec])
            out = bank.fit_predict(df).unnest("k")
            # No scale warm-up: row 0 has no prior atom yet, row 1 predicts immediately.
            assert _first_served_row(out) == 1, kernel
            preds = np.asarray(out["pred_y"].to_list()[1:], dtype=float)
            assert np.all(np.isfinite(preds)), kernel
            # No scale tracker serialized in state.
            state_json = bank.write_json()
            assert '"scale"' not in state_json, kernel
            # Absolute-coordinate scaling law: scaling x by 10 and dividing gamma by
            # 10^2 (rbf/poly) or 10 (laplacian) leaves predictions invariant.
            if gamma_div is not None:
                scaled_extra = {**extra, "gamma": extra["gamma"] / gamma_div}
                spec10 = rp.spec.krls(
                    "k",
                    targets=["y"],
                    features=feats,
                    kernel=kernel,
                    ridge=0.25,
                    max_atoms=30,
                    **scaled_extra,
                )
                out10 = rp.ModelBank([spec10]).fit_predict(df10).unnest("k")
                preds10 = np.asarray(out10["pred_y"].to_list()[1:], dtype=float)
                np.testing.assert_allclose(preds10, preds, rtol=1e-11, atol=1e-11)
