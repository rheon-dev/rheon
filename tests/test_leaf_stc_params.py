"""End-to-end Python regression tests for band-bounded leaf quantile collapse,
``leaf_relative_accuracy`` / ``leaf_selector_decay`` parameter contracts,
exact discrete/ordinal bucket freezing in Hoeffding tree regression,
noise-scale ``se_coef`` under warm-up error inflation, and Half-Space Trees
cap / fallible-allocation contracts.
"""

from __future__ import annotations

import inspect
import math

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

_REFUSAL = (pl.exceptions.ComputeError, ValueError)


def _field(df: pl.DataFrame, spec_name: str, field_name: str) -> np.ndarray:
    return df[spec_name].struct.field(field_name).to_numpy()


def test_leaf_quantile_default_does_not_collapse_over_long_single_leaf_stream() -> None:
    """Default ``leaf_interval=0.90`` and multi-level ``[0.5, 0.9, 0.99]`` stay
    finite with nominal coverage across 20,000+ rows in a single leaf for both
    Gaussian and heavy-tailed ``t(3)`` residuals.
    """
    sig = inspect.signature(rp.spec.hoeffding_tree_regressor)
    assert sig.parameters["leaf_relative_accuracy"].default is None

    rng = np.random.default_rng(20261213)
    n = 20_000
    x = rng.normal(size=n)
    gauss = rng.normal(size=n)
    # Single-level default 90% interval.
    df_g = pl.DataFrame({"x0": x, "y": 2.0 + gauss})
    spec_90 = rp.spec.hoeffding_tree_regressor(
        "htr90",
        targets=["y"],
        features=["x0"],
        grace_period=100_000.0,
        leaf_prediction="mean",
        leaf_interval=0.90,
    )
    out_90 = rp.fit_predict(df_g, [spec_90])
    lo = _field(out_90, "htr90", "leaf_lo_y")[500:]
    hi = _field(out_90, "htr90", "leaf_hi_y")[500:]
    y_tail = df_g["y"].to_numpy()[500:]
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    assert np.all(lo <= hi)
    cov_90 = float(np.mean((y_tail >= lo) & (y_tail <= hi)))
    assert 0.87 <= cov_90 <= 0.93, f"expected ~0.90 coverage, got {cov_90:.4f}"

    # Multi-level [0.5, 0.9, 0.99] on both Gaussian and Student-t(df=3).
    chi2_3 = rng.chisquare(df=3.0, size=n)
    t3 = rng.normal(size=n) / np.sqrt(chi2_3 / 3.0)
    levels = [0.5, 0.9, 0.99]
    for label, resid in [("gaussian", gauss), ("t3", t3)]:
        df = pl.DataFrame({"x0": x, "y": 1.0 + resid})
        spec = rp.spec.hoeffding_tree_regressor(
            "htr",
            targets=["y"],
            features=["x0"],
            grace_period=100_000.0,
            leaf_prediction="mean",
            leaf_interval=levels,
        )
        out = rp.fit_predict(df, [spec])
        y_eval = df["y"].to_numpy()[2_000:]
        covs: list[float] = []
        for c in levels:
            lo_c = _field(out, "htr", f"leaf_lo_c{c}_y")[2_000:]
            hi_c = _field(out, "htr", f"leaf_hi_c{c}_y")[2_000:]
            finite = np.isfinite(lo_c) & np.isfinite(hi_c)
            # Zero permanent collapse: tail half must remain 100% finite.
            assert np.all(finite[-10_000:]), (
                f"{label} level={c}: collapsed in tail ({int(finite[-10_000:].sum())}/10000 finite)"
            )
            assert float(np.mean(finite)) >= 0.995, (
                f"{label} level={c}: only {np.mean(finite):.4f} finite"
            )
            assert np.all(lo_c[finite] <= hi_c[finite])
            in_band = (y_eval[finite] >= lo_c[finite]) & (y_eval[finite] <= hi_c[finite])
            cov = float(np.mean(in_band))
            covs.append(cov)
        assert covs[0] < covs[1] < covs[2], f"{label}: non-monotone coverages {covs}"
        assert 0.45 <= covs[0] <= 0.55, f"{label} 0.5 cov={covs[0]:.4f}"
        assert 0.86 <= covs[1] <= 0.94, f"{label} 0.9 cov={covs[1]:.4f}"
        assert 0.97 <= covs[2] <= 0.998, f"{label} 0.99 cov={covs[2]:.4f}"


def test_leaf_selector_decay_parameter_contract() -> None:
    """``leaf_selector_decay`` replaces the unreleased ``model_selector_decay``
    with no Python deprecation alias.
    """
    sig = inspect.signature(rp.spec.hoeffding_tree_regressor)
    assert "leaf_selector_decay" in sig.parameters
    assert sig.parameters["leaf_selector_decay"].default == 0.95
    assert "model_selector_decay" not in sig.parameters

    with pytest.raises(TypeError, match="model_selector_decay"):
        rp.spec.hoeffding_tree_regressor(
            "bad",
            targets=["y"],
            features=["x0"],
            model_selector_decay=0.9,  # type: ignore[call-arg]
        )

    df = pl.DataFrame({"x0": np.linspace(0.0, 1.0, 40), "y": np.linspace(0.0, 2.0, 40)})
    spec = rp.spec.hoeffding_tree_regressor(
        "ok",
        targets=["y"],
        features=["x0"],
        leaf_prediction="adaptive",
        leaf_selector_decay=0.9,
    )
    out = rp.fit_predict(df, [spec])
    assert out["ok"].struct.field("pred_y").drop_nulls().len() == 39


def test_ordinal_feature_exact_bucket_freeze_matches_fine_radius() -> None:
    """An ordinal feature with 20 distinct integer levels (<= default
    ``max_slots=32``) keeps its levels distinct at the adaptive freeze,
    matching exact fine-radius RMSE instead of coarsening across the step cut.
    """
    rng = np.random.default_rng(7)
    n = 2_000
    x0 = rng.integers(0, 20, size=n).astype(np.float64)
    y = (x0 > 3.5).astype(np.float64) + 0.1 * rng.normal(size=n)
    df = pl.DataFrame({"x0": x0, "y": y})

    spec_auto = rp.spec.hoeffding_tree_regressor(
        "auto",
        targets=["y"],
        features=["x0"],
        grace_period=100.0,
        delta=1e-4,
        leaf_prediction="mean",
    )
    spec_fine = rp.spec.hoeffding_tree_regressor(
        "fine",
        targets=["y"],
        features=["x0"],
        grace_period=100.0,
        delta=1e-4,
        radius=0.25,
        leaf_prediction="mean",
    )
    out = rp.fit_predict(df, [spec_auto, spec_fine])
    y_half = y[n // 2 :]
    rmse_auto = float(np.sqrt(np.mean((_field(out, "auto", "pred_y")[n // 2 :] - y_half) ** 2)))
    rmse_fine = float(np.sqrt(np.mean((_field(out, "fine", "pred_y")[n // 2 :] - y_half) ** 2)))
    assert rmse_auto < 0.16, (
        f"adaptive ordinal RMSE degraded: {rmse_auto:.4f} (fine={rmse_fine:.4f})"
    )
    assert abs(rmse_auto - rmse_fine) < 0.03, f"auto={rmse_auto:.4f} vs fine={rmse_fine:.4f}"


def test_ewridge_se_coef_uses_noise_scale_while_sigma_and_zscore_keep_predictive_scale() -> None:
    """During warm-up under ``error_inflation_form='bound'``, ``se_coef`` uses
    the noise standard deviation ``sqrt(S)`` rather than predictive
    ``eps * sqrt(S)``, while ``sigma`` and ``zscore`` retain ``eps * sqrt(S)``.
    """
    p = 10
    n = 60
    rng = np.random.default_rng(12345)
    x = rng.normal(size=(n, p))
    beta = np.ones(p) * 0.5
    y = 1.0 + x @ beta + rng.normal(size=n)
    cols = {f"x{j}": x[:, j] for j in range(p)}
    cols["y"] = y
    df = pl.DataFrame(cols)
    feats = [f"x{j}" for j in range(p)]

    spec = rp.spec.ewridge(
        "r",
        targets=["y"],
        features=feats,
        half_life=float("inf"),
        ridge=1e-6,
        ridge_scale="sum",
        emit_se_coef=True,
        emit_sigma=True,
        emit_zscore=True,
        emit_error_inflation=True,
        coef_every=1,
        max_rows_between_solves=1,
    )
    out = rp.fit_predict(df, [spec])

    # Check warm-up row (i=25, n_eff=25, p_eff=11 -> bound eps = sqrt(1 + 11 / 13) ~ 1.359).
    i = 25
    p_eff = p + 1
    eps_bound = math.sqrt(1.0 + p_eff / (i - p_eff - 1.0))
    sigma = float(_field(out, "r", "sigma_y")[i])
    pred = float(_field(out, "r", "pred_y")[i])
    zscore = float(_field(out, "r", "zscore_y")[i])
    se_vec = out["r"].struct.field("se_coef").to_list()[i]
    se_x0 = float(se_vec[1])
    assert eps_bound > 1.35
    # zscore still divides by predictive sigma = eps_bound * sqrt(S).
    assert math.isclose(zscore, (y[i] - pred) / sigma, rel_tol=1e-11, abs_tol=1e-12)

    # Exact post-row Gram inverse diagonal for x0 over 0..=i, scaled by pre-row noise_sd = sqrt(S).
    x_post = np.column_stack([np.ones(i + 1), x[: i + 1]])
    g_inv = np.linalg.inv(x_post.T @ x_post + 1e-6 * np.diag([0.0] + [1.0] * p))
    diag_x0 = float(g_inv[1, 1])
    noise_sd = sigma / eps_bound
    expected_se = noise_sd * math.sqrt(diag_x0)
    inflated_se = sigma * math.sqrt(diag_x0)
    assert math.isclose(se_x0, expected_se, rel_tol=1e-9), (
        f"se_coef={se_x0} should match noise-scale {expected_se}, not predictive {inflated_se}"
    )
    assert se_x0 < inflated_se * 0.80


def test_half_space_trees_over_1gib_and_unallocatable_cap_contracts() -> None:
    """Over-1-GiB Half-Space Trees refusals name both ``max_state_bytes`` and
    ``max_total_bytes``, and unallocatable heights fail cleanly with ``ValueError``.
    """
    with pytest.raises(_REFUSAL) as exc:
        rp.spec.half_space_trees(
            "big",
            features=["x0"],
            n_trees=1,
            height=26,
            window_rows=10,
        )
    msg = str(exc.value)
    assert "max_state_bytes" in msg and "max_total_bytes" in msg, msg

    # Huge height with matching huge caps must fail cleanly without aborting.
    huge_cap = 2 << 60
    huge = rp.spec.half_space_trees(
        "huge",
        features=["x0"],
        n_trees=1,
        height=55,
        window_rows=10,
        max_state_bytes=huge_cap,
    )
    bank = rp.ModelBank([huge], max_total_bytes=float("inf"))
    with pytest.raises(_REFUSAL):
        bank.fit_predict(pl.DataFrame({"x0": [0.1, 0.2]}))
