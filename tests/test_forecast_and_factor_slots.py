"""Primary prediction slots vs trailing forecast and factor slots.

Verifies that residual, spread, drift, conformal, and readiness gates track
only the primary prediction slots ``0..n_preds``, never trailing forecast
slots (``holt``, ``kalman``) or joint panel factors (``dynamic_factor``).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


@pytest.mark.parametrize("kind", ["holt", "kalman"])
@pytest.mark.parametrize(
    ("detector", "threshold"),
    [("adwin", None), ("cusum", 5.0), ("page_hinkley", 20.0)],
)
def test_forecast_spans_with_drift_reset_never_false_resets_on_linear_trend(
    kind: str, detector: str, threshold: float | None
) -> None:
    """1-target ``holt`` and ``kalman`` with ``forecast_spans=[100.0]`` and
    ``drift_action='reset'`` on a noiseless linear trend must never reset and
    must produce identical primary predictions, residuals, sigma, and
    ``weight_sum`` compared to the same spec without ``forecast_spans``."""
    n = 80
    t = np.arange(n, dtype=float)
    x = (np.arange(n) % 7).astype(float) * 0.5
    y = 10.0 + 0.5 * t if kind == "holt" else 10.0 + 2.0 * x
    df = pl.DataFrame({"t": t, "x": x, "y": y})

    common: dict[str, object] = {
        "targets": ["y"],
        "clock": "t",
        "gap_cap": 10.0,
        "min_weight": 0.0,
        "emit_sigma": True,
        "emit_drift": True,
        "drift_kind": detector,
        "drift_action": "reset",
    }
    if threshold is not None:
        common["drift_threshold"] = threshold
    if kind == "holt":
        spec_plain = rp.spec.holt("m", half_life=20.0, **common)  # type: ignore[arg-type]
        spec_fcast = rp.spec.holt("m", half_life=20.0, forecast_spans=[100.0], **common)  # type: ignore[arg-type]
    else:
        spec_plain = rp.spec.kalman(
            "m",
            features=["x"],
            q=[1e-4, 1e-4],
            obs_var=1e-2,
            half_life=20.0,
            **common,  # type: ignore[arg-type]
        )
        spec_fcast = rp.spec.kalman(
            "m",
            features=["x"],
            q=[1e-4, 1e-4],
            obs_var=1e-2,
            half_life=20.0,
            forecast_spans=[100.0],
            **common,  # type: ignore[arg-type]
        )

    plain = rp.ModelBank([spec_plain]).fit_predict(df).unnest("m")
    fcast = rp.ModelBank([spec_fcast]).fit_predict(df).unnest("m")

    assert not fcast["drift_y"].fill_null(False).any()
    for col in ("pred_y", "resid_y", "sigma_y", "weight_sum"):
        np.testing.assert_array_equal(
            fcast[col].to_numpy(),
            plain[col].to_numpy(),
            err_msg=f"{kind}/{detector} {col} differed with forecast_spans",
        )


def test_multi_target_holt_and_kalman_residuals_diagnostics_and_per_target_min_weight() -> None:
    """Multi-target ``holt`` and ``kalman`` with ``forecast_spans=[1.0]``:
    - ``resid_y0`` and ``resid_y1`` match ``y - pred`` with zero cross-target
      ``y0 - pred_y1`` corruption, and diagnostics match non-forecast specs.
    - When ``y1`` is null on early rows, per-target ``min_weight`` withholds
      ``y1``'s primary prediction AND its forecast columns while leaving
      ``y0``'s primary prediction and forecast columns open."""
    n = 35
    t = np.arange(n, dtype=float)
    x = (np.arange(n) % 5).astype(float) - 2.0
    y0 = [10.0 + 2.0 * i for i in range(n)]
    y1: list[float | None] = [None if i < 12 else 1000.0 - 3.0 * i for i in range(n)]
    df = pl.DataFrame({"t": t, "x": x, "y0": y0, "y1": y1})

    for kind in ("holt", "kalman"):
        common = {
            "targets": ["y0", "y1"],
            "clock": "t",
            "gap_cap": 10.0,
            "min_weight": [2.0, 2.0],
            "emit_sigma": True,
            "emit_zscore": True,
            "conformal": 0.9,
        }
        if kind == "holt":
            s_plain = rp.spec.holt("m", half_life=20.0, **common)
            s_fcast = rp.spec.holt("m", half_life=20.0, forecast_spans=[1.0], **common)
            fcast_y0 = ("forecast_h1_y0", "forecast_sum_h1_y0")
            fcast_y1 = ("forecast_h1_y1", "forecast_sum_h1_y1")
        else:
            s_plain = rp.spec.kalman(
                "m",
                features=["x"],
                q=[0.05, 0.05],
                obs_var=0.5,
                half_life=float("inf"),
                max_error_inflation=float("inf"),
                **common,
            )
            s_fcast = rp.spec.kalman(
                "m",
                features=["x"],
                q=[0.05, 0.05],
                obs_var=0.5,
                half_life=float("inf"),
                max_error_inflation=float("inf"),
                forecast_spans=[1.0],
                **common,
            )
            fcast_y0 = ("forecast_h1_y0", "forecast_sum_h1_y0", "forecast_var_h1_y0")
            fcast_y1 = ("forecast_h1_y1", "forecast_sum_h1_y1", "forecast_var_h1_y1")

        plain = rp.ModelBank([s_plain]).fit_predict(df).unnest("m")
        fcast = rp.ModelBank([s_fcast]).fit_predict(df).unnest("m")

        for col in (
            "pred_y0",
            "pred_y1",
            "resid_y0",
            "resid_y1",
            "sigma_y0",
            "sigma_y1",
            "zscore_y0",
            "zscore_y1",
            "lo_y0",
            "hi_y0",
            "lo_y1",
            "hi_y1",
        ):
            np.testing.assert_array_equal(
                fcast[col].to_numpy(),
                plain[col].to_numpy(),
                err_msg=f"{kind} {col} diverged with forecast_spans",
            )

        # Rows 4..12: y0 is ready, y1 is still null -> y0 primary+forecasts open, y1 withheld.
        for row in range(4, 12):
            assert fcast["pred_y0"][row] is not None
            for fc in fcast_y0:
                assert fcast[fc][row] is not None, (kind, row, fc)
            assert fcast["pred_y1"][row] is None
            for fc in fcast_y1:
                assert fcast[fc][row] is None, (kind, row, fc)

        # Rows 16..n: both open, exact residuals y - pred (no cross-target mix-up).
        for row in range(16, n):
            p0 = fcast["pred_y0"][row]
            p1 = fcast["pred_y1"][row]
            assert p0 is not None and p1 is not None
            assert fcast["resid_y0"][row] == pytest.approx(y0[row] - p0, abs=1e-12)
            y1_val = y1[row]
            assert y1_val is not None
            assert fcast["resid_y1"][row] == pytest.approx(y1_val - p1, abs=1e-12)


def test_multi_target_dynamic_factor_residuals_and_panel_min_weight_gating() -> None:
    """Multi-target ``dynamic_factor`` (``n_factors=1, smooth_lag=2``):
    - Exact ``resid_y0`` and ``resid_y1`` (no cross-target shift into factor
      slots).
    - ``factor0``, ``smoothed_factor0``, and ``smoothed_for`` gate on joint
      panel weight ``min_floor``, so they open when ``y0`` meets ``min_weight``
      even while ``y1`` is still null and ``pred_y1`` is withheld."""
    n = 16
    t = np.arange(n, dtype=float)
    y0 = [1.0 + 0.3 * i for i in range(n)]
    y1: list[float | None] = [None if i < 8 else 50.0 - 0.5 * i for i in range(n)]
    df = pl.DataFrame({"t": t, "y0": y0, "y1": y1})

    spec = rp.spec.dynamic_factor(
        "dfm",
        targets=["y0", "y1"],
        n_factors=1,
        smooth_lag=2,
        params=[0.8, -0.5, 0.1, 0.2, 0.3, 0.4, 0.6],
        clock="t",
        gap_cap=10.0,
        min_weight=[2.0, 2.0],
        emit_sigma=True,
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("dfm")

    # Warmup rows (weight_sum < 2.0): panel factors withheld.
    for row in (0, 1):
        assert out["pred_y0"][row] is None
        assert out["pred_y1"][row] is None
        assert out["factor0"][row] is None
        assert out["smoothed_factor0"][row] is None
        assert out["smoothed_for"][row] is None

    # Panel ready (rows 2..8) while y1 is null: y0 + joint factors open, pred_y1 withheld.
    for row in range(2, 8):
        assert out["pred_y0"][row] is not None
        assert out["pred_y1"][row] is None
        assert out["factor0"][row] is not None
        assert out["smoothed_factor0"][row] is not None
        assert out["smoothed_for"][row] == float(row - 2)

    # Both series ready (rows 10..n): exact per-target residuals.
    for row in range(10, n):
        p0 = out["pred_y0"][row]
        p1 = out["pred_y1"][row]
        y1_val = y1[row]
        assert p0 is not None and p1 is not None and y1_val is not None
        assert out["resid_y0"][row] == pytest.approx(y0[row] - p0, abs=1e-12)
        assert out["resid_y1"][row] == pytest.approx(y1_val - p1, abs=1e-12)


def test_kalman_dfbetas_excludes_trailing_forecast_slots() -> None:
    """``kalman`` with ``forecast_spans`` and ``emit_dfbetas=True`` must emit
    ``dfbetas`` lists of the same length as ``coef``, with zero trailing nulls
    for forecast slots."""
    n = 25
    t = np.arange(n, dtype=float)
    x = np.arange(n, dtype=float) * 0.3 - 2.0
    y = 2.0 + 3.0 * x + (np.arange(n) % 3) * 0.05
    df = pl.DataFrame({"t": t, "x": x, "y": y})

    spec = rp.spec.kalman(
        "k",
        targets=["y"],
        features=["x"],
        clock="t",
        gap_cap=10.0,
        half_life=float("inf"),
        q=[1e-4, 1e-4],
        obs_var=1e-2,
        forecast_spans=[1.0, 5.0],
        coef_every=1,
        emit_dfbetas=True,
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("k")
    last_coef = out["coef"][-1]
    last_dfb = out["dfbetas"][-1]
    assert last_coef is not None and last_dfb is not None
    assert len(last_coef) == 2
    assert len(last_dfb) == 2
    assert all(v is not None for v in last_dfb)


def test_holt_64_forecast_spans_with_conformal_p_does_not_inflate_cap() -> None:
    """64 ``forecast_spans`` with ``emit_conformal_p=True`` under the default
    256 KiB cap counts only 1 primary prediction slot (not 129)."""
    spec = rp.spec.holt(
        "h",
        targets=["y"],
        half_life=20.0,
        forecast_spans=[float(k) for k in range(1, 65)],
        emit_conformal_p=True,
    )
    df = pl.DataFrame({"y": np.arange(30, dtype=float)})
    out = rp.ModelBank([spec]).fit_predict(df).unnest("h")
    assert out["conformal_p_y"][-1] is not None
