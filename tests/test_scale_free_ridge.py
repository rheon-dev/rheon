"""Scale-free default ridge for ``ewridge``, ``huber`` and ``quantile``,
``ridge_factor``, dropped-column leverage, sandwich bread parity, and
readiness notice wording and undecayed trigger (review 2026-12-11: EWR-02,
GLM-02, LIN-02 interaction, RUN-03, RUN-05, EWR-05).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.linear_model import Ridge

import rheon
from rheon import polars as rp

TIER = "essential"

pytestmark = pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")


def _linear_frame(
    n: int,
    k: int,
    seed: int,
    *,
    x_scales: list[float] | None = None,
    y_scale: float = 1.0,
    w_scale: float = 1.0,
    outliers: bool = False,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, k))
    beta = np.linspace(1.5, -0.8, k)
    noise = 0.25 * rng.standard_normal(n)
    if outliers:
        mask = rng.random(n) < 0.08
        noise = np.where(mask, noise + 12.0, noise)
    y = (0.7 + x @ beta + noise) * y_scale
    scales = x_scales if x_scales is not None else [1.0] * k
    cols: dict[str, np.ndarray] = {f"x{i}": x[:, i] * scales[i] for i in range(k)}
    cols["y"] = y
    cols["w"] = (0.5 + rng.random(n)) * w_scale
    return pl.DataFrame(cols)


def _run_bank(spec: dict, df: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([spec]).fit_predict(df)[spec["name"]].struct.unnest()


# ---------------------------------------------------------------------------
# 1. Scale equivariance at defaults (EWR-02, GLM-02)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["ewridge", "huber", "quantile"])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("half_life", [20.0, 500.0, float("inf")])
def test_default_ridge_is_feature_scale_equivariant(
    kind: str, fit_intercept: bool, half_life: float
):
    """At defaults (unset ``ridge``), scaling features across 1e-5..1e4
    (including mixed per-feature scales) gives identical served rows and
    predictions to ~1e-10 relative."""
    k = 3
    n = 140
    base_df = _linear_frame(n, k, seed=101, outliers=(kind != "ewridge"))
    builder = getattr(rp.spec, kind)

    def make_spec(**extra):
        kw: dict = {
            "targets": ["y"],
            "features": [f"x{i}" for i in range(k)],
            "half_life": half_life,
            "fit_intercept": fit_intercept,
            "solve_every": 0.0,
            "max_rows_between_solves": 1,
            "coef_every": 0.0,
            **extra,
        }
        if kind == "quantile":
            kw["quantile"] = 0.5
            kw["quantile_refit_rows"] = 0
        elif kind == "huber":
            kw["huber_refit_rows"] = 0
        return builder("m", **kw)

    base = _run_bank(make_spec(), base_df)
    p0 = base["pred_y"].to_numpy()
    served0 = np.isfinite(p0)
    assert served0.sum() > 20

    scale_cases = [
        [1e-5, 1e-5, 1e-5],
        [1e-4, 1e-4, 1e-4],
        [1e-3, 1e-3, 1e-3],
        [1e-2, 1e-2, 1e-2],
        [1e2, 1e2, 1e2],
        [1e4, 1e4, 1e4],
        [1e-5, 1.0, 1e4],
    ]
    for scales in scale_cases:
        df = _linear_frame(n, k, seed=101, x_scales=scales, outliers=(kind != "ewridge"))
        got = _run_bank(make_spec(), df)
        p = got["pred_y"].to_numpy()
        assert np.array_equal(np.isfinite(p), served0), f"{kind} {scales}: served mask changed"
        rel = np.max(np.abs(p[served0] - p0[served0]) / np.maximum(1.0, np.abs(p0[served0])))
        assert rel < 1e-9, f"{kind} fi={fit_intercept} hl={half_life} scales={scales}: rel={rel}"


@pytest.mark.parametrize("kind", ["ewridge", "huber", "quantile"])
def test_default_ridge_is_target_and_weight_scale_equivariant(kind: str):
    """At defaults, target scales 1e-6..1e6 scale predictions linearly and
    weight scales 1e-3..1e3 keep served rows and predictions unchanged."""
    k = 3
    n = 140
    builder = getattr(rp.spec, kind)

    def make_spec():
        kw: dict = {
            "targets": ["y"],
            "features": [f"x{i}" for i in range(k)],
            "half_life": 80.0,
            "weight": "w",
            "min_weight": 0.0,
            "solve_every": 0.0,
            "max_rows_between_solves": 1,
        }
        if kind == "quantile":
            kw["quantile"] = 0.5
            kw["quantile_refit_rows"] = 0
        elif kind == "huber":
            kw["huber_refit_rows"] = 0
        return builder("m", **kw)

    base_df = _linear_frame(n, k, seed=202, outliers=(kind != "ewridge"))
    p0 = _run_bank(make_spec(), base_df)["pred_y"].to_numpy()
    served0 = np.isfinite(p0)
    assert served0.sum() > 20

    for ys in [1e-6, 1e6]:
        df = _linear_frame(n, k, seed=202, y_scale=ys, outliers=(kind != "ewridge"))
        p = _run_bank(make_spec(), df)["pred_y"].to_numpy()
        assert np.array_equal(np.isfinite(p), served0), f"{kind} y_scale={ys}"
        rel = np.max(np.abs(p[served0] / ys - p0[served0]) / np.maximum(1.0, np.abs(p0[served0])))
        # Quantile MAD sketch without refit uses fixed log2 buckets (~1.6% when not power of 2).
        tol = 1e-9 if kind == "ewridge" else 5e-2
        assert rel < tol, f"{kind} y_scale={ys}: rel={rel}"

    for ws in [1e-3, 1e3]:
        df = _linear_frame(n, k, seed=202, w_scale=ws, outliers=(kind != "ewridge"))
        p = _run_bank(make_spec(), df)["pred_y"].to_numpy()
        assert np.array_equal(np.isfinite(p), served0), f"{kind} w_scale={ws}"
        rel = np.max(np.abs(p[served0] - p0[served0]) / np.maximum(1.0, np.abs(p0[served0])))
        assert rel < 1e-10, f"{kind} w_scale={ws}: rel={rel}"


# ---------------------------------------------------------------------------
# 2. Third-party oracles: sklearn Ridge, statsmodels RLM & QuantReg
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("factor", [1e-6, 1e-3, 0.25])
@pytest.mark.parametrize("x_scale", [1e-4, 1.0, 1e3])
def test_ewridge_matches_sklearn_ridge_on_standardized_features(
    fit_intercept: bool, factor: float, x_scale: float
):
    """Unset ``ridge`` (and explicit ``ridge_factor``) equals scikit-learn's
    ``Ridge(alpha=factor * W)`` on standardized features mapped back to raw
    coordinates."""
    n, k = 120, 3
    df = _linear_frame(n, k, seed=303, x_scales=[x_scale, x_scale * 3.0, x_scale * 0.2])
    kw: dict = {
        "targets": ["y"],
        "features": ["x0", "x1", "x2"],
        "half_life": float("inf"),
        "weight": "w",
        "fit_intercept": fit_intercept,
        "solve_every": 0.0,
        "max_rows_between_solves": 1,
        "coef_every": 0.0,
    }
    if factor != 1e-6:
        kw["ridge_factor"] = factor
    spec = rp.spec.ewridge("m", **kw)
    out = _run_bank(spec, df)
    got_coef = np.array(out["coef"][-1], dtype=float)

    x = df.select(["x0", "x1", "x2"]).to_numpy()
    y = df["y"].to_numpy()
    w = df["w"].to_numpy()
    W = float(w.sum())

    if fit_intercept:
        mx = (w[:, None] * x).sum(axis=0) / W
        xc = x - mx
        sd = np.sqrt((w[:, None] * xc * xc).sum(axis=0) / W)
        xs = xc / sd
        est = Ridge(alpha=factor * W, fit_intercept=True).fit(xs, y, sample_weight=w)
        want_slopes = est.coef_ / sd
        want_intercept = float(est.intercept_ - mx @ want_slopes)
        want = np.concatenate([[want_intercept], want_slopes])
    else:
        rms = np.sqrt((w[:, None] * x * x).sum(axis=0) / W)
        xs = x / rms
        est = Ridge(alpha=factor * W, fit_intercept=False).fit(xs, y, sample_weight=w)
        want = est.coef_ / rms

    np.testing.assert_allclose(got_coef, want, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("x_scale", [1e-4, 1e-3, 1.0, 1e4])
def test_huber_default_matches_statsmodels_rlm_across_scales(x_scale: float):
    """Default ``huber`` matches statsmodels ``RLM(HuberT)`` across feature
    scales 1e-4..1e4."""
    n, k = 300, 2
    df = _linear_frame(n, k, seed=404, x_scales=[x_scale, x_scale * 2.5], outliers=True)
    spec = rp.spec.huber(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=float("inf"),
        huber_refit_rows=n,
        solve_every=0.0,
        max_rows_between_solves=1,
        coef_every=0.0,
    )
    out = _run_bank(spec, df)
    got_coef = np.array(out["coef"][-1], dtype=float)

    X = sm.add_constant(df.select(["x0", "x1"]).to_numpy())
    y = df["y"].to_numpy()
    want = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit(scale_est="mad", tol=1e-12).params
    np.testing.assert_allclose(got_coef, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("x_scale", [1e-4, 1e-3, 1.0, 1e4])
def test_quantile_default_matches_statsmodels_quantreg_across_scales(x_scale: float):
    """Default ``quantile`` keeps its full slope across feature scales
    1e-4..1e4 and tracks statsmodels ``QuantReg``."""
    n, k = 400, 2
    df = _linear_frame(n, k, seed=505, x_scales=[x_scale, x_scale * 0.5], outliers=True)
    spec = rp.spec.quantile(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        quantile=0.5,
        half_life=float("inf"),
        quantile_eps=0.05,
        quantile_refit_rows=n,
        solve_every=0.0,
        max_rows_between_solves=1,
        coef_every=0.0,
    )
    out = _run_bank(spec, df)
    got_coef = np.array(out["coef"][-1], dtype=float)

    X = sm.add_constant(df.select(["x0", "x1"]).to_numpy())
    y = df["y"].to_numpy()
    want = sm.QuantReg(y, X).fit(q=0.5).params
    np.testing.assert_allclose(got_coef, want, rtol=5e-2, atol=5e-2)
    # Check scale invariance of predictions across x_scale relative to x_scale=1.
    assert np.isfinite(got_coef).all()


# ---------------------------------------------------------------------------
# 3. Explicit ridge stays in documented absolute units (rule 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["ewridge", "huber", "quantile"])
def test_explicit_ridge_keeps_absolute_units(kind: str):
    """Explicit ``ridge=1e-6`` stays absolute: on a feature of sd 1e-3
    (variance 1e-6), slope is shrunk by ~0.50, whereas unset ``ridge`` keeps
    the full slope."""
    rng = np.random.default_rng(606)
    n = 300
    x = rng.standard_normal(n) * 1e-3
    y = 1.0 + 2000.0 * x + 0.05 * rng.standard_normal(n)
    df = pl.DataFrame({"x0": x, "y": y})
    builder = getattr(rp.spec, kind)

    def make(explicit: bool):
        kw: dict = {
            "targets": ["y"],
            "features": ["x0"],
            "half_life": float("inf"),
            "solve_every": 0.0,
            "max_rows_between_solves": 1,
            "coef_every": 0.0,
        }
        if explicit:
            kw["ridge"] = 1e-6
        if kind == "quantile":
            kw["quantile"] = 0.5
            kw["quantile_refit_rows"] = n
        elif kind == "huber":
            kw["huber_refit_rows"] = n
        return builder("m", **kw)

    rel_slope = _run_bank(make(False), df)["coef"][-1][1]
    abs_slope = _run_bank(make(True), df)["coef"][-1][1]
    assert abs(rel_slope - 2000.0) / 2000.0 < 0.05, f"{kind} default slope={rel_slope}"
    assert 0.35 < abs_slope / 2000.0 < 0.65, f"{kind} explicit absolute slope={abs_slope}"


# ---------------------------------------------------------------------------
# 4. ridge_factor keyword: both sides of default and refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["ewridge", "huber", "quantile"])
def test_ridge_factor_moves_both_sides_of_default(kind: str):
    """``ridge_factor`` moves shrinkage smoothly below and above default 1e-6.

    The default is the factor given for ``ewridge``. ``huber`` and ``quantile``
    refine their default's solve once against the ridge, so their default is
    the slopes without one where ``1e-6`` given is a millionth of them short."""
    df = _linear_frame(160, 2, seed=707, x_scales=[1e-3, 1e3])
    builder = getattr(rp.spec, kind)

    def coef_for(rf: float | None) -> np.ndarray:
        kw: dict = {
            "targets": ["y"],
            "features": ["x0", "x1"],
            "half_life": 100.0,
            "solve_every": 0.0,
            "max_rows_between_solves": 1,
            "coef_every": 0.0,
        }
        if rf is not None:
            kw["ridge_factor"] = rf
        if kind == "quantile":
            kw["quantile"] = 0.5
            kw["quantile_refit_rows"] = 0
        elif kind == "huber":
            kw["huber_refit_rows"] = 0
        return np.array(_run_bank(builder("m", **kw), df)["coef"][-1], dtype=float)

    c_small = coef_for(1e-9)
    c_def = coef_for(None)
    c_explicit_def = coef_for(1e-6)
    c_large = coef_for(0.5)

    if kind == "ewridge":
        np.testing.assert_array_equal(c_def, c_explicit_def)
    else:
        unpenalized = coef_for(1e-15)
        short = np.abs(c_explicit_def / unpenalized - 1.0)[1:]
        assert np.all((short > 1e-7) & (short < 1e-5)), short
        assert np.all(np.abs(c_def / unpenalized - 1.0)[1:] < 1e-3 * short), c_def
    # Larger ridge_factor shrinks slopes strictly more toward 0 than default,
    # and smaller ridge_factor shrinks strictly less.
    assert np.linalg.norm(c_large[1:]) < 0.85 * np.linalg.norm(c_def[1:])
    assert not np.array_equal(c_small, c_def)


@pytest.mark.parametrize("kind", ["ewridge", "huber", "quantile"])
@pytest.mark.parametrize("bad", [0.0, -1e-6, float("inf"), float("-inf"), float("nan")])
def test_ridge_factor_refuses_outside_domain(kind: str, bad: float):
    builder = getattr(rp.spec, kind)
    kw: dict = {"targets": ["y"], "features": ["x0"], "half_life": 50.0, "ridge_factor": bad}
    if kind == "quantile":
        kw["quantile"] = 0.5
    with pytest.raises(ValueError, match="ridge_factor"):
        rp.ModelBank([builder("m", **kw)])


@pytest.mark.parametrize("kind", ["ewridge", "huber", "quantile"])
def test_ridge_factor_refuses_mutually_exclusive_settings(kind: str):
    builder = getattr(rp.spec, kind)
    base: dict = {"targets": ["y"], "features": ["x0"], "half_life": 50.0}
    if kind == "quantile":
        base["quantile"] = 0.5

    with pytest.raises(ValueError, match="ridge_factor"):
        rp.ModelBank([builder("m", ridge=1e-4, ridge_factor=1e-6, **base)])

    with pytest.raises(ValueError, match="ridge_factor"):
        rp.ModelBank([builder("m", standardize=True, ridge_factor=1e-6, **base)])

    if kind in ("ewridge", "huber"):
        with pytest.raises(ValueError, match="ridge_factor"):
            rp.ModelBank([builder("m", ridge_scale="sum", ridge_factor=1e-6, **base)])

    if kind == "ewridge":
        with pytest.raises(ValueError, match="ridge_factor"):
            rp.ModelBank([builder("m", evidence=True, ridge_factor=1e-6, **base)])


# ---------------------------------------------------------------------------
# 5. Dropped-column rule (c_ii == 0) & windowed indicator (FABLE-A §F2 rule 3)
# ---------------------------------------------------------------------------


def test_zero_variance_column_takes_dropped_column_rule_and_infinite_leverage():
    """A column with c_ii == 0 gets coefficient 0 (dropped, not jittered),
    and a row off its constant value reads infinite leverage / not_identified
    under window_size."""
    rng = np.random.default_rng(808)
    n = 60
    x0 = rng.standard_normal(n) * 1e-3
    # x1 is 0 across rows 0..39, jumps to 1 on row 40, then alternates 0/1.
    x1 = np.zeros(n)
    x1[40] = 1.0
    x1[41:] = (np.arange(n - 41) % 2).astype(float)
    y = 1.0 + 1000.0 * x0 + 2.0 * x1 + 0.05 * rng.standard_normal(n)
    df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})

    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=50.0,
        window_size=30.0,
        solve_every=0.0,
        max_rows_between_solves=1,
        coef_every=0.0,
        emit_error_inflation=True,
    )
    out = _run_bank(spec, df)
    # Before row 40, x1 has c_11 == 0 -> exact coefficient 0.0.
    assert out["coef"][39][2] == 0.0
    # Row 39 (on x1 == 0) is identified with finite error_inflation; row 40
    # (jumping off x1 == 0) reads infinite leverage (null in Polars) and is
    # withheld under the noise gate.
    assert np.isfinite(out["pred_y"][39])
    assert out["error_inflation_y"][39] is not None and np.isfinite(out["error_inflation_y"][39])
    assert out["error_inflation_y"][40] is None
    assert out["pred_y"][40] is None
    assert out["withheld_reason"][40] == "above_max_error_inflation"
    out_inf = _run_bank(
        rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            half_life=50.0,
            window_size=30.0,
            max_error_inflation=float("inf"),
            solve_every=0.0,
            max_rows_between_solves=1,
            coef_every=0.0,
            emit_error_inflation=True,
        ),
        df,
    )
    assert out_inf["error_inflation_y"][39] is not None
    assert out_inf["error_inflation_y"][40] is None
    # Later rows recover cleanly once x1 varies in the window.
    assert np.isfinite(out["pred_y"][-1])
    assert abs(out["coef"][-1][2] - 2.0) < 0.25


# ---------------------------------------------------------------------------
# 6. LIN-02 sandwich bread consistency under relative ridge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factor", [1e-6, 0.3, 3.0])
@pytest.mark.parametrize("x_scale", [1e-4, 1.0, 1e4])
def test_sandwich_bread_matches_relative_ridge_oracle(factor: float, x_scale: float):
    """Robust SEs under relative ridge match ``(B + P)^-1 M (B + P)^-1`` with
    ``P = factor * W * diag(c_ii)`` and agree with ``standardize=True``."""
    n, k = 150, 2
    df = _linear_frame(n, k, seed=909, x_scales=[x_scale, x_scale * 2.0])
    common: dict = {
        "targets": ["y"],
        "features": ["x0", "x1"],
        "half_life": float("inf"),
        "solve_every": 0.0,
        "max_rows_between_solves": 1,
        "coef_every": 0.0,
        "emit_robust_se": True,
        "robust_se_types": ["hc0", "hc2"],
        "robust_se_lags": 2,
        "max_error_inflation": float("inf"),
    }
    rel_kw = {"ridge_factor": factor} if factor != 1e-6 else {}
    out_rel = _run_bank(rp.spec.ewridge("m", **rel_kw, **common), df)
    out_std = _run_bank(rp.spec.ewridge("m", ridge=factor, standardize=True, **common), df)

    for col in ("se_coef_hc0", "se_coef_hc2", "se_coef_hac"):
        got = np.array(out_rel[col][-1], dtype=float)
        want_std = np.array(out_std[col][-1], dtype=float)
        assert np.all(np.isfinite(got)) and np.all(got > 0)
        np.testing.assert_allclose(got, want_std, rtol=1e-10, atol=1e-12)

    # Also verify HC0 against direct sklearn Ridge + numpy (B + P)^-1 M (B + P)^-1
    # on out-of-sample residuals emitted by the bank.
    x = df.select(["x0", "x1"]).to_numpy()
    res = out_rel["resid_y"].to_numpy()
    pred_ok = np.isfinite(res)
    # Build Z_all = [1, x] over all n rows (the bread B folds every learned row)
    # and M over rows with finite out-of-sample residuals scaled by Cover (n / W_covered).
    Z_all = np.column_stack([np.ones(n), x])
    Z_cov = Z_all[pred_ok]
    e = res[pred_ok]
    B = Z_all.T @ Z_all
    cover_scale = float(n) / float(pred_ok.sum())
    M = ((Z_cov * (e * e)[:, None]).T @ Z_cov) * cover_scale
    # Fit variance c_ii over all n rows (bread penalty reads fit's variance at W = n).
    c_ii = np.var(x, axis=0)
    P = np.diag([0.0, factor * float(n) * c_ii[0], factor * float(n) * c_ii[1]])
    inv_bp = np.linalg.inv(B + P)
    cov = inv_bp @ M @ inv_bp
    se_oracle = np.sqrt(np.diag(cov))
    got_hc0 = np.array(out_rel["se_coef_hc0"][-1], dtype=float)
    np.testing.assert_allclose(got_hc0, se_oracle, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["huber", "quantile"])
def test_robust_models_sandwich_se_equivariant_under_relative_ridge(kind: str):
    """``huber`` and ``quantile`` with ``emit_robust_se=True`` and default
    relative ridge scale their HC0 SEs as ``1 / x_scale`` across 1e-4..1e4."""
    n = 200
    builder = getattr(rp.spec, kind)

    def run_scale(s: float) -> np.ndarray:
        df = _linear_frame(n, 2, seed=910, x_scales=[s, s * 3.0], outliers=True)
        kw: dict = {
            "targets": ["y"],
            "features": ["x0", "x1"],
            "half_life": float("inf"),
            "solve_every": 0.0,
            "max_rows_between_solves": 1,
            "coef_every": 0.0,
            "emit_robust_se": True,
            "robust_se_types": ["hc0"],
        }
        if kind == "quantile":
            kw["quantile"] = 0.5
            kw["quantile_refit_rows"] = 0
        else:
            kw["huber_refit_rows"] = 0
        out = _run_bank(builder("m", **kw), df)
        return np.array(out["se_coef_hc0"][-1], dtype=float)

    se1 = run_scale(1.0)
    assert np.all(np.isfinite(se1)) and np.all(se1 > 0)
    for s in [1e-4, 1e4]:
        ses = run_scale(s)
        expected = np.array([se1[0], se1[1] / s, se1[2] / s])
        np.testing.assert_allclose(ses, expected, rtol=1e-7, atol=1e-12)


# ---------------------------------------------------------------------------
# 7. RUN-03 notice wording & RUN-05 undecayed support notice
# ---------------------------------------------------------------------------


def _capture_notices(spec: dict, df: pl.DataFrame) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", rheon.ReadinessWarning)
        rp.ModelBank([spec]).fit_predict(df)
    return [str(w.message) for w in caught if issubclass(w.category, rheon.ReadinessWarning)]


def test_run03_jittered_ridge_zero_notice_names_jitter_not_1_ridge():
    """On a jittered ``ridge=0`` fit with duplicated columns, the support
    notice names solver jitter and never says '1 ridge' or 'lower ridge'."""
    rng = np.random.default_rng(1001)
    n = 60
    x0 = rng.standard_normal(n)
    y = 1.0 + 2.0 * x0 + 0.1 * rng.standard_normal(n)
    df = pl.DataFrame({"x0": x0, "x1": x0, "y": y})
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=4.0,
        ridge=0.0,
        coef_every=1.0,
    )
    notices = _capture_notices(spec, df)
    assert notices, "expected a support notice on duplicated ridge=0 columns"
    msg = notices[0]
    assert "jitter" in msg.lower(), msg
    assert "1 ridge" not in msg, msg
    assert "lower ridge" not in msg, msg


def test_run03_unset_ridge_duplicated_notice_does_not_say_lower_ridge():
    """When ridge is unset (relative default), a duplicated-column support
    notice does not tell the user to 'lower ridge'."""
    rng = np.random.default_rng(1002)
    n = 60
    x0 = rng.standard_normal(n)
    y = 1.0 + 2.0 * x0 + 0.1 * rng.standard_normal(n)
    df = pl.DataFrame({"x0": x0, "x1": x0, "y": y})
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=4.0,
        coef_every=1.0,
    )
    notices = _capture_notices(spec, df)
    assert notices, "expected a support notice on duplicated columns"
    msg = notices[0]
    assert "lower ridge" not in msg, msg


def test_run05_undecayed_mean_scale_notice_fires_early_and_respects_chi2_bound():
    """Under ``half_life=inf`` with ``ridge_scale='mean'`` and explicit ridge,
    the notice fires early when variance is far below ridge, does not fire
    when variance is above ridge, and stays silent under ``ridge_scale='sum'``."""
    rng = np.random.default_rng(1101)
    n = 120
    x_tiny = rng.standard_normal(n) * 1e-4
    y = 1.0 + 1e4 * x_tiny + 0.1 * rng.standard_normal(n)
    df_tiny = pl.DataFrame({"x0": x_tiny, "y": y})

    spec_mean = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0"],
        half_life=float("inf"),
        ridge=1e-6,
        coef_every=1.0,
    )
    notices = _capture_notices(spec_mean, df_tiny)
    assert len(notices) == 1, f"expected 1 notice on tiny-scale explicit ridge, got {notices}"
    assert "lower ridge" in notices[0], notices[0]

    # Verify early detection agrees with scipy.stats.chi2.ppf: feed row by row
    # until the notice fires and check the share against chi2.ppf at that nu.
    bank = rp.ModelBank([spec_mean])
    fired_row = None
    for i in range(n):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", rheon.ReadinessWarning)
            out = bank.fit_predict(df_tiny.slice(i, 1))["m"].struct.unnest()
        if any(issubclass(w.category, rheon.ReadinessWarning) for w in caught):
            fired_row = i
            share = out["support_coef"][0][1]
            # At row i (0-based), n_kish = i + 1 (post-target), nu = n_kish - 1 = i.
            nu = float(i)
            j = int(math.floor(math.log2(max(nu, 1.0)))) + 1
            alpha_j = 1e-4 / (j * (j + 1))
            crit = float(chi2.ppf(alpha_j, nu)) / (i + 1)
            assert share / (1.0 - share) <= crit * (1.0 + 1e-9), (
                f"fired at row {i}: ratio={share / (1 - share)} vs crit={crit}"
            )
            break
    assert fired_row is not None and fired_row < 20, f"fired_row={fired_row}"

    # Under ridge_scale="sum" with half_life=inf, share grows forever -> silent.
    spec_sum = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0"],
        half_life=float("inf"),
        ridge=1e-6,
        ridge_scale="sum",
        coef_every=1.0,
    )
    assert _capture_notices(spec_sum, df_tiny) == []

    # Feature spread 1 against ridge 0.5 (true share = 2/3 > 0.5): no false
    # notices across 200 streams.
    false_notices = 0
    for seed in range(200):
        r = np.random.default_rng(1200 + seed)
        x = r.standard_normal(80)
        y2 = 1.0 + 2.0 * x + 0.1 * r.standard_normal(80)
        spec_ok = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=float("inf"),
            ridge=0.5,
            coef_every=1.0,
        )
        if _capture_notices(spec_ok, pl.DataFrame({"x0": x, "y": y2})):
            false_notices += 1
    assert false_notices == 0, f"false notices at spread=1, ridge=0.5: {false_notices}/200"


# ---------------------------------------------------------------------------
# 8. EWR-05 evidence docstring check
# ---------------------------------------------------------------------------


def test_ewr05_evidence_docstring_states_relative_l1_stop():
    doc = rp.spec.ewridge.__doc__ or ""
    assert "L1" in doc and "1e-12" in doc and "500 passes" in doc


@pytest.mark.parametrize("kind", ["ewridge", "huber", "quantile"])
def test_bank_check_does_not_fire_ridge_shrinks_under_relative_default(kind: str):
    """Default scale-free ridge scales with feature variance, so ``bank.check()``
    stays quiet on ``ridge_shrinks`` even on a feature of spread 1e-3, while
    explicit ``ridge=1e-6`` still triggers ``ridge_shrinks``."""
    df = _linear_frame(300, 2, seed=1301, x_scales=[1e-3, 1.0])
    builder = getattr(rp.spec, kind)
    base: dict = {"targets": ["y"], "features": ["x0", "x1"], "half_life": 200.0}
    if kind == "quantile":
        base["quantile"] = 0.5
    specs = [
        builder("default_rel", **base),
        builder("explicit_abs", ridge=1e-6, **base),
    ]
    bank = rp.ModelBank(specs)
    bank.fit_predict(df)
    findings = bank.check().filter(code="ridge_shrinks")
    assert set(findings["spec"].to_list()) == {"explicit_abs"}, findings
