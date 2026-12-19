"""The robust sandwich's bread is the matrix the fit inverts (review 1211,
LIN-02; FABLE-A F3): ``(B + P)⁻¹ M (B + P)⁻¹``, ``P`` the fit's penalty in
the bread's units, the units of a sum over rows at the sandwich's own
weights.

Each case is the definition by hand -- ``B = X'ΩX``, ``P`` as the fit adds
it, the meat statsmodels' ``S_hac_simple`` at ``nlags = 0`` over the scores
``ω e x`` of the bank's out-of-sample residuals -- and, where scikit-learn
fits the same penalized estimator (``Ridge`` with ``alpha = ridge · Σω`` and
the rows' weights), the coefficients are checked against it first, so the
``P`` the test writes is the fit's own and not one the test made up.

Before this change the bread had no ``P``: 1.3 to 13 times the coefficients'
spread at ridge 0.03 to 3, and no standard error at all where ``B`` alone does
not factor (a duplicated column)."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from sklearn.linear_model import Ridge
from statsmodels.stats.sandwich_covariance import S_hac_simple

from reference import own_size_after, resize_due
from rheon import polars as rp

TIER = "essential"


def _rows(n: int, seed: int) -> pl.DataFrame:
    """Two features away from zero, of unequal spread, and a residual whose
    spread grows with the first."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2)) * np.array([1.0, 3.0]) + np.array([3.0, -1.0])
    e = rng.normal(size=n) * (0.5 + np.abs(x[:, 0] - 3.0))
    y = 0.5 + x @ np.array([1.0, -0.4]) + e
    w = rng.uniform(0.5, 1.5, size=n)
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y, "w": w})


def _last(col: pl.Series) -> np.ndarray:
    return np.array(col.drop_nulls()[-1].to_list(), dtype=float)


def _omega(w: np.ndarray, half_life: float) -> np.ndarray:
    n = w.size
    age = np.arange(n)[::-1]
    return w * (0.5 ** (age / half_life))


def _sandwich(
    X: np.ndarray, resid: np.ndarray, omega: np.ndarray, ready: np.ndarray, pen: np.ndarray
) -> np.ndarray:
    """``sqrt(diag((B + P)⁻¹ S (B + P)⁻¹))`` with the meat over the folded
    rows at its share of the squared weight, as the bank's coverage reads
    it (``tests/test_second_opinion_diagnostics.py``'s sandwich test)."""
    keep = np.isfinite(resid) & ready & (omega > 0)
    bi = np.linalg.inv((X * omega[:, None]).T @ X + pen)
    share = np.sum(omega**2) / np.sum(omega[keep] ** 2)
    S = S_hac_simple(X[keep] * (omega[keep] * resid[keep])[:, None], nlags=0)
    return np.sqrt(np.diag(bi @ S @ bi) * share)


def _run(spec: Any, df: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([spec]).fit_predict(df).unnest("m")


def _ready(out: pl.DataFrame) -> np.ndarray:
    return out["settled_frac"].fill_null(1.0).fill_nan(1.0).to_numpy() >= 0.95


_KW: dict[str, Any] = {
    "targets": ["y"],
    "features": ["x0", "x1"],
    "weight": "w",
    "emit_robust_se": True,
    "coef_every": 0,
    "max_rows_between_solves": 1,
}


@pytest.mark.parametrize("ridge", [0.03, 0.3, 3.0])
@pytest.mark.parametrize("half_life", [float("inf"), 150.0])
def test_the_mean_ridge_is_ridge_times_the_breads_weight_on_the_slopes(ridge, half_life):
    df = _rows(900, 1211)
    out = _run(rp.spec.ewridge("m", ridge=ridge, half_life=half_life, **_KW), df)
    X = sm.add_constant(df.select("x0", "x1").to_numpy())
    om = _omega(df["w"].to_numpy(), half_life)
    W = om.sum()
    fit = Ridge(alpha=ridge * W).fit(X[:, 1:], df["y"].to_numpy(), sample_weight=om)
    np.testing.assert_allclose(
        _last(out["coef"]), [fit.intercept_, *fit.coef_], rtol=1e-7, atol=1e-9
    )
    pen = np.diag([0.0, ridge * W, ridge * W])
    want = _sandwich(X, out["resid_y"].to_numpy(), om, _ready(out), pen)
    np.testing.assert_allclose(_last(out["se_coef_hc0"]), want, rtol=1e-8)


def test_standardize_penalizes_each_slope_at_its_variance():
    ridge, half_life = 0.3, 150.0
    df = _rows(900, 1212)
    out = _run(rp.spec.ewridge("m", ridge=ridge, standardize=True, half_life=half_life, **_KW), df)
    X = sm.add_constant(df.select("x0", "x1").to_numpy())
    om = _omega(df["w"].to_numpy(), half_life)
    W = om.sum()
    mean = (om[:, None] * X[:, 1:]).sum(axis=0) / W
    var = (om[:, None] * (X[:, 1:] - mean) ** 2).sum(axis=0) / W
    pen = np.diag([0.0, *(ridge * W * var)])
    y = df["y"].to_numpy()
    xc = X[:, 1:] - mean
    yc = y - (om * y).sum() / W
    slopes = np.linalg.solve((xc * om[:, None]).T @ xc + pen[1:, 1:], (xc * om[:, None]).T @ yc)
    np.testing.assert_allclose(_last(out["coef"])[1:], slopes, rtol=1e-7)
    want = _sandwich(X, out["resid_y"].to_numpy(), om, _ready(out), pen)
    np.testing.assert_allclose(_last(out["se_coef_hc0"]), want, rtol=1e-8)


def test_through_the_origin_the_weight_is_the_sandwichs_own():
    ridge, half_life = 0.3, 150.0
    df = _rows(900, 1213)
    out = _run(
        rp.spec.ewridge("m", ridge=ridge, half_life=half_life, fit_intercept=False, **_KW), df
    )
    X = df.select("x0", "x1").to_numpy()
    om = _omega(df["w"].to_numpy(), half_life)
    W = om.sum()
    fit = Ridge(alpha=ridge * W, fit_intercept=False).fit(X, df["y"].to_numpy(), sample_weight=om)
    np.testing.assert_allclose(_last(out["coef"]), fit.coef_, rtol=1e-7)
    want = _sandwich(X, out["resid_y"].to_numpy(), om, _ready(out), ridge * W * np.eye(2))
    np.testing.assert_allclose(_last(out["se_coef_hc0"]), want, rtol=1e-8)


def test_a_memory_of_its_own_reads_the_penalty_at_its_weight():
    """``robust_se_half_life=40`` beside a fit at 150: the bread, the meat and
    the penalty's weight are all the sandwich's, at 40."""
    ridge = 0.3
    df = _rows(900, 1214)
    out = _run(
        rp.spec.ewridge("m", ridge=ridge, half_life=150.0, robust_se_half_life=40.0, **_KW), df
    )
    X = sm.add_constant(df.select("x0", "x1").to_numpy())
    om = _omega(df["w"].to_numpy(), 40.0)
    W = om.sum()
    pen = np.diag([0.0, ridge * W, ridge * W])
    want = _sandwich(X, out["resid_y"].to_numpy(), om, _ready(out), pen)
    np.testing.assert_allclose(_last(out["se_coef_hc0"]), want, rtol=1e-8)


def test_the_sum_scale_penalizes_every_coefficient_as_given():
    """``ridge_scale="sum"``: the ridge as given, in rows of the rows' mean
    weight ``m`` (task 788), the intercept penalized too, which in the frame
    the sums are kept in (about the first row) is no longer diagonal; at no
    decay nothing of it fades."""
    ridge = 50.0
    df = _rows(600, 1215)
    out = _run(
        rp.spec.ewridge("m", ridge=ridge, ridge_scale="sum", half_life=float("inf"), **_KW), df
    )
    X = sm.add_constant(df.select("x0", "x1").to_numpy())
    om = df["w"].to_numpy()
    y = df["y"].to_numpy()
    pen = ridge * float(om[om > 0].mean()) * np.eye(3)
    beta = np.linalg.solve((X * om[:, None]).T @ X + pen, (X * om[:, None]).T @ y)
    np.testing.assert_allclose(_last(out["coef"]), beta, rtol=1e-7)
    want = _sandwich(X, out["resid_y"].to_numpy(), om, _ready(out), pen)
    np.testing.assert_allclose(_last(out["se_coef_hc0"]), want, rtol=1e-8)


@pytest.mark.parametrize("half_life", [float("inf"), 200.0])
def test_rls_reads_what_is_left_of_its_prior(half_life):
    """``rls``: ``δ · p · s``, ``p`` the product of the decays its prior has
    aged by and ``s`` the rows' mean weight its factor's prior was last sized
    at (task 788, :func:`reference.resize_due`), the intercept penalized with
    the slopes."""
    delta = 5.0
    df = _rows(900, 1216)
    kw = {k: v for k, v in _KW.items() if k != "max_rows_between_solves"}
    out = _run(rp.spec.rls("m", delta=delta, half_life=half_life, **kw), df)
    X = sm.add_constant(df.select("x0", "x1").to_numpy())
    om = _omega(df["w"].to_numpy(), half_life)
    # The first row has no step to decay over.
    p = 0.5 ** ((df.height - 1) / half_life)
    lam, t, held, mean, sized = 0.5 ** (1.0 / half_life), 1.0, 0.0, 1.0, 1.0
    first = True
    for i, wi in enumerate(df["w"].to_numpy()):
        step = lam if i else 1.0
        t, aged = step * t, step * held
        held = aged + wi
        if wi > 0.0:
            mean = own_size_after(mean, aged, wi)
            if first or resize_due(delta, t, mean, sized, held / mean):
                sized = mean
            first = False
    pen = delta * p * sized * np.eye(3)
    y = df["y"].to_numpy()
    beta = np.linalg.solve((X * om[:, None]).T @ X + pen, (X * om[:, None]).T @ y)
    np.testing.assert_allclose(_last(out["coef"]), beta, rtol=1e-7)
    want = _sandwich(X, out["resid_y"].to_numpy(), om, _ready(out), pen)
    np.testing.assert_allclose(_last(out["se_coef_hc0"]), want, rtol=1e-8)


def test_huber_reads_the_ridge_beside_its_own_bread():
    """At ``huber_delta = inf`` Huber cuts nothing and its bread is the
    least-squares one: the same ``P`` as ``ewridge``'s. Huber folds its first
    rows as its scale allows, so even at ``ridge = 1e-12`` its standard errors
    part from this definition by up to 1.4e-3 (measured 2026-12-12); held at
    3e-3, where the bread without ``P`` reads the first slope's 21% away."""
    ridge = 0.3
    df = _rows(900, 1217)
    out = _run(
        rp.spec.huber("m", ridge=ridge, huber_delta=float("inf"), half_life=float("inf"), **_KW),
        df,
    )
    X = sm.add_constant(df.select("x0", "x1").to_numpy())
    om = df["w"].to_numpy()
    W = om.sum()
    pen = np.diag([0.0, ridge * W, ridge * W])
    got = _last(out["se_coef_hc0"])
    want = _sandwich(X, out["resid_y"].to_numpy(), om, _ready(out), pen)
    np.testing.assert_allclose(got, want, rtol=3e-3)
    bare = _sandwich(X, out["resid_y"].to_numpy(), om, _ready(out), 0.0 * pen)
    assert abs(got[1] / bare[1] - 1.0) > 0.1, got / bare


def test_a_duplicated_column_has_standard_errors_under_a_ridge():
    """``B`` alone does not factor; ``B + P`` does, and the ridge fit is
    determined, so its standard errors are there."""
    df = _rows(400, 1218).with_columns(x1=pl.col("x0"))
    out = _run(rp.spec.ewridge("m", ridge=0.3, half_life=float("inf"), **_KW), df)
    se = _last(out["se_coef_hc0"])
    assert np.all(np.isfinite(se)) and np.all(se > 0), se


def test_lrv01_quantile_ridge_se_matches_empirical_slope_sd_and_scales_with_target():
    """LRV-01 (closes LIN-02): beside a ``quantile`` fit with material ridge,
    the bread's penalty enters ``B + P`` directly in Gram units (no double
    division by band width and residual density), so ``se_coef_hc0`` matches
    the empirical Monte Carlo slope SD across ``ridge`` and scales linearly
    with the target."""
    rng = np.random.default_rng(1219)
    n_streams, n = 100, 500
    x0 = rng.standard_normal(n_streams * n)
    x1 = rng.standard_normal(n_streams * n)
    e = rng.standard_normal(n_streams * n)
    y = 0.5 + 1.0 * x0 - 0.5 * x1 + e
    g = np.repeat(np.arange(n_streams, dtype=np.int32), n)
    df = pl.DataFrame({"g": g, "x0": x0, "x1": x1, "y": y})

    for ridge in (1e-6, 0.05, 0.2, 0.5):
        spec = rp.spec.quantile(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            quantile=0.25,
            ridge=ridge,
            half_life=float("inf"),
            group="g",
            emit_robust_se=True,
            coef_every=0,
            max_rows_between_solves=1,
        )
        out = _run(spec, df)
        last = out.group_by("g", maintain_order=True).last()
        slopes = np.array([c[1] for c in last["coef"].to_list()], dtype=float)
        ses = np.array([s[1] for s in last["se_coef_hc0"].to_list()], dtype=float)
        emp_sd = float(np.std(slopes, ddof=1))
        med_se = float(np.median(ses))
        ratio = med_se / emp_sd
        assert 0.75 <= ratio <= 1.45, (ridge, med_se, emp_sd, ratio)

    # Target-scale equivariance under material ridge (y -> 100 * y)
    df1 = _rows(600, 1220)
    df100 = df1.with_columns((pl.col("y") * 100.0).alias("y"))
    qspec = rp.spec.quantile(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        quantile=0.25,
        ridge=0.2,
        half_life=float("inf"),
        emit_robust_se=True,
        coef_every=0,
        max_rows_between_solves=1,
    )
    se1 = _last(_run(qspec, df1)["se_coef_hc0"])
    se100 = _last(_run(qspec, df100)["se_coef_hc0"])
    np.testing.assert_allclose(se100 / se1, 100.0, rtol=1e-3)
