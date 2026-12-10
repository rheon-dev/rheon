"""`expectile`'s ``standardize`` (docs/PLAN.md task 607): ``True``, the
default, is the fit the model always made, its ridge in each feature's own
spread; ``False`` is the ridge in the features' raw squared units. Held to
:func:`ewridge` at one half, where this model's ridge is half of
``ewridge``'s for the same fit, and to scikit-learn's ``Ridge`` on a
window's rows at the sides the fit puts them on.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import Ridge

from rheon import polars as rp

TIER = "essential"
INF = float("inf")


def design(n: int, seed: int, scale: float = 1.0, shift: float = 0.0) -> pl.DataFrame:
    """Two features of different spreads, a target on a line with skewed
    noise; the first feature scaled and shifted as asked."""
    rng = np.random.default_rng([607, 1, seed])
    x0 = rng.standard_normal(n)
    x1 = 0.05 * rng.standard_normal(n) + 2.0
    y = 1.0 + 0.8 * x0 + 9.0 * x1 + rng.exponential(1.0, n)
    return pl.DataFrame({"x0": scale * x0 + shift, "x1": x1, "y": y})


def preds(s: dict, df: pl.DataFrame) -> np.ndarray:
    out = rp.ModelBank([s]).fit_predict(df).select("m").unnest("m")
    return out["pred_y"].fill_null(np.nan).to_numpy()


def expectile(**kw: object) -> dict:
    kw = {"targets": ["y"], "features": ["x0", "x1"], "min_weight": 0.0, **kw}
    return rp.spec.expectile("m", **kw)


@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize("intercept", [True, False])
def test_at_one_half_the_ridge_is_half_of_ewridges(standardize, intercept):
    """At ``expectile=0.5`` every side weighs 1/2, so the loss is half the
    least squares' and the penalty is not: this model at ``ridge=r`` is
    ``ewridge``'s fit at ``ridge=2r``, the same ``standardize``, solved on
    every row. Not at ``ridge=r``: the predictions there differ."""
    df = design(600, 1)
    r, h = 0.4, 150.0
    common = dict(half_life=h, fit_intercept=intercept)
    got = preds(
        expectile(expectile=0.5, ridge=r, standardize=standardize, refit_rows=0, **common), df
    )
    for factor, same in ((2.0, True), (1.0, False)):
        ew = rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            ridge=factor * r,
            standardize=standardize,
            solve_every=0.0,
            min_weight=0.0,
            **common,
        )
        want = preds(ew, df)
        close = np.allclose(got[50:], want[50:], rtol=1e-9, atol=1e-9)
        assert close == same, (factor, np.max(np.abs(got[50:] - want[50:])))


@pytest.mark.parametrize("tau", [0.2, 0.85])
def test_unstandardized_the_window_is_sklearns_ridge_at_its_sides(tau):
    """Under ``standardize=False`` a window's fit minimises ``Σ a(r) r² +
    ridge V |slopes|²``, ``V`` the rows' weight: at the sides its own fit
    puts the rows on, scikit-learn's ``Ridge(alpha=ridge * V)`` with the
    side weights, the intercept unpenalized."""
    df = design(200, 2)
    r, w = 0.3, 80
    out = rp.ModelBank(
        [expectile(expectile=tau, ridge=r, standardize=False, half_life=INF, window_rows=w)]
    )
    out.fit(df)
    coef = out.coef()["coef"].to_numpy()
    X = df.select("x0", "x1").to_numpy()[-w:]
    y = df["y"].to_numpy()[-w:]
    a = np.where(y - (coef[0] + X @ coef[1:]) > 0, tau, 1 - tau)
    ridge = Ridge(alpha=r * w, fit_intercept=True, solver="cholesky", tol=1e-14)
    ridge.fit(X, y, sample_weight=a)
    want = np.concatenate([[ridge.intercept_], ridge.coef_])
    np.testing.assert_allclose(coef, want, rtol=1e-9, atol=1e-11)


def test_true_is_the_default_to_the_bit():
    """``standardize=True`` given and left out are one spec and one output,
    every field; and the spec reports only what differs from the default."""
    df = design(400, 3)
    kw = dict(expectile=0.9, ridge=0.2, half_life=100.0)
    a = rp.ModelBank([expectile(**kw)]).fit_predict(df)
    b = rp.ModelBank([expectile(standardize=True, **kw)]).fit_predict(df)
    assert a.equals(b, null_equal=True)
    assert "standardize" not in expectile(**kw)["model"]
    assert expectile(standardize=False, **kw)["model"]["standardize"] is False


@pytest.mark.parametrize("standardize", [True, False])
def test_only_the_standardized_fit_is_free_of_a_features_units(standardize):
    """The fit of ``1000 x`` and of ``x + 50`` predicts as the fit of ``x``
    under ``standardize=True``, within the conditioning's digits, and not
    under ``False``, where a ridge in raw units weighs a slope by its
    feature's scale."""
    kw = dict(expectile=0.8, ridge=0.5, half_life=200.0, standardize=standardize)
    base = preds(expectile(**kw), design(500, 4))
    for scale, shift in ((1000.0, 0.0), (1.0, 50.0)):
        moved = preds(expectile(**kw), design(500, 4, scale, shift))
        gap = float(np.max(np.abs(moved[50:] - base[50:])))
        if standardize:
            assert gap < 1e-7, (scale, shift, gap)
        elif shift == 0.0:
            assert gap > 1e-3, (scale, gap)
        else:
            # A shift moves the intercept alone: unpenalized, it absorbs it.
            assert gap < 1e-7, (shift, gap)
