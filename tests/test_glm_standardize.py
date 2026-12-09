"""`glm`'s ``standardize`` (docs/PLAN.md task 607): what each slope's
penalty ``R s_i`` is measured in. ``True`` (the builder's default) the
feature's spread about its mean, ``False`` the raw units, ``None`` the first
release's mean square about 0. Each held to scikit-learn's penalized GLMs on
the refit's rows, where the fit is the batch fit: on ``StandardScaler``'s
columns mapped back for ``True``, on the raw columns for ``False``, and on
the columns over their root mean square for ``None``. Then what each is free
of, a feature's scale and its level, and a feature with no spread yet.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import GammaRegressor, PoissonRegressor, TweedieRegressor
from sklearn.preprocessing import StandardScaler

from rheon import polars as rp

TIER = "essential"
INF = float("inf")
R = 2.0


def design(family: str, n: int, seed: int, scale: float = 1.0, shift: float = 0.0) -> pl.DataFrame:
    """Two features far from 0 against their spreads (so the mean square and
    the spread differ), weights, and a target of the family on the log
    link; the first feature scaled and shifted as asked."""
    rng = np.random.default_rng([607, 2, seed])
    x0 = rng.standard_normal(n)
    x1 = 3.0 + 0.5 * rng.standard_normal(n)
    mu = np.exp(0.2 + 0.3 * x0 + 0.25 * (x1 - 3.0))
    if family == "poisson":
        y = rng.poisson(mu).astype(float)
    elif family == "gamma":
        y = rng.gamma(2.0, mu / 2.0)
    else:
        n_ = rng.poisson(mu**0.5 / 1.0)
        y = np.where(n_ > 0, rng.gamma(np.maximum(n_, 1) * 1.0, mu**0.5), 0.0)
    w = rng.uniform(0.5, 2.0, n)
    return pl.DataFrame({"x0": scale * x0 + shift, "x1": x1, "y": y, "w": w})


def spec(family: str, standardize: bool | None, **kw: object) -> dict:
    kw = {
        "targets": ["y"],
        "features": ["x0", "x1"],
        "family": family,
        "ridge": R,
        "half_life": INF,
        "weight": "w",
        "min_weight": 0.0,
        "standardize": standardize,
        **kw,
    }
    return rp.spec.glm("m", **kw)


def coef_after(s: dict, df: pl.DataFrame) -> np.ndarray:
    bank = rp.ModelBank([s])
    bank.fit(df)
    return bank.coef()["coef"].to_numpy()


def sklearn_of(family: str, alpha: float):
    common = dict(alpha=alpha, solver="newton-cholesky", tol=1e-12, max_iter=500)
    if family == "poisson":
        return PoissonRegressor(**common)
    if family == "gamma":
        return GammaRegressor(**common)
    return TweedieRegressor(power=1.5, link="log", **common)


def batch(family: str, df: pl.DataFrame, standardize: bool | None) -> np.ndarray:
    """The penalized fit ``Σ w d(y, μ)/2 + Σ R s_i β_i²/2`` by scikit-learn,
    whose objective is ``Σ w d / (2 Σ w) + alpha |γ|²/2``: ``alpha = R / Σ
    w`` on columns ``z_i = (x_i − c_i) / d_i`` with ``d_i² = s_i``, mapped
    back to ``β_i = γ_i / d_i``."""
    X = df.select("x0", "x1").to_numpy()
    y, w = df["y"].to_numpy(), df["w"].to_numpy()
    if standardize is True:
        sc = StandardScaler().fit(X, sample_weight=w)
        c, d = sc.mean_, sc.scale_
    elif standardize is False:
        c, d = np.zeros(2), np.ones(2)
    else:
        c, d = np.zeros(2), np.sqrt(np.average(X * X, axis=0, weights=w))
    m = sklearn_of(family, R / w.sum()).fit((X - c) / d, y, sample_weight=w)
    slopes = m.coef_ / d
    return np.concatenate([[m.intercept_ - slopes @ c], slopes])


@pytest.mark.parametrize("family", ["poisson", "gamma", "tweedie"])
@pytest.mark.parametrize("standardize", [True, False, None])
def test_the_refit_is_scikit_learns_penalized_fit(family, standardize):
    """On the row its buffer fills, the fit is the penalized batch fit of
    the first ``refit_rows`` rows under the penalty ``standardize`` names."""
    n = 400
    df = design(family, n, 1)
    kw = {"var_power": 1.5} if family == "tweedie" else {}
    coef = coef_after(spec(family, standardize, refit_rows=n, **kw), df)
    want = batch(family, df, standardize)
    np.testing.assert_allclose(coef, want, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("standardize", [True, False, None])
def test_what_each_penalty_is_free_of(standardize):
    """At the refit's batch fit, ``True`` is free of a feature's scale and
    of its level, ``None`` of its scale alone and ``False`` of its level
    alone (the intercept, not penalized, takes a shift): each to the digits
    the uncentred Gram keeps, which fall as ``(shift / spread)²``; and
    moved where it is not free."""
    n = 400

    def fit(**kw: float) -> np.ndarray:
        return coef_after(spec("poisson", standardize, refit_rows=n), design("poisson", n, 2, **kw))

    base = fit()
    scale_gap = abs(fit(scale=1000.0)[1] * 1000.0 - base[1]) / abs(base[1])
    if standardize is False:
        assert scale_gap > 1e-5, scale_gap
    else:
        assert scale_gap < 1e-10, scale_gap
    for shift, tol in ((10.0, 1e-12), (1e4, 1e-10)):
        gap = float(np.max(np.abs(fit(shift=shift)[1:] - base[1:]) / np.abs(base[1:])))
        if standardize is None:
            assert gap > 1e-3, (shift, gap)
        else:
            assert gap < tol, (shift, gap)


@pytest.mark.parametrize("standardize", [True, False])
def test_the_one_pass_keeps_the_batch_fits_invariance_to_its_digits(standardize):
    """The one pass after the refit: scale-free under ``True`` to 1e-9, and
    shift-free at ``10⁴`` spreads to ``1e-4`` of a coefficient under
    ``True`` (measured 3.4e-5: the re-solve at a moved penalty holds the
    intercept toward where it stands, which a shift moves) and to ``1e-7``
    under ``False`` (3.8e-8, the uncentred Gram's digits)."""
    n = 3000

    def fit(**kw: float) -> np.ndarray:
        return coef_after(
            spec("poisson", standardize, refit_rows=200), design("poisson", n, 2, **kw)
        )

    base = fit()
    if standardize:
        assert abs(fit(scale=1000.0)[1] * 1000.0 - base[1]) / abs(base[1]) < 1e-9
    gap = float(np.max(np.abs(fit(shift=1e4)[1:] - base[1:]) / np.abs(base[1:])))
    assert gap < (1e-4 if standardize else 1e-7), gap


@pytest.mark.parametrize("varies_from", [None, 150])
def test_a_feature_with_no_spread_yet_takes_the_unit_penalty(varies_from):
    """A feature constant over the refit's rows has no spread: its slope
    takes the unit penalty ``R`` and, beside an unpenalized intercept, 0,
    as scikit-learn's ``StandardScaler`` (a scale of 1) gives. Once it has
    varied inside them the spread is its own, and the fit scikit-learn's on
    the standardized columns. Both sides of the switch, the one pass
    finite after it."""
    n = 300
    df = design("poisson", n, 3)
    x1 = np.full(n, 3.0)
    if varies_from is not None:
        x1[varies_from:] = 3.0 + 0.5 * np.random.default_rng(7).standard_normal(n - varies_from)
    df = df.with_columns(x1=pl.Series(x1))
    coef = coef_after(spec("poisson", True, refit_rows=n), df)
    want = batch("poisson", df, True)
    np.testing.assert_allclose(coef, want, rtol=1e-7, atol=1e-9)
    if varies_from is None:
        assert coef[2] == pytest.approx(0.0, abs=1e-12)
    late = design("poisson", 600, 4).with_columns(
        x1=pl.Series(np.concatenate([np.full(300, 3.0), 3.0 + np.linspace(-1, 1, 300)]))
    )
    out = rp.ModelBank([spec("poisson", True, refit_rows=0)]).fit_predict(late)
    pred = out.select("m").unnest("m")["pred_y"].to_numpy()
    assert np.isfinite(pred[50:]).all()


def test_the_builders_default_is_true_and_none_leaves_the_key_out():
    """The builder writes ``standardize=True`` unless told otherwise; ``None``
    is the key left out, the first release's form, which a dict spec
    without it means too, to the bit."""
    assert spec("poisson", True)["model"]["standardize"] is True
    assert (
        rp.spec.glm("m", targets=["y"], features=["x0"], half_life=INF)["model"]["standardize"]
        is True
    )
    assert "standardize" not in spec("poisson", None)["model"]
    df = design("poisson", 500, 5)
    a = rp.ModelBank([spec("poisson", None)]).fit_predict(df)
    s = spec("poisson", True)
    del s["model"]["standardize"]
    b = rp.ModelBank([s]).fit_predict(df)
    assert a.equals(b, null_equal=True)
    c = rp.ModelBank([spec("poisson", True)]).fit_predict(df)
    assert not a.equals(c)
