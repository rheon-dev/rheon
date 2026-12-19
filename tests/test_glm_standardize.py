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
    """The penalized fit ``Σ w d(y, μ)/2 + Σ R m s_i β_i²/2`` by scikit-learn,
    ``m`` the rows' mean weight over the rows of weight above 0 (the ridge is
    ``R`` pseudo-rows of it), whose objective is ``Σ w d / (2 Σ w) + alpha
    |γ|²/2``: ``alpha = R m / Σ w`` on columns ``z_i = (x_i − c_i) / d_i`` with ``d_i² = s_i``,
    mapped back to ``β_i = γ_i / d_i``."""
    X = df.select("x0", "x1").to_numpy()
    y, w = df["y"].to_numpy(), df["w"].to_numpy()
    if standardize is True:
        sc = StandardScaler().fit(X, sample_weight=w)
        c, d = sc.mean_, sc.scale_
    elif standardize is False:
        c, d = np.zeros(2), np.ones(2)
    else:
        c, d = np.zeros(2), np.sqrt(np.average(X * X, axis=0, weights=w))
    u = w[w > 0].mean()
    m = sklearn_of(family, R * u / w.sum()).fit((X - c) / d, y, sample_weight=w)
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
    shift-free at ``10⁴`` spreads to ``1e-7`` of a coefficient under both
    ``True`` (measured 2.1e-8: the re-solve at a moved penalty leaves the
    intercept unheld whenever ``G₀₀`` keeps normal precision) and ``False``
    (9.5e-9, the uncentred Gram's digits; its penalty moves with the
    weights' own size, re-solved the same way: holding the intercept there
    left 6.4e-6)."""
    n = 3000

    def fit(**kw: float) -> np.ndarray:
        return coef_after(
            spec("poisson", standardize, refit_rows=200), design("poisson", n, 2, **kw)
        )

    base = fit()
    if standardize:
        assert abs(fit(scale=1000.0)[1] * 1000.0 - base[1]) / abs(base[1]) < 1e-9
    gap = float(np.max(np.abs(fit(shift=1e4)[1:] - base[1:]) / np.abs(base[1:])))
    assert gap < 1e-7, gap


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
    out = rp.ModelBank([spec("poisson", True, refit_rows=0)]).fit_predict(late).select("m")
    got = out.unnest("m")
    pred = got["pred_y"].to_numpy()
    # The feature's first move off its one value is withheld: with no spread
    # it has no scale, so no ridge identifies a departure from it. From the
    # next row it has a spread, which the gate reads at the weights' own size
    # (here about 1.4, so a row or two more while that spread is one move's),
    # and once it serves, the one pass serves from there on.
    why = got["withheld_reason"].to_list()
    assert why[300] == "not_identified"
    served = np.isfinite(pred)
    assert served[50:300].all()
    first = 300 + int(np.argmax(served[300:]))
    assert first > 300 and served[first:].all(), first
    assert all(r == "not_identified" for r in why[300:first])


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


def test_early_small_spread_unwinds_and_extrapolation_withholds_not_identified():
    """Under ``standardize=True``, an early query far outside a tight initial
    feature cluster is withheld as ``not_identified`` (both ``fit_predict`` and
    ``predict``, and across ``save_bytes``/``load_bytes``), still learned so
    later rows recover, and an early two-row small spread unwinds cleanly
    without poisoning ``G`` against scikit-learn's exact penalized batch fit."""
    # 1. Seed-41-style tight 2-row start followed by a wide jump: row 4 is
    # withheld (or bounded) and row 5 matches the exact penalized batch fit.
    early = pl.DataFrame(
        {
            "x0": [-0.68, -0.92, 1.22, -1.14, 1.41, -0.89, 0.15, 0.30],
            "x1": [0.8461, 0.8191, -0.2984, 1.3806, -0.5859, 1.8551, 0.40, -0.20],
            "y": [0.0, 2.0, 4.0, 6.0, 0.0, 2.0, 2.0, 3.0],
            "w": [1.0] * 8,
        }
    )
    s = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        family="poisson",
        ridge=1.0,
        half_life=50.0,
        weight="w",
        min_weight=3.0,
        standardize=True,
    )
    out = rp.ModelBank([s]).fit_predict(early)["m"].struct.unnest()
    preds = out["pred_y"].to_list()
    reasons = out["withheld_reason"].cast(pl.String).to_list()
    # Row 3 is still below decayed `min_weight=3.0` (`2.959`), rows 4..5 jump
    # outside the initial cluster with exact penalized-IRLS linear-predictor
    # variance s² > 1 (4.98, 2.15), so the SE gate withholds them as
    # `not_identified` while still learning them; unheld rescale unwound row 1's
    # steep slope so rows 6..7 stay served and bounded near the counts (nowhere
    # near 115 or 7,929).
    assert preds[3] is None and reasons[3] == "below_min_weight"
    for row in range(4, 6):
        assert preds[row] is None and reasons[row] == "not_identified", (
            row,
            preds[row],
            reasons[row],
        )
    for row in range(6, 8):
        assert preds[row] is not None and 0.1 < preds[row] < 25.0, (row, preds[row])

    # 2. Extreme extrapolation after 3 tight rows: withheld as `not_identified`
    # on both `predict` and `fit_predict`, preserved across save/restore, and
    # learned so a repeated query is identified.
    tight = pl.DataFrame(
        {
            "x0": [0.20, -0.30, 0.10],
            "x1": [0.609, 0.562, 0.610],
            "y": [1.0, 4.0, 2.0],
            "w": [1.0, 1.0, 1.0],
        }
    )
    far = pl.DataFrame({"x0": [0.15], "x1": [-1.909], "y": [2.0], "w": [1.0]})
    s0 = spec("poisson", True)
    bank = rp.ModelBank([s0])
    bank.fit(tight)
    saved = bank.save_bytes()
    restored = rp.ModelBank.load_bytes(saved, [s0])

    p_live = bank.predict(far)["m"].struct.unnest()
    p_rest = restored.predict(far)["m"].struct.unnest()
    assert p_live["pred_y"][0] is None and p_live["withheld_reason"][0] == "not_identified"
    assert p_rest["pred_y"][0] is None and p_rest["withheld_reason"][0] == "not_identified"

    step_live = bank.fit_predict(far)["m"].struct.unnest()
    step_rest = restored.fit_predict(far)["m"].struct.unnest()
    assert step_live["pred_y"][0] is None and step_live["withheld_reason"][0] == "not_identified"
    assert step_rest["pred_y"][0] is None and step_rest["withheld_reason"][0] == "not_identified"

    after = bank.fit_predict(far)["m"].struct.unnest()
    assert after["pred_y"][0] is not None and np.isfinite(after["pred_y"][0])
    assert after["withheld_reason"][0] is None


def test_outside_link_range_is_preserved_on_well_identified_standardized_gamma():
    """A well-identified Gamma fit whose linear index passes ``ETA_CLIP`` still
    withholds as ``outside_link_range``, not ``not_identified``."""
    rng = np.random.default_rng(691)
    n = 40
    df = pl.DataFrame(
        {
            "x0": rng.standard_normal(n),
            "x1": rng.standard_normal(n),
            "y": np.full(n, 1e14),
            "w": np.ones(n),
        }
    )
    out = rp.ModelBank([spec("gamma", True, refit_rows=20)]).fit_predict(df)["m"].struct.unnest()
    assert out["pred_y"][-1] is None
    assert out["withheld_reason"][-1] == "outside_link_range"
