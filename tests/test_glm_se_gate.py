"""`glm`'s linear-predictor SE gate ``s²(x) = φ ρ x̃'(G + P)⁻¹ x̃ ≤ 1`` and
bank noise-gate statistic ``error_inflation = √(1 + W(η̂(x)) ρ q(x))``
(PLAN 693).

Second-opinion oracles against ``statsmodels.api.GLM.get_prediction(which="linear").se``
and numpy ``(X'WX + P)⁻¹`` right after refit commits, end-to-end verification
of ``max_error_inflation`` and ``emit_error_inflation`` (including refusal of
``emit_influence``, ``emit_cooks_distance``, ``emit_dfbetas``), ``summary()``
``error_inflation``, ray-crossing with ungated twin state identity, save/load,
chunking, and PLAN 691 invariances.
"""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import digamma

from rheon import polars as rp

TIER = "essential"
INF = float("inf")


def _sm_family(family: str):
    if family == "poisson":
        return sm.families.Poisson(link=sm.families.links.Log())
    if family == "binomial":
        return sm.families.Binomial(link=sm.families.links.Logit())
    if family == "gamma":
        return sm.families.Gamma(link=sm.families.links.Log())
    raise ValueError(family)


def _fisher_weight(family: str, eta: float) -> float:
    if family == "poisson":
        return math.exp(eta)
    if family == "binomial":
        p = 1.0 / (1.0 + math.exp(-eta))
        return p * (1.0 - p)
    if family == "gamma":
        return 1.0
    raise ValueError(family)


def _own_size(w: np.ndarray) -> float:
    """The weights' own size ``u = Σw²/Σw``: the bank reads each row at
    ``w/u``, a row of one observation counted by its weight, so the rows sum
    to Kish's size ``(Σw)²/Σw²`` and a factor on every weight moves nothing.
    statsmodels' ``freq_weights = w/u`` is that reading's arithmetic; the
    independent oracle, the HC0 sandwich of the weighted fit, is in
    ``test_second_opinion_glm.py``."""
    return float((w**2).sum() / w.sum())


def _make_stream(family: str, n: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal(n)
    x1 = 3.0 + 0.5 * rng.standard_normal(n)
    w = rng.uniform(0.5, 2.0, n)
    if family == "poisson":
        y = rng.poisson(np.exp(0.3 + 0.4 * x0 - 0.3 * (x1 - 3.0))).astype(float)
    elif family == "binomial":
        eta = 0.2 + 0.6 * x0 - 0.5 * (x1 - 3.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        y = (rng.uniform(size=n) < p).astype(float)
    elif family == "gamma":
        mu = np.exp(0.4 + 0.3 * x0 - 0.25 * (x1 - 3.0))
        y = rng.gamma(2.0, mu / 2.0)
    else:
        raise ValueError(family)
    return pl.DataFrame({"x0": x0, "x1": x1, "y": y, "w": w})


@pytest.mark.parametrize("family", ["poisson", "binomial", "gamma"])
def test_row_error_inflation_matches_statsmodels_linear_se_after_refit(family: str):
    """Right after ``refit_rows`` commits at near-zero ridge, ``G`` is rebuilt
    at the converged batch fit, so ``(error_inflation² - 1) / W(η̂(x))`` matches
    ``statsmodels.GLM.fit().get_prediction(x, which="linear").se ** 2`` (with
    scale=1.0) at the weights over their own size ``u`` to rounding, and
    ``bank.summary()["error_inflation"]`` matches ``sqrt(1 + edf / n_kish)``."""
    n = 120
    df = _make_stream(family, n, seed=693)
    s = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        family=family,
        ridge=1e-12,
        half_life=INF,
        weight="w",
        refit_rows=n,
        min_weight=0.0,
        standardize=True,
        emit_error_inflation=True,
    )
    bank = rp.ModelBank([s])
    bank.fit(df)

    # Fit statsmodels GLM on the exact same rows and weights with scale = 1.0.
    X = np.column_stack([np.ones(n), df["x0"].to_numpy(), df["x1"].to_numpy()])
    y = df["y"].to_numpy()
    w = df["w"].to_numpy()
    u = _own_size(w)
    res = sm.GLM(y, X, family=_sm_family(family), freq_weights=w / u).fit(scale=1.0)

    queries = pl.DataFrame(
        {
            "x0": [0.0, 1.5, -2.0, 0.4],
            "x1": [3.0, 2.2, 4.1, 3.8],
            "y": [1.0, 1.0, 1.0, 1.0],
            "w": [1.0, 1.0, 1.0, 1.0],
        }
    )
    out = bank.predict(queries)["m"].struct.unnest()
    infl = out["error_inflation_y"].to_numpy()

    X_q = np.column_stack([np.ones(4), queries["x0"].to_numpy(), queries["x1"].to_numpy()])
    sm_pred = res.get_prediction(X_q, which="linear")
    sm_se2 = np.asarray(sm_pred.se, dtype=float) ** 2
    sm_eta = np.asarray(sm_pred.predicted, dtype=float)

    for i in range(4):
        wf = _fisher_weight(family, float(sm_eta[i]))
        want_infl = math.sqrt(1.0 + wf * float(sm_se2[i]))
        assert infl[i] == pytest.approx(want_infl, rel=1e-6), (family, i, infl[i], want_infl)
        got_s2 = (float(infl[i]) ** 2 - 1.0) / wf
        assert got_s2 == pytest.approx(float(sm_se2[i]), rel=1e-5), (family, i, got_s2, sm_se2[i])

    # Summary error_inflation matches sqrt(1 + edf / n_kish) (at ridge ~0,
    # edf = k = 3), n_kish = (Σw)²/Σw² = Σw/u.
    summ = bank.summary()
    row_s = summ.filter(pl.col("spec") == "m")
    got_summary = float(row_s["error_inflation"][0])
    want_summary = math.sqrt(1.0 + 3.0 * u / float(np.sum(w)))
    assert got_summary == pytest.approx(want_summary, rel=1e-6)


@pytest.mark.parametrize("half_life", [INF, 35.0])
def test_penalized_row_error_inflation_matches_numpy_with_and_without_decay(half_life: float):
    """With non-trivial ridge ``R = 2.0`` and optional exponential decay,
    ``error_inflation_y`` after refit matches ``sqrt(1 + W(η̂) s²)``, ``s² = u
    (ρ x̃'A x̃ + (1 - ρ) x̃'A P A x̃)`` with ``A = (X'WX + P)⁻¹`` and ``u = Q/d``
    the weights' own size (``Q = Σ λ^(2 age) w²``, ``d = Σ λ^(2 age) w``),
    computed directly from numpy and the converged weights; the ridge is ``R``
    pseudo-rows of the rows' decayed mean weight ``m = Σ λ^age w / Σ λ^age``,
    ``P = R m diag(0, s0, s1)``."""
    n = 100
    df = _make_stream("poisson", n, seed=694)
    R = 2.0
    s = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        family="poisson",
        ridge=R,
        half_life=half_life,
        weight="w",
        refit_rows=n,
        min_weight=0.0,
        standardize=True,
        emit_error_inflation=True,
    )
    bank = rp.ModelBank([s])
    fit_out = bank.fit_predict(df)["m"].struct.unnest()
    coef = np.asarray(fit_out["coef"][-1], dtype=float)

    X = np.column_stack([np.ones(n), df["x0"].to_numpy(), df["x1"].to_numpy()])
    raw_w = df["w"].to_numpy()
    lam = 1.0 if math.isinf(half_life) else 0.5 ** (1.0 / half_life)
    ages = np.arange(n - 1, -1, -1, dtype=float)
    w_eff = raw_w * (lam**ages)
    w_d2 = raw_w * (lam ** (2.0 * ages))
    rho = float(np.sum(w_d2) / np.sum(w_eff))
    sq = float(np.sum(raw_w**2 * (lam ** (2.0 * ages))))
    u = sq / float(np.sum(w_d2))

    # Weighted variance of each feature for standardize=True penalty
    # P = R m diag(0, s0, s1): R pseudo-rows of the rows' decayed mean weight
    # m = sum(lam^a w) / sum(lam^a) over the rows of weight above 0.
    pos = raw_w > 0.0
    m_mean = float(np.sum(w_eff[pos]) / np.sum(lam ** ages[pos]))
    x_raw = X[:, 1:]
    w_sum = float(np.sum(w_eff))
    means = (w_eff[:, None] * x_raw).sum(axis=0) / w_sum
    variances = (w_eff[:, None] * (x_raw - means) ** 2).sum(axis=0) / w_sum
    P = np.diag([0.0, R * m_mean * variances[0], R * m_mean * variances[1]])
    mu = np.exp(X @ coef)
    G = (X.T * (w_eff * mu)) @ X
    A = np.linalg.inv(G + P)

    queries = pl.DataFrame(
        {"x0": [0.2, -1.3, 2.1], "x1": [3.0, 2.4, 3.9], "y": [1.0, 1.0, 1.0], "w": [1.0, 1.0, 1.0]}
    )
    out = bank.predict(queries)["m"].struct.unnest()
    infl = out["error_inflation_y"].to_numpy()
    X_q = np.column_stack([np.ones(3), queries["x0"].to_numpy(), queries["x1"].to_numpy()])
    for i in range(3):
        eta = float(X_q[i] @ coef)
        a = A @ X_q[i]
        q = float(X_q[i] @ a)
        # The estimator's error averaged over the prior the penalty states:
        # `A (rho G + P) A`, the scores' covariance `rho G` beside the prior's
        # squared bias `A P A`, which decay does not scale.
        s2 = u * (rho * q + (1.0 - rho) * float(a @ P @ a))
        want = math.sqrt(1.0 + math.exp(eta) * s2)
        assert infl[i] == pytest.approx(want, rel=1e-7), (half_life, i, infl[i], want)

    # Check summary error_inflation = sqrt(1 + tr(G A) / n_kish).
    edf = float(np.trace(G @ A))
    n_kish = (w_sum * w_sum) / sq
    want_summary = math.sqrt(1.0 + edf / n_kish)
    got_summary = float(bank.summary().filter(pl.col("spec") == "m")["error_inflation"][0])
    assert got_summary == pytest.approx(want_summary, rel=1e-7)


def test_max_error_inflation_and_emit_error_inflation_end_to_end():
    """``max_error_inflation`` is off by default on ``glm``; when set, it
    withholds exactly rows with ``error_inflation_y >= limit`` (not already
    withheld by ``not_identified``), never moves learning, is chunk-invariant,
    and survives save/load; ``emit_influence``, ``emit_cooks_distance``, and
    ``emit_dfbetas`` remain refused."""
    df = _make_stream("poisson", 200, seed=695)
    base = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        family="poisson",
        half_life=40.0,
        weight="w",
        min_weight=0.0,
    )
    out_base = rp.ModelBank([base]).fit_predict(df)["m"].struct.unnest()
    assert "above_max_error_inflation" not in set(
        out_base["withheld_reason"].cast(pl.String).to_list()
    )

    limit = 1.08
    gated_spec = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        family="poisson",
        half_life=40.0,
        weight="w",
        min_weight=0.0,
        max_error_inflation=limit,
        emit_error_inflation=True,
    )
    out = rp.ModelBank([gated_spec]).fit_predict(df)["m"].struct.unnest()
    infl = out["error_inflation_y"].fill_null(math.inf).to_numpy()
    why = out["withheld_reason"].cast(pl.String).to_list()
    pred = out["pred_y"].to_list()
    base_pred = out_base["pred_y"].to_list()

    n_gated = 0
    for i, (r, v, p, bp) in enumerate(zip(why, infl, pred, base_pred, strict=True)):
        if r == "not_identified":
            assert p is None
        elif v >= limit:
            assert r == "above_max_error_inflation", (i, r, v)
            assert p is None
            n_gated += 1
        else:
            assert r is None, (i, r, v)
            assert p == bp, (i, p, bp)
    assert 0 < n_gated < df.height

    # Never moves learning: final coefficients are bit-identical.
    assert out["coef"][-1].to_list() == out_base["coef"][-1].to_list()

    # Chunk invariance & save/load round-trip (excluding chunk-end `coef`).
    b_chunked = rp.ModelBank([gated_spec])
    parts = [b_chunked.fit_predict(df.slice(0, 73)), b_chunked.fit_predict(df.slice(73))]
    saved = rp.ModelBank([gated_spec])
    p0 = saved.fit_predict(df.slice(0, 73))
    restored = rp.ModelBank.load_bytes(saved.save_bytes(), [gated_spec])
    p1 = restored.fit_predict(df.slice(73))
    whole = rp.ModelBank([gated_spec]).fit_predict(df)["m"].struct.unnest().drop("coef")
    chunked_u = pl.concat(parts)["m"].struct.unnest().drop("coef")
    restored_u = pl.concat([p0, p1])["m"].struct.unnest().drop("coef")
    assert chunked_u.equals(whole, null_equal=True)
    assert restored_u.equals(whole, null_equal=True)

    # Zero-weight rows and null targets stay finite and leave state untouched.
    extra = pl.DataFrame({"x0": [0.1, -0.2], "x1": [3.0, 3.1], "y": [None, 2.0], "w": [0.0, 0.0]})
    b_before = restored.save_bytes()
    p_zero = restored.predict(extra)["m"].struct.unnest()
    assert p_zero["error_inflation_y"].is_not_null().all()
    assert restored.save_bytes() == b_before

    # Working-response leverage still refuses linear-target influence switches.
    for key in ("emit_influence", "emit_cooks_distance", "emit_dfbetas"):
        with pytest.raises(ValueError, match="working response"):
            rp.ModelBank([rp.spec.glm("m", targets=["y"], features=["x0"], **{key: True})])


def test_se_gate_preserves_691_invariances():
    """Shift/scale invariance of features, feature-order invariance, and target
    scale invariance all hold under the SE gate and ``emit_error_inflation``."""
    df = _make_stream("gamma", 120, seed=696)
    s = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        family="gamma",
        half_life=30.0,
        weight="w",
        min_weight=0.0,
        standardize=True,
        emit_error_inflation=True,
    )
    out0 = rp.ModelBank([s]).fit_predict(df)["m"].struct.unnest()

    # Feature shift & scale invariance: once >=2 rows establish nonzero feature
    # spreads (rows 2..), both pred_y and error_inflation_y are shift- and
    # scale-invariant; pure shift is invariant on every row (including row 1).
    df_shift = df.with_columns(x0=pl.col("x0") + 1e4, x1=pl.col("x1") - 50.0)
    out_shift = rp.ModelBank([s]).fit_predict(df_shift)["m"].struct.unnest()
    np.testing.assert_allclose(
        out_shift["error_inflation_y"].fill_null(np.nan).to_numpy(),
        out0["error_inflation_y"].fill_null(np.nan).to_numpy(),
        rtol=1e-6,
        atol=1e-9,
        equal_nan=True,
    )
    df_ss = df.with_columns(x0=pl.col("x0") * 250.0 + 1e4, x1=pl.col("x1") * 0.01 - 50.0)
    out_ss = rp.ModelBank([s]).fit_predict(df_ss)["m"].struct.unnest()
    np.testing.assert_allclose(
        out_ss["pred_y"].fill_null(np.nan).to_numpy(),
        out0["pred_y"].fill_null(np.nan).to_numpy(),
        rtol=1e-7,
        atol=1e-9,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        out_ss["error_inflation_y"].fill_null(np.nan).to_numpy()[2:],
        out0["error_inflation_y"].fill_null(np.nan).to_numpy()[2:],
        rtol=1e-7,
        atol=1e-9,
        equal_nan=True,
    )

    # Feature order invariance.
    s_rev = {**s, "features": ["x1", "x0"]}
    out_rev = rp.ModelBank([s_rev]).fit_predict(df)["m"].struct.unnest()
    np.testing.assert_allclose(
        out_rev["pred_y"].fill_null(np.nan).to_numpy(),
        out0["pred_y"].fill_null(np.nan).to_numpy(),
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        out_rev["error_inflation_y"].fill_null(np.nan).to_numpy(),
        out0["error_inflation_y"].fill_null(np.nan).to_numpy(),
        rtol=1e-11,
        atol=1e-12,
        equal_nan=True,
    )

    # Target scale invariance for Gamma + log link: error_inflation is
    # invariant on every row (W = 1), and once the refit replaces the eta=0
    # start, pred scales by exactly 100 and withheld_reason is invariant. Before
    # it, the recursion from eta = 0 is in no unit, and the residuals it gives
    # the dispersion read that start's misfit, so the gate's read is not.
    s_ref = {**s, "model": {**s["model"], "refit_rows": 20}}
    out_r0 = rp.ModelBank([s_ref]).fit_predict(df)["m"].struct.unnest()
    df_y = df.with_columns(y=pl.col("y") * 100.0)
    out_y = rp.ModelBank([s_ref]).fit_predict(df_y)["m"].struct.unnest()
    np.testing.assert_allclose(
        out_y["pred_y"].fill_null(np.nan).to_numpy()[20:],
        out_r0["pred_y"].fill_null(np.nan).to_numpy()[20:] * 100.0,
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        out_y["error_inflation_y"].fill_null(np.nan).to_numpy(),
        out_r0["error_inflation_y"].fill_null(np.nan).to_numpy(),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )
    assert out_y["withheld_reason"].to_list()[20:] == out_r0["withheld_reason"].to_list()[20:]


def test_sparse_target_se_gate_unlocks_on_own_weight_and_own_support():
    """On a multi-target standardized Gamma ``glm`` where ``y1`` is observed
    every tenth row (``min_weight=[8.0, 8.0]``), ``y1`` passes from
    ``below_min_weight`` at row 70 to the gate's own decision. Between ``y1``'s
    rows its estimated dispersion stands still, so the gate's reading
    ``φ_read s²`` is ``s²`` times one constant there: each row is withheld
    exactly when its ``s²`` from ``y1``'s own eight observations passes one
    threshold, a far query withheld and a near one served. With the waiting
    level before the refit, ``y1`` identifies its level first and accumulates
    its dispersion from the observations after; ``max_se=1.5`` puts the
    threshold among the rows. The
    factor matches exact numpy ``sqrt(1 + x~'(G + P)^-1 x~)`` to rounding,
    and every output agrees bit-for-bit with a single-target ``glm`` trained
    only on ``y1``."""
    n = 90
    rng = np.random.default_rng(2)
    x = rng.standard_normal(n)
    noise = rng.gamma(2.0, 0.5, n)
    df = pl.DataFrame(
        {
            "x0": x,
            "y0": np.abs(2 * x) + 0.1,
            "y1": [np.exp(0.3 * x[i]) * noise[i] if i % 10 == 0 else None for i in range(n)],
        },
        schema={"x0": pl.Float64, "y0": pl.Float64, "y1": pl.Float64},
    )
    spec = rp.spec.glm(
        "m",
        features=["x0"],
        targets=["y0", "y1"],
        family="gamma",
        half_life=INF,
        min_weight=[8.0, 8.0],
        max_se=1.5,
        emit_error_inflation=True,
    )
    out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
    reasons = out["withheld_reason"].cast(pl.String).to_list()
    pred_y1 = out["pred_y1"].to_list()
    infl_y1 = out["error_inflation_y1"].to_list()

    assert reasons[70] == "below_min_weight"
    assert all(p is None for p in pred_y1[:71])

    # Exact Gamma log-link `W = 1` oracle from y1's eight observations (rows 0, 10, ..., 70).
    xs = np.array([x[i] for i in range(0, 80, 10)])
    X = np.column_stack([np.ones(8), xs])
    A = np.linalg.inv(X.T @ X + np.diag([0.0, float(xs.var())]))
    s2s = []
    for i in range(71, 80):
        xv = np.array([1.0, float(x[i])])
        s2 = float(xv @ A @ xv)
        s2s.append((s2, pred_y1[i] is None))
        assert infl_y1[i] == pytest.approx(math.sqrt(1.0 + s2), rel=1e-12), (i, infl_y1[i])
    # One threshold in `s²` splits the served rows from the withheld, and
    # both sides are present.
    s2s.sort()
    decisions = [w for _, w in s2s]
    assert decisions == sorted(decisions), s2s
    assert any(decisions) and not all(decisions), s2s

    # Matches a single-target `glm` trained only on `y1` to the bit.
    solo_spec = rp.spec.glm(
        "m",
        features=["x0"],
        targets=["y1"],
        family="gamma",
        half_life=INF,
        min_weight=8.0,
        max_se=1.5,
        emit_error_inflation=True,
    )
    solo = rp.ModelBank([solo_spec]).fit_predict(df)["m"].struct.unnest()
    assert pred_y1 == solo["pred_y1"].to_list()
    assert infl_y1 == solo["error_inflation_y1"].to_list()


def _find_key(node: object, key: str) -> list[object]:
    """Every value under ``key`` anywhere in a decoded JSON state."""
    found: list[object] = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key:
                found.append(v)
            found.extend(_find_key(v, key))
    elif isinstance(node, list):
        for v in node:
            found.extend(_find_key(v, key))
    return found


@pytest.mark.parametrize(("family", "phi"), [("gamma", 0.25), ("gamma", 2.0), ("tweedie", 1.5)])
def test_gate_dispersion_matches_statsmodels(family: str, phi: float):
    """The gate's dispersion for the Gamma and the Tweedie at no decay,
    against statsmodels' fit of the same rows. Its sums are ``[S_D, W, S_P,
    W_P]``: the rows' recursive unit deviances ``d(y, μ̂)/(1 + h)`` and
    their weight, from which the family's estimate is read, and Pearson's
    recursive residuals over the rows whose fit was precise, the floor.
    The Gamma's estimate is ``1/a``, ``a`` the shape's likelihood root of
    ``ln a - ψ(a) = D/2`` (read in a closed form within 1.4% of it), with
    ``D`` the mean deviance: against the root by ``scipy.optimize.brentq``
    over ``scipy.special.digamma`` at statsmodels' deviance over ``n``. The
    Tweedie's is the mean deviance, statsmodels' ``scale="dev"``. The floor
    against ``scale="X2"``. Two estimators of each, which agree to the
    sampling noise of their difference."""
    import json

    n = 6000
    rng = np.random.default_rng(1212)
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    mu = np.exp(0.3 + 0.4 * x0 - 0.3 * x1)
    if family == "gamma":
        y = rng.gamma(1.0 / phi, mu * phi)
        sm_fam = sm.families.Gamma(link=sm.families.links.Log())
        extra: dict[str, float] = {}
    else:
        p = 1.5
        lam = mu ** (2.0 - p) / (phi * (2.0 - p))
        shape = (2.0 - p) / (p - 1.0)
        scale = phi * (p - 1.0) * mu ** (p - 1.0)
        counts = rng.poisson(lam)
        y = np.array([rng.gamma(shape, s, c).sum() for c, s in zip(counts, scale, strict=True)])
        sm_fam = sm.families.Tweedie(var_power=p, link=sm.families.links.Log())
        extra = {"var_power": p}
    df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})
    s = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        family=family,
        half_life=INF,
        standardize=True,
        min_weight=0.0,
        **extra,
    )
    bank = rp.ModelBank([s])
    bank.fit(df)
    (sums,) = _find_key(json.loads(bank.write_json()), "dispersion")
    assert isinstance(sums, list) and len(sums) == 4
    s_d, w, s_p, w_p = (float(v) for v in sums)
    X = np.column_stack([np.ones(n), x0, x1])
    fit = sm.GLM(y, X, family=sm_fam).fit()
    d = s_d / w
    if family == "gamma":
        h = d / 2.0
        got = 12.0 * h / (3.0 - h + math.sqrt((h - 3.0) ** 2 + 24.0 * h))
        target = float(fit.deviance) / (2.0 * n)
        want = 1.0 / brentq(lambda a: math.log(a) - float(digamma(a)) - target, 1e-6, 1e6)
    else:
        got = d
        want = float(sm.GLM(y, X, family=sm_fam).fit(scale="dev").scale)
    assert got == pytest.approx(want, rel=0.03), (family, phi, got, want)
    floor = s_p / w_p
    x2 = float(sm.GLM(y, X, family=sm_fam).fit(scale="X2").scale)
    assert floor == pytest.approx(x2, rel=0.03), (family, phi, floor, x2)
    # Past the start every row's fit is precise: the floor holds nearly all.
    assert w_p > 0.95 * w, (w_p, w)


@pytest.mark.parametrize("family", ["poisson", "binomial", "gamma"])
def test_se_eta_matches_statsmodels_linear_se_after_refit(family: str):
    """``se_eta_<t>`` is the standard error of ``η̂`` the gate reads: right after
    ``refit_rows`` commits at near-zero ridge and no decay, it is
    ``statsmodels.GLM.fit(scale=1).get_prediction(x, which="linear").se`` at the
    weights over their own size ``u`` times ``sqrt(φ)``, ``φ`` 1 for the
    Poisson and the binomial and, for the Gamma, the one dispersion the gate
    reads at every query; ``max_se`` withholds the queries above it and keeps
    those below."""
    n = 120
    df = _make_stream(family, n, seed=694)
    common = dict(
        targets=["y"],
        features=["x0", "x1"],
        family=family,
        ridge=1e-12,
        half_life=INF,
        weight="w",
        refit_rows=n,
        min_weight=0.0,
        standardize=True,
    )
    s = rp.spec.glm("m", emit_se_eta=True, **common)
    bank = rp.ModelBank([s])
    bank.fit(df)
    X = np.column_stack([np.ones(n), df["x0"].to_numpy(), df["x1"].to_numpy()])
    u = _own_size(df["w"].to_numpy())
    res = sm.GLM(
        df["y"].to_numpy(), X, family=_sm_family(family), freq_weights=df["w"].to_numpy() / u
    ).fit(scale=1.0)
    queries = pl.DataFrame(
        {
            "x0": [0.0, 1.5, -2.0, 0.4],
            "x1": [3.0, 2.2, 4.1, 3.8],
            "y": [1.0] * 4,
            "w": [1.0] * 4,
        }
    )
    out = bank.predict(queries)["m"].struct.unnest()
    se = out["se_eta_y"].to_numpy()
    X_q = np.column_stack([np.ones(4), queries["x0"].to_numpy(), queries["x1"].to_numpy()])
    sm_se = np.asarray(res.get_prediction(X_q, which="linear").se, dtype=float)
    phi = (se / sm_se) ** 2
    if family == "gamma":
        assert np.all(phi > 0.0)
        assert phi == pytest.approx(np.full(4, phi[0]), rel=1e-6)
    elif family == "poisson":
        # GLF-04 trigamma observed-count factor, half an event of the mean
        # row: G_00 / (E_obs - u/2) = E / (E - u/2).
        e_obs = float(np.sum(df["w"].to_numpy() * df["y"].to_numpy()))
        expected = e_obs / (e_obs - 0.5 * u)
        assert phi == pytest.approx(np.full(4, expected), rel=1e-6), phi
    else:
        assert phi == pytest.approx(np.ones(4), rel=1e-6), phi
    assert out["pred_y"].is_not_null().all()

    # `max_se` between the queries' errors: those above it are withheld.
    cut = float(np.median(se))
    capped = rp.ModelBank([rp.spec.glm("m", emit_se_eta=True, max_se=cut, **common)])
    capped.fit(df)
    got = capped.predict(queries)["m"].struct.unnest()
    for i in range(4):
        if se[i] <= cut:
            assert got["pred_y"][i] is not None and got["se_eta_y"][i] == se[i]
        else:
            assert got["pred_y"][i] is None and got["se_eta_y"][i] is None
            assert got["withheld_reason"][i] == "not_identified"


@pytest.mark.parametrize(
    ("kw", "word"),
    [
        ({"max_se": 0.0}, "max_se"),
        ({"max_se": -1.0}, "max_se"),
        ({"dispersion_confidence": 0.0}, "dispersion_confidence"),
        ({"dispersion_confidence": 1.0}, "dispersion_confidence"),
        ({"emit_se_eta": True, "standardize": False}, "emit_se_eta"),
    ],
)
def test_gate_settings_refuse_naming_their_keyword(kw: dict, word: str):
    with pytest.raises(ValueError, match=word):
        rp.spec.glm("m", targets=["y"], features=["x0", "x1"], family="gamma", half_life=INF, **kw)


def test_gate_settings_at_their_defaults_write_the_spec_as_before():
    """At their defaults the three settings write nothing into the spec, so a
    spec (and a bank's file) is the one written before they existed."""
    base = rp.spec.glm("m", targets=["y"], features=["x0", "x1"], family="gamma", half_life=INF)
    same = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        family="gamma",
        half_life=INF,
        max_se=1.0,
        se_gate="log_odds",
        dispersion_confidence=0.95,
        emit_se_eta=False,
    )
    assert base == same
    for key in ("max_se", "se_gate", "dispersion_confidence", "emit_se_eta"):
        assert key not in base["model"]


@pytest.mark.parametrize("family", ["poisson", "gamma", "binomial", "tweedie"])
@pytest.mark.parametrize("refit_rows", [None, 40, 0])
def test_glm_min_weight_zero_withholds_first_row_as_not_identified(
    family: str, refit_rows: int | None
):
    """GATE-05: ``w_target <= 0`` is never identified. At ``min_weight=0``,
    the first row (and a fresh unfitted ``predict``) must be withheld as
    ``not_identified`` with ``pred`` and ``se_eta`` null — even when
    ``max_error_inflation`` is also set."""
    y0 = 0.5 if family == "binomial" else 2.0
    df = pl.DataFrame({"x0": [0.1, -0.2, 0.3], "x1": [0.4, 0.5, -0.1], "y": [y0, y0, y0]})
    kw: dict[str, object] = dict(
        targets=["y"],
        features=["x0", "x1"],
        family=family,
        half_life=INF,
        min_weight=0.0,
        emit_se_eta=True,
    )
    if refit_rows is not None:
        kw["refit_rows"] = refit_rows
    spec = rp.spec.glm("m", **kw)

    # Predict after a zero-weight row (stream exists with w_target == 0).
    df_w0 = df[:1].with_columns(w=pl.lit(0.0))
    spec_w = rp.spec.glm("m", weight="w", **kw)
    b_zero = rp.ModelBank([spec_w])
    b_zero.fit(df_w0)
    fresh = b_zero.predict(df_w0)["m"].struct.unnest()
    assert fresh["pred_y"][0] is None
    assert fresh["se_eta_y"][0] is None
    assert fresh["withheld_reason"][0] == "not_identified"

    # fit_predict row 0.
    out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
    assert out["pred_y"][0] is None
    assert out["se_eta_y"][0] is None
    assert out["withheld_reason"][0] == "not_identified"

    # With max_error_inflation set, not_identified keeps precedence on row 0.
    gated = rp.spec.glm("m", max_error_inflation=1.5, **kw)
    out_g = rp.ModelBank([gated]).fit_predict(df)["m"].struct.unnest()
    assert out_g["pred_y"][0] is None
    assert out_g["withheld_reason"][0] == "not_identified"


@pytest.mark.parametrize("family", ["poisson", "gamma", "binomial"])
@pytest.mark.parametrize("embargo", [None, 3])
def test_glm_breaks_identical_with_and_without_emit_error_inflation(
    family: str, embargo: int | None
):
    """GATE-02: ``emit_error_inflation`` on ``glm`` must not feed working-response
    error inflation into ``emit_breaks`` (which divides by linear least-squares
    leverage). Every break field must be bit-for-bit identical with and without
    ``emit_error_inflation``."""
    df = _make_stream(family, 240, seed=702)
    common: dict[str, object] = dict(
        targets=["y"],
        features=["x0", "x1"],
        family=family,
        half_life=40.0,
        weight="w",
        min_weight=0.0,
        emit_breaks=True,
    )
    if embargo is not None:
        common["embargo"] = embargo
    s_off = rp.spec.glm("m", emit_error_inflation=False, **common)
    s_on = rp.spec.glm("m", emit_error_inflation=True, **common)

    out_off = rp.ModelBank([s_off]).fit_predict(df)["m"].struct.unnest()
    out_on = rp.ModelBank([s_on]).fit_predict(df)["m"].struct.unnest()

    # Feature activation: both emit_error_inflation and emit_breaks ran.
    assert out_on["error_inflation_y"].drop_nulls().len() > 100
    assert out_off["break_wald_y"].drop_nulls().len() > 20

    break_cols = [
        "pred_y",
        "resid_y",
        "withheld_reason",
        "cusum_y",
        "cusum_sq_y",
        "break_wald_y",
        "studentized_y",
    ]
    for col in break_cols:
        assert out_on[col].equals(out_off[col], null_equal=True), (family, embargo, col)
        if out_on[col].dtype == pl.Float64:
            a = out_on[col].fill_null(np.nan).to_numpy().view(np.uint64)
            b = out_off[col].fill_null(np.nan).to_numpy().view(np.uint64)
            np.testing.assert_array_equal(a, b, err_msg=f"{family} embargo={embargo} {col}")


@pytest.mark.parametrize("half_life", [INF, 500.0, 20.0])
def test_glm_first_rows_poisson_means_1_to_1e6_and_statsmodels_oracle(half_life: float):
    """GATE-01 (F13): across Poisson means ``1..1e6`` and short/long/no decay,
    waiting on ``g(y_bar)`` until ``SE(g(y_bar)) <= max_se`` plus withholding
    after a cut step keeps every pre-commit served row within ``|log(pred) - eta|
    <= 1`` on calm streams, matches ``statsmodels.api.GLM`` fitted on the rows
    seen so far, and respects both sides of ``max_se`` at the level boundary."""
    means = [1.0, 20.0, 500.0, 1e4, 1e6]
    n = 60
    for idx, mean in enumerate(means):
        rng = np.random.default_rng(7010 + idx)
        x0 = rng.standard_normal(n)
        x1 = rng.standard_normal(n)
        eta_true = math.log(mean) + 0.2 * x0 - 0.15 * x1
        y = rng.poisson(np.exp(eta_true)).astype(float)
        df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})
        spec = rp.spec.glm(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            family="poisson",
            half_life=half_life,
            refit_rows=n,
            min_weight=0.0,
            emit_se_eta=True,
        )
        out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
        preds = out["pred_y"].to_list()
        se_eta = out["se_eta_y"].to_list()
        served_idx = [i for i, p in enumerate(preds) if p is not None]
        assert len(served_idx) > 20, (half_life, mean, len(served_idx))
        errs = [abs(math.log(float(preds[i])) - float(eta_true[i])) for i in served_idx]
        for i in served_idx:
            assert se_eta[i] is not None and float(se_eta[i]) <= 1.0
        if mean >= 20.0:
            # At means 20..1e6 (where sampling SE << 1), every served row stays
            # within |log(pred) - eta| <= 1 (before F13, mean=1e6 had 25 rows > 1
            # up to 14.2).
            assert max(errs) <= 1.0, (half_life, mean, max(errs))
        else:
            # At mean=1, individual Poisson draws have sampling SE ~ 0.5..1.0;
            # RMS error across served rows stays well under 1.0.
            rms = math.sqrt(sum(e * e for e in errs) / len(errs))
            assert rms <= 0.75, (half_life, mean, rms)

        # Oracle check against statsmodels.api.GLM on the rows seen before commit
        # (no decay, rows 15..55 where the batch MLE on rows 0..t is well-posed).
        if math.isinf(half_life):
            X_all = np.column_stack([np.ones(n), x0, x1])
            checked = 0
            for t in (15, 25, 40, 55):
                if preds[t] is None:
                    continue
                sm_res = sm.GLM(
                    y[:t], X_all[:t], family=sm.families.Poisson(link=sm.families.links.Log())
                ).fit()
                sm_eta = float(X_all[t] @ sm_res.params)
                got_eta = math.log(float(preds[t]))
                # With ridge=1 vs unpenalized MLE, agree well within 1 on eta
                # (and tightly at large means where ridge << W).
                tol = 0.25 if mean >= 500.0 else 0.85
                assert abs(got_eta - sm_eta) <= tol, (mean, t, got_eta, sm_eta)
                checked += 1
            assert checked >= 2, (mean, checked)

    # Both sides of max_se at the level identification boundary (GLF-04):
    # exact trigamma variance 1 / (m - 0.5) <= max_se^2 requires sum(y) >= 2 at
    # max_se = 1.0 and sum(y) >= 5 at max_se = 0.5.
    if math.isinf(half_life):
        df_b = pl.DataFrame(
            {
                "x0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "y": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            }
        )
        # At max_se = 1.0: row 1 (sum=1) waits; row 2 (sum=2, var=2/3 <= 1)
        # identifies -> row 3 served.
        s1 = rp.spec.glm(
            "m",
            targets=["y"],
            features=["x0"],
            family="poisson",
            half_life=INF,
            refit_rows=50,
            min_weight=0.0,
            max_se=1.0,
        )
        o1 = rp.ModelBank([s1]).fit_predict(df_b)["m"].struct.unnest()
        assert o1["pred_y"][0] is None and o1["pred_y"][1] is None and o1["pred_y"][2] is None
        assert o1["pred_y"][3] is not None

        # At max_se = 0.5: sum=1..4 stay waiting; row 5 (sum=5, var=2/9 <= 1/4)
        # identifies, so row 6 is served.
        s05 = rp.spec.glm(
            "m",
            targets=["y"],
            features=["x0"],
            family="poisson",
            half_life=INF,
            refit_rows=50,
            min_weight=0.0,
            max_se=0.5,
        )
        o05 = rp.ModelBank([s05]).fit_predict(df_b)["m"].struct.unnest()
        assert all(o05["pred_y"][i] is None for i in range(6))
        assert all(o05["withheld_reason"][i] == "not_identified" for i in range(6))
        assert o05["pred_y"][6] is not None


@pytest.mark.parametrize("refit_rows", [None, 40])
@pytest.mark.parametrize("half_life", [INF, 30.0])
def test_glm_gamma_unit_equivariance_before_refit(refit_rows: int | None, half_life: float):
    """GATE-01 (F13): Gamma + log link is exactly target-unit equivariant from
    row 0 on (including every row before the refit commits): multiplying ``y``
    by ``c`` in ``{1e-6, 1, 1e6}`` yields the same served/withheld rows, the
    same ``log(pred) - log(c)``, and the same ``se_eta``."""
    df = _make_stream("gamma", 80, seed=7011)
    kw: dict[str, object] = dict(
        targets=["y"],
        features=["x0", "x1"],
        family="gamma",
        half_life=half_life,
        weight="w",
        min_weight=0.0,
        emit_se_eta=True,
    )
    if refit_rows is not None:
        kw["refit_rows"] = refit_rows
    spec = rp.spec.glm("m", **kw)

    base = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
    base_reasons = base["withheld_reason"].cast(pl.String).to_list()
    base_log_pred = np.log(base["pred_y"].fill_null(np.nan).to_numpy())
    base_se = base["se_eta_y"].fill_null(np.nan).to_numpy()

    # Must have both withheld rows (initial level wait) and served rows before row 40.
    pre_served = sum(p is not None for p in base["pred_y"].to_list()[:40])
    pre_withheld = sum(p is None for p in base["pred_y"].to_list()[:40])
    assert pre_withheld >= 2 and pre_served >= 10, (pre_withheld, pre_served)

    for scale in (1e-6, 1e6):
        df_s = df.with_columns(y=pl.col("y") * scale)
        out = rp.ModelBank([spec]).fit_predict(df_s)["m"].struct.unnest()
        assert out["withheld_reason"].cast(pl.String).to_list() == base_reasons, (
            refit_rows,
            half_life,
            scale,
        )
        got_log_pred = np.log(out["pred_y"].fill_null(np.nan).to_numpy()) - math.log(scale)
        np.testing.assert_allclose(
            got_log_pred, base_log_pred, rtol=1e-9, atol=1e-9, equal_nan=True
        )
        np.testing.assert_allclose(
            out["se_eta_y"].fill_null(np.nan).to_numpy(),
            base_se,
            rtol=1e-9,
            atol=1e-9,
            equal_nan=True,
        )


def test_glm_pre_commit_chunk_and_save_invariance_across_level_and_cut_step():
    """GATE-01 (F13): chunking at 1 row and save/load round-trips across both
    the waiting level's identification and a cut-step withholding leave every
    output bit-identical to a single-chunk run."""
    rng = np.random.default_rng(7012)
    n = 60
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    # Large slopes so cut steps happen after level identification before commit.
    eta = 0.0 + 1.5 * x0 - 1.2 * x1
    y = rng.poisson(np.exp(eta)).astype(float)
    df = pl.DataFrame({"x0": x0, "x1": x1, "y": y})
    spec = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        family="poisson",
        half_life=50.0,
        refit_rows=50,
        min_weight=0.0,
        emit_se_eta=True,
    )
    whole = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest().drop("coef")

    # 1-row chunks across the entire pre-commit stretch.
    b_chunked = rp.ModelBank([spec])
    parts = [b_chunked.fit_predict(df.slice(i, 1)) for i in range(n)]
    chunked = pl.concat(parts)["m"].struct.unnest().drop("coef")
    assert chunked.equals(whole, null_equal=True)

    # Save/load every 3 rows (crossing level wait, level identification, cut steps, commit).
    bank = rp.ModelBank([spec])
    reloaded_parts = []
    for start in range(0, n, 3):
        reloaded_parts.append(bank.fit_predict(df.slice(start, 3)))
        bank = rp.ModelBank.load_bytes(bank.save_bytes(), [spec])
    reloaded = pl.concat(reloaded_parts)["m"].struct.unnest().drop("coef")
    assert reloaded.equals(whole, null_equal=True)


def test_glm_gate01_high_mean_poisson_k5_has_no_fallback_blowup():
    """GATE-01 remaining fallback hole: Poisson ``mean=1e6`` with ``k=5``
    withholds one-pass fallback rows until penalized IRLS installs at algebraic
    rank ``k_total`` (eliminating 40-log-unit cold-start blowups)."""
    beta = np.array([0.4, -0.3, 0.2, 0.2, -0.25])
    worst_err = 0.0
    served = 0
    for seed in range(25):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((35, 5))
        eta = math.log(1e6) + X @ beta
        y = rng.poisson(np.exp(eta)).astype(float)
        df = pl.DataFrame({f"x{i}": X[:, i] for i in range(5)} | {"y": y})
        spec = rp.spec.glm(
            "m",
            targets=["y"],
            features=[f"x{i}" for i in range(5)],
            family="poisson",
            half_life=INF,
            min_weight=0.0,
        )
        pr = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()["pred_y"].to_numpy()
        ok = np.isfinite(pr)
        served += int(ok.sum())
        if ok.any():
            worst_err = max(worst_err, float(np.max(np.abs(np.log(pr[ok]) - eta[ok]))))
    assert served > 400 and worst_err < 1.5, (served, worst_err)


def test_glm_glf04_sparse_poisson_and_glf03_sparse_tweedie():
    """GLF-04 & GLF-03: sparse Poisson (``mean=0.02``) withholds on the first
    event and bounds plug-in Fisher info by observed events; sparse Tweedie
    (``p=1.1, phi=4, mean=0.1``) controls realized/reported SE² via the
    compound-Poisson zero-fraction dispersion bound."""
    e2_p, s2_p, first_ev = 0.0, 0.0, 0
    for seed in range(30):
        rng = np.random.default_rng(500 + seed)
        x = rng.standard_normal(300)
        eta = math.log(0.02) + 0.3 * x
        y = rng.poisson(np.exp(eta)).astype(float)
        spec = rp.spec.glm(
            "m",
            targets=["y"],
            features=["x"],
            family="poisson",
            half_life=INF,
            min_weight=0.0,
            emit_se_eta=True,
        )
        out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"x": x, "y": y}))["m"].struct.unnest()
        pr = out["pred_y"].to_numpy()
        se = out["se_eta_y"].to_numpy()
        cum = np.concatenate([[0.0], np.cumsum(y)[:-1]])
        first_ev += int(np.sum(np.isfinite(pr) & (cum < 1.5)))
        ok = np.isfinite(pr) & np.isfinite(se)
        e2_p += float(np.sum((np.log(pr[ok]) - eta[ok]) ** 2))
        s2_p += float(np.sum(se[ok] ** 2))
    assert first_ev == 0
    assert s2_p > 0.0 and (e2_p / s2_p) < 2.0, (e2_p, s2_p)

    e2_t, s2_t = 0.0, 0.0
    p, phi = 1.1, 4.0
    for seed in range(30):
        rng = np.random.default_rng(700 + seed)
        x = rng.standard_normal(400)
        eta = math.log(0.1) + 0.3 * x
        mu = np.exp(eta)
        cnt = rng.poisson(mu ** (2.0 - p) / (phi * (2.0 - p)))
        y = np.where(
            cnt > 0,
            rng.gamma(
                np.maximum(cnt, 1) * (2.0 - p) / (p - 1.0), phi * (p - 1.0) * mu ** (p - 1.0)
            ),
            0.0,
        )
        spec = rp.spec.glm(
            "m",
            targets=["y"],
            features=["x"],
            family="tweedie",
            var_power=p,
            half_life=INF,
            min_weight=0.0,
            emit_se_eta=True,
        )
        out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"x": x, "y": y}))["m"].struct.unnest()
        pr = out["pred_y"].to_numpy()
        se = out["se_eta_y"].to_numpy()
        ok = np.isfinite(pr) & np.isfinite(se)
        e2_t += float(np.sum((np.log(pr[ok]) - eta[ok]) ** 2))
        s2_t += float(np.sum(se[ok] ** 2))
    assert s2_t > 0.0 and (e2_t / s2_t) < 1.5, (e2_t, s2_t)


#: What the bank keeps of the residuals: the spread behind ``sigma`` and its
#: weight, the grid's selection scores and the drift detectors.
RESIDUAL_STATE = ("resid_var", "resid_w", "selection", "drift")


def _counts(late: bool, n: int = 500) -> pl.DataFrame:
    r = np.random.default_rng(885)
    x = r.normal(size=(n, 2))
    t = np.arange(n, dtype=float)
    y = r.poisson(np.exp(0.3 + x @ np.array([0.5, -0.3]))).astype(float)
    delay = np.floor(r.random(n) * 25.0) if late else np.zeros(n)
    return pl.DataFrame({"t": t, "lt": t + delay, "x0": x[:, 0], "x1": x[:, 1], "y": y})


def _grid_run(df: pl.DataFrame, **kw: object) -> tuple[pl.DataFrame, dict]:
    """The rows of a half-life grid of 8 and 20, and its state's residual sums."""
    s = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        family="poisson",
        clock="t",
        gap_cap=50.0,
        label_clock="lt",
        half_life=[8.0, 20.0],
        selection_half_life=20.0,
        emit_selected=True,
        emit_sigma=True,
        emit_drift=True,
        drift_threshold=50.0,
        **{"emit_se_eta": True, "min_weight": 0.0, **kw},
    )
    bank = rp.ModelBank([s], threads=1)
    out = bank.fit_predict(df)["m"].struct.unnest()
    kept = json.loads(bank.write_json())["states"][0][0][1]["persisted"]
    return out, {k: kept[k] for k in RESIDUAL_STATE}


def _values(out: pl.DataFrame, field: str, h: int) -> np.ndarray:
    return out[f"{field}_y@h{h}"].cast(pl.Float64).fill_null(np.nan).to_numpy()


def _folded(df: pl.DataFrame, e2: np.ndarray, h: float) -> np.ndarray:
    """``sum(a e2) / sum(a)`` before each row, over the rows learned by then
    whose ``e2`` is finite, ``a = 0.5 ** (age / h)`` from the newest learned."""
    t, lt = df["t"].to_numpy(), df["lt"].to_numpy()
    out = np.full(t.size, np.nan)
    for i in range(1, t.size):
        learned = np.flatnonzero(lt[:i] <= t[i])
        rows = learned[np.isfinite(e2[learned])]
        if rows.size:
            a = 0.5 ** ((t[learned].max() - t[rows]) / h)
            out[i] = (a * e2[rows]).sum() / a.sum()
    return out


def _holds_its_identified_rows(df: pl.DataFrame, out: pl.DataFrame, state: dict) -> None:
    """``sigma``, the selection scores and the drift detectors are of the rows
    ``out`` predicts, ``out`` being a run with no floor."""
    last = df.height - 1
    learned = np.flatnonzero(df["lt"].to_numpy()[:last] <= df["t"].to_numpy()[last])
    for j, h in enumerate((8, 20)):
        e2 = (df["y"].to_numpy() - _values(out, "pred", h)) ** 2
        sigma = _values(out, "sigma", h)
        np.testing.assert_allclose(sigma, np.sqrt(_folded(df, e2, h)), rtol=1e-10)
        # The score ages a late row's weight at the slot's own half-life, not
        # at the score's: of late rows, checked where the two are one.
        if h == 20 or (df["lt"] == df["t"]).all():
            score = _folded(df, e2, 20.0)[last]
            np.testing.assert_allclose(state["selection"][j][0][0], score, rtol=1e-10)
        # The detector takes `|resid| / sigma` as a row is learned, so not the
        # first of them, which finds no `sigma`.
        assert state["drift"][j][0]["n"] == np.isfinite(e2[learned]).sum() - 1


@pytest.mark.parametrize("late", [False, True], ids=["in_order", "late"])
def test_a_row_under_the_floor_joins_the_spread_and_an_unidentified_one_does_not(late):
    """``min_weight`` withholds a prediction the fit has, and ``max_se`` says
    the fit has none to give. So the residual of a row under the floor is in
    ``sigma``, the selection scores and the drift detector, and that of a
    ``not_identified`` row is in none of them, under the floor or past it."""
    df = _counts(late)
    ungated, _ = _grid_run(df, max_se=1e6)
    out, state = _grid_run(df)
    floored, floored_state = _grid_run(df, min_weight=9.0)

    _holds_its_identified_rows(df, out, state)
    assert floored_state == state
    for h in (8, 20):
        assert _values(floored, "sigma", h).tobytes() == _values(out, "sigma", h).tobytes()
        reasons = floored[f"withheld_reason@h{h}"].cast(pl.String).to_numpy()
        fitted, served = (np.isfinite(_values(o, "pred", h)) for o in (ungated, out))
        under = reasons == "below_min_weight"
        # Both kinds of row are there: under the floor with a fit the gate
        # passes, and refused by the gate where the fit has a number.
        assert (under & served).any()
        assert (~served & fitted).any()
        # Folding the refused rows' numbers would read another spread.
        e2 = (df["y"].to_numpy() - _values(ungated, "pred", h)) ** 2
        with_them = np.sqrt(_folded(df, e2, h))
        gap = np.abs(with_them / _values(out, "sigma", h) - 1.0)
        assert np.nanmax(gap) > 0.01


@pytest.mark.parametrize("late", [False, True], ids=["in_order", "late"])
def test_a_residual_joins_the_spread_on_one_side_of_max_se_only(late):
    """``max_se`` a part in 1e9 above a row's own standard error serves the row
    and folds its residual; as far below, neither, and nothing else moves
    before that residual is due."""
    df = _counts(late)
    ungated, _ = _grid_run(df, max_se=1e6)
    se = _values(ungated, "se_eta", 8)
    # A row well into the stream with the gate's error high, its label known
    # inside the stream.
    row = 200 + int(np.nanargmax(se[200:400]))
    above, above_state = _grid_run(df, max_se=float(se[row]) * (1 + 1e-9))
    below, below_state = _grid_run(df, max_se=float(se[row]) * (1 - 1e-9))
    _holds_its_identified_rows(df, above, above_state)
    _holds_its_identified_rows(df, below, below_state)

    served = [np.isfinite(_values(o, "pred", 8)) for o in (above, below)]
    assert np.flatnonzero(served[0] != served[1]).tolist() == [row]
    assert served[0][row]
    assert below["withheld_reason@h8"][row] == "not_identified"
    a, b = _values(above, "sigma", 8), _values(below, "sigma", 8)
    due = max(row + 1, int(np.flatnonzero(df["t"].to_numpy() >= df["lt"][row])[0]))
    assert a[:due].tobytes() == b[:due].tobytes()
    assert abs(a[due] / b[due] - 1.0) > 1e-6
    assert above_state["drift"][0][0]["n"] == below_state["drift"][0][0]["n"] + 1


@pytest.mark.parametrize("family", ["binomial", "poisson"])
@pytest.mark.parametrize("sigma", [1.0, 1.5])
@pytest.mark.parametrize("half_life", [20.0, 100.0])
def test_the_gates_error_covers_at_log_normal_weights(
    family: str, sigma: float, half_life: float
) -> None:
    """``η̂ ± 1.96 se_eta`` holds the true ``η`` on the served rows of streams
    whose weights are log-normal and drawn apart from the rows, as it does at
    weights of 1: the gate reads the rows at Kish's size. Ten streams of
    1,500 rows a setting, the rows after the 200th. The weights taken as
    precisions, as 2.2.0 took them, it held 39% to 80% of them."""
    slopes = np.array([0.5, -0.3, 0.4])
    inside, served = [], []
    for seed in range(10):
        rng = np.random.default_rng([9171, seed])
        X = rng.standard_normal((1500, 3)) * 0.4
        eta = X @ slopes
        if family == "binomial":
            y = (rng.random(1500) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
        else:
            y = rng.poisson(np.exp(eta)).astype(float)
        w = np.exp(sigma * rng.standard_normal(1500))
        spec = rp.spec.glm(
            "m",
            targets=["y"],
            features=["x0", "x1", "x2"],
            family=family,  # type: ignore[arg-type]
            half_life=half_life,
            weight="w",
            emit_se_eta=True,
        )
        df = pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "x2": X[:, 2], "y": y, "w": w})
        out = rp.ModelBank([spec], threads=1).fit_predict(df).unnest("m")[200:]
        p = out["pred_y"].to_numpy().astype(float)
        se = out["se_eta_y"].to_numpy().astype(float)
        ok = np.isfinite(p)
        served.append(ok.mean())
        fit = np.log(p[ok] / (1.0 - p[ok])) if family == "binomial" else np.log(p[ok])
        inside.append(np.abs(fit - eta[200:][ok]) <= 1.96 * se[ok])
    assert np.mean(served) > 0.3, served
    cover = np.concatenate(inside).mean()
    assert 0.93 <= cover <= 0.99, cover
