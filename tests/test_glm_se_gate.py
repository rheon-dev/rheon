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
    scale=1.0) to rounding, and ``bank.summary()["error_inflation"]`` matches
    ``sqrt(1 + edf / n_kish)``."""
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
    res = sm.GLM(y, X, family=_sm_family(family), freq_weights=w).fit(scale=1.0)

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

    # Summary error_inflation matches sqrt(1 + edf / n_kish) (at ridge ~0, edf = k = 3).
    summ = bank.summary()
    row_s = summ.filter(pl.col("spec") == "m")
    got_summary = float(row_s["error_inflation"][0])
    want_summary = math.sqrt(1.0 + 3.0 / float(np.sum(w)))
    assert got_summary == pytest.approx(want_summary, rel=1e-6)


@pytest.mark.parametrize("half_life", [INF, 35.0])
def test_penalized_row_error_inflation_matches_numpy_with_and_without_decay(half_life: float):
    """With non-trivial ridge ``R = 2.0`` and optional exponential decay,
    ``error_inflation_y`` after refit matches ``sqrt(1 + W(η̂) s²)``, ``s² = ρ
    x̃'A x̃ + (1 - ρ) x̃'A P A x̃`` with ``A = (X'WX + P)⁻¹``, computed directly
    from numpy and the converged weights."""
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

    # Weighted variance of each feature for standardize=True penalty P = diag(0, R*s0, R*s1).
    x_raw = X[:, 1:]
    w_sum = float(np.sum(w_eff))
    means = (w_eff[:, None] * x_raw).sum(axis=0) / w_sum
    variances = (w_eff[:, None] * (x_raw - means) ** 2).sum(axis=0) / w_sum
    P = np.diag([0.0, R * variances[0], R * variances[1]])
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
        s2 = rho * q + (1.0 - rho) * float(a @ P @ a)
        want = math.sqrt(1.0 + math.exp(eta) * s2)
        assert infl[i] == pytest.approx(want, rel=1e-7), (half_life, i, infl[i], want)

    # Check summary error_inflation = sqrt(1 + tr(G A) / n_kish).
    edf = float(np.trace(G @ A))
    n_kish = (w_sum * w_sum) / float(np.sum(w_d2))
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
    every tenth row (``min_weight=[5.0, 5.0]``), ``y1`` passes from
    ``below_min_weight`` at row 40 to the gate's own decision. Between ``y1``'s
    rows its estimated dispersion stands still, so the gate's reading
    ``φ_read s²`` is ``s²`` times one constant there: each row is withheld
    exactly when its ``s²`` from ``y1``'s own five observations passes one
    threshold, a far query withheld and a near one served. At a count of 5
    the dispersion's bound is about 4.4 times its estimate, so every row
    there is withheld at the default ``max_se`` of 1; ``max_se=2`` puts the
    threshold among the rows. The
    factor matches exact numpy ``sqrt(1 + x~'(G + P)^-1 x~)`` to rounding,
    and every output agrees bit-for-bit with a single-target ``glm`` trained
    only on ``y1``."""
    n = 60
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
        min_weight=[5.0, 5.0],
        max_se=2.0,
        emit_error_inflation=True,
    )
    out = rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()
    reasons = out["withheld_reason"].cast(pl.String).to_list()
    pred_y1 = out["pred_y1"].to_list()
    infl_y1 = out["error_inflation_y1"].to_list()

    assert reasons[40] == "below_min_weight"
    assert all(p is None for p in pred_y1[:41])

    # Exact Gamma log-link `W = 1` oracle from y1's five observations (rows 0, 10, 20, 30, 40).
    xs = np.array([x[i] for i in range(0, 50, 10)])
    X = np.column_stack([np.ones(5), xs])
    A = np.linalg.inv(X.T @ X + np.diag([0.0, float(xs.var())]))
    s2s = []
    for i in range(41, 50):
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
        min_weight=5.0,
        max_se=2.0,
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
    ``statsmodels.GLM.fit(scale=1).get_prediction(x, which="linear").se`` times
    ``sqrt(φ)``, ``φ`` 1 for the Poisson and the binomial and, for the Gamma, the
    one dispersion the gate reads at every query; ``max_se`` withholds the
    queries above it and keeps those below."""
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
    res = sm.GLM(
        df["y"].to_numpy(), X, family=_sm_family(family), freq_weights=df["w"].to_numpy()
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
        dispersion_confidence=0.95,
        emit_se_eta=False,
    )
    assert base == same
    for key in ("max_se", "dispersion_confidence", "emit_se_eta"):
        assert key not in base["model"]
