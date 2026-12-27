"""``hmm`` with ``targets``: a Markov-switching regression (PLAN 806).

The oracle is statsmodels' ``MarkovRegression``:

- ``.filter(params)`` at given parameters, which ``learn=False`` filters at:
  the filtered and predicted regime probabilities and each row's
  log-likelihood, at two and three regimes, shared and switching
  coefficients and variances, and the intercept autoregression ``order=p``
  against ``MarkovRegression`` with the lags as ``exog``;
- ``.fit()`` for the estimates: the start's batch EM over every row equals
  statsmodels' maximum likelihood to the optimizers' tolerance, and the
  online EM after a short start is held within a few standard errors.

scikit-learn's ``Ridge`` is the oracle of ``precision_prior``'s pull, on
regimes so far apart that each row's is certain.

Plus the library's own invariants: one chunk or many, a save and load in the
start and after it, and rows of weight 0.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from rheon import polars as rp

TIER = "essential"

#: The filtered and predicted probabilities, absolute, and the
#: log-likelihood relative to ``1 + |loglik|``, at given parameters.
#: Measured 2026-12-19 (aarch64, macOS) at seeds 0-9: at most 8.8e-15 over
#: ``FILTER_CASES``, and 1.9e-14 (two regimes) and 2.3e-12 (three) with
#: time-varying transitions.
FILTER_TOL = 1e-11

#: The estimates against statsmodels' ``MarkovRegression.fit()``, in its
#: standard errors (the largest over the six parameters). Measured
#: 2026-12-19 over seeds 10-29 (``.claude/coord/markov-switching-806/
#: seeds.log``): the start's batch EM over 2,000 rows within 0.10 (median
#: 0.013), and the online EM, 300 rows to its start and 4,700 online at no
#: decay, within 2.2 (median 0.16), largest where the regimes overlap (seed
#: 22: intercepts 0.6 apart at standard deviations of 1 and 1.5). Seed 26 is
#: left out: statsmodels' fit collapses a variance to 2e-28 on one row,
#: where the start and the online fit are within 0.05 of the true
#: parameters. The start does not reach statsmodels' to the optimizers'
#: tolerance because the objectives differ by the first row: statsmodels
#: reads the known start as that row's predicted probabilities, this model
#: steps it once by the transition matrix. The bounds are ten times the
#: measurement at the seeds the tests use (0.0049 and 0.050).
START_SE = 0.05
ONLINE_SE = 0.5
#: The start's fit at a ridge of 1e-3 rows and ``prior_rows`` at 1e-8, wherever
#: the feature's zero is, against statsmodels' in its standard errors.
SHIFTED_SE = 0.05


def symmetric_pi(k: int, stay: float) -> np.ndarray:
    """A sticky symmetric matrix, so doubly stochastic: the uniform start
    maps to itself, which is where statsmodels' known start two steps before
    the first row lands where this filter starts."""
    pi = np.full((k, k), (1.0 - stay) / (k - 1))
    np.fill_diagonal(pi, stay)
    return pi


def simulate(seed: int, k: int, n: int, d: int, order: int, stay: float = 0.93) -> dict[str, Any]:
    """A chain over ``k`` regimes and a target regressed on ``d`` features
    and ``order`` of its own lags, regime by regime."""
    rng = np.random.default_rng(seed)
    pi = symmetric_pi(k, stay)
    const = np.sort(rng.normal(0.0, 3.0, k))
    beta = rng.normal(0.0, 1.0, (k, d))
    phi = rng.uniform(-0.4, 0.4, (k, order))
    sd = rng.uniform(0.5, 1.5, k)
    x = rng.standard_normal((n, d))
    s = np.zeros(n, dtype=int)
    y = np.zeros(n)
    for t in range(n):
        if t > 0:
            s[t] = rng.choice(k, p=pi[s[t - 1]])
        mean = const[s[t]] + x[t] @ beta[s[t]]
        for i in range(order):
            if t - i - 1 >= 0:
                mean += phi[s[t], i] * y[t - i - 1]
        y[t] = mean + sd[s[t]] * rng.standard_normal()
    return {"pi": pi, "const": const, "beta": beta, "phi": phi, "sd": sd, "x": x, "y": y, "s": s}


def frame(sim: dict[str, Any]) -> pl.DataFrame:
    cols = {f"x{j}": sim["x"][:, j] for j in range(sim["x"].shape[1])}
    return pl.DataFrame({**cols, "y": sim["y"]})


def features(sim: dict[str, Any]) -> list[str]:
    return [f"x{j}" for j in range(sim["x"].shape[1])]


#: (regimes, features, order, switching_exog, switching_variance)
FILTER_CASES = [
    (2, 1, 0, True, True),
    (2, 2, 0, False, True),
    (3, 1, 0, True, False),
    (2, 1, 2, True, True),
    (3, 0, 1, True, True),
]


def given_params(sim: dict[str, Any], sw_exog: bool, sw_var: bool) -> tuple[list, list]:
    """Each regime's coefficients (intercept, features, lags) and variance,
    the shared ones made equal across the regimes."""
    k = len(sim["const"])
    beta = sim["beta"].copy()
    if not sw_exog:
        beta[:] = beta[0]
    sd = sim["sd"].copy()
    if not sw_var:
        sd[:] = sd.mean()
    rows = [np.concatenate([[sim["const"][r]], beta[r], sim["phi"][r]]) for r in range(k)]
    return np.concatenate(rows).tolist(), (sd**2).tolist()


def filter_errors(seed: int, case: tuple) -> tuple[float, float, float]:
    k, d, order, sw_exog, sw_var = case
    sim = simulate(seed, k, 400, d, order)
    coefs, variances = given_params(sim, sw_exog, sw_var)
    spec = rp.spec.hmm(
        "h",
        targets=["y"],
        features=features(sim),
        n_components=k,
        precision_prior=1e-2,
        half_life=float("inf"),
        min_weight=0.0,
        learn=False,
        transition=sim["pi"].ravel().tolist(),
        order=order,
        switching_exog=sw_exog,
        switching_variance=sw_var,
        coefs=coefs,
        variances=variances,
    )
    out = rp.ModelBank([spec]).fit_predict(frame(sim))["h"].struct.unnest()[order:]
    y = sim["y"]
    lags = [y[order - i - 1 : len(y) - i - 1] for i in range(order)]
    exog = np.column_stack([sim["x"][order:], *lags]) if d + order else None
    model = MarkovRegression(
        y[order:],
        k_regimes=k,
        trend="c",
        exog=exog,
        switching_exog=sw_exog if d else True,
        switching_variance=sw_var,
    )
    model.initialize_known(np.full(k, 1.0 / k))
    m = d + order
    value: dict[str, float] = {}
    for i in range(k):
        for j in range(k - 1):
            value[f"p[{i}->{j}]"] = sim["pi"][i, j]
        value[f"const[{i}]"] = coefs[i * (1 + m)]
        for j in range(m):
            value[f"x{j + 1}[{i}]"] = coefs[i * (1 + m) + 1 + j]
            value[f"x{j + 1}"] = coefs[1 + j]
        value[f"sigma2[{i}]"] = variances[i]
        value["sigma2"] = variances[0]
    res = model.filter(np.array([value[name] for name in model.param_names]))
    want_filtered = np.vstack([np.full(k, 1.0 / k), res.filtered_marginal_probabilities[:-1]])
    filtered = out.select(f"filtered_state{j}" for j in range(k)).to_numpy()
    predicted = out.select(f"predicted_state{j}" for j in range(k)).to_numpy()
    loglik = out["loglik"].to_numpy()
    return (
        float(np.abs(filtered - want_filtered).max()),
        float(np.abs(predicted - res.predicted_marginal_probabilities).max()),
        float((np.abs(loglik - res.llf_obs) / (1.0 + np.abs(res.llf_obs))).max()),
    )


@pytest.mark.parametrize("case", FILTER_CASES)
def test_the_filter_is_statsmodels(case):
    worst = max(max(filter_errors(seed, case)) for seed in range(10))
    print(f"{case}: worst {worst:.2e}")
    assert worst <= FILTER_TOL, worst


def tvtp_errors(seed: int, k: int) -> tuple[float, float, float]:
    """The filter with time-varying transitions, ``softmax_l(A_kl + B_kl
    z_t)``, at given parameters, against ``MarkovRegression(exog_tvtp=[1,
    z])``, with one lag of the target. ``A`` puts row 1's matrix at the
    sticky symmetric one: row 1 is the first with its lag, the first the
    chain steps on, and statsmodels' first, whose known start two steps
    before it lands where the uniform start does (both steps read its
    matrix); statsmodels' coefficient of ``j
    -> i`` is ``(A_ji - A_j,K-1, B_ji - B_j,K-1)``, its last regime's logit
    fixed at 0."""
    sim = simulate(seed, k, 400, 1, 1)
    rng = np.random.default_rng(seed + 1000)
    z = rng.standard_normal(400)
    b = rng.normal(0.0, 1.5, (k, k))
    a = np.log(symmetric_pi(k, 0.93)) - b * z[1] + rng.normal(0.0, 2.0, (k, 1))
    coefs, variances = given_params(sim, True, True)
    spec = rp.spec.hmm(
        "h",
        targets=["y"],
        features=["x0"],
        n_components=k,
        precision_prior=1e-2,
        half_life=float("inf"),
        min_weight=0.0,
        learn=False,
        exog_tvtp="z",
        tvtp_coef=[a.ravel().tolist(), b.ravel().tolist()],
        order=1,
        switching_variance=True,
        coefs=coefs,
        variances=variances,
    )
    df = frame(sim).with_columns(z=pl.Series(z))
    out = rp.ModelBank([spec]).fit_predict(df)["h"].struct.unnest()[1:]
    y = sim["y"]
    model = MarkovRegression(
        y[1:],
        k_regimes=k,
        trend="c",
        exog=np.column_stack([sim["x"][1:], y[:-1]]),
        switching_variance=True,
        exog_tvtp=np.column_stack([np.ones(399), z[1:]]),
    )
    model.initialize_known(np.full(k, 1.0 / k))
    value: dict[str, float] = {}
    for i in range(k):
        for j in range(k - 1):
            value[f"p[{i}->{j}].tvtp0"] = a[i, j] - a[i, k - 1]
            value[f"p[{i}->{j}].tvtp1"] = b[i, j] - b[i, k - 1]
        value[f"const[{i}]"] = coefs[i * 3]
        value[f"x1[{i}]"] = coefs[i * 3 + 1]
        value[f"x2[{i}]"] = coefs[i * 3 + 2]
        value[f"sigma2[{i}]"] = variances[i]
    res = model.filter(np.array([value[name] for name in model.param_names]))
    want_filtered = np.vstack([np.full(k, 1.0 / k), res.filtered_marginal_probabilities[:-1]])
    filtered = out.select(f"filtered_state{j}" for j in range(k)).to_numpy()
    predicted = out.select(f"predicted_state{j}" for j in range(k)).to_numpy()
    loglik = out["loglik"].to_numpy()
    return (
        float(np.abs(filtered - want_filtered).max()),
        float(np.abs(predicted - res.predicted_marginal_probabilities).max()),
        float((np.abs(loglik - res.llf_obs) / (1.0 + np.abs(res.llf_obs))).max()),
    )


@pytest.mark.parametrize("k", [2, 3])
def test_the_filter_with_time_varying_transitions_is_statsmodels(k):
    worst = max(max(tvtp_errors(seed, k)) for seed in range(10))
    print(f"tvtp k={k}: worst {worst:.2e}")
    assert worst <= FILTER_TOL, worst


def test_the_prediction_is_the_regime_weighted_mean():
    sim = simulate(3, 2, 300, 1, 0)
    coefs, variances = given_params(sim, True, True)
    spec = rp.spec.hmm(
        "h",
        targets=["y"],
        features=["x0"],
        n_components=2,
        precision_prior=1e-2,
        half_life=float("inf"),
        min_weight=0.0,
        learn=False,
        transition=sim["pi"].ravel().tolist(),
        switching_variance=True,
        coefs=coefs,
        variances=variances,
    )
    out = rp.ModelBank([spec]).fit_predict(frame(sim))["h"].struct.unnest()
    p = out.select("predicted_state0", "predicted_state1").to_numpy()
    c = np.array(coefs).reshape(2, 2)
    mu = c[:, 0] + np.outer(sim["x"][:, 0], c[:, 1])
    want = (p * mu).sum(axis=1)
    assert np.abs(out["pred_y"].to_numpy() - want).max() < 1e-12 * (1 + np.abs(want).max())


def fit_spec(warm_rows: int, **kw: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "precision_prior": 1e-8,
        "prior_rows": 1e-8,
        "half_life": float("inf"),
        "min_weight": 0.0,
        "switching_variance": True,
        **kw,
    }
    return rp.spec.hmm(
        "h", targets=["y"], features=["x0"], n_components=2, warm_rows=warm_rows, **settings
    )


def regimes(coef: list[float]) -> np.ndarray:
    """Each regime's (intercept, slope, variance), in order of intercept."""
    c = np.array(coef).reshape(2, 3)
    return c[np.argsort(c[:, 0])]


def statsmodels_fit(sim: dict[str, Any], n: int) -> tuple[np.ndarray, np.ndarray]:
    """statsmodels' maximum likelihood estimates of each regime's (intercept,
    slope, variance), in order of intercept, and their standard errors."""
    model = MarkovRegression(
        sim["y"][:n], k_regimes=2, trend="c", exog=sim["x"][:n], switching_variance=True
    )
    model.initialize_known(np.full(2, 0.5))
    res = model.fit(disp=False)
    p = dict(zip(model.param_names, res.params, strict=True))
    se = dict(zip(model.param_names, res.bse, strict=True))
    names = [[f"const[{i}]", f"x1[{i}]", f"sigma2[{i}]"] for i in range(2)]
    c = np.array([[p[a] for a in row] for row in names])
    e = np.array([[se[a] for a in row] for row in names])
    order = np.argsort(c[:, 0])
    return c[order], e[order]


def test_the_start_is_statsmodels_maximum_likelihood():
    """The start's batch EM over every row converges to statsmodels' fit:
    EM and statsmodels' EM-then-BFGS reach the same maximum, with the prior
    at 1e-8 of a row, within ``START_SE`` of a standard error."""
    sim = simulate(11, 2, 2000, 1, 0, stay=0.95)
    bank = rp.ModelBank([fit_spec(2000)])
    bank.fit_predict(frame(sim))
    got = regimes(bank.coef("h")["coef"].to_list())
    want, se = statsmodels_fit(sim, 2000)
    assert (np.abs(got - want) / se).max() < START_SE


@pytest.mark.parametrize("shift", [0.0, 1e3, 1e9])
def test_the_start_is_statsmodels_wherever_a_features_zero_is(shift):
    """At a ridge of 1e-3 rows, the start's fit over a feature moved by
    ``shift`` is statsmodels' fit of the feature where it was, the intercept
    read at the shift: the ridge takes nothing from a slope for the
    feature's distance from 0."""
    sim = simulate(11, 2, 2000, 1, 0, stay=0.95)
    want, se = statsmodels_fit(sim, 2000)
    moved = {**sim, "x": sim["x"] + shift}
    bank = rp.ModelBank([fit_spec(2000, precision_prior=1e-3)])
    bank.fit_predict(frame(moved))
    c = np.array(bank.coef("h")["coef"].to_list()).reshape(2, 3)
    c[:, 0] += shift * c[:, 1]
    got = c[np.argsort(c[:, 0])]
    assert (np.abs(got - want) / se).max() < SHIFTED_SE


@pytest.mark.parametrize("ridge", [1e-3, 5.0])
@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e4])
@pytest.mark.parametrize("shift", [0.0, 1e3, 1e9])
def test_each_regimes_fit_is_scikit_learns_ridge(shift, scale, ridge):
    """Two regimes 1,000 apart, so each row's regime is certain: each
    regime's slopes are scikit-learn's ``Ridge`` (which leaves the level out
    of its penalty) of its own rows less the prior's line, on features
    standardized by ``StandardScaler`` over both regimes' rows, each less its
    regime's mean. Its level at the features' mean is the rows' mean and
    ``ridge`` rows of the prior's, and its variance is the rows' about that
    fit, with ``prior_rows`` of the given one."""
    rng = np.random.default_rng(5)
    n = 400
    s = (np.arange(n) // 20) % 2
    x = rng.normal(size=(n, 2)) + np.outer(s, [3.0, -1.0])
    slopes = np.array([[2.0, -0.5], [-1.0, 0.8]])
    y = 1000.0 * s + (slopes[s] * x).sum(axis=1) + 0.3 * rng.normal(size=n)
    # The prior's line, given about the features' old zero.
    level, prior = np.array([0.5, 999.0]), np.array([[1.5, 0.0], [-0.5, 0.0]])
    given = np.c_[level - shift * prior.sum(axis=1), prior / scale]
    spec = rp.spec.hmm(
        "h",
        targets=["y"],
        features=["x0", "x1"],
        n_components=2,
        precision_prior=ridge,
        prior_rows=2.0,
        half_life=float("inf"),
        switching_variance=True,
        coefs=given.ravel().tolist(),
        variances=[1.0, 2.0],
    )
    bank = rp.ModelBank([spec])
    bank.fit_predict(pl.DataFrame({"y": y, **{f"x{j}": scale * (x[:, j] + shift) for j in (0, 1)}}))
    got = np.array(bank.coef("h")["coef"].to_list()).reshape(2, 4)
    got[:, 1:3] *= scale
    own_mean = np.array([x[s == k].mean(axis=0) for k in range(2)])
    standard = StandardScaler().fit(x - own_mean[s])
    for k in range(2):
        xk, yk = x[s == k], y[s == k]
        off = yk - level[k] - xk @ prior[k]
        fit = Ridge(alpha=ridge, tol=1e-14).fit(standard.transform(xk), off)
        slope = fit.coef_ / standard.scale_
        mean = off.mean() * len(yk) / (len(yk) + ridge)
        resid = off - mean - (xk - xk.mean(axis=0)) @ slope
        variance = (resid @ resid + 2.0 * [1.0, 2.0][k]) / (len(yk) + 2.0)
        at_mean = level[k] + xk.mean(axis=0) @ prior[k] + mean
        # The values' own rounding at the shift, and the line's at 0: the sums
        # are about the first row, so nothing goes with the shift's square.
        tol = 1e-9 + 1e-15 * shift
        np.testing.assert_allclose(got[k, 1:3], prior[k] + slope, atol=tol, rtol=0)
        held = got[k, 0] + got[k, 1:3] @ (xk.mean(axis=0) + shift)
        np.testing.assert_allclose(held, at_mean, atol=tol, rtol=0)
        # The second regime's sums are of targets 1,000 from the first row's.
        np.testing.assert_allclose(got[k, 3], variance, atol=10 * tol, rtol=0)


def test_the_online_fit_is_held_to_statsmodels():
    """300 rows to the start, then 4,700 online at no decay: the online
    EM's estimates are within ``ONLINE_SE`` of a standard error of
    statsmodels' fit of every row. The online EM reads each row's statistic
    at the parameters in force when it came, so it is not the batch
    maximum; the regimes it assigns are the simulation's on 90% of rows."""
    sim = simulate(12, 2, 5000, 1, 0, stay=0.95)
    bank = rp.ModelBank([fit_spec(300)])
    out = bank.fit_predict(frame(sim))["h"].struct.unnest()
    got = regimes(bank.coef("h")["coef"].to_list())
    want, se = statsmodels_fit(sim, 5000)
    assert (np.abs(got - want) / se).max() < ONLINE_SE
    state = out["state"][300:].to_numpy()
    s = sim["s"][300:]
    share = max(np.mean(state == s), np.mean(state != s))
    assert share > 0.9


def test_one_chunk_or_many_and_a_saved_state(tmp_path):
    sim = simulate(13, 2, 1500, 1, 2)
    df = frame(sim)
    spec = fit_spec(200, order=2, half_life=300.0)
    want = rp.ModelBank([spec]).fit_predict(df)["h"].struct.unnest().drop("coef")
    for size in (1, 37, 500):
        bank = rp.ModelBank([spec])
        parts = [bank.fit_predict(df[i : i + size]) for i in range(0, df.height, size)]
        got = pl.concat(parts)["h"].struct.unnest().drop("coef")
        assert want.equals(got), size
    for at in (100, 900):
        bank = rp.ModelBank([spec])
        head = bank.fit_predict(df[:at])
        path = tmp_path / f"bank{at}.msgpack"
        bank.save(str(path))
        tail = rp.ModelBank.load(str(path)).fit_predict(df[at:])
        got = pl.concat([head, tail])["h"].struct.unnest().drop("coef")
        assert want.equals(got), at


def test_rows_of_weight_zero_are_predicted_and_teach_nothing():
    sim = simulate(14, 2, 800, 1, 1)
    df = frame(sim).with_columns(w=pl.Series([0.0 if i % 5 == 3 else 1.0 for i in range(800)]))
    spec = fit_spec(150, order=1, weight="w", half_life=200.0)
    out = rp.ModelBank([spec]).fit_predict(df)["h"].struct.unnest()
    kept = df.filter(pl.col("w") > 0)
    alone = rp.ModelBank([spec]).fit_predict(kept)["h"].struct.unnest()
    mask = (df["w"] > 0).to_numpy()
    cols = ["filtered_state0", "predicted_state0", "loglik", "pred_y"]
    assert out.filter(pl.Series(mask)).select(cols).equals(alone.select(cols))
    assert out.filter(~pl.Series(mask))["pred_y"][50:].null_count() == 0


def test_settings_that_do_not_fit_are_refused():
    fit = {"features": ["x"], "n_components": 2, "precision_prior": 1.0}
    for targets, held in [([], "is empty"), (["y", "z"], "lists 2")]:
        with pytest.raises(ValueError, match=f"hmm takes one target, .* but targets {held}"):
            rp.ModelBank([rp.spec.hmm("h", targets=targets, **fit)])
    with pytest.raises(TypeError, match="targets must be a list of strs"):
        rp.spec.hmm("h", targets="y", **fit)
    # The parameter is `targets` alone, as every model's.
    with pytest.raises(TypeError, match='takes no parameter "target"'):
        rp.spec.hmm("h", target="y", **fit)
    with pytest.raises(ValueError, match="covariance_type"):
        rp.spec.hmm(
            "h",
            targets=["y"],
            features=["x"],
            n_components=2,
            precision_prior=1.0,
            covariance_type="diag",
            means=[0.0, 1.0],
            covs=[1.0, 1.0],
        )
    with pytest.raises(ValueError, match="regression's setting"):
        rp.spec.hmm("h", features=["x"], n_components=2, precision_prior=1.0, order=2)
