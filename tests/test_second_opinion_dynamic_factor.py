"""Second opinions on ``dynamic_factor``: at given parameters its predictions
and filtered factors are statsmodels' ``DynamicFactor(...).filter(params)``
and its smoothed factors ``.smooth(params)``; estimated, its predictions
match ``DynamicFactorMQ.fit()``'s in mean squared error, a persistent factor's
included. The Rust side is
``crates/rheon-core/src/dynamic_factor/tests.rs``.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "mixed"


def _factor_panel(n: int, r: int, rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """``rows`` rows of ``n`` series on ``r`` factors of a VAR(1) at 0.5,
    each series a mean and a variance of its own, and the parameters in
    statsmodels' ``DynamicFactor(..., exog=ones)`` order."""
    rng = np.random.default_rng(seed)
    lam, mu, s2 = rng.normal(0, 0.8, (n, r)), rng.normal(0, 1, n), 0.3 + 0.1 * np.arange(n)
    f, ys = np.zeros(r), np.empty((rows, n))
    for t in range(rows + 200):
        f = 0.5 * f + rng.standard_normal(r)
        if t >= 200:
            ys[t - 200] = mu + lam @ f + np.sqrt(s2) * rng.standard_normal(n)
    return ys, np.concatenate([lam.ravel(), mu, s2, (0.5 * np.eye(r)).ravel()])


def test_dynamic_factor_at_given_params_is_statsmodels_filter_and_smoother():
    """``dynamic_factor`` at ``params`` is statsmodels'
    ``DynamicFactor(endog, k_factors, factor_order, exog=ones)``: the
    one-step predictions and the filtered factors its ``.filter(params)``,
    with a tenth of the values missing (measured to 1.3e-15); the factors
    smoothed ``smooth_lag`` rows back its ``.smooth(params)`` over the rows
    so far (to 4.4e-16)."""
    from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor

    ys, params = _factor_panel(6, 2, 400, 1)
    ys[np.random.default_rng(2).random(ys.shape) < 0.1] = np.nan
    cols = [f"y{i}" for i in range(6)]
    model = lambda y: DynamicFactor(y, k_factors=2, factor_order=1, exog=np.ones((len(y), 1)))  # noqa: E731
    res = model(ys).filter(params)
    spec = rp.spec.dynamic_factor("d", targets=cols, n_factors=2, params=list(params), smooth_lag=3)
    out = (
        rp.ModelBank([spec], threads=1)
        .fit_predict(pl.DataFrame(dict(zip(cols, ys.T, strict=True))))
        .unnest("d")
    )
    pred = out.select(f"pred_{c}" for c in cols).to_numpy()
    assert np.max(np.abs(pred - res.forecasts.T)) < 1e-12
    factors = out.select("factor0", "factor1").to_numpy()
    assert np.max(np.abs(factors - res.filtered_state[:2].T)) < 1e-12
    smoothed = out.select("smoothed_factor0", "smoothed_factor1").to_numpy()
    for t in (3, 120, 399):
        want = model(ys[: t + 1]).smooth(params).smoothed_state[:2, t - 3]
        assert np.max(np.abs(smoothed[t] - want)) < 1e-12, t
    assert out["smoothed_for"][3] == 0


def test_dynamic_factor_estimated_predicts_as_statsmodels_dfmq_fit():
    """Estimated without a decay, ``dynamic_factor``'s one-step predictions
    over the last 1,000 of 3,000 rows have a mean squared error within 1.5%
    of ``DynamicFactorMQ.fit()``'s, which reads every row with parameters
    fitted to all of them (measured 0.36%), and within 1.5% of the filter at
    the true parameters (0.35%). The factors are identified only up to a
    rotation, so the comparison is of predictions, ``Λ f``, not loadings."""
    import pandas as pd
    from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    ys, params = _factor_panel(10, 2, 3000, 2)
    cols = [f"y{i}" for i in range(10)]
    spec = rp.spec.dynamic_factor("d", targets=cols, n_factors=2)
    out = (
        rp.ModelBank([spec], threads=1)
        .fit_predict(pl.DataFrame(dict(zip(cols, ys.T, strict=True))))
        .unnest("d")
    )
    pred = out.select(f"pred_{c}" for c in cols).to_numpy()
    mq = DynamicFactorMQ(pd.DataFrame(ys), factors=2, factor_orders=1, idiosyncratic_ar1=False)
    fitted = np.asarray(mq.fit(disp=False).predict())
    truth = DynamicFactor(ys, k_factors=2, factor_order=1, exog=np.ones((3000, 1))).filter(params)
    mse = lambda p: float(np.mean((ys[2000:] - p[2000:]) ** 2))  # noqa: E731
    assert mse(pred) < 1.015 * mse(fitted), (mse(pred), mse(fitted))
    assert mse(pred) < 1.015 * mse(truth.forecasts.T), (mse(pred), mse(truth.forecasts.T))


@pytest.mark.extended(reason="statsmodels' EM on 3,000 rows, eight fits")
@pytest.mark.parametrize("mean", [0.0, 5.0])
@pytest.mark.parametrize("phi", [0.98, 0.99])
def test_dynamic_factor_follows_a_persistent_factor_as_dfmq_does(phi, mean):
    """A factor of VAR coefficient ``phi`` near 1, on eight series of mean
    ``mean``: over the second half of 6,000 rows the one-step squared error
    is at most 1.005 times that of ``DynamicFactorMQ`` fitted by EM to the
    first half and filtered on over the second."""
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    rows, half = 6000, 3000
    for seed in (1, 2):
        rng = np.random.default_rng([905, seed])
        lam = rng.uniform(0.5, 1.5, 8)
        f, eps = np.empty(rows), rng.standard_normal(rows)
        f[0] = eps[0] / np.sqrt(1.0 - phi**2)
        for t in range(1, rows):
            f[t] = phi * f[t - 1] + eps[t]
        ys = mean + np.outer(f, lam) + rng.standard_normal((rows, 8))
        cols = [f"y{i}" for i in range(8)]
        spec = rp.spec.dynamic_factor("d", targets=cols, n_factors=1)
        out = (
            rp.ModelBank([spec], threads=1)
            .fit_predict(pl.DataFrame(dict(zip(cols, ys.T, strict=True))))
            .unnest("d")
        )
        pred = out.select(f"pred_{c}" for c in cols).to_numpy()
        first = DynamicFactorMQ(ys[:half], factors=1, factor_orders=1, idiosyncratic_ar1=False)
        on = first.fit(disp=False, maxiter=500).append(ys[half:])
        theirs = np.asarray(on.get_prediction().predicted_mean)
        ours = np.mean((ys[half:] - pred[half:]) ** 2)
        best = np.mean((ys[half:] - theirs[half:]) ** 2)
        print(f"phi {phi}, mean {mean}, seed {seed}: {ours / best:.5f}")
        assert ours <= 1.005 * best, (seed, ours / best)


def _model_state(bank) -> dict:
    """The one ``dynamic_factor`` state in a bank, from its JSON export."""

    def find(node):
        if isinstance(node, dict):
            if "DynamicFactor" in node:
                return node["DynamicFactor"]
            node = list(node.values())
        if isinstance(node, list):
            for child in node:
                if (got := find(child)) is not None:
                    return got
        return None

    got = find(json.loads(bank.write_json(pretty=False)))
    assert got is not None
    return got


@pytest.mark.parametrize("half_life", [None, 80.0])
def test_dynamic_factor_starts_on_the_evidence_statsmodels_and_scipy_give(half_life):
    """The evidence that starts the model, row by row: each row of a fit on
    trial multiplies it by the row's density under the fit over its density
    under independent series, at the row's weight over the earlier rows' mean weight.
    The first is statsmodels' ``KalmanFilter.loglike`` at the saved
    parameters and filter; the second ``scipy.stats.t.logpdf`` of each
    series about its own past mean, of every row counted once or of the
    decayed weighted rows, whichever predicts the row better. The model
    starts on the first row it reaches 1,000."""
    from scipy.stats import t as student
    from statsmodels.tsa.statespace.kalman_filter import KalmanFilter

    n, rows = 8, 200
    rng = np.random.default_rng(961)
    lam = 0.35 * rng.uniform(0.5, 1.5, n)
    f, ys = 0.0, np.empty((rows, n))
    for i in range(rows):
        f = 0.9 * f + rng.standard_normal()
        ys[i] = 3.0 + lam * f + rng.standard_normal(n)
    ys[rng.random(ys.shape) < 0.1] = np.nan
    weights = np.exp(0.5 * rng.standard_normal(rows))
    lag = 1.0 if half_life is None else 0.5 ** (1.0 / half_life)
    cols = [f"y{i}" for i in range(n)]
    df = pl.DataFrame({**dict(zip(cols, ys.T, strict=True)), "w": weights}, nan_to_null=True)
    spec = rp.spec.dynamic_factor(
        "d", targets=cols, n_factors=1, weight="w", half_life=half_life or float("inf")
    )

    def null(seen: np.ndarray, w: np.ndarray, y: np.ndarray) -> float:
        total = 0.0
        for i in np.flatnonzero(~np.isnan(y)):
            on = ~np.isnan(seen[:, i])
            v, x = w[on], seen[on, i]
            mean = np.average(x, weights=v)
            kish = v.sum() ** 2 / (v**2).sum()
            s2 = np.average((x - mean) ** 2, weights=v) * kish / (kish - 1.0)
            total += student.logpdf(y[i], kish - 1.0, mean, np.sqrt(s2 * (1.0 + 1.0 / kish)))
        return total

    bank = rp.ModelBank([spec], threads=1)
    state, scored = None, 0
    for i in range(rows):
        before = state
        bank.fit_predict(df[i : i + 1])
        state = _model_state(bank)
        if before is None or before["start"]["trial"]["fits"] == 0:
            continue
        prm = {k: np.array(v) for k, v in before["prm"].items()}
        a, p = np.array(before["a"]), np.array(before["p"]).reshape(2, 2)
        kf = KalmanFilter(n, 1, k_posdef=1)
        kf.bind(ys[i : i + 1].copy())
        kf["design"], kf["obs_intercept"] = prm["lam"].reshape(n, 1), prm["mu"][:, None]
        kf["obs_cov"], kf["selection"] = np.diag(prm["s2"]), np.eye(1)
        kf["transition"], kf["state_cov"] = prm["tr"].reshape(1, 1), np.eye(1)
        phi = prm["tr"][0]
        kf.initialize_known(np.array([phi * a[0]]), np.array([[phi**2 * p[0, 0] + 1.0]]))
        decayed = weights[:i] * lag ** np.arange(i - 1, -1, -1)
        ln_p = max(null(ys[:i], np.ones(i), ys[i]), null(ys[:i], decayed, ys[i]))
        omega = decayed * lag
        power = min(1.0, weights[i] * omega.sum() / (omega**2).sum())
        want = before["start"]["trial"]["evidence"] * np.exp(power * (kf.loglike() - ln_p))
        scored += 1
        if state["start"] is None:
            assert want >= 1000.0
            break
        trial = state["start"]["trial"]
        if (j := trial["fits"]) > before["start"]["trial"]["fits"]:
            want += 1.0 / (j * (j + 1))
        assert trial["evidence"] == pytest.approx(want, rel=1e-7), i
        assert want < 1000.0
    assert state["start"] is None, "started"
    assert scored >= 5, scored
