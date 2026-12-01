"""The GED fit's convergence guard against scipy's likelihood (docs/records/GED-GUARD.md).

scipy's ``gennorm`` maximum likelihood is the second opinion: a fit the guard
calls identified must be within 0.3 times the bound of that maximum, where the
bound is the 95% chi-squared of its three parameters times the Kish factor.
"""

import math

import numpy as np
import polars as pl
import pytest
from scipy import optimize, stats

from rheon import polars as rp

TIER = "essential"

CHI2_95_3 = 7.814727903251178  # scipy.stats.chi2.ppf(0.95, 3)


def _fit(y: np.ndarray):
    df = pl.DataFrame({"y": y, "t": np.arange(len(y), dtype=float)})
    spec = rp.spec.dist_fit(
        "m",
        targets=["y"],
        family="ged",
        quantiles=[0.05, 0.5],
        es_levels=[0.05],
        half_life=float("inf"),
    )
    out = rp.ModelBank([spec]).fit_predict(df)["m"]
    last = out.tail(1)
    return (
        last.struct.field("loc_y").item(),
        last.struct.field("scale_y").item(),
        last.struct.field("nu_y").item(),
        last.struct.field("withheld_reason_y").item(),
    )


def _loglik(y, loc, sd, nu):
    return float(np.sum(stats.gennorm.logpdf(y, nu, loc=loc, scale=sd)))


@pytest.mark.parametrize("nu", [1.2, 4.0])
def test_an_identified_fit_is_within_the_bound_of_scipys_maximum(nu):
    rng = np.random.default_rng(7)
    n = 4000
    y = stats.gennorm.rvs(nu, loc=1.0, scale=2.0, size=n, random_state=rng)
    loc, sd, got_nu, reason = _fit(y)
    assert reason is None, reason
    bound = CHI2_95_3 * 1.0  # unit weights: the Kish factor is 1
    ll_fit = _loglik(y, loc, sd, got_nu)

    def neg(theta):
        loc_, ls, n_ = theta
        if n_ <= 0.55 or n_ > 200:
            return 1e300
        return -_loglik(y, loc_, math.exp(ls), n_)

    res = optimize.minimize(
        neg,
        [loc, math.log(sd), got_nu],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 20000},
    )
    gain = 2.0 * (-res.fun - ll_fit)
    assert gain < 0.3 * bound, f"gain {gain:.3f} vs bound {bound:.3f}"


def test_a_regime_change_under_decay_withholds_the_fit_until_the_new_regime_carries_the_weight():
    rng = np.random.default_rng(11)
    before = stats.gennorm.rvs(1.2, loc=1.0, scale=2.0, size=3000, random_state=rng)
    after = stats.gennorm.rvs(1.2, loc=4.0, scale=8.0, size=1000, random_state=rng)
    y = np.concatenate([before, after])
    df = pl.DataFrame({"y": y, "t": np.arange(len(y), dtype=float)})
    spec = rp.spec.dist_fit(
        "m",
        targets=["y"],
        family="ged",
        quantiles=[0.05, 0.5],
        es_levels=[0.05],
        half_life=500.0,
    )
    out = rp.ModelBank([spec]).fit_predict(df)["m"]
    reasons = out.struct.field("withheld_reason_y").to_list()
    # Four times the scale and a shift of three, from row 3,000: a thousand rows
    # later the new regime has not yet carried half the weight, and the fit is
    # withheld as not converged (the record's measurement at row 4,000).
    assert reasons[-1] == "not_converged", reasons[-1]


def test_the_shape_is_unidentified_for_a_normal_and_identified_for_a_heavy_tail():
    rng = np.random.default_rng(3)
    normal = stats.norm.rvs(loc=1.0, scale=2.0, size=6000, random_state=rng)
    loc, sd, nu, reason = _fit(normal)
    # The normal's own gennorm likelihood at its shape ν = 2 (scale √2 s.d.), against
    # scipy's normal: the likelihood ratio the record checks against χ²₁(0.95).
    lr = 2.0 * (
        float(np.sum(stats.gennorm.logpdf(normal, 2.0, loc=loc, scale=sd)))
        - float(np.sum(stats.norm.logpdf(normal, loc=loc, scale=sd / np.sqrt(2.0))))
    )
    assert reason == "shape_unidentified", reason
    assert lr < 3.841458820694124, lr

    heavy = stats.gennorm.rvs(1.2, loc=1.0, scale=2.0, size=8000, random_state=rng)
    loc, sd, nu, reason = _fit(heavy)
    assert reason is None, reason
    lr = 2.0 * (
        float(np.sum(stats.gennorm.logpdf(heavy, nu, loc=loc, scale=sd)))
        - float(np.sum(stats.norm.logpdf(heavy, loc=loc, scale=sd / np.sqrt(2.0))))
    )
    assert lr > 3.841458820694124, lr


@pytest.mark.parametrize("nu", [1.2, 4.0])
def test_over_seeds_an_identified_fit_is_never_beyond_three_times_the_bound(nu):
    for seed in range(6):
        rng = np.random.default_rng(100 + seed)
        y = stats.gennorm.rvs(nu, loc=1.0, scale=2.0, size=2000, random_state=rng)
        loc, sd, got_nu, reason = _fit(y)
        if reason is not None:
            continue
        ll_fit = _loglik(y, loc, sd, got_nu)

        def neg(theta, y=y):
            loc_, ls, n_ = theta
            if n_ <= 0.55 or n_ > 200:
                return 1e300
            return -_loglik(y, loc_, math.exp(ls), n_)

        res = optimize.minimize(
            neg,
            [loc, math.log(sd), got_nu],
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 20000},
        )
        gain = 2.0 * (-res.fun - ll_fit)
        assert gain < 3.0 * CHI2_95_3, f"seed {seed}: gain {gain:.3f}"
