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

CHI2_95_3 = 7.814727903251178  # scipy.stats.chi2.ppf(0.95, 3)


def _fit(y: np.ndarray):
    df = pl.DataFrame({"y": y, "t": np.arange(len(y), dtype=float)})
    spec = rp.spec.dist_fit(
        "m", targets=["y"], family="ged", quantiles=[0.05, 0.5], es_levels=[0.05],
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
        l, ls, n_ = theta
        if n_ <= 0.55 or n_ > 200:
            return 1e300
        return -_loglik(y, l, math.exp(ls), n_)

    res = optimize.minimize(neg, [loc, math.log(sd), got_nu], method="Nelder-Mead",
                            options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 20000})
    gain = 2.0 * (-res.fun - ll_fit)
    assert gain < 0.3 * bound, f"gain {gain:.3f} vs bound {bound:.3f}"
