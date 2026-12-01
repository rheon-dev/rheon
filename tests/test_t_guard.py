"""The t's and the skewed t's convergence guard against the likelihood's own
maximum (the trusted-share decrement the GED's guard has; docs/records/GED-GUARD.md).

The second opinion is the maximum of the same likelihood, computed by the
libraries: scipy's ``t.logpdf`` for the t, and arch's ``SkewStudent`` log
density for Hansen's skewed t (scipy has no Hansen skewed t), each maximized
by ``scipy.optimize.minimize`` from the fit. A fit the guard calls converged
must be within 0.3 times the bound of that maximum on a stream it fits, and
never beyond three times it on a stream past the family's reach; the bound is
the 95% chi-squared of the parameters times the Kish factor, 1 at unit
weights without decay. A row's fields are read from the fit before the row,
so the likelihood is that of the rows before the last.
"""

import math

import numpy as np
import polars as pl
import pytest
from arch.univariate.distribution import SkewStudent
from scipy import optimize, stats

from rheon import polars as rp

TIER = "essential"

CHI2_95_3 = 7.814727903251178  # scipy.stats.chi2.ppf(0.95, 3)
CHI2_95_4 = 9.487729036781154  # scipy.stats.chi2.ppf(0.95, 4)
SKEW = SkewStudent()


def _last(y: np.ndarray, family: str, half_life: float = float("inf")) -> dict:
    df = pl.DataFrame({"y": y, "t": np.arange(len(y), dtype=float)})
    spec = rp.spec.dist_fit(
        "m",
        targets=["y"],
        family=family,  # type: ignore[arg-type]
        quantiles=[0.05, 0.5],
        es_levels=[0.05],
        half_life=half_life,
    )
    out = rp.ModelBank([spec]).fit_predict(df)["m"]
    return out.tail(1).struct.unnest().row(0, named=True)


def _t_loglik(y: np.ndarray, loc: float, scale: float, df: float) -> float:
    return float(np.sum(stats.t.logpdf(y, df, loc=loc, scale=scale)))


def _t_gain(y: np.ndarray, loc: float, scale: float, df: float) -> float:
    """Twice the log likelihood scipy's maximum gains over the fit, over
    `(loc, ln scale, η = 1/df)` with `df ≥ 1`, the fit's own reach."""

    def neg(p: np.ndarray) -> float:
        loc_, ls, eta = p
        if not 1e-6 <= eta <= 1.0:
            return 1e300
        return -_t_loglik(y, loc_, math.exp(ls), 1.0 / eta)

    eta0 = min(max(1.0 / df, 1e-4), 1.0)
    res = optimize.minimize(
        neg,
        [loc, math.log(scale), eta0],
        method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 40000},
    )
    return 2.0 * (-res.fun - _t_loglik(y, loc, scale, df))


def _skew_loglik(y: np.ndarray, loc: float, sd: float, eta: float, lam: float) -> float:
    resid = y - loc
    return float(
        np.sum(
            SKEW.loglikelihood(
                np.array([1.0 / eta, lam]), resid, np.full_like(resid, sd * sd), individual=True
            )
        )
    )


def _skew_gain(y: np.ndarray, loc: float, sd: float, df: float, lam: float) -> float:
    """Twice the log likelihood the maximum gains over the fit, over `(loc,
    ln sd, η, λ)` in the fit's bounds (`df` from 2.05; arch's density takes
    no normal tail, so `η` from 1e-4)."""

    def neg(p: np.ndarray) -> float:
        loc_, ls, eta, lam_ = p
        if not (1e-4 <= eta <= 1.0 / 2.05 and -0.99 <= lam_ <= 0.99):
            return 1e300
        return -_skew_loglik(y, loc_, math.exp(ls), eta, lam_)

    eta0 = min(max(1.0 / df, 1e-4), 1.0 / 2.05)
    start = [loc, math.log(sd), eta0, lam]
    res = optimize.minimize(
        neg, start, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 40000}
    )
    return 2.0 * (-res.fun - _skew_loglik(y, loc, sd, eta0, lam))


def _converged(row: dict) -> bool:
    return row["withheld_reason_y"] in (None, "shape_unidentified")


@pytest.mark.parametrize("df", [4.0, 8.0])
def test_a_converged_t_is_within_the_bound_of_scipys_maximum(df):
    rng = np.random.default_rng(7)
    y = stats.t.rvs(df, loc=1.0, scale=2.0, size=4000, random_state=rng)
    row = _last(y, "t")
    assert _converged(row), row["withheld_reason_y"]
    got_df = row["df_y"] if row["df_y"] is not None else 1e6
    gain = _t_gain(y[:-1], row["loc_y"], row["scale_y"], got_df)
    assert gain < 0.3 * CHI2_95_3, f"gain {gain:.3f}"


def test_over_seeds_a_converged_t_on_a_cauchy_stream_is_never_beyond_three_times_the_bound():
    # A Cauchy tail is the t's edge (`df = 1`): the surrogate the guard
    # replaced called fits converged here beyond three times the bound.
    for seed in range(6):
        rng = np.random.default_rng(200 + seed)
        y = stats.t.rvs(1.0, loc=1.0, scale=2.0, size=2000, random_state=rng)
        row = _last(y, "t")
        if not _converged(row):
            continue
        got_df = row["df_y"] if row["df_y"] is not None else 1e6
        gain = _t_gain(y[:-1], row["loc_y"], row["scale_y"], got_df)
        assert gain < 3.0 * CHI2_95_3, f"seed {seed}: gain {gain:.3f}"


def test_a_converged_skewed_t_is_within_the_bound_of_archs_maximum():
    rng = np.random.default_rng(9)
    draws = np.asarray(SkewStudent(seed=rng).simulate([6.0, 0.3])(5000))
    y = 1.0 + 2.0 * draws
    row = _last(y, "skewt")
    assert row["withheld_reason_y"] is None, row["withheld_reason_y"]
    gain = _skew_gain(y[:-1], row["loc_y"], row["scale_y"], row["df_y"], row["lambda_y"])
    assert gain < 0.3 * CHI2_95_4, f"gain {gain:.3f}"


@pytest.mark.parametrize("family", ["t", "skewt"])
def test_a_regime_change_under_decay_is_withheld_until_the_new_regime_carries_the_weight(family):
    # Four times the scale and a shift of three from row 3,000, under a
    # half-life of 500: the fit is re-anchored as it moves, and four hundred
    # rows later the rows learned since do not yet hold half the weight.
    rng = np.random.default_rng(11)
    before = 1.0 + 2.0 * stats.t.rvs(5.0, size=3000, random_state=rng)
    after = 4.0 + 8.0 * stats.t.rvs(5.0, size=400, random_state=rng)
    y = np.concatenate([before, after])
    df = pl.DataFrame({"y": y, "t": np.arange(len(y), dtype=float)})
    spec = rp.spec.dist_fit(
        "m",
        targets=["y"],
        family=family,  # type: ignore[arg-type]
        quantiles=[0.05],
        es_levels=[0.05],
        half_life=500.0,
    )
    reasons = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("withheld_reason_y").to_list()
    assert reasons[2999] in (None, "shape_unidentified"), reasons[2999]
    assert reasons[-1] == "not_converged", reasons[-1]
