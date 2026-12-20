"""`glm` under the log link re-reads its past rows' curvature at the fit
each step moves to (PLAN 871, the glm half of 850), so its one-pass fit
follows the decayed maximum-likelihood fit under a drifting level.

The oracle is statsmodels' ``GLM`` with ``freq_weights = 0.5 ** (age /
half_life)``: the decayed likelihood's maximum over every row, which the
fit at the last row is held to in that fit's own standard errors. With
each row's curvature frozen at the fit that scored it, the one-pass fit
sat 1.3, 6.8 and 10.0 standard errors from it at half-lives of 500, 1,500
and 5,000 rows on a Poisson log-level rising by 1.5 over 6,000 rows (and
1.4, 6.0, 6.8 falling): the information-weighted mean of the past
log-levels, where the maximum's is the log of the mean of their means.
Both trail the truth by about ``drift * half_life / ln 2``.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from rheon import polars as rp

TIER = "mixed"

N = 6000
P = 1.5


def stream(family: str, drift: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The drift stream: two standard normal features of slopes 0.3 and
    -0.2, the log-level moving linearly by ``drift`` over the rows (from
    -0.5 rising, from 1.0 falling); Poisson counts or Tweedie amounts at
    ``p = 1.5``, ``phi = 1``."""
    rng = np.random.default_rng([871, seed, int(10 * drift) + 50, family == "tweedie"])
    x = rng.standard_normal((N, 2))
    level = (-0.5 if drift >= 0 else 1.0) + drift * np.linspace(0.0, 1.0, N)
    mu = np.exp(level + x @ np.array([0.3, -0.2]))
    if family == "poisson":
        y = rng.poisson(mu).astype(float)
    else:
        # Compound Poisson-Gamma at p = 1.5, phi = 1: rate mu^(2-p)/(phi (2-p)),
        # each jump Gamma of shape (2-p)/(p-1) and scale phi (p-1) mu^(p-1).
        lam = mu ** (2 - P) / (2 - P)
        shape = (2 - P) / (P - 1)
        n = rng.poisson(lam)
        y = np.where(n > 0, rng.gamma(np.maximum(n, 1) * shape, (P - 1) * mu ** (P - 1)), 0.0)
    return x, y


def gap_in_se(family: str, drift: float, half_life: float, seed: int) -> float:
    x, y = stream(family, drift, seed)
    df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y, "t": np.arange(N, dtype=float)})
    kw: dict[str, object] = {"var_power": P} if family == "tweedie" else {}
    spec = rp.spec.glm(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        family=family,  # type: ignore[arg-type]
        clock="t",
        gap_cap=1.0,
        half_life=half_life,
        **kw,  # type: ignore[arg-type]
    )
    bank = rp.ModelBank([spec], threads=1)
    bank.fit_predict(df)
    ours = bank.coef()["coef"].to_numpy()
    w = 0.5 ** ((N - 1 - np.arange(N)) / half_life)
    fam = sm.families.Poisson() if family == "poisson" else sm.families.Tweedie(var_power=P)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.GLM(y, sm.add_constant(x), family=fam, freq_weights=w).fit(
            scale="X2" if family == "tweedie" else None
        )
    return float(np.max(np.abs(ours - fit.params) / fit.bse))


@pytest.mark.parametrize("family", ["poisson", "tweedie"])
@pytest.mark.parametrize("drift", [1.5, -1.5, 0.0])
def test_the_one_pass_fit_follows_the_decayed_maximum_under_drift(
    family: str, drift: float
) -> None:
    """At a half-life of 1,500 rows, rising, falling and level: every
    coefficient within 0.5 of the decayed maximum's standard errors (frozen,
    the Poisson's intercept was 6.8 and 6.0 off under the drifts)."""
    gap = gap_in_se(family, drift, 1500.0, 0)
    assert gap < 0.5, gap


@pytest.mark.extended(
    reason="three memories under three drifts, two seeds each, against statsmodels"
)
@pytest.mark.parametrize("drift", [1.5, -1.5, 0.0])
@pytest.mark.parametrize("half_life", [500.0, 1500.0, 5000.0])
def test_the_one_pass_fit_follows_the_decayed_maximum_at_every_memory(
    drift: float, half_life: float
) -> None:
    """The Poisson at the three half-lives the gap was measured at, two
    seeds: frozen, 1.3, 6.8 and 10.0 standard errors rising."""
    for seed in (1, 2):
        gap = gap_in_se("poisson", drift, half_life, seed)
        assert gap < 0.5, (seed, gap)
