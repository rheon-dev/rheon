"""``ordinal`` against statsmodels (PLAN 809).

The arithmetic is held in the core (``crates/rheon-core/src/ordinal/tests.rs``:
each class's probability against its definition, the batch fit at the
penalized optimum, the one-pass fit within a tenth of a standard error of it).
Here the bank's fit is held to a third party's:

- **no decay**: statsmodels' ``OrderedModel`` on the same rows, for each
  link (``"cloglog"`` as scipy's ``gumbel_l``, whose CDF is
  ``1 - exp(-exp(u))``), in units of statsmodels' standard errors, in
  statsmodels' own parameters (the slopes, the first threshold and the logs
  of the gaps);
- **under a half-life**: statsmodels' ``GenericLikelihoodModel`` maximizing
  the decayed, weighted log-likelihood written from the definition,
  ``sum_r w_r 0.5^(age_r / h) ln p_{y_r}``, with uneven row weights.

The gaps left are the prior's (one pseudo-row at the features' mean and a
ridge of one row's worth on each slope: 0.17 SE at 2,000 rows of the
cloglog stream, 0.07 at 20,000) and the one-pass fit's against the batch
fit of the same rows with the prior (0.03 to 0.11 SE at 100,000 rows),
each shrinking with the rows.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
from scipy import stats
from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.miscmodels.ordinal_model import OrderedModel

import ledger
from rheon import polars as rp

TIER = "mixed"

CLASSES = ["lo", "mid", "hi", "top"]
CUTS = np.array([-1.0, 0.3, 1.6])
BETA = np.array([0.9, -0.6, 0.4])
#: The link's latent distribution, as statsmodels takes it.
DISTR = {"logit": "logit", "probit": "probit", "cloglog": stats.gumbel_l}
#: The latent noise each link's rows are drawn with.
NOISE = {
    "logit": lambda rng, n: rng.logistic(size=n),
    "probit": lambda rng, n: rng.standard_normal(n),
    "cloglog": lambda rng, n: stats.gumbel_l.rvs(size=n, random_state=rng),
}


def design(link: str, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three features of uneven spread and mean, a class cut from the latent
    ``x' beta + e``, and row weights from 0.5 to 2."""
    rng = np.random.default_rng([809, seed, n, sorted(DISTR).index(link)])
    X = rng.standard_normal((n, 3)) * np.array([1.0, 2.0, 0.5]) + np.array([0.0, 1.0, -0.5])
    latent = X @ BETA + NOISE[link](rng, n)
    y = np.searchsorted(CUTS, latent)
    w = rng.uniform(0.5, 2.0, n)
    return X, y, w


def online(
    link: str, X: np.ndarray, y: np.ndarray, w: np.ndarray | None = None, **kw: object
) -> np.ndarray:
    """The bank's last coefficients: the slopes, then the thresholds."""
    cols = {f"x{j}": X[:, j] for j in range(X.shape[1])}
    cols["y"] = np.array(CLASSES)[y]
    if w is not None:
        cols["w"] = w
        kw["weight"] = "w"
    kw = {"half_life": float("inf"), **kw}
    spec = rp.spec.ordinal(
        "m", features=list(cols)[: X.shape[1]], label="y", classes=CLASSES, link=link, **kw
    )
    bank = rp.ModelBank([spec])
    bank.fit(pl.DataFrame(cols))
    return bank.coef()["coef"].to_numpy()


def as_statsmodels(coef: np.ndarray, k: int) -> np.ndarray:
    """The slopes, the first threshold and the logs of the gaps:
    ``OrderedModel``'s parameters."""
    theta = coef[k:]
    return np.concatenate([coef[:k], theta[:1], np.log(np.diff(theta))])


def ordered_model(link: str, X: np.ndarray, y: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = OrderedModel(y, X, distr=DISTR[link])
        return m.fit(method="bfgs", maxiter=2_000, gtol=1e-10, disp=False)


class Decayed(GenericLikelihoodModel):
    """The cumulative-link log-likelihood of each row, weighted by ``v``,
    written from the definition: ``p_c = F(theta_c - eta) - F(theta_{c-1} -
    eta)``, the thresholds the first plus the exponentials of the rest."""

    def __init__(self, y, X, v, cdf, **kw):
        super().__init__(y, X, **kw)
        self.v = v
        self.cdf = cdf
        self.k = X.shape[1]

    def nloglikeobs(self, params):
        k = self.k
        theta = np.cumsum(np.concatenate([params[k : k + 1], np.exp(params[k + 1 :])]))
        cuts = np.concatenate([[-np.inf], theta, [np.inf]])
        eta = self.exog @ params[:k]
        y = self.endog.astype(int)
        p = self.cdf(cuts[y + 1] - eta) - self.cdf(cuts[y] - eta)
        return -self.v * np.log(np.maximum(p, 1e-300))


CDF = {
    "logit": stats.logistic.cdf,
    "probit": stats.norm.cdf,
    "cloglog": stats.gumbel_l.cdf,
}


def decayed_fit(link: str, X: np.ndarray, y: np.ndarray, v: np.ndarray, start: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Decayed(y.astype(float), X, v, CDF[link])
        return m.fit(start_params=start, method="bfgs", maxiter=5_000, gtol=1e-10, disp=False)


def gap_to_ordered_model(link: str, n: int, seed: int) -> float:
    """The largest gap between the bank's fit and ``OrderedModel``'s, in
    the latter's standard errors."""
    X, y, _ = design(link, n, seed)
    got = as_statsmodels(online(link, X, y), X.shape[1])
    f = ordered_model(link, X, y)
    return float(np.max(np.abs(got - f.params) / f.bse))


@pytest.mark.parametrize("link", sorted(DISTR))
def test_no_decay_is_ordered_models_fit(link):
    """5,000 rows, 6 parameters: measured 0.09 (logit), 0.16 (probit) and
    0.22 (cloglog) SE, held at 0.35."""
    gap = gap_to_ordered_model(link, 5_000, 0)
    assert gap <= 0.35, gap


@pytest.mark.parametrize("link", sorted(DISTR))
def test_under_a_half_life_the_fit_is_the_decayed_likelihood(link):
    """A half-life of 2,000 rows over 6,000 rows of uneven weight: the
    decayed weights ``w_r 0.5^(age_r / h)`` in a likelihood written from
    the definition. Measured 0.17 (probit), 0.24 (logit) and 0.28 (cloglog)
    SE, held at 0.35."""
    n, h = 6_000, 2_000.0
    X, y, w = design(link, n, 1)
    got = as_statsmodels(online(link, X, y, w, half_life=h), X.shape[1])
    v = w * 0.5 ** ((n - 1 - np.arange(n)) / h)
    f = decayed_fit(link, X, y, v, got)
    gap = float(np.max(np.abs(got - f.params) / f.bse))
    assert gap <= 0.35, gap


# The grid: three links, two lengths, ten seeds, one batch fit a seed. The
# oracle tier (`oracle_grid`), which CI shards and the ledger holds
# (`oracles.toml`). Each bound is 1.5 times the worst of the ten seeds
# measured, rounded up to 0.05: worst 0.42 and 0.27 SE (cloglog, 2,000 and
# 20,000 rows), 0.20 and 0.20 (logit), 0.44 and 0.20 (probit).
GRID_TOL = {
    ("cloglog", 2_000): 0.65,
    ("cloglog", 20_000): 0.40,
    ("logit", 2_000): 0.30,
    ("logit", 20_000): 0.30,
    ("probit", 2_000): 0.70,
    ("probit", 20_000): 0.35,
}
GRID = sorted(GRID_TOL)

ledger.guard(
    "ordered_model",
    lambda: [online(link, *design(link, 1_000, 0)[:2]) for link in sorted(DISTR)],
    oracles=["statsmodels"],
)


@pytest.mark.oracle_grid(reason="ten seeds of up to 20,000 rows, a batch fit each")
@pytest.mark.parametrize(("link", "n"), GRID)
def test_the_grid_against_ordered_model(link, n):
    got = np.array([gap_to_ordered_model(link, n, seed) for seed in range(10)])
    ledger.record("ordered_model", f"{link}_{n}", got)
    assert got.max() <= GRID_TOL[(link, n)], got
