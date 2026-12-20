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
- **the penalized batch fit**: statsmodels' ``GenericLikelihoodModel``
  maximizing the decayed, weighted log-likelihood written from the
  definition, ``sum_r w_r 0.5^(age_r / h) ln p_{y_r}``, plus the prior
  written from its definition (``R`` pseudo-rows of the weights' decayed
  mean size at the features' decayed mean, spread over the classes, and a
  ridge ``R m s_i beta_i^2 / 2``), so the bound holds the one-pass fit
  alone: under half-lives of 100, 300 and 2,000 rows, and in the grid with
  no decay, on the plain stream, with its slopes doubled, and on 30
  features.

Against ``OrderedModel`` the gap adds the prior's pull (0.17 to 0.23 SE at
2,000 rows of the cloglog stream, 0.07 at 20,000, falling as ``1/sqrt(n)``)
to the one-pass fit's. The latter is the second-order bias of scoring each
row at an uncertain fit with its curvature frozen, toward 0 and growing
with the signal: a mean of 0.10, 0.11 and 0.09 SE at 2,000 rows (logit,
probit, cloglog), and 0.18 for the cloglog with the slopes doubled.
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


#: The wide case's slopes: the plain stream's three, then 27 of 0.15 in
#: alternating sign.
WIDE_BETA = np.concatenate([BETA, 0.15 * (-1.0) ** np.arange(27)])


def design(
    link: str, n: int, seed: int, scale: float = 1.0, k: int = 3
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three features of uneven spread and mean (or ``k = 30``, the rest of
    spread 1 about 0), a class cut from the latent ``x' beta scale + e``,
    and row weights from 0.5 to 2."""
    key = [809, seed, n, sorted(DISTR).index(link)]
    if (scale, k) != (1.0, 3):
        key += [int(scale * 100), k]
    rng = np.random.default_rng(key)
    X = rng.standard_normal((n, 3)) * np.array([1.0, 2.0, 0.5]) + np.array([0.0, 1.0, -0.5])
    beta = BETA
    if k > 3:
        X = np.hstack([X, rng.standard_normal((n, k - 3))])
        beta = WIDE_BETA[:k]
    latent = X @ (beta * scale) + NOISE[link](rng, n)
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


class Penalized(GenericLikelihoodModel):
    """The cumulative-link log-likelihood of each row, weighted by ``v``,
    written from the definition: ``p_c = F(theta_c - eta) - F(theta_{c-1} -
    eta)``, the thresholds the first plus the exponentials of the rest;
    and the prior, spread evenly over the rows, written from its
    definition: ``R u`` pseudo-rows at the features' ``v``-weighted mean,
    each spread evenly over the classes, and a ridge ``R u s_i beta_i^2 /
    2``, ``s_i`` the feature's ``v``-weighted spread about its mean and
    ``u = sum v / sum decay`` the weights' own (decayed mean) size. With
    ``R = 0`` it is the decayed likelihood alone."""

    def __init__(self, y, X, v, dist, decay, ridge, **kw):
        super().__init__(y, X, **kw)
        self.v = v
        self.dist = dist
        self.k = X.shape[1]
        self.ridge = ridge
        total = v.sum()
        self.mean = v @ X / total
        self.spread = v @ (X - self.mean) ** 2 / total
        self.unit = total / decay.sum()

    def _cuts(self, params):
        k = self.k
        theta = np.cumsum(np.concatenate([params[k : k + 1], np.exp(params[k + 1 :])]))
        return np.concatenate([[-np.inf], theta, [np.inf]])

    def nloglikeobs(self, params):
        k = self.k
        cuts = self._cuts(params)
        eta = self.exog @ params[:k]
        y = self.endog.astype(int)
        p = class_probability(self.dist, cuts[y] - eta, cuts[y + 1] - eta)
        rows = -self.v * np.log(np.maximum(p, 1e-300))
        if self.ridge == 0.0:
            return rows
        at = self.mean @ params[:k]
        pc = class_probability(self.dist, cuts[:-1] - at, cuts[1:] - at)
        size = self.ridge * self.unit
        prior = size * np.log(np.maximum(pc, 1e-300)).mean()
        prior -= 0.5 * size * (self.spread * params[:k] ** 2).sum()
        return rows - prior / len(rows)


#: The link's latent distribution, as scipy has it.
LATENT = {
    "logit": stats.logistic,
    "probit": stats.norm,
    "cloglog": stats.gumbel_l,
}


def class_probability(dist, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """``F(upper) - F(lower)``, from the tail the interval lies in: the
    survival function's difference above the median, so a class far in
    the upper tail keeps its digits."""
    high = lower > dist.median()
    return np.where(high, dist.sf(lower) - dist.sf(upper), dist.cdf(upper) - dist.cdf(lower))


def penalized_fit(
    link: str,
    X: np.ndarray,
    y: np.ndarray,
    start: np.ndarray,
    w: np.ndarray | None = None,
    half_life: float = float("inf"),
    ridge: float = 1.0,
):
    """The batch fit of the rows' decayed, weighted log-likelihood plus the
    prior (``ridge = 0``: the likelihood alone)."""
    n = len(y)
    decay = 0.5 ** ((n - 1 - np.arange(n)) / half_life)
    v = decay if w is None else w * decay
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Penalized(y.astype(float), X, v, LATENT[link], decay, ridge)
        return m.fit(start_params=start, method="bfgs", maxiter=5_000, gtol=1e-10, disp=False)


def gap_to_penalized(link: str, n: int, seed: int, scale: float = 1.0, k: int = 3) -> float:
    """The largest gap between the bank's fit and the penalized batch fit of
    the same rows, in the latter's standard errors."""
    X, y, _ = design(link, n, seed, scale, k)
    got = as_statsmodels(online(link, X, y), X.shape[1])
    f = penalized_fit(link, X, y, got)
    return float(np.max(np.abs(got - f.params) / f.bse))


def decay_gap(link: str, half_life: float, ridge: float = 1.0) -> float:
    """6,000 rows of uneven weight under ``half_life``: the largest gap to
    the penalized batch fit of the decayed weights, in its standard
    errors."""
    n = 6_000
    X, y, w = design(link, n, 1)
    got = as_statsmodels(online(link, X, y, w, half_life=half_life), X.shape[1])
    f = penalized_fit(link, X, y, got, w, half_life, ridge)
    return float(np.max(np.abs(got - f.params) / f.bse))


def gap_to_ordered_model(link: str, n: int, seed: int) -> float:
    """The largest gap between the bank's fit and ``OrderedModel``'s, in
    the latter's standard errors."""
    X, y, _ = design(link, n, seed)
    got = as_statsmodels(online(link, X, y), X.shape[1])
    f = ordered_model(link, X, y)
    return float(np.max(np.abs(got - f.params) / f.bse))


@pytest.mark.parametrize("link", sorted(DISTR))
def test_no_decay_is_ordered_models_fit(link):
    """5,000 rows, 6 parameters: measured 0.09 (logit), 0.14 (probit) and
    0.19 (cloglog) SE, the prior's pull and the one pass together, held at
    0.35."""
    gap = gap_to_ordered_model(link, 5_000, 0)
    assert gap <= 0.35, gap


@pytest.mark.parametrize("half_life", [100.0, 300.0, 2_000.0])
@pytest.mark.parametrize("link", sorted(DISTR))
def test_under_a_half_life_the_fit_is_the_decayed_likelihood(link, half_life):
    """6,000 rows of uneven weight: the decayed weights ``w_r 0.5^(age_r /
    h)`` in a likelihood written from the definition, with the prior.
    Measured at half-lives of 100, 300 and 2,000 rows: 0.21, 0.18 and 0.21
    (logit), 0.11, 0.08 and 0.05 (probit), 0.21, 0.10 and 0.08 (cloglog)
    SE, held at 0.30."""
    gap = decay_gap(link, half_life)
    assert gap <= 0.30, gap


# The grids: ten seeds a case, one batch fit a seed. The oracle tier
# (`oracle_grid`), which CI shards and the ledger holds (`oracles.toml`).
# Each bound is 1.5 times the worst of the seeds measured, rounded up to
# 0.05, or tighter where an earlier bound held.
#
# Against `OrderedModel`, the prior's pull and the one pass together:
# worst 0.32 and 0.25 SE (cloglog, 2,000 and 20,000 rows), 0.25 and 0.20
# (logit), 0.39 and 0.17 (probit).
GRID_TOL = {
    ("cloglog", 2_000): 0.65,
    ("cloglog", 20_000): 0.40,
    ("logit", 2_000): 0.30,
    ("logit", 20_000): 0.30,
    ("probit", 2_000): 0.60,
    ("probit", 20_000): 0.30,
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


# Against the penalized batch fit of the same rows, the one pass alone: the
# plain stream at 2,000 and 20,000 rows (worst 0.22 and 0.18 SE logit, 0.31
# and 0.14 probit, 0.14 and 0.19 cloglog); its slopes doubled at 8,000 rows
# (0.19 logit, 0.35 probit, 0.46 cloglog), where the one pass's
# second-order bias grows with the signal; and 30 features at the default
# `max_state_bytes`, whose start slides at its room (0.24 and 0.27 at 5,000
# and 20,000 rows).
PENALIZED_TOL = {
    ("cloglog", 2_000, 1.0, 3): 0.40,
    ("cloglog", 20_000, 1.0, 3): 0.30,
    ("logit", 2_000, 1.0, 3): 0.30,
    ("logit", 20_000, 1.0, 3): 0.30,
    ("probit", 2_000, 1.0, 3): 0.50,
    ("probit", 20_000, 1.0, 3): 0.25,
    ("cloglog", 8_000, 2.0, 3): 0.75,
    ("logit", 8_000, 2.0, 3): 0.25,
    ("probit", 8_000, 2.0, 3): 0.55,
    ("logit", 5_000, 1.0, 30): 0.35,
    ("logit", 20_000, 1.0, 30): 0.40,
}

ledger.guard(
    "penalized",
    lambda: [
        online(link, *design(link, 1_000, 0, scale, k)[:2])
        for link, scale, k in [("logit", 1.0, 3), ("cloglog", 2.0, 3), ("logit", 1.0, 30)]
    ],
    oracles=["statsmodels"],
)


@pytest.mark.oracle_grid(reason="ten seeds of up to 20,000 rows, a batch fit each")
@pytest.mark.parametrize(("link", "n", "scale", "k"), sorted(PENALIZED_TOL))
def test_the_grid_against_the_penalized_fit(link, n, scale, k):
    with warnings.catch_warnings():
        # The wide case's start slides at its room, and says so.
        warnings.simplefilter("ignore", rp.ReadinessWarning)
        got = np.array([gap_to_penalized(link, n, seed, scale, k) for seed in range(10)])
    ledger.record("penalized", f"{link}_{n}_x{scale:g}_k{k}", got)
    assert got.max() <= PENALIZED_TOL[(link, n, scale, k)], got
