"""``multinomial`` against statsmodels, scikit-learn and river (PLAN 807).

The arithmetic is held in the core (``crates/rheon-core/src/multinomial/tests.rs``:
each class's probability against its definition, the batch fit at the
penalized optimum, the information the recursion keeps as the exact
curvature, the one-pass fit near the batch fit). Here the bank's fit is held to third parties':

- **no decay**: statsmodels' ``MNLogit`` on the same rows, in units of its
  standard errors, in its own parameters (each class's coefficients less the
  first class's);
- **under a half-life**: scikit-learn's ``LogisticRegression`` with no
  penalty and ``sample_weight`` the decayed weights ``w_r 0.5^(age_r / h)``,
  in units of the standard errors of statsmodels' ``GenericLikelihoodModel``
  maximizing the same decayed likelihood written from the definition (whose
  optimum is scikit-learn's: the two are held to each other first);
- **a second opinion**: river's ``SoftmaxRegression``, a stochastic-gradient
  fit of the same model one row at a time, on the same stream: the bank's
  out-of-sample log-loss is no worse than river's.

The gaps left are the prior's (a ridge of one row's worth on each slope,
which fades as the rows grow, and ages with them under a half-life; the
pseudo-rows a class gets only while it holds less than its share of a row)
and the one-pass fit's against the batch fit of the same rows, each
shrinking with the rows.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
from river import linear_model as river_linear
from river import optim as river_optim
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.discrete.discrete_model import MNLogit

import ledger
from rheon import polars as rp

TIER = "mixed"

#: Each class's intercept and slopes on three features, the first class's 0.
BETA = {
    3: np.array([[0.0, 0.0, 0.0, 0.0], [0.4, 0.8, -0.5, 0.3], [-0.3, -0.6, 0.7, 0.5]]),
    5: np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.4, 0.8, -0.5, 0.3],
            [-0.3, -0.6, 0.7, 0.5],
            [0.2, 0.3, 0.3, -0.8],
            [-0.5, -0.4, -0.2, -0.4],
        ]
    ),
}


def design(c: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three features of uneven spread and mean, a class drawn from the
    softmax of ``BETA[c]``, and row weights from 0.5 to 2."""
    rng = np.random.default_rng([807, seed, n, c])
    X = rng.standard_normal((n, 3)) * np.array([1.0, 2.0, 0.5]) + np.array([0.0, 1.0, -0.5])
    z = BETA[c][:, 0] + X @ BETA[c][:, 1:].T
    p = np.exp(z - logsumexp(z, axis=1, keepdims=True))
    y = (rng.random(n)[:, None] > p.cumsum(axis=1)).sum(axis=1)
    w = rng.uniform(0.5, 2.0, n)
    return X, y, w


def classes(c: int) -> list[str]:
    return [f"k{j}" for j in range(c)]


def frame(X: np.ndarray, y: np.ndarray, c: int, w: np.ndarray | None = None) -> pl.DataFrame:
    cols: dict[str, np.ndarray] = {f"x{j}": X[:, j] for j in range(X.shape[1])}
    cols["y"] = np.array(classes(c))[y]
    if w is not None:
        cols["w"] = w
    return pl.DataFrame(cols)


def spec(c: int, k: int, weighted: bool, **kw: object) -> dict:
    kw = {"half_life": float("inf"), **kw}
    if weighted:
        kw["weight"] = "w"
    return rp.spec.multinomial(
        "m", features=[f"x{j}" for j in range(k)], label="y", classes=classes(c), **kw
    )


def online(X: np.ndarray, y: np.ndarray, c: int, w: np.ndarray | None = None, **kw) -> np.ndarray:
    """The bank's last coefficients, ``C x (k + 1)``: each class's intercept
    and slopes, centred over the classes."""
    bank = rp.ModelBank([spec(c, X.shape[1], w is not None, **kw)])
    bank.fit(frame(X, y, c, w))
    return bank.coef()["coef"].to_numpy().reshape(c, X.shape[1] + 1)


def against_first(b: np.ndarray) -> np.ndarray:
    """Each class's coefficients less the first class's, ``(C - 1) x (k +
    1)``: statsmodels' parameters."""
    return b[1:] - b[0]


def mnlogit(X: np.ndarray, y: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = MNLogit(y, np.column_stack([np.ones(len(y)), X]))
        return m.fit(method="newton", maxiter=200, disp=False)


def gap_to_mnlogit(c: int, n: int, seed: int) -> float:
    """The largest gap between the bank's fit and ``MNLogit``'s, in the
    latter's standard errors."""
    X, y, _ = design(c, n, seed)
    got = against_first(online(X, y, c))
    f = mnlogit(X, y)
    # statsmodels' params are (k + 1) x (C - 1): a column a class.
    return float(np.max(np.abs(got - f.params.T) / f.bse.T))


class Decayed(GenericLikelihoodModel):
    """The softmax log-likelihood of each row, weighted by ``v``, written
    from the definition: ``ln p_y = z_y - ln sum_c e^{z_c}``, ``z_c = x~'
    beta_c``, the first class's ``beta`` held at 0."""

    def __init__(self, y, X, v, c, **kw):
        super().__init__(y, X, **kw)
        self.v = v
        self.c = c

    def nloglikeobs(self, params):
        kt = self.exog.shape[1]
        b = np.vstack([np.zeros(kt), params.reshape(self.c - 1, kt)])
        z = self.exog @ b.T
        y = self.endog.astype(int)
        return -self.v * (z[np.arange(len(y)), y] - logsumexp(z, axis=1))


def decayed_fit(X: np.ndarray, y: np.ndarray, v: np.ndarray, c: int, start: np.ndarray):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = Decayed(y.astype(float), np.column_stack([np.ones(len(y)), X]), v, c)
        return m.fit(start_params=start, method="bfgs", maxiter=5_000, gtol=1e-10, disp=False)


def sklearn_fit(X: np.ndarray, y: np.ndarray, v: np.ndarray) -> np.ndarray:
    """scikit-learn's unpenalized multinomial fit at weights ``v``, against
    the first class."""
    m = LogisticRegression(C=np.inf, tol=1e-12, max_iter=10_000)
    m.fit(X, y, sample_weight=v)
    b = np.column_stack([m.intercept_, m.coef_])
    return against_first(b)


@pytest.mark.parametrize("c", sorted(BETA))
def test_no_decay_is_mnlogits_fit(c):
    """5,000 rows, 8 or 16 parameters: measured 0.11 (three classes) and
    0.10 (five) SE, held at 0.2."""
    gap = gap_to_mnlogit(c, 5_000, 0)
    assert gap <= 0.2, gap


@pytest.mark.parametrize("c", sorted(BETA))
def test_under_a_half_life_the_fit_is_the_decayed_likelihood(c):
    """A half-life of 2,000 rows over 6,000 rows of uneven weight: the
    decayed weights ``w_r 0.5^(age_r / h)`` as scikit-learn's
    ``sample_weight``, in the standard errors of the same likelihood written
    from the definition. Measured 0.14 (three classes) and 0.18 (five) SE,
    held at 0.3; the two third parties agree to 6e-6 of one."""
    n, h = 6_000, 2_000.0
    X, y, w = design(c, n, 1)
    got = against_first(online(X, y, c, w, half_life=h))
    v = w * 0.5 ** ((n - 1 - np.arange(n)) / h)
    sk = sklearn_fit(X, y, v)
    f = decayed_fit(X, y, v, c, sk.ravel())
    se = f.bse.reshape(sk.shape)
    # The two third parties agree on the optimum first.
    assert np.max(np.abs(sk - f.params.reshape(sk.shape)) / se) < 1e-3
    gap = float(np.max(np.abs(got - sk) / se))
    assert gap <= 0.3, gap


@pytest.mark.parametrize("h", [100.0, 300.0])
def test_short_half_lives_follow_the_decayed_likelihood(h):
    """Half-lives of 100 and 300 rows, at the true slopes and at twice them:
    the one-pass fit against scikit-learn's unpenalized fit at the decayed
    weights, in the standard errors of the same likelihood written from the
    definition, at the stream's end (12 half-lives and more). The prior
    fades where every class is present, so the fit is the decayed
    likelihood's: a prior that stayed ``R`` rows beside the ``h / ln 2`` a
    half-life holds left the slopes at 0.75 to 0.96 of its maximum's and
    0.5 to 1.9 standard errors from it. Measured, mean (worst) over four
    seeds: at 100 rows 0.09 (0.14), slopes doubled 0.25 (0.36); at 300
    rows 0.12 (0.15), doubled 0.14 (0.21). Held at 0.6 and 0.4."""
    n = int(16 * h)
    gaps = []
    for scale in (1.0, 2.0):
        for seed in range(4):
            X, y, _ = design(3, n, 10 + seed)
            if scale != 1.0:
                z = BETA[3][:, 0] + X @ (scale * BETA[3][:, 1:]).T
                p = np.exp(z - logsumexp(z, axis=1, keepdims=True))
                rng = np.random.default_rng([808, seed, n])
                y = (rng.random(n)[:, None] > p.cumsum(axis=1)).sum(axis=1)
            got = against_first(online(X, y, 3, half_life=h))
            v = 0.5 ** ((n - 1 - np.arange(n)) / h)
            sk = sklearn_fit(X, y, v)
            f = decayed_fit(X, y, v, 3, sk.ravel())
            se = f.bse.reshape(sk.shape)
            gaps.append(float(np.max(np.abs(got - sk) / se)))
    worst = {100.0: 0.6, 300.0: 0.4}[h]
    assert max(gaps) <= worst, gaps


def test_a_strong_signal_and_a_wide_fit_are_mnlogits():
    """Slopes three times the grid's (classes far apart, probabilities near
    0 and 1), and 20 features at the default cap (whose buffer holds 1,424
    rows of 23 numbers, 34 a coefficient, so the start slides): with no
    decay, 20,000 rows, statsmodels' ``MNLogit`` on the same rows. Measured
    0.38 standard errors on the strong signal, the one pass's second-order
    bias (each row scored at the fit before it, its curvature frozen), held
    at 0.6; 0.13 on the wide fit, held at 0.2."""
    c, n = 3, 20_000
    X, _, _ = design(c, n, 5)
    z = BETA[c][:, 0] + X @ (3.0 * BETA[c][:, 1:]).T
    p = np.exp(z - logsumexp(z, axis=1, keepdims=True))
    y = (np.random.default_rng(809).random(n)[:, None] > p.cumsum(axis=1)).sum(axis=1)
    got = against_first(online(X, y, c))
    f = mnlogit(X, y)
    strong = float(np.max(np.abs(got - f.params.T) / f.bse.T))
    rng = np.random.default_rng(810)
    k = 20
    Xw = rng.standard_normal((n, k))
    bw = rng.normal(scale=0.3, size=(c, k + 1))
    bw[0] = 0.0
    zw = bw[:, 0] + Xw @ bw[:, 1:].T
    pw = np.exp(zw - logsumexp(zw, axis=1, keepdims=True))
    yw = (rng.random(n)[:, None] > pw.cumsum(axis=1)).sum(axis=1)
    gotw = against_first(online(Xw, yw, c))
    fw = mnlogit(Xw, yw)
    wide = float(np.max(np.abs(gotw - fw.params.T) / fw.bse.T))
    assert strong <= 0.6 and wide <= 0.2, (strong, wide)


def test_river_is_no_better_one_row_at_a_time():
    """river's ``SoftmaxRegression`` learns the same model by a step of
    stochastic gradient a row, predicting each row before learning it as the
    bank does. Over the rows both predict, the bank's mean log-loss is no
    worse than river's: measured 1.227 against 1.291 nats over the 7,680
    rows both predict (the five classes' shares alone, 1.519)."""
    c, n = 5, 8_000
    X, y, _ = design(c, n, 2)
    out = rp.ModelBank([spec(c, 3, False)]).fit_predict(frame(X, y, c)).unnest("m")
    p = np.column_stack([out[f"p_k{j}"].to_numpy() for j in range(c)])
    ours = -np.log(p[np.arange(n), y])
    model = river_linear.SoftmaxRegression(optimizer=river_optim.SGD(0.05))
    theirs = np.empty(n)
    names = [f"x{j}" for j in range(3)]
    for i in range(n):
        row = dict(zip(names, X[i], strict=True))
        q = model.predict_proba_one(row)
        theirs[i] = -np.log(max(q.get(classes(c)[y[i]], 0.0), 1e-300))
        model.learn_one(row, classes(c)[y[i]])
    both = ~np.isnan(ours)
    assert both.sum() > n // 2
    assert ours[both].mean() <= theirs[both].mean(), (ours[both].mean(), theirs[both].mean())


# The grid: two class counts, two lengths, ten seeds, one batch fit a seed.
# The oracle tier (`oracle_grid`), which CI shards and the ledger holds
# (`oracles.toml`). Each bound is 1.5 times the worst of the ten seeds
# measured, rounded up to 0.05: worst (mean) 0.216 (0.161), 0.213 (0.115),
# 0.152 (0.136), 0.168 (0.109) standard errors.
GRID_TOL = {
    (3, 2_000): 0.35,
    (3, 20_000): 0.35,
    (5, 2_000): 0.25,
    (5, 20_000): 0.3,
}
GRID = sorted(GRID_TOL)

ledger.guard(
    "mnlogit",
    lambda: [online(*design(c, 1_000, 0)[:2], c) for c in sorted(BETA)],
    oracles=["statsmodels"],
)


@pytest.mark.oracle_grid(reason="ten seeds of up to 20,000 rows, a batch fit each")
@pytest.mark.parametrize(("c", "n"), GRID)
def test_the_grid_against_mnlogit(c, n):
    got = np.array([gap_to_mnlogit(c, n, seed) for seed in range(10)])
    ledger.record("mnlogit", f"c{c}_{n}", got)
    assert got.max() <= GRID_TOL[(c, n)], got
