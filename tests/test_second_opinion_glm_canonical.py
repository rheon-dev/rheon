"""`glm` under the canonical links whose mean needs ``eta > 0`` -- the Gamma's
inverse link and the Tweedie's power link -- against statsmodels' ``GLM``
on adversarial streams (docs/PLAN.md task 581).

Under these links each learned row after the refit is the exact proximal
step: the row's own penalized deviance minimised, its ``eta`` moved to the
root between the fit's and the target's (the Rust module docs of
``glm.rs``). The bank's coefficients after the stream are held to
statsmodels' unpenalized fit of the same rows, at their weights (decayed
under a half-life), in units of statsmodels' standard errors (its ``bse``,
Pearson scale), the worst coefficient a seed.

**The oracle needs a guard.** statsmodels' IRLS under ``InversePower`` and
``Power`` does not hold ``eta > 0``: from its default start it can settle on
a point with negative means, a spurious answer. Its fit is taken where every
row's ``eta`` is above 0 at its answer and the deviance's gradient there is
0 to 1e-6 of the weight; otherwise the in-domain minimum is found by a
damped Newton on the deviance (convex in ``beta`` under a canonical link,
the steps halved until they stay in the domain and do not raise it), and
statsmodels' IRLS is restarted there: it must stay within 1e-6 of its own
standard errors, so the answer and the standard errors are still
statsmodels'.

**The streams** are a simulation study's: a well-specified inverse-link
Gamma of shape 2 at three coefficients and 3,000 rows (``eta = 0.5 + 0.15
x1 - 0.1 x2``, ``x`` uniform on ``[-1, 1]``), and the same with one thing
made hard: a first target tiny or huge, a target 1000 times its mean early
or late, ``eta`` running to the domain's edge, heavy noise, 20 features at
10,000 rows, rows sorted by a feature, a rare category whose ``eta`` sits
near 0, a log-linear truth, weights with zeros, the target in other units,
the Tweedie at ``p = 1.5`` with zeros and at ``p = 3`` (inverse Gaussian
draws), and a half-life of 300 rows. The default refit of 200 rows (210 at
20 features) runs first. The essentials hold three cells at one seed; the
grid holds every case over 20 seeds, recorded in the oracle ledger.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

import ledger
from rheon import polars as rp

TIER = "mixed"

Case = tuple[float, np.ndarray, np.ndarray, np.ndarray | None, float]


def sm_family(p: float) -> sm.families.Family:
    if p == 2.0:
        return sm.families.Gamma(sm.families.links.InversePower())
    return sm.families.Tweedie(sm.families.links.Power(1.0 - p), var_power=p)


def half_deviance(
    p: float, X: np.ndarray, y: np.ndarray, v: np.ndarray, b: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """The weighted half deviance up to terms free of ``b``, its gradient and
    its Hessian, under the canonical link ``eta = mu^(1 - p)`` (``1/mu`` for
    the Gamma): ``y eta/(p - 1) + mu^(2 - p)/(2 - p)``, ``y eta - ln eta``
    at ``p = 2``."""
    eta = X @ b
    mu = eta ** (-1.0 / (p - 1.0))
    f = y * eta - np.log(eta) if p == 2.0 else y * eta / (p - 1.0) + mu ** (2.0 - p) / (2.0 - p)
    g = X.T @ (v * (y - mu) / (p - 1.0))
    w = mu**p / (p - 1.0) ** 2
    return float(np.sum(v * f)), g, (X * (v * w)[:, None]).T @ X


def _statsmodels(
    p: float, X: np.ndarray, y: np.ndarray, v: np.ndarray, start: np.ndarray, maxiter: int
) -> tuple[np.ndarray, np.ndarray] | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            r = sm.GLM(y, X, family=sm_family(p), freq_weights=v).fit(
                start_params=start, tol=1e-12, maxiter=maxiter
            )
        except (ValueError, np.linalg.LinAlgError):
            return None
    b, se = np.asarray(r.params), np.asarray(r.bse)
    if not (np.all(np.isfinite(b)) and (X @ b).min() > 0 and np.all(np.isfinite(se))):
        return None
    return b, se


def batch(p: float, X: np.ndarray, y: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """statsmodels' fit and standard errors, held to the link's domain (the
    module docs)."""
    keep = v > 0
    X, y, v = X[keep], y[keep], v[keep]
    start = np.zeros(X.shape[1])
    start[0] = np.average(y, weights=v) ** (1.0 - p)
    r = _statsmodels(p, X, y, v, start, 500)
    if r is not None and np.max(np.abs(half_deviance(p, X, y, v, r[0])[1])) <= 1e-6 * v.sum():
        return r
    b = start.copy()
    for _ in range(500):
        f, g, H = half_deviance(p, X, y, v, b)
        d = np.linalg.solve(H, -g)
        t = 1.0
        while t > 1e-14:
            nb = b + t * d
            if (X @ nb).min() > 0 and half_deviance(p, X, y, v, nb)[0] <= f:
                break
            t *= 0.5
        b = b + t * d
        if np.max(np.abs(t * d)) < 1e-14 * (1 + np.max(np.abs(b))):
            break
    r = _statsmodels(p, X, y, v, b, 50)
    assert r is not None, "statsmodels left the domain from the in-domain minimum"
    drift = float(np.max(np.abs(r[0] - b) / r[1]))
    assert drift < 1e-6, drift
    return r


# --- the streams -----------------------------------------------------------


def draws(
    seed: int,
    n: int = 3000,
    beta: tuple[float, ...] = (0.5, 0.15, -0.1),
    shape: float = 2.0,
    scale: float = 1.0,
    xdist: str = "uniform",
    p: float = 2.0,
    sort: bool = False,
    true_log: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.random.Generator]:
    rng = np.random.default_rng([5785, seed])
    k = len(beta)
    Z = rng.standard_normal((n, k - 1)) if xdist == "normal" else rng.uniform(-1, 1, (n, k - 1))
    if xdist == "rare":
        Z[:, 1] = (rng.random(n) < 0.02).astype(float)
    if sort:
        Z = Z[np.argsort(Z[:, 0])]
    X = np.column_stack([np.ones(n), Z])
    if true_log:
        mu = np.exp(0.7 - 0.5 * Z[:, 0] + 0.3 * Z[:, 1])
    else:
        eta = X @ np.array(beta)
        assert eta.min() > 0, eta.min()
        mu = scale * eta ** (-1.0 / (p - 1.0))
    if p == 2.0:
        y = rng.gamma(shape, mu / shape)
    else:
        lam = mu ** (2 - p) / (2 - p)
        N = rng.poisson(lam)
        y = np.zeros(n)
        pos = N > 0
        y[pos] = rng.gamma(N[pos] * (2 - p) / (p - 1), (p - 1) * mu[pos] ** (p - 1))
    return X, y, rng


def _plain(**kw: object) -> Callable[[int], Case]:
    def make(s: int) -> Case:
        X, y, _ = draws(s, **kw)  # type: ignore[arg-type]
        return float(kw.get("p", 2.0)), X, y, None, float("inf")  # type: ignore[arg-type]

    return make


def _first(value: float) -> Callable[[int], Case]:
    def make(s: int) -> Case:
        X, y, _ = draws(s)
        y[0] = value
        return 2.0, X, y, None, float("inf")

    return make


def _outlier(row: int) -> Callable[[int], Case]:
    def make(s: int) -> Case:
        X, y, _ = draws(s)
        y[row] *= 1000.0
        return 2.0, X, y, None, float("inf")

    return make


def _twenty(s: int) -> Case:
    slopes = np.random.default_rng([5786, s]).normal(0, 0.03, 20)
    X, y, _ = draws(s, n=10_000, beta=(1.0, *slopes), xdist="normal")
    return 2.0, X, y, None, float("inf")


def _weights(s: int) -> Case:
    X, y, rng = draws(s)
    return 2.0, X, y, rng.choice([0.0, 0.5, 3.0], len(y)), float("inf")


def _inverse_gaussian(s: int) -> Case:
    rng = np.random.default_rng([5787, s])
    n = 3000
    X = np.column_stack([np.ones(n), rng.uniform(-1, 1, (n, 2))])
    mu = (X @ [0.5, 0.15, -0.1]) ** -0.5
    return 3.0, X, rng.wald(mu, 4.0), None, float("inf")


def _half_life(s: int) -> Case:
    X, y, _ = draws(s)
    return 2.0, X, y, None, 300.0


CASES: dict[str, Callable[[int], Case]] = {
    "base": _plain(),
    "first_y_tiny": _first(1e-9),
    "first_y_huge": _first(1e6),
    "outlier_at_row_30": _outlier(30),
    "outlier_at_row_1500": _outlier(1500),
    "eta_to_the_edge": _plain(beta=(0.5, 0.45, 0.0)),
    "heavy_noise": _plain(shape=0.5),
    "twenty_features": _twenty,
    "covariate_order": _plain(sort=True),
    "rare_category_near_0": _plain(beta=(0.5, 0.1, -0.35), xdist="rare"),
    "log_linear_truth": _plain(true_log=True),
    "weights_with_zeros": _weights,
    "target_in_other_units": _plain(scale=1000.0),
    "tweedie_1_5_zeros": _plain(p=1.5, beta=(0.8, 0.15, -0.1)),
    "tweedie_3": _inverse_gaussian,
    "half_life_300": _half_life,
}


def weights_of(n: int, w: np.ndarray | None, half_life: float) -> np.ndarray:
    v = np.ones(n) if w is None else w.astype(float)
    if np.isfinite(half_life):
        v = v * 0.5 ** ((n - 1 - np.arange(n)) / half_life)
    return v


def online(
    p: float,
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray | None,
    half_life: float,
    max_state_bytes: int | None = None,
) -> tuple[np.ndarray, int, int, np.ndarray]:
    """The bank's coefficients after the stream, its defaults otherwise; the
    rows of the whole stream with no prediction; and the null predictions
    after the first finite one. Under these links every coefficient 0 gives
    no mean, so the rows before the first fit are null: before the first
    adaptive check whose fit is installed (whether or not it commits), and
    any row after it whose fit gives no mean at its features. The whole
    stream's count is the one compared across builds: a count from the first
    prediction rewards a build for starting later, since a row it newly
    predicts can only add to it. Last, the predictions themselves."""
    cols = {f"x{j}": X[:, j] for j in range(1, X.shape[1])}
    kw: dict[str, object] = {"half_life": half_life}
    if max_state_bytes is not None:
        kw["max_state_bytes"] = max_state_bytes
    if w is not None:
        cols["w"] = w
        kw["weight"] = "w"
    if p == 2.0:
        kw.update(family="gamma", link="inverse")
    else:
        kw.update(family="tweedie", link="power", var_power=p)
    s = rp.spec.glm("m", targets=["y"], features=list(cols)[: X.shape[1] - 1], **kw)  # type: ignore[arg-type]
    bank = rp.ModelBank([s])
    out = bank.fit_predict(pl.DataFrame({**cols, "y": y}))
    pred = out["m"].struct.field("pred_y").to_numpy()
    finite = np.isfinite(pred)
    unpredicted = int((~finite).sum())
    if not finite.any():
        nulls = len(y)
    else:
        first = int(np.argmax(finite))
        nulls = int(np.isnan(pred[first:]).sum())
    coef = np.array([r["coef"] for r in bank.coef().iter_rows(named=True)])
    return coef, unpredicted, nulls, pred


def gap(name: str, seed: int, max_state_bytes: int | None = None) -> tuple[float, int, int, float]:
    """The worst coefficient's distance from statsmodels', in its standard
    errors; the rows with no prediction; the null predictions after the
    first finite one; and how far the predictions over the last third sit
    from statsmodels' fit's of the same rows, ``|ln|`` of the median of
    their ratio. The last is in a unit a far target does not inflate:
    statsmodels' standard errors carry its Pearson scale, which one target
    1,000 times its mean multiplies about 26 times, so a fit collapsed to
    the domain's edge (predictions 51 to 891 times the targets) read 2.6 to
    6.2 of them; the batch fit's own predictions move with the far target
    as its fit does."""
    p, X, y, w, half_life = CASES[name](seed)
    b, se = batch(p, X, y, weights_of(len(y), w, half_life))
    got, unpredicted, nulls, pred = online(p, X, y, w, half_life, max_state_bytes)
    tail = slice(2 * len(y) // 3, None)
    eta = X[tail] @ b
    ratio = pred[tail] * np.where(eta > 0, eta, np.nan) ** (1.0 / (p - 1.0))
    drift = float(abs(np.log(np.median(ratio[np.isfinite(ratio)]))))
    return float(np.max(np.abs(got - b) / se)), unpredicted, nulls, drift


# --- the essentials --------------------------------------------------------

#: Four cells, each held at half as much again as measured (macOS arm64),
#: with the null predictions after the first that each reads: three at
#: seed 0 (2026-11-24: 0.058, 4.36 and 0.051 standard errors, and no null;
#: before the exact step the outlier's seed sat 58 standard errors off with
#: 454 null predictions after it), and ``rare_category_near_0``'s seed 16
#: (2026-12-02: 0.43), whose category's first rows come after the refit
#: commits, where the fit's ``eta`` at them is an extrapolation: with the
#: exact step's pull taken as rows at the fit's mean wherever the fit gave
#: one it read 0.85. Its one null is a row of the category whose ``eta``
#: the fit extrapolates past 0, which no form of the step changes.
ESSENTIAL = {
    ("base", 0): (0.09, 0),
    ("outlier_at_row_1500", 0): (6.5, 0),
    ("tweedie_1_5_zeros", 0): (0.08, 0),
    ("rare_category_near_0", 16): (0.65, 1),
}


@pytest.mark.parametrize(("name", "seed"), sorted(ESSENTIAL))
def test_one_seed_of_four_cases(name, seed):
    bound, nulls_expected = ESSENTIAL[name, seed]
    se, _, nulls, _ = gap(name, seed)
    assert se <= bound, se
    assert nulls == nulls_expected, nulls


# --- the grid ----------------------------------------------------------------

SEEDS = range(20)

#: A refit buffer of 512 rows at two features: 8 bytes x 512 rows x (2 + 2).
CAP_512 = 8 * 512 * 4

ledger.guard(
    "canonical_links",
    lambda: (
        [online(*CASES[name](s))[0] for name in CASES for s in (0, 1)]
        + [online(*CASES["first_y_huge"](s), CAP_512)[0] for s in (0, 1)]
    ),
    oracles=["statsmodels"],
)

#: Each case's worst seed of 20, at half as much again as measured
#: (2026-12-02, macOS arm64; the median seed's in the comment), the
#: ledger holding the measured values. The case with a far target after
#: the refit is the widest: the row's curvature enters ``G`` at the fit
#: around it, which a target 1000 times its mean moves far from the batch
#: fit's.
GRID = {
    "base": 0.31,  # 0.206 (0.058)
    "first_y_tiny": 0.3,  # 0.199 (0.055)
    "first_y_huge": 0.72,  # 0.477 (0.083)
    "outlier_at_row_30": 0.27,  # 0.175 (0.056)
    "outlier_at_row_1500": 7.95,  # 5.3 (0.54)
    "eta_to_the_edge": 0.62,  # 0.412 (0.047)
    "heavy_noise": 0.55,  # 0.363 (0.076)
    "twenty_features": 0.18,  # 0.115 (0.054)
    "covariate_order": 0.69,  # 0.459 (0.054)
    "rare_category_near_0": 0.65,  # 0.432 (0.076)
    "log_linear_truth": 0.38,  # 0.25 (0.053)
    "weights_with_zeros": 0.22,  # 0.146 (0.081)
    "target_in_other_units": 0.32,  # 0.207 (0.058)
    "tweedie_1_5_zeros": 0.29,  # 0.193 (0.045)
    "tweedie_3": 0.41,  # 0.268 (0.076)
    "half_life_300": 0.12,  # 0.074 (0.063)
}


#: Each case's worst seed of ``|ln|`` of the median prediction over the
#: batch fit's, over the last third of the rows, held at 0.5 (a factor of
#: 1.65): measured 2026-12-02 (macOS arm64) at most 0.26 on every case.
#: ``outlier_at_row_1500`` read 6.2 before the exact step's pull was the
#: rows' own deviance (a fit collapsed to the domain's edge on 5 of 20
#: seeds, 3.5 to 6.2); ``first_y_huge`` 14.4 and ``outlier_at_row_30`` 12.1
#: before an adaptive check under these links committed only while no row
#: owned its fit (the far target among the committed rows: the recursion
#: keeps their curvature at the fit the far target owned).
PRED_DRIFT = 0.5


@pytest.mark.oracle_grid(reason="16 adversarial streams over 20 seeds, a statsmodels fit each")
@pytest.mark.parametrize("name", sorted(CASES))
def test_each_stream_over_twenty_seeds(name):
    """Each case's worst coefficient a seed, the rows of each stream with no
    prediction (``_unpredicted``): a later first prediction, or a null after
    it, raises the count either way; and the predictions' drift from the
    batch fit's (``_prediction_drift``, :func:`gap`)."""
    gaps, unpredicted, _, drift = zip(*(gap(name, s) for s in SEEDS), strict=True)
    ledger.record("canonical_links", name, gaps)
    ledger.record("canonical_links", f"{name}_unpredicted", unpredicted, exact=True)
    ledger.record("canonical_links", f"{name}_prediction_drift", drift)
    assert max(gaps) <= GRID[name], (name, np.median(gaps), max(gaps))
    assert max(drift) <= PRED_DRIFT, (name, max(drift))


@pytest.mark.oracle_grid(
    reason="a 3,000-row stream over 20 seeds past its refit's cap, a statsmodels fit each"
)
def test_a_far_first_target_past_the_refits_cap():
    """``first_y_huge`` with ``max_state_bytes`` holding 512 rows, recorded
    and not bounded. No check commits while the far first row owns the fit,
    so its buffer runs to the cap, which commits whatever the rows say; the
    recursion after it then keeps the committed rows' curvature at the fit
    the far row owned, and lags the batch fit by about ``½ ln(N/n₀)`` in the
    log of the mean (``n₀`` the rows committed, ``N`` the rows since):
    measured 2026-12-02 (macOS arm64) a median of 0.92 and a worst of 5.26
    over 20 seeds (``½ ln(3000/512) = 0.88``). The case is the ledger's so
    that a step whose rows' curvature follows the fit shows as a
    tightening, and nobody reads the grid's 0.2 for ``first_y_huge`` as the
    lag gone."""
    drift = [gap("first_y_huge", s, CAP_512)[3] for s in SEEDS]
    ledger.record("canonical_links", "first_y_huge_past_a_cap_of_512_prediction_drift", drift)
    assert np.all(np.isfinite(drift)), drift
