"""`sarima` under a half-life (PLAN 767) against third-party answers.

A decay weighs each learned row's evidence by ``w * 0.5 ** (age /
half_life)``. The step after the start is Ljung and Söderström's recursive
prediction error with a forgetting factor, held to the book's equations
written by hand in the Rust tests (`sarima/decay_tests.rs`). Here, oracles
that share none of the bank's arithmetic:

- **The start** is the maximum of the decayed conditional likelihood of its
  rows: the residuals ``e = (A(B) / C(B)) z`` from a zero pre-sample by
  scipy's ``lfilter``, weighted by numpy at the decayed weights and
  minimised by scipy, ``sum w e**2``.
- **The running estimate** is first-order to the exact maximum of the same
  decayed likelihood over every row before it (scipy again): its gap, in
  the exact fit's standard errors at Kish's count of the decayed weights,
  is small on every seed.
- **The running weight** is numpy's decayed sum of the weights on an
  irregular clock.
- **The true parameters** of a change: after ``phi`` moves from 0.6 to
  -0.4, the decayed estimate is near the new value, and the undecayed one
  is not.
- **A pure autoregression** is linear in its coefficients, so the step in
  their own coordinates is recursive least squares with forgetting: at
  every row the estimate is statsmodels' weighted least squares of the
  value on its lags at the decayed weights.
- **The oracle grid** (``decay_grids``, in the ledger): the recursion's gap
  from the exact decayed fit at the last row, over 40 seeds, four specs and
  three half-lives, and eight half-lives after an abrupt change.
"""

from __future__ import annotations

import ledger
import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.signal import lfilter

from rheon import polars as rp

TIER = "mixed"


def arma(phi: float, theta: float, n: int, seed: int) -> np.ndarray:
    """An ARMA(1, 1) at ``(phi, theta)``, unit innovations, after a burn-in,
    by scipy's ``lfilter`` (``(1 - phi B) y = (1 + theta B) e``)."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 500)
    return lfilter([1.0, theta], [1.0, -phi], e)[500:]


def residuals(par: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The conditional residuals of an ARMA(1, 1) at ``par = (phi, theta)``
    from a zero pre-sample: ``e = (1 - phi B) / (1 + theta B) z``."""
    phi, theta = par
    return lfilter([1.0, -phi], [1.0, theta], z)


def exact(z: np.ndarray, w: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The maximum of the decayed conditional likelihood, ``sum w e**2``
    minimised inside the stationary and invertible square, and the
    parameters' standard errors at Kish's count from its Gauss-Newton
    information (``sum w psi psi' / W / sigma2``, ``psi`` by central
    differences of the residuals)."""

    def ssq(par: np.ndarray) -> float:
        return float(np.dot(w, residuals(par, z) ** 2))

    best = minimize(
        ssq,
        start,
        method="L-BFGS-B",
        bounds=[(-0.999, 0.999)] * 2,
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2000},
    )
    par = best.x
    e = residuals(par, z)
    sw = w.sum()
    sigma2 = np.dot(w, e**2) / sw
    step = 1e-6
    psi = np.stack(
        [
            -(residuals(par + d, z) - residuals(par - d, z)) / (2 * step)
            for d in (np.array([step, 0.0]), np.array([0.0, step]))
        ]
    )
    info = (psi * w) @ psi.T / sw / sigma2
    kish = sw**2 / np.dot(w, w)
    se = np.sqrt(np.diag(np.linalg.inv(info)) / kish)
    return par, se


def bank(y: np.ndarray, **kw) -> pl.DataFrame:  # noqa: ANN003
    spec = rp.spec.sarima("m", targets=["y"], order=(1, 0, 1), coef_every=0, **kw)
    return rp.ModelBank([spec]).fit_predict(pl.DataFrame({"y": y})).unnest("m")


def coefs(out: pl.DataFrame) -> np.ndarray:
    """Each row's ``(phi, theta)``, NaN before the start."""
    rows = [
        np.nan * np.ones(2) if c is None else np.asarray(c, float).ravel()[:2]
        for c in out["coef"].to_list()
    ]
    return np.stack(rows)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_decayed_start_is_the_decayed_likelihoods_optimum(seed):
    """The start's fit, the ``coef`` on the row it is accepted (no step has
    been taken from it yet), is scipy's minimum of ``sum w e**2`` over the
    rows buffered, each at ``0.5 ** (age / half_life)``: within ``1e-5``."""
    h = 400.0
    y = arma(0.6, 0.3, 3000, seed)
    c = coefs(bank(y, half_life=h))
    t0 = int(np.flatnonzero(~np.isnan(c[:, 0]))[0])
    w = 0.5 ** (np.arange(t0, -1, -1.0) / h)
    want, _ = exact(y[: t0 + 1], w, c[t0])
    assert c[t0] == pytest.approx(want, abs=1e-5)
    # and not the undecayed fit of the same rows, which is further
    plain, _ = exact(y[: t0 + 1], np.ones(t0 + 1), c[t0])
    assert np.abs(plain - c[t0]).max() > 10 * np.abs(want - c[t0]).max()


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_recursion_is_the_exact_decayed_fit_to_first_order(seed):
    """At three rows after the start, the recursion's ``(phi, theta)`` lies
    within half a standard error (the exact fit's, at Kish's count of the
    decayed weights, about ``2.885 h`` rows) of the exact maximum of the
    decayed likelihood of every row before it: the recursive prediction
    error method is first-order to the batch estimate it tracks."""
    h = 500.0
    n = 6000
    y = arma(0.5, 0.4, n, 10 + seed)
    c = coefs(bank(y, half_life=h))
    for t in (2000, 4000, n - 1):
        w = 0.5 ** (np.arange(t, -1, -1.0) / h)
        want, se = exact(y[: t + 1], w, c[t])
        gap = np.abs(c[t] - want) / se
        assert gap.max() < 0.5, (t, c[t], want, se)


def test_weight_sum_is_the_decayed_weight_on_an_irregular_clock():
    """``weight_sum`` is every row's weight before this one, decayed to the
    stamp of the row before it (before this row's own decay, the age it
    shares with every row), as numpy sums it: on a clock with steps of 0 to 3
    and uneven weights."""
    n = 600
    rng = np.random.default_rng(5)
    y = arma(0.5, 0.0, n, 5)
    steps = rng.integers(0, 4, n).astype(float)
    t = np.cumsum(steps)
    w = rng.uniform(0.2, 2.0, n)
    h = 40.0
    spec = rp.spec.sarima(
        "m", targets=["y"], order=(1, 0, 1), clock="t", gap_cap=10.0, weight="w", half_life=h
    )
    out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"y": y, "t": t, "w": w})).unnest("m")
    got = out["weight_sum"].to_numpy()
    want = np.array(
        [np.dot(w[:i], 0.5 ** ((t[i - 1] - t[:i]) / h)) if i else 0.0 for i in range(n)]
    )
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-300)


@pytest.mark.extended(reason="two 12,000-row series, a fit each, 1 s")
def test_after_a_change_the_decayed_estimate_finds_the_new_parameter():
    """An AR(1), fitted as an ARMA(1, 1), whose ``phi`` moves from 0.7 to
    -0.5 at row 6,000 (``theta`` 0 throughout, so no factor of the two
    polynomials cancels on either side). 6,000 rows later, 20 half-lives of
    300 rows, the decayed estimate is within half a standard error of the
    exact decayed fit of every row (the oracle above) and within 0.25 of
    ``(-0.5, 0)`` (the decayed fit's own spread at Kish's count of about 866
    rows is about 0.06), where the undecayed one's ``phi`` is more than 0.3
    from -0.5."""
    h = 300.0
    a = arma(0.7, 0.0, 6000, 40)
    b = arma(-0.5, 0.0, 6000, 41)
    y = np.concatenate([a, b])
    with_ = coefs(bank(y, half_life=h))[-1]
    without = coefs(bank(y))[-1]
    w = 0.5 ** (np.arange(len(y) - 1, -1, -1.0) / h)
    want, se = exact(y, w, with_)
    assert (np.abs(with_ - want) / se).max() < 0.5, (with_, want, se)
    assert np.abs(with_ - [-0.5, 0.0]).max() < 0.25, with_
    assert abs(without[0] + 0.5) > 0.3, without


@pytest.mark.parametrize(("ar", "h"), [((0.95,), 250.0), ((0.5, -0.3), 100.0)])
def test_a_pure_autoregression_is_statsmodels_decayed_least_squares_at_every_row(ar, h):
    """An AR(p)'s conditional residual is linear in its coefficients, so the
    decayed step in their own coordinates is recursive least squares with
    forgetting from the start's exact fit: at every row from the start on,
    the ``coef`` is statsmodels' ``WLS`` of the value on its lags (zero
    before the first row) at the weights ``w * 0.5 ** (age / half_life)``,
    within 1e-9. Uneven weights; the default settings."""
    n = 1200
    p = len(ar)
    rng = np.random.default_rng(int(10 * h) + p)
    y = lfilter([1.0], np.r_[1.0, -np.asarray(ar)], rng.standard_normal(n + 500))[500:]
    wt = 1.0 + np.arange(n) % 3
    spec = rp.spec.sarima(
        "m", targets=["y"], order=(p, 0, 0), coef_every=0, weight="w", half_life=h
    )
    out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"y": y, "w": wt})).unnest("m")
    coef = out["coef"].to_list()
    lags = np.column_stack([np.r_[np.zeros(i), y[:-i]] for i in range(1, p + 1)])
    checked, worst = 0, 0.0
    for t, c in enumerate(coef):
        if c is None:
            continue
        w = wt[: t + 1] * 0.5 ** (np.arange(t, -1, -1.0) / h)
        want = sm.WLS(y[: t + 1], lags[: t + 1], weights=w).fit().params
        worst = max(worst, float(np.abs(np.asarray(c, float).ravel()[:p] - want).max()))
        checked += 1
    assert checked > n / 2, checked
    assert worst < 1e-9, worst


# --- the oracle grid: the recursion against the exact decayed fit ----------------

#: The half-lives of the grid, in rows.
GRID_HALF_LIVES = (250.0, 1000.0, 4000.0)
GRID_SEEDS = range(40)
#: The grid's specs: ``(order, seasonal_order, (phi, theta, Theta))``, each
#: factor one coefficient. The seasonal one is where ``psi`` is not the
#: plain lag: the product of two factors.
GRID_SPECS = {
    "arma_05_04": ((1, 0, 1), (0, 0, 0, 0), (0.5, 0.4, 0.0)),
    "arma_09_m06": ((1, 0, 1), (0, 0, 0, 0), (0.9, -0.6, 0.0)),
    "ma_m09": ((0, 0, 1), (0, 0, 0, 0), (0.0, -0.9, 0.0)),
    "seasonal": ((1, 0, 0), (0, 0, 1, 12), (0.5, 0.0, 0.4)),
}


def polys(par: np.ndarray, order, seasonal_order) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN001
    """``A(B) = phi(B)`` and ``C(B) = theta(B) Theta(B^s)`` of a spec whose
    factors have at most one coefficient each, from ``par`` in ``coef``'s
    order."""
    p, _, q = order
    _, _, sq, s = seasonal_order
    it = iter(par)
    a = np.array([1.0, -next(it)]) if p else np.array([1.0])
    c = np.array([1.0, next(it)]) if q else np.array([1.0])
    if sq:
        big = np.zeros(s + 1)
        big[0], big[s] = 1.0, next(it)
        c = np.convolve(c, big)
    return a, c


def simulate_spec(name: str, n: int, seed: int) -> np.ndarray:
    order, seasonal_order, (phi, theta, stheta) = GRID_SPECS[name]
    truth = [v for v, k in ((phi, order[0]), (theta, order[2]), (stheta, seasonal_order[2])) if k]
    a, c = polys(np.array(truth), order, seasonal_order)
    rng = np.random.default_rng(seed)
    return lfilter(c, a, rng.standard_normal(n + 500))[500:]


def exact_fit(name: str, z: np.ndarray, w: np.ndarray, starts) -> tuple:  # noqa: ANN001
    """scipy's maximum of the decayed conditional likelihood of a grid spec
    inside the region, from each start: ``(par, se at Kish's count, S, n)``."""
    order, seasonal_order, _ = GRID_SPECS[name]

    def resid(par: np.ndarray) -> np.ndarray:
        a, c = polys(par, order, seasonal_order)
        return lfilter(a, c, z)

    def ssq(par: np.ndarray) -> float:
        return float(np.dot(w, resid(par) ** 2))

    k = len(starts[0])
    best = None
    for start in starts:
        r = minimize(
            ssq,
            np.clip(start, -0.99, 0.99),
            method="L-BFGS-B",
            bounds=[(-0.9999, 0.9999)] * k,
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 2000},
        )
        if best is None or r.fun < best.fun:
            best = r
    par = best.x
    e = resid(par)
    sw = w.sum()
    sigma2 = np.dot(w, e * e) / sw
    step = 1e-6
    psi = np.stack([-(resid(par + d) - resid(par - d)) / (2 * step) for d in np.eye(k) * step])
    info = (psi * w) @ psi.T / sw / sigma2
    kish = sw**2 / np.dot(w, w)
    return par, np.sqrt(np.diag(np.linalg.inv(info)) / kish), best.fun, kish, resid


def grid_bank(name: str, y: np.ndarray, h: float) -> np.ndarray:
    """The bank's ``coef`` on every row, ``sigma2`` left off."""
    order, seasonal_order, _ = GRID_SPECS[name]
    spec = rp.spec.sarima(
        "m",
        targets=["y"],
        order=order,
        seasonal_order=seasonal_order,
        coef_every=0,
        half_life=h,
    )
    out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"y": y})).unnest("m")
    k = order[0] + order[2] + seasonal_order[2]
    rows = [
        np.full(k, np.nan) if c is None else np.asarray(c, float).ravel()[:k]
        for c in out["coef"].to_list()
    ]
    return np.stack(rows)


def _guard_outputs() -> list:
    """The bank's decayed ``coef`` on two of the grid's series at each
    half-life, 4,000 rows: the library's outputs on the grid's inputs, with
    no oracle in them (`tests/ledger.py`)."""
    return [
        grid_bank("arma_05_04", simulate_spec("arma_05_04", 4_000, s), h)[-1]
        for h in GRID_HALF_LIVES
        for s in (0, 1)
    ]


ledger.guard("decay_grids", _guard_outputs, oracles=["scipy"])


def against_exact(name: str, h: float, seed: int) -> tuple[float, float]:
    """One series of ``max(8000, 10 h)`` rows: the worst coefficient's gap
    from the exact decayed fit at the last row in the exact fit's standard
    errors, and ``n ln(S_rec / S_exact)``, twice the likelihood shortfall at
    Kish's count ``n``."""
    n = int(max(8000, 10 * h))
    y = simulate_spec(name, n, 9000 + seed)
    rec = grid_bank(name, y, h)[-1]
    order, seasonal_order, (phi, theta, stheta) = GRID_SPECS[name]
    truth = [v for v, k in ((phi, order[0]), (theta, order[2]), (stheta, seasonal_order[2])) if k]
    w = 0.5 ** (np.arange(n - 1, -1, -1.0) / h)
    par, se, s_exact, kish, resid = exact_fit(name, y, w, [rec, np.array(truth)])
    gap = float(np.max(np.abs(rec - par) / se))
    d2 = float(kish * np.log(np.dot(w, resid(rec) ** 2) / s_exact))
    return gap, d2


@pytest.mark.oracle_grid(reason="40 seeds, four specs, three half-lives, an exact fit each")
@pytest.mark.parametrize("h", GRID_HALF_LIVES)
def test_the_recursion_is_the_exact_decayed_fit_on_the_grid(h):
    """Forty seeds of each spec at each half-life: the worst coefficient's
    gap from scipy's exact maximum of the decayed conditional likelihood,
    in its standard errors at Kish's count, has its 90th percentile at most
    0.5 and its largest at most 1 (the design's reading over 16 seeds: at
    most 0.64). ``n ln(S_rec / S_exact)`` sees a ridge that a coefficient's
    gap does not; the exact fit's own sampling about the truth has a mean of
    the parameter count."""
    for name in GRID_SPECS:
        got = np.array([against_exact(name, h, s) for s in GRID_SEEDS])
        gap, d2 = got[:, 0], got[:, 1]
        print(
            f"h={h:g} {name}: gap_se p90 {np.percentile(gap, 90):.3f} max {gap.max():.3f}, "
            f"d2 median {np.median(d2):.4f} max {d2.max():.4f}"
        )
        ledger.record("decay_grids", f"h{h:g}_{name}_gap_se", gap)
        ledger.record("decay_grids", f"h{h:g}_{name}_d2", d2)
        assert np.percentile(gap, 90) <= 0.5, (name, np.percentile(gap, 90))
        assert gap.max() <= 1.0, (name, gap.max())


@pytest.mark.oracle_grid(reason="40 seeds of 8,400 rows, an exact fit each")
def test_eight_half_lives_after_a_change_the_recursion_is_the_exact_fit_again():
    """An ARMA(1, 1) moved from ``(0.5, 0.4)`` to ``(-0.3, 0.6)`` under a
    half-life of 300 rows: for some half-lives after the change the
    recursion is not the exact decayed fit (the docs give the figures),
    and eight half-lives after it the worst coefficient's gap is back near
    the steady state's (the design's reading over 8 seeds: a median of
    0.28, at most 1.27): its 90th percentile at most 1, its largest at
    most 2."""
    h = 300.0
    pre, post = 6000, int(8 * h)
    gaps = []
    for seed in GRID_SEEDS:
        rng = np.random.default_rng(100 + seed)
        a = lfilter([1.0, 0.4], [1.0, -0.5], rng.standard_normal(pre + 500))[500:]
        rng = np.random.default_rng(200 + seed)
        b = lfilter([1.0, 0.6], [1.0, 0.3], rng.standard_normal(post + 500))[500:]
        y = np.concatenate([a, b])
        rec = grid_bank("arma_05_04", y, h)[-1]
        w = 0.5 ** (np.arange(len(y) - 1, -1, -1.0) / h)
        par, se, _, _, _ = exact_fit("arma_05_04", y, w, [rec, np.array([-0.3, 0.6])])
        gaps.append(float(np.max(np.abs(rec - par) / se)))
    gaps = np.array(gaps)
    print(f"8 half-lives after: gap_se median {np.median(gaps):.3f} max {gaps.max():.3f}")
    ledger.record("decay_grids", "change_h300_gap_se", gaps)
    assert np.percentile(gaps, 90) <= 1.0, np.percentile(gaps, 90)
    assert gaps.max() <= 2.0, gaps.max()
