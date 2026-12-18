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
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.optimize import minimize
from scipy.signal import lfilter

from rheon import polars as rp

TIER = "essential"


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
