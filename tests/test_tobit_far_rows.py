"""``tobit`` on a row far out in a tail, against high-precision and
independent answers.

A row known only by its side of a limit, or to lie in a bracket, enters the
fit by its log-likelihood's curvature, which far from the fit is a
difference of numbers that agree to all but their last digits. Here:

- one such row after exact rows alone, whose sums are known without error:
  the fit after it is the closed-form maximum of the same sums formed by
  mpmath at 60 digits, the censored row's and the bracket's terms from
  ``erfc`` itself, at 3 to ``1e12`` noise deviations and on both sides of
  each change of form;
- one censored row far out in a stream: scipy's maximum of the likelihood
  of the same rows;
- every row far from 0, the target's level or a feature's many times its
  spread: scipy's maximum of the likelihood of the same rows about their
  middle, whose line and noise are the same.
"""

from __future__ import annotations

import math

import mpmath as mp
import numpy as np
import polars as pl
import pytest
from scipy import optimize, stats

from rheon import polars as rp

TIER = "essential"

DIGITS = 60


def _excess(z: mp.mpf) -> mp.mpf:
    """``phi(z)/Phi(-z) - z`` for ``z > 0``: from ``erfc`` with the digits its
    subtraction loses added, and past ``1e4``, where ``erfc`` underflows any
    precision worth carrying, its asymptotic series ``1/z - 2/z^3 + 10/z^5 -
    74/z^7``, off by ``706/z^9``."""
    if z > 10_000:
        return 1 / z - 2 / z**3 + 10 / z**5 - 74 / z**7
    with mp.workdps(DIGITS + 20):
        return mp.npdf(z) / (mp.erfc(z / mp.sqrt(2)) / 2) - z


def _one_sided(e: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    """The score and curvature of ``ln Phi`` at ``e < 0``."""
    gap = _excess(-e)
    return -e + gap, (-e + gap) * gap


def _exact_sums(x: np.ndarray, y: np.ndarray) -> tuple[mp.matrix, mp.matrix, int]:
    """``sum w w'`` over exact rows, ``w = (1, x, -y)``, their score (0) and
    count: their log-likelihood is ``n ln theta - psi' G psi / 2`` at every
    ``psi = (gamma, theta)``, so these sums hold it without error."""
    gram = mp.zeros(3, 3)
    for xi, yi in zip(x.tolist(), y.tolist(), strict=True):
        w = mp.matrix([1, mp.mpf(xi), -mp.mpf(yi)])
        gram += w * w.T
    return gram, mp.zeros(3, 1), len(x)


def _maximum(gram: mp.matrix, h: mp.matrix, n: int) -> mp.matrix:
    """The maximum of ``h'psi - psi'G psi/2 + n ln theta``: ``psi = a +
    (n/theta) b`` with ``a = G^-1 h``, ``b = G^-1 e_theta`` and ``theta`` the
    positive root of ``theta^2 - a_theta theta - n b_theta = 0``."""
    a = mp.lu_solve(gram, h)
    b = mp.lu_solve(gram, mp.matrix([0, 0, 1]))
    theta = (a[2] + mp.sqrt(a[2] ** 2 + 4 * n * b[2])) / 2
    return a + (n / theta) * b


def _far_row(gram, h, n, psi, x: float, lo: float | None, hi: float) -> mp.matrix:
    """The maximum after one row at ``x`` known to lie below ``hi``, or
    between ``lo`` and ``hi``, both far below its mean at ``psi``: its
    log-likelihood to second order at ``psi`` joins the sums."""
    w_hi = mp.matrix([1, mp.mpf(x), -mp.mpf(hi)])
    e_hi = -(w_hi.T * psi)[0]
    lam_hi, curv_hi = _one_sided(e_hi)
    if lo is None:
        score = -lam_hi * w_hi
        info = curv_hi * w_hi * w_hi.T
    else:
        w_lo = mp.matrix([1, mp.mpf(x), -mp.mpf(lo)])
        e_lo = -(w_lo.T * psi)[0]
        lam_lo, _ = _one_sided(e_lo)
        # `Phi(e_lo)/Phi(e_hi)`, and the two densities over the difference.
        q = mp.exp((e_hi**2 - e_lo**2) / 2) * lam_hi / lam_lo
        r_hi = lam_hi / (1 - q)
        r_lo = lam_lo * q / (1 - q)
        score = r_lo * w_lo - r_hi * w_hi
        info = (
            (r_lo**2 - e_lo * r_lo) * w_lo * w_lo.T
            + (r_hi**2 + e_hi * r_hi) * w_hi * w_hi.T
            - r_lo * r_hi * (w_lo * w_hi.T + w_hi * w_lo.T)
        )
    return _maximum(gram + info, h + score + info * psi, n)


def _exact_rows() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(4)
    x = rng.standard_normal(400)
    return x, 6.0 + 0.5 * x + rng.standard_normal(400)


def _fit(x: list[float], lower: list, upper: list) -> np.ndarray:
    """The fit after every row given."""
    spec = rp.spec.tobit(
        "m",
        targets=[{"name": "y", "lower_bound": "lo", "upper_bound": "hi"}],
        features=["x0"],
        half_life=float("inf"),
    )
    df = pl.DataFrame({"x0": x, "lo": lower, "hi": upper})
    out = rp.ModelBank([spec], threads=1).fit_predict(df).unnest("m")
    return np.array(out["coef"][-1].to_list())


FAR = [3.0, 4.9, 5.1, 7.9, 8.1, 30.0, 1e3, 1e5, 1e6, 1e7, 9e7, 1.1e8, 3e8, 1e9, 1e10, 1e12]


@pytest.mark.parametrize("width", [None, 1e-3, 0.03, 0.5, 2.0])
@pytest.mark.parametrize("z", FAR)
def test_one_far_row_is_the_high_precision_maximum(z, width):
    """After 400 exact rows, a row ``z`` noise deviations below its mean that
    is known to lie below 0 (``width`` None) or in ``[0, width]``. Compared on
    the mean at the row, ``b0 + b1 x``, in noise deviations, and on the
    intercept and the noise."""
    x, y = _exact_rows()
    with mp.workdps(DIGITS):
        gram, h, n = _exact_sums(x, y)
        psi = _maximum(gram, h, n)
        far = float((z - psi[0]) / psi[1])
        want = _far_row(
            gram, h, n, psi, far, None if width is None else 0.0, 0.0 if width is None else width
        )
        theta = want[2]
        want_u = float(want[0] + want[1] * mp.mpf(far))
        want_b0, want_sigma = float(want[0] / theta), float(1 / theta)
        start = [float(psi[0] / psi[2]), float(psi[1] / psi[2]), float(1 / psi[2])]
    before = _fit(list(x), list(y), list(y))
    lower, upper = (None, 0.0) if width is None else (0.0, width)
    after = _fit([*x, far], [*y, lower], [*y, upper])
    # The start's fit is iterated to its maximum, not solved.
    np.testing.assert_allclose(before, start, rtol=1e-9)
    got_u = (after[0] + after[1] * far) / after[2]
    # The row's own mean is a product of size `z`, rounded to about `eps z`.
    assert got_u == pytest.approx(want_u, rel=1e-6, abs=1e-6 + 4 * np.finfo(float).eps * z)
    assert after[0] == pytest.approx(want_b0, rel=1e-6)
    assert after[2] == pytest.approx(want_sigma, rel=1e-6)


def _stream(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    return x, np.maximum(0.0, 1.0 + 0.5 * x + 1.5 * rng.standard_normal(n))


@pytest.mark.parametrize("far", [1e8, 2e8, 1e9, 2e9, 1e10])
def test_a_censored_row_far_out_in_a_stream_is_scipys_maximum(far):
    """2,000 rows of slope 0.5 censored below at 0, one row at the limit at
    ``x = far``, 2,000 more rows. That row's likelihood, ``Phi(-(b0 + b1
    far)/s)``, is 0 to any precision at a slope of 0.5, so the maximum of
    all the rows' likelihood has a slope of about ``-b0/far``: the row takes
    the slope and leaves the intercept and noise of the others. scipy
    maximizes that likelihood over ``(b0, u, ln s)``, ``u = b0 + b1 far``.

    The intercept and noise are held to 0.12 of a standard error (measured
    0.09 and 0.05, one pass against the maximum). The slope is held on the
    scale it acts on, the mean at an ordinary row, where both are 0. The far
    row's own mean differs: the one pass leaves it at its limit, where its
    likelihood is 1/2, and the maximum 7 to 9 below, where it is 1."""
    x1, y1 = _stream(5, 2_000)
    x2, y2 = _stream(6, 2_000)
    x = np.concatenate([x1, [far], x2])
    y = np.concatenate([y1, [0.0], y2])
    at_limit = y <= 0.0

    def nll(p: np.ndarray) -> float:
        b0, u, ln_s = p
        mu = b0 + (u - b0) / far * x
        mu[2_000] = u
        s = math.exp(ln_s)
        exact = stats.norm.logpdf((y[~at_limit] - mu[~at_limit]) / s) - ln_s
        return -float(stats.norm.logcdf(-mu[at_limit] / s).sum() + exact.sum())

    best = optimize.minimize(
        nll,
        [1.0, -1.0, 0.4],
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 20_000, "maxfev": 20_000},
    )
    assert best.success, best.message
    b0, u, ln_s = best.x
    df = pl.DataFrame({"x0": x, "y": y})
    spec = rp.spec.tobit("m", targets=["y"], features=["x0"], half_life=float("inf"))
    bank = rp.ModelBank([spec], threads=1)
    out = bank.fit_predict(df).unnest("m")
    coef = out["coef"][-1].to_list()
    # About `s / sqrt(n)`, a little more for the censored rows' share.
    se = math.exp(ln_s) / math.sqrt(len(x))
    assert abs(coef[0] - b0) < 0.12 * se, (coef, best.x)
    assert abs(coef[2] - math.exp(ln_s)) < 0.12 * se, (coef, best.x)
    assert abs((u - b0) / far) < 1e-6
    assert abs(coef[1]) < 1e-6, (coef, best.x)
    assert -10 < coef[0] + coef[1] * far < 1, (coef, best.x)


@pytest.mark.parametrize(
    ("level", "offset"),
    [(0.0, 0.0), (5e3, 0.0), (2e4, 0.0), (1e5, 0.0), (0.0, 5e3), (0.0, 2e4), (0.0, 1e5)],
)
def test_a_target_or_a_feature_far_from_zero_is_fitted(level: float, offset: float) -> None:
    """The start's fit of 60 rows, a third of them at the limit, at levels on
    both sides of 11,600 residual deviations and offsets on both sides of
    8,200 of a feature's, past which every start was refused as
    ``not_identified``. The slope, the noise and the line at the features'
    middle are scipy's of the rows about their middle, within what the
    one-pass steps after the start leave, 0.3 of a standard error."""
    n = 60
    rng = np.random.default_rng(5)
    x = np.round(rng.standard_normal(n) * 2**20) / 2**20
    y = np.round((0.4 + 0.8 * x + rng.standard_normal(n)) * 2**20) / 2**20
    y = np.maximum(y, 0.0)
    cens = y == 0.0

    def loss(p: np.ndarray) -> float:
        z = (y - p[0] - p[1] * x) / math.exp(p[2])
        ll = np.where(cens, stats.norm.logcdf(z), stats.norm.logpdf(z) - p[2])
        return -float(ll.sum())

    res = optimize.minimize(loss, np.zeros(3), method="BFGS", options={"gtol": 1e-10})
    want = res.x
    se = np.sqrt(np.diag(res.hess_inv))
    df = pl.DataFrame({"x": x + offset, "y": y + level})
    spec = rp.spec.tobit(
        "m", targets=["y"], features=["x"], left=level, half_life=math.inf, min_weight=0.0
    )
    out = rp.ModelBank([spec], threads=1).fit_predict(df).unnest("m")
    coef = out["coef"].drop_nulls()
    assert len(coef) > 0, out["withheld_reason"].value_counts()
    b0, b1, sigma = np.ravel(coef[-1])
    # The recursion follows the batch fit to a share of a standard error.
    assert abs(b1 - want[1]) < 0.3 * se[1]
    assert abs(b0 + b1 * offset - level - want[0]) < 0.3 * se[0]
    assert abs(math.log(sigma) - want[2]) < 0.3 * se[2]
