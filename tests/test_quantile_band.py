"""The band ``quantile`` draws, by scipy: the literals the Rust tests hold it to.

``crates/rheon-core/src/robust/quantile_band_tests.rs`` keeps, for a level, a
count of coefficients and a count of rows, the band's half-width, the level the
smoothed equation is run at over it, and the rows a band is drawn from. Here
each is computed from its definition by scipy's normal distribution, quadrature
and root finders, which share nothing with the code under test.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, optimize, stats

TIER = "essential"

SOURCE = Path(__file__).parents[1] / "crates/rheon-core/src/robust/quantile_band_tests.rs"
PHI = stats.norm


def rows_a_fit_needs(p: int, intercept: bool) -> float:
    """Where a prediction's estimation variance, one unit of noise a row, is one."""
    own, slopes = (1.0, p - 1.0) if intercept else (0.0, float(p))

    def excess(n: float) -> float:
        return own / n + slopes / (n - p - 1.0) - 1.0

    if slopes == 0.0:
        return 1.0
    return float(optimize.brentq(excess, p + 1.0 + 1e-9, 1e6, xtol=1e-13, rtol=1e-15))


def mean_cdf(c: float, w: float) -> float:
    return integrate.quad(PHI.cdf, c - w, c + w, epsabs=0, epsrel=1e-13)[0] / (2 * w)


@cache
def centre(tau: float, w: float) -> float:
    z = PHI.ppf(tau)
    return float(optimize.brentq(lambda c: mean_cdf(c, w) - tau, z - w, z + w, xtol=1e-14))


def share(tau: float, w: float) -> float:
    c = centre(tau, w)
    # The smaller tail's, where the difference keeps its digits.
    if tau > 0.5:
        return float(PHI.sf(c - w) - PHI.sf(c + w))
    return float(PHI.cdf(c + w) - PHI.cdf(c - w))


def width_holding(tau: float, q: float) -> float:
    return float(optimize.brentq(lambda w: share(tau, w) - q, 1e-4, 8.0, xtol=1e-13))


def enters(tau: float, p: int, intercept: bool, eps: float) -> float:
    """The least rows a band whose shift the fit's error covers holds ``need`` of."""
    z, need = PHI.ppf(tau), rows_a_fit_needs(p, intercept)

    def over(w: float) -> float:
        n = need / share(tau, w)
        error = np.sqrt(p * tau * (1 - tau) / n) / PHI.pdf(z)
        return float(abs(centre(tau, w) - z) - 2.0 * error)

    widest = 6.0 if over(6.0) <= 0 else float(optimize.brentq(over, 0.01, 6.0))
    return need / share(tau, max(widest, eps))


def band(tau: float, p: int, intercept: bool, eps: float, n: float) -> tuple[float, float]:
    z_e = max(abs(PHI.ppf(tau)), np.sqrt(2.0))
    rate = np.cbrt(3.0 * p / (z_e**2 * PHI.pdf(z_e) * n))
    w = max(eps, min(1.0, rate), width_holding(tau, rows_a_fit_needs(p, intercept) / n))
    return w, mean_cdf(PHI.ppf(tau), w)


def literals(name: str) -> list[list[str]]:
    text = SOURCE.read_text(encoding="utf-8")
    table = re.search(rf"const {name}: .*?= &?\[\n(.*?)\n\];", text, re.S)
    assert table, name
    return [
        [v.strip() for v in row.split(",") if v.strip()]
        for row in re.findall(r"\(([^()]*)\)", table.group(1))
    ]


@pytest.mark.parametrize("row", literals("ENTERS"), ids="-".join)
def test_the_rows_a_band_is_drawn_from(row: list[str]) -> None:
    tau, p, intercept, eps, want = row
    got = enters(float(tau), int(p), intercept == "true", float(eps))
    assert float(want) == pytest.approx(got, rel=1e-9)


@pytest.mark.parametrize("row", literals("BANDS"), ids="-".join)
def test_the_width_and_the_level_over_it(row: list[str]) -> None:
    tau, p, intercept, eps, n, width, level = row
    w, at = band(float(tau), int(p), intercept == "true", float(eps), float(n))
    assert float(width) == pytest.approx(w, rel=1e-9)
    assert float(level) == pytest.approx(at, rel=1e-11)
