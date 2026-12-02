"""`dist_fit(family="johnsonsu")` against scipy: the bank's fit against the
maximum of the weighted log likelihood of the same rows, its reported slots
against `scipy.stats.johnsonsu` at that fit, and its shape rule against the
score test of the normal on scipy's skewness and kurtosis.

scipy has no weighted fit (`johnsonsu.fit` takes no weights), so the
reference is the definition written by hand and computed by the library: the
objective `Σ ω_i log f(y_i)`, each `log f` scipy's `johnsonsu.logpdf`,
maximized by `scipy.optimize.minimize` (Nelder-Mead) over `(γ, ln δ, loc, ln
scale)` from the bank's fit. The bank's fit is recursive, not the exact
maximum; the guard reports it only while it is within sampling noise of it.
"Within" is the bound the guard reads: twice the log likelihood a step to the
maximum gains, against `χ²₄(0.95) Σω²/W` (9.49 at unit weights). The fits it
reported were measured within 0.18 of the bound at most on these seeds.

The weights are the bank's: the fit a row reports is read before the row is
learned, from every earlier row `i` at `w_i 0.5 ** ((t_last - t_i) /
half_life)`, measured to the last learned row (a factor common to every row,
which the maximum does not see).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from scipy import integrate, optimize, stats

from rheon import polars as rp

TIER = "essential"

CHI2_95_4 = 9.487729036781154  # scipy.stats.chi2.ppf(0.95, 4)
LM_95 = 5.1383807853214485  # the 95% quantile of ½χ²₁ + ½χ²₂


def _fit(
    df: pl.DataFrame, half_life: float = float("inf"), weight: str | None = None
) -> pl.DataFrame:
    kw: dict[str, object] = {}
    if weight is not None:
        kw["weight"] = weight
    spec = rp.spec.dist_fit(
        "m",
        targets=["y"],
        family="johnsonsu",
        quantiles=[0.05, 0.5, 0.95],
        es_levels=[0.05],
        half_life=half_life,
        clock="t",
        gap_cap=1e9,
        **kw,
    )
    return rp.ModelBank([spec]).fit_predict(df).unnest("m")


def _frame(y: np.ndarray, t: np.ndarray | None = None, w: np.ndarray | None = None) -> pl.DataFrame:
    cols: dict[str, np.ndarray] = {
        "y": y,
        "t": np.arange(len(y), dtype=float) if t is None else t,
    }
    if w is not None:
        cols["w"] = w
    return pl.DataFrame(cols)


def _gain(y: np.ndarray, om: np.ndarray, last: dict) -> float:
    """Twice the weighted log likelihood scipy's maximum gains over the fit."""
    th = (last["gamma_y"], last["delta_y"], last["loc_y"], last["scale_y"])
    at_fit = float(np.sum(om * stats.johnsonsu.logpdf(y, *th)))

    def neg(p: np.ndarray) -> float:
        lp = stats.johnsonsu.logpdf(y, p[0], math.exp(p[1]), loc=p[2], scale=math.exp(p[3]))
        return -float(np.sum(om * lp))

    x0 = [th[0], math.log(th[1]), th[2], math.log(th[3])]
    res = optimize.minimize(
        neg, x0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 40000}
    )
    return 2.0 * (-res.fun - at_fit)


@pytest.mark.parametrize(("a", "b"), [(0.5, 1.5), (0.0, 1.0), (-1.0, 2.5)])
def test_a_reported_fit_is_within_the_bound_of_scipys_maximum(a: float, b: float) -> None:
    rng = np.random.default_rng(7)
    y = stats.johnsonsu.rvs(a, b, loc=1.0, scale=2.0, size=4000, random_state=rng)
    last = _fit(_frame(y)).row(-1, named=True)
    assert last["withheld_reason_y"] is None, last["withheld_reason_y"]
    gain = _gain(y[:-1], np.ones(len(y) - 1), last)
    assert gain < 0.3 * CHI2_95_4, f"gain {gain:.3f}"
    # The parameters, near the truth at this size.
    assert abs(last["gamma_y"] - a) < 0.35 and abs(last["delta_y"] / b - 1) < 0.2


def test_over_seeds_a_reported_fit_is_never_beyond_three_times_the_bound() -> None:
    reported = 0
    for seed in range(6):
        rng = np.random.default_rng(100 + seed)
        for a, b in [(0.5, 1.5), (-1.0, 2.5)]:
            y = stats.johnsonsu.rvs(a, b, loc=1.0, scale=2.0, size=2000, random_state=rng)
            last = _fit(_frame(y)).row(-1, named=True)
            if last["withheld_reason_y"] is not None:
                continue
            reported += 1
            gain = _gain(y[:-1], np.ones(len(y) - 1), last)
            assert gain < 3.0 * CHI2_95_4, f"seed {seed} ({a}, {b}): gain {gain:.3f}"
    assert reported >= 6, reported


def test_under_decay_and_weights_the_fit_is_the_weighted_maximums() -> None:
    """An irregular clock with a few long gaps, unequal weights and a
    half-life of 1,500: the reported fit against the maximum of the decayed,
    weighted likelihood, within the guard's bound at the Kish factor."""
    rng = np.random.default_rng(23)
    n = 6000
    gaps = rng.exponential(1.0, n)
    gaps[rng.random(n) < 0.03] *= 15.0
    t = np.cumsum(gaps)
    w = rng.uniform(0.2, 3.0, n)
    y = stats.johnsonsu.rvs(0.4, 1.4, loc=0.5, scale=1.5, size=n, random_state=rng)
    out = _fit(_frame(y, t, w), half_life=1500.0, weight="w")
    last = out.row(-1, named=True)
    assert last["withheld_reason_y"] is None, last["withheld_reason_y"]
    om = w[:-1] * 0.5 ** ((t[-2] - t[:-1]) / 1500.0)
    kish = float(np.sum(om**2) / np.sum(om))
    gain = _gain(y[:-1], om, last)
    assert gain < 0.3 * CHI2_95_4 * kish, f"gain {gain:.3f}, bound {CHI2_95_4 * kish:.3f}"


def test_the_slots_are_scipys_at_the_fit() -> None:
    rng = np.random.default_rng(5)
    y = stats.johnsonsu.rvs(0.5, 1.5, loc=1.0, scale=2.0, size=3000, random_state=rng)
    out = _fit(_frame(y))
    rows = out.filter(pl.col("withheld_reason_y").is_null()).tail(50)
    assert rows.height == 50
    for r in rows.iter_rows(named=True):
        th = (r["gamma_y"], r["delta_y"], r["loc_y"], r["scale_y"])
        d = stats.johnsonsu(*th)
        for p in (0.05, 0.5, 0.95):
            assert r[f"q{p}_y"] == pytest.approx(d.ppf(p), rel=1e-9, abs=1e-9)
        q = d.ppf(0.05)
        es = (
            integrate.quad(lambda x, d=d: x * d.pdf(x), -np.inf, q, epsabs=1e-12, epsrel=1e-11)[0]
            / 0.05
        )
        assert r["es0.05_y"] == pytest.approx(es, rel=1e-7)
    # pit and log_score at the row's own value, the fit before it.
    last = out.row(-1, named=True)
    th = (last["gamma_y"], last["delta_y"], last["loc_y"], last["scale_y"])
    assert last["pit_y"] == pytest.approx(stats.johnsonsu.cdf(y[-1], *th), rel=1e-9)
    assert last["log_score_y"] == pytest.approx(stats.johnsonsu.logpdf(y[-1], *th), rel=1e-9)


def _lm(y: np.ndarray) -> float:
    """The one-sided score test of the normal on scipy's skewness and excess
    kurtosis (both the biased, weight-normalized moments)."""
    s = stats.skew(y, bias=True)
    k = stats.kurtosis(y, fisher=True, bias=True)
    return len(y) * (s * s / 6.0 + max(k, 0.0) ** 2 / 24.0)


def test_the_shape_is_identified_exactly_where_the_score_test_rejects_the_normal() -> None:
    """Near-normal streams of a few sizes: wherever the fit reports (converged),
    its shape is identified exactly when scipy's moments reject the normal."""
    seen = {True: 0, False: 0}
    for seed in range(8):
        rng = np.random.default_rng(300 + seed)
        for n in (300, 1000):
            y = stats.johnsonsu.rvs(0.0, 4.0, loc=0.0, scale=4.0, size=n, random_state=rng)
            last = _fit(_frame(y)).row(-1, named=True)
            reason = last["withheld_reason_y"]
            if reason not in (None, "shape_unidentified"):
                continue
            lm = _lm(y[:-1])
            rejects = lm > LM_95
            assert (reason is None) == rejects, (seed, n, reason, lm)
            seen[rejects] += 1
    assert seen[True] > 0 and seen[False] > 0, seen


def test_a_regime_change_under_decay_is_never_reported_beyond_three_times_the_bound() -> None:
    """Four times the scale and three further on from row 3,000, under a
    half-life of 500: the fit reports before the change, and every fit it
    reports after it, checked every 50 rows, is within three times the bound
    of scipy's maximum of the decayed likelihood (a fit that moves to the
    new regime within its noise reports, one that does not is withheld)."""
    rng = np.random.default_rng(11)
    before = stats.johnsonsu.rvs(0.5, 1.5, loc=1.0, scale=2.0, size=3000, random_state=rng)
    after = stats.johnsonsu.rvs(0.5, 1.5, loc=4.0, scale=8.0, size=1000, random_state=rng)
    y = np.concatenate([before, after])
    out = _fit(_frame(y), half_life=500.0)
    assert out["withheld_reason_y"][2999] is None, out["withheld_reason_y"][2999]
    for n in range(3000, 3200, 50):
        last = out.row(n, named=True)
        if last["withheld_reason_y"] is not None:
            continue
        om = 0.5 ** ((n - 1 - np.arange(n)) / 500.0)
        gain = _gain(y[:n], om, last)
        bound = CHI2_95_4 * float(np.sum(om**2) / np.sum(om))
        assert gain < 3.0 * bound, (n, gain, bound)


def test_a_normal_stream_reports_the_normals_fit_and_never_runs_along_the_ridge() -> None:
    """Normal draws (not a quantile grid): while the score test does not
    reject the normal, the row reports the normal's own fit, the mean and
    standard deviation of the rows before it; and wherever the family's
    shape reports, its fit is not far below the normal's likelihood (it once
    ran along the ridge to the normal for good, hundreds of nats under it).
    """
    for seed in (101, 103):
        rng = np.random.default_rng(seed)
        y = rng.standard_normal(20_000)
        out = _fit(_frame(y))
        unid = out.with_row_index("i").filter(pl.col("withheld_reason_y") == "shape_unidentified")
        assert unid.height > 10_000, unid.height
        for r in unid[::997].iter_rows(named=True):
            i = r["i"]
            assert r["loc_y"] == pytest.approx(float(np.mean(y[:i])), rel=1e-9, abs=1e-12)
            assert r["scale_y"] == pytest.approx(float(np.std(y[:i])), rel=1e-9)
        for n in (5_000, 10_000, 19_999):
            last = out.row(n, named=True)
            if last["withheld_reason_y"] is not None:
                continue
            ll_normal = float(np.sum(stats.norm.logpdf(y[:n], np.mean(y[:n]), np.std(y[:n]))))
            ll_fit = float(
                np.sum(
                    stats.johnsonsu.logpdf(
                        y[:n],
                        last["gamma_y"],
                        last["delta_y"],
                        loc=last["loc_y"],
                        scale=last["scale_y"],
                    )
                )
            )
            assert ll_fit > ll_normal - 10.0, (seed, n, ll_fit, ll_normal)
