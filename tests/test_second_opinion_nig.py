"""`dist_fit(family="nig")` against scipy: the bank's fit against the maximum
of the weighted log likelihood of the same rows, its reported slots against
`scipy.stats.norminvgauss` at that fit, and its shape rule against the score
test of the normal on scipy's skewness and kurtosis.

scipy has no weighted fit (`norminvgauss.fit` takes no weights), so the
reference is the definition written by hand and computed by the library: the
objective `Σ ω_i log f(y_i)`, each `log f` scipy's `norminvgauss.logpdf`,
maximized by `scipy.optimize.minimize` (Nelder-Mead) over `(loc, ln scale,
b, ln ζ)`, `ζ = √(a² - b²)`, from the bank's fit. The bank's fit is
recursive, not the exact maximum; the guard reports it only while it is
within sampling noise of it: twice the log likelihood a step to the maximum
gains, against `χ²₄(0.95) Σω²/W` (9.49 at unit weights).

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
        family="nig",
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


def _args(last: dict) -> tuple[float, float, float, float]:
    return (last["a_y"], last["b_y"], last["loc_y"], last["scale_y"])


def _gain(y: np.ndarray, om: np.ndarray, last: dict) -> float:
    """Twice the weighted log likelihood scipy's maximum gains over the fit."""
    a, b, loc, scale = _args(last)
    at_fit = float(np.sum(om * stats.norminvgauss.logpdf(y, a, b, loc=loc, scale=scale)))

    def neg(p: np.ndarray) -> float:
        zeta = math.exp(p[3])
        aa = math.hypot(zeta, p[2])
        lp = stats.norminvgauss.logpdf(y, aa, p[2], loc=p[0], scale=math.exp(p[1]))
        return -float(np.sum(om * lp))

    x0 = [loc, math.log(scale), b, 0.5 * math.log(a * a - b * b)]
    res = optimize.minimize(
        neg, x0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 40000}
    )
    return 2.0 * (-res.fun - at_fit)


@pytest.mark.parametrize(("a", "b"), [(1.5, 0.5), (0.8, -0.3), (5.0, 2.0)])
def test_a_reported_fit_is_within_the_bound_of_scipys_maximum(a: float, b: float) -> None:
    rng = np.random.default_rng(7)
    y = stats.norminvgauss.rvs(a, b, loc=1.0, scale=2.0, size=4000, random_state=rng)
    last = _fit(_frame(y)).row(-1, named=True)
    assert last["withheld_reason_y"] is None, last["withheld_reason_y"]
    gain = _gain(y[:-1], np.ones(len(y) - 1), last)
    assert gain < 0.3 * CHI2_95_4, f"gain {gain:.3f}"
    assert abs(last["a_y"] / a - 1) < 0.35 and abs(last["b_y"] - b) < 0.35 * a


def test_over_seeds_a_reported_fit_is_never_beyond_three_times_the_bound() -> None:
    reported = 0
    for seed in range(6):
        rng = np.random.default_rng(100 + seed)
        for a, b in [(1.5, 0.5), (5.0, -2.0)]:
            y = stats.norminvgauss.rvs(a, b, loc=1.0, scale=2.0, size=2000, random_state=rng)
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
    y = stats.norminvgauss.rvs(1.2, 0.4, loc=0.5, scale=1.5, size=n, random_state=rng)
    last = _fit(_frame(y, t, w), half_life=1500.0, weight="w").row(-1, named=True)
    assert last["withheld_reason_y"] is None, last["withheld_reason_y"]
    om = w[:-1] * 0.5 ** ((t[-2] - t[:-1]) / 1500.0)
    kish = float(np.sum(om**2) / np.sum(om))
    gain = _gain(y[:-1], om, last)
    assert gain < 0.3 * CHI2_95_4 * kish, f"gain {gain:.3f}, bound {CHI2_95_4 * kish:.3f}"


def test_the_slots_are_scipys_at_the_fit() -> None:
    rng = np.random.default_rng(5)
    y = stats.norminvgauss.rvs(1.5, 0.5, loc=1.0, scale=2.0, size=3000, random_state=rng)
    out = _fit(_frame(y))
    rows = out.filter(pl.col("withheld_reason_y").is_null()).tail(20)
    assert rows.height == 20
    for r in rows.iter_rows(named=True):
        a, b, loc, scale = _args(r)
        d = stats.norminvgauss(a, b, loc=loc, scale=scale)
        for p in (0.05, 0.5, 0.95):
            assert r[f"q{p}_y"] == pytest.approx(d.ppf(p), rel=1e-7, abs=1e-7)
        q = d.ppf(0.05)
        es = (
            integrate.quad(lambda x, d=d: x * d.pdf(x), -np.inf, q, epsabs=1e-12, epsrel=1e-11)[0]
            / 0.05
        )
        assert r["es0.05_y"] == pytest.approx(es, rel=1e-7)
    last = out.row(-1, named=True)
    a, b, loc, scale = _args(last)
    assert last["pit_y"] == pytest.approx(
        stats.norminvgauss.cdf(y[-1], a, b, loc=loc, scale=scale), rel=1e-8
    )
    assert last["log_score_y"] == pytest.approx(
        stats.norminvgauss.logpdf(y[-1], a, b, loc=loc, scale=scale), rel=1e-10
    )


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
            y = stats.norminvgauss.rvs(10.0, 0.0, loc=0.0, scale=4.0, size=n, random_state=rng)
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
    before = stats.norminvgauss.rvs(1.5, 0.5, loc=1.0, scale=2.0, size=3000, random_state=rng)
    after = stats.norminvgauss.rvs(1.5, 0.5, loc=4.0, scale=8.0, size=1000, random_state=rng)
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
            ll_fit = float(np.sum(stats.norminvgauss.logpdf(y[:n], *_args(last))))
            assert ll_fit > ll_normal - 10.0, (seed, n, ll_fit, ll_normal)


def test_deep_levels_are_scipys_ordered_and_shortfalls_below_them() -> None:
    """Quantiles at levels from 1e-17 to 1e-6 and shortfalls from 1e-12 to
    1e-6 on fits of 1,500 rows of five shapes, two seeds each. Carried from
    the median, the tail held a few 1e-16 of rounding, and below 1e-9 the
    quantiles repeated, reversed or ran to -3e173, with each shortfall
    above its quantile and no reason given. Each reported quantile is now
    ``scipy.stats.norminvgauss.ppf`` at the fit, within scipy's own
    precision there (its ``ppf`` is a root search on a quadrature, measured
    within 3e-8 of 30-digit mpmath at these shapes and 1e-5 at a = 0.8,
    b = -0.6), the levels increase, and each shortfall lies below its
    quantile."""
    levels = [1e-17, 1e-14, 1e-12, 1e-9, 1e-6]
    es_levels = [1e-12, 1e-9, 1e-6]
    reported = 0
    for a, b in [(2.0, 0.0), (3.0, 0.5), (5.0, -1.0), (8.0, 2.0), (1.0, 0.3)]:
        for seed in range(2):
            rng = np.random.default_rng(seed)
            y = stats.norminvgauss.rvs(a, b, size=1500, random_state=rng)
            spec = rp.spec.dist_fit(
                "m",
                targets=["y"],
                family="nig",
                quantiles=levels,
                es_levels=es_levels,
                half_life=float("inf"),
            )
            last = (
                rp.ModelBank([spec])
                .fit_predict(pl.DataFrame({"y": y}))
                .unnest("m")
                .row(-1, named=True)
            )
            if last["withheld_reason_y"] is not None:
                continue
            reported += 1
            fa, fb, loc, scale = _args(last)
            q = [last[k] for k in last if k.startswith("q")]
            es = [last[k] for k in last if k.startswith("es")]
            assert all(lo < hi for lo, hi in zip(q, q[1:], strict=False)), q
            for p, got in zip(levels, q, strict=True):
                want = stats.norminvgauss.ppf(p, fa, fb, loc=loc, scale=scale)
                assert got == pytest.approx(want, rel=2e-5), (a, b, seed, p)
            for p, got in zip(es_levels, es, strict=True):
                assert got < q[levels.index(p)], (a, b, seed, p)
    assert reported >= 6, reported
