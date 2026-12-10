"""`dist_fit` against statsmodels: the bank's `loc` and `scale` against
`DescrStatsW`'s weighted mean and standard deviation of the same rows.

The fit a row reports is read before the row is learned, from every earlier
row `i` at the weight `w_i 0.5 ** ((t_last - t_i) / half_life)`: its own
weight times the decay over the clock since it, measured to the last learned
row (a factor common to every row, which the weighted mean and variance do
not see). `DescrStatsW(ddof=0)` computes the normal's weighted
maximum-likelihood fit from those weights directly, two-pass, with none of
the bank's recursion: the mean, and the root of the weighted mean square
about it. The clock has irregular gaps and the rows unequal weights, so a
recursion that decayed per row rather than per clock unit, or dropped a
weight, would be off by far more than the tolerance.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import integrate, optimize, stats
from statsmodels.stats.weightstats import DescrStatsW

from rheon import polars as rp

TIER = "essential"

HALF_LIFE = 40.0

#: The largest relative gap of `loc` and of `scale` from statsmodels', over
#: every row of every case below (relative to the larger of the value and 1).
#: Measured at 6.8e-16 (`loc`) and 7.5e-16 (`scale`) on Linux x86-64, a few
#: roundings; held at 1e-14, the measurement rounded up by about a factor
#: of 13, room for the decay factor's last bits from another OS's libm.
RTOL = 1e-14


def _stream(seed: int, level: float, n: int = 1500) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1.0, n)
    gaps[rng.random(n) < 0.05] *= 20.0  # a few long gaps on the clock
    return pl.DataFrame(
        {
            "t": np.cumsum(gaps),
            "w": rng.uniform(0.2, 3.0, n),
            "y": level + 2.0 * rng.standard_normal(n),
        }
    )


def _fit(df: pl.DataFrame) -> pl.DataFrame:
    spec = {
        "name": "d",
        "model": {"type": "dist_fit", "quantiles": [0.05], "es_levels": [0.05]},
        "targets": ["y"],
        "features": [],
        "half_life": HALF_LIFE,
        "clock": "t",
        "gap_cap": 1e6,  # past every gap: each decays in full
        "weight": "w",
    }
    return rp.ModelBank([spec]).fit_predict(df).unnest("d")


@pytest.mark.parametrize(("seed", "level"), [(0, 0.0), (1, 5.0), (2, -1000.0)])
def test_loc_and_scale_are_statsmodels_weighted_fit(seed: int, level: float) -> None:
    df = _stream(seed, level)
    out = _fit(df)
    t, w, y = (df[c].to_numpy() for c in ("t", "w", "y"))
    loc, scale = out["loc_y"].to_numpy(), out["scale_y"].to_numpy()
    worst = [0.0, 0.0]
    for n in range(2, len(df)):
        ow = w[:n] * 0.5 ** ((t[n - 1] - t[:n]) / HALF_LIFE)
        ref = DescrStatsW(y[:n], weights=ow, ddof=0)
        for k, (got, want) in enumerate(((loc[n], ref.mean), (scale[n], ref.std))):
            gap = abs(got - want) / max(abs(want), 1.0)
            worst[k] = max(worst[k], gap)
    assert worst[0] <= RTOL, f"loc off statsmodels by {worst[0]:.3g} relative"
    assert worst[1] <= RTOL, f"scale off statsmodels by {worst[1]:.3g} relative"


def test_the_first_two_rows_say_why_they_report_nothing() -> None:
    out = _fit(_stream(3, 1.0))
    reasons = out["withheld_reason_y"].cast(pl.String).to_list()
    assert reasons[:3] == ["no_weight", "degenerate_variance", None]
    assert out["loc_y"][:2].is_null().all() or out["loc_y"][:2].is_nan().all()
    assert out["scale_y"][2] > 0.0


def _numerical_lower_es(dist: stats.rv_frozen, alpha: float, lb: float) -> float:
    q = float(dist.ppf(alpha))
    val, _ = integrate.quad(lambda x: x * dist.pdf(x), lb, q, epsabs=1e-11, epsrel=1e-11)
    return val / alpha


@pytest.mark.parametrize(("floc", "s_true", "scale_true"), [(None, 0.65, 2.2), (-2.5, 1.1, 1.5)])
def test_lognormal_matches_scipy_mle_quantiles_es_and_scores(
    floc: float | None, s_true: float, scale_true: float
) -> None:
    f = 0.0 if floc is None else floc
    rng = np.random.default_rng(101)
    y = stats.lognorm.rvs(s_true, loc=f, scale=scale_true, size=1500, random_state=rng)
    probe = f + scale_true * 0.8
    df = pl.DataFrame({"y": np.append(y, probe)})
    spec = rp.spec.dist_fit(
        "d",
        targets=["y"],
        family="lognormal",
        floc=floc,
        quantiles=[0.01, 0.5, 0.95],
        es_levels=[0.01, 0.05],
        half_life=float("inf"),
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("d")
    last = out.row(-1, named=True)
    # Exact undecayed MLE against scipy.stats.lognorm.fit(y, floc=f)
    s_ref, loc_ref, scale_ref = stats.lognorm.fit(y, floc=f)
    assert last["loc_y"] == pytest.approx(loc_ref, rel=0.0, abs=0.0)
    assert last["scale_y"] == pytest.approx(scale_ref, rel=1e-12)
    assert last["s_y"] == pytest.approx(s_ref, rel=1e-12)
    dist = stats.lognorm(s_ref, loc=loc_ref, scale=scale_ref)
    for p in (0.01, 0.5, 0.95):
        assert last[f"q{p}_y"] == pytest.approx(float(dist.ppf(p)), rel=1e-11)
    for a in (0.01, 0.05):
        want_es = _numerical_lower_es(dist, a, f)
        assert last[f"es{a}_y"] == pytest.approx(want_es, rel=1e-9)
    assert last["pit_y"] == pytest.approx(float(dist.cdf(probe)), rel=1e-12)
    assert last["log_score_y"] == pytest.approx(float(dist.logpdf(probe)), rel=1e-12)


@pytest.mark.parametrize(
    ("a_true", "scale_true", "floc"),
    [(0.45, 2.0, None), (1.0, 3.0, 1.25), (6.0, 0.5, -2.0)],
)
def test_gamma_matches_scipy_mle_quantiles_es_and_scores(
    a_true: float, scale_true: float, floc: float | None
) -> None:
    f = 0.0 if floc is None else floc
    rng = np.random.default_rng(103)
    y = stats.gamma.rvs(a_true, loc=f, scale=scale_true, size=1500, random_state=rng)
    probe = f + a_true * scale_true * 0.7
    df = pl.DataFrame({"y": np.append(y, probe)})
    spec = rp.spec.dist_fit(
        "d",
        targets=["y"],
        family="gamma",
        floc=floc,
        quantiles=[0.05, 0.5, 0.95],
        es_levels=[0.05],
        half_life=float("inf"),
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("d")
    last = out.row(-1, named=True)
    a_ref, loc_ref, scale_ref = stats.gamma.fit(y, floc=f)
    assert last["loc_y"] == pytest.approx(loc_ref, rel=0.0, abs=0.0)
    assert last["a_y"] == pytest.approx(a_ref, rel=1e-7)
    assert last["scale_y"] == pytest.approx(scale_ref, rel=1e-7)
    dist = stats.gamma(last["a_y"], loc=last["loc_y"], scale=last["scale_y"])
    for p in (0.05, 0.5, 0.95):
        assert last[f"q{p}_y"] == pytest.approx(float(dist.ppf(p)), rel=1e-9)
    want_es = _numerical_lower_es(dist, 0.05, f)
    assert last["es0.05_y"] == pytest.approx(want_es, rel=1e-8)
    assert last["pit_y"] == pytest.approx(float(dist.cdf(probe)), rel=1e-11)
    assert last["log_score_y"] == pytest.approx(float(dist.logpdf(probe)), rel=1e-11)


@pytest.mark.parametrize(("c_true", "scale_true", "floc"), [(0.75, 2.5, None), (2.2, 4.0, -1.5)])
def test_weibull_matches_scipy_mle_quantiles_es_and_scores(
    c_true: float, scale_true: float, floc: float | None
) -> None:
    f = 0.0 if floc is None else floc
    rng = np.random.default_rng(107)
    y = stats.weibull_min.rvs(c_true, loc=f, scale=scale_true, size=2500, random_state=rng)
    probe = f + scale_true * 0.6
    df = pl.DataFrame({"y": np.append(y, probe)})
    spec = rp.spec.dist_fit(
        "d",
        targets=["y"],
        family="weibull",
        floc=floc,
        quantiles=[0.05, 0.5, 0.95],
        es_levels=[0.05],
        half_life=float("inf"),
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("d")
    last = out.row(-1, named=True)
    assert last["withheld_reason_y"] is None
    c_ref, loc_ref, scale_ref = stats.weibull_min.fit(y, floc=f)
    assert last["loc_y"] == pytest.approx(loc_ref, rel=0.0, abs=0.0)
    assert last["c_y"] == pytest.approx(c_ref, rel=0.015)
    assert last["scale_y"] == pytest.approx(scale_ref, rel=0.015)
    # Online log-likelihood within sampling noise of batch scipy MLE.
    ll_got = float(stats.weibull_min.logpdf(y, last["c_y"], loc=f, scale=last["scale_y"]).sum())
    ll_ref = float(stats.weibull_min.logpdf(y, c_ref, loc=f, scale=scale_ref).sum())
    assert ll_ref - ll_got < 0.5
    dist = stats.weibull_min(last["c_y"], loc=f, scale=last["scale_y"])
    for p in (0.05, 0.5, 0.95):
        assert last[f"q{p}_y"] == pytest.approx(float(dist.ppf(p)), rel=1e-11)
    want_es = _numerical_lower_es(dist, 0.05, f)
    assert last["es0.05_y"] == pytest.approx(want_es, rel=1e-8)
    assert last["pit_y"] == pytest.approx(float(dist.cdf(probe)), rel=1e-12)
    assert last["log_score_y"] == pytest.approx(float(dist.logpdf(probe)), rel=1e-12)


def _interval_ll(dist: stats.rv_frozen, y: np.ndarray, h: float, floc: float | None) -> float:
    lo = y - 0.5 * h
    hi = y + 0.5 * h
    if floc is not None:
        lo = np.maximum(lo, floc)
    # Use survival difference in the right tail to avoid cancellation.
    fa, fb = dist.cdf(lo), dist.cdf(hi)
    sa, sb = dist.sf(lo), dist.sf(hi)
    p = np.where(fa > 0.5, sa - sb, fb - fa)
    if np.any(p <= 0.0):
        return -np.inf
    return float(np.log(p).sum())


@pytest.mark.parametrize(
    ("family", "h", "floc", "draw_fn", "build_dist", "theta0"),
    [
        (
            "normal",
            1.0,
            None,
            lambda rng, n: np.round((3.0 + 1.5 * rng.standard_normal(n)) / 1.0) * 1.0,
            lambda th: stats.norm(loc=th[0], scale=np.exp(th[1])),
            np.array([3.0, np.log(1.5)]),
        ),
        (
            "t",
            2.0,
            None,
            lambda rng, n: (
                np.round((0.5 + 1.5 * stats.t.rvs(4.0, size=n, random_state=rng)) / 2.0) * 2.0
            ),
            lambda th: stats.t(df=1.0 / th[2], loc=th[0], scale=np.exp(th[1])),
            np.array([0.5, np.log(1.5), 0.25]),
        ),
        (
            "lognormal",
            0.5,
            0.0,
            lambda rng, n: np.maximum(
                0.0,
                np.round(stats.lognorm.rvs(0.8, scale=np.exp(0.2), size=n, random_state=rng) / 0.5)
                * 0.5,
            ),
            lambda th: stats.lognorm(s=np.exp(th[1]), loc=0.0, scale=np.exp(th[0])),
            np.array([0.2, np.log(0.8)]),
        ),
        (
            "gamma",
            0.5,
            1.0,
            lambda rng, n: (
                1.0
                + np.maximum(
                    0.0,
                    np.round(stats.gamma.rvs(1.4, scale=1.2, size=n, random_state=rng) / 0.5) * 0.5,
                )
            ),
            lambda th: stats.gamma(a=np.exp(th[1]), loc=1.0, scale=np.exp(th[0])),
            np.array([np.log(1.2), np.log(1.4)]),
        ),
        (
            "weibull",
            0.5,
            0.0,
            lambda rng, n: np.maximum(
                0.0,
                np.round(stats.weibull_min.rvs(1.3, scale=1.8, size=n, random_state=rng) / 0.5)
                * 0.5,
            ),
            lambda th: stats.weibull_min(c=np.exp(th[1]), loc=0.0, scale=np.exp(th[0])),
            np.array([np.log(1.8), np.log(1.3)]),
        ),
    ],
)
def test_resolution_matches_scipy_interval_mle_mid_pit_and_log_prob(
    family: str,
    h: float,
    floc: float | None,
    draw_fn: object,
    build_dist: object,
    theta0: np.ndarray,
) -> None:
    rng = np.random.default_rng(211)
    y = draw_fn(rng, 2500)  # type: ignore[operator]
    if floc is not None:
        assert int((y == floc).sum()) > 30, f"{family}: test sample needs boundary zeros at floc"
    probe_vals = [floc, (floc or 0.0) + 2.0 * h] if floc is not None else [0.0, 2.0 * h]
    df = pl.DataFrame({"y": np.concatenate([y, probe_vals])})
    spec = rp.spec.dist_fit(
        "d",
        targets=["y"],
        family=family,  # type: ignore[arg-type]
        floc=floc if floc not in (None, 0.0) else None,
        resolution=h,
        quantiles=[0.05, 0.5, 0.95],
        es_levels=[0.05],
        half_life=float("inf"),
    )
    out = rp.ModelBank([spec]).fit_predict(df).unnest("d")
    # Evaluate on the first probe row (fit from `y` alone, before probe is learned).
    row_probe = out.row(len(y), named=True)
    assert row_probe["withheld_reason_y"] is None, family

    # Exact batch interval MLE via scipy.optimize on scipy CDF differences.
    bounds = (
        [(None, None), (None, None), (1e-4, 1.0)] if family == "t" else [(None, None), (None, None)]
    )
    res = optimize.minimize(
        lambda th: -_interval_ll(build_dist(th), y, h, floc),  # type: ignore[operator]
        theta0,
        method="L-BFGS-B",
        bounds=bounds,
    )
    assert res.success, f"{family}: scipy interval MLE failed: {res.message}"

    if family == "normal":
        got_dist = stats.norm(loc=row_probe["loc_y"], scale=row_probe["scale_y"])
    elif family == "t":
        got_dist = stats.t(df=row_probe["df_y"], loc=row_probe["loc_y"], scale=row_probe["scale_y"])
    elif family == "lognormal":
        got_dist = stats.lognorm(
            s=row_probe["s_y"], loc=row_probe["loc_y"], scale=row_probe["scale_y"]
        )
    elif family == "gamma":
        got_dist = stats.gamma(
            a=row_probe["a_y"], loc=row_probe["loc_y"], scale=row_probe["scale_y"]
        )
    else:
        got_dist = stats.weibull_min(
            c=row_probe["c_y"], loc=row_probe["loc_y"], scale=row_probe["scale_y"]
        )

    ll_got = _interval_ll(got_dist, y, h, floc)
    ll_ref = -float(res.fun)
    assert ll_ref - ll_got < 1.5, f"{family}: ll gap {ll_ref - ll_got:.4f}"

    # Verify mid-PIT, interval log_score, and latent continuous quantiles/ES on probe row.
    yp = probe_vals[0]
    lo = max(yp - 0.5 * h, floc) if floc is not None else yp - 0.5 * h
    hi = yp + 0.5 * h
    fa, fb = float(got_dist.cdf(lo)), float(got_dist.cdf(hi))
    want_pit = 0.5 * (fa + fb)
    want_ll = float(np.log(fb - fa))
    assert row_probe["pit_y"] == pytest.approx(want_pit, rel=1e-10, abs=1e-12)
    assert row_probe["log_score_y"] == pytest.approx(want_ll, rel=1e-10, abs=1e-10)
    for p in (0.05, 0.5, 0.95):
        assert row_probe[f"q{p}_y"] == pytest.approx(float(got_dist.ppf(p)), rel=1e-9)
    lb = floc if floc is not None else -np.inf
    want_es = _numerical_lower_es(got_dist, 0.05, lb)
    assert row_probe["es0.05_y"] == pytest.approx(want_es, rel=1e-7)
