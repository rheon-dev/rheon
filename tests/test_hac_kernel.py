"""The window every long-run variance reads under a declared horizon
(``hac_kernel``), and the clock its pairs are weighed on.

A target that looks ``h`` rows ahead makes its residuals overlap at lags
below ``h`` and not from ``h`` on. Bartlett's triangle at twice the horizon
reads that overlap's part about 1/6 short however long the stream; the
truncated window, every lag inside the horizon at 1 and none past it, reads
it whole. It can fail to be positive, so Bartlett's is kept beside it as a
floor: a coefficient's variance is the larger of the two. Lags or a span
the spec writes declare no overlap, and stay Bartlett's.

A capped gap or a session change is a statement about the models' memory,
not about the labels: two residuals across a weekend share the shocks they
shared before it. So no long-run variance is emptied there, and on the clock
the pairs are weighed by the time that passed. At infinite memories, where
a capped gap moves no decay, every long-run variance is then the same
whatever ``gap_cap`` says.

Oracles: statsmodels' ``S_hac_simple`` at its uniform weights (Hansen and
Hodrick's window) and at Newey and West's, over the bank's out-of-sample
scores.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "mixed"


def _run(df: pl.DataFrame, spec) -> pl.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", rp.ReadinessWarning)
        return rp.ModelBank([spec]).fit_predict(df).unnest("m")


def _weekdays(n: int, h: int, seed: int, phi: float = 0.9) -> pl.DataFrame:
    """A weekday clock stamped in days, a persistent feature, and a target
    that sums the next ``h`` rows' shocks: residuals that overlap by
    construction, across every weekend."""
    rng = np.random.default_rng(seed)
    days = np.arange(2 * n)
    t = days[(days % 7) < 5][:n].astype(float)
    x = np.zeros(n + 200)
    e = rng.standard_normal(n + 200)
    for i in range(1, n + 200):
        x[i] = phi * x[i - 1] + np.sqrt(1 - phi**2) * e[i]
    u = rng.standard_normal(n + h)
    fwd = np.convolve(u, np.ones(h), "valid")[1 : n + 1] / np.sqrt(h)
    x = x[200:]
    return pl.DataFrame({"t": t, "x0": x, "y": 0.5 + x + fwd})


def _sandwich(out: pl.DataFrame, df: pl.DataFrame, r: int, meats) -> np.ndarray:
    """Each coefficient's variance at row ``r``, run once with unit weights:
    the bread every learned row's, the meat each of ``meats`` over the
    scored rows' scores, read over the scored rows' share, and the larger
    of the readings."""
    import statsmodels.api as sm

    resid = out["resid_y"].to_numpy()[: r + 1]
    X = sm.add_constant(df.select("x0").to_numpy())[: r + 1]
    keep = np.isfinite(resid)
    bi = np.linalg.inv(X.T @ X)
    scores = X[keep] * resid[keep][:, None]
    share = (r + 1) / keep.sum()
    return np.max([np.diag(bi @ m(scores) @ bi) * share for m in meats], axis=0)


def _uniform(lags: int):
    from statsmodels.stats.sandwich_covariance import S_hac_simple, weights_uniform

    return lambda s: S_hac_simple(s, nlags=lags, weights_func=weights_uniform)


def _bartlett(lags: int):
    from statsmodels.stats.sandwich_covariance import S_hac_simple

    return lambda s: S_hac_simple(s, nlags=lags)


_ROWS = dict(
    targets=["y"],
    features=["x0"],
    half_life=float("inf"),
    ridge=1e-12,
    clock="t",
    gap_cap=1.5,
    emit_robust_se=True,
    coef_every=0,
)


def test_under_a_horizon_of_rows_se_coef_hac_is_the_larger_of_the_truncated_and_bartlett():
    """``horizon_rows = 5``: each coefficient's variance is the larger of
    Hansen and Hodrick's at 4 lags (the lags inside the horizon at 1) and
    Newey and West's at 10, over every scored row, the weekends' capped gaps
    cutting nothing."""
    h = 5
    df = _weekdays(900, h, 7)
    out = _run(df, rp.spec.ewridge("m", horizon_rows=h, **_ROWS))
    for r in (400, 650, 899):
        want = np.sqrt(_sandwich(out, df, r, [_uniform(h - 1), _bartlett(2 * h)]))
        np.testing.assert_allclose(out["se_coef_hac"][r].to_numpy(), want, rtol=1e-8)
    # The floor is read: on this stream it holds for some rows, not all.
    trunc = np.sqrt(_sandwich(out, df, 899, [_uniform(h - 1)]))
    bart = np.sqrt(_sandwich(out, df, 899, [_bartlett(2 * h)]))
    assert not np.allclose(trunc, bart)


def test_hac_kernel_bartlett_is_newey_west_at_twice_the_horizon_as_written_lags_are():
    """``hac_kernel="bartlett"`` reads Newey and West's triangle at twice
    the horizon, and lags the spec writes are Bartlett's whatever the
    window: the two runs agree to the bit, and with statsmodels."""
    h = 5
    df = _weekdays(700, h, 8)
    bart = _run(df, rp.spec.ewridge("m", horizon_rows=h, hac_kernel="bartlett", **_ROWS))
    lags = _run(df, rp.spec.ewridge("m", robust_se_lags=2 * h, **_ROWS))
    assert bart["se_coef_hac"].equals(lags["se_coef_hac"])
    for r in (400, 699):
        want = np.sqrt(_sandwich(bart, df, r, [_bartlett(2 * h)]))
        np.testing.assert_allclose(bart["se_coef_hac"][r].to_numpy(), want, rtol=1e-8)


def test_on_the_clock_the_buckets_read_the_truncated_window_with_bartletts_floor():
    """On the clock ``se_coef_hac`` keeps the scores summed in 64 buckets of
    ``B / 64`` of elapsed time, ``B = 2 * horizon_span``: the truncated
    window is the buckets under ``B / 2`` apart at 1 (31 lags of buckets),
    Bartlett's Newey and West's at 63, and each coefficient takes the
    larger. The weekends' gaps, capped at 1.5 days, are 3 days of elapsed
    time here."""
    import statsmodels.api as sm

    h, m = 3.0, 64
    df = _weekdays(800, 3, 9)
    out = _run(df, rp.spec.ewridge("m", horizon_span=h, **_ROWS))
    resid = out["resid_y"].to_numpy()
    t = df["t"].to_numpy()
    X = sm.add_constant(df.select("x0").to_numpy())
    first = int(np.argmax(np.isfinite(resid)))
    bucket = np.floor((t - t[first]) * m / (2 * h)).astype(np.int64)
    for r in (500, 799):
        keep = np.isfinite(resid[: r + 1])
        scores = X[: r + 1][keep] * resid[: r + 1][keep][:, None]
        sums = np.zeros((bucket[r] + 1, 2))
        np.add.at(sums, bucket[: r + 1][keep], scores)
        bi = np.linalg.inv(X[: r + 1].T @ X[: r + 1])
        share = (r + 1) / keep.sum()
        var = np.max(
            [np.diag(bi @ w(sums) @ bi) * share for w in (_uniform(m // 2 - 1), _bartlett(m - 1))],
            axis=0,
        )
        np.testing.assert_allclose(out["se_coef_hac"][r].to_numpy(), np.sqrt(var), rtol=1e-10)


_LONG_RUN = [
    "se_coef_hac",
    "calibration_wald_y",
    "breusch_pagan_y",
    "ramsey_reset_y",
    "cusum_y",
    "cusum_sq_y",
]


@pytest.mark.parametrize("form", ["rows", "clock"])
def test_a_capped_gap_cuts_no_long_run_variance(form):
    """A weekday clock, a horizon of 5 rows (or 7 days on the clock), every
    memory infinite: with every weekend capped (``gap_cap = 1.5``) and with
    none (``gap_cap = 50``) the decay never moves, so every long-run
    variance, and each test read from one, is the same to the bit. Before,
    the capped gaps emptied the lags at every weekend and read the variance
    short."""
    df = _weekdays(900, 5, 11)
    horizon = {"horizon_rows": 5} if form == "rows" else {"horizon_span": 7.0}
    kw = dict(
        _ROWS,
        **horizon,
        emit_calibration=True,
        emit_specification=True,
        emit_breaks=True,
        calibration_half_life=float("inf"),
        specification_half_life=float("inf"),
        breaks_half_life=float("inf"),
        robust_se_half_life=float("inf"),
    )
    capped = _run(df, rp.spec.ewridge("m", **{**kw, "gap_cap": 1.5}))
    open_ = _run(df, rp.spec.ewridge("m", **{**kw, "gap_cap": 50.0}))
    for f in _LONG_RUN:
        assert capped[f].drop_nulls().len() > 300, f
        assert capped[f].equals(open_[f]), f


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"horizon_rows": 5, "emit_robust_se": True, "hac_kernel": "parzen"}, "hac_kernel must be"),
        ({"emit_robust_se": True, "hac_kernel": "truncated"}, "no horizon is read"),
        ({"horizon_rows": 5, "emit_tails": True, "hac_kernel": "bartlett"}, "no horizon is read"),
        (
            {
                "half_life": float("inf"),
                "horizon_rows": 5,
                "emit_robust_se": True,
                "robust_se_lags": 10,
                "hac_kernel": "truncated",
            },
            "robust_se_lags",
        ),
        (
            {
                "half_life": float("inf"),
                "horizon_rows": 5,
                "emit_robust_se": True,
                "robust_se_lags": 10,
                "hac_kernel": "bartlett",
            },
            "robust_se_lags",
        ),
        (
            {
                "half_life": float("inf"),
                "clock": "t",
                "gap_cap": 10.0,
                "horizon_span": 5.0,
                "emit_robust_se": True,
                "robust_se_span": 10.0,
                "hac_kernel": "truncated",
            },
            "robust_se_span",
        ),
    ],
)
def test_hac_kernel_is_refused_where_it_means_nothing(kw, match):
    with pytest.raises((ValueError, TypeError), match=match):
        rp.ModelBank([rp.spec.ewridge("m", targets=["y"], features=["x0"], **kw)])


def test_lrv04_explicit_lags_or_span_accepts_default_hac_kernel_and_other_horizon_readers():
    """LRV-04: default ``hac_kernel=None`` stays accepted when ``robust_se_lags``
    or ``robust_se_span`` overrides the sole HAC reader, and explicit
    ``hac_kernel`` stays accepted when another horizon reader (e.g.
    ``emit_calibration``) is active."""
    # Default hac_kernel=None beside explicit robust_se_lags / robust_se_span
    rp.ModelBank(
        [
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=float("inf"),
                horizon_rows=5,
                emit_robust_se=True,
                robust_se_lags=10,
            )
        ]
    )
    rp.ModelBank(
        [
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=float("inf"),
                clock="t",
                gap_cap=10.0,
                horizon_span=5.0,
                emit_robust_se=True,
                robust_se_span=10.0,
            )
        ]
    )
    # Explicit hac_kernel accepted when another reader still uses the horizon
    rp.ModelBank(
        [
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=float("inf"),
                horizon_rows=5,
                emit_robust_se=True,
                robust_se_lags=10,
                emit_calibration=True,
                hac_kernel="bartlett",
            )
        ]
    )


def test_lrv03_truncated_wald_never_exceeds_bartlett_under_short_memory():
    """LRV-03: ``breusch_pagan``, ``ramsey_reset`` and ``calibration_wald``
    take ``min(W_window, W_bartlett)`` under ``hac_kernel="truncated"``,
    preventing far-tail inflation when the window meat is barely positive
    definite by estimation noise (11-15 horizon lengths of memory), while
    still taking the smaller window statistic where window variance exceeds
    Bartlett's."""
    # Row-clock and elapsed-clock forms
    for horizon in ({"horizon_rows": 40}, {"horizon_span": 56.0}):
        df = _weekdays(1200, 40, 31)
        kw = dict(
            targets=["y"],
            features=["x0"],
            half_life=150.0,
            clock="t",
            gap_cap=1.5,
            emit_calibration=True,
            emit_specification=True,
            calibration_half_life=150.0,
            specification_half_life=150.0,
            **horizon,
        )
        trunc = _run(df, rp.spec.ewridge("m", hac_kernel="truncated", **kw))
        bart = _run(df, rp.spec.ewridge("m", hac_kernel="bartlett", **kw))
        for col in ("breusch_pagan_y", "ramsey_reset_y", "calibration_wald_y"):
            wt = trunc[col].to_numpy()
            wb = bart[col].to_numpy()
            both = np.isfinite(wt) & np.isfinite(wb)
            assert both.sum() > 200, (horizon, col, both.sum())
            assert np.all(wt[both] <= wb[both] + 1e-10 * np.maximum(1.0, wb[both])), (
                horizon,
                col,
                float(np.max(wt[both] - wb[both])),
            )

    # Long memory: truncated still genuinely takes the smaller window Wald
    df_long = _weekdays(1500, 10, 32)
    kw_long = dict(
        targets=["y"],
        features=["x0"],
        half_life=float("inf"),
        clock="t",
        gap_cap=1.5,
        horizon_rows=10,
        emit_calibration=True,
        emit_specification=True,
        calibration_half_life=float("inf"),
        specification_half_life=float("inf"),
    )
    trunc_l = _run(df_long, rp.spec.ewridge("m", hac_kernel="truncated", **kw_long))
    bart_l = _run(df_long, rp.spec.ewridge("m", hac_kernel="bartlett", **kw_long))
    for col in ("breusch_pagan_y", "ramsey_reset_y", "calibration_wald_y"):
        wt = trunc_l[col].to_numpy()
        wb = bart_l[col].to_numpy()
        both = np.isfinite(wt) & np.isfinite(wb)
        assert both.sum() > 200
        assert np.all(wt[both] <= wb[both] + 1e-10 * np.maximum(1.0, wb[both]))
        assert np.any(wt[both] < wb[both] * 0.98), (col, "truncated never improved on bartlett")


# --- the size: a 5% test at 5% ------------------------------------------------


def _rates(h: int, streams: int, n: int, kernel: str | None, cap: float, seed: int):
    """Over ``streams`` streams of ``n`` rows: the share of ``|t| > 1.96``
    for the slope at its true value 1, read through ``se_coef_hac``, and of
    each Wald test past chi2's 5% point."""
    from scipy import stats

    frames = [_weekdays(n, h, seed + s).with_columns(pl.lit(s).alias("g")) for s in range(streams)]
    df = pl.concat(frames)
    kw = dict(
        targets=["y"],
        features=["x0"],
        half_life=float("inf"),
        clock="t",
        gap_cap=cap,
        group="g",
        horizon_rows=h,
        emit_robust_se=True,
        emit_calibration=True,
        coef_every=0,
    )
    if kernel is not None:
        kw["hac_kernel"] = kernel
    out = _run(df, rp.spec.ewridge("m", **kw))
    last = out.group_by("g", maintain_order=True).last()
    slope = np.array([c[1] for c in last["coef"].to_list()])
    se = np.array([c[1] for c in last["se_coef_hac"].to_list()])
    wald = last["calibration_wald_y"].to_numpy()
    return {
        "slope": float(np.mean(np.abs((slope - 1.0) / se) > 1.96)),
        "calibration": float(np.mean(wald > stats.chi2.isf(0.05, 2))),
    }


@pytest.mark.extended(reason="size simulation over 800 streams a cell")
def test_the_truncated_window_holds_a_5pct_test_at_5pct_where_bartlett_does_not():
    """A target summing the next 10 rows' shocks against an AR(0.98)
    feature, 3,000 rows a stream: Bartlett's triangle at 20 lags reads the
    overlap short and over-rejects; the truncated window with Bartlett's
    floor holds the slope's test and the calibration's within Monte-Carlo
    error of 5%, below Bartlett's. Every weekend is capped, which cuts
    nothing."""
    h, streams, n = 10, 800, 3000
    trunc = _rates(h, streams, n, None, 1.5, 4000)
    bart = _rates(h, streams, n, "bartlett", 1.5, 4000)
    # Binomial noise at 800 streams: 0.8 points.
    for key in ("slope", "calibration"):
        assert trunc[key] <= bart[key] + 0.005, (key, trunc, bart)
        assert 0.025 <= trunc[key] <= 0.075, (key, trunc)


@pytest.mark.extended(reason="size simulation over 600 streams a cell")
def test_a_capped_weekend_leaves_the_size_where_an_open_one_does():
    """FABLE's case at a finite memory (``half_life = 150``): a horizon of
    21 rows on a weekday clock, every weekend capped against none. The
    slope's test rejected 28% capped against 13% open when the capped gaps
    emptied the lags; now the two are within Monte-Carlo error."""
    from scipy import stats  # noqa: F401  (the rates read chi2)

    h, streams, n = 21, 600, 2000
    rates = {}
    for cap in (1.5, 50.0):
        frames = [
            _weekdays(n, h, 1000 + s).with_columns(pl.lit(s).alias("g")) for s in range(streams)
        ]
        out = _run(
            pl.concat(frames),
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x0"],
                half_life=150.0,
                clock="t",
                gap_cap=cap,
                group="g",
                horizon_rows=h,
                emit_robust_se=True,
                coef_every=0,
            ),
        )
        last = out.group_by("g", maintain_order=True).last()
        slope = np.array([c[1] for c in last["coef"].to_list()])
        se = np.array([c[1] for c in last["se_coef_hac"].to_list()])
        rates[cap] = float(np.mean(np.abs((slope - 1.0) / se) > 1.96))
    # Binomial noise of a difference at 600 streams a side: about 2 points.
    assert abs(rates[1.5] - rates[50.0]) < 0.04, rates
