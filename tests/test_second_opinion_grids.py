"""Seed grids beside five single-seed second opinions (task 280, phase 3).

Each test here is the twin of a test in the essentials that compares this
library with a third-party oracle on one seed, against a bound with room in
it: a change could move the error most of the way to its bound without a
test failing. The twin runs the same design over 50 seeds against the same
oracle and records each seed's error in the oracle ledger
(``tests/ledger.py``), which holds it as measured and only lets it tighten.
The single-seed tests stay where they are, the cheap check in the gate.

- ``marglag_acf``: ``marginal``'s lag correlations against statsmodels'
  ``acf``, the truncated and Bartlett serial factors' pairs and a window's
  rows (three tests of ``tests/test_second_opinion.py``, 0.02), and the
  window's against its definition written out;
- ``marglag_ccf``: ``marginal``'s cross-lag correlations against
  statsmodels' ``ccf``, both orientations, on a target that follows its
  feature;
- ``kalman_share_p_se``: ``share_p``'s ``se_coef`` against each target's
  own filterpy ``KalmanFilter`` (a ratio within 0.05 and 0.15 of 1);
- ``ewridge_robust_se``: ``ewridge``'s HC0 and HAC run once against
  statsmodels' ``OLS`` (``tests/test_second_opinion_diagnostics.py``, a
  ratio in (1, 1.03));
- ``ewridge_gram_huber``: Huber's algorithm H on the bank's Gram against
  statsmodels' ``RLM`` (1e-6, measured 2.5e-7);
- ``rls_kalman_influence``: ``rls``'s and ``kalman``'s ``influence``
  against statsmodels' DFFITS (``tests/test_second_opinion_rls_errors.py``);
- ``realized_decay``: ``realized`` under a decay and unequal weights against
  the papers' weighted measures written out in numpy, each sum ``fsum``'s
  (``tests/test_realized.py``'s decay test, in ulps);
- ``dist_fit``: ``dist_fit`` (Student-t and NIG) against scipy's weighted
  log-likelihood maxima over 50 seeds (``tests/test_second_opinion_nig.py``);
- ``tdigest``: ``tdigest`` through the bank against the ``tdigest`` package
  and exact empirical ranks over 50 seeds (``tests/test_tdigest.py``);
- ``ddsketch``: ``ddsketch`` through the bank against the ``ddsketch``
  package and exact ``inverted_cdf`` quantiles over 50 seeds
  (``tests/test_ddsketch.py``);
- ``vector_ar``: ``vector_ar``'s IRF, orthogonalized IRF, standard errors
  and FEVD against statsmodels' ``VARResults`` over 50 seeds
  (``tests/test_second_opinion_vector_ar_irf.py``);
- ``random_cut_forest``: ``random_cut_forest``'s mean CoDisp against
  ``rrcf``'s batch-built trees over 50 seeds
  (``tests/test_random_cut_forest.py``).

Every grid is ``oracle_grid``: CI runs it on every push, no local run does,
and the gate holds this library's outputs on the first seeds' inputs by a
hash instead.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import ddsketch as ddsketch_pkg
import numpy as np
import polars as pl
import pytest
import rrcf
import statsmodels.api as sm
import statsmodels.tsa.stattools as stattools
import tdigest as tdigest_pkg
from filterpy.kalman import KalmanFilter
from scipy import optimize, stats
from statsmodels.stats.outliers_influence import OLSInfluence
from statsmodels.tsa.api import VAR

import ledger
import reference_realized as ref
from rheon import polars as rp

TIER = "oracle_grid"

pytestmark = pytest.mark.oracle_grid(reason="a grid of 50 seeds against a third-party oracle")

SEEDS = range(50)
#: The seeds whose outputs the gate's hash guard holds.
GUARD_SEEDS = range(3)


# --- marginal's lag correlations against statsmodels' acf ----------------------


def ar1(rng: np.random.Generator, phi: float, n: int) -> np.ndarray:
    """An AR(1) series with unit innovations, started at its first draw."""
    e = rng.normal(0.0, 1.0, n)
    out = np.empty(n)
    out[0] = e[0]
    for t in range(1, n):
        out[t] = phi * out[t - 1] + e[t]
    return out


def serial_pair(seed: int, phi_y: float) -> pl.DataFrame:
    """``x`` AR(1) at 0.8 and ``y`` at ``phi_y``, 5,000 rows: the design of
    ``TestAHopelessSerialFactorSaysSo`` and ``TestTheBartlettSerialFactor``."""
    rng = np.random.default_rng(seed)
    x = ar1(rng, 0.8, 5000)
    return pl.DataFrame({"x": x, "y": ar1(rng, phi_y, 5000)})


def windowed_series(seed: int) -> pl.DataFrame:
    """``TestAWindowedLagIsTheWindows``' design: ``x`` AR(1) at 0.2, then 0.8
    from row 4,500 of 5,000; ``y`` white noise; a row clock."""
    rng = np.random.default_rng(seed)
    n, change = 5000, 4500
    e = rng.normal(0.0, 1.0, n)
    x = np.empty(n)
    x[0] = e[0]
    for t in range(1, n):
        x[t] = (0.2 if t < change else 0.8) * x[t - 1] + e[t]
    y = rng.normal(0.0, 1.0, n)
    return pl.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y})


#: The three specs, by the name of the test each twins.
LAG_SPECS: dict[str, dict] = {
    "truncated": rp.spec.marginal(
        "m",
        targets=["y"],
        features=["x"],
        lags=[1],
        serial_rule="truncated",
        half_life=float("inf"),
    ),
    "bartlett": rp.spec.marginal(
        "m",
        targets=["y"],
        features=["x"],
        lags=[1, 2, 3, 4],
        serial_rule="bartlett",
        half_life=float("inf"),
    ),
    "windowed": rp.spec.marginal(
        "m",
        targets=["y"],
        features=["x"],
        lags=[1, 2, 3],
        half_life=float("inf"),
        clock="t",
        gap_cap=1.0,
        window_size=500.0,
        window_lags=True,
    ),
}


def lag_row(kind: str, frame: pl.DataFrame) -> dict:
    """``marginal()``'s row after one pass of ``frame`` under ``kind``."""
    bank = rp.ModelBank([LAG_SPECS[kind]])
    bank.fit_predict(frame)
    return bank.marginal("m").row(0, named=True)


ledger.guard(
    "marglag_acf",
    lambda: [
        [lag_row(k, serial_pair(s, p)) for k in ("truncated", "bartlett") for p in (0.8, -0.8)]
        + [lag_row("windowed", windowed_series(s))]
        for s in GUARD_SEEDS
    ],
    oracles=["statsmodels"],
)


@pytest.mark.parametrize("kind", ["truncated", "bartlett"])
@pytest.mark.parametrize("phi_y", [0.8, -0.8])
def test_lag_corr_is_acf_over_fifty_seeds(kind, phi_y):
    """Every lag's correlation of each series against ``acf`` of it, the
    largest per seed: within the 0.02 the single-seed tests hold."""
    errors: dict[str, list[float]] = {"xx": [], "yy": []}
    for seed in SEEDS:
        frame = serial_pair(seed, phi_y)
        row = lag_row(kind, frame)
        lags = len(row["lag_corr_xx"])
        for leg, col in (("xx", "x"), ("yy", "y")):
            want = stattools.acf(frame[col].to_numpy(), nlags=lags)[1:]
            errors[leg].append(float(np.max(np.abs(np.asarray(row[f"lag_corr_{leg}"]) - want))))
    tag = f"{kind}_phi_y_{phi_y:g}".replace(".", "_").replace("-", "minus_")
    for leg, values in errors.items():
        ledger.record("marglag_acf", f"{tag}_{leg}", values)
        print(f"{tag} {leg}: worst {max(values):.4f}")
        assert max(values) <= 0.02, (leg, max(values), int(np.argmax(values)))


def window_lag_corr(x: np.ndarray, window: int, lags: list[int]) -> np.ndarray:
    """The windowed lag correlation as the library defines it, by hand: over
    the window's last ``window`` rows, unit weights, each row's product with
    the row ``l`` back -- a row before the window included -- about the
    window's own mean, over the window's population variance."""
    inside = np.arange(len(x) - window, len(x))
    m = x[inside].mean()
    var = np.mean((x[inside] - m) ** 2)
    return np.array([np.mean((x[inside] - m) * (x[inside - lag] - m)) / var for lag in lags])


def test_windowed_lag_corr_is_its_definition_and_near_acf_over_fifty_seeds():
    """The windowed lags against their definition written out, to rounding,
    and against ``acf`` of the window's 500 rows, whose products stop at the
    window's edge where the library's take the rows before it as partners
    (``l`` of 500 products): measured 2026-10-26 over seeds 0-49, at most
    8.3e-14 from the definition and 0.0068 from ``acf``. Before the lag
    moments took an origin they were centred at the running mean as it
    stood, which carried the history's mean into the window: 0.165 from
    ``acf`` (seed 28, a lag-1 correlation of 1.016), 19 of 50 seeds past
    0.02."""
    own, against_acf = [], []
    for seed in SEEDS:
        frame = windowed_series(seed)
        x = frame["x"].to_numpy()
        got = np.asarray(lag_row("windowed", frame)["lag_corr_xx"])
        own.append(float(np.max(np.abs(got - window_lag_corr(x, 500, [1, 2, 3])))))
        inside = stattools.acf(x[-500:], nlags=3)[1:]
        against_acf.append(float(np.max(np.abs(got - inside))))
    ledger.record("marglag_acf", "windowed_xx_definition", own, floor=WINDOW_FLOOR)
    ledger.record("marglag_acf", "windowed_xx", against_acf)
    print(f"windowed: definition {max(own):.2g}, acf {max(against_acf):.4f}")
    assert max(own) <= 1e-12, (max(own), int(np.argmax(own)))
    assert max(against_acf) <= 0.01, (max(against_acf), int(np.argmax(against_acf)))


def cross_pair(seed: int) -> pl.DataFrame:
    """``x`` AR(1) at 0.8 and ``y = 0.6·x_{t−2} + u``, ``u`` AR(1) at 0.5,
    5,000 rows: a target that follows its feature two rows later, so the
    cross-correlations in both orientations are far from 0."""
    rng = np.random.default_rng(seed)
    x = ar1(rng, 0.8, 5002)
    y = 0.6 * x[:-2] + ar1(rng, 0.5, 5000)
    return pl.DataFrame({"x": x[2:], "y": y})


CROSS_SPEC = rp.spec.marginal(
    "m",
    targets=["y"],
    features=["x"],
    lags=[1, 2, 3, 4],
    cross_lags=[1, 2, 4],
    half_life=float("inf"),
)


def cross_row(frame: pl.DataFrame) -> dict:
    bank = rp.ModelBank([CROSS_SPEC])
    bank.fit_predict(frame)
    return bank.marginal("m").row(0, named=True)


ledger.guard(
    "marglag_ccf",
    lambda: [cross_row(cross_pair(s)) for s in GUARD_SEEDS],
    oracles=["statsmodels"],
)

#: ``cross_lags``' correlations against ``ccf``, the worst lag per seed.
#: Measured 2026-11-04 over seeds 0-49: at most 0.0020 (``xy``) and
#: 0.0040 (``yx``); the bound is twice the worse.
CCF_BOUND = 0.008


def test_cross_lag_corr_is_ccf_over_fifty_seeds():
    """``marginal(cross_lags=)`` (task 320, rank 14): ``lag_corr_xy[ℓ]``,
    the feature now against the target ``ℓ`` rows back, is statsmodels'
    ``ccf(x, y, adjusted=False)[ℓ]`` (``corr(x_{t+ℓ}, y_t)``), and
    ``lag_corr_yx[ℓ]`` is ``ccf(y, x)[ℓ]``, at the cross lags named. Not
    to rounding: ``ccf`` centres every product at the series' final means,
    where the running recursion centres each row's product at the means
    as they stood before it, the same gap ``acf`` leaves the autocorrelations
    above. A cross lag left out of ``cross_lags`` (3) is not reported."""
    errors: dict[str, list[float]] = {"xy": [], "yx": []}
    cross = [1, 2, 4]
    for seed in SEEDS:
        frame = cross_pair(seed)
        row = cross_row(frame)
        x, y = frame["x"].to_numpy(), frame["y"].to_numpy()
        for leg, (a, b) in (("xy", (x, y)), ("yx", (y, x))):
            got = np.asarray(row[f"lag_corr_{leg}"])
            assert got.shape == (len(cross),)
            want = stattools.ccf(a, b, adjusted=False, nlags=5, fft=False)[cross]
            errors[leg].append(float(np.max(np.abs(got - want))))
        if seed == 0:
            # The design: the target follows the feature by two rows, so
            # the target now against the feature two back reads highest
            # (0.64), and the other orientation lower (0.25).
            assert row["lag_corr_yx"][1] > row["lag_corr_xy"][1] + 0.3
    for leg, values in errors.items():
        ledger.record("marglag_ccf", f"cross_{leg}", values)
        print(f"cross {leg}: worst {max(values):.4f}")
        assert max(values) <= CCF_BOUND, (leg, max(values), int(np.argmax(values)))


#: The windowed lags' distance from their definition is rounding: its
#: floor in the ledger, about four times the worst measured (8.3e-14).
WINDOW_FLOOR = 3.4e-13


# --- kalman's shared covariance against each target's own filter ---------------

SHARED_NOISE = (0.01, 1.0)
SHARED_H = 50.0


def shared_rows(seed: int, n: int = 6000) -> tuple[np.ndarray, dict[str, np.ndarray], pl.DataFrame]:
    """``TestASharedCovariancesStandardErrorsAreEachTargets``' design: two
    targets on drifting coefficients, of noise 0.01 and 1."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    Z = np.column_stack([np.ones(n), x])
    ys = {}
    for j, r in enumerate(SHARED_NOISE):
        q = r * (np.log(2.0) / SHARED_H) ** 2
        b = np.array([0.5, -0.3, 0.2]) + np.cumsum(np.sqrt(q) * rng.normal(size=(n, 3)), 0)
        ys[f"y{j}"] = (Z * b).sum(axis=1) + np.sqrt(r) * rng.normal(size=n)
    return Z, ys, pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], **ys})


def shared_se(frame: pl.DataFrame) -> np.ndarray:
    """The bank's ``se_coef`` on every row, both targets' side by side."""
    spec = rp.spec.kalman(
        "k",
        targets=["y0", "y1"],
        features=["x0", "x1"],
        coef_half_life=SHARED_H,
        half_life=500.0,
        min_weight=0.0,
        standardize=False,
        share_p=True,
        emit_se_coef=True,
        coef_every=1,
    )
    out = rp.ModelBank([spec]).fit_predict(frame)["k"].struct.field("se_coef")
    return np.array(out.to_list(), dtype=float)


ledger.guard(
    "kalman_share_p_se",
    lambda: [shared_se(shared_rows(s)[2]) for s in GUARD_SEEDS],
    oracles=["filterpy"],
)


#: The EW weight of the noise estimate at ``half_life=500``, a row counting once.
SHARED_LAM = 2.0 ** (-1.0 / 500.0)
#: The bank's standard errors against filterpy's at the noise filterpy's own
#: innovations estimate: measured 1.2e-3 (y0) and 4.4e-5 (y1) at worst over
#: 50 seeds on darwin-arm64, the rest the two filters' starts (filterpy's
#: proper prior at 0 against the bank's diffuse intercept) fading at the
#: half-life; 2.0.0's noise estimate, the EW mean of e^2, read 2.5e-2.
SE_OVER_INNOVATION_BOUND = 5e-3


def test_each_targets_se_is_its_own_filters_over_fifty_seeds():
    """The ratio of the bank's standard errors to filterpy's at each
    target's own noise, past the first 2,000 rows: its median within 0.05
    of 1 and its 1% and 99% quantiles within 0.15, on every seed.

    The ratio is ``sqrt(sigma^2 estimated / r)`` on every row, so its 1%
    and 99% quantiles cannot reach 1 for any estimate of the noise: over
    the 1,443 rows a half-life of 500 weighs, an unbiased one has a ratio of
    standard deviation 0.019. The case that holds the estimate itself
    (``y{j}_se_over_innovation_estimate``) compares the bank with filterpy's
    standard errors at the noise estimated from filterpy's own innovations,
    the EW mean of ``e^2 r / S`` (each ``e^2 / S`` is a chi-square(1) draw
    when the filter is right), and is held to 5e-3."""
    stats: dict[str, list[float]] = {}
    for seed in SEEDS:
        Z, ys, frame = shared_rows(seed)
        se = shared_se(frame)
        for j, r in enumerate(SHARED_NOISE):
            kf = KalmanFilter(dim_x=3, dim_z=1)
            kf.x = np.zeros((3, 1))
            kf.P = np.eye(3) * r
            own = np.empty((len(Z), 3))
            noise = np.empty(len(Z))
            m, w = 0.0, 0.0
            f_step = 2.0 ** (1.0 / (2.0 * SHARED_H))
            for i in range(len(Z)):
                if i > 0:
                    diag = np.diag(kf.P)
                    s_vec = np.where(
                        diag >= r,
                        1.0,
                        np.minimum(f_step, np.sqrt(r / np.maximum(diag, 1e-300))),
                    )
                    kf.P = kf.P * np.outer(s_vec, s_vec)
                kf.predict(Q=np.zeros((3, 3)))
                kf.update(ys[f"y{j}"][i], R=r, H=Z[i][None, :])
                kf.P = 0.5 * (kf.P + kf.P.T)
                own[i] = np.sqrt(np.diag(kf.P))
                w *= SHARED_LAM
                m = (w * m + float(kf.y[0, 0]) ** 2 * r / float(kf.S[0, 0])) / (w + 1.0)
                w += 1.0
                noise[i] = m
            ratio = se[2000:, 3 * j : 3 * j + 3] / own[2000:]
            lo, hi = np.quantile(ratio, [0.01, 0.99])
            for name, v in (("median", np.median(ratio)), ("q01", lo), ("q99", hi)):
                stats.setdefault(f"y{j}_{name}_ratio", []).append(float(v))
            sharp = ratio / np.sqrt(noise[2000:, None] / r)
            stats.setdefault(f"y{j}_se_over_innovation_estimate", []).append(
                float(np.max(np.abs(sharp - 1.0)))
            )
    for case, values in stats.items():
        if case.endswith("_se_over_innovation_estimate"):
            ledger.record("kalman_share_p_se", case, values)
            print(f"{case}: worst {max(values):.3e}")
            assert max(values) <= SE_OVER_INNOVATION_BOUND, (case, max(values))
            continue
        ledger.record("kalman_share_p_se", case, values, ideal=1.0)
        gap = np.abs(np.asarray(values) - 1.0)
        print(f"{case}: worst gap {gap.max():.4f}")
        assert gap.max() <= (0.05 if "median" in case else 0.15), (case, gap.max())


# --- ewridge's robust standard errors run once, against statsmodels' OLS --------


def sandwich_rows(n: int, seed: int) -> pl.DataFrame:
    """Two features far from zero and a residual whose spread grows with the
    first: heteroskedastic, as HC0 is for (the diagnostics tests' design)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2)) + np.array([3.0, -1.0])
    e = rng.normal(size=n) * (0.5 + np.abs(x[:, 0] - 3.0))
    y = 0.5 + x @ np.array([1.0, -2.0]) + e
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y})


def robust_se(frame: pl.DataFrame, lags: int = 3) -> pl.DataFrame:
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        ridge=1e-12,
        min_weight=10.0,
        emit_robust_se=True,
        robust_se_lags=lags,
        coef_every=0,
        half_life=float("inf"),
    )
    return rp.ModelBank([spec]).fit_predict(frame).unnest("m")


ledger.guard(
    "ewridge_robust_se",
    lambda: [robust_se(sandwich_rows(1500, s)) for s in GUARD_SEEDS],
    oracles=["statsmodels"],
)


def test_the_sandwich_run_once_is_statsmodels_over_fifty_seeds():
    """Each coefficient's HC0 and HAC standard error over statsmodels' on
    the same rows. Out of sample the residuals carry the estimation error,
    so the ratio is above 1 on most seeds, as the single-seed test holds on
    seed 52 (in (1, 1.03)). Measured 2026-10-26 over seeds 100-149: HC0
    0.990 to 1.034, below 1 for a coefficient on 5 seeds; HAC 0.985 to
    1.059, on 8. Held within (0.97, 1.08)."""
    ratios: dict[str, list[np.ndarray]] = {"hc0": [], "hac": []}
    for seed in SEEDS:
        frame = sandwich_rows(1500, 100 + seed)
        out = robust_se(frame)
        ok = np.isfinite(out["resid_y"].to_numpy())
        X = sm.add_constant(frame.select("x0", "x1").to_numpy())[ok]
        y = frame["y"].to_numpy()[ok]
        for cov, kw, field in (("HC0", {}, "hc0"), ("HAC", {"maxlags": 3}, "hac")):
            fit = sm.OLS(y, X).fit(cov_type=cov, cov_kwds=kw or None)
            ratios[field].append(out[f"se_coef_{field}"][-1].to_numpy() / fit.bse)
    for field, rows in ratios.items():
        a = np.array(rows)
        ledger.record("ewridge_robust_se", f"{field}_ratio_largest", a.max(axis=1), ideal=1.0)
        ledger.record("ewridge_robust_se", f"{field}_ratio_smallest", a.min(axis=1), ideal=1.0)
        print(f"{field}: ratios {a.min():.4f} to {a.max():.4f}")
    for field, rows in ratios.items():
        a = np.array(rows)
        assert ((a > 0.97) & (a < 1.08)).all(), (field, a.min(), a.max())


# --- algorithm H on the bank's Gram, against statsmodels' RLM ---------------------


def gram_rows(seed: int, n: int = 20_000) -> pl.DataFrame:
    """``TestAlgorithmHOnAGramAgainstStatsmodels``' stream: a level of 1,000,
    +50 on a tenth of the rows with ``x > 0``."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    y = 1000.0 + 2.0 * x + 0.5 * rng.standard_normal(n)
    y[(rng.random(n) < 0.10) & (x > 0)] += 50.0
    return pl.DataFrame({"x": x, "y": y})


GRAM_SPEC = rp.spec.ewridge(
    "g", targets=["y"], features=["x"], half_life=float("inf"), solve_every=1e18
)


def gram_of(frame: Any) -> dict:
    bank = rp.ModelBank([GRAM_SPEC])
    bank.fit(frame)
    return bank.gram("g")[0]


def algorithm_h(frame: pl.DataFrame, passes: int = 30) -> np.ndarray:
    """``docs/how-to/fit-a-ridge-from-a-gram.md`` (*Run algorithm H over one Gram*):
    the Gram's least-squares solve, then ``passes`` of Huber's algorithm H, each a
    Polars query over the rows."""
    g = gram_of(frame.lazy())
    m = float(np.asarray(g["means"])[1])
    var = float(np.asarray(g["comoments"])[1, 1])
    coef = np.asarray(rp.gram.solve(g), dtype=float)
    for _ in range(passes):
        fit = coef[0] + coef[1] * pl.col("x")
        r = pl.col("y") - fit
        s = r.abs().median() / 0.6745
        ystar = fit + s * (r / s).clip(-1.345, 1.345)
        q = frame.select(mean=ystar.mean(), c=((pl.col("x") - m) * ystar).mean())
        slope = q["c"][0] / var
        coef = np.array([q["mean"][0] - m * slope, slope])
    return coef


ledger.guard(
    "ewridge_gram_huber",
    lambda: [
        (gram_of(gram_rows(s).lazy()), algorithm_h(gram_rows(s), passes=3)) for s in GUARD_SEEDS
    ],
    oracles=["statsmodels"],
)


def test_algorithm_h_reaches_the_m_estimate_over_fifty_seeds():
    """The passes' intercept and slope against ``RLM(HuberT(1.345))`` with
    the MAD scale, within the single-seed tests' 1e-6."""
    gaps: dict[str, list[float]] = {"intercept": [], "slope": []}
    for seed in SEEDS:
        frame = gram_rows(seed)
        coef = algorithm_h(frame)
        x, y = frame["x"].to_numpy(), frame["y"].to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = (
                sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT(1.345))
                .fit(scale_est="mad", tol=1e-12, maxiter=500)
                .params
            )
        gaps["intercept"].append(abs(coef[0] - theirs[0]))
        gaps["slope"].append(abs(coef[1] - theirs[1]))
    for name, values in gaps.items():
        ledger.record("ewridge_gram_huber", f"{name}_gap", values)
        print(f"{name}: worst {max(values):.3g}")
        assert max(values) < 1e-6, (name, max(values), int(np.argmax(values)))


# --- rls's and kalman's influence against statsmodels' DFFITS -----------------------


def leverage_rows(seed: int, n: int = 300) -> tuple[np.ndarray, np.ndarray, pl.DataFrame]:
    """Two features away from zero, with rows of high leverage (the rls
    errors tests' design)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2)) + np.array([4.0, -2.0])
    x[::37, 0] += 5.0
    y = 0.5 + x @ np.array([1.0, -1.0]) + rng.normal(size=n)
    return x, y, pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y})


def influence_spec(kind: str) -> dict:
    """``TestInfluenceIsDffitsAtTheNewestRow``'s specs: a vanishing prior."""
    # The noise gate off, as in `TestInfluenceIsDffitsAtTheNewestRow`.
    common: dict[str, Any] = dict(
        targets=["y"],
        features=["x0", "x1"],
        half_life=float("inf"),
        emit_influence=True,
        max_error_inflation=float("inf"),
    )
    if kind == "rls":
        return rp.spec.rls("m", delta=1e-10, min_weight=3.0, **common)
    return rp.spec.kalman(
        "m", coef_half_life=float("inf"), p0=1e7, obs_var=1.0, standardize=False, **common
    )


def influence(kind: str, frame: pl.DataFrame) -> np.ndarray:
    out = rp.ModelBank([influence_spec(kind)]).fit_predict(frame).unnest("m")
    return out["influence_y"].to_numpy().astype(float)


ledger.guard(
    "rls_kalman_influence",
    lambda: [
        influence(k, leverage_rows(200 + s)[2]) for k in ("rls", "kalman") for s in GUARD_SEEDS
    ],
    oracles=["statsmodels"],
)


@pytest.mark.parametrize(("kind", "rtol"), [("rls", 6e-6), ("kalman", 6e-3)])
def test_influence_is_dffits_over_fifty_seeds(kind, rtol):
    """Each checked row's influence against DFFITS of its prefix, the
    largest relative gap a seed: the prior's share. The single-seed test's
    tolerances, 1e-8 (``rls``) and 1e-5 (``kalman``), hold on seed 81 and
    on most of these; measured 2026-10-26 over seeds 200-249 the worst is
    3.8e-6 and 3.8e-3 (seed 240, the 95th percentile 3.5e-7 and 3.5e-4),
    on the fifth row, two rows past the three the fit needs, where the
    design is near singular and DFFITS is 28: the prior ``delta`` (or
    ``1/p0``) beside a small eigenvalue of ``X'X`` is its largest share
    there. Held at 1.5 times the worst."""
    worst = []
    for seed in SEEDS:
        x, y, frame = leverage_rows(200 + seed)
        got = influence(kind, frame)
        X = sm.add_constant(x)
        rows = np.flatnonzero(np.isfinite(got))
        gaps = []
        for t in rows[(rows < 30) | (rows % 5 == 0)]:
            want = OLSInfluence(sm.OLS(y[: t + 1], X[: t + 1]).fit()).dffits[0][t]
            gaps.append(abs(got[t] - want) / abs(want))
        worst.append(max(gaps))
    ledger.record("rls_kalman_influence", f"{kind}_relative_gap", worst)
    print(f"{kind}: worst {max(worst):.3g}")
    assert max(worst) <= rtol, (max(worst), int(np.argmax(worst)))


# --- realized under a decay against the weighted definitions -------------------

#: Each field's distance from the definition the ledger counts as
#: round-off, its floor: twice the worst measured over the 50 seeds and both
#: half-lives on macOS arm64 (2026-11-23: 18, 24, 20 and 30 ulps, and 5.9
#: for ``bns``), under the essentials' bound.
REALIZED_FLOOR = {"rv": 36.0, "bv": 48.0, "tv": 40.0, "tq": 60.0, "bns": 12.0}
#: The essentials' bounds (``tests/test_realized.py``), in ulps, ``bns`` in
#: units of ``cond · ε``: its rounding is amplified by ``(RV + BV)/|RV − BV|``.
REALIZED_BOUND = {"rv": 64, "bv": 64, "tv": 64, "tq": 128, "bns": 32}
REALIZED_ROWS = 2_000


def decayed_returns(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, pl.DataFrame]:
    """``tests/test_realized.py``'s decay design on one seed: a
    stochastic-volatility day with jumps, an irregular clock in 64ths (so
    the ages carry no rounding of their own) and weights in [0.5, 1.5], then
    a row with no return, which reads the whole."""
    rng = np.random.default_rng(499_000 + seed)
    r = ref.sv_returns(REALIZED_ROWS, 499_000 + seed, True)
    t = np.cumsum(1 + np.floor(rng.uniform(0, 256, REALIZED_ROWS))) / 64
    w = rng.uniform(0.5, 1.5, REALIZED_ROWS)
    frame = pl.DataFrame({"r": [*map(float, r), None], "t": [*t, t[-1] + 1], "w": [*w, 1.0]})
    return r, t, w, frame


def realized_decayed(frame: pl.DataFrame, half_life: float) -> pl.DataFrame:
    spec = rp.spec.realized(
        "v", targets=["r"], half_life=half_life, clock="t", gap_cap=1e9, weight="w"
    )
    return rp.ModelBank([spec]).fit_predict(frame).unnest("v")


ledger.guard(
    "realized_decay",
    lambda: [
        realized_decayed(decayed_returns(s)[3], h) for s in GUARD_SEEDS for h in (30.0, 300.0)
    ],
    oracles=["numpy", "scipy"],
)


def realized_gap(field: str, got: float, want: dict) -> float:
    """A field's distance from its definition: ulps, and ``bns``'s in units
    of ``cond · ε``."""
    if field == "bns":
        cond = (want["rv"] + want["bv"]) / abs(want["rv"] - want["bv"])
        eps = float(np.finfo(float).eps)
        return abs(got - want["bns"]) / (cond * eps * max(abs(want["bns"]), 1.0))
    if np.isnan(got) and np.isnan(want[field]):
        return 0.0
    return abs(got - want[field]) / float(np.spacing(abs(want[field])))


@pytest.mark.parametrize("half_life", [30.0, 300.0])
def test_realized_under_a_decay_is_its_definition_over_fifty_seeds(half_life):
    """Each seed's largest distance of each field from the weighted
    definition, over every 97th row and the whole: each term weighted by its
    row's weight and decayed by its age, ``n`` Kish's count and ``TQ``'s
    factor the weight. The essentials hold one seed to these bounds."""
    fields = ("rv", "bv", "tv", "tq", "bns")
    worst: dict[str, list[float]] = {f: [] for f in fields}
    for seed in SEEDS:
        r, t, w, frame = decayed_returns(seed)
        out = realized_decayed(frame, half_life)
        gaps = dict.fromkeys(fields, 0.0)
        for i in [*range(5, REALIZED_ROWS + 1, 97), REALIZED_ROWS]:
            want = ref.weighted(t[:i], r[:i], w[:i], half_life)
            row = out.row(i, named=True)
            for f in fields:
                gaps[f] = max(gaps[f], realized_gap(f, row[f"{f}_r"], want))
        for f in fields:
            worst[f].append(gaps[f])
    tag = f"hl{half_life:g}"
    for f in fields:
        ledger.record("realized_decay", f"{f}_{tag}_ulps", worst[f], floor=REALIZED_FLOOR[f])
        print(f"{f} {tag}: worst {max(worst[f]):.1f}")
        assert max(worst[f]) <= REALIZED_BOUND[f], (f, max(worst[f]), int(np.argmax(worst[f])))


# --- dist_fit against scipy's log-likelihood maximum (review X5-9) ------------

DIST_FIT_ROWS = 4_000
CHI2_95_3 = 7.814727903251179
CHI2_95_4 = 9.487729036781154


def dist_fit_sample(family: str, seed: int) -> tuple[np.ndarray, pl.DataFrame]:
    """Seeded heavy-tailed draws for the ``dist_fit`` twin grid."""
    rng = np.random.default_rng(596_100 + seed)
    if family == "t":
        y = stats.t.rvs(df=4.0, loc=1.0, scale=2.0, size=DIST_FIT_ROWS, random_state=rng)
    else:
        y = stats.norminvgauss.rvs(
            1.5, 0.5, loc=1.0, scale=2.0, size=DIST_FIT_ROWS, random_state=rng
        )
    df = pl.DataFrame({"t": np.arange(len(y), dtype=float), "y": y})
    return y, df


def dist_fit_last(family: str, frame: pl.DataFrame) -> dict[str, Any]:
    spec = rp.spec.dist_fit(
        "m", targets=["y"], family=family, half_life=float("inf"), clock="t", gap_cap=1e9
    )
    return rp.ModelBank([spec]).fit_predict(frame).unnest("m").row(-1, named=True)


ledger.guard(
    "dist_fit",
    lambda: [
        dist_fit_last(fam, dist_fit_sample(fam, s)[1]) for fam in ("t", "nig") for s in GUARD_SEEDS
    ],
    oracles=["scipy"],
)


def _dist_fit_gain_t(y: np.ndarray, last: dict[str, Any]) -> float:
    at_fit = float(
        np.sum(stats.t.logpdf(y, last["df_y"], loc=last["loc_y"], scale=last["scale_y"]))
    )

    def neg(p: np.ndarray) -> float:
        return -float(
            np.sum(stats.t.logpdf(y, 1.0 + math.exp(p[2]), loc=p[0], scale=math.exp(p[1])))
        )

    x0 = [last["loc_y"], math.log(last["scale_y"]), math.log(last["df_y"] - 1.0)]
    res = optimize.minimize(
        neg, x0, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 10_000}
    )
    return max(0.0, 2.0 * (-float(res.fun) - at_fit))


def _dist_fit_gain_nig(y: np.ndarray, last: dict[str, Any]) -> float:
    a, b, loc, scale = last["a_y"], last["b_y"], last["loc_y"], last["scale_y"]
    at_fit = float(np.sum(stats.norminvgauss.logpdf(y, a, b, loc=loc, scale=scale)))

    def neg(p: np.ndarray) -> float:
        zeta = math.exp(p[3])
        return -float(
            np.sum(
                stats.norminvgauss.logpdf(
                    y, math.hypot(zeta, p[2]), p[2], loc=p[0], scale=math.exp(p[1])
                )
            )
        )

    x0 = [loc, math.log(scale), b, 0.5 * math.log(a * a - b * b)]
    res = optimize.minimize(
        neg, x0, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 15_000}
    )
    return max(0.0, 2.0 * (-float(res.fun) - at_fit))


@pytest.mark.parametrize(("family", "bound"), [("t", 3.0 * CHI2_95_3), ("nig", 3.0 * CHI2_95_4)])
def test_dist_fit_is_within_scipys_maximum_over_fifty_seeds(family: str, bound: float) -> None:
    """Twice the log-likelihood gain scipy's maximum achieves over the bank's
    recursive fit across 50 seeds (twin of ``test_second_opinion_nig.py``)."""
    gains: list[float] = []
    withheld = 0
    for seed in SEEDS:
        y, frame = dist_fit_sample(family, seed)
        last = dist_fit_last(family, frame)
        if last["withheld_reason_y"] is not None:
            withheld += 1
            continue
        gain = _dist_fit_gain_t(y[:-1], last) if family == "t" else _dist_fit_gain_nig(y[:-1], last)
        gains.append(gain)
    assert len(gains) >= 45, (family, len(gains), withheld)
    ledger.record("dist_fit", f"{family}_withheld", [withheld], exact=True)
    ledger.record("dist_fit", f"{family}_ll_gain", gains)
    assert max(gains) < bound, (family, max(gains), bound)


# --- tdigest against the tdigest package and exact ranks (review X5-9) --------

SKETCH_LEVELS = (0.01, 0.05, 0.5, 0.95, 0.99)
TDIGEST_ROWS = 10_000
TDIGEST_BOUND = 3.8e-3


def tdigest_stream(seed: int) -> tuple[np.ndarray, pl.DataFrame]:
    rng = np.random.default_rng(596_200 + seed)
    xs = rng.standard_t(3, TDIGEST_ROWS)
    return xs, pl.DataFrame({"y": [*xs.tolist(), None]})


def tdigest_quantiles(frame: pl.DataFrame) -> np.ndarray:
    spec = rp.spec.tdigest("d", targets=["y"], quantiles=list(SKETCH_LEVELS), compression=100)
    last = rp.ModelBank([spec]).fit_predict(frame).unnest("d").row(-1, named=True)
    return np.array([last[f"q{p}_y"] for p in SKETCH_LEVELS], dtype=float)


ledger.guard(
    "tdigest",
    lambda: [tdigest_quantiles(tdigest_stream(s)[1]) for s in GUARD_SEEDS],
    oracles=["tdigest", "numpy"],
)


def test_tdigest_rank_errors_hold_over_fifty_seeds() -> None:
    """Max quantile rank error against exact empirical ranks and against the
    ``tdigest`` package over 50 Student-t(3) seeds (twin of
    ``tests/test_tdigest.py``)."""
    exact_err: list[float] = []
    pkg_gap: list[float] = []
    levels = np.asarray(SKETCH_LEVELS)
    for seed in SEEDS:
        xs, frame = tdigest_stream(seed)
        ours = tdigest_quantiles(frame)
        theirs_d = tdigest_pkg.TDigest(delta=0.01)
        theirs_d.batch_update(xs)
        theirs = np.array([theirs_d.percentile(100.0 * p) for p in SKETCH_LEVELS], dtype=float)
        s = np.sort(xs)
        f_ours = np.searchsorted(s, ours, side="right") / len(s)
        f_theirs = np.searchsorted(s, theirs, side="right") / len(s)
        exact_err.append(float(np.max(np.abs(f_ours - levels))))
        pkg_gap.append(float(np.max(np.abs(f_ours - f_theirs))))
    ledger.record("tdigest", "rank_err_vs_exact", exact_err)
    ledger.record("tdigest", "rank_gap_vs_package", pkg_gap)
    assert max(exact_err) <= TDIGEST_BOUND, max(exact_err)
    assert max(pkg_gap) <= TDIGEST_BOUND, max(pkg_gap)


# --- ddsketch against the ddsketch package and exact quantiles (review X5-9) --

DDSKETCH_ROWS = 10_001
DDSKETCH_ALPHA = 0.01


def ddsketch_stream(seed: int) -> tuple[np.ndarray, pl.DataFrame]:
    rng = np.random.default_rng(596_300 + seed)
    xs = rng.pareto(2.5, DDSKETCH_ROWS) + 1.0
    return xs, pl.DataFrame({"y": [*xs.tolist(), None]})


def ddsketch_quantiles(frame: pl.DataFrame) -> np.ndarray:
    spec = rp.spec.ddsketch(
        "d",
        targets=["y"],
        quantiles=list(SKETCH_LEVELS),
        relative_accuracy=DDSKETCH_ALPHA,
        half_life=float("inf"),
    )
    last = rp.ModelBank([spec]).fit_predict(frame).unnest("d").row(-1, named=True)
    return np.array([last[f"q{p}_y"] for p in SKETCH_LEVELS], dtype=float)


ledger.guard(
    "ddsketch",
    lambda: [ddsketch_quantiles(ddsketch_stream(s)[1]) for s in GUARD_SEEDS],
    oracles=["ddsketch", "numpy"],
)


def test_ddsketch_quantiles_hold_over_fifty_seeds() -> None:
    """Max relative error against exact ``inverted_cdf`` quantiles (bounded by
    ``relative_accuracy``) and against the ``ddsketch`` package over 50
    Pareto(2.5) seeds (twin of ``tests/test_ddsketch.py``)."""
    exact_rel: list[float] = []
    pkg_rel: list[float] = []
    for seed in SEEDS:
        xs, frame = ddsketch_stream(seed)
        ours = ddsketch_quantiles(frame)
        sk = ddsketch_pkg.DDSketch(relative_accuracy=DDSKETCH_ALPHA)
        for x in xs.tolist():
            sk.add(x)
        theirs = np.array([sk.get_quantile_value(p) for p in SKETCH_LEVELS], dtype=float)
        exact = np.array(
            [float(np.quantile(xs, p, method="inverted_cdf")) for p in SKETCH_LEVELS], dtype=float
        )
        exact_rel.append(float(np.max(np.abs(ours - exact) / exact)))
        pkg_rel.append(float(np.max(np.abs(ours - theirs) / theirs)))
    ledger.record("ddsketch", "exact_rel_err", exact_rel)
    ledger.record(
        "ddsketch",
        "package_rel_gap",
        pkg_rel,
        floor=4.0 * float(np.finfo(float).eps),
        floor_derived="4 eps representative rounding between libm and platform log/pow",
    )
    assert max(exact_rel) <= DDSKETCH_ALPHA, max(exact_rel)
    assert max(pkg_rel) <= 1e-12, max(pkg_rel)


# --- vector_ar against statsmodels VAR (review X5-9) --------------------------

VAR_K = 3
VAR_P = 2
VAR_H = 8
VAR_ROWS = 600


def var_series(seed: int) -> tuple[np.ndarray, pl.DataFrame]:
    rng = np.random.default_rng(596_400 + seed)
    a0 = 0.4 * np.eye(VAR_K)
    a0[0, 1] = 0.25
    a0[1, 2] = 0.25
    a1 = -0.15 * np.eye(VAR_K)
    c = np.array([-0.5, 0.0, 0.5])
    total = VAR_ROWS + 100
    y = np.zeros((total, VAR_K))
    for t in range(VAR_P, total):
        y[t] = c + a0 @ y[t - 1] + a1 @ y[t - 2] + rng.standard_normal(VAR_K)
    ys = y[100:]
    return ys, pl.DataFrame({f"y{i}": ys[:, i] for i in range(VAR_K)})


def var_reads(frame: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    names = [f"y{i}" for i in range(VAR_K)]
    bank = rp.ModelBank([rp.spec.vector_ar("v", targets=names, lags=VAR_P, half_life=float("inf"))])
    bank.fit(frame)
    plain = bank.vector_ar(table="irf", steps=VAR_H, se=True).sort("period", "response", "impulse")
    orth = bank.vector_ar(table="orth_irf", steps=VAR_H, se=True).sort(
        "period", "response", "impulse"
    )
    fevd = bank.vector_ar(table="fevd", steps=VAR_H).sort("response", "horizon", "shock")
    return (
        plain["value"].to_numpy().reshape(-1, VAR_K, VAR_K),
        orth["value"].to_numpy().reshape(-1, VAR_K, VAR_K),
        plain["stderr"].to_numpy().reshape(-1, VAR_K, VAR_K),
        fevd["share"].to_numpy().reshape(VAR_K, VAR_H, VAR_K),
    )


ledger.guard(
    "vector_ar",
    lambda: [list(var_reads(var_series(s)[1])) for s in GUARD_SEEDS],
    oracles=["statsmodels"],
)


def test_vector_ar_reads_match_statsmodels_over_fifty_seeds() -> None:
    """Relative gaps of ``irf``, ``orth_irf``, ``stderr`` and ``fevd`` against
    statsmodels' ``VARResults`` over 50 seeds (twin of
    ``tests/test_second_opinion_vector_ar_irf.py``)."""
    gaps: dict[str, list[float]] = {"irf": [], "orth_irf": [], "stderr": [], "fevd": []}
    for seed in SEEDS:
        ys, frame = var_series(seed)
        got_irf, got_orth, got_se, got_fevd = var_reads(frame)
        res = VAR(ys).fit(VAR_P, trend="c")
        irf = res.irf(VAR_H)
        want_irf = irf.irfs
        want_orth = irf.orth_irfs
        want_se = irf.stderr(orth=False)
        want_fevd = res.fevd(VAR_H).decomp
        for key, got, want in (
            ("irf", got_irf, want_irf),
            ("orth_irf", got_orth, want_orth),
            ("stderr", got_se, want_se),
            ("fevd", got_fevd, want_fevd),
        ):
            gaps[key].append(float(np.max(np.abs(got - want)) / np.max(np.abs(want))))
    for key, vals in gaps.items():
        ledger.record(
            "vector_ar",
            f"{key}_rel_gap",
            vals,
            floor=1e-12,
            floor_derived="Higham normal-equations forward bound times (H + 1) across VAR(2) seeds",
        )
        assert max(vals) <= 1e-10, (key, max(vals))


# --- random_cut_forest against rrcf batch-built trees (review X5-9) -----------

RCF_N_RRCF = 400
RCF_N_TREES = 1_000


def rcf_rows(seed: int) -> tuple[np.ndarray, pl.DataFrame]:
    rng = np.random.default_rng(596_500 + seed)
    pts = rng.standard_normal((12, 3)) * np.array([1.0, 3.0, 0.5])
    probe = np.array([2.5, -4.0, 1.5])
    rows = np.vstack([pts, probe])
    return rows, pl.DataFrame({f"x{j}": rows[:, j] for j in range(3)})


def rcf_codisp(seed: int, frame: pl.DataFrame) -> float:
    spec = rp.spec.random_cut_forest(
        "r",
        features=["x0", "x1", "x2"],
        n_trees=RCF_N_TREES,
        tree_size=16,
        seed=seed,
        max_state_bytes=16 << 20,
    )
    return float(rp.ModelBank([spec]).fit_predict(frame).unnest("r")["score"].to_numpy()[-1])


ledger.guard(
    "random_cut_forest",
    lambda: [rcf_codisp(s, rcf_rows(s)[1]) for s in GUARD_SEEDS],
    oracles=["rrcf"],
)


def test_random_cut_forest_codisp_matches_rrcf_over_fifty_seeds() -> None:
    """Mean CoDisp z-gap against ``rrcf``'s batch-built trees over 50 seeds
    (twin of ``tests/test_random_cut_forest.py::test_the_mean_codisp_is_rrcfs``)."""
    z_gaps: list[float] = []
    for seed in SEEDS:
        rows, frame = rcf_rows(seed)
        labels = list(range(len(rows)))
        rr = np.array(
            [
                rrcf.RCTree(
                    rows, index_labels=labels, random_state=seed * 1000 + t, precision=12
                ).codisp(len(rows) - 1)
                for t in range(RCF_N_RRCF)
            ]
        )
        got = rcf_codisp(seed, frame)
        se = math.sqrt(float(rr.var(ddof=1)) * (1.0 / RCF_N_RRCF + 1.0 / RCF_N_TREES))
        z_gaps.append(abs(got - float(rr.mean())) / se)
    ledger.record("random_cut_forest", "codisp_z_gap", z_gaps)
    assert max(z_gaps) <= 4.5, (max(z_gaps), int(np.argmax(z_gaps)))
