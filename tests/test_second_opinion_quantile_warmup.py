"""What ``quantile`` serves, held to libraries, on both kinds of row it takes.

A Newton step on the check loss needs a band of rows about the fit. Where the
rows are too few to draw one, for good under a short half-life, every row is a
least-squares row and the fit is of the conditional mean. The prediction served
is the fit's plus the level its rows' residuals say, past their own noise, that
it is off by: read of every row at the standing fit while the refit's rows are
held, and of the out-of-sample residuals, moved with the fit, after. It is served
from the row the fit is known to within its noise, where Kish's size of the
decayed weights, ``(sum v)^2 / sum v^2``, passes the edge.

The least-squares fit is held to statsmodels' ``WLS``, the quantile to numpy
and, on long streams and after a jump, the served line to statsmodels' ``QuantReg``.
On rows of either kind the result's coverage is counted, and its check loss set
beside the exact quantile fit's, scikit-learn's ``QuantileRegressor`` solved
afresh on the same rows at the same weights.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import QuantileRegressor

from rheon import polars as rp

TIER = "essential"


def _edge(k: int) -> float:
    """The rows at which ``1/n + (k - 1)/(n - k - 1)`` is 1, ``k``
    coefficients with an intercept."""
    b = 2.0 * k + 1.0
    return (b + (b * b - 4.0 * (k + 1.0)) ** 0.5) / 2.0


def _window_quantile(e: np.ndarray, v: np.ndarray, tau: float) -> float:
    """numpy's inverted-CDF quantile averaged over the ranks within half an
    effective row of ``tau``, by 4,001 of them."""
    h = min(0.5 * (v @ v) / v.sum() ** 2, tau, 1.0 - tau)
    ranks = tau + h * (np.arange(4001) - 2000.0) / 2000.5
    return float(np.mean(np.quantile(e, ranks, method="inverted_cdf", weights=v)))


def _fit(df: pl.DataFrame, k: int, tau: float, **kw) -> pl.DataFrame:
    settings = {"half_life": float("inf"), "max_rows_between_solves": 1, "ridge": 1e-12}
    spec = rp.spec.quantile(
        "m",
        targets=["y0"],
        features=[f"x{i}" for i in range(k)],
        quantile=tau,
        coef_every=1,
        **(settings | kw),
    )
    return rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()


def _loss(d: np.ndarray, tau: float) -> float:
    return float(np.mean(np.where(d >= 0, tau * d, (tau - 1) * d)))


def _exact(x, y, clock, hl: float, tau: float, at) -> np.ndarray:
    """The exact decayed quantile fit of the rows before each of ``at``, on it."""
    out = []
    for t in at:
        v = 0.5 ** ((clock[t] - clock[:t]) / hl)
        lo = int(np.argmax(v > 2.0**-16))
        lp = QuantileRegressor(quantile=tau, alpha=0.0)
        lp.fit(x[lo:t], y[lo:t], sample_weight=v[lo:])
        out.append(lp.predict(x[t : t + 1])[0])
    return np.array(out)


def _frame(x: np.ndarray, y: np.ndarray, **cols) -> pl.DataFrame:
    return pl.DataFrame({f"x{i}": x[:, i] for i in range(x.shape[1])} | {"y0": y} | cols)


def _beta(bank: rp.ModelBank) -> np.ndarray:
    """The coefficients the state holds: the fit without the level it is served
    with."""
    fit = json.loads(bank.write_json())["states"][0][0][1]["models"][0]["model"]
    return np.array(fit["Robust"]["beta"][0])


def test_the_warm_up_is_weighted_least_squares_until_kishs_size_passes_it():
    """The fit itself, on the weights of the test below: statsmodels' ``WLS`` of
    the rows learned, from the ninth, once three rows of weight determine it
    rather than the ridge, to the 24th; and quantile steps, off least squares,
    from the 26th."""
    rng = np.random.default_rng(11)
    n = 60
    x = rng.standard_normal((n, 2))
    y = 0.5 + x @ np.array([1.0, -0.25]) + rng.standard_exponential(n) - 1.0
    w = np.where(np.arange(n) % 4 == 0, 1.0, 1e-9)
    spec = rp.spec.quantile(
        "m",
        targets=["y0"],
        features=["x0", "x1"],
        quantile=0.7,
        half_life=float("inf"),
        max_rows_between_solves=1,
        min_weight=0.0,
        ridge=1e-12,
        quantile_refit_rows=0,
        weight="w",
    )
    bank, df, z = rp.ModelBank([spec]), _frame(x, y, w=w), np.column_stack([np.ones(n), x])
    off = np.full(n + 1, np.nan)
    for t in range(1, n + 1):
        bank.fit_predict(df[t - 1 : t])
        if t >= 9:
            want = sm.WLS(y[:t], z[:t], weights=w[:t]).fit().params
            off[t] = np.max(np.abs(_beta(bank) - want) / (1.0 + np.abs(want)))
    print(f"off WLS: {np.max(off[9:25]):.2e} to row 24, {np.max(off[26:]):.2e} after")
    assert np.max(off[9:25]) <= 1e-8, off[9:25]
    assert np.max(off[26:]) > 1e-3, "the fit never left least squares"


def test_the_wait_is_kishs_size_of_the_weights_not_their_count():
    """One row in four of weight 1 and the rest 1e-9, with no decay: the count
    of rows passes the edge (6.37 rows at three coefficients) on the seventh
    row and Kish's size on the 25th, the seventh row of weight. Every row until
    then is null and says why, and none after it."""
    rng = np.random.default_rng(11)
    n = 60
    x = rng.standard_normal((n, 2))
    y = 0.5 + x @ np.array([1.0, -0.25]) + rng.standard_exponential(n) - 1.0
    w = np.where(np.arange(n) % 4 == 0, 1.0, 1e-9)
    out = _fit(_frame(x, y, w=w), 2, 0.7, min_weight=0.0, quantile_refit_rows=0, weight="w")
    kish = [w[:t].sum() ** 2 / (w[:t] ** 2).sum() for t in range(1, n)]
    waits = [t for t in range(n) if t == 0 or kish[t - 1] < _edge(3)]
    assert waits[-1] == 24
    assert out["pred_y0"].is_null().arg_true().to_list() == waits
    reasons = out["withheld_reason"].cast(pl.String).to_list()
    # A row a coefficient comes first; from there the fit predicts, too poorly.
    assert set(reasons[3:25]) == {"not_identified"}
    assert set(reasons[25:]) == {None}


def _share_below(e: np.ndarray, v: np.ndarray, at: float) -> float:
    """The share of the weight under ``at``, each residual a uniform whose
    half-width is half the mean distance of the nearest ``1 / m`` of the
    weight at the others, by scipy's distribution function."""
    far = np.abs(e[:, None] - e[None, :])
    near = np.argsort(far, axis=1)[:, 1:]
    far, w = np.take_along_axis(far, near, axis=1), v[near]
    row = v @ v / v.sum()
    took = np.diff(np.minimum(np.cumsum(w, axis=1), row), axis=1, prepend=0.0)
    wide = (took * far).sum(axis=1) / took.sum(axis=1)
    return float(v @ stats.uniform.cdf(at, e - wide / 2, wide)) / v.sum()


@pytest.mark.parametrize("refit", [0, None])
@pytest.mark.parametrize("weighted", [False, True])
def test_the_prediction_is_wls_and_the_level_of_its_residuals(refit, weighted):
    """Five coefficients under a half-life of six rows, whose decayed count
    settles at 8.2, short of the edge at 10.5: every row is a least-squares
    row. While the refit's rows are held the level is of their residuals at the
    fit as it stands, exactly, shrunk by how surely it is not 0. Without them it
    is of the residuals as scored, each moved by what the fit has moved by since
    at the features' mean, within the sketch's bucket, and whole."""
    rng = np.random.default_rng(5)
    n, k, tau, hl = 160, 4, 0.85, 6.0
    x = rng.standard_normal((n, k))
    y = 1.0 + x @ np.array([1.0, -0.5, 0.0, 0.25]) + rng.standard_exponential(n)
    w = 0.5 + rng.random(n) if weighted else np.ones(n)
    out = _fit(_frame(x, y, w=w), k, tau, half_life=hl, quantile_refit_rows=refit, weight="w")
    pred = out["pred_y0"].fill_null(np.nan).to_numpy()
    z = np.column_stack([np.ones(n), x])
    moved, omega, last, off, shares = np.full(n, np.nan), 0.0, None, [], []
    for t in range(k + 1, n):
        v = w[:t] * 0.5 ** (np.arange(t - 1, -1, -1) / hl)
        b = sm.WLS(y[:t], z[:t], weights=v).fit().params
        if last is not None:
            omega += (b - last) @ (v @ z[:t] / v.sum())
        last = b
        moved[t] = y[t] - z[t] @ b + omega
        # The first residuals are of fits on barely a row a coefficient, which
        # rest on the ridge's last digits: let them weigh nothing first.
        if t < 90:
            continue
        kish = v.sum() ** 2 / (v**2).sum()
        assert np.isnan(pred[t]) == (kish < _edge(k + 1)), t
        if np.isnan(pred[t]):
            continue
        if refit is None:
            e, u, at, fitted = y[:t] - z[:t] @ b, v, 0.0, 1.0 - (k + 1) / kish
        else:
            g = np.isfinite(moved[:t])
            e, u, at, fitted = moved[:t][g], v[g], omega, 1.0
        d = _share_below(e, u, at) - tau
        if refit is None:
            share = max(0.0, 1.0 - tau * (1 - tau) / kish / d**2) if d else 0.0
        else:
            share = float(abs(d) > min(0.5 / kish, tau, 1.0 - tau))
        want = z[t] @ b + share * (_window_quantile(e, u, tau) - at) / fitted
        shares.append(share)
        off.append(abs(pred[t] - want))
        if refit is None:
            # To the step of the ranks the oracle's window is read at.
            assert off[-1] <= 2e-3, (t, pred[t], want)
    assert len(off) > 40
    if refit is None:
        assert min(shares) < 0.9 and max(shares) > 0.5, (min(shares), max(shares))
    # The noise's standard deviation is 1.
    print(f"off {np.median(off):.4f}, {np.max(off):.4f}")
    assert np.median(off) <= 0.05


KINDS = ["even", "lognormal", "a few heavy", "changed", "zeros and nulls", "late", "jump"]


@pytest.mark.parametrize("tau", [0.01, 0.3, 0.5, 0.9, 0.99])
@pytest.mark.parametrize("kind", KINDS)
def test_the_held_rows_level_at_any_fit(kind, tau):
    """On rows of either kind, at half-lives from 12 rows to none, a prediction
    less the fit that stands is numpy's quantile of the held rows' residuals at
    that fit, by the share scipy's distribution functions say is under it. The
    fit is the one in the saved state, its rows weighted by their own age
    however late they came. A light row beside a heavy one, one of weight 0 and
    a null target are among them, and a target 20 deviations off."""
    rng = np.random.default_rng([KINDS.index(kind), int(100 * tau)])
    n, k = 420, 3
    x = rng.standard_normal((n, k))
    y = 1.0 + x @ np.array([1.0, -0.5, 0.25]) + rng.standard_t(4, n)
    w, known = np.ones(n), np.arange(n, dtype=float)
    if kind == "lognormal":
        w = rng.lognormal(0.0, 1.5, n)
    elif kind == "a few heavy":
        w[rng.random(n) < 0.02] = 100.0
    elif kind == "changed":
        w[200:] = 1e4
    elif kind == "zeros and nulls":
        w[rng.random(n) < 0.2] = 0.0
        y[rng.random(n) < 0.2] = np.nan
    elif kind == "late":
        known += rng.integers(0, 60, n) + 0.5
    elif kind == "jump":
        y[200:] += 20.0
    late = {"label_clock": "known"} if kind == "late" else {}
    df = _frame(x, y, w=w, t=np.arange(n, dtype=float), known=known).with_columns(
        pl.col("y0").fill_nan(None)
    )
    z = np.column_stack([np.ones(n), x])
    served, off = 0, []
    for hl in (12.0, 100.0, float("inf")):
        spec = rp.spec.quantile(
            "m",
            targets=["y0"],
            features=[f"x{i}" for i in range(k)],
            quantile=tau,
            half_life=hl,
            weight="w",
            clock="t",
            gap_cap=1e9,
            min_weight=0.0,
            **late,
        )
        bank = rp.ModelBank([spec])
        for lo in range(0, n, 30):
            bank.fit_predict(df[lo : lo + 30])
            t = lo + 29
            b = _beta(bank)
            # A row of no weight on the last row's clock learns and moves nothing.
            probe = df[t : t + 1].with_columns(w=pl.lit(0.0), y0=pl.lit(None, pl.Float64))
            pred = bank.fit_predict(probe)["m"].struct.field("pred_y0")[0]
            i = np.arange(t + 1)
            i = i[(w[i] > 0.0) & np.isfinite(y[i]) & (known[i] <= t)]
            v = w[i] * 0.5 ** ((t - i) / hl)
            kish = v.sum() ** 2 / (v @ v) if len(i) else 0.0
            assert (pred is None) == (kish < _edge(k + 1)), (hl, t, kish)
            if pred is None:
                continue
            e = y[i] - z[i] @ b
            d = _share_below(e, v, 0.0) - tau
            share = max(0.0, 1.0 - tau * (1.0 - tau) / kish / d**2) if d else 0.0
            q = _window_quantile(e, v, tau)
            level = share * q / (1.0 - (k + 1) / kish) if q * d < 0.0 else 0.0
            served += level != 0.0
            # Two rows either side of the window's end, by the oracle's ranks.
            room = 5e-4 * (1.0 + abs(q))
            off.append(abs(pred - z[t] @ b - level) / room)
    print(f"{kind} {tau}: {served} of {len(off)} at a level, off {max(off):.3f} of the room")
    assert len(off) >= 20
    assert served >= (20 if tau in (0.01, 0.99) else 1)
    assert max(off) <= 1.0


@pytest.mark.parametrize("noise", ["t4", "skewed", "scaled"])
def test_a_never_ending_warm_up_covers_and_beats_a_fresh_quantile_regression(noise):
    """Ten features under a half-life of ten rows, for good on least-squares
    rows. About 0.9 of the targets fall at or below a 0.9 quantile, where the
    fit alone, the conditional mean, covers near half; and its check loss is
    below that of the linear program on the same rows and weights, which has
    eleven coefficients to spend on some 29 rows' worth of weight."""
    rng = np.random.default_rng(8)
    n, k, tau, hl = 3000, 10, 0.9, 10.0
    x = rng.standard_normal((n, k))
    e = {
        "t4": lambda: rng.standard_t(4, n),
        "skewed": lambda: rng.standard_exponential(n) - 1.0,
        "scaled": lambda: np.exp(0.5 * x[:, 0]) * rng.standard_normal(n),
    }[noise]()
    y = 1.0 + x[:, 0] - 0.5 * x[:, 1] + e
    out = _fit(_frame(x, y), k, tau, half_life=hl)
    pred = out["pred_y0"].fill_null(np.nan).to_numpy()
    rows = np.arange(200, n)
    assert np.isfinite(pred[rows]).all()
    cover = np.mean(y[rows] <= pred[rows])
    assert abs(cover - tau) < 0.03, cover

    some = rows[::9]
    fresh = _exact(x, y, np.arange(n), hl, tau, some)
    ours, lps = _loss(y[some] - pred[some], tau), _loss(y[some] - fresh, tau)
    assert ours < 0.95 * lps, (ours, lps)


# Rows on either side of the edge between the two kinds: 57 rows by Kish's size
# where ten features at the 0.9 level take 30, and 143 where two at 0.99 take 54.
TAILS = {
    "ten features, t4": (10, 0.9, 20.0, 1.0),
    "two features, a far tail": (2, 0.99, 50.0, 1.0),
    # A night ages the fit by two half-lives: its first rows are least-squares
    # rows, on 54 by Kish's size again an hour in.
    "two features, a far tail, sessions": (2, 0.99, 120.0, 390.0),
}


@pytest.mark.parametrize("name", TAILS)
def test_a_tail_under_a_half_life_is_the_exact_fits(name):
    """Coverage within the noise of its level or the exact fit's own, and a
    check loss no more than the exact fit's of the same rows at the same
    weights. A band too narrow to hold the rows a fit needs left the first at
    0.81, and least-squares rows served as they were the second at 0.970 and
    the third at 0.944 through the first hours of each session, its check loss
    66% over the exact fit's."""
    k, tau, hl, session = TAILS[name]
    rng = np.random.default_rng(21)
    n = 12_000
    x = rng.standard_normal((n, k))
    e = rng.standard_t(4, n) if k == 10 else rng.standard_normal(n)
    y = 1.0 + x[:, 0] - x[:, 1] + e
    i = np.arange(n)
    t = i.astype(float) if session == 1.0 else (i // session) * 1440.0 + i % session
    clock = np.cumsum(np.minimum(np.diff(t, prepend=t[0]), 240.0))
    out = _fit(_frame(x, y, t=t), k, tau, half_life=hl, clock="t", gap_cap=240.0)
    pred = out["pred_y0"].fill_null(np.nan).to_numpy()
    rows = i[2000:] if session == 1.0 else i[(i >= 2000) & (i % session >= 5) & (i % session < 100)]
    assert np.isfinite(pred[rows]).all()
    cover = np.mean(y[rows] <= pred[rows])
    some = rows[:: len(rows) // 1200]
    exact = _exact(x, y, clock, hl, tau, some)
    theirs = np.mean(y[some] <= exact)
    noise = (tau * (1 - tau) / len(rows)) ** 0.5
    assert min(theirs, tau) - 0.02 < cover < tau + 3 * noise + 0.002, (cover, theirs)
    ours, lps = _loss(y[some] - pred[some], tau), _loss(y[some] - exact, tau)
    assert ours < 1.03 * lps, (ours, lps, cover, theirs)


def _served_line(x, y, tau, at, **kw) -> np.ndarray:
    """The coefficients served after each of the row counts ``at``."""
    out = _fit(_frame(x, y), x.shape[1], tau, **({"max_rows_between_solves": None} | kw))
    return np.array([out["coef"][int(t) - 1].to_list() for t in at])


@pytest.mark.parametrize("tau", [0.5, 0.9])
def test_at_a_long_memory_the_served_line_stays_on_quantregs(tau):
    """No decay, read every 1,000 rows to 20,000: the served intercept is within
    the noise of the exact fit's at every one: 0.4 to 0.5 of its standard errors
    in the median and 1.4 at the worst. A level read from residuals the fit has
    since moved away from drifted from it, by up to 2.6."""
    n, at = 20_000, np.arange(1_000, 20_001, 1_000)
    worst = []
    for seed in range(4):
        rng = np.random.default_rng(100 + seed)
        x = rng.standard_normal((n, 2))
        y = 1.0 + x[:, 0] - 0.5 * x[:, 1] + rng.standard_exponential(n)
        served = _served_line(x, y, tau, at, half_life=float("inf"))
        z = np.column_stack([np.ones(n), x])
        for t, b in zip(at, served, strict=True):
            exact = sm.QuantReg(y[:t], z[:t]).fit(q=tau)
            worst.append(np.abs(b - exact.params) / exact.bse)
    by = np.array(worst).reshape(4, len(at), 3)
    print(f"tau {tau}: intercept median {np.median(by[..., 0]):.3f} worst {by[..., 0].max():.3f}")
    print(f"slopes median {np.median(by[..., 1:]):.3f} worst {by[..., 1:].max():.3f}")
    assert np.median(by[..., 0]) < 0.7, np.median(by[..., 0])
    assert by[..., 0].max() < 2.0, by[..., 0].max()


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("jump", [-20.0, 20.0])
def test_after_a_jump_the_coverage_is_the_new_rows(jump, tau):
    """A level that moves by 20 standard deviations of the noise at row 2,000,
    with no decay. The exact fit of all the rows is on the wrong side for as
    long as the old rows hold the quantile: at the median it covers 0.13 or
    0.86 of rows 4,000 to 6,000. The level is read from the rows since the
    targets showed it wrong, so the served prediction covers ``quantile`` of
    the rows that come."""
    rng = np.random.default_rng(31)
    n = 10_000
    x = rng.standard_normal((n, 2))
    y = 1.0 + x[:, 0] - 0.5 * x[:, 1] + rng.standard_normal(n)
    y[2000:] += jump
    pred = _fit(_frame(x, y), 2, tau, max_rows_between_solves=None)["pred_y0"].to_numpy()
    for lo, hi in [(4_000, 6_000), (6_000, 10_000)]:
        cover = float(np.mean(y[lo:hi] <= pred[lo:hi]))
        print(f"jump {jump:g}, tau {tau}, rows {lo}-{hi}: {cover:.3f}")
        assert abs(cover - tau) < 0.05, (lo, cover)


def test_after_the_slopes_move_the_served_line_comes_to_the_new_rows():
    """The level and both slopes change at row 2,000, with no decay. By row
    14,000 seven rows in eight are the new line's. The slopes still weigh every
    row alike, and the intercept is read from the rows since the targets
    showed it wrong: at the features' mean the served line is nearer to the
    median of the new line than the exact median's fit of all the rows is."""
    n, at, ours, theirs = 14_000, [14_000], [], []
    for seed in range(4):
        rng = np.random.default_rng(200 + seed)
        x = rng.standard_normal((n, 2))
        x[:, 1] = 0.5 * x[:, 0] + np.sqrt(0.75) * x[:, 1]
        old = np.arange(n) < 2_000
        y = np.where(old, 47.0 - 2.0 * x[:, 0] + 4.0 * x[:, 1], 1.0 + 2.0 * x[:, 0] - x[:, 1])
        y += rng.laplace(scale=0.5, size=n)
        served = _served_line(x, y, 0.5, at, half_life=float("inf"))[0]
        exact = sm.QuantReg(y, np.column_stack([np.ones(n), x])).fit(q=0.5)
        ours.append(abs(served[0] - 1.0) / exact.bse[0])
        theirs.append(abs(exact.params[0] - 1.0) / exact.bse[0])
    print("from the new line, in standard errors:", np.round(ours, 1), np.round(theirs, 1))
    assert max(ours) < 5.0 < min(theirs), (ours, theirs)
