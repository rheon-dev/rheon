"""`garch` under a half-life (PLAN 768) against third-party answers.

A decay weighs each learned row's evidence by ``w * 0.5 ** (age /
half_life)``. Four oracles hold it, none sharing the bank's arithmetic:

- **The start** is the maximum of the decayed likelihood of its rows: each
  row's log-likelihood at `arch`'s variance for it (`am.fix`) and scipy's
  normal density, weighted by numpy at the decayed weights and maximised by
  scipy's SLSQP over the bank's set. The start is short of it by at most
  `SHORT_IN_SET` at Kish's count, as an undecayed start is of its own.
- **The running weight and mean square** are Polars' exponentially weighted
  mean with ``adjust=True`` (the mean form with gain ``a = w / W`` is
  exactly it) and numpy's decayed sum of the weights.
- **The true parameters** of a level break: after ``omega`` moves from 0.05
  to 0.20, the decayed fit's variance is nearer the true one than the
  undecayed fit's, which reads the break as persistence, and than
  RiskMetrics' (an exponentially weighted mean square at 0.94).
- **The exact weighted fit** of the whole path (the oracle grid): scipy's
  maximum of the decayed likelihood over every row, at half-lives of 250,
  1,000 and 4,000 rows. The recursion is first-order to it: each
  parameter's gap in the exact fit's spread over the seeds, and ``2 D n /
  W``, the likelihood's gap at Kish's count (the exact fit's own sampling
  gives it a mean of 3), recorded in the oracle ledger.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from arch import arch_model
from scipy.optimize import minimize

import ledger
from rheon import polars as rp
from test_second_opinion_garch import (
    SHORT_IN_SET,
    set_rows,
    simulate,
    weighted_loglik,
    within_set,
)

TIER = "mixed"

#: GARCH(1,1) at persistence 0.98, `test_second_opinion_garch`'s truth.
TRUTH = np.array([0.05, 0.08, 0.90])


def decayed(n: int, half_life: float) -> np.ndarray:
    """Unit rows on a row clock, each weighed by its age at the last."""
    return 0.5 ** (np.arange(n - 1, -1, -1.0) / half_life)


def bank(r: np.ndarray, **kw) -> pl.DataFrame:  # noqa: ANN003
    spec = rp.spec.garch("g", targets=["r"], coef_every=0, **kw)
    return rp.ModelBank([spec]).fit_predict(pl.DataFrame({"r": r})).unnest("g")


def best_weighted(am, rows: np.ndarray, w: np.ndarray, starts: list[np.ndarray]) -> np.ndarray:  # noqa: ANN001
    """scipy's maximum of `Σ w_t l_t` over the bank's set from each start."""
    a, b = set_rows("garch", "normal", rows)
    sw = float(w.sum())

    def nll(x: np.ndarray) -> float:
        return -weighted_loglik(am, rows, w, x) / sw

    best, top = math.inf, None
    for x0 in starts:
        res = minimize(
            nll,
            x0,
            method="SLSQP",
            constraints=[{"type": "ineq", "fun": lambda x: a @ x - b, "jac": lambda x: a}],
            options={"ftol": 1e-15, "maxiter": 1000},
        )
        if within_set(a, b, res.x) and res.fun < best:
            best, top = float(res.fun), np.asarray(res.x)
    assert top is not None
    return top


# --- the start -----------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1])
def test_a_decayed_start_is_the_decayed_likelihoods_optimum(seed):
    """A start of 2,000 rows at a half-life of 1,000: its fit maximises the
    likelihood of its rows weighed by their decay, within `SHORT_IN_SET`
    at Kish's count, and the undecayed fit of the same rows is short of it
    by far more: the decay is read."""
    h = 1000.0
    r = simulate("garch", 2001, seed)
    out = bank(r, warm_rows=2000, half_life=h)
    var = out["var_r"].to_numpy().astype(float)
    assert np.isfinite(var[2000]) and not np.isfinite(var[:2000]).any()
    theta = np.asarray(out["coef"].to_list()[1999], dtype=float)
    rows, w = r[:2000], decayed(2000, h)
    am = arch_model(rows, mean="Zero", vol="GARCH", p=1, q=1, rescale=False)
    unweighted = np.asarray(am.fit(disp="off", options={"maxiter": 1000}).params)
    best = best_weighted(am, rows, w, [theta, unweighted])
    kish = float(w.sum() / np.sum(w * w))
    ours = weighted_loglik(am, rows, w, theta)
    top = weighted_loglik(am, rows, w, best)
    assert (top - ours) * kish <= SHORT_IN_SET, (top - ours) * kish
    assert (top - weighted_loglik(am, rows, w, unweighted)) * kish > 1e-4


# --- the running weight and mean square ---------------------------------------


def test_the_weight_and_the_mean_square_are_the_exponentially_weighted_ones():
    """`weight_sum` on each row is numpy's sum of the weights before it,
    each decayed to the row before it by its age on an irregular clock
    (rule 8: before the row and its own decay); under variance targeting
    the running mean square, read back as ``omega / (1 - alpha - beta)``
    after each row, is Polars' ``ewm_mean(adjust=True)`` of the squared
    returns, to 1e-12."""
    h = 400.0
    n = 4000
    r = simulate("garch", n, 3)
    rng = np.random.default_rng(768)
    t = np.cumsum(rng.choice([0.5, 1.0, 2.0], n))
    w = rng.choice([0.5, 1.0, 3.0], n)
    spec = rp.spec.garch(
        "g", targets=["r"], clock="t", gap_cap=10.0, weight="w", half_life=h, warm_rows=500
    )
    out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"r": r, "t": t, "w": w})).unnest("g")
    got = out["weight_sum"].to_numpy()
    want = np.zeros(n)
    for i in range(1, n):
        want[i] = float(np.sum(w[:i] * 0.5 ** ((t[i - 1] - t[:i]) / h)))
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0.0)

    out = bank(r, variance_targeting=True, half_life=h, warm_rows=500)
    coef = np.array(
        [[math.nan if v is None else v for v in (c or [None] * 3)] for c in out["coef"].to_list()]
    )
    vbar = coef[:, 0] / (1.0 - coef[:, 1] - coef[:, 2])
    ewm = pl.Series(r * r).ewm_mean(half_life=h, adjust=True).to_numpy()
    live = np.isfinite(vbar)
    assert live.sum() > 3000, live.sum()
    np.testing.assert_allclose(vbar[live], ewm[live], rtol=1e-12, atol=0.0)


# --- the true parameters: a level break ---------------------------------------


def simulate_break(n: int, brk: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """GARCH(1,1) at `TRUTH`, `omega` 0.05 -> 0.20 from row `brk` (the long-run
    variance 2.5 -> 10), after 2,000 rows discarded: the returns and each
    row's true variance."""
    rng = np.random.default_rng([768, seed])
    z = rng.standard_normal(n + 2000)
    om, al, be = TRUTH
    s = om / (1.0 - al - be)
    e = 0.0
    r, sig = np.empty(n), np.empty(n)
    for i in range(n + 2000):
        if i - 2000 == brk:
            om = 0.20
        s = om + al * e * e + be * s
        e = math.sqrt(s) * z[i]
        if i >= 2000:
            r[i - 2000], sig[i - 2000] = e, s
    return r, sig


def qlike(s: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Noise-free QLIKE against the true variance: 0 at ``s = sig``."""
    q = sig / s
    return q - np.log(q) - 1.0


def riskmetrics(r: np.ndarray) -> np.ndarray:
    """RiskMetrics' variance before each row: ``s <- 0.94 s + 0.06 e**2``
    from the 0.94-weighted mean square of the first 75 rows."""
    m = min(75, len(r))
    wb = 0.94 ** np.arange(m)
    s = float(np.sum(wb * r[:m] ** 2) / wb.sum())
    out = np.empty(len(r))
    for i, e in enumerate(r):
        out[i] = s
        s = 0.94 * s + 0.06 * e * e
    return out


@pytest.mark.extended(reason="four 12,000-row level-break series, three fits each, 3 s")
def test_after_a_level_break_the_decayed_fit_finds_the_new_variance():
    """Four seeds of 12,000 rows, the break at 6,000: over rows 9,000 on,
    the decayed fit's (half-life 500) mean QLIKE against the true variance
    is under half the undecayed fit's and RiskMetrics' (measured on 40
    seeds in the design: 1.95, 8.73 and 12.1 x1e-3), and its long-run
    variance at the end within 25% of the true 10, where the undecayed
    fit's reads the break as persistence."""
    n, brk = 12_000, 6_000
    dec, und, rm, lr_dec = [], [], [], []
    for seed in range(4):
        r, sig = simulate_break(n, brk, seed)
        tail = slice(9_000, n)
        a = bank(r, half_life=500.0)
        va = a["var_r"].to_numpy().astype(float)
        live = np.isfinite(va[tail])
        assert live.mean() > 0.9, live.mean()
        dec.append(np.mean(qlike(va[tail][live], sig[tail][live])))
        vb = bank(r)["var_r"].to_numpy().astype(float)
        und.append(np.mean(qlike(vb[tail], sig[tail])))
        rm.append(np.mean(qlike(riskmetrics(r)[tail], sig[tail])))
        om, al, be = a["coef"].to_list()[-1]
        lr_dec.append(om / (1.0 - al - be))
    dec_m, und_m, rm_m = (1000 * float(np.mean(x)) for x in (dec, und, rm))
    print(f"QLIKE x1000 after the break: decayed {dec_m:.2f}, undecayed {und_m:.2f}, ")
    print(f"RiskMetrics {rm_m:.2f}; long-run variance {np.round(lr_dec, 2)}")
    assert dec_m < 0.5 * und_m, (dec_m, und_m)
    assert dec_m < 0.5 * rm_m, (dec_m, rm_m)
    assert np.all(np.abs(np.array(lr_dec) / 10.0 - 1.0) < 0.25), lr_dec


# --- back to the start, on a pool of groups -----------------------------------


def test_a_gap_past_the_evidence_goes_back_to_the_start_and_one_short_of_it_does_not():
    """Eight groups on the bank's pool, each a started fit at a half-life of
    500 clock units that meets a gap: four just past the gap at which the
    decayed weight with the next row's falls under ``n_free = 3`` times the
    row's (``W 0.5**(g / h) + 1 < 3``), four just short of it. The first go
    back to their start (``below_warm_rows`` on the rows after), the others
    keep their fit (``not_identified``, a fit held on too little evidence,
    never ``below_warm_rows``); each group alone gives its own rows to the
    bit."""
    h, n, at = 500.0, 2500, 2000
    clock = dict(clock="t", gap_cap=1e9, half_life=h, warm_rows=500, coef_every=0)
    frames, cut = [], {}
    for g in range(8):
        r = simulate("garch", n, 10 + g)
        t = np.arange(n, dtype=float)
        lone = pl.DataFrame({"r": r, "t": t})
        spec = rp.spec.garch("m", targets=["r"], **clock)
        w = rp.ModelBank([spec]).fit_predict(lone.head(at + 1)).unnest("m")["weight_sum"][at]
        # the age whose factor takes W to 2, the row's step of 1 in it: past
        # it by about one unit, or short of it
        g_star = h * math.log2(float(w) / 2.0) - 1.0
        gap = math.floor(g_star) + 1.0 if g < 4 else math.floor(g_star) - 1.0
        t[at:] += gap
        frames.append(pl.DataFrame({"r": r, "t": t, "grp": [g] * n}))
        cut[g] = g < 4
    df = pl.concat(frames)
    spec = rp.spec.garch("m", targets=["r"], group="grp", **clock)
    out = rp.ModelBank([spec]).fit_predict(df)
    for g in range(8):
        mine = out.filter(pl.col("grp") == g)["m"].struct.unnest()
        alone = (
            rp.ModelBank([rp.spec.garch("m", targets=["r"], **clock)])
            .fit_predict(frames[g].drop("grp"))["m"]
            .struct.unnest()
        )
        assert mine.equals(alone), g
        assert mine["coef"][at - 1] is not None, g  # started before the gap
        why = mine["withheld_reason"].cast(pl.String).to_list()[at + 1 : at + 50]
        if cut[g]:
            assert all(w == "below_warm_rows" for w in why), (g, why[:5])
        else:
            assert "below_warm_rows" not in why, (g, why[:5])


# --- the oracle grid: the recursion against the exact weighted fit -------------

#: The half-lives of the grid, in rows.
GRID_HALF_LIVES = (250.0, 1000.0, 4000.0)
GRID_ROWS = 12_000
GRID_SEEDS = range(40)


def _guard_outputs() -> list:
    """The bank's decayed variances on two of the grid's series at each
    half-life, 4,000 rows: the library's outputs on the grid's inputs, with
    no oracle in them (`tests/ledger.py`)."""
    return [
        bank(simulate("garch", 4_000, s), warm_rows=1000, half_life=h)["var_r"].to_numpy()
        for h in GRID_HALF_LIVES
        for s in (0, 1)
    ]


ledger.guard("decay_grids", _guard_outputs, oracles=["arch", "scipy"])


def recursion_against_exact(h: float, seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    """One series: the recursion's parameters after its last row, the exact
    weighted fit's, and ``2 D n / W`` between them."""
    r = simulate("garch", GRID_ROWS, seed)
    out = bank(r, warm_rows=1000, half_life=h)
    rec = np.asarray(out["coef"].to_list()[-1], dtype=float)
    w = decayed(GRID_ROWS, h)
    am = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, rescale=False)
    exact = best_weighted(am, r, w, [rec, TRUTH])
    kish = float(w.sum() ** 2 / np.sum(w * w))
    d = weighted_loglik(am, r, w, exact) - weighted_loglik(am, r, w, rec)
    return rec, exact, 2.0 * d * kish / float(w.sum())


@pytest.mark.oracle_grid(reason="40 seeds at three half-lives, 12,000 rows, an exact fit each")
@pytest.mark.parametrize("h", GRID_HALF_LIVES)
def test_the_decayed_recursion_is_the_exact_weighted_fit_to_first_order(h):
    """Forty seeds: each parameter's RMS gap from the exact weighted fit at
    most one of the exact fit's own spread about the truth (the design's
    reading: 0.27 to 0.73), and ``2 D n / W``'s 90th percentile at most
    1.5 (the exact fit's own sampling: a mean of 3)."""
    got = [recursion_against_exact(h, s) for s in GRID_SEEDS]
    rec = np.array([g[0] for g in got])
    exact = np.array([g[1] for g in got])
    d2 = np.array([g[2] for g in got])
    spread = np.sqrt(np.mean((exact - TRUTH) ** 2, axis=0))
    gap = np.abs(rec - exact) / spread
    rms = np.sqrt(np.mean(gap**2, axis=0))
    print(f"h={h:g}: RMS gap {np.round(rms, 3)}, 2Dn/W median {np.median(d2):.3f}")
    ledger.record("decay_grids", f"h{h:g}_gap_sd", gap.max(axis=1))
    ledger.record("decay_grids", f"h{h:g}_d2", d2)
    assert np.all(rms <= 1.0), rms
    assert np.percentile(d2, 90) <= 1.5, np.percentile(d2, 90)
