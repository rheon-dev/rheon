"""`garch` against `arch` (task 492): the online estimator, through the bank,
against `arch`'s batch fit of the same rows.

Each simulated series is fitted twice: by the bank, one row at a time, and
by `arch`'s maximum likelihood on all its rows. Four quantities compare
them, each a seed's:

- **the gap** of each parameter, in `arch`'s (robust) standard errors, and
  whether every one is within 2;
- **D**, the likelihood-ratio gap at the last row, `l_n(θ_arch) -
  l_n(θ_online)`, both by `arch`'s own likelihood (`am.fix`). `2D` is the
  squared distance of the online estimate from the batch fit in the batch
  fit's own metric, whose sampling error has `E[2D] = k`;
- **the out-of-sample excess**, the log-likelihood `arch`'s in-sample path
  gains over the bank's out-of-sample variances on the rows after the start,
  against its expected size `T = (k/2)(ln(n/n0) + 1)` for `k` parameters
  fitted by likelihood after a start of `n0` rows (the prequential `(k/2) ln
  n` and the batch fit's in-sample optimism);
- at 100,000 rows, for the forms with a free `omega`, D and the gap again:
  the recursive estimate agrees with the batch fit to first order, so both
  fall as the rows grow. The ratio of the median gap at 100,000 rows to
  that at 10,000 is reported, not held: its spread over 50 seeds is 0.06 to
  0.13, and after a 2,000-row start its expected value lies between 0.49
  (the martingale term) and 0.77 (the bias term).

The bounds, each from a 50-seed grid of the build (study 492, the review
of 2026-11-21): count floors four seeds under the measurement; the excess's
median at most 1.5 T and every seed's at most 4 T; D's 90th percentile at
most `chi2_k(0.95)/2`, the batch fit's own 95% region; at 100,000 rows the
median D at most `k/32` and its 90th percentile at most `k/8` (a quarter and
a half of one batch sampling deviation), and the median gap at most 0.25 SE.

The variance-targeted form is another estimand, held to `arch`'s targeted
fit (`arch`'s own `GARCH` with `omega = v_T (1 - alpha - beta)`): the 2 SE
count, the median gap at most 0.5 SE (the Huber clip alone costs about
0.24), D's 90th percentile at most 3.0, and in place of the excess bound
the excess over that of an expanding-window targeted refit (the batch
targeted fit of each prefix, every 100 rows, its level the running mean
square, forecasting out of sample): median at most 1 nat, every seed at
most 6. It owes no shrinkage with the rows.

The t truths have `nu = 6`, so the returns' fourth moment is finite and the
standard errors exist. EGARCH is held at the study's truth, `beta = 0.97`,
and at `beta = 0.985`, where the stricter invertibility guards bind.

**The start itself** (PLAN 548, STUDY-549) is held to `arch` on its own
rows: its fit scored by `arch`'s likelihood (`am.fix`) against the best
over the bank's own set (`arch`'s fits the set holds, and scipy's SLSQP on
`arch`'s likelihood over the set), at starts of 500, 1,000 and 2,000 rows,
on these truths and on persistence-0.90 ones (`LO`). At 1,000 and 2,000
rows no start may be short of it by more than 1e-6 nats, the cut on the
gain the start's Newton step predicts inside the set. A start short of
`arch`'s own fit by more is one whose `arch` fit the set does not hold: a
fit on a face of the set (a persistence at its margin) is stepped from at
its optimum over the set, where `arch`'s optimum lies outside it. At 500 rows a
start can converge to a lower local maximum the grid's best point chose
(2 of 650 short by more than 0.01 nats, at most one a cell), held at two a
cell. A start waits until its likelihood-ratio statistic against constant
variance reaches chi-squared for its restrictions (2 for `garch`, 3 for
`gjr`, `egarch` and `figarch`) at its try's share of the level 0.001 spent
over the tries, 0.0005 at the first; that wait is held to
`arch`'s own test, its GARCH fit against its `ConstantVariance` fit, and
withholds no 2,000-row start of these truths.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from arch import arch_model
from arch.univariate import FIGARCH, GARCH, Normal, ZeroMean
from arch.univariate import recursions as arch_rec
from arch.univariate.distribution import SkewStudent, StudentsT
from arch.univariate.recursions import figarch_weights
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.stats import chi2, norm

import ledger
from rheon import polars as rp

TIER = "mixed"

LN_2PI = math.log(2.0 * math.pi)
N0 = 2000
#: (vol, dist, the truth, k)
FORMS = {
    "garch": ("garch", "normal", (0.05, 0.08, 0.90), 3),
    "gjr": ("gjr", "normal", (0.03, 0.05, 0.10, 0.87), 4),
    "egarch": ("egarch", "normal", (0.0, 0.15, -0.08, 0.97), 4),
    "egarch_985": ("egarch", "normal", (0.0, 0.15, -0.08, 0.985), 4),
    "garch_t": ("garch", "t", (0.05, 0.08, 0.90), 4),
    "garch_skewt": ("garch", "skewt", (0.05, 0.08, 0.90), 5),
    "gjr_t": ("gjr", "t", (0.03, 0.05, 0.10, 0.87), 5),
    "figarch": ("figarch", "normal", (0.03, 0.2, 0.4, 0.5), 4),
}
SHAPE = {"normal": (), "t": (6.0,), "skewt": (6.0, -0.2)}
#: The persistence-0.90 truths: (vol, dist, the truth).
LO = {
    "garch": ("garch", "normal", (0.10, 0.10, 0.80)),
    "gjr": ("gjr", "normal", (0.10, 0.05, 0.10, 0.80)),
    "egarch": ("egarch", "normal", (0.0, 0.20, -0.10, 0.90)),
    "garch_t": ("garch", "t", (0.10, 0.10, 0.80)),
    "garch_skewt": ("garch", "skewt", (0.10, 0.10, 0.80)),
    "gjr_t": ("gjr", "t", (0.10, 0.05, 0.10, 0.80)),
}
#: The likelihood-ratio statistic's cut at a start's first try, every
#: test of it here: chi-squared for the restrictions constant variance puts
#: on each process, at the first try's share of the level 0.001 the bank
#: spends over its tries, `0.001 / (j (j + 1))` at the `j`-th.
FIRST_TRY_LEVEL = 0.001 / 2.0
LR_CUT = {"garch": float(chi2.isf(FIRST_TRY_LEVEL, 2)), "gjr": float(chi2.isf(FIRST_TRY_LEVEL, 3))}
LR_CUT["egarch"] = LR_CUT["figarch"] = LR_CUT["gjr"]
ABS_Z = math.sqrt(2.0 / math.pi)


def innovations(dist: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if dist == "normal":
        return rng.standard_normal(n)
    if dist == "t":
        return rng.standard_t(6.0, n) * math.sqrt(4.0 / 6.0)
    return np.asarray(SkewStudent(seed=rng).simulate(list(SHAPE["skewt"]))(n))


def simulate(form: str, n: int, seed: int) -> np.ndarray:
    """The form's process at its truth, after 1,000 rows discarded (3,000
    for FIGARCH, whose lags reach 1,000 back), its innovations seeded by the
    form and the seed."""
    vol, dist, th, _ = FORMS[form]
    rng = np.random.default_rng([492, sorted(FORMS).index(form), seed])
    burn = 3000 if vol == "figarch" else 1000
    z = innovations(dist, n + burn, rng)
    out = np.empty(n + burn)
    if vol == "figarch":
        lam = figarch_weights(np.array(th[1:]), 1, 1, 1000)[::-1]
        w = th[0] / (1.0 - th[3])
        x2 = np.full(1000 + n + burn, w / (1.0 - lam.sum()))
        for t in range(n + burn):
            out[t] = math.sqrt(w + float(lam @ x2[t : t + 1000])) * z[t]
            x2[1000 + t] = out[t] * out[t]
    elif vol == "egarch":
        om, a, g, b = th
        lv, zp = om / (1.0 - b), 0.0
        for t in range(n + burn):
            lv = om + a * (abs(zp) - ABS_Z) + g * zp + b * lv
            out[t] = math.exp(0.5 * lv) * z[t]
            zp = z[t]
    else:
        gjr = vol == "gjr"
        om, a, g, b = th if gjr else (th[0], th[1], 0.0, th[2])
        s = om / (1.0 - a - 0.5 * g - b)
        e = 0.0
        for t in range(n + burn):
            s = om + (a + (g if e < 0 else 0.0)) * e * e + b * s
            e = math.sqrt(s) * z[t]
            out[t] = e
    return out[burn:]


def simulate_lo(form: str, n: int, seed: int) -> np.ndarray:
    """A persistence-0.90 truth (`LO`), after 1,000 rows discarded, its
    innovations seeded by the form and the seed."""
    vol, dist, th = LO[form]
    rng = np.random.default_rng([549, sorted(LO).index(form), seed])
    z = innovations(dist, n + 1000, rng)
    out = np.empty(n + 1000)
    if vol == "egarch":
        om, a, g, b = th
        lv, zp = om / (1.0 - b), 0.0
        for t in range(n + 1000):
            lv = om + a * (abs(zp) - ABS_Z) + g * zp + b * lv
            out[t] = math.exp(0.5 * lv) * z[t]
            zp = z[t]
    else:
        om, a, g, b = th if vol == "gjr" else (th[0], th[1], 0.0, th[2])
        s, e = om / (1.0 - a - 0.5 * g - b), 0.0
        for t in range(n + 1000):
            s = om + (a + (g if e < 0 else 0.0)) * e * e + b * s
            e = math.sqrt(s) * z[t]
            out[t] = e
    return out[1000:]


def arch_model_of(form: str, r: np.ndarray):  # noqa: ANN201
    vol, dist, _, _ = FORMS[form]
    if vol == "figarch":
        return ZeroMean(
            r, volatility=FIGARCH(p=1, q=1, truncation=1000), distribution=Normal(), rescale=False
        )
    kw = {"garch": dict(vol="GARCH", p=1, o=0, q=1), "gjr": dict(vol="GARCH", p=1, o=1, q=1)}.get(
        vol, dict(vol="EGARCH", p=1, o=1, q=1)
    )
    return arch_model(r, mean="Zero", dist=dist, rescale=False, **kw)


def bank_run(form: str, r: np.ndarray, targeting: bool = False):  # noqa: ANN201
    """The bank's variances and its parameters before each row (those
    reported after the row before), and its parameters at the end."""
    vol, dist, _, _ = FORMS[form]
    spec = rp.spec.garch(
        "g", targets=["r"], vol=vol, dist=dist, variance_targeting=targeting, coef_every=0
    )
    out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"r": r})).unnest("g")
    pred = out["var_r"].to_numpy().astype(float)
    coef = out["coef"].to_list()
    before = [None] + coef[:-1]
    return pred, before, np.asarray(coef[-1], dtype=float)


def row_loglik(dist: str, r: np.ndarray, s: np.ndarray, shape) -> np.ndarray:  # noqa: ANN001
    """Each row's log-likelihood under `arch`'s densities."""
    if dist == "normal":
        return -0.5 * (LN_2PI + np.log(s) + r * r / s)
    d = StudentsT() if dist == "t" else SkewStudent()
    return np.asarray(d.loglikelihood(np.asarray(shape, dtype=float), r, s, individual=True))


def compare(form: str, r: np.ndarray) -> dict:
    """One series' gap, D and out-of-sample excess against `arch`."""
    vol, dist, _, k = FORMS[form]
    am = arch_model_of(form, r)
    res = am.fit(disp="off", options={"maxiter": 1000})
    bp, se = np.asarray(res.params), np.asarray(res.std_err)
    path = np.asarray(res.conditional_volatility) ** 2
    pred, before, fin = bank_run(form, r)
    gap = (fin - bp) / se
    n0 = int(np.argmax(np.isfinite(pred)))
    m = len(SHAPE[dist])
    ka = len(bp) - m
    arch_rows = row_loglik(dist, r[n0:], path[n0:], bp[ka:])
    if m:
        online = np.array(
            [
                row_loglik(dist, r[t : t + 1], pred[t : t + 1], before[t][ka:])[0]
                for t in range(n0, len(r))
            ]
        )
    else:
        online = row_loglik(dist, r[n0:], pred[n0:], ())
    excess = float(np.sum(arch_rows - online))
    n = len(r)
    return {
        "gap": gap,
        "within2": bool(np.all(np.abs(gap) <= 2.0)),
        "D": float(res.loglikelihood - am.fix(fin).loglikelihood),
        "excess": excess,
        "T": (k / 2.0) * (math.log(n / n0) + 1.0),
        "k": k,
    }


# --- the essentials: two seeds a form ---------------------------------------


@pytest.mark.parametrize("form", sorted(FORMS))
def test_two_seeds_a_form_are_arch_to_first_order(form):
    """Each of two seeds at 10,000 rows: every parameter within 2.5 of
    `arch`'s standard errors, D inside the batch fit's 95% region, the
    out-of-sample excess within 4 T."""
    for seed in (0, 1):
        c = compare(form, simulate(form, 10_000, seed))
        assert np.max(np.abs(c["gap"])) <= 2.5, (form, seed, c["gap"])
        assert c["D"] <= chi2.ppf(0.95, c["k"]) / 2.0, (form, seed, c["D"])
        assert c["excess"] <= 4.0 * c["T"], (form, seed, c["excess"], c["T"])


# --- the grids: 50 seeds a form ----------------------------------------------
#
# Each grid runs thousands of `arch` fits, minutes a case, so they are the
# oracle tier (`oracle_grid`), which CI shards and the ledger holds
# (`oracles.toml`): marked `extended`, they ran in every leg of every
# workflow that runs the full tier, and under Intel SDE's emulation, and no
# ledger ratcheted their numbers (PLAN 578j, CI-1).


def _guard_outputs() -> list:
    """The bank's variances, two seeds a form at 2,000 rows, and a targeted
    form's: the library's outputs on the grids' inputs, with no `arch` in
    them (`tests/ledger.py`)."""
    out = [
        bank_run(form, simulate(form, 2_000, seed))[0] for form in sorted(FORMS) for seed in (0, 1)
    ]
    out.append(bank_run("garch", simulate("garch", 2_000, 0), targeting=True)[0])
    # the default start on the persistent truths
    for form in sorted(PERSISTENT):
        vol, dist, _ = PERSISTENT[form]
        spec = rp.spec.garch("g", targets=["r"], vol=vol, dist=dist, coef_every=0)
        frame = pl.DataFrame({"r": simulate_persistent(form, 4_000, 0)})
        out.append(rp.ModelBank([spec]).fit_predict(frame).unnest("g")["var_r"].to_numpy())
    return out


ledger.guard("arch_grids", _guard_outputs, oracles=["arch"])

SEEDS = range(50)
#: Within 2 SE on every parameter: measured 50 of 50 on every form (both
#: EGARCH truths included); the floors are four seeds under.
FLOOR = 46


@pytest.mark.oracle_grid(reason="50 seeds a form at 10,000 rows, an arch fit each")
@pytest.mark.parametrize("form", sorted(FORMS))
def test_fifty_seeds_a_form_against_arch(form):
    cs = [compare(form, simulate(form, 10_000, s)) for s in SEEDS]
    k = cs[0]["k"]
    within = sum(c["within2"] for c in cs)
    ratio = np.array([c["excess"] / c["T"] for c in cs])
    d = np.array([c["D"] for c in cs])
    ledger.record("arch_grids", f"{form}_excess_over_t", ratio)
    ledger.record("arch_grids", f"{form}_d", d)
    ledger.record("arch_grids", f"{form}_gap_se", [np.max(np.abs(c["gap"])) for c in cs])
    assert within >= FLOOR, (form, within)
    assert np.median(ratio) <= 1.5, (form, np.median(ratio))
    assert ratio.max() <= 4.0, (form, ratio.max())
    assert np.percentile(d, 90) <= chi2.ppf(0.95, k) / 2.0, (form, np.percentile(d, 90))


#: The forms with a free `omega` held at 100,000 rows.
FREE = sorted(f for f in FORMS if f != "egarch_985")


@pytest.mark.oracle_grid(reason="50 seeds a form at 100,000 rows, two arch fits each")
@pytest.mark.parametrize("form", FREE)
def test_at_100k_rows_the_free_forms_are_the_batch_fit(form):
    """At 100,000 rows: median D at most k/32, its 90th percentile at most
    k/8, the median gap at most 0.25 SE. The ratio of the median gap to its
    value at 10,000 rows (the first 10,000 of the same series) is printed."""
    big, small = [], []
    for s in SEEDS:
        r = simulate(form, 100_000, s)
        big.append(compare(form, r))
        small.append(compare(form, r[:10_000]))
    k = big[0]["k"]
    d = np.array([c["D"] for c in big])
    g = np.median(np.abs(np.array([c["gap"] for c in big])))
    g10 = np.median(np.abs(np.array([c["gap"] for c in small])))
    print(f"{form}: median |gap| {g10:.3f} at 10k, {g:.3f} at 100k, ratio {g / g10:.2f}")
    ledger.record("arch_grids", f"{form}_d_100k", d)
    ledger.record("arch_grids", f"{form}_gap_se_100k", [np.median(np.abs(c["gap"])) for c in big])
    assert np.median(d) <= k / 32.0, (form, np.median(d))
    assert np.percentile(d, 90) <= k / 8.0, (form, np.percentile(d, 90))
    assert g <= 0.25, (form, g)


# --- variance targeting -------------------------------------------------------

VT_TRUTH = (0.02, 0.08, 0.90)


def vt_process():  # noqa: ANN201
    """`arch`'s GARCH(1,1) with `omega` targeted at the mean square of the
    rows it fits: two free parameters."""

    class VTGarch(GARCH):
        def __init__(self) -> None:
            super().__init__(p=1, o=0, q=1)
            self._num_params = 2
            self._name = "VT-GARCH"

        def compute_variance(self, parameters, resids, sigma2, backcast, var_bounds):  # noqa: ANN001, ANN201
            parameters, resids, backcast, var_bounds = self._check_compute_variance(
                parameters, resids, sigma2, backcast, var_bounds
            )
            a, b = float(parameters[0]), float(parameters[1])
            full = np.array([float(np.mean(resids**2)) * (1.0 - a - b), a, b])
            arch_rec.garch_recursion(
                full,
                resids**2,
                np.sign(resids),
                sigma2,
                1,
                0,
                1,
                resids.shape[0],
                backcast,
                var_bounds,
            )
            return sigma2

        def bounds(self, resids):  # noqa: ANN001, ANN201
            return [(0.0, 1.0), (0.0, 1.0)]

        def constraints(self):  # noqa: ANN201
            return np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]), np.array([0.0, 0.0, -1.0])

        def starting_values(self, resids):  # noqa: ANN001, ANN201
            return np.array([0.08, 0.90])

        def parameter_names(self) -> list[str]:
            return ["alpha[1]", "beta[1]"]

    return VTGarch()


def vt_simulate(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng([492, 99, seed])
    om, a, b = VT_TRUTH
    s, e, out = om / (1 - a - b), 0.0, np.empty(n + 1000)
    for t, z in enumerate(rng.standard_normal(n + 1000)):
        s = om + a * e * e + b * s
        e = math.sqrt(s) * z
        out[t] = e
    return out[1000:]


def backcast(r2: np.ndarray) -> float:
    w = 0.94 ** np.arange(min(75, len(r2)))
    return float(np.sum(r2[: len(w)] * w) / w.sum())


def vt_path(om: float, a: float, b: float, r2: np.ndarray, b0: float) -> np.ndarray:
    x = np.empty_like(r2)
    x[0] = om + a * b0 + b * b0
    x[1:] = om + a * r2[:-1]
    return lfilter([1.0], [1.0, -b], x)


def vt_prefix_fit(r2: np.ndarray, b0: float, x0) -> tuple[float, float]:  # noqa: ANN001
    """The targeted likelihood of a prefix, maximized by scipy: the
    definition by hand, the optimizer the library's."""
    v = float(r2.mean())

    def f(p):  # noqa: ANN001, ANN202
        a, b = p
        if a < 0 or b < 0 or a + b >= 1:
            return 1e9
        s = vt_path(v * (1 - a - b), a, b, r2, b0)
        return 0.5 * float(np.mean(np.log(s) + r2 / s))

    best = None
    for st in (x0, (0.08, 0.90)):
        r = minimize(
            f, st, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-13, maxiter=2000)
        )
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0]), float(best.x[1])


def vt_compare(seed: int, n: int = 10_000) -> dict:
    r = vt_simulate(n, seed)
    am = arch_model(r, mean="Zero", vol="GARCH", dist="normal", rescale=False)
    am.volatility = vt_process()
    res = am.fit(disp="off", cov_type="robust")
    ab, se = np.asarray(res.params)[:2], np.asarray(res.std_err)[:2]
    pred, _, fin = bank_run("garch", r, targeting=True)
    r2 = r * r
    b0 = backcast(r2)
    vt = float(r2.mean())
    path = vt_path(vt * (1 - ab.sum()), ab[0], ab[1], r2, b0)
    n0 = int(np.argmax(np.isfinite(pred)))

    def lrow(s: np.ndarray) -> np.ndarray:
        return -0.5 * (np.log(s) + r2[n0:] / s)

    excess = float(np.sum(lrow(path[n0:]) - lrow(pred[n0:])))
    # The expanding-window targeted refit: every 100 rows the batch targeted
    # fit of the prefix, the level the running mean square, out of sample.
    vbar = np.cumsum(r2) / np.arange(1, n + 1)
    ref = np.full(n, np.nan)
    cur, x0 = None, (0.08, 0.90)
    for c in range(n0, n, 100):
        a, b = vt_prefix_fit(r2[:c], b0, x0)
        x0 = (a, b)
        s = vt_path(r2[:c].mean() * (1 - a - b), a, b, r2[: c + 1], b0)[c] if cur is None else cur
        for t in range(c, min(c + 100, n)):
            if t > c or cur is not None:
                s = vbar[t - 1] * (1 - a - b) + a * r2[t - 1] + b * s
            ref[t] = s
        cur = s
    over_ref = float(np.sum(lrow(path[n0:]) - lrow(ref[n0:])))
    return {
        "gap": (fin[1:3] - ab) / se,
        "D": float(res.loglikelihood - am.fix(fin[1:3]).loglikelihood),
        "excess_over_refit": excess - over_ref,
    }


def test_the_targeted_form_is_arch_targeted_fit_on_two_seeds():
    for seed in (0, 1):
        c = vt_compare(seed)
        assert np.max(np.abs(c["gap"])) <= 2.0, (seed, c["gap"])
        assert c["D"] <= 3.0, (seed, c["D"])
        assert c["excess_over_refit"] <= 6.0, (seed, c["excess_over_refit"])


@pytest.mark.oracle_grid(reason="50 seeds at 10,000 rows, an arch fit and 80 prefix refits each")
def test_fifty_seeds_of_the_targeted_form():
    cs = [vt_compare(s) for s in SEEDS]
    within = sum(bool(np.all(np.abs(c["gap"]) <= 2.0)) for c in cs)
    gaps = np.abs(np.array([c["gap"] for c in cs]))
    d = np.array([c["D"] for c in cs])
    over = np.array([c["excess_over_refit"] for c in cs])
    ledger.record("arch_grids", "targeted_gap_se", gaps.max(axis=1))
    ledger.record("arch_grids", "targeted_d", d)
    ledger.record("arch_grids", "targeted_excess_over_refit", over)
    assert within >= FLOOR, within
    assert np.median(gaps) <= 0.5, np.median(gaps)
    assert np.percentile(d, 90) <= 3.0, np.percentile(d, 90)
    assert np.median(over) <= 1.0, np.median(over)
    assert over.max() <= 6.0, over.max()


# --- the start against arch on its own rows (PLAN 548) -----------------------


def vol_dist(truth: str, form: str) -> tuple[str, str]:
    return FORMS[form][:2] if truth == "hi" else LO[form][:2]


def series_of(truth: str, form: str, n: int, seed: int) -> np.ndarray:
    return simulate(form, n, seed) if truth == "hi" else simulate_lo(form, n, seed)


#: The bank's set for each process, `A θ ≥ b` over its parameters, as the
#: library states it (its `garch_set`, `gjr_set`, `egarch_set` and
#: `figarch_set`): `ω` at least `1e-6` of the rows' mean square (EGARCH's
#: free), the persistence at most `1 - 1e-4`, EGARCH's box `0 ≤ α ≤ 1`,
#: `|γ| ≤ 1` (its news term may dip below 0, as `arch`'s may), FIGARCH's
#: weights all nonnegative. Each row is `(a, b)`; `F` stands for the floor
#: on `ω`.
F = "floor"
MARGIN = 1e-4
SETS: dict[str, list[tuple[tuple[float, ...], float | str]]] = {
    "garch": [((1, 0, 0), F), ((0, 1, 0), 0.0), ((0, 0, 1), 0.0), ((0, -1, -1), MARGIN - 1)],
    "gjr": [
        ((1, 0, 0, 0), F),
        ((0, 1, 0, 0), 0.0),
        ((0, 1, 1, 0), 0.0),
        ((0, 0, 0, 1), 0.0),
        ((0, -1, -0.5, -1), MARGIN - 1),
    ],
    "egarch": [
        ((0, 1, 0, 0), 0.0),
        ((0, -1, 0, 0), -1.0),
        ((0, 0, 1, 0), -1.0),
        ((0, 0, -1, 0), -1.0),
        ((0, 0, 0, 1), 0.0),
        ((0, 0, 0, -1), MARGIN - 1),
    ],
    "figarch": [
        ((1, 0, 0, 0), F),
        ((0, 1, 0, 0), 0.0),
        ((0, 0, 1, 0), 0.0),
        ((0, 0, -1, 0), MARGIN - 1),
        ((0, -2, -1, 0), -1.0),
        ((0, 0, 0, 1), 0.0),
        ((0, 1, 1, -1), 0.0),
    ],
}
#: A t's shape, held to the library's range beside the process: `ν` in
#: [2.05, 300], `λ` within 0.99.
SHAPE_RANGE = [(2.05, 300.0), (-0.99, 0.99)]


def set_rows(vol: str, dist: str, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The bank's set for `vol` with `dist`'s shape on rows `r`, as `A θ ≥ b`."""
    k = len(SETS[vol][0][0])
    m = len(SHAPE[dist])
    floor = 1e-6 * float(np.mean(r * r))
    a, b = [], []
    for row, rhs in SETS[vol]:
        a.append([*row, *([0.0] * m)])
        b.append(floor if rhs == F else float(rhs))
    for j, (lo, hi) in enumerate(SHAPE_RANGE[:m]):
        for sign, bound in ((1.0, lo), (-1.0, -hi)):
            row = [0.0] * (k + m)
            row[k + j] = sign
            a.append(row)
            b.append(bound)
    return np.array(a, dtype=float), np.array(b)


def within_set(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> bool:
    """Whether an optimizer's `x` is in the set `A θ ≥ b`, a face included:
    a fit on a face lands on either side of it by its optimizer's last
    steps, `1e-10` of the bound at most (SLSQP's, and `arch`'s, which is
    SLSQP), and which side differs by platform."""
    return bool(np.all(a @ x - b >= -1e-10 * (1.0 + np.abs(b))))


def best_in_set(am, a: np.ndarray, b: np.ndarray, starts: list[np.ndarray]) -> float:  # noqa: ANN001
    """The largest of `arch`'s likelihood over the bank's set, `A θ ≥ b`, by
    scipy's SLSQP from each start: `arch` computes the likelihood, scipy
    the constrained optimum, and neither shares the bank's arithmetic. A
    start the set does not hold is moved into it first, along SLSQP's own
    way to feasibility."""

    def nll(x: np.ndarray) -> float:
        v = float(am.fix(x).loglikelihood)
        return -v if math.isfinite(v) else 1e12

    best = -math.inf
    for x0 in starts:
        res = minimize(
            nll,
            x0,
            method="SLSQP",
            constraints=[{"type": "ineq", "fun": lambda x: a @ x - b, "jac": lambda x: a}],
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        if within_set(a, b, res.x):
            best = max(best, -float(res.fun))
    return best


def start_of(truth: str, form: str, r: np.ndarray, start: int) -> dict:
    """The bank's start on `r` with `warm_rows=start`: the reason its first
    fit gave the row after it, the row it first reported on, and, where it
    reported, its fit against the best on the start's own rows by `arch`'s
    likelihood: `short`, `arch`'s own fits (from its default start and from
    the start's fit) less the start's fit; `short_in_set`, the best over the
    bank's set (those of `arch`'s fits the set holds, and scipy's SLSQP over
    the set from the start's fit and from each of `arch`'s) less the start's
    fit; and whether `arch`'s best fit is in the bank's set."""
    vol, dist = vol_dist(truth, form)

    def model(rows: np.ndarray):  # noqa: ANN202
        return arch_model_of(form, rows) if truth == "hi" else lo_model(form, rows)

    return start_against_arch(vol, dist, r, start, model)


def plain_model(vol: str, dist: str):  # noqa: ANN201
    """`arch`'s model of a GARCH, GJR or EGARCH with zero mean."""
    kw = {"garch": dict(vol="GARCH", p=1, o=0, q=1), "gjr": dict(vol="GARCH", p=1, o=1, q=1)}.get(
        vol, dict(vol="EGARCH", p=1, o=1, q=1)
    )
    return lambda rows: arch_model(rows, mean="Zero", dist=dist, rescale=False, **kw)


def start_against_arch(vol: str, dist: str, r: np.ndarray, start: int | None, model) -> dict:  # noqa: ANN001
    """[`start_of`]'s comparison for any form, `model` making `arch`'s model
    of the start's rows; `start` the spec's `warm_rows`, or `None` for the
    default, whose first try is at 64 rows."""
    kw = {} if start is None else {"warm_rows": start}
    spec = rp.spec.garch("g", targets=["r"], vol=vol, dist=dist, coef_every=0, **kw)
    out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"r": r})).unnest("g")
    var = out["var_r"].to_numpy().astype(float)
    reason = out["withheld_reason"].cast(pl.String).to_list()
    first = start or 64
    got = {"first": reason[first], "n0": None, "short": None}
    if not np.isfinite(var).any():
        return got
    n0 = int(np.argmax(np.isfinite(var)))
    # A try that does not start keeps its rows, and the next comes once as
    # many new rows have come as it held: tries at the first try's rows
    # times a power of two, each on every row so far while
    # `max_state_bytes` holds them (past 16,000 rows at the default for
    # every form here).
    assert n0 % first == 0 and (n0 // first) & (n0 // first - 1) == 0, (vol, dist, first, n0)
    rows = r[:n0]
    theta = np.asarray(out["coef"].to_list()[n0 - 1], dtype=float)
    am = model(rows)
    ours = float(am.fix(theta).loglikelihood)
    fits = [
        np.asarray(am.fit(disp="off", starting_values=sv, options={"maxiter": 1000}).params)
        for sv in (None, theta)
    ]
    lls = [float(am.fix(f).loglikelihood) for f in fits]
    a, b = set_rows(vol, dist, rows)
    held = [ll for f, ll in zip(fits, lls, strict=True) if np.all(a @ f - b >= 0.0)]
    in_set = max([*held, best_in_set(am, a, b, [theta, *fits])])
    top = int(np.argmax(lls))
    got.update(
        n0=n0,
        theta=theta,
        short=max(lls) - ours,
        short_in_set=in_set - ours,
        arch_in_set=bool(np.all(a @ fits[top] - b >= 0.0)),
    )
    return got


def lo_model(form: str, r: np.ndarray):  # noqa: ANN201
    vol, dist, _ = LO[form]
    kw = {"garch": dict(vol="GARCH", p=1, o=0, q=1), "gjr": dict(vol="GARCH", p=1, o=1, q=1)}.get(
        vol, dict(vol="EGARCH", p=1, o=1, q=1)
    )
    return arch_model(r, mean="Zero", dist=dist, rescale=False, **kw)


#: Every truth a start is held on: (the truth set, the form).
STARTS = [("hi", f) for f in sorted(FORMS)] + [("lo", f) for f in sorted(LO)]


#: How far a start the bank steps from may fall short of the best fit over
#: its own set, in nats: the cut on the gain its Newton step predicts inside
#: the set. A start steps only once that gain, at Kish's count (the rows'
#: count at unit weights), is at most 1e-6 nats, and that gain is the
#: shortfall to the optimum over the set where the likelihood is quadratic
#: about it, as it is near any optimum it has a positive definite curvature
#: at.
SHORT_IN_SET = 1e-6


@pytest.mark.parametrize(("truth", "form"), STARTS)
def test_the_default_start_is_arch_fit_of_its_rows(truth, form):
    """Seed 0 of each truth at the default start of 2,000 rows: its first fit
    does not wait on the evidence, and the fit it reports from (the first, or
    a later try on twice or four times the rows) is short of the best over
    the bank's set, by `arch`'s likelihood, by at most `SHORT_IN_SET`; where
    it is short of `arch`'s own fit by more, `arch`'s lies outside the set."""
    got = start_of(truth, form, series_of(truth, form, 8001, 0), 2000)
    assert got["first"] != "not_identified", (truth, form)
    assert got["short"] is not None, (truth, form, got)
    assert got["short_in_set"] <= SHORT_IN_SET, (truth, form, got)
    assert got["short"] <= SHORT_IN_SET or not got["arch_in_set"], (truth, form, got)


def test_an_egarch_start_off_the_old_face_is_arch_fit():
    """Seed 26 of the EGARCH at `beta = 0.985`, 1,000 rows: `arch`'s fit has
    `α < |γ|`. The bank's set once held `α ≥ |γ|`, and its start sat on that
    face, 0.0054 nats short of `arch`; the set now holds the news curve to
    nothing but the guard's contraction (review 584, M3-5), and the start is
    `arch`'s fit, within `SHORT_IN_SET`, `arch`'s fit in the set."""
    got = start_of("hi", "egarch_985", series_of("hi", "egarch_985", 10_000, 26), 1000)
    assert got["n0"] == 1000, got
    assert got["arch_in_set"], got
    assert got["short"] <= SHORT_IN_SET, got
    assert got["short_in_set"] <= SHORT_IN_SET, got


#: Each truth at each start; FIGARCH's start is 2,000 rows at least.
START_CELLS = [
    (truth, form, start)
    for truth, form in STARTS
    for start in (500, 1000, 2000)
    if start == 2000 or FORMS.get(form, ("",))[0] != "figarch"
]


@pytest.mark.oracle_grid(reason="50 seeds a truth and a start, a bank and two arch fits each")
@pytest.mark.parametrize(("truth", "form", "start"), START_CELLS)
def test_no_start_is_short_of_arch(truth, form, start):
    """Fifty seeds a truth and a start: from 1,000 rows no start is short of
    the best over the bank's set by more than `SHORT_IN_SET`, and one short
    of `arch`'s own fit by more is one whose `arch` fit the set does not
    hold (the persistence's margin, or EGARCH's box): the set's price, not
    the fit's. At 500 rows at most two seeds stop at a lower local maximum
    more than 0.01 nats short."""
    gots = [start_of(truth, form, series_of(truth, form, 10_000, s), start) for s in SEEDS]
    shorts = np.array([g["short_in_set"] for g in gots if g["short"] is not None])
    assert len(shorts) == len(gots), "every realistic series starts within 10,000 rows"
    # The seeds short of the best over the set by more than the start's
    # bound, a count: SLSQP's side of the difference moves 1e-10 to 4e-9
    # between runners where the bank's bits do not, so the difference itself
    # is the oracle's noise far under the bound (review 584, M3-13).
    over = int((shorts > SHORT_IN_SET).sum())
    ledger.record("arch_grids", f"start_{truth}_{form}_{start}_over_bound", [over], exact=True)
    outside = [g for g in gots if g["short"] > SHORT_IN_SET and g["arch_in_set"]]
    if start >= 1000:
        assert shorts.max() <= SHORT_IN_SET, (truth, form, start, shorts.max())
        assert not outside, (truth, form, start, outside)
    else:
        assert (shorts > 0.01).sum() <= 2, (truth, form, np.sort(shorts)[-3:])
    if start == 2000:
        waits = sum(g["first"] == "not_identified" for g in gots)
        assert waits == 0, (truth, form, waits)


#: The Fisher-information standard-error cuts enforced beside the LR test.
PARAM_SE_CUT = 1.0 / (2.0 * math.sqrt(chi2.ppf(0.999, 1)))
OMEGA_REL_SE_CUT = 1.0 / float(norm.ppf(0.90))
MEAN_REV_REL_SE_CUT = 2.0
FEEDBACK_REL_SE_CUT = 1.0 / float(norm.ppf(0.99))


def _gaussian_qml_scales(full, res, k: int) -> tuple[float, float]:  # noqa: ANN001
    """Gaussian QML kurtosis factor `c_z = max(1, (κ̂_z − 1) / 2)` and the
    Kent (1982) / Satterthwaite (1946) LR variance factor `max(c_z, c_satt)`
    on the `k - 1` tested dynamics parameters, computed from `arch`'s own
    fitted volatility path (`full.fix`) and standardized residuals."""
    z2 = np.asarray(res.std_resid, dtype=float) ** 2
    m2 = float(np.mean(z2))
    m4 = float(np.mean(z2 * z2))
    qml_scale = (
        max(1.0, 0.5 * ((m4 / m2) / m2 - 1.0))
        if m2 > 0.0 and math.isfinite(m2) and math.isfinite(m4)
        else 1.0
    )
    p = np.asarray(res.params, dtype=float)
    eps = 1e-6
    dls = np.empty((len(z2), k), dtype=float)
    for j in range(k):
        dp = p.copy()
        dm = p.copy()
        dp[j] += eps
        dm[j] -= eps
        sp = np.asarray(full.fix(dp).conditional_volatility, dtype=float) ** 2
        sm = np.asarray(full.fix(dm).conditional_volatility, dtype=float) ** 2
        if not (
            np.all(sp > 0.0)
            and np.all(sm > 0.0)
            and np.all(np.isfinite(sp))
            and np.all(np.isfinite(sm))
        ):
            return qml_scale, qml_scale
        dls[:, j] = (np.log(sp) - np.log(sm)) / (2.0 * eps)
    h = 0.5 * (dls.T @ dls)
    e = 0.5 * (z2 - 1.0)
    j_mat = (dls * e[:, None]).T @ (dls * e[:, None])
    try:
        h_inv = np.linalg.inv(h)
        s_g = h_inv[1:k, 1:k]
        s_bw = (h_inv @ j_mat @ h_inv)[1:k, 1:k]
        m = np.linalg.solve(s_g, s_bw)
        tr1 = float(np.trace(m))
        tr2 = float(np.trace(m @ m))
        if tr1 > 0.0 and math.isfinite(tr1) and math.isfinite(tr2):
            return qml_scale, max(qml_scale, tr2 / tr1)
    except np.linalg.LinAlgError:
        pass
    return qml_scale, qml_scale


def arch_lr_and_se(vol: str, dist: str, r: np.ndarray) -> tuple[float, np.ndarray, float]:
    """`arch`'s likelihood-ratio statistic against `ConstantVariance` (for
    Gaussian QML fits, divided by the kurtosis / Kent-Satterthwaite variance
    factor), the fitted process parameters, and the worst ratio of `arch`'s
    classic asymptotic standard errors (scaled by `√c_z` for Gaussian QML)
    to the bank's Fisher-SE cuts (values ≥ 1 indicate an unlocalized or
    boundary-proximate start)."""
    kw = {"garch": dict(vol="GARCH", p=1, o=0, q=1), "gjr": dict(vol="GARCH", p=1, o=1, q=1)}.get(
        vol, dict(vol="EGARCH", p=1, o=1, q=1)
    )
    full = arch_model(r, mean="Zero", dist=dist, rescale=False, **kw)
    const = arch_model(r, mean="Zero", vol="Constant", dist=dist, rescale=False)
    res = full.fit(disp="off", cov_type="classic", options={"maxiter": 1000})
    lc = const.fit(disp="off", options={"maxiter": 1000}).loglikelihood
    lr = 2.0 * float(res.loglikelihood - lc)
    p = np.asarray(res.params, dtype=float)
    k = 3 if vol == "garch" else 4
    qml_scale, lr_scale = _gaussian_qml_scales(full, res, k) if dist == "normal" else (1.0, 1.0)
    lr /= lr_scale
    try:
        cov = np.asarray(res.param_cov, dtype=float)
    except np.linalg.LinAlgError:
        return lr, p[:k], math.inf
    if not np.all(np.isfinite(cov)):
        return lr, p[:k], math.inf
    cov = cov * qml_scale
    se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    ratios: list[float] = []
    if vol == "garch":
        ratios.extend([se[1] / PARAM_SE_CUT, se[2] / PARAM_SE_CUT])
    elif vol == "gjr":
        ratios.extend([se[1] / PARAM_SE_CUT, se[2] / PARAM_SE_CUT, se[3] / PARAM_SE_CUT])
    else:
        ratios.extend([se[1] / PARAM_SE_CUT, 0.5 * se[2] / PARAM_SE_CUT, se[3] / PARAM_SE_CUT])
    if vol in ("garch", "gjr"):
        om = p[0]
        floor = 1e-6 * float(np.mean(r * r))
        if om > floor * (1 + 1e-6):
            ratios.append((se[0] / om) / OMEGA_REL_SE_CUT if om > 0 else math.inf)
        cf = np.zeros(len(p))
        cp = np.zeros(len(p))
        if vol == "garch":
            cf[1] = cp[1] = cp[2] = 1.0
            fb, mr = p[1], 1.0 - p[1] - p[2]
        else:
            cf[1] = cp[1] = cp[3] = 1.0
            cf[2] = cp[2] = 0.5
            fb = p[1] + 0.5 * p[2]
            mr = 1.0 - fb - p[3]
        se_fb = math.sqrt(max(0.0, float(cf @ cov @ cf)))
        se_mr = math.sqrt(max(0.0, float(cp @ cov @ cp)))
        ratios.append((se_fb / fb) / FEEDBACK_REL_SE_CUT if fb > 0 else math.inf)
        # the persistence at its margin is a bound the bank's set holds, not
        # tested (nor `omega` at its floor)
        if mr > 1e-4 * (1 + 1e-6):
            ratios.append((se_mr / mr) / MEAN_REV_REL_SE_CUT if mr > 0 else math.inf)
    elif p[1] <= 0:
        ratios.append(math.inf)
    if dist in ("t", "skewt"):
        nu = p[k]
        ratios.append(((2.0 / (nu * nu)) * se[k]) / PARAM_SE_CUT)
    if dist == "skewt":
        ratios.append((0.5 * se[k + 1]) / PARAM_SE_CUT)
    return lr, p[:k], max(ratios)


def in_our_set(vol: str, theta: np.ndarray) -> bool:
    """Whether `arch`'s fit is in the set the bank fits over: EGARCH's box,
    `0 ≤ alpha ≤ 1`, `|gamma| ≤ 1`, `0 ≤ beta ≤ 1 - 1e-4`; the others'
    persistence within the bank's margin, `1 - 1e-4`."""
    if vol == "egarch":
        return bool(
            0.0 <= theta[1] <= 1.0 and abs(theta[2]) <= 1.0 and 0.0 <= theta[3] <= 1.0 - 1e-4
        )
    persistence = theta[1] + theta[2] if vol == "garch" else theta[1] + theta[2] / 2 + theta[3]
    return bool(persistence <= 1.0 - 1e-4)


def lr_cases(seeds: range) -> list[tuple[str, str, int]]:
    return [(t, f, s) for t, f in STARTS if FORMS.get(f, ("",))[0] != "figarch" for s in seeds] + [
        ("iid", f, s) for f in sorted(LO) for s in seeds
    ]


def lr_agreement(cases: list[tuple[str, str, int]]) -> tuple[int, int, list]:
    """Of the 500-row starts, how many `arch`'s test decides clearly (its
    statistic 0.5 or more from the cut, beyond its optimizer's reach, and
    its fit in the bank's set), and those where the bank's wait disagrees
    with `arch`: either starting when `arch`'s LR is under the cut, or
    withholding (`not_identified`) a fit that clears the LR cut and whose
    `arch` classic SEs are well inside every Fisher-SE cut (ratio < 0.80)."""
    clear, differ = 0, []
    for truth, form, seed in cases:
        if truth == "iid":
            vol, dist, _ = LO[form]
            rng = np.random.default_rng([5490, sorted(LO).index(form), seed])
            r = innovations(dist, 600, rng)
        else:
            vol, dist = vol_dist(truth, form)
            r = series_of(truth, form, 600, seed)
        lr, theta, se_ratio = arch_lr_and_se(vol, dist, r[:500])
        if abs(lr - LR_CUT[vol]) < 0.5 or not in_our_set(vol, theta):
            continue
        clear += 1
        got = start_of(truth, form, r, 500)
        waited = got["first"] == "not_identified"
        if lr < LR_CUT[vol]:
            if not waited:
                differ.append((truth, form, seed, lr, se_ratio, got["first"]))
        elif waited and se_ratio < 0.80:
            differ.append((truth, form, seed, lr, se_ratio, got["first"]))
    return clear, len(cases), differ


def test_the_wait_is_arch_likelihood_ratio_test():
    """Two seeds of every truth and of returns with no conditional variance,
    at a start of 500 rows, where both sides of the cut are common: the
    bank never starts under `arch`'s LR cut, and only withholds above it
    when `arch`'s classic SEs confirm an unlocalized / boundary-proximate
    fit."""
    clear, n, differ = lr_agreement(lr_cases(range(2)))
    assert clear >= n // 2 and not differ, (clear, n, differ)


@pytest.mark.oracle_grid(reason="20 seeds of 19 truths at 500 rows, two arch fits each")
def test_the_wait_is_arch_likelihood_ratio_test_on_twenty_seeds():
    clear, n, differ = lr_agreement(lr_cases(range(20)))
    ledger.record("arch_grids", "wait_differs_from_arch", [len(differ)], exact=True)
    ledger.record("arch_grids", "wait_clear_share", [clear / n], ideal=1.0)
    assert clear >= n * 3 // 4 and not differ, (clear, n, differ)


def figarch_lr(r: np.ndarray) -> tuple[float, np.ndarray]:
    """`arch`'s statistic for FIGARCH: its FIGARCH fit, truncated at 1,000
    lags as the bank's default is, against its `ConstantVariance` fit, both
    normal and divided by the Gaussian QML kurtosis / Kent-Satterthwaite
    variance factor; and the fit's parameters."""
    am = arch_model_of("figarch", r)
    res = am.fit(disp="off", options={"maxiter": 1000})
    const = arch_model(r, mean="Zero", vol="Constant", rescale=False).fit(disp="off")
    _, lr_scale = _gaussian_qml_scales(am, res, 4)
    return 2.0 * float(res.loglikelihood - const.loglikelihood) / lr_scale, np.asarray(res.params)


@pytest.mark.extended(reason="four arch FIGARCH fits of 2,000 rows at 1,000 lags, 20 s")
def test_figarchs_wait_is_arch_likelihood_ratio_test():
    """FIGARCH's start, which is 2,000 rows at least, is held to `arch`'s
    statistic as the other forms' are at 500 (`lr_cases` leaves it out for
    that): two seeds of its truth and two of returns with no conditional
    variance. The bank's first fit waits (`not_identified`) exactly where
    `arch`'s statistic, clear of the cut and its fit in the bank's set (a
    face included, `within_set`), is under the cut."""
    cases = [("figarch", series_of("hi", "figarch", 2100, s)) for s in range(2)]
    cases += [("iid", np.random.default_rng([5490, 99, s]).standard_normal(2100)) for s in range(2)]
    clear, differ = [], []
    for truth, r in cases:
        lr, theta = figarch_lr(r[:2000])
        a, b = set_rows("figarch", "normal", r[:2000])
        if abs(lr - LR_CUT["figarch"]) < 0.5 or not within_set(a, b, theta):
            continue
        clear.append((truth, lr))
        spec = rp.spec.garch("g", targets=["r"], vol="figarch", warm_rows=2000)
        out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"r": r})).unnest("g")
        waits = out["withheld_reason"].cast(pl.String)[2000] == "not_identified"
        if waits != (lr < LR_CUT["figarch"]):
            differ.append((truth, lr, waits))
    truths = {t for t, _ in clear}
    assert truths == {"figarch", "iid"} and not differ, (clear, differ)


def weighted_loglik(am, r: np.ndarray, w: np.ndarray, theta: np.ndarray) -> float:  # noqa: ANN001
    """`Σ w_t l_t`: each row's normal log-density at `arch`'s variance for
    it under `theta` (scipy's density), weighted by its row's weight."""
    s2 = np.asarray(am.fix(theta).conditional_volatility) ** 2
    ll = norm.logpdf(r, scale=np.sqrt(s2))
    v = float(np.sum(w * ll))
    return v if math.isfinite(v) else -1e300


@pytest.mark.parametrize("seed", [0, 1])
def test_a_weighted_start_is_the_weighted_likelihoods_optimum(seed):
    """Rows of unequal weight: the start maximizes `Σ w_t l_t` over the
    bank's set, each row's log-likelihood `arch`'s variance and scipy's
    normal density, the best found by scipy's SLSQP from the start's fit
    and from `arch`'s own unweighted fit. The start is short of it by at
    most `SHORT_IN_SET` at Kish's count of the weights, the scale its
    gain is cut at, and the unweighted fit is short of it by far more:
    the weights are read."""
    r = series_of("hi", "garch", 2001, seed)
    w = np.random.default_rng([578, seed]).choice([0.5, 1.0, 2.0, 4.0], len(r))
    spec = rp.spec.garch("g", targets=["r"], weight="w", warm_rows=2000, coef_every=0)
    out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"r": r, "w": w})).unnest("g")
    var = out["var_r"].to_numpy().astype(float)
    assert np.isfinite(var[2000]) and not np.isfinite(var[:2000]).any()
    theta = np.asarray(out["coef"].to_list()[1999], dtype=float)
    rows, ws = r[:2000], w[:2000]
    am = arch_model(rows, mean="Zero", vol="GARCH", p=1, q=1, rescale=False)
    unweighted = np.asarray(am.fit(disp="off", options={"maxiter": 1000}).params)
    a, b = set_rows("garch", "normal", rows)

    def nll(x: np.ndarray) -> float:
        return -weighted_loglik(am, rows, ws, x)

    best = -math.inf
    for x0 in (theta, unweighted):
        res = minimize(
            nll,
            x0,
            method="SLSQP",
            constraints=[{"type": "ineq", "fun": lambda x: a @ x - b, "jac": lambda x: a}],
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        if within_set(a, b, res.x):
            best = max(best, -float(res.fun))
    kish = float(ws.sum() / np.sum(ws * ws))
    ours = weighted_loglik(am, rows, ws, theta)
    assert (best - ours) * kish <= SHORT_IN_SET, (best - ours) * kish
    assert (best - weighted_loglik(am, rows, ws, unweighted)) * kish > 1e-4


# --- the default start, persistent truths and real returns (review 584) -----

#: Truths past the persistence of 0.98 every grid above stops at, and an
#: EGARCH whose leverage passes its magnitude (`|γ| > α`, a positive return
#: lowering the variance): (vol, dist, the truth).
PERSISTENT = {
    "garch_995": ("garch", "normal", (0.005, 0.07, 0.925)),
    "garch_999": ("garch", "normal", (0.001, 0.07, 0.929)),
    "gjr_99": ("gjr", "normal", (0.01, 0.03, 0.08, 0.92)),
    "egarch_lev": ("egarch", "normal", (0.0, 0.10, -0.15, 0.97)),
}


def simulate_persistent(form: str, n: int, seed: int) -> np.ndarray:
    """A `PERSISTENT` truth after 5,000 rows discarded, its innovations
    seeded by the form and the seed."""
    vol, _, th = PERSISTENT[form]
    rng = np.random.default_rng([584, sorted(PERSISTENT).index(form), seed])
    z = rng.standard_normal(n + 5000)
    out = np.empty(n + 5000)
    if vol == "egarch":
        om, a, g, b = th
        lv, zp = om / (1.0 - b), 0.0
        for t in range(n + 5000):
            lv = om + a * (abs(zp) - ABS_Z) + g * zp + b * lv
            out[t] = math.exp(0.5 * lv) * z[t]
            zp = z[t]
    else:
        om, a, g, b = th if vol == "gjr" else (th[0], th[1], 0.0, th[2])
        s, e = om / (1.0 - a - 0.5 * g - b), 0.0
        for t in range(n + 5000):
            s = om + (a + (g if e < 0 else 0.0)) * e * e + b * s
            e = math.sqrt(s) * z[t]
            out[t] = e
    return out[5000:]


#: The truths the default start is held on; at persistence 0.999 the
#: default's handoff cuts on `1 - P` wait past the 16,372 rows its cap holds,
#: so that truth is held at an explicit start of 2,000 rows.
EXPLICIT = {"garch_999": 2000}


def default_start(form: str, seed: int) -> dict:
    vol, dist, _ = PERSISTENT[form]
    r = simulate_persistent(form, 16_000, seed)
    return start_against_arch(vol, dist, r, EXPLICIT.get(form), plain_model(vol, dist))


@pytest.mark.parametrize("form", sorted(PERSISTENT))
def test_the_default_start_is_arch_fit_of_its_rows_at_high_persistence(form):
    """Seed 0 of each persistent truth under the default spec, no
    `warm_rows` (at 0.999 an explicit start, `EXPLICIT`): it starts within
    the 16,000 rows the default cap holds, and its fit is the best over the
    bank's set by `arch`'s likelihood within `SHORT_IN_SET`."""
    got = default_start(form, 0)
    assert got["short"] is not None, (form, got)
    assert got["short_in_set"] <= SHORT_IN_SET, (form, got)


#: The default start's localization cuts (no `warm_rows`, no `warm_span`):
#: the dynamics at half the explicit width, `ω` and the shock feedback at
#: half their cuts, the mean reversion `1 - P` at `1 / Φ⁻¹(0.975)`.
DEFAULT_MEAN_REV_REL_SE_CUT = 1.0 / float(norm.ppf(0.975))


def arch_default_ratio(vol: str, r: np.ndarray) -> float:
    """The worst ratio of `arch`'s classic standard errors on `r` to the
    default start's cuts, for the normal GARCH and GJR forms (`nan` for
    another): over 1, `arch`'s own errors say the rows do not localize the
    fit as the default asks."""
    if vol not in ("garch", "gjr"):
        return math.nan
    o = 1 if vol == "gjr" else 0
    full = arch_model(r, mean="Zero", vol="GARCH", p=1, o=o, q=1, rescale=False)
    res = full.fit(disp="off", cov_type="classic", options={"maxiter": 1000})
    p = np.asarray(res.params, dtype=float)
    z2 = np.asarray(res.std_resid, dtype=float) ** 2
    m2, m4 = float(np.mean(z2)), float(np.mean(z2 * z2))
    qml_scale = (
        max(1.0, 0.5 * ((m4 / m2) / m2 - 1.0))
        if m2 > 0.0 and math.isfinite(m2) and math.isfinite(m4)
        else 1.0
    )
    cov = np.asarray(res.param_cov, dtype=float) * qml_scale
    se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    ratios = [se[i] / (0.5 * PARAM_SE_CUT) for i in range(1, len(p))]
    cf = np.zeros(len(p))
    cf[1] = 1.0
    if vol == "gjr":
        cf[2] = 0.5
    cp = cf.copy()
    cp[-1] = 1.0
    fb, mr = float(cf @ p), 1.0 - float(cp @ p)
    ratios.append((se[0] / p[0]) / (0.5 * OMEGA_REL_SE_CUT) if p[0] > 0 else math.inf)
    ratios.append(
        math.sqrt(cf @ cov @ cf) / fb / (0.5 * FEEDBACK_REL_SE_CUT) if fb > 0 else math.inf
    )
    if mr > 1e-4 * (1 + 1e-6):  # the persistence margin is a bound, not tested
        ratios.append(math.sqrt(cp @ cov @ cp) / mr / DEFAULT_MEAN_REV_REL_SE_CUT)
    return max(ratios)


#: How far under its cut `arch`'s ratio may read and still confirm a wait:
#: the bank's errors are from the expected information, `arch`'s classic
#: ones from the observed, the margin `lr_agreement` gives the same reading.
CONFIRMS_A_WAIT = 0.80


@pytest.mark.oracle_grid(reason="20 seeds of 4 persistent truths, default starts and arch fits")
@pytest.mark.parametrize("form", sorted(PERSISTENT))
def test_twenty_default_starts_at_high_persistence(form):
    """Twenty seeds of each persistent truth: a start's fit is the best
    over the bank's set by `arch`'s likelihood within `SHORT_IN_SET`, and a
    seed with no start in its 16,000 rows waits where `arch` confirms it:
    on the rows of its last try, `arch`'s classic errors put the default's
    localization at least `CONFIRMS_A_WAIT` of its cut. (At persistence
    0.995 two seeds wait past 8,192 rows on `1 - P`, one to 32,768.)"""
    vol = PERSISTENT[form][0]
    first = EXPLICIT.get(form, 64)
    gots = [default_start(form, s) for s in range(20)]
    started = [g for g in gots if g["short"] is not None]
    unconfirmed = []
    for s, g in enumerate(gots):
        if g["short"] is None:
            r = simulate_persistent(form, 16_000, s)
            last = first * 2 ** int(math.log2((len(r) - 1) // first))
            ratio = arch_default_ratio(vol, r[:last]) if form not in EXPLICIT else math.nan
            if not ratio >= CONFIRMS_A_WAIT:
                unconfirmed.append((s, g["first"], last, ratio))
    assert not unconfirmed, (form, unconfirmed)
    over = sum(g["short_in_set"] > SHORT_IN_SET for g in started)
    ledger.record("arch_grids", f"default_start_{form}_over_bound", [over], exact=True)
    assert over == 0, (form, over)


def test_the_default_start_on_btc_one_minute_returns():
    """The repo's cached BTCUSDT one-minute closes (ten days, 14,399 log
    returns, raw kurtosis ~119): under Gaussian QML kurtosis scaling, the
    adaptive default start now agrees with ``dist="t"`` in withholding the
    integrated heavy-tailed series as ``not_identified`` rather than trusting
    unscaled Gaussian Fisher SEs; with an explicit ``warm_rows=2048``, the
    start fits on the set's persistence margin (``1 - 1e-4``) and matches
    ``arch``'s likelihood within ``SHORT_IN_SET``."""
    import data

    close = data.public_intraday_or_skip(data.VALIDATION_DATES)["close"].to_numpy()
    r = np.diff(np.log(close))
    adaptive = start_against_arch("garch", "normal", r, None, plain_model("garch", "normal"))
    assert adaptive["short"] is None and adaptive["first"] == "not_identified", adaptive
    got = start_against_arch("garch", "normal", r, 2048, plain_model("garch", "normal"))
    assert got["short"] is not None, got["first"]
    assert got["short_in_set"] <= SHORT_IN_SET, got
