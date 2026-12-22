"""`glm`'s ``solve_every`` (docs/PLAN.md task 607): the coefficients held
between solves, each row scored at the last solve's fit and its step
joining the block, the guards read from the last solve's system. Held to
statsmodels' batch fit at 10,000 rows (100,000 in the extended run) within
the per-row path's own gap; no run-away on a target 1000 times its draw; a
burst inside one period followed as the per-row path follows it; chunks,
saves, rows of weight 0 and the refusals.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from rheon import polars as rp

TIER = "mixed"
INF = float("inf")
PHI = 2.0
FAMILIES = [("poisson", 1.0), ("gamma", 2.0), ("tweedie", 1.5), ("tweedie", 2.5), ("tweedie", 3.0)]
CADENCES = [None, 5.0, 25.0, 100.0]


def design(family: str, power: float, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """An intercept and two standard normal features, a log mean of ``0.5 +
    0.3 x1 − 0.2 x2``; Poisson counts, Gamma amounts of dispersion 2, a
    compound Poisson-Gamma Tweedie amount below a power of 2 and a positive
    one of variance ``2 μ^p`` above it."""
    rng = np.random.default_rng([607, 3, seed, int(power * 10), len(family)])
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    mu = np.exp(X @ np.array([0.5, 0.3, -0.2]))
    if family == "poisson":
        return X, rng.poisson(mu).astype(float)
    if family == "gamma":
        return X, rng.gamma(1.0 / PHI, PHI * mu)
    if power < 2:
        lam = mu ** (2 - power) / (PHI * (2 - power))
        shape = (2 - power) / (power - 1)
        scale = PHI * (power - 1) * mu ** (power - 1)
        count = rng.poisson(lam)
        y = np.zeros(n)
        pos = count > 0
        y[pos] = rng.gamma(count[pos] * shape, scale[pos])
        return X, y
    shape = mu * mu / (PHI * mu**power)
    return X, rng.gamma(shape, mu / shape)


def spec(family: str, power: float, **kw: object) -> dict:
    extra = {"var_power": power} if family == "tweedie" else {}
    return rp.spec.glm(
        "m",
        targets=["y"],
        features=["x1", "x2"],
        family=family,
        **{"half_life": INF, **extra, **kw},
    )


def frame(X: np.ndarray, y: np.ndarray, **cols: object) -> pl.DataFrame:
    return pl.DataFrame({"x1": X[:, 1], "x2": X[:, 2], "y": y, **cols})


def path(family: str, power: float, X: np.ndarray, y: np.ndarray, **kw: object) -> np.ndarray:
    """The bank's coefficients after every row."""
    out = rp.ModelBank([spec(family, power, coef_every=0, **kw)]).fit_predict(frame(X, y))
    return np.array(out["m"].struct.field("coef").to_list(), dtype=float)


def every(e: float | None) -> dict:
    return {} if e is None else {"solve_every": e}


def sm_fit(
    family: str, power: float, X: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """statsmodels' batch fit and its standard errors, started at the bank's
    refit of every row (its own IRLS overflows on some Tweedie streams
    above a power of 2)."""
    start = path(family, power, X, y, refit_rows=len(y), ridge=1e-12, max_state_bytes=64 << 20)[-1]
    fam = {
        "poisson": sm.families.Poisson(),
        "gamma": sm.families.Gamma(sm.families.links.Log()),
        "tweedie": sm.families.Tweedie(var_power=power, link=sm.families.links.Log()),
    }[family]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f = sm.GLM(y, X, family=fam).fit(start_params=start, tol=1e-12, maxiter=300)
    return np.asarray(f.params), np.asarray(f.bse)


def gap(family: str, power: float, n: int, seed: int, e: float | None) -> float:
    """The bank's fit at its last solve against statsmodels' of the same
    rows, in standard errors."""
    X, y = design(family, power, n, 100 + seed)
    last = n if e is None else int(n // e * e)
    got = path(family, power, X[:last], y[:last], **every(e))[-1]
    want, se = sm_fit(family, power, X[:last], y[:last])
    return float(np.max(np.abs(got - want) / se))


@pytest.mark.parametrize(("family", "power"), FAMILIES)
def test_a_schedule_stands_where_the_per_row_path_does(family, power):
    """At 10,000 rows the fit at a solve every 5, 25 and 100 rows stands
    within 0.02 standard errors of the per-row path's gap to statsmodels,
    on each of two seeds (measured: within 0.017 over five seeds)."""
    for seed in (0, 1):
        base = gap(family, power, 10_000, seed, None)
        for e in CADENCES[1:]:
            got = gap(family, power, 10_000, seed, e)
            assert abs(got - base) <= 0.02, (seed, e, got, base)


@pytest.mark.extended(reason="100,000 rows, five families, four cadences, statsmodels each")
@pytest.mark.parametrize(("family", "power"), FAMILIES)
def test_a_schedule_stands_where_the_per_row_path_does_at_100000_rows(family, power):
    base = gap(family, power, 100_000, 0, None)
    for e in CADENCES[1:]:
        got = gap(family, power, 100_000, 0, e)
        assert abs(got - base) <= 0.005, (e, got, base)


def far(family: str, power: float, seed: int, e: float | None) -> bool:
    """A stream with one target 1000 times its draw (at least 1) at row 350
    of 400, under the default spec: whether the coefficients pass 10 after
    the adaptive refit."""
    X, y = design(family, power, 400, seed)
    y[350] = max(y[350], 1.0) * 1000.0
    got = path(family, power, X, y, **every(e))
    return bool(not np.all(np.abs(np.nan_to_num(got[300:])) < 10.0))


@pytest.mark.parametrize(("family", "power"), FAMILIES)
def test_a_far_target_runs_no_schedule_away(family, power):
    """Ten seeds a family at each cadence: no path passes 10."""
    for e in CADENCES:
        assert sum(far(family, power, s, e) for s in range(10)) == 0, e


@pytest.mark.extended(reason="100 seeds a family at four cadences")
@pytest.mark.parametrize(("family", "power"), FAMILIES)
def test_a_far_target_runs_no_schedule_away_over_100_seeds(family, power):
    for e in CADENCES:
        assert sum(far(family, power, s, e) for s in range(100)) == 0, e


@pytest.mark.parametrize(("family", "power"), [("poisson", 1.0), ("gamma", 2.0)])
def test_a_burst_inside_one_period_is_followed(family, power):
    """3,000 rows at ``e`` times the stream's mean inside one period of 50
    clock units: the block's information share brings its solves, so 50
    rows after the burst the intercept stands within 0.02 of the per-row
    path's (measured 0.009), where one step from the held fit carried it
    0.4 past."""
    n1, n2, n3 = 2000, 3000, 2000
    X, y = design(family, power, n1 + n2 + n3, 200)
    Xb, yb = design(family, power, n2, 300)
    X[n1 : n1 + n2], y[n1 : n1 + n2] = Xb, yb * np.e
    t = np.concatenate(
        [
            np.arange(n1, dtype=float),
            n1 + np.arange(n2) * 0.01,
            n1 + 30 + np.arange(n3, dtype=float),
        ]
    )
    df = frame(X, y, t=t)
    at = {}
    for e in (None, 50.0):
        s = spec(family, power, half_life=500.0, clock="t", gap_cap=1e9, coef_every=0, **every(e))
        c = np.array(
            rp.ModelBank([s]).fit_predict(df)["m"].struct.field("coef").to_list(), dtype=float
        )
        at[e] = c[n1 + n2 + 50, 0]
    assert abs(at[50.0] - at[None]) <= 0.02, at


@pytest.mark.parametrize(
    "kw",
    [
        dict(solve_every=7.5, clock="t", gap_cap=1e9),
        dict(solve_every=INF, max_rows_between_solves=11),
        dict(solve_every=20.0, refit_rows=0, max_step=1.0),
    ],
    ids=["clock", "row_cap", "no_refit"],
)
def test_chunks_and_a_save_change_nothing(kw, tmp_path):
    """One chunk, chunks of 37 rows, and a save and a load midway: the same
    output, to the bit, ``coef`` aside (a chunk's last row reports it)."""
    X, y = design("poisson", 1.0, 600, 7)
    t = np.cumsum(np.random.default_rng(8).integers(1, 6, 600) * 0.25)
    df = frame(X, y, t=t)
    s = spec("poisson", 1.0, half_life=150.0, **kw)
    one = rp.ModelBank([s]).fit_predict(df).select("m").unnest("m")
    keep = [c for c in one.columns if c != "coef"]
    bank = rp.ModelBank([s])
    many = pl.concat([bank.fit_predict(df.slice(i, 37)) for i in range(0, 600, 37)])
    assert many.select("m").unnest("m").select(keep).equals(one.select(keep), null_equal=True)
    bank = rp.ModelBank([s])
    first = bank.fit_predict(df.slice(0, 333))
    path_ = tmp_path / "state.bin"
    bank.save(path_)
    rest = rp.ModelBank.load(path_).fit_predict(df.slice(333))
    split = pl.concat([first, rest]).select("m").unnest("m")
    assert split.select(keep).equals(one.select(keep), null_equal=True)


def test_rows_of_weight_zero_change_no_solve():
    """A row of weight 0 is no row of the cap and never solves: the other
    rows' outputs are those of the stream without it, to the bit."""
    X, y = design("poisson", 1.0, 600, 9)
    rng = np.random.default_rng(10)
    w = rng.uniform(0.5, 1.5, 600)
    w[rng.random(600) < 0.15] = 0.0
    df = frame(X, y, w=w)
    s = spec("poisson", 1.0, weight="w", solve_every=INF, max_rows_between_solves=9)
    whole = rp.ModelBank([s]).fit_predict(df).select("m").unnest("m")
    kept = rp.ModelBank([s]).fit_predict(df.filter(pl.col("w") > 0)).select("m").unnest("m")
    weighted = whole.filter(df["w"] > 0)
    for f in ("pred_y", "resid_y", "weight_sum"):
        assert weighted[f].equals(kept[f], null_equal=True), f


@pytest.mark.parametrize(
    ("kw", "words"),
    [
        (dict(family="gamma", link="inverse", solve_every=5.0), "the inverse link steps each row"),
        (dict(family="poisson", link="identity", solve_every=5.0), "the identity link steps each"),
        (dict(family="poisson", link="sqrt", solve_every=5.0), "the sqrt link steps each row"),
        (dict(solve_every=-1.0), "solve_every must be at least 0"),
        (dict(max_rows_between_solves=0), "max_rows_between_solves"),
    ],
)
def test_the_schedule_is_refused_by_name(kw, words):
    with pytest.raises(ValueError, match=words):
        rp.ModelBank([rp.spec.glm("m", targets=["y"], features=["x1"], half_life=INF, **kw)])
