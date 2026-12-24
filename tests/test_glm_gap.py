"""`glm` after a history of less than one row (PLAN 915).

After a long gap, or a long stretch of null targets, a target's rows weigh
less than one of their own at the next that teaches it. The fit goes on from
what it holds; its features' scales, which would otherwise be read off the
one row, keep a memory of one row at the least. With none, as in 2.2.0,
under a half-life of 200 rows and after the refit had run, a gap of 20
half-lives left 7 of 10 binomial streams withholding every later row with an
intercept in the thousands, and a stretch of 50 half-lives with the target
null on the row clock 12 of 12.

The oracle is statsmodels' ``GLM`` with ``freq_weights = 0.5 ** (age /
half_life)``, the gap's step among the ages: the decayed batch fit of every
row, which the fit at the end of the stream is held to within one of its
standard errors.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from rheon import polars as rp

TIER = "mixed"

H = 200.0
N, CUT = 6000, 3000
FEATURES = ["x0", "x1", "x2"]

LINKS = {
    "logit": sm.families.links.Logit(),
    "probit": sm.families.links.Probit(),
    "cloglog": sm.families.links.CLogLog(),
    "log": sm.families.links.Log(),
}


def family_of(family: str, link: str) -> sm.families.Family:
    lk = LINKS[link]
    if family == "binomial":
        return sm.families.Binomial(link=lk)
    if family == "poisson":
        return sm.families.Poisson(link=lk)
    if family == "gamma":
        return sm.families.Gamma(link=lk)
    raise ValueError(family)


def draw(family: str, link: str, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Three features of different centres and spreads, ``eta = -0.2 + 0.5
    x0 - 0.3 x1 + 0.4 x2``, the target the family's at the link's mean."""
    rng = np.random.default_rng([870, seed])
    X = rng.standard_normal((n, 3)) * np.array([1.0, 2.0, 0.5]) + np.array([0.0, 1.0, -0.5])
    eta = -0.2 + X @ np.array([0.5, -0.3, 0.4])
    mu = family_of(family, link).link.inverse(eta)
    if family == "binomial":
        y = (rng.random(n) < mu).astype(float)
    elif family == "poisson":
        y = rng.poisson(mu).astype(float)
    else:
        y = rng.gamma(2.0, mu / 2.0)
    return X, y


def frame(X: np.ndarray, y: np.ndarray, t: np.ndarray | None) -> pl.DataFrame:
    cols: dict[str, np.ndarray] = {f: X[:, j] for j, f in enumerate(FEATURES)}
    cols["y"] = y
    if t is not None:
        cols["t"] = t
    return pl.DataFrame(cols)


def bank(family: str, link: str, *, clock: bool = True, **kw: object) -> rp.ModelBank:
    extra: dict[str, object] = {"clock": "t", "gap_cap": 1e300} if clock else {}
    spec = rp.spec.glm(
        "g",
        targets=["y"],
        features=FEATURES,
        family=family,  # type: ignore[arg-type]
        link=link,  # type: ignore[arg-type]
        half_life=H,
        **extra,  # type: ignore[arg-type]
        **kw,  # type: ignore[arg-type]
    )
    return rp.ModelBank([spec], threads=1)


def decayed_batch(
    family: str, link: str, X: np.ndarray, y: np.ndarray, age: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """statsmodels' fit of every row at ``freq_weights = 0.5 ** (age / H)``,
    and its standard errors (the Pearson scale for the Gamma)."""
    w = 0.5 ** (age / H)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.GLM(y, sm.add_constant(X), family=family_of(family, link), freq_weights=w).fit(
            scale="X2" if family == "gamma" else None
        )
    return np.asarray(fit.params), np.asarray(fit.bse)


def worst_coef(b: rp.ModelBank) -> float:
    c = b.coef()["coef"].to_numpy()
    return float(np.abs(c).max()) if np.isfinite(c).all() else float("inf")


def through_gap(
    family: str, link: str, gap: float, seed: int, **kw: object
) -> tuple[float, float, float]:
    """3,000 rows, one step of ``gap`` half-lives, 3,000 rows: the largest
    coefficient over the rows after the gap (read every 500 rows), the share
    of the last 1,000 rows served, and the gap to the decayed batch fit at
    the end in its standard errors."""
    X, y = draw(family, link, N, seed)
    t = np.arange(N, dtype=float)
    t[CUT:] += gap * H
    df = frame(X, y, t)
    b = bank(family, link, **kw)
    b.fit_predict(df[:CUT])
    worst = 0.0
    preds = []
    for lo in range(CUT, N, 500):
        out = b.fit_predict(df[lo : lo + 500]).unnest("g")
        preds.append(out["pred_y"])
        worst = max(worst, worst_coef(b))
    served = float(pl.concat(preds)[-1000:].is_not_null().mean())  # type: ignore[arg-type]
    want, se = decayed_batch(family, link, X, y, t[-1] - t)
    ours = b.coef()["coef"].to_numpy()
    return worst, served, float(np.max(np.abs(ours - want) / se))


CASES = [
    ("binomial", "logit"),
    ("binomial", "probit"),
    ("binomial", "cloglog"),
    ("poisson", "log"),
    ("gamma", "log"),
]


@pytest.mark.parametrize(("family", "link"), CASES)
def test_every_family_serves_again_after_a_gap(family: str, link: str) -> None:
    """Under the default spec, each family and link after a gap of 20
    half-lives: every coefficient under 50, at least 95% of the last 1,000
    rows served, the fit at the end within a standard error of statsmodels'
    decayed batch fit."""
    worst, served, off = through_gap(family, link, 20.0, 0)
    assert worst < 50.0, worst
    assert served >= 0.95, served
    assert off < 1.0, off


@pytest.mark.extended(reason="every family at six more gaps, two seeds each")
@pytest.mark.parametrize(("family", "link"), CASES)
@pytest.mark.parametrize("gap", [10.0, 15.0, 30.0, 50.0, 200.0, 1200.0])
def test_every_family_serves_again_after_every_gap(family: str, link: str, gap: float) -> None:
    """As above, at every gap the latch was scanned at, two seeds."""
    for seed in (1, 2):
        worst, served, off = through_gap(family, link, gap, seed)
        assert worst < 50.0, (seed, worst)
        assert served >= 0.95, (seed, served)
        assert off < 1.0, (seed, off)


@pytest.mark.parametrize("standardize", [True, False])
def test_a_surprising_first_row_after_a_gap_does_not_latch(standardize: bool) -> None:
    """The first row after a gap of 20 half-lives a surprise where the held
    fit is confident: along its own slopes to ``eta = 12``, target 0, with
    the penalty in the features' scales and in raw units."""
    X, y = draw("binomial", "logit", 5000, 3)
    t = np.arange(5000, dtype=float)
    t[CUT:] += 20.0 * H
    b = bank("binomial", "logit", standardize=standardize)
    b.fit_predict(frame(X[:CUT], y[:CUT], t[:CUT]))
    beta = b.coef()["coef"].to_numpy()
    d = beta[1:] / np.linalg.norm(beta[1:])
    xs = d * (12.0 - beta[0]) / np.linalg.norm(beta[1:])
    first = b.fit_predict(frame(xs[None, :], np.array([0.0]), t[CUT : CUT + 1])).unnest("g")
    # Predicted from the fit held across the gap: its mean at eta = 12.
    p = first["pred_y"][0]
    assert p is None or abs(p - 1.0 / (1.0 + np.exp(-12.0))) < 1e-9
    out = b.fit_predict(frame(X[CUT + 1 :], y[CUT + 1 :], t[CUT + 1 :])).unnest("g")
    assert worst_coef(b) < 50.0
    assert out["pred_y"][-1000:].is_not_null().mean() >= 0.95  # type: ignore[operator]


def test_a_stretch_of_null_targets_on_the_row_clock_does_not_latch() -> None:
    """No gap: the target null for 50 half-lives on the row clock, each row a
    step that decays the target's weight and teaches it nothing."""
    X, y = draw("binomial", "logit", N, 4)
    b = bank("binomial", "logit", clock=False)
    b.fit_predict(frame(X[:CUT], y[:CUT], None))
    rows = np.resize(np.arange(CUT), int(50 * H))
    stretch = frame(X[rows], np.zeros(rows.size), None).with_columns(
        pl.lit(None, dtype=pl.Float64).alias("y")
    )
    b.fit_predict(stretch)
    out = b.fit_predict(frame(X[CUT:], y[CUT:], None)).unnest("g")
    assert worst_coef(b) < 50.0
    assert out["pred_y"][-1000:].is_not_null().mean() >= 0.95  # type: ignore[operator]
    want, se = decayed_batch(
        "binomial", "logit", X[CUT:], y[CUT:], np.arange(N - CUT, dtype=float)[::-1]
    )
    assert np.max(np.abs(b.coef()["coef"].to_numpy() - want) / se) < 1.0


def test_the_gap_row_alone_in_a_chunk_is_the_same_stream() -> None:
    """Chunk invariance across the gap: the stream in one chunk, and
    with the gap's row alone in a chunk of its own, the bank saved and
    loaded on either side of it, give the same frame and coefficients."""
    X, y = draw("binomial", "logit", 4000, 5)
    t = np.arange(4000, dtype=float)
    t[CUT:] += 20.0 * H
    df = frame(X, y, t)
    whole = bank("binomial", "logit")
    one = whole.fit_predict(df)
    parts = bank("binomial", "logit")
    outs = [parts.fit_predict(df[:CUT])]
    parts = rp.ModelBank.load_bytes(parts.save_bytes())
    outs.append(parts.fit_predict(df[CUT : CUT + 1]))
    parts = rp.ModelBank.load_bytes(parts.save_bytes())
    outs.append(parts.fit_predict(df[CUT + 1 :]))
    # ``coef`` is written on each call's last row only, so it is compared
    # at the end, by ``coef()``.
    assert pl.concat(outs).unnest("g").drop("coef").equals(one.unnest("g").drop("coef"))
    assert parts.coef().equals(whole.coef())


@pytest.mark.parametrize(
    ("family", "cut", "gap"),
    [("poisson", 300, 20.0), ("poisson", 1200, 20.0), ("gamma", 300, 20.0), ("gamma", 100, 12.0)],
)
def test_a_refit_pending_at_the_gap_goes_on(family: str, cut: int, gap: float) -> None:
    """A refit still pending at the gap, its installed fit served, goes on
    with the rows it holds. In 2.2.0 the penalty's re-solve stepped the
    installed fit, which the start's cap does not hold, and streams like
    these served predictions of ``5e12`` and ``5e8`` against means under 1.
    No served row is more than 4 off in ``eta``, and nine in ten rows from
    the 100th after the gap are served."""
    for seed in range(3):
        X, y = draw(family, "log", cut + 400, 40 + seed)
        eta = -0.2 + X @ np.array([0.5, -0.3, 0.4])
        t = np.arange(cut + 400, dtype=float)
        t[cut:] += gap * H
        df = frame(X, y, t)
        b = bank(family, "log")
        b.fit_predict(df[:cut])
        p = b.fit_predict(df[cut:]).unnest("g")["pred_y"].to_numpy().astype(float)
        off = np.abs(np.log(np.maximum(p, 1e-300)) - eta[cut:])
        assert not (np.isfinite(p) & (off > 4.0)).any(), f"seed {seed}"
        assert np.isfinite(p[100:]).mean() >= 0.9, f"seed {seed}"


#: Rows served by release 2.2.0 on the streams of the test below, of 7,200.
BURSTS = {
    ("poisson", 0.25, "none"): 4273,
    ("poisson", 0.25, "default"): 4277,
    ("poisson", 0.2, "none"): 3388,
    ("poisson", 0.2, "default"): 3409,
    ("gamma", 0.25, "default"): 1177,
    ("gamma", 0.2, "default"): 657,
}


@pytest.mark.parametrize(("family", "half_life", "refit"), list(BURSTS))
def test_bursts_are_served_as_often_as_in_2_2_0(family: str, half_life: float, refit: str) -> None:
    """Bursts of 8 rows a stamp whose history fades to 0.53 rows (a half-life
    of a quarter of the step) or 0.26 (a fifth) by the next: every burst's
    first row finds less than one row. A target that started again at each
    would be withheld through most of it. At least as many rows are served
    as 2.2.0 serves, and the served rows' error is no more than 1.96 of the
    standard errors the gate reads on 19 in 20."""
    served = 0
    inside = []
    for seed in range(3):
        rng = np.random.default_rng([917, seed])
        X = rng.standard_normal((2400, 3)) * 0.4
        eta = 1.0 + X @ np.array([0.5, -0.3, 0.4])
        if family == "poisson":
            y = rng.poisson(np.exp(eta)).astype(float)
        else:
            y = rng.gamma(2.0, np.exp(eta) / 2.0)
        spec = rp.spec.glm(
            "g",
            targets=["y"],
            features=FEATURES,
            family=family,  # type: ignore[arg-type]
            half_life=half_life,
            clock="t",
            gap_cap=1e300,
            emit_se_eta=True,
            **({"refit_rows": 0} if refit == "none" else {}),  # type: ignore[arg-type]
        )
        t = np.floor(np.arange(2400) / 8)
        out = rp.ModelBank([spec], threads=1).fit_predict(frame(X, y, t)).unnest("g")
        p = out["pred_y"].to_numpy().astype(float)
        se = out["se_eta_y"].to_numpy().astype(float)
        ok = np.isfinite(p)
        served += int(ok.sum())
        inside.append(np.abs(np.log(p[ok]) - eta[ok]) <= 1.96 * se[ok])
    assert served >= BURSTS[family, half_life, refit], served
    assert np.concatenate(inside).mean() >= 0.95, np.concatenate(inside).mean()


#: Rows served by release 2.2.0 on the streams of the test below, of 6,000.
SUB_ROW = {0.7: 301, 0.9: 2915}


@pytest.mark.parametrize("half_life", list(SUB_ROW))
def test_half_lives_under_a_row_are_served_as_often_as_in_2_2_0(half_life: float) -> None:
    """A Gamma of shape 100 on one feature at a half-life of 0.7 or 0.9 rows.
    Every row from the third on finds a history of less than one row, so the
    dispersion rests on such rows alone: a row that entered its sums at less
    than its weight would leave the gate shut on rows that are sound."""
    served = 0
    inside = []
    for seed in range(3):
        rng = np.random.default_rng([927, seed])
        X = rng.standard_normal((2000, 3)) * 0.4
        eta = 0.5 * X[:, 0]
        y = rng.gamma(100.0, np.exp(eta) / 100.0)
        spec = rp.spec.glm(
            "g",
            targets=["y"],
            features=FEATURES[:1],
            family="gamma",
            half_life=half_life,
            clock="t",
            gap_cap=1e300,
            emit_se_eta=True,
        )
        df = frame(X, y, np.arange(2000, dtype=float))
        out = rp.ModelBank([spec], threads=1).fit_predict(df).unnest("g")
        p = out["pred_y"].to_numpy().astype(float)
        se = out["se_eta_y"].to_numpy().astype(float)
        ok = np.isfinite(p)
        served += int(ok.sum())
        inside.append(np.abs(np.log(p[ok]) - eta[ok]) <= 1.96 * se[ok])
    assert served >= SUB_ROW[half_life], served
    assert np.concatenate(inside).mean() >= 0.95, np.concatenate(inside).mean()


def big_counts(level: float, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Poisson counts at a log-linear mean of about ``e^level``."""
    rng = np.random.default_rng([900, seed])
    X = rng.standard_normal((n, 3)) * 0.3
    return X, rng.poisson(np.exp(level + X @ np.array([0.5, -0.3, 0.4]))).astype(float)


@pytest.mark.parametrize("level", [1.0, 4.0, 6.0, 8.0, 12.0])
@pytest.mark.parametrize("half_life", [20.0, 200.0, 2000.0, 1e6])
def test_large_counts_with_no_refit_are_served(level: float, half_life: float) -> None:
    """Under ``refit_rows=0`` a Poisson stream with no gap is served from its
    first rows at every mean and half-life, and its fit ends within one
    standard error of statsmodels' decayed fit. One count of 17 or more
    identifies the level by itself, so a start judged by its level alone is
    over at its first row."""
    n = 1500
    X, y = big_counts(level, n, 0)
    spec = rp.spec.glm(
        "g",
        targets=["y"],
        features=FEATURES,
        family="poisson",
        half_life=half_life,
        refit_rows=0,
    )
    b = rp.ModelBank([spec], threads=1)
    out = b.fit_predict(frame(X, y, None)).unnest("g")
    assert out["pred_y"][15:].is_not_null().all()
    age = np.arange(n, dtype=float)[::-1]
    want, se = decayed_batch("poisson", "log", X, y, age * H / half_life)
    off = np.abs(b.coef()["coef"].to_numpy() - want) / se
    assert off.max() < 1.0, off


def test_a_group_past_the_refit_budget_is_served_as_one_inside_it() -> None:
    """Two groups of the same rows under a budget that holds one refit: the
    group past it keeps its one-pass fit, which is served on as many rows as
    the refitted one from the twentieth on, and to within a few hundredths
    of its log mean; the bank saved and loaded inside the start and after it
    goes on to the bit."""
    n = 600
    X, y = big_counts(6.0, n, 1)
    df = pl.concat(
        [
            frame(X, y, None).with_columns(g=pl.lit(g), i=pl.int_range(pl.len()))
            for g in ("inside", "past")
        ]
    ).sort("i", maintain_order=True)
    spec = rp.spec.glm(
        "g1",
        targets=["y"],
        features=FEATURES,
        family="poisson",
        half_life=H,
        group="g",
        # The adaptive refit reserves 256 KiB a group.
        refit_budget=1.5 * 262144 / 2**20,
    )
    b = rp.ModelBank([spec], threads=1)
    with pytest.warns(rp.ReadinessWarning, match='at group "past"'):
        out = b.fit_predict(df)
    given = dict(b.summary().select("group", "refit_given_up").iter_rows())
    assert given == {"inside": 0, "past": 1}
    preds = out.unnest("g1").with_columns(g=df["g"])
    inside, past = (
        preds.filter(pl.col("g") == g)["pred_y"].to_numpy().astype(float)[20:]
        for g in ("inside", "past")
    )
    assert np.isfinite(inside).all()
    assert np.isfinite(past).all()
    assert np.abs(np.log(past / inside)).max() < 0.05

    parts, at = rp.ModelBank([spec], threads=1), 0
    outs = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for cut in (1, 2, 3, 4, 6, 9, 500, 2 * n):
            outs.append(parts.fit_predict(df[at:cut]))
            parts, at = rp.ModelBank.load_bytes(parts.save_bytes()), cut
    drop = [c for c in out.unnest("g1").columns if c == "coef"]
    assert pl.concat(outs).unnest("g1").drop(drop).equals(out.unnest("g1").drop(drop))
