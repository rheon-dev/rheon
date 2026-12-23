"""`glm` after a history of less than one row (PLAN 870).

A target whose rows, aged by the decay of the row about to teach it, weigh
less than one of their own starts again on that row as a new stream starts:
its prediction on that row is still the held fit's, and the row is learned
as its first. Carried across a long gap the recursion latched: under a
half-life of 200 rows, after the refit had run, a gap of 20 half-lives left
7 of 10 binomial streams withholding every later row with an intercept in
the thousands, and a stretch of 50 half-lives with the target null on the
row clock 12 of 12.

The oracle is statsmodels' ``GLM`` with ``freq_weights = 0.5 ** (age /
half_life)``, the gap's step among the ages: the decayed batch fit of every
row, which the fit at the end of the stream is held to within one of its
standard errors. Each test failed on the build before the restart.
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
@pytest.mark.parametrize("refit_budget", [None, float("inf")])
def test_every_family_serves_again_after_a_gap(
    family: str, link: str, refit_budget: float | None
) -> None:
    """Under the default spec, and with no refit budget (the restarted
    target's refit armed again rather than given up: the default budget
    returns each group's reservation once its refits have run), each family
    and link after a gap of 20 half-lives: every coefficient under 50, at
    least 95% of the last 1,000 rows served, the fit at the end within a
    standard error of statsmodels' decayed batch fit. Carried across the
    gap, the binomial's intercept reached the thousands and 7 of 10 streams
    served nothing again."""
    worst, served, off = through_gap(family, link, 20.0, 0, refit_budget=refit_budget)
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
    fit is confident: along its own slopes to ``eta = 12``, target 0. With
    and without the penalty's re-solve, 8 of 8 streams latched carried
    across it."""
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
    step that decays the target's weight and teaches it nothing. Carried,
    12 of 12 streams latched."""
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


@pytest.mark.parametrize("refit_budget", [None, float("inf")])
def test_the_gap_row_alone_in_a_chunk_is_the_same_stream(refit_budget: float | None) -> None:
    """Chunk invariance across the restart: the stream in one chunk, and
    with the gap's row alone in a chunk of its own, the bank saved and
    loaded on either side of it, give the same frame and coefficients."""
    X, y = draw("binomial", "logit", 4000, 5)
    t = np.arange(4000, dtype=float)
    t[CUT:] += 20.0 * H
    df = frame(X, y, t)
    whole = bank("binomial", "logit", refit_budget=refit_budget)
    one = whole.fit_predict(df)
    parts = bank("binomial", "logit", refit_budget=refit_budget)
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
def test_a_refit_pending_at_the_gap_starts_again(family: str, cut: int, gap: float) -> None:
    """A refit still pending at the gap, its installed fit served, starts
    again too: carried across, the penalty's re-solve stepped the installed
    fit, which the start's cap does not hold, and streams like these served
    predictions of ``5e12`` and ``5e8`` against means under 1. Started
    again, no served row is more than 3 off in ``eta``, and from the row
    after the gap's every prediction is a new bank's fed the rows from the
    gap's row on."""
    for seed in range(3):
        X, y = draw(family, "log", cut + 400, 40 + seed)
        eta = -0.2 + X @ np.array([0.5, -0.3, 0.4])
        t = np.arange(cut + 400, dtype=float)
        t[cut:] += gap * H
        df = frame(X, y, t)
        b = bank(family, "log")
        b.fit_predict(df[:cut])
        p = b.fit_predict(df[cut:]).unnest("g")["pred_y"].to_numpy().astype(float)
        off = np.abs(np.log(np.maximum(p[1:], 1e-300)) - eta[cut + 1 :])
        assert not (np.isfinite(p[1:]) & (off > 3.0)).any(), f"seed {seed}"
        new = bank(family, "log")
        q = new.fit_predict(df[cut:]).unnest("g")["pred_y"].to_numpy().astype(float)
        np.testing.assert_array_equal(p[1:], q[1:], err_msg=f"seed {seed}")


def test_a_spec_with_no_groups_arms_its_refit_again() -> None:
    """Under the default ``refit_budget``, which returns each group's
    reservation as its refit runs, a spec with no groups has one stream for
    its life, so a target it starts again arms its refit as under a budget
    kept: from the row after the gap's, its predictions are a new bank's fed
    the rows from the gap's row on, and the same as under
    ``refit_budget=inf``."""
    X, y = draw("poisson", "log", N, 6)
    t = np.arange(N, dtype=float)
    t[CUT:] += 20.0 * H
    df = frame(X, y, t)
    preds = []
    for kw in ({}, {"refit_budget": float("inf")}):
        b = bank("poisson", "log", **kw)
        b.fit_predict(df[:CUT])
        preds.append(b.fit_predict(df[CUT:]).unnest("g")["pred_y"].to_numpy().astype(float))
    new = bank("poisson", "log").fit_predict(df[CUT:]).unnest("g")["pred_y"]
    np.testing.assert_array_equal(preds[0][1:], new.to_numpy().astype(float)[1:])
    np.testing.assert_array_equal(preds[0], preds[1])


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
    identifies the level by itself: read as the end of the start, that
    started the target again on every row, and none was served."""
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
