"""`expectile`'s solve schedule through the bank (docs/PLAN.md task 607):
``solve_every`` and ``max_rows_between_solves`` as :func:`ewridge`'s, held to
statsmodels where it computes the fit (a window's rows, the first rows'
refit, the least-squares fit at one half) and to the batch fit's sampling
error under decay; left out, every row solves, to the bit; chunks, a save,
rows of weight 0 and the refusals.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from statsmodels.robust.norms import LeastSquares, MQuantileNorm

from rheon import polars as rp

TIER = "essential"
INF = float("inf")
EXACT = 1e-12


def design(k: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """An intercept and ``k - 1`` standard normal features, a target on a
    line with skewed noise, so the levels' fits differ by more than
    rounding."""
    rng = np.random.default_rng([607, seed, k])
    X = np.empty((n, k))
    X[:, 0] = 1.0
    X[:, 1:] = rng.standard_normal((n, k - 1))
    y = X @ rng.normal(0.0, 1.0, k) + 1.5 * (rng.exponential(1.0, n) - 1.0)
    return X, y


def frame(X: np.ndarray, y: np.ndarray, **cols: object) -> pl.DataFrame:
    return pl.DataFrame({**{f"x{j}": X[:, j] for j in range(1, X.shape[1])}, "y": y, **cols})


def spec(k: int, tau: float, **kw: object) -> dict:
    kw = {"half_life": INF, "min_weight": 0.0, "ridge": 0.0, **kw}
    return rp.spec.expectile(
        "m", targets=["y"], features=[f"x{j}" for j in range(1, k)], expectile=tau, **kw
    )


def rlm(X: np.ndarray, y: np.ndarray, v: np.ndarray, tau: float) -> np.ndarray:
    """The weighted expectile regression by statsmodels."""
    keep = v > 0
    r = np.sqrt(v[keep])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = sm.RLM(r * y[keep], r[:, None] * X[keep], M=MQuantileNorm(tau, LeastSquares()))
        return np.asarray(m.fit(tol=1e-14, maxiter=500).params)


def rows_of(s: dict, df: pl.DataFrame) -> pl.DataFrame:
    return rp.ModelBank([s]).fit_predict(df).select("m").unnest("m")


def coef_after(s: dict, df: pl.DataFrame) -> np.ndarray:
    bank = rp.ModelBank([s])
    bank.fit(df)
    return bank.coef()["coef"].to_numpy()


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a) - b)) / np.max(np.abs(b)))


@pytest.mark.parametrize("tau", [0.2, 0.9])
@pytest.mark.parametrize("every", [7, 10])
def test_a_window_on_a_schedule_is_statsmodels_fit_at_each_solve(tau, every):
    """Under ``solve_every = n`` rows a window is refit on every ``n``-th
    row: each row's prediction is statsmodels' fit of the window as it
    stood at the last solve before it, and not the window's at the row."""
    k, n, w = 3, 200, 50
    X, y = design(k, n, 1)
    pred = rows_of(spec(k, tau, window_rows=w, solve_every=float(every)), frame(X, y))
    pred = pred["pred_y"].to_numpy()
    moved = 0
    for t in range(80, n):
        last = t // every * every  # rows 1..last learned at the last solve
        rows = np.arange(max(0, last - w), last)
        want = X[t] @ rlm(X[rows], y[rows], np.ones(len(rows)), tau)
        assert abs(pred[t] - want) <= EXACT * max(1.0, abs(want)), (t, pred[t], want)
        now = X[t] @ rlm(X[t - w : t], y[t - w : t], np.ones(w), tau)
        moved += abs(now - want) > 1e-6
    assert moved > 0.5 * (n - 80)


def test_the_first_rows_refit_is_statsmodels_fit_whatever_the_schedule():
    """The first rows' refit runs on the row its buffer fills, a row no
    solve falls on, and is statsmodels' fit of those rows."""
    k, rows, tau = 4, 301, 0.7
    X, y = design(k, rows, 2)
    for every, cap in ((50.0, None), (INF, 40), (1e18, None)):
        s = spec(k, tau, refit_rows=rows, solve_every=every, max_rows_between_solves=cap)
        coef = coef_after(s, frame(X, y))
        assert rel(coef, rlm(X, y, np.ones(rows), tau)) < EXACT, (every, cap)


@pytest.mark.parametrize("every", [3.0, 25.0])
def test_at_one_half_each_solve_is_the_decayed_least_squares_fit(every):
    """At ``tau = 0.5`` every side weighs 1/2, so the sums are the decayed
    least squares' whatever fit judged the sides: at each solve the
    coefficients are statsmodels' ``WLS`` of every row so far, and between
    solves they stand still."""
    k, n, h = 4, 1200, 300.0
    X, y = design(k, n, 3)
    s = spec(k, 0.5, half_life=h, refit_rows=0, solve_every=every)
    for m in (int(n // every * every), int(n // every * every) - 1):
        coef = coef_after(s, frame(X[:m], y[:m]))
        last = int(m // every * every)
        v = 0.5 ** ((last - 1 - np.arange(last)) / h)
        want = np.asarray(sm.WLS(y[:last], X[:last], weights=v).fit().params)
        assert rel(coef, want) < 1e-10, (m, coef, want)


@pytest.mark.parametrize("tau", [0.1, 0.9])
def test_a_schedule_stands_within_the_batch_fits_sampling_error(tau):
    """The one pass solved every 25 rows under decay: its fitted values at
    the last solve stand within twice ``sqrt(p / n_kish)`` residual scales
    of the exact decayed fit's, as the one pass solved on every row does."""
    k, n, h = 3, 2000, 200.0
    X, y = design(k, n, 4)
    for every in (None, 25.0):
        b = coef_after(spec(k, tau, half_life=h, refit_rows=0, solve_every=every), frame(X, y))
        v = 0.5 ** ((n - 1 - np.arange(n)) / h)
        exact = rlm(X, y, v, tau)
        r = y - X @ exact
        scale = np.sqrt(np.sum(v * r * r) / np.sum(v))
        gap = (X @ (b - exact)) / scale
        rms = float(np.sqrt(np.sum(v * gap * gap) / np.sum(v)))
        kish = np.sum(v) ** 2 / np.sum(v * v)
        assert rms <= 2.0 * np.sqrt(k / kish), (every, rms)


def test_left_out_and_zero_solve_on_every_row_to_the_bit():
    """``solve_every`` left out, ``0`` and ``0`` beside a row cap give the
    same output, every field, to the bit; and a spec reports what it was
    given, leaving out what was not."""
    X, y = design(3, 500, 5)
    df = frame(X, y, w=np.random.default_rng(6).uniform(0.2, 2.0, 500))
    base = dict(half_life=100.0, ridge=0.1, weight="w")
    want = rows_of(spec(3, 0.8, **base), df)
    for kw in (dict(solve_every=0.0), dict(solve_every=0.0, max_rows_between_solves=5)):
        assert rows_of(spec(3, 0.8, **base, **kw), df).equals(want, null_equal=True), kw
    assert "solve_every" not in spec(3, 0.8, **base)["model"]
    got = rp.ModelBank([spec(3, 0.8, solve_every=5.0, max_rows_between_solves=3)]).specs
    assert got[0]["model"]["solve_every"] == 5.0
    assert got[0]["model"]["max_rows_between_solves"] == 3


@pytest.mark.parametrize(
    "kw",
    [
        dict(half_life=40.0, ridge=0.1, solve_every=6.5, clock="t"),
        dict(half_life=40.0, ridge=0.1, solve_every=INF, max_rows_between_solves=9),
        dict(window_rows=40, solve_every=4.0, clock="t"),
        dict(window_size=25.0, solve_every=3.0, clock="t"),
        dict(half_life=INF, solve_every=30.0),
    ],
    ids=["clock", "row_cap", "window_rows", "window_size", "adaptive"],
)
def test_chunks_and_a_save_change_nothing(kw, tmp_path):
    """One chunk, chunks of 37 rows, and a save and a load midway give the
    same output on a schedule, to the bit, ``coef`` aside (a chunk's last
    row reports it)."""
    X, y = design(3, 400, 7)
    t = np.cumsum(np.random.default_rng(8).integers(1, 6, 400) * 0.25)
    df = frame(X, y, t=t)
    s = spec(3, 0.8, **({"gap_cap": 1e9} if "clock" in kw else {}), **kw)
    one = rows_of(s, df)
    keep = [c for c in one.columns if c != "coef"]
    bank = rp.ModelBank([s])
    many = pl.concat([bank.fit_predict(df.slice(i, 37)) for i in range(0, 400, 37)])
    assert many.select("m").unnest("m").select(keep).equals(one.select(keep), null_equal=True)
    bank = rp.ModelBank([s])
    first = bank.fit_predict(df.slice(0, 211))
    path = tmp_path / "state.bin"
    bank.save(path)
    rest = rp.ModelBank.load(path).fit_predict(df.slice(211))
    split = pl.concat([first, rest]).select("m").unnest("m")
    assert split.select(keep).equals(one.select(keep), null_equal=True)


@pytest.mark.parametrize(
    "kw",
    [
        dict(solve_every=INF, max_rows_between_solves=4),
        dict(solve_every=2.5, clock="t", gap_cap=1e9),
        dict(window_rows=30, solve_every=INF, max_rows_between_solves=3),
    ],
    ids=["row_cap", "clock", "window"],
)
def test_rows_of_weight_zero_change_no_solve(kw):
    """A row of weight 0 is no row of the cap and moves no clock: the other
    rows' outputs are those of the stream without it, to the bit, and it is
    predicted as any row is."""
    X, y = design(3, 400, 9)
    rng = np.random.default_rng(10)
    w = rng.uniform(0.5, 1.5, 400)
    w[rng.random(400) < 0.15] = 0.0
    t = np.cumsum(rng.integers(1, 6, 400) * 0.25)
    df = frame(X, y, w=w, t=t)
    base = dict(half_life=50.0, ridge=0.1) if "window_rows" not in kw else {}
    s = spec(3, 0.8, weight="w", **base, **kw)
    whole = rows_of(s, df)
    kept = rows_of(s, df.filter(pl.col("w") > 0))
    weighted = whole.filter(df["w"] > 0)
    for f in ("pred_y", "resid_y", "weight_sum"):
        assert weighted[f].equals(kept[f], null_equal=True), f
    late = whole.filter((df["w"] == 0) & (pl.int_range(df.height) > 100))
    assert late["pred_y"].null_count() == 0


@pytest.mark.parametrize(
    ("kw", "words"),
    [
        (dict(solve_every=-1.0), "solve_every must be at least 0"),
        (dict(max_rows_between_solves=0), "max_rows_between_solves"),
    ],
)
def test_the_schedule_is_refused_by_name(kw, words):
    with pytest.raises(ValueError, match=words):
        rp.ModelBank([spec(3, 0.8, **kw)])
