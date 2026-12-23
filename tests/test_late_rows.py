"""A row learned late counts as one row in every model.

Under ``label_clock`` a label may come after those of later rows, and its
row is then learned at ``weight * 0.5 ** (age / half_life)``, the weight it
would hold had its label come in order. A model that keeps the size of a
row's own weight (its decayed mean ``m = sum(a w) / sum(a)``, ``a`` a row's
decay) divides by it, so the row has to count as ``a`` there, not as a whole
row: otherwise a stream of weight 1 reads a mean under 1, and every penalty,
step and count formed over it is of lighter rows than the stream holds.

Two consequences are held on every kind that takes ``label_clock``:

- weights of 0 and 1 leave a mean of exactly 1, which a state does not
  write, however the labels fall;
- one factor on every weight moves no output, late rows or not, except for
  the kinds whose docs say that a weight counts (``test_weight_scale``).
"""

from __future__ import annotations

import json
import warnings
from statistics import NormalDist
from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp
from test_times_contract import (
    KINDS,
    LABEL_CLOCK_AS,
    NO_LABEL_CLOCK,
    delayed,
    fit,
    frame,
    full,
    unnest,
)
from test_weight_scale import EXCEPTIONS

TIER = "mixed"

ESSENTIAL = ("pa", "glm", "ewridge")
#: Every kind that takes ``label_clock`` and a weight: ``seqtest`` takes none,
#: and ``random_cut_forest`` one of 0 or 1 alone.
LATE = [k for k in KINDS if (k not in NO_LABEL_CLOCK or k in LABEL_CLOCK_AS) and k != "seqtest"]
SCALED = [k for k in LATE if k not in EXCEPTIONS and k != "random_cut_forest"]

#: A mean weight a state writes only where it is not 1.
UNIT_KEYS = frozenset({"own_size", "prior_unit", "prior_tau", "unit", "sized"})


def _param(kind: str):
    if kind in ESSENTIAL:
        return kind
    return pytest.param(kind, marks=pytest.mark.extended(reason="late rows beyond three kinds"))


def stream(kind: str) -> pl.DataFrame:
    """``frame(kind)`` with weights of 0 and 1, a step past ``gap_cap``, and
    label delays of 0 to 40: a third of the labels come at one of a few
    times, so that a row releases several at once."""
    df = frame(kind)
    r = np.random.default_rng(17)
    n = len(df)
    t = df["t"].to_numpy() + np.where(np.arange(n) >= n // 2, 200.0, 0.0)
    delay = np.floor(r.random(n) * 41.0)
    known = t + delay
    known = np.where(r.random(n) < 1 / 3, np.ceil(known / 10.0) * 10.0, known)
    # The first row's label comes after the second's.
    known[0] = t[3]
    known[1] = t[1]
    return df.with_columns(t=t, lt=known, w=(np.arange(n) % 13 != 5).astype(float))


def spec(kind: str) -> dict[str, Any]:
    s = {**delayed(full(kind), "label_clock"), "weight": "w"}
    if s.get("half_life") is not None:
        s["half_life"] = [20.0, 80.0] if isinstance(s["half_life"], list) else 20.0
    s["model"] = {**s["model"], **LABEL_CLOCK_AS.get(kind, {})}
    return s


def unit_keys(state: Any) -> set[str]:
    """The ``UNIT_KEYS`` a state's document holds, at any depth."""
    if isinstance(state, dict):
        here = {k for k, v in state.items() if k in UNIT_KEYS and v not in (None, [])}
        return here.union(*(unit_keys(v) for v in state.values()))
    if isinstance(state, list):
        return set().union(*(unit_keys(v) for v in state))
    return set()


@pytest.mark.parametrize("kind", [_param(k) for k in LATE])
def test_unit_weights_leave_a_mean_weight_of_one(kind):
    df = stream(kind)
    bank = rp.ModelBank([spec(kind)], threads=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank.fit_predict(df)
    assert unit_keys(json.loads(bank.write_json())) == set()


@pytest.mark.parametrize("kind", [_param(k) for k in SCALED])
def test_a_factor_on_every_weight_moves_no_output(kind):
    df = stream(kind)
    a = unnest(fit([spec(kind)], df))
    b = unnest(fit([spec(kind)], df.with_columns(pl.col("w") * 1024.0)))
    moved = {}
    for f in a.columns:
        if not a.schema[f].is_numeric() or f.startswith("weight_sum"):
            continue
        x, y = (c[f].cast(pl.Float64).to_numpy() for c in (a, b))
        if not np.array_equal(np.isfinite(x), np.isfinite(y)):
            moved[f] = "rows"
        elif (gap := np.nanmax(np.append(np.abs(x - y) / (1e-9 + np.abs(x)), 0.0))) > 1e-9:
            moved[f] = float(gap)
    assert not moved


#: What ``"auto"`` holds the loop gain times the rows waiting under.
HELD_GAIN_BOUND = 0.5

#: The conformal trackers' forms: one level's radius, its two signed sides,
#: and a list of levels of each.
CONFORMAL = {
    "one": {"conformal": 0.9},
    "sides": {"conformal": 0.8, "conformal_symmetric": False},
    "levels": {"conformal": [0.5, 0.9]},
    "sides of levels": {"conformal": [0.5, 0.9], "conformal_symmetric": False},
}


def conformal_frame(delay: str, weights: str, n: int = 400) -> pl.DataFrame:
    r = np.random.default_rng(885)
    t = np.cumsum(r.choice([1.0, 2.0, 3.0], size=n))
    x = r.normal(size=n)
    late = np.floor(r.random(n) * 41.0) if delay == "uneven" else np.full(n, 20.0)
    w = {"ones": np.ones(n), "uneven": np.exp(r.normal(size=n)), "zeros": np.arange(n) % 7 != 3}
    y = 1.0 + x + r.standard_t(4, n)
    return pl.DataFrame({"t": t, "lt": t + late, "x": x, "y": y, "w": w[weights].astype(float)})


def conformal_spec(
    form: str, rate: float | str, window: float | None, name: str = "m", **kw: Any
) -> dict[str, Any]:
    kw = {"gap_cap": 50.0, "half_life": 20.0, **kw}
    return rp.spec.ewridge(
        name,
        targets=["y"],
        features=["x"],
        clock="t",
        window_size=window,
        label_clock="lt",
        weight="w",
        emit_sigma=True,
        conformal_rate=rate,
        **CONFORMAL[form],
        **kw,
    )


@pytest.mark.parametrize("form", CONFORMAL)
def test_unit_weights_leave_the_conformal_steps_mean_weight_at_one(form):
    """The step reads a row's weight over the stream's mean weight, which on
    weights of 0 and 1 is 1, however late the labels come."""
    bank = rp.ModelBank([conformal_spec(form, 0.05, None)], threads=1)
    bank.fit_predict(conformal_frame("uneven", "zeros"))

    def means(v: Any) -> list[float]:
        if isinstance(v, dict):
            here = [v["w_mean"]] if "cov_w" in v else []
            return here + [m for x in v.values() for m in means(x)]
        return [m for x in v for m in means(x)] if isinstance(v, list) else []

    got = means(json.loads(bank.write_json()))
    assert got == [1.0] * (2 if "levels" in form else 1)


@pytest.mark.parametrize("window", [None, 60.0])
@pytest.mark.parametrize("rate", [0.05, "auto"])
@pytest.mark.parametrize("weights", ["ones", "uneven", "zeros"])
@pytest.mark.parametrize("delay", ["uneven", "equal"])
@pytest.mark.parametrize("form", ["one", "sides"])
def test_the_conformal_multiplier_is_its_definition(form, delay, weights, rate, window):
    """The multiplier behind each interval, summed again over every row
    learned at each step, each at its own time and weight::

        m += eta * (w_t / wbar) * (miss - alpha)
        wbar = sum(a w) / sum(a),   nbar = sum(a n) / sum(a)

    ``a = 0.5 ** (age / half_life)`` a row's decay, ``n`` the rows waiting as
    it was learned, and ``eta = rate / (1 + rate * g * nbar / c)``. The step
    itself takes no ``a``. Under one delay for every row none is late, the
    control."""
    df = conformal_frame(delay, weights)
    out = unnest(fit([conformal_spec(form, rate, window)], df))
    col = {c: df[c].to_numpy() for c in df.columns}
    f = {
        c: out[f"{c}_y"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        for c in ("pred", "sigma", "lo", "hi")
    }
    resid = col["y"] - f["pred"]
    alpha = 1.0 - CONFORMAL[form]["conformal"]
    tail = alpha if form == "one" else alpha / 2
    z = NormalDist().inv_cdf(1.0 - alpha / 2)
    gain = NormalDist().pdf(z) * (2 if form == "one" else 1)
    base = 0.05
    waiting: list[int] = []
    learned: list[tuple[float, float, float]] = []  # own time, own weight, rows waiting
    newest = -np.inf
    released = 0
    m = np.full(2, np.nan)  # below, above
    checked = late = 0
    for i in range(len(df)):
        due = [j for j in waiting if col["lt"][j] <= col["t"][i]] if col["w"][i] > 0 else []
        for j in sorted(due, key=lambda j: (col["lt"][j], j)):
            waiting.remove(j)
            late += col["t"][j] < newest
            newest = max(newest, col["t"][j])
            if not np.isfinite(resid[j]):
                continue
            learned.append((col["t"][j], col["w"][j], len(waiting) if rate == "auto" else 0))
            p, w, held = np.array(learned).T
            a = 0.5 ** ((newest - p) / 20.0)
            wbar, nbar = (a * w).sum() / a.sum(), (a * held).sum() / a.sum()
            if np.isnan(m[0]):
                released += 1
                if released >= 1.0 + nbar:
                    m[:] = z
                continue
            shown = np.array([f["pred"][j] - f["lo"][j], f["hi"][j] - f["pred"][j]])
            if not np.isfinite(shown).all():
                continue
            e = np.array([-resid[j], resid[j]])
            miss = e > shown
            if form == "one":
                miss[:] = miss.any()
            eta = base / (1.0 + base * gain * nbar / HELD_GAIN_BOUND)
            m += eta * (w[-1] / wbar) * (miss - tail)
            if form == "one":
                m = np.maximum(m, 0.0)
        if col["w"][i] > 0:  # a weightless row teaches nothing and waits for no label
            waiting.append(i)
        if np.isfinite(f["lo"][i]):
            q = np.array([f["pred"][i] - f["lo"][i], f["hi"][i] - f["pred"][i]])
            # The start is the library's own normal quantile, within 2e-9.
            np.testing.assert_allclose(q / f["sigma"][i], m, rtol=1e-8, err_msg=f"row {i}")
            checked += 1
    assert checked > 300
    assert late > 100 if delay == "uneven" else late == 0


#: Label delays that go with the target's error ``e``, of unit variance, and
#: one that does not.
DELAYS = {
    "large late": lambda e, r: np.minimum(np.round(12 * np.abs(e)), 60.0),
    "large early": lambda e, r: np.clip(np.round(30 - 12 * np.abs(e)), 0.0, 30.0),
    "high late": lambda e, r: np.clip(np.round(10 + 8 * e), 0.0, 60.0),
    "unrelated": lambda e, r: r.integers(0, 31, e.size).astype(float),
}


def dependent_frame(kind: str, weighted: bool, n: int) -> pl.DataFrame:
    r = np.random.default_rng(885)
    x, e = r.normal(size=n), r.standard_t(5, n) / np.sqrt(5 / 3)
    t = np.arange(n, dtype=float)
    w = r.uniform(0.5, 1.5, n) if weighted else np.ones(n)
    return pl.DataFrame({"t": t, "lt": t + DELAYS[kind](e, r), "x": x, "y": 2.0 * x + e, "w": w})


#: No gate, so that every row past the start is shown an interval.
OPEN = {"min_weight": 0.0, "max_error_inflation": float("inf")}


def off_its_share(df: pl.DataFrame, out: pl.DataFrame, form: str, start: int) -> dict[str, Any]:
    """Each level whose share of rows missed is more than four standard errors
    from its target, of the rows shown an interval from row ``start`` on. The
    standard error is a share's over those rows were each missed by a coin's
    toss; the tracker, which answers each miss, holds it closer than a coin
    would. Where a level's two sides are tracked apart, each is held to half
    its misses."""
    y = df["y"].to_numpy()[start:]
    coverage = CONFORMAL[form]["conformal"]
    off = {}
    for c in coverage if isinstance(coverage, list) else [coverage]:
        tag = f"_c{c}" if isinstance(coverage, list) else ""
        lo, hi, cover = (
            out[f"{f}{tag}_y"].cast(pl.Float64).fill_null(np.nan).to_numpy()[start:]
            for f in ("lo", "hi", "coverage")
        )
        shown = np.isfinite(lo) & np.isfinite(hi)
        assert shown.mean() > 0.999
        assert ((cover >= 0) & (cover <= 1)).all()
        below, above = float((y < lo)[shown].mean()), float((y > hi)[shown].mean())
        shares = [(below + above, 1 - c)]
        if "sides" in form:
            shares += [(below, (1 - c) / 2), (above, (1 - c) / 2)]
        if any(abs(p - a) > 4 * (a * (1 - a) / y.size) ** 0.5 for p, a in shares):
            off[f"{form} {c}"] = (round(below, 4), round(above, 4))
    return off


@pytest.mark.parametrize("half_life", [10.0, 40.0])
@pytest.mark.parametrize("weighted", [False, True], ids=["ones", "weights"])
@pytest.mark.parametrize("kind", DELAYS)
def test_the_interval_covers_its_share_whatever_the_delay_goes_with(kind, weighted, half_life):
    """``conformal`` promises a share of rows, with no condition on what the
    labels' delay depends on. The steps on ``m`` sum to its own move, so the
    miss rate as the steps weigh it is ``alpha``; the share of rows missed is
    that rate only where a step's weight has nothing to do with the row's
    delay. Stepping by the aged weight covered 0.80 to 0.94 of these rows."""
    df = dependent_frame(kind, weighted, 22_000)
    forms = [(f, r) for f in CONFORMAL for r in (0.05, "auto")]
    specs = [conformal_spec(f, r, None, f"{f} {r}", half_life=half_life, **OPEN) for f, r in forms]
    res = rp.ModelBank(specs, threads=1).fit_predict(df)
    off = {}
    for f, r in forms:
        name = f"{f} {r}"
        found = off_its_share(df, res.select(name).unnest(name), f, 2000)
        off |= {f"{k} at {r}": v for k, v in found.items()}
    assert not off


#: Delays, at a half-life of 2, on both sides of the age past which a decay is
#: 0 in a double, which is 1,075 half-lives.
AT_THE_DECAYS_END = {"just_above_0": 2140.0, "0": 2200.0}


@pytest.mark.parametrize("decay", AT_THE_DECAYS_END)
@pytest.mark.parametrize("form", CONFORMAL)
def test_a_label_at_the_end_of_the_decays_range_moves_the_interval_whole(form, decay):
    """A label some 1,100 half-lives behind the newest row learned comes at a
    decay that is 0 in a double, and one of 1,070 at the last few doubles
    above it. The fit takes next to nothing from either row, and the interval
    still owes each its share: here every error past two standard deviations
    is known so late, and an interval that heard of the others alone would
    miss those rows beside its share of the rest."""
    delay = AT_THE_DECAYS_END[decay]
    # The label is learned at the first row at or past it, so up to a row on.
    assert (0.5 ** ((delay + 1.0) / 2.0) > 0.0) == (decay == "just_above_0")
    assert (0.5 ** (delay / 2.0) > 0.0) == (decay == "just_above_0")
    df = dependent_frame("unrelated", False, 26_000)
    e = (df["y"] - 2.0 * df["x"]).to_numpy()
    df = df.with_columns(lt=df["t"].to_numpy() + np.where(np.abs(e) > 2.0, delay, 0.0))
    spec = conformal_spec(form, 0.05, None, gap_cap=5000.0, half_life=2.0, **OPEN)
    assert not off_its_share(df, unnest(fit([spec], df)), form, 6000)


def saved(state: Any, key: str) -> Any:
    """The first value a state's document holds under ``key``, at any depth."""
    if isinstance(state, dict):
        if state.get(key) is not None:
            return state[key]
        state = list(state.values())
    if isinstance(state, list):
        return next((v for x in state if (v := saved(x, key)) is not None), None)
    return None


def learned_by_the_end(
    df: pl.DataFrame, resid: np.ndarray, delay: str
) -> tuple[np.ndarray, ...]:
    """The rows learned by the last row, in the order they were: each one's
    age behind the newest of them, its own weight and its residual. A label is
    known at the first row of weight above 0 at or past it. Under one delay
    for every row none is late, the control."""
    t, lt, w = (df[c].to_numpy() for c in ("t", "lt", "w"))
    of_weight = t[w > 0]
    known = np.searchsorted(of_weight, lt)
    j = np.flatnonzero((w > 0) & (known < of_weight.size) & np.isfinite(resid))
    j = j[np.lexsort((j, lt[j]))]
    late = (t[j] < np.maximum.accumulate(t[j])).sum()
    assert late > 100 if delay == "uneven" else late == 0
    return t[j].max() - t[j], w[j], resid[j]


@pytest.mark.parametrize("delay", ["uneven", "equal"])
@pytest.mark.parametrize("weights", ["ones", "uneven", "zeros"])
@pytest.mark.parametrize("memory", [None, 5.0, 60.0, float("inf")])
def test_the_selection_score_ages_a_late_row_at_its_own_memory(memory, weights, delay):
    """The score that ranks a grid's slots, summed over the rows in their own
    places, whatever order their labels came in::

        S = sum(a w e**2) / sum(a w),   R = sum(a)

    ``a = 0.5 ** (age / selection_half_life)``, one memory for every slot, by
    default the geometric mean of the grid's half-lives."""
    df = conformal_frame(delay, weights)
    grid = [8.0, 40.0]
    spec = conformal_spec("one", 0.05, None, half_life=grid, emit_selected=True, **OPEN)
    bank = rp.ModelBank([{**spec, "selection_half_life": memory}], threads=1)
    out = unnest(bank.fit_predict(df))
    scores = np.array(saved(json.loads(bank.write_json()), "selection")).reshape(-1, 3)
    assert len(scores) == len(grid)
    for hl, got in zip(grid, scores, strict=True):
        resid = out[f"resid_y@h{hl:g}"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        age, w, e = learned_by_the_end(df, resid, delay)
        a = 0.5 ** (age / (memory or np.sqrt(8.0 * 40.0)))
        want = [(a * w * e**2).sum() / (a * w).sum(), (a * w).sum(), a.sum()]
        np.testing.assert_allclose(got, want, rtol=1e-11)


@pytest.mark.parametrize("delay", ["uneven", "equal"])
@pytest.mark.parametrize("weights", ["ones", "uneven", "zeros"])
def test_the_drift_detectors_mean_counts_a_late_row_by_its_age(weights, delay):
    """Page-Hinkley's reference is the errors' mean, decayed on the clock at
    the model's rate: a late row's error is ``0.5 ** (age / half_life)`` of
    one, whatever the row weighs. The first error has no scale to be read in."""
    df = conformal_frame(delay, weights)
    bank = rp.ModelBank(
        [conformal_spec("one", 0.05, None, emit_drift=True, drift_threshold=1e9, **OPEN)], threads=1
    )
    out = unnest(bank.fit_predict(df))
    resid = out["resid_y"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    age, _, _ = learned_by_the_end(df, resid, delay)
    detector = saved(json.loads(bank.write_json()), "drift")
    np.testing.assert_allclose(saved(detector, "w"), (0.5 ** (age[1:] / 20.0)).sum(), rtol=1e-11)
