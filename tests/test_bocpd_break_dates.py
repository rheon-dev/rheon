"""``bocpd``'s ``max_break_date_error``: the runs kept too light for
``prune_below`` so that a break has a run begun near it.

A run that ``prune_below`` drops in its first rows never comes back, and with
five features or more that is the run of most breaks. The tolerance keeps
enough of them. What it approximates is the posterior with nothing pruned,
which ``max_break_date_error = 0`` is: the first test holds it to ``prune_below =
0``, to the bit, which ``test_bocpd.py`` and ``test_second_opinion_bocpd.py``
hold to the recursion written out and to ``bayesian_changepoint_detection``.
The rest hold the default to it, in every form the model takes, and the
approximation's masses are held to the package in
``test_second_opinion_bocpd.py``.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.special import logsumexp

from rheon import polars as rp

TIER = "essential"

TOL = 0.5
BREAKS = (150, 330)
ROWS = 520


def spec(d: int, **kw: Any) -> dict[str, Any]:
    return rp.spec.bocpd("b", features=[f"x{i}" for i in range(d)], **kw)


def frame(x: np.ndarray, **extra: Any) -> pl.DataFrame:
    return pl.DataFrame({f"x{i}": x[:, i] for i in range(x.shape[1])} | extra)


def run(df: pl.DataFrame, d: int, **kw: Any) -> tuple[pl.DataFrame, rp.ModelBank]:
    bank = rp.ModelBank([spec(d, **kw)])
    return bank.fit_predict(df)["b"].struct.unnest(), bank


def quieter(seed: int, d: int, n: int = ROWS, breaks: tuple[int, ...] = BREAKS) -> np.ndarray:
    """Normal rows whose every spread halves at the first break and doubles
    back at the next: the halving is the break ``prune_below`` misses."""
    sd = np.ones(n)
    for i, at in enumerate(breaks):
        sd[at:] = 0.5 if i % 2 == 0 else 1.0
    return np.random.default_rng(seed).standard_normal((n, d)) * sd[:, None]


#: The forms, each with its features, and the columns it needs.
FORMS: dict[str, tuple[int, dict[str, Any]]] = {
    "diag": (8, {}),
    "diag, one feature": (1, {}),
    "diag, twenty features": (20, {}),
    "full": (6, {"covariance_type": "full"}),
    "fixed level": (8, {"prior_level": "fixed"}),
    "known variance": (8, {"obs_var": 1.0}),
    "robust": (4, {"robust_beta": 0.05}),
    "hazard by the row": (8, {"hazard_col": "h"}),
    "hazard on the clock": (8, {"hazard": 200.0, "clock": "t", "gap_cap": 50.0}),
    "negative binomial": (8, {"hazard_kind": "neg_binomial", "hazard_k": 3, "hazard_p": 0.015}),
    "weights": (8, {"weight": "w"}),
}


def rows_of(form: str, seed: int) -> tuple[pl.DataFrame, int, dict[str, Any]]:
    d, kw = FORMS[form]
    x = quieter(seed, d)
    if form == "known variance":
        # Its spread is given, so its breaks are of level: 0.7 up, and back.
        x = np.random.default_rng(seed).standard_normal((ROWS, d))
        x[BREAKS[0] : BREAKS[1]] += 1.0
    if form == "diag, one feature":
        x[BREAKS[0] : BREAKS[1]] += 1.5
    rng = np.random.default_rng(1000 + seed)
    # Shared stamps among the steps, whose rows no break can come between.
    steps = rng.integers(0, 3, ROWS).astype(float)
    return (
        frame(
            x,
            h=rng.uniform(150.0, 350.0, ROWS),
            t=np.cumsum(steps),
            w=rng.choice([0.5, 1.0, 1.5], ROWS),
        ),
        d,
        kw,
    )


@pytest.mark.parametrize("form", FORMS)
def test_a_tolerance_of_zero_is_no_pruning_to_the_bit(form):
    """Every run of any mass stays, as under ``prune_below = 0``: the same
    numbers in every field. A clock hazard gives rows of a shared stamp a
    chance of nothing, whose runs ``prune_below = 0`` holds and the tolerance
    does not; they are in no sum."""
    df, d, kw = rows_of(form, 0)
    exact, _ = run(df, d, prune_below=0.0, **kw)
    zero, _ = run(df, d, max_break_date_error=0.0, **kw)
    assert exact.equals(zero, null_equal=True)
    pruned, _ = run(df, d, max_break_date_error=math.inf, **kw)
    assert not exact.equals(pruned, null_equal=True)


def likely_ages(bank: rp.ModelBank) -> tuple[int, int]:
    """The least and the greatest age the whole posterior leaves in doubt: all
    but a thousandth of its mass lies between them, half of that on a side."""
    state = json.loads(bank.write_json())["states"][0][0][1]["models"][0]["model"]["Bocpd"]
    age = np.array([r["len"] for r in state["runs"]], dtype=float)
    # A run of no mass, minus infinity, is written as a null or a word.
    log = np.array([lj if isinstance(lj, float) else -np.inf for lj in state["logjoint"]])
    share = np.cumsum(np.exp(log - logsumexp(log)))
    lo, hi = np.searchsorted(share, [5e-4, 1.0 - 5e-4])
    return int(age[lo]), int(age[min(hi, len(age) - 1)])


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("tol", [TOL, 0.15])
def test_a_break_is_dated_within_the_tolerance_of_the_whole_posterior(form, tol):
    """At the last row of each regime, and 60 rows before it: the age the model
    gives the regime is one the whole posterior leaves in doubt, or younger
    than one by at most ``tol`` of it. That posterior is the one with every
    run kept."""
    for seed in range(2):
        df, d, kw = rows_of(form, seed)
        whole = rp.ModelBank([spec(d, max_break_date_error=0.0, **kw)])
        model = rp.ModelBank([spec(d, max_break_date_error=tol, **kw)])
        start = 0
        for end in (BREAKS[0], BREAKS[1] - 60, BREAKS[1], ROWS - 60, ROWS):
            whole.fit_predict(df[start:end])
            lo, hi = likely_ages(whole)
            model.fit_predict(df[start:end])
            start = end
            got = model.predict(df[:1])["b"].struct.field("run_mode").item()
            assert (1.0 - tol) * lo <= got <= hi, (seed, end, lo, got, hi)
        assert model.summary("b")["n_recovered"].item() is not None


@pytest.mark.parametrize(
    ("covariance_type", "d"),
    [("diag", 8), ("diag", 20), ("full", 8)],
)
def test_the_breaks_prune_below_alone_misses_are_found(covariance_type, d):
    """The default finds and counts the halved spread that ``prune_below``
    alone misses on every stream."""
    for seed in range(3):
        df = frame(quieter(seed, d, 500, (300,)))
        kw: dict[str, Any] = {"covariance_type": covariance_type}
        alone, off = run(df, d, max_break_date_error=math.inf, **kw)
        default, on = run(df, d, **kw)
        assert 499 - alone["run_mode"][-1] < 250
        assert 297 <= 499 - default["run_mode"][-1] <= 300 + TOL * 199
        assert on.summary("b")["n_recovered"].item() >= 1
        assert off.summary("b")["n_recovered"].item() is None
        assert (on.summary("b")["n_capped"].item(), off.summary("b")["n_capped"].item()) == (
            0,
            None,
        )


@pytest.mark.parametrize("form", ["diag", "full", "robust", "hazard on the clock", "weights"])
def test_chunks_a_save_and_groups_change_nothing(form):
    """One chunk, many, a file saved and loaded between every two, and two
    groups' rows interleaved give the same numbers and the same count."""
    df, d, kw = rows_of(form, 3)
    whole, bank = run(df, d, **kw)
    count = bank.summary("b")["n_recovered"].item()
    parts, loaded = [], rp.ModelBank([spec(d, **kw)])
    edges = [0, 1, 7, 140, 152, 155, 200, 331, 400, ROWS]
    for a, b in zip(edges, edges[1:], strict=False):
        parts.append(loaded.fit_predict(df[a:b])["b"].struct.unnest())
        loaded = rp.ModelBank.load_bytes(loaded.save_bytes(), specs=[spec(d, **kw)])
    assert pl.concat(parts).equals(whole, null_equal=True)
    assert loaded.summary("b")["n_recovered"].item() == count

    other, _, _ = rows_of(form, 4)
    both = pl.concat(
        [
            df.with_row_index("row").with_columns(g=pl.lit("a")),
            other.with_row_index("row").with_columns(g=pl.lit("b")),
        ]
    ).sort("row", "g")
    grouped = rp.ModelBank([spec(d, group="g", **kw)])
    out = grouped.fit_predict(both)["b"].struct.unnest()
    mine = out.filter((both["g"] == "a").to_numpy())
    assert mine.equals(whole, null_equal=True)
    assert grouped.summary("b").filter(pl.col("group") == "a")["n_recovered"].item() == count


def test_a_row_of_no_weight_moves_no_run():
    """Rows of weight 0 among the others, wild ones, leave every other row's
    numbers and the count as they were."""
    df, d, _ = rows_of("diag", 5)
    df = df.with_columns(w=pl.lit(1.0))
    whole, bank = run(df, d, weight="w")
    at = [3, 149, 150, 151, 152, 200, 420]
    wild = df[at].with_columns(pl.col(f"x{i}") + 1e3 for i in range(d)).with_columns(w=pl.lit(0.0))
    mixed = pl.concat(
        [
            df.with_row_index("row").with_columns(k=pl.lit(1)),
            wild.insert_column(0, pl.Series("row", at, pl.UInt32)).with_columns(k=pl.lit(0)),
        ]
    ).sort("row", "k")
    out, again = run(mixed, d, weight="w")
    kept = out.filter((mixed["k"] == 1).to_numpy())
    assert kept.equals(whole, null_equal=True)
    assert again.summary("b")["n_recovered"].item() == bank.summary("b")["n_recovered"].item()


def lengths(bank: rp.ModelBank) -> list[int]:
    state = json.loads(bank.write_json())["states"][0][0][1]
    return [int(r["len"]) for r in state["models"][0]["model"]["Bocpd"]["runs"]]


def test_the_runs_held_grow_as_the_log_of_the_regime():
    """The state's size on a stream with no break: a few runs for each
    doubling of the rows, not one a row, and every one of them as near the
    next as the tolerance asks."""
    d = 8
    x = np.random.default_rng(6).standard_normal((4_000, d))
    for tol in (0.5, 0.2):
        bank = rp.ModelBank([spec(d, max_break_date_error=tol)])
        held = []
        for a in range(0, 4_000, 250):
            bank.fit_predict(frame(x[a : a + 250]))
            runs = lengths(bank)
            assert runs[0] == 0 and runs[-1] == a + 250
            for y, o in zip(runs, runs[1:], strict=False):
                assert o - 1 - y < tol * (o - 1) or o - y == 1, (tol, y, o)
            held.append(len(runs))
        most = 2.0 / tol + 2.0 * math.log(4_000) / math.log1p(tol) + 3
        assert max(held) <= most, (tol, held, most)


def test_max_run_still_folds_and_dates_what_it_holds():
    """Past ``max_run`` rows of one regime the runs fold, and the next break
    is found as before the fold."""
    d = 8
    x = quieter(7, d, 700, (500,))
    out, bank = run(frame(x), d, max_run=60)
    assert out["run_mode"].max() == 59
    assert max(lengths(bank)) == 59
    after = out["run_mode"][500:560].to_numpy()
    assert after[45] <= 46 and after[45] >= 46 * (1 - TOL) - 3


def test_a_byte_cap_comes_before_the_tolerance():
    """A cap of eight runs holds to eight, drops the covered runs first, keeps
    the run in progress, and still finds the break; its loss is later dates,
    not false breaks."""
    d = 8
    cap = 8 * 8 * (3 + 4 * d)
    for seed in range(3):
        x = quieter(seed, d, 900, (600,))
        out, bank = run(frame(x), d, max_state_bytes=cap)
        assert len(lengths(bank)) <= 8
        assert bank.summary("b")["n_capped"].item() > 100
        began = np.arange(900) - out["run_mode"].to_numpy()
        assert began[599] <= 20
        assert 595 <= began[899] <= 800, began[899]
        assert out["p_change"][50:600].max() < 0.5


def test_the_setting_is_written_only_when_given():
    assert "max_break_date_error" not in spec(1)["model"]
    assert spec(1, max_break_date_error=0.2)["model"]["max_break_date_error"] == 0.2
    assert spec(1, max_break_date_error=math.inf)["model"]["max_break_date_error"] == math.inf


@pytest.mark.parametrize("bad", [-0.1, 1.0, 1.5, math.nan, -math.inf])
def test_a_setting_outside_its_range_is_refused(bad):
    with pytest.raises(ValueError, match="max_break_date_error"):
        rp.ModelBank([spec(2, max_break_date_error=bad)])


def test_a_duration_is_refused():
    with pytest.raises((TypeError, ValueError), match="max_break_date_error"):
        rp.ModelBank([spec(2, max_break_date_error="1h")])
