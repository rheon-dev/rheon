"""`with_windows(group_close=...)` (PLAN 718): the bank's `"idle"` and `"flag"`
rules in a window run, so its state per key is bounded by the keys live.

The oracle is the same call without the rule over the stream with each
key's rows after each close carrying another key: the outputs agree to the
bit, at any chunk size and across a saved state. The row operators that
carry across a `gap_cap` cut (`increment`, `tick_sign`, `run_length`,
`ewm_profile`) start over at a close. Each threshold is tested on both sides.
"""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

IDLE = 8.0


def formulas():
    return {
        "mean": rp.ops.ewm_mean("x", half_life=4.0, window_size=9.0),
        "diff": rp.ops.increment("x"),
        "sign": rp.ops.tick_sign("x"),
        "run": rp.ops.run_length("k"),
        "phase": rp.ops.ewm_profile("x", period=6.0, bins=3, half_life=5.0),
    }


def stream(n=600, groups=6, seed=3):
    """Rows in clock order across groups, ties among them, gaps that close
    groups, and now and then a flag."""
    rng = np.random.default_rng(seed)
    steps = rng.choice([0.0, 1.0, 1.0, 1.0, 7.0, 15.0], size=n)
    return pl.DataFrame(
        {
            "t": np.cumsum(steps),
            "g": [f"g{k}" for k in rng.integers(0, groups, size=n)],
            "x": rng.normal(size=n).round(2),
            "k": rng.integers(0, 3, size=n).astype(float),
            "f": rng.random(size=n) < 0.08,
        }
    )


def renamed(df, idle=None, flag=False):
    """Each key's rows after each close as the rules say them, with another
    key."""
    last: dict[str, float] = {}
    epoch: dict[str, int] = {}
    keys = []
    for t, g, f in df.select("t", "g", "f").iter_rows():
        if idle is not None:
            for k in [k for k, v in last.items() if t - v > idle]:
                del last[k]
                epoch[k] = epoch.get(k, 0) + 1
        keys.append(f"{g}#{epoch.get(g, 0)}")
        last[g] = t
        if flag and f:
            del last[g]
            epoch[g] = epoch.get(g, 0) + 1
    return df.with_columns(g=pl.Series(keys))


def windows(df, chunk_size=None, **kw):
    out = rp.stream.with_windows(
        df.lazy(), clock="t", gap_cap=1000.0, group="g", chunk_size=chunk_size, **kw, **formulas()
    ).collect()
    return out.select(list(formulas()))


@pytest.mark.parametrize("chunk", [1, 7, 1000])
def test_an_idle_close_is_a_fresh_key(chunk):
    df = stream()
    want = windows(renamed(df, idle=IDLE))
    got = windows(df, chunk, group_close="idle", group_idle=IDLE)
    assert got.equals(want)
    # Without the rule the keys carry over the gaps, and the outputs differ.
    assert not windows(df).equals(want)


@pytest.mark.parametrize("chunk", [1, 7, 1000])
def test_a_flag_close_is_a_fresh_key(chunk):
    df = stream(seed=8)
    want = windows(renamed(df, flag=True))
    got = windows(df, chunk, group_close=["flag"], group_close_on="f")
    assert got.equals(want)
    both = windows(df, chunk, group_close=["idle", "flag"], group_idle=IDLE, group_close_on="f")
    assert both.equals(windows(renamed(df, idle=IDLE, flag=True)))


def test_the_frame_namespace_takes_the_rule():
    df = stream(n=200)
    want = windows(df, group_close="idle", group_idle=IDLE)
    got = df.rheon.with_windows(
        clock="t", gap_cap=1000.0, group="g", group_close="idle", group_idle=IDLE, **formulas()
    ).select(list(formulas()))
    assert got.equals(want)
    lazy = (
        df.lazy()
        .rheon.with_windows(
            clock="t", gap_cap=1000.0, group="g", group_close="idle", group_idle=IDLE, **formulas()
        )
        .collect()
        .select(list(formulas()))
    )
    assert lazy.equals(want)


def test_a_saved_state_goes_on_with_its_closes(tmp_path):
    df = stream(seed=5)
    kw = {"group_close": "idle", "group_idle": IDLE}
    whole = windows(df, **kw)
    t = df["t"]
    cut = next(c for c in range(300, df.height) if t[c] > t[c - 1])
    state = tmp_path / "w.state"
    first = rp.stream.with_windows(
        df[:cut].lazy(), clock="t", gap_cap=1000.0, group="g", save_state=state, **kw, **formulas()
    ).collect()
    rest = rp.stream.with_windows(
        df[cut:].lazy(), clock="t", gap_cap=1000.0, group="g", load_state=state, **kw, **formulas()
    ).collect()
    got = pl.concat([first, rest]).select(list(formulas()))
    assert got.equals(whole)


def pair(at):
    """`a` at the start, `b` at the start and at `at`, then `a` at `at`."""
    t0 = dt.datetime(2026, 1, 1)
    return pl.DataFrame(
        {
            "t": [t0, t0, t0 + at, t0 + at],
            "g": ["a", "b", "b", "a"],
            "x": [1.0, 5.0, 6.0, 3.0],
        }
    ).with_columns(pl.col("t").dt.cast_time_unit("ns"))


@pytest.mark.parametrize(
    ("at", "closed"),
    [(dt.timedelta(seconds=1), False), (dt.timedelta(seconds=1, microseconds=1), True)],
)
def test_a_temporal_span_is_exact_on_both_sides(at, closed):
    out = rp.stream.with_windows(
        pair(at),
        d=rp.ops.increment("x"),
        clock="t",
        gap_cap="1h",
        group="g",
        group_close="idle",
        group_idle="1s",
    )
    assert out["d"][3] == (None if closed else 2.0)


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        ({"group_close": "idle"}, "group_idle is not set"),
        ({"group_idle": 5.0}, 'does not name "idle"'),
        ({"group_close": "flag"}, "group_close_on is not set"),
        ({"group_close_on": "f"}, 'does not name "flag"'),
        ({"group_close": "monotone"}, "not a rule with_windows"),
        ({"group_close": "idle", "group_idle": 5.0, "group": None}, "needs a group column"),
        (
            {"group_close": "idle", "group_idle": 5.0, "restart_after_step_back": 1.0},
            "restart_after_step_back",
        ),
        ({"group_close": "flag", "group_close_on": "f", "on_step_back": "skip"}, "skip"),
    ],
)
def test_a_rule_the_call_cannot_keep_is_refused(kw, says):
    args = {"clock": "t", "gap_cap": 1000.0, "group": "g", **kw}
    with pytest.raises(ValueError, match=says):
        rp.stream.with_windows(stream(n=5).lazy(), d=rp.ops.increment("x"), **args)


def test_a_flag_column_of_another_type_is_refused():
    with pytest.raises(TypeError, match="must be Boolean"):
        rp.stream.with_windows(
            stream(n=5).lazy(),
            d=rp.ops.increment("x"),
            clock="t",
            gap_cap=1000.0,
            group="g",
            group_close="flag",
            group_close_on="x",
        )


def test_an_expression_as_a_rule_is_refused():
    with pytest.raises(TypeError, match="not an expression"):
        rp.stream.with_windows(
            stream(n=5).lazy(),
            d=rp.ops.increment("x"),
            clock="t",
            gap_cap=1000.0,
            group="g",
            group_close=pl.col("x"),
        )
