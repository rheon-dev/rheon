"""`rp.stream.merge(group_close=...)` (PLAN 718): the bank's `"idle"` and
`"flag"` rules in a merge, so its state per key is bounded by the keys live.

The oracle is the same merge without the rule over the streams with each
key's rows after each close carrying another key: the carried values and
their ages agree, at any chunk size and across a saved state. Each threshold
is tested on both sides, and each call the rules cannot keep is refused.
"""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

IDLE = 6.0


def streams(n=400, keys=12, seed=7):
    """Two clock-ordered streams over a pool of keys; the quotes stream
    flags some rows `end`, the trades stream has no `end` column."""
    rng = np.random.default_rng(seed)

    def one(tag, flags):
        t = np.cumsum(rng.choice([0.0, 0.5, 1.0, 1.0, 4.0, 9.0], size=n))
        frame = {
            "t": t,
            "g": [f"g{k}" for k in rng.integers(0, keys, size=n)],
            "x": [None if v < 0.3 else float(i) for i, v in enumerate(rng.random(size=n))],
            "id": [tag * 100_000 + i for i in range(n)],
        }
        if flags:
            frame["end"] = rng.random(size=n) < 0.1
        return pl.DataFrame(frame)

    return {"quotes": one(0, True), "trades": one(1, False)}


def renamed(frames, idle=None, flag=False):
    """The streams with each key renamed at each close, read off the merged
    order of the merge without the rule."""
    order = rp.stream.merge(frames, clock="t", group="g")
    last: dict[str, float] = {}
    epoch: dict[str, int] = {}
    flagged: set[str] = set()
    name = {}
    for t, g, i, end in order.select("t", "g", "id", "end").iter_rows():
        if g in flagged or (idle is not None and g in last and t - last[g] > idle):
            epoch[g] = epoch.get(g, 0) + 1
        flagged.discard(g)
        last[g] = t
        if flag and end:
            flagged.add(g)
        name[i] = f"{g}#{epoch.get(g, 0)}"
    return {
        k: f.with_columns(pl.col("id").replace_strict(name, return_dtype=pl.String).alias("g"))
        for k, f in frames.items()
    }


BODY = ["t", "id", "source", "x", "x_age"]


@pytest.mark.parametrize(
    ("close", "idle", "on"),
    [(["idle"], IDLE, None), ("flag", None, "end"), (["idle", "flag"], IDLE, "end")],
)
@pytest.mark.parametrize("chunk", [1, 7, 1000])
def test_a_closed_group_starts_as_a_key_never_seen(close, idle, on, chunk):
    frames = streams()
    want = rp.stream.merge(
        renamed(frames, idle, on is not None), clock="t", group="g", carry="x"
    ).select(BODY)
    plain = rp.stream.merge(frames, clock="t", group="g", carry="x").select(BODY)
    assert not want.equals(plain)
    got = rp.stream.merge(
        frames,
        clock="t",
        group="g",
        carry="x",
        group_close=close,
        group_idle=idle,
        group_close_on=on,
        chunk_size=chunk,
    )
    assert got.select(BODY).equals(want)
    assert got["g"].equals(rp.stream.merge(frames, clock="t", group="g")["g"])


def test_a_resumed_merge_goes_on_as_one(tmp_path):
    frames = streams()
    kw = {"clock": "t", "group": "g", "carry": "x", "group_close": ["idle", "flag"]}
    kw |= {"group_idle": IDLE, "group_close_on": "end"}
    whole = rp.stream.merge(frames, **kw)
    cut = 150.0
    first = {k: f.filter(pl.col("t") <= cut) for k, f in frames.items()}
    second = {k: f.filter(pl.col("t") > cut) for k, f in frames.items()}
    state = tmp_path / "m.state"
    a = rp.stream.merge(first, save_state=state, **kw)
    b = rp.stream.merge(second, load_state=state, **kw)
    assert pl.concat([a, b]).equals(whole)


def test_a_resumed_row_behind_the_newest_merged_clock_is_refused(tmp_path):
    # "idle" keeps the newest clock merged: trades go on from 3.0, past
    # their own last clock but behind the quotes' 4.0 (the 5.0 row is held
    # in the state, as the last clock's rows are, and is not yet merged).
    kw = {"clock": "t", "group": "g", "group_close": "idle", "group_idle": 10.0}
    state = tmp_path / "m.state"
    rp.stream.merge(
        {
            "quotes": pl.DataFrame({"t": [1.0, 4.0, 5.0], "g": ["a", "a", "a"]}),
            "trades": pl.DataFrame({"t": [2.0], "g": ["b"]}),
        },
        save_state=state,
        **kw,
    )
    with pytest.raises((ValueError, pl.exceptions.PolarsError), match="behind the newest clock"):
        rp.stream.merge(
            {
                "quotes": pl.DataFrame({"t": [6.0], "g": ["a"]}),
                "trades": pl.DataFrame({"t": [3.0], "g": ["c"]}),
            },
            load_state=state,
            **kw,
        )


@pytest.mark.parametrize(("gap", "closed"), [(2.0, False), (np.nextafter(2.0, 3.0), True)])
def test_a_group_closes_past_its_span_and_not_at_it(gap, closed):
    frame = pl.DataFrame({"t": [0.0, gap], "g": ["a", "a"], "x": [1.0, None]})
    out = rp.stream.merge(
        frame, clock="t", group="g", carry="x", group_close="idle", group_idle=2.0
    )
    assert out["x"][1] == (None if closed else 1.0)


@pytest.mark.parametrize(("us", "closed"), [(1_000_000, False), (1_000_001, True)])
def test_a_temporal_span_is_read_in_exact_nanoseconds(us, closed):
    t0 = dt.datetime(2026, 1, 1)
    frame = pl.DataFrame(
        {"t": [t0, t0 + dt.timedelta(microseconds=us)], "g": ["a", "a"], "x": [1.0, None]}
    )
    out = rp.stream.merge(
        frame, clock="t", group="g", carry="x", group_close="idle", group_idle="1s"
    )
    assert out["x"][1] == (None if closed else 1.0)


def test_a_flag_closes_after_its_row():
    frame = pl.DataFrame(
        {"t": [0.0, 1.0, 2.0], "g": ["a"] * 3, "x": [1.0, None, None], "end": [False, True, None]}
    )
    out = rp.stream.merge(
        frame, clock="t", group="g", carry="x", group_close="flag", group_close_on="end"
    )
    assert out["x"].to_list() == [1.0, 1.0, None]


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"group_close": "idle", "group_idle": 1.0, "group": None}, "no group is given"),
        ({"group_close": "idle"}, "group_idle is not given"),
        ({"group_idle": 1.0}, 'does not name "idle"'),
        ({"group_close_on": "end"}, 'does not name "flag"'),
        ({"group_close": []}, "empty list"),
        ({"group_close": ["idle", "idle"], "group_idle": 1.0}, "twice"),
        ({"group_close": ["monotone", "idle"], "group_idle": 1.0}, "given alone"),
        ({"group_close": "monotone", "group_idle": 1.0}, "reads none"),
        ({"group_close": "session"}, 'must be "monotone", "idle", "flag"'),
        ({"group_close": "idle", "group_idle": 0.0}, "positive, finite"),
        ({"group_close": "idle", "group_idle": "1s"}, "number of clock units"),
        (
            {"group_close": "idle", "group_idle": 1.0, "restart_after_step_back": 1.0},
            "restart_after_step_back",
        ),
        ({"group_close": "idle", "group_idle": 1.0, "on_step_back": "skip"}, "skip"),
        ({"group_close": "flag", "group_close_on": "nope"}, "no input has the group_close_on"),
        ({"group_close": "flag", "group_close_on": "x"}, "must be Boolean"),
    ],
)
def test_a_call_the_rules_cannot_keep_is_refused(kw, match):
    frames = streams(20)
    kw = {"group": "g", **kw}
    with pytest.raises((ValueError, TypeError, pl.exceptions.PolarsError), match=match):
        rp.stream.merge(frames, clock="t", **kw)


def test_an_expression_is_no_flag_column():
    with pytest.raises(TypeError, match="not an expression"):
        rp.stream.merge(
            streams(20),
            clock="t",
            group="g",
            group_close="flag",
            group_close_on=pl.col("end"),  # type: ignore[call-overload]
        )
