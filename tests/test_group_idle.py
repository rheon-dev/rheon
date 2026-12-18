"""`group_close=["idle"]` with `group_idle` (PLAN 707) on every surface.

A group closes at the first row of weight above 0 of its spec more than
`group_idle` past the group's last such row. The oracle is `drop_groups`
called just before each closing row, on a bank without the rule: the
outputs agree to the bit, on the bank, the lazy plan and the command line,
at any chunking. `skip_learned` resumes past the closed groups' rows.
"""

import io

import numpy as np
import polars as pl
import pytest

from conftest import run_online
from rheon import polars as rp

TIER = "essential"

IDLE = 8.0


def spec(**kw):
    return rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        clock="t",
        half_life=20.0,
        gap_cap=1000.0,
        weight="w",
        group="g",
        coef_every=0,
        **kw,
    )


def idle_spec(**kw):
    return spec(group_close=["idle"], group_idle=IDLE, **kw)


def stream(n=400, groups=5, seed=3):
    """Rows in clock order across groups, ties among them, gaps that close
    groups and rows of weight 0."""
    rng = np.random.default_rng(seed)
    steps = rng.choice([0.0, 1.0, 1.0, 1.0, 7.0, 15.0], size=n)
    return pl.DataFrame(
        {
            "t": np.cumsum(steps),
            "g": [f"g{k}" for k in rng.integers(0, groups, size=n)],
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "y": rng.normal(size=n),
            "w": np.where(rng.random(size=n) < 0.1, 0.0, 1.0),
        }
    )


def closing_rows(df, idle=IDLE):
    """The rule, row by row over every group: `(row, group)`."""
    last: dict[str, float] = {}
    out = []
    for r, (t, g, w) in enumerate(df.select("t", "g", "w").iter_rows()):
        if w == 0.0:
            continue
        for k in sorted(k for k, v in last.items() if t - v > idle):
            del last[k]
            out.append((r, k))
        last[g] = t
    return out


def oracle(df, idle=IDLE):
    bank = rp.ModelBank([spec()])
    outs, at = [], 0
    closes = closing_rows(df, idle)
    for r in sorted({r for r, _ in closes}):
        if r > at:
            outs.append(bank.fit_predict(df[at:r]))
            at = r
        bank.drop_groups([k for rr, k in closes if rr == r])
    outs.append(bank.fit_predict(df[at:]))
    return pl.concat(outs)


def test_an_idle_close_is_drop_groups_just_before_the_closing_row():
    df = stream()
    assert len(closing_rows(df)) > 5
    bank = rp.ModelBank([idle_spec()])
    assert bank.fit_predict(df).equals(oracle(df))
    closed = bank.closed_groups()
    assert closed.height == len(closing_rows(df))
    summary = bank.summary("m")
    assert (summary["groups_closed_idle"] == len(closing_rows(df))).all()


@pytest.mark.parametrize("chunk", [1, 3, 50])
def test_the_lazy_plan_closes_as_the_bank_does(tmp_path, chunk):
    df = stream()
    bank = rp.ModelBank([idle_spec()])
    want = bank.fit_predict(df)
    side = tmp_path / "closed.parquet"
    df.write_parquet(tmp_path / "in.parquet")
    got = (
        pl.scan_parquet(tmp_path / "in.parquet")
        .rheon.fit_predict([idle_spec()], closed_groups=side, chunk_size=chunk)
        .collect()
    )
    assert got.equals(want)
    assert pl.read_parquet(side).equals(bank.closed_groups())


def test_the_command_line_closes_as_the_bank_does(tmp_path, rheon_cli):
    df = stream()
    df.write_parquet(tmp_path / "in.parquet")
    run_online(
        rheon_cli,
        tmp_path,
        [idle_spec()],
        input=tmp_path / "in.parquet",
        output=tmp_path / "out.parquet",
        chunk_size=7,
        args=["--closed-groups", str(tmp_path / "closed.parquet")],
    )
    bank = rp.ModelBank([idle_spec()])
    want = bank.fit_predict(df)
    assert pl.read_parquet(tmp_path / "out.parquet").equals(want)
    assert pl.read_parquet(tmp_path / "closed.parquet").equals(bank.closed_groups())


def test_a_resumed_input_skips_the_closed_groups_rows(tmp_path):
    df = stream(seed=9)
    whole = rp.ModelBank([idle_spec()]).fit_predict(df)
    # A cut between two clocks, with no row of weight 0 at the clock before
    # it: there the learned rows are exactly the rows before it.
    t, w = df["t"], df["w"]
    cut = next(
        c
        for c in range(200, df.height)
        if t[c] > t[c - 1] and not ((t[:c] == t[c - 1]) & (w[:c] == 0.0)).any()
    )
    first = rp.ModelBank([idle_spec()])
    first.fit_predict(df[:cut])
    first.save(tmp_path / "b.state")
    bank = rp.ModelBank.load(tmp_path / "b.state")
    rest = bank.skip_learned(df)
    assert rest.equals(df[cut:])
    assert bank.skip_learned(df.lazy()).collect().equals(df[cut:])
    assert bank.fit_predict(rest).equals(whole[cut:])


def test_a_row_behind_the_newest_clock_is_refused_by_row():
    bank = rp.ModelBank([idle_spec()])
    bank.fit_predict(stream(n=20))
    # A group the spec has not read, so its own clock does not step back:
    # only the order across groups refuses it, at the row.
    late = stream(n=3).with_columns(t=pl.lit(0.0), w=pl.lit(1.0), g=pl.lit("new"))
    before = bank.save_bytes()
    with pytest.raises(ValueError, match=r"row 0 .*behind the newest clock"):
        bank.fit_predict(late)
    assert bank.save_bytes() == before
    # Of weight 0, it is not held to the order.
    bank.fit_predict(late.with_columns(w=pl.lit(0.0)))


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        ({"group_close": ["idle"]}, "group_idle"),
        ({"group_idle": 5.0}, "group_idle"),
        ({"group_close": ["idle"], "group_idle": 5.0, "embargo": 1.0}, "embargo"),
        ({"group_close": ["idle"], "group_idle": 5.0, "label_clock": "t"}, "label_clock"),
        (
            {"group_close": ["idle"], "group_idle": 5.0, "restart_after_step_back": 1.0},
            "restart_after_step_back",
        ),
        ({"group_close": ["monotone", "idle"], "group_idle": 5.0}, "monotone"),
    ],
)
def test_group_idle_is_refused_where_it_cannot_hold(kw, says):
    with pytest.raises(ValueError, match=says):
        rp.ModelBank([spec(**kw)])


def test_a_drain_moves_no_groups_place_in_the_idle_close():
    """`drain_to` is no row of a group: the idle close still reads each
    group's last row, so a drain between chunks closes what the run without
    it closes, and a bank saved and loaded after the drain closes the same.
    A at 0 and B at 1, a drain to 5, A at 6: B at 10.5 is 4.5 past A's last
    row and closes nothing, and B at 17 closes A, 11 past it."""
    first = pl.DataFrame(
        {
            "t": [0.0, 1.0],
            "g": ["A", "B"],
            "x0": [0.1, 0.2],
            "x1": [0.3, 0.4],
            "y": [1.0, 2.0],
            "w": 1.0,
        }
    )
    rows = [(6.0, "A"), (10.5, "B"), (17.0, "B")]
    rest = pl.DataFrame(
        {
            "t": [t for t, _ in rows],
            "g": [g for _, g in rows],
            "x0": [0.5, 0.6, 0.7],
            "x1": [0.8, 0.9, 1.0],
            "y": [3.0, 4.0, 5.0],
            "w": 1.0,
        }
    )
    plain = rp.ModelBank([spec(group_close=["idle"], group_idle=10.0)])
    drained = rp.ModelBank([spec(group_close=["idle"], group_idle=10.0)])
    for bank in (plain, drained):
        bank.fit_predict(first)
    drained.drain_to(5.0)
    buf = io.BytesIO()
    drained.save(buf)
    loaded = rp.ModelBank.load(io.BytesIO(buf.getvalue()))
    closed = []
    for bank in (plain, drained, loaded):
        seen = []
        for i in range(rest.height):
            bank.fit_predict(rest[i : i + 1])
            seen.append(sorted(bank.groups()["group"].to_list()))
        closed.append(seen)
    assert closed[0] == [["A", "B"], ["A", "B"], ["B"]]
    assert closed[1] == closed[0]
    assert closed[2] == closed[0]
