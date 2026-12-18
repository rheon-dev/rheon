"""Carried cross-sections: ``rp.ops.cross_mean``, ``cross_std``,
``cross_quantile``, ``cross_rank``, ``cross_min`` and ``cross_max`` with
``carry=True``, a statistic over each group's latest row at each stamp.

Held to the definition built in Polars: each stamp's latest row of each
group, pivoted by group and forward-filled down the stamps (shifted one
stamp under ``closed="left"``), each value of no use (null, weight not above
0, ``max_age`` old or past ``gap_cap``) dropped; a ``closed="left"`` rank
reads the row in place of its own group's carried value. The mean and the standard
deviation against exact rational arithmetic (``fractions``), each rounded
once, so equal to the bit; the quantile against Polars' ``quantile`` and
NumPy's ``inverted_cdf``; the rank against SciPy's ``rankdata``; the
extremes against Polars' ``min`` and ``max``. And what a window run owes:
chunk invariance, a save and load at every stamp, zero-weight rows in no
stamp, a clock break ending every carried value, and a value at a stamp
that no later row moves.
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.stats import rankdata

from rheon import polars as rp

TIER = "essential"

GAP_CAP = 6.0
CLOCK = {"clock": "t", "gap_cap": GAP_CAP, "group": "g"}


def frame(stamps: int, groups: int, seed: int) -> pl.DataFrame:
    """Stamps in order, a few apart now and then, each holding a few of the
    groups (now and then one twice), small whole values so ranks tie, nulls
    and zero weights among them."""
    rng = np.random.default_rng(seed)
    rows = []
    t = 0.0
    for _ in range(stamps):
        for _ in range(rng.integers(1, 4)):
            g = int(rng.integers(groups))
            x = None if rng.uniform() < 0.08 else float(rng.integers(-3, 4)) + 0.25
            w = 0.0 if rng.uniform() < 0.08 else float(rng.uniform(0.2, 3.0))
            rows.append((t, f"g{g}", x, w))
        t += 1.0 if rng.uniform() < 0.8 else float(rng.integers(2, 5))
    return pl.DataFrame(rows, schema=["t", "g", "x", "w"], orient="row")


def members(
    df: pl.DataFrame, *, closed: str, max_age: float | None, weighted: bool
) -> pl.DataFrame:
    """Each stamp's cross-section, ``(t, i, x, w)``: each group's latest row
    by the stamp, from the forward fill of a pivot by group, less the rows
    of no use at the stamp."""
    rows = df.with_row_index("i")
    last = rows.group_by("t", "g", maintain_order=True).agg(pl.col("i").last())
    wide = last.pivot(on="g", index="t", values="i").sort("t")
    groups = [c for c in wide.columns if c != "t"]
    wide = wide.with_columns(pl.col(groups).forward_fill())
    if closed == "left":
        wide = wide.with_columns(pl.col(groups).shift(1))
    long = wide.unpivot(index="t", on=groups, variable_name="g", value_name="i").drop_nulls("i")
    long = long.join(
        rows.select("i", pl.col("t").alias("p"), "x", "w"), on="i", how="left"
    ).with_columns(age=pl.col("t") - pl.col("p"))
    keep = pl.col("x").is_not_null() & (pl.col("age") <= GAP_CAP)
    if weighted:
        keep &= pl.col("w") > 0
    if max_age is not None:
        keep &= pl.col("age") < max_age
    out = long.filter(keep)
    if not weighted:
        out = out.with_columns(w=pl.lit(1.0))
    return out.select("t", "i", "x", "w").sort("t", "i")


def by_stamp(m: pl.DataFrame) -> dict[float, tuple[list[int], list[float], list[float]]]:
    out: dict[float, tuple[list[int], list[float], list[float]]] = {}
    for part in m.partition_by("t", maintain_order=True):
        out[part["t"][0]] = (part["i"].to_list(), part["x"].to_list(), part["w"].to_list())
    return out


def exact_mean(x: list[float], w: list[float]) -> float:
    s0 = sum(Fraction(v) for v in w)
    s1 = sum(Fraction(a) * Fraction(b) for a, b in zip(x, w, strict=True))
    return float(s1 / s0)


def exact_std(x: list[float], w: list[float], *, bias: bool) -> float:
    fx, fw = [Fraction(v) for v in x], [Fraction(v) for v in w]
    s0 = sum(fw)
    s1 = sum(a * b for a, b in zip(fx, fw, strict=True))
    s2 = sum(a * a * b for a, b in zip(fx, fw, strict=True))
    v2 = sum(b * b for b in fw)
    den = s0 * s0 if bias else s0 * s0 - v2
    return math.sqrt(float((s0 * s2 - s1 * s1) / den))


def oracle(df: pl.DataFrame, name: str, **kw: Any) -> list[float | None]:
    """Every row's value of one carried operator, from the definition."""
    closed = kw.get("closed", "right")
    weighted = kw.get("weight") is not None
    stamps = by_stamp(members(df, closed=closed, max_age=kw.get("max_age"), weighted=weighted))
    groups = df["g"].to_list()
    out: list[float | None] = []
    for i, (t, x) in enumerate(zip(df["t"].to_list(), df["x"].to_list(), strict=True)):
        idx, xs, ws = stamps.get(t, ([], [], []))
        if name == "rank" and closed == "left":
            # The row in place of its own group's carried value: ranked
            # among the other groups' values, null with none of them.
            others = [v for j, v in zip(idx, xs, strict=True) if groups[j] != groups[i]]
            if x is None or not others:
                out.append(None)
                continue
            sign = -1.0 if kw.get("descending") else 1.0
            ranks = rankdata([sign * v for v in [*others, x]], method=kw.get("method", "average"))
            out.append(float(ranks[-1]))
            continue
        if len(xs) < 2 or (name == "rank" and x is None):
            out.append(None)
            continue
        if name == "mean":
            out.append(exact_mean(xs, ws))
        elif name == "std":
            out.append(exact_std(xs, ws, bias=kw.get("bias", False)))
        elif name == "min":
            out.append(pl.Series(xs).min())  # type: ignore[arg-type]
        elif name == "max":
            out.append(pl.Series(xs).max())  # type: ignore[arg-type]
        elif name == "quantile":
            how = kw["interpolation"]
            if how == "equiprobable":
                out.append(float(np.quantile(xs, kw["quantile"], method="inverted_cdf")))
            else:
                out.append(pl.Series(xs).quantile(kw["quantile"], how))
        else:
            # The row among the values, as one of them where it is its
            # group's carried value, else as though added.
            vals = xs if i in idx else [*xs, x]
            at = idx.index(i) if i in idx else len(vals) - 1
            sign = -1.0 if kw.get("descending") else 1.0
            ranks = rankdata([sign * v for v in vals], method=kw.get("method", "average"))
            out.append(float(ranks[at]))
    return out


#: Each carried operator: its constructor's name and keywords.
CASES: dict[str, tuple[str, dict[str, Any]]] = {
    "mean_r_w": ("mean", {"weight": "w"}),
    "mean_l": ("mean", {"closed": "left", "max_age": 3.0}),
    "std_r": ("std", {"max_age": 4.0}),
    "std_l_w": ("std", {"closed": "left", "weight": "w"}),
    "std_r_bias_w": ("std", {"weight": "w", "bias": True, "max_age": 2.5}),
    "q_r_lin": ("quantile", {"quantile": 0.3, "interpolation": "linear"}),
    "q_l_eq": ("quantile", {"quantile": 0.6, "interpolation": "equiprobable", "closed": "left"}),
    "q_r_near": ("quantile", {"quantile": 0.5, "interpolation": "nearest", "max_age": 3.0}),
    "q_r_mid": ("quantile", {"quantile": 0.25, "interpolation": "midpoint"}),
    "rank_r": ("rank", {}),
    "rank_r_dense_desc": ("rank", {"method": "dense", "descending": True, "max_age": 3.0}),
    "rank_l_min": ("rank", {"method": "min", "closed": "left"}),
    "rank_l_max": ("rank", {"method": "max", "closed": "left", "max_age": 2.0}),
    "min_r": ("min", {"max_age": 2.0}),
    "min_l": ("min", {"closed": "left"}),
    "max_r": ("max", {}),
    "max_l": ("max", {"closed": "left", "max_age": 3.0}),
}


def expr(name: str, kw: dict[str, Any]) -> pl.Expr:
    kw = dict(kw)
    if name == "quantile":
        q = kw.pop("quantile")
        return rp.ops.cross_quantile("x", q, carry=True, **kw)
    return getattr(rp.ops, f"cross_{name}")("x", carry=True, **kw)  # type: ignore[no-any-return]


def run(df: pl.DataFrame, **kw: Any) -> pl.DataFrame:
    exprs = {k: expr(*v) for k, v in CASES.items()}
    return rp.stream.with_windows(df.lazy(), **exprs, **CLOCK, **kw).collect()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_each_operator_is_its_definition(seed: int):
    """Every row of every carried operator equals the definition's value to
    the bit: the forward-filled pivot's cross-section, each statistic
    computed by its oracle."""
    df = frame(150, 7, seed)
    out = run(df)
    read = 0
    for col, (name, kw) in CASES.items():
        want = oracle(df, name, **kw)
        got = out[col].to_list()
        for i, (a, b) in enumerate(zip(got, want, strict=True)):
            assert a == b, f"{col} row {i} at t={df['t'][i]}: {a} against {b}"
        read += sum(v is not None for v in want)
    assert read > df.height * len(CASES) // 2, read


def test_a_group_with_no_row_at_the_stamp_still_counts():
    """The example: ``c`` has no row at 2, and its value still counts."""
    df = pl.DataFrame(
        {
            "t": [1, 1, 1, 2, 2, 5],
            "g": ["a", "b", "c", "a", "b", "a"],
            "x": [1.0, 3.0, -1.0, 2.0, None, 4.0],
        }
    )
    out = rp.stream.with_windows(
        df,
        m=rp.ops.cross_mean("x", carry=True),
        lo=rp.ops.cross_min("x", carry=True),
        aged=rp.ops.cross_mean("x", carry=True, max_age=3),
        left=rp.ops.cross_max("x", carry=True, closed="left"),
        clock="t",
        gap_cap=10,
        group="g",
    )
    # At 2: a's 2 and c's -1 (b's null takes b out). At 5: a's 4 and c's -1
    # (age 4), and under max_age=3 c has left, so one value: null.
    assert out["m"].to_list() == [1.0, 1.0, 1.0, 0.5, 0.5, 1.5]
    assert out["lo"].to_list() == [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0]
    assert out["aged"].to_list() == [1.0, 1.0, 1.0, 0.5, 0.5, None]
    assert out["left"].to_list() == [None, None, None, 3.0, 3.0, 2.0]


@pytest.mark.parametrize("rows", [1, 2, 7, 64])
def test_chunking_changes_nothing(rows: int):
    df = frame(120, 6, seed=5)
    one = run(df, chunk_size=100_000)
    assert run(df, chunk_size=rows).equals(one)


def test_a_save_and_load_at_every_stamp_is_one_run(tmp_path: Path):
    df = frame(40, 5, seed=6)
    exprs = {k: expr(*v) for k, v in CASES.items()}
    one = rp.stream.with_windows(df, **exprs, **CLOCK)
    starts = [i for i in range(1, df.height) if df["t"][i] != df["t"][i - 1]]
    for at in starts:
        state = tmp_path / f"c{at}.state"
        first = rp.stream.with_windows(df[:at], **exprs, **CLOCK, save_state=state)
        second = rp.stream.with_windows(df[at:], **exprs, **CLOCK, load_state=state)
        assert pl.concat([first, second]).equals(one), at


def test_a_clock_break_ends_every_carried_value():
    """A step past ``gap_cap`` drops every value carried; ``"left"`` reads
    null at the stamp after it."""
    df = pl.DataFrame(
        {
            "t": [0.0, 0.0, 1.0, 9.0, 9.0, 10.0],
            "g": ["a", "b", "c", "a", "b", "c"],
            "x": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        }
    )
    out = rp.stream.with_windows(
        df,
        m=rp.ops.cross_mean("x", carry=True),
        ml=rp.ops.cross_mean("x", carry=True, closed="left"),
        **CLOCK,
    )
    assert out["m"].to_list() == [1.5, 1.5, 2.0, 15.0, 15.0, 20.0]
    assert out["ml"].to_list() == [None, None, 1.5, None, None, 15.0]


def test_a_duration_max_age_on_a_temporal_clock():
    """``max_age="2s"`` on a datetime clock: a value 2 s old has left."""
    base = pl.datetime(2026, 1, 1)
    df = pl.DataFrame(
        {
            "s": [0, 0, 1, 2, 2],
            "g": ["a", "b", "c", "a", "c"],
            "x": [1.0, 5.0, 3.0, 2.0, 4.0],
        }
    ).with_columns(t=base + pl.duration(seconds=pl.col("s")))
    out = rp.stream.with_windows(
        df,
        m=rp.ops.cross_mean("x", carry=True, max_age="2s"),
        clock="t",
        gap_cap="1m",
        group="g",
    )
    # At 2 s: b's 5 (age 2) has left; a's 2 and c's 4.
    assert out["m"].to_list() == [3.0, 3.0, 3.0, 3.0, 3.0]


def test_zero_weight_rows_take_no_place():
    """Under a spec's weight, a zero-weight row reads its stamp and takes no
    group's place: the other rows read as they do without it."""
    df = frame(100, 5, seed=8).with_columns(y=pl.col("w"), sw=pl.col("w"))
    spec = rp.spec.ewridge("m", targets=["y"], features=["w"], weight="sw", half_life=5.0, **CLOCK)
    exprs = {k: expr(*v) for k, v in CASES.items()}
    full = rp.stream.with_windows(df, **exprs, like=spec)
    kept = rp.stream.with_windows(df.filter(pl.col("sw") != 0), **exprs, like=spec)
    assert full.filter(pl.col("sw") != 0).equals(kept)


def test_a_zero_weight_row_reads_its_left_rank_in_its_groups_place():
    """Under a spec's weight, a zero-weight row is ranked under ``"left"`` in
    its group's place among the values carried to the stamp before, as a
    row of weight above 0 is: each other group's latest row of weight above
    0 strictly before the row's stamp, within the clock's ``gap_cap``."""
    df = frame(150, 7, seed=10).with_columns(y=pl.col("w"), sw=pl.col("w"))
    spec = rp.spec.ewridge("m", targets=["y"], features=["w"], weight="sw", half_life=5.0, **CLOCK)
    out = rp.stream.with_windows(df, r=rp.ops.cross_rank("x", carry=True, closed="left"), like=spec)
    rows = df.select("t", "g", "x", "sw").rows()
    want: list[float | None] = []
    for t, g, x, _ in rows:
        latest: dict[str, tuple[float, float | None]] = {}
        for s, h, v, sw in rows:
            if s < t and sw > 0:
                latest[h] = (s, v)
        others = [
            v for h, (s, v) in latest.items() if h != g and v is not None and t - s <= GAP_CAP
        ]
        want.append(
            float(rankdata([*others, x], method="average")[-1])
            if x is not None and others
            else None
        )
    zero = (df["sw"] == 0).to_list()
    assert sum(zero) > 5
    assert out["r"].to_list() == want


def test_a_stamps_left_value_moves_with_no_later_row():
    """Under ``"left"``, a stamp's value is read from rows before it: every
    row at or after a stamp changed, the stamp's rows read what they did."""
    df = frame(80, 6, seed=9)
    cut = df["t"][df.height // 2]
    moved = df.with_columns(
        x=pl.when(pl.col("t") >= cut).then(pl.col("x") * 7.0 - 1.0).otherwise(pl.col("x"))
    )
    exprs = {k: expr(*v) for k, v in CASES.items() if v[1].get("closed") == "left"}
    exprs = {k: e for k, e in exprs.items() if not k.startswith("rank")}
    a = rp.stream.with_windows(df, **exprs, **CLOCK).filter(pl.col("t") <= cut)
    b = rp.stream.with_windows(moved, **exprs, **CLOCK).filter(pl.col("t") <= cut)
    assert a.drop("x").equals(b.drop("x"))


def test_the_extremes_without_carry_are_polars_over_the_stamp():
    df = frame(100, 6, seed=10).filter(pl.col("x").is_not_null())
    out = rp.stream.with_windows(df, lo=rp.ops.cross_min("x"), hi=rp.ops.cross_max("x"), **CLOCK)
    n = pl.len().over("t")
    want = df.with_columns(
        lo=pl.when(n >= 2).then(pl.col("x").min().over("t")),
        hi=pl.when(n >= 2).then(pl.col("x").max().over("t")),
    )
    assert out.select("lo", "hi").equals(want.select("lo", "hi"))


def test_the_refusals():
    with pytest.raises(ValueError, match="carry and neighbors"):
        rp.ops.cross_mean("x", carry=True, neighbors="nb")
    with pytest.raises(ValueError, match="max_age is given, but carry"):
        rp.ops.cross_std("x", max_age=3)
    with pytest.raises(ValueError, match="weight is given with carry"):
        rp.ops.cross_quantile("x", 0.5, weight="w", carry=True)
    with pytest.raises(ValueError, match="ordinal"):
        rp.ops.cross_rank("x", method="ordinal", carry=True)
    with pytest.raises(TypeError, match="carry must be True or False"):
        rp.ops.cross_mean("x", carry=1)  # type: ignore[arg-type]
    for bad in (0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="max_age"):
            rp.ops.cross_mean("x", carry=True, max_age=bad)
    with pytest.raises(TypeError):
        rp.ops.cross_min("x", weight="w")  # type: ignore[call-arg]


def test_the_groups_carried_are_held_to_the_cap():
    """Each group carried counts against ``max_state_bytes``: past half of
    it the run warns once, and past it the row is refused, each naming the
    groups carried."""
    n = 60
    df = pl.DataFrame({"t": [float(i) for i in range(n)], "g": [f"g{i}" for i in range(n)]})
    df = df.with_columns(x=pl.col("t") * 0.5)
    op = rp.ops.cross_rank("x", carry=True, max_state_bytes=6000)
    # Raised inside the IO source: polars 1.x wraps the `ValueError` in a
    # `ComputeError`, 2.x lets it through; both carry the message.
    with pytest.raises((pl.exceptions.ComputeError, ValueError), match="for the groups it carries"):
        rp.stream.with_windows(df, r=op, **CLOCK | {"gap_cap": 1e9})
    with pytest.warns(Warning, match="for the groups it carries"):
        rp.stream.with_windows(df[:30], r=op, **CLOCK | {"gap_cap": 1e9})
    # A max_age keeps the carried groups few.
    aged = rp.ops.cross_rank("x", carry=True, max_age=10, max_state_bytes=6000)
    out = rp.stream.with_windows(df, r=aged, **CLOCK | {"gap_cap": 1e9})
    assert out["r"][-1] == 10.0


def test_a_left_rank_replaces_its_groups_carried_value():
    """The worked example: groups A, B and C hold 1, 2 and 3 at every stamp,
    steady or each rising a little. Under ``closed="left"`` a row takes its
    group's place among the carried values, so A ranks 1, B 2 and C 3, as
    ``"right"`` ranks them; counted beside its own earlier value, A read 1.5
    when steady and 2 when rising, a time-series term in a cross-sectional
    feature."""
    for rise in (0.0, 0.01):
        rows = [
            (float(t), g, v + rise * t) for t in range(4) for g, v in (("A", 1), ("B", 2), ("C", 3))
        ]
        df = pl.DataFrame(rows, schema=["t", "g", "x"], orient="row")
        out = rp.stream.with_windows(
            df,
            left=rp.ops.cross_rank("x", carry=True, closed="left"),
            right=rp.ops.cross_rank("x", carry=True),
            clock="t",
            gap_cap=10,
            group="g",
        )
        assert out["left"].to_list() == [None] * 3 + [1.0, 2.0, 3.0] * 3, rise
        assert out["right"].to_list() == [1.0, 2.0, 3.0] * 4, rise


def test_carry_without_a_group_is_refused():
    """Without ``group`` every row is one group, so a carried cross-section
    never holds two values and every output would be null."""
    df = pl.DataFrame({"t": [1.0, 1.0, 2.0], "x": [1.0, 2.0, 3.0]})
    with pytest.raises(Exception, match="group"):
        rp.stream.with_windows(df, m=rp.ops.cross_mean("x", carry=True), clock="t", gap_cap=10)
