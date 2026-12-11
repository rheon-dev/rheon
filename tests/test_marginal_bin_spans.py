"""`marginal`'s bin warm-up and Huber refit over a span of the clock,
`bin_warm_span` and `bin_refit_span` (docs/PLAN.md task 538): each beside
its count, `bin_warm_rows` and `bin_refit_rows`.

`marginal` emits only its weight per row; what the spans move is the pairs
table, `ModelBank.marginal`, which is what these compare, after every cut
of the stream:

- on every clock of one unit a row -- none, a number clock in seconds, a
  datetime clock of one-second steps -- the span ``D`` is the count
  ``D + 1`` (a start holds the row that reaches its span), every column to
  the bit, and the count one more is not;
- on an irregular clock the start holds the rows Polars' own datetime
  arithmetic says it does, and a duration on a datetime clock is the same
  number of seconds on a number clock;
- rows of weight 0 are in no clock; chunking and a save and load inside the
  span move nothing;
- the rows held are checked against ``max_state_bytes`` as they come;
- each form is refused where it means nothing.
"""

from __future__ import annotations

import re
import warnings
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

import rheon
from rheon import polars as rp

TIER = "essential"

INF = float("inf")
T0 = datetime(2024, 3, 1, 9, 30)
CUTS = (7, 20, 45, 90, 160, 300)


def frame(n: int = 300, seed: int = 0, steps_ms: np.ndarray | None = None) -> pl.DataFrame:
    """Two features, two targets on a curve with spikes on one row in
    twelve; stamped every second unless steps are given, as a datetime
    ``t`` and as seconds ``n``."""
    rng = np.random.default_rng([538, 4, seed])
    x = rng.uniform(-1.0, 1.0, (n, 2))
    spike = np.where(rng.random(n) < 1 / 12, 40.0, 0.0)
    y0 = 2.0 * np.sin(3.0 * x[:, 0]) + 0.4 * rng.standard_normal(n) + spike
    y1 = x[:, 1] ** 2 + 0.2 * rng.standard_normal(n) - spike
    steps = np.full(n, 1000) if steps_ms is None else steps_ms
    ms = np.concatenate([[0], np.cumsum(steps[1:])])
    return pl.DataFrame(
        {
            "t": [T0 + timedelta(milliseconds=int(v)) for v in ms],
            "n": ms / 1000.0,
            "x0": x[:, 0],
            "x1": x[:, 1],
            "y0": y0,
            "y1": y1,
        }
    ).with_columns(pl.col("t").cast(pl.Datetime("ns")))


def irregular(n: int = 300, seed: int = 1) -> pl.DataFrame:
    return frame(n, seed, np.random.default_rng([seed, 9]).integers(1, 3000, n))


#: The two spans: the spec's own keywords, the count and its clock form.
ITEMS: dict[str, tuple[dict[str, Any], str, str]] = {
    "bin_warm_span": (dict(bins=4), "bin_warm_rows", "bin_warm_span"),
    "bin_refit_span": (
        dict(bin_edges=[[-0.5, 0.0, 0.5]] * 2, bin_stat="huber"),
        "bin_refit_rows",
        "bin_refit_span",
    ),
    "bin_refit_span after a warm-up": (
        dict(bins=4, bin_warm_rows=12, bin_stat="huber"),
        "bin_refit_rows",
        "bin_refit_span",
    ),
}


def make(name: str, clock: str | None, **kw: Any) -> dict:
    base, _, _ = ITEMS[name]
    d: dict[str, Any] = dict(targets=["y0", "y1"], features=["x0", "x1"], half_life=60.0)
    d |= base
    d |= kw
    if clock is not None:
        d["clock"] = clock
        d.setdefault("gap_cap", "1000d" if clock == "t" else 1e9)
        if d.get("half_life") not in (None, INF):
            d["half_life"] = as_clock(clock, d["half_life"])
    return rp.spec.marginal("m", **d)


def as_clock(clock: str | None, d: float) -> Any:
    """``d`` units of the clock: a duration on ``t``, a number otherwise."""
    if clock == "t":
        return f"{int(round(d * 1000))}ms"
    return d


def pairs(spec: dict, df: pl.DataFrame, cuts: tuple[int, ...] = CUTS) -> list[pl.DataFrame]:
    """The pairs table after each cut of ``df``, fed in those pieces."""
    bank = rp.ModelBank([spec])
    out, start = [], 0
    for cut in [c for c in cuts if c <= df.height]:
        bank.fit_predict(df.slice(start, cut - start))
        start = cut
        out.append(bank.marginal("m"))
    return out


def same(a: list[pl.DataFrame], b: list[pl.DataFrame]) -> bool:
    return len(a) == len(b) and all(x.equals(y, null_equal=True) for x, y in zip(a, b))


@pytest.mark.parametrize("name", sorted(ITEMS))
def test_the_span_of_d_is_its_count_plus_one_on_a_clock_of_one_unit_a_row(name):
    _, rows, span = ITEMS[name]
    df = frame()
    for d in (6, 30):
        want = pairs(make(name, None, **{rows: d + 1}), df)
        assert not same(pairs(make(name, None, **{rows: 2 * d + 5}), df), want)
        for clock in [None, "n", "t"]:
            got = pairs(make(name, clock, **{span: as_clock(clock, d)}), df)
            assert same(got, want), (clock, d)


@pytest.mark.parametrize("name", sorted(ITEMS))
def test_a_span_holds_the_rows_polars_puts_in_it(name):
    """The definition, by Polars: the rows from the first through the first
    row at least the span after it; spans a millisecond either side of a
    row's distance from the first."""
    _, rows, span = ITEMS[name]
    df = irregular()
    edge = df["t"][40] - df["t"][0]
    ms1 = timedelta(milliseconds=1)
    for s in [edge - ms1, edge, edge + ms1]:
        reached = df.select((pl.col("t") - pl.col("t").first()) >= s).to_series()
        n = int(reached.arg_true()[0]) + 1
        got = pairs(make(name, "t", **{span: f"{int(s / ms1)}ms"}), df)
        assert same(got, pairs(make(name, "t", **{rows: n}), df)), s


@pytest.mark.parametrize("name", sorted(ITEMS))
def test_a_duration_is_its_seconds_on_a_number_clock(name):
    _, _, span = ITEMS[name]
    df = frame(300, 3, 1000 * np.random.default_rng(11).integers(0, 4, 300))
    got = pairs(make(name, "t", **{span: "37s"}), df)
    assert same(got, pairs(make(name, "n", **{span: 37.0}), df))


@pytest.mark.parametrize("name", sorted(ITEMS))
def test_rows_of_weight_zero_are_in_no_clock(name):
    _, _, span = ITEMS[name]
    df = frame(250).with_columns(w=pl.lit(1.0))
    zero = np.zeros(df.height, dtype=bool)
    zero[[0, 3, 10, 11, 12, 29, 30, 31, 77]] = True
    s = make(name, None, weight="w", **{span: 9})
    with_zeros = df.with_columns(w=pl.Series(np.where(zero, 0.0, 1.0)))
    assert pairs(s, with_zeros, (with_zeros.height,))[0].equals(
        pairs(s, df.filter(pl.Series(~zero)), (int((~zero).sum()),))[0], null_equal=True
    )


@pytest.mark.parametrize("name", sorted(ITEMS))
def test_chunking_and_a_save_inside_the_span_move_nothing(name, tmp_path):
    _, _, span = ITEMS[name]
    df = irregular(300, 2)
    s = make(name, "t", **{span: "90s"})
    want = pairs(s, df, (df.height,))[0]
    for chunks in (7, 150):
        size = -(-df.height // chunks)
        bank = rp.ModelBank([s])
        for c in df.iter_slices(size):
            bank.fit_predict(c)
        assert bank.marginal("m").equals(want, null_equal=True), chunks
    for cut in (12, 40):
        first = rp.ModelBank([s])
        first.fit_predict(df.head(cut))
        path = tmp_path / f"bank{cut}.msgpack"
        first.save(str(path))
        back = rp.ModelBank.load(str(path))
        back.fit_predict(df.tail(df.height - cut))
        assert back.marginal("m").equals(want, null_equal=True), cut


@pytest.mark.parametrize("name", sorted(ITEMS))
def test_the_rows_held_warn_at_half_of_max_state_bytes_and_stop_at_it(name):
    """Fed ten rows at a time: one warning past half of the cap, naming the
    group, the bytes and the span, and later the run stops at the cap."""
    _, _, span = ITEMS[name]
    cap = 20_000
    df = frame(1000, 5).with_columns(g=pl.lit("a"))
    s = make(name, "t", group="g", max_state_bytes=cap, **{span: "1000d"})
    bank = rp.ModelBank([s])
    seen: list[str] = []
    stopped = None
    for start in range(0, df.height, 10):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", rheon.RheonWarning)
            try:
                bank.fit_predict(df.slice(start, 10))
            except Exception as e:  # noqa: BLE001 - the refusal is the subject
                stopped = (start, str(e))
                break
        seen += [str(x.message) for x in w if issubclass(x.category, rheon.RheonWarning)]
    assert stopped is not None, "the run never stopped at the cap"
    assert len(seen) == 1, seen
    assert re.search(r'group "a": the state holds \d+ bytes', seen[0])
    assert f"past half of max_state_bytes ({cap})" in seen[0]
    assert f"{span} = 1000d" in seen[0]
    assert re.search(r'group "a".*above max_state_bytes of 20000', stopped[1], re.S)
    assert f"Shorten {span}" in stopped[1]


@pytest.mark.parametrize("name", sorted(ITEMS))
def test_the_span_is_refused_where_it_means_nothing(name):
    _, rows, span = ITEMS[name]
    df = frame(30)
    with pytest.raises(Exception, match="has no clock to measure it"):
        rp.ModelBank([make(name, None, half_life=INF, **{span: "5m"})]).fit_predict(df)
    with pytest.raises(Exception, match=f"{span} (?:must|is a plain number)"):
        rp.ModelBank([make(name, "t", gap_cap="10m", **{span: -3.0})]).fit_predict(df)
    with pytest.raises(Exception, match="Leave one of them out"):
        rp.ModelBank([make(name, None, **{span: 10.0, rows: 20})]).fit_predict(df)


def test_each_span_is_refused_beside_what_leaves_it_nothing_to_do():
    df = frame(30)
    common = dict(targets=["y0"], features=["x0", "x1"], half_life=INF)
    with pytest.raises(Exception, match="bin_edges fixes the bins, but bin_warm_span is"):
        rp.ModelBank(
            [rp.spec.marginal("m", bin_edges=[[0.0]] * 2, bin_warm_span=10.0, **common)]
        ).fit_predict(df)
    with pytest.raises(Exception, match="bin_warm_span sets how to learn the bins"):
        rp.ModelBank([rp.spec.marginal("m", bin_warm_span=10.0, **common)]).fit_predict(df)
    with pytest.raises(Exception, match='bin_refit_span applies only under bin_stat="huber"'):
        rp.ModelBank([rp.spec.marginal("m", bins=4, bin_refit_span=10.0, **common)]).fit_predict(
            df
        )


def test_each_span_is_written_only_when_given():
    for name, (_, _, span) in ITEMS.items():
        bare = make(name, None)
        given = make(name, "t", **{span: "5m"})
        assert span not in bare["model"]
        assert rp.ModelBank([given]).specs[0] == given
        assert rp.ModelBank([bare]).specs[0] == bare
