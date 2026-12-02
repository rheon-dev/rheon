"""``rp.stream.bars``: threshold-triggered bars over a stream.

The oracles, each a third party's computation of the same bars:

- **Polars' own construction** for ``"count"`` and ``"sum"``: the running
  total by ``cum_sum`` per group, a row's bar ``floor(S_before / θ)``, and
  Polars' ``group_by`` over those bars running the operator's own
  aggregations. On integers and on a dyadic grid every partial sum is exact
  in Polars too, so the bars, their aggregates, ``thresholds`` and
  ``carry`` are equal to the bit.
- **The definition in** ``fractions.Fraction`` for general doubles, where a
  double total drifts: the bars, ``thresholds`` and ``carry`` (the exact
  remainder rounded once) equal to the bit; and for ``"imbalance"``, whose
  reset at each bar no cumulative sum expresses, the definition as a loop.
- **bar-forge** (test-only, MIT), the one library of those checked that
  computes the same bars and installs beside the tests' NumPy: its tick bars
  are ``"count"``, its fixed-threshold imbalance bars ``"imbalance"`` over its
  own tick-rule signs, and its volume and dollar bars, which reset at each
  bar, ``"imbalance"`` of a quantity that is never negative. Its sums are
  plain doubles in row order, exact on the dyadic grid, so its bars and
  aggregates are equal to the bit.

The rest is what makes the operator a streaming stage: one chunk or many
give the same bars to the bit, a saved state resumes to the one run's bars,
rows of weight 0 are in no bar, each cut on both sides of its setting, and
the caps on memory.
"""

from __future__ import annotations

import math
import os
import random
import re
import tempfile
import warnings
from fractions import Fraction

import bar_forge
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from rheon import ColumnNotFoundError, ReadinessWarning
from rheon import polars as rp
from tiers import examples

TIER = "essential"

#: How a refusal made while the query runs arrives: inside Polars'
#: ``ComputeError`` under py-polars 1.x, the ``ValueError`` itself under 2.0.
_REFUSAL = (pl.exceptions.ComputeError, ValueError)

PROPERTY = settings(
    max_examples=examples(60, essential=10),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)

#: The aggregations the oracle runs through Polars' own ``group_by``.
AGGS = {
    "open": pl.col("price").first(),
    "high": pl.col("price").max(),
    "low": pl.col("price").min(),
    "close": pl.col("price").last(),
    "volume": pl.col("size").sum(),
    "buys": pl.when(pl.col("side") > 0).then(pl.col("size")).otherwise(0).sum(),
    "n": pl.len(),
    "sides": pl.col("side").count(),
}


def trades(seed: int, n: int = 600, groups: int = 3, big: bool = False) -> pl.DataFrame:
    """A seeded stream on a dyadic grid: integer sizes, prices on 1/64, so
    every sum the oracles make is exact."""
    rng = random.Random(seed)
    sizes = [rng.randint(1, 100) for _ in range(n)]
    if big:
        for i in rng.sample(range(n), n // 40):
            sizes[i] = rng.randint(300, 2500)
    return pl.DataFrame(
        {
            "t": list(range(n)),
            "sym": [rng.choice("ABC"[:groups]) for _ in range(n)],
            "price": [rng.randint(640, 1279) / 64 for _ in range(n)],
            "size": sizes,
            "side": [rng.choice((-1, 1)) for _ in range(n)],
        }
    )


def sum_oracle(
    df: pl.DataFrame, theta: float | int, q: pl.Expr, group: str | None = "sym"
) -> pl.DataFrame:
    """The bars of ``kind="sum"`` (``kind="count"`` with ``q = 1``) by Polars'
    ``cum_sum`` and ``group_by``: the rows of bar ``k`` are those with
    ``floor(S_before / θ) = k``, and the open bar has crossed nothing."""
    by = [group] if group else []
    s_after = q.cum_sum().over(group) if group else q.cum_sum()
    s_before = s_after - q
    out = (
        df.with_row_index("_row")
        .with_columns(_bar=s_before // theta, _after=s_after // theta, _s=s_after)
        .group_by([*by, "_bar"], maintain_order=True)
        .agg(
            time_open=pl.col("t").first(),
            time_close=pl.col("t").last(),
            thresholds=(pl.col("_after").last() - pl.col("_bar").first()).cast(pl.Int64),
            carry=(pl.col("_s").last() - pl.col("_after").last() * theta).cast(pl.Float64),
            _close=pl.col("_row").last(),
            **AGGS,
        )
        .filter(pl.col("thresholds") > 0)
        .sort("_close")
    )
    bar = pl.int_range(pl.len(), dtype=pl.Int64)
    out = out.with_columns(bar=bar.over(group) if group else bar, complete=pl.lit(True))
    # A bar that reaches its threshold is known at its close.
    out = out.with_columns(time_known=pl.col("time_close"))
    return out.select(
        *by,
        "bar",
        "time_open",
        "time_close",
        "time_known",
        "thresholds",
        "carry",
        "complete",
        *AGGS,
    )


def run(df: pl.DataFrame, chunk_size: int | None = None, **kw: object) -> pl.DataFrame:
    kw.setdefault("clock", "t")
    out = rp.stream.bars(df.lazy(), chunk_size=chunk_size, **kw).collect()  # type: ignore[arg-type]
    assert isinstance(out, pl.DataFrame)
    return out


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("big", [False, True])
def test_sum_bars_are_polars_cum_sum_construction(seed: int, big: bool) -> None:
    df = trades(seed, big=big)
    for theta in (250, 1000):
        got = run(df, kind="sum", quantity="size", threshold=theta, group="sym", **AGGS)
        want = sum_oracle(df, theta, pl.col("size"))
        assert_frame_equal(got, want)
    # Dollar bars on the dyadic grid: every product and partial sum exact.
    dollars = pl.col("price") * pl.col("size")
    got = run(df, kind="sum", quantity=dollars, threshold=7500.0, group="sym", **AGGS)
    assert_frame_equal(got, sum_oracle(df, 7500.0, dollars))


def test_count_bars_are_polars_construction() -> None:
    df = trades(4)
    got = run(df, kind="count", threshold=7, group="sym", **AGGS)
    want = sum_oracle(df, 7, pl.col("size") * 0 + 1).drop("carry")
    assert_frame_equal(got, want)


def fraction_bars(values: list[float], theta: float, reset: bool) -> list[tuple[int, int, float]]:
    """The definition, exact: under ``reset`` the imbalance bar's loop,
    otherwise the multiples of θ on the running total. Each bar is (closing
    row, thresholds, carry rounded once)."""
    th = Fraction(theta)
    total = Fraction(0)
    out = []
    for i, v in enumerate(values):
        total += Fraction(v) if math.isfinite(v) and abs(v) <= 1e100 else 0
        if abs(total) >= th:
            m = math.floor(abs(total) / th)
            if reset:
                out.append((i, m, 0.0))
                total = Fraction(0)
            else:
                total -= m * th
                out.append((i, m, float(total)))
    return out


@PROPERTY
@given(
    values=st.lists(st.floats(0, 1e6), min_size=1, max_size=200),
    theta=st.floats(1e-3, 1e5),
    chunk=st.integers(1, 50),
)
def test_sum_of_general_doubles_is_the_exact_definition(
    values: list[float], theta: float, chunk: int
) -> None:
    df = pl.DataFrame({"t": range(len(values)), "q": values})
    want = fraction_bars(values, theta, reset=False)
    if any(m >= 2**53 for _, m, _ in want):
        return
    got = run(df, chunk, kind="sum", quantity="q", threshold=theta)
    assert got["time_close"].to_list() == [i for i, _, _ in want]
    assert got["thresholds"].to_list() == [m for _, m, _ in want]
    assert got["carry"].to_list() == [c for _, _, c in want]


@PROPERTY
@given(
    values=st.lists(st.floats(-1e6, 1e6), min_size=1, max_size=200),
    theta=st.floats(1e-2, 1e5),
    chunk=st.integers(1, 50),
)
def test_imbalance_is_the_definition_as_a_loop(
    values: list[float], theta: float, chunk: int
) -> None:
    df = pl.DataFrame({"t": range(len(values)), "q": values})
    want = fraction_bars(values, theta, reset=True)
    if any(m >= 2**53 for _, m, _ in want):
        return
    got = run(df, chunk, kind="imbalance", quantity="q", threshold=theta)
    assert got["time_close"].to_list() == [i for i, _, _ in want]
    assert got["thresholds"].to_list() == [m for _, m, _ in want]
    starts = ([0] + [i + 1 for i, _, _ in want])[: len(want)]
    assert got["time_open"].to_list() == starts


def test_a_double_total_would_drift_and_the_bars_do_not() -> None:
    # 0.1 + 0.2 in doubles is 0.30000000000000004; the exact sum of the two
    # doubles is just below it, so no bar of that threshold closes.
    df = pl.DataFrame({"t": [0, 1], "q": [0.1, 0.2]})
    assert run(df, kind="sum", quantity="q", threshold=0.30000000000000004).height == 0
    assert run(df, kind="sum", quantity="q", threshold=0.3)["time_close"].to_list() == [1]


@pytest.mark.parametrize("kind", ["sum", "imbalance"])
def test_both_sides_of_the_threshold(kind: str) -> None:
    df = pl.DataFrame({"t": [0, 1, 2], "q": [4.0, 6.0, 1.0]})
    at = run(df, kind=kind, quantity="q", threshold=10.0)
    assert at["time_close"].to_list() == [1]
    above = run(df, kind=kind, quantity="q", threshold=math.nextafter(10.0, math.inf))
    assert above["time_close"].to_list() == [2]
    counted = run(df, kind="count", threshold=3)
    assert counted["time_close"].to_list() == [2]
    assert run(df, kind="count", threshold=4).height == 0


def test_a_row_larger_than_the_threshold_stays_whole() -> None:
    df = pl.DataFrame({"t": [1, 2, 3, 4, 5], "q": [4.0, 35.0, 1.0, 0.0, 10.0]})
    out = run(df, kind="sum", quantity="q", threshold=10.0, rows=pl.len(), total=pl.col("q").sum())
    # 4 + 35 = 39: three thresholds and 9 carried; then 9 + 1 = 10.
    assert out.select("time_open", "time_close", "thresholds", "carry", "rows", "total").rows() == [
        (1, 2, 3, 9.0, 2, 39.0),
        (3, 3, 1, 0.0, 1, 1.0),
        (4, 5, 1, 0.0, 2, 10.0),
    ]
    imb = run(df.with_columns(-pl.col("q")), kind="imbalance", quantity="q", threshold=10.0)
    assert imb.select("time_close", "thresholds").rows() == [(2, 3), (5, 1)]


def test_a_negative_quantity_is_refused_under_sum_naming_the_row() -> None:
    df = pl.DataFrame({"t": [0, 1, 2], "q": [1.0, 2.0, -0.5]})
    with pytest.raises(_REFUSAL, match="row 2"):
        run(df, kind="sum", quantity="q", threshold=10.0)


def test_missing_quantities_add_nothing_but_their_rows_count() -> None:
    df = pl.DataFrame(
        {
            "t": [0, 1, 2, 3, 4],
            "q": [5.0, None, float("nan"), float("inf"), 5.0],
            "p": [1.0, 7.0, 3.0, 2.0, 4.0],
        }
    )
    out = run(df, kind="sum", quantity="q", threshold=10.0, high=pl.col("p").max(), n=pl.len())
    assert out.select("time_close", "high", "n").rows() == [(4, 7.0, 5)]


@PROPERTY
@given(seed=st.integers(0, 10_000), chunks=st.lists(st.integers(1, 97), min_size=1, max_size=8))
def test_any_chunking_gives_the_same_bars_and_state_to_the_bit(
    seed: int, chunks: list[int]
) -> None:
    df = trades(seed, n=300, big=True).with_columns(dollars=pl.col("price") * pl.col("size") / 3.0)
    with tempfile.TemporaryDirectory() as d:
        kw = dict(
            kind="sum", quantity="dollars", threshold=1234.5, group="sym", final=False, **AGGS
        )
        one = run(df, save_state=os.path.join(d, "one"), **kw)
        for size in chunks:
            many = run(df, size, save_state=os.path.join(d, "many"), **kw)
            assert_frame_equal(one, many)
            with open(os.path.join(d, "one"), "rb") as a, open(os.path.join(d, "many"), "rb") as b:
                assert a.read() == b.read()


@pytest.mark.parametrize("kind", ["count", "sum", "imbalance"])
def test_a_saved_state_resumes_to_the_one_runs_bars_after_every_row(kind: str) -> None:
    df = trades(7, n=120, big=True).with_columns(signed=pl.col("size") * pl.col("side"))
    kw: dict[str, object] = {"kind": kind, "group": "sym", **AGGS}
    if kind != "count":
        kw["quantity"] = "size" if kind == "sum" else "signed"
    kw["threshold"] = 5 if kind == "count" else 400.0
    whole = run(df, **kw)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "state")
        for cut in range(0, df.height + 1, 7):
            first = run(df.head(cut), save_state=path, **kw)
            rest = run(df.slice(cut), load_state=path, **kw)
            assert_frame_equal(pl.concat([first, rest]), whole)


def test_a_slice_saves_the_state_after_the_row_of_its_last_bar() -> None:
    df = trades(8, n=150)
    kw: dict[str, object] = {
        "kind": "sum",
        "quantity": "size",
        "threshold": 300,
        "group": "sym",
        **AGGS,
    }
    whole = run(df, **kw)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "state")
        for n in range(1, whole.height + 1):
            for chunk in (1, 13, None):
                head = (
                    rp.stream.bars(df.lazy(), clock="t", chunk_size=chunk, save_state=path, **kw)  # type: ignore[arg-type]
                    .head(n)
                    .collect()
                )
                assert_frame_equal(head, whole.head(n))
                # The clock is the row's index: the rest starts after the
                # row that closed the n-th bar.
                after = int(head["time_close"][-1]) + 1
                rest = run(df.slice(after), load_state=path, **kw)
                assert_frame_equal(pl.concat([head, rest]), whole)


@PROPERTY
@given(seed=st.integers(0, 10_000), chunk=st.integers(1, 40))
def test_rows_of_weight_0_are_in_no_bar(seed: int, chunk: int) -> None:
    rng = random.Random(seed)
    df = trades(seed, n=200).with_columns(
        w=pl.Series([rng.choice([0, 1, 1]) for _ in range(200)]),
    )
    # A row of weight 0 holds values that would show if it were read.
    weighted = df.with_columns(
        price=pl.when(pl.col("w") == 0).then(1e6).otherwise(pl.col("price")),
        size=pl.when(pl.col("w") == 0).then(99_999).otherwise(pl.col("size")),
    )
    kw: dict[str, object] = {
        "kind": "sum",
        "quantity": "size",
        "threshold": 250,
        "group": "sym",
        **AGGS,
    }
    with_zeros = run(weighted, chunk, weight="w", **kw)
    without = run(df.filter(pl.col("w") == 1), chunk, **kw)
    assert_frame_equal(with_zeros, without)


def test_a_weight_other_than_0_or_1_is_refused() -> None:
    df = pl.DataFrame({"t": [0, 1], "q": [1.0, 2.0], "w": [1.0, 0.5]})
    with pytest.raises(_REFUSAL, match="row 1"):
        run(df, kind="sum", quantity="q", threshold=10.0, weight="w")


def test_final_emits_the_open_bars_and_saves_none_open() -> None:
    df = pl.DataFrame({"t": [0, 1, 2, 3], "g": ["a", "b", "a", "b"], "q": [6.0, 3.0, 6.0, 1.0]})
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s")
        out = run(
            df, kind="sum", quantity="q", threshold=10.0, group="g", final=True, save_state=path
        )
        assert out.select(
            "g", "time_open", "time_close", "thresholds", "carry", "complete"
        ).rows() == [
            ("a", 0, 2, 1, 2.0, True),
            ("b", 1, 3, 0, 4.0, False),
        ]
        # Resumed: the open bar was emitted, so nothing of it is left.
        more = pl.DataFrame({"t": [4], "g": ["b"], "q": [9.0]})
        assert (
            run(more, kind="sum", quantity="q", threshold=10.0, group="g", load_state=path).height
            == 0
        )
    assert run(df, kind="sum", quantity="q", threshold=10.0, group="g").height == 1


def cut_run(df: pl.DataFrame, **kw: object) -> list[tuple[object, ...]]:
    out = run(df, kind="count", threshold=3, n=pl.len(), **kw)
    return out.select("time_open", "time_close", "complete", "n").rows()


def test_gap_cap_cuts_past_it_and_not_at_it() -> None:
    df = pl.DataFrame({"t": [0.0, 1.0, 3.0, 4.0, 5.0]})
    # A step of 2.0 is past a cap of 1.5, and not past one of 2.0.
    assert cut_run(df, gap_cap=1.5) == [(0.0, 1.0, False, 2), (3.0, 5.0, True, 3)]
    assert cut_run(df, gap_cap=2.0) == [(0.0, 3.0, True, 3)]
    assert cut_run(df, gap_cap=1.5, partial="drop") == [(3.0, 5.0, True, 3)]


def test_max_span_cuts_past_it_and_not_at_it() -> None:
    df = pl.DataFrame({"t": [0, 1, 2, 3, 4, 5]})
    # The last two rows are a bar still open: nothing after them cuts it.
    assert cut_run(df, max_span=1) == [(0, 1, False, 2), (2, 3, False, 2)]
    assert cut_run(df, max_span=2) == [(0, 2, True, 3), (3, 5, True, 3)]


def test_session_cuts_at_a_new_session_only() -> None:
    df = pl.DataFrame({"t": [0, 1, 2, 3, 4], "day": [1, 1, 2, 2, 2]})
    assert cut_run(df, session="day") == [(0, 1, False, 2), (2, 4, True, 3)]
    same = df.with_columns(day=pl.lit(1))
    assert cut_run(same, session="day") == [(0, 2, True, 3)]


def test_restart_after_step_back_cuts_past_it_and_refuses_at_it() -> None:
    df = pl.DataFrame({"t": [10, 11, 2, 3, 4]})
    assert cut_run(df, restart_after_step_back=8) == [(10, 11, False, 2), (2, 4, True, 3)]
    with pytest.raises(_REFUSAL, match="row 2"):
        cut_run(df, restart_after_step_back=9)
    with pytest.raises(_REFUSAL, match="row 2"):
        cut_run(df)


def test_a_cut_drops_the_carry() -> None:
    df = pl.DataFrame({"t": [0.0, 1.0, 5.0, 6.0], "q": [7.0, 7.0, 7.0, 7.0]})
    out = run(df, kind="sum", quantity="q", threshold=10.0, gap_cap=2.0)
    # 14: one bar and 4 carried; the gap drops the 4, so 7 + 7 closes next.
    assert out.select("time_close", "thresholds", "carry", "complete").rows() == [
        (1.0, 1, 4.0, True),
        (6.0, 1, 4.0, True),
    ]


def test_a_cut_bar_carries_what_it_ended_with_and_is_known_at_the_cutting_row() -> None:
    """A bar cut short reports the remainder it ended with, as a bar `final`
    emits does (the next bar then starts from 0), and ``time_known`` is the
    clock of the row that cut it: a gap is known only once it has passed."""
    df = pl.DataFrame({"t": [0.0, 1.0, 2.0, 9.0, 10.0], "q": [7.0, 7.0, 2.0, 7.0, 7.0]})
    out = run(df, kind="sum", quantity="q", threshold=10.0, gap_cap=2.0, final=True)
    assert out.select("time_close", "time_known", "thresholds", "carry", "complete").rows() == [
        (1.0, 1.0, 1, 4.0, True),
        (2.0, 9.0, 0, 6.0, False),
        (10.0, 10.0, 1, 4.0, True),
    ]


def test_monotone_group_close_cuts_and_drops_each_group_before() -> None:
    df = pl.DataFrame({"t": [0, 1, 2, 3, 4], "day": [1, 1, 2, 2, 2]})
    out = run(df, kind="count", threshold=3, group="day", group_close="monotone", n=pl.len())
    assert out.select("day", "time_close", "complete", "n").rows() == [
        (1, 1, False, 2),
        (2, 4, True, 3),
    ]
    back = pl.DataFrame({"t": [0, 1, 2], "day": [2, 1, 1]})
    with pytest.raises(_REFUSAL, match="row 1"):
        run(back, kind="count", threshold=3, group="day", group_close="monotone")


def test_the_caps_on_memory() -> None:
    df = pl.DataFrame({"t": range(6), "g": ["a", "b", "c", "d", "e", "f"]})
    with pytest.raises(ValueError, match="max_state_bytes"):
        run(df, kind="count", threshold=2, group="g", max_state_bytes=64)
    # The bytes a group holds, as the refusal of the first one names them.
    with pytest.raises(_REFUSAL, match="max_total_bytes") as refused:
        run(df, kind="count", threshold=2, group="g", max_total_bytes=1)
    found = re.search(r"hold up to (\d+) bytes", str(refused.value))
    assert found is not None
    one = int(found.group(1))
    with pytest.raises(_REFUSAL, match="row 2"):
        run(df, kind="count", threshold=2, group="g", max_total_bytes=2 * one + one // 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run(df, kind="count", threshold=2, group="g", max_total_bytes=6 * one)
    assert [issubclass(w.category, ReadinessWarning) for w in caught] == [True]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(df, kind="count", threshold=2, group="g", max_total_bytes=12 * one)


@pytest.mark.parametrize(
    "dtype", [pl.Int8, pl.Int32, pl.Int64, pl.UInt16, pl.UInt64, pl.Float32, pl.Float64]
)
def test_aggregates_match_polars_dtypes_and_nulls(dtype: pl.DataType) -> None:
    rng = random.Random(5)
    n = 200
    df = pl.DataFrame(
        {
            "t": range(n),
            "x": pl.Series([rng.choice([None, rng.randint(0, 100)]) for _ in range(n)]).cast(dtype),
            "b": [rng.choice([None, True, False]) for _ in range(n)],
            "d": pl.Series([rng.randint(0, 10**6) for _ in range(n)]).cast(pl.Datetime("us")),
        }
    )
    aggs = {
        "first": pl.col("x").first(),
        "last": pl.col("x").last(),
        "min": pl.col("x").min(),
        "max": pl.col("x").max(),
        "sum": pl.col("x").sum(),
        "count": pl.col("x").count(),
        "bsum": pl.col("b").sum(),
        "bmax": pl.col("b").max(),
        "dmin": pl.col("d").min(),
        "dlast": pl.col("d").last(),
    }
    got = run(df, kind="count", threshold=9, **aggs).drop(
        "bar", "time_open", "time_close", "time_known", "thresholds", "complete"
    )
    want = (
        df.with_columns(_bar=pl.int_range(pl.len()) // 9)
        .group_by("_bar", maintain_order=True)
        .agg(**aggs, _n=pl.len())
        .filter(pl.col("_n") == 9)
        .drop("_bar", "_n")
    )
    assert_frame_equal(got, want)


def test_float_aggregates_with_nan_and_infinities_are_polars() -> None:
    df = pl.DataFrame(
        {
            "t": range(8),
            "x": [
                1.0,
                float("nan"),
                0.5,
                None,
                float("nan"),
                float("nan"),
                float("inf"),
                -float("inf"),
            ],
        }
    )
    aggs = {"mn": pl.col("x").min(), "mx": pl.col("x").max(), "s": pl.col("x").sum()}
    got = run(df, kind="count", threshold=2, **aggs).select(*aggs)
    want = (
        df.with_columns(_bar=pl.int_range(pl.len()) // 2)
        .group_by("_bar", maintain_order=True)
        .agg(**aggs)
        .drop("_bar")
    )
    assert_frame_equal(got, want)


def test_a_float_sum_is_rounded_once_as_fsum() -> None:
    rng = random.Random(11)
    xs = [rng.uniform(-1e6, 1e6) * 10 ** rng.randint(-8, 8) for _ in range(400)]
    df = pl.DataFrame({"t": range(400), "x": xs})
    got = run(df, kind="count", threshold=50, s=pl.col("x").sum())["s"].to_list()
    assert got == [math.fsum(xs[i : i + 50]) for i in range(0, 400, 50)]


def test_refusals_at_the_call() -> None:
    df = pl.DataFrame({"t": [0, 1], "q": [1.0, 2.0]})
    with pytest.raises(ValueError, match="kind"):
        run(df, kind="volume", threshold=1.0)
    with pytest.raises(ValueError, match="takes no quantity"):
        run(df, kind="count", quantity="q", threshold=1)
    with pytest.raises(ValueError, match="none is given"):
        run(df, kind="sum", threshold=1.0)
    with pytest.raises(ValueError, match="whole number"):
        run(df, kind="count", threshold=1.5)
    with pytest.raises(ValueError, match="above 0"):
        run(df, kind="sum", quantity="q", threshold=0.0)
    with pytest.raises(ColumnNotFoundError):
        run(df, kind="sum", quantity="nope", threshold=1.0)
    with pytest.raises(ValueError, match="aggregation"):
        run(df, kind="count", threshold=1, m=pl.col("q").mean())
    with pytest.raises(ValueError, match="no aggregation"):
        run(df, kind="count", threshold=1, m=pl.col("q") + 1)
    with pytest.raises(ValueError, match="own column"):
        run(df, kind="count", threshold=1, bar=pl.len())


def test_a_state_of_another_call_is_refused() -> None:
    df = pl.DataFrame({"t": [0, 1], "q": [1.0, 2.0]})
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s")
        run(df, kind="sum", quantity="q", threshold=10.0, save_state=path)
        with pytest.raises(ValueError, match="threshold"):
            run(df, kind="sum", quantity="q", threshold=11.0, load_state=path)
        with pytest.raises(ValueError, match="kind"):
            run(df, kind="imbalance", quantity="q", threshold=10.0, load_state=path)


def test_a_threshold_column_is_read_at_each_row() -> None:
    df = pl.DataFrame({"t": [0, 1, 2, 3], "q": [6.0, 0.0, 3.0, 3.0], "th": [10.0, 5.0, 4.0, None]})
    out = run(df.head(3), kind="sum", quantity="q", threshold="th")
    assert out.select("time_close", "thresholds", "carry").rows() == [(1, 1, 1.0), (2, 1, 0.0)]
    with pytest.raises(_REFUSAL, match="row 3"):
        run(df, kind="sum", quantity="q", threshold="th")


# --- bar-forge, the third-party library that computes the same bars --------


def forge_stream(seed: int) -> tuple[pl.DataFrame, list[bar_forge.Trade]]:
    df = trades(seed, n=800, groups=1, big=True).with_columns(pl.col("size").cast(pl.Float64))
    rows = df.select("t", "price", "size").rows()
    return df, [bar_forge.Trade(float(t), p, s) for t, p, s in rows]


def forge_frame(bars: list[bar_forge.Bar]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "time_open": [float(b.start_time) for b in bars],
            "time_close": [float(b.end_time) for b in bars],
            "open": [b.open for b in bars],
            "high": [b.high for b in bars],
            "low": [b.low for b in bars],
            "close": [b.close for b in bars],
            "volume": [b.volume for b in bars],
            "notional": [b.notional for b in bars],
            "n": pl.Series([b.trade_count for b in bars], dtype=pl.UInt32),
        }
    )


FORGE_AGGS = {
    "open": pl.col("price").first(),
    "high": pl.col("price").max(),
    "low": pl.col("price").min(),
    "close": pl.col("price").last(),
    "volume": pl.col("size").sum(),
    "notional": (pl.col("price") * pl.col("size")).sum(),
    "n": pl.len(),
}


def ours(df: pl.DataFrame, **kw: object) -> pl.DataFrame:
    out = run(df.with_columns(pl.col("t").cast(pl.Float64)), **kw, **FORGE_AGGS)
    return out.select("time_open", "time_close", *FORGE_AGGS).with_columns(
        pl.col("n").cast(pl.UInt32)
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bar_forge_tick_bars_are_count_bars(seed: int) -> None:
    df, ts = forge_stream(seed)
    assert_frame_equal(
        ours(df, kind="count", threshold=25), forge_frame(bar_forge.tick_bars(ts, 25))
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bar_forge_volume_and_dollar_bars_are_imbalance_of_a_positive_quantity(seed: int) -> None:
    df, ts = forge_stream(seed)
    assert_frame_equal(
        ours(df, kind="imbalance", quantity="size", threshold=500.0),
        forge_frame(bar_forge.volume_bars(ts, 500.0)),
    )
    assert_frame_equal(
        ours(df, kind="imbalance", quantity=pl.col("price") * pl.col("size"), threshold=7500.0),
        forge_frame(bar_forge.dollar_bars(ts, 7500.0)),
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bar_forge_imbalance_bars_over_its_tick_rule_signs(seed: int) -> None:
    df, ts = forge_stream(seed)
    signed = df.with_columns(sign=pl.Series(bar_forge.tick_rule_signs(ts), dtype=pl.Float64))
    assert_frame_equal(
        ours(signed, kind="imbalance", quantity=pl.col("sign") * pl.col("size"), threshold=300.0),
        forge_frame(bar_forge.volume_imbalance_bars(ts, 300.0)),
    )
    assert_frame_equal(
        ours(signed, kind="imbalance", quantity="sign", threshold=7.0),
        forge_frame(bar_forge.tick_imbalance_bars(ts, 7.0)),
    )


# ---- Review 584 (P4b, P6): each case below held a defect of the build before
# its fix, or a case the build owed and did not test.


def _spent_once(df: pl.DataFrame) -> pl.LazyFrame:
    """A Python source that gives its rows once, as a single-use Arrow
    stream does."""
    from polars.io.plugins import register_io_source

    spent: list[bool] = []

    def io_source(with_columns, predicate, n_rows, batch_size):  # noqa: ANN001, ANN202
        if spent:
            return
        spent.append(True)
        yield df

    return register_io_source(io_source=io_source, schema=df.schema)


def test_a_spent_single_use_source_warns_in_bars_and_merge() -> None:
    """P4b-13, P6-6: ``bars`` and ``merge`` say so of a spent single-use
    source, as ``with_windows`` and ``refresh_time`` do; ``merge`` names the
    stream that gave none, which would otherwise look like a quiet stream."""
    df = pl.DataFrame({"t": [0, 1, 2, 3], "q": [1.0, 2.0, 3.0, 4.0]})
    plan = rp.stream.bars(_spent_once(df), clock="t", kind="count", threshold=2)
    assert plan.collect().height == 2
    with pytest.warns(rp.ConsumedSourceWarning, match="bars: the query gave no rows"):
        assert plan.collect().height == 0
    merged = rp.stream.merge({"a": _spent_once(df), "b": df.lazy()}, clock="t")
    assert merged.collect().height == 8
    with pytest.warns(rp.ConsumedSourceWarning, match="stream 'a' gave no rows"):
        assert merged.collect().height == 4


def test_nan_max_and_nan_min_are_polars() -> None:
    """P4b-2, P6-1: ``nan_max`` and ``nan_min`` give NaN where the bar holds
    one, as Polars' ``group_by`` does, where they were read as ``max`` and
    ``min``; an option of an aggregation a bar does not read is refused."""
    x = [1.0, math.nan, 3.0, None, 5.0, math.nan, 2.0, None, 4.0]
    df = pl.DataFrame({"t": range(9), "x": x})
    aggs = {
        "nhi": pl.col("x").nan_max(),
        "nlo": pl.col("x").nan_min(),
        "hi": pl.col("x").max(),
        "lo": pl.col("x").min(),
    }
    got = run(df, kind="count", threshold=3, **aggs).select(*aggs)
    want = (
        df.with_columns(_bar=pl.int_range(pl.len()) // 3)
        .group_by("_bar", maintain_order=True)
        .agg(**aggs)
        .drop("_bar")
    )
    assert_frame_equal(got, want)


def test_an_infinite_span_is_no_cut_and_a_threshold_is_checked_first() -> None:
    """P6-4: an infinite ``gap_cap`` or ``max_span`` is no cut, as a spec
    reads it, where it was a JSON parser's error; an infinite or NaN
    threshold gets the range message; a cap of the wrong type is a
    ``WrongTypeError``."""
    df = pl.DataFrame({"t": [0.0, 1.0, 100.0, 101.0]})
    base = run(df, kind="count", threshold=2)
    for key in ("gap_cap", "max_span", "restart_after_step_back"):
        assert_frame_equal(run(df, kind="count", threshold=2, **{key: math.inf}), base)
    for bad in (math.inf, math.nan, -1.0, 1e101):
        with pytest.raises(ValueError, match="above 0 and at most 1e100"):
            run(df, kind="count", threshold=bad)
    for bad_cap in ("1MB", 1.5, True):
        with pytest.raises(rp.WrongTypeError, match="max_state_bytes"):
            run(df, kind="count", threshold=2, max_state_bytes=bad_cap)
    with pytest.raises(ValueError, match="max_state_bytes"):
        run(df, kind="count", threshold=2, max_state_bytes=0)


def test_an_operator_in_a_bars_part_is_refused_by_name() -> None:
    """P6-5: a window operator in ``quantity``, ``threshold`` or an
    aggregate is refused where it is read, naming the operator and the
    two-call remedy, not as Polars' missing column."""
    df = pl.DataFrame({"t": [0, 1, 2], "price": [1.0, 2.0, 1.5], "size": [1.0, 2.0, 3.0]})
    signed = rp.ops.tick_sign("price") * pl.col("size")
    with pytest.raises(ValueError, match="tick_sign.*with_windows"):
        run(df, kind="imbalance", quantity=signed, threshold=5.0)
    with pytest.raises(ValueError, match="ewm_mean.*with_windows"):
        run(df, kind="sum", quantity="size", threshold=rp.ops.ewm_mean("size", half_life=1.0))
    with pytest.raises(ValueError, match="ewm_mean.*with_windows"):
        run(df, kind="count", threshold=2, m=rp.ops.ewm_mean("price", half_life=1.0).last())
    # The two-call form.
    lf = rp.stream.with_windows(df.lazy(), clock="t", gap_cap=10, signed=signed)
    out = rp.stream.bars(lf, clock="t", kind="imbalance", quantity="signed", threshold=1.0)
    assert out.collect().height >= 1


def test_final_under_a_slice_keeps_the_bars_past_it_open() -> None:
    """P6-7: under a slice the input does not meet, ``final`` emits only the
    open bars the slice wants, and keeps the rest open in the state, so a
    resumed run goes on from the last bar returned."""
    df = pl.DataFrame({"t": range(10), "g": ["g0", "g1"] * 5, "q": [1.0] * 10})
    kw: dict[str, object] = {"kind": "count", "threshold": 4, "group": "g"}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s")
        head = (
            rp.stream.bars(df.lazy(), clock="t", final=True, save_state=path, **kw)  # type: ignore[arg-type]
            .head(3)
            .collect()
        )
        assert head.select("g", "bar", "complete").rows() == [
            ("g0", 0, True),
            ("g1", 0, True),
            ("g0", 1, False),
        ]
        rest = run(df.head(0), load_state=path, final=True, **kw)
        assert rest.select("g", "bar", "complete").rows() == [("g1", 1, False)]


def test_a_load_names_an_edited_aggregate() -> None:
    """P4b-1: the state's check reads each aggregation, so an edited input
    column, kind or input expression is refused as another call's, naming
    the aggregate, where it once resumed into the old one's open bar."""
    df = pl.DataFrame({"t": range(5), "bid": [1.0] * 5, "ask": [2.0] * 5, "s": [3.0] * 5})
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s")
        kw: dict[str, object] = {"kind": "count", "threshold": 3}
        run(
            df,
            save_state=path,
            open=pl.col("bid").first(),
            v=(pl.col("bid") * pl.col("s")).sum(),
            **kw,
        )
        same = {"open": pl.col("bid").first(), "v": (pl.col("bid") * pl.col("s")).sum()}
        df = df.with_columns(t=pl.col("t") + 5)
        run(df, load_state=path, **same, **kw)
        for edit in (
            {"open": pl.col("ask").first()},
            {"open": pl.col("bid").last()},
            {"v": (pl.col("bid") * pl.col("s") * 2).sum()},
        ):
            with pytest.raises(ValueError, match="another call.*aggregate"):
                run(df, load_state=path, **{**same, **edit}, **kw)


def test_a_column_of_another_class_on_resume_is_another_call() -> None:
    """P4b-5: an aggregate read from an integer column resumes on a float
    one as another call's, naming the aggregate types, not as damage, nor
    to nulls."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s")
        ints = pl.DataFrame({"t": [0, 1], "price": [100, 90]})
        run(ints, kind="count", threshold=3, save_state=path, low=pl.col("price").min())
        floats = pl.DataFrame({"t": [2], "price": [80.0]})
        with pytest.raises(ValueError, match="aggregate types"):
            run(floats, kind="count", threshold=3, load_state=path, low=pl.col("price").min())


@pytest.mark.parametrize(
    "keys,dtype",
    [
        ([10, 9, -5, -9], pl.Int64),
        ([2**64 - 1, 7, 2**63, 1], pl.UInt64),
        ([-5, 3, 120, -128], pl.Int8),
        (["b", "a", None, "c"], pl.Categorical),
        ([None, "x", "y", "x"], pl.String),
    ],
)
def test_every_group_type_writes_its_keys_back_and_final_orders_them(
    keys: list[object], dtype: pl.DataType
) -> None:
    """P4b-4, P4b-16, P4b-18: a group of each type the call takes, a null
    key among them, comes back in its dtype; ``final`` emits integer groups
    in their numeric order (group 9 before 10, -9 before -5)."""
    df = pl.DataFrame({"t": range(4), "g": pl.Series(keys, dtype=dtype)})
    out = run(df, kind="count", threshold=100, group="g", final=True)
    assert out["g"].dtype == df["g"].dtype
    assert sorted(out["g"].to_list(), key=str) == sorted(df["g"].unique().to_list(), key=str)
    if dtype.is_integer():
        assert out["g"].to_list() == sorted(keys)  # type: ignore[type-var]
    dates = pl.DataFrame({"t": range(3), "d": pl.Series([3, 1, 2]).cast(pl.Date)})
    assert run(dates, kind="count", threshold=1, group="d")["d"].dtype == pl.Date


def _cut_oracle(df: pl.DataFrame, theta: int, cap: int, keep: bool) -> pl.DataFrame:
    """Count bars under ``gap_cap`` by Polars' own construction: the rows of
    positive weight, a stretch index per group from the steps past the cap,
    the bars ``k // theta`` within each (group, stretch). A bar short of
    ``theta`` in a stretch that is not its group's last was cut, and is
    known at the next stretch's first row; one in the last is still open."""
    pos = df.filter(pl.col("w") == 1)
    pos = pos.with_columns(
        _stretch=(pl.col("t").diff().over("sym").fill_null(0) > cap)
        .cast(pl.Int64)
        .cum_sum()
        .over("sym")
    )
    pos = pos.with_columns(_k=pl.int_range(pl.len()).over("sym", "_stretch") // theta)
    starts = pos.group_by("sym", "_stretch").agg(_next_start=pl.col("t").first())
    starts = starts.with_columns(pl.col("_stretch") - 1)
    last = pos.group_by("sym").agg(_last=pl.col("_stretch").max())
    bars = (
        pos.group_by("sym", "_stretch", "_k", maintain_order=True)
        .agg(time_open=pl.col("t").first(), time_close=pl.col("t").last(), n=pl.len())
        .join(last, on="sym")
        .join(starts, on=["sym", "_stretch"], how="left")
        .with_columns(complete=pl.col("n") == theta)
        .filter(pl.col("complete") | (pl.col("_stretch") < pl.col("_last")))
        .with_columns(
            time_known=pl.when(pl.col("complete"))
            .then(pl.col("time_close"))
            .otherwise(pl.col("_next_start"))
        )
    )
    if not keep:
        bars = bars.filter(pl.col("complete"))
    bars = bars.sort("sym", "time_open").with_columns(
        bar=pl.int_range(pl.len(), dtype=pl.Int64).over("sym")
    )
    return bars.select("sym", "bar", "time_open", "time_close", "time_known", "complete", "n")


@pytest.mark.parametrize("seed", [21, 22])
@pytest.mark.parametrize("keep", [True, False])
def test_gap_cuts_with_groups_and_weights_are_polars_construction(seed: int, keep: bool) -> None:
    """P4b-17: the gap cut on a realistic seeded stream, with groups and
    rows of weight 0 (which neither end a gap nor start one), against
    ``group_by`` with the stretch's index in the keys; ``partial="drop"``
    with the bar indices; and every ``.head(n)`` resumed, a slice that ends
    between a cut and its row included."""
    rng = random.Random(seed)
    n = 400
    t, now = [], 0
    for _ in range(n):
        now += rng.choice([1, 1, 1, 2, 3, 30])
        t.append(now)
    df = pl.DataFrame(
        {
            "t": t,
            "sym": [rng.choice("AB") for _ in range(n)],
            "w": [rng.choice([0, 1, 1, 1]) for _ in range(n)],
        }
    )
    kw: dict[str, object] = {
        "kind": "count",
        "threshold": 5,
        "group": "sym",
        "weight": "w",
        "gap_cap": 20,
        "partial": "keep" if keep else "drop",
        "n": pl.len(),
    }
    got = run(df, **kw)
    want = _cut_oracle(df, 5, 20, keep)
    assert_frame_equal(got.select(want.columns).sort("sym", "time_open"), want, check_dtypes=False)
    row_of = {v: i for i, v in enumerate(t)}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s")
        for k in range(1, got.height + 1, 3):
            head = (
                rp.stream.bars(df.lazy(), clock="t", save_state=path, **kw)  # type: ignore[arg-type]
                .head(k)
                .collect()
            )
            assert_frame_equal(head, got.head(k))
            last = head.row(-1, named=True)
            # A bar that reached its threshold consumed its closing row; a
            # cut one stops before the row that cut it, which is read again.
            after = (
                row_of[last["time_close"]] + 1 if last["complete"] else row_of[last["time_known"]]
            )
            rest = run(df.slice(after), load_state=path, **kw)
            assert_frame_equal(pl.concat([head, rest]), got)


def test_an_aggregate_named_as_the_group_or_of_a_missing_column_is_named() -> None:
    """P4b-21: an aggregate named as the ``group`` column, and an aggregation
    over a column the frame lacks, are refused in this library's words, not
    with Polars' duplicate-name or column error from inside the plan."""
    df = pl.DataFrame({"t": [0, 1], "g": ["a", "a"], "x": [1.0, 2.0]})
    with pytest.raises(ValueError, match="group column"):
        run(df, kind="count", threshold=2, group="g", g=pl.col("x").last())
    with pytest.raises(ColumnNotFoundError, match="'y'"):
        run(df, kind="count", threshold=2, m=pl.col("y").last())
    with pytest.raises(ColumnNotFoundError, match="'y'"):
        run(df, kind="count", threshold=2, m=(pl.col("x") * pl.col("y")).sum())
