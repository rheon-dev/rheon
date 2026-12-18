"""`half_space_trees`' swap period on the clock, `window_size` beside
`window_rows` (docs/PLAN.md task 538).

The model swaps its working and reference mass profiles when a row's stamp
is at least one period past the working period's start (the right edge, a
row exactly one period on has left it), read before the row is learned; the
swapping row is scored against the profile it swaps in and starts the next
period. Held here:

- on a clock of one unit a row (none, a number clock, a datetime clock of
  one-second steps) a period of ``W`` swaps exactly where ``window_rows=W``
  does, scores to the bit;
- on an irregular datetime clock, with ties exactly one period on, a gap of
  many periods and rows of weight 0, each row's score equals the score of a
  ``window_rows`` bank trained on the rows of the period before it, the
  periods counted from Polars' own datetime arithmetic;
- chunk sizes of 1, 7 and 64 and a save and load inside a period change
  nothing;
- each form is refused where it means nothing.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import roc_auc_score

from rheon import polars as rp

TIER = "essential"

T0 = datetime(2024, 3, 1, 9, 30)
FEATURES = ["x0", "x1"]


def frame(steps_ms: np.ndarray, zero_every: int = 0, seed: int = 0) -> pl.DataFrame:
    n = len(steps_ms)
    rng = np.random.default_rng([538, 7, seed])
    ms = np.concatenate([[0], np.cumsum(steps_ms[1:])])
    w = np.where(rng.random(n) < 0.4, 2.5, 1.0)
    if zero_every:
        w[np.arange(n) % zero_every == zero_every - 1] = 0.0
    return pl.DataFrame(
        {
            "t": [T0 + timedelta(milliseconds=int(v)) for v in ms],
            "n": ms / 1000.0,
            "x0": rng.uniform(0.0, 1.0, n),
            "x1": rng.uniform(0.0, 1.0, n),
            "w": w,
        }
    ).with_columns(pl.col("t").cast(pl.Datetime("ns")))


def make(**kw) -> dict:
    return rp.spec.half_space_trees(
        "hst", features=FEATURES, n_trees=6, height=5, seed=3, weight="w", **kw
    )


def with_clock(clock: str, **kw) -> dict:
    return make(clock=clock, gap_cap="1000d" if clock == "t" else 1e9, **kw)


def scores(spec: dict, df: pl.DataFrame, chunk: int | None = None) -> list[float | None]:
    bank = rp.ModelBank([spec])
    out: list[float | None] = []
    for c in df.iter_slices(chunk or df.height):
        out += bank.fit_predict(c)["hst"].struct.field("score").to_list()
    return out


UNIT = np.full(300, 1000)


# From windows whose rows identify the learned box's 5% and 95% marks (19
# rows of equal weight; these weigh 2.5 on about 40% of rows, Kish's size
# near 0.83 of the count): a shorter first clock period holds open until
# they do (`test_a_thin_first_period_waits_for_rows_that_identify_the_learned_box`).
@pytest.mark.parametrize("window", [24, 32, 40])
def test_a_clock_of_one_unit_a_row_swaps_where_the_rows_form_does(window):
    # No clock column: a row of weight 0 is in no clock, as it is in no count.
    df = frame(UNIT, zero_every=9)
    want = scores(make(window_rows=window), df)
    assert any(v is not None for v in want)
    assert scores(make(window_size=float(window)), df) == want
    # A clock column: time passes under a row of weight 0, so it is the
    # rows form on the rows that counted only where every row counts.
    df = frame(UNIT)
    want = scores(make(window_rows=window), df)
    assert scores(with_clock("n", window_size=float(window)), df) == want
    assert scores(with_clock("t", window_size=f"{window}s"), df) == want


def period_of_each_row(df: pl.DataFrame, period: timedelta) -> list[int]:
    """The period whose reference each row is scored against, with the
    periods counted from Polars' datetime arithmetic: one starts at the
    first learned row and at each learned row a full period past the last
    start; a row of weight 0 reads the swapped profile once its stamp is a
    period on."""
    t, w = df["t"], df["w"].to_list()
    start: int | None = None
    closed: np.ndarray | None = None
    opened = -1
    reads = []
    for i, wt in enumerate(w):
        due = closed is not None and bool(closed[i])
        if wt > 0:
            if start is None or due:
                start, opened = i, opened + 1
                closed = ((t - t[start]) >= period).to_numpy()
            reads.append(opened)
        else:
            reads.append(opened + 1 if due else opened)
    return reads


EXPLICIT_UNIT = {"x0": (0.0, 1.0), "x1": (0.0, 1.0)}


def expected(df: pl.DataFrame, period: timedelta) -> list[float | None]:
    reads = period_of_each_row(df, period)
    members: dict[int, list[int]] = {}
    for i, (p, wt) in enumerate(zip(reads, df["w"].to_list(), strict=True)):
        if wt > 0:
            members.setdefault(p, []).append(i)
    out: list[float | None] = []
    for i, p in enumerate(reads):
        # The weightless row reading the swapped profile reads period p-1's
        # successor: `reads` already names the period it is scored against.
        if p == 0 or p - 1 not in members:
            out.append(None)
            continue
        prev = df[members[p - 1]]
        bank = rp.ModelBank([make(window_rows=prev.height, limits=EXPLICIT_UNIT)])
        bank.fit_predict(prev)
        out.append(bank.predict(df[i : i + 1])["hst"].struct.field("score").to_list()[0])
    return out


def hand_made() -> pl.DataFrame:
    """Rows landing exactly one period (10 s) after a period's start, a
    millisecond short of one, and after a gap of 40 periods."""
    steps_s = [0, 3, 3, 4, 5, 5, 9.999, 0.001, 2, 2, 400, 3, 3, 4, 10, 10, 1, 1, 1, 1, 7, 3]
    steps = np.array([int(round(s * 1000)) for s in steps_s] * 6)
    return frame(steps, zero_every=5, seed=2)


def irregular() -> pl.DataFrame:
    steps = np.random.default_rng([538, 8]).integers(1, 4000, 240)
    return frame(steps, zero_every=11, seed=1)


@pytest.mark.parametrize("make_df", [hand_made, irregular])
def test_an_irregular_clock_swaps_where_polars_datetime_arithmetic_says(make_df):
    df = make_df()
    want = expected(df, timedelta(seconds=10))
    got = scores(with_clock("t", window_size="10s", limits=EXPLICIT_UNIT), df)
    assert sum(v is not None for v in want) > 20
    assert got == want


def test_learned_limits_irregular_clock_survives_chunks_and_save_inside_first_period(tmp_path):
    """Under default learned limits, an irregular clock bank learns bounds from
    period 0, matches chunked and save/load runs across period 0 to the bit, and
    remains scale-equivariant."""
    df = irregular().with_columns(
        (pl.col("x0") * 1e3 - 500.0).alias("x0"),
        (pl.col("x1") * 1e-3 + 2.0).alias("x1"),
    )
    spec = with_clock("t", window_size="10s")
    whole = scores(spec, df)
    assert any(v is None for v in whole) and sum(v is not None for v in whole) > 20
    assert scores(spec, df, chunk=7) == whole
    # Save strictly inside period 0 (first 3 rows) and resume across the swap.
    bank = rp.ModelBank([spec])
    head = bank.fit_predict(df.head(3))["hst"].struct.field("score").to_list()
    path = tmp_path / "hst_learned_clock.msgpack"
    bank.save(str(path))
    tail = (
        rp.ModelBank.load(str(path))
        .fit_predict(df.tail(df.height - 3))["hst"]
        .struct.field("score")
        .to_list()
    )
    assert head + tail == whole


def test_the_edge_is_the_right_one_and_a_gap_of_many_periods_is_one_swap():
    # Six rows a second apart: the sixth is exactly 5 s on, so it has left.
    t = [T0 + timedelta(seconds=s) for s in (0, 1, 2, 3, 4, 5, 5.5, 6000, 6001)]
    df = pl.DataFrame(
        {"t": t, "x0": np.linspace(0.1, 0.9, 9), "x1": np.linspace(0.9, 0.1, 9), "w": 1.0}
    ).with_columns(pl.col("t").cast(pl.Datetime("ns")))
    # Explicit limits: a learned box holds its first period open until its
    # rows identify the box's marks, which five rows do not.
    got = scores(with_clock("t", window_size="5s", limits=EXPLICIT_UNIT), df)
    assert got[:5] == [None] * 5
    assert got[5] is not None  # the row exactly one period on is read after the swap
    assert got[6] is not None and got[7] is not None and got[8] is not None


@pytest.mark.parametrize("chunk", [1, 7, 64])
def test_chunk_sizes_change_nothing(chunk):
    df = hand_made()
    s = with_clock("t", window_size="10s")
    assert scores(s, df, chunk) == scores(s, df)


@pytest.mark.parametrize("cut", [13, 41, 100])
def test_a_save_and_load_inside_a_period_changes_nothing(tmp_path, cut):
    df = hand_made()
    s = with_clock("t", window_size="10s")
    want = scores(s, df)
    first = rp.ModelBank([s])
    head = first.fit_predict(df.head(cut))["hst"].struct.field("score").to_list()
    path = tmp_path / "bank.msgpack"
    first.save(str(path))
    back = rp.ModelBank.load(str(path))
    tail = back.fit_predict(df.tail(df.height - cut))["hst"].struct.field("score").to_list()
    assert head + tail == want


def test_the_period_is_refused_where_it_means_nothing():
    df = frame(UNIT[:30])
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(Exception, match="window_size"):
            rp.ModelBank([with_clock("n", window_size=bad)]).fit_predict(df)
    with pytest.raises(Exception, match="not both"):
        rp.ModelBank([make(window_rows=20, window_size=20.0)]).fit_predict(df)
    with pytest.raises(Exception, match="has no clock to measure it"):
        rp.ModelBank([make(window_size="5s")]).fit_predict(df)


def test_a_thin_first_period_waits_for_rows_that_identify_the_learned_box():
    """Learned limits read the box from the first period's weighted 5% and
    95% points, which fewer than 19 rows of equal weight do not identify. A
    first period of two rows (rows a second apart, a period of 2 s) stays
    open past its span until they do, its rows withheld as the warm-up, and
    the rows after it are scored as a dense first period scores them: the
    box of two rows had cut the ROC-AUC of 2% uniform anomalies among
    standard normal rows from about 0.95 to 0.76."""
    n = 3000
    aucs = {}
    for name, first_gap in (("thin", 1000), ("dense", 10)):
        got = []
        for seed in range(6):
            rng = np.random.default_rng([538, 9, seed])
            x = rng.standard_normal((n, 2))
            bad = rng.random(n) < 0.02
            x[bad] = rng.uniform(-6.0, 6.0, (int(bad.sum()), 2))
            # The first 40 rows `first_gap` ms apart, then 10 ms apart.
            steps = np.where(np.arange(n) < 40, first_gap, 10)
            steps[0] = 0
            df = pl.DataFrame(
                {
                    "t": T0 + pl.Series(np.cumsum(steps), dtype=pl.Int64).cast(pl.Duration("ms")),
                    "x0": x[:, 0],
                    "x1": x[:, 1],
                    "w": 1.0,
                }
            )
            s = scores(with_clock("t", window_size="2s"), df)
            if name == "thin":
                # 19 rows identify both marks; the 20th row is the first scored.
                first = next(i for i, v in enumerate(s) if v is not None)
                assert first == 19, first
            keep = [i for i, v in enumerate(s) if v is not None]
            got.append(roc_auc_score(bad[keep], np.array([s[i] for i in keep])))
        aucs[name] = float(np.mean(got))
    assert aucs["dense"] > 0.9, aucs
    assert abs(aucs["thin"] - aucs["dense"]) < 0.03, aucs
