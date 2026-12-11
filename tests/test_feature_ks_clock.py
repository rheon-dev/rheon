"""The clock form of the feature KS check (docs/PLAN.md task 538):
``feature_ks_window_size`` and ``feature_ks_recent_span``.

Each row is read before it is learned, at its own stamp: the recent sample
is the learned rows of age under ``feature_ks_recent_span``, the reference
the rest of age under ``feature_ks_window_size``. A row exactly a span old
has left it. There is no fullness guard: the read is null only where a
sample is empty, and ``ks_p`` is the exact p-value at the counts in hand,
which ``ks_n_ref`` and ``ks_n_recent`` report.

- the oracle: on an irregular datetime clock, the rows Polars' own datetime
  arithmetic puts in each sample, tested by ``scipy.stats.ks_2samp(method=
  "exact")``, and the counts against Polars' rolling count by time;
- a gap longer than the recent span gives null, then values again; one
  longer than the window empties both;
- the row clock at ``(W, r)`` is the rows form at ``(W - 1, r - 1)`` once
  that is full;
- rows of weight 0, chunk sizes 1, 7 and 64, a save and load inside the
  spans, a duration against its seconds on a number clock;
- the warning past half of ``max_state_bytes`` and the refusal at it;
- the refusals of the spec.
"""

from __future__ import annotations

import warnings
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import stats

from rheon import polars as rp

TIER = "essential"

INF = float("inf")
T0 = datetime(2024, 3, 1, 9, 30)


def frame(n: int = 160, seed: int = 0, steps_ms: np.ndarray | None = None) -> pl.DataFrame:
    """Two features, the second shifting a third of the way in; stamped at
    irregular steps of 1 ms to 3 s unless steps are given, as a datetime
    ``t`` and as seconds ``s``."""
    rng = np.random.default_rng([538, 7, seed])
    steps = rng.integers(1, 3000, n) if steps_ms is None else steps_ms
    ms = np.concatenate([[0], np.cumsum(steps[1:])])
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n) + np.where(np.arange(n) > n // 3, 1.5, 0.0)
    y = x0 - 0.5 * x1 + 0.3 * rng.standard_normal(n)
    return pl.DataFrame(
        {
            "t": [T0 + timedelta(milliseconds=int(v)) for v in ms],
            "s": ms / 1000.0,
            "x0": x0,
            "x1": x1,
            "y": y,
        }
    ).with_columns(pl.col("t").cast(pl.Datetime("ns")))


def spec(clock: str | None, window: Any, recent: Any, **kw: Any) -> dict:
    d: dict[str, Any] = dict(
        targets=["y"],
        features=["x0", "x1"],
        half_life=INF,
        feature_ks_window_size=window,
        feature_ks_recent_span=recent,
    )
    if clock is not None:
        d.update(clock=clock, gap_cap="1000d" if clock == "t" else 1e9)
    d.update(kw)
    return rp.spec.ewridge("m", **d)


KS = ["ks_stat_x0", "ks_stat_x1", "ks_p_x0", "ks_p_x1", "ks_n_ref", "ks_n_recent"]


def run(sp: dict, df: pl.DataFrame, size: int | None = None) -> pl.DataFrame:
    bank = rp.ModelBank([sp])
    size = size or df.height
    parts = [bank.fit_predict(c).select(pl.col("m").struct.unnest()) for c in df.iter_slices(size)]
    return pl.concat(parts).select(KS)


def oracle(df: pl.DataFrame, window: timedelta, recent: timedelta) -> pl.DataFrame:
    """For each row, the earlier rows Polars' datetime arithmetic puts in
    each sample: age ``t_i - t_j`` under ``recent``, or at least ``recent``
    and under ``window``."""
    idx = df.with_row_index("i")
    pairs = (
        idx.join(idx, how="cross", suffix="_j")
        .filter(pl.col("i_j") < pl.col("i"))
        .with_columns(age=pl.col("t") - pl.col("t_j"))
        .filter(pl.col("age") < window)
        .with_columns(recent=pl.col("age") < recent)
    )
    return pairs.select("i", "recent", "x0_j", "x1_j")


def test_each_row_is_scipys_exact_test_of_the_rows_polars_selects():
    df = frame(160)
    window, recent = timedelta(seconds=20), timedelta(milliseconds=6500)
    out = run(spec("t", "20s", "6500ms"), df)
    pairs = oracle(df, window, recent)
    checked = 0
    for i in range(df.height):
        rows = pairs.filter(pl.col("i") == i)
        ref = rows.filter(~pl.col("recent"))
        new = rows.filter(pl.col("recent"))
        assert out["ks_n_ref"][i] == ref.height, i
        assert out["ks_n_recent"][i] == new.height, i
        for f in ("x0", "x1"):
            if ref.height == 0 or new.height == 0:
                assert out[f"ks_stat_{f}"][i] is None, i
                assert out[f"ks_p_{f}"][i] is None, i
                continue
            want = stats.ks_2samp(
                ref[f"{f}_j"].to_numpy(), new[f"{f}_j"].to_numpy(), method="exact"
            )
            assert out[f"ks_stat_{f}"][i] == pytest.approx(float(want.statistic), abs=1e-15), i
            assert out[f"ks_p_{f}"][i] == pytest.approx(float(want.pvalue), rel=1e-9, abs=1e-300), i
            checked += 1
    # From the first row where both samples hold a row, every row is read.
    first = int(((out["ks_n_ref"] > 0) & (out["ks_n_recent"] > 0)).arg_true()[0])
    assert first < 20
    assert checked > 2 * (df.height - first) - 20


def test_the_counts_are_polars_rolling_counts_by_time():
    """The window's count and the recent span's, each of the earlier rows,
    by Polars' ``rolling_sum_by``: ``closed="none"`` leaves out the row
    itself and a row exactly a span old (no two rows share a stamp here)."""
    df = frame(200, 2)
    out = run(spec("t", "15s", "4s"), df)

    def count(span: str) -> pl.Series:
        return df.select(
            pl.col("x0")
            .is_not_null()
            .cast(pl.Int64)
            .rolling_sum_by("t", window_size=span, closed="none")
            .fill_null(0)
        ).to_series()

    total, recent = count("15s"), count("4s")
    assert out["ks_n_recent"].to_list() == recent.to_list()
    assert out["ks_n_ref"].to_list() == (total - recent).to_list()


def test_a_row_exactly_a_span_old_has_left_it():
    """Both edges to the millisecond, window 10 s and recent span 3 s: a row
    10 s old has left the window and one 9.999 s old has not; a row 3 s old
    is in the reference and one 2.999 s old in the recent sample."""

    def counts(before_ms: list[int], at_ms: int) -> tuple[int, int]:
        ms = [*before_ms, at_ms]
        df = pl.DataFrame(
            {
                "t": [T0 + timedelta(milliseconds=v) for v in ms],
                "x0": np.linspace(0.1, 0.9, len(ms)),
                "x1": np.linspace(1.0, 2.0, len(ms)),
                "y": np.zeros(len(ms)),
            }
        )
        out = run(spec("t", "10s", "3s"), df)
        return out["ks_n_ref"][-1], out["ks_n_recent"][-1]

    assert counts([0, 5000], 10000) == (1, 0)
    assert counts([0, 5000], 9999) == (2, 0)
    assert counts([0, 7000], 10000) == (1, 0)
    assert counts([0, 7000], 9999) == (1, 1)


def test_a_gap_past_the_recent_span_gives_null_then_values_and_one_past_the_window_empties_both():
    secs = [0, 1, 2, 3, 4, 5, 10, 11, 12, 50, 51]
    df = pl.DataFrame(
        {
            "s": [float(v) for v in secs],
            "x0": np.linspace(0.0, 1.0, len(secs)),
            "x1": np.linspace(1.0, 0.0, len(secs)) ** 2,
            "y": np.zeros(len(secs)),
        }
    )
    out = run(spec("s", 20.0, 3.0), df)
    # At 10, the last row is 5 s old: no recent row, null.
    i = secs.index(10)
    assert (out["ks_n_ref"][i], out["ks_n_recent"][i]) == (6, 0)
    assert out["ks_stat_x0"][i] is None and out["ks_p_x0"][i] is None
    # At 11, 10 is recent: values again.
    i = secs.index(11)
    assert (out["ks_n_ref"][i], out["ks_n_recent"][i]) == (6, 1)
    assert out["ks_stat_x0"][i] is not None and out["ks_p_x0"][i] is not None
    # At 50, everything is 38 s old or more: both empty, then one recent row.
    i = secs.index(50)
    assert (out["ks_n_ref"][i], out["ks_n_recent"][i]) == (0, 0)
    assert out["ks_p_x1"][i] is None
    assert (out["ks_n_ref"][i + 1], out["ks_n_recent"][i + 1]) == (0, 1)


def test_the_row_clock_is_the_rows_form_one_row_short_once_full():
    """On the row clock a span of ``R`` holds the ``R - 1`` rows before this
    one, so ``(W, r)`` reads what ``feature_ks_window_rows = W - 1`` and
    ``feature_ks_recent_rows = r - 1`` read once that is full, to the bit,
    and reads before it too."""
    df = frame(150, 3).drop("t", "s")
    w, r = 30, 9
    clock = run(spec(None, w, r), df)
    rows_sp = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        half_life=INF,
        feature_ks_window_rows=w - 1,
        feature_ks_recent_rows=r - 1,
    )
    rows = rp.ModelBank([rows_sp]).fit_predict(df).select(pl.col("m").struct.unnest())
    full = rows["ks_stat_x0"].is_not_null()
    assert int(full.arg_true()[0]) == w - 1
    for c in ["ks_stat_x0", "ks_stat_x1", "ks_p_x0", "ks_p_x1"]:
        assert clock.filter(full)[c].equals(rows.filter(full)[c])
    assert clock.filter(full)["ks_n_ref"].unique().to_list() == [w - r]
    assert clock.filter(full)["ks_n_recent"].unique().to_list() == [r - 1]
    # No fullness guard: from the third row both samples hold a row.
    assert clock["ks_p_x0"][: w - 1].drop_nulls().len() == w - 1 - r


def test_rows_of_weight_zero_are_in_no_clock():
    df = frame(160, 4).drop("t").with_columns(w=pl.lit(1.0))
    zero = np.zeros(df.height, dtype=bool)
    zero[[0, 3, 10, 11, 12, 29, 30, 31, 77]] = True
    with_zeros = df.with_columns(w=pl.Series(np.where(zero, 0.0, 1.0)))
    for clock, window, recent in [("s", 12.0, 3.0), (None, 25, 7)]:
        sp = spec(clock, window, recent, weight="w")
        got = run(sp, with_zeros).filter(pl.Series(~zero))
        assert got.equals(run(sp, df.filter(pl.Series(~zero))), null_equal=True), clock


@pytest.mark.parametrize("size", [1, 7, 64])
def test_chunking_moves_nothing(size):
    df = frame(160, 5)
    sp = spec("t", "12s", "3500ms")
    assert run(sp, df, size).equals(run(sp, df), null_equal=True)


@pytest.mark.parametrize("cut", [9, 70])
def test_a_state_saved_inside_the_spans_goes_on_to_the_bit(cut, tmp_path):
    df = frame(160, 6)
    sp = spec("t", "12s", "3500ms")
    want = run(sp, df)
    first = rp.ModelBank([sp])
    head = first.fit_predict(df.head(cut)).select(pl.col("m").struct.unnest()).select(KS)
    path = tmp_path / "bank.msgpack"
    first.save(str(path))
    rest = (
        rp.ModelBank.load(str(path))
        .fit_predict(df.tail(df.height - cut))
        .select(pl.col("m").struct.unnest())
        .select(KS)
    )
    assert pl.concat([head, rest]).equals(want, null_equal=True)


def test_a_duration_is_its_seconds_on_a_number_clock():
    df = frame(160, 7, 1000 * np.random.default_rng(11).integers(0, 4, 160))
    assert run(spec("t", "17s", "5s"), df).equals(run(spec("s", 17.0, 5.0), df), null_equal=True)


def test_the_rings_warn_past_half_of_max_state_bytes_and_refuse_at_it():
    """Each held row takes ``8 k + 32`` bytes: 48 at two features. A cap of
    480 holds 10 rows: the sixth warns, once, and the eleventh is refused,
    the chunk whole, naming the rings and the bytes."""
    df = frame(30, 8).drop("t")
    sp = spec(None, 1000, 4, max_state_bytes=480)
    bank = rp.ModelBank([sp])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bank.fit_predict(df.head(5))
        assert not [w for w in caught if "feature KS" in str(w.message)]
        bank.fit_predict(df.slice(5, 4))
    said = [str(w.message) for w in caught if "feature KS rings" in str(w.message)]
    assert len(said) == 1, said
    assert "288 bytes" in said[0] and "480" in said[0]
    with pytest.raises(ValueError, match="feature KS rings") as e:
        bank.fit_predict(df.slice(9, 3))
    assert "528 bytes" in str(e.value)
    assert "learned none of it" in str(e.value)
    # The refused chunk moved nothing: a raised cap takes it from here.
    assert bank.rows_fed == 9


def test_the_clock_form_is_refused_where_it_means_nothing():
    with pytest.raises(ValueError, match="two forms of one check"):
        spec(None, 10, 3, feature_ks_window_rows=10, feature_ks_recent_rows=3)
    with pytest.raises(ValueError, match="requires feature_ks_recent_span"):
        rp.spec.ewridge(
            "m", targets=["y"], features=["x0"], half_life=INF, feature_ks_window_size=10
        )
    with pytest.raises(ValueError, match="requires feature_ks_window_size"):
        rp.spec.ewridge(
            "m", targets=["y"], features=["x0"], half_life=INF, feature_ks_recent_span=3
        )
    with pytest.raises(ValueError, match="must be longer than"):
        spec(None, 3, 3)
    with pytest.raises(ValueError, match="finite span above 0"):
        spec(None, 10, 0)
    with pytest.raises(ValueError):
        spec(None, "10s", "3s")


def test_the_clock_form_is_written_only_when_given():
    sp = rp.spec.ewridge("m", targets=["y"], features=["x0"], half_life=INF)
    assert "feature_ks_window_size" not in sp and "feature_ks_recent_span" not in sp
    assert "ks_n_ref" not in rp.spec.output_fields(
        rp.spec.ewridge(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=INF,
            feature_ks_window_rows=10,
            feature_ks_recent_rows=3,
        )
    )
