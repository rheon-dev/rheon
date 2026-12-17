"""``ModelBank.drop_groups(before=clock)``: every group whose last counted row's
clock is before ``before``, dropped in one call.

The oracle is the call it replaces: ``drop_groups(keys)`` with the keys of the
groups ``groups()`` reports a ``clock_last`` before ``before`` for, computed by
hand. The two leave the same bank, to the bit (the saved bytes, the groups, and
the next chunk's output). Both sides of the boundary are held on each clock
type: a group at exactly ``before`` is kept, one a step earlier is dropped.
"""

from __future__ import annotations

import datetime as dt
import io

import polars as pl
import polars.testing as plt
import pytest

from rheon import polars as rp

TIER = "essential"

BASE = dict(targets=["y"], features=["x0"], half_life=10.0)
NAMES = ["a", "b", "c", "d"]


def _frame(clock: pl.Expr | None = None, n_per: int = 3) -> pl.DataFrame:
    """Four groups of ``n_per`` rows: group ``a``'s last row is at clock 3,
    ``b``'s at 6, ``c``'s at 9 and ``d``'s at 12, in clock order overall."""
    rows = [(float(3 * j + r), name) for j, name in enumerate(NAMES) for r in range(1, n_per + 1)]
    rows.sort()
    df = pl.DataFrame(
        {
            "t": [t for t, _ in rows],
            "g": [g for _, g in rows],
            "x0": [float(i % 5) for i in range(len(rows))],
            "y": [1.0 + 2.0 * (i % 5) for i in range(len(rows))],
        }
    )
    return df if clock is None else df.with_columns(t=clock)


def _spec(**kw: object) -> dict:
    return rp.spec.ewridge("m", **{"group": "g", "clock": "t", "gap_cap": 1e9, **BASE, **kw})  # type: ignore[arg-type]


def _saved(bank: rp.ModelBank) -> bytes:
    buf = io.BytesIO()
    bank.save(buf)
    return buf.getvalue()


def _fed(df: pl.DataFrame, **kw: object) -> rp.ModelBank:
    bank = rp.ModelBank([_spec(**kw)])
    bank.fit_predict(df)
    return bank


def _by_key(bank: rp.ModelBank, before: object) -> int:
    """The oracle: ``drop_groups`` with the keys read off ``groups()``."""
    stale = bank.groups().filter(pl.col("clock_last") < before)["group"].to_list()
    return bank.drop_groups(stale)


def _same_bank(a: rp.ModelBank, b: rp.ModelBank, nxt: pl.DataFrame) -> None:
    plt.assert_frame_equal(a.groups(), b.groups())
    assert _saved(a) == _saved(b)
    plt.assert_frame_equal(a.fit_predict(nxt), b.fit_predict(nxt))


# One group's last clock is 3, 6, 9 and 12: each case is (before, groups dropped).
FLOAT_CASES = [
    (-1.0, 0),
    (3.0, 0),  # exactly a's last clock: kept
    (3.0000000000000004, 1),  # the next double up: dropped
    (6.0, 1),
    (6.5, 2),
    (12.0, 3),
    (12.0000000000000018, 4),
    (100.0, 4),
]


@pytest.mark.parametrize(("before", "gone"), FLOAT_CASES)
def test_a_float_clock_drops_strictly_before_and_equals_dropping_by_key(
    before: float, gone: int
) -> None:
    df = _frame()
    bank, control = _fed(df), _fed(df)
    assert bank.drop_groups(before=before) == gone
    assert _by_key(control, before) == gone
    _same_bank(bank, control, _frame().with_columns(pl.col("t") + 100.0))


def test_an_integer_before_is_a_number_on_a_float_clock() -> None:
    bank = _fed(_frame())
    assert bank.drop_groups(before=7) == 2
    assert bank.groups()["group"].to_list() == ["c", "d"]


# --- every clock type ----------------------------------------------------------------------

ORIGIN = dt.datetime(2024, 1, 2, 9, 0, 0)


def _stamped(tz: str | None) -> pl.DataFrame:
    # One microsecond a clock unit: the groups' last stamps are 3, 6, 9 and 12 us past the origin.
    stamp = pl.lit(ORIGIN).cast(pl.Datetime("us")) + pl.duration(
        microseconds=pl.col("t").cast(pl.Int64)
    )
    return _frame(stamp.dt.replace_time_zone(tz) if tz else stamp)


@pytest.mark.parametrize("tz", [None, "UTC", "America/New_York"])
def test_a_datetime_clock_drops_strictly_before_to_the_microsecond(tz: str | None) -> None:
    df = _stamped(tz)
    bank_spec = _spec(gap_cap="1h", half_life="10m")
    last_a = df.filter(pl.col("g") == "a")["t"].max()
    one = dt.timedelta(microseconds=1)
    for before, gone in [(last_a, 0), (last_a + one, 1)]:  # type: ignore[operator]
        bank, control = rp.ModelBank([bank_spec]), rp.ModelBank([bank_spec])
        bank.fit_predict(df)
        control.fit_predict(df)
        assert bank.drop_groups(before=before) == gone
        assert _by_key(control, pl.lit(before).cast(df["t"].dtype)) == gone
        plt.assert_frame_equal(bank.groups(), control.groups())
        assert _saved(bank) == _saved(control)


def test_a_zoned_clock_takes_an_aware_before_and_refuses_a_naive_one() -> None:
    df = _stamped("UTC")
    bank = rp.ModelBank([_spec(gap_cap="1h", half_life="10m")])
    bank.fit_predict(df)
    before = df["t"].max() + dt.timedelta(seconds=1)
    saved = _saved(bank)
    with pytest.raises(rp.WrongTypeError, match=r"drop_groups\(before=\) received a naive"):
        bank.drop_groups(before=before.replace(tzinfo=None))
    assert _saved(bank) == saved
    assert bank.drop_groups(before=before) == 4


def test_a_date_clock_and_a_duration_clock() -> None:
    day = dt.date(2024, 1, 2)
    dates = _frame().with_columns(
        t=pl.lit(day).cast(pl.Date) + pl.duration(days=pl.col("t").cast(pl.Int64))
    )
    bank = rp.ModelBank([_spec(gap_cap="30d", half_life="10d")])
    bank.fit_predict(dates)
    assert bank.drop_groups(before=day + dt.timedelta(days=3)) == 0
    assert bank.drop_groups(before=day + dt.timedelta(days=4)) == 1
    with pytest.raises(rp.WrongTypeError, match="drop_groups"):
        bank.drop_groups(before=dt.datetime(2024, 1, 10))

    spans = _frame().with_columns(t=pl.col("t").cast(pl.Duration("us")))
    bank = rp.ModelBank([_spec(gap_cap="1h", half_life="10m")])
    bank.fit_predict(spans)
    assert bank.drop_groups(before=dt.timedelta(microseconds=6)) == 1
    assert bank.drop_groups(before=dt.timedelta(microseconds=7)) == 1
    assert bank.groups()["group"].to_list() == ["c", "d"]
    with pytest.raises(rp.WrongTypeError, match="drop_groups"):
        bank.drop_groups(before=5.0)


def test_an_integer_clock_compares_as_integers() -> None:
    df = _frame().with_columns(t=pl.col("t").cast(pl.Int64))
    bank = rp.ModelBank([_spec(gap_cap=1000.0)])
    bank.fit_predict(df)
    assert bank.drop_groups(before=6) == 1
    assert bank.drop_groups(before=7) == 1
    assert bank.groups()["group"].to_list() == ["c", "d"]
    saved = _saved(bank)
    with pytest.raises(rp.WrongTypeError, match="integer clock"):
        bank.drop_groups(before=7.5)
    assert _saved(bank) == saved


# --- what moves a group's last clock ----------------------------------------------------------


def test_a_row_of_weight_zero_does_not_keep_a_group_and_a_skipped_row_does() -> None:
    """After ``a``'s clock 3 comes a row of weight 0 at 50, which moves no clock,
    and for ``b`` after its 6 a row with a missing feature at 60, which the
    stream steps its clock over: ``groups()`` reports 3 and 60, and so
    does ``before=``."""
    df = _frame().with_columns(w=pl.lit(1.0))
    late = pl.DataFrame(
        {
            "t": [50.0, 60.0],
            "g": ["a", "b"],
            "x0": [1.0, None],
            "y": [1.0, 1.0],
            "w": [0.0, 1.0],
        }
    )
    bank = rp.ModelBank([_spec(weight="w")])
    bank.fit_predict(pl.concat([df, late]).sort("t"))
    last = dict(bank.groups().select("group", "clock_last").iter_rows())
    assert last == {"a": 3.0, "b": 60.0, "c": 9.0, "d": 12.0}
    assert bank.drop_groups(before=10.0) == 2  # a and c
    assert bank.groups()["group"].to_list() == ["b", "d"]


def test_a_group_with_no_clock_yet_is_kept() -> None:
    """A group whose only rows have weight 0 has state and no last clock."""
    only_zero = pl.DataFrame({"t": [1.0, 2.0], "g": ["z", "z"], "x0": [1.0, 2.0], "y": [1.0, 2.0]})
    df = pl.concat([_frame().with_columns(w=pl.lit(1.0)), only_zero.with_columns(w=pl.lit(0.0))])
    bank = rp.ModelBank([_spec(weight="w")])
    bank.fit_predict(df.sort("t"))
    assert bank.groups().filter(pl.col("group") == "z")["clock_last"].item() is None
    assert bank.drop_groups(before=1e9) == 4
    assert bank.groups()["group"].to_list() == ["z"]
    assert bank.drop_groups(["z"]) == 1


# --- specs ------------------------------------------------------------------------------------


def test_specs_with_no_clock_are_left_and_naming_one_is_refused() -> None:
    clocked, unclocked = _spec(), rp.spec.ewridge("u", group="g", **BASE)
    bank = rp.ModelBank([clocked, unclocked])
    bank.fit_predict(_frame())
    assert bank.drop_groups(before=7.0) == 2  # the clocked spec's a and b
    assert bank.groups("u")["group"].to_list() == NAMES
    saved = _saved(bank)
    with pytest.raises(ValueError, match=r'spec "u": drop_groups\(before=\) compares a clock'):
        bank.drop_groups(before=7.0, spec="u")
    assert _saved(bank) == saved
    assert bank.drop_groups(before=100.0, spec="m") == 2
    assert bank.drop_groups(before=100.0, spec="m") == 0
    with pytest.raises(KeyError, match="ModelBank.drop_groups: the bank has no spec named"):
        bank.drop_groups(before=7.0, spec="nope")
    with pytest.raises(IndexError, match="spec index 9 is out of range"):
        bank.drop_groups(before=7.0, spec=9)


def test_a_bank_with_no_clock_refuses() -> None:
    bank = rp.ModelBank([rp.spec.ewridge("u", group="g", **BASE)])
    bank.fit_predict(_frame())
    with pytest.raises(ValueError, match="no spec in this bank reads a clock column"):
        bank.drop_groups(before=1.0)
    assert len(bank.groups()) == 4


def test_each_spec_is_swept_by_its_own_groups_last_clock() -> None:
    other = rp.spec.ewridge("n", group="g", clock="t", gap_cap=1e9, **BASE)
    bank = rp.ModelBank([_spec(), other])
    bank.fit_predict(_frame())
    bank.fit_predict(_frame().filter(pl.col("g") == "d").with_columns(pl.col("t") + 20.0))
    assert bank.drop_groups(before=13.0) == 6  # three groups of each spec
    assert bank.groups()["group"].to_list() == ["d", "d"]


# --- the arguments ------------------------------------------------------------------------------


def test_keys_and_before_are_one_or_the_other() -> None:
    bank = _fed(_frame())
    with pytest.raises(TypeError, match="keys and before both name the groups to drop"):
        bank.drop_groups(["a"], before=5.0)
    with pytest.raises(TypeError, match="pass before="):
        bank.drop_groups()
    with pytest.raises(rp.WrongTypeError, match="before must be a number"):
        bank.drop_groups(before=True)
    with pytest.raises(rp.WrongTypeError, match="before must be a number"):
        bank.drop_groups(before="yesterday")  # type: ignore[arg-type]
    assert len(bank.groups()) == 4


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_a_before_that_is_not_finite_is_refused_and_drops_nothing(bad: float) -> None:
    bank = _fed(_frame())
    saved = _saved(bank)
    with pytest.raises(ValueError, match="not a finite clock value"):
        bank.drop_groups(before=bad)
    assert _saved(bank) == saved


def test_a_dropped_group_starts_cold_and_the_others_are_untouched() -> None:
    first, second = _frame(), _frame().with_columns(pl.col("t") + 100.0)
    bank, control = _fed(first), _fed(first)
    assert bank.drop_groups(before=4.0) == 1
    out, expected = bank.fit_predict(second), control.fit_predict(second)
    plt.assert_frame_equal(out.filter(pl.col("g") != "a"), expected.filter(pl.col("g") != "a"))
    fresh = rp.ModelBank([_spec()]).fit_predict(second.filter(pl.col("g") == "a"))
    plt.assert_series_equal(out.filter(pl.col("g") == "a")["m"], fresh["m"])


# --- a drain, an unsigned clock -------------------------------------------------------------


def test_a_drain_before_a_sweep_keeps_each_groups_last_row() -> None:
    """A loop that drains each cycle and then sweeps: ``drain_to`` moves the
    clock the next row is measured from (``clock_last``) and is no row of a
    group, so the sweep still reads each group's last row and drops the
    groups quiet past its cut-off, as the same sweep without the drain does,
    and as it does after a save and load."""
    df = _frame()
    drained, plain = _fed(df), _fed(df)
    drained.drain_to(20.0)
    assert drained.groups()["clock_last"].to_list() == [20.0] * 4
    back = rp.ModelBank.load(io.BytesIO(_saved(drained)))
    assert drained.drop_groups(before=6.5) == 2
    assert back.drop_groups(before=6.5) == 2
    assert plain.drop_groups(before=6.5) == 2
    for bank in (drained, back):
        assert bank.groups()["group"].to_list() == ["c", "d"]


def test_a_before_outside_an_unsigned_clocks_range_drops_nothing_or_all() -> None:
    """A cut-off is compared with the clock, not written to it: one below 0 on
    an unsigned clock drops nothing, and one past its width drops every
    group, where only ``drain_to`` needs the column's range."""
    df = _frame().with_columns(t=pl.col("t").cast(pl.UInt8))
    bank = rp.ModelBank([_spec(gap_cap=1000.0)])
    bank.fit_predict(df)
    assert bank.drop_groups(before=-600) == 0
    assert bank.drop_groups(before=1000) == 4
