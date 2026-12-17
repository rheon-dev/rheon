"""``ready`` and ``age`` on ``ModelBank.last_row(at=)`` and ``ModelBank.groups(at=)``.

``ready`` at a clock is whether a row of the group at that clock would be
withheld by a gate that reads no feature, read from the weight the group
holds (hard rule 8: the row's decay comes after its read), trimmed at the
clock under a window of clock units and never decayed to it. The oracle is
the row itself: a probe of weight 0 at that clock, which ``predict`` scores
as the bank would score it, and whose ``withheld_reason`` names the gate. A
decayed model after a gap of twenty half-lives is the case that refutes the
weight decayed to ``at``; a window of clock units is the case where ``at``
moves the answer.
"""

from __future__ import annotations

import datetime as dt
import io

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp
from test_model_registry import MINIMAL
from test_withheld_reason_every_kind import _SPARSE, _forms, _frame, _spec

TIER = "essential"


def _saved(bank: rp.ModelBank) -> bytes:
    buf = io.BytesIO()
    bank.save(buf)
    return buf.getvalue()


def _stream(n: int = 50, groups: tuple[str, ...] = ("a",), seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pl.DataFrame(
        {
            "t": np.arange(n, dtype=float),
            "x": x,
            "y": 2.0 * x + 0.1 * rng.normal(size=n),
            "g": [groups[i % len(groups)] for i in range(n)],
        }
    )


def _probe_reason(bank: rp.ModelBank, group: str, at: float, last: pl.DataFrame) -> str | None:
    """The ``withheld_reason`` of a real row of ``group`` at clock ``at``, scored
    by ``predict``, which learns nothing and scores a row as one of weight 0 is
    scored."""
    row = last.filter(pl.col("g") == group).tail(1).with_columns(t=pl.lit(at))
    out = bank.predict(row)["m"].struct.unnest()
    return out["withheld_reason"][0]


def _ready(bank: rp.ModelBank, group: str, at: float | None = None) -> bool:
    """``ready`` at ``at``, by default the group's own last clock."""
    if at is None:
        at = bank.groups().filter(pl.col("group") == group)["clock_last"].item()
    got = bank.last_row(at=at).filter(pl.col("group") == group)["ready"]
    assert got.len() == 1
    from_groups = bank.groups(at=at).filter(pl.col("group") == group)["ready"]
    assert from_groups.to_list() == got.to_list()
    return bool(got.item())


# --- a decayed model after a gap -------------------------------------------------------------


def _decayed(**kw: object) -> dict:
    return rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x"],
        half_life=5.0,
        clock="t",
        group="g",
        min_weight=3.0,
        gap_cap=1e9,
        **kw,  # type: ignore[arg-type]
    )


def test_a_decayed_model_stays_ready_after_a_gap_of_twenty_half_lives() -> None:
    """The weight the next row's gate reads is the stored one, 7.7 here, whatever
    its clock: decayed to the row it would read 7.7 * 2**-20 and the group
    would read as cold where its next row is in fact predicted."""
    df = _stream()
    bank = rp.ModelBank([_decayed()])
    bank.fit_predict(df)
    last = bank.last_row()
    assert last["weight_sum"].item() > 7.0
    for at in [49.0, 50.0, 60.0, 149.0, 1e6]:
        assert _probe_reason(bank, "a", at, df) is None
        assert _ready(bank, "a", at) is True
    # The weight decayed to `at` is the definition the probe refutes.
    decayed = last["weight_sum"].item() * 2.0 ** (-(149.0 - 49.0) / 5.0)
    assert decayed < 3.0
    # And the second row after the gap does meet the decayed weight, which
    # the first one's learning decayed: ready is for the first.
    again = bank.fit_predict(
        pl.DataFrame({"t": [149.0, 150.0], "x": [0.3, 0.1], "y": [0.6, 0.2], "g": ["a", "a"]})
    )["m"].struct.unnest()
    assert again["withheld_reason"].to_list() == [None, "below_min_weight"]
    assert _ready(bank, "a", 151.0) is False


def test_a_group_below_its_floor_is_not_ready_and_the_probe_names_the_gate() -> None:
    df = _stream(n=2)  # a weight of 1.87 against a floor of 3
    bank = rp.ModelBank([_decayed()])
    bank.fit_predict(df)
    assert _probe_reason(bank, "a", 1.0, df) == "below_min_weight"
    assert _ready(bank, "a") is False
    assert _ready(bank, "a", 40.0) is False


def test_the_noise_gate_of_the_bound_form_reads_no_feature_and_is_judged() -> None:
    """Four rows clear the floor of 3 (a weight of 3.5) and not the noise gate,
    which under its default bound form reads the weight and the degrees of
    freedom behind the fit and no row: the probe is withheld by it, and the
    group is not ready."""
    df = _stream(n=4)
    bank = rp.ModelBank([_decayed()])
    bank.fit_predict(df)
    assert _probe_reason(bank, "a", 3.0, df) == "above_max_error_inflation"
    assert _ready(bank, "a") is False
    # With the gate off the same group is ready: nothing else holds it.
    off = rp.ModelBank([_decayed(max_error_inflation=float("inf"))])
    off.fit_predict(df)
    assert _probe_reason(off, "a", 3.0, df) is None
    assert _ready(off, "a") is True


def test_the_probe_of_weight_zero_through_fit_predict_agrees() -> None:
    """The oracle's two forms are one: `predict` and a row of weight 0 through
    ``fit_predict`` (on a copy of the bank, which a row of weight 0 leaves
    where it was) carry the same reason."""
    df = _stream()
    spec = _decayed(weight="w")
    bank = rp.ModelBank([spec])
    bank.fit_predict(df.with_columns(w=pl.lit(1.0)))
    copy = rp.ModelBank.load(io.BytesIO(_saved(bank)), specs=[spec])
    row = df.tail(1).with_columns(t=pl.lit(300.0), w=pl.lit(0.0))
    via_fit = copy.fit_predict(row)["m"].struct.unnest()["withheld_reason"][0]
    via_predict = bank.predict(row.drop("w"))["m"].struct.unnest()["withheld_reason"][0]
    assert via_fit == via_predict
    assert _ready(bank, "a", 300.0) is (via_fit is None)


# --- a window of clock units -----------------------------------------------------------------


def _windowed(**kw: object) -> dict:
    return rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x"],
        window_size=10.0,
        half_life=float("inf"),
        max_error_inflation=float("inf"),
        clock="t",
        group="g",
        min_weight=3.0,
        gap_cap=1e9,
        **kw,  # type: ignore[arg-type]
    )


def test_a_window_of_clock_units_is_cut_at_the_clock_it_is_read_at() -> None:
    """Rows at 0..49 with a window of 10: at 49 it holds 10 rows, and each clock
    step later one row leaves it, so the group stops being ready where it holds
    fewer than the floor of 3 -- a read at 56 holds 47, 48, 49; at 57, two."""
    df = _stream()
    bank = rp.ModelBank([_windowed()])
    bank.fit_predict(df)
    flips = {}
    for at in range(49, 70):
        probe = _probe_reason(bank, "a", float(at), df)
        assert _ready(bank, "a", float(at)) is (probe is None), (at, probe)
        flips[at] = probe
    assert flips[49] is None
    assert flips[56] is None
    assert flips[57] == "below_min_weight"
    assert all(v is not None for at, v in flips.items() if at >= 57)
    # Read at its own last clock, which is where `at` is left out.
    assert _ready(bank, "a") is True


def test_a_window_emptied_by_a_halt_is_not_ready() -> None:
    df = _stream()
    bank = rp.ModelBank([_windowed()])
    bank.fit_predict(df)
    assert _probe_reason(bank, "a", 1e6, df) is not None
    assert _ready(bank, "a", 1e6) is False


# --- every kind, against the probe -----------------------------------------------------------

#: The reasons whose gate reads the row's own feature values, which a read with no
#: row cannot judge: a row only they withhold is ready here.
_READS_THE_ROW = {"feature_negative", "outside_link_range"}


def _clocked_forms(name: str) -> list[tuple[str, object]]:
    """The kind on a clock column, decayed on it (with a weight column where
    it takes one), and under a window of clock units where it takes one:
    ``at`` is a clock, so a spec with no clock column has none."""
    out: list[tuple[str, object]] = []
    for more in ({"weight": "w"}, {}):
        try:
            out.append(("clock column", _spec(name, clock="t", gap_cap=1e9, **more)))
            break
        except (TypeError, ValueError):
            continue
    return out + [f for f in _forms(name) if f[0] == "clock window"]


def _reasons(out: pl.DataFrame) -> list[str | None]:
    return [out[c][0] for c in out.columns if c.startswith("withheld_reason")]


@pytest.mark.parametrize("name", sorted(set(MINIMAL) - _SPARSE))
def test_ready_is_the_probe_of_weight_zero_for_every_kind(name: str) -> None:
    """``ready`` equals "the probe row at ``at`` is withheld by no reason that
    reads its features", at the group's own clock, a little past it, a clock
    step on and far beyond any window, under a clock column with and without
    a window of clock units. A spec with no clock column has no ``at``."""
    df = _frame(name)
    forms = _clocked_forms(name)
    assert forms, f"{name}: no form on a clock column"
    for label, spec in forms:
        bank = rp.ModelBank([spec])
        bank.fit_predict(df)
        last_t = float(df["t"][-1])
        assert "ready" not in bank.last_row().columns
        for at in (last_t, last_t + 0.5, last_t + 3.0, last_t + 1000.0):
            probe = df.tail(1).with_columns(t=pl.lit(at))
            out = bank.predict(probe)["m"].struct.unnest()
            reasons = _reasons(out)
            expect = all(r is None or r in _READS_THE_ROW for r in reasons)
            got = bank.last_row(at=at)["ready"].item()
            assert got is expect, f"{name}, {label}, at={at}: ready {got}, probe says {reasons}"
            assert bank.groups(at=at)["ready"].item() is expect


def test_reading_leaves_the_state_where_it_was() -> None:
    df = _stream(groups=("a", "b", "c"))
    bank = rp.ModelBank([_windowed()])
    bank.fit_predict(df)
    before = _saved(bank)
    for at in [None, 49.0, 80.0, 1e6, -5.0]:
        bank.last_row(at=at)
        bank.groups(at=at)
    assert _saved(bank) == before


# --- age -------------------------------------------------------------------------------------


def _bank(frame: pl.DataFrame, **kw: object) -> rp.ModelBank:
    spec = rp.spec.ewridge(
        "m",
        **{
            "targets": ["y"],
            "features": ["x"],
            "half_life": 5.0,
            "clock": "t",
            "group": "g",
            "gap_cap": 1e9,
            **kw,
        },  # type: ignore[arg-type]
    )
    bank = rp.ModelBank([spec])
    bank.fit_predict(frame)
    return bank


def test_age_is_the_clock_read_at_less_the_last_clock_and_zero_by_default() -> None:
    df = _stream(groups=("a", "b"))  # a last at 48, b at 49
    bank = _bank(df)
    # Without `at` neither column is there: the frames of 2.1.0.
    assert bank.groups().columns == ["spec", "group", "rows_fed", "clock_last"]
    assert "ready" not in bank.last_row().columns and "age" not in bank.last_row().columns
    got = bank.groups(at=60.0)
    assert got["clock_last"].to_list() == [48.0, 49.0]
    assert got["age"].to_list() == [12.0, 11.0]
    assert bank.last_row(at=60.0)["age"].to_list() == [12.0, 11.0]
    # Before a group's last clock the age is negative, and ready reads as at its own clock.
    early = bank.groups(at=40.0)
    assert early["age"].to_list() == [-8.0, -9.0]
    assert early["ready"].to_list() == [_ready(bank, "a"), _ready(bank, "b")]
    # An integer is a number on a number clock.
    assert bank.groups(at=60)["age"].to_list() == [12.0, 11.0]


def test_age_of_an_integer_clock_is_an_int64_that_does_not_wrap() -> None:
    df = _stream().with_columns(t=pl.col("t").cast(pl.UInt8))
    bank = _bank(df, gap_cap=1000.0)
    got = bank.groups(at=60)
    assert got["clock_last"].dtype == pl.UInt8
    assert got["age"].dtype == pl.Int64
    assert got["age"].to_list() == [11]
    assert bank.groups(at=3)["age"].to_list() == [-46]  # an unsigned subtraction would wrap
    with pytest.raises(rp.WrongTypeError, match="integer clock"):
        bank.groups(at=60.5)


_ORIGIN = dt.datetime(2024, 1, 2, 9, 0, 0)


@pytest.mark.parametrize(
    ("dtype", "tz", "unit"),
    [
        (pl.Datetime("us"), None, "us"),
        (pl.Datetime("ms"), None, "ms"),
        (pl.Datetime("ns"), None, "ns"),
        (pl.Datetime("us", "UTC"), "UTC", "us"),
        (pl.Datetime("us", "America/New_York"), "America/New_York", "us"),
    ],
)
def test_age_of_a_datetime_clock_is_a_duration_in_the_columns_unit(
    dtype: pl.DataType, tz: str | None, unit: str
) -> None:
    stamp = pl.lit(_ORIGIN).cast(pl.Datetime("us")) + pl.duration(
        seconds=pl.col("t").cast(pl.Int64)
    )
    stamp = stamp.dt.replace_time_zone(tz) if tz else stamp
    df = _stream().with_columns(t=stamp.cast(dtype))
    bank = _bank(df, gap_cap="1h", half_life="10s")
    last = df["t"][-1]
    at = last + dt.timedelta(seconds=90)
    got = bank.groups(at=at)
    assert got["age"].dtype == pl.Duration(unit)
    assert got["age"].to_list() == [dt.timedelta(seconds=90)]
    assert bank.last_row(at=at)["age"].to_list() == [dt.timedelta(seconds=90)]
    assert bank.groups(at=last)["age"].to_list() == [dt.timedelta(0)]
    assert bank.groups(at=last - dt.timedelta(seconds=1))["age"].to_list() == [
        dt.timedelta(seconds=-1)
    ]


def test_age_of_a_date_clock_and_a_duration_clock() -> None:
    day = dt.date(2024, 1, 2)
    dates = _stream().with_columns(
        t=pl.lit(day).cast(pl.Date) + pl.duration(days=pl.col("t").cast(pl.Int64))
    )
    bank = _bank(dates, gap_cap="400d", half_life="5d")
    got = bank.groups(at=dates["t"][-1] + dt.timedelta(days=3))
    assert got["age"].dtype == pl.Duration("us")  # as Polars takes a difference of two dates
    assert got["age"].to_list() == [dt.timedelta(days=3)]
    spans = _stream().with_columns(t=pl.col("t").cast(pl.Duration("ms")))
    bank = _bank(spans, gap_cap="1h", half_life="5s")
    got = bank.groups(at=dt.timedelta(milliseconds=49 + 250))
    assert got["age"].dtype == pl.Duration("ms")
    assert got["age"].to_list() == [dt.timedelta(milliseconds=250)]


def test_a_spec_with_no_clock_has_no_age_and_a_group_with_no_clock_has_none() -> None:
    df = _stream(groups=("a", "b"))
    clocked = rp.spec.ewridge(
        "m", targets=["y"], features=["x"], half_life=5.0, clock="t", group="g", gap_cap=1e9
    )
    unclocked = rp.spec.ewridge("u", targets=["y"], features=["x"], half_life=5.0, group="g")
    bank = rp.ModelBank([clocked, unclocked])
    bank.fit_predict(df)
    got = bank.groups(at=60.0)
    assert got["spec"].to_list() == ["m", "m", "u", "u"]
    assert got["age"].to_list() == [12.0, 11.0, None, None]
    last = bank.last_row(at=60.0)
    assert last["age"].to_list() == [12.0, 11.0, None, None]
    assert last["ready"].dtype == pl.Boolean
    # A group whose only rows weighed 0 has state and no last clock.
    zero = rp.ModelBank(
        [
            rp.spec.ewridge(
                "m",
                targets=["y"],
                features=["x"],
                half_life=5.0,
                clock="t",
                weight="w",
                gap_cap=1e9,
            )  # fmt: skip
        ]
    )
    zero.fit_predict(_stream(n=3).with_columns(w=pl.lit(0.0)))
    got = zero.groups(at=10.0)
    assert got["clock_last"].to_list() == [None]
    assert got["age"].to_list() == [None]
    assert zero.last_row(at=10.0)["age"].to_list() == [None]


# --- refusals --------------------------------------------------------------------------------


def test_at_of_the_wrong_type_or_kind_is_refused_and_changes_nothing() -> None:
    bank = _bank(_stream())
    saved = _saved(bank)
    with pytest.raises(rp.WrongTypeError, match="at must be a number"):
        bank.groups(at="soon")  # type: ignore[arg-type]
    with pytest.raises(rp.WrongTypeError, match="at must be a number"):
        bank.last_row(at=True)
    with pytest.raises(rp.WrongTypeError, match="is numeric, but at received a temporal clock"):
        bank.groups(at=dt.datetime(2024, 1, 1))
    with pytest.raises(rp.WrongTypeError, match="is numeric, but at received a temporal clock"):
        bank.last_row(at=dt.date(2024, 1, 1))
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="not a finite clock value"):
            bank.groups(at=bad)
        with pytest.raises(ValueError, match="not a finite clock value"):
            bank.last_row(at=bad)
    assert _saved(bank) == saved


def test_a_zoned_clock_takes_an_aware_at_and_a_naive_clock_a_naive_one() -> None:
    stamp = pl.lit(_ORIGIN).cast(pl.Datetime("us")) + pl.duration(
        seconds=pl.col("t").cast(pl.Int64)
    )
    zoned = _bank(
        _stream().with_columns(t=stamp.dt.replace_time_zone("UTC")), gap_cap="1h", half_life="10s"
    )
    with pytest.raises(rp.WrongTypeError, match="naive datetime"):
        zoned.groups(at=_ORIGIN)
    naive = _bank(_stream().with_columns(t=stamp), gap_cap="1h", half_life="10s")
    with pytest.raises(rp.WrongTypeError, match="timezone-aware"):
        naive.last_row(at=_ORIGIN.replace(tzinfo=dt.UTC))


def test_at_where_no_spec_reads_a_clock_is_refused() -> None:
    bank = rp.ModelBank(
        [rp.spec.ewridge("u", targets=["y"], features=["x"], half_life=5.0, group="g")]
    )
    bank.fit_predict(_stream())
    with pytest.raises(ValueError, match="no spec being read has a clock column"):
        bank.groups(at=3.0)
    with pytest.raises(ValueError, match="no spec read has a clock column"):
        bank.last_row(at=3.0)
    assert "ready" not in bank.groups().columns and "ready" not in bank.last_row().columns


def test_specs_with_clocks_of_two_types_are_read_one_at_a_time() -> None:
    df = _stream().with_columns(
        s=pl.lit(_ORIGIN).cast(pl.Datetime("us")) + pl.duration(seconds=pl.col("t").cast(pl.Int64))
    )
    base = dict(targets=["y"], features=["x"], half_life="10s", group="g", gap_cap="1h")
    bank = rp.ModelBank(
        [
            rp.spec.ewridge("m", clock="s", **base),  # type: ignore[arg-type]
            rp.spec.ewridge("n", clock="t", **{**base, "half_life": 5.0, "gap_cap": 1e9}),  # type: ignore[arg-type]
        ]
    )
    bank.fit_predict(df)
    # One `at` is of one clock's type: the other spec's refuses it, naming
    # itself.
    with pytest.raises(TypeError, match='spec "m": clock column "s" is temporal'):
        bank.last_row(at=3.0)
    # Without `at` there is no `age`, and the specs stack as in 2.1.0.
    assert bank.last_row().height == 2
    assert "age" not in bank.last_row().columns
    with pytest.raises(ValueError, match="one clock column of the result holds one type"):
        bank.groups()
    at = _ORIGIN + dt.timedelta(seconds=60)
    assert bank.last_row("m", at=at)["age"].dtype == pl.Duration("us")
    assert bank.last_row("n", at=60.0)["age"].dtype == pl.Float64


# --- a drain, an unsigned clock, a fit with nothing learned ----------------------------------


def test_a_drain_moves_no_groups_age() -> None:
    """``drain_to`` moves the clock the next row is measured from, and is no
    row of a group: ``age`` reads from the group's last row, so a drain each
    cycle does not make a group that has gone quiet read as fresh. A saved
    and loaded bank reads the same."""
    df = _stream(groups=("a", "b"))  # a last at 48, b at 49
    bank = _bank(df)
    bank.drain_to(100.0)
    got = bank.groups(at=120.0)
    assert got["clock_last"].to_list() == [100.0, 100.0]
    assert got["age"].to_list() == [72.0, 71.0]
    back = rp.ModelBank.load(io.BytesIO(_saved(bank)))
    assert back.groups(at=120.0)["age"].to_list() == [72.0, 71.0]
    # A row after the drain is the group's last again.
    bank.fit_predict(df.filter(pl.col("g") == "a").tail(1).with_columns(t=pl.lit(110.0)))
    assert bank.groups(at=120.0)["age"].to_list() == [10.0, 71.0]


def test_at_outside_an_unsigned_clocks_range_is_read_not_refused() -> None:
    """``at`` is compared with the clock, not written to it: one below 0 on an
    unsigned clock, or past its width, reads an age, where only ``drain_to``,
    which moves the clock there, needs the column's range."""
    df = _stream().with_columns(t=pl.col("t").cast(pl.UInt8))
    bank = _bank(df, gap_cap=1000.0)
    assert bank.groups(at=-5)["age"].to_list() == [-54]
    assert bank.groups(at=1000)["age"].to_list() == [951]
    with pytest.raises(ValueError, match="UInt8"):
        bank.drain_to(1000)


def test_ready_where_the_noise_gate_reads_the_row_and_nothing_is_learned() -> None:
    """A group with no learned row is not ready, whatever gate reads the
    row's own features: under the in-sample noise gate and no floor, the
    probe of a group whose every row so far weighed 0 is withheld, and
    ``ready`` says so."""
    df = _stream(n=5).with_columns(w=pl.lit(0.0))
    spec = rp.spec.ewridge(
        "m",
        targets=["y"],
        features=["x"],
        half_life=5.0,
        clock="t",
        group="g",
        gap_cap=1e9,
        weight="w",
        min_weight=0.0,
        error_inflation_form="in_sample",
    )
    bank = rp.ModelBank([spec])
    out = bank.fit_predict(df)["m"].struct.unnest()
    assert out["withheld_reason"].null_count() == 0
    assert _ready(bank, "a", 10.0) is False
