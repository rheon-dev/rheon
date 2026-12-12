"""``max_total_bytes``: what one bank, or one stream operator's run, may hold in all.

A group's own state is held to its spec's ``max_state_bytes``, but the count
of groups is the data's: a key of order ids or of days makes a group a row
or a day. So each surface whose groups the data numbers carries a total --
the bank, ``lf.rheon.fit_predict``, ``rp.stream.merge``,
``rp.stream.refresh_time`` and ``df.rheon.with_windows`` -- which, left at
its default of 1 GiB, is said in a warning and not refused (each of these
surfaces held its groups with no bound in rheon 2.0.0), and which, set, refuses
the input that would take the groups past it, naming the group.
"""

from __future__ import annotations

import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

_REFUSAL = (pl.exceptions.ComputeError, ValueError)


def _groups(n: int) -> pl.DataFrame:
    """One row a group, ``n`` groups."""
    return pl.DataFrame(
        {
            "g": [f"k{i}" for i in range(n)],
            "x": [float(i) for i in range(n)],
            "y": [2.0 * i for i in range(n)],
        }
    )


def _spec() -> dict:
    return rp.spec.ewridge("r", targets=["y"], features=["x"], half_life=50.0, group="g")


def test_lf_fit_predict_takes_max_total_bytes() -> None:
    """The query form refuses where the bank would, and runs under no bound."""
    probe = rp.ModelBank([_spec()])
    probe.fit_predict(_groups(10))
    ten = probe.total_bytes()
    lf = _groups(40).lazy()
    with pytest.raises(_REFUSAL, match="max_total_bytes"):
        lf.rheon.fit_predict([_spec()], max_total_bytes=ten * 1.5, chunk_size=10).collect()
    out = lf.rheon.fit_predict([_spec()], max_total_bytes=float("inf"), chunk_size=10).collect()
    assert out.height == 40
    with pytest.raises(_REFUSAL, match="max_total_bytes"):
        _groups(40).rheon.fit_predict([_spec()], max_total_bytes=ten * 1.5, chunk_size=10)
    with pytest.raises(_REFUSAL, match="max_total_bytes"):
        rp.fit_predict(lf, [_spec()], max_total_bytes=ten * 1.5, chunk_size=10).collect()


def _ticks(days: int) -> pl.DataFrame:
    """Two series ticking in a group a day, one stale row a day."""
    rows = []
    for d in range(days):
        for s, c in (("a", 1.0), ("b", 1.5), ("a", 0.5), ("a", 2.0), ("b", 2.5)):
            rows.append({"series": s, "t": c, "v": float(d), "day": d})
    return pl.DataFrame(rows)


def test_refresh_time_monotone_close_holds_one_day_and_says_the_skips() -> None:
    """A key that only grows holds one group under a monotone close, the
    points are those of the run without it, and the warning reads the
    state's total of stale rows, closed days included."""
    df = _ticks(30)
    kw = dict(series="series", names=["a", "b"], clock="t", value="v", group="day")
    with pytest.warns(rp.ReadinessWarning) as caught:
        closed = rp.stream.refresh_time(df, **kw, on_step_back="skip", group_close="monotone")
    with pytest.warns(rp.ReadinessWarning):
        open_ = rp.stream.refresh_time(df, **kw, on_step_back="skip")
    assert closed.equals(open_)
    said = [str(w.message) for w in caught]
    assert any("across 30 groups" in m and "30 in all in the state" in m for m in said), said
    # A tiny cap refuses the second day without the close, and holds with it.
    with pytest.raises(_REFUSAL, match="max_total_bytes"):
        rp.stream.refresh_time(df, **kw, on_step_back="skip", max_total_bytes=300)
    with pytest.warns(rp.ReadinessWarning):
        rp.stream.refresh_time(
            df, **kw, on_step_back="skip", group_close="monotone", max_total_bytes=300
        )
    with pytest.raises(ValueError, match="no group is given"):
        rp.stream.refresh_time(
            df, series="series", names=["a", "b"], clock="t", value="v", group_close="monotone"
        )


def test_refresh_time_load_refuses_a_close_the_state_was_not_saved_with(tmp_path) -> None:
    """The state does not record the close, so it is read off the state: one
    saved under ``group_close="monotone"`` keeps the greatest key, and one
    saved without it holds every day's group. Each loads under its own close
    and is refused under the other, where it loaded and then never closed a
    group again."""
    df = _ticks(5)
    kw = dict(series="series", names=["a", "b"], clock="t", value="v", group="day")
    kw |= dict(on_step_back="skip")
    closed, open_ = tmp_path / "closed.state", tmp_path / "open.state"
    with pytest.warns(rp.ReadinessWarning):
        rp.stream.refresh_time(df, **kw, group_close="monotone", save_state=closed)
    with pytest.warns(rp.ReadinessWarning):
        rp.stream.refresh_time(df, **kw, save_state=open_)
    more = _ticks(7).filter(pl.col("day") >= 5)
    with pytest.raises(ValueError, match='saved with group_close="monotone"'):
        rp.stream.refresh_time(more, **kw, load_state=closed)
    with pytest.raises(ValueError, match="holds 5 groups"):
        rp.stream.refresh_time(more, **kw, group_close="monotone", load_state=open_)
    with pytest.warns(rp.ReadinessWarning):
        rp.stream.refresh_time(more, **kw, group_close="monotone", load_state=closed)
        rp.stream.refresh_time(more, **kw, load_state=open_)


def test_merge_takes_max_total_bytes() -> None:
    """A cap set refuses the stream that opens groups past it, naming one."""
    left = pl.DataFrame({"t": [float(i) for i in range(20)], "g": [f"k{i}" for i in range(20)]})
    right = pl.DataFrame({"t": [i + 0.5 for i in range(20)], "g": [f"k{i}" for i in range(20)]})
    with pytest.raises(_REFUSAL, match=r"group \"k\d+\".*past max_total_bytes"):
        rp.stream.merge(left, right, clock="t", group="g", max_total_bytes=1000)
    out = rp.stream.merge(left, right, clock="t", group="g", max_total_bytes=float("inf"))
    assert out.height == 40


def test_with_windows_takes_max_total_bytes() -> None:
    """A cap set refuses the chunk that opens groups past it, before any of
    its rows is learned; at the default a small run says nothing."""
    df = pl.DataFrame(
        {
            "t": [float(i) for i in range(40)],
            "x": [float(i) for i in range(40)],
            "g": [f"k{i}" for i in range(40)],
        }
    )
    m = rp.ops.ewm_mean("x", half_life=1.0).alias("m")
    with pytest.raises(_REFUSAL, match="opens .* new groups.*max_total_bytes"):
        rp.stream.with_windows(df, m, clock="t", gap_cap=10.0, group="g", max_total_bytes=2000)
    out = rp.stream.with_windows(
        df, m, clock="t", gap_cap=10.0, group="g", max_total_bytes=float("inf")
    )
    assert out.height == 40


def test_a_copy_keeps_max_total_bytes() -> None:
    """Pickle and ``copy.deepcopy`` carry the bank's bound beside its state,
    as they carry ``threads``: a copy that lost it ran at the default, which
    only warns, and took the groups the original refuses."""
    import copy
    import pickle

    bank = rp.ModelBank([_spec()], max_total_bytes=1.0)
    with pytest.raises(_REFUSAL, match="max_total_bytes"):
        bank.fit_predict(_groups(3))
    for twin in (copy.deepcopy(bank), pickle.loads(pickle.dumps(bank))):
        with pytest.raises(_REFUSAL, match="max_total_bytes"):
            twin.fit_predict(_groups(3))
    free = rp.ModelBank([_spec()], max_total_bytes=float("inf"))
    for twin in (copy.deepcopy(free), pickle.loads(pickle.dumps(free))):
        assert twin.fit_predict(_groups(3)).height == 3


_GIB = 1 << 30


def _capped(cap: int) -> dict:
    return rp.spec.ewridge(
        "r",
        targets=["y"],
        features=["x"],
        half_life=50.0,
        group="g",
        emit_robust_se=True,
        max_state_bytes=cap,
    )


def test_a_groups_cap_is_bounded_by_the_total_alone() -> None:
    """A group's ``max_state_bytes`` has no ceiling of its own: one group
    cannot hold more than every group together, so the run's
    ``max_total_bytes`` bounds it -- 1 GiB where none is set, none under
    ``inf`` -- and a caller who raises the total raises it. Each side of
    each bound, on the bank, its load, and the query."""
    rp.ModelBank([_capped((64 << 20) + 1)]).fit_predict(_groups(3))
    rp.ModelBank([_capped(_GIB)])
    with pytest.raises(ValueError, match=r"above max_total_bytes of 1073741824 \(1 GiB\)"):
        rp.ModelBank([_capped(_GIB + 1)])
    rp.ModelBank([_capped(_GIB + 1)], max_total_bytes=_GIB + 1)
    with pytest.raises(ValueError, match="Raise max_total_bytes to at least 1073741825"):
        rp.ModelBank([_capped(_GIB + 1)], max_total_bytes=_GIB)
    bank = rp.ModelBank([_capped(_GIB + 1)], max_total_bytes=float("inf"))
    assert bank.fit_predict(_groups(3)).height == 3
    saved = bank.save_bytes()
    with pytest.raises(ValueError, match="Raise max_total_bytes"):
        rp.ModelBank.load_bytes(saved)
    rp.ModelBank.load_bytes(saved, max_total_bytes=float("inf"))
    lf = _groups(3).lazy()
    with pytest.raises(_REFUSAL, match="Raise max_total_bytes"):
        lf.rheon.fit_predict([_capped(_GIB + 1)]).collect()
    out = lf.rheon.fit_predict([_capped(_GIB + 1)], max_total_bytes=float("inf")).collect()
    assert out.height == 3


def test_an_operators_cap_is_bounded_by_the_runs_total() -> None:
    """``with_windows``' operators take a ``max_state_bytes`` past 64 MiB, and
    past the run's total only where ``max_total_bytes`` holds it."""
    df = pl.DataFrame({"t": [0.0, 1.0, 2.0], "x": [1.0, 2.0, 3.0]})

    def run(cap: int, total: float | None) -> pl.DataFrame:
        op = rp.ops.rolling_max("x", window_size=2.0, max_state_bytes=cap)
        return rp.stream.with_windows(
            df.lazy(), m=op, clock="t", gap_cap=10.0, max_total_bytes=total
        ).collect()

    assert run((64 << 20) + 1, None).height == 3
    with pytest.raises(_REFUSAL, match="Raise max_total_bytes"):
        run(_GIB + 1, None)
    assert run(_GIB + 1, float("inf")).height == 3
