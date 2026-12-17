"""`group_close=["flag"]` with `group_close_on` (PLAN 709) on every surface.

A row of weight above 0 its Boolean flag column holds true at is learned,
then its group closes. The oracle is `drop_groups` called just after each
flagged row, on a bank without the rule: the outputs agree to the bit, on
the bank, the lazy plan and the command line, at any chunking.
`skip_learned` needs `"idle"` beside the flag.
"""

import numpy as np
import polars as pl
import pytest

from conftest import run_online
from rheon import polars as rp

TIER = "essential"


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


def flag_spec(**kw):
    return spec(group_close=["flag"], group_close_on="f", **kw)


def stream(n=400, groups=5, seed=3):
    """Rows in clock order across groups, rows of weight 0, and a flag now
    and then, null now and then, on rows of weight 0 too."""
    rng = np.random.default_rng(seed)
    steps = rng.choice([0.0, 1.0, 1.0, 1.0, 7.0], size=n)
    u = rng.random(size=n)
    return pl.DataFrame(
        {
            "t": np.cumsum(steps),
            "g": [f"g{k}" for k in rng.integers(0, groups, size=n)],
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "y": rng.normal(size=n),
            "w": np.where(rng.random(size=n) < 0.1, 0.0, 1.0),
            "f": [None if v < 0.02 else bool(v > 0.94) for v in u],
        }
    )


def flagged_rows(df):
    """The rule: `(row, group)` of each flag on a row of weight above 0, and
    the count of flags on rows of weight 0."""
    out, ignored = [], 0
    for r, (g, w, f) in enumerate(df.select("g", "w", "f").iter_rows()):
        if f:
            if w == 0.0:
                ignored += 1
            else:
                out.append((r, g))
    return out, ignored


def oracle(df):
    bank = rp.ModelBank([spec()])
    outs, at = [], 0
    for r, g in flagged_rows(df)[0]:
        outs.append(bank.fit_predict(df[at : r + 1]))
        at = r + 1
        bank.drop_groups([g])
    outs.append(bank.fit_predict(df[at:]))
    return pl.concat(outs)


def test_a_flag_close_is_drop_groups_just_after_the_flagged_row():
    df = stream()
    closes, ignored = flagged_rows(df)
    assert len(closes) > 5 and ignored > 0
    bank = rp.ModelBank([flag_spec()])
    assert bank.fit_predict(df).equals(oracle(df))
    assert bank.closed_groups().height == len(closes)
    summary = bank.summary("m")
    assert (summary["groups_closed_flag"] == len(closes)).all()
    assert (summary["close_flags_ignored"] == ignored).all()
    assert summary["groups_closed_idle"].is_null().all()


@pytest.mark.parametrize("chunk", [1, 3, 50])
def test_the_lazy_plan_closes_as_the_bank_does(tmp_path, chunk):
    df = stream()
    bank = rp.ModelBank([flag_spec()])
    want = bank.fit_predict(df)
    side = tmp_path / "closed.parquet"
    df.write_parquet(tmp_path / "in.parquet")
    got = (
        pl.scan_parquet(tmp_path / "in.parquet")
        .rheon.fit_predict([flag_spec()], closed_groups=side, chunk_size=chunk)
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
        [flag_spec()],
        input=tmp_path / "in.parquet",
        output=tmp_path / "out.parquet",
        chunk_size=7,
        args=["--closed-groups", str(tmp_path / "closed.parquet")],
    )
    bank = rp.ModelBank([flag_spec()])
    want = bank.fit_predict(df)
    assert pl.read_parquet(tmp_path / "out.parquet").equals(want)
    assert pl.read_parquet(tmp_path / "closed.parquet").equals(bank.closed_groups())


def test_a_resume_beside_idle_skips_a_flagged_groups_rows(tmp_path):
    """Saved just after a group's flagged row at the newest clock: the row
    was learned, and its group is gone from the bank, yet `skip_learned`
    drops it, and the resumed run is the run that never stopped."""
    df = pl.DataFrame(
        {
            "t": [0.0, 1.0, 2.0, 2.0, 3.0],
            "g": ["a", "b", "a", "b", "a"],
            "x0": [0.1, 0.2, 0.3, 0.4, 0.5],
            "x1": [0.3, 0.2, 0.1, 0.0, 0.1],
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "w": [1.0] * 5,
            "f": [False, False, True, False, False],
        }
    )
    both = spec(group_close=["idle", "flag"], group_idle=100.0, group_close_on="f")
    whole = rp.ModelBank([both]).fit_predict(df)
    first = rp.ModelBank([both])
    first.fit_predict(df[:4])
    first.save(tmp_path / "b.state")
    bank = rp.ModelBank.load(tmp_path / "b.state")
    rest = bank.skip_learned(df)
    assert rest.equals(df[4:])
    assert bank.skip_learned(df.lazy()).collect().equals(df[4:])
    assert bank.fit_predict(rest).equals(whole[4:])


def test_skip_learned_is_refused_under_a_flag_without_idle():
    bank = rp.ModelBank([flag_spec()])
    bank.fit_predict(stream(n=20))
    with pytest.raises(ValueError, match='"flag"\\] without "idle"'):
        bank.skip_learned(stream(n=20))


def test_a_flag_column_that_is_not_a_boolean_is_refused():
    df = stream(n=20).with_columns(pl.col("f").cast(pl.Int8))
    with pytest.raises(Exception, match="group_close_on.*Boolean"):
        rp.ModelBank([flag_spec()]).fit_predict(df)


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        ({"group_close": ["flag"]}, "group_close_on"),
        ({"group_close_on": "f"}, "group_close_on"),
        ({"group_close": ["monotone", "flag"], "group_close_on": "f"}, "monotone"),
        ({"group_close": ["flag"], "group_close_on": "f", "embargo": 1.0}, "embargo"),
    ],
)
def test_group_close_on_is_refused_where_it_cannot_hold(kw, says):
    with pytest.raises(ValueError, match=says):
        spec(**kw)


def test_a_clock_that_restarts_after_its_flag_is_taken_at_any_chunking():
    """A flag closes its group after its row, so the group's next row starts
    a fresh stream with a clock of its own: an episode's clock that restarts
    lower after the flag at its end is no step back, in one chunk as when
    cut between the two rows."""
    df = pl.DataFrame(
        {
            "t": [1.0, 5.0, 3.0, 4.0],
            "g": ["G"] * 4,
            "x0": [0.1, 0.2, 0.3, 0.4],
            "x1": [0.5, 0.6, 0.7, 0.8],
            "y": [1.0, 2.0, 3.0, 4.0],
            "w": 1.0,
            "f": [False, True, False, False],
        }
    )
    whole = rp.ModelBank([flag_spec()]).fit_predict(df)
    for cut in (1, 2, 3):
        bank = rp.ModelBank([flag_spec()])
        parts = pl.concat([bank.fit_predict(df[:cut]), bank.fit_predict(df[cut:])])
        assert parts.equals(whole), cut
    # Without the flag the same rows step back, in one chunk or cut.
    plain = df.with_columns(f=pl.lit(False))
    with pytest.raises(Exception, match="step"):
        rp.ModelBank([flag_spec()]).fit_predict(plain)
