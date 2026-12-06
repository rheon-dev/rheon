"""``rp.eval``'s group keys and output names: a key is the column's own value,
to the nanosecond and in its own dtype, and a key named like a column the
scores make is refused (review 2026-12-05, IMP-16)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

_T0 = 1_700_000_000_000_000_001


def _frame(n: int = 400) -> pl.DataFrame:
    rng = np.random.default_rng(16)
    ra = 0.9 * rng.standard_normal(n)
    rb = 1.1 * rng.standard_normal(n)
    p = rng.uniform(0.05, 0.95, n)
    return pl.DataFrame(
        {
            # Two keys one nanosecond apart, which a Python datetime (to the
            # microsecond) reads as one.
            "g": pl.Series([_T0, _T0 + 1] * (n // 2)).cast(pl.Datetime("ns")),
            "a": pl.DataFrame({"resid_y": ra}).to_struct("a"),
            "b": pl.DataFrame({"resid_y": rb}).to_struct("b"),
            "p": p,
            "lab": (rng.uniform(size=n) < p).astype(np.int64),
            "y": rng.standard_normal(n),
            "lo": -1.5 + 0.1 * rng.standard_normal(n),
            "hi": 1.5 + 0.1 * rng.standard_normal(n),
        }
    )


def _keys(out: pl.DataFrame) -> pl.Series:
    return out["g"].unique().sort()


@pytest.mark.parametrize("lazy", [False, True])
def test_nanosecond_keys_one_apart_are_two_groups(lazy):
    """Each scorer that keys its groups row by row in Python read a
    ``Datetime("ns")`` key as a microsecond ``datetime``: two keys 1 ns apart
    were one group of 400 rows in ``giacomini_white``, as one state in
    ``mean_seqtest`` and ``classification_metrics``. Each now keys on the
    column's own value, and a summary's key column is the frame's, dtype and
    nanoseconds."""
    df = _frame()
    src = df.lazy() if lazy else df
    want = df["g"].unique().sort()

    gw = rp.eval.giacomini_white(src, a="a", b="b", group="g", min_samples=5)
    assert gw["n"].to_list() == [199, 199], gw
    assert _keys(gw).equals(want), gw["g"]

    def collect(x: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
        return x.collect() if isinstance(x, pl.LazyFrame) else x

    # Per row: each group's rows alone, so each key's statistic is the one
    # the key's own rows give.
    per_row = collect(
        rp.eval.giacomini_white(src, a="a", b="b", group="g", half_life=50.0, min_samples=5)
    )
    phys = df["g"].to_physical()
    for p in want.to_physical():
        alone = rp.eval.giacomini_white(
            df.filter(phys == p), a="a", b="b", half_life=50.0, min_samples=5
        )
        got = per_row.filter(per_row["g"].to_physical() == p)["giacomini_white"]
        assert got.equals(alone["giacomini_white"]), p

    seq = collect(rp.eval.mean_seqtest(src, a="a", b="b", bound=100.0, group="g", min_samples=1))
    n_last = seq.group_by("g").agg(pl.col("mean_seqtest").struct.field("n_y").max())
    assert sorted(n_last["n_y"].to_list()) == [200, 200], n_last

    cm = rp.eval.classification_metrics(src, pred="p", target="lab", group="g", min_samples=5)
    assert cm["n"].to_list() == [200, 200], cm
    assert _keys(cm).equals(want), cm["g"]
    rb = rp.eval.reliability_bins(src, pred="p", target="lab", group="g", bins=4)
    assert _keys(rb).equals(want), rb["g"]
    assert rb.group_by("g").agg(pl.col("n").sum())["n"].to_list() == [200, 200]

    # Grouped in Polars, but its keys written from Python values: two rows,
    # each key read to the microsecond.
    iv = df.with_columns(
        pl.struct(
            pl.lit(0.0).alias("pred_y"), pl.col("lo").alias("lo_y"), pl.col("hi").alias("hi_y")
        ).alias("c")
    )
    im = rp.eval.interval_metrics(iv, "c", group="g", min_samples=5, coverage=0.9)
    assert _keys(im).equals(want), im["g"]


@pytest.mark.parametrize(
    ("fn", "kw", "names"),
    [
        ("diebold_mariano", {"a": "a", "b": "b"}, ("target", "n", "mean", "dm", "p_value")),
        ("clark_west", {"big": "a", "small": "b"}, ("target", "n", "mean", "cw", "p_value")),
        ("giacomini_white", {"a": "a", "b": "b"}, ("target", "n", "df", "gw", "p_value")),
    ],
)
def test_a_key_named_like_a_column_of_the_result_is_refused(fn, kw, names):
    """A group column named ``p_value`` was overwritten by the p-values, its
    keys lost; one named ``n`` or ``dm`` raised Polars' ``DuplicateError``.
    Each name of the result is refused, saying which, and the summary of a key
    named otherwise is unchanged."""
    df = _frame().with_columns(pl.col("g").dt.nanosecond().alias("k"))
    f = getattr(rp.eval, fn)
    base = f(df, group="k", min_samples=5, **kw)
    for name in names:
        with pytest.raises(ValueError, match=f"group column {name!r} is named like a column"):
            f(df.rename({"k": name}), group=name, min_samples=5, **kw)
    # A key named like a column of the summary is fine where the result is the
    # frame with one record column added.
    for name in names:
        f(df.rename({"k": name}), group=name, half_life=50.0, min_samples=5, **kw)
    assert base.height == 2
