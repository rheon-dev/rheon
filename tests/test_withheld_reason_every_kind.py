"""Every row whose values are all null says why, for every kind.

A model writes a null for a cause of its own -- a warm-up, a start that
waits on rows that identify or settle it, a read beyond what its rows
identify -- and names it in its step's report, at the read that writes the
null; the bank names its own gates first. Parametrised over the registry's
``MINIMAL``, on a realistic stream with rows of weight 0 among it: on the
row clock, and on a clock column with a window of clock units where the
kind takes one, the form whose read is of the rows left at the row's own
stamp. And the column is one ``Categorical`` for every spec, so outputs of
two releases that name different reasons stack, join and compare.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp
from test_every_kind import frame_for
from test_model_registry import MINIMAL

TIER = "essential"

#: The fields that are no value a model reports: the row's bookkeeping.
_META = {
    "weight_sum",
    "settled_frac",
    "withheld_reason",
    "scored_clock",
    "learned_clock",
}

#: Kinds whose values are null between the rows a span closes on, by
#: design, not withheld: ``corrchange``'s scan of disjoint windows reports
#: where one closes.
_SPARSE = {"corrchange"}


def _frame(name: str) -> pl.DataFrame:
    df = frame_for(name)
    n = df.height
    # Rows of weight 0 here and there, the first among them: scored, and
    # learned by nothing (hard rule 9).
    w = [0.0 if i % 9 == 0 else 1.0 for i in range(n)]
    t = np.cumsum(np.random.default_rng(5).uniform(0.2, 1.8, n))
    # A halt past any window's span, which empties it at the row it ends on.
    t[150:] += 40.0
    return df.with_columns(w=pl.Series(w), t=pl.Series(t))


def _spec(name: str, **more: object):
    kw: dict[str, object] = {"targets": ["y"], "features": ["x0"], "half_life": 50.0}
    kw.update(MINIMAL[name])
    kw.update(more)
    return getattr(rp.spec, name)("m", **{k: v for k, v in kw.items() if v is not None})


def _forms(name: str) -> list[tuple[str, object]]:
    """The kind on the row clock with a weight column (without one where it
    takes none), and with a clock column and a window of clock units where
    it takes one."""
    out: list[tuple[str, object]] = []
    for label, choices in (
        ("row clock", [{"weight": "w"}, {}]),
        (
            "clock window",
            [{"weight": "w", "clock": "t", "gap_cap": 1e9, "window_size": 6.0, "half_life": None}],
        ),
    ):
        for more in choices:
            try:
                out.append((label, _spec(name, **more)))
                break
            except (TypeError, ValueError):
                continue
    return out


@pytest.mark.parametrize("name", sorted(set(MINIMAL) - _SPARSE))
def test_every_null_row_names_its_reason(name):
    forms = _forms(name)
    assert forms, f"{name}: no form built"
    for label, spec in forms:
        out = rp.ModelBank([spec]).fit_predict(_frame(name))["m"].struct.unnest()
        values = [c for c in out.columns if c not in _META and not c.startswith("weight_sum_")]
        if not values:
            # Its minimal spec writes no value (`marginal`, `rcov`): nothing
            # it holds back.
            continue
        all_null = pl.all_horizontal(pl.col(c).is_null() for c in values)
        bad = out.with_row_index("row").filter(all_null & pl.col("withheld_reason").is_null())
        assert bad.height == 0, (
            f"{name}, {label}: rows {bad['row'].head(10).to_list()} are null with no reason"
        )
        assert out.schema["withheld_reason"] == pl.Categorical


def test_reason_columns_of_two_releases_stack_join_and_compare(tmp_path):
    """The reason column is a ``Categorical``, one dtype whatever reasons a
    release names: a frame from a release that names a reason this one does
    not (written to parquet, read back in another scan) stacks with this
    release's, joins on the column and compares with a literal. An ``Enum``
    of each release's list was a different dtype at each release that added
    one, and all three raised."""
    spec = _spec("ewridge", weight="w")
    ours = rp.ModelBank([spec]).fit_predict(_frame("ewridge"))["m"].struct.unnest()
    ours = ours.select("withheld_reason", "weight_sum")
    theirs = pl.DataFrame(
        {
            "withheld_reason": ["below_min_weight", "a_reason_of_a_later_release", None],
            "weight_sum": [0.0, 1.0, 2.0],
        },
        schema={"withheld_reason": pl.Categorical, "weight_sum": pl.Float64},
    )
    ours.write_parquet(tmp_path / "a.parquet")
    theirs.write_parquet(tmp_path / "b.parquet")
    both = pl.scan_parquet(tmp_path / "*.parquet").collect()
    assert both.schema["withheld_reason"] == pl.Categorical
    assert both.height == ours.height + theirs.height
    stacked = pl.concat([ours, theirs], how="vertical")
    assert stacked.schema["withheld_reason"] == pl.Categorical
    joined = ours.join(theirs, on="withheld_reason", how="inner")
    assert joined.height == ours["withheld_reason"].eq("below_min_weight").sum()
    later = both.filter(pl.col("withheld_reason") == "a_reason_of_a_later_release")
    assert later.height == 1
    assert (
        both.filter(pl.col("withheld_reason") == "below_min_weight").height
        == ours["withheld_reason"].eq("below_min_weight").sum() + 1
    )
