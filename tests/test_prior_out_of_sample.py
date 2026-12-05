"""Priors under delays and across specs stay out of sample (hard rule 2).

Task 625 (review 2026-12-05, IMP-01, IMP-02, THY-01): a column ``coef_prior``
beside a delay put a row's own column value into its prediction; a pooled
``prior_from`` parent read at a row behind its clock handed a grouped child a
fit that had learned another group's later label; a ``seqtest`` over sides
with a formula target counted nothing; and a ``prior_from`` pair with
windowed formula targets resolved them over different groups. The Rust side
holds each refusal's words (``crates/rheon-polars/src/bank/new_bank_tests.rs``),
and that a state saved with one still loads; these hold the behaviour.
"""

from __future__ import annotations

import polars as pl
import pytest

import rheon.polars as rp

TIER = "mixed"


def _column_prior_frame(v5: float, n: int = 10) -> pl.DataFrame:
    """``y == 0`` throughout; only row 5's column prior differs."""
    pc = [[0.0, 0.0] for _ in range(n)]
    pc[5] = [v5, 0.0]
    return pl.DataFrame(
        {"t": [float(i) for i in range(n)], "x": [1.0] * n, "y": [0.0] * n, "pc": pc},
        schema_overrides={"pc": pl.List(pl.Float64)},
    )


def _column_prior_spec(**kw: object) -> dict:
    return rp.spec.ewridge(
        "d",
        targets=["y"],
        features=["x"],
        clock="t",
        half_life=50.0,
        gap_cap=100.0,
        coef_prior="pc",
        prior_weight=1e6,
        **kw,  # type: ignore[arg-type]
    )


def test_a_rows_column_prior_never_reaches_its_own_prediction() -> None:
    """Undelayed, row 5's column value moves row 6 and not row 5. Under
    ``embargo=5`` 2.1.0 moved row 5 itself, 0.0 to 999.998: the rows row 5
    released were learned with its value before it was scored. A new bank
    refuses that, naming the delay and the way out."""
    undelayed = _column_prior_spec()
    preds = [
        rp.ModelBank([undelayed]).fit_predict(_column_prior_frame(v))["d"].struct.field("pred_y")
        for v in (0.0, 1000.0)
    ]
    moved = [i for i in range(10) if preds[0][i] != preds[1][i]]
    assert moved == [6], moved
    for kw, words in (
        ({"embargo": 5.0}, "beside embargo=5"),
        ({"embargo": 2.0}, "beside embargo=2"),
        ({"label_clock": "known_at"}, 'beside label_clock="known_at"'),
    ):
        with pytest.raises(ValueError) as e:
            rp.ModelBank([_column_prior_spec(**kw)])
        said = " ".join(str(e.value).split())
        assert said.startswith(f'spec "d": coef_prior as a column ("pc") cannot be used {words}.')
        assert "Shrink toward an upstream spec of the same bank with prior_from" in said


def _pooled_parent_and_child(parent_kw: dict) -> list[dict]:
    """A pooled parent under an embargo of 10, weighted by ``wp``, read by a
    child grouped by symbol with no embargo of its own (a parent's delay is
    at least the child's)."""
    parent = rp.spec.ewridge(
        "parent",
        targets=["y"],
        features=["x"],
        clock="ts",
        embargo=10.0,
        gap_cap=100.0,
        half_life=100.0,
        min_weight=1.0,
        min_settled_frac=0.0,
        weight="wp",
        **parent_kw,
    )
    child = rp.spec.ewridge(
        "child",
        targets=["y"],
        features=["x"],
        clock="ts",
        gap_cap=100.0,
        half_life=100.0,
        group="sym",
        min_weight=0.0,
        min_settled_frac=0.0,
        prior_from="parent",
        prior_weight=10.0,
        prior_include_intercept=True,
        solve_every=0.0,
        max_rows_between_solves=1,
    )
    return [parent, child]


#: AAPL's rows at ts=0 are released to the pooled parent at ts=10, AAPL's
#: row there; MSFT's rows after it, at ts=2 and ts=3, then sit behind the
#: parent's clock, at clocks where those labels are not known yet. In the
#: cold frame MSFT starts there, and the child read the parent's fit as its
#: cold-start prior; in the warm frame MSFT has learned two rows before, and
#: the child carried the fit it learned ts=2 with into ts=3's prediction.
_FRAMES = {
    "cold": pl.DataFrame(
        {
            "sym": ["AAPL", "AAPL", "MSFT", "MSFT"],
            "ts": [0.0, 10.0, 2.0, 3.0],
            "x": [0.0, 0.0, 0.0, 0.0],
            "y": [100.0, 0.0, 0.0, 0.0],
        }
    ),
    "warm": pl.DataFrame(
        {
            "sym": ["AAPL", "AAPL", "MSFT", "MSFT", "AAPL", "MSFT", "MSFT"],
            "ts": [0.0, 0.0, 1.0, 1.5, 10.0, 2.0, 3.0],
            "x": [1.0, -1.0, 1.0, -1.0, 0.0, 0.5, 2.0],
            "y": [100.0, 100.0, 1.0, -1.0, 0.0, 0.5, 2.0],
        }
    ),
}


def _child_pred(specs: list[dict], df: pl.DataFrame, chunk: int | None = None) -> list:
    bank = rp.ModelBank(specs)
    if chunk is None:
        out = bank.fit_predict(df)
    else:
        out = pl.concat([bank.fit_predict(df.slice(i, chunk)) for i in range(0, df.height, chunk)])
    return out["child"].struct.field("pred_y").to_list()


@pytest.mark.parametrize("frame", ["cold", "warm"])
@pytest.mark.parametrize("how", ["stale_skipped", "weight_zero"])
def test_a_child_takes_no_fit_from_a_parent_row_behind_its_clock(how: str, frame: str) -> None:
    """THY-01: the parent skips MSFT's stale rows (``on_step_back="skip"``),
    or scores them at weight 0 as ``predict`` would; either way its state
    has learned AAPL's ts=0 labels, released at ts=10, and in 2.1.0 the child
    read that fit behind it: 100.0 at the cold frame's ts=2, the label it had
    no business knowing, and 71.2 at the warm frame's ts=3, where its own
    rows say 2. The oracle is a twin whose parent never saw AAPL's ts=10 row
    (weight 0 there, which releases nothing and moves no clock): on the rows
    behind, the child predicts as the twin's does. Chunk invariant, as the
    guard reads only the clock."""
    df = _FRAMES[frame]
    late = df.height - 3  # AAPL's ts=10 row
    behind = [df.height - 2, df.height - 1]
    if how == "stale_skipped":
        specs = _pooled_parent_and_child({"on_step_back": "skip"})
        df = df.with_columns(wp=pl.lit(1.0))
    else:
        specs = _pooled_parent_and_child({})
        df = df.with_columns(wp=pl.when(pl.int_range(pl.len()) > late).then(0.0).otherwise(1.0))
    twin = df.with_columns(wp=pl.when(pl.int_range(pl.len()) == late).then(0.0).otherwise("wp"))
    got = _child_pred(specs, df)
    want = _child_pred(specs, twin)
    assert [got[i] for i in behind] == [want[i] for i in behind], (got, want)
    assert all(v is None or abs(v) < 3.0 for v in got[late + 1 :]), got
    if frame == "warm":
        assert got[-1] == pytest.approx(2.0, abs=1e-4), got
    for chunk in (1, 2, 3):
        assert _child_pred(specs, df, chunk) == got, chunk


def test_a_seqtest_over_formula_target_sides_is_refused() -> None:
    """THY-01 (3): the sides write no residual on the row they score, so
    the test counted nothing on any of 400 rows, with no warning."""
    fwd = (
        rp.ops.ewm_mean("mid", half_life=2.0, window_size=5.0, reverse=True) - pl.col("mid")
    ).alias("fwd")
    sides = [
        rp.spec.ewridge(
            n, targets=[fwd], features=["x"], clock="t", gap_cap=100.0, embargo=5.0, half_life=h
        )
        for n, h in (("fast", 5.0), ("slow", 50.0))
    ]
    test = rp.spec.seqtest(
        "c", targets=["fwd"], a="fast", b="slow", clock="t", gap_cap=100.0, embargo=5.0
    )
    with pytest.raises(
        ValueError, match='^spec "c": seqtest a = "fast" has the formula target "fwd"'
    ):
        rp.ModelBank([*sides, test])


def test_a_prior_from_pair_with_windowed_targets_resolves_them_alike() -> None:
    """IMP-02: a pooled parent resolved the child's per-symbol forward
    window across the symbols, the same formula text for another quantity."""
    fwd = (
        rp.ops.ewm_mean("mid", half_life=2.0, window_size=5.0, reverse=True) - pl.col("mid")
    ).alias("fwd")

    def pair(parent_group: str | None) -> list[dict]:
        common = dict(
            targets=[fwd], features=["x"], clock="t", gap_cap=100.0, embargo=5.0, half_life=50.0
        )
        return [
            rp.spec.ewridge("p", group=parent_group, **common),  # type: ignore[arg-type]
            rp.spec.ewridge("c", group="g", prior_from="p", prior_weight=5.0, **common),  # type: ignore[arg-type]
        ]

    rp.ModelBank(pair("g"))
    with pytest.raises(ValueError, match='group is none on "p" and "g" on "c"'):
        rp.ModelBank(pair(None))
