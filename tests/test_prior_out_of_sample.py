"""Priors under delays and across specs stay out of sample (hard rule 2).

Task 625 (review 2026-12-05, IMP-01, IMP-02, THY-01): a column ``coef_prior``
beside a delay put a row's own column value into its prediction (refused
by 625, then fixed by task 626: each held row keeps its own); a pooled
``prior_from`` parent read at a row behind its clock handed a grouped child a
fit that had learned another group's later label; a ``seqtest`` over sides
with a formula target counted nothing; and a ``prior_from`` pair with
windowed formula targets resolved them over different groups. The Rust side
holds each refusal's words (``crates/rheon-polars/src/bank/new_bank_tests.rs``),
and that a state saved with one still loads; these hold the behaviour.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import rheon.polars as rp

TIER = "essential"


def _column_prior_frame(v5: float, n: int = 16) -> pl.DataFrame:
    """``y == 0`` throughout, on a clock of one unit a row; only row 5's
    column prior differs. ``mid`` is constant, so a forward window's target
    is 0 too, and ``lt``, the label time, is four units after the row."""
    pc = [[0.0, 0.0] for _ in range(n)]
    pc[5] = [v5, 0.0]
    return pl.DataFrame(
        {
            "t": [float(i) for i in range(n)],
            "x": [1.0] * n,
            "y": [0.0] * n,
            "mid": [100.0] * n,
            "lt": [i + 4.0 for i in range(n)],
            "pc": pc,
        },
        schema_overrides={"pc": pl.List(pl.Float64)},
    )


def _column_prior_spec(target: str | pl.Expr = "y", **kw: object) -> dict:
    return rp.spec.ewridge(
        "d",
        targets=[target],
        features=["x"],
        clock="t",
        half_life=50.0,
        gap_cap=100.0,
        coef_prior="pc",
        prior_weight=1e6,
        **kw,  # type: ignore[arg-type]
    )


#: A forward window over five clock units: row ``t``'s value is known once
#: a row past ``t + 5`` arrives, the row after ``t + 5`` on this clock.
_FWD = (rp.ops.ewm_mean("mid", half_life=2.0, window_size=5.0, reverse=True) - pl.col("mid")).alias(
    "fwd"
)

#: Each delay, and the row that releases row 5 under it, where row 5 is
#: learned: its label known, and its own column value with it.
_DELAYS: dict[str, tuple[dict, int]] = {
    "embargo=5": ({"embargo": 5.0}, 10),
    "embargo=2": ({"embargo": 2.0}, 7),
    "label_clock": ({"label_clock": "lt"}, 9),
    "formula": ({"target": _FWD, "embargo": 5.0}, 11),
}


@pytest.mark.parametrize("delay", ["none", *_DELAYS])
def test_a_rows_column_prior_reaches_no_prediction_before_the_row_is_learned(
    delay: str,
) -> None:
    """Undelayed, row 5's column value moves row 6 and not row 5. Under a
    delay row 5 is learned, with its own value, at the row that releases it,
    which is then scored: that row moves, and no row before it. In 2.1.0
    the rows a row released were learned with the releasing row's value
    before it was scored, so under ``embargo=5`` row 5 itself moved, 0.0
    to 999.998, and a value that held its target was a leak. The prior
    weight is a million rows', so the value set at row 5 is what the fit
    predicts until the next row learned brings its own."""
    kw, released = _DELAYS.get(delay, ({}, 6))
    spec = _column_prior_spec(**kw)  # type: ignore[arg-type]
    preds = [
        rp.ModelBank([spec])
        .fit_predict(_column_prior_frame(v))["d"]
        .struct.field("pred_y" if "target" not in kw else "pred_fwd")
        for v in (0.0, 1000.0)
    ]
    moved = [i for i in range(len(preds[0])) if preds[0][i] != preds[1][i]]
    assert moved == [released], moved
    assert preds[1][released] == pytest.approx(1000.0, rel=1e-4)


def _held_prior_frame(n: int = 80) -> pl.DataFrame:
    """Two features, a target, a column prior a row (three nulls among
    them), a drifting ``mid`` and a label time ``lt`` four units after each
    row of a clock of one unit a row."""
    rng = np.random.default_rng(626)
    x0, x1 = rng.normal(size=n), rng.normal(size=n)
    pc: list[list[float] | None] = [[float(v) for v in r] for r in rng.normal(size=(n, 3))]
    for i in (3, 17, 40):
        pc[i] = None
    return pl.DataFrame(
        {
            "t": np.arange(n, dtype=float),
            "x0": x0,
            "x1": x1,
            "y": 1.0 + 2.0 * x0 - x1 + 0.3 * rng.normal(size=n),
            "mid": 100.0 + np.cumsum(rng.normal(size=n)),
            "lt": np.arange(n, dtype=float) + 4.0,
            "pc": pc,
        },
        schema_overrides={"pc": pl.List(pl.Float64)},
    )


def _held_prior_spec(target: str | pl.Expr = "y", **kw: object) -> dict:
    """Solved on every row and its coefficients written on every row, so a
    fit is read at each row it is learned at. The noise gate is off: it
    withholds a fit whose column value was null, and these tests are of what
    each row learned."""
    return rp.spec.ewridge(
        "d",
        targets=[target],
        features=["x0", "x1"],
        clock="t",
        half_life=30.0,
        gap_cap=100.0,
        coef_prior="pc",
        prior_weight=5.0,
        solve_every=0.0,
        max_rows_between_solves=1,
        coef_every=0.0,
        min_weight=0.0,
        max_error_inflation=float("inf"),
        **kw,  # type: ignore[arg-type]
    )


#: Each delay, the spec's settings, and how many rows after a row it is
#: learned: an embargo of four units, a label four units after its row,
#: and the forward window, which a row past ``t + 5`` closes.
_TWINS: dict[str, tuple[dict, int]] = {
    "embargo": ({"embargo": 4.0}, 4),
    "label_clock": ({"label_clock": "lt"}, 4),
    "formula": ({"target": _FWD, "embargo": 5.0}, 6),
}


def _run(spec: dict, df: pl.DataFrame, chunk: int | None = None) -> pl.Series:
    bank = rp.ModelBank([spec])
    if chunk is None:
        return bank.fit_predict(df)["d"]
    return pl.concat(
        [bank.fit_predict(df.slice(i, chunk))["d"] for i in range(0, df.height, chunk)]
    )


@pytest.mark.parametrize("delay", list(_TWINS))
def test_a_delayed_bank_is_its_undelayed_twin_fed_the_rows_as_they_are_released(
    delay: str,
) -> None:
    """The oracle: each row is learned with its own column value at its
    release. Under no decay (``half_life=inf``), the delayed bank's fit after
    row ``r`` equals the undelayed twin's fit ``lag`` rows earlier to the bit.
    Under finite decay (``half_life=30``), ``W`` decays across the ``lag``-unit
    delay while ``prior_weight`` does not, so row ``r``'s ``coef`` and ``pred``
    match the undelayed twin fed rows ``0..=r-lag`` and scored via ``predict``
    at row ``r``'s clock to the bit."""
    kw, lag = _TWINS[delay]
    df = _held_prior_frame()
    written = rp.stream.with_windows(df, _FWD, clock="t", gap_cap=100.0)
    target = "fwd" if "target" in kw else "y"

    # 1. No decay: delayed coef[lag:] matches undelayed twin coef[:n - lag] to the bit.
    delayed_inf = _run(_held_prior_spec(**kw) | {"half_life": float("inf")}, df)  # type: ignore[arg-type]
    twin_inf = _run(_held_prior_spec(target) | {"half_life": float("inf")}, written)
    got_inf = delayed_inf.struct.field("coef").to_list()
    want_inf = twin_inf.struct.field("coef").to_list()
    assert all(c is None for c in got_inf[:lag]), got_inf[:lag]
    assert got_inf[lag:] == want_inf[: df.height - lag]

    # 2. Finite decay: delayed row r matches undelayed twin fed up to r - lag and
    # predicted at row r's clock (decaying W across the lag-unit delay) to the bit.
    delayed = _run(_held_prior_spec(**kw), df)  # type: ignore[arg-type]
    got = delayed.struct.field("coef").to_list()
    pred = delayed.struct.field(delayed.struct.fields[0]).to_list()
    assert all(c is None for c in got[:lag]), got[:lag]
    twin_bank = rp.ModelBank([_held_prior_spec(target)])
    x0, x1 = df["x0"].to_list(), df["x1"].to_list()
    for r in range(lag, df.height):
        twin_bank.fit(written.slice(r - lag, 1))
        scored = twin_bank.predict(written.slice(r, 1))["d"]
        want_coef = scored.struct.field("coef")[0].to_list()
        want_pred = scored.struct.field(scored.struct.fields[0])[0]
        assert got[r] == want_coef, f"{delay} row {r}: coef mismatch"
        assert pred[r] == want_pred, f"{delay} row {r}: pred mismatch"
        b = got[r]
        assert pred[r] == pytest.approx(b[0] + b[1] * x0[r] + b[2] * x1[r], rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("delay", list(_TWINS))
def test_held_rows_priors_are_chunk_invariant_and_continue_across_a_save(
    delay: str, tmp_path: Path
) -> None:
    """Hard rule 3: the rows held and the prior each keeps do not depend on
    where the chunks break. And a bank saved while it holds rows, each with
    its own prior, then loaded, goes on to the bit."""
    kw, _ = _TWINS[delay]
    df = _held_prior_frame()
    spec = _held_prior_spec(**kw)  # type: ignore[arg-type]
    whole = _run(spec, df)
    for chunk in (1, 2, 3):
        assert _run(spec, df, chunk).equals(whole), chunk
    for split in (1, 23, 41):
        part = rp.ModelBank([spec])
        first = part.fit_predict(df.slice(0, split))["d"]
        assert b"pending" in part.save_bytes()
        part.save(tmp_path / "b.state")
        resumed = rp.ModelBank.load(tmp_path / "b.state")
        rest = resumed.fit_predict(df.slice(split))["d"]
        assert pl.concat([first, rest]).equals(whole), split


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
        # A group of two rows is served by its plain fit: which fit it reads
        # is the question here, not whether the gate passes it.
        max_error_inflation=float("inf"),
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


def _upstream_fed_child(lab: np.ndarray, y: np.ndarray, rng_seed: int = 7) -> pl.DataFrame:
    """The review's frame (2026-12-11, GAP-01): an irregular clock, an
    upstream ``ewridge`` that learns with no delay writing its ``coef`` on
    every row, and that column as the child's ``coef_prior``."""
    rng = np.random.default_rng(rng_seed)
    n = len(y)
    t = np.cumsum(rng.integers(1, 4, n)).astype(np.float64)
    x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
    df = pl.DataFrame({"t": t, "x1": x1, "x2": x2, "y": y, "lab": t + lab})
    up = rp.spec.ewridge(
        "u",
        targets=["y"],
        features=["x1", "x2"],
        clock="t",
        half_life=50.0,
        gap_cap=10.0,
        coef_every=0,
    )
    coef = rp.ModelBank([up]).fit_predict(df).unnest("u")["coef"]
    return df.with_columns(coef.alias("upc"))


def _child(**kw: object) -> dict:
    return rp.spec.ewridge(
        "c",
        targets=["y"],
        features=["x1", "x2"],
        clock="t",
        half_life=50.0,
        gap_cap=10.0,
        coef_prior="upc",
        prior_weight=5.0,
        label_clock="lab",
        coef_every=0,
        **kw,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("group", [None, "g"])
def test_a_column_prior_under_label_times_per_row_moves_no_prediction_early(
    group: str | None, tmp_path: Path
) -> None:
    """Review 2026-12-11, GAP-01: under a label time that differs by row, an
    undelayed upstream's ``coef`` at a row holds the label of an earlier row
    whose delay is longer. Adding 1,000 to one label at a time moves no
    prediction of the child at a row whose clock is before that label's
    time (before the fix, 102 cells over eight labels in the review's run).
    A pooled upstream reaches a child grouped by ``g`` the same way. The
    fit carries the label once it is known, it is chunk invariant, and a
    bank saved mid-stream continues to the bit."""
    rng = np.random.default_rng(11)
    n = 300
    delay = rng.choice([0.0, 1.0, 5.0, 40.0], n)
    y0 = rng.standard_normal(n)
    g = rng.choice(["a", "b"], n)
    spec = _child(group=group) if group else _child()

    def preds(y: np.ndarray) -> pl.DataFrame:
        df = _upstream_fed_child(delay, y).with_columns(g=pl.Series(g))
        return rp.ModelBank([spec]).fit_predict(df)

    base_df = preds(y0)
    base = base_df.unnest("c")["pred_y"].to_list()
    t, lab = base_df["t"].to_numpy(), base_df["lab"].to_numpy()
    late = 0
    for j in [j for j in range(40, n - 60) if delay[j] == 40.0][:4]:
        y1 = y0.copy()
        y1[j] += 1000.0
        p = preds(y1).unnest("c")["pred_y"].to_list()
        moved = [r for r in range(j + 1, n) if p[r] != base[r]]
        assert all(t[r] >= lab[j] for r in moved), (j, [r for r in moved if t[r] < lab[j]])
        late += len(moved)
    assert late > 0
    df = _upstream_fed_child(delay, y0).with_columns(g=pl.Series(g))
    whole = rp.ModelBank([spec]).fit_predict(df)["c"]
    for chunk in (1, 7):
        bank = rp.ModelBank([spec])
        parts = [bank.fit_predict(df.slice(i, chunk))["c"] for i in range(0, n, chunk)]
        assert pl.concat(parts).equals(whole), chunk
    part = rp.ModelBank([spec])
    first = part.fit_predict(df.slice(0, 137))["c"]
    part.save(tmp_path / "b.state")
    rest = rp.ModelBank.load(tmp_path / "b.state").fit_predict(df.slice(137))["c"]
    assert pl.concat([first, rest]).equals(whole)
