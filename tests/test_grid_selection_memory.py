"""``emit_selected`` and ``emit_averaged`` over a half-life grid, held to their
definition and to what they are for.

**One scoring memory.** Two slots' losses on a row share the row's noise.
Averaged over the same rows at the same weights the noise cancels in their
difference; over each slot's own memory it does not, and the short slot's
score is as noisy as the differences being ranked. So each slot keeps a
second EW mean, of its raw squared out-of-sample residuals, at one memory
for the whole grid, ``selection_half_life``: by default the geometric mean
of the grid's finite half-lives. Selection is the argmin of that score among
the slots that predict on the row. Ranked on each slot's own ``sigma`` (2.1.0),
the grid's selection was worse than fixing its best slot on the very stream
a grid is for.

**The average's sharpness.** With forgetting, slot ``i``'s log-likelihood is
``-(W / 2 σ²) mse_i``, ``W`` the score's weight counted in rows of the mean
weight, so the posterior weight is ``exp(-(W/2)(mse_i/mse_best - 1))``:
``average_eta`` defaults to ``W / 2`` read at the row.

**A slot that does not predict is not chosen.** A slot gated on the row is
passed over for the best one that predicts; 2.1.0 chose it and left the
selection null (2,768 rows of 4,890 below).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from rheon import polars as rp

TIER = "mixed"

pytestmark = pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")

GRID = [25.0, 400.0]


def _stream(rows: int, seed: int, kind: str = "steady", k: int = 3) -> pl.DataFrame:
    """A drifting regression: coefficients a random walk whose step is
    steady, or alternates between slow and fast every 5,000 rows (the best
    half-life changes)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, k))
    x[:, 0] = 1.0
    if kind == "steady":
        step = np.full(rows, 0.004)
    else:
        step = np.where((np.arange(rows) // 5000) % 2 == 0, 0.002, 0.05)
    beta = np.cumsum(rng.standard_normal((rows, k)) * step[:, None], axis=0) + 1.0
    y = (x * beta).sum(1) + rng.standard_normal(rows)
    return pl.DataFrame({"x1": x[:, 1], "x2": x[:, 2], "y": y})


def _fit(df: pl.DataFrame, grid=GRID, **kw) -> pl.DataFrame:
    spec = rp.spec.ewridge("m", targets=["y"], features=["x1", "x2"], half_life=grid, **kw)
    return rp.ModelBank([spec]).fit_predict(df)["m"].struct.unnest()


def _labels(grid) -> list[str]:
    return [f"@h{h:g}" for h in grid]


def test_a_gated_slot_is_passed_over_for_one_that_predicts():
    """STR-03: ``min_weight = 100`` is above the short slot's settled weight
    (``25 / ln 2``, 36), so it never predicts; the long one does from its
    100th row. On every row a slot predicts, the selection is that slot."""
    df = _stream(4890, seed=1)
    out = _fit(df, emit_selected=True, min_weight=100.0)
    short, long_ = (out[f"pred_y{s}"] for s in _labels(GRID))
    assert short.null_count() == len(out)
    some = long_.is_not_null()
    assert some.sum() > 4000
    sel = out["pred_y__selected"]
    assert sel.filter(some).null_count() == 0
    assert (sel.filter(some) == long_.filter(some)).all()
    assert out["selected_y"].filter(some).cast(pl.String).unique().to_list() == ["@h400"]
    # Below it, where no slot predicts, nothing is selected.
    assert sel.filter(~some).null_count() == (~some).sum()


def test_the_score_is_an_ew_mean_at_one_memory():
    """With the gates off every fitted row is served, so each slot's every
    residual is emitted. The score is their EW mean square at the
    geometric mean of the grid, 100, read before the row; the selection is
    its argmin and the average weighs each slot ``exp(-eta (s/s_best - 1))``
    with ``eta`` half the score's decayed count of rows, the smallest among
    the slots averaged."""
    df = _stream(1500, seed=2)
    w = np.random.default_rng(3).uniform(0.5, 2.0, len(df))
    df = df.with_columns(w=w)
    out = _fit(
        df,
        weight="w",
        max_error_inflation=float("inf"),
        emit_selected=True,
        emit_averaged=True,
    )
    labels = _labels(GRID)
    pred = np.column_stack([out[f"pred_y{s}"].fill_null(np.nan).to_numpy() for s in labels])
    y = df["y"].to_numpy()
    lam = 2.0 ** (-1.0 / 100.0)
    m = len(labels)
    s_sum, s_w, s_n = np.zeros(m), np.zeros(m), np.zeros(m)
    sel = out["pred_y__selected"].fill_null(np.nan).to_numpy()
    avg = out["pred_y__averaged"].fill_null(np.nan).to_numpy()
    name = out["selected_y"].cast(pl.String).to_list()
    checked = 0
    for t in range(len(df)):
        ok = np.isfinite(pred[t]) & (s_w > 0)
        if ok.any():
            score = np.where(ok, s_sum / np.where(s_w > 0, s_w, 1.0), np.inf)
            j = int(np.argmin(score))
            assert name[t] == labels[j], t
            assert sel[t] == pred[t, j], t
            best = score[j]
            eta = s_n[ok].min() / 2.0
            wgt = np.where(ok, np.exp(-eta * (score / best - 1.0)), 0.0)
            want = (wgt * np.where(ok, pred[t], 0.0)).sum() / wgt.sum()
            assert abs(avg[t] - want) <= 1e-12 * (1.0 + abs(want)), (t, avg[t], want)
            checked += 1
        s_sum *= lam
        s_w *= lam
        s_n *= lam
        e2 = (y[t] - pred[t]) ** 2
        fin = np.isfinite(e2)
        s_sum[fin] += w[t] * e2[fin]
        s_w[fin] += w[t]
        s_n[fin] += 1.0
    assert checked > 1400


def test_an_explicit_memory_and_eta_are_honoured():
    """``selection_half_life`` and ``average_eta`` given are used as given;
    ``"own"`` ranks on each slot's ``sigma`` and is refused beside a word it
    does not take."""
    df = _stream(800, seed=4)
    a = _fit(df, emit_selected=True, emit_averaged=True, selection_half_life=25.0, average_eta=3.0)
    b = _fit(df, emit_selected=True, emit_averaged=True, selection_half_life="own")
    assert a["selected_y"].to_list() != b["selected_y"].to_list()
    with pytest.raises((ValueError, TypeError), match="selection_half_life"):
        _fit(df, emit_selected=True, selection_half_life="longest")
    with pytest.raises((ValueError, TypeError), match="selection_half_life"):
        _fit(df, emit_selected=True, selection_half_life=0.0)
    with pytest.raises((ValueError, TypeError), match="selection_half_life"):
        _fit(df, selection_half_life=50.0)


def test_a_weights_scale_and_the_chunking_move_nothing():
    """Every weight times 4 changes neither the selection nor the average;
    the stream fed in nine pieces gives what it gives whole (hard rule 3)."""
    df = _stream(900, seed=5).with_columns(w=pl.lit(1.0))
    kw = {"weight": "w", "emit_selected": True, "emit_averaged": True}
    one = _fit(df, **kw)
    four = _fit(df.with_columns(w=pl.lit(4.0)), **kw)
    for col in ("selected_y", "pred_y__selected", "pred_y__averaged"):
        assert one[col].to_list() == four[col].to_list(), col
    spec = rp.spec.ewridge("m", targets=["y"], features=["x1", "x2"], half_life=GRID, **kw)
    bank = rp.ModelBank([spec])
    parts = [bank.fit_predict(df.slice(i, 100)) for i in range(0, 900, 100)]
    pieces = pl.concat(parts)["m"].struct.unnest()
    for col in ("selected_y", "pred_y__selected", "pred_y__averaged"):
        assert pieces[col].to_list() == one[col].to_list(), col


def _excess(kind: str, seeds: int, rows: int = 40_000) -> tuple[float, float]:
    """Mean squared error of ``__selected`` and ``__averaged`` over the best
    fixed slot's in hindsight, past a burn-in, averaged over seeds."""
    grid = [25.0, 100.0, 400.0, 1600.0, 6400.0]
    sel, avg = [], []
    for seed in range(seeds):
        df = _stream(rows, seed=100 + seed, kind=kind)
        out = _fit(df, grid=grid, emit_selected=True, emit_averaged=True).slice(2000)
        y = df["y"].to_numpy()[2000:]
        fixed = min(float(((y - out[f"pred_y{s}"].to_numpy()) ** 2).mean()) for s in _labels(grid))
        sel.append(float(((y - out["pred_y__selected"].to_numpy()) ** 2).mean()) - fixed)
        avg.append(float(((y - out["pred_y__averaged"].to_numpy()) ** 2).mean()) - fixed)
    return float(np.mean(sel)), float(np.mean(avg))


@pytest.mark.extended(reason="four streams of 40,000 rows through a five-slot grid")
def test_selection_costs_little_on_a_steady_stream():
    """On a steady drift one half-life is best throughout: the selection on a
    common memory costs a few 1e-4 of squared error over it, where ranking on
    each slot's own ``sigma`` cost 153e-4 (the short slot's score is noisy
    and won too often)."""
    sel, avg = _excess("steady", seeds=4)
    assert sel < 30e-4, sel
    assert avg < 30e-4, avg


@pytest.mark.extended(reason="four streams of 40,000 rows through a five-slot grid")
def test_selection_beats_every_fixed_slot_when_the_best_one_changes():
    """When the best half-life alternates every 5,000 rows, following it beats
    any one slot: about -90e-4, where ranking on each slot's own ``sigma``
    lost 259e-4 to the best fixed slot."""
    sel, avg = _excess("switch", seeds=4)
    assert sel < -40e-4, sel
    assert avg < -40e-4, avg


def _with_a_weightless_session() -> pl.DataFrame:
    """Rows of session 0, one row of weight 0 in session 1 at row 60, session
    0 again, and session 2 from row 90."""
    i = pl.int_range(120)
    return _stream(120, seed=3).with_columns(
        s=pl.when(i == 60).then(1).when(i >= 90).then(2).otherwise(0),
        w=pl.when(i == 60).then(0.0).otherwise(1.0),
    )


@pytest.mark.parametrize(
    "grid",
    [{"half_life": GRID}, {"half_life": 50.0, "ridge": [1e-6, 0.5, 5.0]}],
    ids=["half_life", "ridge"],
)
@pytest.mark.parametrize("embargo", [None, 4.0])
def test_a_weight_zero_row_that_begins_a_session_leaves_the_scores(grid, embargo):
    """Under ``session_gap="reset"`` a row of weight 0 in another session is
    scored by a fresh model and leaves the stream as it was. It wiped the
    grid's scores, so the rows after it had no selection, or another one,
    until the scores were back. In one chunk, and saved and loaded after
    every row, the other rows are those of the stream without it; the row
    itself reads what ``predict`` and a fresh bank do. A session that begins
    with a weight still starts the scores over."""
    df = _with_a_weightless_session()
    kw = {"session": "s", "session_gap": "reset", "weight": "w", **grid}
    if embargo is not None:
        kw["embargo"] = embargo
    spec = rp.spec.ewridge(
        "m", targets=["y"], features=["x1", "x2"], emit_selected=True, emit_averaged=True, **kw
    )

    def run(bank, rows):
        return bank.fit_predict(rows)["m"].struct.unnest()

    one = run(rp.ModelBank([spec]), df)
    without = run(rp.ModelBank([spec]), df.filter(pl.col("w") > 0))
    assert without["selected_y"][60:89].null_count() == 0
    assert_frame_equal(pl.concat([one[:60], one[61:]]), without, check_exact=True)

    bank, parts = rp.ModelBank([spec]), []
    for i in range(len(df)):
        if i == 60:
            predicted = bank.predict(df[i : i + 1])["m"].struct.unnest()
        parts.append(run(bank, df[i : i + 1]))
        bank = rp.ModelBank.load(bank.save_bytes(), specs=[spec])
    many = pl.concat(parts)
    at_chunk_ends = [c for c in one.columns if "coef" in c]
    assert_frame_equal(many.drop(at_chunk_ends), one.drop(at_chunk_ends), check_exact=True)

    row = many[60:61]
    fresh = run(rp.ModelBank([spec]), df[60:61])
    assert_frame_equal(row, fresh, check_exact=True)
    same = [c for c in predicted.columns if c.startswith(("pred_", "selected_"))]
    assert "pred_y__selected" in same
    assert_frame_equal(row.select(same), predicted.select(same), check_exact=True)

    # Session 2 begins with a weight, at row 90: a fresh bank from there.
    started = run(rp.ModelBank([spec]), df[90:])
    assert_frame_equal(one[90:], started, check_exact=True)
