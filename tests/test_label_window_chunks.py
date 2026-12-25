"""``label_clock`` under a ``window_size``: a label that comes once its row is
as old as the window is long is never learned, but the prediction the row was
served is scored against it all the same. Held here: that score is the share
of served predictions of the right sign, counted, and neither it, the residual spread nor the
saved state depends on where the chunks fall, a row like it being the first
its chunk releases included.
"""

import io
import math

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

WINDOW = 10.0


def _frame(seed: int, late: float, n: int = 250) -> pl.DataFrame:
    """Poisson arrivals, a share ``late`` of whose labels take several times
    the window to come."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.exponential(1.0, n))
    delay = rng.exponential(3.0, n) + np.where(rng.random(n) < late, 2.0 * WINDOW, 0.0)
    x = rng.normal(size=n)
    return pl.DataFrame({"t": t, "k": t + delay, "x": x, "y": x + rng.normal(size=n)})


SPECS = {
    "ewridge": (rp.spec.ewridge, {}),
    "in_sample": (rp.spec.ewridge, {"error_inflation_form": "in_sample"}),
    "lasso": (rp.spec.lasso, {"penalties": [0.1, 0.01]}),
    "no_floor": (rp.spec.ewridge, {"min_weight": 0.0, "max_error_inflation": None}),
}


def _spec(kind: str, **kw) -> dict:
    build, own = SPECS[kind]
    kw = {
        "targets": ["y"],
        "features": ["x"],
        "clock": "t",
        "label_clock": "k",
        "gap_cap": 1e9,
        "window_size": WINDOW,
        "half_life": 20.0,
        "coef_every": 1,
        "emit_sigma": True,
        "emit_zscore": True,
        "emit_metrics": True,
        **own,
        **kw,
    }
    return build("m", **kw)


def _run(spec: dict, df: pl.DataFrame, sizes: list[int]) -> tuple[pl.DataFrame, bytes, dict]:
    bank = rp.ModelBank([spec])
    out, at = [], 0
    for size in sizes:
        out.append(bank.fit_predict(df.slice(at, size)))
        at += size
    assert at == df.height
    file = io.BytesIO()
    bank.save(file)
    return pl.concat(out)["m"].struct.unnest(), file.getvalue(), bank.summary()


@pytest.mark.parametrize("late", [0.0, 0.3])
@pytest.mark.parametrize("kind", SPECS)
def test_no_output_and_no_byte_of_the_state_depends_on_the_chunks(kind, late):
    for seed in range(3):
        df = _frame(seed, late)
        n = df.height
        whole, state, summary = _run(_spec(kind), df, [n])
        outside = summary["labels_outside_window"].sum()
        assert (outside > 20) == (late > 0), outside
        for size in (1, 7, 60):
            sizes = [size] * (n // size) + [n % size] * (n % size > 0)
            parts, bytes_, _ = _run(_spec(kind), df, sizes)
            assert whole.equals(parts, null_equal=True), (seed, size)
            assert bytes_ == state, (seed, size)


@pytest.mark.parametrize("chunk", [1, 250])
def test_a_label_past_the_window_scores_the_prediction_its_row_was_served(chunk):
    """Without decay ``hit_rate_y`` is the share of the rows whose label has
    come that were served a prediction of its sign, the late ones' among the
    others'."""
    df = _frame(4, 0.3)
    n = df.height
    out, _, _ = _run(_spec("no_floor", half_life=math.inf), df, [chunk] * (n // chunk))
    t, k, y = (df[c].to_numpy() for c in ("t", "k", "y"))
    pred = out["pred_y"].to_numpy()
    seen = 0
    for i in range(n):
        known = (k <= t[i]) & (np.arange(n) < i) & np.isfinite(pred)
        got = out["hit_rate_y"][i]
        if known.sum() == 0:
            assert got is None
            continue
        seen += 1
        assert got == pytest.approx((pred[known] * y[known] > 0).mean(), rel=1e-9), i
    assert seen > 200


def test_a_late_label_first_in_its_chunk_is_scored_not_a_crash():
    """Row 3's label comes as row 4 does, 17 units after it under a window of
    10, and is the first row the last chunk releases: the scores indexed the
    prediction it was served in a buffer the chunk had yet to fill."""
    df = pl.DataFrame(
        {
            "t": [0.0, 1.0, 2.0, 3.0, 20.0],
            "k": [0.5, 1.5, 2.5, 15.0, 20.5],
            "x": [1.0, 2.0, -1.0, 0.5, 1.0],
            "y": [1.0, 2.0, -1.0, 0.4, 1.0],
        }
    )
    spec = _spec("no_floor", half_life=math.inf)
    whole, state, _ = _run(spec, df, [5])
    parts, bytes_, summary = _run(spec, df, [4, 1])
    assert summary["labels_outside_window"].to_list() == [1]
    assert whole.equals(parts, null_equal=True)
    assert bytes_ == state
