"""What ``quantile`` serves on its least-squares rows, through the bank: the
fit plus the quantile of its out-of-sample residuals, under every option that
moves when a row is learned or what is kept of it.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from rheon import polars as rp

TIER = "essential"
K = 4
FEATURES = [f"x{i}" for i in range(K)]


def _frame(n: int = 400, seed: int = 3) -> pl.DataFrame:
    """Rows on an uneven clock with one gap, a second target null on a third of
    them, weights over a factor of three and one row in thirteen of weight 0."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, K))
    y = 1.0 + x @ np.array([1.0, -0.5, 0.0, 0.25]) + rng.standard_exponential(n)
    w = 0.5 + rng.random(n)
    w[::13] = 0.0
    t = np.cumsum(0.5 + rng.random(n)) + np.where(np.arange(n) >= n // 2, 9.0, 0.0)
    y1 = [None if i % 3 == 1 else float(v) for i, v in enumerate(-y + x[:, 1])]
    cols = {f: x[:, i] for i, f in enumerate(FEATURES)}
    return pl.DataFrame(cols | {"y": y, "y1": y1, "w": w, "t": t, "known": t + 1.5 * rng.random(n)})


def _spec(**kw) -> dict:
    base = {
        "targets": ["y"],
        "features": FEATURES,
        "quantile": 0.85,
        "half_life": 6.0,
        "clock": "t",
        "gap_cap": 100.0,
        "weight": "w",
        "max_rows_between_coefs": 1,
    }
    return rp.spec.quantile("m", **(base | kw))


OPTIONS = {
    "plain": {},
    "targets": {"targets": ["y", "y1"]},
    "no refit": {"quantile_refit_rows": 0},
    "refit rows": {"quantile_refit_rows": 60},
    "refit span": {"quantile_refit_span": 70.0},
    "standardize": {"standardize": True},
    "origin": {"fit_intercept": False, "half_life": 4.0},
    "embargo": {"embargo": 3.0},
    "label clock": {"label_clock": "known"},
    "gap cap": {"gap_cap": 2.0},
    "either side of the edge": {"half_life": 9.0},
}


@pytest.mark.parametrize("name", OPTIONS)
def test_chunks_and_saves_change_nothing(name):
    df = _frame()
    spec = _spec(**OPTIONS[name])
    whole = rp.ModelBank([spec]).fit_predict(df)
    bank, parts = rp.ModelBank([spec]), []
    for i in range(0, df.height, 7):
        parts.append(bank.fit_predict(df[i : i + 7]))
        if i % 5 == 0:
            bank = rp.ModelBank.load_bytes(bank.save_bytes(), specs=[spec])
    assert_frame_equal(pl.concat(parts), whole, check_exact=True)
    out = whole["m"].struct.unnest()
    assert out["pred_y"].is_not_null().sum() > 200


@pytest.mark.parametrize("name", ["plain", "no refit", "standardize", "gap cap"])
def test_coef_is_what_the_next_row_is_served_with(name):
    """The level is in the intercept, so a row's prediction is the coefficients
    of the row before applied to it, on either side of the edge and across it."""
    df = _frame()
    out = rp.ModelBank([_spec(**OPTIONS[name])]).fit_predict(df)["m"].struct.unnest()
    pred, coef = out["pred_y"].to_list(), out["coef"].to_list()
    x = df.select(FEATURES).to_numpy()
    checked, last = 0, None
    for t in range(1, df.height):
        # Null on a row of weight 0, which moves nothing.
        last = coef[t - 1] or last
        if pred[t] is None:
            continue
        want = last[0] + float(x[t] @ np.array(last[1:]))
        assert pred[t] == pytest.approx(want, abs=1e-9), t
        checked += 1
    assert checked > 200


def test_a_row_of_weight_zero_is_served_and_teaches_nothing():
    df = _frame()
    spec = _spec()
    whole = rp.ModelBank([spec]).fit_predict(df).with_columns(w=df["w"])
    kept = df.filter(pl.col("w") > 0)
    # On the rows' own clock a row left out leaves its time to the next step,
    # as a row of weight 0 does.
    without = rp.ModelBank([spec]).fit_predict(kept)["m"].struct.field("pred_y")
    served = whole.filter(pl.col("w") > 0)["m"].struct.field("pred_y")
    assert served.is_not_null().sum() > 200
    assert served.is_null().equals(without.is_null())
    np.testing.assert_allclose(served.fill_null(0.0), without.fill_null(0.0), rtol=1e-9)
    zero = whole.filter(pl.col("w") == 0)["m"].struct.field("pred_y")
    # But for the first rows and those just after the clock's gap, where the
    # new rows outweigh the old and are few.
    assert zero.is_not_null().sum() >= zero.len() - 5


@pytest.mark.parametrize("delay", [{"embargo": 3.0}, {"label_clock": "known"}])
def test_a_held_target_is_in_no_level_until_it_is_known(delay):
    """A target moved to 1e6 moves no prediction of a row whose clock is before
    the time it is known, and moves the ones after it."""
    df = _frame()
    row = 250
    p = df["t"].to_numpy()
    known = p[row] + 3.0 if "embargo" in delay else df["known"][row]
    wild = df.with_columns(
        y=pl.when(pl.int_range(pl.len()) == row).then(1e6).otherwise(pl.col("y"))
    )
    a, b = (
        rp.ModelBank([_spec(**delay)]).fit_predict(d)["m"].struct.field("pred_y").to_list()
        for d in (df, wild)
    )
    apart = [t for t in range(df.height) if a[t] != b[t]]
    first = int(np.argmax(p >= known))
    assert apart and apart[0] >= first
    assert apart[0] <= first + 2


def test_a_child_shrinks_toward_the_quantile_its_parent_serves():
    """``ewridge`` with ``prior_from`` a quantile spec reads the parent's
    ``coef``: under a prior that outweighs its rows it predicts what the parent
    does, level included."""
    df = _frame().with_columns(w=1.0)
    parent = _spec(max_rows_between_solves=1)
    child = rp.spec.ewridge(
        "c",
        targets=["y"],
        features=FEATURES,
        half_life=6.0,
        clock="t",
        gap_cap=100.0,
        weight="w",
        prior_from="m",
        prior_weight=1e9,
        prior_include_intercept=True,
        max_rows_between_solves=1,
    )
    out = rp.ModelBank([parent, child]).fit_predict(df)
    m = out["m"].struct.field("pred_y").to_numpy()
    c = out["c"].struct.field("pred_y").to_numpy()
    both = np.isfinite(m) & np.isfinite(c)
    assert both.sum() > 350
    np.testing.assert_allclose(c[both], m[both], rtol=0, atol=1e-3)
