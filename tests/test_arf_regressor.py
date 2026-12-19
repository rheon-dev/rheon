"""``arf_regressor``: an adaptive random forest regressor through the bank.

The arithmetic is held in the core (``crates/rheon-core/tests/arf_oracle.rs``
and the module's own tests: the Poisson draws, the feature subsets, the
aggregation and the detectors against river 0.26.1's ``ARFRegressor``, the
cap and its shrink). Here:

- after the target's sign flips, the detectors replace the stale trees,
  and a forest without them stays near the old concept;
- on a stationary stream the detectors cost nothing: a detector acts only
  on a rise in a tree's error, never on the fall of a tree learning;
- the stream contracts: chunk invariance, null targets, zero-weight rows
  (hard rule 9), save and resume to the bit;
- each form of ``max_features``;
- refusals;
- a 50-seed grid in the oracle ledger: the tail MAE above the noise's own
  after the flip at the defaults, with river 0.26.1's ``ARFRegressor`` at
  its defaults beside it as a second opinion.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from river import forest

import ledger
from rheon import polars as rp

TIER = "mixed"

N = 2_000
TAIL = slice(1_300, None)
FEATURES = ["x0", "x1", "x2", "x3"]
OFF = {"adwin_delta": 0.0, "warning_delta": 0.0}


def _frame(seed: int, n: int = N, flip: bool = True) -> pl.DataFrame:
    """Two linear pieces split at ``x0 = 0``; the target's sign flips halfway."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (n, 4))
    y = np.where(x[:, 0] > 0.0, 2.0 * x[:, 1] - x[:, 2] + 1.5, -1.5 * x[:, 1] + 0.5 * x[:, 2] - 1.5)
    if flip:
        y = np.where(np.arange(n) < n // 2, y, -y)
    y = y + 0.1 * (rng.uniform(size=n) - 0.5)
    return pl.DataFrame(
        {**{f: x[:, j] for j, f in enumerate(FEATURES)}, "y": y, "w": rng.uniform(0.5, 2.0, n)}
    )


def _reg(**kw) -> dict:
    return rp.spec.arf_regressor("m", targets=kw.pop("targets", ["y"]), features=FEATURES, **kw)


def _mae(out: pl.Series, tail: slice = TAIL) -> float:
    return float(out.struct.field("resid_y")[tail].abs().mean())  # type: ignore[arg-type]


def test_the_detectors_follow_a_change():
    on, off = [], []
    for s in range(5):
        df = _frame(s)
        on.append(_mae(rp.ModelBank([_reg(seed=s)]).fit_predict(df)["m"]))
        off.append(_mae(rp.ModelBank([_reg(seed=s, **OFF)]).fit_predict(df)["m"]))
    # Measured over 10 seeds: 0.19 against 0.39 without detectors.
    assert np.mean(on) < 0.7 * np.mean(off), (on, off)


def test_a_stationary_stream_costs_nothing():
    """The warning detector may start a background tree on a noisy rise, so
    the forest is not bit for bit the one without detectors; its error is
    the same. Measured over 5 seeds of 5,000 rows: 0.1387 with detectors
    against 0.1395 without."""
    on, off = [], []
    for s in range(3):
        df = _frame(s, n=5_000, flip=False)
        on.append(_mae(rp.ModelBank([_reg(seed=s)]).fit_predict(df)["m"], slice(None)))
        off.append(_mae(rp.ModelBank([_reg(seed=s, **OFF)]).fit_predict(df)["m"], slice(None)))
    assert np.mean(on) < 1.1 * np.mean(off), (on, off)


def test_chunks_nulls_and_zero_weights_change_nothing():
    df = _frame(3, n=1_200)
    spec = _reg(weight="w", n_models=4, grace_period=20.0)
    values = [None if i % 13 == 4 else v for i, v in enumerate(df["y"].to_list())]
    df = df.with_columns(pl.Series("y", values, dtype=pl.Float64))
    one = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, df.height, 37)])
    assert one.equals(many, null_equal=True)
    # Rows of weight 0, far outside every split, are predicted and move
    # nothing: no statistic, draw or detector.
    zeros = df.head(40).with_columns(x0=pl.lit(1e6), x1=pl.lit(-1e6), w=pl.lit(0.0))
    mixed = pl.concat([df.slice(0, 600), zeros, df.slice(600)])
    got = rp.ModelBank([spec]).fit_predict(mixed)
    assert got.filter(pl.col("w") > 0.0)["m"].equals(one, null_equal=True)


def test_save_and_resume_continue_to_the_bit(tmp_path):
    df, spec = _frame(4), _reg(n_models=4)
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "arf.state")
    rest = rp.ModelBank.load(tmp_path / "arf.state").fit_predict(df.slice(1_123))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)


def test_each_form_of_max_features():
    """A count, a share and each word: of four features the share ``0.5``
    is the count ``2``, and ``"all"`` the count ``4``."""
    df = _frame(6, n=1_000)

    def run(m):
        return rp.ModelBank([_reg(max_features=m, seed=1)]).fit_predict(df)["m"]

    assert run(0.5).equals(run(2), null_equal=True)
    assert run("all").equals(run(4), null_equal=True)
    # Each word rounds: sqrt(4) = 2 and log2(4) = 2.
    assert run("sqrt").equals(run(2), null_equal=True)
    assert run("log2").equals(run(2), null_equal=True)
    assert not run(1).equals(run(4), null_equal=True)


def test_refusals():
    with pytest.raises(ValueError, match="half_life"):
        _reg(half_life=50.0)
    with pytest.raises(ValueError, match="lambda_value"):
        _reg(lambda_value=0.0)
    with pytest.raises(ValueError, match="max_features"):
        _reg(max_features="half")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_features"):
        _reg(max_features=1.5)
    with pytest.raises(ValueError, match="aggregation"):
        _reg(aggregation="mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_state_bytes"):
        _reg(max_state_bytes=500)


GRID_SEEDS = tuple(range(50))

#: The noise's own MAE: ``0.1 * |U - 0.5|`` averages ``0.025``.
NOISE_MAE = 0.025


def _ours(seed: int) -> float:
    return _mae(rp.ModelBank([_reg(seed=seed)]).fit_predict(_frame(5_000 + seed))["m"])


def _rivers(seed: int) -> float:
    df = _frame(5_000 + seed)
    model = forest.ARFRegressor(seed=seed)
    errs = []
    for i, row in enumerate(df.select(*FEATURES, "y").iter_rows()):
        x = dict(zip(FEATURES, row[:4], strict=True))
        p = model.predict_one(x)
        if i >= TAIL.start:
            errs.append(abs(row[4] - p))
        model.learn_one(x, row[4])
    return float(np.mean(errs))


ledger.guard("flip", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid: tail MAE after a change, river ARFRegressor")
def test_flip_50_seed_grid():
    ours = [_ours(s) for s in GRID_SEEDS]
    ledger.record("flip", "tail_mae_above_the_noise", [v - NOISE_MAE for v in ours], ideal=0.0)
    rivers = [_rivers(s) for s in GRID_SEEDS]
    # Measured over 10 seeds: 0.19 against river's 0.61, lower on all 10.
    assert np.mean(ours) < np.mean(rivers), (np.mean(ours), np.mean(rivers))
