"""``hat_regressor``: the Hoeffding adaptive regression tree through the
bank.

The arithmetic is held in the core (``crates/rheon-core/tests/hat_oracle.rs``
and the module's own tests: river 0.26.1's ``HoeffdingAdaptiveTreeRegressor``
on stationary and drifting streams, the alternates' ownership of their
splits, the swap and prune tests). Here:

- after an abrupt drift the adaptive tree swaps an alternate in and
  recovers, where the Hoeffding tree it extends stays on the old concept;
- the stream contracts: chunk invariance, null targets, zero-weight rows
  (hard rule 9), save and resume to the bit;
- refusals;
- a second opinion against river's ``HoeffdingAdaptiveTreeRegressor`` on
  the same drifting rows, and its 50-seed grid in the oracle ledger: the
  per-seed relative difference of the tail MAE.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from river.tree import HoeffdingAdaptiveTreeRegressor

import ledger
from rheon import polars as rp

TIER = "mixed"

N = 6_000
TAIL = slice(N - 1_000, None)


def _flip_reg(seed: int, n: int = N) -> pl.DataFrame:
    """A piecewise-linear target whose sign flips at ``n / 2``."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-2.0, 2.0, n)
    x1 = rng.uniform(-2.0, 2.0, n)
    sign = np.where(np.arange(n) < n // 2, 1.0, -1.0)
    y = sign * np.where(x0 > 0, 2.0 + x1, -1.0 - x1) + 0.1 * rng.standard_normal(n)
    return pl.DataFrame({"x0": x0, "x1": x1, "y": y, "w": rng.uniform(0.5, 2.0, n)})


def _reg(**kw) -> dict:
    return rp.spec.hat_regressor(
        "m",
        targets=["y"],
        features=["x0", "x1"],
        grace_period=kw.pop("grace_period", 50.0),
        delta=kw.pop("delta", 1e-4),
        **kw,
    )


def test_the_regressor_recovers_from_a_drift_the_hoeffding_tree_does_not():
    df = _flip_reg(2)
    tree = rp.spec.hoeffding_tree_regressor(
        "t", targets=["y"], features=["x0", "x1"], grace_period=50.0, delta=1e-4
    )
    out = rp.ModelBank([_reg(), tree]).fit_predict(df)
    mae = float(out["m"].struct.field("resid_y")[TAIL].abs().mean())  # type: ignore[arg-type]
    mae_t = float(out["t"].struct.field("resid_y")[TAIL].abs().mean())  # type: ignore[arg-type]
    # Measured: 0.125 against the Hoeffding tree's 0.434.
    assert mae < 0.5 * mae_t, (mae, mae_t)


def test_chunks_nulls_and_zero_weights_change_nothing():
    df = _flip_reg(3, n=1_200)
    spec = _reg(weight="w", grace_period=30.0)
    values = [None if i % 13 == 4 else v for i, v in enumerate(df["y"].to_list())]
    df = df.with_columns(pl.Series("y", values))
    one = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, df.height, 37)])
    assert one.equals(many, null_equal=True)
    # Rows of weight 0, far outside every observer's range, are predicted
    # and move nothing: no leaf, detector or draw.
    zeros = df.head(40).with_columns(x0=pl.lit(1e6), x1=pl.lit(-1e6), w=pl.lit(0.0))
    mixed = pl.concat([df.slice(0, 600), zeros, df.slice(600)])
    got = rp.ModelBank([spec]).fit_predict(mixed)
    assert got.filter(pl.col("w") > 0.0)["m"].equals(one, null_equal=True)


def test_save_and_resume_continue_to_the_bit(tmp_path):
    df = _flip_reg(4, n=2_000)
    spec = _reg(drift_window_threshold=50)
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "hat.state")
    rest = rp.ModelBank.load(tmp_path / "hat.state").fit_predict(df.slice(1_123))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)


def test_refusals():
    with pytest.raises(ValueError, match="half_life"):
        _reg(half_life=50.0)
    with pytest.raises(ValueError, match="switch_significance"):
        _reg(switch_significance=1.0)
    with pytest.raises(ValueError, match="drift_window_threshold"):
        _reg(drift_window_threshold=0)
    with pytest.raises(ValueError, match="leaf_prediction"):
        _reg(leaf_prediction="median")  # type: ignore[arg-type]


SEEDS = range(6)


def _river_reg_mae(df: pl.DataFrame, seed: int) -> float:
    model = HoeffdingAdaptiveTreeRegressor(grace_period=50, delta=1e-4, seed=seed)
    errs = []
    for i, row in enumerate(df.select("x0", "x1", "y").iter_rows()):
        x = {"x0": row[0], "x1": row[1]}
        if i >= N - 1_000:
            errs.append(abs(row[2] - model.predict_one(x)))
        model.learn_one(x, row[2])
    return float(np.mean(errs))


def test_the_regressor_matches_or_beats_rivers_after_a_drift():
    ours, theirs = [], []
    for seed in SEEDS:
        df = _flip_reg(200 + seed)
        out = rp.ModelBank([_reg(seed=seed)]).fit_predict(df)["m"]
        ours.append(float(out.struct.field("resid_y")[TAIL].abs().mean()))  # type: ignore[arg-type]
        theirs.append(_river_reg_mae(df, seed))
    # Measured over 12 seeds: 0.119 against river's 0.177 (river's alternate
    # leaf overwrites the main branch at its first split, so it never swaps).
    assert np.mean(ours) <= 0.8 * np.mean(theirs), (ours, theirs)


GRID_SEEDS = tuple(range(50))


def _ours(seed: int) -> float:
    df = _flip_reg(2_000 + seed)
    out = rp.ModelBank([_reg(seed=seed)]).fit_predict(df)["m"]
    return float(out.struct.field("resid_y")[TAIL].abs().mean())  # type: ignore[arg-type]


ledger.guard("river_parity", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid against river HoeffdingAdaptiveTreeRegressor")
def test_river_parity_50_seed_grid():
    gaps = [_ours(s) / _river_reg_mae(_flip_reg(2_000 + s), s) - 1.0 for s in GRID_SEEDS]
    ledger.record("river_parity", "tail_mae_relative_to_rivers", gaps, ideal=0.0)
    # River's alternate leaf overwrites the main branch at its first split,
    # so it never swaps, and its tail MAE stays above ours.
    assert float(np.mean(gaps)) < -0.1, np.mean(gaps)
