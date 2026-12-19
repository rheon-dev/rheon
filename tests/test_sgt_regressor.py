"""``sgt_regressor``: the stochastic gradient tree regressor through the bank.

The arithmetic is held in the core (``crates/rheon-core/tests/sgt_oracle.rs``
and the modules' own tests: the gradient and Hessian statistics and their
merge against two-pass sample moments, the loss change and its F-test
against the paper's equations longhand, river 0.26.1's ``SGTRegressor`` on
piecewise and smooth targets). Here:

- on a piecewise-constant target the tree reaches the noise floor;
- each target is its own tree: a null on one leaves the other alone;
- the stream contracts: chunk invariance, null targets, zero-weight rows
  (hard rule 9), save and resume to the bit;
- refusals;
- a 50-seed grid against river's ``SGTRegressor`` in the oracle ledger, on
  the same piecewise rows with the same quantizer: the per-seed relative
  difference of the tail MAE. Where river's split test keeps its last
  attempt's count across a step of the leaf's value, so its tests come
  further apart each time, it mostly lags; elsewhere the two agree to
  rounding.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from river.tree import SGTRegressor
from river.tree.splitter import DynamicQuantizer

import ledger
from rheon import polars as rp

TIER = "mixed"

N = 2_000
TAIL = slice(500, None)
FEATURES = ["x0", "x1", "x2"]


def _regions(seed: int, n: int = N) -> pl.DataFrame:
    """Four regions of constant level, with uniform noise of MAE 0.05."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (n, 3))
    base = np.where(
        x[:, 0] > 0.0, np.where(x[:, 1] > 0.0, 3.0, 1.0), np.where(x[:, 2] > 0.0, -1.0, -3.0)
    )
    y = base + 0.2 * (rng.uniform(size=n) - 0.5)
    z = np.sin(2.0 * x[:, 0]) + 0.1 * rng.standard_normal(n)
    return pl.DataFrame(
        {"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y, "z": z, "w": rng.uniform(0.5, 2.0, n)}
    )


def _reg(**kw) -> dict:
    return rp.spec.sgt_regressor(
        "m",
        targets=kw.pop("targets", ["y"]),
        features=FEATURES,
        delta=kw.pop("delta", 0.01),
        grace_period=kw.pop("grace_period", 50.0),
        gamma=kw.pop("gamma", 0.5),
        **kw,
    )


def _tail_mae(out: pl.Series, target: str = "y") -> float:
    return float(out.struct.field(f"resid_{target}")[TAIL].abs().mean())  # type: ignore[arg-type]


def test_a_piecewise_target_reaches_the_noise_floor():
    maes = [_tail_mae(rp.ModelBank([_reg()]).fit_predict(_regions(s))["m"]) for s in range(5)]
    # The noise's own MAE is 0.05; measured 0.050 to 0.051.
    assert max(maes) < 0.06, maes


def test_each_target_is_its_own_tree():
    df = _regions(1)
    both = rp.ModelBank([_reg(targets=["y", "z"])]).fit_predict(df)["m"]
    alone = rp.ModelBank([_reg(targets=["y"])]).fit_predict(df)["m"]
    assert both.struct.field("pred_y").equals(alone.struct.field("pred_y"), null_equal=True)
    holed = df.with_columns(z=pl.when(pl.int_range(pl.len()) % 7 == 3).then(None).otherwise("z"))
    got = rp.ModelBank([_reg(targets=["y", "z"])]).fit_predict(holed)["m"]
    assert got.struct.field("pred_y").equals(both.struct.field("pred_y"), null_equal=True)
    assert not got.struct.field("pred_z").equals(both.struct.field("pred_z"), null_equal=True)


def test_chunks_nulls_and_zero_weights_change_nothing():
    df = _regions(3, n=1_200)
    spec = _reg(weight="w", grace_period=30.0)
    values = [None if i % 13 == 4 else v for i, v in enumerate(df["y"].to_list())]
    df = df.with_columns(pl.Series("y", values))
    one = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, df.height, 37)])
    assert one.equals(many, null_equal=True)
    # Rows of weight 0, far outside every bin, are predicted and move
    # nothing: no statistic, bin or feature spread.
    zeros = df.head(40).with_columns(x0=pl.lit(1e6), x1=pl.lit(-1e6), w=pl.lit(0.0))
    mixed = pl.concat([df.slice(0, 600), zeros, df.slice(600)])
    got = rp.ModelBank([spec]).fit_predict(mixed)
    assert got.filter(pl.col("w") > 0.0)["m"].equals(one, null_equal=True)


def test_save_and_resume_continue_to_the_bit(tmp_path):
    df = _regions(4)
    spec = _reg(targets=["y", "z"])
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "sgt.state")
    rest = rp.ModelBank.load(tmp_path / "sgt.state").fit_predict(df.slice(1_123))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)


def test_refusals():
    with pytest.raises(ValueError, match="half_life"):
        _reg(half_life=50.0)
    with pytest.raises(ValueError, match="delta"):
        _reg(delta=1.0)
    with pytest.raises(ValueError, match="lambda_value"):
        _reg(lambda_value=-1.0)
    with pytest.raises(ValueError, match="max_bins"):
        _reg(max_bins=1)
    with pytest.raises(ValueError, match="radius"):
        _reg(radius=0.0)
    with pytest.raises(ValueError, match="max_state_bytes"):
        _reg(max_state_bytes=100)


GRID_SEEDS = tuple(range(50))


def _ours(seed: int) -> float:
    spec = _reg(lambda_value=0.1, radius=0.25, std_prop=0.25)
    return _tail_mae(rp.ModelBank([spec]).fit_predict(_regions(3_000 + seed))["m"])


def _rivers(seed: int) -> float:
    df = _regions(3_000 + seed)
    model = SGTRegressor(
        delta=0.01,
        grace_period=50,
        lambda_value=0.1,
        gamma=0.5,
        feature_quantizer=DynamicQuantizer(radius=0.25, std_prop=0.25),
    )
    errs = []
    for i, row in enumerate(df.select(*FEATURES, "y").iter_rows()):
        x = dict(zip(FEATURES, row[:3], strict=True))
        p = model.predict_one(x)
        if i >= TAIL.start:
            errs.append(abs(row[3] - p))
        model.learn_one(x, row[3])
    return float(np.mean(errs))


ledger.guard("river_parity", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid against river SGTRegressor")
def test_river_parity_50_seed_grid():
    gaps = [_ours(s) / _rivers(s) - 1.0 for s in GRID_SEEDS]
    ledger.record("river_parity", "tail_mae_relative_to_rivers", gaps, ideal=0.0)
    # Equal to rounding on most seeds; where river's tests drift apart, ours
    # is the lower by up to a third, and the other way by at most 0.5%.
    assert float(np.mean(gaps)) < 0.0, np.mean(gaps)
    assert max(gaps) < 0.02, max(gaps)
