"""``online_bagging_regressor``: online bagging of a base regressor through the bank.

The arithmetic is held in the core: the Poisson draws, the leveraging rules
and the detectors (``crates/rheon-core/src/ensemble/bagging.rs``'s tests),
and the wrapper's ``weight_sum`` against its base's own recursion
(``crates/rheon-core/tests/model_contract/wired_ensembles.rs``). Here,
through the bank:

- the oracle: ``weight_sum`` is the base's own, run alone as its own spec,
  to the bit, over a decaying ``ewridge`` with rows of weight 0, null
  targets and clock gaps;
- after the relationship's sign flips, ADWIN bagging of trees replaces the
  stale members, and plain bagging stays on the old relationship longer;
- the stream contracts: chunk invariance, zero-weight rows (hard rule 9),
  save and resume to the bit, one seed one ensemble;
- ``online_bagging`` over a finished spec builds the builder's spec;
- refusals;
- a 50-seed grid in the oracle ledger: the tail MAE of ADWIN bagging after
  the sign flips, above the noise's own, with river 0.26.1's
  ``BaggingRegressor`` over the same tree beside it as a second opinion
  (river has no ADWIN bagging of regression models).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from river import ensemble, tree

import ledger
from rheon import polars as rp

TIER = "mixed"

N = 4_000
TAIL = slice(3_000, None)
TREE = {"type": "hoeffding_tree_regressor", "grace_period": 50.0}


def _frame(seed: int, n: int = N) -> pl.DataFrame:
    """Two linear pieces split at ``x0 = 0``, their sign flipped halfway."""
    rng = np.random.default_rng(seed)
    x0, x1 = rng.uniform(-2.0, 2.0, (2, n))
    sign = np.where(np.arange(n) < n // 2, 1.0, -1.0)
    y = sign * np.where(x0 > 0.0, 2.0 + x1, -1.0 - x1) + 0.1 * rng.standard_normal(n)
    return pl.DataFrame(
        {
            "x0": x0,
            "x1": x1,
            "y": y,
            "z": x0 - 0.5 * x1 + 0.1 * rng.standard_normal(n),
            "w": rng.uniform(0.5, 2.0, n),
            "t": np.cumsum(np.where(np.arange(n) % 17 == 9, 4.0, 1.0)),
        }
    )


def _bag(base: dict | None = None, **kw) -> dict:
    kw.setdefault("targets", ["y"])
    return rp.spec.online_bagging_regressor("m", features=["x0", "x1"], base=base or TREE, **kw)


def _mae(out: pl.Series, tail: slice = TAIL) -> float:
    return float(out.struct.field("resid_y")[tail].abs().mean())  # type: ignore[arg-type]


def test_weight_sum_is_the_bases_own_to_the_bit():
    """The wrapper reports the stream's weight as its base would alone,
    whatever its members draw: over a decaying ``ewridge`` on a clock with
    gaps, rows of weight 0 and a null target now and then."""
    df = _frame(1, n=1_500).with_columns(
        y=pl.when(pl.int_range(pl.len()) % 11 == 3).then(None).otherwise(pl.col("y")),
        w=pl.when(pl.int_range(pl.len()) % 9 == 4).then(0.0).otherwise(pl.col("w")),
    )
    base = rp.spec.ewridge(
        "base",
        targets=["y", "z"],
        features=["x0", "x1"],
        clock="t",
        gap_cap=8.0,
        weight="w",
        half_life=80.0,
        min_weight=0.0,
    )
    for method in ("oza", "adwin", "leveraging"):
        bag = rp.spec.online_bagging({**base, "name": "bag"}, method=method, n_models=4, seed=3)
        out = rp.ModelBank([base, bag]).fit_predict(df)
        own = out["base"].struct.field("weight_sum")
        got = out["bag"].struct.field("weight_sum")
        assert (got.to_numpy().view(np.uint64) == own.to_numpy().view(np.uint64)).all(), method


def test_the_detectors_follow_a_change():
    on, off = [], []
    for s in range(3):
        df = _frame(s)
        on.append(_mae(rp.ModelBank([_bag(method="adwin", seed=s)]).fit_predict(df)["m"]))
        off.append(_mae(rp.ModelBank([_bag(seed=s)]).fit_predict(df)["m"]))
    assert np.mean(on) < np.mean(off), (on, off)


def test_chunks_and_zero_weights_change_nothing():
    df = _frame(3, n=1_200)
    spec = _bag(method="leveraging", weight="w", n_models=4, aggregation="median")
    one = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, df.height, 37)])
    assert one.equals(many, null_equal=True)
    zeros = df.head(40).with_columns(x0=pl.lit(1e6), x1=pl.lit(-1e6), w=pl.lit(0.0))
    mixed = pl.concat([df.slice(0, 600), zeros, df.slice(600)])
    got = rp.ModelBank([spec]).fit_predict(mixed)
    assert got.filter(pl.col("w") > 0.0)["m"].equals(one, null_equal=True)


def test_save_and_resume_continue_to_the_bit(tmp_path):
    df, spec = _frame(4, n=2_000), _bag(method="adwin", n_models=4)
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "bag.state")
    rest = rp.ModelBank.load(tmp_path / "bag.state").fit_predict(df.slice(1_123))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)


def test_one_seed_one_ensemble():
    df = _frame(5, n=1_500)
    a = rp.ModelBank([_bag(seed=3)]).fit_predict(df)["m"]
    b = rp.ModelBank([_bag(seed=3)]).fit_predict(df)["m"]
    c = rp.ModelBank([_bag(seed=4)]).fit_predict(df)["m"]
    assert a.equals(b, null_equal=True)
    assert not a.equals(c, null_equal=True)


def test_online_bagging_wraps_a_finished_spec():
    tree = rp.spec.hoeffding_tree_regressor(
        "m", targets=["y"], features=["x0", "x1"], grace_period=50.0
    )
    assert rp.spec.online_bagging(tree, method="adwin") == _bag(base=tree["model"], method="adwin")
    with pytest.raises(ValueError, match="calibration"):
        rp.spec.online_bagging(tree, calibration=False)


def test_refusals():
    df = _frame(0, n=50)
    refused = [
        ({"type": "hat_regressor"}, "bootstrap_sampling"),
        ({"type": "arf_regressor"}, "does not hold"),
        ({**TREE, "window_size": 10.0}, "window_size"),
        ({**TREE, "max_state_bytes": 1 << 20}, "max_state_bytes"),
    ]
    for base, says in refused:
        with pytest.raises(ValueError, match=says):
            rp.ModelBank([_bag(base=base)]).fit_predict(df)


def test_a_base_of_one_fit_a_target_is_held_and_one_of_more_refused():
    # The wrapper reads a member's output ``t`` as target ``t``'s, and an
    # ``ewridge`` over a ridge grid or feature sets lays its fits out target
    # by target: its first target's second fit would be read as the second
    # target. One ridge (as a list or not) and one feature set are held. A
    # raw table writes ``feature_sets`` as the pairs a spec saves.
    df = _frame(0, n=50)
    two = {"targets": ["y", "z"], "half_life": 50.0}
    held = [
        {"type": "ewridge", "ridge": 0.1},
        {"type": "ewridge", "ridge": [0.1]},
        {"type": "ewridge", "feature_sets": [["all", ["x0", "x1"]]]},
    ]
    for base in held:
        out = rp.ModelBank([_bag(base=base, **two)]).fit_predict(df)
        assert out.height == df.height, base
    refused = [
        {"type": "ewridge", "ridge": [0.1, 1.0]},
        {"type": "ewridge", "feature_sets": [["a", ["x0"]], ["b", ["x1"]]]},
    ]
    for base in refused:
        with pytest.raises(ValueError, match="one prediction a target"):
            rp.ModelBank([_bag(base=base, **two)]).fit_predict(df)


# ---------------------------------------------------------------------------
# The oracle ledger

GRID_SEEDS = tuple(range(50))
#: The noise's own MAE: ``0.1 * sqrt(2 / pi)``.
NOISE_MAE = 0.1 * float(np.sqrt(2.0 / np.pi))


def _ours(seed: int) -> float:
    # The builder's tree, whose leaves are adaptive, as river's are.
    base = rp.spec.hoeffding_tree_regressor(
        "m", targets=["y"], features=["x0", "x1"], grace_period=50.0
    )["model"]
    out = rp.ModelBank([_bag(base=base, method="adwin", seed=seed)]).fit_predict(
        _frame(5_000 + seed)
    )
    return _mae(out["m"])


def _rivers(seed: int) -> float:
    df = _frame(5_000 + seed)
    model = ensemble.BaggingRegressor(
        tree.HoeffdingTreeRegressor(grace_period=50), n_models=10, seed=seed
    )
    errs = []
    for i, row in enumerate(df.select("x0", "x1", "y").iter_rows()):
        x = {"x0": row[0], "x1": row[1]}
        p = model.predict_one(x)
        if i >= TAIL.start:
            errs.append(abs(row[2] - p))
        model.learn_one(x, row[2])
    return float(np.mean(errs))


ledger.guard("flip", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid: tail MAE after a flip, river BaggingRegressor")
def test_flip_50_seed_grid():
    ours = [_ours(s) for s in GRID_SEEDS]
    ledger.record("flip", "tail_mae_above_the_noise", [v - NOISE_MAE for v in ours], ideal=0.0)
    rivers = [_rivers(s) for s in GRID_SEEDS]
    # Measured over 10 seeds: 0.223 against river's 0.311, lower on all 10.
    assert np.mean(ours) < np.mean(rivers), (np.mean(ours), np.mean(rivers))
