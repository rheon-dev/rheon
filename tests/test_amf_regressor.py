"""``amf_regressor``: the aggregated Mondrian forest regressor through the
bank.

The arithmetic is held in the core (``crates/rheon-core/tests/amf_oracle.rs``
and the module's tests: the Context Tree Weighting recursion against a
brute-force sum over every pruning, river's prediction on fixed rows) and
against river's ``AMFRegressor`` in ``test_second_opinion_amf.py``. Here:

- the default step scale is free of the target's units: rescaling or
  shifting ``y`` rescales or shifts every prediction; river's form is not;
- each target is its own forest: a null on one leaves the other's alone;
- the stream contracts: chunk invariance, zero-weight rows, save and resume
  to the bit;
- refusals;
- a 50-seed grid against river's ``AMFRegressor`` in the oracle ledger, in
  river's form (``step_scale="absolute"``) at the 64 MiB ceiling: the
  per-seed relative difference of the tail MAE on the same rows.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ledger
from rheon import polars as rp

TIER = "mixed"


def _smooth(seed: int, n: int = 800) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 1.0, n)
    x1 = rng.uniform(0.0, 1.0, n)
    y = np.sin(4.0 * x0) + np.cos(3.0 * x1) + 0.1 * rng.standard_normal(n)
    z = x0 * x1 + 0.05 * rng.standard_normal(n)
    return pl.DataFrame({"x0": x0, "x1": x1, "y": y, "z": z, "w": rng.uniform(0.5, 2.0, n)})


def _spec(targets=("y",), **kw) -> dict:
    return rp.spec.amf_regressor("m", targets=list(targets), features=["x0", "x1"], **kw)


def _pred(df: pl.DataFrame, spec: dict, t: str = "y") -> np.ndarray:
    return rp.ModelBank([spec]).fit_predict(df)["m"].struct.field(f"pred_{t}").to_numpy()


@pytest.mark.parametrize("scale", ["residual", "target"])
def test_the_scaled_steps_are_free_of_the_targets_units(scale):
    df = _smooth(1)
    base = _pred(df, _spec(step_scale=scale))
    moved = _pred(df.with_columns(y=pl.col("y") * 40.0 - 7.0), _spec(step_scale=scale))
    np.testing.assert_allclose((moved[1:] + 7.0) / 40.0, base[1:], rtol=1e-9, atol=1e-9)


def test_rivers_form_moves_with_the_targets_units():
    df = _smooth(1)
    base = _pred(df, _spec(step_scale="absolute"))
    moved = _pred(df.with_columns(y=pl.col("y") * 40.0), _spec(step_scale="absolute"))
    assert np.abs(moved[1:] / 40.0 - base[1:]).max() > 1e-3


def test_the_default_beats_rivers_form_on_a_smooth_target():
    df = _smooth(2, n=1500)
    err = {
        s: np.abs(df["y"].to_numpy() - _pred(df, _spec(step_scale=s)))[500:].mean()
        for s in ("residual", "absolute")
    }
    assert err["residual"] < err["absolute"], err


def test_each_target_is_its_own_forest():
    # The cap is shared equally across targets: at 8 MiB no tree here
    # reaches its budget, so the forests do not meet through it.
    df = _smooth(3)
    cap = 1 << 23
    both = rp.ModelBank([_spec(targets=("y", "z"), max_state_bytes=cap)]).fit_predict(df)["m"]
    alone = _pred(df, _spec(targets=("y",), max_state_bytes=cap))
    np.testing.assert_array_equal(both.struct.field("pred_y").to_numpy(), alone)
    holed = df.with_columns(z=pl.when(pl.int_range(pl.len()) % 7 == 3).then(None).otherwise("z"))
    out = rp.ModelBank([_spec(targets=("y", "z"), max_state_bytes=cap)]).fit_predict(holed)["m"]
    np.testing.assert_array_equal(out.struct.field("pred_y").to_numpy(), alone)


def test_chunks_zero_weights_and_resume(tmp_path):
    df = _smooth(4, n=600)
    spec = _spec(targets=("y", "z"), weight="w", n_estimators=4, max_state_bytes=30_000)
    one = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 41))["m"] for i in range(0, df.height, 41)])
    assert one.equals(many, null_equal=True)
    zeros = df.head(30).with_columns(x0=pl.lit(-1e6), y=pl.lit(1e6), w=pl.lit(0.0))
    mixed = pl.concat([df.slice(0, 250), zeros, df.slice(250)])
    got = rp.ModelBank([spec]).fit_predict(mixed)
    assert got.filter(pl.col("w") > 0.0)["m"].equals(one, null_equal=True)
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 333))["m"]
    bank.save(tmp_path / "amf.state")
    rest = rp.ModelBank.load(tmp_path / "amf.state").fit_predict(df.slice(333))["m"]
    assert one.equals(pl.concat([first, rest]), null_equal=True)


def test_refusals():
    with pytest.raises(ValueError, match="half_life"):
        _spec(half_life=50.0)
    with pytest.raises(ValueError, match="step_scale"):
        _spec(step_scale="relative")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_estimators"):
        _spec(n_estimators=0)
    with pytest.raises(ValueError, match="max_nodes"):
        _spec(max_nodes=0)
    _spec(max_state_bytes=64 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="Raise max_total_bytes"):
        rp.ModelBank([_spec(max_state_bytes=(1 << 30) + 1)])
    with pytest.raises(ValueError, match="emit_se_coef"):
        _spec(emit_se_coef=True)


GRID_SEEDS = tuple(range(50))
GRID_ROWS = 1500
CEILING = 1 << 26


def _unit_smooth(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, (GRID_ROWS, 2))
    y = np.sin(4.0 * x[:, 0]) + np.cos(3.0 * x[:, 1])
    y = (y - y.mean()) / y.std() + 0.1 * rng.standard_normal(GRID_ROWS)
    return x, y


def _ours(seed: int) -> np.ndarray:
    x, y = _unit_smooth(seed)
    frame = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y})
    spec = rp.spec.amf_regressor(
        "f",
        targets=["y"],
        features=["x0", "x1"],
        seed=seed,
        step_scale="absolute",
        max_state_bytes=CEILING,
    )
    return rp.fit_predict(frame, [spec]).unnest("f")["pred_y"].to_numpy()


ledger.guard("river_parity", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid against river AMFRegressor")
def test_river_parity_50_seed_grid():
    from river.forest import AMFRegressor

    gaps = []
    for seed in GRID_SEEDS:
        x, y = _unit_smooth(seed)
        model = AMFRegressor(n_estimators=10, step=1.0, seed=seed)
        p = np.empty(GRID_ROWS)
        for i in range(GRID_ROWS):
            row = {"x0": x[i, 0], "x1": x[i, 1]}
            p[i] = model.predict_one(row) if i else 0.0
            model.learn_one(row, float(y[i]))
        ours = np.abs(y[500:] - _ours(seed)[500:]).mean()
        theirs = np.abs(y[500:] - p[500:]).mean()
        gaps.append(float(ours / theirs - 1.0))
    ledger.record("river_parity", "tail_mae_relative_to_rivers", gaps, ideal=0.0)
    assert abs(float(np.mean(gaps))) < 0.04, np.mean(gaps)
