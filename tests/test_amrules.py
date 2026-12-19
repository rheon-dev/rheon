"""``amrules``: adaptive model rules through the bank.

The arithmetic is held in the core (``crates/rheon-core/tests/amrules_oracle.rs``
and the module's own tests: the Cantelli anomaly score and the variance
ratio against their equations longhand, river 0.26.1's ``AMRules`` on
piecewise-linear and drifting streams, the anomaly filter against spikes,
the cap and its shrink). Here:

- on a piecewise-linear target the rules learn the pieces, and after an
  abrupt change their detectors drop the stale rules;
- each target is its own rule set: a null on one leaves the other alone;
- the stream contracts: chunk invariance, null targets, zero-weight rows
  (hard rule 9), save and resume to the bit;
- a falling error, a linear rule converging, drops no rule;
- the limits that turn a part off: ``adwin_delta=0`` drops no rule (the
  drift test) and ``anomaly_threshold=-inf`` skips no row;
- refusals;
- a 50-seed grid in the oracle ledger: the tail MAE above the noise's own
  on the two pieces, at the defaults, with river 0.26.1's ``AMRules`` at
  its defaults beside it as a second opinion.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from river import rules

import ledger
from rheon import polars as rp

TIER = "mixed"

N = 2_000
TAIL = slice(600, None)
FEATURES = ["x0", "x1", "x2", "x3"]


def _pieces(seed: int, n: int = N, flip: bool = False) -> pl.DataFrame:
    """Two linear pieces split at ``x0 = 0``, uniform noise of MAE 0.025;
    with ``flip`` the target changes sign halfway."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (n, 4))
    y = np.where(x[:, 0] > 0.0, 2.0 * x[:, 1] - x[:, 2] + 1.5, -1.5 * x[:, 1] + 0.5 * x[:, 2] - 1.5)
    if flip:
        y = np.where(np.arange(n) < n // 2, y, -y)
    y = y + 0.1 * (rng.uniform(size=n) - 0.5)
    z = np.sin(2.0 * x[:, 0]) + 0.1 * rng.standard_normal(n)
    return pl.DataFrame(
        {
            **{f: x[:, j] for j, f in enumerate(FEATURES)},
            "y": y,
            "z": z,
            "w": rng.uniform(0.5, 2.0, n),
        }
    )


def _rules(**kw) -> dict:
    return rp.spec.amrules(
        "m",
        targets=kw.pop("targets", ["y"]),
        features=FEATURES,
        n_min=kw.pop("n_min", 50.0),
        delta=kw.pop("delta", 0.01),
        **kw,
    )


def _tail_mae(out: pl.Series, target: str = "y", tail: slice = TAIL) -> float:
    return float(out.struct.field(f"resid_{target}")[tail].abs().mean())  # type: ignore[arg-type]


def test_the_rules_learn_the_pieces_and_drop_them_after_a_change():
    still = [_tail_mae(rp.ModelBank([_rules()]).fit_predict(_pieces(s))["m"]) for s in range(5)]
    # Measured: 0.30 to 0.48 on these seeds; one linear fit of all rows
    # leaves 1.06 to 1.12.
    assert max(still) < 0.6, still
    # A ridge consequent forgets nothing: only dropping a rule follows the
    # change, so the tail just after it tells the detectors on from off.
    n = 3_000
    tail = slice(n // 2 + 400, None)
    on, off = [], []
    for s in range(5):
        df = _pieces(10 + s, n=n, flip=True)
        on.append(
            _tail_mae(rp.ModelBank([_rules(pred_model="ridge")]).fit_predict(df)["m"], tail=tail)
        )
        spec = _rules(pred_model="ridge", adwin_delta=0.0)
        off.append(_tail_mae(rp.ModelBank([spec]).fit_predict(df)["m"], tail=tail))
    # Measured: 0.52 against 0.68, a ratio of 0.76.
    assert np.mean(on) < 0.85 * np.mean(off), (on, off)


def test_a_falling_error_drops_no_rule():
    """A linear rule on 16 features converges over thousands of rows, so its
    error falls; a detector that dropped the rule on that fall would restart
    it forever. On a stationary stream the detectors on match them off."""
    k, n = 16, 20_000
    rng = np.random.default_rng(1)
    x = rng.normal(size=(n, k))
    y = x @ rng.normal(size=k) + 0.1 * rng.normal(size=n)
    feats = [f"x{j}" for j in range(k)]
    df = pl.DataFrame({**{f: x[:, j] for j, f in enumerate(feats)}, "y": y})
    tail = slice(n - 5_000, None)
    on, off = (
        _tail_mae(
            rp.ModelBank([rp.spec.amrules("m", targets=["y"], features=feats, **kw)]).fit_predict(
                df
            )["m"],
            tail=tail,
        )
        for kw in ({}, {"adwin_delta": 0.0})
    )
    # Measured: 0.087 both ways; 0.613 on when a fall dropped the rule.
    assert on < 1.2 * off, (on, off)


def test_each_target_is_its_own_rule_set():
    df = _pieces(1)
    both = rp.ModelBank([_rules(targets=["y", "z"])]).fit_predict(df)["m"]
    alone = rp.ModelBank([_rules(targets=["y"])]).fit_predict(df)["m"]
    assert both.struct.field("pred_y").equals(alone.struct.field("pred_y"), null_equal=True)
    holed = df.with_columns(z=pl.when(pl.int_range(pl.len()) % 7 == 3).then(None).otherwise("z"))
    got = rp.ModelBank([_rules(targets=["y", "z"])]).fit_predict(holed)["m"]
    assert got.struct.field("pred_y").equals(both.struct.field("pred_y"), null_equal=True)
    assert not got.struct.field("pred_z").equals(both.struct.field("pred_z"), null_equal=True)


def test_chunks_nulls_and_zero_weights_change_nothing():
    df = _pieces(3, n=1_200)
    spec = _rules(weight="w", n_min=30.0)
    values = [None if i % 13 == 4 else v for i, v in enumerate(df["y"].to_list())]
    df = df.with_columns(pl.Series("y", values))
    one = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, df.height, 37)])
    assert one.equals(many, null_equal=True)
    # Rows of weight 0, far outside every rule's moments, are predicted and
    # move nothing: no moment, bin, model or detector.
    zeros = df.head(40).with_columns(x0=pl.lit(1e6), x1=pl.lit(-1e6), w=pl.lit(0.0))
    mixed = pl.concat([df.slice(0, 600), zeros, df.slice(600)])
    got = rp.ModelBank([spec]).fit_predict(mixed)
    assert got.filter(pl.col("w") > 0.0)["m"].equals(one, null_equal=True)


def test_save_and_resume_continue_to_the_bit(tmp_path):
    df = _pieces(4)
    spec = _rules(targets=["y", "z"])
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "amrules.state")
    rest = rp.ModelBank.load(tmp_path / "amrules.state").fit_predict(df.slice(1_123))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)


def test_the_limits_turn_a_part_off():
    # Every 20th row a spike far outside the rules' moments. No score is
    # below -inf, nor (the scores being finite) below -1e300: both skip
    # nothing, so they agree to the bit, and the default skips rows.
    df = _pieces(5)
    spike = pl.int_range(pl.len()) % 20 == 19
    spiked = df.with_columns(
        x1=pl.when(spike).then(6.0).otherwise("x1"),
        y=pl.when(spike).then(500.0).otherwise("y"),
    )

    def run(**kw):
        return rp.ModelBank([_rules(**kw)]).fit_predict(spiked)["m"]

    off = run(anomaly_threshold=float("-inf"))
    assert off.equals(run(anomaly_threshold=-1e300), null_equal=True)
    assert not off.equals(run(), null_equal=True)


def test_refusals():
    with pytest.raises(ValueError, match="half_life"):
        _rules(half_life=50.0)
    with pytest.raises(ValueError, match="n_min"):
        _rules(n_min=0.0)
    with pytest.raises(ValueError, match="pred_type"):
        _rules(pred_type="median")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pred_model"):
        _rules(pred_model="lasso")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="adwin_delta"):
        _rules(adwin_delta=1.0)
    with pytest.raises(ValueError, match="anomaly_threshold"):
        _rules(anomaly_threshold=float("nan"))
    with pytest.raises(ValueError, match="max_rules"):
        _rules(max_rules=0)
    with pytest.raises(ValueError, match="max_state_bytes"):
        _rules(max_state_bytes=100)


GRID_SEEDS = tuple(range(50))


#: The noise's own MAE: ``0.1 * |U - 0.5|`` averages ``0.025``.
NOISE_MAE = 0.025


def _ours(seed: int) -> float:
    return _tail_mae(rp.ModelBank([_rules()]).fit_predict(_pieces(5_000 + seed))["m"])


def _rivers(seed: int) -> float:
    df = _pieces(5_000 + seed)
    model = rules.AMRules(n_min=50, delta=0.01)
    errs = []
    for i, row in enumerate(df.select(*FEATURES, "y").iter_rows()):
        x = dict(zip(FEATURES, row[:4], strict=True))
        p = model.predict_one(x)
        if i >= TAIL.start:
            errs.append(abs(row[4] - p))
        model.learn_one(x, row[4])
    return float(np.mean(errs))


ledger.guard("pieces", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid: tail MAE above the noise, river AMRules beside")
def test_pieces_50_seed_grid():
    ours = [_ours(s) for s in GRID_SEEDS]
    ledger.record("pieces", "tail_mae_above_the_noise", [v - NOISE_MAE for v in ours], ideal=0.0)
    rivers = [_rivers(s) for s in GRID_SEEDS]
    # Measured: 0.403 against river's 0.692, lower on 49 of the 50 seeds.
    assert np.mean(ours) < np.mean(rivers), (np.mean(ours), np.mean(rivers))
