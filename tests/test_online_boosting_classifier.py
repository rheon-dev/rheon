"""``online_boosting_classifier``: online boosting of a base classifier through the bank.

The arithmetic is held in the core: Oza and Russell's boosting, its ADWIN
form and BOLE against river 0.26.1's ``AdaBoostClassifier`` and
``BOLEClassifier`` (``tests/test_second_opinion_ensembles.py``, paired over
50 streams), the calibration against its closed form, and the wrapper's
``weight_sum`` against its base's own recursion
(``crates/rheon-core/tests/model_contract/wired_ensembles.rs``). Here,
through the bank:

- the oracle: ``weight_sum`` is the base's own, run alone as its own spec,
  to the bit, over a decaying base, rows of weight 0, null labels and clock
  gaps;
- boosting trees on a curved boundary classes better than one tree;
- the stream contracts: chunk invariance, null labels, zero-weight rows
  (hard rule 9), save and resume to the bit, one seed one ensemble;
- ``online_boosting`` over a finished spec builds the builder's spec;
- refusals;
- a 50-seed grid in the oracle ledger: the tail error of Oza and Russell's
  boosting on the curved boundary, with river 0.26.1's
  ``AdaBoostClassifier`` over the same tree beside it as a second opinion.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from river import ensemble, tree

import ledger
from rheon import polars as rp

TIER = "mixed"

FEATURES = ["x0", "x1"]
CLASSES = ["down", "up"]
TREE = {"type": "hoeffding_tree_classifier", "grace_period": 50.0}


def _frame(seed: int, n: int = 3_000) -> pl.DataFrame:
    """A curved boundary, ``sin(3 x0) > x1``."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (n, 2))
    up = np.sin(3.0 * x[:, 0]) > x[:, 1]
    return pl.DataFrame(
        {
            "x0": x[:, 0],
            "x1": x[:, 1],
            "lab": np.where(up, "up", "down"),
            "w": rng.uniform(0.5, 2.0, n),
            "t": np.cumsum(np.where(np.arange(n) % 17 == 9, 4.0, 1.0)),
        }
    )


def _boost(base: dict | None = None, **kw) -> dict:
    return rp.spec.online_boosting_classifier(
        "m", features=FEATURES, label="lab", classes=CLASSES, base=base or TREE, **kw
    )


def _err(out: pl.Series, df: pl.DataFrame) -> float:
    got = out.struct.field("class").cast(pl.String).tail(1_000)
    return float((got != df["lab"].tail(1_000)).mean())


def test_weight_sum_is_the_bases_own_to_the_bit():
    df = _frame(1, n=1_500)
    values = [None if i % 11 == 3 else v for i, v in enumerate(df["lab"].to_list())]
    df = df.with_columns(
        pl.Series("lab", values, dtype=pl.String),
        w=pl.when(pl.int_range(pl.len()) % 9 == 4).then(0.0).otherwise(pl.col("w")),
    )
    base = rp.spec.ew_class(
        "base",
        features=FEATURES,
        label="lab",
        classes=CLASSES,
        precision_prior=1e-3,
        clock="t",
        gap_cap=8.0,
        weight="w",
        half_life=80.0,
        min_weight=0.0,
    )
    for method in ("oza", "adwin", "bole"):
        boost = rp.spec.online_boosting({**base, "name": "boost"}, method=method, n_models=4)
        out = rp.ModelBank([base, boost]).fit_predict(df)
        own = out["base"].struct.field("weight_sum")
        got = out["boost"].struct.field("weight_sum")
        assert (got.to_numpy().view(np.uint64) == own.to_numpy().view(np.uint64)).all(), method


def test_boosting_classes_a_curve_better_than_one_tree():
    errs, trees = [], []
    for s in range(3):
        df = _frame(s)
        errs.append(_err(rp.ModelBank([_boost(seed=s)]).fit_predict(df)["m"], df))
        tree = rp.spec.hoeffding_tree_classifier(
            "m", features=FEATURES, label="lab", classes=CLASSES, grace_period=50.0
        )
        trees.append(_err(rp.ModelBank([tree]).fit_predict(df)["m"], df))
    assert np.mean(errs) < np.mean(trees), (errs, trees)


def test_chunks_nulls_and_zero_weights_change_nothing():
    df = _frame(3, n=1_200)
    spec = _boost(method="bole", weight="w", n_models=4)
    values = [None if i % 13 == 4 else v for i, v in enumerate(df["lab"].to_list())]
    df = df.with_columns(pl.Series("lab", values, dtype=pl.String))
    one = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, df.height, 37)])
    assert one.equals(many, null_equal=True)
    zeros = df.head(40).with_columns(x0=pl.lit(1e6), x1=pl.lit(-1e6), w=pl.lit(0.0))
    mixed = pl.concat([df.slice(0, 600), zeros, df.slice(600)])
    got = rp.ModelBank([spec]).fit_predict(mixed)
    assert got.filter(pl.col("w") > 0.0)["m"].equals(one, null_equal=True)


def test_save_and_resume_continue_to_the_bit(tmp_path):
    df, spec = _frame(4), _boost(method="adwin", n_models=4)
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "boost.state")
    rest = rp.ModelBank.load(tmp_path / "boost.state").fit_predict(df.slice(1_123))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)


def test_one_seed_one_ensemble():
    df = _frame(5, n=1_500)
    a = rp.ModelBank([_boost(seed=3)]).fit_predict(df)["m"]
    b = rp.ModelBank([_boost(seed=3)]).fit_predict(df)["m"]
    c = rp.ModelBank([_boost(seed=4)]).fit_predict(df)["m"]
    assert a.equals(b, null_equal=True)
    assert not a.equals(c, null_equal=True)


def test_online_boosting_wraps_a_finished_classifier():
    tree = rp.spec.hoeffding_tree_classifier(
        "m", features=FEATURES, label="lab", classes=CLASSES, grace_period=50.0
    )
    assert rp.spec.online_boosting(tree, method="bole") == _boost(method="bole")
    reg = rp.spec.hoeffding_tree_regressor("r", targets=["y"], features=FEATURES)
    with pytest.raises(ValueError, match="lists no classes"):
        rp.spec.online_boosting(reg)


def test_refusals():
    df = _frame(0, n=50)
    refused = [
        ({"type": "hat_classifier"}, "bootstrap_sampling"),
        ({"type": "arf_classifier"}, "does not hold"),
        ({**TREE, "window_size": 10.0}, "window_size"),
    ]
    for base, says in refused:
        with pytest.raises(ValueError, match=says):
            rp.ModelBank([_boost(base=base)]).fit_predict(df)


# ---------------------------------------------------------------------------
# The oracle ledger

GRID_SEEDS = tuple(range(50))


def _ours(seed: int) -> float:
    df = _frame(5_000 + seed)
    return _err(rp.ModelBank([_boost(seed=seed)]).fit_predict(df)["m"], df)


def _rivers(seed: int) -> float:
    df = _frame(5_000 + seed)
    model = ensemble.AdaBoostClassifier(
        tree.HoeffdingTreeClassifier(grace_period=50), n_models=10, seed=seed
    )
    errs = []
    for i, row in enumerate(df.select(*FEATURES, "lab").iter_rows()):
        x = dict(zip(FEATURES, row[:2], strict=True))
        p = model.predict_one(x)
        if i >= len(df) - 1_000:
            errs.append(float(p != row[2]))
        model.learn_one(x, row[2])
    return float(np.mean(errs))


ledger.guard("curve", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid: tail error on a curve, river AdaBoostClassifier")
def test_curve_50_seed_grid():
    ours = [_ours(s) for s in GRID_SEEDS]
    ledger.record("curve", "tail_error", ours, ideal=0.0)
    rivers = [_rivers(s) for s in GRID_SEEDS]
    # Measured over 10 seeds: 0.035 against river's 0.055, lower on all 10.
    assert np.mean(ours) < np.mean(rivers), (np.mean(ours), np.mean(rivers))
