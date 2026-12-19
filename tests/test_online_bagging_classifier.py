"""``online_bagging_classifier``: online bagging of a base classifier through the bank.

The arithmetic is held in the core: the Poisson draws, the leveraging
rules, the detectors and the pooled read against river 0.26.1's
``BaggingClassifier``, ``ADWINBaggingClassifier`` and
``LeveragingBaggingClassifier`` (``tests/test_second_opinion_ensembles.py``,
paired over 50 streams), the calibration against its closed form
(``crates/rheon-core/tests/ensemble_calibration.rs``), and the wrapper's
``weight_sum`` against its base's own recursion
(``crates/rheon-core/tests/model_contract/wired_ensembles.rs``). Here,
through the bank:

- the oracle: ``weight_sum`` is the base's own, run alone as its own spec,
  to the bit, over a decaying base, rows of weight 0, null labels and clock
  gaps;
- after the classes swap, ADWIN bagging replaces the stale members, and
  plain bagging stays on the old concept;
- the stream contracts: chunk invariance, null labels, zero-weight rows
  (hard rule 9), save and resume to the bit, one seed one ensemble;
- ``online_bagging`` over a finished spec builds the builder's spec;
- refusals;
- a 50-seed grid in the oracle ledger: the tail error of ADWIN bagging
  after the classes swap, with river 0.26.1's ``ADWINBaggingClassifier``
  over the same tree beside it as a second opinion.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from river import ensemble, tree

import ledger
from rheon import polars as rp

TIER = "mixed"

N = 2_000
TAIL = slice(1_300, None)
FEATURES = ["x0", "x1", "x2", "x3"]
CLASSES = ["neg", "pos"]
TREE = {"type": "hoeffding_tree_classifier", "grace_period": 50.0}


def _frame(seed: int, n: int = N, flip: bool = True) -> pl.DataFrame:
    """A linear boundary in two of four features, the classes swapped halfway."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (n, 4))
    c = x[:, 0] + x[:, 1] > 0.0
    if flip:
        c = np.where(np.arange(n) < n // 2, c, ~c)
    return pl.DataFrame(
        {
            **{f: x[:, j] for j, f in enumerate(FEATURES)},
            "lab": np.where(c, "pos", "neg"),
            "w": rng.uniform(0.5, 2.0, n),
            "t": np.cumsum(np.where(np.arange(n) % 17 == 9, 4.0, 1.0)),
        }
    )


def _bag(base: dict | None = None, **kw) -> dict:
    return rp.spec.online_bagging_classifier(
        "m", features=FEATURES, label="lab", classes=CLASSES, base=base or TREE, **kw
    )


def _err(out: pl.Series, df: pl.DataFrame, tail: slice = TAIL) -> float:
    got = out.struct.field("class").cast(pl.String)[tail]
    return float((got != df["lab"][tail]).mean())  # type: ignore[arg-type]


def test_weight_sum_is_the_bases_own_to_the_bit():
    """The wrapper reports the stream's weight as its base would alone,
    whatever its members draw: over a decaying ``ew_class`` on a clock with
    gaps, rows of weight 0 and null labels."""
    df = _frame(1, n=1_500)
    values = [None if i % 11 == 3 else v for i, v in enumerate(df["lab"].to_list())]
    df = df.with_columns(
        pl.Series("lab", values, dtype=pl.String),
        w=pl.when(pl.int_range(pl.len()) % 9 == 4).then(0.0).otherwise(pl.col("w")),
    )
    stream = dict(clock="t", gap_cap=8.0, weight="w", half_life=80.0, min_weight=0.0)
    base = rp.spec.ew_class(
        "base", features=FEATURES, label="lab", classes=CLASSES, precision_prior=1e-3, **stream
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
        on.append(_err(rp.ModelBank([_bag(method="adwin", seed=s)]).fit_predict(df)["m"], df))
        off.append(_err(rp.ModelBank([_bag(seed=s)]).fit_predict(df)["m"], df))
    assert np.mean(on) < np.mean(off), (on, off)


def test_chunks_nulls_and_zero_weights_change_nothing():
    df = _frame(3, n=1_200)
    spec = _bag(method="leveraging", weight="w", n_models=4)
    values = [None if i % 13 == 4 else v for i, v in enumerate(df["lab"].to_list())]
    df = df.with_columns(pl.Series("lab", values, dtype=pl.String))
    one = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, df.height, 37)])
    assert one.equals(many, null_equal=True)
    # Rows of weight 0, far outside every split, are predicted and move
    # nothing: no statistic, draw, detector or calibration.
    zeros = df.head(40).with_columns(x0=pl.lit(1e6), x1=pl.lit(-1e6), w=pl.lit(0.0))
    mixed = pl.concat([df.slice(0, 600), zeros, df.slice(600)])
    got = rp.ModelBank([spec]).fit_predict(mixed)
    assert got.filter(pl.col("w") > 0.0)["m"].equals(one, null_equal=True)


def test_save_and_resume_continue_to_the_bit(tmp_path):
    df, spec = _frame(4), _bag(method="adwin", n_models=4)
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "bag.state")
    rest = rp.ModelBank.load(tmp_path / "bag.state").fit_predict(df.slice(1_123))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)


def test_one_seed_one_ensemble_and_groups_draw_apart():
    df = _frame(5, n=1_500)
    a = rp.ModelBank([_bag(seed=3)]).fit_predict(df)["m"]
    b = rp.ModelBank([_bag(seed=3)]).fit_predict(df)["m"]
    c = rp.ModelBank([_bag(seed=4)]).fit_predict(df)["m"]
    assert a.equals(b, null_equal=True)
    assert not a.equals(c, null_equal=True)
    two = pl.concat([df.with_columns(g=pl.lit("a")), df.with_columns(g=pl.lit("b"))])
    out = rp.ModelBank([_bag(seed=3, group="g")]).fit_predict(two)
    pa = out.filter(pl.col("g") == "a")["m"].struct.field("p_pos")
    pb = out.filter(pl.col("g") == "b")["m"].struct.field("p_pos")
    assert not pa.equals(pb, null_equal=True)


def test_online_bagging_wraps_a_finished_spec():
    tree = rp.spec.hoeffding_tree_classifier(
        "m", features=FEATURES, label="lab", classes=CLASSES, grace_period=50.0
    )
    assert rp.spec.online_bagging(tree, method="adwin") == _bag(method="adwin")
    df = _frame(6, n=800)
    a = rp.ModelBank([rp.spec.online_bagging(tree)]).fit_predict(df)["m"]
    assert a.equals(rp.ModelBank([_bag()]).fit_predict(df)["m"], null_equal=True)


def test_refusals():
    with pytest.raises(TypeError, match="label"):
        rp.spec.online_bagging_classifier(
            "m",
            features=FEATURES,
            label="lab",
            classes=CLASSES,
            base=TREE,
            targets=["lab"],  # type: ignore[call-arg]
        )
    whole = rp.spec.hoeffding_tree_classifier("t", features=FEATURES, label="lab", classes=CLASSES)
    with pytest.raises(ValueError, match="whole spec"):
        _bag(base=whole)
    df = _frame(0, n=50)
    refused = [
        ({"type": "hat_classifier"}, "bootstrap_sampling"),
        ({"type": "arf_classifier"}, "does not hold"),
        ({**TREE, "window_size": 10.0}, "window_size"),
        ({**TREE, "classes": CLASSES}, "classes"),
    ]
    for base, says in refused:
        with pytest.raises(ValueError, match=says):
            rp.ModelBank([_bag(base=base)]).fit_predict(df)
    with pytest.raises(TypeError, match="window_size"):
        _bag(window_size=10.0)


# ---------------------------------------------------------------------------
# The oracle ledger

GRID_SEEDS = tuple(range(50))


def _ours(seed: int) -> float:
    df = _frame(5_000 + seed)
    return _err(rp.ModelBank([_bag(method="adwin", seed=seed)]).fit_predict(df)["m"], df)


def _rivers(seed: int) -> float:
    df = _frame(5_000 + seed)
    model = ensemble.ADWINBaggingClassifier(
        tree.HoeffdingTreeClassifier(grace_period=50), n_models=10, seed=seed
    )
    errs = []
    for i, row in enumerate(df.select(*FEATURES, "lab").iter_rows()):
        x = dict(zip(FEATURES, row[:4], strict=True))
        p = model.predict_one(x)
        if i >= TAIL.start:
            errs.append(float(p != row[4]))
        model.learn_one(x, row[4])
    return float(np.mean(errs))


ledger.guard("flip", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid: tail error after a swap, river ADWIN bagging")
def test_flip_50_seed_grid():
    ours = [_ours(s) for s in GRID_SEEDS]
    ledger.record("flip", "tail_error_after_a_change", ours, ideal=0.0)
    rivers = [_rivers(s) for s in GRID_SEEDS]
    # Measured over 10 seeds: 0.048 against river's 0.550, lower on all 10.
    assert np.mean(ours) < np.mean(rivers), (np.mean(ours), np.mean(rivers))
