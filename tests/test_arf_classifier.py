"""``arf_classifier``: an adaptive random forest classifier through the bank.

The arithmetic is held in the core (``crates/rheon-core/tests/arf_oracle.rs``
and the module's own tests: the Poisson draws, the feature subsets, the
votes and the detectors against river 0.26.1's ``ARFClassifier``, the cap
and its shrink). Here:

- after the classes swap, the detectors replace the stale trees, and a
  forest without them stays far behind, its trees growing only below the
  old concept's splits;
- on a stationary stream the detectors replace no tree, to the bit: a
  detector acts only on a rise in a tree's error, never on the fall of a
  tree learning;
- the stream contracts: chunk invariance, null labels, zero-weight rows
  (hard rule 9), save and resume to the bit, one seed one forest;
- refusals;
- a 50-seed grid in the oracle ledger: the tail error after the classes
  swap at the defaults, with river 0.26.1's ``ARFClassifier`` at its
  defaults beside it as a second opinion.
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
CLASSES = ["neg", "pos"]
OFF = {"adwin_delta": 0.0, "warning_delta": 0.0}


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
        }
    )


def _clf(**kw) -> dict:
    return rp.spec.arf_classifier("m", features=FEATURES, label="lab", classes=CLASSES, **kw)


def _err(out: pl.Series, df: pl.DataFrame, tail: slice = TAIL) -> float:
    got = out.struct.field("class").cast(pl.String)[tail]
    return float((got != df["lab"][tail]).mean())  # type: ignore[arg-type]


def test_the_detectors_follow_a_change():
    on, off = [], []
    for s in range(5):
        df = _frame(s)
        on.append(_err(rp.ModelBank([_clf(seed=s)]).fit_predict(df)["m"], df))
        off.append(_err(rp.ModelBank([_clf(seed=s, **OFF)]).fit_predict(df)["m"], df))
    # Measured over 10 seeds: 0.043 against 0.31 without detectors. While a
    # leaf past `max_share_to_split` died for good (PLAN 615 as first built),
    # the forest without detectors sat at 0.53.
    assert np.mean(on) < 0.15 and np.mean(off) > 0.2, (on, off)


def test_a_stationary_stream_replaces_no_tree():
    """Each tree's error falls as it learns; a detector that acted on a fall
    would replace trees that are converging. On a stationary stream the
    forest with detectors gives the forest without them, to the bit."""
    for s in range(3):
        df = _frame(s, n=5_000, flip=False)
        on = rp.ModelBank([_clf(seed=s)]).fit_predict(df)["m"]
        off = rp.ModelBank([_clf(seed=s, **OFF)]).fit_predict(df)["m"]
        assert on.equals(off, null_equal=True), s


def test_chunks_nulls_and_zero_weights_change_nothing():
    df = _frame(3, n=1_200)
    spec = _clf(weight="w", n_models=4, grace_period=20.0)
    values = [None if i % 13 == 4 else v for i, v in enumerate(df["lab"].to_list())]
    df = df.with_columns(pl.Series("lab", values, dtype=pl.String))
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
    df, spec = _frame(4), _clf(n_models=4)
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "arf.state")
    rest = rp.ModelBank.load(tmp_path / "arf.state").fit_predict(df.slice(1_123))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)


def test_one_seed_one_forest_and_groups_draw_apart():
    df = _frame(5, n=1_500)
    a = rp.ModelBank([_clf(seed=3)]).fit_predict(df)["m"]
    b = rp.ModelBank([_clf(seed=3)]).fit_predict(df)["m"]
    c = rp.ModelBank([_clf(seed=4)]).fit_predict(df)["m"]
    assert a.equals(b, null_equal=True)
    assert not a.equals(c, null_equal=True)
    two = pl.concat([df.with_columns(g=pl.lit("a")), df.with_columns(g=pl.lit("b"))])
    out = rp.ModelBank([_clf(seed=3, group="g")]).fit_predict(two)
    pa = out.filter(pl.col("g") == "a")["m"].struct.field("p_pos")
    pb = out.filter(pl.col("g") == "b")["m"].struct.field("p_pos")
    assert not pa.equals(pb, null_equal=True)


def test_refusals():
    with pytest.raises(TypeError, match="label"):
        rp.spec.arf_classifier(
            "m",
            features=["x0"],
            label="lab",
            classes=["a", "b"],
            targets=["y"],  # type: ignore[call-arg]
        )
    with pytest.raises(ValueError, match="half_life"):
        _clf(half_life=50.0)
    with pytest.raises(ValueError, match="n_models"):
        _clf(n_models=0)
    with pytest.raises(ValueError, match="max_features"):
        _clf(max_features="half")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="adwin_delta"):
        _clf(adwin_delta=1.0)
    df = _frame(6, n=20).with_columns(lab=pl.lit("other"))
    with pytest.raises(ValueError, match="other"):
        rp.ModelBank([_clf()]).fit_predict(df)


GRID_SEEDS = tuple(range(50))


def _ours(seed: int) -> float:
    df = _frame(5_000 + seed)
    return _err(rp.ModelBank([_clf(seed=seed)]).fit_predict(df)["m"], df)


def _rivers(seed: int) -> float:
    df = _frame(5_000 + seed)
    model = forest.ARFClassifier(seed=seed)
    errs = []
    for i, row in enumerate(df.select(*FEATURES, "lab").iter_rows()):
        x = dict(zip(FEATURES, row[:4], strict=True))
        p = model.predict_one(x)
        if i >= TAIL.start:
            errs.append(float(p != row[4]))
        model.learn_one(x, row[4])
    return float(np.mean(errs))


ledger.guard("flip", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid: tail error after a change, river ARFClassifier")
def test_flip_50_seed_grid():
    ours = [_ours(s) for s in GRID_SEEDS]
    ledger.record("flip", "tail_error_after_a_change", ours, ideal=0.0)
    rivers = [_rivers(s) for s in GRID_SEEDS]
    # Measured over 50 seeds: 0.048 against river's 0.050 on darwin-arm64
    # (0.059 while a leaf past `max_share_to_split` died for good, PLAN 615
    # as first built).
    assert np.mean(ours) <= np.mean(rivers) + 0.01, (np.mean(ours), np.mean(rivers))
