"""``hat_classifier``: the Hoeffding adaptive tree classifier through the
bank.

The arithmetic is held in the core (``crates/rheon-core/tests/hat_oracle.rs``
and the module's own tests: river 0.26.1's ``HoeffdingAdaptiveTreeClassifier``
on stationary and drifting streams, the alternates' ownership of their
splits, the swap and prune tests). Here:

- after an abrupt drift the adaptive tree swaps an alternate in and
  recovers, where the Hoeffding tree it extends stays on the old concept;
- the stream contracts: chunk invariance, null labels, zero-weight rows
  (hard rule 9), save and resume to the bit;
- the draws: one seed gives one tree; two seeds or two groups draw apart;
- refusals;
- a second opinion against river's ``HoeffdingAdaptiveTreeClassifier`` on
  the same drifting rows, and its 50-seed grid in the oracle ledger: the
  per-seed difference of the tail accuracy.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from river.tree import HoeffdingAdaptiveTreeClassifier

import ledger
from rheon import polars as rp

TIER = "mixed"

N = 6_000
TAIL = slice(N - 1_000, None)


def _flip_clf(seed: int, n: int = N) -> pl.DataFrame:
    """Two features; the class is the sign of ``x0``, turned over at
    ``n / 2``."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-1.0, 1.0, n)
    x1 = rng.uniform(-1.0, 1.0, n)
    flip = np.arange(n) >= n // 2
    lab = np.where((x0 > 0) ^ flip, "pos", "neg")
    return pl.DataFrame({"x0": x0, "x1": x1, "lab": lab, "w": rng.uniform(0.5, 2.0, n)})


def _clf(**kw) -> dict:
    return rp.spec.hat_classifier(
        "m",
        features=["x0", "x1"],
        label="lab",
        classes=["neg", "pos"],
        grace_period=kw.pop("grace_period", 50.0),
        delta=kw.pop("delta", 1e-4),
        **kw,
    )


def _accuracy(out: pl.Series, df: pl.DataFrame) -> float:
    hit = out.struct.field("class").cast(pl.String)[TAIL] == df["lab"][TAIL]
    return float(hit.mean())  # type: ignore[arg-type]


def test_the_classifier_recovers_from_a_drift_the_hoeffding_tree_does_not():
    df = _flip_clf(1)
    tree = rp.spec.hoeffding_tree_classifier(
        "t",
        features=["x0", "x1"],
        label="lab",
        classes=["neg", "pos"],
        grace_period=50.0,
        delta=1e-4,
    )
    out = rp.ModelBank([_clf(), tree]).fit_predict(df)
    p = out["m"].struct.field("p_neg") + out["m"].struct.field("p_pos")
    np.testing.assert_allclose(p.drop_nulls().to_numpy(), 1.0, atol=1e-12)
    assert out["m"].struct.field("class")[0] is None
    # Measured: 0.996 against the Hoeffding tree's 0.136.
    assert _accuracy(out["m"], df) > 0.95
    assert _accuracy(out["t"], df) < 0.5


def test_chunks_nulls_and_zero_weights_change_nothing():
    df = _flip_clf(3, n=1_200)
    spec = _clf(weight="w", grace_period=30.0)
    values = [None if i % 13 == 4 else v for i, v in enumerate(df["lab"].to_list())]
    df = df.with_columns(pl.Series("lab", values))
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
    df = _flip_clf(4, n=2_000)
    spec = _clf(drift_window_threshold=50)
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 1_123))["m"]
    bank.save(tmp_path / "hat.state")
    rest = rp.ModelBank.load(tmp_path / "hat.state").fit_predict(df.slice(1_123))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)


def test_one_seed_one_tree_and_groups_draw_apart():
    df = _flip_clf(5, n=1_500)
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
    # Without the bootstrap's draws, the seed and the group move nothing.
    d = rp.ModelBank([_clf(seed=3, bootstrap_sampling=False)]).fit_predict(df)["m"]
    e = rp.ModelBank([_clf(seed=4, bootstrap_sampling=False)]).fit_predict(df)["m"]
    assert d.equals(e, null_equal=True)


def test_refusals():
    with pytest.raises(TypeError, match="label"):
        rp.spec.hat_classifier(
            "m",
            features=["x0"],
            label="lab",
            classes=["a", "b"],
            targets=["y"],  # type: ignore[call-arg]
        )
    with pytest.raises(ValueError, match="half_life"):
        _clf(half_life=50.0)
    with pytest.raises(ValueError, match="classes"):
        rp.spec.hat_classifier("m", features=["x0"], label="lab", classes=["only"])
    with pytest.raises(ValueError, match="adwin_delta"):
        _clf(adwin_delta=0.0)
    with pytest.raises(ValueError, match="max_state_bytes"):
        _clf(max_state_bytes=500)
    df = _flip_clf(6, n=20).with_columns(lab=pl.lit("other"))
    with pytest.raises(ValueError, match="other"):
        rp.ModelBank([_clf()]).fit_predict(df)


SEEDS = range(6)


def _river_clf_accuracy(df: pl.DataFrame, seed: int) -> float:
    model = HoeffdingAdaptiveTreeClassifier(grace_period=50, delta=1e-4, seed=seed)
    hits = []
    for i, row in enumerate(df.select("x0", "x1", "lab").iter_rows()):
        x = {"x0": row[0], "x1": row[1]}
        if i >= N - 1_000:
            hits.append(model.predict_one(x) == row[2])
        model.learn_one(x, row[2])
    return float(np.mean(hits))


def test_the_classifier_matches_or_beats_rivers_after_a_drift():
    ours, theirs = [], []
    for seed in SEEDS:
        df = _flip_clf(100 + seed)
        ours.append(_accuracy(rp.ModelBank([_clf(seed=seed)]).fit_predict(df)["m"], df))
        theirs.append(_river_clf_accuracy(df, seed))
    # Measured over 12 seeds: 0.9990 against river's 0.9988.
    assert np.mean(ours) >= np.mean(theirs) - 0.01, (ours, theirs)


GRID_SEEDS = tuple(range(50))


def _ours(seed: int) -> float:
    df = _flip_clf(1_000 + seed)
    return _accuracy(rp.ModelBank([_clf(seed=seed)]).fit_predict(df)["m"], df)


ledger.guard("river_parity", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid against river HoeffdingAdaptiveTreeClassifier")
def test_river_parity_50_seed_grid():
    gaps = [_ours(s) - _river_clf_accuracy(_flip_clf(1_000 + s), s) for s in GRID_SEEDS]
    ledger.record("river_parity", "tail_accuracy_minus_rivers", gaps, ideal=0.0)
    # Two trees of independent bootstrap draws: the mean difference is near 0.
    assert float(np.mean(gaps)) > -0.01, np.mean(gaps)
