"""``amf_classifier``: the aggregated Mondrian forest classifier through the
bank.

The arithmetic is held in the core (``crates/rheon-core/tests/amf_oracle.rs``
and the module's own tests: the Context Tree Weighting recursion against a
brute-force sum over every pruning, river's predictions on fixed rows) and
against river's ``AMFClassifier`` in ``test_second_opinion_amf.py``. Here:

- a forest learns an interaction no single cut shows, and its probabilities
  are each tree's smoothed counts averaged (they sum to 1 and start at the
  prior);
- the stream contracts: chunk invariance, null labels, zero-weight rows
  (hard rule 9), save and resume to the bit, the cap bounding the state;
- the draws: one seed gives one forest; two seeds or two groups draw apart;
- refusals;
- a 50-seed grid against river's ``AMFClassifier`` in the oracle ledger:
  river's draws are not ours, so the grid holds the per-seed difference of
  the tail log-loss (ours minus river's) on the same rows, at a 64 MiB
  cap, where neither forest's trees are capped.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import ledger
from rheon import polars as rp

TIER = "mixed"


def _xor(seed: int, n: int = 1500) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(-1.0, 1.0, n)
    x1 = rng.uniform(-1.0, 1.0, n)
    lab = np.where(x0 * x1 > 0, "pos", "neg")
    return pl.DataFrame({"x0": x0, "x1": x1, "lab": lab, "w": rng.uniform(0.5, 2.0, n)})


def _spec(**kw) -> dict:
    return rp.spec.amf_classifier(
        "m", features=["x0", "x1"], label="lab", classes=["neg", "pos"], **kw
    )


def test_the_forest_learns_an_interaction_and_its_probabilities_are_a_distribution():
    df = _xor(1)
    out = rp.ModelBank([_spec()]).fit_predict(df)["m"]
    p = out.struct.field("p_neg") + out.struct.field("p_pos")
    np.testing.assert_allclose(p.drop_nulls().to_numpy(), 1.0, atol=1e-12)
    # Row 0 learns nothing before it is predicted: no labeled row yet.
    assert out.struct.field("class")[0] is None
    # Row 1 reads one root that has seen one "pos" or "neg" at dirichlet 0.5:
    # (1 + 0.5) / (1 + 1) for its class.
    first = df["lab"][0]
    assert out.struct.field(f"p_{first}")[1] == pytest.approx(0.75, abs=1e-15)
    tail = (out.struct.field("class").cast(pl.String).tail(500) == df["lab"].tail(500)).mean()
    assert tail is not None and float(tail) > 0.95


def test_chunks_null_labels_and_zero_weights_change_nothing():
    df = _xor(2, n=600)
    labels = [None if i % 13 == 4 else v for i, v in enumerate(df["lab"].to_list())]
    df = df.with_columns(pl.Series("lab", labels))
    spec = _spec(weight="w", n_estimators=4)
    one = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    many = pl.concat([bank.fit_predict(df.slice(i, 37))["m"] for i in range(0, df.height, 37)])
    assert one.equals(many, null_equal=True)
    # Rows of weight 0, far outside every box, are scored and move nothing.
    zeros = df.head(40).with_columns(x0=pl.lit(1e6), x1=pl.lit(-1e6), w=pl.lit(0.0))
    mixed = pl.concat([df.slice(0, 300), zeros, df.slice(300)])
    got = rp.ModelBank([spec]).fit_predict(mixed)
    assert got.filter(pl.col("w") > 0.0)["m"].equals(one, null_equal=True)
    assert got.filter(pl.col("w") == 0.0)["m"].struct.field("class").null_count() == 0


def test_save_and_resume_continue_to_the_bit(tmp_path):
    df = _xor(3, n=900)
    spec = _spec(n_estimators=5, max_state_bytes=20_000)
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df.slice(0, 412))["m"]
    bank.save(tmp_path / "amf.state")
    rest = rp.ModelBank.load(tmp_path / "amf.state").fit_predict(df.slice(412))["m"]
    assert whole.equals(pl.concat([first, rest]), null_equal=True)
    # 20 kB holds 38 nodes of 56 + 16 * 2 + 8 * 2 = 104 bytes a tree,
    # ((20_000 - 64) / 5 - 16) / 104: the trees stop cutting there and go on
    # learning.
    assert (tmp_path / "amf.state").stat().st_size < 3 * 20_000


def test_one_seed_one_forest_and_groups_draw_apart():
    df = _xor(4, n=400)
    a = rp.ModelBank([_spec(seed=3)]).fit_predict(df)["m"]
    b = rp.ModelBank([_spec(seed=3)]).fit_predict(df)["m"]
    c = rp.ModelBank([_spec(seed=4)]).fit_predict(df)["m"]
    assert a.equals(b, null_equal=True)
    assert not a.equals(c, null_equal=True)
    two = pl.concat([df.with_columns(g=pl.lit("a")), df.with_columns(g=pl.lit("b"))])
    out = rp.ModelBank([_spec(seed=3, group="g")]).fit_predict(two)
    pa = out.filter(pl.col("g") == "a")["m"].struct.field("p_pos")
    pb = out.filter(pl.col("g") == "b")["m"].struct.field("p_pos")
    assert not pa.equals(pb, null_equal=True)


def test_refusals():
    with pytest.raises(TypeError, match="label"):
        rp.spec.amf_classifier("m", features=["x0"], label="lab", classes=["a", "b"], targets=["y"])  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="half_life"):
        _spec(half_life=50.0)
    with pytest.raises(ValueError, match="classes"):
        rp.spec.amf_classifier("m", features=["x0"], label="lab", classes=["only"])
    with pytest.raises(ValueError, match="dirichlet"):
        _spec(dirichlet=0.0)
    with pytest.raises(ValueError, match="n_estimators"):
        _spec(n_estimators=0)
    with pytest.raises(ValueError, match="step"):
        _spec(step=float("nan"))
    with pytest.raises(ValueError, match="max_state_bytes"):
        _spec(n_estimators=10, max_state_bytes=500)
    # Past the 64 MiB default a cap is taken; past the bank's total, refused.
    rp.ModelBank([_spec(max_state_bytes=64 * 1024 * 1024 + 1)])
    with pytest.raises(ValueError, match="Raise max_total_bytes"):
        rp.ModelBank([_spec(max_state_bytes=(1 << 30) + 1)])
    rp.ModelBank([_spec(max_state_bytes=(1 << 30) + 1)], max_total_bytes=2 << 30)
    df = _xor(5, n=20).with_columns(lab=pl.lit("other"))
    with pytest.raises(ValueError, match="other"):
        rp.ModelBank([_spec()]).fit_predict(df)


GRID_SEEDS = tuple(range(50))
GRID_ROWS = 1500
CEILING = 1 << 26


def _ball(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, (GRID_ROWS, 3))
    y = (((x - 0.5) ** 2).sum(axis=1) < 0.15).astype(int)
    flip = rng.uniform(size=GRID_ROWS) < 0.05
    y[flip] = 1 - y[flip]
    return x, y


def _tail_log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p[500:], 1e-12, 1.0 - 1e-12)
    t = y[500:]
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1.0 - p)))


def _ours(seed: int) -> np.ndarray:
    x, y = _ball(seed)
    frame = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "lab": y.astype(str)})
    spec = rp.spec.amf_classifier(
        "f",
        features=["x0", "x1", "x2"],
        label="lab",
        classes=["0", "1"],
        seed=seed,
        max_state_bytes=CEILING,
    )
    out = rp.fit_predict(frame, [spec]).unnest("f")
    return out["p_1"].fill_null(0.5).to_numpy()


ledger.guard("river_parity", lambda: [_ours(s) for s in GRID_SEEDS], oracles=["river"])


@pytest.mark.oracle_grid(reason="50-seed grid against river AMFClassifier")
def test_river_parity_50_seed_grid():
    from river.forest import AMFClassifier

    gaps = []
    for seed in GRID_SEEDS:
        x, y = _ball(seed)
        model = AMFClassifier(n_estimators=10, step=1.0, dirichlet=0.5, seed=seed)
        p = np.empty(GRID_ROWS)
        for i in range(GRID_ROWS):
            row = {f"x{j}": x[i, j] for j in range(3)}
            p[i] = model.predict_proba_one(row).get(1, 0.5) if i else 0.5
            model.learn_one(row, int(y[i]))
        gaps.append(_tail_log_loss(_ours(seed), y) - _tail_log_loss(p, y))
    ledger.record("river_parity", "tail_log_loss_minus_rivers", gaps, ideal=0.0)
    # Two forests of independent draws: the mean difference is near 0, each
    # seed's within the spread of one forest's draws.
    assert abs(float(np.mean(gaps))) < 0.01, np.mean(gaps)
