"""Drift adaptation by capped alternate subtrees on ``hoeffding_tree_classifier``
(``alternate_share``, ``alternate_delta``, ``switch_significance``; PLAN 735).

Covers:
1. The bank's contracts with alternates on: chunk invariance, a save and load
   mid-stream, zero-weight rows, and an exact power-of-two weight scale.
2. Refusals: the two tests' settings without ``alternate_share``, and each
   setting outside ``(0, 1)``.
3. river's ``HoeffdingAdaptiveTreeClassifier`` (Bifet and Gavaldà's adaptive
   tree, the drift-adapting Hoeffding tree river ships) as the second opinion on
   accuracy after a change of concept in river's own streams, side by side in
   two forms: river's default, and the same with ``bootstrap_sampling=False``.
   The default teaches each node every row at a Poisson(1) weight, which on
   its own lifts accuracy after a change; without it, the comparison is of
   the drift rules alone. The alternates recover what the plain tree loses, at
   least as well as either. The extended tier runs more seeds, gradual drift
   and the SEA and Agrawal streams.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from river import tree
from river.datasets import synth

from rheon import polars as rp

TIER = "mixed"


def _flip_stream(seed: int, n: int, *, weighted: bool) -> pl.DataFrame:
    """Uniform features; the label is ``x0 + x1 > 1`` until mid-stream, then
    ``x1 + x2 < 0.8``, with 10% of labels flipped."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 3))
    after = np.arange(n) >= n // 2
    c = np.where(after, x[:, 1] + x[:, 2] < 0.8, x[:, 0] + x[:, 1] > 1.0)
    c ^= rng.uniform(size=n) < 0.1
    w = rng.uniform(0.5, 1.5, size=n) if weighted else np.ones(n)
    return pl.DataFrame(
        {
            "x0": x[:, 0],
            "x1": x[:, 1],
            "x2": x[:, 2],
            "lab": np.where(c, "up", "down"),
            "w": w,
        }
    )


def _spec(**kw: Any) -> dict[str, Any]:
    return rp.spec.hoeffding_tree_classifier(
        "m",
        features=["x0", "x1", "x2"],
        label="lab",
        classes=["down", "up"],
        grace_period=50.0,
        alternate_share=0.3,
        **kw,
    )


def test_chunks_save_load_zero_weights_and_weight_scale(tmp_path) -> None:
    df = _flip_stream(735, 6_000, weighted=True)
    spec = _spec(weight="w")
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]
    after = df.height // 2 + 1_000
    acc = (whole.struct.field("class").cast(pl.String) == df["lab"])[after:].mean()
    assert acc is not None and float(acc) > 0.85, acc

    bank_c = rp.ModelBank([spec])
    chunked = pl.concat(
        [bank_c.fit_predict(df.slice(i, 397))["m"] for i in range(0, df.height, 397)]
    )
    assert whole.equals(chunked, null_equal=True)

    bank_a = rp.ModelBank([spec])
    p1 = bank_a.fit_predict(df.slice(0, 3_301))["m"]
    path = tmp_path / "alternates.state"
    bank_a.save(path)
    p2 = rp.ModelBank.load(path).fit_predict(df.slice(3_301))["m"]
    assert whole.equals(pl.concat([p1, p2]), null_equal=True)

    junk = pl.DataFrame({"x0": [9.0], "x1": [-9.0], "x2": [9.0], "lab": ["up"], "w": [0.0]})
    parts = []
    for i in range(0, df.height, 101):
        parts += [df.slice(i, 101), junk]
    out_z = rp.ModelBank([spec]).fit_predict(pl.concat(parts))
    assert whole.equals(out_z.filter(pl.col("w") > 0.0)["m"], null_equal=True)

    out_4 = rp.ModelBank([spec]).fit_predict(df.with_columns(pl.col("w") * 4.0))["m"]
    for c in ("down", "up"):
        a = whole.struct.field(f"p_{c}").fill_null(np.nan).to_numpy()
        b = out_4.struct.field(f"p_{c}").fill_null(np.nan).to_numpy()
        np.testing.assert_allclose(a[1:], b[1:], rtol=1e-11, atol=1e-11)


def test_alternate_settings_refusals() -> None:
    base: dict[str, Any] = dict(features=["x0", "x1"], label="lab", classes=["a", "b"])
    for key in ("alternate_delta", "switch_significance"):
        with pytest.raises(ValueError, match="alternate_share"):
            rp.spec.hoeffding_tree_classifier("m", **base, **{key: 0.01})
    for key in ("alternate_share", "alternate_delta", "switch_significance"):
        for bad in (0.0, 1.0, -0.5, 1.5, math.nan, math.inf):
            kw: dict[str, Any] = {"alternate_share": 0.25, key: bad}
            with pytest.raises(ValueError, match=key):
                rp.spec.hoeffding_tree_classifier("m", **base, **kw)
    with pytest.raises(ValueError, match="alternate_share"):
        rp.spec.hoeffding_tree_classifier("m", **base, max_state_bytes=4_096, alternate_share=1e-3)


N = 20_000
CHANGE = 10_000
AFTER = 5_000


def _river_stream(kind: str, seed: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    if kind == "sea":
        a: Any = synth.SEA(variant=0, seed=seed, noise=0.05)
        b: Any = synth.SEA(variant=3, seed=seed + 1_000, noise=0.05)
    elif kind == "stagger":
        a = synth.STAGGER(classification_function=0, seed=seed)
        b = synth.STAGGER(classification_function=2, seed=seed + 1_000)
    else:
        a = synth.Agrawal(classification_function=0, seed=seed, perturbation=0.05)
        b = synth.Agrawal(classification_function=2, seed=seed + 1_000, perturbation=0.05)
    if width == 1:
        # An abrupt change: river's ConceptDriftStream overflows its logistic
        # weight at width 1, so the two streams are joined at the change.
        rows = [*a.take(CHANGE), *b.take(N - CHANGE)]
    else:
        rows = list(
            synth.ConceptDriftStream(
                stream=a, drift_stream=b, seed=seed, position=CHANGE, width=width
            ).take(N)
        )
    xs, ys = [], []
    for x, y in rows:
        xs.append([float(x[k]) for k in sorted(x)])
        ys.append(int(y))
    return np.array(xs), np.array(ys)


def _river_hits(model: Any, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    hits = np.zeros(len(y), dtype=bool)
    for i in range(len(y)):
        row = {f"x{j}": v for j, v in enumerate(x[i])}
        hits[i] = model.predict_one(row) == y[i]
        model.learn_one(row, int(y[i]))
    return hits


def _rheon_hits(x: np.ndarray, y: np.ndarray, **kw: Any) -> np.ndarray:
    names = [f"x{j}" for j in range(x.shape[1])]
    lab = np.where(y == 1, "1", "0")
    frame = pl.DataFrame({n: x[:, j] for j, n in enumerate(names)}).with_columns(lab=pl.Series(lab))
    spec = rp.spec.hoeffding_tree_classifier(
        "t", features=names, label="lab", classes=["0", "1"], **kw
    )
    out = rp.ModelBank([spec]).fit_predict(frame)["t"]
    return (out.struct.field("class").cast(pl.String) == pl.Series(lab)).to_numpy()


def _after_change(kind: str, seed: int, width: int) -> dict[str, float]:
    x, y = _river_stream(kind, seed, width)
    hits = {
        "river_hat": _river_hits(tree.HoeffdingAdaptiveTreeClassifier(seed=seed), x, y),
        "river_hat_no_bootstrap": _river_hits(
            tree.HoeffdingAdaptiveTreeClassifier(seed=seed, bootstrap_sampling=False), x, y
        ),
        "plain": _rheon_hits(x, y),
        "alternates": _rheon_hits(x, y, alternate_share=0.25),
    }
    lo = CHANGE + width
    return {k: float(v[lo : lo + AFTER].mean()) for k, v in hits.items()}


def _check(rows: list[dict[str, float]], *, gain: float, behind: float) -> None:
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    assert mean["alternates"] - mean["plain"] >= gain, mean
    for river in ("river_hat", "river_hat_no_bootstrap"):
        assert mean["alternates"] >= mean[river] - behind, mean


def test_alternates_recover_an_abrupt_change_as_rivers_adaptive_tree_does() -> None:
    """STAGGER's concept moves from one rule of its three features to
    another: the plain tree keeps the old rule's splits (0.24 of the 5,000
    rows after the change right, over these two seeds), the alternates and
    river's adaptive tree recover (0.998; river's 0.971 by default, 0.961
    without its bootstrap)."""
    _check([_after_change("stagger", seed, 1) for seed in (0, 1)], gain=0.5, behind=0.0)


# Mean accuracy over the 5,000 rows after the change, five seeds (measured
# 2026-12-17), the alternates against river's adaptive tree by default and
# without its bootstrap: SEA abrupt +0.032 and +0.014, SEA gradual +0.020 and
# +0.028, Agrawal abrupt +0.051 and +0.244, Agrawal gradual +0.009 and
# +0.032, STAGGER gradual +0.001 and +0.001. Agrawal's abrupt change shows the
# bootstrap's part: river's tree reads 0.876 with it and 0.682 without, as
# its plain tree does (0.677). The 0.01 allowed behind is for a platform's
# last bits, not a measured gap.
CELLS = [
    ("sea", 1, 0.01),
    ("sea", 4_000, 0.01),
    ("agrawal", 1, 0.01),
    ("agrawal", 4_000, 0.01),
    ("stagger", 4_000, 0.01),
]


@pytest.mark.extended(reason="river's adaptive tree on 20,000 rows, five seeds a cell")
@pytest.mark.parametrize(("kind", "width", "behind"), CELLS)
def test_alternates_against_rivers_adaptive_tree(kind: str, width: int, behind: float) -> None:
    _check([_after_change(kind, seed, width) for seed in range(5)], gain=0.0, behind=behind)
