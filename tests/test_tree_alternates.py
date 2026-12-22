"""Drift adaptation by capped alternate subtrees on ``hoeffding_tree_classifier``
and ``hoeffding_tree_regressor`` (``alternate_share``, ``alternate_delta``,
``switch_significance``, ``emit_n_replaced``; PLAN 735, PLAN 784).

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
    with pytest.raises(ValueError, match="alternate_share"):
        rp.spec.hoeffding_tree_classifier("m", **base, emit_n_replaced=True)
    for key in ("alternate_share", "alternate_delta", "switch_significance"):
        for bad in (0.0, 1.0, -0.5, 1.5, math.nan, math.inf):
            kw: dict[str, Any] = {"alternate_share": 0.25, key: bad}
            with pytest.raises(ValueError, match=key):
                rp.spec.hoeffding_tree_classifier("m", **base, **kw)
    with pytest.raises(ValueError, match="alternate_share"):
        rp.spec.hoeffding_tree_classifier("m", **base, max_state_bytes=4_096, alternate_share=1e-3)

    rbase: dict[str, Any] = dict(targets=["y"], features=["x0", "x1"])
    for key in ("alternate_delta", "switch_significance"):
        with pytest.raises(ValueError, match="alternate_share"):
            rp.spec.hoeffding_tree_regressor("m", **rbase, **{key: 0.01})
    with pytest.raises(ValueError, match="alternate_share"):
        rp.spec.hoeffding_tree_regressor("m", **rbase, emit_n_replaced=True)
    for key in ("alternate_share", "alternate_delta", "switch_significance"):
        for bad in (0.0, 1.0, -0.5, 1.5, math.nan, math.inf):
            kw = {"alternate_share": 0.25, key: bad}
            with pytest.raises(ValueError, match=key):
                rp.spec.hoeffding_tree_regressor("m", **rbase, **kw)
    with pytest.raises(ValueError, match="alternate_share"):
        rp.spec.hoeffding_tree_regressor("m", **rbase, max_state_bytes=16_384, alternate_share=1e-4)


def test_classifier_emit_n_replaced() -> None:
    df = _flip_stream(784, 5_000, weighted=False)
    plain = rp.spec.hoeffding_tree_classifier(
        "m", features=["x0", "x1", "x2"], label="lab", classes=["down", "up"], grace_period=50.0
    )
    b_plain = rp.ModelBank([plain])
    b_plain.fit_predict(df)
    assert b_plain.summary()["n_replaced"][0] is None

    s_off = _spec()
    s_on = _spec(emit_n_replaced=True)
    out_off = rp.ModelBank([s_off]).fit_predict(df)["m"]
    b_on = rp.ModelBank([s_on])
    out_on = b_on.fit_predict(df)["m"]
    assert "n_replaced" not in out_off.struct.fields
    assert out_on.struct.field("n_replaced").dtype == pl.Int64
    assert out_on.struct.field("n_replaced").null_count() == 0
    for f in out_off.struct.fields:
        assert out_off.struct.field(f).equals(out_on.struct.field(f), null_equal=True)
    vals = out_on.struct.field("n_replaced").to_list()
    assert vals[0] == 0 and vals[-1] >= 1 and vals == sorted(vals)
    assert int(b_on.summary()["n_replaced"][0]) >= vals[-1]


def _reg_shift_stream(seed: int, n: int, *, weighted: bool) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 3))
    after = np.arange(n) >= n // 2
    y_before = np.where(x[:, 0] > 0.5, 8.0 + 4.0 * x[:, 1], -6.0 - 3.0 * x[:, 1])
    y_after = np.where(x[:, 1] > 0.5, -7.0 + 3.0 * x[:, 0], 9.0 - 4.0 * x[:, 0])
    y = np.where(after, y_after, y_before) + 0.4 * rng.standard_normal(n)
    w = rng.uniform(0.5, 1.5, size=n) if weighted else np.ones(n)
    return pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2], "y": y, "w": w})


def test_regressor_chunks_save_load_zero_weights_scale_and_emit_n_replaced(tmp_path) -> None:
    df = _reg_shift_stream(784, 6_000, weighted=True)
    plain = rp.spec.hoeffding_tree_regressor(
        "m", targets=["y"], features=["x0", "x1", "x2"], grace_period=50.0, leaf_prediction="mean"
    )
    b_plain = rp.ModelBank([plain])
    o_plain = b_plain.fit_predict(df)["m"]
    assert b_plain.summary()["n_replaced"][0] is None

    spec = rp.spec.hoeffding_tree_regressor(
        "m",
        targets=["y"],
        features=["x0", "x1", "x2"],
        weight="w",
        grace_period=50.0,
        leaf_prediction="mean",
        leaf_interval=0.9,
        alternate_share=0.3,
        emit_n_replaced=True,
    )
    b_whole = rp.ModelBank([spec])
    whole = b_whole.fit_predict(df)["m"]
    after = df.height // 2 + 1_000
    mae_plain = float(o_plain.struct.field("resid_y")[after:].abs().mean())  # type: ignore[arg-type]
    mae_adapt = float(whole.struct.field("resid_y")[after:].abs().mean())  # type: ignore[arg-type]
    assert mae_adapt < 0.5 * mae_plain, (mae_adapt, mae_plain)

    cnt = whole.struct.field("n_replaced_y")
    assert cnt.dtype == pl.Int64 and cnt.null_count() == 0
    vals = cnt.to_list()
    assert vals[0] == 0 and vals[-1] >= 1 and vals == sorted(vals)
    assert int(b_whole.summary()["n_replaced"][0]) >= vals[-1]

    # emit_n_replaced=True does not move leaf_interval or predictions.
    spec_no_cnt = rp.spec.hoeffding_tree_regressor(
        "m",
        targets=["y"],
        features=["x0", "x1", "x2"],
        weight="w",
        grace_period=50.0,
        leaf_prediction="mean",
        leaf_interval=0.9,
        alternate_share=0.3,
    )
    no_cnt = rp.ModelBank([spec_no_cnt]).fit_predict(df)["m"]
    assert "n_replaced_y" not in no_cnt.struct.fields
    for f in no_cnt.struct.fields:
        assert no_cnt.struct.field(f).equals(whole.struct.field(f), null_equal=True)

    # Chunk invariance.
    bank_c = rp.ModelBank([spec])
    chunked = pl.concat(
        [bank_c.fit_predict(df.slice(i, 397))["m"] for i in range(0, df.height, 397)]
    )
    assert whole.equals(chunked, null_equal=True)

    # Mid-stream save/load.
    bank_a = rp.ModelBank([spec])
    p1 = bank_a.fit_predict(df.slice(0, 3_301))["m"]
    path = tmp_path / "htr_alternates.state"
    bank_a.save(path)
    p2 = rp.ModelBank.load(path).fit_predict(df.slice(3_301))["m"]
    assert whole.equals(pl.concat([p1, p2]), null_equal=True)

    # Zero-weight rows move nothing.
    junk = pl.DataFrame({"x0": [9.0], "x1": [-9.0], "x2": [9.0], "y": [999.0], "w": [0.0]})
    parts = []
    for i in range(0, df.height, 101):
        parts += [df.slice(i, 101), junk]
    out_z = rp.ModelBank([spec]).fit_predict(pl.concat(parts))
    assert whole.equals(out_z.filter(pl.col("w") > 0.0)["m"], null_equal=True)

    # Exact power-of-two weight scale invariance under leaf_prediction="mean".
    out_4 = rp.ModelBank([spec]).fit_predict(df.with_columns(pl.col("w") * 4.0))["m"]
    assert whole.struct.field("pred_y").equals(out_4.struct.field("pred_y"), null_equal=True)
    a = whole.struct.field("pred_y").fill_null(np.nan).to_numpy()
    b = out_4.struct.field("pred_y").fill_null(np.nan).to_numpy()
    assert np.array_equal(a.view(np.uint64), b.view(np.uint64))
    assert whole.struct.field("n_replaced_y").equals(out_4.struct.field("n_replaced_y"))

    # Non-dyadic weight scale invariance (guards 1-row 1-ulp denom rounding).
    out_1e3 = rp.ModelBank([spec]).fit_predict(df.with_columns(pl.col("w") * 1e3))["m"]
    c = out_1e3.struct.field("pred_y").fill_null(np.nan).to_numpy()
    np.testing.assert_allclose(a[1:], c[1:], rtol=1e-11, atol=1e-11)
    assert whole.struct.field("n_replaced_y").equals(out_1e3.struct.field("n_replaced_y"))

    # Small min_child_weight frequently creates 1-row leaves where (w*w)/w can
    # round 1 ulp below w under non-dyadic rescaling (seed 20 diverged by 1.38
    # prior to guarding `denom > 8 * eps * n`).
    df_s = _reg_shift_stream(20, 400, weighted=True)
    spec_s = rp.spec.hoeffding_tree_regressor(
        "m",
        targets=["y"],
        features=["x0", "x1", "x2"],
        weight="w",
        grace_period=15.0,
        min_child_weight=1.0,
        leaf_prediction="mean",
        alternate_share=0.35,
        emit_n_replaced=True,
    )
    o1 = rp.ModelBank([spec_s]).fit_predict(df_s)["m"]
    o3 = rp.ModelBank([spec_s]).fit_predict(df_s.with_columns(pl.col("w") * 1e3))["m"]
    p1 = o1.struct.field("pred_y").fill_null(np.nan).to_numpy()
    p3 = o3.struct.field("pred_y").fill_null(np.nan).to_numpy()
    np.testing.assert_allclose(p1[1:], p3[1:], rtol=1e-11, atol=1e-11)
    assert o1.struct.field("n_replaced_y").equals(o3.struct.field("n_replaced_y"))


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


REG_N = 22_000
REG_CHANGE = 12_000
REG_AFTER = 6_000


def _friedman_drift(drift_type: str, seed: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    ds = synth.FriedmanDrift(
        drift_type=drift_type,
        position=(REG_CHANGE, 100_000),
        transition_window=width,
        seed=seed,
    )
    rows = list(ds.take(REG_N))
    xs = np.array([[float(x[k]) for k in sorted(x)] for x, _ in rows])
    ys = np.array([float(y) for _, y in rows])
    return xs, ys


def _river_reg_ae(model: Any, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    ae = np.empty(len(y), dtype=float)
    for i in range(len(y)):
        row = {f"x{j}": float(v) for j, v in enumerate(x[i])}
        ae[i] = abs(float(y[i]) - float(model.predict_one(row)))
        model.learn_one(row, float(y[i]))
    return ae


def _rheon_reg_ae(x: np.ndarray, y: np.ndarray, **kw: Any) -> np.ndarray:
    names = [f"x{j}" for j in range(x.shape[1])]
    frame = pl.DataFrame({n: x[:, j] for j, n in enumerate(names)}).with_columns(y=pl.Series(y))
    spec = rp.spec.hoeffding_tree_regressor(
        "t",
        targets=["y"],
        features=names,
        grace_period=50.0,
        max_state_bytes=2_000_000,
        **kw,
    )
    out = rp.ModelBank([spec]).fit_predict(frame)["t"]
    return out.struct.field("resid_y").abs().fill_null(np.nan).to_numpy()


def _reg_after_change(drift_type: str, seed: int, width: int) -> dict[str, float]:
    x, y = _friedman_drift(drift_type, seed, width)
    aes = {
        "river_hat": _river_reg_ae(
            tree.HoeffdingAdaptiveTreeRegressor(grace_period=50, seed=seed), x, y
        ),
        "river_hat_no_bootstrap": _river_reg_ae(
            tree.HoeffdingAdaptiveTreeRegressor(
                grace_period=50, seed=seed, bootstrap_sampling=False
            ),
            x,
            y,
        ),
        "plain": _rheon_reg_ae(x, y),
        "alternates": _rheon_reg_ae(x, y, alternate_share=0.25),
    }
    lo = REG_CHANGE + width
    hi = min(REG_N, lo + REG_AFTER)
    return {k: float(np.nanmean(v[lo:hi])) for k, v in aes.items()}


def _check_reg(rows: list[dict[str, float]], *, min_gain: float, slack: float) -> None:
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    assert mean["plain"] - mean["alternates"] >= min_gain, mean
    for river in ("river_hat", "river_hat_no_bootstrap"):
        assert mean["alternates"] <= mean[river] + slack, mean


def test_regressor_alternates_recover_friedman_drift_against_rivers_adaptive_tree() -> None:
    """FriedmanDrift global recurring abrupt shift (gra): capped alternates on
    ``hoeffding_tree_regressor`` beat both the plain tree and river's
    ``HoeffdingAdaptiveTreeRegressor`` (with and without bootstrap)."""
    _check_reg([_reg_after_change("gra", seed, 1) for seed in (0, 1)], min_gain=0.15, slack=0.0)


# Measured 5-seed mean MAE on the 6,000 rows after FriedmanDrift:
# gra abrupt:  plain 2.158, alternates 1.929, river_hat 2.169, river_nb 2.134
# gsg abrupt:  plain 1.836, alternates 1.708, river_hat 2.233, river_nb 2.197
# gra gradual: plain 1.764, alternates 1.660, river_hat 1.968, river_nb 1.980
# gsg gradual: plain 1.663, alternates 1.619, river_hat 2.115, river_nb 2.137
REG_CELLS = [
    ("gra", 1, 0.02),
    ("gsg", 1, 0.02),
    ("gra", 2_000, 0.02),
    ("gsg", 2_000, 0.02),
]


@pytest.mark.extended(reason="river's adaptive regression tree on FriedmanDrift, five seeds a cell")
@pytest.mark.parametrize(("drift_type", "width", "slack"), REG_CELLS)
def test_regressor_alternates_against_rivers_adaptive_tree(
    drift_type: str, width: int, slack: float
) -> None:
    _check_reg(
        [_reg_after_change(drift_type, seed, width) for seed in range(5)],
        min_gain=0.0,
        slack=slack,
    )
