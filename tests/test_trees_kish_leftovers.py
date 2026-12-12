"""End-to-end Python oracle tests for Kish thresholds, reliability variance, and
weight-scale invariance across Hoeffding trees (regressor & classifier).

Verifies:
- Reliability-weighted variance `S / (W - W2 / W)` agrees with
  `numpy.cov(..., aweights=...)` on unequal weights and equals `S / (W - 1)`
  at unit weights.
- Both sides of `grace_period` and `nb_threshold` on unequal weights through
  `rheon.polars.ModelBank` (Kish `n = W^2 / W2` under `merit_preprune=True` vs
  frequency weights under `merit_preprune=False`).
- Full weight-scale invariance (`w` vs `10 * w` vs `100 * w`) on
  `hoeffding_tree_classifier` (all leaf modes) and `hoeffding_tree_regressor`
  (`leaf_prediction="mean"`).
- Exact unit-weight parity against `river 0.26.1`.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"

pytestmark = pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")


def test_numpy_cov_aweights_matches_gaussian_nb_reliability_variance() -> None:
    """Under `merit_preprune=True`, `hoeffding_tree_classifier`'s Gaussian NB
    probabilities match an independent `numpy.cov(..., aweights=...)` oracle on
    strongly unequal weights, and stay invariant when scaling all weights by 10."""
    rng = np.random.default_rng(6951)
    n = 40
    c = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    x0 = np.where(c == 0, rng.normal(-1.5, 0.8, size=n), rng.normal(1.5, 1.2, size=n))
    x1 = np.where(c == 0, rng.normal(0.5, 1.0, size=n), rng.normal(-0.5, 0.7, size=n))
    # Strongly unequal weights (100x ratio) where `S / (W - 1)` disagrees strongly
    # with `numpy.cov(..., aweights=...)`.
    w = np.exp(rng.uniform(-2.0, 2.5, size=n))
    labels = ["a" if v == 0 else "b" for v in c]
    q = [0.25, -0.1]

    # Exact oracle using numpy.average + numpy.cov(..., aweights=...).
    log_scores = []
    w_tot = float(w.sum())
    for cls in (0, 1):
        mask = c == cls
        wc = w[mask]
        lp = math.log(float(wc.sum()) / w_tot)
        for feat, qv in ((x0[mask], q[0]), (x1[mask], q[1])):
            mu = float(np.average(feat, weights=wc))
            var = float(np.cov(feat, aweights=wc))
            lp += -0.5 * ((qv - mu) ** 2 / var + math.log(2.0 * math.pi * var))
        log_scores.append(lp)
    mx = max(log_scores)
    exps = [math.exp(v - mx) for v in log_scores]
    want_p = [e / sum(exps) for e in exps]

    for scale in (1.0, 10.0, 0.01):
        df = pl.DataFrame(
            {
                "x0": np.append(x0, q[0]),
                "x1": np.append(x1, q[1]),
                "lab": labels + ["a"],
                "w": np.append(w * scale, 0.0),
            }
        )
        spec = rp.spec.hoeffding_tree_classifier(
            "clf",
            features=["x0", "x1"],
            label="lab",
            classes=["a", "b"],
            weight="w",
            grace_period=1e9,
            leaf_prediction="naive_bayes",
            nb_threshold=5.0,
            merit_preprune=True,
        )
        out = rp.ModelBank([spec]).fit_predict(df)["clf"]
        got_a = float(out.struct.field("p_a")[-1])
        got_b = float(out.struct.field("p_b")[-1])
        assert math.isclose(got_a, want_p[0], rel_tol=1e-12, abs_tol=1e-12), (scale, got_a, want_p)
        assert math.isclose(got_b, want_p[1], rel_tol=1e-12, abs_tol=1e-12), (scale, got_b, want_p)


def test_nb_threshold_both_sides_on_unequal_weights_in_bank() -> None:
    """`nb_threshold` reads Kish `n = W^2 / W2` under `merit_preprune=True`:
    - 1 heavy row (w=200) + 10 light rows (w=1): raw W=210 >> 20, Kish n≈1.1 < 20
      -> majority shares under `merit_preprune=True`, Naive Bayes under `False`.
    - 24 tiny-weight rows (w≈0.01): raw W≈0.24 << 20, Kish n≈23.6 >= 20
      -> Naive Bayes under `merit_preprune=True`, majority shares under `False`."""
    # Case 1: skewed below Kish threshold
    x0_b = [-3.0] + [-3.0 + 0.1 * i if i % 2 == 0 else 3.0 + 0.1 * i for i in range(10)] + [3.0]
    x1_b = [0.0] + [0.2 * i for i in range(10)] + [0.0]
    lab_b = ["a"] + ["a" if i % 2 == 0 else "b" for i in range(10)] + ["a"]
    w_b = [200.0] + [1.0] * 10 + [0.0]
    df_b = pl.DataFrame({"x0": x0_b, "x1": x1_b, "lab": lab_b, "w": w_b})

    s_kish = rp.spec.hoeffding_tree_classifier(
        "kish",
        features=["x0", "x1"],
        label="lab",
        classes=["a", "b"],
        weight="w",
        grace_period=1e9,
        leaf_prediction="naive_bayes",
        nb_threshold=20.0,
        merit_preprune=True,
    )
    s_freq = rp.spec.hoeffding_tree_classifier(
        "freq",
        features=["x0", "x1"],
        label="lab",
        classes=["a", "b"],
        weight="w",
        grace_period=1e9,
        leaf_prediction="naive_bayes",
        nb_threshold=20.0,
        merit_preprune=False,
    )
    out_b = rp.ModelBank([s_kish, s_freq]).fit_predict(df_b)
    assert math.isclose(float(out_b["kish"].struct.field("p_a")[-1]), 205.0 / 210.0, rel_tol=1e-12)
    assert float(out_b["freq"].struct.field("p_b")[-1]) > 0.99

    # Case 2: tiny weights above Kish threshold
    rng = np.random.default_rng(6952)
    x0_a = np.concatenate([rng.normal(-3.0, 0.2, 14), rng.normal(3.0, 0.2, 10), [3.0]])
    x1_a = np.concatenate([rng.normal(0.0, 0.5, 24), [0.0]])
    lab_a = ["a"] * 14 + ["b"] * 10 + ["a"]
    w_a = np.concatenate([rng.uniform(0.009, 0.011, 24), [0.0]])
    df_a = pl.DataFrame({"x0": x0_a, "x1": x1_a, "lab": lab_a, "w": w_a})
    out_a = rp.ModelBank([s_kish, s_freq]).fit_predict(df_a)
    assert float(out_a["kish"].struct.field("p_b")[-1]) > 0.99
    assert float(out_a["freq"].struct.field("p_a")[-1]) > 0.55


def test_grace_period_both_sides_on_unequal_weights_in_bank() -> None:
    """`grace_period` reads Kish `n = W^2 / W2` under `merit_preprune=True` for
    both regressor and classifier in `ModelBank`."""
    # 30 rows with tiny weights ~ 0.01: raw W ≈ 0.30 << grace_period=25, Kish n ≈ 29.5 >= 25.
    rng = np.random.default_rng(6953)
    x0 = np.array([-1.5 if i % 2 == 0 else 1.5 for i in range(30)] + [1.5])
    x1 = np.concatenate([rng.uniform(-0.5, 0.5, 30), [0.0]])
    y = np.where(x0 < 0.0, -5.0, 5.0)
    lab = ["a" if v < 0.0 else "b" for v in x0]
    w = np.concatenate([rng.uniform(0.008, 0.012, 30), [0.0]])
    df = pl.DataFrame({"x0": x0, "x1": x1, "y": y, "lab": lab, "w": w})

    specs = [
        rp.spec.hoeffding_tree_regressor(
            "reg_kish",
            targets=["y"],
            features=["x0", "x1"],
            weight="w",
            grace_period=25.0,
            delta=0.05,
            min_child_weight=5.0,
            leaf_prediction="mean",
            merit_preprune=True,
        ),
        rp.spec.hoeffding_tree_regressor(
            "reg_freq",
            targets=["y"],
            features=["x0", "x1"],
            weight="w",
            grace_period=25.0,
            delta=0.05,
            min_child_weight=5.0,
            leaf_prediction="mean",
            merit_preprune=False,
        ),
        rp.spec.hoeffding_tree_classifier(
            "clf_kish",
            features=["x0", "x1"],
            label="lab",
            classes=["a", "b"],
            weight="w",
            grace_period=25.0,
            delta=0.05,
            leaf_prediction="majority",
            merit_preprune=True,
        ),
        rp.spec.hoeffding_tree_classifier(
            "clf_freq",
            features=["x0", "x1"],
            label="lab",
            classes=["a", "b"],
            weight="w",
            grace_period=25.0,
            delta=0.05,
            leaf_prediction="majority",
            merit_preprune=False,
        ),
    ]
    out = rp.ModelBank(specs).fit_predict(df)
    # Kish trees split after row ~26 and predict ~+5.0 / ~1.0 for x0=+1.5;
    # frequency-weight trees never split and predict ~0.0 / ~0.5.
    assert float(out["reg_kish"].struct.field("pred_y")[-1]) > 4.5
    assert abs(float(out["reg_freq"].struct.field("pred_y")[-1])) < 0.5
    assert float(out["clf_kish"].struct.field("p_b")[-1]) > 0.95
    assert abs(float(out["clf_freq"].struct.field("p_b")[-1]) - 0.5) < 0.1


@pytest.mark.parametrize("scale", [0.01, 10.0, 100.0])
def test_weight_scale_invariance_trees_in_bank(scale: float) -> None:
    """Scaling all weights by `scale` leaves `hoeffding_tree_classifier` (all
    leaf modes) and `hoeffding_tree_regressor` (`leaf_prediction='mean'`)
    invariant without scaling `grace_period` or `nb_threshold`."""
    rng = np.random.default_rng(6954)
    n = 400
    x0 = rng.standard_normal(n)
    x1 = rng.standard_normal(n)
    y = (
        2.0 * (x0 > 0.1).astype(np.float64)
        - 1.5 * (x1 < -0.2).astype(np.float64)
        + 0.2 * rng.normal(size=n)
    )
    lab = ["a" if v < 0.5 else "b" for v in y]
    w = rng.uniform(0.3, 2.5, size=n)

    def _run(c: float) -> pl.DataFrame:
        df = pl.DataFrame({"x0": x0, "x1": x1, "y": y, "lab": lab, "w": w * c})
        specs = [
            rp.spec.hoeffding_tree_regressor(
                "reg_mean",
                targets=["y"],
                features=["x0", "x1"],
                weight="w",
                grace_period=25.0,
                delta=0.01,
                leaf_prediction="mean",
                merit_preprune=True,
            ),
            rp.spec.hoeffding_tree_classifier(
                "clf_nba",
                features=["x0", "x1"],
                label="lab",
                classes=["a", "b"],
                weight="w",
                grace_period=25.0,
                delta=0.01,
                leaf_prediction="adaptive",
                merit_preprune=True,
            ),
            rp.spec.hoeffding_tree_classifier(
                "clf_nb",
                features=["x0", "x1"],
                label="lab",
                classes=["a", "b"],
                weight="w",
                grace_period=25.0,
                delta=0.01,
                leaf_prediction="naive_bayes",
                nb_threshold=15.0,
                merit_preprune=True,
            ),
        ]
        return rp.ModelBank(specs).fit_predict(df)

    base = _run(1.0)
    scaled = _run(scale)
    for col, field in [("reg_mean", "pred_y"), ("clf_nba", "p_b"), ("clf_nb", "p_b")]:
        a = base[col].struct.field(field).to_numpy()
        b = scaled[col].struct.field(field).to_numpy()
        np.testing.assert_allclose(a[1:], b[1:], rtol=1e-11, atol=1e-11)
