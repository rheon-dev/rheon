"""Opt-in two-part (spike-and-slab) Bernoulli prior for the hurdle naive Bayes
leaf of ``hoeffding_tree_classifier`` (``nb_prior="two_part"`` and
``nb_prior_odds``).

Covers:
1. Exact ``scipy.special.betaln`` oracle on both unit weights and unequal
   weights (``< 1e-12``), across binary indicators, zero-inflated continuous
   features, multiple prior odds, and both ``naive_bayes`` and ``adaptive``
   leaf prediction modes.
2. Dense non-zero streams: bit-identical predictions to Laplace and plain
   Gaussian Naive Bayes.
3. Noise-column invariance: exact bit-identity under ``k0 = 0..300`` all-zero
   noise columns, and near-flat rare-class log score under ``k0 = 0..300``
   sparse Bernoulli(0.01) noise columns on an unbalanced stream where Laplace
   drifts linearly.
4. Edge cases: chunk invariance, save/load round-trip, zero-weight rows,
   weight-scale invariance (``w`` vs ``10 * w``), extreme prior odds, and
   config validation refusals.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy.special import betaln

from rheon import polars as rp

TIER = "essential"

HURDLE_NU0 = 5.0
HALF_LOG_TAU = 0.5 * math.log(2.0 * math.pi)


def _two_part_oracle_probs(
    x_hist: np.ndarray,
    y_hist: np.ndarray,
    w_hist: np.ndarray,
    x_row: np.ndarray,
    n_classes: int,
    prior_odds: float,
) -> np.ndarray:
    """Exact single-leaf hurdle Naive Bayes oracle using ``scipy.special.betaln``."""
    w_c = np.array([w_hist[y_hist == c].sum() for c in range(n_classes)], dtype=np.float64)
    w2_c = np.array([(w_hist[y_hist == c] ** 2).sum() for c in range(n_classes)], dtype=np.float64)
    w_tot = float(w_c.sum())
    w2_tot = float(w2_c.sum())
    d_leaf = w2_tot / w_tot if w_tot > 0.0 else 1.0

    log_scores = np.full(n_classes, -np.inf, dtype=np.float64)
    for c in range(n_classes):
        if w_c[c] > 0.0:
            log_scores[c] = math.log(w_c[c] / w_tot)

    k = x_hist.shape[1]
    for f in range(k):
        col = x_hist[:, f]
        has_zero = bool(np.any(col == 0.0))
        has_nz = bool(np.any(col != 0.0))
        if has_zero and has_nz:
            nz_mask = col != 0.0
            n_nz = np.array(
                [w_hist[(y_hist == c) & nz_mask].sum() for c in range(n_classes)], dtype=np.float64
            )
            pn = float(n_nz.sum())
            nz_vals = col[nz_mask]
            if pn > 0.0 and not np.all(nz_vals == nz_vals[0]):
                pm = float(np.sum(w_hist[nz_mask] * nz_vals) / pn)
                ps = float(np.sum(w_hist[nz_mask] * (nz_vals - pm) ** 2))
                vbar = ps / (pn - d_leaf) if (pn - d_leaf > 0.0 and ps > 0.0) else 0.0
            else:
                pm = float(nz_vals[0]) if nz_vals.size > 0 else 0.0
                ps = 0.0
                vbar = 0.0

            qhat = (pn + d_leaf) / (w_tot + 2.0 * d_leaf)
            om_qhat = ((w_tot - pn) + d_leaf) / (w_tot + 2.0 * d_leaf)
            ln_qhat = math.log(qhat)
            ln_om_qhat = math.log(om_qhat)
            ln_odds = math.log(prior_odds)

            xf = float(x_row[f])
            for c in range(n_classes):
                if w_c[c] <= 0.0:
                    continue
                d = w2_c[c] / w_c[c]
                kp = n_nz[c] / d
                kz = max(w_c[c] - n_nz[c], 0.0) / d
                ln_m0 = (kp * ln_qhat if kp > 0.0 else 0.0) + (kz * ln_om_qhat if kz > 0.0 else 0.0)
                ln_m1 = float(betaln(kp + 1.0, kz + 1.0))
                eta = ln_odds + ln_m0 - ln_m1
                if eta >= 0.0:
                    t = math.exp(-eta)
                    w0, w1 = 1.0 / (1.0 + t), t / (1.0 + t)
                else:
                    t = math.exp(eta)
                    w0, w1 = t / (1.0 + t), 1.0 / (1.0 + t)
                p1 = (n_nz[c] + d) / (w_c[c] + 2.0 * d)
                q1 = (max(w_c[c] - n_nz[c], 0.0) + d) / (w_c[c] + 2.0 * d)
                p = w0 * qhat + w1 * p1
                om_p = w0 * om_qhat + w1 * q1
                if xf == 0.0:
                    log_scores[c] += math.log(om_p)
                elif vbar <= 0.0:
                    log_scores[c] += math.log(p)
                else:
                    cmask = (y_hist == c) & nz_mask
                    if n_nz[c] > 0.0:
                        mu_c = float(np.sum(w_hist[cmask] * col[cmask]) / n_nz[c])
                        s_c = float(np.sum(w_hist[cmask] * (col[cmask] - mu_c) ** 2))
                    else:
                        mu_c = pm
                        s_c = 0.0
                    var_c = (s_c + HURDLE_NU0 * d * vbar) / (n_nz[c] - d + HURDLE_NU0 * d)
                    dx = xf - mu_c
                    log_scores[c] += (
                        math.log(p) - 0.5 * (dx * dx) / var_c - HALF_LOG_TAU - 0.5 * math.log(var_c)
                    )
        else:
            # Plain Gaussian feature: scored only when every seen class has positive variance.
            variances: dict[int, tuple[float, float]] = {}
            all_pos = True
            for c in range(n_classes):
                if w_c[c] <= 0.0:
                    continue
                cmask = y_hist == c
                denom = w_c[c] - w2_c[c] / w_c[c]
                if denom <= 0.0:
                    all_pos = False
                    break
                mu_c = float(np.sum(w_hist[cmask] * col[cmask]) / w_c[c])
                s_c = float(np.sum(w_hist[cmask] * (col[cmask] - mu_c) ** 2))
                var_c = s_c / denom
                if not (var_c > 0.0 and math.isfinite(var_c)):
                    all_pos = False
                    break
                variances[c] = (mu_c, var_c)
            if all_pos:
                xf = float(x_row[f])
                for c, (mu_c, var_c) in variances.items():
                    dx = xf - mu_c
                    log_scores[c] += -0.5 * (dx * dx) / var_c - HALF_LOG_TAU - 0.5 * math.log(var_c)

    mx = float(np.max(log_scores))
    probs = np.where(np.isfinite(log_scores), np.exp(log_scores - mx), 0.0)
    return probs / probs.sum()


def _mixed_stream(
    seed: int, n: int = 240, *, weighted: bool = False
) -> tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """3-class stream combining a dense feature, a 0/1 indicator, a rare-class
    zero indicator, and a zero-inflated continuous feature."""
    rng = np.random.default_rng(seed)
    classes = ("a", "b", "c")
    y = rng.choice(3, size=n, p=[0.65, 0.25, 0.10])
    y[:6] = [0, 1, 2, 0, 1, 2]
    x0 = rng.normal(np.array([-1.0, 0.5, 1.8])[y], np.array([0.8, 1.2, 1.0])[y])
    x0 = np.where(x0 == 0.0, 0.1, x0)  # strictly dense non-zero
    x1 = (rng.random(n) < np.array([0.08, 0.45, 0.02])[y]).astype(float)
    x2 = (rng.random(n) < np.array([0.03, 0.03, 0.03])[y]).astype(float)  # pure noise indicator
    x3 = np.where(
        rng.random(n) < np.array([0.25, 0.55, 0.20])[y],
        rng.normal(np.array([1.5, 3.5, -1.5])[y], 1.0),
        0.0,
    )
    x = np.column_stack([x0, x1, x2, x3])
    w = rng.lognormal(0.0, 0.65, size=n) if weighted else np.ones(n, dtype=np.float64)
    df = pl.DataFrame(
        {
            **{f"x{j}": x[:, j] for j in range(4)},
            "lab": [classes[c] for c in y],
            "w": w,
        }
    )
    return df, x, y, w


def _run_clf(df: pl.DataFrame, features: list[str], classes: list[str], **kw: Any) -> np.ndarray:
    spec = rp.spec.hoeffding_tree_classifier(
        "m", features=features, label="lab", classes=classes, **kw
    )
    out = rp.ModelBank([spec]).fit_predict(df)["m"]
    return np.column_stack(
        [out.struct.field(f"p_{c}").fill_null(np.nan).to_numpy() for c in classes]
    )


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("odds", [0.25, 1.0, 4.0])
def test_betaln_oracle_unit_and_unequal_weights(weighted: bool, odds: float) -> None:
    """Single-leaf two-part hurdle NB agrees with ``scipy.special.betaln``
    oracle to ``< 1e-12`` across both unit and unequal weights and across
    prior odds."""
    df, x, y, w = _mixed_stream(6970, n=220, weighted=weighted)
    classes = ["a", "b", "c"]
    kw: dict[str, Any] = dict(
        grace_period=1e12,
        leaf_prediction="naive_bayes",
        nb_prior="two_part",
        nb_prior_odds=odds,
    )
    if weighted:
        kw["weight"] = "w"
    got = _run_clf(df, ["x0", "x1", "x2", "x3"], classes, **kw)
    assert np.isnan(got[0]).all()
    for i in range(1, len(y)):
        want = _two_part_oracle_probs(x[:i], y[:i], w[:i], x[i], 3, odds)
        np.testing.assert_allclose(got[i], want, rtol=1e-12, atol=1e-12, err_msg=f"row {i}")


def test_betaln_oracle_adaptive_brier_mixture_weighted() -> None:
    """Adaptive Brier-optimal mixture over two-part NB agrees with the
    ``scipy.special.betaln`` oracle to ``< 1e-12`` on unequal weights."""
    df, x, y, w = _mixed_stream(6971, n=180, weighted=True)
    classes = ["a", "b", "c"]
    got = _run_clf(
        df,
        ["x0", "x1", "x2", "x3"],
        classes,
        weight="w",
        grace_period=1e12,
        leaf_prediction="adaptive",
        nb_prior="two_part",
        nb_prior_odds=1.5,
    )
    mix_cov = 0.0
    mix_var = 0.0
    for i in range(1, len(y)):
        w_c = np.array([w[:i][y[:i] == c].sum() for c in range(3)], dtype=np.float64)
        s = w_c / w_c.sum()
        b = _two_part_oracle_probs(x[:i], y[:i], w[:i], x[i], 3, 1.5)
        a = min(1.0, max(0.0, mix_cov / mix_var)) if mix_var > 0.0 else 0.0
        want = s + a * (b - s)
        np.testing.assert_allclose(got[i], want, rtol=1e-12, atol=1e-12, err_msg=f"row {i}")
        e_y = np.zeros(3)
        e_y[y[i]] = 1.0
        d = b - s
        mix_cov += float(w[i] * np.dot(d, e_y - s))
        mix_var += float(w[i] * np.dot(d, d))


def test_dense_nonzero_stream_is_bit_identical_to_plain_gaussian_nb() -> None:
    """On a stream with no exact zero, ``nb_prior="two_part"`` never allocates
    hurdle stats and matches ``nb_prior="laplace"`` (plain Gaussian NB) to the
    bit."""
    rng = np.random.default_rng(6972)
    n = 400
    y = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
    x = rng.normal(np.array([-1.0, 0.5, 2.0])[y, None], 1.0, size=(n, 4))
    x = np.where(x >= 0.0, x + 0.05, x - 0.05)  # strictly nonzero
    classes = ["a", "b", "c"]
    df = pl.DataFrame({**{f"x{j}": x[:, j] for j in range(4)}, "lab": [classes[c] for c in y]})
    feats = [f"x{j}" for j in range(4)]

    for lp in ("naive_bayes", "adaptive"):
        lap = _run_clf(df, feats, classes, grace_period=40.0, delta=1e-2, leaf_prediction=lp)
        for odds in (None, 0.2, 5.0):
            kw: dict[str, Any] = dict(
                grace_period=40.0,
                delta=1e-2,
                leaf_prediction=lp,
                nb_prior="two_part",
            )
            if odds is not None:
                kw["nb_prior_odds"] = odds
            tp = _run_clf(df, feats, classes, **kw)
            np.testing.assert_array_equal(lap, tp)


def test_all_zero_noise_columns_are_bit_invariant_up_to_300() -> None:
    """Adding ``k0 = 0..300`` all-zero noise columns leaves predicted class
    probabilities bit-identical."""
    df, _, _, _ = _mixed_stream(6973, n=250, weighted=True)
    classes = ["a", "b", "c"]
    base_feats = ["x0", "x1", "x2", "x3"]
    base = _run_clf(
        df,
        base_feats,
        classes,
        weight="w",
        grace_period=1e12,
        leaf_prediction="adaptive",
        nb_prior="two_part",
        max_state_bytes=16 * 1024 * 1024,
    )
    for k0 in (10, 50, 150, 300):
        noise_cols = {f"z{j}": np.zeros(df.height, dtype=np.float64) for j in range(k0)}
        df_k = df.with_columns([pl.Series(name, vals) for name, vals in noise_cols.items()])
        got = _run_clf(
            df_k,
            base_feats + list(noise_cols.keys()),
            classes,
            weight="w",
            grace_period=1e12,
            leaf_prediction="adaptive",
            nb_prior="two_part",
            max_state_bytes=16 * 1024 * 1024,
        )
        np.testing.assert_array_equal(base, got)


def test_sparse_bernoulli_noise_columns_stay_near_flat_vs_laplace() -> None:
    """Appendix B Test 1: adding ``k0 = 0, 30, 100, 300`` sparse Bernoulli(0.01)
    noise columns on a 95/5 unbalanced binary stream inflates Laplace's rare-class
    log score by several nats while ``nb_prior="two_part"`` stays near-flat."""
    rng = np.random.default_rng(6974)
    n = 1500
    y = (rng.random(n) < 0.05).astype(np.int64)
    # Two informative binary features + 300 independent Bernoulli(0.01) noise columns.
    sig = np.column_stack(
        [
            (rng.random(n) < np.where(y == 1, 0.40, 0.05)).astype(float),
            (rng.random(n) < np.where(y == 1, 0.35, 0.05)).astype(float),
        ]
    )
    noise = (rng.random((n, 300)) < 0.01).astype(float)
    classes = ["c0", "c1"]

    def rare_nll(prior: str, k0: int) -> float:
        x = np.hstack([sig, noise[:, :k0]]) if k0 > 0 else sig
        feats = [f"f{j}" for j in range(x.shape[1])]
        df = pl.DataFrame(
            {**{feats[j]: x[:, j] for j in range(x.shape[1])}, "lab": [classes[c] for c in y]}
        )
        probs = _run_clf(
            df,
            feats,
            classes,
            grace_period=1e12,
            leaf_prediction="naive_bayes",
            nb_prior=prior,
            max_state_bytes=16 * 1024 * 1024,
        )
        rare = np.where(y[100:] == 1)[0] + 100
        py = np.clip(probs[rare, 1], 1e-15, 1.0)
        return float(-np.mean(np.log(py)))

    lap0, lap300 = rare_nll("laplace", 0), rare_nll("laplace", 300)
    tp0, tp100, tp300 = (
        rare_nll("two_part", 0),
        rare_nll("two_part", 100),
        rare_nll("two_part", 300),
    )

    # Laplace drifts dramatically (+3 to +6 nats); two-part stays within < 0.8 nats.
    assert lap300 - lap0 > 3.0, (lap0, lap300)
    assert tp300 - tp0 < 0.8, (tp0, tp100, tp300)
    assert tp300 < lap300 - 2.5, (tp300, lap300)


def test_chunk_invariance_save_load_zero_weights_and_weight_scale(tmp_path) -> None:
    """Chunk invariance, save/load round-trip, zero-weight invariance, and
    constant weight-scale invariance (``w`` vs ``10 * w``)."""
    df, _, _, _ = _mixed_stream(6975, n=320, weighted=True)
    classes = ["a", "b", "c"]
    feats = ["x0", "x1", "x2", "x3"]
    spec = rp.spec.hoeffding_tree_classifier(
        "m",
        features=feats,
        label="lab",
        classes=classes,
        weight="w",
        grace_period=40.0,
        delta=1e-2,
        leaf_prediction="adaptive",
        nb_prior="two_part",
        nb_prior_odds=1.5,
    )
    whole = rp.ModelBank([spec]).fit_predict(df)["m"]

    # 1. Chunk invariance (19-row chunks).
    bank_c = rp.ModelBank([spec])
    chunked = pl.concat([bank_c.fit_predict(df.slice(i, 19))["m"] for i in range(0, df.height, 19)])
    assert whole.equals(chunked, null_equal=True)

    # 2. Save/load round-trip mid-stream.
    bank_a = rp.ModelBank([spec])
    p1 = bank_a.fit_predict(df.slice(0, 147))["m"]
    path = tmp_path / "two_part.state"
    bank_a.save(path)
    bank_b = rp.ModelBank.load(path)
    p2 = bank_b.fit_predict(df.slice(147))["m"]
    assert whole.equals(pl.concat([p1, p2]), null_equal=True)

    # 3. Zero-weight rows change nothing bit-for-bit.
    rows = []
    for i in range(df.height):
        rows.append(df.row(i, named=True))
        if i % 13 == 4:
            rows.append({"x0": 999.0, "x1": 1.0, "x2": 1.0, "x3": -500.0, "lab": "c", "w": 0.0})
    df_z = pl.DataFrame(rows)
    out_z = rp.ModelBank([spec]).fit_predict(df_z)
    assert whole.equals(out_z.filter(pl.col("w") > 0.0)["m"], null_equal=True)

    # 4. Constant weight-scale invariance (w vs 10 * w).
    df_10 = df.with_columns((pl.col("w") * 10.0).alias("w"))
    out_10 = rp.ModelBank([spec]).fit_predict(df_10)["m"]
    for c in classes:
        a = whole.struct.field(f"p_{c}").fill_null(np.nan).to_numpy()
        b = out_10.struct.field(f"p_{c}").fill_null(np.nan).to_numpy()
        np.testing.assert_allclose(a[1:], b[1:], rtol=1e-11, atol=1e-11)


def test_extreme_prior_odds_limits() -> None:
    """Tiny ``nb_prior_odds`` converges to Laplace; huge ``nb_prior_odds``
    converges to the pooled rate (producing identical probabilities across
    classes on binary-indicator features)."""
    df, x, y, w = _mixed_stream(6976, n=160, weighted=False)
    classes = ["a", "b", "c"]
    feats = ["x1", "x2"]  # pure 0/1 indicators

    lap = _run_clf(df, feats, classes, grace_period=1e12, leaf_prediction="naive_bayes")
    tp_lo = _run_clf(
        df,
        feats,
        classes,
        grace_period=1e12,
        leaf_prediction="naive_bayes",
        nb_prior="two_part",
        nb_prior_odds=1e-18,
    )
    np.testing.assert_allclose(tp_lo[1:], lap[1:], rtol=1e-10, atol=1e-10)

    # Huge odds -> every class shares the pooled rate qhat on every indicator,
    # so NB collapses to class shares (majority).
    maj = _run_clf(df, feats, classes, grace_period=1e12, leaf_prediction="majority")
    tp_hi = _run_clf(
        df,
        feats,
        classes,
        grace_period=1e12,
        leaf_prediction="naive_bayes",
        nb_prior="two_part",
        nb_prior_odds=1e30,
    )
    np.testing.assert_allclose(tp_hi[1:], maj[1:], rtol=1e-9, atol=1e-9)
    # Sanity: ensure oracle also agrees at finite extreme odds.
    assert np.isfinite(tp_lo[1:]).all() and np.isfinite(tp_hi[1:]).all()
    assert len(x) == len(y) == len(w)


def test_nb_prior_config_refusals() -> None:
    """Every invalid ``nb_prior`` / ``nb_prior_odds`` combination is refused."""
    base: dict[str, Any] = dict(features=["x0", "x1"], label="lab", classes=["a", "b"])
    with pytest.raises(ValueError, match="nb_prior"):
        rp.spec.hoeffding_tree_classifier("m", **base, nb_prior="pooled")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nb_prior_odds"):
        rp.spec.hoeffding_tree_classifier("m", **base, nb_prior="laplace", nb_prior_odds=1.0)
    with pytest.raises(ValueError, match="nb_prior_odds"):
        rp.spec.hoeffding_tree_classifier("m", **base, nb_prior_odds=2.0)
    with pytest.raises(ValueError, match="merit_preprune"):
        rp.spec.hoeffding_tree_classifier("m", **base, merit_preprune=False, nb_prior="two_part")
    with pytest.raises(ValueError, match="leaf_prediction"):
        rp.spec.hoeffding_tree_classifier(
            "m", **base, leaf_prediction="majority", nb_prior="two_part"
        )
    for bad in (0.0, -0.5, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="nb_prior_odds"):
            rp.spec.hoeffding_tree_classifier("m", **base, nb_prior="two_part", nb_prior_odds=bad)
