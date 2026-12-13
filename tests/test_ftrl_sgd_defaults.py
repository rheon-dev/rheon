"""Tests for FTRL aging prior / scale-free defaults (GLM-01) and SGD decay-matched
learning rate (GLM-03).

Covers FABLE-A F7 (ftrl: aged beta/alpha, unpenalized intercept, standardize=True,
unset l2=0) and FABLE-A F8 (sgd: inv_scaling/power=1/learning_rate=1 under finite
half-life, constant/0.01 without decay), plus pinned defaults and third-party oracles.
"""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
from river import optim
from sklearn.linear_model import SGDRegressor

from rheon import _rheon as native
from rheon import _spec
from rheon import polars as rp

TIER = "mixed"


def _resolved(spec: dict) -> dict:
    return json.loads(native.resolved_defaults(_spec._json(spec)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


# ---------------------------------------------------------------------------
# GLM-01: FTRL aging prior, unpenalized intercept, standardize=True, l2=0
# ---------------------------------------------------------------------------


class TestFtrlDefaultsAndAging:
    def test_ftrl_defaults_are_standardize_true_and_l2_zero(self):
        """Unset `l2` resolves to 0.0 and unset `standardize` to True at every
        half-life; explicit overrides keep their given values and domain errors
        name the parameter."""
        for hl in (100.0, float("inf")):
            spec = rp.spec.ftrl("m", targets=["y"], features=["x0", "x1"], half_life=hl)
            cfg = _resolved(spec)["model"]
            assert cfg["l2"] == 0.0, (hl, cfg)
            assert cfg["standardize"] is True, (hl, cfg)

        old = rp.spec.ftrl(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            half_life=100.0,
            l2=1.0,
            standardize=False,
        )
        old_cfg = _resolved(old)["model"]
        assert old_cfg["l2"] == 1.0
        assert old_cfg["standardize"] is False

        for bad in (-0.1, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="l2"):
                rp.spec.ftrl("m", targets=["y"], features=["x0"], half_life=100.0, l2=bad)

    @pytest.mark.parametrize(
        ("rate", "half_life", "n_rows", "tol"),
        [
            (0.01, 1_000.0, 40_000, 0.003),
            (0.05, 300.0, 30_000, 0.006),
            pytest.param(
                0.01,
                10_000.0,
                60_000,
                0.003,
                marks=pytest.mark.extended(reason="long half-life rare-event stream"),
            ),
            pytest.param(
                0.05,
                1_000.0,
                40_000,
                0.005,
                marks=pytest.mark.extended(reason="further rate/half-life cell"),
            ),
            pytest.param(
                0.05,
                10_000.0,
                60_000,
                0.005,
                marks=pytest.mark.extended(reason="long half-life rare-event stream"),
            ),
        ],
    )
    def test_ftrl_rare_event_calibration_under_decay(self, rate, half_life, n_rows, tol):
        """With the round-0 prior aged and the intercept unpenalized, rare-event
        click rates calibrate within Monte Carlo error where memory holds >= 10
        events (without aging + unpenalized intercept, 1% read ~3-14.5%)."""
        rng = np.random.default_rng(101)
        x = rng.standard_normal(n_rows)
        y = (rng.random(n_rows) < rate).astype(float)
        df = pl.DataFrame({"x0": x, "y": y})
        spec = rp.spec.ftrl(
            "m",
            targets=["y"],
            features=["x0"],
            half_life=half_life,
            min_weight=0.0,
        )
        out = rp.ModelBank([spec]).fit_predict(df)
        p = out["m"].struct.field("pred_y").to_numpy()
        tail_start = max(n_rows // 2, int(6 * half_life))
        if tail_start >= n_rows - 1000:
            tail_start = n_rows // 2
        mean_pred = float(np.mean(p[tail_start:]))
        empirical = float(np.mean(y[tail_start:]))
        assert abs(mean_pred - rate) < tol, (
            f"rate={rate} H={half_life}: mean_pred={mean_pred:.5f}, emp={empirical:.5f}"
        )

    @pytest.mark.parametrize("half_life", [100.0, 1_000.0, float("inf")])
    def test_ftrl_intercept_is_out_of_l1_and_l2(self, half_life):
        """The intercept is excluded from `l1` and `l2` at every half-life, and
        under decay `beta/alpha` ages out so a constant target of 5 settles at 5
        rather than shrinking to 4.65."""
        rng = np.random.default_rng(7)
        n = 5_000
        df = pl.DataFrame({"x0": rng.standard_normal(n), "y": np.full(n, 5.0)})
        spec = rp.spec.ftrl(
            "m",
            targets=["y"],
            features=["x0"],
            loss="squared",
            half_life=half_life,
            l1=50_000.0,
            l2=1_000.0,
            min_weight=0.0,
            coef_every=1,
        )
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(df)
        p = out["m"].struct.field("pred_y").to_numpy()
        # Tail mean matches the true level 5.0 despite huge l1/l2 on the slopes.
        assert abs(float(np.mean(p[-1_000:])) - 5.0) < 0.05
        coefs = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
        assert abs(coefs["intercept"] - 5.0) < 0.05
        # The huge l1 still zeroes the noise slope.
        assert coefs["x0"] == 0.0

    @pytest.mark.parametrize("loss", ["logistic", "squared"])
    @pytest.mark.parametrize("half_life", [500.0, float("inf")])
    def test_ftrl_scale_equivariance_at_defaults(self, loss, half_life):
        """At defaults (`standardize=True, l2=0`), multiplying features by
        arbitrary powers of 10 and shifting them leaves predictions identical
        and scales slopes inversely."""
        rng = np.random.default_rng(19)
        n = 4_000
        z = rng.standard_normal((n, 2))
        eta = 0.4 + 1.2 * z[:, 0] - 0.8 * z[:, 1]
        y = (
            (rng.random(n) < _sigmoid(eta)).astype(float)
            if loss == "logistic"
            else eta + 0.3 * rng.standard_normal(n)
        )

        def run(scales: tuple[float, float], shifts: tuple[float, float]):
            df = pl.DataFrame(
                {
                    "x0": shifts[0] + scales[0] * z[:, 0],
                    "x1": shifts[1] + scales[1] * z[:, 1],
                    "y": y,
                }
            )
            spec = rp.spec.ftrl(
                "m",
                targets=["y"],
                features=["x0", "x1"],
                loss=loss,
                half_life=half_life,
                min_weight=0.0,
            )
            bank = rp.ModelBank([spec])
            out = bank.fit_predict(df)
            pred = out["m"].struct.field("pred_y").to_numpy()
            c = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}
            return pred, np.array([c["x0"] * scales[0], c["x1"] * scales[1]])

        p_base, s_base = run((1.0, 1.0), (0.0, 0.0))
        for scales, shifts in [
            ((1e-3, 1e3), (5.0, -2_000.0)),
            ((0.1, 10.0), (0.0, 0.0)),
            ((1e4, 1e-4), (-100.0, 50.0)),
        ]:
            p_sc, s_sc = run(scales, shifts)
            np.testing.assert_allclose(p_sc, p_base, rtol=1e-7, atol=1e-8)
            np.testing.assert_allclose(s_sc, s_base, rtol=1e-7, atol=1e-8)

    def test_ftrl_decayed_limit_matches_statsmodels_weighted_glm(self):
        """Oracle check (FABLE-A F7): under finite decay at defaults, FTRL
        tracks decayed MLE (`statsmodels.GLM` with `freq_weights = lam^age`),
        whereas an un-aged prior + l2=1 shrunk both intercept and slopes."""
        rng = np.random.default_rng(42)
        n = 15_000
        hl = 1_000.0
        x = rng.standard_normal((n, 2))
        x[:, 0] *= 0.05  # non-unit feature scale
        x[:, 1] *= 20.0
        true_b0, true_b1, true_b2 = -1.5, 20.0, -0.04  # standardized slopes +1.0, -0.8
        eta = true_b0 + true_b1 * x[:, 0] + true_b2 * x[:, 1]
        y = (rng.random(n) < _sigmoid(eta)).astype(float)
        df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "y": y})

        spec = rp.spec.ftrl(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            half_life=hl,
            alpha=0.1,
            min_weight=0.0,
        )
        bank = rp.ModelBank([spec])
        bank.fit(df)
        got = {r["term"]: r["coef"] for r in bank.coef().iter_rows(named=True)}

        lam = 0.5 ** (1.0 / hl)
        age = np.arange(n - 1, -1, -1, dtype=float)
        weights = lam**age
        X_sm = sm.add_constant(x)
        res = sm.GLM(y, X_sm, family=sm.families.Binomial(), freq_weights=weights).fit()
        oracle = res.params

        # Compare in standardized units so all three coordinates are O(1).
        scales = np.array([1.0, 0.05, 20.0])
        got_vec = np.array([got["intercept"], got["x0"], got["x1"]])
        diff = np.abs(got_vec - oracle) * scales
        assert np.max(diff) < 0.15, f"got={got_vec}, oracle={oracle}, scaled_diff={diff}"

    def test_ftrl_half_life_inf_matches_river_with_explicit_intercept_column(self):
        """Oracle check (FABLE-A F7): without decay and with `fit_intercept=False,
        standardize=False` (a manual ones column taking penalties like river),
        FTRL matches `river.optim.FTRLProximal` row for row."""
        rng = np.random.default_rng(13)
        n = 300
        x0 = rng.standard_normal(n)
        x1 = rng.standard_normal(n)
        y = (rng.random(n) < _sigmoid(0.3 + 1.2 * x0 - 0.6 * x1)).astype(float)
        df = pl.DataFrame({"one": np.ones(n), "x0": x0, "x1": x1, "y": y})

        for l2 in (0.0, 1.0):
            spec = rp.spec.ftrl(
                "m",
                targets=["y"],
                features=["one", "x0", "x1"],
                fit_intercept=False,
                standardize=False,
                half_life=float("inf"),
                alpha=0.1,
                beta=1.0,
                l1=0.2,
                l2=l2,
                min_weight=0.0,
                coef_every=1,
            )
            out = rp.ModelBank([spec]).fit_predict(df)
            coef = np.array(out["m"].struct.field("coef").to_list(), dtype=float)
            opt = optim.FTRLProximal(alpha=0.1, beta=1.0, l1=0.2, l2=l2)
            w = {"one": 0.0, "x0": 0.0, "x1": 0.0}
            X = np.column_stack([np.ones(n), x0, x1])
            for t in range(n):
                prev = coef[t - 1] if t > 0 else np.zeros(3)
                p = float(_sigmoid(np.array(X[t] @ prev)))
                g = {k: (p - y[t]) * X[t, i] for i, k in enumerate(("one", "x0", "x1"))}
                w = {k: 0.0 if abs(opt.z[k]) <= 0.2 else v for k, v in w.items()}
                w = opt._step_with_dict(w, g)
                after = np.array(
                    [
                        0.0
                        if abs(opt.z[k]) <= 0.2
                        else -(opt.z[k] - np.sign(opt.z[k]) * 0.2)
                        / ((1.0 + opt.n[k] ** 0.5) / 0.1 + l2)
                        for k in ("one", "x0", "x1")
                    ]
                )
                np.testing.assert_allclose(coef[t], after, atol=1e-12)

    def test_ftrl_gap_preserves_fitted_level_instead_of_collapsing(self):
        """After settling on a constant 5 at `half_life=100`, a 5-half-life gap
        ages `zz` and `prox` together so the fit stays near 5 rather than
        collapsing to ~0.75."""
        n = 5_000
        t = np.arange(n, dtype=float)
        t[-1] = t[-2] + 500.0  # 5-half-life gap before final row
        df = pl.DataFrame({"t": t, "x0": np.zeros(n), "y": np.full(n, 5.0)})
        spec = rp.spec.ftrl(
            "m",
            targets=["y"],
            features=["x0"],
            loss="squared",
            clock="t",
            gap_cap=1_000.0,
            half_life=100.0,
            standardize=False,
            min_weight=0.0,
        )
        bank = rp.ModelBank([spec])
        bank.fit(df)
        b0 = bank.coef().filter(pl.col("term") == "intercept")["coef"][0]
        assert abs(b0 - 5.0) < 0.25, f"intercept collapsed after 5-HL gap: {b0}"

    def test_ftrl_leading_null_targets_do_not_decay_round_zero_prior(self):
        """A target that starts after 500 null rows keeps its round-0 `beta/alpha`
        smoothing just as if it started at row 0."""
        rng = np.random.default_rng(5)
        n_lead = 500
        n_live = 50
        x = rng.standard_normal(n_lead + n_live)
        y_live = (rng.random(n_live) < 0.7).astype(float)
        y_delayed = [None] * n_lead + y_live.tolist()
        df_delayed = pl.DataFrame(
            {"x0": x, "y0": np.zeros(n_lead + n_live), "y1": y_delayed},
            schema={"x0": pl.Float64, "y0": pl.Float64, "y1": pl.Float64},
        )
        df_fresh = pl.DataFrame({"x0": x[n_lead:], "y1": y_live})
        kw = dict(features=["x0"], half_life=50.0, standardize=False, min_weight=0.0)
        p_delayed = (
            rp.ModelBank([rp.spec.ftrl("m", targets=["y0", "y1"], **kw)])
            .fit_predict(df_delayed)["m"]
            .struct.field("pred_y1")
            .to_numpy()[n_lead:]
        )
        p_fresh = (
            rp.ModelBank([rp.spec.ftrl("m", targets=["y1"], **kw)])
            .fit_predict(df_fresh)["m"]
            .struct.field("pred_y1")
            .to_numpy()
        )
        np.testing.assert_allclose(p_delayed, p_fresh, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# GLM-03: SGD decay-matched default rate under finite half-life
# ---------------------------------------------------------------------------


class TestSgdDecayMatchedRate:
    def test_sgd_defaults_resolve_by_decay_and_explicit_overrides(self):
        """Under a finite decay (`half_life` or `lam < 1`) with no `schedule` or
        `learning_rate`, `sgd` resolves to `inv_scaling(power=1), lr=1`; without
        decay (`half_life=inf` or `lam=1`) or with explicit `learning_rate` it
        stays `constant`."""
        for kw in ({"half_life": 100.0}, {"lam": 0.5 ** (1.0 / 100.0)}):
            cfg = _resolved(rp.spec.sgd("m", targets=["y"], features=["x0", "x1"], **kw))["model"]
            assert cfg["learning_rate"] == 1.0, (kw, cfg)
            assert cfg["schedule"] == {"inv_scaling": {"power": 1.0}}, (kw, cfg)

        for kw in ({"half_life": float("inf")}, {"lam": 1.0}):
            cfg = _resolved(rp.spec.sgd("m", targets=["y"], features=["x0", "x1"], **kw))["model"]
            assert cfg["learning_rate"] == 0.01, (kw, cfg)
            assert cfg["schedule"] == "constant", (kw, cfg)

        # Explicit learning_rate without schedule stays constant (never re-read in other units).
        cfg_lr = _resolved(
            rp.spec.sgd("m", targets=["y"], features=["x0"], half_life=100.0, learning_rate=0.05)
        )["model"]
        assert cfg_lr["learning_rate"] == 0.05
        assert cfg_lr["schedule"] == "constant"

        # Explicit schedule="constant" keeps constant 0.01 under finite half-life.
        cfg_c = _resolved(
            rp.spec.sgd("m", targets=["y"], features=["x0"], half_life=100.0, schedule="constant")
        )["model"]
        assert cfg_c["learning_rate"] == 0.01
        assert cfg_c["schedule"] == "constant"

        # Explicit schedule="inv_scaling" keeps its existing power=0.5, lr=0.01 defaults.
        cfg_inv = _resolved(
            rp.spec.sgd(
                "m", targets=["y"], features=["x0"], half_life=100.0, schedule="inv_scaling"
            )
        )["model"]
        assert cfg_inv["learning_rate"] == 0.01
        assert cfg_inv["schedule"] == {"inv_scaling": {"power": 0.5}}

        # Custom power with unset schedule/lr under finite half-life works on inv_scaling.
        cfg_p = _resolved(
            rp.spec.sgd("m", targets=["y"], features=["x0"], half_life=100.0, power=0.75)
        )["model"]
        assert cfg_p["learning_rate"] == 1.0
        assert cfg_p["schedule"] == {"inv_scaling": {"power": 0.75}}

        # `power` refused when schedule resolves to constant (inf half-life or explicit lr).
        with pytest.raises(ValueError, match="power"):
            rp.spec.sgd("m", targets=["y"], features=["x0"], half_life=float("inf"), power=0.5)
        with pytest.raises(ValueError, match="power"):
            rp.spec.sgd(
                "m", targets=["y"], features=["x0"], half_life=100.0, learning_rate=0.01, power=0.5
            )

    @pytest.mark.parametrize(
        ("k", "half_life"),
        [
            (5, 100.0),
            (20, 1_000.0),
            pytest.param(
                5, 1_000.0, marks=pytest.mark.extended(reason="full (k, H) excess-error grid")
            ),
            pytest.param(
                20, 100.0, marks=pytest.mark.extended(reason="full (k, H) excess-error grid")
            ),
            pytest.param(
                50, 100.0, marks=pytest.mark.extended(reason="full (k, H) excess-error grid")
            ),
            pytest.param(
                50, 1_000.0, marks=pytest.mark.extended(reason="full (k, H) excess-error grid")
            ),
        ],
    )
    def test_sgd_excess_error_tracks_ew_ols_theory_and_ewridge(self, k, half_life):
        """FABLE-A F8: on uncorrelated features, steady-state excess error over
        the noise variance matches EW-OLS theory `(1 - lam)(k + 1) / 2` and
        tracks `ewridge` at the same half-life (at H=1000, k=20 constant 0.01
        gave ~0.115 vs theory 0.0073)."""
        rng = np.random.default_rng(1000 + k + int(half_life))
        n_warm = int(max(6_000, 15 * half_life))
        n_eval = int(max(20_000, 60 * half_life))
        n = n_warm + n_eval
        X = rng.standard_normal((n, k))
        beta = rng.standard_normal(k) / math.sqrt(k)
        sigma = 1.0
        y = 0.5 + X @ beta + sigma * rng.standard_normal(n)
        names = [f"x{i}" for i in range(k)]
        df = pl.DataFrame({**{names[i]: X[:, i] for i in range(k)}, "y": y})

        s_sgd = rp.spec.sgd("sgd", targets=["y"], features=names, half_life=half_life)
        s_ew = rp.spec.ewridge("ew", targets=["y"], features=names, half_life=half_life)
        out = rp.ModelBank([s_sgd, s_ew]).fit_predict(df)

        pred_sgd = out["sgd"].struct.field("pred_y").to_numpy()[n_warm:]
        pred_ew = out["ew"].struct.field("pred_y").to_numpy()[n_warm:]
        y_eval = y[n_warm:]
        true_mu = (0.5 + X @ beta)[n_warm:]
        # Exact excess prediction error E[(pred - E[y|x])^2] / sigma^2 removes MC noise of eps^2.
        excess_sgd = float(np.mean((pred_sgd - true_mu) ** 2)) / (sigma**2)
        excess_ew = float(np.mean((pred_ew - true_mu) ** 2)) / (sigma**2)
        lam = 0.5 ** (1.0 / half_life)
        mu = 1.0 - lam
        theory = mu * (k + 1) / 2.0
        # Exact second-order LMS misadjustment for Gaussian features:
        # (mu * p / 2) / (1 - mu * (p + 2) / 2); matches first-order `theory`
        # to ~1% at small mu * p and accounts for the O((mu * p)^2) term at k=50, H=100.
        theory_lms = theory / (1.0 - mu * (k + 3) / 2.0)

        assert abs(excess_sgd - theory_lms) <= 0.15 * theory_lms, (
            f"k={k}, H={half_life}: excess_sgd={excess_sgd:.5f}, "
            f"theory={theory:.5f}, theory_lms={theory_lms:.5f}, excess_ew={excess_ew:.5f}"
        )
        # First-order EW-OLS formula holds within 15% whenever mu * (k + 1) < 0.2.
        if mu * (k + 1) < 0.2:
            assert abs(excess_sgd - theory) <= 0.15 * theory, (
                f"k={k}, H={half_life}: excess_sgd={excess_sgd:.5f}, "
                f"theory={theory:.5f}, excess_ew={excess_ew:.5f}"
            )
        # And close to ewridge at the same half-life.
        assert abs(excess_sgd - excess_ew) <= 0.20 * max(theory_lms, excess_ew), (
            f"k={k}, H={half_life}: excess_sgd={excess_sgd:.5f} vs ewridge={excess_ew:.5f}"
        )
        assert float(np.mean((y_eval - pred_sgd) ** 2)) < sigma**2 * (1.0 + 1.5 * theory_lms + 0.05)

    def test_sgd_correlated_features_converges_below_constant_rate(self):
        """FABLE-A F8 regression bound on correlated features (`rho=0.9, k=20,
        H=1000`): late-stream excess error (rows 20,000..40,000) beats constant
        0.01's ~0.13 by an order of magnitude."""
        rng = np.random.default_rng(77)
        n, k = 40_000, 20
        rho = 0.9
        # Equicorrelated Gaussian features with correlation rho.
        common = rng.standard_normal((n, 1))
        X = math.sqrt(rho) * common + math.sqrt(1.0 - rho) * rng.standard_normal((n, k))
        beta = rng.standard_normal(k) / math.sqrt(k)
        true_mu = 0.5 + X @ beta
        y = true_mu + rng.standard_normal(n)
        names = [f"x{i}" for i in range(k)]
        df = pl.DataFrame({**{names[i]: X[:, i] for i in range(k)}, "y": y})

        s_new = rp.spec.sgd("new", targets=["y"], features=names, half_life=1_000.0)
        s_old = rp.spec.sgd(
            "old", targets=["y"], features=names, half_life=1_000.0, learning_rate=0.01
        )
        out = rp.ModelBank([s_new, s_old]).fit_predict(df)
        err_new = float(
            np.mean((out["new"].struct.field("pred_y").to_numpy()[20_000:] - true_mu[20_000:]) ** 2)
        )
        err_old = float(
            np.mean((out["old"].struct.field("pred_y").to_numpy()[20_000:] - true_mu[20_000:]) ** 2)
        )
        assert err_new < 0.03, f"correlated excess error too high: {err_new:.4f}"
        assert err_old > 0.08, f"control constant 0.01 should stay noisy: {err_old:.4f}"
        assert err_new < err_old / 3.0

    def test_sgd_half_life_and_lam_spellings_agree(self):
        """`half_life = H` and `lam = 0.5**(1/H)` resolve to the same model and
        produce matching predictions."""
        rng = np.random.default_rng(9)
        n = 500
        df = pl.DataFrame(
            {
                "x0": rng.standard_normal(n),
                "x1": rng.standard_normal(n),
                "y": rng.standard_normal(n),
            }
        )
        h = 100.0
        a = rp.spec.sgd("a", targets=["y"], features=["x0", "x1"], half_life=h)
        b = rp.spec.sgd("b", targets=["y"], features=["x0", "x1"], lam=0.5 ** (1.0 / h))
        out = rp.ModelBank([a, b]).fit_predict(df)
        pa = out["a"].struct.field("pred_y").to_numpy()
        pb = out["b"].struct.field("pred_y").to_numpy()
        m = np.isfinite(pa) & np.isfinite(pb)
        assert m.sum() > 400
        np.testing.assert_allclose(pa[m], pb[m], rtol=1e-12, atol=1e-12)

    def test_sgd_scale_equivariance_under_decay_default(self):
        """Under the decay-matched default, rescaling/shifting features and
        rescaling the target preserves predictions equivariantly."""
        rng = np.random.default_rng(23)
        n = 2_000
        z = rng.standard_normal((n, 2))
        y = 0.5 + 1.5 * z[:, 0] - 0.8 * z[:, 1] + 0.2 * rng.standard_normal(n)

        def run(fx: tuple[float, float], sx: tuple[float, float], fy: float):
            df = pl.DataFrame(
                {
                    "x0": sx[0] + fx[0] * z[:, 0],
                    "x1": sx[1] + fx[1] * z[:, 1],
                    "y": fy * y,
                }
            )
            spec = rp.spec.sgd("m", targets=["y"], features=["x0", "x1"], half_life=200.0)
            out = rp.ModelBank([spec]).fit_predict(df)
            return out["m"].struct.field("pred_y").to_numpy() / fy

        base = run((1.0, 1.0), (0.0, 0.0), 1.0)
        for fx, sx, fy in [
            ((1e-4, 1e4), (50.0, -500.0), 1.0),
            ((1.0, 1.0), (0.0, 0.0), 1e-5),
            ((1e-3, 1e3), (10.0, -10.0), 1e5),
        ]:
            got = run(fx, sx, fy)
            m = np.isfinite(base) & np.isfinite(got)
            np.testing.assert_allclose(got[m], base[m], rtol=1e-7, atol=1e-7)

    def test_sgd_no_half_life_matches_sklearn_constant_sgd(self):
        """Oracle check (FABLE-A F8): with `half_life=inf` and unset `schedule`
        and `learning_rate`, `sgd` stays constant 0.01 and matches scikit-learn's
        `SGDRegressor(learning_rate="constant", eta0=0.01)` row for row."""
        rng = np.random.default_rng(31)
        n = 300
        X = rng.standard_normal((n, 2))
        y = 1.5 * X[:, 0] - 0.7 * X[:, 1] + 0.2 * rng.standard_normal(n)
        df = pl.DataFrame({"x0": X[:, 0], "x1": X[:, 1], "y": y})

        spec = rp.spec.sgd(
            "m",
            targets=["y"],
            features=["x0", "x1"],
            half_life=float("inf"),
            fit_intercept=False,
            standardize=False,
            min_weight=0.0,
        )
        ours = rp.ModelBank([spec]).fit_predict(df)["m"].struct.field("pred_y").to_numpy()

        # sklearn's squared_error gradient is `(p - y) * x` (its loss is 0.5*(p-y)^2), same as ours.
        sk = SGDRegressor(
            loss="squared_error",
            penalty=None,
            fit_intercept=False,
            learning_rate="constant",
            eta0=0.01,
            shuffle=False,
        )
        theirs = np.zeros(n)
        for t in range(n):
            theirs[t] = float(sk.predict(X[t : t + 1])[0]) if t > 0 else 0.0
            sk.partial_fit(X[t : t + 1], y[t : t + 1])

        np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# BANK-04: Pinned defaults for ftrl and sgd
# ---------------------------------------------------------------------------


class TestFtrlSgdPinnedDefaults:
    def test_new_ftrl_and_sgd_banks_pin_new_defaults_and_align_spelled_out(self):
        """New banks pin `ftrl`'s `l2=0, standardize=True` and `sgd`'s
        `schedule="inv_scaling", learning_rate=1.0, power=1.0`; spelled-out
        specs load and continue to the bit, while conflicting values refuse."""
        rng = np.random.default_rng(17)
        n = 120
        df = pl.DataFrame(
            {
                "x0": rng.standard_normal(n),
                "x1": rng.standard_normal(n),
                "y": rng.standard_normal(n),
                "yb": (rng.random(n) < 0.3).astype(float),
            }
        )
        first, rest = df.slice(0, 60), df.slice(60)

        # FTRL
        f_omit = [rp.spec.ftrl("f", targets=["yb"], features=["x0", "x1"], half_life=40.0)]
        f_spelled = [
            rp.spec.ftrl(
                "f",
                targets=["yb"],
                features=["x0", "x1"],
                half_life=40.0,
                l2=0.0,
                standardize=True,
            )
        ]
        f_old = [
            rp.spec.ftrl(
                "f",
                targets=["yb"],
                features=["x0", "x1"],
                half_life=40.0,
                l2=1.0,
                standardize=False,
            )
        ]
        bank = rp.ModelBank(f_omit)
        bank.fit_predict(first)
        blob = bank.save_bytes()
        want = bank.fit_predict(rest)

        loaded = rp.ModelBank.load_bytes(blob, specs=f_spelled)
        assert loaded.fit_predict(rest).equals(want, null_equal=True)
        with pytest.raises(ValueError, match="do not match"):
            rp.ModelBank.load_bytes(blob, specs=f_old)

        # SGD under finite half-life
        s_omit = [rp.spec.sgd("s", targets=["y"], features=["x0", "x1"], half_life=40.0)]
        s_spelled = [
            rp.spec.sgd(
                "s",
                targets=["y"],
                features=["x0", "x1"],
                half_life=40.0,
                schedule="inv_scaling",
                learning_rate=1.0,
                power=1.0,
            )
        ]
        s_old = [
            rp.spec.sgd(
                "s",
                targets=["y"],
                features=["x0", "x1"],
                half_life=40.0,
                schedule="constant",
                learning_rate=0.01,
            )
        ]
        sbank = rp.ModelBank(s_omit)
        sbank.fit_predict(first)
        sblob = sbank.save_bytes()
        swant = sbank.fit_predict(rest)

        sloaded = rp.ModelBank.load_bytes(sblob, specs=s_spelled)
        assert sloaded.fit_predict(rest).equals(swant, null_equal=True)
        with pytest.raises(ValueError, match="do not match"):
            rp.ModelBank.load_bytes(sblob, specs=s_old)
