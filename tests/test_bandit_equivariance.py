"""Equivariance, prior scaling, adaptive alpha, and forgetting tests for ``bandit``.

What is held, and why:

- **Reward-unit equivariance** (``r -> c * r`` across ``1e-3``, ``1.0``, ``1e3``
  and powers of two ``2**-10`` to ``2**10``): identical arm pulls, linearly scaled
  scores, and identical closed-loop regret under ``linucb`` (``alpha="auto"`` and
  fixed ``alpha``) and ``lints`` (``alpha=1.0``).
- **Reward-level shift equivariance** (``r -> r + L`` with ``fit_intercept=True``):
  every arm's score shifts by ``+L``, widths and noise scale are unchanged, **no
  arm pull changes**, and the ``+100 sd`` two-arm closed-loop simulation has 0%
  lock-in (vs 100% under a zero-centred prior).
- **Feature-scale and feature-shift invariance** (``x_j -> s_j * x_j + c_j`` across
  ``1e-4``, ``1e-2``, ``1.0``, ``1e4``, mixed scales ``[1e-3, 1.0, 1e3]``, and
  shifts ``+50`` / ``+1000``): identical arm pulls, identical scores/widths,
  slopes scaled by ``1 / s_j``, and equal contextual closed-loop regret across all
  feature scales.
- **Scikit-learn Ridge oracle**: ``sklearn.linear_model.Ridge(alpha=ridge,
  fit_intercept=False)`` fitted on pooled-standardized active features and
  pooled-centred rewards matches ``bandit``'s posterior mean and unscaled
  coefficients to round-off at equal weights.
- **Adaptive ``alpha="auto"`` (simultaneous Student-t upper quantile at
  ``confidence``, default ``0.95``), exact ridge RSS ``sigma_hat``, fixed
  ``alpha``, ``lints`` default ``alpha=1.0``, and ``A^-1`` forgetting under
  ``half_life=500``**: non-stationary best-arm swaps recover because unpulled
  arm widths grow back toward the prior, strong common context signals do not
  inflate ``sigma_hat``, and Student-t widths beat UCB1-like widths on regret.
- **Chunk invariance, zero-weight rows, and save/load round-trip** under the
  new defaults.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import stats
from sklearn.linear_model import Ridge

from rheon import polars as rp

TIER = "essential"

ARMS = ["a", "b", "c"]


def _logged_frame(
    n: int,
    seed: int,
    *,
    k: int = 3,
    arms: list[str] = ARMS,
    x_scales: tuple[float, ...] | None = None,
    x_shifts: tuple[float, ...] | None = None,
    r_scale: float = 1.0,
    r_shift: float = 0.0,
    noise_sd: float = 0.25,
) -> pl.DataFrame:
    rng = np.random.default_rng(711_000 + seed)
    X_base = rng.standard_normal((n, k))
    true_beta = rng.standard_normal((len(arms), k))
    true_bias = rng.standard_normal(len(arms)) * 0.4
    idx = rng.integers(0, len(arms), size=n)
    r_base = np.array(
        [true_bias[i] + X_base[row] @ true_beta[i] for row, i in enumerate(idx)]
    ) + noise_sd * rng.standard_normal(n)
    scales = x_scales if x_scales is not None else (1.0,) * k
    shifts = x_shifts if x_shifts is not None else (0.0,) * k
    cols: dict[str, Any] = {f"x{j}": X_base[:, j] * scales[j] + shifts[j] for j in range(k)}
    cols["action"] = [arms[i] for i in idx]
    cols["r"] = r_base * r_scale + r_shift
    return pl.DataFrame(cols)


def _closed_loop_two_arm(
    T: int,
    seed: int,
    *,
    scale: float = 1.0,
    level: float = 0.0,
    mu: tuple[float, float] = (0.0, 0.2),
    half_life: float = float("inf"),
    alpha: float | str | None = None,
    swap: int | None = None,
    contextual: bool = False,
    x_scale: float = 1.0,
) -> tuple[list[str], float, float]:
    """Run a two-arm online bandit row by row, feeding back only the pulled arm's reward."""
    rng = np.random.default_rng(seed)
    arms = ["a", "b"]
    kw: dict[str, Any] = {}
    if alpha is not None:
        kw["alpha"] = alpha
    spec = rp.spec.bandit(
        "b",
        features=["x0"],
        arm="action",
        arms=arms,
        reward="r",
        weight="w",
        policy="linucb",
        half_life=half_life,
        **kw,
    )
    bank = rp.ModelBank([spec])
    x_raw = rng.standard_normal(T) if contextual else np.zeros(T)
    eps = rng.standard_normal(T)
    pulled: list[str] = []
    pulls_worse = 0
    total_regret = 0.0
    for t in range(T):
        if contextual:
            m0 = x_raw[t]
            m1 = -x_raw[t]
            x_val = float(x_raw[t] * x_scale)
        else:
            if swap is not None and (t // swap) % 2 == 1:
                m0, m1 = mu[1], mu[0]
            else:
                m0, m1 = mu[0], mu[1]
            x_val = 0.0
        probe = pl.DataFrame(
            {"x0": [x_val], "action": [None], "r": [None], "w": [0.0]},
            schema={"x0": pl.Float64, "action": pl.String, "r": pl.Float64, "w": pl.Float64},
        )
        chosen = bank.fit_predict(probe).unnest("b")["arm"][0]
        assert chosen in arms, (t, chosen)
        pulled.append(chosen)
        m_chosen = m0 if chosen == "a" else m1
        m_best = max(m0, m1)
        if m_chosen < m_best:
            pulls_worse += 1
        total_regret += m_best - m_chosen
        reward = float(scale * (m_chosen + eps[t]) + level)
        obs = pl.DataFrame({"x0": [x_val], "action": [chosen], "r": [reward], "w": [1.0]})
        bank.fit_predict(obs)
    return pulled, pulls_worse / T, total_regret / T


class TestRewardEquivariance:
    @pytest.mark.parametrize("policy", ["linucb", "lints"])
    @pytest.mark.parametrize("half_life", [float("inf"), 40.0])
    @pytest.mark.parametrize("fit_intercept", [True, False])
    def test_reward_unit_scaling_preserves_pulls_and_scales_scores(
        self, policy: str, half_life: float, fit_intercept: bool
    ) -> None:
        base_df = _logged_frame(120, seed=1)
        spec = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            policy=policy,
            seed=19,
            fit_intercept=fit_intercept,
            half_life=half_life,
        )
        ref = rp.ModelBank([spec]).fit_predict(base_df).unnest("b")
        ref_arms = ref["arm"].to_list()
        for scale in (1e-3, 1e3, 2.0**-10, 2.0**10):
            scaled_df = _logged_frame(120, seed=1, r_scale=scale)
            got = rp.ModelBank([spec]).fit_predict(scaled_df).unnest("b")
            assert got["arm"].to_list() == ref_arms, (policy, half_life, fit_intercept, scale)
            for col in ("score", *(f"score_{a}" for a in ARMS)):
                np.testing.assert_allclose(
                    got[col].to_numpy(),
                    ref[col].to_numpy() * scale,
                    rtol=1e-11,
                    atol=1e-11 * scale,
                )

    def test_closed_loop_regret_is_invariant_across_reward_scales(self) -> None:
        pulls_1, worse_1, regret_1 = _closed_loop_two_arm(
            400, seed=42, scale=1.0, level=0.0, mu=(0.0, 0.5)
        )
        for scale in (1e-3, 1e3):
            pulls_s, worse_s, regret_s = _closed_loop_two_arm(
                400, seed=42, scale=scale, level=0.0, mu=(0.0, 0.5)
            )
            assert pulls_s == pulls_1, f"pulls diverged at scale={scale}"
            assert worse_s == worse_1
            assert regret_s == pytest.approx(regret_1, abs=1e-12)

    @pytest.mark.parametrize("policy", ["linucb", "lints", "epsilon_greedy"])
    @pytest.mark.parametrize("half_life", [float("inf"), 40.0])
    def test_reward_shift_changes_no_pull_and_shifts_scores(
        self, policy: str, half_life: float
    ) -> None:
        base_df = _logged_frame(120, seed=2)
        spec = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            policy=policy,
            seed=23,
            fit_intercept=True,
            half_life=half_life,
        )
        ref = rp.ModelBank([spec]).fit_predict(base_df).unnest("b")
        ref_arms = ref["arm"].to_list()
        for shift in (100.0, -100.0, 1000.0):
            shifted_df = _logged_frame(120, seed=2, r_shift=shift)
            got = rp.ModelBank([spec]).fit_predict(shifted_df).unnest("b")
            assert got["arm"].to_list() == ref_arms, (policy, half_life, shift)
            # Row 0 has no observed reward yet (mean 0.0); from row 1 onward,
            # every score shifts by exactly +shift.
            for col in ("score", *(f"score_{a}" for a in ARMS)):
                np.testing.assert_allclose(
                    got[col].to_numpy()[1:],
                    ref[col].to_numpy()[1:] + shift,
                    rtol=1e-10,
                    atol=1e-10 * abs(shift),
                )

    def test_plus_100_sd_level_has_zero_lock_in_and_identical_pulls(self) -> None:
        """Two-arm closed-loop simulation at reward level +100 sd: zero pulls
        change relative to level 0, and 0% lock-in across seeds."""
        locked = 0
        n_runs = 20
        for seed in range(n_runs):
            pulls_0, worse_0, _ = _closed_loop_two_arm(
                500, seed=100 + seed, scale=1.0, level=0.0, mu=(0.0, 0.4)
            )
            pulls_100, worse_100, _ = _closed_loop_two_arm(
                500, seed=100 + seed, scale=1.0, level=100.0, mu=(0.0, 0.4)
            )
            assert pulls_100 == pulls_0, f"seed {seed}: reward shift +100 changed pulls"
            assert worse_100 == worse_0
            if worse_100 > 0.4:
                locked += 1
        assert locked == 0, f"locked on worse arm in {locked}/{n_runs} runs"


class TestFeatureScaleAndShiftInvariance:
    @pytest.mark.parametrize("policy", ["linucb", "lints", "epsilon_greedy"])
    @pytest.mark.parametrize("half_life", [float("inf"), 40.0])
    def test_feature_scale_and_shift_preserve_pulls_scores_and_scale_slopes(
        self, policy: str, half_life: float
    ) -> None:
        base_df = _logged_frame(120, seed=3)
        spec = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            policy=policy,
            seed=31,
            fit_intercept=True,
            half_life=half_life,
            coef_every=0,
        )
        ref = rp.ModelBank([spec]).fit_predict(base_df).unnest("b")
        ref_arms = ref["arm"].to_list()
        ref_coef = np.array(ref["coef"][-1])

        cases = [
            ((1e-4, 1e-4, 1e-4), (0.0, 0.0, 0.0)),
            ((1e-2, 1e-2, 1e-2), (0.0, 0.0, 0.0)),
            ((1e4, 1e4, 1e4), (0.0, 0.0, 0.0)),
            ((1e-3, 1.0, 1e3), (0.0, 0.0, 0.0)),
            ((1e-3, 1.0, 1e3), (50.0, -50.0, 1000.0)),
            ((2.0**-10, 1.0, 2.0**10), (0.0, 0.0, 0.0)),
        ]
        for scales, shifts in cases:
            tf_df = _logged_frame(120, seed=3, x_scales=scales, x_shifts=shifts)
            got = rp.ModelBank([spec]).fit_predict(tf_df).unnest("b")
            assert got["arm"].to_list() == ref_arms, (policy, half_life, scales, shifts)
            for col in ("score", *(f"score_{a}" for a in ARMS)):
                np.testing.assert_allclose(
                    got[col].to_numpy(), ref[col].to_numpy(), rtol=1e-10, atol=1e-10
                )
            got_coef = np.array(got["coef"][-1])
            for ai in range(len(ARMS)):
                ref_b = ref_coef[ai * 4 : (ai + 1) * 4]
                got_b = got_coef[ai * 4 : (ai + 1) * 4]
                for j, s in enumerate(scales):
                    np.testing.assert_allclose(got_b[1 + j] * s, ref_b[1 + j], rtol=1e-9, atol=1e-9)

    @pytest.mark.parametrize("policy", ["linucb", "lints"])
    def test_no_intercept_feature_scale_invariance(self, policy: str) -> None:
        base_df = _logged_frame(100, seed=4)
        spec = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            policy=policy,
            seed=37,
            fit_intercept=False,
            half_life=float("inf"),
            coef_every=0,
        )
        ref = rp.ModelBank([spec]).fit_predict(base_df).unnest("b")
        scales = (1e-3, 1.0, 1e3)
        scaled_df = _logged_frame(100, seed=4, x_scales=scales)
        got = rp.ModelBank([spec]).fit_predict(scaled_df).unnest("b")
        assert got["arm"].to_list() == ref["arm"].to_list()
        for col in ("score", *(f"score_{a}" for a in ARMS)):
            np.testing.assert_allclose(
                got[col].to_numpy(), ref[col].to_numpy(), rtol=1e-10, atol=1e-10
            )
        ref_coef = np.array(ref["coef"][-1])
        got_coef = np.array(got["coef"][-1])
        for ai in range(len(ARMS)):
            for j, s in enumerate(scales):
                np.testing.assert_allclose(
                    got_coef[ai * 3 + j] * s, ref_coef[ai * 3 + j], rtol=1e-9, atol=1e-9
                )

    def test_closed_loop_contextual_regret_is_equal_across_feature_scales(self) -> None:
        """At feature scale 1e-4, the old absolute ridge collapsed to a context-free
        bandit; with a standardized prior, pulls and regret are identical across
        feature scales 1e-4, 1e-2, 1.0, and 1e4."""
        pulls_1, worse_1, regret_1 = _closed_loop_two_arm(
            300, seed=55, contextual=True, x_scale=1.0
        )
        assert worse_1 < 0.20, f"contextual bandit failed to learn at unit scale: {worse_1}"
        for x_scale in (1e-4, 1e-2, 1e4):
            pulls_s, worse_s, regret_s = _closed_loop_two_arm(
                300, seed=55, contextual=True, x_scale=x_scale
            )
            assert pulls_s == pulls_1, f"contextual pulls diverged at x_scale={x_scale}"
            assert worse_s == worse_1
            assert regret_s == pytest.approx(regret_1, abs=1e-12)


class TestSklearnRidgeOracle:
    @pytest.mark.parametrize("fit_intercept", [True, False])
    @pytest.mark.parametrize("ridge", [0.5, 2.5])
    def test_posterior_mean_and_coef_match_sklearn_ridge_on_standardized_context(
        self, fit_intercept: bool, ridge: float
    ) -> None:
        df = _logged_frame(
            120,
            seed=5,
            x_scales=(1e-3, 1.0, 1e3),
            x_shifts=(50.0, -10.0, 500.0) if fit_intercept else (0.0, 0.0, 0.0),
            r_scale=10.0,
            r_shift=200.0 if fit_intercept else 0.0,
        )
        train = df.slice(0, 100)
        query = df.slice(100, 20).drop("action", "r")
        spec = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            policy="linucb",
            alpha=0.0,
            ridge=ridge,
            fit_intercept=fit_intercept,
            half_life=float("inf"),
            coef_every=0,
        )
        bank = rp.ModelBank([spec])
        out_train = bank.fit_predict(train).unnest("b")
        out_query = bank.predict(query).unnest("b")

        X_tr = np.column_stack([train[f].to_numpy() for f in ("x0", "x1", "x2")])
        X_q = np.column_stack([query[f].to_numpy() for f in ("x0", "x1", "x2")])
        r_tr = train["r"].to_numpy()
        a_tr = np.array(train["action"].to_list())

        if fit_intercept:
            m = X_tr.mean(axis=0)
            s = X_tr.std(axis=0, ddof=0)
            m_r = float(r_tr.mean())
            U_tr = np.column_stack([np.ones(len(train)), (X_tr - m) / s])
            U_q = np.column_stack([np.ones(len(query)), (X_q - m) / s])
            y_c = r_tr - m_r
        else:
            s = np.sqrt(np.mean(X_tr**2, axis=0))
            m = np.zeros(3)
            m_r = 0.0
            U_tr = X_tr / s
            U_q = X_q / s
            y_c = r_tr

        last_coef = np.array(out_train["coef"][-1])
        k = 4 if fit_intercept else 3
        for ai, a in enumerate(ARMS):
            mask = a_tr == a
            model = Ridge(alpha=ridge, fit_intercept=False, solver="cholesky")
            model.fit(U_tr[mask], y_c[mask])
            want_pred = m_r + model.predict(U_q)
            np.testing.assert_allclose(
                out_query[f"score_{a}"].to_numpy(), want_pred, rtol=1e-11, atol=1e-11
            )
            theta = model.coef_
            got_b = last_coef[ai * k : (ai + 1) * k]
            if fit_intercept:
                want_slopes = theta[1:] / s
                want_intercept = m_r + theta[0] - float(m @ want_slopes)
                want_b = np.concatenate([[want_intercept], want_slopes])
            else:
                want_b = theta / s
            np.testing.assert_allclose(got_b, want_b, rtol=1e-9, atol=1e-9)


class TestAlphaDefaultsAndForgetting:
    @pytest.mark.parametrize("confidence", [None, 0.80, 0.95, 0.99])
    def test_linucb_default_alpha_auto_matches_simultaneous_student_t_quantile(
        self, confidence: float | None
    ) -> None:
        df = _logged_frame(90, seed=6)
        conf_val = 0.95 if confidence is None else confidence
        extra_conf: dict[str, Any] = {} if confidence is None else {"confidence": confidence}
        s_default = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            policy="linucb",
            half_life=float("inf"),
            **extra_conf,
        )
        s_auto = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            policy="linucb",
            alpha="auto",
            half_life=float("inf"),
            **extra_conf,
        )
        s_two = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            policy="linucb",
            alpha=2.0,
            half_life=float("inf"),
        )
        s_zero = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            policy="linucb",
            alpha=0.0,
            half_life=float("inf"),
        )
        o_def = rp.ModelBank([s_default]).fit_predict(df).unnest("b")
        o_auto = rp.ModelBank([s_auto]).fit_predict(df).unnest("b")
        o_two = rp.ModelBank([s_two]).fit_predict(df).unnest("b")
        o_zero = rp.ModelBank([s_zero]).fit_predict(df).unnest("b")

        for col in ("score", *(f"score_{a}" for a in ARMS)):
            assert np.array_equal(o_def[col].to_numpy(), o_auto[col].to_numpy())

        # Compute exact pooled residual df `nu = W - sum_a df_a` from rows 0..t-1
        # and verify (auto - mean) / (two - mean) == t_{max(1, nu)}(1 - (1 - conf)/(2K)) / 2.
        X_all = np.column_stack([df[f].to_numpy() for f in ("x0", "x1", "x2")])
        a_all = np.array(df["action"].to_list())
        for t in (20, 40, 65, 89):
            X_prev = X_all[:t]
            m = X_prev.mean(axis=0)
            s = X_prev.std(axis=0, ddof=0)
            U_prev = np.column_stack([np.ones(t), (X_prev - m) / s])
            ak = U_prev.shape[1]
            df_tot = 0.0
            for a in ARMS:
                mask = a_all[:t] == a
                if not np.any(mask):
                    continue
                A = np.eye(ak) + U_prev[mask].T @ U_prev[mask]
                df_tot += float(ak - np.trace(np.linalg.inv(A)))
            nu = max(1.0, float(t) - df_tot)
            want_alpha = float(stats.t.isf((1.0 - conf_val) / (2.0 * len(ARMS)), nu))
            want_ratio = want_alpha / 2.0
            for a in ARMS:
                b_auto = o_auto[f"score_{a}"][t] - o_zero[f"score_{a}"][t]
                b_two = o_two[f"score_{a}"][t] - o_zero[f"score_{a}"][t]
                assert b_two > 0.0
                assert b_auto / b_two == pytest.approx(want_ratio, rel=1e-10)

    def test_sigma_hat_invariant_to_common_context_signal_strength(self) -> None:
        """Exact ridge RSS ``sigma_hat`` does not inflate when a strong context
        signal ``S * x0`` is common to all arms."""
        rng = np.random.default_rng(1211)
        n = 2_000
        x0 = rng.standard_normal(n)
        eps = rng.standard_normal(n)
        actions = ["a" if i % 2 == 0 else "b" for i in range(n)]
        query = pl.DataFrame({"x0": [1.0]})

        def width_at(signal_s: float) -> float:
            df = pl.DataFrame({"x0": x0, "action": actions, "r": signal_s * x0 + eps})
            s_unit = rp.spec.bandit(
                "b",
                features=["x0"],
                arm="action",
                arms=["a", "b"],
                reward="r",
                policy="linucb",
                alpha=1.0,
                half_life=float("inf"),
            )
            s_zero = rp.spec.bandit(
                "b",
                features=["x0"],
                arm="action",
                arms=["a", "b"],
                reward="r",
                policy="linucb",
                alpha=0.0,
                half_life=float("inf"),
            )
            b1 = rp.ModelBank([s_unit])
            b0 = rp.ModelBank([s_zero])
            b1.fit_predict(df)
            b0.fit_predict(df)
            p1 = b1.predict(query).unnest("b")["score_a"][0]
            p0 = b0.predict(query).unnest("b")["score_a"][0]
            return float(p1 - p0)

        w0 = width_at(0.0)
        assert w0 > 0.0
        for sig_s in (1.0, 10.0, 100.0):
            ratio = width_at(sig_s) / w0
            assert 0.98 <= ratio <= 1.06, (sig_s, ratio)

    @pytest.mark.parametrize("half_life", [float("inf"), 500.0])
    def test_student_t_auto_alpha_beats_ucb1_width_on_closed_loop_regret(
        self, half_life: float
    ) -> None:
        """Simultaneous Student-t ``alpha="auto"`` beats an inflated UCB1-scale
        exploration multiplier (``alpha=4.0``) on closed-loop contextual regret
        both without decay and under ``half_life=500``."""
        arms = [f"a{i}" for i in range(5)]
        T = 1_500
        d = 3
        auto_regrets: list[float] = []
        ucb1_regrets: list[float] = []
        for seed in range(3):
            rng = np.random.default_rng(700 + seed)
            true_theta = rng.standard_normal((len(arms), d)) * 0.6
            X = rng.standard_normal((T, d))
            eps = rng.standard_normal(T) * 0.5
            for _label, alpha_kw, out_list in [
                ("auto", {"alpha": "auto"}, auto_regrets),
                ("ucb1", {"alpha": 4.0}, ucb1_regrets),
            ]:
                spec = rp.spec.bandit(
                    "b",
                    features=[f"x{j}" for j in range(d)],
                    arm="action",
                    arms=arms,
                    reward="r",
                    weight="w",
                    policy="linucb",
                    half_life=half_life,
                    **alpha_kw,
                )
                bank = rp.ModelBank([spec])
                regret = 0.0
                for t in range(T):
                    row_x = {f"x{j}": [float(X[t, j])] for j in range(d)}
                    probe = pl.DataFrame(
                        {**row_x, "action": [None], "r": [None], "w": [0.0]},
                        schema={
                            **{f"x{j}": pl.Float64 for j in range(d)},
                            "action": pl.String,
                            "r": pl.Float64,
                            "w": pl.Float64,
                        },
                    )
                    chosen = bank.fit_predict(probe).unnest("b")["arm"][0]
                    ai = arms.index(chosen)
                    means = true_theta @ X[t]
                    regret += float(np.max(means) - means[ai])
                    rew = float(means[ai] + eps[t])
                    obs = pl.DataFrame({**row_x, "action": [chosen], "r": [rew], "w": [1.0]})
                    bank.fit_predict(obs)
                out_list.append(regret)
        assert float(np.mean(auto_regrets)) < float(np.mean(ucb1_regrets)), (
            half_life,
            auto_regrets,
            ucb1_regrets,
        )

    def test_confidence_validation_and_exclusivity(self) -> None:
        base: dict[str, Any] = dict(
            features=["x0"], arm="action", arms=["a", "b"], reward="r", half_life=50.0
        )
        for bad in (0.0, -0.5, 1.0, 1.2, float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="confidence"):
                rp.ModelBank([rp.spec.bandit("b", confidence=bad, **base)])
        for bad_bool in (True, False):
            with pytest.raises((TypeError, ValueError), match="confidence"):
                rp.spec.bandit("b", confidence=bad_bool, **base)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="confidence"):
            rp.ModelBank([rp.spec.bandit("b", alpha=2.0, confidence=0.95, **base)])
        with pytest.raises(ValueError, match="confidence"):
            rp.ModelBank([rp.spec.bandit("b", policy="lints", confidence=0.95, **base)])
        with pytest.raises(ValueError, match="confidence"):
            rp.ModelBank([rp.spec.bandit("b", policy="epsilon_greedy", confidence=0.95, **base)])
        rp.ModelBank([rp.spec.bandit("b", confidence=0.9, **base)])
        rp.ModelBank([rp.spec.bandit("b", alpha="auto", confidence=0.9, **base)])

    def test_lints_default_alpha_is_one_and_refuses_auto(self) -> None:
        df = _logged_frame(60, seed=7)
        s_def = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            policy="lints",
            seed=9,
            half_life=float("inf"),
        )
        s_one = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            policy="lints",
            alpha=1.0,
            seed=9,
            half_life=float("inf"),
        )
        o_def = rp.ModelBank([s_def]).fit_predict(df).unnest("b")
        o_one = rp.ModelBank([s_one]).fit_predict(df).unnest("b")
        for col in ("score", *(f"score_{a}" for a in ARMS)):
            assert np.array_equal(o_def[col].to_numpy(), o_one[col].to_numpy())

        with pytest.raises(ValueError, match="alpha"):
            rp.ModelBank(
                [
                    rp.spec.bandit(
                        "b",
                        features=["x0"],
                        arm="action",
                        arms=["a", "b"],
                        reward="r",
                        policy="lints",
                        alpha="auto",
                        half_life=50.0,
                    )
                ]
            )

    def test_nonstationary_swap_recovers_under_half_life_500(self) -> None:
        """Under half_life=500, A^-1 grows while an arm is unpulled so the
        policy detects best-arm swaps every 1,000 rows (well below 0.5 chance)."""
        shares = []
        for seed in range(5):
            _, worse, _ = _closed_loop_two_arm(
                4_000,
                seed=200 + seed,
                mu=(0.0, 0.5),
                half_life=500.0,
                alpha=2.0,
                swap=1_000,
            )
            shares.append(worse)
        mean_worse = float(np.mean(shares))
        assert mean_worse < 0.25, f"failed to track non-stationary swaps: {mean_worse:.3f}"


class TestInvariancesUnderNewDefaults:
    @pytest.mark.parametrize("policy", ["linucb", "lints", "epsilon_greedy"])
    def test_chunk_zero_weight_and_save_load_invariance(self, policy: str) -> None:
        df = _logged_frame(90, seed=8, x_scales=(1e-3, 1.0, 1e3), x_shifts=(20.0, 0.0, -50.0))
        df_w = df.with_columns(pl.lit(1.0).alias("w"))
        spec = rp.spec.bandit(
            "b",
            features=["x0", "x1", "x2"],
            arm="action",
            arms=ARMS,
            reward="r",
            weight="w",
            policy=policy,
            seed=41,
            half_life=40.0,
        )
        one = rp.ModelBank([spec]).fit_predict(df_w).unnest("b")

        # Chunked + save/load round-trip.
        bank = rp.ModelBank([spec])
        parts = []
        for start in range(0, len(df_w), 11):
            parts.append(bank.fit_predict(df_w.slice(start, 11)).unnest("b"))
            if start == 33:
                buf = io.BytesIO()
                bank.save(buf)
                bank = rp.ModelBank.load(io.BytesIO(buf.getvalue()))
        many = pl.concat(parts)
        assert one["arm"].to_list() == many["arm"].to_list()
        for col in ("score", *(f"score_{a}" for a in ARMS)):
            assert np.array_equal(one[col].to_numpy(), many[col].to_numpy())

        # Inserting zero-weight rows leaves all subsequent positive-weight rows identical.
        zero_rows = df_w.slice(20, 4).with_columns(pl.lit(0.0).alias("w"))
        with_zero = pl.concat([df_w.slice(0, 20), zero_rows, df_w.slice(20)])
        out_z = rp.ModelBank([spec]).fit_predict(with_zero).unnest("b")
        out_pos = pl.concat([out_z.slice(0, 20), out_z.slice(24)])
        assert out_pos["arm"].to_list() == one["arm"].to_list()
        for col in ("score", *(f"score_{a}" for a in ARMS)):
            assert np.array_equal(out_pos[col].to_numpy(), one[col].to_numpy())
