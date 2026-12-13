"""Tests for REG-01 (``bocpd`` birth-level prior) and REG-05 (``gmm`` ``reg_covar="scale"``).

Covers every bound and oracle from FABLE-B F7 (``REG-01``) and FABLE-B F9
(``REG-05``), including per-feature power-of-two equivariance for ``diag``,
``tied`` and ``full`` (and isotropic equivariance for ``spherical``), exact
numpy Adams-MacKay birth-prior oracles, ``bayesian-changepoint-detection``
fixed-prior parity, and ``sklearn.mixture.GaussianMixture`` scaled-feature
parity.
"""

from __future__ import annotations

import functools
import math

import bayesian_changepoint_detection.online_changepoint_detection as bcd
import numpy as np
import polars as pl
import pytest
from scipy.special import gammaln
from sklearn.mixture import GaussianMixture

from rheon import polars as rp

TIER = "essential"


# ---------------------------------------------------------------------------
# Helpers: independent numpy Adams-MacKay birth-prior oracles (FABLE-B F7)
# ---------------------------------------------------------------------------


def _bocpd_birth_oracle_diag(
    x: np.ndarray,
    *,
    hazard_rows: float = 250.0,
    kappa0: float = 0.01,
    nu0: float = 3.0,
    warm_rows: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Adams-MacKay recursion in numpy with per-run birth-level prior.

    No pruning (``prune_below=0.0``). Input ``x`` has shape ``(n, d)``.
    Returns ``(p_change, run_mode, run_mean, pred_mean, loglik)`` for all
    rows after warm-up (with NaNs on the ``warm_rows`` held rows).
    """
    n_rows, d = x.shape
    w = x[:warm_rows]
    mu_init = w.mean(axis=0)
    psi0 = w.var(axis=0, ddof=1)
    h = 1.0 / hazard_rows
    ln_b = math.log(h)
    ln_g = math.log(1.0 - h)

    rl = np.array([0.0])
    cnt = np.array([0.0])
    mean = np.zeros((1, d))
    m2 = np.zeros((1, d))
    pm = mu_init[None, :].copy()
    lj = np.array([0.0])

    p_change = np.full(n_rows, np.nan)
    run_mode = np.full(n_rows, np.nan)
    run_mean = np.full(n_rows, np.nan)
    pred_mean = np.full((n_rows, d), np.nan)
    loglik = np.full(n_rows, np.nan)

    for t in range(n_rows):
        xi = x[t]
        kn = kappa0 + cnt
        nun = nu0 + cnt
        dm = mean - pm
        psin = psi0[None, :] + m2 + (kappa0 * cnt / kn)[:, None] * dm * dm
        var = psin * ((kn + 1.0) / (nun * kn))[:, None]
        mun = pm + (cnt / kn)[:, None] * dm
        z = (xi[None, :] - mun) / np.sqrt(var)
        logpi = np.sum(
            (gammaln((nun + 1.0) / 2.0) - gammaln(nun / 2.0))[:, None]
            - 0.5 * np.log(nun[:, None] * np.pi * var)
            - 0.5 * (nun + 1.0)[:, None] * np.log1p(z * z / nun[:, None]),
            axis=1,
        )

        top_pre = lj.max()
        z_pre = top_pre + np.log(np.sum(np.exp(lj - top_pre)))
        pre = np.exp(lj - z_pre)
        mode_at = int(np.argmax(pre))

        mix_terms = np.where(pre > 0.0, np.log(np.where(pre > 0.0, pre, 1.0)) + logpi, -np.inf)
        top_mix = mix_terms.max()
        ll = top_mix + np.log(np.sum(np.exp(mix_terms - top_mix)))

        base = lj + logpi
        new_lj = np.empty(len(lj) + 1)
        new_lj[1:] = base + ln_g
        cp = base + ln_b
        top_cp = cp.max()
        new_lj[0] = top_cp + np.log(np.sum(np.exp(cp - top_cp)))
        top_new = new_lj.max()
        z_new = top_new + np.log(np.sum(np.exp(new_lj - top_new)))
        m01 = max(new_lj[0], new_lj[1])
        pc = math.exp(m01 + math.log(math.exp(new_lj[0] - m01) + math.exp(new_lj[1] - m01)) - z_new)

        if t >= warm_rows:
            p_change[t] = pc
            run_mode[t] = rl[mode_at]
            run_mean[t] = float(np.sum(pre * rl))
            pred_mean[t] = mun[mode_at] + np.sum(pre[:, None] * (mun - mun[mode_at]), axis=0)
            loglik[t] = ll

        cnt_new = cnt + 1.0
        dev = xi[None, :] - mean
        m2_new = m2 + (cnt / cnt_new)[:, None] * dev * dev
        mean_new = mean + dev / cnt_new[:, None]
        rl_new = rl + 1.0

        # Birth mean = post-row posterior predictive mean over surviving r >= 1.
        lj1 = new_lj[1:]
        t1 = lj1.max()
        p1 = np.exp(lj1 - (t1 + np.log(np.sum(np.exp(lj1 - t1)))))
        m_post = pm + (cnt_new / (kappa0 + cnt_new))[:, None] * (mean_new - pm)
        a_idx = int(np.argmax(p1))
        birth_mu = m_post[a_idx] + np.sum(p1[:, None] * (m_post - m_post[a_idx]), axis=0)

        rl = np.concatenate(([0.0], rl_new))
        cnt = np.concatenate(([0.0], cnt_new))
        mean = np.vstack((np.zeros((1, d)), mean_new))
        m2 = np.vstack((np.zeros((1, d)), m2_new))
        pm = np.vstack((birth_mu[None, :], pm))
        lj = new_lj

    return p_change, run_mode, run_mean, pred_mean, loglik


def _bocpd_birth_oracle_known_var(
    x: np.ndarray,
    *,
    obs_var: float = 1.0,
    hazard_rows: float = 250.0,
    kappa0: float = 0.01,
    warm_rows: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1D Gaussian known-variance Adams-MacKay oracle with birth prior."""
    n_rows = len(x)
    mu_init = float(np.mean(x[:warm_rows]))
    tau0_sq = obs_var / kappa0
    h = 1.0 / hazard_rows
    ln_b = math.log(h)
    ln_g = math.log(1.0 - h)

    rl = np.array([0.0])
    cnt = np.array([0.0])
    mean = np.array([0.0])
    pm = np.array([mu_init])
    lj = np.array([0.0])

    p_change = np.full(n_rows, np.nan)
    run_mode = np.full(n_rows, np.nan)

    for t, xi in enumerate(x):
        denom = obs_var + cnt * tau0_sq
        v = (tau0_sq * obs_var) / denom
        pv = v + obs_var
        mun = pm + (cnt * tau0_sq / denom) * (mean - pm)
        logpi = -0.5 * (np.log(2.0 * np.pi * pv) + (xi - mun) ** 2 / pv)

        top_pre = lj.max()
        pre = np.exp(lj - (top_pre + np.log(np.sum(np.exp(lj - top_pre)))))
        mode_at = int(np.argmax(pre))

        base = lj + logpi
        new_lj = np.empty(len(lj) + 1)
        new_lj[1:] = base + ln_g
        cp = base + ln_b
        top_cp = cp.max()
        new_lj[0] = top_cp + np.log(np.sum(np.exp(cp - top_cp)))
        top_new = new_lj.max()
        z_new = top_new + np.log(np.sum(np.exp(new_lj - top_new)))
        m01 = max(new_lj[0], new_lj[1])
        pc = math.exp(m01 + math.log(math.exp(new_lj[0] - m01) + math.exp(new_lj[1] - m01)) - z_new)

        if t >= warm_rows:
            p_change[t] = pc
            run_mode[t] = rl[mode_at]

        cnt_new = cnt + 1.0
        mean_new = mean + (xi - mean) / cnt_new
        rl_new = rl + 1.0
        lj1 = new_lj[1:]
        t1 = lj1.max()
        p1 = np.exp(lj1 - (t1 + np.log(np.sum(np.exp(lj1 - t1)))))
        denom_new = obs_var + cnt_new * tau0_sq
        m_post = pm + (cnt_new * tau0_sq / denom_new) * (mean_new - pm)
        a_idx = int(np.argmax(p1))
        birth_mu = float(m_post[a_idx] + np.sum(p1 * (m_post - m_post[a_idx])))

        rl = np.concatenate(([0.0], rl_new))
        cnt = np.concatenate(([0.0], cnt_new))
        mean = np.concatenate(([0.0], mean_new))
        pm = np.concatenate(([birth_mu], pm))
        lj = new_lj

    return p_change, run_mode


# ---------------------------------------------------------------------------
# REG-01 tests: bocpd birth-level prior (FABLE-B F7)
# ---------------------------------------------------------------------------


def test_bocpd_staircase_dated_at_every_step() -> None:
    """FABLE-B F7: staircase of 12 x +5 sd steps is dated at every step."""
    step_len = 150
    n_steps = 12
    for seed in range(5):
        rng = np.random.default_rng(200 + seed)
        x = rng.standard_normal((n_steps + 1) * step_len)
        for s in range(n_steps):
            x[(s + 1) * step_len :] += 5.0
        spec = rp.spec.bocpd("b", features=["x"])
        out = pl.DataFrame({"x": x}).rheon.fit_predict([spec]).unnest("b")
        rm = out["run_mode"].to_numpy()
        for s in range(n_steps):
            cut = (s + 1) * step_len
            probe = cut + 50
            began = probe - rm[probe]
            assert abs(began - cut) <= 5, (
                f"seed={seed} step={s + 1} (level={(s + 1) * 5} sd): "
                f"dated to {began}, expected {cut}"
            )


@pytest.mark.parametrize("level_sd", [0.0, 10.0, 30.0, 100.0, 1000.0])
def test_bocpd_4sd_shift_detected_at_levels_0_to_1000_sd(level_sd: float) -> None:
    """FABLE-B F7: a +4 sd shift is dated at levels 0..1,000 sd from warm-up."""
    rng = np.random.default_rng(300 + int(level_sd))
    # Climb cleanly to level_sd (in steps of at most 25 sd, 50 rows each), settle
    # for 200 rows at level_sd, then apply a +4 sd shift.
    climbs = int(math.ceil(level_sd / 25.0)) if level_sd > 0.0 else 0
    climb_rows = climbs * 50
    total = climb_rows + 400
    x = rng.standard_normal(total)
    if climbs > 0:
        inc = level_sd / climbs
        for k in range(climbs):
            x[(k + 1) * 50 :] += inc
    cut = climb_rows + 200
    x[cut:] += 4.0

    spec = rp.spec.bocpd("b", features=["x"])
    out = pl.DataFrame({"x": x}).rheon.fit_predict([spec]).unnest("b")
    rm = out["run_mode"].to_numpy()
    probe = cut + 50
    began = probe - rm[probe]
    assert abs(began - cut) <= 5, f"level={level_sd} sd: +4 sd shift at {cut} dated to {began}"


def test_bocpd_quiet_restarts_not_above_fixed_baseline() -> None:
    """FABLE-B F7: quiet restarts on the library's own run_mode rule <= base."""
    n_streams = 20
    n_rows = 2_000
    birth_restarts = 0
    fixed_restarts = 0
    for seed in range(n_streams):
        rng = np.random.default_rng(500 + seed)
        df = pl.DataFrame({"x": rng.standard_normal(n_rows)})
        out_birth = df.rheon.fit_predict([rp.spec.bocpd("b", features=["x"])]).unnest("b")
        out_fixed = df.rheon.fit_predict(
            [
                rp.spec.bocpd(
                    "b",
                    features=["x"],
                    prior_level="fixed",
                    mean_precision_prior=1.0,
                )
            ]
        ).unnest("b")
        rm_birth = out_birth["run_mode"].to_numpy()[30:]
        rm_fixed = out_fixed["run_mode"].to_numpy()[30:]
        birth_restarts += int(np.sum(np.diff(rm_birth) < -10.0))
        fixed_restarts += int(np.sum(np.diff(rm_fixed) < -10.0))
    assert birth_restarts <= fixed_restarts, (
        f"birth quiet restarts ({birth_restarts}) exceeded fixed kappa=1 ({fixed_restarts})"
    )


@pytest.mark.parametrize("cov_type", ["diag", "full"])
def test_bocpd_shift_invariance_p_change_to_1e_9(cov_type: str) -> None:
    """FABLE-B F7: adding a constant to the stream keeps p_change within 1e-9."""
    rng = np.random.default_rng(77)
    x = rng.standard_normal((400, 2))
    x[150:] += np.array([4.0, -3.0])
    x[280:] += np.array([5.0, 4.0])

    spec = rp.spec.bocpd("cp", features=["a", "b"], covariance_type=cov_type)
    base = pl.DataFrame(x, schema=["a", "b"]).rheon.fit_predict([spec]).unnest("cp")
    base_pc = base["p_change"].to_numpy()
    base_rm = base["run_mode"].to_numpy()
    valid = ~np.isnan(base_pc)

    for shift in (10.0, 1_000.0, 1e6):
        shifted = x + np.array([shift, -0.5 * shift])
        out = pl.DataFrame(shifted, schema=["a", "b"]).rheon.fit_predict([spec]).unnest("cp")
        pc = out["p_change"].to_numpy()
        rm = out["run_mode"].to_numpy()
        assert np.max(np.abs(pc[valid] - base_pc[valid])) < 1e-9, (cov_type, shift)
        assert np.array_equal(rm[valid], base_rm[valid]), (cov_type, shift)


def test_bocpd_birth_prior_matches_numpy_adams_mackay_oracle() -> None:
    """FABLE-B F7: birth-level BOCPD matches exact numpy recursion (diag & obs_var)."""
    rng = np.random.default_rng(91)
    x = rng.standard_normal((240, 2))
    x[80:] += np.array([5.0, -4.0])
    x[160:] += np.array([6.0, 5.0])

    # Unpruned (prune_below=0.0) exact agreement with numpy oracle
    spec = rp.spec.bocpd("cp", features=["a", "b"], warm_rows=9, prune_below=0.0)
    out = pl.DataFrame(x, schema=["a", "b"]).rheon.fit_predict([spec]).unnest("cp")
    ref_pc, ref_rm, ref_mean, ref_pred, ref_ll = _bocpd_birth_oracle_diag(x, warm_rows=9)

    sl = slice(9, None)
    assert np.max(np.abs(out["p_change"].to_numpy()[sl] - ref_pc[sl])) < 1e-10
    assert np.array_equal(out["run_mode"].to_numpy()[sl], ref_rm[sl])
    assert np.max(np.abs(out["run_mean"].to_numpy()[sl] - ref_mean[sl])) < 1e-9
    assert np.max(np.abs(out["pred_a"].to_numpy()[sl] - ref_pred[sl, 0])) < 1e-10
    assert np.max(np.abs(out["pred_b"].to_numpy()[sl] - ref_pred[sl, 1])) < 1e-10
    assert np.max(np.abs(out["loglik"].to_numpy()[sl] - ref_ll[sl])) < 1e-9

    # Known-variance oracle agreement
    x1 = x[:, 0]
    spec_kv = rp.spec.bocpd("b", features=["a"], obs_var=1.0, warm_rows=2, prune_below=0.0)
    out_kv = pl.DataFrame({"a": x1}).rheon.fit_predict([spec_kv]).unnest("b")
    kv_pc, kv_rm = _bocpd_birth_oracle_known_var(x1, obs_var=1.0, warm_rows=2)
    assert np.max(np.abs(out_kv["p_change"].to_numpy()[2:] - kv_pc[2:])) < 1e-10
    assert np.array_equal(out_kv["run_mode"].to_numpy()[2:], kv_rm[2:])


def test_bocpd_fixed_prior_and_mean_prior_keep_published_oracle_parity() -> None:
    """FABLE-B F7: explicit mean_prior keeps Adams-MacKay fixed-prior parity."""
    rng = np.random.default_rng(13)
    x = rng.standard_normal(300)
    x[150:] += 3.5

    # Omitting prior_level when mean_prior is given keeps the fixed published model.
    spec_implicit = rp.spec.bocpd(
        "b",
        features=["x"],
        hazard_rows=250.0,
        mean_prior=[0.0],
        mean_precision_prior=1.0,
        covariance_prior=[1.0],
        min_weight=0.0,
        prune_below=0.0,
    )
    spec_explicit = rp.spec.bocpd(
        "b",
        features=["x"],
        hazard_rows=250.0,
        prior_level="fixed",
        mean_prior=[0.0],
        mean_precision_prior=1.0,
        covariance_prior=[1.0],
        min_weight=0.0,
        prune_below=0.0,
    )
    df = pl.DataFrame({"x": x})
    out_imp = df.rheon.fit_predict([spec_implicit]).unnest("b")
    out_exp = df.rheon.fit_predict([spec_explicit]).unnest("b")
    assert out_imp.equals(out_exp)

    r_mat, _ = bcd.online_changepoint_detection(
        x,
        functools.partial(bcd.constant_hazard, 250.0),
        bcd.StudentT(1.5, 0.5, 1.0, 0.0),
    )
    pkg_pc = r_mat[0, 1:] + r_mat[1, 1:]
    assert np.max(np.abs(out_imp["p_change"].to_numpy() - pkg_pc)) < 1e-9


def test_bocpd_prior_level_and_kappa_refusals() -> None:
    """Parameters rule: invalid prior_level and mean_precision_prior refused by name."""
    with pytest.raises(ValueError, match="prior_level"):
        rp.spec.bocpd("b", features=["x"], prior_level="moving")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="prior_level"):
        rp.ModelBank([rp.spec.bocpd("b", features=["x"], prior_level="birth", mean_prior=[0.0])])
    for bad_k in (0.0, -0.5, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="mean_precision_prior"):
            rp.ModelBank([rp.spec.bocpd("b", features=["x"], mean_precision_prior=bad_k)])


# ---------------------------------------------------------------------------
# REG-05 tests: gmm reg_covar="scale" (FABLE-B F9)
# ---------------------------------------------------------------------------


def _two_clusters(n: int = 1_500, d: int = 2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Two well-separated Gaussian clusters at unit scale."""
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.4).astype(int)
    shift = np.array([5.0, -4.0, 3.5][:d])
    if d == 2:
        cov0 = np.array([[1.0, 0.4], [0.4, 1.2]])
        cov1 = np.array([[0.7, -0.2], [-0.2, 0.9]])
    else:
        cov0 = np.array([[1.0, 0.3, -0.2], [0.3, 1.1, 0.25], [-0.2, 0.25, 0.8]])
        cov1 = np.array([[0.6, -0.15, 0.1], [-0.15, 0.9, -0.2], [0.1, -0.2, 1.2]])
    x = np.where(
        labels[:, None] == 0,
        rng.multivariate_normal(np.zeros(d), cov0, n),
        rng.multivariate_normal(shift, cov1, n),
    )
    return x, labels


@pytest.mark.parametrize("cov_type", ["full", "diag", "spherical", "tied"])
@pytest.mark.parametrize("sd", [1e-3, 1e-4])
def test_gmm_starts_cleanly_at_small_return_scales(cov_type: str, sd: float) -> None:
    """FABLE-B F9: default reg_covar='scale' starts cleanly at sd=1e-3 and 1e-4."""
    x, true_labels = _two_clusters(n=2_000, d=2, seed=11)
    x_scaled = x * sd
    spec = rp.spec.gmm(
        "g",
        features=["a", "b"],
        n_components=2,
        covariance_type=cov_type,
        half_life=float("inf"),
        seed=0,
    )
    out = pl.DataFrame(x_scaled, schema=["a", "b"]).rheon.fit_predict([spec]).unnest("g")
    clusters = out["cluster"].to_numpy()
    started = ~np.isnan(clusters)
    assert started.sum() > 1_000, f"{cov_type} sd={sd}: failed to start ({started.sum()} rows)"
    # High agreement with true cluster labels (up to label flip)
    pred = clusters[started].astype(int)
    truth = true_labels[started]
    acc = max(np.mean(pred == truth), np.mean(pred != truth))
    assert acc > 0.98, f"{cov_type} sd={sd}: accuracy {acc:.3f}"


@pytest.mark.parametrize("cov_type", ["full", "diag", "tied"])
@pytest.mark.parametrize(
    "exps",
    [
        (-14, 14),
        (14, -14),
        (-12, -4),
        (10, 0),
    ],
)
def test_gmm_per_feature_power_of_two_equivariance(cov_type: str, exps: tuple[int, int]) -> None:
    """FABLE-B F9 OVERRIDE: per-feature 1e-6 * var_f gives exact equivariance
    when each feature is multiplied by its own power of two (2^-14..2^14) for
    diag, tied AND full alike (catching any mean-diagonal bug)."""
    x, _ = _two_clusters(n=1_500, d=2, seed=21)
    scales = np.array([2.0**e for e in exps])
    x_scaled = x * scales

    spec = rp.spec.gmm(
        "g",
        features=["a", "b"],
        n_components=2,
        covariance_type=cov_type,
        half_life=float("inf"),
        seed=3,
    )
    out0 = pl.DataFrame(x, schema=["a", "b"]).rheon.fit_predict([spec]).unnest("g")
    out1 = pl.DataFrame(x_scaled, schema=["a", "b"]).rheon.fit_predict([spec]).unnest("g")

    c0 = out0["cluster"].to_numpy()
    c1 = out1["cluster"].to_numpy()
    assert np.array_equal(np.isnan(c0), np.isnan(c1)), (cov_type, exps)
    ok = ~np.isnan(c0)
    assert ok.sum() > 800
    assert np.array_equal(c0[ok], c1[ok]), (cov_type, exps)
    assert np.max(np.abs(out0["p_0"].to_numpy()[ok] - out1["p_0"].to_numpy()[ok])) < 1e-12
    assert np.max(np.abs(out0["dist"].to_numpy()[ok] - out1["dist"].to_numpy()[ok])) < 1e-11
    log_jac = float(np.sum(np.log(scales)))
    ll_diff = (out1["loglik"].to_numpy()[ok] + log_jac) - out0["loglik"].to_numpy()[ok]
    assert np.max(np.abs(ll_diff)) < 1e-10


@pytest.mark.parametrize("exp", [-14, 14])
def test_gmm_spherical_isotropic_power_of_two_equivariance(exp: int) -> None:
    """FABLE-B F9: spherical scales with mean variance -> exact isotropic equivariance."""
    x, _ = _two_clusters(n=1_500, d=2, seed=22)
    scale = 2.0**exp
    x_scaled = x * scale
    spec = rp.spec.gmm(
        "g",
        features=["a", "b"],
        n_components=2,
        covariance_type="spherical",
        half_life=float("inf"),
        seed=3,
    )
    out0 = pl.DataFrame(x, schema=["a", "b"]).rheon.fit_predict([spec]).unnest("g")
    out1 = pl.DataFrame(x_scaled, schema=["a", "b"]).rheon.fit_predict([spec]).unnest("g")
    c0 = out0["cluster"].to_numpy()
    c1 = out1["cluster"].to_numpy()
    assert np.array_equal(np.isnan(c0), np.isnan(c1))
    ok = ~np.isnan(c0)
    assert ok.sum() > 800
    assert np.array_equal(c0[ok], c1[ok])
    assert np.max(np.abs(out0["p_0"].to_numpy()[ok] - out1["p_0"].to_numpy()[ok])) < 1e-12
    ll_diff = (out1["loglik"].to_numpy()[ok] + 2.0 * math.log(scale)) - out0["loglik"].to_numpy()[
        ok
    ]
    assert np.max(np.abs(ll_diff)) < 1e-10


@pytest.mark.parametrize("cov_type", ["full", "diag", "tied", "spherical"])
def test_gmm_scale_oracle_matches_sklearn_on_standardized_features(cov_type: str) -> None:
    """FABLE-B F9 oracle: sklearn GaussianMixture on features divided by start-buffer sd
    with reg_covar=1e-6, mapped back to original units."""
    x, _ = _two_clusters(n=6_000, d=2, seed=31)
    scales = np.array([1e-3, 1e3]) if cov_type != "spherical" else np.array([1e-3, 1e-3])
    xs = x * scales

    spec = rp.spec.gmm(
        "g",
        features=["a", "b"],
        n_components=2,
        covariance_type=cov_type,
        half_life=float("inf"),
        seed=0,
    )
    bank = rp.ModelBank([spec])
    bank.fit(pl.DataFrame(xs, schema=["a", "b"]))
    coef = bank.coef().pivot(on="term", index="cluster", values="coef").sort("cluster")
    ours_w = np.array([r["weight"] for r in coef.iter_rows(named=True)])
    ours_m = np.array([[r["a"], r["b"]] for r in coef.iter_rows(named=True)])

    # Standardize by data sd (equivalent to start buffer sd up to sampling error)
    # and fit sklearn with reg_covar=1e-6, then map means back.
    sd = np.sqrt(np.mean(np.var(xs, axis=0))) if cov_type == "spherical" else np.std(xs, axis=0)
    z = xs / sd
    gm = GaussianMixture(
        n_components=2,
        covariance_type=cov_type,
        reg_covar=1e-6,
        tol=1e-8,
        max_iter=1000,
        random_state=0,
    ).fit(z)
    theirs_m = gm.means_ * sd
    theirs_w = gm.weights_

    o_ord = np.argsort(ours_m[:, 0])
    t_ord = np.argsort(theirs_m[:, 0])
    assert np.max(np.abs(ours_w[o_ord] - theirs_w[t_ord])) < 0.02
    assert np.max(np.abs((ours_m[o_ord] - theirs_m[t_ord]) / scales)) < 0.08


def test_gmm_numeric_reg_covar_keeps_exact_sklearn_absolute_meaning() -> None:
    """FABLE-B F9: explicit reg_covar=1e-6 reproduces 2.1.0 absolute floor."""
    x, _ = _two_clusters(n=2_000, d=2, seed=41)
    # At sd = 1e-4 (var = 1e-8 < 1e-6), explicit absolute reg_covar=1e-6 cannot identify
    # components (matching 2.1.0), whereas default reg_covar="scale" starts cleanly.
    x_tiny = x * 1e-4
    spec_abs = rp.spec.gmm(
        "g",
        features=["a", "b"],
        n_components=2,
        covariance_type="full",
        reg_covar=1e-6,
        half_life=float("inf"),
        seed=0,
    )
    out_abs = pl.DataFrame(x_tiny, schema=["a", "b"]).rheon.fit_predict([spec_abs]).unnest("g")
    assert out_abs["cluster"].null_count() == len(x_tiny)
    assert out_abs["withheld_reason"][-1] == "not_identified"

    # At unit scale, explicit reg_covar=1e-6 agrees with sklearn GaussianMixture(reg_covar=1e-6).
    spec_unit = rp.spec.gmm(
        "g",
        features=["a", "b"],
        n_components=2,
        covariance_type="full",
        reg_covar=1e-6,
        half_life=float("inf"),
        seed=0,
    )
    bank = rp.ModelBank([spec_unit])
    bank.fit(pl.DataFrame(x, schema=["a", "b"]))
    coef = bank.coef().pivot(on="term", index="cluster", values="coef").sort("cluster")
    ours_m = np.array([[r["a"], r["b"]] for r in coef.iter_rows(named=True)])
    gm = GaussianMixture(
        n_components=2, covariance_type="full", reg_covar=1e-6, tol=1e-8, random_state=0
    ).fit(x)
    assert (
        np.max(np.abs(ours_m[np.argsort(ours_m[:, 0])] - gm.means_[np.argsort(gm.means_[:, 0])]))
        < 0.08
    )


def test_gmm_reg_covar_validation() -> None:
    """Parameters rule: invalid reg_covar strings/numbers refused naming reg_covar."""
    with pytest.raises(ValueError, match="reg_covar"):
        rp.spec.gmm("g", features=["a", "b"], n_components=2, reg_covar="auto", half_life=50.0)  # type: ignore[arg-type]
    for bad in (0.0, -1e-6, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="reg_covar"):
            rp.ModelBank(
                [
                    rp.spec.gmm(
                        "g", features=["a", "b"], n_components=2, reg_covar=bad, half_life=50.0
                    )
                ]
            )
    # Explicit "scale" accepted and equals default spec
    s_default = rp.spec.gmm("g", features=["a", "b"], n_components=2, half_life=50.0)
    s_explicit = rp.spec.gmm(
        "g", features=["a", "b"], n_components=2, reg_covar="scale", half_life=50.0
    )
    assert s_default == s_explicit
