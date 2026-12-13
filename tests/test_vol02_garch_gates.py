"""Review 2026-12-11, VOL-02 (FABLE-B F5): Gaussian QML kurtosis scaling
on ``garch`` start gates, checked through the bank against ``arch``'s
Bollerslev-Wooldridge robust vs. classic covariance and ``statsmodels``'
``het_arch`` robust ARCH-LM test."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from arch import arch_model
from statsmodels.stats.diagnostic import het_arch  # type: ignore[import-untyped]

from rheon import polars as rp

TIER = "essential"


def _sim_garch(n: int, df: int | None, seed: int) -> np.ndarray:
    rng = np.random.default_rng([20261213, df or 0, seed])
    burn = 500
    if df is None:
        z = rng.standard_normal(n + burn)
    else:
        z = rng.standard_t(df, n + burn) * math.sqrt((df - 2.0) / df)
    s, e = 2.5, 0.0
    out = np.empty(n)
    for t in range(n + burn):
        s = 0.05 + 0.08 * e * e + 0.90 * s
        e = math.sqrt(s) * z[t]
        if t >= burn:
            out[t - burn] = e
    return out


def _sim_iid(n: int, df: int | None, seed: int) -> np.ndarray:
    rng = np.random.default_rng([20261214, df or 0, seed])
    z = rng.standard_normal(n) if df is None else rng.standard_t(df, n) * math.sqrt((df - 2.0) / df)
    return 0.01 * z


def _started(spec: dict, r: np.ndarray) -> bool:
    out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"r": r})).unnest("g")
    return bool(out["var_r"].is_not_null().any())


def test_qml_kurtosis_scale_matches_arch_robust_vs_classic_covariance():
    """Oracle 1 (FABLE-B F5): under Gaussian QML, ``arch``'s Bollerslev-Wooldridge
    robust variance divided by its classic Fisher variance matches the scalar
    kurtosis factor ``c = max(1, (kappa_hat - 1) / 2)``, and the standard-error
    ratio matches ``sqrt(c)`` across normal, ``t(10)``, ``t(8)``, and ``t(5)``
    innovations (with tighter tolerance where the 8th moment is finite)."""
    c_vals: dict[str, float] = {}
    for label, df, var_tol, se_tol in [
        ("normal", None, 0.15, 0.10),
        ("t10", 10, 0.15, 0.10),
        ("t8", 8, 0.25, 0.15),
        ("t5", 5, 0.35, 0.20),
    ]:
        r = _sim_garch(20_000, df, seed=7)
        am = arch_model(r, mean="Zero", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
        res_c = am.fit(disp="off", cov_type="classic")
        res_r = am.fit(disp="off", cov_type="robust")
        z_hat = np.asarray(res_c.std_resid, dtype=float)
        m2 = float(np.mean(z_hat**2))
        m4 = float(np.mean(z_hat**4))
        kappa_hat = m4 / (m2 * m2)
        c_hat = max(1.0, 0.5 * (kappa_hat - 1.0))
        c_vals[label] = c_hat

        var_ratio = np.diag(np.asarray(res_r.param_cov, dtype=float)) / np.diag(
            np.asarray(res_c.param_cov, dtype=float)
        )
        se_ratio = np.asarray(res_r.std_err, dtype=float) / np.asarray(res_c.std_err, dtype=float)
        med_var = float(np.median(var_ratio))
        med_se = float(np.median(se_ratio))
        assert (1.0 - var_tol) * c_hat <= med_var <= (1.0 + var_tol) * c_hat, (
            label,
            c_hat,
            var_ratio,
        )
        assert (1.0 - se_tol) * math.sqrt(c_hat) <= med_se <= (1.0 + se_tol) * math.sqrt(c_hat), (
            label,
            math.sqrt(c_hat),
            se_ratio,
        )
    assert c_vals["normal"] <= 1.15 < c_vals["t10"] < c_vals["t8"] < c_vals["t5"], c_vals


def test_garch_start_gate_holds_heavy_tails_and_agrees_with_het_arch():
    """Oracle 2 (FABLE-B F5): through the bank, ``garch`` under Gaussian QML
    withholds i.i.d. ``t(3)`` and ``t(5)`` series at both the default start
    and explicit ``warm_rows=512``, matching ``statsmodels.stats.diagnostic.het_arch``'s
    robust ARCH-LM rejections on both heavy-tailed nulls and true GARCH series."""
    # Heavy-tailed i.i.d. nulls: before VOL-02, t(3) at warm_rows=512 falsely
    # started on ~28% of series (~17/60); after VOL-02 it stays near 0.
    n_null = 60
    spec_512 = rp.spec.garch("g", targets=["r"], warm_rows=512)
    spec_def = rp.spec.garch("g", targets=["r"])
    t3_starts_512 = 0
    t3_starts_def = 0
    t5_starts_512 = 0
    het_arch_t3_rej = 0
    for s in range(n_null):
        r3 = _sim_iid(1024, 3, seed=s)
        if _started(spec_512, r3):
            t3_starts_512 += 1
        if _started(spec_def, r3):
            t3_starts_def += 1
        res = het_arch(r3, nlags=1, store=False, result_object=False)
        if float(res[1]) < 0.001:
            het_arch_t3_rej += 1
        r5 = _sim_iid(1024, 5, seed=s)
        if _started(spec_512, r5):
            t5_starts_512 += 1

    assert t3_starts_512 <= 1, f"t(3) warm_rows=512 false starts: {t3_starts_512}/{n_null}"
    assert t3_starts_def == 0, f"t(3) default false starts: {t3_starts_def}/{n_null}"
    assert t5_starts_512 <= 1, f"t(5) warm_rows=512 false starts: {t5_starts_512}/{n_null}"
    assert het_arch_t3_rej <= 2, f"het_arch t(3) rejections: {het_arch_t3_rej}/{n_null}"

    # True Gaussian GARCH(0.05, 0.08, 0.90): both the bank's scaled start gate
    # and statsmodels' het_arch detect the process reliably.
    n_alt = 25
    garch_starts_def = 0
    garch_starts_512 = 0
    garch_starts_1024 = 0
    het_arch_alt_rej = 0
    spec_1024 = rp.spec.garch("g", targets=["r"], warm_rows=1024)
    for s in range(n_alt):
        r = _sim_garch(4096, None, seed=100 + s)
        if _started(spec_def, r):
            garch_starts_def += 1
        if _started(spec_512, r):
            garch_starts_512 += 1
        if _started(spec_1024, r):
            garch_starts_1024 += 1
        if float(het_arch(r, nlags=1, store=False, result_object=False)[1]) < 0.001:
            het_arch_alt_rej += 1

    assert garch_starts_def >= 22, f"Gaussian power default: {garch_starts_def}/{n_alt}"
    assert garch_starts_512 >= 23, f"Gaussian power warm=512: {garch_starts_512}/{n_alt}"
    assert garch_starts_1024 >= 23, f"Gaussian power warm=1024: {garch_starts_1024}/{n_alt}"
    assert het_arch_alt_rej >= 22, f"het_arch Gaussian power: {het_arch_alt_rej}/{n_alt}"


def test_garch_t_and_skewt_still_start_on_heavy_tailed_garch():
    """``dist="t"`` and ``dist="skewt"`` carry the tail in their likelihood and
    remain unaffected by Gaussian QML kurtosis scaling."""
    r = _sim_garch(2048, 5, seed=42)
    for dist in ("t", "skewt"):
        spec = rp.spec.garch("g", targets=["r"], dist=dist, warm_rows=512)
        assert _started(spec, r), f"dist={dist!r} failed to start on t(5) GARCH"
