"""End-to-end and oracle tests for review 2026-12-11 VOL-01 and VOL-03.

- ``VOL-01``: ``rcov`` automatic bandwidth two-scale de-biasing of the sparse
  integrated variance (``IV = max(RV_sparse - 2 * n_sparse * omega2, iv_floor
  * RV_sparse)``, default ``iv_floor = 0.05``) against BNHLS (2011) and an
  independent numpy Parzen realized kernel oracle.
- ``VOL-03`` (FABLE-B F6): ``realized`` bipower variation scaled by
  ``NW / PW`` in both ``bns`` and emitted ``bv``, leaving tripower terms
  unscaled, verified against Huang & Tauchen (2005) by hand in numpy, iid
  normal null mean ``Z`` within ``±0.02`` at ``W = 20, 78, 390``, and settled
  decay agreement within ``<= 1e-12`` relative after 60 half-lives.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

import reference_realized as ref
from rheon import polars as rp

TIER = "essential"

C_STAR = (144.0 / 0.269) ** 0.2


def _parzen_weights(h: int) -> np.ndarray:
    x = np.arange(1, h + 1, dtype=float) / (h + 1.0)
    w = np.zeros_like(x)
    m1 = x <= 0.5
    m2 = (x > 0.5) & (x <= 1.0)
    w[m1] = 1.0 - 6.0 * x[m1] ** 2 + 6.0 * x[m1] ** 3
    u = 1.0 - x[m2]
    w[m2] = 2.0 * u**3
    return w


def _parzen_kernel_numpy(r: np.ndarray, h: int) -> float:
    """Independent numpy Parzen realized kernel with ``jitter = 2``."""
    y = np.empty(len(r) - 2, dtype=float)
    y[0] = 0.5 * r[0] + r[1]
    y[1:-1] = r[2:-2]
    y[-1] = r[-2] + 0.5 * r[-1]
    acc = float(np.dot(y, y))
    if h <= 0:
        return acc
    h_eff = min(h, len(y) - 1)
    w = _parzen_weights(h_eff)
    for lag in range(1, h_eff + 1):
        acc += 2.0 * float(w[lag - 1]) * float(np.dot(y[lag:], y[:-lag]))
    return acc


def _simulate_noisy_blocks(
    n: int, xi2: float, blocks: int, seed: int
) -> tuple[pl.DataFrame, list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    eff_sd = math.sqrt(1.0 / n)
    noise_sd = math.sqrt(xi2)
    all_r = []
    block_ids = []
    per_block: list[np.ndarray] = []
    for b in range(blocks):
        eff_p = np.concatenate([[0.0], np.cumsum(rng.normal(0.0, eff_sd, size=n))])
        obs_p = eff_p + rng.normal(0.0, noise_sd, size=n + 1)
        r = np.diff(obs_p)
        per_block.append(r)
        all_r.append(r)
        block_ids.append(np.full(n, b, dtype=np.int64))
    # Append a 1-row sentinel group so all ``blocks`` monotone blocks close.
    all_r.append(np.zeros(1, dtype=float))
    block_ids.append(np.array([blocks], dtype=np.int64))
    df = pl.DataFrame({"r": np.concatenate(all_r), "b": np.concatenate(block_ids)})
    return df, per_block


@pytest.mark.parametrize(
    ("n", "xi2", "blocks", "seed"),
    [
        (4_680, 1e-4, 24, 101),
        (4_680, 1e-3, 24, 102),
        (4_680, 1e-2, 24, 103),
        (23_400, 1e-4, 10, 104),
        (23_400, 1e-3, 10, 105),
        (23_400, 1e-2, 10, 106),
    ],
)
def test_vol01_rcov_auto_bandwidth_tracks_bnhls_and_numpy_oracle(
    n: int, xi2: float, blocks: int, seed: int
) -> None:
    """Simulated efficient price (IV = 1) + iid noise: de-biased automatic
    bandwidth stays within 10% of BNHLS at true ``xi`` for ``xi^2 >= 1e-3``,
    kernel mean stays within 5% of the oracle-H Parzen kernel across all cells
    (and unchanged at ``xi^2 = 1e-4``), and each block matches the hand numpy
    Parzen kernel to ``1e-12`` relative."""
    df, per_block = _simulate_noisy_blocks(n, xi2, blocks, seed)
    spec = rp.spec.rcov(
        "rk",
        features=["r"],
        group="b",
        group_close="monotone",
        block_rows=n,
        psd=False,
    )
    bank = rp.ModelBank([spec])
    bank.fit(df)
    closed = bank.closed_groups("rk")
    assert closed.height == blocks

    h_true = math.ceil(C_STAR * (xi2**0.4) * ((n - 2) ** 0.6))
    hs = []
    rks = []
    oracle_rks = []
    for row, r in zip(closed.iter_rows(named=True), per_block, strict=True):
        h_used = int(row["rcov_bandwidth_used"])
        rk_got = float(row["rcov"][0])
        rk_exact = _parzen_kernel_numpy(r, h_used)
        # Cancellation from gamma_0 (~ 2 n xi^2) down to IV (~ 1) scales
        # summation rounding by gamma_0; agreement holds to 1e-13 of gamma_0.
        gamma0 = float(np.dot(r, r))
        assert abs(rk_got - rk_exact) <= 1e-13 * max(gamma0, abs(rk_exact), 1.0)
        hs.append(h_used)
        rks.append(rk_got)
        oracle_rks.append(_parzen_kernel_numpy(r, h_true))

    h_mean = float(np.mean(hs))
    rk_mean = float(np.mean(rks))
    oracle_mean = float(np.mean(oracle_rks))

    assert abs(rk_mean / oracle_mean - 1.0) <= 0.05, (n, xi2, rk_mean, oracle_mean, h_mean, h_true)
    if xi2 >= 1e-3:
        assert abs(h_mean / h_true - 1.0) <= 0.10, (n, xi2, h_mean, h_true)
    if xi2 == 1e-4:
        spec_raw = rp.spec.rcov(
            "rk",
            features=["r"],
            group="b",
            group_close="monotone",
            block_rows=n,
            psd=False,
            iv_floor=1.0,
        )
        bank_raw = rp.ModelBank([spec_raw])
        bank_raw.fit(df)
        rk_raw_mean = float(
            np.mean([row["rcov"][0] for row in bank_raw.closed_groups("rk").iter_rows(named=True)])
        )
        assert abs(rk_mean / rk_raw_mean - 1.0) <= 0.01, (n, rk_mean, rk_raw_mean)


def test_vol01_iv_floor_keyword_refusals_and_both_sides_of_default() -> None:
    """Explicit ``iv_floor`` is refused outside ``(0, 1]`` or beside fixed
    ``bandwidth`` / non-kernel kinds naming ``iv_floor``, moves ``H``
    monotonically across ``0.01 < 0.05 < 0.5 < 1.0``, and omitted ``iv_floor``
    runs the 2-step Parzen pilot which escapes the 0.05 floor cap on heavy-noise
    blocks."""
    common = dict(features=["r"], group="b", group_close="monotone", block_rows=23_400, psd=False)
    for bad in (0.0, -0.1, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="iv_floor"):
            rp.spec.rcov("rk", iv_floor=bad, **common)
    for kind in ("plain", "preavg"):
        with pytest.raises(ValueError, match="iv_floor"):
            rp.spec.rcov("rk", kind=kind, iv_floor=0.05, **common)
    with pytest.raises(ValueError, match="iv_floor"):
        rp.spec.rcov("rk", bandwidth=10, iv_floor=0.05, **common)

    # At high noise (xi^2 = 0.05), RV_sparse - 2*n_sparse*omega2 <= 0 so the
    # fractional floor binds strictly across 0.01..1.0 while the default Parzen
    # pilot rises to track the true noise-to-signal ratio (~444 vs ~219).
    df, _ = _simulate_noisy_blocks(23_400, 5e-2, 1, seed=55)
    out = {}
    for label, kw in (
        ("default", {}),
        ("0.05", {"iv_floor": 0.05}),
        ("0.01", {"iv_floor": 0.01}),
        ("0.5", {"iv_floor": 0.5}),
        ("1.0", {"iv_floor": 1.0}),
    ):
        bank = rp.ModelBank([rp.spec.rcov("rk", **common, **kw)])
        bank.fit(df)
        out[label] = bank.closed_groups("rk").row(0, named=True)

    assert out["default"]["rcov_bandwidth_used"] > out["0.05"]["rcov_bandwidth_used"] + 100
    assert (
        out["0.01"]["rcov_bandwidth_used"]
        > out["0.05"]["rcov_bandwidth_used"]
        > out["0.5"]["rcov_bandwidth_used"]
        > out["1.0"]["rcov_bandwidth_used"]
    )


@pytest.mark.parametrize(("xi2", "seed"), [(3e-2, 201), (1e-1, 202)])
def test_rvl01_parzen_pilot_beats_fractional_floor_on_heavy_noise(xi2: float, seed: int) -> None:
    """Under heavy noise (`n * xi^2 > 190`), the 2-step Parzen pilot tracks
    BNHLS's optimal bandwidth and sharply reduces RMSE vs `iv_floor=0.05`."""
    n = 23_400
    blocks = 12
    df, _ = _simulate_noisy_blocks(n, xi2, blocks, seed)
    common = dict(features=["r"], group="b", group_close="monotone", block_rows=n, psd=False)
    bank = rp.ModelBank(
        [
            rp.spec.rcov("pilot", **common),
            rp.spec.rcov("floor05", iv_floor=0.05, **common),
        ]
    )
    bank.fit(df)
    p_rows = bank.closed_groups("pilot")
    f_rows = bank.closed_groups("floor05")

    h_true = math.ceil(C_STAR * (xi2**0.4) * ((n - 2) ** 0.6))
    p_h = float(np.mean([r["rcov_bandwidth_used"] for r in p_rows.iter_rows(named=True)]))
    p_rk = np.array([r["rcov"][0] for r in p_rows.iter_rows(named=True)])
    f_rk = np.array([r["rcov"][0] for r in f_rows.iter_rows(named=True)])
    rmse_p = math.sqrt(float(np.mean((p_rk - 1.0) ** 2)))
    rmse_f = math.sqrt(float(np.mean((f_rk - 1.0) ** 2)))

    assert abs(p_h / h_true - 1.0) <= 0.12, (xi2, p_h, h_true)
    assert rmse_p < rmse_f * 0.85, (xi2, rmse_p, rmse_f)


def test_rvl02_stride_refusal_and_small_sample_factor() -> None:
    """Automatic bandwidth refuses `iv_stride <= noise_stride` naming both
    strides, and explicit `iv_floor` divides the two-scale estimator by
    `1 - n_sparse / n_dense`."""
    common = dict(features=["r"], group="b", group_close="monotone", block_rows=4_680, psd=False)
    for ns, is_ in ((1, 1), (4, 4), (6, 2)):
        with pytest.raises(ValueError, match="iv_stride") as exc:
            rp.ModelBank([rp.spec.rcov("rk", noise_stride=ns, iv_stride=is_, **common)])
        assert "noise_stride" in str(exc.value)
    # Fixed bandwidth and plain/preavg still accept arbitrary positive strides.
    rp.spec.rcov("rk_fix", bandwidth=5, noise_stride=4, iv_stride=1, **common)
    rp.spec.rcov("rk_pl", kind="plain", noise_stride=4, iv_stride=1, **common)
    rp.spec.rcov("rk_pa", kind="preavg", noise_stride=4, iv_stride=1, **common)

    # Small-sample factor at iv_stride=2, xi^2=1e-3: H stays near BNHLS's 36.
    df, _ = _simulate_noisy_blocks(4_680, 1e-3, 16, seed=211)
    spec = rp.spec.rcov("rk", iv_stride=2, iv_floor=0.05, **common)
    bank = rp.ModelBank([spec])
    bank.fit(df)
    hs = [r["rcov_bandwidth_used"] for r in bank.closed_groups("rk").iter_rows(named=True)]
    h_true = math.ceil(C_STAR * (1e-3**0.4) * (4_678**0.6))
    assert abs(float(np.mean(hs)) / h_true - 1.0) <= 0.12, (float(np.mean(hs)), h_true)


@pytest.mark.parametrize(
    ("w", "n_windows", "seed"), [(20, 20_000, 20), (78, 10_000, 78), (390, 6_000, 390)]
)
def test_vol03_bns_null_mean_within_0_02_and_bv_unbiased(w: int, n_windows: int, seed: int) -> None:
    """FABLE-B F6: iid normal null mean BNS ``Z`` within ``±0.02`` at
    ``W = 20, 78, 390``, matching Huang & Tauchen's ``BV * W / (W - 1)``."""
    rng = np.random.default_rng(seed)
    r = rng.standard_normal((n_windows + 1) * w)
    df = pl.DataFrame({"r": r})
    spec = rp.spec.realized("v", targets=["r"], half_life=float("inf"), window_rows=w)
    out = rp.ModelBank([spec]).fit_predict(df).unnest("v")
    # Independent non-overlapping window reads at rows w, 2w, ..., n_windows*w.
    idx = np.arange(1, n_windows + 1) * w
    z = out["bns_r"].to_numpy()[idx]
    rv = out["rv_r"].to_numpy()[idx]
    bv = out["bv_r"].to_numpy()[idx]
    assert abs(float(np.mean(z))) <= 0.02, (w, float(np.mean(z)))
    assert abs(float(np.mean(bv) / np.mean(rv)) - 1.0) <= 0.02, (
        w,
        float(np.mean(bv) / np.mean(rv)),
    )

    # Spot-check exact Huang-Tauchen oracle agreement on the first 20 windows.
    for k in range(1, 21):
        win = r[(k - 1) * w : k * w]
        want = ref.measures(win)
        row = out.row(k * w, named=True)
        assert abs(row["bv_r"] - want["bv"]) <= 1e-13 * want["bv"]
        assert abs(row["bns_r"] - want["bns"]) <= 1e-11 * max(abs(want["bns"]), 1.0)


@pytest.mark.parametrize("half_life", [10.0, 20.0])
def test_vol03_settled_decay_within_1e12_relative_after_60_half_lives(half_life: float) -> None:
    """FABLE-B F6 settled-decay bound: after 60 half-lives, ``bv`` and ``bns``
    agree with the unscaled-BV formula to ``<= 1e-12`` relative (not to the
    bit, since ``NW / PW`` approaches 1 asymptotically)."""
    rng = np.random.default_rng(int(half_life) + 90)
    n = int(62 * half_life)
    r = 0.01 * rng.standard_normal(n)
    t = np.arange(n, dtype=float)
    w = np.ones(n, dtype=float)
    spec = rp.spec.realized("v", targets=["r"], half_life=half_life)
    out = rp.ModelBank([spec]).fit_predict(pl.DataFrame({"r": r})).unnest("v")

    start = int(60 * half_life)
    max_bv_rel = 0.0
    max_z_rel = 0.0
    for i in range(start, n, 17):
        want = ref.weighted(t[:i], r[:i], w[:i], half_life)
        # Recompute unscaled BV (`NW / PW = 1`) from the same exact sums.
        lw = np.exp2(-(t[i - 1] - t[:i]) / half_life)
        nw = math.fsum(lw)
        pw = math.fsum(lw[1:])
        bv_unscaled = want["bv"] * (pw / nw)
        n_kish = nw**2 / math.fsum(lw * lw)
        z_unscaled = (
            math.sqrt(n_kish)
            * (1.0 - bv_unscaled / want["rv"])
            / math.sqrt(ref.THETA * max(1.0, want["tq"] / bv_unscaled**2))
        )
        row = out.row(i, named=True)
        max_bv_rel = max(max_bv_rel, abs(row["bv_r"] - bv_unscaled) / bv_unscaled)
        max_z_rel = max(max_z_rel, abs(row["bns_r"] - z_unscaled) / max(abs(z_unscaled), 1.0))
    assert max_bv_rel <= 1e-12, (half_life, max_bv_rel)
    assert max_z_rel <= 1e-12, (half_life, max_z_rel)
