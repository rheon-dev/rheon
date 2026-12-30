#!/usr/bin/env python3
"""Self-contained synthetic reproducer for rheon 2.2.0 -> 2.3.0 steady-state quantile accuracy loss.

Zero external data or proprietary dependencies (requires only numpy, polars, rheon).
Run identically under rheon==2.2.0 and rheon==2.3.0 to compare steady-state check loss, MAE,
empirical coverage P(y <= pred), prediction dispersion std(pred), and paired i.i.d. controls.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import numpy as np
import polars as pl
import rheon
import rheon.polars as rp


def check_loss(y: np.ndarray, yhat: np.ndarray, tau: float) -> float:
    e = y - yhat
    return float(np.mean(np.where(e >= 0.0, tau * e, (tau - 1.0) * e)))


def report(title: str, df: pl.DataFrame, specs: list[dict], taus: list[tuple[str, float]],
           warmup_col: str, warmup_min: int, slice_col: str, lo: float, hi: float) -> None:
    bank = rp.ModelBank(specs)
    out = pl.concat(list(bank.fit_predict_batches(df.lazy(), chunk_size=25_000)), rechunk=True)
    ss = out.filter(pl.col(warmup_col) >= warmup_min)
    y, h = ss["y"].to_numpy(), ss[slice_col].to_numpy()
    print(f"\n=== {title} | rheon=={rheon.__version__} ===")
    for name, tau in taus:
        p = ss[name].struct.field("pred_y").to_numpy()
        m = np.isfinite(p)
        for lbl, sm in [("steady_all", m), ("low_scale", m & (h < lo)), ("high_scale", m & (h >= hi))]:
            cl = check_loss(y[sm], p[sm], tau)
            mae = float(np.mean(np.abs(y[sm] - p[sm])))
            cov = 100.0 * float(np.mean(y[sm] <= p[sm]))
            print(f"  {name:5s} {lbl:10s}: check={cl:.5f}  mae={mae:.4f}  cov={cov:5.2f}%  std_pred={np.std(p[sm]):.3f}")


def run_scenario_a(*, clustered: bool, seed: int = 42) -> None:
    """Short-HL standardized tau=0.905 with transient group bursts & fixed 35m settlement embargo."""
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    n_ticks, rpt, n_groups = 2016, 40, 4  # 7 days @ 5-min ticks, 80,640 rows
    burst = np.zeros((n_ticks, n_groups))
    for g in range(n_groups):
        b = 0.0
        for t in range(n_ticks):
            b = 0.55 * b + (rng.exponential(1.2) if rng.random() < 0.08 else 0.0)
            burst[t, g] = b
    n = n_ticks * rpt
    t_idx = np.repeat(np.arange(n_ticks), rpt)
    grp = np.tile(np.repeat(np.arange(n_groups), rpt // n_groups), n_ticks)
    hor = rng.uniform(0.5, 22.0, size=n)
    X = rng.normal(0.0, 1.0, size=(n, 11))
    X[:, 0] = (hor - 10.0) / 6.0
    sh = burst[t_idx, grp] if clustered else burst[rng.integers(0, n_ticks, size=n), grp]
    beta = np.array([0.45, 0.35, 0.30, 0.25, 0.20, 0.15, 0.12, 0.18, 0.14, 0.10, 0.22])
    y = np.clip(X @ beta + 0.45 * sh + (np.exp(rng.normal(0.0, 0.55, size=n)) - 1.16) * 0.45, -6.0, 14.0)
    cols = {"clock": [t0 + timedelta(minutes=5 * int(t)) for t in t_idx],
            "grp": [f"g{int(g)}" for g in grp], "hor": hor, "tick": t_idx, "y": y}
    for j in range(11):
        cols[f"f{j}"] = X[:, j]
    specs = [rp.spec.quantile("q905", targets=["y"], features=[f"f{j}" for j in range(11)],
                              quantile=0.905, quantile_eps=0.18, quantile_refit_rows=0, ridge=0.25,
                              standardize=True, solve_every="15m", half_life="8h",
                              gap_cap="45m", embargo="35m", group="grp", clock="clock")]
    tag = "SCENARIO_A_BURSTS_EMBARGO" if clustered else "SCENARIO_A_IID_CONTROL"
    report(tag, pl.DataFrame(cols), specs, [("q905", 0.905)], "tick", 288, "hor", 3.0, 10.0)


def run_scenario_b(*, clustered: bool, seed: int = 42) -> None:
    """Multi-observation delayed-settlement episodes (label_clock) with heteroscedastic skewed noise."""
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    n_ep, polls, n_groups = 4500, 12, 4  # 10 days, 54,000 rows, 12 correlated polls/episode
    ep_start = np.sort(rng.uniform(0.0, 10.0 * 86400.0, size=n_ep))
    ep_grp = rng.integers(0, n_groups, size=n_ep)
    ep_shock, ar = np.zeros(n_ep), np.zeros(n_groups)
    for i in range(n_ep):
        g = ep_grp[i]
        ar[g] = 0.72 * ar[g] + rng.normal(0.0, 0.75)
        ep_shock[i] = ar[g] + (np.exp(rng.normal(0.0, 0.75)) - 1.32)
    n = n_ep * polls
    ep_id, grp = np.repeat(np.arange(n_ep), polls), np.repeat(ep_grp, polls)
    hor = np.clip(np.tile(np.linspace(24.0, 0.8, polls), n_ep) + rng.uniform(-0.3, 0.3, size=n), 0.2, 30.0)
    settle_s = np.repeat(ep_start, polls) + 27.0 * 60.0
    poll_s = settle_s - hor * 60.0 - 180.0
    x_ep = rng.normal(0.0, 1.0, size=(n_ep, 7))
    X7 = (x_ep[ep_id] + rng.normal(0.0, 0.4, size=(n, 7))) if clustered else rng.normal(0.0, 1.08, size=(n, 7))
    X = np.column_stack([(hor - 12.0) / 7.0, X7])
    scale = 0.35 + 0.11 * hor
    beta = np.array([1.1, 0.6, -0.45, 0.5, 0.3, -0.35, 0.4, -0.25])
    if clustered:
        eps = scale * (0.88 * ep_shock[ep_id] + 0.30 * rng.normal(0.0, 1.0, size=n))
    else:
        raw_s = rng.normal(0.0, 0.75 / np.sqrt(1.0 - 0.72**2), size=n) + (np.exp(rng.normal(0.0, 0.75, size=n)) - 1.32)
        eps = scale * (0.88 * raw_s + 0.30 * rng.normal(0.0, 1.0, size=n))
    y = np.clip(X @ beta + eps, -10.0, 25.0)
    order = np.argsort(poll_s, kind="mergesort")
    lclk_s = settle_s[order] if clustered else (poll_s[order] + 180.0)
    cols = {"clock": [t0 + timedelta(seconds=float(s)) for s in poll_s[order]],
            "label_clock": [t0 + timedelta(seconds=float(s)) for s in lclk_s],
            "grp": [f"g{int(g)}" for g in grp[order]], "hor": hor[order],
            "day": ((poll_s[order] - poll_s[order][0]) // 86400.0).astype(np.int32) + 1, "y": y[order]}
    for j in range(8):
        cols[f"f{j}"] = X[order, j]
    common = dict(targets=["y"], features=[f"f{j}" for j in range(8)], half_life="48h", ridge=0.25,
                  standardize=False, quantile_refit_rows=0, group="grp", clock="clock",
                  label_clock="label_clock", gap_cap="45m", solve_every="15m")
    specs = [rp.spec.quantile("q90", quantile=0.90, **common), rp.spec.quantile("q286", quantile=0.2857, **common)]
    tag = "SCENARIO_B_CLUSTERED_LCLK" if clustered else "SCENARIO_B_IID_CONTROL"
    report(tag, pl.DataFrame(cols), specs, [("q90", 0.90), ("q286", 0.2857)], "day", 4, "hor", 3.0, 15.0)


if __name__ == "__main__":
    run_scenario_a(clustered=True)
    run_scenario_a(clustered=False)
    run_scenario_b(clustered=True)
    run_scenario_b(clustered=False)
