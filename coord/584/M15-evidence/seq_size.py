"""Sequential (Fisher z) detector: size with the history's sigma estimated vs known.
Port of corrchange.rs sequential_stats / begin_monitoring at 3d174eac1 (one pair, gamma_b = 0)."""
import numpy as np
from scipy import optimize, stats

def sup_abs_bm_cdf(x):
    k = np.arange(0, 200)
    n = 2 * k + 1
    return 4 / np.pi * np.sum((-1.0) ** k / n * np.exp(-(n * n) * np.pi**2 / (8 * x * x)))

def q0(p):
    return optimize.brentq(lambda x: sup_abs_bm_cdf(x) - p, 0.3, 20)

def bartlett_sd(xi, g):
    # xi: (N, m), rows sum to 0 by construction
    m = xi.shape[1]
    v = np.sum(xi * xi, axis=1) / m
    for lag in range(1, min(m, g)):
        w = 1 - lag / g
        v += 2 * w * np.sum(xi[:, lag:] * xi[:, :-lag], axis=1) / m
    return np.sqrt(np.where(v > 0, v, np.nan))

def run(N, m, K, rho, alpha=0.05, seed=0, gen="gauss", known=False, crit_scale=None, tick=None):
    rng = np.random.default_rng(seed)
    n = m + K
    if gen == "gauss":
        a = rng.standard_normal((N, n)); e = rng.standard_normal((N, n))
    elif gen == "t5":
        g = np.sqrt(rng.chisquare(5, (N, n)) / 5)
        a = rng.standard_normal((N, n)) / g; e = rng.standard_normal((N, n)) / g
    x = a; y = rho * a + np.sqrt(1 - rho**2) * e
    if tick is not None:
        x = np.round(x / tick); y = np.round(y / tick)
    hx, hy = x[:, :m], y[:, :m]
    dx = hx - hx.mean(1, keepdims=True); dy = hy - hy.mean(1, keepdims=True)
    sx = np.sqrt((dx * dx).mean(1, keepdims=True)); sy = np.sqrt((dy * dy).mean(1, keepdims=True))
    with np.errstate(all="ignore"):
        u, v = dx / sx, dy / sy
        rh = (u * v).mean(1)
        xi = u * v - 0.5 * rh[:, None] * (u * u + v * v)
        g = max(int(np.floor(np.log(m))), 1)
        sd = bartlett_sd(xi, g)
        sd = np.where(1 - rh * rh <= 64 * np.finfo(float).eps, np.nan, sd)
        zh = np.arctanh(rh)
        mx, my = x[:, m:], y[:, m:]
        k = np.arange(1, K + 1)
        cx, cy = np.cumsum(mx, 1), np.cumsum(my, 1)
        cxx, cyy, cxy = np.cumsum(mx * mx, 1), np.cumsum(my * my, 1), np.cumsum(mx * my, 1)
        saa = cxx - cx * cx / k; sbb = cyy - cy * cy / k; sab = cxy - cx * cy / k
        p = saa * sbb
        rk = np.where(p > 0, sab / np.sqrt(np.where(p > 0, p, 1)), np.nan)
        rk = np.clip(rk, -1, 1)
        zk = np.arctanh(rk)
        info, info_h = k - 3.0, m - 3.0
        b = info / info_h
        w = 1 + b
        scale = np.ones(N) if known else (1 - rh * rh) / sd
        V = (info / np.sqrt(info_h)) * np.abs(zk - zh[:, None]) * scale[:, None] / w
    V[:, :3] = np.nan
    T = (K - 3) / (m - 3)
    crit = np.sqrt(T / (1 + T)) * q0(1 - alpha)
    if crit_scale is not None:
        crit = crit * crit_scale
    flagged = np.nanmax(np.where(np.isnan(V), -1, V), axis=1) > crit
    inf_flag = np.any(np.isinf(V), axis=1)
    first = np.argmax(np.where(np.isnan(V), -1, V) > crit, axis=1) + 1
    return flagged.mean(), inf_flag.mean(), np.median(first[flagged]) if flagged.any() else np.nan

if __name__ == "__main__":
    for m in (20, 50, 100, 250):
        for rho in (0.0, 0.6):
            est = run(20000, m, m, rho, seed=1)
            kn = run(20000, m, m, rho, seed=1, known=True)
            print(f"gauss m={m} rho={rho}: estimated sigma size={est[0]:.4f}  known sigma_z=1 size={kn[0]:.4f}")
    for m in (50, 250):
        est = run(20000, m, m, 0.0, seed=2, gen="t5")
        print(f"t5 m={m} rho=0: estimated sigma size={est[0]:.4f}")
