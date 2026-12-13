"""sequential, default Bonferroni, 10 features (45 pairs): share of cycles ending in a flag with nothing changed."""
import numpy as np
from seq_size import q0, bartlett_sd

def fwer(N, m, K, d, rho, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    n = m + K
    z = rng.standard_normal((N, n, d)); f = rng.standard_normal((N, n, 1))
    X = np.sqrt(rho) * f + np.sqrt(1 - rho) * z
    npairs = d * (d - 1) // 2
    T = (K - 3) / (m - 3)
    crit = np.sqrt(T / (1 + T)) * q0(1 - alpha / npairs)
    k = np.arange(1, K + 1)
    best = np.zeros(N)
    for a in range(d):
        for b in range(a + 1, d):
            x, y = X[:, :, a], X[:, :, b]
            hx, hy = x[:, :m], y[:, :m]
            dx = hx - hx.mean(1, keepdims=True); dy = hy - hy.mean(1, keepdims=True)
            u = dx / np.sqrt((dx * dx).mean(1, keepdims=True)); v = dy / np.sqrt((dy * dy).mean(1, keepdims=True))
            rh = (u * v).mean(1)
            xi = u * v - 0.5 * rh[:, None] * (u * u + v * v)
            sd = bartlett_sd(xi, max(int(np.log(m)), 1))
            mx, my = x[:, m:], y[:, m:]
            cx, cy = np.cumsum(mx, 1), np.cumsum(my, 1)
            saa = np.cumsum(mx * mx, 1) - cx * cx / k; sbb = np.cumsum(my * my, 1) - cy * cy / k
            sab = np.cumsum(mx * my, 1) - cx * cy / k
            with np.errstate(all="ignore"):
                rk = np.clip(sab / np.sqrt(saa * sbb), -1, 1)
                bb = (k - 3.0) / (m - 3.0)
                V = (k - 3.0) / np.sqrt(m - 3.0) * np.abs(np.arctanh(rk) - np.arctanh(rh)[:, None]) * ((1 - rh * rh) / sd)[:, None] / (1 + bb)
            V[:, :3] = 0
            best = np.maximum(best, np.nan_to_num(V, nan=0).max(1))
    return (best > crit).mean()

for m in (50, 100, 250):
    for rho in (0.0, 0.5):
        r = np.mean([fwer(2000, m, m, 10, rho, seed=40 + s) for s in range(3)])
        print(f"10 features, bonferroni, alpha 0.05, m=K={m}, equicorrelation {rho}: cycles flagged with nothing changed = {r:.3f}")
