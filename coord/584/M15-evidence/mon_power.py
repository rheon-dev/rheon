"""monitor at a Bonferroni share: power at the shipped crit vs at the crit its own null law gives."""
import numpy as np
from mon_size import kq, GRID_SHIFT
from seq_size import bartlett_sd

def Qstat(x, y):
    T = x.shape[1]
    dx = x - x.mean(1, keepdims=True); dy = y - y.mean(1, keepdims=True)
    u = dx / np.sqrt((dx * dx).mean(1, keepdims=True)); v = dy / np.sqrt((dy * dy).mean(1, keepdims=True))
    r = (u * v).mean(1)
    xi = u * v - 0.5 * r[:, None] * (u * u + v * v)
    g = max(int(np.floor(np.log(T))), 1)
    return np.abs(np.cumsum(xi, 1)).max(1) / (np.sqrt(T) * bartlett_sd(xi, g))

def sim(N, T, rho0, rho1, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((N, T)); e = rng.standard_normal((N, T))
    rho = np.where(np.arange(T) < T // 2, rho0, rho1)
    return Qstat(a, rho * a + np.sqrt(1 - rho**2) * e)

for T in (100, 200, 500):
    alpha = 0.05 / 45
    crit = kq(alpha) - GRID_SHIFT / np.sqrt(T)
    null = np.concatenate([sim(20000, T, 0.3, 0.3, 900 + s) for s in range(20 if T < 500 else 8)])
    emp = np.quantile(null, 1 - alpha)
    for (r0, r1) in ((0.0, 0.6), (0.3, 0.8)):
        alt = np.concatenate([sim(20000, T, r0, r1, 950 + s) for s in range(2)])
        print(f"T={T} alpha=0.05/45: shipped crit={crit:.3f} (null size {np.mean(null>crit):.5f}); null's own 1-alpha quantile={emp:.3f}; "
              f"jump {r0}->{r1}: power shipped={np.mean(alt>crit):.3f}, at the null's own quantile={np.mean(alt>emp):.3f}")
