"""monitor (linearised CUSUM) size at Bonferroni levels; port of monitor_pair at 3d174eac1."""
import numpy as np
from scipy import special
from seq_size import bartlett_sd

GRID_SHIFT = 0.5825971579390107
def kq(alpha):
    return special.kolmogi(alpha)  # sup|B| survival inverse

def mon(N, T, rho, seed, gen="gauss", ratio_jump=None):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((N, T)); e = rng.standard_normal((N, T))
    if gen == "t5":
        g = np.sqrt(rng.chisquare(5, (N, T)) / 5); a /= g; e /= g
    x = a; y = rho * a + np.sqrt(1 - rho**2) * e
    if ratio_jump:
        x = x.copy(); x[:, T // 2:] *= ratio_jump
    dx = x - x.mean(1, keepdims=True); dy = y - y.mean(1, keepdims=True)
    u = dx / np.sqrt((dx * dx).mean(1, keepdims=True)); v = dy / np.sqrt((dy * dy).mean(1, keepdims=True))
    r = (u * v).mean(1)
    xi = u * v - 0.5 * r[:, None] * (u * u + v * v)
    d = u * u - v * v
    g = max(int(np.floor(np.log(T))), 1)
    Q = np.abs(np.cumsum(xi, 1)).max(1) / (np.sqrt(T) * bartlett_sd(xi, g))
    R = np.abs(np.cumsum(d, 1)).max(1) / (np.sqrt(T) * bartlett_sd(d, g))
    return Q, R

if __name__ == "__main__":
    for T in (50, 100, 200, 1000):
        for alpha in (0.05, 0.05 / 45, 0.05 / 190):
            crit = kq(alpha) - GRID_SHIFT / np.sqrt(T)
            reps = 10 if T < 1000 else 4
            n = 0; tot = 0
            for s in range(reps):
                Q, R = mon(20000, T, 0.6, 500 + s)
                n += (Q > crit).sum(); tot += len(Q)
            print(f"monitor T={T} alpha={alpha:.5f}: size={n/tot:.5f} ({n/tot/alpha:.2f}x nominal)")
