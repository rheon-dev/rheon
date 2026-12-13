"""Where the scale ratio moves, the linear CUSUM leaves its null law and the flag is withheld (null).
The quadrant CUSUM, s_t = sign(x_t - med_x) sign(y_t - med_y), reads no scale: E[s] = (2/pi) asin(rho) at any
positive scale path of either column. Size and power of each, T rows, one pair, alpha 0.05."""
import numpy as np
from mon_size import kq, GRID_SHIFT
from seq_size import bartlett_sd

def stats_(x, y):
    T = x.shape[1]
    g = max(int(np.floor(np.log(T))), 1)
    dx = x - x.mean(1, keepdims=True); dy = y - y.mean(1, keepdims=True)
    u = dx / np.sqrt((dx * dx).mean(1, keepdims=True)); v = dy / np.sqrt((dy * dy).mean(1, keepdims=True))
    r = (u * v).mean(1)
    xi = u * v - 0.5 * r[:, None] * (u * u + v * v)
    d = u * u - v * v
    Q = np.abs(np.cumsum(xi, 1)).max(1) / (np.sqrt(T) * bartlett_sd(xi, g))
    R = np.abs(np.cumsum(d, 1)).max(1) / (np.sqrt(T) * bartlett_sd(d, g))
    s = np.sign(x - np.median(x, 1, keepdims=True)) * np.sign(y - np.median(y, 1, keepdims=True))
    s = s - s.mean(1, keepdims=True)
    S = np.abs(np.cumsum(s, 1)).max(1) / (np.sqrt(T) * bartlett_sd(s, g))
    return Q, R, S

def sim(N, T, r0, r1, sx_jump, seed, at=0.5):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((N, T)); e = rng.standard_normal((N, T))
    rho = np.where(np.arange(T) < T // 2, r0, r1)
    x, y = a, rho * a + np.sqrt(1 - rho**2) * e
    x = x * np.where(np.arange(T) < int(at * T), 1.0, sx_jump)
    return stats_(x, y)

for T in (200, 1000):
    crit = kq(0.05) - GRID_SHIFT / np.sqrt(T)
    for (r0, r1, j, lab) in ((0.9, 0.9, 1.0, "stable, scales steady"), (0.9, 0.9, 2.0, "stable, x's scale doubles at 0.3T"),
                             (0.5, 0.8, 1.0, "0.5->0.8, scales steady"), (0.5, 0.8, 2.0, "0.5->0.8 and x's scale doubles at 0.3T")):
        Q, R, S = sim(8000, T, r0, r1, j, 77, at=0.3 if j != 1.0 else 0.5)
        flag = (Q > crit) & ~(R > crit); held = (Q > crit) & (R > crit)
        print(f"T={T} {lab}: shipped flag={flag.mean():.3f} withheld(null)={held.mean():.3f} | linear Q>crit={np.mean(Q>crit):.3f} | quadrant CUSUM>crit={np.mean(S>crit):.3f}")
