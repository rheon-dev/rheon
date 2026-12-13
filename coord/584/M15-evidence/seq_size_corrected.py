"""Sequential detector: a critical value that carries the uncertainty of the history's sigma-hat.
c*(nu) solves E_{s^2 ~ Gamma(nu/2, 2/nu)}[ P(Z_0 > c*s) ] = alpha  (the Student-t idea for a sup law);
nu-hat = 2m / ((kurt(xi) - 1) + 4*sum_{l>=1} w_l^2), from the history's own xi."""
import numpy as np
from scipy import optimize, integrate, stats
from seq_size import sup_abs_bm_cdf, q0, bartlett_sd

def cstar(nu, alpha=0.05):
    # quadrature over s^2 ~ Gamma(nu/2, scale 2/nu)
    qs = np.linspace(0.0005, 0.9995, 400)
    s = np.sqrt(stats.gamma.ppf(qs, nu / 2, scale=2 / nu))
    f = lambda c: np.mean([1 - sup_abs_bm_cdf(c * si) for si in s]) - alpha
    return optimize.brentq(f, 1.0, 30.0)

def run(N, m, K, rho, alpha=0.05, seed=0, gen="gauss"):
    rng = np.random.default_rng(seed)
    n = m + K
    if gen == "gauss":
        a = rng.standard_normal((N, n)); e = rng.standard_normal((N, n))
    else:
        g = np.sqrt(rng.chisquare(5, (N, n)) / 5)
        a = rng.standard_normal((N, n)) / g; e = rng.standard_normal((N, n)) / g
    x = a; y = rho * a + np.sqrt(1 - rho**2) * e
    hx, hy = x[:, :m], y[:, :m]
    dx = hx - hx.mean(1, keepdims=True); dy = hy - hy.mean(1, keepdims=True)
    sx = np.sqrt((dx * dx).mean(1, keepdims=True)); sy = np.sqrt((dy * dy).mean(1, keepdims=True))
    u, v = dx / sx, dy / sy
    rh = (u * v).mean(1)
    xi = u * v - 0.5 * rh[:, None] * (u * u + v * v)
    g = max(int(np.floor(np.log(m))), 1)
    sd = bartlett_sd(xi, g)
    kurt = (xi**4).mean(1) / (xi**2).mean(1) ** 2
    wsum = sum((1 - l / g) ** 2 for l in range(1, g))
    nu = 2 * m / ((kurt - 1) + 4 * wsum)
    zh = np.arctanh(rh)
    mx, my = x[:, m:], y[:, m:]
    k = np.arange(1, K + 1)
    cx, cy = np.cumsum(mx, 1), np.cumsum(my, 1)
    saa = np.cumsum(mx * mx, 1) - cx * cx / k; sbb = np.cumsum(my * my, 1) - cy * cy / k
    sab = np.cumsum(mx * my, 1) - cx * cy / k
    with np.errstate(all="ignore"):
        rk = np.clip(sab / np.sqrt(saa * sbb), -1, 1)
        zk = np.arctanh(rk)
        info, info_h = k - 3.0, m - 3.0
        b = info / info_h
        V = (info / np.sqrt(info_h)) * np.abs(zk - zh[:, None]) * ((1 - rh * rh) / sd)[:, None] / (1 + b)
    V[:, :3] = -1
    V = np.where(np.isnan(V), -1, V)
    T = (K - 3) / (m - 3)
    f = np.sqrt(T / (1 + T))
    grid = np.array([1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 1024])
    cg = np.array([cstar(n_) for n_ in grid])
    c_i = np.interp(np.log(np.clip(nu, grid[0], grid[-1])), np.log(grid), cg)
    vmax = V.max(1)
    return (vmax > f * q0(1 - alpha)).mean(), (vmax > f * c_i).mean(), np.median(nu), np.median(c_i)

if __name__ == "__main__":
    print("plain q0(0.95) =", round(q0(0.95), 4))
    for gen in ("gauss", "t5"):
        for m in (20, 50, 100, 250, 1000):
            N = 20000 if m < 1000 else 4000
            a, b, nu, c = run(N, m, m, 0.6 if gen == "gauss" else 0.0, seed=3, gen=gen)
            print(f"{gen} m={m}: size as shipped={a:.4f}  with c*(nu-hat)={b:.4f}  median nu-hat={nu:.1f} median c*={c:.3f}")
