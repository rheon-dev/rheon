"""B2c: size of corrchange monitor at the table's critical value (a port of crit_table.rs's
interpolation), off the table's grid, Gaussian rows at rho 0.6 (and t5 / AR(1) rows), against the
limit's (Kolmogorov less the grid shift). Seeds differ from the table's."""
import json, sys
import numpy as np
from scipy import special

def xi_of(rng, N, T, rho, gen="gauss", ar=0.0):
    a = rng.standard_normal((N, T)); e = rng.standard_normal((N, T))
    if ar:
        for t in range(1, T):
            a[:, t] = ar * a[:, t - 1] + np.sqrt(1 - ar * ar) * a[:, t]
            e[:, t] = ar * e[:, t - 1] + np.sqrt(1 - ar * ar) * e[:, t]
    if gen == "t5":
        g = np.sqrt(rng.chisquare(5, (N, T)) / 5); a /= g; e /= g
    x = a; y = rho * a + np.sqrt(1 - rho ** 2) * e
    dx = x - x.mean(1, keepdims=True); dy = y - y.mean(1, keepdims=True)
    u = dx / np.sqrt((dx * dx).mean(1, keepdims=True)); v = dy / np.sqrt((dy * dy).mean(1, keepdims=True))
    r = (u * v).mean(1)
    return u * v - 0.5 * r[:, None] * (u * u + v * v)


GRID_SHIFT = 0.5825971579390107
rows = sorted((json.loads(l) for l in open("table.jsonl")), key=lambda r: r["T"])
ALPHAS = rows[0]["alphas"]
u = np.sqrt(-np.log(ALPHAS))

def interp(xs, ys, x):
    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    i = min(max(int(np.searchsorted(xs, x, side="right")), 1), len(xs) - 1)
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]) if len(xs) > 1 else ys[0]

def row_at(r, g, a):
    per = [interp(u, c, np.sqrt(-np.log(a))) for c in r["crit"]]
    g = min(max(g, r["gammas"][0]), r["gammas"][-1])
    return interp(r["gammas"], per, g)

def crit(t, gamma, a):
    gamma = min(max(gamma, 1), t)
    def read(r):
        g = gamma if gamma <= 8 else gamma * r["T"] / t
        return row_at(r, g, a)
    Ts = [r["T"] for r in rows]
    i = int(np.searchsorted(Ts, t, side="right"))
    if i > 0 and Ts[i - 1] == t:
        return read(rows[i - 1])
    lo, hi = (rows[-2], rows[-1]) if i >= len(rows) else (rows[i - 1], rows[i])
    xl, xh, x = 1 / np.sqrt(lo["T"]), 1 / np.sqrt(hi["T"]), 1 / np.sqrt(t)
    yl, yh = read(lo), read(hi)
    return yl + (yh - yl) * (x - xl) / (xh - xl)

def bartlett_stat(xi, g):
    T = xi.shape[1]
    m = np.abs(np.cumsum(xi, 1)).max(1)
    f = np.fft.rfft(xi, 2 * T)
    acf = np.fft.irfft(f * np.conj(f), 2 * T)[:, :g]
    l = np.arange(g)
    v = acf @ ((1 - l / g) * np.where(l > 0, 2.0, 1.0)) / T
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(m / (np.sqrt(T) * np.sqrt(np.where(v > 0, v, np.nan))), nan=0.0)

if __name__ == "__main__":
    gen = sys.argv[1] if len(sys.argv) > 1 else "gauss"
    ar = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 200_000
    for T in (7, 30, 50, 100, 150, 300):
        for gname, g in (("auto", max(int(np.floor(np.log(T))), 1)), ("T/4", max(T // 4, 1)), ("T/2", max(T // 2, 1)), ("T", T)):
            rng = np.random.default_rng(99 + T + g)
            s = np.concatenate([bartlett_stat(xi_of(rng, 20000, T, 0.6, gen, ar), g) for _ in range(N // 20000)])
            out = []
            for a in (0.05, 0.01, 0.05 / 45, 0.05 / 190):
                c = crit(T, g, a); k = special.kolmogi(a) - GRID_SHIFT / np.sqrt(T)
                out.append(f"a={a:.5f}: table {np.mean(s > c) / a:.2f}x (limit {np.mean(s > k) / a:.2f}x)")
            print(f"{gen} ar={ar} T={T} g={gname}({g}): " + " | ".join(out), flush=True)
