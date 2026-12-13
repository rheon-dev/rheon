"""B2c: monitor's linear CUSUM, as built (Q with D-hat under the null) against the studentised
max-t form (D-hat of the residuals about the fitted step at each j, exact Bartlett), size at
Bonferroni shares, auto and configured bandwidths. Port of monitor_pair's xi."""
import sys
import numpy as np
from scipy import special

GRID_SHIFT = 0.5825971579390107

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

def stats(xi, g):
    N, T = xi.shape
    S = np.concatenate([np.zeros((N, 1)), np.cumsum(xi, 1)], 1)  # S[:, k] = sum of first k
    S[:, -1] = 0.0
    lags = range(0, min(T, g))
    A = {l: (xi[:, l:] * xi[:, :T - l]).sum(1) for l in lags}
    lrv0 = sum((1 - l / g) * (1 if l == 0 else 2) * A[l] for l in lags) / T
    j = np.arange(1, T)
    Sj = S[:, 1:T]
    Q = np.abs(Sj).max(1) / np.sqrt(T * np.where(lrv0 > 0, lrv0, np.nan))
    mu1 = Sj / j; mu2 = -Sj / (T - j)
    lrv = np.zeros((N, T - 1))
    for l in lags:
        w = (1 - l / g) * (1 if l == 0 else 2)
        jl = np.minimum(j + l, T)
        P1 = mu1 * (S[:, jl] - S[:, [l]]) + mu2 * (S[:, [T]] - S[:, jl])
        jm = np.maximum(j - l, 0)
        P2 = mu1 * S[:, jm] + mu2 * (S[:, [T - l]] - S[:, jm])
        n11 = np.maximum(j - l, 0)
        n21 = np.maximum(np.minimum(j + l, T) - np.maximum(j, l), 0)
        n22 = np.maximum(T - j - l, 0)
        P3 = mu1 * mu1 * n11 + mu1 * mu2 * n21 + mu2 * mu2 * n22
        lrv += w * (A[l][:, None] - P1 - P2 + P3) / T
    with np.errstate(invalid="ignore", divide="ignore"):
        Qs = np.abs(Sj) / np.sqrt(T * np.where(lrv > 0, lrv, np.nan))
    return Q, np.nanmax(Qs, 1)

if __name__ == "__main__":
    rho = 0.6
    gen = sys.argv[1] if len(sys.argv) > 1 else "gauss"
    ar = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    for T in (50, 100, 200):
        for gname, g in (("auto", max(int(np.floor(np.log(T))), 1)), ("T/4", T // 4), ("T/2", T // 2)):
            rng = np.random.default_rng(7 + T)
            Qa, Qsa = [], []
            for _ in range(5):
                Q, Qs = stats(xi_of(rng, 8000, T, rho, gen, ar), g)
                Qa.append(Q); Qsa.append(Qs)
            Q = np.concatenate(Qa); Qs = np.concatenate(Qsa)
            row = []
            for alpha in (0.05, 0.05 / 45, 0.05 / 190):
                crit = special.kolmogi(alpha) - GRID_SHIFT / np.sqrt(T)
                row.append(f"a={alpha:.5f}: Q {np.mean(Q > crit) / alpha:.2f}x  Q* {np.mean(Qs > crit) / alpha:.2f}x")
            print(f"{gen} ar={ar} T={T} g={gname}({g}): " + " | ".join(row), flush=True)
