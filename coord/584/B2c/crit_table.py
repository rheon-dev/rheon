"""B2c (PLAN 584 M15-2, M15-7): the finite-T null law of corrchange monitor's linear CUSUM
max_j |sum_{t<=j} xi_t| / (sqrt(T) * D), D the Bartlett long-run sd of xi at bandwidth g
(lag l weighted 1 - l/g, lags 0..g-1), xi formed exactly as the model forms it from Gaussian
rows (span means, population sds, the span's correlation). For Gaussian rows the statistic's
law is the same at every correlation (in the sample-whitened coordinates xi is
(1 - r^2)/2 (z1^2 - z2^2), and the scale cancels), so the rows are drawn at rho = 0.

Usage: crit_table.py T [reps] -> prints one JSON line {T, gammas, alphas, crit[g][a]}."""
import json
import sys
import numpy as np

BETAS = [0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ALPHAS = [0.2, 0.1, 0.05, 0.025, 0.01, 0.005, 0.0025, 0.001, 5e-4, 2.5e-4, 1e-4]

def gammas_for(T):
    gs = sorted(set(range(1, 9)) | {max(1, int(round(b * T))) for b in BETAS})
    return [g for g in gs if g <= T]

def chunk_stats(rng, n, T, gs):
    x = rng.standard_normal((n, T)); y = rng.standard_normal((n, T))
    dx = x - x.mean(1, keepdims=True); dy = y - y.mean(1, keepdims=True)
    u = dx / np.sqrt((dx * dx).mean(1, keepdims=True)); v = dy / np.sqrt((dy * dy).mean(1, keepdims=True))
    r = (u * v).mean(1)
    xi = u * v - 0.5 * r[:, None] * (u * u + v * v)
    m = np.abs(np.cumsum(xi, 1)).max(1)
    f = np.fft.rfft(xi, 2 * T)
    acf = np.fft.irfft(f * np.conj(f), 2 * T)[:, :T]
    W = np.zeros((T, len(gs)))
    for k, g in enumerate(gs):
        l = np.arange(g)
        W[l, k] = (1 - l / g) * np.where(l > 0, 2.0, 1.0)
    lrv = acf @ W / T
    with np.errstate(invalid="ignore", divide="ignore"):
        s = m[:, None] / (np.sqrt(T) * np.sqrt(np.where(lrv > 0, lrv, np.nan)))
    return np.nan_to_num(s, nan=0.0)

if __name__ == "__main__":
    T = int(sys.argv[1]); reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2_500_000
    gs = gammas_for(T)
    rng = np.random.default_rng(584_000 + T)
    chunk = max(1000, min(50_000, 20_000_000 // T))
    out = []
    done = 0
    while done < reps:
        n = min(chunk, reps - done)
        out.append(chunk_stats(rng, n, T, gs).astype(np.float64))
        done += n
    s = np.concatenate(out)
    crit = [[float(np.quantile(s[:, k], 1 - a)) for a in ALPHAS] for k in range(len(gs))]
    print(json.dumps({"T": T, "reps": reps, "gammas": gs, "alphas": ALPHAS, "crit": crit}))
