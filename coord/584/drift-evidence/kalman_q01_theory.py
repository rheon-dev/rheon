"""What an exactly unbiased noise estimate reads in the grid's three statistics: sqrt of the EW mean
(half-life 500, a row counting once) of 6,000 iid chi-square(1) draws, rows 2,000 on; 20,000 streams,
then the worst and the nearest-rank p95 of 50 streams' gaps to 1, as the ledger summarizes them."""
import numpy as np
from scipy.signal import lfilter
lam = 2.0 ** (-1 / 500); n = 6000; R = 20000
rng = np.random.default_rng(1)
den = (1 - lam ** np.arange(1, n + 1)) / (1 - lam)
med = np.empty(R); q01 = np.empty(R); q99 = np.empty(R)
for i in range(0, R, 500):
    c = rng.chisquare(1, size=(500, n))
    m = np.sqrt(lfilter([1.0], [1.0, -lam], c, axis=1) / den)[:, 2000:]
    med[i:i+500] = np.median(m, 1); q01[i:i+500], q99[i:i+500] = np.quantile(m, [0.01, 0.99], axis=1)
print("n_eff = (1+lam)/(1-lam) =", round((1 + lam) / (1 - lam), 1), "; sd of the ratio about", round(0.5 * np.sqrt(2 * (1 - lam) / (1 + lam)), 4))
for name, v in (("median", med), ("q01", q01), ("q99", q99)):
    g = np.abs(v - 1).reshape(-1, 50)
    worst = g.max(1); p95 = np.sort(g, 1)[:, 47]
    print(f"{name:6s}: a stream's value: mean {v.mean():.4f} sd {v.std():.4f} | over 50 streams, worst gap: mean {worst.mean():.4f}, 5%..95% {np.quantile(worst,.05):.4f}..{np.quantile(worst,.95):.4f} | p95 gap: mean {p95.mean():.4f}, 5%..95% {np.quantile(p95,.05):.4f}..{np.quantile(p95,.95):.4f}")
