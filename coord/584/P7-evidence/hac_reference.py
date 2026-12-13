"""P7 (552): diebold_mariano / clark_west null a key with at most 4 (lags + 1) rows (eval.py:4289-4297,
'a rule of thumb') and read every longer key against N(0, 1). The condition the count stands for is
that the Bartlett variance has few degrees of freedom when lags + 1 is not small beside n. Its
equivalent degrees of freedom are nu = 1.5 n / (lags + 1) (the kernel's 1 / (b * integral k^2),
b = (lags + 1) / n). Share of noise streams rejected at 5%, by the reference read:"""
import numpy as np
from scipy import stats
rng = np.random.default_rng(9)
reps = 100_000
def stat(d, lags):
    n = d.shape[1]
    dev = d - d.mean(axis=1, keepdims=True)
    s = (dev * dev).sum(axis=1)
    for l in range(1, lags + 1):
        s = s + 2.0 * (1.0 - l / (lags + 1.0)) * (dev[:, l:] * dev[:, :-l]).sum(axis=1)
    return d.mean(axis=1) * n / np.sqrt(s)
print("n    lags  rule now      | N(0,1)  | t(nu), nu = 1.5 n/(lags+1)")
for n, lags in ((10, 4), (20, 4), (21, 4), (40, 4), (40, 10), (45, 10), (40, 19), (100, 10), (200, 10), (1000, 10)):
    z = stat(rng.standard_normal((reps, n)), lags)
    nu = 1.5 * n / (lags + 1)
    now = "null" if n <= 4 * (lags + 1) else "read"
    print(f"{n:<4} {lags:<4}  {now:12s}  | {np.mean(np.abs(z) > 1.96):.3f}   | {np.mean(2 * stats.t.sf(np.abs(z), nu) < 0.05):.3f}  (nu {nu:.1f})")
