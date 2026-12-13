"""X1: the likelihood-ratio a true GARCH(1,1) offers against constant variance, at the true
parameters (a lower figure for the fitted LR), so the spent cuts of start_level.py can be
read against what a process to find gives at one full buffer of 16,372 rows."""
import numpy as np
rng = np.random.default_rng(58440)
def lr(alpha, beta, n, omega=1.0):
    h = omega / (1 - alpha - beta); e = np.empty(n); hs = np.empty(n)
    for t in range(n):
        hs[t] = h; e[t] = np.sqrt(h) * rng.standard_normal(); h = omega + alpha * e[t] ** 2 + beta * h
    ll1 = -0.5 * np.sum(np.log(hs) + e * e / hs)
    s2 = np.mean(e * e); ll0 = -0.5 * n * (np.log(s2) + 1)
    return 2 * (ll1 - ll0)
for a, b in ((0.05, 0.90), (0.03, 0.95), (0.02, 0.97), (0.10, 0.80), (0.02, 0.90)):
    v = [lr(a, b, 16372) for _ in range(8)]
    print(f"alpha={a:.2f} beta={b:.2f}: 2(l1-l0) at the truth over 16,372 rows: min {min(v):7.0f}  median {np.median(v):7.0f}")
