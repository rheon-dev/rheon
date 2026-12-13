# E2: regimes that share a strong correlation between features. The prior as coded, diag(psi), against the
# pooled within-state covariance (Friedman's RDA target), tracked the same way, same P0 = d.
import sys; sys.path.insert(0, sys.argv[1])
import numpy as np
from stab import run, share
def stream(seed, n, d, rho, sep, switch=0.02, absent=None):
    rng = np.random.default_rng(seed)
    st = np.zeros(n, int)
    for i in range(1, n):
        st[i] = 1 - st[i - 1] if rng.random() < switch else st[i - 1]
    if absent is not None:
        lo, hi = absent; st[lo:hi] = 0; st[hi:] = 1
    C = np.full((d, d), rho) + (1 - rho) * np.eye(d)
    L = np.linalg.cholesky(C)
    v = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(d)])
    x = rng.standard_normal((n, d)) @ L.T + np.where(st[:, None] == 1, sep, -sep) * v[None, :]
    return x, st
print("steady streams: share of rows in their true state after the warm-up, states seeded from the true labels (mean over 10 seeds, worst)")
for d, rho, sep in ((4, 0.8, 0.35), (4, 0.8, 0.25), (8, 0.8, 0.2), (4, 0.0, 0.5)):
    for h in (30.0, 100.0, 400.0):
        out = {}
        for prior in ("diag", "pooled"):
            r = []
            for seed in range(10):
                x, st = stream(seed, 4000, d, rho, sep)
                s, *_ = run(x, 2, h, prior=prior, warm=500, seed=seed, labels=st)
                r.append(np.mean(s[500:4000] == st[500:4000]))
            out[prior] = (np.mean(r), np.min(r))
        print(f"d={d} rho={rho} sep={sep} h={h}: diag {out['diag'][0]:.3f} ({out['diag'][1]:.3f})  pooled {out['pooled'][0]:.3f} ({out['pooled'][1]:.3f})")
print("a regime absent 20 half-lives, then back for 300 rows: share of its rows in its state")
for d, rho, sep in ((4, 0.8, 0.35), (4, 0.8, 0.25), (8, 0.8, 0.2)):
    for h in (30.0, 100.0):
        out = {}
        for prior in ("diag", "pooled"):
            r = []
            for seed in range(10):
                lo = 1500; hi = lo + int(20 * h); n = hi + 300
                x, st = stream(seed, n, d, rho, sep, absent=(lo, hi))
                s, *_ = run(x, 2, h, prior=prior, warm=500, seed=seed, labels=st)
                r.append(np.mean(s[hi + 5:n] == 1))
            out[prior] = (np.mean(r), np.min(r))
        print(f"d={d} rho={rho} sep={sep} h={h}: diag {out['diag'][0]:.3f} ({out['diag'][1]:.3f})  pooled {out['pooled'][0]:.3f} ({out['pooled'][1]:.3f})")
