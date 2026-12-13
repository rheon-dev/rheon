import sys; sys.path.insert(0, sys.argv[1])
import numpy as np
from stab import run
def stream(seed, n, d, rho, sep, switch=0.02):
    rng = np.random.default_rng(seed)
    st = np.zeros(n, int)
    for i in range(1, n):
        st[i] = 1 - st[i - 1] if rng.random() < switch else st[i - 1]
    C = np.full((d, d), rho) + (1 - rho) * np.eye(d)
    L = np.linalg.cholesky(C)
    v = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(d)])
    return rng.standard_normal((n, d)) @ L.T + np.where(st[:, None] == 1, sep, -sep) * v[None, :], st
for d, rho, sep in ((4, 0.8, 0.35), (8, 0.8, 0.2), (4, 0.5, 0.4), (4, 0.3, 0.45)):
    for h in (30.0, 60.0, 100.0):
        out = {}
        for prior in ("ridge", "diag", "pooled"):
            r = []
            for seed in range(10):
                x, st = stream(seed, 4000, d, rho, sep)
                s, *_ = run(x, 2, h, prior=prior, warm=500, seed=seed, labels=st)
                r.append(np.mean(s[500:] == st[500:]))
            out[prior] = (np.mean(r), np.min(r))
        print(f"d={d} rho={rho} sep={sep} h={h}: " + "  ".join(f"{k} {v[0]:.3f} ({v[1]:.3f})" for k, v in out.items()))
