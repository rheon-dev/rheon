"""Where the ridge, not the data, makes every leverage small, the adaptive refit commits at its first check."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from glm_replica import Glm, batch_fit, working

def run(fam, b_true, N, seed, **kw):
    rng = np.random.default_rng(seed)
    k = len(b_true)
    X = np.column_stack([np.ones(N), rng.standard_normal((N, k - 1))])
    eta = X @ b_true
    if fam == "binomial":
        y = (rng.random(N) < 1 / (1 + np.exp(-eta))).astype(float)
    else:
        y = rng.poisson(np.exp(eta)).astype(float)
    m = Glm(fam, k, **kw)
    out = {}
    marks = [2000, 20000] if N >= 20000 else [N]
    for i in range(N):
        m.step(X[i], y[i])
        if i + 1 in marks:
            n = i + 1
            bb, _, _ = batch_fit(fam, X[:n], y[:n], np.ones(n), 1.0)
            mu, W, _, _ = working(fam, X[:n] @ bb, y[:n])
            cov = np.linalg.inv((X[:n] * W[:, None]).T @ X[:n] + np.eye(k))
            se = np.sqrt(np.diag(cov))
            out[n] = np.abs((m.b - bb) / se).max()
    return m.commit_row, m.commit_why, out

cases = [
    ("binomial", np.array([-4.6, 0.5, 0.5])),
    ("binomial", np.array([-3.0, 0.5, 0.5])),
    ("poisson", np.array([-4.0, 0.3, 0.3])),
    ("poisson", np.array([1.0, 0.3, 0.3])),
]
N = 20000
seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
for fam, bt in cases:
    for label, kw in [("adaptive (coded)", dict(adaptive=True)),
                      ("refit_rows=200", dict(adaptive=False, refit_rows=200)),
                      ("adaptive + prior share <= 1/16", dict(adaptive=True, rule="data"))]:
        rows, whys, g2, g20 = [], [], [], []
        for s in seeds:
            r, why, out = run(fam, bt, N, s, **kw)
            rows.append(r); whys.append(why); g2.append(out[2000]); g20.append(out[20000])
        print(f"{fam:9s} b0={bt[0]:5.1f} {label:32s} commit rows median {int(np.median(rows)):5d} (min {min(rows)}, max {max(rows)}) "
              f"why {sorted(set(whys))}  gap/SE @2k med {np.median(g2):.2f} max {max(g2):.2f}  @20k med {np.median(g20):.2f} max {max(g20):.2f}")
