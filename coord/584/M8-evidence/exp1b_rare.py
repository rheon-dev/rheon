import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from glm_replica import Glm, batch_fit, working

def run(fam, b_true, N, seed, marks, **kw):
    rng = np.random.default_rng(seed)
    k = len(b_true)
    X = np.column_stack([np.ones(N), rng.standard_normal((N, k - 1))])
    eta = X @ b_true
    y = (rng.random(N) < 1 / (1 + np.exp(-eta))).astype(float) if fam == "binomial" else rng.poisson(np.exp(eta)).astype(float)
    m = Glm(fam, k, **kw)
    out = {}
    first = None
    for i in range(N):
        m.step(X[i], y[i])
        if m.commit_row and first is None:
            first = dict(m.last) if hasattr(m, "last") else {}
        if i + 1 in marks:
            n = i + 1
            bb, _, _ = batch_fit(fam, X[:n], y[:n], np.ones(n), 1.0)
            mu, W, _, _ = working(fam, X[:n] @ bb, y[:n])
            se = np.sqrt(np.diag(np.linalg.inv((X[:n] * W[:, None]).T @ X[:n] + np.eye(k))))
            out[n] = np.abs((m.b - bb) / se).max()
    return m.commit_row, m.commit_why, out, first

marks = [20000, 200000]
for fam, bt in [("binomial", np.array([-7.0, 0.5, 0.5])), ("poisson", np.array([-6.0, 0.3, 0.3])), ("binomial", np.array([-7.0])), ("poisson", np.array([-5.0]))]:
    for label, kw in [("adaptive (coded)", dict(adaptive=True)), ("refit_rows=200", dict(adaptive=False, refit_rows=200)),
                      ("refit_rows=2000", dict(adaptive=False, refit_rows=2000)),
                      ("adaptive + prior share <= 1/16", dict(adaptive=True, rule="data"))]:
        rows, whys, ga, gb = [], [], [], []
        for s in range(8):
            r, why, out, first = run(fam, bt, 200000, s, marks, **kw)
            rows.append(r); whys.append(why); ga.append(out[20000]); gb.append(out[200000])
        print(f"{fam:9s} k={len(bt)} b0={bt[0]:5.1f} {label:31s} commit median {int(np.median(rows)):6d} (min {min(rows)}, max {max(rows)}) {sorted(set(whys))} "
              f"gap/SE @20k med {np.median(ga):.2f} max {max(ga):.2f} @200k med {np.median(gb):.2f} max {max(gb):.2f}", flush=True)
