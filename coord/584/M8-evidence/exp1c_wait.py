"""Rare events: the commit rule as coded, the rule that also asks the ridge's share of every coefficient to be
at most 1/16, and each with the checks' fits kept while the buffer fills. Gap to the penalized batch fit in SEs
at 2k, 10k and 50k rows, and the mean deviance of the out-of-sample predictions over the first 10k rows."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from glm_replica import Glm, batch_fit, working, dev

def run(fam, bt, N, seed, marks, rule, install):
    rng = np.random.default_rng(seed)
    k = len(bt)
    X = np.column_stack([np.ones(N), rng.standard_normal((N, k - 1))])
    eta = X @ bt
    y = (rng.random(N) < 1 / (1 + np.exp(-eta))).astype(float) if fam == "binomial" else rng.poisson(np.exp(eta)).astype(float)
    m = Glm(fam, k, rule=rule)
    m.install = install
    out, d = {}, 0.0
    for i in range(N):
        pred = m.step(X[i], y[i])
        if i < 10000:
            d += dev(fam, np.array([y[i]]), np.array([pred]))[0]
        if i + 1 in marks:
            n = i + 1
            bb, _, _ = batch_fit(fam, X[:n], y[:n], np.ones(n), 1.0)
            mu, W, _, _ = working(fam, X[:n] @ bb, y[:n])
            se = np.sqrt(np.diag(np.linalg.inv((X[:n] * W[:, None]).T @ X[:n] + np.eye(k))))
            out[n] = np.abs((m.b - bb) / se).max()
    mu_t = 1 / (1 + np.exp(-eta[:10000])) if fam == "binomial" else np.exp(eta[:10000])
    d0 = dev(fam, y[:10000], mu_t).sum()
    return m.commit_row or 0, out, d / d0

marks = [2000, 10000, 50000]
for fam, bt in [("binomial", np.array([-5.5, 0.5, 0.5])), ("poisson", np.array([-5.0, 0.3, 0.3]))]:
    for label, rule, install in [("as coded", "coded", False), ("as coded, fits kept", "coded", True),
                                 ("ridge share <= 1/16", "data", False), ("ridge share <= 1/16, fits kept", "data", True)]:
        res = [run(fam, bt, 50000, s, marks, rule, install) for s in range(6)]
        g = {n: [r[1][n] for r in res] for n in marks}
        print(f"{fam:9s} b0={bt[0]:5.1f} {label:31s} commit median {int(np.median([r[0] for r in res])):6d} | gap/SE median (max) "
              + "  ".join(f"@{n}: {np.median(g[n]):.2f} ({max(g[n]):.2f})" for n in marks)
              + f" | deviance of the first 10k predictions over the truth's: {np.mean([r[2] for r in res]):.3f}", flush=True)
