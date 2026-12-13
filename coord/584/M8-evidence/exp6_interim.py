"""Each adaptive check fits its rows to convergence and, where the commit rule fails, throws the fit away:
the rows until the next check are predicted by the capped recursion. Keeping the fit (G and beta at it)
while the buffer goes on filling changes nothing after the commit (the commit refits the buffer from g(ybar))."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from glm_replica import Glm

def run(fam, k, N, seed, install, b0=0.5):
    rng = np.random.default_rng([500, seed, k])
    X = np.column_stack([np.ones(N), rng.standard_normal((N, k - 1))])
    beta = np.r_[b0, rng.normal(0, 0.5 / np.sqrt(k - 1), k - 1)]
    eta = X @ beta
    mu = np.exp(eta)
    y = rng.poisson(mu).astype(float) if fam == "poisson" else rng.gamma(0.5, mu / 0.5)
    m = Glm(fam, k)
    m.install = install
    err = []
    for i in range(N):
        e_hat = X[i] @ m.b
        if not m.done and i >= 16:
            err.append(abs(np.clip(e_hat, -30, 30) - eta[i]))
        m.step(X[i], y[i])
    return m.commit_row, np.mean(err), np.quantile(err, 0.9), m.b.copy()

for fam, k in [("poisson", 5), ("poisson", 21), ("gamma", 5), ("gamma", 21)]:
    for install in (False, True):
        res = [run(fam, k, 3000, s, install) for s in range(10)]
        print(f"{fam:8s} k={k:2d} {'fit kept at each check' if install else 'as coded':24s} commit median {int(np.median([r[0] for r in res]))} "
              f"mean |eta_hat - eta| over the waiting rows after 16: {np.mean([r[1] for r in res]):.3f}, 90th percentile {np.mean([r[2] for r in res]):.3f}")
    a = [run(fam, k, 3000, s, False)[3] for s in range(3)]
    b = [run(fam, k, 3000, s, True)[3] for s in range(3)]
    print("   coefficients at row 3000 equal with and without:", all(np.array_equal(x, y) for x, y in zip(a, b)))
