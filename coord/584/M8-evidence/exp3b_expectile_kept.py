import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from exp3_expectile import Exp, exact
def one(tau, N, seed, marks, rule, install, adaptive=True, refit_rows=0):
    rng = np.random.default_rng(seed)
    p = 3
    X = np.column_stack([np.ones(N), rng.standard_normal((N, p - 1))])
    y = X @ np.array([1.0, 0.5, -0.5]) + rng.exponential(1.0, N)
    m = Exp(p, tau, rule=rule, adaptive=adaptive, refit_rows=refit_rows); m.install = install
    out = {}
    for i in range(N):
        m.step(X[i], y[i])
        if i + 1 in marks:
            n = i + 1
            bb = exact(X[:n], y[:n], np.ones(n), tau, 1e-6)
            r = y[:n] - X[:n] @ bb
            out[n] = np.abs(X[:n] @ (m.b - bb)).max() / (np.sqrt((r ** 2).mean()) * np.sqrt(p / n))
    return m.commit_row or 0, out
marks = [500, 2000, 8000, 20000]
for tau in (0.99, 0.999):
    for label, rule, install in [("as coded", "coded", False), ("as coded, fits kept", "coded", True),
                                 ("Kish of v·a", "kish_c", False), ("Kish of v·a, fits kept", "kish_c", True)]:
        res = [one(tau, 20000, s, marks, rule, install) for s in range(10)]
        print(f"tau {tau:5} {label:24s} commit median {int(np.median([r[0] for r in res])):6d} | gap in yardsticks, median (max) "
              + "  ".join(f"@{n}: {np.median([r[1][n] for r in res]):.2f} ({max(r[1][n] for r in res):.2f})" for n in marks), flush=True)
