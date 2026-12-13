"""Bias to the TRUE coefficients on the consistency stream (Poisson, truth 0.5, 0.3, -0.2), 2000 seeds:
the recursion as built, with the term, and the batch MLE. Mean of (estimate - truth) x n, with its
standard error over seeds; and the root mean square error of the intercept."""
import sys
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence")
import numpy as np
import replica as rp, replica2 as r2
truth = np.array([0.5, 0.3, -0.2]); CUTS = [2000, 8000]; S = 2000
data = [rp.poisson_stream(CUTS[-1], 10_000 + s, truth) for s in range(S)]
X = np.stack([d[0] for d in data]); Y = np.stack([d[1] for d in data])
def mle(c):
    B = np.tile(truth, (S, 1))
    for _ in range(30):
        mu = np.exp(np.einsum("snk,sk->sn", X[:, :c], B))
        H = np.einsum("sn,sni,snj->sij", mu, X[:, :c], X[:, :c]); g = np.einsum("sn,sni->si", Y[:, :c] - mu, X[:, :c])
        B = B + np.linalg.solve(H, g[..., None])[..., 0]
    return B
M = {c: mle(c) for c in CUTS}
for mode in ("built", "rho"):
    rep, n0 = r2.run(data, CUTS, np.inf, mode)
    for ci, c in enumerate(CUTS):
        d = (rep[:, ci] - truth) * c; m = (M[c] - truth) * c; g = (rep[:, ci] - M[c]) * c
        print(f"{mode:5s} n={c}: recursion - truth, mean x n {np.round(d.mean(0), 2)} (se {np.round(d.std(0) / np.sqrt(S), 2)}); "
              f"MLE - truth {np.round(m.mean(0), 2)}; recursion - MLE {np.round(g.mean(0), 3)} (se {np.round(g.std(0) / np.sqrt(S), 3)}); "
              f"intercept RMSE recursion {np.sqrt(((rep[:, ci, 0] - truth[0]) ** 2).mean()):.6f} MLE {np.sqrt(((M[c][:, 0] - truth[0]) ** 2).mean()):.6f}")
print("commit rows", np.unique(n0, return_counts=True))
