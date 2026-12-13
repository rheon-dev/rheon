"""M19: one-row-at-a-time truncated incremental SVD in the mean form (streampca.rs learn_svd),
replayed with numpy's SVD in place of the Jacobi rotation (same singular values/vectors).
Reports the kept variances against the true eigenvalues, and the eigengap statistic."""
import numpy as np

def run(evals, n_components, n, seed, t_df=None):
    rng = np.random.default_rng(seed)
    k = len(evals)
    q = min(n_components + 1, k)
    if t_df is None:
        z = rng.standard_normal((n, k))
    else:
        z = rng.standard_t(t_df, size=(n, k)) / np.sqrt(t_df / (t_df - 2))
    x = z * np.sqrt(evals)
    W = 0.0; m = np.zeros(k); V = np.zeros((q, k)); vals = np.zeros(q)
    for i in range(n):
        Wn = W + 1.0
        a, b = W / Wn, 1.0 / Wn
        d = x[i] - m
        m = m + b * d
        if a > 0:
            S = np.vstack([np.sqrt(a * vals)[:, None] * V, np.sqrt(a * b) * d])
            _, s, vt = np.linalg.svd(S, full_matrices=False)
            V = vt[:q]; vals = s[:q] ** 2
        W = Wn
    C = np.cov(x.T, bias=True)
    ev = np.sort(np.linalg.eigvalsh(C))[::-1]
    return vals, ev[:q], W

for evals, r in [([10, 4] + [1] * 18, 2), ([4, 2] + [1] * 48, 2), ([9, 1, .25, .25, .25], 2), ([3, 2.5] + [1]*18, 2)]:
    out = [run(np.array(evals, float), r, 20000, s) for s in range(4)]
    v = np.mean([o[0] for o in out], axis=0); e = np.mean([o[1] for o in out], axis=0)
    N = out[0][2]
    def stat(l, m):
        am = 0.5 * (l + m); return (N - 1) * np.log(am * am / (l * m))
    print("true", evals[:4], "k", len(evals))
    print("  kept vals      ", np.round(v, 3))
    print("  batch top evals", np.round(e, 3))
    print("  gap stat last emitted vs neighbour: kept %.1f  batch %.1f" % (stat(v[r-1], v[r]), stat(e[r-1], e[r])))
