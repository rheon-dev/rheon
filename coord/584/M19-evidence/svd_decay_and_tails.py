"""M19: (1) truncated incremental SVD under a decay against the exact EW covariance's eigenvalues;
(2) the size of Anderson's two-eigenvalue LR test at a true tie under normal and Student-t rows."""
import numpy as np
from scipy import stats

def run_decay(evals, r, n, hl, seed):
    rng = np.random.default_rng(seed)
    k = len(evals); q = min(r + 1, k); lam = 0.5 ** (1 / hl)
    x = rng.standard_normal((n, k)) * np.sqrt(evals)
    W = 0.0; m = np.zeros(k); V = np.zeros((q, k)); vals = np.zeros(q); C = np.zeros((k, k))
    for i in range(n):
        Wn = lam * W + 1.0; a, b = lam * W / Wn, 1.0 / Wn
        d = x[i] - m; m = m + b * d
        C = a * C + a * b * np.outer(d, d)
        if a > 0:
            S = np.vstack([np.sqrt(a * vals)[:, None] * V, np.sqrt(a * b) * d])
            _, s, vt = np.linalg.svd(S, full_matrices=False)
            V = vt[:q]; vals = s[:q] ** 2
        W = Wn
    ev, evec = np.linalg.eigh(C); ev = ev[::-1]; evec = evec[:, ::-1]
    cos = [abs(V[j] @ evec[:, j]) for j in range(r)]
    return vals, ev[:q], cos

print("(1) decay: kept vals vs exact EW eigenvalues, |cos| of kept vs exact direction")
for evals, r, hl in [([10, 4] + [1] * 18, 2, 100), ([10, 4] + [1] * 18, 2, 20), ([4, 2] + [1] * 48, 2, 100), ([4, 2] + [1] * 48, 2, 500)]:
    res = [run_decay(np.array(evals, float), r, 5000, hl, s) for s in range(4)]
    v = np.mean([o[0] for o in res], 0); e = np.mean([o[1] for o in res], 0); c = np.mean([o[2] for o in res], 0)
    print(" k=%d hl=%d true %s kept %s exact %s cos %s" % (len(evals), hl, evals[:3], np.round(v, 3), np.round(e, 3), np.round(c, 3)))

print("(2) size of the LR test (stat > 9.2103) at a true tie, batch eigenvalues, N rows")
def size(N, df, reps=4000, k=2, seed=0):
    rng = np.random.default_rng(seed); hit = 0
    for _ in range(reps):
        z = rng.standard_normal((N, k)) if df is None else rng.standard_t(df, size=(N, k))
        if df is not None:
            # multivariate t (elliptical): common chi-square mixing
            g = rng.standard_normal((N, k)); u = rng.chisquare(df, size=(N, 1)) / df
            z = g / np.sqrt(u)
        l = np.linalg.eigvalsh(np.cov(z.T, bias=True))
        am = l.mean(); st = (N - 1) * np.log(am * am / (l[0] * l[1]))
        hit += st > 9.210340371976184
    return hit / reps
for df in [None, 8, 5]:
    print("  df", df, [ (N, size(N, df)) for N in (200, 2000)])
print("  elliptical correction 1+kappa, kappa = 2/(df-4): df=8 ->", 1 + 2/4, "; P(chi2_2 > 9.21/1.5) =", stats.chi2.sf(9.2103/1.5, 2))
