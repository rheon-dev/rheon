"""M19: the replay of gmm_start_sim.py with one change: a fit is ranked by likelihood only among fits
that are identified (condition 1), and an unidentified fit is not the next try's warm start.
Shows whether the start is then taken within the default buffer."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import gmm_start_sim as g

def identified(fit, eff, k):
    need = k + k * (k + 1) / 2
    return bool(all(eff > need) and all(np.linalg.eigvalsh(c - g.REG * np.eye(k)).min() > 0 for c in fit[2]))

orig = g.best_fit
def best_fit(x, K, warm, seed):
    if len(x) < K: return None
    k = x.shape[1]
    rng = np.random.default_rng(seed)
    cands = []
    if warm is not None and len(warm[0]) == K: cands.append(warm)
    s = g.kmeanspp(x, K, rng)
    if s is not None: cands.append(s)
    best = None
    for c in cands:
        try: r = g.em(x, c)
        except np.linalg.LinAlgError: r = None
        if r is None: continue
        sc = g.mean_ll(r[0], x); ok = identified(r[0], r[1], k)
        key = (ok, sc)
        if np.isfinite(sc) and (best is None or key > best[3]): best = (r[0], r[1], sc, key)
    return best and best[:3]
g.best_fit = best_fit

cases = [(5, 3, 4.0), (5, 3, 3.0), (10, 3, 4.0), (10, 4, 4.0), (20, 2, 6.0)]
for k, K, sep in cases:
    cap = 262144 // (8 * (k + 1)); res = []
    for seed in range(6):
        rng = np.random.default_rng(100 + seed)
        x = g.mixture(cap + 10, k, K, sep, rng)
        res.append(g.start_row(x, K, cap, seed))
    print(f"k={k} K={K} sep={sep}: cap {cap} rows ->", [(r[0], r[1]) for r in res], flush=True)
