"""The gate over 200 seeds a case (the grid's are the first 20), replica: the worst coefficient's gap to
statsmodels (its SE) and the prediction drift, for the quadratic pull, the pooled mean as built, and the pooled
mean where the rows hold ln(mean) at the row to a variance of at most g, g = 1/4, 1/16 (the library's line), 1/64."""
import sys, pickle
from multiprocessing import Pool
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
VARIANTS = {"quadratic": dict(pull="quadratic"), "pooled": dict(pull="pooled"), "gate 1/4": dict(pull="determined", gate=0.25),
            "gate 1/16": dict(pull="determined", gate=1 / 16), "gate 1/64": dict(pull="determined", gate=1 / 64)}
NS = 200
def one(arg):
    name, seed = arg
    p, X, y, w, hl = t.CASES[name](seed)
    lam = 0.5 ** (1 / hl) if np.isfinite(hl) else 1.0
    b, se = t.batch(p, X, y, t.weights_of(len(y), w, hl))
    tail = slice(2 * len(y) // 3, None); eta = X[tail] @ b
    out = {}
    for vn, kw in VARIANTS.items():
        m, pred = replica.run(X, y, w, lam=lam, **kw)
        ratio = pred[tail] * np.where(eta > 0, eta, np.nan); ok = np.isfinite(ratio)
        out[vn] = ((m.beta - b) / se, float(abs(np.log(np.median(ratio[ok])))) if ok.any() else np.nan, int((~np.isfinite(pred)).sum()), m.nconj / max(m.nprox, 1))
    return (name, seed), out
if __name__ == "__main__":
    names = sys.argv[1:]
    with Pool(7) as pool:
        res = dict(pool.map(one, [(n, s) for n in names for s in range(NS)]))
    pickle.dump(res, open(f"{HERE}/e9_{'_'.join(n[:6] for n in names)}.pkl", "wb"))
    for name in names:
        print(name, f"({NS} seeds)")
        for vn in VARIANTS:
            z = np.array([res[(name, s)][vn][0] for s in range(NS)]); g = np.abs(z).max(1)
            dr = np.array([res[(name, s)][vn][1] for s in range(NS)]); un = np.array([res[(name, s)][vn][2] for s in range(NS)])
            q = np.quantile(g, [0.5, 0.95, 0.99]); w20 = g.reshape(-1, 20).max(1)
            print(f"   {vn:10s} gap median {q[0]:.3f} p95 {q[1]:.3f} p99 {q[2]:.3f} max {g.max():.3f} (seed {g.argmax()}) | worst of each 20: median {np.median(w20):.3f} range {w20.min():.3f}-{w20.max():.3f}"
                  f" | drift p95 {np.nanquantile(dr, 0.95):.3f} max {np.nanmax(dr):.3f}, past 0.5 on {(dr > 0.5).sum()} | signed mean " + " ".join(f"{v:+.3f}" for v in z.mean(0)) + f" | unpredicted mean {un.mean():.1f} max {un.max()}")
