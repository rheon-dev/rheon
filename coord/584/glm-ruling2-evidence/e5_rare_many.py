"""rare_category_near_0 over 200 seeds (the grid's are the first 20), replica (held to the wheels at 1e-11):
the worst coefficient's gap and the rare slope's signed gap to statsmodels, quadratic pull against pooled."""
import sys, pickle
from multiprocessing import Pool
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
NAME = sys.argv[1] if len(sys.argv) > 1 else "rare_category_near_0"
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 200
def one(seed):
    p, X, y, w, hl = t.CASES[NAME](seed)
    lam = 0.5 ** (1 / hl) if np.isfinite(hl) else 1.0
    b, se = t.batch(p, X, y, t.weights_of(len(y), w, hl))
    out = {}
    for pull in ("quadratic", "pooled"):
        m, pred = replica.run(X, y, w, pull=pull, lam=lam)
        out[pull] = (m.beta - b) / se
    return seed, out
if __name__ == "__main__":
    with Pool(6) as pool:
        res = dict(pool.map(one, range(NS)))
    pickle.dump(res, open(f"{HERE}/e5_{NAME}.pkl", "wb"))
    for pull in ("quadratic", "pooled"):
        z = np.array([res[s][pull] for s in range(NS)])
        worst = np.abs(z).max(1)
        q = np.quantile(worst, [0.5, 0.9, 0.95, 0.99])
        print(f"{NAME} {pull:9s} {NS} seeds: worst-coefficient gap median {q[0]:.3f} p90 {q[1]:.3f} p95 {q[2]:.3f} p99 {q[3]:.3f} max {worst.max():.3f} (seed {worst.argmax()}) | seeds past 0.538: {(worst > 0.538).sum()}, past 0.75: {(worst > 0.75).sum()}, past 1.2: {(worst > 1.2).sum()}")
        print("    signed, by coefficient: mean " + " ".join(f"{v:+.3f}" for v in z.mean(0)) + " | sd " + " ".join(f"{v:.3f}" for v in z.std(0, ddof=1)) + " | rms " + " ".join(f"{v:.3f}" for v in np.sqrt((z**2).mean(0))))
        # windows of 20 seeds: the worst of each, as the grid would read a different 20
        w20 = worst.reshape(-1, 20).max(1)
        print("    the worst of each block of 20 seeds: " + " ".join(f"{v:.2f}" for v in w20))
