"""The veto's side effects on streams with no far target among the committed rows, 200 seeds a case (replica):
the gap's distribution and the row the refit commits at, gated step with and without the veto."""
import sys, pickle
from multiprocessing import Pool
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
from e11_veto import make_veto
VARIANTS = {"as gated": dict(pull="determined"), "veto": dict(pull="determined", hooks={"commit_veto": make_veto("student")})}
NS = 200
def one(arg):
    name, seed = arg
    p, X, y, w, hl = t.CASES[name](seed)
    lam = 0.5 ** (1 / hl) if np.isfinite(hl) else 1.0
    b, se = t.batch(p, X, y, t.weights_of(len(y), w, hl))
    out = {}
    for vn, kw in VARIANTS.items():
        m, pred = replica.run(X, y, w, lam=lam, **kw)
        com = [d["n"] for r, e, d in m.log if e == "check" and d["commit"]]
        out[vn] = (float(np.abs((m.beta - b) / se).max()), com[0] if com else 0, int((~np.isfinite(pred)).sum()))
    return (name, seed), out
if __name__ == "__main__":
    names = sys.argv[1:]
    with Pool(7) as pool:
        res = dict(pool.map(one, [(n, s) for n in names for s in range(NS)]))
    for name in names:
        print(name, f"({NS} seeds)")
        for vn in VARIANTS:
            a = np.array([res[(name, s)][vn] for s in range(NS)]); g = a[:, 0]
            q = np.quantile(g, [0.5, 0.95, 0.99]); w20 = g.reshape(-1, 20).max(1)
            rows, counts = np.unique(a[:, 1].astype(int), return_counts=True)
            print(f"   {vn:9s} gap median {q[0]:.3f} p95 {q[1]:.3f} p99 {q[2]:.3f} max {g.max():.3f} | worst of each 20: " + " ".join(f"{v:.2f}" for v in w20) + " | committed at " + ", ".join(f"{r}: {c}" for r, c in zip(rows, counts)) + f" | unpredicted max {int(a[:,2].max())}")
