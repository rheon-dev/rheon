"""Is the gate still needed once the commit condition is in, and does its line matter then? 200 seeds of
rare_category_near_0 and eta_to_the_edge, 20 of first_y_huge and outlier_at_row_30 (replica), commit condition
on in every row: the pooled step ungated, and gated at 4, 16 (the library's line) and 64 rows."""
import sys
from multiprocessing import Pool
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
from e17_veto_lnmean import lnmean_veto
V = {"ungated": dict(pull="pooled"), "gate 4 rows": dict(pull="determined", gate=0.25), "gate 16 rows": dict(pull="determined", gate=1 / 16), "gate 64 rows": dict(pull="determined", gate=1 / 64)}
def one(arg):
    name, seed = arg
    p, X, y, w, hl = t.CASES[name](seed); b, se = t.batch(p, X, y, np.ones(len(y)))
    tail = slice(2000, None); out = {}
    for vn, kw in V.items():
        m, pred = replica.run(X, y, hooks={"commit_veto": lnmean_veto()}, **kw)
        ratio = pred[tail] * (X[tail] @ b); ok = np.isfinite(ratio)
        out[vn] = ((m.beta - b) / se, float(abs(np.log(np.median(ratio[ok])))), int((~np.isfinite(pred)).sum()))
    return (name, seed), out
if __name__ == "__main__":
    jobs = [(n, s) for n in ("rare_category_near_0", "eta_to_the_edge") for s in range(200)] + [(n, s) for n in ("first_y_huge", "outlier_at_row_30") for s in range(20)]
    with Pool(7) as pool: res = dict(pool.map(one, jobs))
    for name, ns in (("rare_category_near_0", 200), ("eta_to_the_edge", 200), ("first_y_huge", 20), ("outlier_at_row_30", 20)):
        print(name, f"({ns} seeds)")
        for vn in V:
            z = np.array([res[(name, s)][vn][0] for s in range(ns)]); g = np.abs(z).max(1); dr = np.array([res[(name, s)][vn][1] for s in range(ns)])
            un = max(res[(name, s)][vn][2] for s in range(ns))
            q = np.quantile(g, [0.5, 0.95, 0.99])
            print(f"   {vn:13s} gap median {q[0]:.3f} p95 {q[1]:.3f} p99 {q[2]:.3f} max {g.max():.3f} (seed {g.argmax()}) | first 20 seeds: worst {g[:20].max():.3f} p95 {np.sort(g[:20])[18]:.3f} | drift max {dr.max():.3f} | signed mean " + " ".join(f"{v:+.3f}" for v in z.mean(0)) + f" | unpredicted worst {un}")
