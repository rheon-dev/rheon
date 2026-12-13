"""The commit condition under decay (replica): first_y_huge and outlier_at_row_30 with a half-life of 300 rows,
20 seeds. The far row fades with the rest, so the batch fit (statsmodels at the decayed weights) forgets it;
does the recursion? "all": the condition holds back every commit; "not the plateau's": a commit by the decay's
plateau goes through whatever the rows say (the specification). Drift against the weighted batch fit over the
last third, and at rows 400-600 (against the weighted batch fit of the first 600 rows)."""
import sys
from multiprocessing import Pool
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
from e17_veto_lnmean import lnmean_veto
HL = 300.0; lam = 0.5 ** (1 / HL)
def plateau_through():
    inner = lnmean_veto()
    def veto(m, X, y, v, b, pen, G, h, commit, install_ok):
        c, inst, info = inner(m, X, y, v, b, pen, G, h, commit, install_ok)
        return (c or (commit and m.plateau)), inst, info
    return veto
V = {"no condition": dict(pull="relative", gate=15.0), "all": dict(pull="relative", gate=15.0, hooks={"commit_veto": lnmean_veto()}),
     "not the plateau's": dict(pull="relative", gate=15.0, hooks={"commit_veto": plateau_through()})}
def one(arg):
    name, seed = arg
    p, X, y, w, hl = t.CASES[name](seed); n = len(y)
    b, _ = t.batch(2.0, X, y, t.weights_of(n, None, HL)); b6, _ = t.batch(2.0, X[:600], y[:600], t.weights_of(600, None, HL))
    out = {}
    for vn, kw in V.items():
        m, pred = replica.run(X, y, lam=lam, **kw)
        r = pred[2000:] * (X[2000:] @ b); r6 = pred[400:600] * (X[400:600] @ b6)
        com = [d["n"] for rr, e, d in m.log if e == "check" and d["commit"]]
        out[vn] = (float(abs(np.log(np.nanmedian(r)))), float(abs(np.log(np.nanmedian(r6)))), com[0] if com else 0, int((~np.isfinite(pred)).sum()))
    return (name, seed), out
if __name__ == "__main__":
    with Pool(7) as pool: res = dict(pool.map(one, [(n, s) for n in ("first_y_huge", "outlier_at_row_30") for s in range(20)]))
    for name in ("first_y_huge", "outlier_at_row_30"):
        print(name, "half-life 300")
        for vn in V:
            a = np.array([res[(name, s)][vn] for s in range(20)])
            rows, counts = np.unique(a[:, 2].astype(int), return_counts=True)
            print(f"   {vn:18s} drift at the end: median {np.median(a[:,0]):.3f} worst {a[:,0].max():.3f} | rows 400-600: median {np.median(a[:,1]):.3f} worst {a[:,1].max():.3f} | committed at " + ", ".join(f"{r}: {c}" for r, c in zip(rows, counts)) + f" | unpredicted worst {int(a[:,3].max())}")
