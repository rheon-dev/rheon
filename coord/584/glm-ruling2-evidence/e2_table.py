"""Before (quadratic pull) against after (pooled mean), every case: the worst coefficient's gap in
statsmodels' standard errors and the prediction drift |ln median(pred / batch pred)| over the last third
(the test's own measures), each as median / p95 / worst of 20 seeds; the ledger's worst beside."""
import sys, pickle, tomllib
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np
import test_second_opinion_glm_canonical as t
B = pickle.load(open(f"{HERE}/e1_batch.pkl", "rb"))
R = {w: pickle.load(open(f"{HERE}/e1_{w}.pkl", "rb")) for w in ("before", "after")}
led = tomllib.load(open("/Users/hgilde/dev/polars-online/.claude/slots/3/oracles.toml", "rb"))["case"]
def measures(which, name, seed):
    p, X, y, w, hl = t.CASES[name](seed)
    b, se = B[(name, seed)]
    r = R[which][(name, seed)]
    tail = slice(2 * len(y) // 3, None)
    eta = X[tail] @ b
    ratio = r["pred"][tail] * np.where(eta > 0, eta, np.nan) ** (1.0 / (p - 1.0))
    ok = np.isfinite(ratio)
    drift = float(abs(np.log(np.median(ratio[ok])))) if ok.any() else float("nan")
    return float(np.max(np.abs(r["coef"] - b) / se)), drift, r["unpredicted"]
out = {}
print(f"{'case':24s} | gap (SE): median p95 worst  before -> after        | ledger worst/p95 | drift: median worst before -> after | unpredicted worst b -> a")
for name in sorted(t.CASES):
    m = {w: np.array([measures(w, name, s) for s in range(20)]) for w in R}
    out[name] = m
    gb, ga = np.sort(m["before"][:, 0]), np.sort(m["after"][:, 0])
    db, da = m["before"][:, 1], m["after"][:, 1]
    e = led[f"second_opinion_glm_canonical.canonical_links.{name}"]
    print(f"{name:24s} | {np.median(gb):.3f} {gb[18]:.3f} {gb[19]:.3f} -> {np.median(ga):.3f} {ga[18]:.3f} {ga[19]:.3f} | {e['worst']:.3f}/{e['p95']:.3f} | "
          f"{np.nanmedian(db):.3f} {np.nanmax(db):.3f} -> {np.nanmedian(da):.3f} {np.nanmax(da):.3f} | {int(m['before'][:,2].max())} -> {int(m['after'][:,2].max())}")
pickle.dump(out, open(f"{HERE}/e2_measures.pkl", "wb"))
print()
print("seeds where the gap moved by more than 0.05 SE, or the drift by more than 0.1:")
for name in sorted(t.CASES):
    m = out[name]
    for s in range(20):
        g0, d0, _ = m["before"][s]; g1, d1, _ = m["after"][s]
        if abs(g1 - g0) > 0.05 or abs(d1 - d0) > 0.1:
            print(f"  {name:24s} seed {s:2d}: gap {g0:7.3f} -> {g1:7.3f}   drift {d0:7.3f} -> {d1:7.3f}")
