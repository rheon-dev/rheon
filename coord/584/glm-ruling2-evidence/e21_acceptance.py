"""The acceptance table (replica; a prediction until built). The gate as specified: the deviance form where the
row's share of the pooled weight, w/(w + n), is at most 1/16 (n >= 15 w). Columns: as built (the wheel's own
numbers from e1), the gate alone, the gate with the commit condition. Each: gap worst / p95 with its share of
the ledger's, drift median / worst, unpredicted worst. The grid's 20 seeds, the 13 Gamma cases."""
import sys, pickle, tomllib
from multiprocessing import Pool
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
from e17_veto_lnmean import lnmean_veto
B = pickle.load(open(f"{HERE}/e1_batch.pkl", "rb")); A = pickle.load(open(f"{HERE}/e1_after.pkl", "rb"))
led = tomllib.load(open("/Users/hgilde/dev/polars-online/.claude/slots/3/oracles.toml", "rb"))["case"]
CASES = ["base", "covariate_order", "eta_to_the_edge", "first_y_huge", "first_y_tiny", "half_life_300", "heavy_noise", "log_linear_truth", "outlier_at_row_1500", "outlier_at_row_30", "rare_category_near_0", "target_in_other_units", "weights_with_zeros"]
V = {"gate": dict(pull="relative", gate=15.0), "gate+commit": dict(pull="relative", gate=15.0, hooks={"commit_veto": lnmean_veto()})}
def measure(name, seed, coef, pred):
    p, X, y, w, hl = t.CASES[name](seed); b, se = B[(name, seed)]
    tail = slice(2 * len(y) // 3, None); eta = X[tail] @ b
    ratio = pred[tail] * np.where(eta > 0, eta, np.nan); ok = np.isfinite(ratio)
    return float(np.abs((coef - b) / se).max()), float(abs(np.log(np.median(ratio[ok])))), int((~np.isfinite(pred)).sum())
def one(arg):
    name, seed = arg
    p, X, y, w, hl = t.CASES[name](seed)
    lam = 0.5 ** (1 / hl) if np.isfinite(hl) else 1.0
    out = {"as built": measure(name, seed, A[(name, seed)]["coef"], A[(name, seed)]["pred"])}
    for vn, kw in V.items():
        m, pred = replica.run(X, y, w, lam=lam, **kw)
        out[vn] = measure(name, seed, m.beta, pred)
    return (name, seed), out
if __name__ == "__main__":
    with Pool(7) as pool: res = dict(pool.map(one, [(n, s) for n in CASES for s in range(20)]))
    pickle.dump(res, open(f"{HERE}/e21_acceptance.pkl", "wb"))
    print(f"{'case':22s} {'ledger worst/p95':17s} | form        | gap worst (of ledger)  p95 (of ledger) | drift median worst | unpredicted worst")
    for name in CASES:
        e = led[f"second_opinion_glm_canonical.canonical_links.{name}"]
        for vn in ("as built", "gate", "gate+commit"):
            a = np.array([res[(name, s)][vn] for s in range(20)]); g = np.sort(a[:, 0])
            flag = "  <-- past the ledger" if g[19] > 1.02 * e["worst"] or g[18] > 1.02 * e["p95"] else ""
            print(f"{name:22s} {e['worst']:.3f}/{e['p95']:.3f}       | {vn:11s} | {g[19]:.4f} ({g[19] / e['worst']:.3f})  {g[18]:.4f} ({g[18] / e['p95']:.3f}) | {np.median(a[:,1]):.3f} {a[:,1].max():.3f} | {int(a[:,2].max())}{flag}")
