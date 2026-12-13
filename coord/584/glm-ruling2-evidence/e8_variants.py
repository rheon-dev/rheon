"""Candidate arithmetic on the grid's Gamma cases, 20 seeds each (replica, held to the wheels at 1e-11 in the
two forms that are built): the worst coefficient's gap (median / p95 / worst, statsmodels' SE), the
prediction drift (median / worst), the intercept's mean signed gap.
  quadratic   the parent of fbc5dd27a
  pooled      as built
  determined  pooled where the rows hold ln(mean) at the row to a variance of 1/16, else quadratic
  pooled+rr   as built, the rows' curvature along the step re-read at the fit after it
  determined+rr  both"""
import sys, pickle
from multiprocessing import Pool
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
B = pickle.load(open(f"{HERE}/e1_batch.pkl", "rb"))
VARIANTS = {"quadratic": dict(pull="quadratic"), "pooled": dict(pull="pooled"), "determined": dict(pull="determined"),
            "minmove": dict(pull="minmove"),
            "pooled+rr": dict(pull="pooled", reread=True), "determined+rr": dict(pull="determined", reread=True)}
CASES = ["base", "covariate_order", "eta_to_the_edge", "first_y_huge", "first_y_tiny", "half_life_300", "heavy_noise", "log_linear_truth",
         "outlier_at_row_1500", "outlier_at_row_30", "rare_category_near_0", "target_in_other_units", "weights_with_zeros"]
def one(arg):
    name, seed = arg
    p, X, y, w, hl = t.CASES[name](seed)
    lam = 0.5 ** (1 / hl) if np.isfinite(hl) else 1.0
    b, se = B[(name, seed)]
    tail = slice(2 * len(y) // 3, None); eta = X[tail] @ b
    out = {}
    for vn, kw in VARIANTS.items():
        m, pred = replica.run(X, y, w, lam=lam, **kw)
        ratio = pred[tail] * np.where(eta > 0, eta, np.nan); ok = np.isfinite(ratio)
        out[vn] = ((m.beta - b) / se, float(abs(np.log(np.median(ratio[ok])))) if ok.any() else np.nan, int((~np.isfinite(pred)).sum()), m.nconj / max(m.nprox, 1))
    return (name, seed), out
if __name__ == "__main__":
    names = sys.argv[1:] or CASES
    with Pool(7) as pool:
        res = dict(pool.map(one, [(n, s) for n in names for s in range(20)]))
    pickle.dump(res, open(f"{HERE}/e8_variants.pkl", "wb"))
    for name in names:
        print(name)
        for vn in VARIANTS:
            z = np.array([res[(name, s)][vn][0] for s in range(20)]); g = np.sort(np.abs(z).max(1))
            dr = np.array([res[(name, s)][vn][1] for s in range(20)]); un = max(res[(name, s)][vn][2] for s in range(20))
            cj = np.mean([res[(name, s)][vn][3] for s in range(20)])
            print(f"   {vn:14s} gap {np.median(g):6.3f} {g[18]:6.3f} {g[19]:6.3f} | drift {np.nanmedian(dr):6.3f} {np.nanmax(dr):7.3f} | intercept mean {z[:,0].mean():+.3f} | unpredicted worst {un} | rows on the deviance form {cj:.3f}")
