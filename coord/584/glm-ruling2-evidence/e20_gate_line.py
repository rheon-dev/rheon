"""Where the gate's line sits (replica). The deviance form where n >= c w, n the rows the pull stands for and w
the row's own weight, c = 1/4, 1, 2, 4, 16; "0" is ungated (as built). 200 seeds of rare_category_near_0 (the
one case that feels the line), with and without the commit condition; then the grid's 20 seeds of every Gamma
case at c = 1 and c = 16 with the commit condition."""
import sys, pickle
from multiprocessing import Pool
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
from e17_veto_lnmean import lnmean_veto
CS = (0, 0.25, 1, 2, 4, 16)
def kw_of(c, cond):
    kw = dict(pull="pooled") if c == 0 else dict(pull="relative", gate=c)
    if cond: kw["hooks"] = {"commit_veto": lnmean_veto()}
    return kw
def one(arg):
    name, seed, cs, conds = arg
    p, X, y, w, hl = t.CASES[name](seed)
    lam = 0.5 ** (1 / hl) if np.isfinite(hl) else 1.0
    b, se = t.batch(p, X, y, t.weights_of(len(y), w, hl))
    tail = slice(2 * len(y) // 3, None); eta = X[tail] @ b; out = {}
    for cond in conds:
        for c in cs:
            m, pred = replica.run(X, y, w, lam=lam, **kw_of(c, cond))
            ratio = pred[tail] * np.where(eta > 0, eta, np.nan); ok = np.isfinite(ratio)
            out[(cond, c)] = ((m.beta - b) / se, float(abs(np.log(np.median(ratio[ok])))), int((~np.isfinite(pred)).sum()), m.nconj / max(m.nprox, 1))
    return (name, seed), out
if __name__ == "__main__":
    with Pool(7) as pool:
        res = dict(pool.map(one, [("rare_category_near_0", s, CS, (False, True)) for s in range(200)]))
        for cond in (False, True):
            print("rare_category_near_0, 200 seeds,", "with the commit condition" if cond else "without the commit condition")
            for c in CS:
                z = np.array([res[("rare_category_near_0", s)][(cond, c)][0] for s in range(200)]); g = np.abs(z).max(1)
                q = np.quantile(g, [0.5, 0.95, 0.99]); cj = np.mean([res[("rare_category_near_0", s)][(cond, c)][3] for s in range(200)])
                print(f"   n >= {c:>4} w: gap median {q[0]:.3f} p95 {q[1]:.3f} p99 {q[2]:.3f} max {g.max():.3f} (seed {g.argmax()}) | first 20: worst {g[:20].max():.3f} p95 {np.sort(g[:20])[18]:.3f} | rare slope: mean {z[:,2].mean():+.3f} rms {np.sqrt((z[:,2]**2).mean()):.3f} | rows on the deviance form {cj:.4f}")
        CASES = ["base", "covariate_order", "eta_to_the_edge", "first_y_huge", "first_y_tiny", "half_life_300", "heavy_noise", "log_linear_truth", "outlier_at_row_1500", "outlier_at_row_30", "rare_category_near_0", "target_in_other_units", "weights_with_zeros"]
        res = dict(pool.map(one, [(n, s, (1, 16), (True,)) for n in CASES for s in range(20)]))
        pickle.dump(res, open(f"{HERE}/e20_grid.pkl", "wb"))
        print("the grid's 20 seeds, commit condition on: gap median p95 worst | drift median worst | unpredicted worst")
        for name in CASES:
            for c in (1, 16):
                a = [res[(name, s)][(True, c)] for s in range(20)]
                g = np.sort([np.abs(v[0]).max() for v in a]); dr = np.array([v[1] for v in a]); z0 = np.mean([v[0][0] for v in a])
                print(f"   {name:22s} n >= {c:>2} w: {np.median(g):.3f} {g[18]:.3f} {g[19]:.3f} | {np.median(dr):.3f} {dr.max():.3f} | {max(v[2] for v in a)} | intercept mean {z0:+.3f}")
