"""Item 3's candidate at the refit's commit, on the gated pooled step (replica): no commit while dropping
one row would move the fit by more than one standard error in the information norm,
    max_i r_i^2 h_i / ((1 - h_i)^2 phi_(i)) > 1,
r_i the row's Pearson residual at the check's fit, h_i its leverage (both already formed by the check),
phi_(i) Pearson's dispersion of the other rows ("student"), or 1 ("unit"). The check's fit is installed as
today. Per case over 20 seeds: the gap and drift (median / p95 / worst), the row the refit committed at
(median, max; 0 = never within the stream), the rows with no prediction."""
import sys, pickle
from multiprocessing import Pool
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
B = pickle.load(open(f"{HERE}/e1_batch.pkl", "rb"))
def make_veto(kind, cut=1.0):
    def veto(m, X, y, v, b, pen, G, h, commit, install_ok):
        mu = 1 / (X @ b); r2 = v * (y - mu) ** 2 / mu ** 2
        k = X.shape[1]; n = v.sum()
        hh = np.minimum(h, 1 - 1e-12)
        if kind == "student":
            phi = (r2.sum() - r2 / (1 - hh)) / max(n - k - 1, 1e-300)
            phi = np.where(phi > 0, phi, np.inf)
        else:
            phi = 1.0
        d = r2 * hh / ((1 - hh) ** 2 * phi)
        owned = bool(np.nanmax(d) > cut)
        return (commit and not owned), (commit or install_ok), dict(dffits=float(np.nanmax(d)))
    return veto
VARIANTS = {"as gated": dict(pull="determined"),
            "veto unit": dict(pull="determined", hooks={"commit_veto": make_veto("unit")}),
            "veto student": dict(pull="determined", hooks={"commit_veto": make_veto("student")})}
CASES = ["first_y_huge", "outlier_at_row_30", "outlier_at_row_1500", "base", "heavy_noise", "rare_category_near_0", "eta_to_the_edge", "covariate_order", "log_linear_truth", "weights_with_zeros", "half_life_300", "first_y_tiny", "target_in_other_units"]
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
        com = [d["n"] for r, e, d in m.log if e == "check" and d["commit"]]
        out[vn] = (float(np.abs((m.beta - b) / se).max()), float(abs(np.log(np.median(ratio[ok])))) if ok.any() else np.nan, int((~np.isfinite(pred)).sum()), com[0] if com else 0,
                   sum(1 for r, e, d in m.log if e == "check"))
    return (name, seed), out
if __name__ == "__main__":
    names = sys.argv[1:] or CASES
    with Pool(7) as pool:
        res = dict(pool.map(one, [(n, s) for n in names for s in range(20)]))
    pickle.dump(res, open(f"{HERE}/e11_veto.pkl", "wb"))
    for name in names:
        print(name)
        for vn in VARIANTS:
            a = np.array([res[(name, s)][vn] for s in range(20)])
            g = np.sort(a[:, 0]); dr = np.sort(a[:, 1])
            print(f"   {vn:13s} gap {np.median(g):6.3f} {g[18]:6.3f} {g[19]:6.3f} | drift {np.median(dr):6.3f} {dr[18]:6.3f} {dr[19]:7.3f} | committed at: median {int(np.median(a[:,3]))} max {int(a[:,3].max())}, never on {(a[:,3]==0).sum()} | unpredicted worst {int(a[:,2].max())}")
