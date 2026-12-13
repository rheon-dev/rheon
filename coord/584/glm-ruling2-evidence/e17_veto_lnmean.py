"""Item 3's condition in the unit the frozen curvature cares about (replica, on the gated pooled step): at a
check, take the row i whose removal moves the fit most in the information norm (the largest
r_i^2 h_i/(1-h_i)^2, r_i its Pearson residual, h_i its leverage: both formed by the check already), and the
one-step fit without it, b - d, d = (G+P)^-1 x_i s_i/(1-h_i) (s_i the row's score). No commit (primary or bulk
rule) while that moves any row's ln(mean) by more than 1/4: max_j |x_j'd| / eta_j > 1/4  (the Gamma; over
(p-1) under the power link). "student" is e11's statistic, for comparison. 20 seeds a case, then 200 for the
side effects, then the 30,000-row stream."""
import sys, pickle
from multiprocessing import Pool
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
from e11_veto import make_veto
def lnmean_veto(cut=0.25):
    def veto(m, X, y, v, b, pen, G, h, commit, install_ok):
        eta = X @ b; mu = 1 / eta
        hh = np.minimum(h, 1.0)
        r2 = v * (y - mu) ** 2 / mu ** 2
        with np.errstate(divide="ignore", invalid="ignore"):
            D = np.where(hh < 1.0, r2 * hh / (1 - hh) ** 2, np.inf)
        i = int(np.nanargmax(D))
        if not np.isfinite(D[i]):
            return False, (commit or install_ok), dict(move=float("inf"))
        d = np.linalg.solve(G + np.diag(pen), X[i]) * (v[i] * (y[i] - mu[i])) / (1 - hh[i])
        move = float(np.max(np.abs(X @ d) / eta))
        return (commit and not move > cut), (commit or install_ok), dict(move=move)
    return veto
VARIANTS = {"as gated": dict(pull="determined"), "student": dict(pull="determined", hooks={"commit_veto": make_veto("student")}),
            "ln-mean 1/4": dict(pull="determined", hooks={"commit_veto": lnmean_veto()})}
CASES = ["first_y_huge", "outlier_at_row_30", "outlier_at_row_1500", "base", "heavy_noise", "rare_category_near_0", "eta_to_the_edge", "covariate_order", "log_linear_truth", "weights_with_zeros", "half_life_300", "first_y_tiny", "target_in_other_units"]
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
        com = [d["n"] for r, e, d in m.log if e == "check" and d["commit"]]
        out[vn] = (float(np.abs((m.beta - b) / se).max()), float(abs(np.log(np.median(ratio[ok])))) if ok.any() else np.nan, int((~np.isfinite(pred)).sum()), com[0] if com else 0)
    return (name, seed), out
def long_one(seed):
    N = 30000; X, y, _ = t.draws(seed, n=N); y[0] = 1e6
    m = replica.Glm(2, pull="determined", hooks={"commit_veto": lnmean_veto()}); pred = np.empty(N)
    for i in range(N): pred[i] = m.step(X[i, 1:], y[i])
    d = []
    for n in (3000, 10000, 30000):
        b, _ = t.batch(2.0, X[:n], y[:n], np.ones(n)); tail = slice(2 * n // 3, n); r = pred[tail] * (X[tail] @ b); ok = np.isfinite(r)
        d.append(float(np.log(np.median(r[ok]))))
    return d
if __name__ == "__main__":
    with Pool(7) as pool:
        res = dict(pool.map(one, [(n, s) for n in CASES for s in range(20)]))
        print("the grid's 20 seeds")
        for name in CASES:
            print(" ", name)
            for vn in VARIANTS:
                a = np.array([res[(name, s)][vn] for s in range(20)]); g = np.sort(a[:, 0]); dr = np.sort(a[:, 1])
                rows, counts = np.unique(a[:, 3].astype(int), return_counts=True)
                print(f"     {vn:12s} gap {np.median(g):6.3f} {g[18]:6.3f} {g[19]:6.3f} | drift {np.median(dr):6.3f} {dr[18]:6.3f} {dr[19]:7.3f} | committed at " + ", ".join(f"{r}: {c}" for r, c in zip(rows, counts)) + f" | unpredicted worst {int(a[:,2].max())}")
        names = ["rare_category_near_0", "base", "heavy_noise", "eta_to_the_edge", "outlier_at_row_1500"]
        res = dict(pool.map(one, [(n, s) for n in names for s in range(200)]))
        print("200 seeds")
        for name in names:
            print(" ", name)
            for vn in VARIANTS:
                a = np.array([res[(name, s)][vn] for s in range(200)]); g = a[:, 0]
                q = np.quantile(g, [0.5, 0.95, 0.99]); w20 = g.reshape(-1, 20).max(1)
                rows, counts = np.unique(a[:, 3].astype(int), return_counts=True)
                print(f"     {vn:12s} gap median {q[0]:.3f} p95 {q[1]:.3f} p99 {q[2]:.3f} max {g.max():.3f} | worst of each 20: " + " ".join(f"{v:.2f}" for v in w20) + " | committed at " + ", ".join(f"{r}: {c}" for r, c in zip(rows, counts)) + f" | drift max {np.nanmax(a[:,1]):.3f}")
        print("first_y_huge at 30,000 rows, ln-mean veto: drift at 3,000 / 10,000 / 30,000 rows")
        for s, d in enumerate(pool.map(long_one, range(8))):
            print(f"     seed {s}: {d[0]:+.2f} {d[1]:+.2f} {d[2]:+.2f}")
