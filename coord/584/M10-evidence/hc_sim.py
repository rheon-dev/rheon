"""M10: the row-time HC0*-HC3* of sandwich.rs (replica of the recursions) against the true sampling variance of the
EW least-squares fit, homoskedastic noise, every-row refit, no ridge: the best case for the identity e_in = e/(1+g)."""
import numpy as np, math

def givens_fold_upper(R, z, root):
    # dense upper-triangular replica of givens_fold_upper: R'R <- root^2 R'R + z z'
    p = len(z); z = z.copy()
    for i in range(p):
        zi = z[i]
        if zi == 0.0:
            R[i, i:] *= root; continue
        rii = R[i, i] * root
        rho = math.hypot(rii, zi)
        c, s = rii / rho, zi / rho
        a = R[i, i+1:] * root; b = z[i+1:].copy()
        R[i, i] = rho
        R[i, i+1:] = c * a + s * b
        z[i+1:] = c * b - s * a
    return R

def prefold_leverage(R, z, lam, w):
    d = np.diag(R)
    if np.any(d <= 0) or d.min() <= 1e-12 * d.max():
        return None
    tmp = np.linalg.solve(R.T, z)
    return (w / lam) * float(tmp @ tmp)

def scale_case():
    rng = np.random.default_rng(0)
    for sa, sb in ((1.0, 1.0), (1e9, 1e-5), (1e6, 1e-7), (1e4, 1e-4)):
        R = np.zeros((3, 3)); none = 0; n = 2000
        for t in range(n):
            z = np.array([1.0, sa * rng.normal(), sb * rng.normal()])
            if t >= 3 and prefold_leverage(R, z, 1.0, 1.0) is None: none += 1
            givens_fold_upper(R, z, 1.0)
        d = np.diag(R)
        print(f"feature scales {sa:g}, {sb:g}: diag(R) min/max = {d.min()/d.max():.2e}; rows with no leverage (skipped by hc0/hc1/hc2): {none}/{n-3}")

def sim(hl_model, hl_se, n=400, p_feat=3, reps=3000, start=100, seed=1):
    rng = np.random.default_rng(seed)
    p = p_feat + 1
    lam = 0.5 ** (1 / hl_model) if math.isfinite(hl_model) else 1.0
    lam_s = 0.5 ** (1 / hl_se) if math.isfinite(hl_se) else 1.0
    est = {k: [] for k in ("hc0", "hc1", "hc2", "hc3", "hc1_exact")}
    betas = []
    for _ in range(reps):
        X = np.column_stack([np.ones(n), rng.normal(size=(n, p_feat))])
        y = X @ np.ones(p) + rng.normal(size=n)
        G = np.zeros((p, p)); r = np.zeros(p)                       # the model's EW Gram
        B = np.zeros((p, p)); M = {k: np.zeros((p, p)) for k in ("hc0", "hc2", "hc3")}
        Wsum = Q = 0.0; S1 = 0.0; folded = 0
        for t in range(n):
            z = X[t]
            if t >= p:
                beta = np.linalg.solve(G, r); e = y[t] - z @ beta
            else:
                e = None
            if e is not None and t >= start:
                B *= lam_s
                for k in M: M[k] *= lam_s ** 2
                Wsum *= lam_s; Q *= lam_s ** 2; S1 *= lam_s ** 2
                if folded >= p:
                    g = float(z @ np.linalg.solve(B, z))            # B already aged: w z'(lam B)^-1 z
                    M["hc0"] += (e / (1 + g)) ** 2 * np.outer(z, z)
                    M["hc2"] += e * e / (1 + g) * np.outer(z, z)
                    S1 += 1.0 / (1 + g)                              # sum w^2 (1 - h_t)
                M["hc3"] += e * e * np.outer(z, z)
                B += np.outer(z, z); Wsum += 1; Q += 1; folded += 1
            G = lam * G + np.outer(z, z); r = lam * r + z * y[t]
        betas.append(np.linalg.solve(G, r))
        Bi = np.linalg.inv(B)
        v = {k: np.diag(Bi @ M[k] @ Bi) for k in M}
        nk = Wsum ** 2 / Q
        est["hc0"].append(v["hc0"]); est["hc2"].append(v["hc2"]); est["hc3"].append(v["hc3"])
        est["hc1"].append(v["hc0"] * nk / (nk - p)); est["hc1_exact"].append(v["hc0"] * Q / S1)
    true = np.var(np.array(betas), axis=0)
    out = {k: float(np.mean(np.mean(np.array(v), axis=0) / true)) for k, v in est.items()}
    return out

if __name__ == "__main__":
    scale_case()
    for hm, hs in ((20.0, 20.0), (60.0, 60.0), (float("inf"), 20.0)):
        print(f"model half_life {hm}, robust_se_half_life {hs}: mean(estimated var)/true var, averaged over the 4 coefficients:",
              {k: round(v, 3) for k, v in sim(hm, hs).items()})
