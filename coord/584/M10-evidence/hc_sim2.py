"""M10: as hc_sim.py, adding the meat term e^2 / (1 + g2), g2 = z' G^-1 G2 G^-1 z the fit's own prediction-variance
leverage under decay (G2 the Gram at squared weights), and a sandwich kept at a half-life other than the fit's."""
import numpy as np, math

def sim(hl_model, hl_se, n=400, p_feat=3, reps=3000, start=100, seed=1):
    rng = np.random.default_rng(seed)
    p = p_feat + 1
    lam = 0.5 ** (1 / hl_model) if math.isfinite(hl_model) else 1.0
    lam_s = 0.5 ** (1 / hl_se) if math.isfinite(hl_se) else 1.0
    keys = ("hc0", "hc1", "hc2", "hc3", "oos_over_inflation")
    est = {k: [] for k in keys}; betas = []
    for _ in range(reps):
        X = np.column_stack([np.ones(n), rng.normal(size=(n, p_feat))])
        y = X @ np.ones(p) + rng.normal(size=n)
        G = np.zeros((p, p)); G2 = np.zeros((p, p)); r = np.zeros(p)
        Gs = np.zeros((p, p)); rs = np.zeros(p)                      # an EW fit at the sandwich's half-life (the target)
        B = np.zeros((p, p)); M = {k: np.zeros((p, p)) for k in ("hc0", "hc2", "hc3", "oos_over_inflation")}
        Wsum = Q = 0.0; folded = 0
        for t in range(n):
            z = X[t]
            if t >= 2 * p and t >= start:
                Gi = np.linalg.inv(G)
                e = y[t] - z @ (Gi @ r)
                g2 = float(z @ Gi @ G2 @ Gi @ z)
                B *= lam_s
                for k in M: M[k] *= lam_s ** 2
                Wsum *= lam_s; Q *= lam_s ** 2
                if folded >= p:
                    g = float(z @ np.linalg.solve(B, z))
                    M["hc0"] += (e / (1 + g)) ** 2 * np.outer(z, z)
                    M["hc2"] += e * e / (1 + g) * np.outer(z, z)
                M["hc3"] += e * e * np.outer(z, z)
                M["oos_over_inflation"] += e * e / (1 + g2) * np.outer(z, z)
                B += np.outer(z, z); Wsum += 1; Q += 1; folded += 1
            G = lam * G + np.outer(z, z); G2 = lam * lam * G2 + np.outer(z, z); r = lam * r + z * y[t]
            Gs = lam_s * Gs + np.outer(z, z); rs = lam_s * rs + z * y[t]
        betas.append(np.linalg.solve(Gs, rs))
        Bi = np.linalg.inv(B)
        v = {k: np.diag(Bi @ M[k] @ Bi) for k in M}
        nk = Wsum ** 2 / Q
        for k in M: est[k].append(v[k])
        est["hc1"].append(v["hc0"] * nk / (nk - p))
    true = np.var(np.array(betas), axis=0)
    return {k: round(float(np.mean(np.mean(np.array(v), axis=0) / true)), 3) for k, v in est.items()}

if __name__ == "__main__":
    for hm, hs in ((20.0, 20.0), (60.0, 60.0), (float("inf"), 20.0), (20.0, 100.0)):
        print(f"fit half_life {hm}, robust_se_half_life {hs}: mean(estimated var) / var of an EW fit at the sandwich's half-life:", sim(hm, hs))
