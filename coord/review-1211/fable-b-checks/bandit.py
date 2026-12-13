# TREE-02 / TREE-10 / CEN-01: two-arm LinUCB with an intercept-only context (a numpy model of bandit.rs's score).
import numpy as np
def run(T, R, scale=1.0, level=0.0, alpha="1", unit="absolute", pen_intercept=True, ridge=1.0, hl=np.inf, width="ainv",
        swap=None, mu=(0.0, 0.2), seed=0):
    rng = np.random.default_rng(seed)
    lam = 1.0 if not np.isfinite(hl) else 2.0 ** (-1.0 / hl)
    K = 2
    W = np.zeros((R, K)); W2 = np.zeros((R, K)); Sy = np.zeros((R, K))
    s2 = np.zeros(R); sw = np.zeros(R)            # pooled recursive-residual variance
    pulls_worse = np.zeros(R); regret = np.zeros(R)
    ar = np.arange(R)
    for t in range(T):
        m = np.array(mu) if (swap is None or (t // swap) % 2 == 0) else np.array(mu)[::-1]
        pen = ridge if pen_intercept else 0.0
        A = pen + W
        with np.errstate(divide="ignore", invalid="ignore"):
            mean = np.where(A > 0, Sy / A, 0.0)
            if width == "ainv":
                wd = np.where(A > 0, 1.0 / np.sqrt(A), np.inf)
            else:                                    # sandwich: sqrt(sum w^2 (+ pen)) / A
                wd = np.where(A > 0, np.sqrt(pen + W2) / A, np.inf)
        Wtot = W.sum(1)
        if alpha == "log":
            al = np.sqrt(2.0 * np.log(np.maximum(Wtot, 1.0) + 1.0))[:, None]
        else:
            al = float(alpha)
        if unit == "absolute":
            score = mean + al * np.where(np.isfinite(wd), wd, 1e300)
        else:
            sig = np.sqrt(np.where(sw > 0, s2 / np.maximum(sw, 1e-300), np.nan))[:, None]
            score = np.where(np.isfinite(wd) & np.isfinite(sig), mean + al * sig * wd, np.inf)  # not identified: pulled first
        a = np.argmax(score, axis=1)                 # ties keep the lowest arm
        y = scale * (m[a] + rng.standard_normal(R)) + level
        worse = int(np.argmin(m))
        pulls_worse += (a == worse); regret += (m.max() - m[a])
        # recursive residual of the pulled arm, before the update
        Aa = A[ar, a]; ma = mean[ar, a]
        ok = Aa > 0
        h = np.where(ok, (np.sqrt(pen + W2[ar, a]) / np.maximum(Aa, 1e-300)) ** 2 if width != "ainv" else 1.0 / np.maximum(Aa, 1e-300), 0.0)
        e2 = np.where(ok, (y - ma) ** 2 / (1.0 + h), 0.0)
        s2 = lam * s2 + e2; sw = lam * sw + ok
        W *= lam; W2 *= lam * lam; Sy *= lam
        W[ar, a] += 1.0; W2[ar, a] += 1.0; Sy[ar, a] += y
    share = pulls_worse / T
    return share.mean(), (share > 0.4).mean(), regret.mean() / T
if __name__ == "__main__":
    T, R = 20000, 400
    print("A. no decay, mu=(0,0.2), noise sd 1 (in reward units x scale); share on worse arm | runs with >40% on worse | regret/row")
    for label, kw in [
        ("today: alpha=1 absolute, ridge 1 on the intercept", dict(alpha="1", unit="absolute")),
        ("alpha=1 in sigma_hat units", dict(alpha="1", unit="sigma")),
        ("alpha=2 in sigma_hat units", dict(alpha="2", unit="sigma")),
        ("alpha=3 in sigma_hat units", dict(alpha="3", unit="sigma")),
        ("alpha=sqrt(2 ln W) in sigma_hat units", dict(alpha="log", unit="sigma")),
        ("alpha=sqrt(2 ln W), intercept not penalised", dict(alpha="log", unit="sigma", pen_intercept=False)),
        ("alpha=2, intercept not penalised", dict(alpha="2", unit="sigma", pen_intercept=False)),
    ]:
        for scale, level in [(1.0, 0.0), (1e-3, 0.0), (1e3, 0.0), (1.0, 100.0), (1.0, -100.0)]:
            r = run(T, R, scale=scale, level=level, **kw)
            print(f"  {label:48s} scale {scale:g} level {level:g}: {r[0]:.3f} | {r[1]:.3f} | {r[2]:.4f}", flush=True)
    print("B. half-life 500 rows, alpha=sqrt(2 ln W) in sigma_hat units, intercept not penalised: width A^-1 vs sandwich")
    for sc_name, swap in (("stationary", None), ("means swap every 5000", 5000), ("means swap every 1000", 1000)):
        for wd in ("ainv", "sandwich"):
            for al in ("log", "2"):
                r = run(T, R, alpha=al, unit="sigma", pen_intercept=False, hl=500.0, width=wd, swap=swap)
                print(f"  {sc_name:24s} width {wd:8s} alpha {al:3s}: worse share {r[0]:.3f} regret/row {r[2]:.4f}", flush=True)
