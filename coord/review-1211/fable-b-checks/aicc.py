# TS-02: AR order chosen each row under an exponential half-life by AIC / AICc / BIC / an FPE built on the out-of-sample statistic
import numpy as np, sys
PMAX = 10
def gen(kind, T, rng):
    e = rng.standard_normal(T + 200); y = np.zeros(T + 200)
    for t in range(5, T + 200):
        if kind == "ar1": y[t] = 0.5 * y[t - 1] + e[t]
        elif kind == "ar2": y[t] = 0.6 * y[t - 1] - 0.3 * y[t - 2] + e[t]
        elif kind == "ma1": y[t] = e[t] + 0.8 * e[t - 1]              # an AR of infinite order
        elif kind == "ar5": y[t] = 0.3 * y[t - 1] + 0.2 * y[t - 2] + 0.15 * y[t - 3] + 0.1 * y[t - 4] + 0.1 * y[t - 5] + e[t]
        elif kind == "wn": y[t] = e[t]
    return y[200:]
def run(kind, hl, T, rng):
    lam = 2.0 ** (-1.0 / hl)
    y = gen(kind, T, rng)
    k = PMAX + 1
    A = np.eye(k) * 1e-9; r = np.zeros(k); yy = 0.0; W = Q = S3 = 0.0
    names = ["aic", "aicc", "bic", "fpe_oos", "true"]
    ptrue = {"ar1": 1, "ar2": 2, "ar5": 5, "wn": 0, "ma1": None}[kind]
    se = {n: 0.0 for n in names}; cnt = 0; orders = {n: 0.0 for n in names}
    burn = int(6 * hl) + 60
    for t in range(PMAX, T):
        z = np.concatenate([[1.0], y[t - PMAX:t][::-1]])
        if t >= burn:
            nk = W * W / Q
            c3 = 3.0 - 2.0 * S3 * W / (Q * Q)
            crit = {n: [] for n in names if n != "true"}; preds = []
            for p in range(PMAX + 1):
                kk = p + 1
                b = np.linalg.solve(A[:kk, :kk], r[:kk]); rss = max(yy - r[:kk] @ b, 1e-300)
                preds.append(z[:kk] @ b)
                K = kk + 1
                crit["aic"].append(nk * np.log(rss) + 2 * kk)
                crit["aicc"].append(nk * np.log(rss) + 2 * K * nk / (nk - K - 1) if nk - K - 1 > 0 else np.inf)
                crit["bic"].append(nk * np.log(rss) + kk * np.log(nk))
                rr = kk / nk; den = 1 - c3 * rr - c3 / nk
                crit["fpe_oos"].append(np.log(rss) + np.log1p(rr / den) - np.log1p(-rr) if den > 0 and rr < 1 else np.inf)
            for n in crit:
                p = int(np.argmin(crit[n])); se[n] += (y[t] - preds[p]) ** 2; orders[n] += p
            if ptrue is not None: se["true"] += (y[t] - preds[ptrue]) ** 2
            cnt += 1
        A = lam * A + np.outer(z, z); r = lam * r + z * y[t]; yy = lam * yy + y[t] ** 2
        W = lam * W + 1; Q = lam * lam * Q + 1; S3 = lam ** 3 * S3 + 1
    return {n: se[n] / cnt - 1.0 for n in names}, {n: orders[n] / cnt for n in names}
if __name__ == "__main__":
    T = int(sys.argv[1]); seeds = int(sys.argv[2])
    print("excess one-step squared error over the noise variance (mean order chosen)")
    for kind in ("ar1", "ar2", "ar5", "ma1", "wn"):
        for hl in (10, 20, 50, 200):
            acc = {}; od = {}
            for s in range(seeds):
                e, o = run(kind, hl, T, np.random.default_rng(1000 + s))
                for n in e: acc.setdefault(n, []).append(e[n]); od.setdefault(n, []).append(o[n])
            print(f"  {kind} h={hl:3d} (kish {2.885*hl:5.0f}): " + "  ".join(f"{n} {np.mean(acc[n]):.4f} ({np.mean(od[n]):.1f})" for n in acc), flush=True)
