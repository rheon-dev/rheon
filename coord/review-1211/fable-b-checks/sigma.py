# STR-04 / EWR-01: the sigma fold in warm-up. Raw e^2, e^2/(1+h_t) (per row), e^2/(1+V_n) (mean forms)
import numpy as np, sys
def one(k, N, hl, feat, rng):
    p = k + 1
    lam = 1.0 if not np.isfinite(hl) else 2.0 ** (-1.0 / hl)
    x = rng.standard_normal((N, p)) if feat == "n" else rng.standard_t(3, (N, p)) / np.sqrt(3.0)
    x[:, 0] = 1.0
    y = rng.standard_normal(N)                       # true beta = 0, sigma = 1
    A = np.eye(p) * 1e-8; A2 = np.zeros((p, p)); bvec = np.zeros(p)
    W = Q = S3 = 0.0
    sums = np.zeros(4); wsum = np.zeros(4)           # raw, per-row sandwich, mean form 2, mean form 1 (S3)
    out = {}
    zs = {}
    for t in range(N):
        xt = x[t]
        if t >= p:                                    # fit determined by the rows: p rows learned
            Ai = np.linalg.inv(A)
            beta = Ai @ bvec
            e = y[t] - xt @ beta
            h = xt @ Ai @ A2 @ Ai @ xt                # exact conditional variance ratio (sandwich)
            nk = W * W / Q; r = p / nk
            V2 = p / (nk - p - 1.0) if nk - p - 1.0 > 0 else np.nan
            c = 3.0 - 2.0 * S3 * W / (Q * Q)
            den = 1.0 - c * r - c / nk
            V1 = r / den if den > 0 else np.nan
            infl = [0.0, h, V2, V1]
            for i, v in enumerate(infl):
                if np.isfinite(v):
                    sums[i] = lam * sums[i] + e * e / (1.0 + v); wsum[i] = lam * wsum[i] + 1.0
                else:
                    sums[i] *= lam; wsum[i] *= lam
            if (t + 1) in (100, 300, 1000):
                # sigma shown for the NEXT row's scale would use that row's inflation; report noise estimate and z of this row
                out[t + 1] = [np.sqrt(sums[i] / wsum[i]) for i in range(4)]
        A = lam * A + np.outer(xt, xt); A2 = lam * lam * A2 + np.outer(xt, xt); bvec = lam * bvec + xt * y[t]
        W = lam * W + 1.0; Q = lam * lam * Q + 1.0; S3 = lam ** 3 * S3 + 1.0
    return out
if __name__ == "__main__":
    reps = int(sys.argv[1])
    for k, hl, feat in [(10, np.inf, "n"), (10, np.inf, "t3"), (30, np.inf, "n"), (10, 200.0, "n"), (10, 200.0, "t3"), (10, 20.0, "n")]:
        rng = np.random.default_rng(7)
        N = 1000
        acc = {100: [], 300: [], 1000: []}
        for _ in range(reps):
            o = one(k, N, hl, feat, rng)
            for n_, v in o.items(): acc[n_].append(v)
        print(f"k={k} half_life={hl} features={feat}: sigma_hat/true, median (90th pct): raw | per-row sandwich | k/(n-k-1) | S3 form")
        for n_ in (100, 300, 1000):
            a = np.array(acc[n_])
            print(f"   row {n_:5d}: " + " | ".join(f"{np.nanmedian(a[:, i]):.3f} ({np.nanpercentile(a[:, i], 90):.3f})" for i in range(4)))
