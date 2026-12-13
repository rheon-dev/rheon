# VOL-02: the Gaussian quasi-likelihood ratio of ARCH(1) against a constant variance on iid heavy-tailed data,
# raw and divided by c = max(1, (kurtosis_hat - 1)/2). (ARCH(1) stands in for GARCH(1,1): one identified parameter, same scaling.)
import numpy as np, sys
from scipy import optimize, stats
def lr(r):
    n = len(r); r2 = r * r; v = r2.mean()
    def nll(a):          # omega profiled by variance targeting is not exact; optimise both by a 1-d search over a with omega = v(1-a) then polish
        h = np.empty(n); h[0] = v
        h[1:] = v * (1 - a) + a * r2[:-1]
        return 0.5 * (np.log(h) + r2 / h).sum()
    res = optimize.minimize_scalar(nll, bounds=(0.0, 0.95), method="bounded", options={"xatol": 1e-6})
    l0 = 0.5 * (np.log(v) + r2 / v).sum()
    stat = max(2 * (l0 - res.fun), 0.0)
    z = r / np.sqrt(v); kurt = (z ** 4).mean() / (z ** 2).mean() ** 2
    return stat, kurt
rng = np.random.default_rng(21)
R = int(sys.argv[1])
print("P(LR > cut), cut = chi2_1 quantile at 2*alpha (boundary mixture), alpha = 1e-2, 1e-3; raw | scaled by max(1,(kurt-1)/2); median kurt_hat")
for dist in ("n", "t8", "t5", "t4", "t3"):
    for n in (256, 1024, 4096):
        S = np.empty(R); K = np.empty(R)
        for i in range(R):
            r = rng.standard_normal(n) if dist == "n" else rng.standard_t(float(dist[1:]), n)
            S[i], K[i] = lr(r)
        c = np.maximum(1.0, (K - 1) / 2)
        cuts = [stats.chi2.isf(2 * a, 1) for a in (1e-2, 1e-3)]
        print(f"  {dist:3s} n={n:5d}: raw " + " ".join(f"{(S > q).mean():.4f}" for q in cuts) + " | scaled " + " ".join(f"{(S / c > q).mean():.4f}" for q in cuts) + f" | {np.median(K):.1f}", flush=True)
