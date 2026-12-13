# TREE-04/05: null law of 2 n ln2 * (best information gain) when branch counts come from per-class Gaussian observers
import numpy as np
from scipy import stats
from scipy.special import ndtr, ndtri
def H(p):
    p = np.clip(p, 1e-300, 1.0); return -(p * np.log2(p)).sum(-1)
def best_G(x, y, grid, ncut=10, minfrac=0.01):
    R, n = x.shape
    n1 = y.sum(1); n0 = n - n1
    def ms(mask, cnt):
        m = (x * mask).sum(1) / cnt
        v = (((x - m[:, None]) ** 2) * mask).sum(1) / (cnt - 1)
        return m, np.sqrt(v)
    m1, s1 = ms(y, n1); m0, s0 = ms(~y, n0)
    if grid == "minmax":
        lo = x.min(1); hi = x.max(1)
        cuts = lo[:, None] + (hi - lo)[:, None] * (np.arange(1, ncut + 1) / (ncut + 1))[None, :]
    elif grid == "3sd":      # pooled mean +- 3 sd, equal steps
        pm = x.mean(1); ps = x.std(1, ddof=1)
        cuts = pm[:, None] + ps[:, None] * np.linspace(-3, 3, ncut + 2)[1:-1][None, :]
    else:                    # pooled-Gaussian quantiles i/(ncut+1)
        pm = x.mean(1); ps = x.std(1, ddof=1)
        cuts = pm[:, None] + ps[:, None] * ndtri(np.arange(1, ncut + 1) / (ncut + 1))[None, :]
    L1 = n1[:, None] * ndtr((cuts - m1[:, None]) / s1[:, None]); L0 = n0[:, None] * ndtr((cuts - m0[:, None]) / s0[:, None])
    R1 = n1[:, None] - L1; R0 = n0[:, None] - L0
    nL = L1 + L0; nR = R1 + R0
    par = H(np.stack([n0 / n, n1 / n], -1))[:, None]
    hl = H(np.stack([L0 / nL, L1 / nL], -1)); hr = H(np.stack([R0 / nR, R1 / nR], -1))
    ig = par - (nL / n) * hl - (nR / n) * hr
    ok = np.minimum(nL, nR) / n >= minfrac
    ig = np.where(ok, ig, 0.0)
    return 2 * n * np.log(2) * ig.max(1), ok.sum(1)
if __name__ == "__main__":
    rng = np.random.default_rng(11)
    print("noise feature, 2 classes; G = 2 n ln2 max-cut IG from Gaussian observers; chi2_1 Bonferroni cut at alpha/10")
    print("cols: q99, q99.9 of G | P(G > cut) at alpha = 1e-2, 1e-3, 1e-4 (nominal <= alpha) | median usable cuts")
    for feat in ("n", "t5", "t3"):
        for grid in ("minmax", "3sd", "quantile"):
            for n, R in ((400, 200000), (3200, 40000)):
                Gs = []; oks = []
                for _ in range(R // 4000):
                    x = rng.standard_normal((4000, n)) if feat == "n" else rng.standard_t(float(feat[1:]), (4000, n))
                    y = rng.random((4000, n)) < 0.5
                    g, ok = best_G(x, y, grid); Gs.append(g); oks.append(ok)
                G = np.concatenate(Gs); ok = np.concatenate(oks)
                cuts = [stats.chi2.isf(a / 10, 1) for a in (1e-2, 1e-3, 1e-4)]
                print(f"  {feat:3s} {grid:8s} n={n:5d}: {np.quantile(G, .99):6.2f} {np.quantile(G, .999):6.2f} | " +
                      " ".join(f"{(G > c).mean():.1e}" for c in cuts) + f" | {np.median(ok):.0f}", flush=True)
