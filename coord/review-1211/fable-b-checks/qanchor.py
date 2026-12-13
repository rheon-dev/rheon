# WIN-01: a log-bucket quantile sketch (64 buckets an octave of |x - c|) read over a trailing window, anchor c = 0 or the first value
import numpy as np
G = 2.0 ** (1.0 / 64.0)
def rep(v):
    a = np.abs(v); out = np.zeros_like(v)
    nz = a > 0
    i = np.ceil(np.log(a[nz]) / np.log(G))
    out[nz] = np.sign(v[nz]) * 2.0 * G ** i / (G + 1.0)
    return out
def errs(x, c, W=2000, every=500, qs=(0.05, 0.5, 0.95)):
    xr = rep(x - c) + c
    e_sd = []; e_rel = []
    for t in range(W, len(x), every):
        w = x[t - W:t]; wr = xr[t - W:t]
        ex = np.quantile(w, qs, method="inverted_cdf"); sk = np.quantile(wr, qs, method="inverted_cdf")
        e_sd.append(np.abs(sk - ex) / w.std()); e_rel.append(np.abs(sk - ex) / np.abs(ex))
    e_sd = np.array(e_sd); e_rel = np.array(e_rel)
    return np.median(e_sd), e_sd.max(), np.median(e_rel), e_rel.max()
rng = np.random.default_rng(3)
N = 100000
series = {
 "price 100, sd 0.05, stationary": 100 + 0.05 * rng.standard_normal(N),
 "price random walk from 100, step 0.01": 100 + np.cumsum(0.01 * rng.standard_normal(N)),
 "price random walk from 100, step 0.05": 100 + np.cumsum(0.05 * rng.standard_normal(N)),
 "returns, sd 1e-3": 1e-3 * rng.standard_normal(N),
 "returns, sd 1e-3, first row a 50 sd tick": np.concatenate([[0.05], 1e-3 * rng.standard_normal(N - 1)]),
 "volume, lognormal(median 1000, s 1.5)": 1000 * np.exp(1.5 * rng.standard_normal(N)),
 "volume, lognormal, first row 50x median": np.concatenate([[50000.0], 1000 * np.exp(1.5 * rng.standard_normal(N - 1))]),
 "abs returns, sd 1e-3": np.abs(1e-3 * rng.standard_normal(N)),
}
print("error of the sketch's q05/q50/q95 against the exact window quantile (window 2000 rows, read every 500):")
print("  median and max error in window sd | median and max relative error")
for nm, x in series.items():
    for anchor, c in (("0", 0.0), ("first", x[0])):
        a = errs(x, c)
        print(f"  {nm:42s} anchor {anchor:5s}: {a[0]:8.4f} {a[1]:8.4f} sd | {a[2]:.5f} {a[3]:.5f}")
