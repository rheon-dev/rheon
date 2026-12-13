"""P7: harvey_correction scales dm by sqrt((n + 1 - 2h + h(h-1)/n) / n) with h = lags + 1
(_eval_compare.py:289-295). Harvey, Leybourne and Newbold derive the factor for the truncated
(rectangular) variance at h - 1 lags of an h-step forecast. diebold_mariano's variance is Bartlett's,
and its docstring asks for lags of about 2h on a target that looks h rows ahead, so h = lags + 1 is
then 2h + 1. Share of mean-zero MA(h-1) differential streams rejected at 5% against t(n-1):"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(5)

def dm_stats(d, lags, kernel):
    n = d.shape[1]
    dev = d - d.mean(axis=1, keepdims=True)
    s = (dev * dev).sum(axis=1)
    for l in range(1, lags + 1):
        k = 1.0 - l / (lags + 1.0) if kernel == "bartlett" else 1.0
        s = s + 2.0 * k * (dev[:, l:] * dev[:, :-l]).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return d.mean(axis=1) * n / np.sqrt(s)       # nan where the truncated sum is not positive

def hln(n, h):
    return np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)

def reject(stat, n):
    p = 2 * stats.t.sf(np.abs(stat), n - 1)
    ok = np.isfinite(stat)
    return float((p[ok] < 0.05).mean()), float(1 - ok.mean())

reps = 40_000
print("n    h | truncated h-1 + HLN(h) [the paper] | Bartlett h-1 + HLN(h) | Bartlett 2h + HLN(2h+1) [the call as documented] | Bartlett 2h + HLN(h) | Bartlett 2h, no factor")
for n, h in ((50, 5), (100, 5), (200, 5), (100, 10), (400, 20)):
    e = rng.standard_normal((reps, n + h))
    c = np.cumsum(e, axis=1)
    d = c[:, h:] - c[:, :-h]                           # MA(h-1), mean zero
    a, na = reject(dm_stats(d, h - 1, "rect") * hln(n, h), n)
    b, _ = reject(dm_stats(d, h - 1, "bartlett") * hln(n, h), n)
    c2, _ = reject(dm_stats(d, 2 * h, "bartlett") * hln(n, 2 * h + 1), n)
    e2, _ = reject(dm_stats(d, 2 * h, "bartlett") * hln(n, h), n)
    f2, _ = reject(dm_stats(d, 2 * h, "bartlett"), n)
    print(f"{n:<4} {h:<2}| {a:.3f} (undefined on {na:.1%}) | {b:.3f} | {c2:.3f} | {e2:.3f} | {f2:.3f}   factors: HLN(h)={hln(n,h):.4f} HLN(2h+1)={hln(n,2*h+1):.4f}")
