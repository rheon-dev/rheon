"""M14: the dependence docstring's example, by a numpy/scipy replica (not the build)."""
import numpy as np
from scipy import stats
from sklearn.metrics import mutual_info_score

def edges_from_quantile(vals, n_bins):
    v = np.sort(np.asarray(vals)); n = len(v)
    cum = np.arange(1, n + 1, dtype=float); total = cum[-1]
    edges = []; start = 0
    for remaining in range(n_bins, 1, -1):
        base = 0.0 if start == 0 else cum[start - 1]
        share = (total - base) / remaining
        i = start + int(np.searchsorted(cum[start:] - base, share, side="right"))
        if i >= n: break
        q = v[i]
        if q > v[start]: edge = q
        else:
            above = v[i:][v[i:] > q]
            if len(above) == 0: break
            edge = above[0]
        edges.append(edge)
        start += int(np.searchsorted(v[start:], edge, side="left"))
    lo = v[0]
    return [e for e in dict.fromkeys(edges) if e > lo]

rng = np.random.default_rng(7)
x = rng.uniform(-2.0, 2.0, 600)
y = x**2 + 0.1 * rng.standard_normal(600)
xe = edges_from_quantile(x[:200], 10); ye = edges_from_quantile(y[:200], 10)
wx, wy = x[-300:], y[-300:]
xb = np.searchsorted(xe, wx, side="right"); yb = np.searchsorted(ye, wy, side="right")
print("mi = %.2f  xi = %.2f  spearman = %+.2f   (docstring: mi=1.34, xi=0.87, spearman=+0.04)" % (
    mutual_info_score(xb, yb), stats.chatterjeexi(wx, wy).statistic, stats.spearmanr(wx, wy).statistic))
