"""P7: `_weighted_percentile_avg` (the file's own) against scikit-learn's `_weighted_percentile(average=True)`,
and whether each candidate constant minimizes the pinball loss (the D^2 score's denominator)."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from sklearn.utils.stats import _weighted_percentile
from load_intervals import load

m = load()
rng = np.random.default_rng(1)
worst = 0.0
for trial in range(4000):
    n = int(rng.integers(2, 40))
    y = np.round(rng.standard_normal(n), int(rng.integers(0, 3)))        # ties included
    w = rng.integers(0, 4, n).astype(float) if trial % 2 else np.ones(n)
    if w.sum() == 0:
        continue
    q = float(rng.choice([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, rng.uniform(0.01, 0.99)]))
    keep = w > 0                                                          # the caller passes positive weights only
    got = m._weighted_percentile_avg(list(y[keep]), list(w[keep]), q)
    want = float(_weighted_percentile(y[keep], w[keep], percentile_rank=q * 100, average=True))
    worst = max(worst, abs(got - want))
print("largest |ours - sklearn| over 4000 draws:", worst)

def loss(y, c, q):
    e = y - c
    return float(np.mean(np.maximum(q * e, (q - 1) * e)))
y = np.array([0.0, 1.0, 2.0, 3.0, 10.0]); q = 0.1
ours = m._weighted_percentile_avg(list(y), [1.0] * 5, q)
lin = float(np.percentile(y, q * 100))
grid = np.linspace(-1, 11, 12001)
best = min(loss(y, c, q) for c in grid)
print(f"n=5, tau=0.1: averaged inverted CDF -> {ours} (loss {loss(y, ours, q):.4f}); linear interpolation -> {lin} (loss {loss(y, lin, q):.4f}); least loss {best:.4f}")
