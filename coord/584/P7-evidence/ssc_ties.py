"""P7: `_score_interval_arrays` (the file's own) splits the rows into `ssc_bins` equal-count bins
by a stable sort on width, so rows of one width are split by their place in the frame. With every
width equal there is one size stratum, and size-stratified coverage is the coverage; the function
reads the coverage of the worst third of the rows *in row order*, which moves when rows are
reordered."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
from load_intervals import load

m = load()
rng = np.random.default_rng(3)
n = 300
y = rng.standard_normal(n)
half = 1.6449                     # a fixed-radius 90% interval about 0: every width the same
lo, hi = [-half] * n, [half] * n
w = [1.0] * n
order_by_abs = np.argsort(np.abs(y))          # the same rows, sorted so the misses come last
for name, idx in (("as drawn", np.arange(n)), ("sorted by |y|", order_by_abs), ("reversed", np.arange(n)[::-1])):
    cov, mw, wink, ssc = m._score_interval_arrays(list(y[idx]), lo, hi, w, 0.1, 3)
    print(f"{name:14s}: coverage {cov:.3f}  ssc {ssc:.3f}")

# Two widths, 150 rows each, ssc_bins=3: the middle bin mixes both widths.
lo2 = [-1.0] * 150 + [-2.0] * 150
hi2 = [1.0] * 150 + [2.0] * 150
y2 = np.concatenate([rng.standard_normal(150), rng.standard_normal(150)])
cov, mw, wink, ssc = m._score_interval_arrays(list(y2), lo2, hi2, w, 0.1, 3)
by_width = [float(np.mean(np.abs(y2[:150]) <= 1.0)), float(np.mean(np.abs(y2[150:]) <= 2.0))]
print(f"two widths: ssc {ssc:.3f}; coverage by width {by_width[0]:.3f}, {by_width[1]:.3f} (min {min(by_width):.3f})")
