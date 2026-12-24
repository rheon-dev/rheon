"""Rows at one stamp in another order: how far later forecasts move, in noise sd, by stamps since the start."""
import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from level2 import *
for first, hl in [(5.0, 20), (1 / 3600, 20), (5.0, 50)]:
    rng = np.random.default_rng([int(first * 3600), hl])
    s, w, lv, y, (r, ql, qb) = make("five", "unit", hl, rng)
    y2 = y.copy(); n = len(y)
    for a in range(B, n - 5, 5): y2[a:a + 5] = y[a:a + 5][::-1]
    for form in ("Au", "capmean", "held", "heldcap"):
        p = run(s, y, w, hl, first, form); q = run(s, y2, w, hl, first, form)
        # forecasts at the first row of each stamp: made from whole stamps only
        idx = np.arange(5, N - 5, 5)
        d = np.abs(p[idx] - q[idx]) / np.sqrt(r)
        print(f"first {first:8.2g} hl {hl} {form:8s}: forecast of the next stamp moves by, rms / max, after stamp 1: {np.sqrt(np.mean(d[0]**2)):.3f} / {d[0].max():.3f}; stamps 2-5: {np.sqrt(np.mean(d[1:5]**2)):.3f} / {d[1:5].max():.3f}; stamps 6-20: {np.sqrt(np.mean(d[5:20]**2)):.4f} / {d[5:20].max():.3f}; after 60: {d[60:].max():.1e}")
