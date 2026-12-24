"""Rows of a stamp exactly tied against the same rows a millionth of a clock unit apart: the forecast of the next stamp, difference in noise sd."""
import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from level2 import *
for first, hl, wk in [(5.0, 20, "unit"), (1 / 3600, 20, "unit"), (5.0, 20, "logn1")]:
    rng = np.random.default_rng([int(first * 3600), hl, len(wk)])
    s, w, lv, y, (r, ql, qb) = make("five", wk, hl, rng)
    s2 = s.copy(); s2[B:][s[B:] == 0] = 1e-6
    for form in ("rel", "Au", "capmean", "held", "heldcap"):
        p = run(s, y, w, hl, first, form); q = run(s2, y, w, hl, first, form)
        idx = np.arange(5, N - 5, 5); d = np.abs(p[idx] - q[idx]) / np.sqrt(r)
        print(f"weights {wk:5s} first {first:8.2g} hl {hl} {form:8s}: rms / max after stamp 1: {np.sqrt(np.mean(d[0]**2)):.3f} / {d[0].max():.3f}; stamps 2-5: {np.sqrt(np.mean(d[1:5]**2)):.3f} / {d[1:5].max():.3f}; stamps 6-20: {np.sqrt(np.mean(d[5:20]**2)):.4f} / {d[5:20].max():.3f}")
