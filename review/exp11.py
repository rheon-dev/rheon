import sys, numpy as np
sys.path.insert(0, "./sim")
from models import *; from lib import call
hl = 50.0; r, ql, qb = matched(hl); K = 8; N = 600
for first in (None, 1e-2, 1e-4, 0.0):
    rng = np.random.default_rng([7, 4]); s = clocks("poisson", N, rng)
    if first is not None: s[1] = first
    l, b, y = llt_paths(s, K, r, ql, qb, rng); t = np.cumsum(s)
    for bd in ("rel", "new"):
        o = call(bd, "run", t, y, kw={"half_life": hl})
        p = o["pred"]; e = np.abs(p - l)
        served = np.isfinite(p).all(axis=1)
        first_served = int(np.argmax(served))
        bad = np.where((e > 5).any(axis=1))[0]
        print(f"second row {first!s:6} after the first, {bd}: first served row {first_served}; rows with |pred - level| > 5 sd: {len(bad)} (rows {bad[:6].tolist()}{'...' if len(bad)>6 else ''}), largest {np.nanmax(e):.3g} at row {int(np.nanargmax(np.nanmax(e, axis=1)))}; steps of rows 1-4: {np.round(s[1:5], 4).tolist()}")
