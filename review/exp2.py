"""Uneven weights: does V = sum w*s (builder) or V = sum s (weight through the level's move only) follow the exact filter?"""
import sys, numpy as np
sys.path.insert(0, "./sim")
from models import *
N, K, SKIP = 6000, 8, 1500
def wts(name, n, rng, s):
    if name == "unit": return np.ones(n)
    if name == "logn1": return rng.lognormal(0, 1.0, n)
    if name == "logn2": return rng.lognormal(0, 2.0, n)
    if name == "two": return np.where(rng.random(n) < 0.5, 0.01, 1.0)
    if name == "light_first":   # at each stamp the first row is light, the rest heavy
        return np.where(s > 0, 0.01, 1.0)
    if name == "heavy_first":
        return np.where(s > 0, 1.0, 0.01)
    raise ValueError(name)
print(f"{'clock':11s} {'weights':11s} {'hl':>4s} {'kf':>7s} {'old':>9s} {'ws':>9s} {'ws_hold':>9s} {'clock':>9s} {'notrend':>8s}  max|pred| old/ws/clock")
for hl in (20.0, 50.0):
    r, ql, qb = matched(hl)
    for cn in ("poisson_int", "pairs"):
        for wn in ("unit", "logn1", "logn2", "two", "light_first", "heavy_first"):
            if wn in ("light_first", "heavy_first") and cn not in ("poisson_int", "pairs"): continue
            rng = np.random.default_rng([int(hl), len(cn), len(wn), 5])
            if cn == "pairs":
                s = np.where(np.arange(N) % 2 == 0, 1.0, 0.0)
            else:
                s = clocks(cn, N, rng)
            w = wts(wn, N, rng, s)
            l, b, y = llt_paths(s, K, r, ql, qb, rng, w=w)
            base = rms(kf(s, y, r, ql, qb, w=w), l, SKIP)
            ps = [holt(s, y, w=w, hl=hl, mode=m) for m in ("old", "ws", "ws_hold", "clock")]
            row = [rms(p, l, SKIP) / base for p in ps]
            mx = [np.nanmax(np.abs(p[SKIP:])) for p in ps]
            nt = rms(holt(s, y, w=w, hl=hl, thl=np.inf, mode="ws", linefit=False), l, SKIP) / base
            print(f"{cn:11s} {wn:11s} {hl:4.0f} {base:7.4f} " + " ".join(f"{v:9.3f}" if v < 1e4 else f"{v:9.1e}" for v in row) + f" {nt:8.3f}   " + " ".join(f"{v:.3g}" for v in mx) + f"  max|l|={np.abs(l).max():.3g}")
