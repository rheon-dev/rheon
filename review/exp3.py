"""The library itself: does it match the written-out forms, and the reproductions in the two builds."""
import sys, numpy as np
sys.path.insert(0, "./sim")
from models import *; from lib import call
N, K, SKIP = 6000, 4, 1500
hl = 50.0
r, ql, qb = matched(hl)
def wts(name, n, rng, s):
    if name == "unit": return np.ones(n)
    if name == "logn1": return rng.lognormal(0, 1.0, n)
    if name == "logn2": return rng.lognormal(0, 2.0, n)
    if name == "light_first": return np.where(s > 0, 0.01, 1.0)
    if name == "heavy_first": return np.where(s > 0, 1.0, 0.01)
print(f"{'clock':11s} {'weights':11s} {'kf':>7s} | library/kf: {'2.2.0':>9s} {'new':>9s} | numpy/kf {'old':>9s} {'ws':>9s} {'clock':>9s} | max|pred| 2.2.0, new, level | max rel diff lib-vs-numpy (rel,new)")
for cn, wn in [("even","unit"),("poisson","unit"),("even","logn1"),("even","logn2"),("poisson","logn1"),("poisson","logn2"),
               ("poisson_int","unit"),("poisson_int","logn1"),("poisson_int","logn2"),("poisson_int","light_first"),("poisson_int","heavy_first"),
               ("pairs","light_first"),("pairs","logn2")]:
    rng = np.random.default_rng([len(cn), len(wn), 77])
    s = np.where(np.arange(N) % 2 == 0, 1.0, 0.0) if cn == "pairs" else clocks(cn, N, rng)
    w = wts(wn, N, rng, s)
    l, b, y = llt_paths(s, K, r, ql, qb, rng, w=w)
    t = np.cumsum(s)
    base = rms(kf(s, y, r, ql, qb, w=w), l, SKIP)
    lib = {bd: call(bd, "run", t, y, w=w, kw={"half_life": hl})["pred"] for bd in ("rel", "new")}
    npy = {m: holt(s, y, w=w, hl=hl, mode=m) for m in ("old", "ws", "clock")}
    def rel(a, b_):
        m = np.isfinite(a) & np.isfinite(b_)
        return float(np.max(np.abs(a[m] - b_[m]) / (1e-9 + np.abs(b_[m])))) if m.any() else np.nan
    f = lambda v: f"{v:9.3f}" if v < 1e4 else f"{v:9.1e}"
    print(f"{cn:11s} {wn:11s} {base:7.4f} | {f(rms(lib['rel'], l, SKIP)/base)} {f(rms(lib['new'], l, SKIP)/base)} | {f(rms(npy['old'], l, SKIP)/base)} {f(rms(npy['ws'], l, SKIP)/base)} {f(rms(npy['clock'], l, SKIP)/base)} | {np.nanmax(np.abs(lib['rel'][SKIP:])):.3g} {np.nanmax(np.abs(lib['new'][SKIP:])):.3g} {np.abs(l).max():.3g} | {rel(lib['rel'], npy['old']):.1e} {rel(lib['new'], npy['ws']):.1e}", flush=True)
