import sys, numpy as np
sys.path.insert(0, "./sim")
from models import *; from lib import call
hl = 50.0; r, ql, qb = matched(hl); K = 8
# (c) even clock, uneven weights: new against 2.2.0, warm
N = 3000; rng = np.random.default_rng(1)
for step in (1.0, 0.1):
    s = np.full(N, step); w = rng.lognormal(0, 1, N); l, b, y = llt_paths(s, K, r, ql, qb, rng, w=w); t = np.cumsum(s)
    a = call("rel", "run", t, y, w=w, kw={"half_life": hl * step})["pred"]; c = call("new", "run", t, y, w=w, kw={"half_life": hl * step})["pred"]
    m = np.isfinite(a) & np.isfinite(c)
    print(f"even step {step}, lognormal weights, warm: max ulps {np.max(np.abs(a[m]-c[m])/np.spacing(np.abs(a[m]))):.3g}, null pattern same {np.array_equal(np.isfinite(a), np.isfinite(c))}")
# (b) the fixed starts on Poisson arrivals: how the first step of the stream sets the start
N = 4000
print("known start (true level and slope given) on Poisson arrivals, half-life 50: rms(pred - level)/exact filter over clock (0,100], (100,300], (300,1000] | warm start the same | first step")
for seed in range(8):
    rng = np.random.default_rng([seed, 4]); s = clocks("poisson", N, rng)
    if seed >= 6: s[1] = 1e-4     # a first step far shorter than the rest
    l, b, y = llt_paths(s, K, r, ql, qb, rng); t = np.cumsum(s)
    kfp = kf(s, y, r, ql, qb, P0=(1.0, 1e-4))
    out = {}
    for bd in ("rel", "new"):
        out[bd] = call(bd, "run", t, y, kw={"half_life": hl, "start": "known", "initial_level": [0.0]*K, "initial_trend": [0.0]*K})["pred"]
    wm = call("new", "run", t, y, kw={"half_life": hl})["pred"]
    line = f"seed {seed}: first steps {s[1]:.2g}, {s[2]:.2g} |"
    for a_, b_ in ((0, 100), (100, 300), (300, 1000)):
        m = (t > a_) & (t <= b_)
        base = np.sqrt(np.nanmean((kfp[m] - l[m])**2))
        line += f" known 2.2.0 {np.sqrt(np.nanmean((out['rel'][m]-l[m])**2))/base:8.3g} new {np.sqrt(np.nanmean((out['new'][m]-l[m])**2))/base:6.3f} warm(new) {np.sqrt(np.nanmean((wm[m]-l[m])**2))/base:6.3f} |"
    print(line, flush=True)
