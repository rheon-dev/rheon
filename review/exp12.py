"""The reviewer's form (V = decayed clock) with a 2.2.0 state: loaded, against never stopped. numpy only."""
import sys, numpy as np
sys.path.insert(0, "./sim")
from models import *
K = 8; hl = 50.0; n1 = 2000; N = n1 + 4000
r, ql, qb = matched(hl)
print("clock weights | builder's form and conversion: |loaded - never stopped| (0,200] median/max, rms/kf loaded | reviewer's form and conversion: the same | rms/kf never stopped: builder's, reviewer's | 2.2.0 going on")
for cn, wn in [("even","unit"),("even","two"),("even","logn1"),("uniform","unit"),("lognormal","unit"),("poisson","unit"),("poisson","logn1"),("poisson_int","unit"),("poisson_int","logn1"),("twoscale","unit")]:
    rows = []
    for seed in range(4):
        rng = np.random.default_rng([len(cn), len(wn), seed, 9])
        s = clocks(cn, N, rng)
        w = np.ones(N) if wn == "unit" else (np.where(rng.random(N) < 0.5, 0.01, 1.0) if wn == "two" else rng.lognormal(0, 1, N))
        l, b, y = llt_paths(s, K, r, ql, qb, rng, w=w); t = np.cumsum(s)
        tt = t[n1:] - t[n1 - 1]; m = tt <= 200; lv = l[n1:]
        kfp = kf(s, y, r, ql, qb, w=w)[n1:]; base = np.sqrt(np.mean((kfp[m] - lv[m])**2))
        rk = lambda p: np.sqrt(np.mean((p[m] - lv[m])**2)) / base
        old = holt(s, y, w=w, hl=hl, mode="old")[n1:]
        res = []
        for form, conv in (("ws", "builder"), ("clock", "step")):
            full = holt(s, y, w=w, hl=hl, mode=form)[n1:]
            load = holt(s, y, w=w, hl=hl, mode="old", switch=(n1, form, conv))[n1:]
            d = np.abs(load - full)[m].max(axis=0) / np.sqrt(r)
            res += [np.median(d), d.max(), rk(load), rk(full)]
        rows.append(res + [rk(old)])
    a = np.array(rows); md = np.median(a, axis=0); mx = a.max(axis=0)
    print(f"{cn:11s} {wn:6s} | {md[0]:.2g}/{mx[1]:.2g}, {md[2]:.3g} | {md[4]:.2g}/{mx[5]:.2g}, {md[6]:.3g} | {md[3]:.3g}, {md[7]:.3g} | {md[8]:.3g}", flush=True)
