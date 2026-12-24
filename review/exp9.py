"""States saved by 2.2.0 after 2,000 rows, loaded by the new build: many states a clock (6 seeds x 8 targets)."""
import sys, os, numpy as np
sys.path.insert(0, "./sim")
from models import *; from lib import call, TMP
K = 8; hl = 50.0; n1 = 2000; N = n1 + 4000
r, ql, qb = matched(hl)
print("per state: |loaded - never stopped| in noise sds, by clock since the load (trend half-life 200). median / 90% / max over 48 states;  then rms/exact filter over the first 200 clock units: 2.2.0 going on | new loaded | new never stopped (median over seeds)")
for cn, wn in [("even","unit"),("even","two"),("even","logn1"),("uniform","unit"),("lognormal","unit"),("gamma2","unit"),("poisson_ms","unit"),("poisson","unit"),("poisson_int","unit"),("twoscale","unit"),("pareto","unit")]:
    D = {k_: [] for k_ in ("first", "a", "b", "c", "d")}; R = []
    for seed in range(6):
        rng = np.random.default_rng([len(cn), len(wn), seed, 9])
        s = clocks(cn, N, rng)
        w = np.ones(N) if wn == "unit" else (np.where(rng.random(N) < 0.5, 0.01, 1.0) if wn == "two" else rng.lognormal(0, 1, N))
        l, b, y = llt_paths(s, K, r, ql, qb, rng, w=w); t = np.cumsum(s)
        kw = {"half_life": hl}; st = os.path.join(TMP, "st9.state")
        call("rel", "run", t[:n1], y[:n1], w=w[:n1], kw=kw, state_out=st)
        rc = call("rel", "run", t[n1:], y[n1:], w=w[n1:], kw=kw, state_in=st)["pred"]
        nl = call("new", "run", t[n1:], y[n1:], w=w[n1:], kw=kw, state_in=st)["pred"]
        nf = call("new", "run", t, y, w=w, kw=kw)["pred"][n1:]
        kfp = kf(s, y, r, ql, qb, w=w)[n1:]; lv = l[n1:]
        tt = t[n1:] - t[n1 - 1]; d = np.abs(nl - nf) / np.sqrt(r)
        D["first"] += list(np.abs(nl[0] - rc[0]))
        for key, (a_, b_) in {"a": (0, 200), "b": (200, 600), "c": (600, 1000), "d": (1000, 1e9)}.items():
            m = (tt > a_) & (tt <= b_)
            if m.any(): D[key] += list(d[m].max(axis=0))
        m = tt <= 200
        R.append([np.sqrt(np.mean((p[m] - lv[m])**2) / np.mean((kfp[m] - lv[m])**2)) for p in (rc, nl, nf)])
    q = lambda v: f"{np.median(v):.2g}/{np.quantile(v, 0.9):.2g}/{np.max(v):.2g}" if len(v) else "-"
    R = np.median(np.array(R), axis=0)
    print(f"{cn:11s} {wn:6s} first forecast moves {np.max(D['first']):.1e} | (0,200]: {q(D['a'])} | (200,600]: {q(D['b'])} | (600,1000]: {q(D['c'])} | >1000: {q(D['d'])} | {R[0]:.3g} | {R[1]:.3g} | {R[2]:.3g}", flush=True)
