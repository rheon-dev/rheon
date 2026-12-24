"""States saved by 2.2.0, loaded by the new build: the first forecast, how far the next ones move, for how long."""
import sys, os, numpy as np
sys.path.insert(0, "./sim")
from models import *; from lib import call, TMP
K = 8
hl = 50.0; thl = 200.0
r, ql, qb = matched(hl)
def wts(name, n, rng):
    if name == "unit": return np.ones(n)
    if name == "const3": return np.full(n, 3.0)
    if name == "logn1": return rng.lognormal(0, 1.0, n)
    if name == "two": return np.where(rng.random(n) < 0.5, 0.01, 1.0)
print("clock, weights, rows before save | first forecast after load: max|new-2.2.0| | then, against the new build never stopped: max|diff| in clock (0,50], (50,200], (200,600], >1000 from the load | rms/kf over the first 200 clock units: 2.2.0 going on, new loaded, new never stopped")
for cn, wn, n1, first_w in [("even","unit",2000,None),("even","unit",30,None),("even","const3",2000,None),("even","two",2000,None),("even","logn1",2000,None),
                   ("even","logn1",2000,0.01),("even","logn1",2000,100.0),("even","unit",2000,0.01),
                   ("uniform","unit",2000,None),("lognormal","unit",2000,None),("poisson","unit",2000,None),("poisson","unit",40,None),("poisson_ms","unit",2000,None),
                   ("poisson","logn1",2000,None),("poisson","logn1",2000,0.01),("poisson_int","unit",2000,None),("sessions","unit",2000,None),("pareto","unit",2000,None)]:
    N = n1 + 3000
    rng = np.random.default_rng([len(cn), len(wn), n1, 3])
    s = clocks(cn, N, rng); w = wts(wn, N, rng)
    if first_w is not None: w[n1] = first_w
    l, b, y = llt_paths(s, K, r, ql, qb, rng, w=w)
    t = np.cumsum(s)
    kw = {"half_life": hl}
    st = os.path.join(TMP, f"st_{cn}_{wn}_{n1}_{first_w}.state")
    call("rel", "run", t[:n1], y[:n1], w=w[:n1], kw=kw, state_out=st)
    rel_cont = call("rel", "run", t[n1:], y[n1:], w=w[n1:], kw=kw, state_in=st)["pred"]
    new_load = call("new", "run", t[n1:], y[n1:], w=w[n1:], kw=kw, state_in=st)["pred"]
    new_full = call("new", "run", t, y, w=w, kw=kw)["pred"][n1:]
    kfp = kf(s, y, r, ql, qb, w=w)[n1:]
    tt = t[n1:] - t[n1 - 1]; lv = l[n1:]
    d = np.abs(new_load - new_full).max(axis=1)
    def mx(a, b_):
        m = (tt > a) & (tt <= b_); return d[m].max() if m.any() else np.nan
    m200 = tt <= 200
    rk = lambda p: np.sqrt(np.mean((p[m200] - lv[m200])**2)) / np.sqrt(np.mean((kfp[m200] - lv[m200])**2))
    print(f"{cn:11s} {wn:7s} n1={n1:5d} first_w={first_w!s:5} | {np.abs(new_load[0]-rel_cont[0]).max():.2e} | {mx(0,50):.2e} {mx(50,200):.2e} {mx(200,600):.2e} {mx(1000,1e9):.2e} | {rk(rel_cont):.3f} {rk(new_load):.3f} {rk(new_full):.3f}", flush=True)
