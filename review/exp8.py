"""Horizon forecasts on streams that are not the builder's: against the exact filter and 2.2.0 (library builds)."""
import sys, numpy as np
sys.path.insert(0, "./sim")
from models import *; from lib import call
N, K, SKIP = 8000, 6, 2000
H = [5.0, 25.0]
f = lambda v: f"{v:8.3f}" if v < 1e4 else f"{v:8.1e}"
print("A. local linear trend; error of the forecast (level at the row's clock + span) against where the true state points; ratios to the exact filter's")
print(f"{'clock':11s} {'truth':10s} {'hl':>4s} | span 0:   2.2.0      new | span 5:   2.2.0      new | span 25:  2.2.0      new  no-trend")
for hl in (20.0, 50.0):
  for truth in ("matched", "fastslope", "slowslope", "noisy"):
    r, ql, qb = matched(hl)
    if truth == "fastslope": qb *= 25
    if truth == "slowslope": qb /= 25
    if truth == "noisy": r *= 9
    for cn in ("even", "uniform", "lognormal", "gamma2", "poisson", "poisson_ms", "poisson_int", "pareto", "twoscale", "bursty"):
        rng = np.random.default_rng([int(hl), len(cn), len(truth), 21])
        s = clocks(cn, N, rng); t = np.cumsum(s)
        l, b, y = llt_paths(s, K, r, ql, qb, rng)
        lp = np.vstack([l[:1], l[:-1]]); bp = np.vstack([b[:1], b[:-1]])
        kp, kL, kB = kf(s, y, r, ql, qb, ret_state=True)
        out = {bd: call(bd, "run", t, y, kw={"half_life": hl, "forecast_spans": H}) for bd in ("rel", "new")}
        nt = call("new", "run", t, y, kw={"half_life": hl, "trend": False})["pred"]
        line = f"{cn:11s} {truth:10s} {hl:4.0f} |"
        for span in [0.0] + H:
            target = lp + bp * (s[:, None] + span)
            base = rms(kL + kB * (s[:, None] + span), target, SKIP)
            for bd in ("rel", "new"):
                p = out[bd]["pred"] if span == 0.0 else np.stack([out[bd][f"forecast_h{span:g}_y{j}"] for j in range(K)], axis=1)
                line += " " + f(rms(p, target, SKIP) / base)
            line += " |" if span != H[-1] else " " + f(rms(nt, target, SKIP) / base)
        print(line, flush=True)
