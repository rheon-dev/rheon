"""Derivation check in numpy only: old / ws / clock / int against the exact filter, on the matched LLT and on mismatched ones."""
import sys, numpy as np
sys.path.insert(0, "./sim")
from models import *
N, K, SKIP = 6000, 8, 1500
print(f"{'clock':11s} {'hl':>4s} {'truth':9s} {'kf':>7s} {'old':>8s} {'ws':>7s} {'clock':>7s} {'int':>7s} {'notrend':>7s}   (rms vs level; ratios to kf)")
for hl in (20.0, 50.0, 200.0):
    for truth in ("matched", "fastslope", "noslope"):
        r, ql, qb = matched(hl)
        if truth == "fastslope": qb *= 25.0
        if truth == "noslope": qb = 0.0
        for cn in ("even", "uniform", "lognormal", "gamma2", "poisson", "poisson_ms", "poisson_int", "pareto", "sessions", "twoscale", "bursty"):
            rng = np.random.default_rng([int(hl), len(cn), len(truth), 11])
            s = clocks(cn, N, rng)
            l, b, y = llt_paths(s, K, r, ql, qb, rng)
            base = rms(kf(s, y, r, ql, max(qb, 1e-12)), l, SKIP)
            row = [rms(holt(s, y, hl=hl, mode=m), l, SKIP) / base for m in ("old", "ws", "clock", "int")]
            nt = rms(holt(s, y, hl=hl, thl=np.inf, mode="ws", linefit=False), l, SKIP) / base
            print(f"{cn:11s} {hl:4.0f} {truth:9s} {base:7.4f} " + " ".join(f"{v:7.3f}" if v < 1e4 else f"{v:7.1e}" for v in row) + f" {nt:7.3f}")
