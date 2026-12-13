import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from gmm_start_sim import *

def trace(x, K, cap_rows, seed=0):
    k = x.shape[1]; nxt = 1; prev = None; prev_fewer = None
    while nxt <= cap_rows:
        n = nxt; buf = x[:n]; nxt = 2 * n
        p0, pf0 = prev, prev_fewer; prev = prev_fewer = None
        fit = best_fit(buf, K, p0[0] if p0 else None, seed)
        if fit is None: print(n, "no fit"); continue
        prev = (fit[0], n)
        fewer = best_fit(buf, K - 1, None, seed)
        prev_fewer = fewer[0] if fewer else None
        need = k + k * (k + 1) / 2
        bic = lambda f, c: -2 * n * mean_ll(f, buf) + params(k, c) * np.log(n)
        d = bic(fewer[0], K - 1) - bic(fit[0], K) if fewer else None
        msg = f"n={n} eff={np.round(fit[1],0)} need>{need} weights={np.round(fit[0][0],2)} dBIC={d and round(d,1)} (pen diff {(params(k,K)-params(k,K-1))*np.log(n):.0f})"
        if p0 is not None:
            new = buf[p0[1]:]; held = mean_ll(p0[0], new)
            if pf0 is not None: msg += f" heldout 2*margin={2*len(new)*(held-mean_ll(pf0,new)):.1f}"
            msg += f" gain={mean_ll(fit[0], new)-held:.4f} thr={3*params(k,K)/n:.4f}"
        print(msg)

rng = np.random.default_rng(100)
k, K, sep = 10, 3, 4.0
cap = 262144 // (8 * (k + 1))
trace(mixture(cap + 10, k, K, sep, rng), K, cap, 0)
print("--- K=4")
rng = np.random.default_rng(100)
trace(mixture(cap + 10, k, 4, sep, rng), 4, cap, 0)
