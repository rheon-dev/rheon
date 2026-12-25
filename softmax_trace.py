"""Trace of softmax_map's worst cases, then the same with sampled rows and the step's own test
(200 rows an attempt, the t test of the mean gradient at delta 1e-7), root-only."""
import numpy as np
from scipy.special import logsumexp
from scipy import stats
from softmax_map import c, margins, step_h
def trace(pi, z0, lam, keep, n=12):
    z = np.array(z0, float); pi = np.array(pi, float)
    for i in range(n):
        p = np.exp(z-logsumexp(z)); m = margins(z)
        h0 = p*(1-p); h = np.array([step_h(h0[k], m[k], lam, 2.0, keep) for k in range(len(z))])
        v = -(p-pi)/(h+lam+5e-324)
        print(f"   z={np.round(z,3)} p={np.round(p,4)} m={np.round(m,2)} h+lam={np.round(h+lam,4)} c={np.round([c(x) for x in m],4)} kept={[bool(h[k]==h0[k]) for k in range(len(z))]} loss={logsumexp(z)-pi@z:.4f}")
        z = z+v
print("lambda 0.01, rows half of class 0 and half of class 1, start (40,0,0), as coded:")
trace([.5,.5,0], [40,0,0], 0.01, 0.5, 14)
print("the same, keep while h + lambda >= c:")
trace([.5,.5,0], [40,0,0], 0.01, 1.0, 8)
def sampled(pi, z0, lam, keep, attempts=300, rows=200, delta=1e-7, seed=3):
    rng = np.random.default_rng(seed); z = np.array(z0, float); pi = np.array(pi, float); K = len(z)
    losses = []; steps = 0
    for a in range(attempts):
        y = rng.choice(K, size=rows, p=pi); onehot = np.eye(K)[y]
        p = np.exp(z-logsumexp(z)); m = margins(z)
        h0 = p*(1-p); h = np.array([step_h(h0[k], m[k], lam, 2.0, keep) for k in range(K)])
        g = p[None, :]-onehot
        losses.append(float(np.mean(logsumexp(z)-z[y])))
        for k in range(K):
            gm, gv = g[:, k].mean(), g[:, k].var(ddof=1)
            v = -gm/(h[k]+lam+5e-324)
            F = np.inf if gv == 0 else gm*gm/(gv/rows)
            if gm != 0 and stats.f.sf(F, 1, rows-1) < delta:
                z[k] += v; steps += 1
    opt = -(pi[pi > 0]@np.log(pi[pi > 0]))
    return np.mean(losses[-100:])-opt, np.max(losses[-100:])-opt, steps
print("\nsampled rows with the step's test: mean and largest excess log-loss a row over the last 100 attempts (20,000 rows), steps taken")
for lam in (0.0, 0.001, 0.01, 0.02, 0.04, 0.049, 0.05, 0.1):
    for name, pi, z0 in [("50/50 of two, third absent, start (40,0,0)", [.5,.5,0], [40,0,0]),
                         ("70/30 of two, start certain of the third", [.7,.3,0], [0,0,40]),
                         ("60/40 of two, third absent, start 0", [.6,.4,0], [0,0,0]),
                         ("45/45/10, start (40,0,0)", [.45,.45,.1], [40,0,0]),
                         ("50/30/20, start (0,40,0)", [.5,.3,.2], [0,40,0])]:
        a = sampled(pi, z0, lam, 0.5); b = sampled(pi, z0, lam, 1.0)
        print(f"  lambda {lam:<6} {name:44s} as coded: {a[0]:8.4f} {a[1]:8.4f} ({a[2]} steps) || joint condition: {b[0]:8.4f} {b[1]:8.4f} ({b[2]} steps)")
