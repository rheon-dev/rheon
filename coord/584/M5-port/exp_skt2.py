from skt import *
from scipy import optimize
N=6000; HL=1500.0; lam_d = 0.5**(1/HL)
def wll(th, ys, om):
    if not (0 <= th[2] <= ETA_MAX and -LAM_MAX <= th[3] <= LAM_MAX): return -1e300
    lns = ln_sd(th); sh = Shape(th[2], th[3])
    v = sh.log_density((ys - th[0])/math.exp(lns)) - lns
    s = float(np.sum(om*v)); return s if np.isfinite(s) else -1e300
for lam in [0.98, 0.9]:
  for seed in range(2):
    y = hansen_rvs(N, 5, lam, np.random.default_rng(300+seed))
    f = SkewTFit(); rows=[]
    for i,x in enumerate(y):
        if f.theta is not None and i % 300 == 0 and i >= 600:
            om = lam_d**np.arange(i-1, -1, -1.0); W = om.sum(); bound4 = (om**2).sum()/W*CHI2_95[3]
            ex = f.exact_ratio(y[:i], om); c = f.conv()
            th = f.theta.copy(); ll0 = wll(th, y[:i], om)
            best = ll0
            for meth in ("Nelder-Mead", "Powell"):
                res = optimize.minimize(lambda p: -wll(p, y[:i], om), th, method=meth, options={"xatol":1e-10,"fatol":1e-10,"maxiter":20000} if meth=="Nelder-Mead" else {"xtol":1e-10,"ftol":1e-12})
                best = max(best, -res.fun)
            rows.append((i, c, ex, 2*(best-ll0)/bound4, th[3], th[2]))
        f.step(x, 1.0, lam_d)
    print(f"lambda {lam} seed {seed}: row, guard-converged, quadratic exact/bound, scipy 2*dLL/bound(p=4), fit lambda, eta")
    for r in rows: print("   %5d %5s  quad %.2f  LR %.2f   lam %.4f eta %.3f" % (r[0], r[1], r[2] if r[2] is not None else float('nan'), r[3], r[4], r[5]))
