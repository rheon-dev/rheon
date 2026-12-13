from skt import *
from scipy import optimize
import os
N=6000; HL=1500.0; lam_d = 0.5**(1/HL)
def wll(th, ys, om):
    if not (0 <= th[2] <= ETA_MAX and -LAM_MAX <= th[3] <= LAM_MAX): return -1e300
    lns = ln_sd(th); sh = Shape(th[2], th[3])
    v = sh.log_density((ys - th[0])/math.exp(lns)) - lns
    s = float(np.sum(om*v)); return s if np.isfinite(s) else -1e300
def mle(th0, ys, om):
    best = None
    starts = [th0] + [np.array([th0[0], th0[1], th0[2], l]) for l in (-0.8, -0.4, 0.4, 0.8)]
    for st in starts:
        res = optimize.minimize(lambda p: -wll(p, ys, om), st, method="Nelder-Mead", options={"xatol":1e-9,"fatol":1e-10,"maxiter":20000})
        if best is None or res.fun < best.fun: best = res
    th = np.array(best.x); th[2] = min(max(th[2], 0.0), ETA_MAX); th[3] = min(max(th[3], -LAM_MAX), LAM_MAX)
    return th, -best.fun
class SkewTBuffered(SkewTFit):
    def __init__(self, **kw):
        super().__init__(**kw); self.buf = []
    def step(self, y, w=1.0, lam=1.0):
        if self.theta is None:
            self.buf = [(a, b*lam) for a, b in self.buf] + [(y, w)]
        super().step(y, w, lam)
    def try_start(self):
        if not super().try_start(): return False
        ys = np.array([b[0] for b in self.buf]); ws = np.array([b[1] for b in self.buf])
        th, _ = mle(self.theta, ys, ws)
        self.theta = th; self.tr = Trusted(th, self.radius2)
        self.tr.g = scores_many(ys, th) @ ws
        self.tr.c = sum(w*eval_(y, th)[2] for y, w in self.buf); self.tr.w = float(ws.sum())
        return True
for lam in [float(x) for x in os.environ["LAMS"].split(",")]:
  for seed in range(3):
    y = hansen_rvs(N, 5, lam, np.random.default_rng(300+seed))
    for label, cls in [("moment start", SkewTFit), ("buffered ML start", SkewTBuffered)]:
        f = cls(); nc=0; rows=[]; lam0=None
        for i,x in enumerate(y):
            c = f.conv(); nc += (not c)
            if f.theta is not None and lam0 is None: lam0 = (i, f.theta[3])
            if f.theta is not None and i % 500 == 0 and i >= 500:
                om = lam_d**np.arange(i-1, -1, -1.0); W = om.sum(); bound4 = (om**2).sum()/W*CHI2_95[3]
                th = f.theta.copy(); ll0 = wll(th, y[:i], om); _, best = mle(th, y[:i], om)
                rows.append((i, c, 2*(max(best, ll0)-ll0)/bound4, th[3]))
            f.step(x, 1.0, lam_d)
        lr = np.array([r[2] for r in rows])
        print(f"lambda {lam} s{seed} {label:17s}: started row {lam0[0]} at lambda {lam0[1]:.3f} | withheld {nc/N:.3f} | LR/bound at rows 500..5500: " + " ".join("%.2f%s" % (r[2], "" if r[1] else "*") for r in rows) + f" | LR<=1 on {(lr<=1).sum()}/{len(lr)} | converged with LR>3: {sum(1 for r in rows if r[1] and r[2]>3)} | end lambda {f.theta[3]:.3f}", flush=True)
