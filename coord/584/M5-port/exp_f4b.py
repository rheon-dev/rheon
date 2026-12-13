from scipy import stats, optimize
from nig import *
import jsu as J
N=20000
class Fit4LM(Fit4):
    """LM-first verdict; the fit starts when the score test first rejects the normal, at the
    maximum of the likelihood of the rows so far (a buffer; unbounded here), trusted sums exact."""
    def __init__(self, fam, **kw):
        super().__init__(fam, **kw); self.buf = []
    def try_start(self):
        m = self.mom
        if not (m.c2 > 0) or m.lm() <= LM_95: return False
        ys = np.array(self.buf)
        th0 = self.F.start(m.m, m.c2)
        if self.F is JsuFam:
            neg = lambda p: -float(np.sum(J.logpdf(ys, p))) if LO_ <= p[3] <= HI_ else 1e300
        else:
            def neg(p):
                if not (LO_ <= p[3] <= HI_): return 1e300
                try: return -float(np.sum(nat_logpdf(ys, to_scipy(p))))
                except OverflowError: return 1e300
        res = optimize.minimize(neg, th0, method="Nelder-Mead", options={"xatol":1e-9,"fatol":1e-10,"maxiter":40000})
        th = np.array(res.x); info = self.F.info(th)
        if info is None: return False
        self.theta = th; self.info = info; self.tr = Trusted(th, self.radius2)
        self.tr.g = self.F.scores_many(ys, th) @ np.ones(len(ys))
        self.tr.c = info*len(ys); self.tr.w = float(len(ys)); self.buf = None
        return True
    def step(self, y, w=1.0, lam=1.0):
        if self.theta is None and self.buf is not None: self.buf.append(y)
        super().step(y, w, lam)
    def verdict(self):
        if self.mom.w2 == 0 or not (self.mom.c2 > 0): return "nc"
        if self.mom.lm() <= LM_95: return "su"
        if self.theta is None: return "nc"
        lo, hi = self.bounds()
        return "id" if converged_in(self.tr.g, self.tr.w, self.info, self.mom.w, self.mom.w2, self.theta, lo, hi) else "nc"
cases = [("jsu","norm", stats.norm(), JsuFam), ("nig","norm", stats.norm(), NigFam), ("jsu","jsu(0,4)", stats.johnsonsu(a=0.0,b=4.0), JsuFam), ("jsu","jsu(.5,1.5)", stats.johnsonsu(a=0.5,b=1.5), JsuFam), ("nig","nig(8,1)", stats.norminvgauss(a=8,b=1), NigFam), ("nig","nig(1.5,.5)", stats.norminvgauss(a=1.5,b=0.5), NigFam), ("jsu","t8", stats.t(8), JsuFam)]
for famn, name, dist, fam in cases:
  LO_, HI_ = fam.LO, fam.HI
  for seed in range(4):
    y = dist.rvs(N, random_state=np.random.default_rng(100+seed))
    for label, cls, kw in [("current", Fit4, {}), ("LM-first+ML start+moved", Fit4LM, {"moved": True})]:
        f = cls(fam, **kw); v=[]; chk=[]
        for i, x in enumerate(y):
            v.append(f.verdict())
            if i % 500 == 0 and i >= 500 and f.theta is not None:
                chk.append((i, v[-1], f.exact_ratio(y[:i], np.ones(i))))
            f.step(x)
        v=np.array(v); n=len(v)
        cb3 = sum(1 for c in chk if c[1]=="id" and c[2] is not None and c[2]>3)
        ex_ok = sum(1 for c in chk if c[2] is not None and c[2]<=1)
        print(f"{famn} on {name:11s} s{seed} {label:24s} nc {(v=='nc').mean():.3f} su {(v=='su').mean():.3f} id {(v=='id').mean():.3f} | exact<=1 {ex_ok}/{len(chk)} id&exact>3x {cb3}", flush=True)
