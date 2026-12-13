from scipy import stats
from nig import *
import sys
N=int(sys.argv[1]) if len(sys.argv)>1 else 30000
def runfit(y, fam, check=500, **kw):
    f = Fit4(fam, **kw); v=[]; chk=[]; jumps=0
    for i, x in enumerate(y):
        v.append(f.verdict())
        if i % check == 0 and i >= 500 and f.theta is not None:
            ex = f.exact_ratio(y[:i], np.ones(i)); gr = f.guard_ratio()
            chk.append((i, v[-1], gr, ex))
        th0 = None if f.theta is None else f.theta.copy()
        f.step(x)
        if th0 is not None and abs(f.theta[3]-th0[3])>0.5: jumps+=1
    return np.array(v), chk, f, jumps
cases = [("nig","norm", stats.norm(), NigFam), ("jsu","norm", stats.norm(), JsuFam),
         ("nig","nig(1.5,.5)", stats.norminvgauss(a=1.5,b=0.5), NigFam), ("nig","nig(8,1)", stats.norminvgauss(a=8,b=1), NigFam), ("jsu","jsu(0,4)", stats.johnsonsu(a=0.0,b=4.0), JsuFam), ("jsu","t8", stats.t(8), JsuFam), ("nig","t8", stats.t(8), NigFam)]
for famn, name, dist, fam in cases:
  for seed in range(4):
    y = dist.rvs(N, random_state=np.random.default_rng(100+seed))
    for label, kw in [("current", {}), ("moved", {"moved": True}), ("moved+cap", {"moved": True, "step_cap": 0.2})]:
        v, chk, f, jumps = runfit(y, fam, **kw)
        nc = (v[2000:]=="nc").mean()
        ex = np.array([c[3] if c[3] is not None else np.inf for c in chk])
        cb3 = sum(1 for c in chk if c[1]!="nc" and c[3] is not None and c[3]>3)
        cb1 = sum(1 for c in chk if c[1]!="nc" and c[3] is not None and c[3]>1)
        wu1 = sum(1 for c in chk if c[1]=="nc" and c[3] is not None and c[3]<=1)
        last = chk[-1]
        print(f"{famn} on {name:11s} s{seed} {label:9s} nc(2000+) {nc:.3f} exact<=1: {(ex<=1).sum()}/{len(chk)} conv>3x {cb3} conv>1x {cb1} withheld@<=1x {wu1} reanch {f.tr.reanchors} jumps {jumps} last guard {last[2] if last[2] is None else round(last[2],3)} exact {last[3] if last[3] is None else round(last[3],3)} tail {math.exp(f.theta[3]):.2f}", flush=True)
