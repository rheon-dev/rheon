from scipy import stats
from jsu import *
N=30000
def runfit(y, check=250, **kw):
    f = JsuFit(**kw); v=[]; chk=[]
    for i, x in enumerate(y):
        v.append(f.verdict())
        if i % check == 0 and i >= 500 and f.theta is not None:
            ex = f.exact_ratio(y[:i], np.ones(i)); gr = f.guard_ratio()
            chk.append((i, v[-1], gr, ex, f.tr.w / f.mom.w, math.exp(f.theta[3]), f.mom.lm()))
        f.step(x)
    return np.array(v), chk, f
for name, dist in [("norm", stats.norm()), ("jsu(0.5,1.5)", stats.johnsonsu(a=0.5, b=1.5, loc=1.0, scale=2.0)), ("jsu(0,4)", stats.johnsonsu(a=0.0, b=4.0)), ("jsu(-1,1)", stats.johnsonsu(a=-1.0, b=1.0))]:
  for seed in range(4):
    y = dist.rvs(N, random_state=np.random.default_rng(100+seed))
    for label, kw in [("moved", {"moved": True}), ("moved+temper", {"moved": True, "temper": True})]:
        v, chk, f = runfit(y, **kw)
        nc = (v[2000:]=="nc").mean(); nc_all=(v=="nc").mean()
        ex = np.array([c[3] for c in chk if c[3] is not None]); 
        conv_beyond3 = sum(1 for c in chk if c[1]!="nc" and c[3] is not None and c[3]>3)
        conv_beyond1 = sum(1 for c in chk if c[1]!="nc" and c[3] is not None and c[3]>1)
        withheld_under1 = sum(1 for c in chk if c[1]=="nc" and c[3] is not None and c[3]<=1)
        last = chk[-1]
        fs=np.array(f.fs)
        print(f"{name:13s} s{seed} {label:13s} nc all {nc_all:.3f} nc(2000+) {nc:.3f} exact<=1: {(ex<=1).sum()}/{len(chk)} conv>3x: {conv_beyond3} conv>1x: {conv_beyond1} withheld@<=1x: {withheld_under1} reanch {f.tr.reanchors} last guard {last[2]:.3g} exact {last[3]:.3g} delta {last[5]:.2f} tempered rows {(fs<1).mean():.3f}")
