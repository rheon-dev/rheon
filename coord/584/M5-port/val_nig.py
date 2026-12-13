from scipy import stats
from nig import *
import time
for name, dist, fam, famname in [("nig", stats.norminvgauss(a=1.5, b=0.5, loc=1.0, scale=2.0), NigFam, "nig"), ("norm", stats.norm(), NigFam, "nig"), ("norm-jsu", stats.norm(), JsuFam, "johnsonsu")]:
    y = dist.rvs(4000, random_state=np.random.default_rng(100))
    out = run(famname, y)
    r = out["withheld_reason_y"].cast(pl.String).to_list()
    f = Fit4(fam); mine=[]; t0=time.time(); th=[]
    for v in y:
        mine.append(f.verdict()); th.append(None if f.theta is None else f.theta.copy())
        f.step(v)
    print(name, "port time", time.time()-t0)
    mp = {"nc":"not_converged","su":"shape_unidentified","id":None}
    agree = sum((mp[a]==b) or (b in ("no_weight","degenerate_variance") and a=="nc") for a,b in zip(mine,r))
    print(" verdict agreement", agree, "of", len(y))
    errs=[]
    for i in range(len(y)):
        if r[i] in (None, "shape_unidentified"):
            t = th[i] if fam is JsuFam else to_scipy(th[i])
            errs.append(max(abs(out["loc_y"][i]-t[0]), abs(out["scale_y"][i]/math.exp(t[1])-1)))
    print(" max loc/scale err where reported", max(errs) if errs else None, "n", len(errs))
