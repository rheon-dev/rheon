from scipy import stats
from tfit import *
import time
for name, dist in [("t4", stats.t(4, loc=1.0, scale=2.0)), ("norm", stats.norm()), ("cauchy", stats.t(1))]:
    y = dist.rvs(4000, random_state=np.random.default_rng(100))
    out = run("t", y)
    r = out["withheld_reason_y"].cast(pl.String).to_list()
    f = TFit(); mine=[]; t0=time.time(); th=[]
    for v in y:
        mine.append(f.verdict()); th.append(None if f.theta is None else f.theta.copy())
        f.step(v)
    mp = {"nc":"not_converged","su":"shape_unidentified","id":None}
    agree = sum((mp[a]==b) or (b in ("no_weight","degenerate_variance","infinite") and a in ("nc","id")) for a,b in zip(mine,r))
    errs=[]
    for i in range(len(y)):
        if r[i] in (None, "shape_unidentified", "infinite"):
            t = th[i]; errs.append(max(abs(out["loc_y"][i]-t[0]), abs(out["scale_y"][i]/math.exp(t[1])-1)))
    print(name, "port time %.1f" % (time.time()-t0), "verdict agreement", agree, "of", len(y), "max loc/scale err", max(errs) if errs else None, "n", len(errs))
