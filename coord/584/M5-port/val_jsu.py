from scipy import stats
from jsu import *
import time
for name, dist in [("jsu", stats.johnsonsu(a=0.5, b=1.5, loc=1.0, scale=2.0)), ("norm", stats.norm())]:
    y = dist.rvs(6000, random_state=np.random.default_rng(100))
    out = run("johnsonsu", y)
    r = out["withheld_reason_y"].cast(pl.String).to_list()
    f = JsuFit(); mine=[]; t0=time.time(); th=[]
    for v in y:
        mine.append(f.verdict()); th.append(None if f.theta is None else f.theta.copy())
        f.step(v)
    print(name, "port time", time.time()-t0)
    mp = {"nc":"not_converged","su":"shape_unidentified","id":None}
    agree = sum((mp[a]==b) or (b in ("no_weight","degenerate_variance") and a=="nc") for a,b in zip(mine,r))
    print(" verdict agreement", agree, "of", len(y))
    # parameter agreement where reported
    errs=[]
    for i in range(len(y)):
        if r[i] is None:
            t = th[i]
            errs.append(max(abs(out["loc_y"][i]-t[0]), abs(out["scale_y"][i]/math.exp(t[1])-1), abs(out["gamma_y"][i]-t[2]), abs(out["delta_y"][i]/math.exp(t[3])-1)))
        elif r[i]=="shape_unidentified":
            t=th[i]; errs.append(max(abs(out["loc_y"][i]-t[0]), abs(out["scale_y"][i]/math.exp(t[1])-1)))
    print(" max param err where reported", max(errs) if errs else None, "n", len(errs))
