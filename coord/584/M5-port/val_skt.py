from scipy import stats
from skt import *
import time
for name, y in [("hansen(5,0.4)", 1+2*hansen_rvs(3000, 5, 0.4, np.random.default_rng(100))), ("norm", np.random.default_rng(100).standard_normal(3000)), ("hansen(5,0.98)", hansen_rvs(3000, 5, 0.98, np.random.default_rng(101)))]:
    out = run("skewt", y)
    r = out["withheld_reason_y"].cast(pl.String).to_list()
    f = SkewTFit(); mine=[]; t0=time.time(); th=[]
    for v in y:
        mine.append(f.verdict()); th.append(None if f.theta is None else f.theta.copy())
        f.step(v)
    mp = {"nc":"not_converged","su":"shape_unidentified","id":None}
    agree = sum((mp[a]==b) or (b in ("no_weight","degenerate_variance","infinite") and a in ("nc","id")) for a,b in zip(mine,r))
    errs=[]
    for i in range(len(y)):
        if r[i] in (None, "shape_unidentified", "infinite"):
            t = th[i]; errs.append(max(abs(out["loc_y"][i]-t[0]), abs(out["scale_y"][i]/math.exp(ln_sd(t))-1)))
    print(name, "port time %.1f" % (time.time()-t0), "verdict agreement", agree, "of", len(y), "max loc/scale err", max(errs) if errs else None, "n", len(errs), "mean", y.mean(), "sd", y.std())
