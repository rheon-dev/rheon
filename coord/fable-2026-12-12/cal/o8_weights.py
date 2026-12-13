import sys
import numpy as np
from calib import load, score
from final import calibrate
from o4_table import calz, ece  # noqa
for wr in sys.argv[1].split(","):
    for base in sys.argv[2].split(","):
        d = load("e1w", wr, base); y, w = d["y"], d["w"]
        raw, cf, ac = score(d["emitted"], y, w)
        print(f"e1w {wr} {base}: uncalibrated {raw.mean():.4f} conf-acc={np.mean(cf-ac):+.4f}")
        for rule in ["w", "wmax", "kish", "kish_uncapped"]:
            q, mb, mg = calibrate(d["emitted"], y, w, weight_rule=rule)
            per, cf, ac = score(q, y, w); zs, _ = calz(q, y, w); dd = per - raw
            early, _, _ = score(q[:, :500], y[:, :500], w[:, :500], start=0)
            print(f"   exponent {rule:14s} ll={per.mean():.4f} vs uncal {dd.mean():+.4f} ({dd.std(ddof=1)/np.sqrt(len(dd)):.4f}) first 500: {early.mean():.4f} conf-acc={np.mean(cf-ac):+.4f} ece={ece(q, y):.4f} z>3: {(np.abs(zs)>3).sum()}/50")
