"""Signed gaps to statsmodels by coefficient, in its standard errors, the wheels' 20 seeds:
mean, and root mean square, before (quadratic) and after (pooled). A mean far from 0 beside its
spread is a bias; the root mean square is the size."""
import sys, pickle
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
import numpy as np
B = pickle.load(open(f"{HERE}/e1_batch.pkl", "rb"))
R = {w: pickle.load(open(f"{HERE}/e1_{w}.pkl", "rb")) for w in ("before", "after")}
names = sorted({k[0] for k in B})
for name in names:
    for which in ("before", "after"):
        z = np.array([(R[which][(name, s)]["coef"] - B[(name, s)][0]) / B[(name, s)][1] for s in range(20)])
        k = z.shape[1]
        if k > 4:
            print(f"{name:22s} {which:6s} intercept mean {z[:,0].mean():+.3f} (sd {z[:,0].std(ddof=1):.3f}) rms {np.sqrt((z[:,0]**2).mean()):.3f} | slopes rms {np.sqrt((z[:,1:]**2).mean()):.3f} mean {z[:,1:].mean():+.4f}")
        else:
            print(f"{name:22s} {which:6s} mean " + " ".join(f"{v:+.3f}" for v in z.mean(0)) + " | sd " + " ".join(f"{v:.3f}" for v in z.std(0, ddof=1)) + " | rms " + " ".join(f"{v:.3f}" for v in np.sqrt((z**2).mean(0))))
