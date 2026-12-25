"""At lambda_value >= 0.05 the fix changes nothing. What does a softmax leaf of two mixed classes do there,
every tree stepping at once (root-only, population map)? Final swing of the margin between the two classes."""
import numpy as np
from scipy.special import logsumexp
import softmax_map as sm
def final(pi, z0, lam, keep, n=600):
    z = np.array(z0, float); pi = np.array(pi, float); ms = []
    for i in range(n):
        p = np.exp(z-logsumexp(z)); m = sm.margins(z)
        h = np.array([sm.step_h(p[k]*(1-p[k]), m[k], lam, 2.0, keep) for k in range(len(z))])
        z = z-(p-pi)/(h+lam+5e-324); ms.append(z[0]-z[1])
    t = np.array(ms[-20:]); return t.min(), t.max()
if __name__ == "__main__":
    print("margin between the two classes over the last 20 attempts (min, max); the fit is ln(share/(1-share))")
    for lam in (0.03, 0.05, 0.1, 0.11, 0.2, 0.5):
        for share in (0.5, 0.6, 0.7, 0.9):
            row = []
            for m0 in (0.0, 1.0, 2.0, 2.4, 2.6, 3.0, 4.0, 6.0, 10.0, 33.0):
                lo, hi = final([share, 1-share, 0], [m0, 0.0, -30.0], lam, 0.5)
                lo2, hi2 = final([share, 1-share, 0], [m0, 0.0, -30.0], lam, 1.0)
                tag = "ok" if hi-lo < 1e-3 else f"swings {lo:+.1f}..{hi:+.1f}"
                tag2 = "ok" if hi2-lo2 < 1e-3 else f"SWINGS {lo2:+.1f}..{hi2:+.1f}"
                row.append(f"{m0:g}: {tag} / {tag2}")
            print(f"lambda {lam} share {share} (fit {np.log(share/(1-share)):+.2f}) | start margin: as coded / joint condition\n    " + "; ".join(row))
