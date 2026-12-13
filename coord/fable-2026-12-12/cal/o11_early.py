"""Early rows: what the calibrator's prior costs or buys before the posterior has concentrated."""
import sys
import numpy as np
from final import calibrate
from o9_pairs import load2

def ll(q, y):
    p = np.take_along_axis(q, y[..., None], -1)[..., 0]
    return -np.log(np.clip(np.nan_to_num(p, nan=1.0 / q.shape[-1]), 1e-15, 1.0))

wins = [(0, 10), (10, 30), (30, 100), (100, 300), (300, 1000), (1000, 2000)]
for st in sys.argv[1].split(","):
    for wr in sys.argv[2].split(","):
        d = load2(st, wr); y, w = d["y"], d["w"]
        raw = d["emitted"]; q, mb, mg = calibrate(raw, y, w)
        a, b = ll(raw, y), ll(q, y)
        unread = ~np.isfinite(raw).all(-1)
        s = f"{st:8s} {wr:11s}"
        for lo, hi in wins:
            dd = (b[:, lo:hi] - a[:, lo:hi]).mean(1)
            s += f"  [{lo},{hi}) {a[:, lo:hi].mean():.3f}->{b[:, lo:hi].mean():.3f} ({dd.mean():+.4f}, se {dd.std(ddof=1)/np.sqrt(len(dd)):.4f})"
        print(s + f"  rows the pool does not read: {unread.mean()*y.shape[1]:.1f}/seed; exact zero on the true class: raw {np.mean(np.take_along_axis(np.nan_to_num(raw, nan=1.0), y[..., None], -1) == 0)*y.shape[1]:.2f}/seed")
