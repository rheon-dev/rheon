"""Two-source calibrator: does the emitted class move, and what does accuracy do?"""
import sys
import numpy as np
from final import calibrate_multi
from o9_pairs import load2, own_pool

for st in sys.argv[1].split(","):
    for wr in sys.argv[2].split(","):
        d = load2(st, wr); y = d["y"][:, 500:]
        a = d["emitted"]; q2, _ = calibrate_multi([a, own_pool(d)], d["y"], d["w"])
        ca, c2 = np.nan_to_num(a[:, 500:]).argmax(-1), np.nan_to_num(q2[:, 500:]).argmax(-1)
        da = (c2 == y).mean(1) - (ca == y).mean(1)
        print(f"{st:8s} {wr:11s} class moved on {100*np.mean(ca != c2):.2f}% of rows; accuracy {np.mean(ca == y):.4f} -> {np.mean(c2 == y):.4f} ({da.mean():+.4f}, se {da.std(ddof=1)/np.sqrt(len(da)):.4f})")
