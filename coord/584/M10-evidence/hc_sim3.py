import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from hc_sim2 import sim
import numpy as np
for hm, hs in ((20.0, 20.0), (float("inf"), 20.0)):
    rs = [sim(hm, hs, n=300, start=60, reps=4000, seed=s) for s in (11, 12, 13)]
    print(hm, hs, {k: (round(float(np.mean([r[k] for r in rs])), 3), [r[k] for r in rs]) for k in rs[0]})
