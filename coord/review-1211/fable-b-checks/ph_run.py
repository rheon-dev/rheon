import numpy as np, time
from ph import run
t0 = time.time()
S, T = 400, 25000   # 1e7 rows a cell
print("false flags per 100k rows (rows < 3h | rows >= 3h); S=%d T=%d" % (S, T))
for cap, delta, thr, z in [(np.inf, 0.5, 20, 0), (4, 0.5, 5, 0), (4, 0.5, 6, 0), (4, 0.5, 8, 0), (4, 0.5, 6, 2.0), (4, 0.5, 6, 3.0)]:
    for dist in ("n", "t3", "t5"):
        out = []
        for h in (20, 50, 100, 200):
            e, l = run(h, T, S, dist, cap, delta, thr, stud_z=z, seed=1)
            out.append(f"h{h}: {e:7.2f}|{l:6.2f}")
        print(f"cap {cap} delta {delta} thr {thr} z {z} {dist:3s}  " + "  ".join(out), flush=True)
print("secs", time.time() - t0)
