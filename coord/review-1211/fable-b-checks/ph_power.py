import numpy as np
from ph import run
S = 400
print("share of breaks caught within 5h rows of a break at row 10h (median delay)")
for cap, delta, thr in [(np.inf, 0.5, 20), (4, 0.5, 8), (4, 0.5, 6), (3, 0.5, 8), (4, 0.25, 12)]:
    for h in (50, 100, 200):
        cells = []
        for nm, sc, sh in (("sd x2", 2.0, 0.0), ("sd x3", 3.0, 0.0), ("mean +2sd", 1.0, 2.0)):
            c, d = run(h, 15 * h, S, "n", cap, delta, thr, brk=(10 * h, sc, sh), seed=3)
            cells.append(f"{nm} {c:.2f} ({d:.0f})")
        print(f"cap {cap} delta {delta} thr {thr} h{h}: " + "  ".join(cells), flush=True)
