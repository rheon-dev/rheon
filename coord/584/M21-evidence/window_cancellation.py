"""Port of DdSketchModel's row-window sums (ddsketch_model.rs step_into / pop_oldest,
ddsketch.rs Store::add / Store::remove) at 3d174eac1: one target, window_rows = N.
A single row of large weight, inside INPUT_BOUND (1e100), enters and leaves the window.
After it has left, W_t, S_t, n_eff and Kish's size are compared with the exact window's."""
import math
from collections import deque

def level_identified(p, n):
    return p * (n + 1.0) >= 1.0 and (1.0 - p) * (n + 1.0) >= 1.0

def run(big, N=25, rows=200, at=60):
    ring = deque()
    w_sum = 0.0; tw = 0.0; tw2 = 0.0; tn = 0
    bucket = {}          # key -> [w, n]; every row in ONE bucket (same value) for the bucket check
    out = []
    for i in range(rows):
        w = big if i == at else 1.0
        # read (before the row)
        n_kish = (tw / tw2 * tw) if tw2 > 0.0 else 0.0
        exact = list(ring)
        ew, es = math.fsum(exact), math.fsum(x * x for x in exact)
        out.append((i, w_sum, tw, tw2, n_kish, ew, (ew * ew / es) if es else 0.0,
                    bucket.get(0, [0.0, 0])[0]))
        # add
        b = bucket.setdefault(0, [0.0, 0]); b[0] += w; b[1] += 1
        tw += w; tw2 += w * w; tn += 1; w_sum += w
        ring.append(w)
        if len(ring) > N:   # pop_oldest
            old = ring.popleft()
            b = bucket[0]; b[1] -= 1
            if b[1] == 0: del bucket[0]
            else: b[0] = max(b[0] - old, 0.0)
            tn -= 1
            if tn == 0: tw = tw2 = 0.0
            else:
                tw = max(tw - old, 0.0); tw2 = max(tw2 - old * old, 0.0)
            w_sum = 0.0 if not ring else max(w_sum - old, 0.0)
    return out

for big in (1e6, 1e8, 1e9, 1e17, 1e100):
    o = run(big)
    i, n_eff, W, S, kish, eW, ekish, bw = o[-1]
    print(f"big weight {big:g}: at the last row (the big row left 114 rows ago)")
    print(f"   n_eff={n_eff}  W_t={W}  S_t={S}  Kish n={kish}   exact W=S={eW}, Kish={ekish}  bucket weight={bw}")
    print(f"   level 0.25 identified: {level_identified(0.25, kish)} (exact: {level_identified(0.25, ekish)});"
          f" level 0.4: {level_identified(0.4, kish)}")
