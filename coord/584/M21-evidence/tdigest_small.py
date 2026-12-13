"""While fewer than 8*delta rows have arrived the digest's buffer holds every row exactly
(centroids empty), yet a read compresses a copy first (TDigest::settled, tdigest.rs:303).
Compare the model's read with (a) the read of the un-compressed rows as singleton centroids
(the same interpolation rule on what the state holds) and (b) the exact partial-mass tail mean."""
import numpy as np, math, sys
sys.path.insert(0, ".")
from tdigest_port import TD
rng = np.random.default_rng(1)
for dist in ("normal", "pareto"):
    for n in (50, 200, 500, 799):
        xs = rng.standard_normal(n) if dist == "normal" else rng.pareto(2.5, n) + 1.0
        d = TD(100.0)
        for x in xs.tolist(): d.update(x)
        assert not d.cent and len(d.buf) == n
        cs = d.settled()
        singles = sorted((x, 1.0) for x in xs.tolist())
        worst_q = worst_es = 0.0; where = None
        for p in (0.01, 0.05, 0.25, 0.75, 0.95, 0.99):
            if not (p * (n + 1) >= 1 and (1 - p) * (n + 1) >= 1): continue
            q, es = TD.read(cs, d.lo, d.hi, p), TD.tail(cs, p)
            q0, es0 = TD.read(singles, d.lo, d.hi, p), TD.tail(singles, p)
            eq = abs(q - q0) / abs(q0); ee = abs(es - es0) / abs(es0)
            if eq > worst_q: worst_q, where = eq, p
            worst_es = max(worst_es, ee)
        print(f"{dist:7s} n={n:4d}: the copy is compressed to {len(cs):3d} centroids; "
              f"q off the held rows' own read by up to {worst_q:.2%} (p={where}), es by up to {worst_es:.2%}")
