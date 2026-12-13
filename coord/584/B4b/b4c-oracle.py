"""WIN-8: each build's distance from the 80-digit definition on streams with null runs."""
import math
import sys
from decimal import Decimal

if len(sys.argv) > 2:
    sys.path.insert(0, sys.argv[2])
sys.path.insert(0, sys.argv[1] + "/tests")
import numpy as np
import polars as pl
from rheon import polars as rp
from reference_windows import loop_exact


def stream(n, seed):
    rng = np.random.default_rng(seed)
    steps = rng.choice([0.25, 0.5, 1.0, 1.0, 2.0, 3.0, 6.0], n) * rng.uniform(0.9, 1.1, n)
    x = rng.normal(size=n) * 3 + 1
    x[rng.random(n) < 0.3] = np.nan
    for start in rng.integers(0, n - 40, 3):
        x[start : start + 40] = np.nan
    return np.cumsum(steps).tolist(), [None if math.isnan(v) else float(v) for v in x]


tot = {}
for seed in (1, 2):
    t, x = stream(300, seed)
    df = pl.DataFrame({"t": t, "x": x, "v": [float(i % 5) for i in range(len(t))]}, schema={"t": pl.Float64, "x": pl.Float64, "v": pl.Float64})
    scale = max(abs(v) for v in x if v is not None)
    for op in ("ewm_mean", "ewm_var", "ewm_sum", "ewm_rate"):
        for closed in ("right", "left"):
            for w in (60.0, 400.0):
                kw = {"half_life": 4.0, "window_size": w, "closed": closed}
                got = rp.stream.with_windows(df, y=getattr(rp.ops, op)("x", **kw), z=rp.ops.ewm_mean("v", **kw), clock="t", gap_cap=1e9)["y"].to_list()
                want = loop_exact(t, x, op, **kw)
                sc = scale * scale if op == "ewm_var" else scale
                errs = [float(abs(Decimal(g) - v)) / sc / 2**-52 for g, v in zip(got, want) if g is not None and v is not None]
                key = op
                a = tot.setdefault(key, [])
                a.extend(errs)
for k, v in tot.items():
    v = np.array(v)
    print(f"{k}: rows {len(v)}, error in ulps of the largest value: median {np.median(v):.3f} p99 {np.percentile(v, 99):.2f} max {v.max():.2f}")
