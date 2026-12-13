"""P1a-13: one STL component against two and three of the same settings, ns/row.

Run with the build to time first on the path: `python stl_time.py [PKGDIR]`.
"""
import sys
import time

if len(sys.argv) > 1:
    sys.path.insert(0, sys.argv[1])
import numpy as np
import polars as pl
from rheon import polars as rp

n = 4_000
rng = np.random.default_rng(5)
t = np.arange(n, dtype=float)
x = 10 + 3 * np.sin(2 * np.pi * t / 24) + 0.01 * t + rng.normal(size=n)
df = pl.DataFrame({"t": t, "x": x})


def run(components):
    f = {c: rp.ops.stl("x", period=24, component=c) for c in components}
    best = float("inf")
    for _ in range(2):
        t0 = time.perf_counter()
        rp.stream.with_windows(df, clock="t", gap_cap=10.0, **f)
        best = min(best, time.perf_counter() - t0)
    return best / n * 1e9


print(rp.__file__)
for comps in (["trend"], ["trend", "resid"], ["trend", "resid", "seasonal"]):
    print(f"{'+'.join(comps)}: {run(comps):.0f} ns/row", flush=True)
