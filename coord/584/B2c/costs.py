"""B2c per-row costs: hawkes with the noise gate (default) against it off; deco ratio against
bounded; dependence windowed ranks+MI (edges re-learned) and decayed MI; corrchange monitor."""
import time
import numpy as np
import polars as pl
from rheon import polars as rp

def bench(spec, df, reps=3):
    best = 1e9
    for _ in range(reps):
        b = rp.ModelBank([spec])
        t0 = time.perf_counter(); b.fit_predict(df); best = min(best, time.perf_counter() - t0)
    return best / df.height * 1e9

rng = np.random.default_rng(0)
n = 50_000
t = np.cumsum(rng.exponential(0.7, n))
ev = pl.DataFrame({"t": t, "a": (rng.uniform(size=n) < 0.3).astype(float), "b": (rng.uniform(size=n) < 0.2).astype(float)})
hk = dict(targets=["a", "b"], kernel_decays=[1.0, 4.0], clock="t", gap_cap=1e9, half_life=200.0)
print("hawkes gate on ", round(bench(rp.spec.hawkes("h", **hk), ev)), "ns/row")
print("hawkes gate off", round(bench(rp.spec.hawkes("h", max_error_inflation=float("inf"), **hk), ev)), "ns/row")
x = rng.standard_normal((n, 10)) + rng.standard_normal((n, 1))
dd = pl.DataFrame({f"x{i}": x[:, i] for i in range(10)})
for lv in ("ratio", "bounded"):
    print("deco", lv, round(bench(rp.spec.deco("d", features=[f"x{i}" for i in range(10)], half_life=100.0, level=lv), dd)), "ns/row")
dp = pl.DataFrame({"x": x[:20000, 0], "y": x[:20000, 1]})
s = rp.spec.dependence("d", targets=["y"], features=["x"], measures=["mi", "spearman"], window_rows=200)
print("dependence window 200 mi+spearman", round(bench(s, dp)), "ns/row")
s = rp.spec.dependence("d", targets=["y"], features=["x"], measures=["mi"], half_life=500.0)
print("dependence decayed mi", round(bench(s, dp)), "ns/row")
cc = pl.DataFrame({f"x{i}": x[:, i] for i in range(5)})
s = rp.spec.corrchange("c", features=[f"x{i}" for i in range(5)], kind="monitor", window_rows=200)
print("corrchange monitor 5 features", round(bench(s, cc)), "ns/row")
s = rp.spec.corrchange("c", features=[f"x{i}" for i in range(5)], kind="sequential", window_rows=200, monitor_rows=200)
print("corrchange sequential 5 features", round(bench(s, cc)), "ns/row")
