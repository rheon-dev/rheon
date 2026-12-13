"""State bytes per spec and load time of a 1,000-group bank (BANK-04)."""
import statistics, sys, time
import numpy as np
import polars as pl
from rheon import polars as rp

SPECS = {
    "ewridge+drift+conformal+diag": {"name": "a", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "emit_drift": True, "emit_autocorr": True, "conformal": 0.9, "emit_conformal_p": True, "emit_specification": True, "emit_arch_lm": True, "emit_white": True, "emit_calibration": True, "emit_breaks": True},
    "ewridge plain": {"name": "a", "model": {"type": "ewridge"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0},
    "rls plain": {"name": "a", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0},
    "rls+adwin": {"name": "a", "model": {"type": "rls"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0, "emit_drift": True, "drift_kind": "adwin"},
    "ftrl": {"name": "a", "model": {"type": "ftrl"}, "targets": ["y"], "features": ["x0", "x1"], "half_life": 40.0},
    "krls": {"name": "a", "model": {"type": "krls"}, "targets": ["y"], "features": ["x0", "x1"]},
    "bandit": {"name": "a", "model": {"type": "bandit", "arms": ["a", "b"]}, "targets": ["y", "arm"], "features": ["x0"], "half_life": 20.0},
    "hst": {"name": "a", "model": {"type": "half_space_trees"}, "targets": ["x0"], "features": ["x0", "x1"]},
}

def frame(n, groups=1, seed=1):
    r = np.random.default_rng(seed)
    x0, x1 = r.random(n), r.random(n)
    return pl.DataFrame({"g": np.arange(n) % groups, "x0": x0, "x1": x1, "y": 2 * x0 - x1 + 0.1 * r.normal(size=n), "arm": np.where(np.arange(n) % 2 == 0, "a", "b")})

out = []
for label, spec in SPECS.items():
    b = rp.ModelBank([spec])
    b.fit_predict(frame(50))
    out.append(f"bytes {label}: {len(b.save_bytes())}")
spec = dict(SPECS["ewridge+drift+conformal+diag"], group="g")
bank = rp.ModelBank([spec])
bank.fit_predict(frame(10_000, groups=1000))
data = bank.save_bytes()
times = []
for _ in range(25):
    t = time.perf_counter()
    rp.ModelBank.load_bytes(data, [spec])
    times.append(time.perf_counter() - t)
out.append(f"1000-group bank: {len(data)} bytes, load median {statistics.median(times)*1e3:.2f} ms, min {min(times)*1e3:.2f} ms")
print("\n".join(out))
