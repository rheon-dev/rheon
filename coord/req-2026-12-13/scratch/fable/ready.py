"""Fable scratch: which gate does the row after a gap meet -- the stored weight, or the weight decayed to its clock?"""
import numpy as np, polars as pl
import rheon
from rheon import polars as rpp
class rp:
    spec = rheon.spec
    ModelBank = rpp.ModelBank
rng = np.random.default_rng(0)
n = 50
x = rng.normal(size=n); y = 2 * x + rng.normal(size=n) * 0.1
t = np.arange(n, dtype=float)
df = pl.DataFrame({"t": t, "x": x, "y": y, "g": ["a"] * n})
spec = rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=5.0, clock="t", group="g", min_weight=3.0, gap_cap=1e9)
bank = rp.ModelBank([spec])
out = bank.fit_predict(df).unnest("m")
print("last fed row: weight_sum", out["weight_sum"][-1], "withheld", out["withheld_reason"][-1])
lr = bank.last_row()
print("last_row weight_sum", lr["weight_sum"][0], lr["withheld_reason"][0])
# a probe after a gap of 20 half-lives: decayed weight would be ~7 * 2**-20, far under min_weight
gap = 100.0
probe = pl.DataFrame({"t": [t[-1] + gap, t[-1] + gap + 1], "x": [0.3, 0.1], "y": [0.6, 0.2], "g": ["a", "a"], "w": [0.0, 1.0]})
p = bank.predict(probe.drop("w")).unnest("m")
print("predict() probe after the gap:", p.select("pred_y", "weight_sum", "withheld_reason").rows())
spec_w = rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=5.0, clock="t", group="g", min_weight=3.0, weight="w", gap_cap=1e9)
b2 = rp.ModelBank([spec_w]); b2.fit_predict(df.with_columns(w=pl.lit(1.0)))
tail = pl.DataFrame({"t": [t[-1] + gap, t[-1] + gap + 1, t[-1] + gap + 2], "x": [0.3, 0.1, 0.2], "y": [0.6, 0.2, 0.4], "g": ["a"] * 3, "w": [0.0, 1.0, 1.0]})
o2 = b2.fit_predict(tail).unnest("m")
print("zero-weight probe, then two counted rows after the gap:")
print(o2.select("pred_y", "weight_sum", "withheld_reason").rows())
