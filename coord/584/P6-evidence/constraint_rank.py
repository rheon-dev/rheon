import sys; sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
from rt import *
import numpy as np
rng = np.random.default_rng(1)
df = pl.DataFrame({"x0": rng.normal(size=60), "x1": rng.normal(size=60), "x2": rng.normal(size=60), "y": rng.normal(size=60)})
base = dict(targets=["y"], features=["x0", "x1", "x2"], half_life=50.0)
b = rp.ModelBank([rp.spec.ewridge("m", **base)]); b.fit(df); g = b.gram("m")[0]
def acc(fn):
    try: fn(); return "accepted"
    except Exception as ex: return f"refused ({type(ex).__name__}: {str(ex)[:70]})"
for eps in (1e-17, 1e-16, 3e-16, 1e-15, 1e-14, 1e-12, 1e-9):
    R = [[1.0, 1.0, 0.0], [1.0, 1.0, eps]]; r = [1.0, 1.0]
    print(f"eps {eps:.0e}: spec {acc(lambda: rp.spec.ewridge('m', **base, constraints=(R, r)))} | gram.solve {acc(lambda: rheon.gram.solve(g, constraints=(R, r)))}")
for scale in (1e-200, 1e200):
    R = [[scale, scale, 0.0], [0.0, 1.0, 1.0]]; r = [scale, 1.0]
    print(f"row scale {scale:.0e}: spec {acc(lambda: rp.spec.ewridge('m', **base, constraints=(R, r)))} | gram.solve {acc(lambda: rheon.gram.solve(g, constraints=(R, r)))}")
for bad, label in [(([[1.0, float('nan'), 0.0]], [1.0]), "nan"), (([[1.0, 1.0, 0.0]], [float('inf')]), "inf rhs"), (([1.0, 1.0, 0.0], [1.0]), "1-d R"), (([[1.0, 1.0, 0.0]], 1.0), "scalar r"), (("ab", [1.0]), "text R"), (([[True, False, False]], [1.0]), "bool R")]:
    print(f"{label}: spec {acc(lambda: rp.spec.ewridge('m', **base, constraints=bad))} | gram.solve {acc(lambda: rheon.gram.solve(g, constraints=bad))}")
