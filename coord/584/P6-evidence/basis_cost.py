import sys, time
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
import load; load.setup()
import numpy as np, polars as pl
B = load.mod("rheon.polars._basis")
rng = np.random.default_rng(0)
d = pl.DataFrame({"x": rng.uniform(-0.1, 1.1, 100_000)})
def nodes(e):  # size of the serialized expression, a proxy for the tree's nodes
    return len(e.meta.serialize(format="json"))
for deg in (1, 3, 5, 7, 9, 10):
    ex = B.bspline("x", list(np.linspace(0, 1, 12)), degree=deg)
    t0 = time.perf_counter(); d.lazy().select(ex).collect(engine="streaming"); t1 = time.perf_counter()
    print(f"degree {deg:2d}: {len(ex)} columns, {sum(nodes(e) for e in ex)/1e6:8.2f} MB of serialized expression, {1e9*(t1-t0)/d.height:8.0f} ns a row")
# large offsets: knots at epoch seconds with a small spacing
from scipy.interpolate import BSpline
k = 1.7e9 + np.array([0.0, 0.5, 1.5, 2.0, 3.5])
x = rng.uniform(k[0], k[-1], 2000)
t = np.r_[[k[0]]*3, k, [k[-1]]*3]
ref = BSpline.design_matrix(x, t, 3).toarray()
got = pl.DataFrame({"x": x}).select(B.bspline("x", list(k), include_bias=True)).to_numpy()
print("bspline at offset 1.7e9: max abs err vs scipy", np.abs(ref-got).max())
print("partition of unity:", np.abs(got.sum(1)-1).max())
