import numpy as np, polars as pl
from rheon import polars as rp
rng = np.random.default_rng(17)
level = np.linspace(1000.0, -1000.0, 4000)
x = rng.normal(size=(4000, 2))
y = level + 2.0 * x[:, 0] - x[:, 1] + 0.3 * rng.normal(size=4000)
df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "level": level, "y": y})
spec = rp.spec.pa("m", targets=["y"], features=["x0", "x1"], half_life=200.0, min_weight=10.0)
out = df.lazy().rheon.fit_predict([spec]).collect()
m = out["m"]
print(m.struct.fields)
for r in (10, 50, 51, 100, 400, 401, 600, 670):
    print(r, {f: m.struct.field(f)[r] for f in m.struct.fields})
pred = m.struct.field("pred_y").to_numpy().astype(float)
# 'met the level': first row where pred within the noise of the level, i.e. |pred - level| < 1 and stays near
d = pred - level
for thr in (3.0, 1.0, 0.5):
    idx = np.flatnonzero(np.abs(d) < thr); print("first |pred-level|<", thr, idx[:1])
# intercept: pred at x=0 approx pred - coefs*x; use coef list
c = m.struct.field("coef")
print("coef at 50", c[50], "at 400", c[400])
ys = pl.Series(y)
s = ys.ewm_std(half_life=200.0, adjust=True, bias=False).to_numpy()
print("polars ewm_std rows 800-1600 min %.1f max %.1f" % (s[800:1601].min(), s[800:1601].max()))
print("ewm_std 799..1599 (before row) min %.1f max %.1f" % (s[799:1600].min(), s[799:1600].max()))
