import numpy as np, polars as pl
from rheon import polars as rp
rng = np.random.default_rng(17)
level = np.linspace(1000.0, -1000.0, 4000)
x = rng.normal(size=(4000, 2))
y = level + 2.0 * x[:, 0] - x[:, 1] + 0.3 * rng.normal(size=4000)
df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "level": level, "y": y})
spec = rp.spec.pa("m", targets=["y"], features=["x0", "x1"], half_life=200.0, min_weight=10.0, coef_every=1)
out = df.lazy().rheon.fit_predict([spec]).collect()
c = out["m"].struct.field("coef")
print(c[50], c[400])
b0 = np.array([v[-1] if v is not None else np.nan for v in c.to_list()])
b0a = np.array([v[0] if v is not None else np.nan for v in c.to_list()])
print("first elt row50 %.2f row400 %.2f; last elt row50 %.2f row400 %.2f" % (b0a[50], b0a[400], b0[50], b0[400]))
for arr,name in ((b0a,"first"),(b0,"last")):
    d = arr - level
    sc = np.flatnonzero((np.sign(d[:-1]) != np.sign(d[1:])) & ~np.isnan(d[:-1]) & ~np.isnan(d[1:]))
    print(name, "crossings", sc[:4], "first |d|<1", np.flatnonzero(np.abs(d) < 1)[:1])
