"""pa's Notes, 'On a level that moves': the how-to's falling target, re-measured."""
import numpy as np, polars as pl
from rheon import polars as rp
rng = np.random.default_rng(17)
level = np.linspace(1000.0, -1000.0, 4000)
x = rng.normal(size=(4000, 2))
y = level + 2.0 * x[:, 0] - x[:, 1] + 0.3 * rng.normal(size=4000)
df = pl.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "level": level, "y": y})
common = dict(half_life=200.0, min_weight=10.0)
def within_from(miss):
    bad = np.flatnonzero(~(np.abs(miss) < 3.0)); return int(bad[-1]) + 1 if len(bad) else 0
def run(feats, **kw):
    spec = rp.spec.pa("m", targets=["y"], features=feats, **common, **kw)
    out = df.lazy().rheon.fit_predict([spec]).collect()
    return out
def coef_intercept(out):
    c = out["m"].struct.field("coef")
    return c
# intercept alone
for kw in [{}, {"c": 1000.0}, {"c": 1000.0, "eps": 0.0}]:
    out = run(["x0", "x1"], **kw)
    miss = (out["m"].struct.field("pred_y") - out["y"]).to_numpy().astype(float)
    print("intercept-alone", kw, "row800 %.2f row1600 %.2f within_from %d" % (miss[800], miss[1600], within_from(miss)),
          "rms800-1600 %.2f mean|lag| 800-1600 %.2f mean lag %.2f" % (np.sqrt(np.nanmean(miss[800:1600]**2)), np.nanmean(np.abs(miss[800:1600])), np.nanmean(miss[800:1600])))
    if kw == {}:
        coef = out["m"].struct.field("coef")
        print(" coef dtype", coef.dtype)
        for r in (50, 400):
            print("  coef row", r, coef[r])
        # row where the prediction meets the level (|pred-level|<3 first time after a crossing)
        pred = out["m"].struct.field("pred_y").to_numpy().astype(float)
        d = pred - level
        meet = np.flatnonzero(np.abs(d) < 3.0)
        print("  first |pred-level|<3 row", meet[:1], "sign changes", np.flatnonzero(np.diff(np.sign(np.nan_to_num(d))) != 0)[:3])
for kw in [{"c": 1000.0}]:
    out = run(["x0", "x1", "level"], **kw)
    miss = (out["m"].struct.field("pred_y") - out["y"]).to_numpy().astype(float)
    print("level-feature", kw, "row800 %.2f row1600 %.2f within_from %d" % (miss[800], miss[1600], within_from(miss)))
# sigma: the target's EW std at half-life 200 over rows 800-1600
lam = 0.5 ** (1 / 200.0)
m = 0.0; v = 0.0; W = 0.0; s = []
for i, yi in enumerate(y):
    s.append(np.sqrt(v) if W > 0 else np.nan)
    W = lam * W + 1; a = 1 / W; d = yi - m; m += a * d; v = (1 - a) * (v + a * d * d)
s = np.array(s); print("sigma 800-1600 min %.0f max %.0f" % (np.nanmin(s[800:1600]), np.nanmax(s[800:1600])))
# differenced: change noise
dy = np.diff(y); dx = np.diff(x, axis=0)
resid = dy - (2.0 * dx[:, 0] - dx[:, 1])
print("differenced change noise sd %.2f" % np.std(resid + 0.5))
