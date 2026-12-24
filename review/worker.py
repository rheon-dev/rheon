import json, sys, warnings
import numpy as np, polars as pl
from rheon import polars as rp
d = np.load(sys.argv[1]); a = json.loads(sys.argv[3]); kw = a["kw"]
y = d["y"]; n, k = y.shape
names = [f"y{j}" for j in range(k)]
cols = {"t": d["t"]}
for j, nm in enumerate(names):
    col = pl.Series(nm, y[:, j])
    if "y_null" in d.files:
        col = pl.Series(nm, [None if m else float(v) for v, m in zip(y[:, j], d["y_null"][:, j])], dtype=pl.Float64)
    cols[nm] = col
for f in d.files:
    if f.startswith("x_"): cols[f[2:]] = d[f]
if "w" in d.files:
    cols["w"] = d["w"]; kw["weight"] = "w"
if kw.pop("_noclock", False):
    cols.pop("t")
else:
    kw.setdefault("clock", "t"); kw.setdefault("gap_cap", 1e12)
df = pl.DataFrame(cols)
spec = rp.spec.holt("m", targets=names, **kw)
if a["state_in"]:
    bank = rp.ModelBank.load(a["state_in"], specs=[spec])
else:
    bank = rp.ModelBank([spec])
ch = a["chunk"]
if ch:
    out = pl.concat([bank.fit_predict(df.slice(i, ch)) for i in range(0, df.height, ch)])
else:
    out = bank.fit_predict(df)
out = out.unnest("m")
if a["state_out"]:
    bank.save(a["state_out"])
res = {"cols": np.array(out.columns)}
for c in out.columns:
    s = out[c]
    if s.dtype.is_numeric():
        res[c] = s.to_numpy().astype(float) if s.null_count() == 0 else np.array([np.nan if v is None else v for v in s.to_list()], dtype=float)
    elif c.startswith("coef"):
        try: res[c] = np.array(s.to_list(), dtype=float)
        except Exception: pass
    else:
        res[c] = np.array([str(v) for v in s.to_list()])
res["pred"] = np.stack([res[f"pred_{nm}"] for nm in names], axis=1)
np.savez(sys.argv[2], **res)
