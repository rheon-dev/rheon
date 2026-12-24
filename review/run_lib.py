"""Run holt from whichever rheon is first on PYTHONPATH.
usage: run_lib.py in.npz out.npz '<json kwargs>'
in.npz: t (n,), y (n,k), optional w (n,)
out: pred (n,k), plus fc_<i> for forecast spans when asked."""
import json, sys
import numpy as np, polars as pl
import rheon
from rheon import polars as rp
d = np.load(sys.argv[1])
kw = json.loads(sys.argv[3])
y = d["y"]; n, k = y.shape
names = [f"y{j}" for j in range(k)]
cols = {"t": d["t"], **{nm: y[:, j] for j, nm in enumerate(names)}}
if "w" in d.files:
    cols["w"] = d["w"]; kw["weight"] = "w"
if kw.pop("_noclock", False):
    cols.pop("t")
else:
    kw.setdefault("clock", "t")
    kw.setdefault("gap_cap", 1e12)
df = pl.DataFrame(cols)
for c, v in list(cols.items()):
    pass
spec = rp.spec.holt("m", targets=names, **kw)
out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
res = {"pred": out.select(f"pred_{nm}" for nm in names).to_numpy()}
res["cols"] = np.array(out.columns)
for c in out.columns:
    if c.startswith("forecast") or c.startswith("coef") or c.startswith("weight_sum") or c.startswith("sigma") or c.startswith("resid"):
        try:
            res[c] = out[c].to_numpy()
        except Exception as e:
            pass
np.savez(sys.argv[2], **res)
