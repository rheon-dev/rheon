import sys
sys.path.insert(0, "/private/tmp/claude-501/-Users-hgilde-dev-polars-online/1500c11d-aa39-4246-b368-45247642bebb/scratchpad/port")
import numpy as np, polars as pl
from rheon import polars as rp
pl.Config.set_tbl_cols(30); pl.Config.set_tbl_width_chars(250); pl.Config.set_tbl_rows(40)
def run(family, y, w=None, **kw):
    kw.setdefault("half_life", float("inf"))
    df = pl.DataFrame({"y": y}) if w is None else pl.DataFrame({"y": y, "w": w})
    if w is not None: kw["weight"] = "w"
    fit = rp.spec.dist_fit("d", targets=["y"], family=family, **kw)
    return rp.ModelBank([fit]).fit_predict(df).unnest("d")
