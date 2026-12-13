"""Per seed: the first predicted row and every null row's index, written to a file named by argv[1];
run once under the base build (slot 4, glm at 3d174eac1) and once under the branch build (slot 3)."""
import sys, json
slot = sys.argv[1]
sys.path.insert(0, f"/Users/hgilde/dev/polars-online/.claude/slots/{slot}/tests")
import numpy as np, polars as pl
import test_second_opinion_glm_canonical as t
from rheon import polars as rp
res = {}
for name in ("outlier_at_row_30", "rare_category_near_0"):
    for seed in range(20):
        p, X, y, w, hl = t.CASES[name](seed)
        cols = {f"x{j}": X[:, j] for j in range(1, X.shape[1])}
        s = rp.spec.glm("m", targets=["y"], features=list(cols), half_life=hl, family="gamma", link="inverse")
        pred = rp.ModelBank([s]).fit_predict(pl.DataFrame({**cols, "y": y}))["m"].struct.field("pred_y").to_numpy()
        res[f"{name}:{seed}"] = np.nonzero(np.isnan(pred))[0].tolist()
json.dump(res, open(f"/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence/e11_nulls_slot{slot}.json", "w"))
