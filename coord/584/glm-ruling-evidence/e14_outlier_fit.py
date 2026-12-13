"""outlier_at_row_30 and outlier_at_row_1500, every seed: the final coefficients beside statsmodels'
and the truth (0.5, 0.15, -0.1), and the predictions over the last 1,000 rows against the targets.
argv[1]: the slot whose build runs (3 the branch, 4 the base)."""
import sys
slot = sys.argv[1]
sys.path.insert(0, f"/Users/hgilde/dev/polars-online/.claude/slots/{slot}/tests")
import numpy as np, polars as pl
import test_second_opinion_glm_canonical as t
from rheon import polars as rp
for name in ("outlier_at_row_30", "outlier_at_row_1500", "base"):
    print(name, "build of slot", slot)
    bad = 0
    for seed in range(20):
        p, X, y, w, hl = t.CASES[name](seed)
        s = rp.spec.glm("m", targets=["y"], features=["x1", "x2"], half_life=hl, family="gamma", link="inverse")
        bank = rp.ModelBank([s]); out = bank.fit_predict(pl.DataFrame({"x1": X[:, 1], "x2": X[:, 2], "y": y})).unnest("m")
        pred = out["pred_y"].to_numpy(); coef = np.array(bank.coef("m")["coef"].to_list(), dtype=float)
        b, se = t.batch(p, X, y, np.ones(len(y)))
        last = slice(2000, 3000); ok = np.isfinite(pred[last])
        ratio = np.median(pred[last][ok]) / np.median(y[last])
        bad += ratio > 2
        if name != "base" or seed < 2:
            print(f"  seed {seed:2d} coef {np.round(coef, 4)} statsmodels {np.round(b, 3)} gap {np.max(np.abs(coef - b) / se):5.2f} SE | rows 2000-2999: median prediction / median target {ratio:9.2f}")
    print(f"  seeds whose median prediction over the last 1,000 rows is more than twice the median target: {bad} of 20")
