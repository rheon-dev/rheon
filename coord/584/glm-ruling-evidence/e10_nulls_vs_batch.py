"""At each null row of the two cases: what statsmodels' in-domain batch fit of the rows BEFORE it
gives at that row's x (eta and mean), and the online fit's eta there; the gap of the final fit
to statsmodels' in its SEs (the grid's own measure) beside the ledger's."""
import sys
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, polars as pl
import test_second_opinion_glm_canonical as t
from rheon import polars as rp

for name in ("outlier_at_row_30", "rare_category_near_0"):
    gaps, tot, batch_null, batch_far, rows_all = [], 0, 0, 0, []
    for seed in range(20):
        p, X, y, w, hl = t.CASES[name](seed)
        cols = {f"x{j}": X[:, j] for j in range(1, X.shape[1])}
        s = rp.spec.glm("m", targets=["y"], features=list(cols), half_life=hl, family="gamma", link="inverse", coef_every=0)
        out = rp.ModelBank([s]).fit_predict(pl.DataFrame({**cols, "y": y})).unnest("m")
        pred = out["pred_y"].to_numpy(); first = int(np.argmax(np.isfinite(pred)))
        idx = np.nonzero(np.isnan(pred[first:]))[0] + first
        coef = np.array(out["coef"].to_list(), dtype=float)
        b, se = t.batch(p, X, y, np.ones(len(y)))
        gaps.append(float(np.max(np.abs(coef[-1] - b) / se)))
        ymax_before = None
        for i in idx:
            bb, _ = t.batch(p, X[:i], y[:i], np.ones(i))
            eb = float(X[i] @ bb); eo = float(X[i] @ coef[i - 1])
            tot += 1
            ybig = np.sort(y[:i])[-2]  # the largest target seen but the outlier
            if eb <= 0: batch_null += 1
            elif 1 / eb > ybig: batch_far += 1
            rows_all.append((seed, int(i), eo, eb, (1 / eb if eb > 0 else np.nan), float(y[i]), ybig))
    g = np.sort(gaps)
    print(f"{name}: gap to statsmodels in SEs worst {g[-1]:.4f} p95 {g[18]:.4f} median {np.median(g):.3f}")
    print(f"  null rows {tot}: batch fit of the rows before has no mean there on {batch_null}; a mean above every target seen before but the outlier on {batch_far}")
    for r in rows_all:
        print("   seed %2d row %4d online eta %+.4f | batch eta %+.4f mean %9.1f | the row's y %7.2f | largest earlier y but the outlier %6.2f" % r)
