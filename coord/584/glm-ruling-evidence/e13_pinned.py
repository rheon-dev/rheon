"""outlier_at_row_30, seed 10 (13 nulls on both builds): at each null row, eta before and after
the row's exact step, the Fisher weight 1/u^2 it enters G at, against the weight at the truth."""
import sys
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, polars as pl
import test_second_opinion_glm_canonical as t
from rheon import polars as rp
p, X, y, w, hl = t.CASES["outlier_at_row_30"](10)
s = rp.spec.glm("m", targets=["y"], features=["x1", "x2"], half_life=hl, family="gamma", link="inverse", coef_every=0)
out = rp.ModelBank([s]).fit_predict(pl.DataFrame({"x1": X[:, 1], "x2": X[:, 2], "y": y})).unnest("m")
pred = out["pred_y"].to_numpy(); coef = np.array(out["coef"].to_list(), dtype=float)
first = int(np.argmax(np.isfinite(pred)))
truth = np.array([0.5, 0.15, -0.1])
print("x at the outlier row 30:", np.round(X[30], 3), "y", round(float(y[30]), 1))
for i in np.nonzero(np.isnan(pred[first:]))[0] + first:
    eb, ea, et = X[i] @ coef[i - 1], X[i] @ coef[i], X[i] @ truth
    print(f"row {i:4d} x ({X[i,1]:+.2f}, {X[i,2]:+.2f}) eta before {eb:+.2e} after {ea:.3e} -> weight 1/u^2 = {1/ea**2:.3g}; at the truth eta {et:.3f}, weight {1/et**2:.1f}")
# the corner's eta along the stream
corner = np.array([1.0, -1.0, -1.0])
for r in (64, 200, 500, 1000, 2000, 2999):
    print(f"after row {r}: fit's eta at x = (-1, -1): {corner @ coef[r]:+.5f} (truth {corner @ truth:.2f}); coef {np.round(coef[r], 4)}")
b, se = t.batch(p, X, y, np.ones(len(y))); print("statsmodels final", np.round(b, 4), "eta at the corner", round(float(corner @ b), 4))
