"""The canonical-links grid's two null cases on the built wheel: which rows are null after the
first prediction, their reason, the x and eta there, and the gap to statsmodels."""
import sys
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, polars as pl
import test_second_opinion_glm_canonical as t
from rheon import polars as rp

def run(name, seed, **extra):
    p, X, y, w, hl = t.CASES[name](seed)
    cols = {f"x{j}": X[:, j] for j in range(1, X.shape[1])}
    s = rp.spec.glm("m", targets=["y"], features=list(cols), half_life=hl, family="gamma", link="inverse", coef_every=0, **extra)
    out = rp.ModelBank([s]).fit_predict(pl.DataFrame({**cols, "y": y})).unnest("m")
    return X, y, out

for name in ("outlier_at_row_30", "rare_category_near_0"):
    counts = []
    for seed in range(20):
        X, y, out = run(name, seed)
        pred = out["pred_y"].to_numpy(); fin = np.isfinite(pred); first = int(np.argmax(fin))
        idx = np.nonzero(np.isnan(pred[first:]))[0] + first
        coef = np.array(out["coef"].to_list(), dtype=float)
        counts.append(len(idx))
        if len(idx):
            reasons = set(out[c][int(i)] for c in out.columns if "reason" in c for i in idx)
            # eta at the null rows, from the coefficients after the row before
            eta = [float(X[i] @ coef[i - 1]) for i in idx]
            print(f"{name} seed {seed}: first pred row {first}, {len(idx)} nulls at rows {idx.tolist()[:16]} reasons {reasons}")
            print(f"    eta there {np.round(eta[:16], 3).tolist()} ; x1 {np.round(X[idx[:16], 1], 2).tolist()} x2 {np.round(X[idx[:16], 2], 2).tolist()} ; y at 30: {y[30]:.1f}")
    c = np.sort(counts); print(name, "nulls sorted", c.tolist(), "worst", c[-1], "p95 (nearest rank 19 of 20)", c[18])
print([c for c in out.columns])
