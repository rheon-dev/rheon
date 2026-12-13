"""The replica held to the wheels: final coefficients and every prediction, Gamma cases of the grid.
pooled against slot 3's wheel (after), quadratic against integration's (before)."""
import sys, pickle
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
R = {w: pickle.load(open(f"{HERE}/e1_{w}.pkl", "rb")) for w in ("before", "after")}
cases = ["base", "first_y_huge", "outlier_at_row_30", "outlier_at_row_1500", "rare_category_near_0", "heavy_noise", "eta_to_the_edge", "weights_with_zeros", "half_life_300"]
for name in cases:
    for which, pull in (("after", "pooled"), ("before", "quadratic")):
        worst_c = worst_p = 0.0; nan_mismatch = 0
        for seed in range(20):
            p, X, y, w, hl = t.CASES[name](seed)
            lam = 0.5 ** (1 / hl) if np.isfinite(hl) else 1.0
            m, pred = replica.run(X, y, w, pull=pull, lam=lam)
            r = R[which][(name, seed)]
            worst_c = max(worst_c, float(np.max(np.abs(m.beta - r["coef"]) / (1e-300 + np.abs(r["coef"])))))
            both = np.isfinite(pred) & np.isfinite(r["pred"])
            nan_mismatch += int((np.isfinite(pred) != np.isfinite(r["pred"])).sum())
            worst_p = max(worst_p, float(np.max(np.abs(pred[both] / r["pred"][both] - 1))))
        print(f"{name:22s} {pull:9s} vs {which:6s} wheel: worst relative coefficient gap {worst_c:.1e}, worst relative prediction gap {worst_p:.1e}, rows null in one only {nan_mismatch}")
