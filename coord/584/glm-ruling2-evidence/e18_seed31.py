"""rare_category_near_0 seed 31 and the grid's worst seeds, each form (replica): the gap, the commit row."""
import sys
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
from e17_veto_lnmean import lnmean_veto
for name, seed in (("rare_category_near_0", 31), ("rare_category_near_0", 16), ("rare_category_near_0", 13), ("rare_category_near_0", 168), ("eta_to_the_edge", 4), ("first_y_huge", 1), ("outlier_at_row_30", 10)):
    p, X, y, w, hl = t.CASES[name](seed); b, se = t.batch(p, X, y, np.ones(len(y)))
    tail = slice(2000, None)
    row = []
    for vn, kw in (("quadratic", dict(pull="quadratic")), ("pooled", dict(pull="pooled")), ("gated", dict(pull="determined")), ("gated + commit condition", dict(pull="determined", hooks={"commit_veto": lnmean_veto()}))):
        m, pred = replica.run(X, y, **kw)
        com = [d["n"] for r, e, d in m.log if e == "check" and d["commit"]]
        ratio = pred[tail] * (X[tail] @ b); ok = np.isfinite(ratio)
        row.append(f"{vn}: gap {float(np.abs((m.beta - b) / se).max()):.3f} drift {abs(np.log(np.median(ratio[ok]))):.3f} (commit {com[0] if com else 'none'})")
    print(f"{name} seed {seed}: " + " | ".join(row))
