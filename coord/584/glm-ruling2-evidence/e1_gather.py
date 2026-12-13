"""Every case of the canonical grid over 20 seeds, on the build named by argv[1]:
  after  = slot 3's wheel (fix-584-B1 at 4179d40ac: the pooled-mean step, fbc5dd27a)
  before = integration-584's wheel of 08:05 (glm.rs at 562e578c5: B1d's arithmetic, the quadratic pull)
The streams and statsmodels' fit are slot 3's test file's. Saves coefficients, predictions, the batch fit."""
import sys, pickle
which = sys.argv[1]
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
if which == "before":
    sys.path.insert(0, f"{HERE}/before_pkg/python")
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np
import rheon
print("rheon from", rheon.__file__, file=sys.stderr)
import test_second_opinion_glm_canonical as t
names = sys.argv[2:] or sorted(t.CASES)
res = {}
for name in names:
    for seed in range(20):
        p, X, y, w, hl = t.CASES[name](seed)
        coef, unpredicted, nulls, pred = t.online(p, X, y, w, hl)
        res[(name, seed)] = dict(coef=coef, unpredicted=unpredicted, nulls=nulls, pred=pred)
    print(name, "done", file=sys.stderr)
pickle.dump(res, open(f"{HERE}/e1_{which}.pkl", "wb"))
