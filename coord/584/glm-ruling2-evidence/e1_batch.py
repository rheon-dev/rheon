"""statsmodels' fit of every case and seed (slot 3's test file's guarded oracle), saved once for both builds."""
import sys, pickle
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np
import test_second_opinion_glm_canonical as t
res = {}
for name in sorted(t.CASES):
    for seed in range(20):
        p, X, y, w, hl = t.CASES[name](seed)
        b, se = t.batch(p, X, y, t.weights_of(len(y), w, hl))
        res[(name, seed)] = (b, se)
    print(name, "done", file=sys.stderr)
pickle.dump(res, open(f"{HERE}/e1_batch.pkl", "wb"))
