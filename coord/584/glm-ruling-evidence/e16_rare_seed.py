import sys
slot = sys.argv[1]
sys.path.insert(0, f"/Users/hgilde/dev/polars-online/.claude/slots/{slot}/tests")
import numpy as np
import test_second_opinion_glm_canonical as t
for name in ("rare_category_near_0", "log_linear_truth"):
    g = [t.gap(name, s)[0] for s in range(20)]
    o = np.argsort(g)
    print(f"slot {slot} {name}: worst seed {o[-1]} {g[o[-1]]:.4f}, second {o[-2]} {g[o[-2]]:.4f} (the nearest-rank 95th), third {o[-3]} {g[o[-3]]:.4f}; seed 16: {g[16]:.4f}")
