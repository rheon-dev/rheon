"""M20 evidence. (1) A closed-form expectation the RCF cut rule must meet: points A=(0,0), B=(1,0),
then C=(0,3): P(first cut isolates C) = 3/4 (the y span is 3 of the box's 4), so
E[CoDisp(C)] = 3/4 * 2 + 1/4 * 1 = 1.75. Checked by Monte Carlo on the repo's own longhand reference
(tests/test_random_cut_forest.py, exec'd from the reviewed commit's text).
(2) half_space_trees' default limits (0, 1) on features that are not in [0, 1], on river 0.26.1,
whose algorithm hst.rs transcribes."""
import math, sys
import numpy as np
from dataclasses import dataclass
src = open(sys.argv[1]).read().splitlines()
start = next(i for i, l in enumerate(src) if l.startswith("@dataclass") or l.startswith("class _RefLeaf"))
end = next(i for i, l in enumerate(src) if l.startswith("class TestPaperCutAndScoring"))
ns = {"math": math, "np": np, "dataclass": dataclass}
exec("from __future__ import annotations\n" + "\n".join(src[start:end]), ns)
Ref = ns["_RefPaperCutTree"]
n = 20000; tot = 0.0; rng = np.random.default_rng(1)
for t in range(n):
    tree = Ref(rng)
    tree.insert(np.array([0.0, 0.0])); tree.insert(np.array([1.0, 0.0]))
    tot += tree.codisp(tree.insert(np.array([0.0, 3.0])))
se = math.sqrt(0.75 * 0.25) / math.sqrt(n)
print(f"(1) mean CoDisp(C) over {n} reference trees = {tot / n:.4f}; closed form 1.75; MC s.e. {se:.4f}")

from river.anomaly import HalfSpaceTrees
rng = np.random.default_rng(3)
k = 4; n = 1500
x = 0.01 * rng.standard_normal((n, k))
anom = rng.choice(np.arange(300, n), 30, replace=False)
x[anom] = -0.5 + 0.01 * rng.standard_normal((30, k))        # far outliers on the low side
def run(limits):
    h = HalfSpaceTrees(n_trees=10, height=8, window_size=250, limits=limits, seed=7)
    s = np.empty(n)
    for i in range(n):
        row = {j: float(x[i, j]) for j in range(k)}
        s[i] = h.score_one(row); h.learn_one(row)
    return s
s_def = run(None)                                    # (0, 1) for every feature: the default
s_fit = run({j: (-0.6, 0.1) for j in range(k)})
mask = np.zeros(n, bool); mask[anom] = True; tail = np.arange(n) >= 300
print("(2) default limits (0,1): distinct scores after the first window:", np.unique(np.round(s_def[tail], 12)).size,
      "; mean score normal", s_def[tail & ~mask].mean(), "outliers", s_def[mask].mean())
print("    limits that cover the data: mean score normal", round(s_fit[tail & ~mask].mean(), 3), "outliers", round(s_fit[mask].mean(), 3))
