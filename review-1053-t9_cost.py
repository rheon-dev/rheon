"""What a call of project_exact costs, before and after: active sets solved,
LU factorizations, and multiply-adds (2/3 q^3 + 2 q^2 a factorization and
solve of order q; q^2 a residual)."""
import numpy as np, math
from gen import *
import port
rng = np.random.default_rng(4)
def flops(q): return (2.0 / 3.0) * q ** 3 + 2.0 * q * q
rows = {}
count = 0
while count < 3000:
    s, x, m, u, tag = garch_problem(rng)
    if s.holds(x, 1e-15) or not is_pd(m, s.n): continue
    form = " ".join(tag.split()[:3]); count += 1
    for kk in ("old", "new"):
        k0, l0 = port.STATS["kkt"], port.STATS["lu"]; info = {}
        y = s.project_exact(x, m, kk, info)
        r = rows.setdefault((form, s.n, s.rows()), {"old": [], "new": []})
        r[kk].append((port.STATS["kkt"] - k0, port.STATS["lu"] - l0, len(info["set"]) if info.get("set") is not None else -1))
print("form (n, r): calls | sets solved old -> new (median, max) | LU per set new | LU total old -> new (mean)")
for (form, n, r), v in sorted(rows.items()):
    o = np.array(v["old"]); w = np.array(v["new"])
    if len(o) < 20: continue
    print("  %-22s n=%2d r=%2d: %4d | sets %3d,%5d -> %3d,%5d | %.2f LU per set | LU %.0f -> %.0f (x%.1f) | active at the answer: mean %.1f" % (
        form, n, r, len(o), np.median(o[:, 0]), o[:, 0].max(), np.median(w[:, 0]), w[:, 0].max(), w[:, 1].sum() / w[:, 0].sum(), o[:, 1].mean(), w[:, 1].mean(), w[:, 1].mean() / o[:, 1].mean(), w[:, 2].mean()))
# the largest form's worst case, counted
from itertools import combinations
def sets_up_to(r, n, a, opposed_pairs):
    tot = 0
    for size in range(0, a + 1):
        for T in combinations(range(r), size):
            if any((i, j) in opposed_pairs for i in T for j in T if i < j): continue
            tot += 1
    return tot
print("largest form n=13 r=16: sets up to 3 active:", sets_up_to(16, 13, 3, {(12, 13), (14, 15)}), " order of each solve 13..16;",
      "multiply-adds per LU at q=16: %.0f" % flops(16))
