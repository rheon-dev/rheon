import math, numpy as np
from gen import *
from t7b import fallback
rng = np.random.default_rng(99); n_ = 0; worst = 0.0; none = 0
while n_ < 300:
    s, x, m, u, tag = garch_problem(rng)
    if s.n > 5 or s.holds(x, 1e-15) or not is_pd(m, s.n): continue
    y = s.project_exact(x, m, "new")
    if y is None: none += 1; continue
    n_ += 1
    fb = fallback(s, x, m)
    d = [a - b for a, b in zip(y, fb[1])]; n = s.n
    e = math.sqrt(max(0.0, sum(d[i] * m[i * n + j] * d[j] for i in range(n) for j in range(n))))
    worst = max(worst, e)
print("300 generic problems: the first set that passes against the least objective of all that pass the slack check: worst difference %.2e se; none %d" % (worst, none))
