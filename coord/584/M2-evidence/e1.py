# E1: the how-to's extreme row. Does a larger prior_rows guard? What does the row do to psi and to the state that did not take it?
import sys; sys.path.insert(0, sys.argv[1])
import numpy as np
from stab import run, share
rng = np.random.default_rng(12)
n = 6000
st = np.zeros(n, int)
for i in range(1, n):
    st[i] = 1 - st[i - 1] if rng.random() < 0.005 else st[i - 1]
xy = np.array([[-0.75, -0.75], [0.75, 0.75]])[st] + rng.standard_normal((n, 2))
clean = xy.copy()
xy[2000] = [1000.0, 1000.0]
for h in (np.inf, 200.0):
    for p0 in (2.0, 20.0, 200.0):
        tr = []
        s_c, *_ = run(clean, 2, h, p0)
        s_o, mu, M, W, sh = run(xy, 2, h, p0, trace=tr)
        before = tr[2000 - 500 - 1]; after = tr[2000 - 500]; later = tr[2000 - 500 + 300]
        print(f"h={h} P0={p0}: clean {share(s_c, st, 3000, n):.2f}  with the row {share(s_o, st, 3000, n):.2f}  "
              f"psi before {before[1].round(2)} after {after[1].round(1)} 300 rows on {later[1].round(1)}")
