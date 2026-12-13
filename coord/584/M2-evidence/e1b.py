# E1b: three regimes, one extreme row. The state that takes it is lost either way; what happens to the other two?
import sys; sys.path.insert(0, sys.argv[1])
import numpy as np
from stab import run
def stream(seed, n=4000, at=2000, big=300.0):
    rng = np.random.default_rng(seed)
    st = np.zeros(n, int)
    for i in range(1, n):
        st[i] = rng.integers(3) if rng.random() < 0.02 else st[i - 1]
    c = np.array([[-1.5, -1.5], [1.5, 1.5], [1.5, -1.5]])
    x = c[st] + rng.standard_normal((n, 2))
    x[at] = [big, big]
    return x, st
def acc(state, st, lo, hi):
    # best one-to-one relabelling over the rows lo..hi
    from itertools import permutations
    return max(np.mean(np.array(p)[state[lo:hi]] == st[lo:hi]) for p in permutations(range(3)))
for h in (100.0, 400.0):
    for big in (30.0, 300.0):
        res = {"as coded": [], "e capped at 25 psi": []}
        pre = []
        for seed in range(12):
            x, st = stream(seed, big=big)
            a, *_ = run(x, 3, h); b, *_ = run(x, 3, h, e_cap=25.0)
            res["as coded"].append(acc(a, st, 2001, 2001 + int(3 * h)))
            res["e capped at 25 psi"].append(acc(b, st, 2001, 2001 + int(3 * h)))
            pre.append(acc(a, st, 1000, 2000))
        print(f"h={h} row at {big}: before the row {np.mean(pre):.3f}; 3 half-lives after: "
              + ", ".join(f"{k} {np.mean(v):.3f} (worst {np.min(v):.3f})" for k, v in res.items()))
