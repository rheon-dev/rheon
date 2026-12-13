import numpy as np
rng = np.random.default_rng(1)
def run(y, load_at, lag=1):
    r = y[0]
    W = 0.0; C = 0.0; by = 0.0; ay = 0.0; wy = 0.0; m = 0.0; v = 0.0
    matching = load_at == 0
    for t in range(len(y)):
        if t == load_at:
            matching = True; ay = 0.0; wy = 0.0
        Wn = W + 1.0; a = W / Wn; b = 1.0 / Wn
        if t >= lag:
            C = a * C + b * (y[t] - r) * (y[t - lag] - r)
            by = a * by + b * (y[t - lag] - r)
            if matching:
                ay = a * ay + b * (y[t] - r); wy = a * wy + b
        else:
            C *= a; by *= a; ay *= a; wy *= a
        m = a * m + b * y[t]
        W = Wn
    e = m - r
    var = np.mean((y - m) ** 2)
    old = (C - e * by) / var
    new = (C - e * by + e * (e * wy - ay)) / var
    exact = np.sum((y[lag:] - m) * (y[:-lag] - m)) / len(y) / var
    return old, new, exact
n = 200
for name, y in [
    ("level 1000 after first row 0", np.r_[0.0, 1000 + rng.standard_normal(n - 1)]),
    ("noise about 0", rng.standard_normal(n)),
    ("trend 0..20 + noise", np.linspace(0, 20, n) + rng.standard_normal(n)),
    ("random walk", np.cumsum(rng.standard_normal(n))),
]:
    for load_at in (0, 100):
        old, new, exact = run(y, load_at)
        print(f"{name:32s} load_at={load_at:3d} old={old:10.4f} new={new:10.4f} exact={exact:10.4f}")
