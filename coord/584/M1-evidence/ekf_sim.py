# A re-implementation of kalman/nonlinear.rs's EKF step for an intercept-only state
# (k = 1, standardize irrelevant), as coded at 3d174eac1: P starts at p0, b at 0 (1 for inverse),
# process noise q*D^2 added on an observing row, mean clipped to +-30 for log.
import numpy as np, math
CLIP = 30.0
def mean(link, eta):
    if link == "log":
        e = min(max(eta, -CLIP), CLIP); return math.exp(e)
    if link == "inverse":
        return 1.0/eta if eta > 0 else None
def deriv(link, mu):
    return mu if link == "log" else -(mu*mu)
def var(fam, mu):
    return mu if fam == "poisson" else mu*mu
def run(fam, link, ys, p0=1.0, q=1e-4, phi=1.0):
    b = 1.0 if link == "inverse" else 0.0
    P = p0; preds = []; dead_from = None
    for n, y in enumerate(ys):
        mu = mean(link, b)
        if mu is None:            # y_ok is None: row learns nothing, pred NaN
            preds.append(float("nan"))
            if dead_from is None: dead_from = n
            continue
        preds.append(mu if n > 0 else float("nan"))
        if n > 0: P += q          # gap 1
        m = deriv(link, mu); R = phi*var(fam, mu)
        s = m*m*P + R; K = m*P/s
        b += K*(y - mu); P -= s*K*K
    return np.array(preds), dead_from, b

rng = np.random.default_rng(0)
# (a) gamma, inverse link, true mean 5, shape 2 (dispersion 0.5)
dead = 0
for seed in range(1000):
    r = np.random.default_rng(seed)
    ys = r.gamma(2.0, 5.0/2.0, size=200)
    _, d, b = run("gamma", "inverse", ys, phi=0.5)
    dead += d is not None
print("gamma/inverse mean 5: streams dead (eta<=0, never learns again):", dead, "of 1000")
for mu_true in (1.0, 2.0, 5.0, 50.0):
    dead = 0
    for seed in range(1000):
        r = np.random.default_rng(seed)
        ys = r.gamma(2.0, mu_true/2.0, size=200)
        _, d, b = run("gamma", "inverse", ys, phi=0.5)
        dead += d is not None
    print(f"  true mean {mu_true}: dead {dead}/1000")
# (b) poisson log
for mu_true in (5.0, 50.0, 1000.0):
    for q in (0.0, 1e-4):
        r = np.random.default_rng(1)
        ys = r.poisson(mu_true, size=20000).astype(float)
        p, _, b = run("poisson", "log", ys, q=q)
        ok = np.where((p[1:] < 2*mu_true) & (p[1:] > mu_true/2))[0]
        first_ok = ok[0]+1 if len(ok) else None
        print(f"poisson mean {mu_true}, q={q}: pred row1={p[1]:.3g}, max pred={np.nanmax(p):.3g}, first row within 2x: {first_ok}, pred@100={p[100]:.4g}, @1000={p[1000]:.4g}, @19999={p[19999]:.4g}")
# (c) gamma log mean 100
for q in (0.0, 1e-4):
    r = np.random.default_rng(2)
    ys = r.gamma(2.0, 50.0, size=20000)
    p, _, b = run("gamma", "log", ys, q=q, phi=0.5)
    ok = np.where((p[1:] < 200) & (p[1:] > 50))[0]
    print(f"gamma/log mean 100, q={q}: pred row1={p[1]:.3g}, max={np.nanmax(p):.3g}, first within 2x: {ok[0]+1 if len(ok) else None}, @1000={p[1000]:.4g}")
