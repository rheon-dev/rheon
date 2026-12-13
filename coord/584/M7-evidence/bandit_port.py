import math, numpy as np
np.seterr(all="ignore")
class Arm:
    def __init__(s, k, ridge):
        s.k = k; s.R = np.eye(k) * math.sqrt(ridge); s.u = np.zeros(k); s.beta = np.zeros(k)
    def scale(s, root):
        s.R *= root; s.u *= root
        if not s.R.any(): s.beta[:] = 0.0
    def fold(s, z, ry):
        z = z.copy(); k = s.k
        for i in range(k):
            b = z[i]
            if b == 0.0: continue
            a = s.R[i, i]; rho = math.hypot(a, b)
            if rho == 0.0: continue
            c = a / rho; sn = b / rho
            s.R[i, i] = rho; z[i] = 0.0
            for j in range(i + 1, k):
                aa, bb = s.R[i, j], z[j]
                s.R[i, j] = c * aa + sn * bb; z[j] = c * bb - sn * aa
            ui = s.u[i]; s.u[i] = c * ui + sn * ry; ry = c * ry - sn * ui
    def solve_beta(s):
        k = s.k
        for i in reversed(range(k)):
            acc = s.u[i] - s.R[i, i + 1:] @ s.beta[i + 1:]
            d = s.R[i, i]
            v = acc / d if d > 0 else 0.0
            s.beta[i] = v if (d > 0 and math.isfinite(v)) else 0.0
    def fwd(s, z):
        k = s.k; w = np.zeros(k)
        for i in range(k):
            acc = z[i] - s.R[:i, i] @ w[:i]
            d = s.R[i, i]
            v = acc / d if d > 0 else 0.0
            w[i] = v if (d > 0 and math.isfinite(v)) else 0.0
        return w
    def width(s, z):
        w = s.fwd(z); sc = np.max(np.abs(w))
        if sc == 0.0 or not math.isfinite(sc): return sc
        return sc * math.sqrt(np.sum((w / sc) ** 2))

def linucb(arms, z, alpha):
    out = []
    for a in arms:
        s = a.beta @ z + (alpha * a.width(z) if alpha > 0 else 0.0)
        if not math.isfinite(s): return None
        out.append(s)
    return out

# Scenario: 2 arms, half-life 25 rows; arm b logged for 200 rows then never again.
h = 25.0; lam = 0.5 ** (1 / h); root = math.sqrt(lam)
rng = np.random.default_rng(0)
for alpha in (1.0, 2.0):
    arms = [Arm(2, 1.0), Arm(2, 1.0)]
    events = {}
    prev = None
    for t in range(60000):
        x = rng.standard_normal(); z = np.array([1.0, x])
        sc = linucb(arms, z, alpha)
        state = ("NaN-row" if sc is None else ("b" if sc[1] > sc[0] else "a"), None if sc is None else float(f"{sc[1]:.3g}"))
        key = state[0] + ("" if sc is None else (":huge" if abs(sc[1]) > 1e6 else ":bonus0" if arms[1].width(z) == 0 else ""))
        if key != prev:
            events[t] = (key, state[1], float(arms[1].R[0, 0])); prev = key
        for a in arms: a.scale(root)
        arm = (t % 2) if t < 200 else 0
        r = (1.0 if arm == 0 else 0.5) + 0.1 * rng.standard_normal()
        arms[arm].fold(z, r); arms[arm].solve_beta()
    print("alpha", alpha)
    for t, e in list(events.items())[:14]: print("  row", t, e)
