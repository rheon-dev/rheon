"""The other six convergence.glm ledger cases (three breaks at half-life 200, the two starts
from another regime) on the built wheel and on the replica, then with the proposed term.
Run with slot 3's python (the harness and the built module)."""
import sys
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence")
import numpy as np
import convergence as cv
import replica2 as r2

reg = cv.REGISTRY["glm"]
SEEDS = 50
LED = {"break_level": (0.00167432, 0.00115833), "break_regime": (0.0319232, 0.0254385),
       "break_slope": (0.00241687, 0.00186434), "start_200": (0.00529491, 0.00318918),
       "start_inf": (0.0345249, 0.0336872)}

def tails(g):
    g = np.sort(g); return g[-1], g[max(1, int(np.ceil(0.95 * len(g)))) - 1]

def show(name, label, g):
    w, p = tails(g); lw, lp = LED[name]
    print(f"  {label:22s} worst {w:.6g} p95 {p:.6g} | over ledger {w/lw:.3f} {p/lp:.3f}")

def XY(s):
    return s.X, s.y

# breaks: 4000 rows, a break, read 12 half-lives (2400 rows) later, half-life 200
for kind in ("level", "regime", "slope"):
    name = f"break_{kind}"; cut = 4000 + 2400
    streams = [cv.broken(reg, kind, 4000, 2400, s) for s in range(SEEDS)]
    orc = np.array([cv.oracle_at(reg, s, cut, 200.0) for s in streams])
    built = np.array([cv.fit(reg.build(200.0), s.frame, [cut])[cut] for s in streams])
    print(name)
    show(name, "wheel", np.abs(built - orc).max(axis=1))
    for mode in ("built", "q", "rho"):
        rep, _ = r2.run([XY(s) for s in streams], [cut], 200.0, mode)
        if mode == "built":
            print(f"  replica - wheel: {np.abs(rep[:, 0] - built).max():.2e}")
        show(name, f"replica {mode}", np.abs(rep[:, 0] - orc).max(axis=1))
        print(f"      mean signed x n_eff(289): {np.round((rep[:, 0] - orc).mean(axis=0) * 289, 3)}")

# start from another regime, half-life 200: 2000 rows of the other, then 3200 of this
name = "start_200"
streams = [cv.join(reg.stream(2000, s + 7919, **reg.other), reg.stream(3200, s)) for s in range(SEEDS)]
orc = np.array([cv.oracle_at(reg, s, 5200, 200.0) for s in streams])
built = np.array([cv.from_state(reg, reg.build(200.0), s.frame.slice(0, 2000), s.frame.slice(2000), [3200])[3200] for s in streams])
print(name); show(name, "wheel", np.abs(built - orc).max(axis=1))
for mode in ("built", "q", "rho"):
    rep, _ = r2.run([XY(s) for s in streams], [5200], 200.0, mode)
    if mode == "built":
        print(f"  replica - wheel: {np.abs(rep[:, 0] - built).max():.2e}")
    show(name, f"replica {mode}", np.abs(rep[:, 0] - orc).max(axis=1))

# start from another regime, no decay: 2000 rows of the other, then 32000 of this
name = "start_inf"
streams = [cv.join(reg.stream(2000, s + 7919, **reg.other), reg.stream(32000, s)) for s in range(SEEDS)]
orc = np.array([cv.oracle_at(reg, s, 34000, cv.INF) for s in streams])
built = np.array([cv.from_state(reg, reg.build(cv.INF), s.frame.slice(0, 2000), s.frame.slice(2000), [32000])[32000] for s in streams])
print(name); show(name, "wheel", np.abs(built - orc).max(axis=1))
for mode in ("built", "q", "rho"):
    rep, n0 = r2.run([XY(s) for s in streams], [34000], cv.INF, mode)
    if mode == "built":
        print(f"  replica - wheel: {np.abs(rep[:, 0] - built).max():.2e}  commit rows {sorted(set(n0))}")
    show(name, f"replica {mode}", np.abs(rep[:, 0] - orc).max(axis=1))
