"""Exact small-QP solution by enumerating active sets (KKT), as the judge between the replica and SLSQP."""
import itertools, math, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from qp_port import solve_ridge_qp, project_box_sum

def exact(h, c, lo, hi, total):
    d = len(c)
    best = (math.inf, None)
    for states in itertools.product((0, 1, 2), repeat=d):
        if any((s == 1 and not math.isfinite(lo[i])) or (s == 2 and not math.isfinite(hi[i])) for i, s in enumerate(states)):
            continue
        x = np.zeros(d)
        free = [i for i, s in enumerate(states) if s == 0]
        for i, s in enumerate(states):
            if s == 1: x[i] = lo[i]
            if s == 2: x[i] = hi[i]
        nf = len(free)
        if nf:
            hff = h[np.ix_(free, free)]
            rhs = c[free] - h[np.ix_(free, [i for i in range(d) if i not in free])] @ x[[i for i in range(d) if i not in free]]
            if total is None:
                try: xf = np.linalg.solve(hff, rhs)
                except np.linalg.LinAlgError: continue
            else:
                kkt = np.block([[hff, -np.ones((nf, 1))], [np.ones((1, nf)), np.zeros((1, 1))]])
                r = np.concatenate([rhs, [total - x.sum()]])
                try: sol = np.linalg.solve(kkt, r)
                except np.linalg.LinAlgError: continue
                xf = sol[:nf]
            x[free] = xf
        elif total is not None and abs(x.sum() - total) > 1e-9 * (1 + abs(total)):
            continue
        tol = 1e-9 * (1 + np.abs(x).max())
        if np.any(x < lo - tol) or np.any(x > hi + tol):
            continue
        if total is not None and abs(x.sum() - total) > 1e-9 * (1 + abs(total)):
            continue
        f = 0.5 * x @ h @ x - c @ x
        if f < best[0]:
            best = (f, x.copy())
    return best

if __name__ == "__main__":
    rng = np.random.default_rng(1)
    for t in range(3000):
        d = int(rng.integers(1, 9)); m = d + int(rng.integers(1, 6))
        x = rng.normal(size=(m, d)) * rng.choice([1.0, 1e-3, 1e3], size=d)
        if rng.random() < 0.2:
            x[:, int(rng.integers(0, d))] = x[:, 0] * 1.0
        h = x.T @ x / m
        ridge = rng.choice([0.0, 1e-6, 1e-2])
        beta = rng.normal(size=d) / np.maximum(np.sqrt(np.diag(h)), 1e-12)
        c = h @ beta
        kind = int(rng.integers(0, 5))
        if kind == 0: lo, hi, total = np.zeros(d), np.full(d, np.inf), 1.0
        elif kind == 1: lo, hi, total = np.zeros(d), np.full(d, np.inf), None
        elif kind == 2:
            s = np.abs(beta).mean() + 1e-12
            lo, hi, total = np.full(d, -0.4 * s), np.full(d, 0.4 * s), None
        elif kind == 3: lo, hi, total = np.zeros(d), np.full(d, max(1.5 / d, 0.2)), 1.0
        else:
            lo = np.where(rng.random(d) < 0.4, -np.inf, -np.abs(rng.normal(size=d)))
            hi = np.where(rng.random(d) < 0.4, np.inf, np.abs(rng.normal(size=d)))
            inside = np.clip(rng.normal(size=d), np.maximum(lo, -3), np.minimum(hi, 3))
            total = float(inside.sum()) if rng.random() < 0.6 else None
        warm = None if rng.random() < 0.5 else rng.normal(size=d) * 3
        if t in (58, 159, 229):
            info = {}
            sol, status, iters = solve_ridge_qp(h, c, ridge, lo, hi, total, warm, info=info)
            hh = h + ridge * np.eye(d)
            fe, xe = exact(hh, c, lo, hi, total)
            print("trial", t, "d", d, "ridge", ridge, "status", status, "iters", iters, info)
            print("  diag h", np.diag(hh)); print("  lo", lo, "hi", hi, "sum", total, "warm", warm)
            print("  replica x", sol, "f", 0.5 * sol @ hh @ sol - c @ sol)
            print("  exact   x", xe, "f", fe)
