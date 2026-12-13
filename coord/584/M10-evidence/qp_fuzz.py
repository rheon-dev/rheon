"""Fuzz the qp.rs replica against scipy (SLSQP / trust-constr / lsq_linear / nnls) on small QPs."""
import sys, math
import numpy as np
from scipy.optimize import minimize, lsq_linear, nnls

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from qp_port import solve_qp, solve_ridge_qp, project_box_sum, CONVERGED, FAILED, MAXITER


def obj(h, c, x):
    return 0.5 * x @ h @ x - c @ x


def ref(h, c, lo, hi, total, x0):
    d = len(c)
    cons = [] if total is None else [{"type": "eq", "fun": lambda x: x.sum() - total, "jac": lambda x: np.ones(d)}]
    bnds = [(None if not math.isfinite(l) else l, None if not math.isfinite(u) else u) for l, u in zip(lo, hi)]
    best = None
    for start in (x0, project_box_sum(np.zeros(d), lo, hi, total)):
        r = minimize(lambda x: obj(h, c, x), start, jac=lambda x: h @ x - c, bounds=bnds, constraints=cons,
                     method="SLSQP", options={"ftol": 1e-15, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    return best.x, best.fun


def run(seed, n_trials=4000, singular=False):
    rng = np.random.default_rng(seed)
    worst = 0.0
    counts = {CONVERGED: 0, MAXITER: 0, FAILED: 0}
    bad = []
    for t in range(n_trials):
        d = int(rng.integers(1, 9))
        m = int(rng.integers(1, d + 1)) if singular else d + int(rng.integers(1, 6))
        x = rng.normal(size=(m, d)) * rng.choice([1.0, 1e-3, 1e3], size=d)
        if singular and d >= 2 and rng.random() < 0.5:
            x[:, 1] = x[:, 0]
        if rng.random() < 0.2:
            x[:, int(rng.integers(0, d))] = 0.0 if singular else x[:, 0] * 1.0
        h = x.T @ x / m
        ridge = 0.0 if singular else rng.choice([0.0, 1e-6, 1e-2])
        beta = rng.normal(size=d) / np.maximum(np.sqrt(np.diag(h)), 1e-12)
        c = h @ beta + (0 if singular else 0.0)
        kind = int(rng.integers(0, 5))
        if kind == 0:
            lo, hi, total = np.zeros(d), np.full(d, np.inf), 1.0
        elif kind == 1:
            lo, hi, total = np.zeros(d), np.full(d, np.inf), None
        elif kind == 2:
            s = np.abs(beta).mean() + 1e-12
            lo, hi, total = np.full(d, -0.4 * s), np.full(d, 0.4 * s), None
        elif kind == 3:
            lo, hi, total = np.zeros(d), np.full(d, max(1.5 / d, 0.2)), 1.0
        else:
            lo = np.where(rng.random(d) < 0.4, -np.inf, -np.abs(rng.normal(size=d)))
            hi = np.where(rng.random(d) < 0.4, np.inf, np.abs(rng.normal(size=d)))
            inside = np.clip(rng.normal(size=d), np.maximum(lo, -3), np.minimum(hi, 3))
            total = float(inside.sum()) if rng.random() < 0.6 else None
        warm = None if rng.random() < 0.5 else rng.normal(size=d) * 3
        info = {}
        sol, status, iters = solve_ridge_qp(h, c, ridge, lo, hi, total, warm, info=info)
        counts[status] += 1
        hh = h + ridge * np.eye(d)
        if status == FAILED:
            bad.append((t, "FAILED", d, kind, singular))
            continue
        xr, fr = ref(hh, c, lo, hi, total, sol)
        fo = obj(hh, c, sol)
        scale = 1.0 + abs(fr)
        feas = max(0.0, (lo - sol).max(), (sol - hi).max(), abs(sol.sum() - total) if total is not None else 0.0)
        gap = (fo - fr) / scale
        worst = max(worst, gap)
        if gap > 1e-7 or feas > 1e-9 * (1 + np.abs(sol).max()):
            bad.append((t, status, d, kind, f"gap={gap:.3e}", f"feas={feas:.3e}", f"psd={info.get('psd')}"))
    return counts, worst, bad


if __name__ == "__main__":
    for singular in (False, True):
        counts, worst, bad = run(1 + int(singular), 3000, singular)
        print("singular" if singular else "spd", counts, "worst objective gap vs SLSQP", f"{worst:.3e}", "bad:", len(bad))
        for b in bad[:15]:
            print("   ", b)
