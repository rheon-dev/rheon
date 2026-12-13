"""Fuzz the qp.rs replica against exact active-set enumeration (objective value), SPD and singular."""
import itertools, math, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from qp_port import solve_ridge_qp, solve_qp, project_box_sum, CONVERGED, FAILED, MAXITER

def exact(h, c, lo, hi, total):
    d = len(c); best = (math.inf, None)
    for states in itertools.product((0, 1, 2), repeat=d):
        if any((s == 1 and not math.isfinite(lo[i])) or (s == 2 and not math.isfinite(hi[i])) for i, s in enumerate(states)):
            continue
        x = np.zeros(d)
        free = [i for i, s in enumerate(states) if s == 0]
        pin = [i for i, s in enumerate(states) if s != 0]
        for i, s in enumerate(states):
            if s == 1: x[i] = lo[i]
            if s == 2: x[i] = hi[i]
        nf = len(free)
        if nf:
            hff = h[np.ix_(free, free)]
            rhs = c[free] - h[np.ix_(free, pin)] @ x[pin]
            if total is None:
                kkt, r = hff, rhs
            else:
                kkt = np.block([[hff, -np.ones((nf, 1))], [np.ones((1, nf)), np.zeros((1, 1))]])
                r = np.concatenate([rhs, [total - x.sum()]])
            sol = np.linalg.lstsq(kkt, r, rcond=1e-13)[0]
            if np.abs(kkt @ sol - r).max() > 1e-8 * (1 + np.abs(r).max()):
                continue
            x[free] = sol[:nf]
        tol = 1e-9 * (1 + np.abs(x).max())
        if np.any(x < lo - tol) or np.any(x > hi + tol): continue
        if total is not None and abs(x.sum() - total) > 1e-9 * (1 + abs(total)): continue
        f = 0.5 * x @ h @ x - c @ x
        if f < best[0]: best = (f, x.copy())
    return best

def problem(rng, singular, scales):
    d = int(rng.integers(1, 7))
    m = int(rng.integers(1, d + 1)) if singular else d + int(rng.integers(1, 6))
    x = rng.normal(size=(m, d)) * (rng.choice([1.0, 1e-3, 1e3], size=d) if scales else 1.0)
    if d >= 2 and rng.random() < (0.5 if singular else 0.0): x[:, 1] = x[:, 0]
    if singular and rng.random() < 0.3: x[:, int(rng.integers(0, d))] = 0.0
    h = x.T @ x / m
    ridge = 0.0 if singular else rng.choice([0.0, 1e-6, 1e-2])
    beta = rng.normal(size=d) / np.maximum(np.sqrt(np.diag(h)), 1e-6)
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
    return h, c, ridge, lo, hi, total, warm, kind

def run(seed, n, singular, scales):
    rng = np.random.default_rng(seed)
    counts = {CONVERGED: 0, MAXITER: 0, FAILED: 0}; bad = []; worst = 0.0; psd = 0; warmdep = 0; warmdep_max = 0.0
    for t in range(n):
        h, c, ridge, lo, hi, total, warm, kind = problem(rng, singular, scales)
        d = len(c); info = {}
        sol, status, iters = solve_ridge_qp(h, c, ridge, lo, hi, total, warm, info=info)
        counts[status] += 1
        hh = h + ridge * np.eye(d)
        fe, xe = exact(hh, c, lo, hi, total)
        if status == FAILED:
            bad.append((t, "FAILED", d, kind, "exact f", fe)); continue
        psd += bool(info.get("psd"))
        fo = 0.5 * sol @ hh @ sol - c @ sol
        feas = max(0.0, (lo - sol).max(), (sol - hi).max(), abs(sol.sum() - total) if total is not None else 0.0)
        gscale = 1.0 + np.abs(c).max() * (1 + np.abs(sol).max())
        gap = (fo - fe) / gscale
        worst = max(worst, gap)
        if gap > 1e-8 or feas > 1e-9 * (1 + np.abs(sol).max()) or status != CONVERGED:
            bad.append((t, status, d, kind, f"gap={gap:.3e}", f"feas={feas:.3e}", f"psd={info.get('psd')}", iters))
        # warm-start dependence: a second solve from another start
        sol2, st2, _ = solve_ridge_qp(h, c, ridge, lo, hi, total, rng.normal(size=d) * 3)
        if st2 != FAILED:
            dd = np.abs(sol - sol2).max() / (1 + np.abs(sol).max())
            if dd > 1e-9:
                warmdep += 1; warmdep_max = max(warmdep_max, dd)
    return counts, worst, bad, psd, warmdep, warmdep_max

if __name__ == "__main__":
    for singular, scales in ((False, False), (False, True), (True, False), (True, True)):
        counts, worst, bad, psd, wd, wdm = run(11 + 2 * int(singular) + int(scales), 1500, singular, scales)
        print(f"singular={singular} scales={scales}", counts, f"worst gap {worst:.2e}", "bad", len(bad),
              "psd path", psd, f"solution differs by warm start in {wd} (max rel {wdm:.2e})")
        for b in bad[:12]: print("   ", b)
