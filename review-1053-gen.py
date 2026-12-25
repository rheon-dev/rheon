import math
import numpy as np
from port import *
from exactref import Exact

def metric(rng, u, logcond):
    """Information matrix: inverse of a covariance with standard errors u and a
    correlation matrix whose eigenvalues span 10**logcond."""
    n = len(u)
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    ev = 10.0 ** (-logcond * rng.uniform(size=n)); ev[0] = 1.0; 
    if n > 1: ev[1] = 10.0 ** (-logcond)
    c = (q * ev) @ q.T
    sd = np.sqrt(np.diag(c)); c = c / np.outer(sd, sd)
    inv = np.linalg.inv(c); inv = 0.5 * (inv + inv.T)
    m = inv / np.outer(u, u)
    m = 0.5 * (m + m.T)
    return [float(v) for v in m.reshape(-1)]

def is_pd(m, n):
    return cholesky(m, n) is not None

def active_hint(s, y, tol=1e-9):
    out = []
    for i in range(s.rows()):
        size = sum(abs(a * v) for a, v in zip(s.row(i), y)) + abs(s.b[i])
        if abs(s.slack(i, y)) <= tol * max(size, 1e-300):
            out.append(i)
    return out

def garch_problem(rng):
    """(set, x, m, u, tag): one of garch's own sets, in its own units."""
    v = 10.0 ** rng.uniform(-16, 0)
    vol = rng.choice(["garch", "gjr", "figarch", "egarch", "ab"])
    q = int(rng.integers(0, 3)) if vol in ("garch", "gjr", "egarch") else 0
    shape = int(rng.integers(0, 3)) if rng.uniform() < 0.3 else 0
    floor = 10.0 ** rng.uniform(-9, -3) * v
    top = 1.0 - 1e-4
    pick = lambda *c: float(c[rng.integers(0, len(c))])
    if vol == "garch":
        a = pick(0.0, 0.05, 0.3); b = pick(0.0, top - a, 0.5 * (top - a))
        at = [pick(floor, v), a, b]; u = [0.05 * v, 0.01, 0.02]; s = set_of("garch", q, floor)
    elif vol == "ab":
        a = pick(0.0, 0.05, 0.3); b = pick(0.0, top - a, 0.5 * (top - a))
        at = [a, b]; u = [0.01, 0.02]; s = ab_set()
    elif vol == "gjr":
        a = pick(0.0, 0.05); g = pick(-a, 0.0, 0.1); b = pick(0.0, top - a - 0.5 * g, 0.4)
        at = [pick(floor, v), a, g, b]; u = [0.05 * v, 0.01, 0.015, 0.02]; s = set_of("gjr", q, floor)
    elif vol == "figarch":
        d = pick(0.0, 0.4, 1 - 1e-4); phi = pick(0.0, (1.0 - d) / 2.0, 0.1 * (1 - d)); b = pick(0.0, phi + d, 0.5 * (phi + d))
        at = [pick(floor, v), phi, d, b]; u = [0.05 * v, 0.03, 0.05, 0.05]; s = figarch_set(floor)
    else:
        at = [math.log(v), pick(0.0, 1.0, 0.2), pick(-1.0, 1.0, 0.0), pick(0.0, top, 0.9)]
        u = [0.05, 0.03, 0.03, 0.02]; s = set_of("egarch", q, floor)
    size = 10.0 ** rng.uniform(0, 10)
    for _ in range(q):
        at.append(pick(0.0, 0.0, 0.1 * v / size)); u.append(0.05 * v / size)
    if shape:
        s = with_shape(s, shape)
        rngs = [(2.05, 300.0, 8.0, 1.0), (-0.99, 0.99, 0.0, 0.05)]
        for j in range(shape):
            lo, hi, mid, se = rngs[j]
            at.append(pick(lo, hi, mid)); u.append(se)
    logc = rng.uniform(0, 12)
    m = metric(rng, np.array(u), logc)
    off = 10.0 ** rng.uniform(-3, 4)
    x = [float(a + off * ui * z) for a, ui, z in zip(at, u, rng.normal(size=len(u)))]
    return s, x, m, u, f"{vol} q{q} shape{shape} v{v:.1e} cond1e{logc:.1f} off{off:.1e}"

def judge(s, x, m, y, hint_extra=()):
    """(e_M in se, D in se, violation) of the doubles y against the exact minimizer."""
    ex = Exact(s.a, s.b, s.n, m, x)
    hints = [active_hint(s, y)] if y is not None else []
    hints += list(hint_extra)
    got = ex.minimizer(hints)
    if got is None:
        return None
    ystar, lam, S = got
    D = math.sqrt(float(ex.dist2(x, ystar)))
    if y is None:
        return None, D, None, ystar, lam, S
    e = math.sqrt(float(ex.dist2(y, ystar)))
    return e, D, ex.worst_violation(y), ystar, lam, S
