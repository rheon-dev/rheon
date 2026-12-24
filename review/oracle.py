"""Exact-rational oracle and ctypes bindings for the review of the bounded solver.

Everything here is written from the definition of the problem,
    min 1/2 x'Hx - c'x,  lo <= x <= hi,  [a'x = rhs],
and shares no code with qp.rs.
"""

import ctypes as C
import itertools
import math
from fractions import Fraction as F

import numpy as np

LIB = C.CDLL(__import__("os").environ["QPHARNESS"])
P = C.POINTER(C.c_double)
LIB.qp_solve.restype = C.c_int
LIB.qp_solve.argtypes = [C.c_int, C.c_size_t, P, P, P, P, P, C.c_double, P, P, C.POINTER(C.c_size_t)]
LIB.ridge_qp.restype = C.c_int
LIB.ridge_qp.argtypes = [
    C.c_int, C.c_size_t, P, P, C.c_double, C.c_int, P, P, P, P, C.c_int, C.c_double, P, P,
    C.POINTER(C.c_size_t), C.POINTER(C.c_int),
]
LIB.con_validate.restype = C.c_int
LIB.con_validate.argtypes = [C.c_size_t, P, P, C.c_int, C.c_double]
LIB.con_project.restype = C.c_int
LIB.con_project.argtypes = [C.c_size_t, P, P, C.c_int, C.c_double, P]
LIB.qp_bench.restype = C.c_uint64
LIB.qp_bench.argtypes = [C.c_int, C.c_size_t, C.c_size_t, C.c_size_t, P, P, P, P, P, C.c_double, P, P]

NEW, OLD = 0, 1
STATUS = {0: "Converged", 1: "MaxIter", 2: "Failed", -1: "PANIC"}
EPS = 2.0**-52


def _p(v):
    if v is None:
        return None
    v = np.ascontiguousarray(v, dtype=np.float64)
    return v, v.ctypes.data_as(P)


def solve_qp(which, h, c, lo, hi, eq, x0):
    d = len(c)
    keep = [_p(np.asarray(h, float).reshape(d * d)), _p(c), _p(lo), _p(hi), _p(x0)]
    a = _p(eq[0]) if eq is not None else None
    rhs = float(eq[1]) if eq is not None else 0.0
    out = np.zeros(d)
    it = C.c_size_t(0)
    st = LIB.qp_solve(
        which, d, keep[0][1], keep[1][1], keep[2][1], keep[3][1], a[1] if a else None, rhs,
        keep[4][1], out.ctypes.data_as(P), C.byref(it),
    )
    return STATUS[st], out, it.value


def ridge_qp(which, a_mat, rhs, ridge, standardize, lo, hi, total, warm=None, raw_diag=None, prior=None):
    k = len(rhs)
    keep = [_p(np.asarray(a_mat, float).reshape(k * k)), _p(rhs), _p(lo), _p(hi)]
    rd, pr, wm = _p(raw_diag), _p(prior), _p(warm)
    out = np.zeros(k)
    it = C.c_size_t(0)
    sing = C.c_int(0)
    st = LIB.ridge_qp(
        which, k, keep[0][1], keep[1][1], float(ridge), int(standardize),
        rd[1] if rd else None, pr[1] if pr else None, keep[2][1], keep[3][1],
        int(total is not None), float(total or 0.0), wm[1] if wm else None,
        out.ctypes.data_as(P), C.byref(it), C.byref(sing),
    )
    return STATUS[st], out, it.value, bool(sing.value)


def validate(lo, hi, total):
    k = len(lo)
    l, h = _p(lo), _p(hi)
    return bool(LIB.con_validate(k, l[1], h[1], int(total is not None), float(total or 0.0)))


def project(lo, hi, total, v):
    k = len(lo)
    l, h = _p(lo), _p(hi)
    v = np.array(v, dtype=np.float64)
    LIB.con_project(k, l[1], h[1], int(total is not None), float(total or 0.0), v.ctypes.data_as(P))
    return v


# ---------------------------------------------------------------- exact side


def fr(v):
    return [F(float(t)) for t in v]


def frm(h, d):
    h = np.asarray(h, float).reshape(d, d)
    # the solver reads the lower triangle
    return [[F(float(h[max(i, j), min(i, j)])) for j in range(d)] for i in range(d)]


def near_bound(x, b):
    return math.isfinite(b) and abs(x - b) <= 8 * EPS * abs(b)


def miss(h, c, lo, hi, eq, x):
    """How far x is from optimal, in exact arithmetic.

    Returns (sum_rel, grad_t, bound): sum_rel = |a'x - rhs| / (|rhs| + sum |a_i x_i|);
    grad_t = the least t such that one mu meets every sign condition with
    g_i moved by t (|c_i| + sum_j |H_ij x_j|); bound = worst excursion from the box.
    """
    d = len(c)
    H, cc, xx = frm(h, d), fr(c), fr(x)
    bound = 0.0
    for i in range(d):
        if x[i] < lo[i]:
            bound = max(bound, lo[i] - x[i])
        if x[i] > hi[i]:
            bound = max(bound, x[i] - hi[i])
    sum_rel = 0.0
    if eq is not None:
        a, rhs = fr(eq[0]), F(float(eq[1]))
        off = sum(a[i] * xx[i] for i in range(d)) - rhs
        size = abs(rhs) + sum(abs(a[i] * xx[i]) for i in range(d))
        sum_rel = float(abs(off) / size) if size != 0 else (0.0 if off == 0 else math.inf)
    else:
        a = [F(0)] * d
    t = F(0)
    lows, ups = [], []  # mu >= q - t s ; mu <= q + t s
    for i in range(d):
        if lo[i] == hi[i]:
            continue
        g = sum(H[i][j] * xx[j] for j in range(d)) - cc[i]
        s = abs(cc[i]) + sum(abs(H[i][j] * xx[j]) for j in range(d))
        low, high = near_bound(x[i], lo[i]), near_bound(x[i], hi[i])
        if low and high:
            continue
        if a[i] == 0:
            if low:
                viol = -g
            elif high:
                viol = g
            else:
                viol = abs(g)
            if viol > 0:
                t = max(t, viol / s) if s != 0 else F(10**30)
            continue
        q, sl = g / a[i], s / abs(a[i])
        inside = not low and not high
        # lower bound: g - mu a >= 0. a > 0: mu <= q. a < 0: mu >= q.
        if inside or (low and a[i] < 0) or (high and a[i] > 0):
            lows.append((q, sl))
        if inside or (low and a[i] > 0) or (high and a[i] < 0):
            ups.append((q, sl))
    for ql, sl in lows:
        for qu, su in ups:
            if ql > qu:
                t = max(t, (ql - qu) / (sl + su)) if (sl + su) != 0 else F(10**30)
    return sum_rel, float(t), bound


def _solve_exact(M, b):
    """Gaussian elimination over the rationals. A particular solution (free
    variables at 0), or None where the system is inconsistent."""
    n, m = len(M), len(M[0]) if M else 0
    A = [row[:] + [b[i]] for i, row in enumerate(M)]
    piv = []
    r = 0
    for col in range(m):
        p = next((i for i in range(r, n) if A[i][col] != 0), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        inv = 1 / A[r][col]
        A[r] = [v * inv for v in A[r]]
        for i in range(n):
            if i != r and A[i][col] != 0:
                f = A[i][col]
                A[i] = [vi - f * vr for vi, vr in zip(A[i], A[r])]
        piv.append(col)
        r += 1
        if r == n:
            break
    for i in range(r, n):
        if A[i][m] != 0:
            return None, False
    x = [F(0)] * m
    for i, col in enumerate(piv):
        x[col] = A[i][m]
    return x, len(piv) == m


def objective(H, cc, x):
    d = len(cc)
    return sum(x[i] * H[i][j] * x[j] for i in range(d) for j in range(d)) / 2 - sum(cc[i] * x[i] for i in range(d))


def exact_optimum(h, c, lo, hi, eq, guess=None):
    """The exact optimum by enumeration of active sets (the guess's first).

    Returns (x*, f*, unique) or None where no active set gives a KKT point
    (infeasible or unbounded)."""
    d = len(c)
    H, cc = frm(h, d), fr(c)
    a = fr(eq[0]) if eq is not None else None
    rhs = F(float(eq[1])) if eq is not None else None
    L = [F(float(v)) if math.isfinite(v) else None for v in lo]
    U = [F(float(v)) if math.isfinite(v) else None for v in hi]

    def attempt(states):
        free = [i for i in range(d) if states[i] == 0]
        fixed = {i: (L[i] if states[i] < 0 else U[i]) for i in range(d) if states[i] != 0}
        nf = len(free)
        use_eq = a is not None
        M, b = [], []
        for i in free:
            row = [H[i][j] for j in free]
            if use_eq:
                row.append(-a[i])
            M.append(row)
            b.append(cc[i] - sum(H[i][j] * v for j, v in fixed.items()))
        if use_eq:
            M.append([a[j] for j in free] + [F(0)])
            b.append(rhs - sum(a[j] * v for j, v in fixed.items()))
        if not M:
            sol, uniq = [], True
        else:
            sol, uniq = _solve_exact(M, b)
            if sol is None:
                return None
        x = [F(0)] * d
        for i, v in fixed.items():
            x[i] = v
        for r, i in enumerate(free):
            x[i] = sol[r]
        mu = sol[nf] if use_eq else F(0)
        if use_eq and not free:
            # mu is free: any in the interval the bounds allow
            if sum(a[j] * x[j] for j in range(d)) != rhs:
                return None
            lo_mu, hi_mu = None, None
            for i in range(d):
                if L[i] is not None and U[i] is not None and L[i] == U[i]:
                    continue
                g = sum(H[i][j] * x[j] for j in range(d)) - cc[i]
                if a[i] == 0:
                    if (states[i] < 0 and g < 0) or (states[i] > 0 and g > 0):
                        return None
                    continue
                q = g / a[i]
                upper = (states[i] < 0) == (a[i] > 0)
                if upper:
                    hi_mu = q if hi_mu is None else min(hi_mu, q)
                else:
                    lo_mu = q if lo_mu is None else max(lo_mu, q)
            if lo_mu is not None and hi_mu is not None and lo_mu > hi_mu:
                return None
            return x, uniq
        for i in range(d):
            if L[i] is not None and x[i] < L[i]:
                return None
            if U[i] is not None and x[i] > U[i]:
                return None
        for i in range(d):
            if states[i] == 0:
                continue
            if L[i] is not None and U[i] is not None and L[i] == U[i]:
                continue
            g = sum(H[i][j] * x[j] for j in range(d)) - cc[i]
            r = g - mu * (a[i] if use_eq else 0)
            if (states[i] < 0 and r < 0) or (states[i] > 0 and r > 0):
                return None
        return x, uniq

    choices = []
    for i in range(d):
        ch = [0]
        if L[i] is not None:
            ch.append(-1)
        if U[i] is not None and not (L[i] is not None and L[i] == U[i]):
            ch.append(1)
        if L[i] is not None and U[i] is not None and L[i] == U[i]:
            ch = [-1]
        choices.append(ch)
    order = []
    if guess is not None:
        g = []
        for i in range(d):
            if near_bound(guess[i], lo[i]) and -1 in choices[i]:
                g.append(-1)
            elif near_bound(guess[i], hi[i]) and 1 in choices[i]:
                g.append(1)
            elif 0 in choices[i]:
                g.append(0)
            else:
                g.append(choices[i][0])
        order.append(tuple(g))
    best = None
    for states in itertools.chain(order, itertools.product(*choices)):
        got = attempt(states)
        if got is not None:
            x, uniq = got
            f = objective(H, cc, x)
            if best is None or f < best[1]:
                best = (x, f, uniq)
            if uniq or True:
                # any KKT point of a convex problem is a global optimum
                return best
    return best


def gap(h, c, x, opt):
    """(f(x) - f*) and the largest coordinate distance to x*, exact, as floats."""
    d = len(c)
    H, cc, xx = frm(h, d), fr(c), fr(x)
    xs, fs, _ = opt
    return float(objective(H, cc, xx) - fs), [float(xx[i] - xs[i]) for i in range(d)]


def ulps(a, b):
    """Distance in units of the last place between two doubles."""
    if a == b:
        return 0
    ia = np.float64(a).view(np.int64)
    ib = np.float64(b).view(np.int64)
    if (ia < 0) != (ib < 0):
        return abs(int(ia & 0x7FFFFFFFFFFFFFFF)) + abs(int(ib & 0x7FFFFFFFFFFFFFFF))
    return abs(int(ia) - int(ib))
