"""A port of crates/rheon-core/src/qp.rs `solve_qp`, at e33bcb005 (mode='new') and at 23c967c16
(mode='old'), line by line in the Rust order of operations, in plain doubles (no numpy in the
arithmetic). The reviewer's, for PLAN 1070 / 1074 / 1045. Not the code under test's oracle: the
references are in exact.py."""
import math

INF = math.inf
EPS = 2.220446049250313e-16
GRAD_TOL = 4e-11
STEEP = 100.0 * GRAD_TOL
START_CURVATURE = 6.324_555_320_336_759e-6
LEAST_SLOPE = 3.054_936_363_499_605e-151
BOUND_ROUNDING = 4.0 * EPS
LEAST = 5e-324

FREE, LOWER, UPPER, FIXED = 0, 1, 2, 3
CONVERGED, MAXITER, FAILED = "Converged", "MaxIter", "Failed"


def fmax(a, b):
    """f64::max: a NaN operand is ignored."""
    if a != a:
        return b
    if b != b:
        return a
    return a if a > b else b


def fmin(a, b):
    if a != a:
        return b
    if b != b:
        return a
    return a if a < b else b


def clamp(v, lo, hi):
    assert lo <= hi, (lo, hi)
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def fin(x):
    return not (math.isinf(x) or x != x)


def div(a, b):
    """IEEE division, as Rust's: no exception at 0."""
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0.0:
            return math.nan
        neg = (math.copysign(1.0, a) < 0) != (math.copysign(1.0, b) < 0)
        return -INF if neg else INF


def sqrt(x):
    if x != x:
        return x
    if x < 0:
        return math.nan
    if x == INF:
        return INF
    return math.sqrt(x)


class Work:
    def __init__(self, mode="new"):
        self.mode = mode
        self.trace = []


def sum_rounding(d, size):
    return 4.0 * float(d + 2) * EPS * size


def sum_left(w, rhs_eq):
    left, size = rhs_eq, abs(rhs_eq)
    for a, y in zip(w.a, w.y):
        t = a * y
        left -= t
        size += abs(t)
    if w.mode == "old":
        return left, sum_rounding(len(w.a), size)
    least = 4.0 * float(len(w.a) + 2) * LEAST
    return left, sum_rounding(len(w.a), size) + least


def on_sum(w, rhs_eq):
    left, rounding = sum_left(w, rhs_eq)
    return abs(left) <= rounding


def recompute_grad(w, d):
    for i in range(d):
        acc = -w.c[i]
        ab = abs(acc)
        row = w.h[i * d:(i + 1) * d]
        for hij, yj in zip(row, w.y):
            t = hij * yj
            acc += t
            ab += abs(t)
        w.g[i] = acc
        w.g_abs[i] = ab


def multipliers(w, over, tol):
    lo, lo_at, hi, hi_at = -INF, None, INF, None
    for i in over:
        a = w.a[i]
        if a == 0.0:
            continue
        st = w.state[i]
        if st == FIXED:
            continue
        if st == FREE:
            fb, fa = True, True
        elif st == LOWER:
            fb, fa = a < 0.0, a > 0.0
        else:
            fb, fa = a > 0.0, a < 0.0
        q = div(w.g[i], a)
        slack = div(tol * w.g_abs[i], abs(a))
        if fb and q - slack > lo:
            lo, lo_at = q - slack, i
        if fa and q + slack < hi:
            hi, hi_at = q + slack, i
    return lo, lo_at, hi, hi_at


def wrong_sign(w, i, mu):
    ai = w.a[i] if i < len(w.a) else 0.0
    r = w.g[i] - mu * ai
    st = w.state[i]
    if st == LOWER:
        return -r
    if st == UPPER:
        return r
    if st == FREE:
        return abs(r)
    return 0.0


def is_stationary(w, has_eq, rhs_eq):
    own = lambda i: abs(w.g[i]) <= GRAD_TOL * w.g_abs[i]
    if not has_eq:
        return all(own(i) for i in w.free)
    lo, _, hi, _ = multipliers(w, list(w.free), GRAD_TOL)
    return lo <= hi and all(w.a[i] != 0.0 or own(i) for i in w.free) and on_sum(w, rhs_eq)


def distance(w, has_eq, rhs_eq, mu):
    worst = 0.0
    for i in w.free:
        r = wrong_sign(w, i, mu if has_eq else 0.0)
        if r > 0.0:
            worst = fmax(worst, div(r, GRAD_TOL * w.g_abs[i]))
    if has_eq:
        left, rounding = sum_left(w, rhs_eq)
        if left != 0.0:
            worst = fmax(worst, div(abs(left), rounding))
    return worst


def is_optimal(w, d, has_eq, tol):
    outside = all(wrong_sign(w, i, 0.0) <= tol * w.g_abs[i]
                  for i in range(d) if (not has_eq or w.a[i] == 0.0))
    if not (outside and has_eq):
        return outside
    lo, _, hi, _ = multipliers(w, range(d), tol)
    return lo <= hi


def take_step(w, alpha, blocker, direct_target):
    whole = direct_target and blocker is None
    moved = False
    for i in w.free:
        to = w.y_target[i] if whole else w.y[i] + alpha * w.p[i]
        if blocker is not None and blocker[0] == i and blocker[1] == LOWER:
            to = w.lo[i]
        elif blocker is not None and blocker[0] == i and blocker[1] == UPPER:
            to = w.hi[i]
        else:
            to = clamp(to, w.lo[i], w.hi[i])
        moved |= to != w.y[i]
        w.y[i] = to
        w.y_max[i] = fmax(w.y_max[i], abs(to))
    if blocker is not None:
        w.state[blocker[0]] = blocker[1]
    return moved


def close_sum(w, rhs_eq):
    left, rounding = sum_left(w, rhs_eq)
    if abs(left) <= rounding:
        return
    best = None
    for i in w.free:
        if w.state[i] == FREE and w.a[i] != 0.0:
            # max_by with total_cmp: the last of equal maxima
            if best is None or abs(w.a[i]) >= abs(w.a[best]):
                best = i
    if best is None:
        return
    i = best
    w.y[i] = clamp(w.y[i] + left / w.a[i], w.lo[i], w.hi[i])


def line_search(w, direct_target, is_ray, bland):
    if direct_target:
        noise = 0.0
    else:
        pm = 0.0
        for i in w.free:
            pm = fmax(pm, abs(w.p[i]))
        noise = 1e-14 * pm
    best_alpha = INF if is_ray else 1.0
    blocker = None
    for i in w.free:
        pi = w.p[i]
        if pi < -noise:
            bound, side = w.lo[i], LOWER
        elif pi > noise:
            bound, side = w.hi[i], UPPER
        else:
            continue
        if not fin(bound):
            continue
        if direct_target and abs(w.y_target[i] - bound) <= BOUND_ROUNDING * abs(bound):
            continue
        a = fmax(div(bound - w.y[i], pi), 0.0)
        if blocker is None:
            take = a <= best_alpha
        else:
            prev = blocker[0]
            take = (a < best_alpha - 1e-15 * best_alpha
                    or (abs(a - best_alpha) <= 1e-15 * best_alpha and bland and i < prev))
        if take:
            best_alpha = a
            blocker = (i, side)
    return best_alpha, blocker


def pick_drop(w, d, mu, tol, bland):
    best, most = None, 0.0
    for i in range(d):
        if (w.state[i] in (FREE, FIXED) or w.held[i]
                or (mu is None and i < len(w.a) and w.a[i] != 0.0)):
            continue
        wrong = wrong_sign(w, i, 0.0 if mu is None else mu)
        if wrong > tol * w.g_abs[i]:
            if bland:
                return i
            if wrong > most:
                most, best = wrong, i
    return best


def room_for_sum(w, d, rhs_eq):
    left, _ = sum_left(w, rhs_eq)
    best, most = None, 0.0
    for i in range(d):
        st = w.state[i]
        if st == LOWER:
            raises = w.a[i] > 0.0
        elif st == UPPER:
            raises = w.a[i] < 0.0
        else:
            continue
        room = (w.hi[i] - w.lo[i]) * abs(w.a[i])
        if raises == (left > 0.0) and room > most:
            most, best = room, i
    return best


def cholesky_strict(a, n):
    l = [0.0] * (n * n)
    for j in range(n):
        diag = a[j * n + j]
        s = diag
        for t in range(j):
            ljt = l[j * n + t]
            s -= ljt * ljt
        tol = 1e-13 * fmax(abs(diag), 1.0)
        if not (s > tol and fin(s)):
            return None
        ljj = math.sqrt(s)
        l[j * n + j] = ljj
        inv = 1.0 / ljj
        for i in range(j + 1, n):
            sm = a[i * n + j]
            for t in range(j):
                sm -= l[i * n + t] * l[j * n + t]
            l[i * n + j] = sm * inv
    return l


def chol_solve(l, n, b):
    x = [0.0] * n
    for i in range(n):
        s = b[i]
        for j in range(i):
            s -= l[i * n + j] * x[j]
        x[i] = s / l[i * n + i]
    for i in reversed(range(n)):
        s = x[i]
        for j in range(i + 1, n):
            s -= l[j * n + i] * x[j]
        x[i] = s / l[i * n + i]
    return x


def jacobi_eigh(a_in, n):
    a = list(a_in)
    v = [0.0] * (n * n)
    for i in range(n):
        v[i * n + i] = 1.0
    if n <= 1:
        return ([a[0]] if n == 1 else []), v
    frob = 0.0
    for x in a:
        frob = fmax(frob, abs(x))
    frob = fmax(frob, 1e-300)
    for _ in range(64):
        max_off = 0.0
        for p in range(n):
            for q in range(p + 1, n):
                max_off = fmax(max_off, abs(a[p * n + q]))
        if max_off <= 1e-15 * frob:
            break
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p * n + q]
                if abs(apq) <= 1e-16 * frob:
                    continue
                app = a[p * n + p]
                aqq = a[q * n + q]
                tau = (aqq - app) / (2.0 * apq)
                if abs(tau) > 1e150:
                    t = 0.5 / tau
                elif tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p * n + p] = app - t * apq
                a[q * n + q] = aqq + t * apq
                a[p * n + q] = 0.0
                a[q * n + p] = 0.0
                for r in range(n):
                    if r == p or r == q:
                        continue
                    arp = a[r * n + p]
                    arq = a[r * n + q]
                    np_ = c * arp - s * arq
                    nq = s * arp + c * arq
                    a[r * n + p] = np_
                    a[p * n + r] = np_
                    a[r * n + q] = nq
                    a[q * n + r] = nq
                for r in range(n):
                    vrp = v[r * n + p]
                    vrq = v[r * n + q]
                    v[r * n + p] = c * vrp - s * vrq
                    v[r * n + q] = s * vrp + c * vrq
    return [a[i * n + i] for i in range(n)], v


def apply_householder_vec(v, beta, x):
    dot = 0.0
    for vi, xi in zip(v, x):
        dot += vi * xi
    s = beta * dot
    for k in range(min(len(x), len(v))):
        x[k] -= s * v[k]


def reflection(a, norm):
    u = [x / norm for x in a]
    sigma = 1.0 if u[0] >= 0.0 else -1.0
    u[0] += sigma
    v_norm2 = 0.0
    for x in u:
        v_norm2 += x * x
    return u, 2.0 / v_norm2


def reflect_about_the_largest(w, norm):
    nf = len(w.free)
    at = 0
    for r in range(nf):
        if abs(w.a_f[r]) > abs(w.a_f[at]):
            at = r
    if at == 0:
        return
    u, beta = reflection(w.a_f, norm)
    tsum = 0.0
    for uu, g in zip(u, w.g_f):
        tsum += abs(uu * g)
    shared = sum_rounding(nf, beta * tsum)
    slack = div(w.g_abs[w.free[at]], abs(w.a_f[at]))

    def kept(r):
        size = w.g_abs[w.free[r]] + abs(w.a_f[r]) * slack
        return abs(u[r]) * shared <= GRAD_TOL * size
    if all(kept(r) for r in range(nf)):
        return
    w.trace.append("swap")
    w.free[0], w.free[at] = w.free[at], w.free[0]
    w.a_f[0], w.a_f[at] = w.a_f[at], w.a_f[0]
    w.g_f[0], w.g_f[at] = w.g_f[at], w.g_f[0]
    for c in range(nf):
        w.h_ff[c], w.h_ff[at * nf + c] = w.h_ff[at * nf + c], w.h_ff[c]
    for r in range(nf):
        w.h_ff[r * nf], w.h_ff[r * nf + at] = w.h_ff[r * nf + at], w.h_ff[r * nf]


import os
CURE = os.environ.get("QP_CURE", "")


def lowest_along(w, p, flat):
    curvature = size = slope = 0.0
    n = len(p)
    for r in range(n):
        pr, gr = p[r], w.g_f[r]
        slope -= pr * gr
        for c in range(n):
            t = pr * w.h_ff[r * n + c] * p[c]
            curvature += t
            size += abs(t)
    if CURE == "1":
        # the reviewer's trial: a curvature no larger than the rounding of p's own coordinates gives is none
        pmax = 0.0; hsum = 0.0
        for r in range(n):
            pmax = fmax(pmax, abs(p[r]))
            for c in range(n):
                hsum += abs(w.h_ff[r * n + c])
        own = sum_rounding(n, pmax)
        if not (curvature > own * own * hsum):
            return INF
    if curvature > flat * size and slope > 0.0:
        return div(slope, curvature)
    return INF


def solve_subproblem(w, d, has_eq, rhs_eq, refine, slight):
    nf = len(w.free)
    for i in range(d):
        w.p[i] = 0.0
    w.h_ff = [0.0] * (nf * nf)
    w.rhs_f = [0.0] * nf
    for r, i in enumerate(w.free):
        row = w.h[i * d:(i + 1) * d]
        for c, j in enumerate(w.free):
            w.h_ff[r * nf + c] = row[j]
        rhs_i = w.c[i]
        for j in range(d):
            if w.state[j] != FREE:
                rhs_i -= row[j] * w.y[j]
        w.rhs_f[r] = rhs_i
    eq_rhs_f = eq_norm2 = eq_size = 0.0
    if has_eq:
        w.a_f = [0.0] * nf
        eq_rhs_f = rhs_eq
        eq_size = abs(rhs_eq)
        for j in range(d):
            if w.state[j] != FREE:
                t = w.a[j] * w.y[j]
                eq_rhs_f -= t
                eq_size += abs(t)
        for r, i in enumerate(w.free):
            ai = w.a[i]
            w.a_f[r] = ai
            eq_norm2 += ai * ai
    l = None if refine else cholesky_strict(w.h_ff, nf)
    if l is not None:
        v_f = chol_solve(l, nf, w.rhs_f)
        mu = 0.0
        if has_eq and eq_norm2 > 0.0:
            w_f = chol_solve(l, nf, w.a_f)
            aw = 0.0
            for a, x in zip(w.a_f, w_f):
                aw += a * x
            av = 0.0
            for a, x in zip(w.a_f, v_f):
                av += a * x
            if not (aw > 0.0 and fin(aw)):
                return None
            mu = (eq_rhs_f - av) / aw
            if not fin(mu):
                return None
            for r in range(nf):
                i = w.free[r]
                w.y_max[i] = fmax(w.y_max[i], abs(v_f[r]))
                v_f[r] += mu * w_f[r]
            last = INF
            while True:
                left, size = eq_rhs_f, eq_size
                for a, x in zip(w.a_f, v_f):
                    t = a * x
                    left -= t
                    size += abs(t)
                helped = abs(left) <= 0.5 * last
                if abs(left) <= sum_rounding(d, size) or not helped:
                    break
                last = abs(left)
                more = left / aw
                for r in range(nf):
                    v_f[r] += more * w_f[r]
                mu += more
        if not all(fin(x) for x in v_f):
            return None
        for r, i in enumerate(w.free):
            w.y_target[i] = v_f[r]
            w.p[i] = v_f[r] - w.y[i]
        return mu, True, None
    recompute_grad(w, d)
    w.g_f = [w.g[i] for i in w.free]
    return solve_subproblem_psd(w, has_eq and eq_norm2 > 0.0, rhs_eq, eq_norm2, slight)


def solve_subproblem_psd(w, has_eq, rhs_eq, eq_norm2, slight):
    old = w.mode == "old"
    nf = len(w.free)
    if has_eq:
        dot = 0.0
        for ai, yi in zip(w.a, w.y):
            dot += ai * yi
        r_eq = rhs_eq - dot
    else:
        r_eq = 0.0
    if has_eq and nf == 1:
        i0 = w.free[0]
        a0 = w.a_f[0]
        p0 = div(r_eq, a0)
        if not fin(p0):
            return None
        w.p[i0] = p0
        g_new = w.g_f[0] + w.h_ff[0] * p0
        mu = div(g_new, a0)
        return (mu, False, None) if fin(mu) else None
    mixed = 0.0
    if has_eq:
        norm = math.sqrt(eq_norm2)
        if not old:
            reflect_about_the_largest(w, norm)
        u, beta = reflection(w.a_f, norm)
        scale0 = r_eq / eq_norm2
        p0 = [scale0 * ai for ai in w.a_f]
        g_sh = [0.0] * nf
        for r in range(nf):
            s = w.g_f[r]
            for c in range(nf):
                s += w.h_ff[r * nf + c] * p0[c]
            g_sh[r] = s
        if old:
            m_ = 0.0
            for g in g_sh + list(w.g_f):
                m_ = fmax(m_, abs(g))
            mixed = sum_rounding(nf, m_)
        apply_householder_vec(u, beta, g_sh)
        g_z = g_sh[1:]
        m = list(w.h_ff)
        for c in range(nf):
            col = [m[r * nf + c] for r in range(nf)]
            apply_householder_vec(u, beta, col)
            for r in range(nf):
                m[r * nf + c] = col[r]
        for r in range(nf):
            row = m[r * nf:(r + 1) * nf]
            apply_householder_vec(u, beta, row)
            m[r * nf:(r + 1) * nf] = row
        nz = nf - 1
        h_z = [0.0] * (nz * nz)
        for r in range(nz):
            for c in range(r + 1):
                sym = 0.5 * (m[(r + 1) * nf + (c + 1)] + m[(c + 1) * nf + (r + 1)])
                h_z[r * nz + c] = sym
                h_z[c * nz + r] = sym
        hh_v, hh_beta = u, beta
    else:
        nz, p0, hh_v, hh_beta, h_z, g_z = nf, [0.0] * nf, [], 0.0, list(w.h_ff), list(w.g_f)
    ray = None
    l_z = cholesky_strict(h_z, nz)
    if l_z is not None:
        q = chol_solve(l_z, nz, [-x for x in g_z])
    else:
        evals, evecs = jacobi_eigh(h_z, nz)
        max_eig = 0.0
        for e in evals:
            max_eig = fmax(max_eig, e)
        min_eig = INF
        for e in evals:
            min_eig = fmin(min_eig, e)
        if (not fin(max_eig)) or (not fin(min_eig)) or min_eig < -1e-6 * fmax(max_eig, 1.0):
            return None
        eig_tol = fmax(1e-12 * max_eig, 1e-14)
        proj = [0.0] * nz
        for j in range(nz):
            dt = 0.0
            for r in range(nz):
                dt += evecs[r * nz + j] * g_z[r]
            proj[j] = dt

        def size_of(j):
            dirv = [0.0] * nf
            for r in range(nz):
                dirv[nf - nz + r] = evecs[r * nz + j]
            if has_eq:
                apply_householder_vec(hh_v, hh_beta, dirv)
            s = 0.0
            for vv, i in zip(dirv, w.free):
                s += abs(vv) * w.g_abs[i]
            return s
        curved = lambda j: evals[j] > eig_tol
        leaked = 0.0
        for k in range(nz):
            if curved(k):
                leaked += abs(proj[k]) * sum_rounding(nz, max_eig / evals[k])
        if old:
            d_null = [0.0] * nz
            null_norm2 = 0.0
            clear = False
            for j in range(nz):
                if curved(j):
                    continue
                slope, size = abs(proj[j]), size_of(j)
                if math.isinf(slight) or slope <= slight * size + mixed + leaked:
                    continue
                clear |= slope > STEEP * size + mixed + leaked
                coeff = -proj[j]
                null_norm2 += coeff * coeff
                for r in range(nz):
                    d_null[r] += coeff * evecs[r * nz + j]
            if null_norm2 > 0.0:
                q, ray = d_null, (clear, None)
            else:
                q = None
        else:
            down = []
            clear = False
            for j in range(nz):
                if curved(j):
                    continue
                slope, size = abs(proj[j]), size_of(j)
                if math.isinf(slight) or slope <= slight * size + leaked:
                    continue
                clear |= slope > STEEP * size + leaked
                down.append(j)
            if down:
                steepest = 0.0
                for j in down:
                    steepest = fmax(steepest, abs(proj[j]))
                unit = 1.0
                while steepest * unit < LEAST_SLOPE:
                    unit /= LEAST_SLOPE
                d_null = [0.0] * nz
                for j in down:
                    coeff = -proj[j] * unit
                    for r in range(nz):
                        d_null[r] += coeff * evecs[r * nz + j]
                q, ray = d_null, (clear, eig_tol)
            else:
                q = None
        if q is None:
            q = [0.0] * nz
            for j in range(nz):
                if evals[j] > eig_tol:
                    coeff = -proj[j] / evals[j]
                    for r in range(nz):
                        q[r] += coeff * evecs[r * nz + j]
    own = None
    if has_eq:
        zq = [0.0] + list(q)
        if CURE == "2" and ray is not None:
            shared = 0.0
            for vi, xi in zip(hh_v, zq):
                shared += abs(vi * xi)
            shared *= hh_beta
            own = [sum_rounding(nf, abs(zq[r]) + abs(hh_v[r]) * shared) for r in range(nf)]
        apply_householder_vec(hh_v, hh_beta, zq)
        p_f = zq if ray is not None else [p0[r] + zq[r] for r in range(nf)]
    else:
        p_f = q
    if not all(fin(x) for x in p_f):
        return None
    for r, i in enumerate(w.free):
        w.p[i] = p_f[r]
    if ray is not None:
        clear, flat = ray
        if own is not None and not old:
            # the reviewer's second trial: a coordinate of the ray within its own rounding is read as 0
            end = lowest_along(w, [0.0 if abs(v) <= o else v for v, o in zip(p_f, own)], flat)
        else:
            end = INF if old else lowest_along(w, p_f, flat)
        ray = (clear, end)
    if has_eq:
        num = 0.0
        for r in range(nf):
            gn = w.g_f[r]
            for c in range(nf):
                gn += w.h_ff[r * nf + c] * p_f[c]
            num += w.a_f[r] * gn
        mu = div(num, eq_norm2)
        if not fin(mu):
            return None
    else:
        mu = 0.0
    return mu, False, ray


def reachable_sum(w, rhs, norm):
    low = high = 0.0
    for a, lo, hi in zip(w.a, w.lo, w.hi):
        if a > 0.0:
            low += a * lo
            high += a * hi
        elif a < 0.0:
            low += a * hi
            high += a * lo
    scaled = rhs / norm
    if scaled < low:
        end = low
    elif scaled > high:
        end = high
    else:
        return scaled
    slack = 1e-12 * (1.0 + fmax(abs(rhs), abs(end * norm)))
    if abs(end - scaled) * norm <= slack:
        return end
    return scaled


def settle(w, d, has_eq, rhs_eq, met):
    meets = lambda: (not has_eq or on_sum(w, rhs_eq)) and is_optimal(w, d, has_eq, GRAD_TOL)
    met = met or meets()
    largest = 0.0
    for v in w.y_max:
        largest = fmax(largest, v)
    for shared in (False, True):
        put = []
        for i in range(d):
            if w.state[i] != FREE:
                continue
            rounding = sum_rounding(d, largest if shared else w.y_max[i])
            near = lambda at: abs(w.y[i] - at) <= rounding
            if near(w.lo[i]):
                put.append((i, w.lo[i], LOWER))
            elif near(w.hi[i]):
                put.append((i, w.hi[i], UPPER))
            elif (not met and near(0.0)) or abs(w.y[i]) <= EPS * rounding:
                put.append((i, 0.0, FREE))
        if put:
            was = (list(w.y), list(w.state))
            for i, at, st in put:
                w.y[i] = at
                w.state[i] = st
            recompute_grad(w, d)
            if meets():
                return True
            w.y, w.state = was
            recompute_grad(w, d)
        if met:
            return True
    return False


def solve_qp(h_in, c_in, d, lo_in, hi_in, eq_in, x_init, mode="new", want_work=False):
    """Returns (status, iters, out). eq_in is None or (a, rhs). h_in row-major, lower triangle read."""
    w = Work(mode)
    nan_out = [math.nan] * d

    def ret(status, iters, out):
        return (status, iters, out, w) if want_work else (status, iters, out)
    if d == 0:
        return ret(CONVERGED, 0, [])
    for i in range(d):
        if (not fin(c_in[i])) or (not fin(x_init[i])) or lo_in[i] != lo_in[i] or hi_in[i] != hi_in[i]:
            return ret(FAILED, 0, nan_out)
        for j in range(i + 1):
            if not fin(h_in[i * d + j]):
                return ret(FAILED, 0, nan_out)
    if eq_in is not None:
        a0, rhs0 = eq_in
        if (not fin(rhs0)) or len(a0) != d or not all(fin(v) for v in a0):
            return ret(FAILED, 0, nan_out)
    w.e = [1.0] * d
    use_equil = True
    for i in range(d):
        diag = h_in[i * d + i]
        if diag > 0.0:
            s = math.sqrt(diag)
            if fin(s) and s > 0.0:
                w.e[i] = s
    for i in range(d):
        ei = w.e[i]
        ok = (fin(c_in[i] / ei) and fin(x_init[i] * ei)
              and ((not fin(lo_in[i])) or fin(lo_in[i] * ei))
              and ((not fin(hi_in[i])) or fin(hi_in[i] * ei))
              and (eq_in is None or fin(eq_in[0][i] / ei)))
        if not ok:
            use_equil = False
            break
    if not use_equil:
        w.e = [1.0] * d
    w.h = [0.0] * (d * d)
    for i in range(d):
        ei = w.e[i]
        for j in range(i + 1):
            ej = w.e[j]
            if i == j and h_in[i * d + i] > 0.0 and use_equil:
                v = 1.0
            else:
                v = div(h_in[i * d + j], ei * ej)
            if not fin(v):
                return ret(FAILED, 0, nan_out)
            w.h[i * d + j] = v
            w.h[j * d + i] = v
    w.c, w.lo, w.hi, w.y = [], [], [], []
    for i in range(d):
        ei = w.e[i]
        w.c.append(c_in[i] / ei)
        lo = lo_in[i] * ei if fin(lo_in[i]) else lo_in[i]
        hi = hi_in[i] * ei if fin(hi_in[i]) else hi_in[i]
        w.lo.append(lo)
        w.hi.append(hi)
        w.y.append(clamp(x_init[i] * ei, lo, hi))
    w.a = []
    has_eq, rhs_eq = False, 0.0
    if eq_in is not None:
        a_orig, rhs_orig = eq_in
        max_abs = 0.0
        for ai, ei in zip(a_orig, w.e):
            v = ai / ei
            max_abs = fmax(max_abs, abs(v))
            w.a.append(v)
        if max_abs == 0.0:
            if abs(rhs_orig) > 1e-12:
                return ret(FAILED, 0, nan_out)
            has_eq, rhs_eq = False, 0.0
        else:
            sum_sq = 0.0
            for v in w.a:
                q = v / max_abs
                sum_sq += q * q
            norm = max_abs * math.sqrt(sum_sq)
            w.a = [v / norm for v in w.a]
            has_eq, rhs_eq = True, reachable_sum(w, rhs_orig, norm)
    tmax = 0.0
    for a, y in zip(w.a, w.y):
        tmax = fmax(tmax, abs(a * y))
    rounding = sum_rounding(d, tmax)
    w.state = [FREE] * d
    for i in range(d):
        lo, hi = w.lo[i], w.hi[i]
        near = 0.0
        if i < len(w.a) and w.a[i] != 0.0:
            near = rounding / abs(w.a[i])
        if lo == hi:
            w.y[i] = lo
            w.state[i] = FIXED
        elif fin(lo) and w.y[i] <= lo + fmax(near, BOUND_ROUNDING * abs(lo)):
            w.y[i] = lo
            w.state[i] = LOWER
        elif fin(hi) and w.y[i] >= hi - fmax(near, BOUND_ROUNDING * abs(hi)):
            w.y[i] = hi
            w.state[i] = UPPER
    w.y_max = [abs(v) for v in w.y]
    w.g = [0.0] * d
    w.g_abs = [0.0] * d
    w.p = [0.0] * d
    w.y_target = [0.0] * d
    w.held = [False] * d
    w.tried = [False] * d
    w.free = []
    w.g_f = []
    w.a_f = []
    max_iter = max(10 * d, 200)
    zero_steps = 0
    last_dropped = [None, None]
    refining = None
    iters = 0
    fresh = False
    met = False
    pressed = False
    slight = GRAD_TOL
    rejudged = False
    improved = False
    for it in range(max_iter):
        iters = it + 1
        bland = zero_steps >= 3 or it >= 4 * d
        w.free = []
        n_eq_free = 0
        for i in range(d):
            if w.state[i] == FREE:
                w.free.append(i)
                if has_eq and w.a[i] != 0.0:
                    n_eq_free += 1
        pinned = has_eq and n_eq_free == 0
        if pinned and not on_sum(w, rhs_eq):
            i = room_for_sum(w, d, rhs_eq)
            if i is None:
                break
            w.state[i] = FREE
            last_dropped = [None, None]
            refining = None
            continue
        eq_free = has_eq and not pinned
        if (not fresh) and (pinned or not w.free):
            recompute_grad(w, d)
            fresh = True
        mu = 0.0
        at_minimum = (not w.free) or (pinned and is_stationary(w, False, 0.0))
        if not at_minimum:
            sub = solve_subproblem(w, d, eq_free, rhs_eq, refining is not None, slight)
            if sub is None:
                return ret(FAILED, iters, nan_out)
            mu, direct_target, ray = sub
            if (not direct_target) and ray is None and not pressed:
                at_minimum = is_stationary(w, eq_free, rhs_eq)
            alpha, blocker = 0.0, None
            if not at_minimum:
                alpha, blocker = line_search(w, direct_target, ray is not None, bland)
                if ray is not None and mode != "old" and ray[1] < alpha:
                    alpha, blocker = ray[1], None
                    w.trace.append("lowest")
                slight_ray = ray is not None and not ray[0]
                if slight_ray and not (alpha > 0.0 and fin(alpha)):
                    slight = STEEP
                    improved = True
                    continue
                if not fin(alpha):
                    if rejudged:
                        w.trace.append("unbounded")
                        return ret(FAILED, iters, nan_out)
                    slight = INF
                    rejudged = True
                    improved = True
                    continue
            if not at_minimum:
                moved = take_step(w, alpha, blocker, direct_target)
                if eq_free and not direct_target:
                    close_sum(w, rhs_eq)
                fresh = False
                improved |= moved
                if moved:
                    zero_steps = 0
                    w.held = [False] * d
                else:
                    zero_steps += 1
                if blocker is not None:
                    b_idx = blocker[0]
                    w.held[b_idx] = (not moved) and (b_idx in last_dropped)
                    last_dropped = [None, None]
                    refining = None
                    slight = GRAD_TOL
                    rejudged = False
                    continue
                last_dropped = [None, None]
                recompute_grad(w, d)
                fresh = True
                if (not is_stationary(w, eq_free, rhs_eq)) or not direct_target:
                    left = distance(w, eq_free, rhs_eq, mu)
                    if refining is None or (left < refining and left <= 0.5 * refining):
                        w.trace.append("refine" if refining is None else "refine-halved")
                        refining = left
                        continue
                    w.trace.append("refine-stalled")
                    if slight == INF:
                        slight = GRAD_TOL
                        refining = None
                        continue
                    if slight == GRAD_TOL and not is_stationary(w, eq_free, rhs_eq):
                        w.trace.append("lowered")
                        slight = 0.25 * GRAD_TOL
                        refining = left
                        continue
        refining = None
        rounding = sum_rounding(d, 1.0)
        if is_optimal(w, d, has_eq, rounding):
            met = (not has_eq) or on_sum(w, rhs_eq)
            break
        fine = is_optimal(w, d, has_eq, GRAD_TOL)
        tol = rounding if fine else GRAD_TOL
        dropped = [None, None]
        if not pinned:
            dropped[0] = pick_drop(w, d, mu, tol, bland)
        if has_eq and dropped[0] is None:
            lo_, lo_at, hi_, hi_at = multipliers(w, range(d), tol)
            if lo_ > hi_:
                pin = lambda i: i if (i is not None and w.state[i] != FREE and not w.held[i]) else None
                dropped = [pin(lo_at), pin(hi_at)]
            else:
                dropped[0] = pick_drop(w, d, None, tol, bland)
        if dropped == [None, None]:
            if pressed or pinned:
                break
            pressed = True
            w.held = [False] * d
            continue
        if fine:
            if all(w.tried[i] for i in dropped if i is not None):
                break
            for i in dropped:
                if i is not None:
                    w.tried[i] = True
        for i in dropped:
            if i is not None:
                w.state[i] = FREE
        last_dropped = dropped
        slight = GRAD_TOL
        rejudged = False
    if not fresh:
        recompute_grad(w, d)
    if settle(w, d, has_eq, rhs_eq, met):
        status = CONVERGED
    elif improved and ((not has_eq) or on_sum(w, rhs_eq)):
        status = MAXITER
    else:
        return ret(FAILED, iters, nan_out)
    out = [0.0] * d
    for i in range(d):
        v = w.y[i] / w.e[i]
        if not fin(v):
            return ret(FAILED, iters, nan_out)
        out[i] = clamp(v, lo_in[i], hi_in[i])
    return ret(status, iters, out)
