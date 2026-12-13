"""A line-for-line numpy port of crates/rheon-core/src/qp.rs at 3d174eac1 (solve_qp and
solve_ridge_qp's two branches), for the 584 M10 review. Not the Rust build: a replica."""
import math
import numpy as np

FREE, LOWER, UPPER, FIXED = 0, 1, 2, 3
CONVERGED, MAXITER, FAILED = "converged", "maxiter", "failed"


def cholesky_strict(a, n):
    l = np.zeros((n, n))
    for j in range(n):
        diag = a[j, j]
        s = diag - float(np.dot(l[j, :j], l[j, :j]))
        tol = 1e-13 * max(abs(diag), 1.0)
        if not (s > tol and math.isfinite(s)):
            return None
        ljj = math.sqrt(s)
        l[j, j] = ljj
        for i in range(j + 1, n):
            l[i, j] = (a[i, j] - float(np.dot(l[i, :j], l[j, :j]))) / ljj
    return l


def chol_solve(l, b):
    n = len(b)
    x = np.zeros(n)
    for i in range(n):
        x[i] = (b[i] - float(np.dot(l[i, :i], x[:i]))) / l[i, i]
    for i in range(n - 1, -1, -1):
        x[i] = (x[i] - float(np.dot(l[i + 1:, i], x[i + 1:]))) / l[i, i]
    return x


def jacobi_eigh(a_in):
    a = a_in.copy()
    n = a.shape[0]
    v = np.eye(n)
    if n <= 1:
        return (np.array([a[0, 0]]) if n == 1 else np.zeros(0)), v
    frob = max(np.abs(a).max(), 1e-300)
    for _ in range(64):
        max_off = max(abs(a[p, q]) for p in range(n) for q in range(p + 1, n))
        if max_off <= 1e-15 * frob:
            break
        for p in range(n):
            for q in range(p + 1, n):
                apq = a[p, q]
                if abs(apq) <= 1e-16 * frob:
                    continue
                app, aqq = a[p, p], a[q, q]
                tau = (aqq - app) / (2.0 * apq)
                if abs(tau) > 1e150:
                    t = 0.5 / tau
                elif tau >= 0:
                    t = 1.0 / (tau + math.sqrt(1 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1 + tau * tau))
                c = 1.0 / math.sqrt(1 + t * t)
                s = t * c
                a[p, p] = app - t * apq
                a[q, q] = aqq + t * apq
                a[p, q] = a[q, p] = 0.0
                for r in range(n):
                    if r == p or r == q:
                        continue
                    arp, arq = a[r, p], a[r, q]
                    np_, nq = c * arp - s * arq, s * arp + c * arq
                    a[r, p] = a[p, r] = np_
                    a[r, q] = a[q, r] = nq
                for r in range(n):
                    vrp, vrq = v[r, p], v[r, q]
                    v[r, p] = c * vrp - s * vrq
                    v[r, q] = s * vrp + c * vrq
    return np.diag(a).copy(), v


def householder(v, beta, x):
    return x - beta * float(np.dot(v, x)) * v


class W:
    pass


def solve_subproblem(w, d, has_eq, rhs_eq, g_scale):
    free = w.free
    nf = len(free)
    w.p[:] = 0.0
    if nf == 0:
        return (0.0, False, False)
    h_ff = w.h[np.ix_(free, free)].copy()
    notfree = np.array([st != FREE for st in w.state])
    rhs_f = np.array([w.c[i] - float(np.dot(w.h[i, notfree], w.y[notfree])) for i in free])
    g_f = w.g[free].copy()
    eq_rhs_f, eq_norm2 = 0.0, 0.0
    a_f = None
    if has_eq:
        eq_rhs_f = rhs_eq - float(np.dot(w.a[notfree], w.y[notfree]))
        a_f = w.a[free].copy()
        eq_norm2 = float(np.dot(a_f, a_f))
    w.h_ff, w.g_f, w.a_f = h_ff, g_f, a_f
    l = cholesky_strict(h_ff, nf)
    if l is not None:
        v = chol_solve(l, rhs_f)
        mu = 0.0
        if has_eq and eq_norm2 > 0.0:
            ww = chol_solve(l, a_f)
            aw = float(np.dot(a_f, ww))
            av = float(np.dot(a_f, v))
            if not (aw > 0 and math.isfinite(aw)):
                return None
            mu = (eq_rhs_f - av) / aw
            if not math.isfinite(mu):
                return None
            v = v + mu * ww
        if not np.all(np.isfinite(v)):
            return None
        for r, i in enumerate(free):
            w.y_target[i] = v[r]
            w.p[i] = v[r] - w.y[i]
        return (mu, True, False)
    return solve_subproblem_psd(w, has_eq and eq_norm2 > 0.0, rhs_eq, eq_norm2, g_scale)


def solve_subproblem_psd(w, has_eq, rhs_eq, eq_norm2, g_scale):
    free = w.free
    nf = len(free)
    w.psd_used = True
    r_eq = rhs_eq - float(np.dot(w.a, w.y)) if has_eq else 0.0
    h_ff, g_f, a_f = w.h_ff, w.g_f, w.a_f
    if has_eq and nf == 1:
        i0 = free[0]
        a0 = a_f[0]
        p0 = r_eq / a0
        if not math.isfinite(p0):
            return None
        w.p[i0] = p0
        mu = (g_f[0] + h_ff[0, 0] * p0) / a0
        return (mu, False, False) if math.isfinite(mu) else None
    if has_eq:
        norm = math.sqrt(eq_norm2)
        u = a_f / norm
        sigma = 1.0 if u[0] >= 0 else -1.0
        u = u.copy()
        u[0] += sigma
        beta = 2.0 / float(np.dot(u, u))
        p0 = (r_eq / eq_norm2) * a_f
        g_sh = householder(u, beta, g_f + h_ff @ p0)
        g_z = g_sh[1:].copy()
        m = h_ff.copy()
        for c in range(nf):
            m[:, c] = householder(u, beta, m[:, c])
        for r in range(nf):
            m[r, :] = householder(u, beta, m[r, :])
        nz = nf - 1
        h_z = 0.5 * (m[1:, 1:] + m[1:, 1:].T)
    else:
        nz, p0, h_z, g_z = nf, np.zeros(nf), h_ff.copy(), g_f.copy()
        u, beta = None, 0.0
    l_z = cholesky_strict(h_z, nz)
    if l_z is not None:
        q = chol_solve(l_z, -g_z)
        is_ray = False
    else:
        evals, evecs = jacobi_eigh(h_z)
        max_eig = max(0.0, evals.max()) if nz else 0.0
        min_eig = evals.min() if nz else math.inf
        if not math.isfinite(max_eig) or not math.isfinite(min_eig) or min_eig < -1e-6 * max(max_eig, 1.0):
            return None
        eig_tol = max(1e-12 * max_eig, 1e-14)
        proj = evecs.T @ g_z
        d_null = np.zeros(nz)
        null2 = 0.0
        for j in range(nz):
            if evals[j] <= eig_tol:
                d_null += -proj[j] * evecs[:, j]
                null2 += proj[j] ** 2
        if math.sqrt(null2) > 1e-10 * g_scale:
            q, is_ray = d_null, True
        else:
            q = np.zeros(nz)
            for j in range(nz):
                if evals[j] > eig_tol:
                    q += (-proj[j] / evals[j]) * evecs[:, j]
            is_ray = False
    if has_eq:
        zq = np.zeros(nf)
        zq[1:] = q
        zq = householder(u, beta, zq)
        p_f = zq if is_ray else p0 + zq
    else:
        p_f = q
    if not np.all(np.isfinite(p_f)):
        return None
    for r, i in enumerate(free):
        w.p[i] = p_f[r]
    mu = 0.0
    if has_eq:
        mu = float(np.dot(a_f, g_f + h_ff @ p_f)) / eq_norm2
        if not math.isfinite(mu):
            return None
    return (mu, False, is_ray)


def line_search(w, is_ray, bland):
    free = w.free
    p_max = max((abs(w.p[i]) for i in free), default=0.0)
    dir_tol = 1e-14 * p_max
    best = math.inf if is_ray else 1.0
    blocker = None
    for i in free:
        pi = w.p[i]
        side = None
        if pi < -dir_tol and math.isfinite(w.lo[i]):
            a = max((w.lo[i] - w.y[i]) / pi, 0.0)
            side = LOWER
        elif pi > dir_tol and math.isfinite(w.hi[i]):
            a = max((w.hi[i] - w.y[i]) / pi, 0.0)
            side = UPPER
        if side is None:
            continue
        if a < best or (blocker is None and not is_ray and a <= 1.0):
            if blocker is None:
                take = is_ray or a <= 1.0
            else:
                take = a < best - 1e-15 * best or (abs(a - best) <= 1e-15 * best and bland and i < blocker[0])
            if take:
                best = a
                blocker = (i, side)
    return best, blocker


def pick_drop(w, d, has_eq, mu, tol_dual, bland, non_eq_only=False):
    best_idx, best_lam = None, -tol_dual
    for i in range(d):
        ai = w.a[i] if has_eq else 0.0
        if non_eq_only:
            if w.a[i] != 0.0:
                continue
            ai = 0.0
        if w.state[i] == LOWER:
            lam = w.g[i] - mu * ai
        elif w.state[i] == UPPER:
            lam = mu * ai - w.g[i]
        else:
            continue
        if lam < -tol_dual:
            if bland:
                return i
            if lam < best_lam:
                best_lam, best_idx = lam, i
    return best_idx


def grad(w):
    return w.h @ w.y - w.c


def solve_qp(h_in, c_in, lo_in, hi_in, eq_in, x_init, info=None):
    d = len(c_in)
    h_in = np.asarray(h_in, float)
    out_nan = np.full(d, np.nan)
    if d == 0:
        return np.zeros(0), CONVERGED, 0
    if not (np.all(np.isfinite(c_in)) and np.all(np.isfinite(x_init)) and not np.any(np.isnan(lo_in))
            and not np.any(np.isnan(hi_in)) and np.all(np.isfinite(np.tril(h_in)))):
        return out_nan, FAILED, 0
    if eq_in is not None:
        a_o, rhs_o = eq_in
        if not (math.isfinite(rhs_o) and len(a_o) == d and np.all(np.isfinite(a_o))):
            return out_nan, FAILED, 0
    w = W()
    w.psd_used = False
    e = np.ones(d)
    for i in range(d):
        if h_in[i, i] > 0:
            s = math.sqrt(h_in[i, i])
            if math.isfinite(s) and s > 0:
                e[i] = s
    use_equil = True
    for i in range(d):
        ok = (math.isfinite(c_in[i] / e[i]) and math.isfinite(x_init[i] * e[i])
              and (not math.isfinite(lo_in[i]) or math.isfinite(lo_in[i] * e[i]))
              and (not math.isfinite(hi_in[i]) or math.isfinite(hi_in[i] * e[i]))
              and (eq_in is None or math.isfinite(eq_in[0][i] / e[i])))
        if not ok:
            use_equil = False
            break
    if not use_equil:
        e[:] = 1.0
    h = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1):
            if i == j and h_in[i, i] > 0 and use_equil:
                v = 1.0
            else:
                v = h_in[i, j] / (e[i] * e[j])
            if not math.isfinite(v):
                return out_nan, FAILED, 0
            h[i, j] = h[j, i] = v
    w.h = h
    w.c = np.asarray(c_in, float) / e
    w.lo = np.array([lo_in[i] * e[i] if math.isfinite(lo_in[i]) else lo_in[i] for i in range(d)])
    w.hi = np.array([hi_in[i] * e[i] if math.isfinite(hi_in[i]) else hi_in[i] for i in range(d)])
    w.y = np.clip(np.asarray(x_init, float) * e, w.lo, w.hi)
    has_eq, rhs_eq = False, 0.0
    w.a = np.zeros(d)
    if eq_in is not None:
        a = np.asarray(eq_in[0], float) / e
        max_abs = np.abs(a).max()
        if max_abs == 0.0:
            if abs(eq_in[1]) > 1e-12:
                return out_nan, FAILED, 0
        else:
            norm = max_abs * math.sqrt(float(np.sum((a / max_abs) ** 2)))
            w.a = a / norm
            has_eq, rhs_eq = True, eq_in[1] / norm
    w.state = [FREE] * d
    for i in range(d):
        lo, hi = w.lo[i], w.hi[i]
        if lo == hi:
            w.y[i] = lo
            w.state[i] = FIXED
        else:
            tol_b = 1e-12 * (1 + abs(w.y[i]))
            if math.isfinite(lo) and w.y[i] <= lo + tol_b:
                w.y[i] = lo
                w.state[i] = LOWER
            elif math.isfinite(hi) and w.y[i] >= hi - tol_b:
                w.y[i] = hi
                w.state[i] = UPPER
    w.p = np.zeros(d)
    w.y_target = np.zeros(d)
    max_iter = max(10 * d, 200)
    zero_steps = 0
    last_dropped = None
    status = MAXITER
    iters = 0

    def apply_block_or_full(direct_target, is_ray, bland):
        nonlocal zero_steps, last_dropped
        alpha, blocker = line_search(w, is_ray, bland)
        if is_ray and blocker is None:
            return False
        if blocker is not None:
            b_idx, b_side = blocker
            for i in w.free:
                w.y[i] = min(max(w.y[i] + alpha * w.p[i], w.lo[i]), w.hi[i])
            w.state[b_idx] = b_side
            w.y[b_idx] = w.lo[b_idx] if b_side == LOWER else w.hi[b_idx]
            zero_steps = zero_steps + 1 if alpha == 0.0 else 0
            last_dropped = None
        else:
            for i in w.free:
                t = w.y_target[i] if direct_target else w.y[i] + w.p[i]
                w.y[i] = min(max(t, w.lo[i]), w.hi[i])
            zero_steps = 0
            last_dropped = None
        return True

    for it in range(max_iter):
        iters = it + 1
        bland = zero_steps >= 3 or it >= 4 * d
        w.g = grad(w)
        g_scale = max(1.0, np.abs(w.c).max(), np.abs(w.g).max())
        tol_dual = 1e-11 * g_scale
        w.free = [i for i in range(d) if w.state[i] == FREE]
        n_eq_free = sum(1 for i in w.free if has_eq and w.a[i] != 0.0)
        nf = len(w.free)
        if has_eq and n_eq_free == 0:
            if nf > 0:
                sub = solve_subproblem(w, d, False, 0.0, g_scale)
                if sub is None:
                    return out_nan, FAILED, iters
                _, direct_target, is_ray = sub
                p_norm = np.abs(w.p).max()
                y_norm = np.abs(w.y).max()
                if p_norm > 1e-12 * (1 + y_norm):
                    if not apply_block_or_full(direct_target, is_ray, bland):
                        return out_nan, FAILED, iters
                    continue
            mu_lo, idx_lo, mu_hi, idx_hi = -math.inf, None, math.inf, None
            for i in range(d):
                if w.a[i] == 0.0 or w.state[i] in (FIXED, FREE):
                    continue
                q = w.g[i] / w.a[i]
                pushes_hi = (w.state[i] == LOWER and w.a[i] > 0) or (w.state[i] == UPPER and w.a[i] < 0)
                if pushes_hi:
                    if q < mu_hi:
                        mu_hi, idx_hi = q, i
                elif q > mu_lo:
                    mu_lo, idx_lo = q, i
            if mu_lo <= mu_hi + tol_dual:
                drop = pick_drop(w, d, False, 0.0, tol_dual, bland, non_eq_only=True)
                if drop is not None:
                    w.state[drop] = FREE
                    last_dropped = drop
                    continue
                status = CONVERGED
                break
            if idx_lo is not None and idx_hi is not None:
                w.state[idx_lo] = FREE
                w.state[idx_hi] = FREE
                last_dropped = None
                continue
            status = CONVERGED
            break
        if nf == 0:
            w.p[:] = 0.0
            sub = (0.0, False, False)
        else:
            sub = solve_subproblem(w, d, has_eq, rhs_eq, g_scale)
        if sub is None:
            return out_nan, FAILED, iters
        mu, direct_target, is_ray = sub
        p_norm = max((abs(w.p[i]) for i in w.free), default=0.0)
        y_norm = np.abs(w.y).max()
        if p_norm <= 1e-12 * (1 + y_norm) and not is_ray:
            if direct_target:
                feasible = all(
                    w.y_target[i] >= w.lo[i] - 1e-12 * (1 + min(abs(w.lo[i]), 1e100))
                    and w.y_target[i] <= w.hi[i] + 1e-12 * (1 + min(abs(w.hi[i]), 1e100))
                    for i in w.free)
                if feasible:
                    for i in w.free:
                        w.y[i] = min(max(w.y_target[i], w.lo[i]), w.hi[i])
                    w.g = grad(w)
            drop = pick_drop(w, d, has_eq, mu, tol_dual, bland)
            if drop is not None:
                w.state[drop] = FREE
                last_dropped = drop
                continue
            status = CONVERGED
            break
        alpha, blocker = line_search(w, is_ray, bland)
        if is_ray and blocker is None:
            return out_nan, FAILED, iters
        if blocker is not None:
            b_idx, b_side = blocker
            if alpha == 0.0 and last_dropped == b_idx and abs(w.p[b_idx]) <= 1e-10 * (1 + y_norm):
                w.state[b_idx] = b_side
                w.y[b_idx] = w.lo[b_idx] if b_side == LOWER else w.hi[b_idx]
                status = CONVERGED
                break
            for i in w.free:
                w.y[i] = min(max(w.y[i] + alpha * w.p[i], w.lo[i]), w.hi[i])
            w.state[b_idx] = b_side
            w.y[b_idx] = w.lo[b_idx] if b_side == LOWER else w.hi[b_idx]
            zero_steps = zero_steps + 1 if alpha == 0.0 else 0
            last_dropped = None
        else:
            for i in w.free:
                t = w.y_target[i] if direct_target else w.y[i] + w.p[i]
                w.y[i] = min(max(t, w.lo[i]), w.hi[i])
            zero_steps = 0
            last_dropped = None
            if direct_target:
                w.g = grad(w)
                g_scale2 = max(1.0, np.abs(w.c).max(), np.abs(w.g).max())
                stat_ok = all(abs(w.g[i] - mu * (w.a[i] if has_eq else 0.0)) <= 1e-10 * g_scale2 for i in w.free)
                if stat_ok:
                    drop = pick_drop(w, d, has_eq, mu, 1e-11 * g_scale2, bland)
                    if drop is not None:
                        w.state[drop] = FREE
                        last_dropped = drop
                        continue
                    status = CONVERGED
                    break
    out = w.y / e
    if not np.all(np.isfinite(out)):
        return out_nan, FAILED, iters
    if info is not None:
        info["psd"] = w.psd_used
        info["state"] = list(w.state)
    return np.clip(out, lo_in, hi_in), status, iters


def project_box_sum(v, lo, hi, total):
    """Exact Euclidean projection onto {lo<=b<=hi, sum b = total} by bisection on mu (an
    independent stand-in for Constraint::project with scales=None)."""
    v = np.asarray(v, float)
    if total is None:
        return np.clip(v, lo, hi)
    f = lambda mu: np.clip(v - mu, lo, hi).sum() - total
    a, b = -1.0, 1.0
    while f(a) < 0 and a > -1e300:
        a *= 2
    while f(b) > 0 and b < 1e300:
        b *= 2
    for _ in range(200):
        m = 0.5 * (a + b)
        if f(m) > 0:
            a = m
        else:
            b = m
    return np.clip(v - 0.5 * (a + b), lo, hi)


def solve_ridge_qp(a_mat, rhs, ridge, lo, hi, total, warm=None, coef_prior=None, info=None):
    """The non-standardized branch of solve_ridge_qp."""
    k = len(rhs)
    init = np.zeros(k) if warm is None else np.asarray(warm, float).copy()
    init = project_box_sum(init, lo, hi, total)
    mat = np.asarray(a_mat, float) + ridge * np.eye(k)
    lin = np.asarray(rhs, float) + (ridge * np.asarray(coef_prior) if coef_prior is not None else 0.0)
    eq = (np.ones(k), total) if total is not None else None
    return solve_qp(mat, lin, np.asarray(lo, float), np.asarray(hi, float), eq, init, info)
