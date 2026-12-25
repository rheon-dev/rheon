"""A port of crates/rheon-core/src/garch/linalg.rs to plain Python floats.

Operation for operation, in the order the Rust takes them (no numpy, no
builtin sum(): Python 3.12's sum() is compensated). Three builds:

  OLD   : the code before 1053 (9ee8f731f^), 2.2.0's
  NEW   : refs/vm/fix-967 at 23c967c16 (1053)
  with stop="kkt": 1027's dykstra stop (refs/vm/fix-904) on top

Counters in STATS are read by the tests.
"""

import math

STATS = {"lu": 0, "kkt": 0, "exact": 0, "exact_none": 0, "dykstra": 0, "refine_steps": 0}


def fsum_seq(vals):
    s = 0.0
    for v in vals:
        s += v
    return s


def cholesky(a, n):
    l = [0.0] * (n * n)
    for i in range(n):
        for j in range(i + 1):
            s = a[i * n + j]
            for k in range(j):
                s -= l[i * n + k] * l[j * n + k]
            if i == j:
                if not (s > 0.0 and math.isfinite(s)):
                    return None
                l[i * n + i] = math.sqrt(s)
            else:
                l[i * n + j] = s / l[j * n + j]
    return l


def forward(l, n, b):
    z = list(b)
    for i in range(n):
        for k in range(i):
            z[i] -= l[i * n + k] * z[k]
        z[i] /= l[i * n + i]
    return z


def backward(l, n, z):
    x = list(z)
    for i in range(n - 1, -1, -1):
        for k in range(i + 1, n):
            x[i] -= l[k * n + i] * x[k]
        x[i] /= l[i * n + i]
    return x


def lu_solve(a, n, b):
    STATS["lu"] += 1
    m = list(a)
    x = list(b)
    for c in range(n):
        # Rust's max_by keeps the last of equal maxima; total_cmp on |.|
        p = c
        best = abs(m[c * n + c])
        for i in range(c + 1, n):
            v = abs(m[i * n + c])
            # total_cmp: NaN above everything
            if (v >= best) or (math.isnan(v) and not math.isnan(best)) or (math.isnan(v) and math.isnan(best)):
                if not (math.isnan(best) and not math.isnan(v)):
                    p, best = i, v
        piv = m[p * n + c]
        if piv == 0.0 or not math.isfinite(piv):
            return None
        if p != c:
            for k in range(n):
                m[c * n + k], m[p * n + k] = m[p * n + k], m[c * n + k]
            x[c], x[p] = x[p], x[c]
        for i in range(c + 1, n):
            f = m[i * n + c] / m[c * n + c]
            for k in range(c, n):
                m[i * n + k] -= f * m[c * n + k]
            x[i] -= f * x[c]
    for i in range(n - 1, -1, -1):
        for k in range(i + 1, n):
            x[i] -= m[i * n + k] * x[k]
        x[i] /= m[i * n + i]
    if all(math.isfinite(v) for v in x):
        return x
    return None


def lu_solve_refined(a, n, b):
    def residual(x):
        worst = 0.0
        r = []
        for i in range(n):
            ri, size = b[i], abs(b[i])
            for j in range(n):
                t = a[i * n + j] * x[j]
                ri -= t
                size += abs(t)
            if ri != 0.0:
                q = abs(ri) / size if size != 0.0 else math.inf
                # f64::max ignores a NaN argument
                if not math.isnan(q) and q > worst:
                    worst = q
            r.append(ri)
        return r, worst

    x = lu_solve(a, n, b)
    if x is None:
        return None
    r, worst = residual(x)
    while worst > 0.0:
        d = lu_solve(a, n, r)
        if d is None:
            return None
        nxt = [xi + di for xi, di in zip(x, d)]
        nr, nw = residual(nxt)
        if math.isnan(nw) or nw > 0.5 * worst:
            break
        STATS["refine_steps"] += 1
        x, r, worst = nxt, nr, nw
    return x


class HalfSpaces:
    def __init__(self, a, b, n):
        self.a = [float(v) for v in a]
        self.b = [float(v) for v in b]
        self.n = n

    def rows(self):
        return len(self.b)

    def row(self, i):
        return self.a[i * self.n:(i + 1) * self.n]

    def slack(self, i, x):
        n = self.n
        s = 0.0
        for k in range(n):
            s += self.a[i * n + k] * x[k]
        return s - self.b[i]

    def holds(self, x, tol):
        n = self.n
        for i in range(self.rows()):
            size = 0.0
            for k in range(n):
                size += abs(self.a[i * n + k] * x[k])
            size += abs(self.b[i])
            if not (self.slack(i, x) >= -tol * size):
                return False
        return True

    # -- sweeps ---------------------------------------------------------
    def complementary(self, y, inc, scaled):
        n = self.n
        top = 0.0
        for v in inc:
            top = max(top, abs(v))
        for i in range(self.rows()):
            sz = 0.0
            for v in inc[i * n:(i + 1) * n]:
                sz = max(sz, abs(v))
            if sz <= 1e-12 * top:
                continue
            reach = 0.0
            for k in range(n):
                yy = max(abs(y[k]), 1.0) if scaled else y[k]
                reach += abs(self.a[i * n + k] * yy)
            reach += abs(self.b[i])
            if not (self.slack(i, y) <= 1e-12 * max(reach, top)):
                return False
        return True

    def dykstra(self, x, scaled, stop="rest"):
        STATS["dykstra"] += 1
        r, n = self.rows(), self.n
        nrm = []
        for i in range(r):
            s = 0.0
            for k in range(n):
                s += self.a[i * n + k] * self.a[i * n + k]
            nrm.append(s)
        y = list(x)
        inc = [0.0] * (r * n)
        w = [0.0] * n
        ok = False
        for _ in range(2000):
            prev = list(y)
            for i in range(r):
                for k in range(n):
                    w[k] = y[k] + inc[i * n + k]
                v = self.slack(i, w)
                for k in range(n):
                    z = w[k] - (v / nrm[i]) * self.a[i * n + k] if v < 0.0 else w[k]
                    inc[i * n + k] = w[k] - z
                    y[k] = z
            still = True
            for a_, b_ in zip(y, prev):
                size = max(abs(a_), 1.0) if scaled else 1.0
                if not (abs(a_ - b_) < 1e-14 * size):
                    still = False
                    break
            if still:
                ok = True if stop == "rest" else self.complementary(y, inc, scaled)
                break
        for i in range(r):
            v = self.slack(i, y)
            if v < 0.0:
                for k in range(n):
                    y[k] -= (v / nrm[i]) * self.a[i * n + k] * (1.0 + 1e-12)
        return y, ok

    def project(self, x, stop="rest", kkt="new"):
        if self.holds(x, 1e-15):
            return list(x)
        y, ok = self.dykstra(x, True, stop)
        if stop == "rest" or ok:
            return y
        n = self.n
        eye = [1.0 if e // n == e % n else 0.0 for e in range(n * n)]
        got = self.project_exact(x, eye, kkt)
        return got if got is not None else y

    def project_metric(self, x, m, stop="rest", kkt="new", info=None):
        if self.holds(x, 1e-15):
            return list(x)
        n = self.n
        l = cholesky(m, n)
        if l is None:
            return None
        u = [0.0] * n
        for i in range(n):
            for k in range(i, n):
                u[i] += l[k * n + i] * x[k]
        a = []
        for i in range(self.rows()):
            a.extend(forward(l, n, self.row(i)))
        moved = HalfSpaces(a, self.b, n)
        if moved.holds(u, 1e-15):
            z, ok = u, True
        else:
            z, ok = moved.dykstra(u, False, stop)
        y = backward(l, n, z)
        finite = all(math.isfinite(v) for v in y)
        if ok and finite:
            if info is not None:
                info["path"] = "sweeps"
            return y
        got = self.project_exact(x, m, kkt)
        if info is not None:
            info["path"] = "exact" if got is not None else "unfinished"
        if got is not None:
            return got
        return y if finite else None

    # -- exact ----------------------------------------------------------
    def project_exact(self, x, m, kkt="new", info=None):
        STATS["exact"] += 1
        n, r = self.n, self.rows()

        def opposed(i, j):
            ri, rj = self.row(i), self.row(j)
            return all(a_ == -b_ for a_, b_ in zip(ri, rj)) and self.b[i] != -self.b[j]

        mx = None
        if kkt == "old":
            mx = []
            for i in range(n):
                s = 0.0
                for j in range(n):
                    s += m[i * n + j] * x[j]
                mx.append(s)
        tried = 0
        for size in range(0, min(n, r) + 1):
            s = list(range(size))
            while True:
                skip = any(opposed(s[a_], j) for a_ in range(size) for j in s[a_ + 1:])
                if not skip:
                    tried += 1
                    y = self.kkt_new(s, x, m) if kkt == "new" else self.kkt_old(s, x, m, mx)
                    if y is not None:
                        if info is not None:
                            info["set"] = list(s)
                            info["tried"] = tried
                        return y
                at = None
                for a_ in range(size - 1, -1, -1):
                    if s[a_] < r - size + a_:
                        at = a_
                        break
                if at is None:
                    break
                s[at] += 1
                for b_ in range(at + 1, size):
                    s[b_] = s[b_ - 1] + 1
        STATS["exact_none"] += 1
        if info is not None:
            info["set"] = None
            info["tried"] = tried
        return None

    def _system(self, s, m):
        n = self.n
        q = n + len(s)
        k = [0.0] * (q * q)
        for i in range(n):
            k[i * q:i * q + n] = m[i * n:(i + 1) * n]
            for c, row in enumerate(s):
                k[i * q + n + c] = -self.a[row * n + i]
                k[(n + c) * q + i] = self.a[row * n + i]
        return k, q

    def kkt_new(self, s, x, m, want_l=False):
        STATS["kkt"] += 1
        n, r = self.n, self.rows()
        k, q = self._system(s, m)
        rhs = [0.0] * q
        for c, row in enumerate(s):
            rhs[n + c] = -self.slack(row, x)
        sol = lu_solve_refined(k, q, rhs)
        if sol is None:
            return None
        d, l = sol[:n], sol[n:]
        y = [xi + di for xi, di in zip(x, d)]
        for i in range(r):
            size = 0.0
            for j in range(n):
                size += abs(self.a[i * n + j]) * (abs(y[j]) + abs(x[j]))
            size += abs(self.b[i])
            v = self.slack(i, y)
            if not (v >= -1e-12 * size and (v <= 1e-12 * size or i not in s)):
                return None
        if all(li >= 0.0 for li in l):
            return (y, l) if want_l else y
        return None

    def kkt_old(self, s, x, m, mx):
        STATS["kkt"] += 1
        n, r = self.n, self.rows()
        k, q = self._system(s, m)
        rhs = [0.0] * q
        for i in range(n):
            rhs[i] = mx[i]
        for c, row in enumerate(s):
            rhs[n + c] = self.b[row]
        sol = lu_solve(k, q, rhs)
        if sol is None:
            return None
        y = sol[:n]
        for i in range(r):
            if i in s:
                continue
            size = 0.0
            for j in range(n):
                size += abs(self.a[i * n + j]) * (abs(y[j]) + abs(x[j]))
            size += abs(self.b[i])
            if not (self.slack(i, y) >= -1e-12 * size):
                return None
        top = 1.0
        for li in sol[n:]:
            top = max(top, abs(li))
        if any(li < -1e-12 * top for li in sol[n:]):
            return None
        return list(y)


# -- the callers' wrapper (fit.rs in_metric, optim.rs metric_newton) --------
def in_metric(set_, x, m, stop="rest", kkt="new", info=None):
    y = set_.project_metric(x, m, stop, kkt, info)
    if y is None:
        y = set_.project(x, stop, kkt)
        if info is not None:
            info["path"] = "euclid"
    if set_.holds(y, 1e-12):
        return y
    if info is not None:
        info["pushed"] = True
    return set_.project(y, stop, kkt)


# -- garch's sets (fit.rs) ----------------------------------------------------
MARGIN = 1e-4
D_MAX = 1.0 - 1e-4
NU_LO, NU_HI, LAM_LIM = 2.05, 300.0, 0.99


def garch_set(floor):
    return HalfSpaces([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, -1, -1], [floor, 0, 0, -(1.0 - MARGIN)], 3)


def gjr_set(floor):
    return HalfSpaces(
        [1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, -1, -0.5, -1],
        [floor, 0, 0, 0, -(1.0 - MARGIN)], 4)


def figarch_set(floor):
    return HalfSpaces(
        [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, -2, -1, 0, 0, 0, 0, 1, 0, 1, 1, -1],
        [floor, 0, 0, -D_MAX, -1.0, 0, 0], 4)


def ab_set():
    return HalfSpaces([1, 0, 0, 1, -1, -1], [0, 0, -(1.0 - MARGIN)], 2)


def egarch_set():
    return HalfSpaces(
        [0, 1, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, -1],
        [0, -1, -1, -1, 0, -(1.0 - MARGIN)], 4)


def set_of(vol, q, floor):
    base = {"garch": garch_set, "gjr": gjr_set, "figarch": figarch_set}[vol](floor) if vol != "egarch" else egarch_set()
    if q == 0:
        return base
    n = base.n + q
    a = []
    for i in range(base.rows()):
        a.extend(base.row(i))
        a.extend([0.0] * q)
    b = list(base.b)
    if vol != "egarch":
        for i in range(q):
            a.extend([1.0 if j == base.n + i else 0.0 for j in range(n)])
            b.append(0.0)
    return HalfSpaces(a, b, n)


def with_shape(set_, m):
    n = set_.n + m
    a = []
    for i in range(set_.rows()):
        a.extend(set_.row(i))
        a.extend([0.0] * m)
    b = list(set_.b)
    rng = [(NU_LO, NU_HI), (-LAM_LIM, LAM_LIM)]
    for j in range(m):
        lo, hi = rng[j]
        for sign, bound in ((1.0, lo), (-1.0, -hi)):
            row = [0.0] * n
            row[set_.n + j] = sign
            a.extend(row)
            b.append(bound)
    return HalfSpaces(a, b, n)
