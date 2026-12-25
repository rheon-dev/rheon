"""A Python port of PLAN 981 as built at refs/vm/fix-holt (bf0bd1c60).

One regression's sums: k features (their variances only: `worst` reads no
co-moment), one target, the target's cross-moment with each feature; a ring of
snapshots, one a learned row; no decay (f = 1), which is where the fault is.

Ported from:
  window/rebase.rs   loss, ByWeight, shares, variance, weight_left, worst,
                     mean_left, unproven, stays, Guard, rebase, start_over
  window.rs          subtract_diag (READ and not), rounding_floor
  gaps/rebase.rs     Acc::loss, Acc::stays, moves_with_a_slot, AccSnap::less
  ewcov.rs           TargetMoments::learn / truncated_into, comp.rs steps
  gaps.rs            Cross::learn / truncated_into, Acc::window_into's zeros

Not ported: the Kish sums' pairs (q is a plain sum here), decay, late rows'
absorb, the solve.  `mend=False` is 2.2.0's window (no test, no rebuild).
"""
import math
from collections import deque

EPS = 2.0 ** -52
HALFD = 2.0 ** 26
EMPTY = 1e-12
TINY = 5e-324
NONE, HALF, ALL = 0, 1, 2
SHORT = 16


def rfloor(t):
    return 64.0 * max(EPS * t, TINY)


def clamp(v):
    return 0.0 if v <= 0.0 else v


def loss(before, left, rows):
    if not (math.isfinite(before) and before > HALFD * left):
        return NONE
    if left <= max(rows, 64) * EPS * before:
        return ALL
    return HALF


def weight_left(w, w_old):
    l = w - w_old
    return l if (l > EMPTY * w and math.isfinite(l)) else 0.0


def shares(w, w_old):
    l = weight_left(w, w_old)
    return (w_old / l, w / l) if l > 0.0 else None


def variance(sh, c, c_old, d):
    ratio, g = sh
    before = g * c
    left = before - ratio * c_old - ratio * g * d * d
    return before, clamp(left)


def stays(sh, c, c_old, d):
    ratio, g = sh
    q = HALFD / 4.0
    before, left = variance(sh, c, c_old, d)
    apart = ratio * d
    return before + 2.0 * g * apart * apart <= q * left and 2.0 * g <= q


def by_weight(g, rows, all_, w, q, keeps=True):
    n = float(rows)
    if q is None:
        inverse = 0.0
    elif keeps:
        inverse = (q / w) / w
    else:
        inverse = 1.0 / n if n else 0.0
    heavier = max(g * n / max(all_, 1), 1.0)
    spread = 0.0 if (rows <= 1 or 1.0 - inverse <= rfloor(g)) else 1.0 - inverse
    return heavier, spread


def bw_loss(bw, before, left, rows):
    heavier, spread = bw
    try:
        l = left / spread
    except ZeroDivisionError:
        l = math.nan if left == 0.0 else math.inf
    return loss(before / heavier, l, rows)


def mean_left(sh, m, m_old, before, rows):
    ratio, g = sh
    terms = math.sqrt(rows * before) + g * abs(m) + ratio * abs(m_old)
    return m - ratio * (m_old - m), rfloor(terms)


def unproven(value, rounding):
    return HALF if rounding > abs(value) / HALFD else NONE


def add(hi, lo, s):
    y = s + lo
    t = hi + y
    return t, y - (t - hi)


def step_toward(hi, lo, x, d, a, b):
    if a < EPS:
        hi, lo = x, 0.0
        if a > 0.0:
            hi, lo = add(hi, lo, -(a * d))
        return hi, lo
    return add(hi, lo, b * d)


def resolved(d, x, m):
    return 0.0 if abs(d) <= 8.0 * EPS * max(abs(x), abs(m)) else d


class Feat:
    __slots__ = ("w", "m", "lo", "v", "rows", "q", "runx", "start")

    def __init__(self):
        self.w = self.m = self.lo = self.v = self.q = 0.0
        self.rows = 0
        self.runx = 0.0
        self.start = None

    def update(self, x, w):
        if w > 0.0:
            self.rows += 1
            if self.start is None or self.runx != x:
                self.runx, self.start = x, self.rows
        w_new = self.w + w
        if w_new <= 0.0:
            return
        a = self.w / w_new
        b = w / w_new
        d = (x - self.m) - self.lo
        r = resolved(d, x, self.m)
        ab = a * b * r
        self.v = a * self.v + ab * r
        if b > 0.0:
            self.m, self.lo = step_toward(self.m, self.lo, x, d, a, b)
        self.w = w_new
        self.q += w * w

    def snap(self):
        return [self.w, self.m, self.v, self.rows, self.q]


def feat_subtract(now, old, read, held=None):
    """subtract_diag: now, old = [w, m, v, rows, q]; (w, mean, cen, q) or None."""
    w_now, m, v, rows, q = now
    w_old = old[0]
    w = w_now - w_old
    if w <= EMPTY * w_now or not math.isfinite(w) or not (rows > old[3]):
        return None
    ratio, g = w_old / w, w_now / w
    d = old[1] - m
    mean = m - ratio * d
    c = clamp(g * v - ratio * old[2] - ratio * g * d * d)
    terms = g * v + ratio * old[2]
    level = ratio * g * abs(d) * (abs(m) + abs(old[1]))
    if read and c <= rfloor(terms + level):
        c = 0.0
    if held is not None:
        mean, c = held, 0.0
    return w, mean, c, q - old[4]


class Reg:
    """k features, one target, a hard window of `n` rows, every row a snapshot."""

    def __init__(self, k, n, mend=True, guard=True, floor_target_in_less=True,
                 closed_both=False, fix_runs=False, fix_snap=False, forget=None, carry=False, fix_proof=False):
        # the review's proposals, off by default (the branch as built):
        #   fix_runs: the target keeps a run, as each feature does
        #   fix_snap: a rebuild writes a column the test could not tell from
        #             one held at its last value as held at that value
        # forget: a function of the row; where true the runs are forgotten
        #         after the row, as after a row learned late
        self.fix_runs, self.fix_snap, self.forget = fix_runs, fix_snap, forget
        self.yrun, self.ystart = 0.0, None
        # carry (the review's proposal): the scale each column's sums were last
        # rebuilt from, in sum form, while a snapshot that rebuild wrote is in
        # the ring. It is state. The test reads the larger of it and today's.
        self.carry = carry
        # fix_proof: a column the runs know moved within the window, whose mean's
        # rounding is past its level's 2^-26, has lost its digits: start over
        self.fix_proof = fix_proof
        self.cs_f, self.cs_y, self.cs_left = [0.0] * k, 0.0, 0
        self.k, self.n = k, n
        self.mend, self.use_guard = mend, guard
        self.floor_tm = floor_target_in_less
        self.closed_both = closed_both
        self.f = [Feat() for _ in range(k)]
        # target moments, cross
        self.wj = 0.0
        self.nj = 0
        self.ty = [0.0, 0.0, 0.0, 0.0]            # mean, lo, var, q
        self.mj = [0.0] * k
        self.mjlo = [0.0] * k
        self.my = 0.0
        self.mylo = 0.0
        self.c = [0.0] * k
        self.ring = deque()                       # (stamp, snap)
        self.emptied = False
        self.g_safe, self.g_left = False, 0
        self.events = []                          # (row, kind)
        self.tests = 0
        self.passes = 0                           # snapshots touched by rebases
        self.t = 0

    # -- snapshots --------------------------------------------------------
    def snapshot(self):
        return {
            "f": [f.snap() for f in self.f],
            "wj": self.wj, "nj": self.nj,
            "ty": list(self.ty),
            "mj": list(self.mj), "my": self.my, "c": list(self.c),
        }

    def held(self, i, old_rows):
        f = self.f[i]
        if f.start is not None and f.start <= old_rows + 1:
            return f.runx
        return None

    def yheld(self, old_nj):
        if self.fix_runs and self.ystart is not None and self.ystart <= old_nj + 1:
            return self.yrun
        return None

    # -- the window's view (Acc::window_into) -------------------------------
    def view(self):
        if not self.ring:
            return None
        old = self.ring[0][1]
        out = {"fm": [], "fv": [], "w": 0.0}
        for i, f in enumerate(self.f):
            cut = feat_subtract(f.snap(), old["f"][i], True, self.held(i, old["f"][i][3]))
            if cut is None:
                out["fm"].append(math.nan)
                out["fv"].append(math.nan)
            else:
                out["w"] = cut[0]
                out["fm"].append(cut[1])
                out["fv"].append(cut[2])
        per = None
        w = self.wj - old["wj"]
        if w > EMPTY * self.wj and math.isfinite(w) and self.nj > old["nj"]:
            per = (old["wj"] / w, self.wj / w)
        out["wj"] = w if per else 0.0
        if per is None:
            out["ym"] = out["yv"] = math.nan
            out["c"] = [math.nan] * self.k
            return out
        ratio, g = per
        mean, lo, var, _ = self.ty
        omean, olo, ovar, _ = old["ty"]
        d = (omean - mean) + (olo - lo)
        out["ym"] = mean + (lo - ratio * d)
        v = clamp(g * var - ratio * ovar - ratio * g * d * d)
        terms = g * var + ratio * ovar
        out["yv"] = 0.0 if v <= rfloor(terms) else v
        yh = self.yheld(old["nj"])
        if yh is not None:
            out["ym"], out["yv"] = yh, 0.0
        dy = old["my"] - self.my
        cs = []
        for i in range(self.k):
            dz = old["mj"][i] - self.mj[i]
            ci = g * self.c[i] - ratio * old["c"][i] - ratio * g * dz * dy
            if out["fv"][i] == 0.0 or out["yv"] == 0.0:
                ci = 0.0
            cs.append(ci)
        out["c"] = cs
        out["mjv"] = [self.mj[i] - ratio * (old["mj"][i] - self.mj[i]) for i in range(self.k)]
        out["myv"] = self.my - ratio * dy
        if yh is not None:
            out["myv"] = yh
        return out

    # -- the test (Acc::loss) ----------------------------------------------
    def loss(self, old):
        worst = NONE
        # the Gram's features: window::rebase::worst
        f0 = self.f[0]
        sh = shares(f0.w, old["f"][0][0])
        if sh is not None and f0.rows > old["f"][0][3]:
            of = [variance(sh, f.v, old["f"][i][2], old["f"][i][1] - f.m)
                  for i, f in enumerate(self.f)]
            wr = weight_left(f0.w, old["f"][0][0])
            eff = [max(b, self.cs_f[i] / wr) if (self.carry and self.cs_left > 0) else b for i, (b, l) in enumerate(of)]
            if any(loss(e, l, 0) != NONE for e, (b, l) in zip(eff, of)):
                all_ = f0.rows
                rows = all_ - old["f"][0][3]
                w = f0.w - old["f"][0][0]
                q = f0.q - old["f"][0][4]
                bw = by_weight(sh[1], rows, all_, w, q)
                for i, f in enumerate(self.f):
                    if self.held(i, old["f"][i][3]) is not None:
                        continue
                    before, left = of[i]
                    new_drop = bw_loss(bw, before, left, rows) != NONE
                    before = eff[i]
                    l = bw_loss(bw, before, left, rows)
                    if l == ALL:
                        if f.start is None:
                            l = NONE
                        else:
                            x = f.runx
                            mean, rounding = mean_left(sh, f.m, old["f"][i][1], before, rows)
                            if abs(mean - x) > rounding + rfloor(abs(x)):
                                l = ALL
                            else:
                                l = unproven(x, rounding)
                                if self.fix_proof and l == HALF:
                                    l = ALL
                    if l == HALF and not new_drop:
                        l = NONE
                    worst = max(worst, l)
        # the target
        sh = shares(self.wj, old["wj"])
        if sh is not None and self.nj > old["nj"] and self.yheld(old["nj"]) is None:
            ratio, g = sh
            mean, lo, var, q = self.ty
            omean, olo, ovar, oq = old["ty"]
            d = (omean - mean) + (olo - lo)
            before, left = variance(sh, var, ovar, d)
            raw = before
            if self.carry and self.cs_left > 0:
                before = max(before, self.cs_y / weight_left(self.wj, old["wj"]))
            if loss(before, left, 0) != NONE:
                rows = self.nj - old["nj"]
                w = self.wj - old["wj"]
                bw = by_weight(g, rows, self.nj, w, q - oq)
                l = bw_loss(bw, before, left, rows)
                if l == ALL and not self.moves_with_a_slot(old, sh, before, rows):
                    m, rounding = mean_left(sh, mean, omean, before, rows)
                    l = unproven(m, rounding)
                    if self.fix_proof and self.fix_runs and self.ystart is not None:
                        l = ALL if unproven(self.yrun, rounding) == HALF else NONE
                if l == HALF and bw_loss(bw, raw, left, rows) == NONE:
                    l = NONE
                worst = max(worst, l)
        return worst

    def moves_with_a_slot(self, old, sh, before, rows):
        ratio, g = sh
        dy = old["my"] - self.my
        for i in range(self.k):
            v = clamp(self.f[i].v)
            if self.carry and self.cs_left > 0:
                v = max(v, self.cs_f[i] / self.f[i].w)
            dz = old["mj"][i] - self.mj[i]
            left = g * self.c[i] - ratio * old["c"][i] - ratio * g * dz * dy
            terms = g * abs(self.c[i]) + ratio * abs(old["c"][i])
            my = abs(self.my) + abs(old["my"])
            mz = abs(self.mj[i]) + abs(old["mj"][i])
            level = ratio * g * (abs(dz) * my + abs(dy) * mz)
            whole = math.sqrt(g * v) * math.sqrt(before) + terms + level
            if abs(left) > max(rows, 64) * EPS * whole:
                return True
        return False

    def stays(self, mid):
        for i, f in enumerate(self.f):
            if not f.rows > mid["f"][i][3]:
                return False
            sh = shares(f.w, mid["f"][i][0])
            if sh is None or not stays(sh, f.v, mid["f"][i][2], mid["f"][i][1] - f.m):
                return False
        if not self.nj > mid["nj"]:
            return False
        sh = shares(self.wj, mid["wj"])
        if sh is None:
            return False
        mean, lo, var, _ = self.ty
        omean, olo, ovar, _ = mid["ty"]
        return stays(sh, var, ovar, (omean - mean) + (olo - lo))

    # -- AccSnap::less -----------------------------------------------------
    def less(self, snap, base):
        per = shares(snap["wj"], base["wj"]) if snap["nj"] > base["nj"] else None
        for i in range(self.k):
            s = snap["f"][i]
            cut = feat_subtract(s, base["f"][i], False)
            if cut is None:
                s[0], s[1], s[2], s[4] = 0.0, 0.0, 0.0, 0.0
            else:
                s[0], s[1], s[2], s[4] = cut
        wj = weight_left(snap["wj"], base["wj"]) if per else 0.0
        if per is None:
            snap["ty"] = [0.0, 0.0, 0.0, 0.0]
            snap["mj"] = [0.0] * self.k
            snap["my"] = 0.0
            snap["c"] = [0.0] * self.k
        else:
            ratio, g = per
            mean, lo, var, q = snap["ty"]
            omean, olo, ovar, oq = base["ty"]
            d = (omean - mean) + (olo - lo)
            v = clamp(g * var - ratio * ovar - ratio * g * d * d)
            terms = g * var + ratio * ovar
            if self.floor_tm and v <= rfloor(terms):
                v = 0.0
            snap["ty"] = [mean + (lo - ratio * d), 0.0, v, q - oq]
            dy = base["my"] - snap["my"]
            c, mj = [], []
            for i in range(self.k):
                dz = base["mj"][i] - snap["mj"][i]
                c.append(g * snap["c"][i] - ratio * base["c"][i] - ratio * g * dz * dy)
                mj.append(snap["mj"][i] - ratio * dz)
            snap["c"], snap["mj"] = c, mj
            snap["my"] = snap["my"] - ratio * dy
        snap["wj"] = wj

    # -- mend_window -------------------------------------------------------
    def mend_window(self):
        if self.use_guard and self.g_safe and self.g_left > 0 and not (self.carry and self.cs_left > 0):
            return
        if not self.ring:
            return
        old = self.ring[0][1]
        if old["f"][0][0] == 0.0 and old["wj"] == 0.0:
            return
        self.tests += 1
        l = self.loss(old)
        if l == NONE:
            if self.use_guard and self.g_left == 0 and len(self.ring) >= SHORT and not (self.carry and self.cs_left > 0):
                half = len(self.ring) // 2
                self.g_safe = self.stays(self.ring[half][1])
                self.g_left = half + 1
            return
        if l == HALF:
            if self.carry:
                if self.cs_left == 0:
                    self.cs_f, self.cs_y = [0.0] * self.k, 0.0
                for i, f in enumerate(self.f):
                    sh = shares(f.w, old["f"][i][0])
                    if sh is not None:
                        b, _ = variance(sh, f.v, old["f"][i][2], old["f"][i][1] - f.m)
                        self.cs_f[i] = max(self.cs_f[i], b * weight_left(f.w, old["f"][i][0]))
                sh = shares(self.wj, old["wj"])
                if sh is not None:
                    b, _ = variance(sh, self.ty[2], old["ty"][2], (old["ty"][0] - self.ty[0]) + (old["ty"][1] - self.ty[1]))
                    self.cs_y = max(self.cs_y, b * weight_left(self.wj, old["wj"]))
                self.cs_left = len(self.ring)
            v = self.view()
            edge = self.snapshot_copy(old)
            # fix_snap: which columns the sums cannot tell from held at their last value
            snap_f, snap_y = [False] * self.k, False
            if self.fix_snap:
                for i, f in enumerate(self.f):
                    sh = shares(f.w, old["f"][i][0])
                    if sh is None or f.start is None:
                        continue
                    before, _ = variance(sh, f.v, old["f"][i][2], old["f"][i][1] - f.m)
                    rows = f.rows - old["f"][i][3]
                    mean, rounding = mean_left(sh, f.m, old["f"][i][1], before, rows)
                    snap_f[i] = abs(mean - f.runx) <= rounding + rfloor(abs(f.runx))
                sh = shares(self.wj, old["wj"])
                if sh is not None and self.fix_runs and self.ystart is not None:
                    mean, lo, var, _ = self.ty
                    omean, olo, ovar, _ = old["ty"]
                    before, _ = variance(sh, var, ovar, (omean - mean) + (olo - lo))
                    m_, rounding = mean_left(sh, mean, omean, before, self.nj - old["nj"])
                    snap_y = abs(m_ - self.yrun) <= rounding + rfloor(abs(self.yrun))
            for i, f in enumerate(self.f):
                if not math.isnan(v["fm"][i]):
                    cut = feat_subtract(f.snap(), old["f"][i], True, self.held(i, old["f"][i][3]))
                    f.w, f.m, f.v, f.q = cut
                    f.lo = 0.0
                    if self.fix_snap and f.v == 0.0 and snap_f[i]:
                        f.m = f.runx
            if v["wj"] > 0.0:
                self.wj = v["wj"]
                self.ty = [v["ym"], 0.0, v["yv"], self.ty[3] - old["ty"][3]]
                self.c = list(v["c"])
                self.mj = list(v["mjv"])
                self.mjlo = [0.0] * self.k
                self.my, self.mylo = v["myv"], 0.0
                if self.fix_snap and v["yv"] == 0.0 and snap_y:
                    self.ty[0] = self.yrun
                    self.my = self.yrun
            for _, s in self.ring:
                self.less(s, edge)
            self.passes += len(self.ring)
            self.g_safe, self.g_left = False, 0
            self.events.append((self.t, "rebase"))
        else:
            for f in self.f:
                f.w = f.m = f.lo = f.v = f.q = 0.0
            self.wj = 0.0
            self.ty = [0.0, 0.0, 0.0, 0.0]
            self.mj = [0.0] * self.k
            self.mjlo = [0.0] * self.k
            self.my = self.mylo = 0.0
            self.c = [0.0] * self.k
            stamp = self.ring[0][0]
            self.ring.clear()
            self.ring.append((stamp, self.snapshot()))
            self.emptied = True
            self.cs_f, self.cs_y, self.cs_left = [0.0] * self.k, 0.0, 0
            self.g_safe, self.g_left = False, 0
            self.events.append((self.t, "start_over"))

    @staticmethod
    def snapshot_copy(s):
        return {
            "f": [list(x) for x in s["f"]], "wj": s["wj"], "nj": s["nj"],
            "ty": list(s["ty"]), "mj": list(s["mj"]), "my": s["my"], "c": list(s["c"]),
        }

    # -- one learned row -----------------------------------------------------
    def step(self, x, y, w=1.0):
        """Returns the window's view read before the row is learned."""
        t = self.t
        # settle: trim what has left the window at this row's stamp
        while len(self.ring) > 1 and not self.emptied:
            age = t - self.ring[0][0]
            left = age > self.n if self.closed_both else age >= self.n
            if not left:
                break
            self.ring.popleft()
            self.cs_left = max(self.cs_left - 1, 0)
            self.g_left = max(self.g_left - 1, 0)
        v = self.view()
        if self.emptied:
            v = None
        if w > 0.0 and self.mend:
            self.mend_window()
        if self.emptied:
            self.ring.clear()
            self.emptied = False
        self.ring.append((t, self.snapshot()))
        # learn
        for i, f in enumerate(self.f):
            f.update(x[i], w)
        w_new = self.wj + w
        a, b = self.wj / w_new, w / w_new
        mean, lo, var, q = self.ty
        d = (y - mean) - lo
        r = resolved(d, y, mean)
        var = a * var + a * b * r * r
        mean, lo = step_toward(mean, lo, y, d, a, b)
        self.ty = [mean, lo, var, q + w * w]
        dy = (y - self.my) - self.mylo
        ab_dy = a * b * dy
        for i in range(self.k):
            u = (x[i] - self.mj[i]) - self.mjlo[i]
            self.c[i] = a * self.c[i] + ab_dy * u
            if a < EPS:
                self.mj[i], self.mjlo[i] = step_toward(self.mj[i], self.mjlo[i], x[i], u, a, b)
            else:
                self.mj[i], self.mjlo[i] = add(self.mj[i], self.mjlo[i], b * u)
        self.my, self.mylo = step_toward(self.my, self.mylo, y, dy, a, b)
        self.wj = w_new
        self.nj += 1
        if self.ystart is None or self.yrun != y:
            self.yrun, self.ystart = y, self.nj
        if self.forget is not None and self.forget(self.t):
            self.ystart = None
            for f in self.f:
                f.start = None
        self.t += 1
        return v


class Exact:
    """The exact window sums of the rows a view holds, in integers."""
    S = 300

    def __init__(self, n, k):
        self.n, self.k = n, k
        self.rows = deque()
        self.sx = [0] * k
        self.sxx = [0] * k
        self.sxy = [0] * k
        self.sy = 0
        self.syy = 0

    @classmethod
    def to_int(cls, v):
        f = v * 2.0 ** 0
        m, e = math.frexp(f)
        return int(m * 2 ** 53) << (cls.S + e - 53) if cls.S + e - 53 >= 0 else int(m * 2 ** 53) >> -(cls.S + e - 53)

    def clear(self):
        self.rows.clear()
        self.sx = [0] * self.k
        self.sxx = [0] * self.k
        self.sxy = [0] * self.k
        self.sy = self.syy = 0

    def push(self, x, y):
        xi = [self.to_int(v) for v in x]
        yi = self.to_int(y)
        self.rows.append((xi, yi))
        for i in range(self.k):
            self.sx[i] += xi[i]
            self.sxx[i] += xi[i] * xi[i]
            self.sxy[i] += xi[i] * yi
        self.sy += yi
        self.syy += yi * yi

    def pop(self):
        xi, yi = self.rows.popleft()
        for i in range(self.k):
            self.sx[i] -= xi[i]
            self.sxx[i] -= xi[i] * xi[i]
            self.sxy[i] -= xi[i] * yi
        self.sy -= yi
        self.syy -= yi * yi

    def stats(self):
        """(var_x[i], cov_xy[i], var_y), population, as floats from exact ratios."""
        n = len(self.rows)
        if n == 0:
            return None
        from fractions import Fraction as Fr
        sc = Fr(1, 2 ** (2 * self.S))
        vx = [float(Fr(n * self.sxx[i] - self.sx[i] ** 2, n * n) * sc) for i in range(self.k)]
        cxy = [float(Fr(n * self.sxy[i] - self.sx[i] * self.sy, n * n) * sc) for i in range(self.k)]
        vy = float(Fr(n * self.syy - self.sy ** 2, n * n) * sc)
        return vx, cxy, vy


def run(xs, ys, n, ws=None, check_from=None, **kw):
    """Feed a stream; return the model and, per row from `check_from`, the
    view and the exact sums of the rows it holds."""
    k = len(xs[0])
    m = Reg(k, n, **kw)
    ex = Exact(n, k)
    out = []
    both = kw.get("closed_both", False)
    cap = n + 1 if both else n
    for t in range(len(xs)):
        while len(ex.rows) > 0 and len(ex.rows) >= cap:
            ex.pop()
        before = len(m.events)
        w = 1.0 if ws is None else ws[t]
        v = m.step(xs[t], ys[t], w)
        if check_from is not None and t >= check_from and v is not None:
            out.append((t, v, ex.stats(), len(ex.rows)))
        if len(m.events) > before and m.events[-1][1] == "start_over":
            ex.clear()
        ex.push(xs[t], ys[t])
    return m, out
