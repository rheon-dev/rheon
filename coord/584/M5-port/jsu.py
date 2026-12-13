# Port of johnson_su.rs + fit4.rs (3d174eac1)
import numpy as np, math
np.seterr(all='ignore')
from trusted import *
LM_95 = 5.1383807853214485; START_SE = 0.25; MAX_NEWTON = 64; MIN_STEP = 2.0**-30
LO = math.log(0.25); HI = math.log(100.0); DELTA_START = 2.0
HALF_LN_TAU = 0.9189385332046727

def transform(y, th):
    lam = float(np.exp(th[1])); dl = float(np.exp(th[3])); z = (y - th[0]) / lam
    s = np.arcsinh(z); u = th[2] + dl * s; r = 1.0 / np.sqrt(1.0 + z * z)
    return z, s, u, r, lam, dl
def logpdf(y, th):
    z, s, u, r, lam, dl = transform(y, th)
    return th[3] - th[1] - 0.5 * np.log1p(z * z) - 0.5 * u * u - HALF_LN_TAU
def scores(y, th):
    z, s, u, r, lam, dl = transform(y, th)
    g = -z / (1 + z * z) - u * dl * r
    return np.array([-g / lam, -z * g - 1.0, -u, 1.0 - dl * s * u])
def observed(y, th):
    z, s, u, r, lam, dl = transform(y, th)
    g = -z / (1 + z * z) - u * dl * r
    gz = -(1 - z * z) / (1 + z * z) ** 2 - dl * dl * r * r + u * dl * z * r ** 3
    h = dl * s + u
    H = np.array([[gz / lam ** 2, (z * gz + g) / lam, dl * r / lam, dl * r * h / lam],
                  [0, z * g + z * z * gz, z * dl * r, z * dl * r * h],
                  [0, 0, -1.0, -dl * s],
                  [0, 0, 0, -dl * s * h]])
    H = H + np.triu(H, 1).T
    return -H
def expected_info(th):
    lam = float(np.exp(th[1])); dl = float(np.exp(th[3])); gam = th[2]
    if not (np.isfinite(lam) and lam > 0): return np.full((4,4), np.nan)
    h = min(0.5 * dl, 0.5); n = math.ceil(9.0 / h)
    u = np.arange(-n, n + 1) * h
    wt = np.exp(-0.5 * u * u)
    w = (u - gam) / dl
    e = np.exp(-np.abs(w)); e2 = e * e
    th_ = (1 - e2) / (1 + e2) * np.sign(w); sech = 2 * e / (1 + e2)
    a = th_ + dl * u
    sc = np.stack([sech * a, th_ * a - 1.0, -u, 1.0 - dl * w * u])
    M = (sc * wt) @ sc.T / wt.sum()
    S = np.diag([1 / lam, 1, 1, 1])
    return S @ M @ S

class Moments:
    """EwDiag(1) + third_fourth, Kish."""
    def __init__(self): self.w = 0.0; self.m = 0.0; self.c2 = 0.0; self.c3 = 0.0; self.c4 = 0.0; self.w2 = 0.0
    def decay(self, lam): self.w2 *= lam * lam
    def learn(self, x, lam, w):
        wn = lam * self.w + w; a = lam * self.w / wn; b = w / wn; d = x - self.m
        ab = a * b; d2 = d * d
        c4 = a * self.c4 - 4 * ab * d * self.c3 + 6 * ab * b * d2 * self.c2 + ab * d2 * d2 * (a ** 3 + b ** 3)
        c3 = a * self.c3 - 3 * ab * d * self.c2 + ab * d2 * d * (a * a - b * b)
        self.c2 = a * self.c2 + ab * d2; self.c3 = c3; self.c4 = c4; self.m += b * d; self.w = wn; self.w2 += w * w
    def lm(self):
        n = self.w * self.w / self.w2
        s = self.c3 / self.c2 ** 1.5; k = self.c4 / self.c2 ** 2 - 3
        return n * (s * s / 6 + max(k, 0) ** 2 / 24)

class JsuFit:
    def __init__(self, moved=False, radius2=TRUST_RADIUS2, start_delta=DELTA_START, radius_fn=None, start_fn=None, temper=False):
        self.temper = temper; self.fs = []
        self.mom = Moments(); self.theta = None; self.moved = moved; self.radius2 = radius2; self.start_delta = start_delta
        self.radius_fn = radius_fn; self.start_fn = start_fn; self.rows = []
    def bounds(self):
        return np.array([-np.inf, -np.inf, -np.inf, LO]), np.array([np.inf, np.inf, np.inf, HI])
    def try_start(self):
        m = self.mom
        if not (m.c2 > 0): return False
        if self.start_fn is not None:
            th = self.start_fn(m)
        else:
            x = math.exp(2.0 / self.start_delta ** 2)
            th = np.array([m.m, 0.5 * math.log(2 * m.c2 / (x - 1)), 0.0, math.log(self.start_delta)])
        info = expected_info(th)
        col = solve_free(info * m.w, np.array([0, 1.0, 0, 0]), [True, True, False, False])
        if col is None: return False
        se2 = col[1] * m.w2 / m.w
        if not (0 < se2 <= START_SE ** 2): return False
        self.theta = th; self.info = info; self.tr = Trusted(th, self.radius2, self.radius_fn)
        return True
    def step(self, y, w=1.0, lam=1.0):
        m = self.mom
        m.decay(lam)
        if self.theta is not None: self.tr.decay(lam)
        w_before = lam * m.w
        m.learn(y, lam, w)
        if self.theta is None:
            self.try_start(); return
        theta = self.theta
        f = 1.0
        if self.temper and self.tr.w > 0:
            lo, hi = self.bounds()
            r = stat_in(self.tr.g, self.tr.w, self.info, self.tr.w, theta, lo, hi)
            if r is not None and r[0] > 0:
                B = m.w2 / max(m.w, 1e-300) * CHI2_95[r[1] - 1]
                # w2/w is the Kish factor after the row's moments; close enough for the experiment
                f = min(1.0, B / r[0])
        self.fs.append(f)
        prior = self.info * (w_before * f); metric = self.info * (w_before * f + w)
        ll = logpdf(y, theta); sc = scores(y, theta)
        cur = theta.copy()
        value = lambda ll, c: w * ll - 0.5 * (c - theta) @ prior @ (c - theta)
        val = value(ll, cur)
        for _ in range(MAX_NEWTON):
            gr = w * sc - prior @ (cur - theta)
            held = (cur[3] <= LO and gr[3] <= 0) or (cur[3] >= HI and gr[3] >= 0)
            st = solve_free(metric, gr, [True, True, True, not held])
            if st is None: break
            dec = st @ gr
            if np.isnan(dec) or 0.5 * dec <= 1e-15 * w: break
            t = 1.0; moved = False
            while t >= MIN_STEP:
                c = cur + t * st; c[3] = min(max(c[3], LO), HI)
                llc = logpdf(y, c); scc = scores(y, c)
                if np.isfinite(llc) and np.all(np.isfinite(scc)):
                    v = value(llc, c)
                    if v > val:
                        cur = c; val = v; ll = llc; sc = scc; moved = True; break
                t *= 0.5
            if not moved: break
        info = expected_info(cur)
        if not np.all(np.isfinite(info)):
            cur = theta.copy(); info = self.info; sc = scores(y, theta)
        d = cur - theta
        mv = (self.tr.w * info, self.tr.w * self.info) if self.moved else None
        curv = observed(y, cur)
        self.theta = cur; self.info = info
        self.tr.take(d, w, sc, curv, cur, info, mv)
    def verdict(self):
        if self.theta is None: return "nc"
        lo, hi = self.bounds()
        if not converged_in(self.tr.g, self.tr.w, self.info, self.mom.w, self.mom.w2, self.theta, lo, hi): return "nc"
        return "id" if self.mom.lm() > LM_95 else "su"
    def guard_ratio(self):
        lo, hi = self.bounds()
        if self.tr.w <= 0: return None
        r = stat_in(self.tr.g, self.tr.w, self.info, self.mom.w, self.theta, lo, hi)
        if r is None: return None
        return r[0] / (self.mom.w2 / self.mom.w * CHI2_95[r[1] - 1])
    def exact_ratio(self, ys, om):
        lo, hi = self.bounds()
        G = np.zeros(4)
        z, s, u, r, lam, dl = transform(ys, self.theta)
        g = -z / (1 + z * z) - u * dl * r
        S = np.stack([-g / lam, -z * g - 1.0, -u, 1.0 - dl * s * u])
        G = S @ om
        W = om.sum(); w2 = (om ** 2).sum()
        r = stat_in(G, W, self.info, W, self.theta, lo, hi)
        if r is None: return None
        return r[0] / (w2 / W * CHI2_95[r[1] - 1])
