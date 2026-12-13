# Port of nig.rs (3d174eac1) on the generic Fit4 of jsu.py's scheme
import numpy as np, math
from scipy import special
from trusted import *
from jsu import Moments, LM_95, START_SE, MAX_NEWTON, MIN_STEP
np.seterr(all='ignore')
LN_PI = 1.1447298858494002; CUT = 50.0; ZETA_START = 2.0
NLO = math.log(0.01); NHI = math.log(1e4)
GL_X, GL_W = np.polynomial.legendre.leggauss(10)

def shape(th):
    b = th[2]; zeta = float(np.exp(th[3])); a = math.hypot(zeta, b)
    return a, b, zeta, math.asinh(b / zeta)
def standard(x, a, b, zeta, tau0):
    q = np.hypot(1.0, x); t = a * q
    k0e = special.k0e(t); k1e = special.k1e(t)
    r = -k0e / k1e - 1.0 / t
    sh = np.sinh(0.5 * (np.arcsinh(x) - tau0))
    ll = math.log(a) - LN_PI + np.log(k1e) - np.log(q) - 2.0 * zeta * sh * sh
    d = a * r * x / q - x / (q * q) + b
    return ll, d, 1.0 / a + q * r
def nat_logpdf(y, th):
    a, b, zeta, tau0 = shape(th); x = (y - th[0]) / np.exp(th[1])
    return standard(x, a, b, zeta, tau0)[0] - th[1]
def nat_scores(y, th):
    a, b, zeta, tau0 = shape(th); s = float(np.exp(th[1])); x = (y - th[0]) / s
    _, d, aa = standard(x, a, b, zeta, tau0)
    return np.array([-d / s, -1.0 - x * d, aa * b / a + x, zeta * (aa * zeta / a + 1.0) + 0 * x])
def nat_info(th):
    a, b, zeta, tau0 = shape(th); s = float(np.exp(th[1]))
    half = math.acosh(1.0 + CUT / zeta); panel = min(2.0 / math.sqrt(zeta), 1.0)
    lo, hi = tau0 - half, tau0 + half
    n = max(math.ceil((hi - lo) / panel), 1); width = (hi - lo) / n
    mids = lo + (np.arange(n) + 0.5) * width
    tau = (mids[:, None] + 0.5 * width * GL_X[None, :]).ravel(); wt = np.tile(GL_W, n)
    k1 = special.k1e(a * np.cosh(tau)); shh = np.sinh(0.5 * (tau - tau0))
    m = wt * (a / math.pi) * k1 * np.exp(-2.0 * zeta * shh * shh)
    x = np.sinh(tau)
    _, d, aa = standard(x, a, b, zeta, tau0)
    sc = np.stack([-d, -1.0 - x * d, aa * b / a + x, zeta * (aa * zeta / a + 1.0)])
    M = (sc * m) @ sc.T / m.sum()
    S = np.diag([1 / s, 1, 1, 1])
    return S @ M @ S
def to_scipy(phi, mean=True):
    sh, ch = math.sinh(phi[2]), math.cosh(phi[2])
    ln_s = phi[1] + 0.5 * phi[3] - math.log(ch)
    loc = phi[0] - math.exp(ln_s) * sh if mean else phi[0]
    return np.array([loc, ln_s, math.exp(phi[3]) * sh, phi[3]])
def jac(phi, mean=True):
    sh, ch = math.sinh(phi[2]), math.cosh(phi[2]); zeta = math.exp(phi[3]); s = math.exp(to_scipy(phi, mean)[1])
    loc = [1.0, -s * sh, -s / ch, -0.5 * s * sh] if mean else [1.0, 0, 0, 0]
    return np.array([loc, [0, 1.0, -sh / ch, 0.5], [0, 0, zeta * ch, zeta * sh], [0, 0, 0, 1.0]])

class NigFam:
    LO, HI = NLO, NHI
    @staticmethod
    def eval(y, phi):
        try:
            th = to_scipy(phi)
        except OverflowError:
            return None
        if not np.all(np.isfinite(th)): return None
        ll = nat_logpdf(y, th); g = nat_scores(y, th); sc = jac(phi).T @ g
        if not (np.isfinite(ll) and np.all(np.isfinite(sc))): return None
        return float(ll), sc
    @staticmethod
    def info(phi):
        try:
            th = to_scipy(phi); J = jac(phi)
        except OverflowError:
            return None
        I = J.T @ nat_info(th) @ J
        return I if np.all(np.isfinite(I)) else None
    @staticmethod
    def curvature(y, phi, info): return info
    @staticmethod
    def start(loc, var): return np.array([loc, 0.5 * math.log(var), 0.0, math.log(ZETA_START)])
    @staticmethod
    def scores_many(ys, phi):
        th = to_scipy(phi); return jac(phi).T @ nat_scores(ys, th)

import jsu as J
class JsuFam:
    LO, HI = J.LO, J.HI
    @staticmethod
    def eval(y, th):
        ll = J.logpdf(y, th); sc = J.scores(y, th)
        if not (np.isfinite(ll) and np.all(np.isfinite(sc))): return None
        return float(ll), sc
    @staticmethod
    def info(th):
        I = J.expected_info(th); return I if np.all(np.isfinite(I)) else None
    @staticmethod
    def curvature(y, th, info):
        o = J.observed(y, th); return o if np.all(np.isfinite(o)) else info
    @staticmethod
    def start(loc, var):
        x = math.exp(2.0 / J.DELTA_START ** 2)
        return np.array([loc, 0.5 * math.log(2 * var / (x - 1)), 0.0, math.log(J.DELTA_START)])
    @staticmethod
    def scores_many(ys, th):
        z, s, u, r, lam, dl = J.transform(ys, th); g = -z / (1 + z * z) - u * dl * r
        return np.stack([-g / lam, -z * g - 1.0, -u, 1.0 - dl * s * u])

class Fit4:
    def __init__(self, fam, moved=False, radius2=TRUST_RADIUS2, step_cap=None):
        self.F = fam; self.mom = Moments(); self.theta = None; self.moved = moved; self.radius2 = radius2; self.step_cap = step_cap
    def bounds(self):
        return np.array([-np.inf, -np.inf, -np.inf, self.F.LO]), np.array([np.inf, np.inf, np.inf, self.F.HI])
    def try_start(self):
        m = self.mom
        if not (m.c2 > 0): return False
        th = self.F.start(m.m, m.c2); info = self.F.info(th)
        if info is None: return False
        col = solve_free(info * m.w, np.array([0, 1.0, 0, 0]), [True, True, False, False])
        if col is None: return False
        se2 = col[1] * m.w2 / m.w
        if not (0 < se2 <= START_SE ** 2): return False
        self.theta = th; self.info = info; self.tr = Trusted(th, self.radius2)
        return True
    def step(self, y, w=1.0, lam=1.0):
        F = self.F; m = self.mom
        m.decay(lam)
        if self.theta is not None: self.tr.decay(lam)
        w_before = lam * m.w
        m.learn(y, lam, w)
        if self.theta is None:
            self.try_start(); return
        theta = self.theta
        e = F.eval(y, theta)
        if e is None: return
        ll, sc = e
        prior = self.info * w_before; metric = self.info * (w_before + w)
        cur = theta.copy()
        value = lambda ll, c: w * ll - 0.5 * (c - theta) @ prior @ (c - theta)
        val = value(ll, cur)
        for _ in range(MAX_NEWTON):
            gr = w * sc - prior @ (cur - theta)
            held = (cur[3] <= F.LO and gr[3] <= 0) or (cur[3] >= F.HI and gr[3] >= 0)
            st = solve_free(metric, gr, [True, True, True, not held])
            if st is None: break
            dec = st @ gr
            if np.isnan(dec) or 0.5 * dec <= 1e-15 * w: break
            t = 1.0; moved = False
            while t >= MIN_STEP:
                c = cur + t * st; c[3] = min(max(c[3], F.LO), F.HI)
                ec = F.eval(y, c)
                ok = ec is not None
                if ok and self.step_cap is not None:
                    # the candidate must stay inside the cap by the information at BOTH ends
                    ic = F.info(c)
                    dd = c - theta
                    ok = ic is not None and dd @ ic @ dd <= self.step_cap and dd @ self.info @ dd <= self.step_cap
                if ok:
                    v = value(ec[0], c)
                    if v > val:
                        cur = c; val = v; ll, sc = ec; moved = True; break
                t *= 0.5
            if not moved: break
        info = F.info(cur)
        if info is None:
            cur = theta.copy(); info = self.info; ll, sc = F.eval(y, theta)
        d = cur - theta
        mv = (self.tr.w * info, self.tr.w * self.info) if self.moved else None
        curv = F.curvature(y, cur, info)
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
        G = self.F.scores_many(ys, self.theta) @ om
        W = om.sum(); w2 = (om ** 2).sum()
        r = stat_in(G, W, self.info, W, self.theta, lo, hi)
        if r is None: return None
        return r[0] / (w2 / W * CHI2_95[r[1] - 1])
