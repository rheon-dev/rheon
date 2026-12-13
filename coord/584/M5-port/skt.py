# Port of skew_t.rs + skewt_fit.rs (3d174eac1)
import numpy as np, math
from trusted import *
import tfit as T
np.seterr(all='ignore')
ETA_MAX = 1/2.05; LAM_MAX = 0.99; WALD2_95 = 5.1383807853214485; START_SE = 0.25; MAX_STEPS = 64; MIN_STEP = 2.0**-30

class Shape:
    def __init__(s, eta, lam):
        s.eta = eta; s.lam = lam; s.v = 1 - 2*eta; ln_v = math.log1p(-2*eta)
        s.c = math.exp(T.log_norm(eta) - 0.5*ln_v); s.phi = s.c*s.v/(1-eta)
        s.a = 4*lam*s.phi; s.b = math.sqrt(1 + 3*lam*lam - s.a*s.a); s.kappa = math.sqrt(s.v)
        s.ln_bk = math.log(s.b) - 0.5*ln_v
    def log_density(s, z):
        x = s.b*z + s.a; q = np.where(x < 0, 1 - s.lam, 1 + s.lam)
        return s.ln_bk + T.log_density(x/q/s.kappa, s.eta)
    def derivs(s):
        eta, lam, a, b = s.eta, s.lam, s.a, s.b; v, u = s.v, 1 - eta
        dl = T.score_const(eta) - 1/v + 1/u
        dl2 = T.score_const_deriv(eta) - 2/(v*v) + 1/(u*u)
        phi_e = s.phi*dl; phi_ee = s.phi*(dl*dl + dl2)
        a_e, a_l = 4*lam*phi_e, 4*s.phi; a_ee, a_el = 4*lam*phi_ee, 4*phi_e
        b2 = b*b; b2_e, b2_l = -2*a*a_e, 6*lam - 2*a*a_l
        b2_ee = -2*(a_e*a_e + a*a_ee); b2_el = -2*(a_l*a_e + a*a_el); b2_ll = 6 - 2*a_l*a_l
        lnb_1 = lambda x: x/(2*b2)
        lnb_2 = lambda xy, x, y: xy/(2*b2) - x*y/(2*b2*b2)
        b3 = b2*b
        r_1 = lambda ax, bx: ax/b - a*bx/(2*b3)
        r_2 = lambda axy, ax, ay, bxy, bx, by: axy/b - (ax*by + ay*bx)/(2*b3) - a*bxy/(2*b3) + 3*a*bx*by/(4*b3*b2)
        return dict(r_eta=r_1(a_e, b2_e), r_lam=r_1(a_l, b2_l), lnb_eta=lnb_1(b2_e), lnb_lam=lnb_1(b2_l),
                    r_ee=r_2(a_ee, a_e, a_e, b2_ee, b2_e, b2_e), r_el=r_2(a_el, a_e, a_l, b2_el, b2_e, b2_l), r_ll=r_2(0.0, a_l, a_l, b2_ll, b2_l, b2_l),
                    lnb_ee=lnb_2(b2_ee, b2_e, b2_e), lnb_el=lnb_2(b2_el, b2_e, b2_l), lnb_ll=lnb_2(b2_ll, b2_l, b2_l))
    def row(s, z, d, want_obs=True):
        x = s.b*z + s.a; sg = -1.0 if x < 0 else 1.0; q = 1 + sg*s.lam
        s_cap = s.kappa*q/s.b; tau = x/q/s.kappa
        sl, sln, seta = [float(t) for t in T.scores(tau, s.eta)]
        v = s.v; sx = sl/s_cap
        j = np.array([[1.0, -s.a/s.b, -d['r_eta'], -d['r_lam']], [0, 1.0, -d['lnb_eta'] - 1/v, -d['lnb_lam'] + sg/q], [0, 0, 1.0, 0]])
        g = sx*j[0] + sln*j[1] + seta*j[2]; g[3] += sg/q
        if not want_obs: return g, None
        o = T.observed_info(tau, s.eta)
        om = np.array([[o[0]/(s_cap*s_cap), o[1]/s_cap, o[2]/s_cap], [o[1]/s_cap, o[3], o[4]], [o[2]/s_cap, o[4], o[5]]])
        curv = np.zeros((4, 4))
        curv[1][1] = sx*(s.a/s.b); curv[1][2] = sx*d['r_eta']; curv[1][3] = sx*d['r_lam']
        curv[2][2] = sx*d['r_ee'] + sln*(d['lnb_ee'] + 2/(v*v)); curv[2][3] = sx*d['r_el'] + sln*d['lnb_el']
        curv[3][3] = sx*d['r_ll'] + sln*(d['lnb_ll'] + 1/(q*q)) + 1/(q*q)
        curv = curv + np.triu(curv, 1).T
        return g, curv + j.T @ om @ j
    def scores_many(s, z, d):
        x = s.b*z + s.a; sg = np.where(x < 0, -1.0, 1.0); q = 1 + sg*s.lam
        s_cap = s.kappa*q/s.b; tau = x/q/s.kappa
        sl, sln, seta = T.scores(tau, s.eta); v = s.v; sx = sl/s_cap
        g0 = sx; g1 = sx*(-s.a/s.b) + sln
        g2 = sx*(-d['r_eta']) + sln*(-d['lnb_eta'] - 1/v) + seta
        g3 = sx*(-d['r_lam']) + sln*(-d['lnb_lam'] + sg/q) + sg/q
        return np.array([g0, g1, g2, g3])
    def info(s, d):
        eta, b = s.eta, s.b; one_l2 = 1 - s.lam*s.lam; e3 = (1+eta)/(1+3*eta)
        _, i1, i2, i3 = T.expected_info(eta); v = s.v
        n = np.zeros((4, 4))
        n[0][0] = e3/v*b*b/one_l2; n[0][3] = n[3][0] = 4*s.c*e3*b/one_l2; n[3][3] = 3*e3/one_l2
        n[1][1] = i1; n[1][2] = n[2][1] = i2 - i1/v; n[2][2] = i3 - 2*i2/v + i1/(v*v)
        j = np.array([[1.0, -s.a/b, -d['r_eta'], -d['r_lam']], [0, 1.0, -d['lnb_eta'], -d['lnb_lam']], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])
        return j.T @ n @ j

def ln_sd(th): return th[1] - 0.5*math.log1p(-2*th[2])
def kernelize(A, v, s):
    S = np.diag([1/s, 1, 1, 1]); M = np.eye(4); M[1, 2] = 1/v
    return M.T @ (S @ A @ S) @ M
def info_at(w, th):
    sh = Shape(th[2], th[3]); v = 1 - 2*th[2]
    return w*kernelize(sh.info(sh.derivs()), v, math.exp(ln_sd(th)))
def eval_(y, th):
    loc, _, eta, lam = th; lns = ln_sd(th); v = 1 - 2*eta; s = float(np.exp(lns)); z = (y - loc)/s
    sh = Shape(eta, lam); d = sh.derivs(); g, obs = sh.row(z, d)
    obs = kernelize(obs, v, s); obs[2, 2] -= 2*g[1]/(v*v)
    ll = float(sh.log_density(z)) - lns
    gg = np.array([g[0]/s, g[1], g[2] + g[1]/v, g[3]])
    if not (np.isfinite(ll) and np.all(np.isfinite(gg)) and np.all(np.isfinite(obs))): return None
    return ll, gg, obs
def scores_many(ys, th):
    lns = ln_sd(th); v = 1 - 2*th[2]; s = math.exp(lns); sh = Shape(th[2], th[3]); d = sh.derivs()
    g = sh.scores_many((ys - th[0])/s, d)
    return np.array([g[0]/s, g[1], g[2] + g[1]/v, g[3]])
def chol_solve(m, b, free):
    idx = [i for i, f in enumerate(free) if f]
    sub = m[np.ix_(idx, idx)]
    try: L = np.linalg.cholesky(sub)
    except np.linalg.LinAlgError: return None
    if not np.all(np.isfinite(L)): return None
    x = np.zeros(4); x[idx] = np.linalg.solve(sub, b[idx])
    return x if np.all(np.isfinite(x)) else None

class SkewTFit:
    def __init__(self, radius2=TRUST_RADIUS2, radius_mode="end"):
        from jsu import Moments
        self.mom = Moments(); self.theta = None; self.radius2 = radius2; self.radius_mode = radius_mode
    def bounds(self):
        return np.array([-np.inf, -np.inf, 0.0, -LAM_MAX]), np.array([np.inf, np.inf, ETA_MAX, LAM_MAX])
    def _radius_fn(self):
        mode = self.radius_mode
        if mode == "end": return None
        def fn(theta, anchor, info):
            da = theta - anchor
            ia = info_at(1.0, anchor)
            if mode == "anchor": return da @ ia @ da
            if mode == "mean": return 0.5*(da @ info @ da + da @ ia @ da)
            if mode == "min": return min(da @ info @ da, da @ ia @ da)
            if mode == "none": return 0.0
        return fn
    def try_start(self):
        m = self.mom
        if not (m.c2 > 0): return False
        kurt = m.c4/(m.c2*m.c2) - 3
        if not np.isfinite(kurt): return False
        eta = kurt/(4*kurt + 6) if kurt > 0 else 0.0
        v = 1 - 2*eta
        th = np.array([m.m, 0.5*math.log(m.c2*v), eta, 0.0])
        info = info_at(m.w, th)
        for a in (np.array([0, 1.0, 1/v, 0]), np.array([0, 0, 0, 1.0])):
            col = chol_solve(info, a, [True]*4)
            if col is None: return False
            var = a @ col * m.w2/m.w
            if np.isnan(var) or var > START_SE**2: return False
        self.theta = th; self.tr = Trusted(th, self.radius2, self._radius_fn())
        return True
    def step(self, y, w=1.0, lam=1.0):
        m = self.mom
        m.decay(lam)
        if self.theta is not None: self.tr.decay(lam)
        w_before = lam*m.w
        m.learn(y, lam, w)
        if self.theta is None:
            self.try_start(); return
        theta = self.theta
        e = eval_(y, theta)
        if e is None: return
        h = info_at(w_before, theta)
        cur = theta.copy()
        value = lambda ll, c: w*ll - 0.5*(c - theta) @ h @ (c - theta)
        val = value(e[0], cur); stationary = False
        lo, hi = self.bounds()
        for _ in range(MAX_STEPS):
            gr = w*e[1] - h @ (cur - theta)
            held = lambda vv, l, u, g: (vv <= l and g <= 0) or (vv >= u and g >= 0)
            free = [True, True, not held(cur[2], 0.0, ETA_MAX, gr[2]), not held(cur[3], -LAM_MAX, LAM_MAX, gr[3])]
            x = info_at(1.0, cur)
            m_obs = h + w*e[2]
            m_fish = h + w*x + np.diag(np.maximum(w*(np.diag(e[2]) - np.diag(x)), 0))
            st = chol_solve(m_obs, gr, free)
            if st is None: st = chol_solve(m_fish, gr, free)
            if st is None: break
            dec = st @ gr
            if np.isnan(dec): break
            if 0.5*dec <= 1e-15*w: stationary = True; break
            t = 1.0; moved = False
            while t >= MIN_STEP:
                c = cur + t*st; c[2] = min(max(c[2], 0.0), ETA_MAX); c[3] = min(max(c[3], -LAM_MAX), LAM_MAX)
                ec = eval_(y, c)
                if ec is not None:
                    vv = value(ec[0], c)
                    if vv > val: cur = c; val = vv; e = ec; moved = True; break
                t *= 0.5
            if not moved: break
        d = cur - theta
        score = e[1].copy()
        if not stationary and w > 0: score[0] = (h[0] @ d)/w
        mv = (info_at(self.tr.w, cur), info_at(self.tr.w, theta))
        self.theta = cur
        if getattr(self, 'adapt_k', None):
            self.tr.radius2 = max(0.2, self.adapt_k*CHI2_95[len(cur)-1]*self.mom.w2/self.mom.w**2)
        self.tr.take(d, w, score, e[2], cur, info_at(1.0, cur), mv)
    def conv(self):
        if self.theta is None: return False
        lo, hi = self.bounds()
        return converged_in(self.tr.g, self.tr.w, info_at(1.0, self.theta), self.mom.w, self.mom.w2, self.theta, lo, hi)
    def verdict(self):
        if not self.conv(): return "nc"
        kish = self.mom.w2/self.mom.w; h = info_at(self.mom.w, self.theta)
        ce = chol_solve(h, np.array([0, 0, 1.0, 0]), [True]*4); cl = chol_solve(h, np.array([0, 0, 0, 1.0]), [True]*4)
        if ce is None or cl is None: return "nc"
        vee, vel, vll = ce[2]*kish, 0.5*(ce[3] + cl[2])*kish, cl[3]*kish
        det = vee*vll - vel*vel; eta, lam = self.theta[2], self.theta[3]
        wald = (vll*eta*eta - 2*vel*eta*lam + vee*lam*lam)/det
        return "id" if (det > 0 and wald > WALD2_95) else "su"
    def guard_ratio(self):
        lo, hi = self.bounds()
        if self.tr.w <= 0: return None
        r = stat_in(self.tr.g, self.tr.w, info_at(1.0, self.theta), self.mom.w, self.theta, lo, hi)
        if r is None: return None
        return r[0]/(self.mom.w2/self.mom.w*CHI2_95[r[1] - 1])
    def exact_ratio(self, ys, om):
        lo, hi = self.bounds()
        G = scores_many(ys, self.theta) @ om
        W = om.sum(); w2 = (om**2).sum()
        r = stat_in(G, W, info_at(1.0, self.theta), W, self.theta, lo, hi)
        if r is None: return None
        return r[0]/(w2/W*CHI2_95[r[1] - 1])

def hansen_rvs(n, df, lam, rng):
    """Hansen's skewed t draws by its quantile (two-piece t of variance 1)."""
    from scipy import stats
    sh = Shape(1/df, lam); u = rng.uniform(size=n)
    kap = sh.kappa; lo_, hi_ = 1 - lam, 1 + lam
    x = np.where(u < 0.5*lo_, lo_*kap*stats.t.ppf(np.minimum(u/lo_, 0.5), df), -hi_*kap*stats.t.ppf(np.minimum((1 - u)/hi_, 0.5), df))
    return (x - sh.a)/sh.b
