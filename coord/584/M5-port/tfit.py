# Port of student_t.rs + t_fit.rs (3d174eac1)
import numpy as np, math
from scipy import special
from trusted import *
np.seterr(all='ignore')
ETA_SERIES = 1/32; U_SERIES = 1e-2; ETA_MAX = 1.0; WALD_95 = 2.705543454095404; START_SE = 0.25; MAX_NEWTON = 64; MIN_STEP = 2.0**-30
A_SERIES = [-0.25,0,0.125,0,-0.25,0,1.0625,0,-7.75,0,86.375,0,-1365.25,0,29049.03125,0,-800572.75,0,27741322.625,0]
IEE_SERIES = [3.5,-13.0,39.5,-119.0,363.5,-1101.0,3279.5,-9763.0,29523.5,-89609.0,265719.5,-778047.0,2391483.5,-7639237.0,21523359.5,-50159771.0,193710243.5,-1135957185.0,1743392199.5,20741464265.0]
C_SERIES = [0,-0.25,0,0.041666666666666664,0,-0.05,0,0.15178571428571427,0,-0.8611111111111112,0,7.8522727272727275,0,-105.01923076923077,0,1936.6020833333334,0,-47092.51470588235,0,1460069.6118421052]
HALF_LN_TAU = 0.9189385332046728
def horner(c, x):
    acc = 0.0
    for k in reversed(c): acc = acc * x + k
    return acc
def log_norm(eta):
    if eta < ETA_SERIES: return horner(C_SERIES, eta) - HALF_LN_TAU
    nu = 1/eta; return -special.betaln(0.5*nu, 0.5) - 0.5*math.log(nu)
def log_density(z, eta):
    q = z*z; u = eta*q
    l = np.where(u == 0, 1.0, np.log1p(u)/np.where(u == 0, 1, u))
    return log_norm(eta) - 0.5*(1+eta)*q*l
def score_const(eta):
    if eta < ETA_SERIES: return horner(A_SERIES, eta)
    nu = 1/eta; d = 0.5*(special.digamma(0.5*(nu+1)) - special.digamma(0.5*nu)) - 0.5*eta
    return -nu*nu*d
def score_const_deriv(eta):
    if eta < ETA_SERIES:
        acc = 0.0
        for k in range(len(A_SERIES)-1, 0, -1): acc = acc*eta + k*A_SERIES[k]
        return acc
    nu = 1/eta; nu2 = nu*nu
    dpsi = special.digamma(0.5*(nu+1)) - special.digamma(0.5*nu)
    dtri = special.polygamma(1, 0.5*(nu+1)) - special.polygamma(1, 0.5*nu)
    return nu2*(nu*dpsi + 0.25*nu2*dtri - 0.5)
def scores(z, eta):
    z = np.asarray(z, float); q = z*z; u = eta*q; r = 1/(1+u)
    s_loc = (1+eta)*z*r; s_ln = (1+eta)*q*r - 1
    g = np.zeros_like(u)
    for k in range(15, 1, -1):
        c = (k-1)/k; g = g*u + (c if k % 2 == 0 else -c)
    quart_series = 0.5*q*q*g
    quart_closed = 0.5*(np.log1p(u) - u*r)/eta/eta if eta > 0 else quart_series
    quart = np.where(u < U_SERIES, quart_series, quart_closed)
    s_eta = score_const(eta) + quart - 0.5*q*r
    return np.array([s_loc, s_ln, s_eta])
def observed_info(z, eta):
    q = z*z; u = eta*q; r = 1/(1+u); r2 = r*r; e1 = 1+eta
    if u < U_SERIES:
        h = 0.0
        for k in range(18, 2, -1):
            c = (k-1)*(k-2)/(2*k); h = h*u + (c if k % 2 == 0 else -c)
        cube = q*q*q*h
    else:
        cube = (0.5*u*u*r2 + u*r - math.log1p(u))/(eta**3)
    return [e1*r2*(1-u), 2*e1*z*r2, z*r2*(q-1), 2*e1*q*r2, q*r2*(q-1), -score_const_deriv(eta) - cube - 0.5*q*q*r2]
def expected_info(eta):
    a = 1+3*eta
    if eta < ETA_SERIES: iee = horner(IEE_SERIES, eta)
    else:
        nu = 1/eta; nu2 = nu*nu
        iee = nu2*nu2*(0.25*(special.polygamma(1, 0.5*nu) - special.polygamma(1, 0.5*(nu+1))) - (nu+5)/(2*nu*(nu+1)*(nu+3)))
    return [(1+eta)/a, 2/a, 2/((1+eta)*a), iee]
def full(p): return np.array([[p[0],p[1],p[2]],[p[1],p[3],p[4]],[p[2],p[4],p[5]]])
def info_at(w, th):
    i0,i1,i2,i3 = expected_info(th[2]); s2 = math.exp(2*th[1])
    return full([w*i0/s2, 0, 0, w*i1, w*i2, w*i3])
def eval_(y, th):
    loc, ln_s, eta = th
    s = float(np.exp(ln_s)); z = (y-loc)/s
    g = scores(z, eta); j = observed_info(z, eta)
    ll = float(log_density(z, eta)) - ln_s
    gg = np.array([g[0]/s, g[1], g[2]], float)
    obs = full([j[0]/(s*s), j[1]/s, j[2]/s, j[3], j[4], j[5]])
    if not (np.isfinite(ll) and np.all(np.isfinite(gg)) and np.all(np.isfinite(obs))): return None
    return ll, gg, obs
def scores_many(ys, th):
    s = math.exp(th[1]); g = scores((ys-th[0])/s, th[2]); return np.array([g[0]/s, g[1], g[2]])
def chol_solve(m, b, free):
    idx = [i for i,f in enumerate(free) if f]
    sub = m[np.ix_(idx, idx)]
    try:
        L = np.linalg.cholesky(sub)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(L)): return None
    x = np.zeros(3); x[idx] = np.linalg.solve(sub, b[idx])
    return x if np.all(np.isfinite(x)) else None

class TFit:
    def __init__(self, start="moment", radius2=TRUST_RADIUS2, buffered_rows=None):
        from jsu import Moments
        self.mom = Moments(); self.theta = None; self.radius2 = radius2; self.start = start; self.buf = []; self.started_at = None
    def bounds(self):
        return np.array([-np.inf, -np.inf, 0.0]), np.array([np.inf, np.inf, ETA_MAX])
    def try_start(self):
        m = self.mom
        if not (m.c2 > 0): return False
        kurt = m.c4/(m.c2*m.c2) - 3
        if not np.isfinite(kurt): return False
        eta = kurt/(4*kurt+6) if kurt > 0 else 0.0
        th = np.array([m.m, 0.5*math.log(m.c2*(1-2*eta)), eta])
        info = info_at(m.w, th)
        det = info[1,1]*info[2,2] - info[1,2]**2
        se2 = info[2,2]/det * m.w2/m.w
        if not (se2 <= START_SE**2): return False
        if self.start == "moment":
            self.theta = th; self.tr = Trusted(th, self.radius2)
        else:
            # buffered start: the weighted maximum of the buffered rows, by scipy, the trusted sums exact there
            from scipy import optimize, stats
            ys = np.array([b[0] for b in self.buf]); ws = np.array([b[1] for b in self.buf])
            def neg(p):
                eta = min(max(p[2], 1e-9), 1.0)
                return -float(np.sum(ws*(log_density((ys-p[0])/math.exp(p[1]), eta) - p[1])))
            x0 = [np.median(ys), math.log(max(np.median(np.abs(ys-np.median(ys))), 1e-12)*1.4826), 0.2]
            best = None
            for st in (x0, list(th)):
                res = optimize.minimize(neg, st, method="Nelder-Mead", options={"xatol":1e-10,"fatol":1e-12,"maxiter":20000})
                if best is None or res.fun < best.fun: best = res
            th = np.array([best.x[0], best.x[1], min(max(best.x[2], 0.0), 1.0)])
            self.theta = th; self.tr = Trusted(th, self.radius2)
            G = scores_many(ys, th) @ ws
            C = sum(w*eval_(y, th)[2] for y, w in self.buf)
            self.tr.g = G; self.tr.c = C; self.tr.w = float(ws.sum())
            self.buf = None
        return True
    def step(self, y, w=1.0, lam=1.0):
        m = self.mom
        m.decay(lam)
        if self.theta is not None: self.tr.decay(lam)
        w_before = lam*m.w
        m.learn(y, lam, w)
        if self.theta is None:
            if self.buf is not None: self.buf = [(a, b*lam) for a, b in self.buf] + [(y, w)]
            if self.try_start(): self.started_at = True
            return
        theta = self.theta
        e = eval_(y, theta)
        if e is None: return
        h = info_at(w_before, theta)
        cur = theta.copy()
        value = lambda ll, c: w*ll - 0.5*(c-theta) @ h @ (c-theta)
        val = value(e[0], cur); stationary = False
        for _ in range(MAX_NEWTON):
            gr = w*e[1] - h @ (cur-theta)
            free = [True, True, True]
            if (cur[2] <= 0 and gr[2] <= 0) or (cur[2] >= ETA_MAX and gr[2] >= 0): free[2] = False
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
                c = cur + t*st; c[2] = min(max(c[2], 0.0), ETA_MAX)
                ec = eval_(y, c)
                if ec is not None:
                    v = value(ec[0], c)
                    if v > val: cur = c; val = v; e = ec; moved = True; break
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
    def verdict(self):
        if self.theta is None: return "nc"
        lo, hi = self.bounds()
        if not converged_in(self.tr.g, self.tr.w, info_at(1.0, self.theta), self.mom.w, self.mom.w2, self.theta, lo, hi): return "nc"
        kish = self.mom.w2/self.mom.w; info = info_at(self.mom.w, self.theta)
        det = info[1,1]*info[2,2] - info[1,2]**2
        var = info[1,1]/det*kish
        return "id" if (self.theta[2]**2 > WALD_95*var and var > 0) else "su"
    def guard_ratio(self):
        lo, hi = self.bounds()
        if self.tr.w <= 0: return None
        r = stat_in(self.tr.g, self.tr.w, info_at(1.0, self.theta), self.mom.w, self.theta, lo, hi)
        if r is None: return None
        return r[0]/(self.mom.w2/self.mom.w*CHI2_95[r[1]-1])
    def exact_ratio(self, ys, om):
        lo, hi = self.bounds()
        G = scores_many(ys, self.theta) @ om
        W = om.sum(); w2 = (om**2).sum()
        r = stat_in(G, W, info_at(1.0, self.theta), W, self.theta, lo, hi)
        if r is None: return None
        return r[0]/(w2/W*CHI2_95[r[1]-1])
