"""The level's weight under a known start: the author's W = A/u against 2.2.0, other readings and the exact filter. numpy only.
Clock in mean steps of the rows; the start stands `first` before the first row (the library's one clock unit, in mean steps).
Every array is (rows, series): each series has its own clock and weights."""
import numpy as np

def matched(hl, thl=None):
    thl = 4 * hl if thl is None else thl
    a = 1 - 0.5 ** (1 / hl); b = 1 - 0.5 ** (1 / thl)
    return 1 - a, a * a - 2 * a * b + a * a * b, (a * b) ** 2

def settled(r, ql, qb, w=1.0, it=20000):
    """Posterior covariance of the exact filter on unit steps at weight w, settled."""
    P = np.array([[1.0, 0.0], [0.0, 1e-3]])
    F = np.array([[1.0, 1.0], [0.0, 1.0]]); Q = np.array([[ql + qb / 3, qb / 2], [qb / 2, qb]])
    for _ in range(it):
        P = F @ P @ F.T + Q
        K = P[:, 0] / (P[0, 0] + r / w)
        P = P - np.outer(K, P[0]); P = (P + P.T) / 2
    return P

def truth(s, w_rel, r, ql, qb, P0, rng):
    """s[0] is the first row's step from the start. Returns true level before noise, y, and the start handed over."""
    n, k = s.shape
    L = np.linalg.cholesky(P0)
    z = rng.standard_normal((2, k)); err = L @ z
    l = np.zeros(k); b = np.zeros(k)
    given = (l + err[0], b + err[1])          # the start: the truth and a settled filter's error
    lv = np.empty((n, k))
    for i in range(n):
        si = s[i]
        z1, z2, z3 = rng.standard_normal((3, k))
        db = np.sqrt(qb * si) * z1
        l = l + b * si + si * db / 2 + np.sqrt(qb * si**3 / 12) * z2 + np.sqrt(ql * si) * z3
        b = b + db
        lv[i] = l
    y = lv + np.sqrt(r / np.maximum(w_rel, 1e-300)) * rng.standard_normal((n, k))
    return lv, y, given

def exact(s, y, w_rel, r, ql, qb, P0, given):
    n, k = s.shape
    l, b = given[0].copy(), given[1].copy()
    pll = np.full(k, P0[0, 0]); plb = np.full(k, P0[0, 1]); pbb = np.full(k, P0[1, 1])
    out = np.empty((n, k))
    for i in range(n):
        si = s[i]
        l = l + b * si
        pll, plb, pbb = (pll + 2 * si * plb + si * si * pbb + ql * si + qb * si**3 / 3,
                         plb + si * pbb + qb * si * si / 2, pbb + qb * si)
        out[i] = l
        wi = w_rel[i]; live = wi > 0
        S = pll + r / np.where(live, wi, 1.0)
        kl = np.where(live, pll / S, 0.0); kb = np.where(live, plb / S, 0.0)
        e = y[i] - l
        l = l + kl * e; b = b + kb * e
        pll, plb, pbb = pll - kl * pll, plb - kl * plb, pbb - kb * plb
    return out

def holt_known(s, y, w, hl, given, form, thl=None, load=None, order_stat=False):
    """A known start, no season, no damping. The trend's weight is the decayed clock (saturated at its first learned step).
    form: 'rel'      2.2.0: W starts at 1/(1-lam^first step), then W' = lam W + w
          'Au'       the author's: W' = A'/u'
          'onestep'  W settled at the first step between two learned rows (w/(1-lam^s)), the first row at the fixed gain
          'Au_prev'  a weighted mean against the rate of the rows before: g = w/(lam*A/u + w); the first row as 'Au'
    load=(row, how): run 'rel' to that row, then go on as 'Au' with u = A/W ('AW') or u = 1 - lam^T ('T')."""
    n, k = s.shape
    thl = 4 * hl if thl is None else thl
    rl, rb = np.log(2) / hl, np.log(2) / thl
    l, b = given[0].copy(), given[1].copy()
    W = np.full(k, np.nan); A = np.zeros(k); u = np.zeros(k); T = np.zeros(k)
    V = np.full(k, np.nan)
    since = np.zeros(k)
    seen_two = np.zeros(k, bool)
    out = np.empty((n, k))
    cur = "rel" if load else form
    for i in range(n):
        if load and i == load[0]:
            cur = "Au"
            with np.errstate(invalid="ignore", divide="ignore"):
                u = np.where(np.isfinite(W) & (W > 0), A / W, 0.0) if load[1] == "AW" else -np.expm1(-rl * T)
        si = since + s[i]
        L = l + b * si
        out[i] = L
        wi = w[i]; live = wi > 0
        since = np.where(live, 0.0, si)
        sl = np.where(live, si, 0.0); ws = np.where(live, wi, 0.0)
        lam = np.exp(-rl * sl); lamb = np.exp(-rb * sl)
        T2 = T + sl; A2 = lam * A + ws; u2 = 1 - lam * (1 - u)
        with np.errstate(invalid="ignore", divide="ignore"):
            if cur == "rel":
                held = np.where(np.isnan(W), 1 / (1 - lam), W)
                W2 = lam * held + ws
                g = ws / W2
            elif cur == "Au":
                g = ws * u2 / A2; W2 = A2 / u2
            elif cur == "Au_prev":
                first = A == 0
                g = np.where(first, u2, ws / (lam * A / np.where(u > 0, u, 1.0) + ws)); W2 = ws / np.where(g > 0, g, 1.0)
            elif cur == "onestep":
                first = A == 0
                setc = (~first) & np.isnan(W) & (sl > 0)
                held = np.where(setc, ws / (1 - lam), W)       # settled at this step and weight
                W2 = np.where(first, np.nan, lam * held + ws)
                W2 = np.where(setc, held, W2)
                g = np.where(first, 1 - lam, np.where(np.isnan(W2), 0.0, ws / np.where(np.isnan(W2), 1.0, W2)))
        g = np.where(live, np.nan_to_num(g), 0.0)
        ln = L + g * (y[i] - L)
        # the trend: the level's move over the decayed clock, the weight saturated at the first learned step
        with np.errstate(invalid="ignore", divide="ignore"):
            Vh = np.where(np.isnan(V), sl / (1 - lamb), V)
            den = lamb * Vh + sl
            bn = np.where(den > 0, (lamb * Vh * b + (ln - l)) / den, b)
        upd = live
        b = np.where(upd, np.nan_to_num(bn, nan=0.0) * 1.0, b)
        V = np.where(upd & (den > 0), den, V)
        l = np.where(upd, ln, L if False else l)
        W = np.where(upd, W2, W); A = np.where(upd, A2, A); u = np.where(upd, u2, u); T = np.where(upd, T2, T)
    return out

def ratios(p, kfp, lv, bands=((0, 10), (10, 50), (50, 200), (200, 1200))):
    return [float(np.sqrt(np.mean((p[a:b] - lv[a:b])**2) / np.mean((kfp[a:b] - lv[a:b])**2))) for a, b in bands if a < len(p)]
