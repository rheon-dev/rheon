"""Written-out recursions (numpy), independent of the library, for the review.
mode: 'old'   2.2.0: slope (l'-l)/s at weight w, V'=lam V + w (s>0), ties hold the textbook trend
      'ws'    builder: V' = lam V + w s, b' = (lam V b + w moved)/(lam V + w s)
      'clock' reviewer: V' = lam V + s,   b' = (lam V b + moved)/(lam V + s)   (weight enters through the level's move only)
      'int'   clock, with the step's own decay integrated: adds (1-lam^s)/r in place of s
"""
import numpy as np

def lam(s, h):
    return 1.0 if np.isinf(h) else 0.5 ** (s / h)

def holt(s, y, w=None, hl=50.0, thl=None, mode="ws", linefit=True, ret_state=False, switch=None):
    n, k = y.shape
    thl = 4 * hl if thl is None else thl
    w = np.ones(n) if w is None else w
    level = np.zeros(k); trend = np.zeros(k)
    W = np.zeros(k); V = np.zeros(k)
    S0 = np.zeros(k); A = np.zeros(k); Q = np.zeros(k)
    pred = np.full((n, k), np.nan)
    L = np.full((n, k), np.nan); B = np.full((n, k), np.nan)
    seen = False; since = 0.0
    r_b = np.log(2) / thl if np.isfinite(thl) else 0.0
    for i in range(n):
        wi = w[i]; yi = y[i]
        if not seen:
            if wi > 0:
                level = yi.copy(); W[:] = wi; S0[:] = wi; seen = True
            continue
        si = since + s[i]
        p = level + trend * si
        pred[i] = p; L[i] = level; B[i] = trend
        if not (wi > 0):
            since = si; continue
        since = 0.0
        e = yi - p
        ll, lb = lam(si, hl), lam(si, thl)
        held = ll * W
        g_t = wi / (held + wi) if np.isfinite(hl) else np.zeros(k)
        A_prev = A.copy()
        if linefit:
            aged = A + si
            S0n = S0 + wi
            A = S0 * aged / S0n
            Q = Q + S0 * wi * aged * aged / S0n
            S0 = S0n
            with np.errstate(divide="ignore", invalid="ignore"):
                g_f = np.where(Q > 0, wi / S0 + wi * A * A / Q, wi / S0)
                h_f = np.where(Q > 0, wi * A / Q, 0.0)
        else:
            g_f = np.zeros(k); h_f = np.zeros(k)
        g = np.maximum(g_f, g_t)
        prev = level
        level = p + g * e
        W = held + wi
        if switch is not None and i >= switch[0] and mode != switch[1]:
            # a state that counted slopes by rows, put on the clock at the first learned row after the load
            mode = switch[1]
            span = 2 * A_prev
            seen_ = -np.expm1(-r_b * span) if r_b > 0 else 1.0
            if switch[2] == "step":      # reviewer: from the clock the fit has seen and this step; no weight read
                unit = (si / -np.expm1(-r_b * si)) if si > 0 else 1.0 / r_b
                V = np.where(V > 0, seen_ * unit, 0.0)
            elif switch[2] == "builder":  # builder's on_clock, for the w*s form
                share = wi * seen_ / np.where(V > 0, V, 1.0)
                units = np.where((share < 1) & (share > 2.2e-16), V * -np.log1p(-np.minimum(share, 0.999999)), np.minimum(wi, V) * seen_)
                V = np.where(V > 0, units / r_b, 0.0)
        hb = lb * V
        with np.errstate(divide="ignore", invalid="ignore"):
            if mode == "old":
                if si > 0:
                    h_t = wi / (hb + wi) * g / si
                    V = hb + wi
                else:
                    h_t = np.zeros(k)
            elif mode == "ws":
                den = hb + wi * si
                h_t = np.where(den > 0, wi * g / den, 0.0)
                V = den
            elif mode == "ws_hold":
                if si > 0:
                    den = hb + wi * si
                    h_t = wi * g / den
                    V = den
                else:
                    h_t = np.zeros(k)
            elif mode == "clock":
                den = hb + si
                h_t = np.where(den > 0, g / den, 0.0)
                V = den
            elif mode == "int":
                add = -np.expm1(-r_b * si) / r_b if r_b > 0 else si
                den = hb + add
                # the slope over the step counts the decayed clock of the step
                h_t = np.where(den > 0, (add / si if si > 0 else 1.0) * g / den, 0.0)
                V = den
            else:
                raise ValueError(mode)
        if np.isinf(thl):
            h_t = np.zeros(k)
        h = np.maximum(h_f, h_t)
        trend = trend + h * e
    if ret_state:
        return pred, L, B
    return pred

def llt_paths(s, k, r, ql, qb, rng, w=None, b0_sd=0.0):
    """Exact discretisation of dl = b dt + sqrt(ql) dW1, db = sqrt(qb) dW2; y = l + N(0, r/w)."""
    n = len(s)
    l = np.zeros((n, k)); b = np.zeros((n, k))
    lc = np.zeros(k); bc = rng.standard_normal(k) * b0_sd
    for i in range(n):
        si = s[i]
        if si > 0:
            z1, z2, z3 = rng.standard_normal((3, k))
            db = np.sqrt(qb * si) * z1
            within = si * db / 2 + np.sqrt(qb * si**3 / 12) * z2
            lc = lc + bc * si + within + np.sqrt(ql * si) * z3
            bc = bc + db
        l[i] = lc; b[i] = bc
    ww = np.ones(n) if w is None else w
    y = l + np.sqrt(r / np.maximum(ww, 1e-300))[:, None] * rng.standard_normal((n, k))
    return l, b, y

def kf(s, y, r, ql, qb, w=None, P0=(1e6, 1e2), ret_state=False):
    """Exact filter; returns the forecast of each row's level from the rows before it."""
    n, k = y.shape
    w = np.ones(n) if w is None else w
    x = np.zeros((2, k)); 
    P = np.array([[P0[0], 0.0], [0.0, P0[1]]])
    pred = np.full((n, k), np.nan); L = np.full((n, k), np.nan); B = np.full((n, k), np.nan)
    for i in range(n):
        si = s[i]
        L[i] = x[0]; B[i] = x[1]
        F = np.array([[1.0, si], [0.0, 1.0]])
        Qm = np.array([[ql * si + qb * si**3 / 3, qb * si**2 / 2], [qb * si**2 / 2, qb * si]])
        x = F @ x
        P = F @ P @ F.T + Qm
        pred[i] = x[0]
        if w[i] > 0:
            S = P[0, 0] + r / w[i]
            K = P[:, 0] / S
            x = x + K[:, None] * (y[i] - x[0])[None, :]
            P = P - np.outer(K, P[0, :])
            P = (P + P.T) / 2
    if ret_state:
        return pred, L, B
    return pred

def matched(hl, thl=None):
    """(r, ql, qb) of the local linear trend whose steady gains at step 1 are alpha, alpha*beta (unit innovations)."""
    thl = 4 * hl if thl is None else thl
    a = 1 - 0.5 ** (1 / hl); b = 1 - 0.5 ** (1 / thl)
    return 1 - a, a * a - 2 * a * b + a * a * b, (a * b) ** 2

def clocks(name, n, rng):
    if name == "even": return np.ones(n)
    if name == "uniform": return rng.uniform(0.5, 1.5, n)
    if name == "lognormal": return rng.lognormal(-0.5, 1.0, n)
    if name == "poisson": return rng.exponential(1.0, n)
    if name == "poisson_ms": 
        t = np.round(np.cumsum(rng.exponential(1.0, n)), 3); return np.diff(t, prepend=0.0)
    if name == "poisson_int":   # integer stamps, about 3 rows a stamp: many ties
        t = np.floor(np.cumsum(rng.exponential(1/3, n))); return np.diff(t, prepend=0.0)
    if name == "bursty": return np.maximum(rng.gamma(0.3, 1 / 0.3, n), 1e-9)
    if name == "gamma2": return rng.gamma(2.0, 0.5, n)
    if name == "pareto":  # heavy tail of long gaps
        x = rng.pareto(1.5, n) + 0.01; return x / x.mean()
    if name == "sessions":  # dense trading, then an overnight gap
        s = rng.exponential(0.2, n); s[::500] = 300.0; return s
    if name == "twoscale":  # a fifth of rows 0.01 after the last
        return np.where(rng.random(n) < 0.2, 0.01, 1.2475)
    raise ValueError(name)

def rms(p, truth, skip):
    d = (p[skip:] - truth[skip:])
    return float(np.sqrt(np.nanmean(d * d)))
