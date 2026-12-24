"""A known start read as 'a fit of this kind that has run long on rows like these': the handover of a long-run fit.
Burn-in: the same stream, B rows, through the weighted-mean recursion (W' = lam W + w from nothing; the trend's weight the decayed clock).
At the handover its level and trend are given as the known start; the reference is that fit going on with its own W ('never stopped').
Each reading of the start must find W again. Ratios of rms forecast error to the never-stopped fit's, rows 1-10 / 11-50 / 51-200 / 201-1200,
then the never-stopped fit's own ratio to the exact filter's."""
import sys, numpy as np
sys.path.insert(0, "/Users/hgilde/rheon/.claude/coord/fable-holt-review/sim")
from level import matched
B, N, K = 1500, 1200, 400

def run(s, y, w, hl, first, form, B=B, thl=None, load=None, first_weight=None):
    """s, y, w: (B+N, K). Returns forecasts of rows B.. for the reading `form` ('ref' = never stopped)."""
    thl = 4 * hl if thl is None else thl
    rl, rb = np.log(2) / hl, np.log(2) / thl
    n, k = s.shape
    l = y[0].copy(); b = np.zeros(k); W = w[0].copy(); V = np.zeros(k); since = np.zeros(k)
    out = np.empty((n - B, k))
    A = np.zeros(k); u = np.zeros(k); T = np.zeros(k); Wk = np.full(k, np.nan); Vk = np.full(k, np.nan)
    cur = None
    for i in range(1, n):
        si = since + s[i]
        fixed = i >= B and form != "ref"
        if i == B and fixed:
            si = np.full(k, first)          # the start is read as standing `first` before its first row
            cur = "rel" if load else form
        if load and i == B + load[0]:
            cur = form
            with np.errstate(invalid="ignore", divide="ignore"):
                uaw = np.where(np.isfinite(Wk) & (Wk > 0), A / Wk, 0.0); ut = -np.expm1(-rl * T)
                u = uaw if load[1] == "AW" else (ut if load[1] == "T" else np.maximum(uaw, ut))
                Wk = np.where(u > 0, A / np.where(u > 0, u, 1.0), np.inf)
                if form in ("held", "heldcap"): Wk = np.where(u < 1, (np.where(u > 0, A / np.where(u > 0, u, 1.0), np.inf) - A) / np.where(u < 1, 1 - u, 1.0), 0.0)
                u = np.clip(u, 0.0, 1.0)
        L = l + b * si
        if i >= B: out[i - B] = L
        wi = w[i]; live = wi > 0
        since = np.where(live, 0.0, si)
        sl = np.where(live, si, 0.0); ws = np.where(live, wi, 0.0)
        lam = np.exp(-rl * sl); lamb = np.exp(-rb * sl)
        with np.errstate(invalid="ignore", divide="ignore"):
            if not fixed:
                W2 = lam * W + ws; g = ws / W2
                den = lamb * V + sl
            else:
                T2 = T + sl; A2 = lam * A + ws; u2 = 1 - lam * (1 - u)
                if cur == "rel":
                    held = np.where(np.isnan(Wk), 1 / (1 - lam), Wk); W2 = lam * held + ws; g = ws / W2
                elif cur == "Au":
                    g = ws * u2 / A2; W2 = A2 / u2
                elif cur == "Au_prev":      # a weighted mean against the settled weight the rows before give
                    first_row = A == 0
                    g = np.where(first_row, u2, ws / (lam * A / np.where(u > 0, u, 1.0) + ws)); W2 = ws / g
                elif cur == "Au_stamp":     # A/u read when the clock moves; rows at one stamp then add their own weight
                    tie = (sl == 0) & (A > 0)
                    W2 = np.where(tie, Wk + ws, A2 / u2); g = ws / W2
                elif cur in ("mean", "capmean"):   # a weighted mean on the settled weight the rows before the stamp give
                    moved = (sl > 0) | (A == 0)
                    base = np.where(moved, np.where(A > 0, lam * A / np.where(u > 0, u, 1.0), 0.0), Wk)
                    cap = ws / u2
                    W2 = np.where(A == 0, cap, base + ws)
                    if cur == "capmean": W2 = np.maximum(W2, cap)
                    g = ws / W2
                elif cur in ("held", "heldcap"):
                    # the start's settled weight H is a state (kept in Wk): W = (1 - u) H + A. H moves toward A/u by the share of the filled span that is new;
                    # rows at one stamp then add their own weights. "heldcap": no row takes more than u'.
                    firstrow = A == 0
                    us = np.where(u > 0, u, 1.0)
                    th = np.where(firstrow, 0.0, 1 - u / u2)
                    H = np.where(firstrow, 0.0, (1 - th) * np.nan_to_num(Wk) + th * A / us)
                    W2 = (1 - u2) * H + A2
                    cap = ws / u2
                    bind = firstrow | ((W2 < cap) if cur == "heldcap" else False)
                    W2 = np.where(bind, cap, W2)
                    H = np.where(bind & (u2 < 1), (W2 - A2) / np.where(u2 < 1, 1 - u2, 1.0), H)
                    g = ws / W2
                    W2 = H                      # what is kept
                elif cur == "onestep":
                    first_row = A == 0
                    setc = (~first_row) & np.isnan(Wk) & (sl > 0)
                    held = np.where(setc, ws / (1 - lam) / lam - ws / lam, Wk)
                    W2 = np.where(first_row, np.nan, lam * held + ws)
                    g = np.where(first_row, 1 - lam, ws / W2)
                Vh = np.where(np.isnan(Vk), sl / (1 - lamb), Vk)
                den = lamb * Vh + sl
            g = np.where(live, np.nan_to_num(g), 0.0)
            ln = L + g * (y[i] - L)
            Vuse = V if not fixed else Vh
            bn = np.where(den > 0, (lamb * Vuse * b + (ln - l)) / den, b)
        b = np.where(live, bn, b); l = np.where(live, ln, l)
        if not fixed:
            W = np.where(live, W2, W); V = np.where(live & (den > 0), den, V)
        else:
            Wk = np.where(live, W2, Wk); A = np.where(live, A2, A); u = np.where(live, u2, u); T = np.where(live, T2, T)
            Vk = np.where(live & (den > 0), den, Vk)
    return out

def exact(s, y, w, r, ql, qb):
    n, k = s.shape
    l = y[0].copy(); b = np.zeros(k)
    pll = r / np.maximum(w[0], 1e-9); plb = np.zeros(k); pbb = np.full(k, 1.0)
    out = np.empty((n - B, k))
    for i in range(1, n):
        si = s[i]
        l = l + b * si
        pll, plb, pbb = (pll + 2 * si * plb + si * si * pbb + ql * si + qb * si**3 / 3, plb + si * pbb + qb * si * si / 2, pbb + qb * si)
        if i >= B: out[i - B] = l
        wi = w[i]; live = wi > 0
        S = pll + r / np.where(live, wi, 1.0)
        kl = np.where(live, pll / S, 0.0); kb = np.where(live, plb / S, 0.0)
        e = y[i] - l
        l = l + kl * e; b = b + kb * e
        pll, plb, pbb = pll - kl * pll, plb - kl * plb, pbb - kb * plb
    return out

def make(ck, wk, hl, rng, n=B + N, post=None):
    if ck == "even": s = np.ones((n, K))
    elif ck == "poisson": s = rng.exponential(1.0, (n, K))
    elif ck == "bursty": s = np.maximum(rng.gamma(0.3, 1 / 0.3, (n, K)), 1e-9)
    elif ck == "five": s = np.where(((np.arange(n) - B) % 5 == 0)[:, None], 5.0, 0.0) * np.ones((n, K))
    elif ck == "int3":
        t = np.floor(np.cumsum(rng.exponential(1 / 3, (n, K)), axis=0)); s = np.diff(t, axis=0, prepend=0.0)
        s[B] = np.maximum(s[B], 1.0)        # the first row after the handover opens a stamp
    if wk == "unit": w = np.ones((n, K))
    elif wk == "third": w = np.full((n, K), 1 / 3)
    elif wk == "logn1": w = rng.lognormal(0, 1, (n, K))
    elif wk == "logn2": w = rng.lognormal(0, 2, (n, K))
    elif wk == "zero20": w = np.ones((n, K)); w[rng.random((n, K)) < 0.2] = 0.0; w[0] = 1.0
    if post: post(s, w)
    r, ql, qb = matched(hl)
    k = K; l = np.zeros(k); b = np.zeros(k); lv = np.empty((n, k))
    for i in range(n):
        si = s[i]; z1, z2, z3 = rng.standard_normal((3, k))
        db = np.sqrt(qb * si) * z1
        l = l + b * si + si * db / 2 + np.sqrt(qb * si**3 / 12) * z2 + np.sqrt(ql * si) * z3; b = b + db
        lv[i] = l
    y = lv + np.sqrt(r / np.maximum(w, 1e-300)) * rng.standard_normal((n, k))
    return s, w, lv, y, (r, ql, qb)

BANDS = ((0, 10), (10, 50), (50, 200), (200, 1200))
def bands(p, ref, lv):
    return " / ".join(f"{np.sqrt(np.mean((p[a:b] - lv[a:b])**2) / np.mean((ref[a:b] - lv[a:b])**2)):.2f}" for a, b in BANDS)
