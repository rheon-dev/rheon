"""The weight of a seasonal value under a known start: a settled additive fit (m phases over P clock units, level and trend) runs LONG seasons,
its level, trend and season are then the known start, and each reading of the season's weight goes on beside the fit that never stopped.
The level's weight is A/u in every reading. Ratio: rms error of the forecast's signal over the never-stopped fit's, by seasons after the start.
Readings of a phase's weight W_p (gain w / W_p'):
  rel    2.2.0: settled at one row of weight 1 a visit, 1/(1 - lam_s^P), then W' = lam W + w
  Aup    A_p/u_p a phase (a new array): A' = lam A + w, u' = u + (1 - lam)(1 - u), g = w u'/A'
  lvl    the proposal: at the phase's first learned row W = (A/u of the level) (1 - lam_l^(P/m)) / (1 - lam_s^P), then W' = lam W + w
  lvlg   lvl, and the first visit's gap is the clock since the phase's last turn before the start, not one season
  re     the level's rate read again at every visit: W' = lam_s^T_p * b * sat + A_p', b = (A/u)(1 - lam_l^(P/m)), T_p whole seasons since the start + 1
"""
import numpy as np
R, P, m = 200, 24.0, 6
BANDS = ((0, 1), (1, 3), (3, 10), (10, 40))
FORMS = ("rel", "Aup", "lvl", "lvlg", "re")

def stream(case, per, rng, LONG=60, AFTER=40):
    """Row times, phases, and a weight multiplier a row (shared by the series). `case` shapes the rows of a (season, phase) bucket."""
    t, ph, mult = [], [], []
    for k in range(LONG + AFTER):
        ka = k - LONG                       # seasons after the start
        for p in range(m):
            n = per; c = 1.0
            if case == "busy" and p in (1, 4): n = 10 * per
            if case == "busy_w" and p in (1, 4): c = 10.0
            if case == "quiet" and p in (1, 4): c = 0.1
            if case == "empty" and p in (1, 4) and rng.random() < 0.7: n = 0
            if case == "empty_all" and rng.random() < 0.5: n = 0
            if case == "late" and p == 2 and 0 <= ka < 8: n = 0
            if case == "drift" and ka >= 3: n = int(round(per * min(4.0, 1 + 3 * (ka - 3) / 12)))
            if case == "poisson": n = rng.poisson(per)
            base = (k * m + p) * P / m
            offs = np.sort(rng.random(n)) if case == "poisson" else (np.arange(n) / max(n, 1))
            if case == "stamps": offs = np.zeros(n)
            for o in offs:
                t.append(base + o * P / m); ph.append(p); mult.append(c)
    t = np.array(t); ph = np.array(ph); mult = np.array(mult)
    return t, ph, mult, LONG * P

def run(case, per, wn, hs_seasons, seed=0, first=None, forms=FORMS, hl_seasons=2.0, klass=None, load=None):
    rng = np.random.default_rng([seed, len(case), per, len(wn), int(10 * hs_seasons)])
    t, ph, mult, t0 = stream(case, per, rng)
    N = len(t); i0 = int(np.searchsorted(t, t0)); s = np.diff(t, prepend=t[0])
    scale = {"x1000": 1e3, "x0.001": 1e-3}.get(wn, 1.0)
    sig = float(wn[4:]) if wn.startswith("logn") else 0.0
    w = scale * mult[:, None] * (rng.lognormal(-0.5 * sig * sig, sig, (N, R)) if sig else np.ones((N, R)))
    if first is not None:
        at_row, val = first if isinstance(first, tuple) else (0, first)
        w[i0 + at_row] = val * scale
    hl = hl_seasons * P; ht = 4 * hl; hs = hs_seasons * P
    g = 1 - 0.5 ** (P / hs); q = g * g / (1 - g) / per                 # a seasonal value's drift a season
    al = 1 - 0.5 ** (P / m / per / hl); ql = al * al / (1 - al) / (P / m / per)
    S = 3 * np.sin(2 * np.pi * np.arange(m) / m)[:, None] + np.zeros((m, R)); Lt = np.full(R, 10.0); last = np.zeros(m) - P
    bl = 1 - 0.5 ** (P / m / hl); sat = 1 / g
    def new(l, b, sea):
        return {"l": l.copy(), "b": b.copy(), "s": sea.copy(), "A": np.zeros(R), "u": 0.0, "V": ht / np.log(2), "since": 0.0,
                "W": np.full((m, R), np.nan), "Ap": np.zeros((m, R)), "up": np.zeros(m), "at": np.full(m, np.nan)}
    ref = new(np.full(R, 10.0), np.zeros(R), S); st = None
    e = np.zeros((N - i0, len(forms) + 1)); cls = np.zeros(N - i0, dtype=bool)
    for i in range(N):
        p = ph[i]; si = s[i]; wi = w[i]
        Lt = Lt + np.sqrt(ql * si) * rng.standard_normal(R)
        S[p] = S[p] + np.sqrt(q * max(t[i] - last[p], 0) / P) * rng.standard_normal(R); last[p] = t[i]
        truth = Lt + S[p]; y = truth + np.sqrt(scale * mult[i] / wi * (1.0 if case != "busy_w" and case != "quiet" else 1.0)) * rng.standard_normal(R)
        if i == i0:
            st = [new(ref["l"] + ref["b"] * (si - P / m), ref["b"], ref["s"]) for _ in forms]
            for z in st: z["since"] = P / m - si
        for k, z in enumerate([ref] + (st or [])):
            form = "ref" if k == 0 else forms[k - 1]
            step = si + z["since"]; z["since"] = 0.0
            lam = 0.5 ** (step / hl); A2 = lam * z["A"] + wi; u2 = z["u"] + (1 - lam) * (1 - z["u"])
            gl = wi * u2 / A2 if u2 > 0 else 0 * wi
            big = z["l"] + z["b"] * step; nl = big + gl * (y - z["s"][p] - big)
            lb = 0.5 ** (step / ht); V2 = lb * z["V"] + step; nb = (lb * z["V"] * z["b"] + nl - z["l"]) / V2
            z["A"], z["u"], z["V"] = A2, u2, V2
            if i >= i0: e[i - i0, (k - 1) if k else len(forms)] = np.mean((big + z["s"][p] - truth) ** 2)
            if load and form in ("cut", "cut+", "cutmin") and "cutdone" not in z and i >= i0 and t[i] - t0 >= load * P:
                # a 2.2.0 state read by the new build: the unit start's share of each seen phase's weight is cut to the level's rate where that is less
                z["cutdone"] = True
                bh = np.minimum(1.0, z["A"] / z["u"] * bl)          # the level's A/u before this row
                for pp in range(m):
                    if form == "cutmin":
                        if not np.isnan(z["at"][pp]): z["W"][pp] = np.where(bh < 1, np.minimum(z["W"][pp], bh * sat), z["W"][pp])
                    elif not np.isnan(z["at"][pp]):
                        Tp = P * (1 + np.floor((z["at"][pp] - t0) / P)) + (P if form == "cut+" else 0.0)
                        z["W"][pp] = z["W"][pp] - 0.5 ** (Tp / hs) * sat * (1 - bh)
            firstv = np.isnan(z["at"][p])
            gap = P if firstv else t[i] - z["at"][p]
            if firstv and form in ("lvlg",): gap = P * (1 + np.floor((t[i] - t0) / P))
            ls = 0.5 ** (gap / hs)
            if form == "ref":
                z["W"][p] = ls * z["W"][p] + wi if not firstv else wi * (10 * per if case == "busy" and p in (1, 4) else per) / (1 - ls)
                gs = wi / z["W"][p]
            elif form in ("rel", "cut", "cut+", "cutmin"):
                z["W"][p] = ls * (sat if firstv else z["W"][p]) + wi; gs = wi / z["W"][p]
            elif form == "Aup":
                z["Ap"][p] = ls * z["Ap"][p] + wi; z["up"][p] += (1 - ls) * (1 - z["up"][p]); gs = wi * z["up"][p] / z["Ap"][p]
            elif form in ("lvl", "lvlg"):
                if firstv: z["W"][p] = A2 / u2 * bl * sat
                z["W"][p] = ls * z["W"][p] + wi; gs = wi / z["W"][p]
            elif form == "re":
                z["Ap"][p] = (0.0 if firstv else ls * z["Ap"][p]) + wi
                T = P * (1 + np.floor((t[i] - t0) / P))
                z["W"][p] = 0.5 ** (T / hs) * (A2 / u2 * bl) * sat + z["Ap"][p]; gs = wi / z["W"][p]
            z["s"][p] = gs * (y - big) + (1 - gs) * z["s"][p]; z["at"][p] = t[i]; z["l"], z["b"] = nl, nb
        if i >= i0 and klass is not None: cls[i - i0] = p in klass
    tt = (t[i0:] - t0) / P
    def band(a, b, mask=None):
        sel = (tt >= a) & (tt < b)
        if mask is not None: sel &= mask
        x = np.sqrt(e[sel].mean(0)); return x[:-1] / x[-1]
    out = {"all": [band(a, b) for a, b in BANDS]}
    if klass is not None:
        out["in"] = [band(a, b, cls) for a, b in BANDS]; out["out"] = [band(a, b, ~cls) for a, b in BANDS]
    return out

def line(o, forms=FORMS):
    return "   ".join(" / ".join(f"{x[i]:4.2f}" for x in o) for i in range(len(forms)))
