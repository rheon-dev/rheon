"""The weight of a seasonal value under a known start, handed over from a settled fit. numpy.
A fit of an additive season (m phases over P clock units) runs LONG seasons with its own weights; its level, trend and
season are then a known start, and each reading of the season's weight goes on beside the fit that never stopped. The
level's weight is A/u in both. Ratios: rms error of the forecast's signal over the never-stopped fit's, by seasons after
the start: 1st / 2-3 / 4-10 / 11-40.
"level": the phase's first learned row reads the weight its bucket carries off the level's own settled weight, which pools
the rows of every phase, W_p = W * (1 - lam_l^(P/m)) / (1 - lam_s^P), and a plain weighted mean goes on from it: no new
state."""
import numpy as np, sys
R, P, m = 200, 24.0, 6
NM = ["2.2.0", "A/u", "level"]
def steps(clock, n, rng):
    if clock.startswith("even"): return np.full(n, P / m / float(clock[4:]))
    if clock == "poisson3": return rng.exponential(P / m / 3, n)
    if clock == "poisson1": return rng.exponential(P / m, n)
    if clock == "stamps3": return np.where(np.arange(n) % 3 == 0, P / m, 0.0)
def run(clock, wn, hs_seasons, seed=0, LONG=60):
    rng = np.random.default_rng([seed, len(clock), len(wn), int(10 * hs_seasons)])
    per = {"even1": 1, "even3": 3, "even12": 12, "poisson3": 3, "poisson1": 1, "stamps3": 3}[clock]
    N0, N1 = int(LONG * m * per), int(40 * m * per); N = N0 + N1
    s = steps(clock, N, rng); s[0] = 0.0; t = np.cumsum(s); ph = (np.floor(m * t / P) % m).astype(int)
    scale = {"unit": 1.0, "x1000": 1e3, "x0.001": 1e-3}.get(wn, 1.0)
    w = np.full((N, R), scale) if not wn.startswith("logn") else rng.lognormal(-0.5 * float(wn[4:]) ** 2, float(wn[4:]), (N, R))
    hl = 2 * P; ht = 4 * hl; hs = hs_seasons * P
    lp = 0.5 ** (P / hs); g = 1 - lp; r = 1.0; q = g * g / (1 - g) * r / per        # a seasonal value's drift a season
    al = 1 - 0.5 ** (P / m / per / hl); ql = al * al / (1 - al) * r / (P / m / per)  # the level's a clock unit
    S = 3 * np.sin(2 * np.pi * np.arange(m) / m)[:, None] + 0 * np.zeros((m, R)); Lt = np.full(R, 10.0)
    lev = np.full(R, 10.0); b = np.zeros(R); sea = S.copy(); V = ht / np.log(2)
    A = np.zeros(R); u = 0.0; Wp = np.zeros((m, R)); ap = np.full(m, np.nan)
    Ws = None; st = None; K = len(NM); e = np.zeros((N1, K + 1)); last = np.zeros(m) - P
    for i in range(N):
        p = ph[i]; si = s[i]; wi = w[i]
        Lt = Lt + np.sqrt(ql * si) * rng.standard_normal(R)
        S[p] = S[p] + np.sqrt(q * max(t[i] - last[p], 0) / P) * rng.standard_normal(R); last[p] = t[i]
        truth = Lt + S[p]; y = truth + np.sqrt(scale / wi) * rng.standard_normal(R)
        if i == N0:  # hand over
            f = {"l": lev, "b": b, "s": sea, "A": A, "u": u, "V": V}
            st = [{"l": lev.copy(), "b": b.copy(), "s": sea.copy(), "A": np.zeros(R), "u": 0.0, "V": ht / np.log(2),
                   "W": np.full((m, R), np.nan), "Ap": np.zeros((m, R)), "up": np.zeros(m), "at": np.full(m, np.nan), "since": P / m - si if P / m > si else 0.0} for _ in NM]
            for z in st: z["l"] = z["l"] + z["b"] * (si - (z["since"] + si)) * 1.0
        def level(l, b_, A_, u_, V_, sv, step):
            lam = 0.5 ** (step / hl); A2 = lam * A_ + wi; u2 = u_ + (1 - lam) * (1 - u_); gn = wi * u2 / A2 if u2 > 0 else 0 * wi
            big = l + b_ * step; nl = big + gn * (y - sv - big); lb = 0.5 ** (step / ht); V2 = lb * V_ + step
            return big, nl, (lb * V_ * b_ + nl - l) / V2, A2, u2, V2
        # never stopped
        if i < N0 or True:
            big, nl, nb, A, u, Vn = level(lev, b, A, u, V, sea[p], si)
            if i >= N0: e[i - N0, K] = np.mean((big + sea[p] - truth) ** 2)
            gap = P if np.isnan(ap[p]) else t[i] - ap[p]; lam = 0.5 ** (gap / hs)
            Wp[p] = lam * Wp[p] + wi if not np.isnan(ap[p]) else per * wi / (1 - lam)
            gs = wi / Wp[p]; sea[p] = gs * (y - big) + (1 - gs) * sea[p]; ap[p] = t[i]; lev, b, V = nl, nb, Vn
        if i >= N0:
            for k, z in enumerate(st):
                step = si + z["since"]; z["since"] = 0.0
                big, nl, nb, z["A"], z["u"], z["V"] = level(z["l"], z["b"], z["A"], z["u"], z["V"], z["s"][p], step)
                e[i - N0, k] = np.mean((big + z["s"][p] - truth) ** 2)
                gap = P if np.isnan(z["at"][p]) else t[i] - z["at"][p]; lam = 0.5 ** (gap / hs); a = 1 - lam
                if k == 0:
                    held = np.where(np.isnan(z["W"][p]), 1 / max(a, 1e-300), z["W"][p])
                    z["W"][p] = np.where((wi == 1) & (held == 1 / max(a, 1e-300)), held, lam * held + wi)
                    gs = np.where((wi == 1) & (held == 1 / max(a, 1e-300)), a, wi / z["W"][p])
                elif k == 2:
                    # settled at the weight a bucket carries at the level's rate, read once, at the phase's first row
                    if np.isnan(z["at"][p]):
                        z["W"][p] = z["A"] / z["u"] * (1 - 0.5 ** (P / m / hl)) / a
                    z["W"][p] = lam * z["W"][p] + wi; gs = wi / z["W"][p]
                else:
                    z["Ap"][p] = lam * z["Ap"][p] + wi; z["up"][p] += a * (1 - z["up"][p]); gs = wi * z["up"][p] / z["Ap"][p]
                z["s"][p] = gs * (y - big) + (1 - gs) * z["s"][p]; z["at"][p] = t[i]; z["l"], z["b"] = nl, nb
    tt = (t[N0:] - t[N0]) / P
    f = lambda a, b_: np.sqrt(e[(tt >= a) & (tt < b_)].mean(0))
    return [f(0, 1), f(1, 3), f(3, 10), f(10, 40)]
if __name__ == "__main__":
    print(f"{'rows':10s}{'weights':8s}{'hl, seasons':>12s}   " + "   ".join(f"{n:>27s}" for n in NM))
    for hs in (3.0, 10.0):
        for clock in ("even1", "even3", "even12", "stamps3", "poisson3", "poisson1"):
            for wn in ("unit", "logn1", "x1000", "x0.001"):
                if clock == "even12" and wn in ("x0.001",): continue
                o = run(clock, wn, hs)
                print(f"{clock:10s}{wn:8s}{hs:12.0f}   " + "   ".join(" / ".join(f"{x[i] / x[-1]:5.2f}" for x in o) for i in range(len(NM))), flush=True)
