"""Longhand of sgd.rs's scaler read (Warmup::read, scaler_decay, EwDiag::including_at / update)
at 3d174eac1, to check how the frozen unit of weight reads rows when the weights' level moves.
One feature, x ~ N(0,1), half-life 20 rows, a row a clock unit."""
import numpy as np

HL = 20.0
LAM = 0.5 ** (1 / HL)
WARM = 22.0

class Scaler:
    def __init__(s): s.W = 0.0; s.m = 0.0; s.c = 0.0
    def decay(s, lam, w, floor):
        if lam * s.W < floor and s.W > 0: lam = max(lam, min(floor / s.W, 1.0))
        return lam
    def read(s, x, lam, admit, floor):
        lam = s.decay(lam, admit, floor)
        wn = lam * s.W + admit
        if wn <= 0: a, b = 1.0, 0.0
        else: a, b = lam * s.W / wn, admit / wn
        d = x - s.m
        c = a * s.c + a * b * d * d
        m = s.m + b * d
        sd = np.sqrt(c) if c > 0 else 1.0
        return (x - m) / sd, b
    def update(s, x, lam, w, floor):
        lam = s.decay(lam, w, floor)
        wn = lam * s.W + w
        if wn <= 0: s.W = wn; return
        a, b = lam * s.W / wn, w / wn
        d = x - s.m
        s.c = a * s.c + a * b * d * d
        s.m += b * d
        s.W = wn

class Warmup:
    def __init__(s): s.w = 0.0; s.w2 = 0.0; s.sw = False
    def count(s): return s.w * s.w / s.w2 if s.w2 > 0 else 0.0
    def one(s): return s.w2 / s.w if s.w > 0 else 1.0
    def read(s, weight, never_held=False):
        one = s.one()
        if s.sw and not never_held: return min(one, weight), one
        n = s.count(); return one, one * n / (n + 1)
    def learn(s, w):
        if s.sw: return
        s.w += w; s.w2 += w * w; s.sw = s.count() >= WARM

def run(ws, seed, never_held=False):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(len(ws))
    sc, wu = Scaler(), Warmup()
    zs, bs, sw_row = [], [], None
    for t, w in enumerate(ws):
        lam = 1.0 if t == 0 else LAM
        admit, floor = wu.read(w, never_held)
        z, b = sc.read(x[t], lam, admit, floor)
        zs.append(z); bs.append(b)
        sc.update(x[t], lam, w, floor)
        was = wu.sw; wu.learn(w)
        if wu.sw and not was: sw_row = t
    return x, np.array(zs), np.array(bs), sw_row, sc

def report(name, ws, rows, never_held=False):
    out = []
    for seed in range(1, 21):
        x, z, b, sw, sc = run(ws, seed, never_held)
        sl = slice(*rows)
        out.append((np.corrcoef(x[sl], z[sl])[0, 1], np.abs(z[sl]).max(), np.median(b[sl]), sw, sc.W))
    o = np.array([[v if v is not None else -1 for v in r] for r in out], float)
    print(f"{name}: rows {rows}: corr(x,z) median {np.median(o[:,0]):.3f}, max|z| median {np.median(o[:,1]):.2f}, "
          f"row's share of the moments median {np.median(o[:,2]):.3f}, switch row median {np.median(o[:,3]):.0f}, scaler W at end {np.median(o[:,4]):.3g}")

N = 1500
ones = np.ones(N)
report("unit weights (sgd)", ones, (30, 400))
heavy = ones.copy(); heavy[5] = 100.0
report("one row of weight 100 at row 5 (sgd)", heavy, (30, 400))
report("one row of weight 100 at row 5 (sgd), after its switch", heavy, (500, 1500))
heavy6 = ones.copy(); heavy6[5] = 1e4
report("one row of weight 1e4 at row 5 (sgd)", heavy6, (30, 1500))
down = ones.copy(); down[200:] = 0.01
report("weights 1 then 0.01 from row 200 (sgd, held)", down, (400, 1500))
report("weights 1 then 0.01 from row 200 (ftrl, never held)", down, (400, 1500), never_held=True)
report("unit weights (ftrl, never held)", ones, (400, 1500), never_held=True)
up = ones.copy(); up[200:] = 100.0
report("weights 1 then 100 from row 200 (ftrl)", up, (400, 1500), never_held=True)
report("weights 1 then 100 from row 200 (sgd)", up, (400, 1500))

# ---- the alternative: one row's weight as the scaler's own mean weight a row, W/N, N the count of
# weighted rows decayed as W is (so a gap and a zero-weight row move neither the ratio). Kish's count
# still decides the switch.
def run_alt(ws, seed, never_held=False):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(len(ws))
    sc, wu = Scaler(), Warmup()
    N = 0.0
    zs, bs = [], []
    for t, w in enumerate(ws):
        lam = 1.0 if t == 0 else LAM
        one = sc.W / N if N > 0 else 1.0
        n = wu.count()
        if wu.sw and not never_held: admit, floor = min(one, w), one
        else: admit, floor = one, one * n / (n + 1)
        z, b = sc.read(x[t], lam, admit, floor)
        zs.append(z); bs.append(b)
        W0 = sc.W
        sc.update(x[t], lam, w, floor)
        if w > 0:
            dec = (sc.W - w) / W0 if W0 > 0 else 0.0   # the decay the scaler's weight took
            N = dec * N + 1.0
        wu.learn(w)
    return x, np.array(zs), np.array(bs), sc

def report_alt(name, ws, rows, never_held=False):
    o = []
    for seed in range(1, 21):
        x, z, b, sc = run_alt(ws, seed, never_held)
        sl = slice(*rows)
        o.append((np.corrcoef(x[sl], z[sl])[0, 1], np.abs(z[sl]).max(), np.median(b[sl]), sc.W))
    o = np.array(o)
    print(f"  W/N: {name}: rows {rows}: corr(x,z) median {np.median(o[:,0]):.3f}, max|z| median {np.median(o[:,1]):.2f}, "
          f"row's share median {np.median(o[:,2]):.3f}, scaler W at end {np.median(o[:,3]):.3g}")

print()
report_alt("unit weights", ones, (30, 400))
report_alt("one row of weight 100 at row 5", heavy, (30, 400))
report_alt("one row of weight 1e4 at row 5", heavy6, (30, 1500))
report_alt("weights 1 then 0.01 from row 200 (sgd, held)", down, (400, 1500))
report_alt("weights 1 then 0.01 from row 200 (ftrl, never held)", down, (400, 1500), never_held=True)
report_alt("weights 1 then 100 from row 200 (ftrl)", up, (400, 1500), never_held=True)
