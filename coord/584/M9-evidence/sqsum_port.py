"""A port of sqsum.rs's add / add_scaled / count (3d174eac1), to read where the scale goes."""
import math, struct

LO, HI = 2.0**-256, 2.0**256
MINPOS = 2.2250738585072014e-308

def ldexp(x, n):
    while n != 0 and x != 0.0 and math.isfinite(x):
        step = max(-1000, min(1000, n))
        x *= 2.0**step
        n -= step
    return x

def frexp(x):
    return math.frexp(x)  # (f in [0.5,1), e)

def add(q, s, lam, w):
    in_range = LO <= w <= HI
    held = lam * lam * q
    if s == 0 and (in_range or w == 0.0) and (held >= MINPOS or q == 0.0):
        return held + w * w, s, "inline"
    return add_scaled(q, s, lam, w) + ("scaled",)

def add_scaled(q, s, lam, w):
    held = lam * lam * q
    if q > 0.0 and lam > 0.0 and math.isfinite(lam) and held < MINPOS:
        f, e = frexp(lam); _, eq = frexp(q); t = eq // 2
        moved = s + e + t
        if moved >= -1022 and -1200 <= moved <= 1200:
            held = f * f * ldexp(q, -2 * t); s = moved
    ws = ldexp(w, -s)
    if math.isfinite(w) and ws != 0.0 and not (LO <= ws <= HI):
        _, e = frexp(abs(w)); t = e - s
        moved = ldexp(held, -2 * t)
        if math.isfinite(moved):
            held = moved; ws = ldexp(w, -e); s += t
        else:
            return held, s
    return held + ws * ws, s

def count(w, q, s):
    if q > 0 and 0 < w < MINPOS: return 0.0
    if q > 0 and s == 0: return w * w / q
    if q > 0:
        ws = ldexp(w, -s); return ws * ws / q
    return None

# 1. one tiny row, then ordinary rows: where does the scale settle, and which path runs?
q, s = 0.0, 0
q, s, path = add(q, s, 1.0, 1e-200)
paths = []
plain = 0.0
for i in range(1000):
    w = 1.0 + 0.001 * (i % 7)
    q, s, path = add(q, s, 0.99, w)
    plain = 0.99 * 0.99 * plain + w * w
    paths.append(path)
print("after one row at 1e-200 and 1000 ordinary rows: scale", s, "| rows on the out-of-line path:", paths.count("scaled"), "of 1000")
print("  value", ldexp(q, 2 * s), "plain", plain, "same bits:", ldexp(q, 2 * s) == plain)

# 2. a gap of 600 half-lives at scale 0, then ordinary rows
q, s = 0.0, 0
for i in range(50): q, s, _ = add(q, s, 0.9, 1.0)
q, s, path = add(q, s, 2.0**-600, 1.0)
print("after a 600 half-life gap then a row of weight 1: scale", s, "q", q, path)
paths = []
for i in range(200):
    q, s, path = add(q, s, 0.9, 1.0); paths.append(path)
print("  200 ordinary rows later: scale", s, "| out-of-line:", paths.count("scaled"))

# 3. a gap that takes held below MINPOS with a zero-weight row (COV-4's case), then ordinary rows
q, s = 0.0, 0
for i in range(50): q, s, _ = add(q, s, 0.9, 1.0)
q, s, path = add(q, s, 2.0**-600, 0.0)
print("zero-weight step over 600 half-lives: scale", s, "q", q, path)
paths = []
for i in range(200):
    q, s, path = add(q, s, 0.9, 1.0); paths.append(path)
print("  200 ordinary rows later: scale", s, "| out-of-line:", paths.count("scaled"), "| count", count(sum(0.9**i for i in range(200)), q, s))
