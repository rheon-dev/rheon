"""Replica of ClockDrift::step (crates/rheon-core/src/clock_drift.rs:91-117 at
3d174eac1), the same IEEE operations in the same order, against the exact
weighted least-squares slope in rationals (fractions), across a gap of many
half-lives. The decay factor is 2^(-d/h) in both (math.ldexp for whole
half-lives, so no libm bit is in question)."""
from fractions import Fraction as F
import math, random

def step(st, f, a, d, w):
    W, ma, md, caa, cad = st
    total = f * W + w
    caa *= f
    cad *= f
    W = total
    if w > 0.0:
        share = w / total
        da = a - ma
        ma += share * da
        md += share * (d - md)
        caa += w * da * (a - ma)
        cad += w * da * (d - md)
    return [W, ma, md, caa, cad]

def step_robust(st, f, a, d, w):
    """The same sums with the increment formed from the old means only:
    C += (f W w / W') da dd, which has no cancellation."""
    W, ma, md, caa, cad = st
    carried = f * W
    total = carried + w
    caa *= f
    cad *= f
    if w > 0.0:
        share = w / total
        da = a - ma
        dd = d - md
        g = carried * share
        caa += g * da * da
        cad += g * da * dd
        ma += share * da
        md += share * dd
    return [total, ma, md, caa, cad]

def exact(rows, h):
    t_end = rows[-1][0]
    om = [F(w) * F(2) ** F(int(round((t - t_end) / h))) if ((t - t_end) / h).is_integer() else None for (t, a, d, w) in rows]
    assert all(o is not None for o in om)
    W = sum(om)
    ma = sum(o * F(a) for o, (t, a, d, w) in zip(om, rows)) / W
    md = sum(o * F(d) for o, (t, a, d, w) in zip(om, rows)) / W
    caa = sum(o * (F(a) - ma) ** 2 for o, (t, a, d, w) in zip(om, rows))
    cad = sum(o * (F(a) - ma) * (F(d) - md) for o, (t, a, d, w) in zip(om, rows))
    return float(cad / caa) if caa > 0 else None

def run(rows, h, stepper):
    st = [0.0, 0.0, 0.0, 0.0, 0.0]
    last = rows[0][0]
    out = []
    for (t, a, d, w) in rows:
        n = (t - last) / h
        f = math.ldexp(1.0, -int(n)) if float(n).is_integer() else 2.0 ** (-n)
        st = stepper(st, f, a, d, w)
        last = t
        out.append((st[3], st[4], (st[4] / st[3]) if st[3] > 0 else None))
    return out

random.seed(7)
h = 60.0  # a one-minute half-life on a clock of seconds
print("rows a minute apart for 30 minutes (lag 50 ms + 1e-4 s/s + noise), then a gap of G half-lives, then two rows")
for G in (20, 40, 45, 50, 53, 60, 200, 960, 1100):
    rows = []
    for i in range(30):
        t = 60.0 * i
        rows.append((t, t, 0.05 + 1e-4 * t + random.uniform(-1e-3, 1e-3), 1.0))
    t1 = rows[-1][0] + G * h
    rows.append((t1, t1, 0.21, 1.0))          # first row after the gap
    rows.append((t1 + h, t1 + h, 0.22, 1.0))  # second
    got = run(rows, h, step)
    rob = run(rows, h, step_robust)
    want_after_first = exact(rows[:-1], h)
    print(f"G={G:5d}: state after the first row back: C_aa={got[-2][0]: .3e} C_ad={got[-2][1]: .3e} "
          f"slope={got[-2][2]}  | from old means: {rob[-2][2]}  | exact WLS: {want_after_first}")
