"""Fable scratch: 'exact sums of x and x^2, variance formed once from them' -- how is it formed?
Exact sums held as Fractions (what a superaccumulator holds). The final combination done
(a) in exact rationals (the worker's scratch), (b) after rounding each sum to one double,
(c) after rounding each to a double-double. Truth by Fractions over the pool."""
import math, random
from fractions import Fraction as F

def dd(fr):            # round an exact value to a double-double (hi, lo)
    hi = float(fr); lo = float(fr - F(hi)); return hi, lo
def two_sum(a, b):
    s = a + b; bb = s - a; return s, (a - (s - bb)) + (b - bb)
def two_prod(a, b):
    p = a * b; return p, math.fma(a, b, -p) if hasattr(math, "fma") else float(F(a) * F(b) - F(p))
def dd_mul(a, b):
    p, e = two_prod(a[0], b[0]); e += a[0] * b[1] + a[1] * b[0]; return two_sum(p, e)
def dd_sub(a, b):
    s, e = two_sum(a[0], -b[0]); e += a[1] - b[1]; return two_sum(s, e)
def dd_div_n(a, n):
    q = a[0] / n; r = F(a[0]) + F(a[1]) - F(q) * n; return two_sum(q, float(r / n))

for MU, SD in ((1e6, 1.0), (1e9, 1.0), (1e9, 1e-3), (100.0, 1.0)):
    random.seed(3)
    N = 1000
    pool = [random.gauss(MU, SD) for _ in range(N)]
    e1 = sum(map(F, pool)); e2 = sum(F(x) ** 2 for x in pool)
    truth = (e2 - e1 * e1 / N) / (N - 1)
    a = float(truth)
    S1, S2 = float(e1), float(e2)
    b = (S2 - S1 * S1 / N) / (N - 1)
    d1, d2 = dd(e1), dd(e2)
    num = dd_sub(d2, dd_div_n(dd_mul(d1, d1), N))
    c = (num[0] + num[1]) / (N - 1)
    # Welford, one pass, for scale
    n = 0; mean = 0.0; m2 = 0.0
    for x in pool:
        n += 1; d = x - mean; mean += d / n; m2 += d * (x - mean)
    w = m2 / (n - 1)
    rel = lambda v: abs(F(v) - truth) / truth
    print(f"mean {MU:g} sd {SD:g} (cond (mean/sd)^2 = {(MU/SD)**2:.0e}): rel err  one double per sum {float(rel(b)):.1e} | double-double per sum {float(rel(c)):.1e} | exact rationals {float(rel(a)):.1e} | plain Welford, no removal {float(rel(w)):.1e}")
