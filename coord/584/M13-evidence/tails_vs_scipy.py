"""vector_ar/tails.rs ported line for line (Python's math.lgamma/exp/log/log1p for libm's), against scipy
over the degrees of freedom a Granger test reads: fractional (Kish's count), small, and large."""
import math, itertools
from scipy import stats
MAX_ITER, EPS, TINY = 100_000, 1e-16, 1e-300
def beta_fraction(a, b, x):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0; d = 1.0 - qab * x / qap
    if abs(d) < TINY: d = TINY
    d = 1.0 / d; h = d
    for m in range(1, MAX_ITER):
        m2 = 2.0 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < TINY: d = TINY
        c = 1.0 + aa / c
        if abs(c) < TINY: c = TINY
        d = 1.0 / d; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < TINY: d = TINY
        c = 1.0 + aa / c
        if abs(c) < TINY: c = TINY
        d = 1.0 / d; de = d * c; h *= de
        if abs(de - 1.0) < EPS: return h, m
    return h, MAX_ITER
def beta_inc(a, b, x):
    if x == 0.0: return 0.0, 0
    if x == 1.0: return 1.0, 0
    lf = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    front = math.exp(lf)
    if x < (a + 1.0) / (a + b + 2.0):
        h, it = beta_fraction(a, b, x); return front * h / a, it
    h, it = beta_fraction(b, a, 1.0 - x); return 1.0 - front * h / b, it
def f_sf(f, d1, d2):
    x = d1 * f / (d1 * f + d2); om = d2 / (d2 + d1 * f)
    return beta_inc(d2 / 2, d1 / 2, 1.0 - x) if x < 0.5 else beta_inc(d2 / 2, d1 / 2, om)
def gamma_q(a, x):
    lf = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        ap, de = a, 1.0 / a; s = de
        for i in range(MAX_ITER):
            ap += 1.0; de *= x / ap; s += de
            if abs(de) < abs(s) * EPS: break
        return 1.0 - s * math.exp(lf), i
    b = x + 1.0 - a; c = 1.0 / TINY; d = 1.0 / b; h = d
    for i in range(1, MAX_ITER):
        an = -i * (i - a); b += 2.0
        d = an * d + b
        if abs(d) < TINY: d = TINY
        c = b + an / c
        if abs(c) < TINY: c = TINY
        d = 1.0 / d; de = d * c; h *= de
        if abs(de - 1.0) < EPS: break
    return math.exp(lf) * h, i

worst_f = (0, None); worst_c = (0, None); most_it = 0; unconv = []
for d1, d2 in itertools.product([1, 2, 3, 6, 12, 40, 250], [0.37, 1.5, 7.3, 33.0, 512.6, 9_873.2, 1e6, 3.3e7]):
    for f in [1e-4, 0.01, 0.3, 0.9, 1.0, 1.1, 2.5, 8.0, 40.0, 700.0]:
        got, it = f_sf(f, float(d1), d2); want = stats.f.sf(f, d1, d2)
        most_it = max(most_it, it)
        if it >= MAX_ITER - 1: unconv.append((f, d1, d2))
        if want > 1e-300:
            r = abs(got - want) / want
            if r > worst_f[0]: worst_f = (r, (f, d1, d2, got, want))
for q in [1, 2, 3, 6, 12, 40, 250, 5000]:
    for s in [1e-6, 0.01, 0.5, 1.0, 3.0, 10.0, 50.0, 300.0, 1400.0, 6000.0]:
        got, it = gamma_q(q / 2, s / 2); want = stats.chi2.sf(s, q)
        if want > 1e-300:
            r = abs(got - want) / want
            if r > worst_c[0]: worst_c = (r, (s, q, got, want))
print("F tail: worst relative error %.2e at (f, d1, d2, got, scipy) = %s; most iterations %d; not converged: %s" % (worst_f[0], worst_f[1], most_it, unconv))
print("chi2 tail: worst relative error %.2e at (s, q, got, scipy) = %s" % worst_c)

# The far-tail point above, settled at 50 digits: for an integer b = d1/2,
# I_x(a, b) = x^a sum_{j<b} [a (a+1) .. (a+j-1) / j!] (1-x)^j  (decimal, exact inputs as the doubles).
from decimal import Decimal, getcontext
getcontext().prec = 60
def f_sf_exact(f, d1, d2):
    a, b = Decimal(d2) / 2, d1 // 2
    x = Decimal(d2) / (Decimal(d2) + Decimal(d1) * Decimal(f))
    term, total = Decimal(1), Decimal(0)
    for j in range(b):
        total += term
        term *= (a + j) / (j + 1) * (1 - x)
    return (x.ln() * a).exp() * total
for f, d1, d2 in [(40.0, 40, 9873.2), (8.0, 40, 9873.2), (700.0, 12, 512.6), (2.5, 250, 3.3e7)]:
    want = f_sf_exact(f, d1, d2); got, _ = f_sf(f, float(d1), d2); sp = float(stats.f.sf(f, d1, d2))
    print("F(%g; %d, %g): exact %.6e; the port off by %.1e relative; scipy off by %.1e" %
          (f, d1, d2, want, abs(Decimal(got) - want) / want, abs(Decimal(sp) - want) / want))
