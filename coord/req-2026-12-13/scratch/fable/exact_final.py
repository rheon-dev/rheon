"""Fable scratch: the final step done with the accumulator itself. Read each exact sum as a short
expansion (round, subtract, round again), split every product n*s2_j and s1_j*s1_k into two doubles
(TwoProduct), add all terms to a scratch exact accumulator (math.fsum stands in) and round once."""
import math, random
from fractions import Fraction as F
def expansion(fr, cap=6):
    out = []
    while fr != 0 and len(out) < cap:
        h = float(fr); out.append(h); fr -= F(h)
    return out, fr == 0
def two_prod(a, b):
    p = a * b; return p, float(F(a) * F(b) - F(p))
def var_exact_step(pool):
    n = len(pool)
    e1 = sum(map(F, pool)); e2 = sum(F(x) ** 2 for x in pool)      # what the accumulators hold
    s1, ok1 = expansion(e1); s2, ok2 = expansion(e2)
    terms = []
    for c in s2:
        terms += two_prod(float(n), c)
    for a in s1:
        for b in s1:
            p, e = two_prod(a, b); terms += [-p, -e]
    num = math.fsum(terms)                                           # exact sum, rounded once
    return num / (n * (n - 1)), (len(s1), len(s2), ok1 and ok2), float((e2 - e1 * e1 / n) / (n - 1))
random.seed(3)
for MU, SD in ((1e6, 1.0), (1e9, 1e-3), (1e15, 1.0), (100.0, 1.0)):
    pool = [random.gauss(MU, SD) for _ in range(1000)]
    v, comps, truth = var_exact_step(pool)
    print(f"mean {MU:g} sd {SD:g}: components (sum x, sum x^2) {comps[:2]} exact {comps[2]}, rel err {abs(v - truth) / truth if truth else abs(v):.1e}, products {comps[1] + comps[0] ** 2}")
for const in (0.1, 1e9 + 0.3, -7.25e-12):
    v, comps, truth = var_exact_step([const] * 977)
    print(f"constant {const!r} x 977: variance {v!r} (truth {truth!r})")
v, comps, truth = var_exact_step([0.1] * 500 + [0.1 + 2**-56] * 500)
print(f"two values one ulp apart: variance {v!r} truth {truth!r}")
