# Port of layout.rs's row update (one leg) at an order past MAX_HELD_ORDER = 1000:
# the binomial coefficients pass the largest double and the moment is NaN from the second row.
import math
def binomials(n):
    out, exact, approx = [], 1, 1.0
    for k in range(n + 1):
        out.append(float(exact) if exact is not None and exact < 2**128 else approx)
        num, den = n - k, k + 1
        approx = out[-1] * num / den
        exact = None if exact is None or exact * num >= 2**128 else exact * num // den
    return out
def row(c, top, a, b, d):   # c[p] for p = 0..top, c[0] = 1, c[1] = 0
    pa = [1.0]; pb = [1.0]
    for _ in range(top): pa.append(pa[-1] * (-b * d)); pb.append(pb[-1] * (a * d))
    new = c[:]
    for p in range(top, 2, -1):
        bn = binomials(p); s = 0.0
        for beta in range(p + 1):
            g = p - beta
            if g == 1: continue
            s += bn[beta] * ((a * pa[beta] + b * pb[beta]) if g == 0 else a * c[g] * pa[beta])
        new[p] = s
    new[2] = a * c[2] + a * b * d * d
    return new
for top in (1000, 1040):
    c = [1.0, 0.0] + [0.0] * (top - 1); W, m = 0.0, 0.0
    for x in (0.3, -0.2, 0.25, 0.1):
        Wn = W + 1.0; a, b = W / Wn, 1.0 / Wn; d = x - m
        c = row(c, top, a, b, d); m += b * d; W = Wn
    print(top, "c_top =", c[top], " max binomial finite:", math.isfinite(max(binomials(top))))
