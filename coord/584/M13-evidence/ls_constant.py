"""Lomb-Scargle on a constant target: the spectral model's recursion and guard, ported line for line
(spectral.rs learn(), ls_power()). yy = S - B^2/A is rounding, and the guard is `yy > 0.0`."""
import math, random

def run(x_of, n, half_life, f=0.1, step=1.0, detrend=True, w=1.0):
    lam = 1.0 if math.isinf(half_life) else 2.0 ** (-(step / half_life))
    c, si = math.cos(2 * math.pi * f * step), math.sin(2 * math.pi * f * step)
    X = [0.0, 0.0]; U = [0.0, 0.0]; V = [0.0, 0.0]; A = B = Q = S = 0.0
    out = []
    for i in range(n):
        x = x_of(i)
        wx = w * x
        X = [lam * (c * X[0] - si * X[1]) + wx, lam * (c * X[1] + si * X[0])]
        U = [lam * (c * U[0] - si * U[1]) + w, lam * (c * U[1] + si * U[0])]
        c2, s2 = c * c - si * si, 2.0 * c * si
        V = [lam * (c2 * V[0] - s2 * V[1]) + w, lam * (c2 * V[1] + s2 * V[0])]
        S = lam * S + wx * x
        A = lam * A + w; B = lam * B + wx; Q = lam * lam * Q + w * w
        # ls_power
        cc, ss, cs = 0.5 * (A + V[0]), 0.5 * (A - V[0]), 0.5 * V[1]
        yc, ys, yy = X[0], X[1], S
        if detrend:
            cc -= U[0] * U[0] / A; ss -= U[1] * U[1] / A; cs -= U[0] * U[1] / A
            yc -= B * U[0] / A; ys -= B * U[1] / A; yy -= B * B / A
        det = cc * ss - cs * cs
        scale = 0.25 * (cc + ss) ** 2
        if not (det > 1e-10 * scale and yy > 0.0):
            out.append(None)
        else:
            out.append((ss * yc * yc - 2 * cs * yc * ys + cc * ys * ys) / det / yy)
    return out

for name, val, hl in [("4.0, no decay (the test's case)", 4.0, math.inf), ("0.1, no decay", 0.1, math.inf),
                      ("0.1, half-life 50", 0.1, 50.0), ("101.3, half-life 50", 101.3, 50.0),
                      ("1e6+0.1, half-life 300", 1e6 + 0.1, 300.0)]:
    p = run(lambda i: val, 2000, hl)
    emitted = [v for v in p[10:] if v is not None]
    print(f"constant {name}: emitted {len(emitted)} of {len(p)-10} rows;",
          ("min %.3g max %.3g" % (min(emitted), max(emitted))) if emitted else "all withheld")

# a nearly constant target: a level of 1e6 with noise of 1e-3 (yy is real but small beside S)
random.seed(1)
p = run(lambda i: 1e6 + 1e-3 * random.gauss(0, 1), 2000, 300.0)
e = [v for v in p[10:] if v is not None]
print("level 1e6, noise 1e-3, half-life 300: emitted", len(e), "min %.3g max %.3g" % (min(e), max(e)),
      "share outside [0,1]: %.3f" % (sum(1 for v in e if not 0 <= v <= 1) / len(e)))
