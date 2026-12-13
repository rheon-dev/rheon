"""ewm_rate as read.rs/value_of defines it (decayed sum of the rows over the decayed time of the span),
on the simplest known answer: one unit of x on every row of a unit clock, whose rate is 1 a unit.
Transcribed: Acc{s: x, n: 1} decayed by 2**(-d/h); rate = s / clock_mass(span), span = min(w, tau) or tau."""
import math
def mass(T, h):
    return T if math.isinf(h) else h / math.log(2) * (1 - 2 ** (-T / h))
def rate(n_rows, h, w=None, closed="right"):
    out = []
    for i in range(n_rows):
        T = float(i)
        lo = -math.inf if w is None else T - w
        rows = [j for j in range(i + 1) if (j > lo if closed == "right" else j >= lo) and (j <= i if closed == "right" else j < i)]
        s = sum((1.0 if math.isinf(h) else 2 ** (-(T - j) / h)) for j in rows)
        span = T if w is None else min(w, T)
        m = mass(span, h)
        out.append(s / m if m > 0 and rows else None)
    return out
print("x = 1 a row, a unit a row; the rate is 1 a unit")
for h in [1.0, 3.0, 10.0, 100.0]:
    r = rate(4000, h)
    print(f" half_life {h:>5}: row 1 {r[1]:.4f}  row 2 {r[2]:.4f}  settled {r[-1]:.5f}   (closed='left' settled {rate(4000, h, closed='left')[-1]:.5f})"
          f"   u/(1-e^-u) = {(math.log(2)/h)/(1-2**(-1/h)):.5f}")
r = rate(8, math.inf, w=2.0)
print(" half_life inf, window 2:", [None if v is None else round(v, 3) for v in r], " (partial windows at rows 0..1, whole from row 2)")
# the docstring's own example: x = 1..5 on t = 0..4, window 2 -> [None, 3.0, 2.5, 3.5, 4.5]
xs = [1.0, 2.0, 3.0, 4.0, 5.0]
doc = []
for i in range(5):
    rows = [j for j in range(i + 1) if j > i - 2]
    span = min(2.0, float(i)); doc.append(None if span == 0 else sum(xs[j] for j in rows) / span)
print(" docstring example reproduced:", doc, "-> row 1 divides rows {0,1} by the span (0,1]; the rows of (0,1] alone give 2.0")
# the interval-consistent estimator: each x_i spread over (t_{i-1}, t_i], weighed by that interval's decayed mass
def rate_interval(n_rows, h):
    T = float(n_rows - 1); num = 0.0; den = 0.0
    for j in range(1, n_rows):
        m = mass(T - (j - 1), h) - mass(T - j, h)
        num += 1.0 / 1.0 * m; den += m
    return num / den
print(" interval-weighted estimator, half_life 1 and 10:", rate_interval(4000, 1.0), rate_interval(4000, 10.0))
