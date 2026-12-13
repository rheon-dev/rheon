"""X1: an independent check of P1a-3's adoption (ewm_rate moved to the time-weighted mean of
x/step). P1a's table is an evenly spaced stream. Here: Poisson arrivals (rate 1, a unit mark
at each event), the rate read at each event's own stamp, long after the start, no window.
  point, right : sum_j 2^(-(T-t_j)/h) x_j / int_0^span, the row itself included (today, default)
  point, left  : the same without the row itself (today, closed="left")
  interval     : sum_i (x_i/D_i) m_i / sum_i m_i, m_i the decayed mass of (t_{i-1}, t_i] (P1a-3's form)
True rate 1 in both streams."""
import numpy as np
rng = np.random.default_rng(58443)
def run(gaps, h, burn=2000):
    k = np.log(2) / h
    t = np.cumsum(gaps); n = len(t)
    s_pt = 0.0; s_int = 0.0; last = 0.0
    a, b, c = [], [], []
    for i in range(n):
        d = t[i] - last; dec = np.exp(-k * d)
        left = s_pt * dec                      # point masses before this row, decayed to T
        s_pt = left + 1.0
        m = (1 - dec) / k                      # mass of (t_{i-1}, t_i] read at t_i
        s_int = s_int * dec + (1.0 / d) * m
        span_mass = (1 - np.exp(-k * t[i])) / k
        if i >= burn:
            a.append(s_pt / span_mass); b.append(left / span_mass); c.append(s_int / span_mass)
        last = t[i]
    return np.mean(a), np.mean(b), np.mean(c)
n = 400_000
print(f"{'half-life (mean gaps)':22s} {'stream':10s} {'point, right':>13s} {'point, left':>12s} {'interval':>9s}")
for h in (1, 3, 10, 100):
    for name, gaps in (("even", np.ones(n)), ("Poisson", rng.exponential(1.0, n))):
        a, b, c = run(gaps, h)
        print(f"{h:<22d} {name:10s} {a:13.4f} {b:12.4f} {c:9.4f}")
