"""holt's fixed forms (holt/ets.rs learn(), carried(), damped_steps()), ported line for line.
(a) The damped trend's update reads the slope as (l' - l)/s. A damped trend adds phi_s*b to the level over
    s clock units and is phi^s*b at the end of them, so a row the model forecast exactly (error 0) should
    leave the trend at phi^s*b. It does at s = 1 only.
(b) damped_steps forms 1 - phi, which loses its digits as the half-life grows, and is 0/0 past 6e15."""
import math

def decay(s, h):
    return 1.0 if math.isinf(h) else 2.0 ** (-(s / h))

def fixed_gain(lam, w=1.0):
    a = 1.0 - lam
    return w * a / (lam + w * a)

def damped_steps(s, h):
    if math.isinf(h):
        return s
    phi = decay(1.0, h)
    return phi * ((1.0 - decay(s, h)) / (1.0 - phi))

class Holt:
    def __init__(self, level, trend, hl, hb, hd, fix=False):
        self.l, self.b, self.hl, self.hb, self.hd, self.fix = level, trend, hl, hb, hd, fix
        self.since = 1.0
    def step(self, y, d):
        s = self.since + d
        big_l = self.l + self.b * damped_steps(s, self.hd)
        pred = big_l
        if y is None:
            self.since = s
            return pred
        g = fixed_gain(decay(s, self.hl))
        level = g * y + (1 - g) * big_l
        carried_b = self.b * decay(s, self.hd)
        h = fixed_gain(decay(s, self.hb))
        if self.fix:      # the slope as the trend at the end of the step: (l' - l) phi^s / phi_s
            slope = (level - self.l) * decay(s, self.hd) / damped_steps(s, self.hd)
        else:
            slope = (level - self.l) / s
        self.b = h * slope + (1 - h) * carried_b
        self.l = level
        self.since = 0.0
        return pred

# A noise-free damped-trend series: l_t = l_{t-1} + phi b_{t-1}, b_t = phi b_{t-1}; phi = 0.8 a row.
phi = 0.8
hd = math.log(0.5) / math.log(phi)          # damping half-life, rows
hl, hb = 3.0, 6.0                            # alpha = 0.206, beta = 0.109
l0, b0 = 10.0, 2.0
ys, l, b = [], l0, b0
for t in range(60):
    l, b = l + phi * b, phi * b
    ys.append(l)

print("(a) a noise-free damped series from the known start; max |y - pred| over 60 rows")
m = Holt(l0, b0, hl, hb, hd)
print("    every row observed (s = 1):                 %.3e" % max(abs(y - m.step(y, 0.0 if i == 0 else 1.0)) for i, y in enumerate(ys)))
for fix in (False, True):
    m = Holt(l0, b0, hl, hb, hd, fix)
    errs = []
    for i, y in enumerate(ys):
        obs = y if i % 2 == 1 else None          # every other target null: each learned row has s = 2
        p = m.step(obs, 0.0 if i == 0 else 1.0)
        errs.append(abs(y - p))
    print("    every other target null (s = 2), %s: %.3e   (the trend's range: b0 = 2)" %
          ("slope (l'-l) phi^s/phi_s" if fix else "as written, slope (l'-l)/s", max(errs)))
# the same rows on a clock in seconds, hourly rows: half-lives times 3600, the trend per second
m = Holt(l0, b0 * phi / damped_steps(3600.0, hd * 3600.0), hl * 3600.0, hb * 3600.0, hd * 3600.0)
m.since = 3600.0
print("    the same rows an hour apart on a clock in seconds, half-lives x3600, b0 scaled to carry the same first step: %.3e" %
      max(abs(y - m.step(y, 0.0 if i == 0 else 3600.0)) for i, y in enumerate(ys)))
m = Holt(l0, b0 * phi / damped_steps(3600.0, hd * 3600.0), hl * 3600.0, hb * 3600.0, hd * 3600.0, fix=True)
m.since = 3600.0
print("    the same, slope (l'-l) phi^s/phi_s:          %.3e" %
      max(abs(y - m.step(y, 0.0 if i == 0 else 3600.0)) for i, y in enumerate(ys)))

print("(b) damped_steps(s) against phi*expm1(-s ln2/h)/expm1(-ln2/h), s = 3600 clock units")
for h in [1e6, 1e9, 1e12, 2.6e15, 1e16, 1e17]:
    try:
        got = damped_steps(3600.0, h)
    except ZeroDivisionError:
        got = float("nan")     # Rust: 0/0 = NaN, x/0 = inf
    k = math.log(2) / h
    want = math.exp(-k) * math.expm1(-3600.0 * k) / math.expm1(-k)
    print("    damping_half_life %.1e: got %.10g, want %.10g, relative error %.1e" % (h, got, want, abs(got - want) / want if got == got else float("nan")))
print("    fixed_gain: 1 - 2^(-s/h) at s/h = 1e-11: got %.6e, want %.6e" % (1.0 - 2.0 ** -1e-11, -math.expm1(-1e-11 * math.log(2))))
