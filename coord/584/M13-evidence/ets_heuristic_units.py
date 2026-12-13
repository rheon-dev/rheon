"""holt's heuristic start (holt/ets.rs heuristic(), fit_start(), learn()), ported line for line, additive
season, undamped trend. The heuristic's slope is the least-squares line through ten values against
x = 1..10: a slope per ROW. fit_start() stores it as `trend`, which carried() multiplies by the clock step
s: a slope per CLOCK UNIT. The two are one number only where rows are one clock unit apart.
Same rows twice: on a row clock (step 1, period m), and hourly on a clock in seconds (step 3600,
period 86400 s, every half-life times 3600). The recursion itself is unit-free without damping, so the two
runs should predict the same numbers."""
import math, numpy as np

def decay(s, h): return 1.0 if math.isinf(h) else 2.0 ** (-(s / h))
def fixed_gain(lam, w=1.0):
    a = 1.0 - lam; return w * a / (lam + w * a)

def heuristic(y, phase, m):
    n = len(y); back = m // 2
    def ma(i):
        if i < back or i + (m - 1 - back) >= n: return math.nan
        return sum(y[i - back:i - back + m]) / m
    trend = [(math.nan if i == 0 else (ma(i) + ma(i + 1)) / 2) if m % 2 == 0 else ma(i) for i in range(n)]
    sums = [0.0] * m; counts = [0] * m
    for i in range(n):
        if not math.isnan(trend[i]):
            sums[phase[i]] += y[i] - trend[i]; counts[phase[i]] += 1
    seas = [s / c for s, c in zip(sums, counts)]
    mean = sum(seas) / m
    seas = [v - mean for v in seas]
    base = [v for v in trend if not math.isnan(v)][:10]
    k = len(base); xbar = (k + 1) / 2; ybar = sum(base) / k
    sxx = sum((x - xbar) ** 2 for x in range(1, k + 1))
    sxy = sum((i + 1 - xbar) * v for i, v in enumerate(base))
    slope = sxy / sxx
    return ybar - slope * xbar, slope, seas

def run(y, m, step, hl, hb, hs, fix=False):
    P = m * step
    start_rows = max(5, -(-(10 + 2 * (m // 2)) // m)) * m
    held = []; since = step; clock = 0.0          # since = first_step = P/m
    level = trend = None; season = None; season_at = None
    preds = []
    def learn(yv, s, at, p):
        nonlocal level, trend
        g = fixed_gain(decay(s, hl)); big_l = level + trend * s
        new = g * yv - g * season[p] + (1 - g) * big_l
        gap = P if math.isnan(season_at[p]) else at - season_at[p]
        gs = fixed_gain(decay(gap, hs))
        fac = gs * yv - gs * big_l + (1 - gs) * season[p]
        h = fixed_gain(decay(s, hb))
        trend = h * (new - level) / s + (1 - h) * trend
        level = new; season[p] = fac; season_at[p] = at
    for i, yv in enumerate(y):
        d = 0.0 if i == 0 else step
        clock += d; p = i % m; s = since + d
        if level is None:
            preds.append(math.nan)
            held.append((yv, s, clock, p)); since = 0.0
            if len(held) >= start_rows:
                level, trend, season = heuristic([h[0] for h in held], [h[3] for h in held], m)
                if fix: trend /= step            # a slope per clock unit: the rows are `step` apart
                season_at = [math.nan] * m
                for (hy, hs_, hat, hp) in held: learn(hy, hs_, hat, hp)
            continue
        preds.append(level + trend * s + season[p])
        learn(yv, s, clock, p); since = 0.0
    return np.array(preds), trend

rng = np.random.default_rng(11)
m, n = 24, 24 * 30
t = np.arange(n)
y = list(100.0 + 0.05 * t + 4 * np.sin(2 * np.pi * t / m) + 0.3 * rng.standard_normal(n))
hl, hb, hs = 3.0, 20.0, 40.0          # the second-opinion test's half-lives, in rows
rows, b_rows = run(y, m, 1.0, hl, hb, hs)
secs, b_secs = run(y, m, 3600.0, hl * 3600, hb * 3600, hs * 3600)
fixd, b_fix = run(y, m, 3600.0, hl * 3600, hb * 3600, hs * 3600, fix=True)
first = 5 * m
e_rows = np.abs(rows[first:] - np.array(y[first:])); e_secs = np.abs(secs[first:] - np.array(y[first:]))
print(f"true slope 0.05 a row. Row clock: first prediction error {e_rows[0]:.2f}, rms over the next 100 rows {np.sqrt(np.mean(e_rows[:100]**2)):.2f}")
print(f"clock in seconds, hourly rows, as written: first prediction error {e_secs[0]:.1f}, rms over the next 100 rows "
      f"{np.sqrt(np.mean(e_secs[:100]**2)):.1f}, rows until within 2x the row clock's error: "
      f"{next((i for i in range(len(e_secs)-50) if np.sqrt(np.mean(e_secs[i:i+50]**2)) < 2*np.sqrt(np.mean(e_rows[i:i+50]**2))), None)}")
print(f"clock in seconds, slope divided by the rows' step: max |pred - row clock's pred| = {np.nanmax(np.abs(fixd[first:] - rows[first:])):.2e}")
