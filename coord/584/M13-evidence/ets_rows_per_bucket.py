"""holt's fixed forms: the seasonal gain is gamma = 1 - 0.5^(gap/h), gap the clock since the phase was last
learned (ets.rs learn()). With several rows in a bucket the first row of each visit meets a gap of nearly a
season and every later row of the visit a gap of one step: the visit's weight sits on its first row.
Additive season, no trend, the level known and held (so only the season's estimate is at issue):
m = 24 buckets a day, r rows a bucket, noise sd 1, seasonal_half_life 7 days. The season's estimate after
60 days, rms error over the buckets and 40 seeds, against a weighted mean of the same rows at the same
decay (each row at its weight times 0.5^(age/h), the library's rule everywhere else)."""
import math, numpy as np
def run(r, seed, days=60, m=24, h_days=7.0, mode="fixed"):
    rng = np.random.default_rng(seed)
    P = float(m * r); h = h_days * P; step = 1.0
    true = 3.0 * np.sin(2 * np.pi * np.arange(m) / m)
    S = true.copy(); last = np.full(m, np.nan); W = np.zeros(m)
    # the weight a phase holds at saturation: r rows a visit, each visit 0.5^(P/h) of the one before
    W[:] = r / (1.0 - 0.5 ** (P / h))
    clock = 0.0
    for i in range(days * m * r):
        clock += step
        p = (i // r) % m
        y = true[p] + rng.standard_normal()
        gap = P if math.isnan(last[p]) else clock - last[p]
        lam = 0.5 ** (gap / h)
        if mode == "fixed":
            a = 1.0 - lam; g = a / (lam + a)
        else:
            g = 1.0 / (lam * W[p] + 1.0); W[p] = lam * W[p] + 1.0
        S[p] = g * y + (1.0 - g) * S[p]      # level 0, known: S' = g (y - L) + (1 - g) S
        last[p] = clock
    return np.sqrt(np.mean((S - true) ** 2))
for r in (1, 4, 60):
    fx = np.mean([run(r, s) for s in range(40)]); wm = np.mean([run(r, s, mode="mean") for s in range(40)])
    print(f"rows a bucket {r:2d}: rms error of the season, fixed gain {fx:.3f}, weighted mean {wm:.3f}, ratio {fx/wm:.2f} (sqrt(r) = {math.sqrt(r):.2f})")
