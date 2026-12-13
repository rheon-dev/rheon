"""rheon's exact_order.rs quantile formulas (transcribed) against Polars rolling_quantile_by,
over every window length n = 1..12 and a grid of q, including the levels where h = (n-1) q is a half."""
import math, itertools
import polars as pl
print("polars", pl.__version__)

def rust_round(h):  # f64::round: half away from zero
    return math.floor(h + 0.5) if h >= 0 else -math.floor(-h + 0.5)

def rheon(sorted_v, q, interp):
    n = len(sorted_v); h = (n - 1.0) * q; last = n - 1
    if interp == "nearest": return sorted_v[min(rust_round(h), last)]
    if interp == "lower": return sorted_v[min(math.floor(h), last)]
    if interp == "higher": return sorted_v[min(math.ceil(h), last)]
    if interp == "equiprobable": return sorted_v[min(int(max(math.ceil(n * q) - 1.0, 0.0)), last)]
    lo = min(math.floor(h), last); hi = min(math.ceil(h), last)
    a, b = sorted_v[lo], sorted_v[hi]
    if a == b: return a
    if interp == "midpoint": return (a + b) / 2.0
    return (h - lo) * (b - a) + a

qs = [0.0, 0.1, 0.125, 0.25, 0.3, 1/3, 0.37, 0.5, 0.625, 2/3, 0.7, 0.75, 0.875, 0.9, 1.0]
bad = {}
total = 0
for n in range(1, 13):
    # one window of n rows: integer clock 0..n-1, window n, read at the last row
    vals = [float((7 * i * i + 3 * i) % 23) + 0.25 * i for i in range(n)]
    df = pl.DataFrame({"t": list(range(n)), "x": vals})
    for q in qs:
        for interp in ["nearest", "higher", "lower", "midpoint", "linear", "equiprobable"]:
            want = df.select(pl.col("x").rolling_quantile_by("t", window_size=f"{n}i", quantile=q, interpolation=interp))["x"][-1]
            got = rheon(sorted(vals), q, interp)
            total += 1
            if want != got:
                bad.setdefault(interp, []).append((n, q, want, got))
print("cases", total)
for k, v in bad.items():
    print(k, len(v), "mismatches; first:", v[:6])
if not bad: print("no mismatches")
