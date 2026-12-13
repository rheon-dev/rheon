"""M17: relative RMSE and bias of the HLL++ estimate (hll.rs count_from_rank_counts, ported; tables
read from datasketch.hyperloglog_const, bit-equal to hll_tables.rs per check_tables.py) against
Ertl's (2017) improved estimator, which reads the same rank histogram and no table."""
import sys, importlib.util, math
import numpy as np
spec = importlib.util.spec_from_file_location("hc", sys.argv[1]); hc = importlib.util.module_from_spec(spec); spec.loader.exec_module(hc)
def hist(n, p, rng):
    m = 1 << p
    h = rng.integers(0, 1 << 63, size=n, dtype=np.int64).astype(np.uint64) * np.uint64(2) + rng.integers(0, 2, size=n, dtype=np.int64).astype(np.uint64)
    j = (h & np.uint64(m - 1)).astype(np.int64)
    rest = (h >> np.uint64(p)).astype(np.float64)  # 64-p bits; float log2 good enough for rank (ranks > 52-p never matter here)
    bl = np.where(rest > 0, np.floor(np.log2(np.maximum(rest, 1))) + 1, 0).astype(np.int64)
    rho = (64 - p) - bl + 1
    reg = np.zeros(m, dtype=np.int64)
    np.maximum.at(reg, j, rho)
    return np.bincount(reg, minlength=66 - p)
def hllpp(c, p):
    m = float(1 << p); zeros = c[0]
    if zeros > 0:
        lc = m * math.log(m / zeros)
        if lc <= hc._thresholds[p - 4]:
            return lc
    s = sum(float(cnt) * 2.0 ** (-r) for r, cnt in enumerate(c) if cnt)
    e = (0.7213 / (1.0 + 1.079 / m)) * m * m / s
    if e <= 5.0 * m:
        raw = np.array(hc._raw_estimate[p - 4]); bias = np.array(hc._bias[p - 4])
        nn = np.argsort((e - raw) ** 2)[:6]
        return e - float(np.mean(bias[nn]))
    return e
def sigma(x):
    if x == 1.0: return math.inf
    y, z = 1.0, x
    while True:
        x *= x; zo = z; z += x * y; y += y
        if z == zo: return z
def tau(x):
    if x == 0.0 or x == 1.0: return 0.0
    y, z = 1.0, 1.0 - x
    while True:
        x = math.sqrt(x); zo = z; y *= 0.5; z -= (1 - x) ** 2 * y
        if zo == z: return z / 3.0
def ertl(c, p):
    m = float(1 << p); q = 64 - p
    z = m * tau(1.0 - c[q + 1] / m)
    for k in range(q, 0, -1):
        z = 0.5 * (z + c[k])
    z += m * sigma(c[0] / m)
    return m * m / (2.0 * math.log(2.0) * z)
rng = np.random.default_rng(17)
for p, trials in ((8, 4000), (12, 400)):
    m = 1 << p; se = 1.04 / math.sqrt(m)
    print(f"p={p} m={m} 1.04/sqrt(m)={se:.4f} lc_threshold={hc._thresholds[p-4]} 5m={5*m}")
    print("   n/m      n   hll++ rmse  bias   | ertl rmse  bias   (relative)")
    for f in (0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 10.0):
        n = int(f * m)
        a = np.empty(trials); b = np.empty(trials)
        for t in range(trials):
            c = hist(n, p, rng)
            a[t] = hllpp(c, p); b[t] = ertl(c, p)
        ra, rb = (a - n) / n, (b - n) / n
        print(f"  {f:5.1f} {n:7d}   {np.sqrt(np.mean(ra**2)):.4f} {np.mean(ra):+.4f} | {np.sqrt(np.mean(rb**2)):.4f} {np.mean(rb):+.4f}")
