"""M17: live Pareto entries of the sliding HLL++ against the window's distinct count,
and where the default 256 KB cap (audit.rs fixed_state_bytes + 24/40 B an entry) is reached.
One column, distinct_cap 256 (default). All-distinct stream, so window rows = distinct values."""
import numpy as np
M64 = (1 << 64) - 1
def splitmix(k):
    z = (k + np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))
def reg_rank(keys, p):
    h = splitmix(keys)
    j = (h & np.uint64((1 << p) - 1)).astype(np.int64)
    rest = h >> np.uint64(p)
    # rho = leading zeros of rest in 64 bits - p + 1
    bl = np.zeros(len(rest), dtype=np.int64)
    nz = rest > 0
    bl[nz] = np.floor(np.log2(rest[nz].astype(np.float64))).astype(np.int64) + 1
    # fix float rounding of log2 near powers of two
    for _ in range(2):
        too_big = nz & ((rest >> np.clip(bl, 0, 63).astype(np.uint64)) > 0) & (bl < 64)
        bl[too_big] += 1
        too_small = nz & (bl > 0) & ((rest >> np.clip(bl - 1, 0, 63).astype(np.uint64)) == 0)
        bl[too_small] -= 1
    rho = (64 - p) - bl + 1
    return j, rho
def entries(n, p, rng):
    keys = rng.integers(0, M64, size=n, dtype=np.uint64)
    j, rho = reg_rank(keys, p)
    m = 1 << p
    # strict right-to-left maxima per register: walk from newest to oldest
    best = np.zeros(m, dtype=np.int64)
    live = 0
    for i in range(n - 1, -1, -1):
        if rho[i] > best[j[i]]:
            best[j[i]] = rho[i]
            live += 1
    return live
rng = np.random.default_rng(584)
DEFAULT = 256 * 1024
base = 256 * 16 + 5504
print("p  window_distinct  live_entries  entries/register  bytes_rows(24)  bytes_clock(40)  over_default_rows over_default_clock")
for p in (8, 10, 12, 14, 16):
    m = 1 << p
    fixed = base + 8 * m
    for n in (m // 4, m, 2 * m, 4 * m, 16 * m, 64 * m):
        if n > 2_000_000:
            continue
        e = np.mean([entries(n, p, rng) for _ in range(3)])
        br, bc = fixed + 24 * e, fixed + 40 * e
        print(f"{p:2d} {n:9d} {e:12.0f} {e/m:8.2f} {br:12.0f} {bc:12.0f} {br > DEFAULT!s:>6} {bc > DEFAULT!s:>6}")
    print(f"   fixed bytes at p={p}: {fixed}; entries the default cap leaves: rows {(DEFAULT-fixed)//24 if DEFAULT>fixed else 'none'}, clock {(DEFAULT-fixed)//40 if DEFAULT>fixed else 'none'}")
