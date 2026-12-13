"""X2 evidence: EDDM as drift/eddm.rs:98-124 computes it (a line-for-line port), on stationary streams:
how many flags a stream of 100,000 rows raises with nothing changed, as coded and with the largest p'+2s'
moving only once the 30-error floor has passed (the floor guards the flag, not the maximum it is read against).
Run: uv run --no-sync python -I .claude/coord/584/X2-evidence/eddm_port.py"""
import math
import numpy as np


def run(errs, warm=30, beta=0.9, max_after_floor=False):
    n = last = errors = 0
    k = mean = sq = 0.0
    pmax = -1.0
    flags = 0
    for e in errs:
        n += 1
        if not e:
            continue
        errors += 1
        d = n - last
        old = mean
        k += 1.0
        mean += (d - mean) / k
        sq += (d - old) * (d - mean)
        last = n
        if n > warm:
            var = sq / (k - 1.0) if k > 1.0 else 0.0
            p2s = mean + 2.0 * math.sqrt(var)
            if max_after_floor and errors <= warm:
                continue
            if p2s > pmax:
                pmax = p2s
            elif errors > warm and p2s / pmax < beta:
                flags += 1
                n = last = errors = 0
                k = mean = sq = 0.0
                pmax = -1.0
    return flags


rng = np.random.default_rng(30)
print("error rate | flags a stationary stream of 100,000 rows: as coded (mean, max) | maximum moves only past the floor (mean, max)")
for p in (0.2, 0.05, 0.01):
    a, b = [], []
    for _ in range(30):
        errs = rng.random(100_000) < p
        a.append(run(errs))
        b.append(run(errs, max_after_floor=True))
    print(f"  {p:<5}    | {np.mean(a):7.1f}, {max(a):4d}   per 1,000 errors: {1000 * np.mean(a) / (p * 1e5):6.2f} | "
          f"{np.mean(b):7.1f}, {max(b):4d}   per 1,000 errors: {1000 * np.mean(b) / (p * 1e5):6.2f}")
