"""X1: a one-way start gated by a fixed-level test that is tried again until it passes.
garch.rs:144-149: tries double while the buffer grows, then one try per `bound` new rows on
the latest `bound` rows, "no count of tries ends the wait". Under the null (no process to
find) each try on fresh rows passes with probability alpha, so the chance the stream ever
starts is 1 - (1 - alpha)^tries. Bound rows from the reviews: garch, one target, 256 KB:
16,372 (M3-3); two targets 8,181; dcc, ten series: 2,696 (M4-5). alpha = 0.001 is the
documented level of each try (taken at face value: an upper figure if the test is
conservative at the boundary, a lower one if the nuisance parameter inflates it)."""
import math
from scipy import stats
alpha = 0.001
print("chance a stream with nothing to find is ever started, by rows fed")
print(f"{'model (rows a try at the cap)':34s}" + "".join(f"{n:>12,}" for n in (10**5, 10**6, 10**7, 10**8)))
for name, bound, n0 in (("garch, 1 target (16,372)", 16372, 64), ("garch, 2 targets (8,181)", 8181, 64), ("dcc, 10 series (2,696)", 2696, 64)):
    row = []
    for n in (10**5, 10**6, 10**7, 10**8):
        doubling = max(0, int(math.log2(min(n, bound) / n0)) + 1)
        tries = doubling + max(0, (n - bound) // bound)
        row.append(1 - (1 - alpha) ** tries)
    print(f"{name:34s}" + "".join(f"{p:12.3f}" for p in row))
print()
print("the same with the level spent over the tries, alpha_j = alpha / (j (j + 1)), which sums to alpha:")
print("  chance ever started <= 0.001 at any length; the cut the j-th try must reach (chi2, 2 df):")
for j in (1, 2, 10, 100, 1000, 10000):
    print(f"    try {j:>6,}: {stats.chi2.isf(alpha / (j * (j + 1)), 2):6.1f}   (chi2 3 df: {stats.chi2.isf(alpha / (j * (j + 1)), 3):6.1f})")
