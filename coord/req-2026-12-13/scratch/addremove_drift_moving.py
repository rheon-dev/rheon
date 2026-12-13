"""Scratch: drift of O(1) add/remove variance over a churning pool.
Welford add + reverse-Welford remove, Neumaier-compensated shifted sums, and
exact (fractions) sums of x and x*x split by FMA-free exact products; truth by
fractions over the live pool. Mean 1e6, sd 1, pool 1000, 10^6 replacements."""
import math, random, statistics
from fractions import Fraction as F
import numpy as np

random.seed(3)
N, STEPS, MU = 1000, 200_000, 1e6
pool = [random.gauss(MU, 1.0) for _ in range(N)]

# Welford
n, mean, m2 = 0, 0.0, 0.0
def w_add(x):
    global n, mean, m2
    n += 1; d = x - mean; mean += d / n; m2 += d * (x - mean)
def w_rem(x):
    global n, mean, m2
    n -= 1; d = x - mean; mean -= d / n; m2 -= d * (x - mean)
# Neumaier shifted sums
K = pool[0]
s1 = [0.0, 0.0]; s2 = [0.0, 0.0]
def nadd(acc, v):
    t = acc[0] + v
    acc[1] += (acc[0] - t) + v if abs(acc[0]) >= abs(v) else (v - t) + acc[0]
    acc[0] = t
# exact
e1, e2 = F(0), F(0)
for x in pool:
    w_add(x); nadd(s1, x - K); nadd(s2, (x - K) ** 2); e1 += F(x); e2 += F(x) ** 2
checkpoints = {10**3, 10**4, 10**5, 200_000}
for step in range(1, STEPS + 1):
    i = random.randrange(N); old = pool[i]; new = random.gauss(MU * (1 + 9 * step / STEPS), 1.0); pool[i] = new
    w_rem(old); w_add(new)
    nadd(s1, -(old - K)); nadd(s1, new - K); nadd(s2, -((old - K) ** 2)); nadd(s2, (new - K) ** 2)
    e1 += F(new) - F(old); e2 += F(new) ** 2 - F(old) ** 2
    if step in checkpoints:
        truth = float(sum((F(x) - sum(map(F, pool)) / N) ** 2 for x in pool) / (N - 1))
        var_w = m2 / (n - 1)
        S1 = s1[0] + s1[1]; S2 = s2[0] + s2[1]
        var_n = (S2 - S1 * S1 / N) / (N - 1)
        var_e = float((e2 - e1 * e1 / N) / (N - 1))
        print(f"step {step:>8}: rel err welford {abs(var_w-truth)/truth:.2e}  neumaier-shifted {abs(var_n-truth)/truth:.2e}  exact {abs(var_e-truth)/truth:.2e}")
