"""tests/test_smaller_options_oracles.py:1016-1032 @3d174eac1 holds the asymptotic branch of ks_p to
`abs(got_p - scipy_asymp_p) < 1e-3`. What is the p-value it is compared with?"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
from ks_asymptotic import asym, exact
rng = np.random.default_rng(9)
n = 150
x = np.concatenate([rng.standard_normal(75), rng.standard_normal(75) + 3.0])
y = 2.0 * x + rng.standard_normal(n) * 0.2
x_big = np.concatenate([rng.standard_normal(800), rng.standard_normal(500) + 0.35])
a, b = x_big[-1201:-401], x_big[-401:-1]
ref = stats.ks_2samp(a, b, method="asymp")
print("the test's reference: D =", ref.statistic, " scipy asymp p =", ref.pvalue)
print("rheon's asymptotic form at that D:", asym(len(a), len(b), ref.statistic), " exact:", exact(len(a), len(b), ref.statistic))
print("the tolerance 1e-3 is", 1e-3/ref.pvalue, "times the p-value: any ks_p under 1e-3 passes")
