"""M17: check()'s random_walk rule (python/rheon/polars/_check.py): tau > MacKinnon 5% cv at
adjacent >= 25. (a) the coefficients against statsmodels; (b) how often the rule flags a
stationary AR(1), and white noise, by n, with the 25-row floor and without it; (c) the same with
the condition 'the lag-1 slope is told from 0 and not from 1' in place of a row count."""
import numpy as np
from statsmodels.tsa.adfvalues import mackinnoncrit
from statsmodels.tsa.stattools import adfuller
def cv(n):
    inv = 1.0 / n
    return -2.86154 - 2.8903 * inv - 4.234 * inv * inv - 40.04 * inv ** 3
for n in (5, 10, 25, 50, 100, 1000):
    print("n", n, "check.py", round(cv(n), 5), "statsmodels 5%", round(float(mackinnoncrit(N=1, regression="c", nobs=n)[1]), 5))
rng = np.random.default_rng(3)
def stats(x):
    a, b = x[:-1], x[1:]
    n = len(a)
    saa = ((a - a.mean()) ** 2).sum(); sab = ((a - a.mean()) * (b - b.mean())).sum(); sbb = ((b - b.mean()) ** 2).sum()
    rho = sab / saa
    se = np.sqrt(max(sbb - sab * rho, 0.0) / ((n - 2) * saa))
    return n, rho, se
# one statsmodels cross-check of tau
x = np.cumsum(rng.standard_normal(200))
n, rho, se = stats(x)
print("tau ours", (rho - 1) / se, "adfuller(maxlag=0, regression='c')", adfuller(x, maxlag=0, regression="c", autolag=None)[0])
T_CRIT = 1.96
print("\nshare flagged random_walk (2000 draws): rule now [adjacent>=25] | no floor | 'slope told from 0 (t>1.96) and not from 1'")
for phi in (0.0, 0.5, 0.7, 0.9, 1.0):
    for rows in (8, 12, 20, 26, 40, 60, 101, 400):
        now = nofloor = dual = 0
        for _ in range(2000):
            e = rng.standard_normal(rows + 50)
            x = np.empty(rows + 50); x[0] = e[0]
            for t in range(1, rows + 50):
                x[t] = phi * x[t - 1] + e[t]
            x = x[50:] if phi < 1 else x[50:]
            n, rho, se = stats(x)
            tau = (rho - 1) / se
            flag = tau > cv(n)
            nofloor += flag
            now += flag and n >= 25
            dual += flag and (rho / se > T_CRIT)
        print(f"phi={phi:.1f} adjacent={rows-1:4d}: {now/2000:.3f} | {nofloor/2000:.3f} | {dual/2000:.3f}")
