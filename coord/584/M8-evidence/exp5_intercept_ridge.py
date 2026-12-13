"""The ridge on the intercept (R = 1, the default): the penalized fit glm tends to without decay,
against the maximum likelihood fit, for an intercept-only model at its expected counts."""
import numpy as np
from scipy.optimize import brentq
R = 1.0
print("binomial, logit: rate, rows -> intercept MLE, penalized, predicted rate / true, shift in SEs")
for rate in (0.01, 0.001):
    for n in (1_000, 10_000, 100_000, 1_000_000):
        ev = rate * n
        mle = np.log(rate / (1 - rate))
        pen = brentq(lambda b: ev - n / (1 + np.exp(-b)) - R * b, -40, 40)
        se = 1 / np.sqrt(n * rate * (1 - rate))
        print(f"  {rate:6} {n:9d}  {mle:7.3f} {pen:7.3f}  {(1/(1+np.exp(-pen)))/rate:6.3f}  {(pen-mle)/se:5.2f}")
print("poisson, log: mean, rows -> predicted mean / true, shift in SEs")
for mu in (0.01, 0.001, 1e3):
    for n in (1_000, 10_000, 100_000):
        pen = brentq(lambda b: n * mu - n * np.exp(b) - R * b, -40, 40)
        print(f"  {mu:6} {n:9d}  {np.exp(pen)/mu:6.3f}  {(pen-np.log(mu))*np.sqrt(n*mu):5.2f}")
print("gamma, log (W = 1): mean of the target in its units, rows -> predicted mean / true, shift in SEs (shape 2: SE = sqrt(0.5/n))")
for mu in (1e-8, 1e-4, 1.0, 1e6):
    for n in (300, 3_000, 30_000):
        # sum (y - mu)/mu = R b with y at its mean: n (m/e^b - 1) = R b
        pen = brentq(lambda b: n * (mu / np.exp(b) - 1) - R * b, -60, 60)
        print(f"  {mu:6} {n:9d}  {np.exp(pen)/mu:6.3f}  {(pen-np.log(mu))/np.sqrt(0.5/n):5.2f}")
