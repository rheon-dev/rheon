"""The Gamma's shape from its mean unit deviance D: ln a - psi(a) = D/2. The closed form
a ~ (3 - h + sqrt((h - 3)^2 + 24 h)) / (12 h), h = D/2 (Minka 2002), against the root, and the
information a row carries on ln(phi): a^2 psi'(a) - a, against Pearson's 1/(2 + 6 phi) and the
chi-square's 1/2."""
import numpy as np
from scipy.special import digamma, polygamma
from scipy.optimize import brentq

worst = 0.0
print("phi      D/2      closed/exact   info a row on ln(phi): likelihood   Pearson   chi-square")
for phi in [0.01, 0.05, 0.25, 0.5, 1, 2, 4, 9, 16, 50]:
    a = 1 / phi
    h = np.log(a) - digamma(a)
    closed = (3 - h + np.sqrt((h - 3) ** 2 + 24 * h)) / (12 * h)
    exact = brentq(lambda t: np.log(t) - digamma(t) - h, 1e-9, 1e9)
    worst = max(worst, abs(closed / exact - 1))
    print(f"{phi:<8} {h:<8.4f} {closed / exact:<14.4f} {a * a * polygamma(1, a) - a:<34.3f} {1 / (2 + 6 * phi):<9.3f} 0.5")
hs = np.exp(np.linspace(np.log(1e-4), np.log(60), 2000))
err = []
for h in hs:
    closed = (3 - h + np.sqrt((h - 3) ** 2 + 24 * h)) / (12 * h)
    exact = brentq(lambda t: np.log(t) - digamma(t) - h, 1e-9, 1e9)
    err.append(closed / exact - 1)
err = np.array(err)
print(f"closed form over D/2 in [1e-4, 60]: shape off by {err.min():+.4f} to {err.max():+.4f} (phi the other way)")
