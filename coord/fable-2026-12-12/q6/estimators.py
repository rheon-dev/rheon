"""Q6, standalone: small-sample behaviour of dispersion estimators at a known mean.
Gamma (phi = cv^2) and Tweedie p = 1.5 (Var = phi mu^1.5), mu = 1.35, n rows, 20,000 replicates.
Pearson: mean (y-mu)^2/V(mu). Deviance: mean unit deviance. ML (Gamma): the shape solving
log a - psi(a) = D/2. Reports each estimator's median, mean, and P(estimate < phi/2)."""
import numpy as np
from scipy import special, optimize
rng = np.random.default_rng(612)
MU, REP = 1.35, 20000

def tweedie(mu, phi, p, size):
    lam = mu ** (2 - p) / (phi * (2 - p)); alpha = (2 - p) / (p - 1); scale = phi * (p - 1) * mu ** (p - 1)
    n = rng.poisson(lam, size)
    return np.where(n > 0, rng.gamma(np.maximum(n, 1) * alpha, scale), 0.0)

def dev_gamma(y, mu): return 2 * (y / mu - 1 - np.log(y / mu))
def dev_tw(y, mu, p):
    return 2 * (np.where(y > 0, y ** (2 - p), 0.0) / ((1 - p) * (2 - p)) - y * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p))
def ml_gamma(D):
    s = np.maximum(D / 2, 1e-12)
    a = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)        # Minka's start
    for _ in range(3):                                              # Newton on log a - psi(a) = s
        a = a - (np.log(a) - special.digamma(a) - s) / (1 / a - special.polygamma(1, a))
        a = np.maximum(a, 1e-6)
    return 1 / a, 1 / ((3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s))

def show(name, est, phi):
    print(f"    {name:22s} median {np.median(est)/phi:5.2f}  mean {est.mean()/phi:5.2f}  P(< phi/2) {np.mean(est < phi/2):.3f}  P(< phi/4) {np.mean(est < phi/4):.3f}")

for fam, cvs in (("gamma", (0.5, 1.0, 2.0)), ("tweedie", (1.0, 2.0))):
    for cv in cvs:
        phi = cv * cv
        for n in (4, 8, 15, 30, 80):
            if fam == "gamma":
                y = rng.gamma(1 / phi, MU * phi, (REP, n)); P = ((y - MU) ** 2 / MU ** 2).mean(1); D = dev_gamma(y, MU).mean(1)
            else:
                y = tweedie(MU, phi, 1.5, (REP, n)); P = ((y - MU) ** 2 / MU ** 1.5).mean(1); D = dev_tw(y, MU, 1.5).mean(1)
            print(f"{fam} cv {cv} (phi {phi}), n {n}:" + (f"  share of zeros {np.mean(y == 0):.2f}" if fam == "tweedie" else ""))
            show("Pearson", P, phi); show("mean deviance", D, phi)
            if fam == "gamma":
                ml, mk = ml_gamma(D); show("ML (shape from D)", ml, phi); show("ML, closed form", mk, phi)
            show("max(Pearson, deviance)", np.maximum(P, D), phi)
