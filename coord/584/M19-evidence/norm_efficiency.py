"""M19: Gaussian efficiency (E psi')^2 / E psi^2 of each norm at the default tuning norms.rs gives."""
import numpy as np
from scipy import integrate, stats
pdf = stats.norm.pdf
def eff(w, hi):
    psi = lambda z: z * w(abs(z))
    h = 1e-6
    dpsi = lambda z: (psi(z + h) - psi(z - h)) / (2 * h)
    pts = np.linspace(-hi, hi, 41)
    a = integrate.quad(lambda z: dpsi(z) * pdf(z), -hi, hi, limit=800, points=pts)[0]
    b = integrate.quad(lambda z: psi(z) ** 2 * pdf(z), -hi, hi, limit=800, points=pts)[0]
    return a * a / b
print("huber 1.345 ", round(eff(lambda u: 1.0 if u <= 1.345 else 1.345 / u, 12), 4))
print("tukey 4.685 ", round(eff(lambda u: (1 - (u / 4.685) ** 2) ** 2 if u < 4.685 else 0.0, 12), 4))
print("andrews 1.339", round(eff(lambda u: (np.sin(u / 1.339) / (u / 1.339) if u > 0 else 1.0) if u <= np.pi * 1.339 else 0.0, 12), 4))
def hampel(u, a=2.0, b=4.0, c=8.0):
    return 1.0 if u <= a else a / u if u <= b else a * (c - u) / (u * (c - b)) if u < c else 0.0
print("hampel 2,4,8 ", round(eff(hampel, 12), 4))
print("ramsay 0.3   ", round(eff(lambda u: np.exp(-0.3 * u), 12), 4))
