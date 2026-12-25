"""Checks of PLAN 1076's bound, independent of the Rust code (mpmath / numpy)."""
import numpy as np, mpmath as mp
from scipy.optimize import brentq, minimize_scalar, minimize

sig = lambda m: 1/(1+np.exp(-m))
def h(m):
    e = np.exp(-abs(m)); return e/(1+e)**2
def c(m):
    m = abs(m); return np.tanh(m/2)/(2*m) if m > 1e-8 else 0.25

# 1. where h = c/2 at lambda 0 (the classical Newton divergence point of log-loss)
turn = brentq(lambda m: h(m)-c(m)/2, 1, 4)
print("turn h=c/2 at", turn)
# independent: Newton on softplus(x)-x/2 maps x -> -x at this point
newton = lambda x: x-(sig(x)-.5)/h(x)
print("  Newton map of turn:", newton(turn), "(should be -turn)")
# 2. sup of c/2 - h
r = minimize_scalar(lambda m: -(c(m)/2-h(m)), bounds=(1,10), method='bounded', options={'xatol':1e-12})
print("sup c/2-h =", -r.fun, "at", r.x)
r2 = minimize_scalar(lambda m: -(c(m)-h(m)), bounds=(1,10), method='bounded', options={'xatol':1e-12})
print("sup c-h =", -r2.fun, "at", r2.x)
# band where c-h>0.1
xs = np.linspace(0.01,12,120000); band = xs[np.array([c(x)-h(x) for x in xs])>0.1]
print("c-h>0.1 on margins", band.min(), band.max())
# 3. mp check of the bound's least-ness: curvature just below c fails
mp.mp.dps = 40
def sp(z): return mp.log1p(mp.e**z) if z < 0 else z + mp.log1p(mp.e**(-z))
for m in [0.5, 2.2, 3.6, 40, 800]:
    cm = mp.tanh(mp.mpf(m)/2)/(2*m)
    q = lambda z, k: sp(m)+(z-m)/(1+mp.e**(-m))+k*(z-m)**2/2
    worst = min(q(z,cm)-sp(z) for z in mp.linspace(-3*m-5, 3*m+5, 4001))
    below = min(q(z,cm*(1-mp.mpf(10)**-6))-sp(z) for z in mp.linspace(-3*m-5, 3*m+5, 4001))
    print(f"m={m}: min(Q_c - L) = {mp.nstr(worst,5)}; with c(1-1e-6): {mp.nstr(below,5)}; Q(-m)-L(-m) = {mp.nstr(q(-mp.mpf(m),cm)-sp(-mp.mpf(m)),5)}")
