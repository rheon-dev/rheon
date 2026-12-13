import numpy as np
from scipy import stats
rng = np.random.default_rng(2)
c = np.sqrt(2/np.pi)
def thresh(n, beta=0.99):
    g = np.sqrt(2*np.log(n))
    cn = g/c - (np.log(np.pi)+np.log(np.log(n)))/(2*c*g)
    sn = 1/(c*g)
    return cn + sn*(-np.log(-np.log(beta)))
VB = np.pi**2/4 + np.pi - 3   # asymptotic variance factor of BV's products mean (relative var of sigma^2 hat ~ VB/m)
reps, N = 200000, 400
r = rng.standard_normal((reps, N)); a = np.abs(r)
prod = a[:,1:]*a[:,:-1]; cs = np.cumsum(prod, axis=1)
any_plain = np.zeros(reps,bool); any_t = np.zeros(reps,bool)
for i in range(2, N):
    m = i-1; s2 = cs[:,m-1]/m; L = a[:,i]/np.sqrt(s2)
    th = thresh(i); p = 2*stats.norm.sf(c*th)
    nu = 2*m/VB
    tq = stats.t.isf(p/2, nu)/c
    any_plain |= L > th; any_t |= L > tq
print("plain", any_plain.mean(), "t-corrected", any_t.mean())
# steady state with lm_window_rows K: m = K-2 products, per-row false flag rate at n = 390
for K in [3, 5, 10, 30, 78, 270]:
    m = K-2
    x = rng.standard_normal((400000, K)); ax = np.abs(x)
    s2 = (ax[:,1:-1]*ax[:,:-2]).sum(axis=1)/m
    L = ax[:,-1]/np.sqrt(s2)
    th = thresh(390); p = 2*stats.norm.sf(c*th); nu = 2*m/VB
    print("K", K, "per-row flag rate %.5f"%(L>th).mean(), "nominal %.2e"%p, "t-corrected %.5f"%(L>stats.t.isf(p/2,nu)/c).mean())
