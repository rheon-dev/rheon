# Exact check of ewm_moments' unbiased-form expectations by enumeration.
import itertools, numpy as np
from scipy import stats
vals = np.array([-1.0, 0.3, 2.5]); pr = np.array([0.5, 0.3, 0.2])
mu = (vals*pr).sum(); mu2 = ((vals-mu)**2*pr).sum(); mu3=((vals-mu)**3*pr).sum(); mu4=((vals-mu)**4*pr).sum()
w = np.array([1.0, 0.7, 2.0, 0.4, 1.3]); n=len(w); p = w/w.sum()
r2,r3,r4 = (p**2).sum(), (p**3).sum(), (p**4).sum()
E = dict(c2=0,c3=0,c4=0,c22=0)
for idx in itertools.product(range(3), repeat=n):
    z = vals[list(idx)]; q = pr[list(idx)].prod()
    m = (p*z).sum(); d = z-m
    c2=(p*d**2).sum(); c3=(p*d**3).sum(); c4=(p*d**4).sum()
    E['c2']+=q*c2; E['c3']+=q*c3; E['c4']+=q*c4; E['c22']+=q*c2*c2
print('c2', E['c2'], (1-r2)*mu2)
print('c3', E['c3'], (1-3*r2+2*r3)*mu3)
print('c4', E['c4'], (1-4*r2+6*r3-3*r4)*mu4 + (6*r2-6*r3+9*r4-9*r2**2)*mu2**2)
print('c22', E['c22'], (r2-2*r3+r4)*mu4 + (1-3*r2+2*r3-3*r4+3*r2**2)*mu2**2)
# equal weights vs scipy kstat
rng=np.random.default_rng(1); x=rng.gamma(2.0,size=11); n=len(x)
r2,r3,r4=1/n,1/n**2,1/n**3
m=x.mean(); c2=((x-m)**2).mean(); c3=((x-m)**3).mean(); c4=((x-m)**4).mean()
a1=1-4*r2+6*r3-3*r4; a2=6*r2-6*r3+9*r4-9*r2*r2; b1=r2-2*r3+r4; b2=1-3*r2+2*r3-3*r4+3*r2*r2
det=a1*b2-a2*b1
M4=(b2*c4-a2*c2*c2)/det; U22=(a1*c2*c2-b1*c4)/det
print('k4', M4-3*U22, stats.kstat(x,4))
print('k3', c3/(1-3*r2+2*r3), stats.kstat(x,3))
uv=c2/(1-r2)
print('kurt', (M4-3*U22+3*(c2/(1-r2))**2)/uv**2, stats.kurtosis(x,bias=False,fisher=False))
print('skew', (c3/(1-3*r2+2*r3))/uv**1.5, stats.skew(x,bias=False))
# small-n dets
for n in (1,2,3,4):
    r2,r3,r4=1/n,1/n**2,1/n**3
    a1=1-4*r2+6*r3-3*r4; a2=6*r2-6*r3+9*r4-9*r2*r2; b1=r2-2*r3+r4; b2=1-3*r2+2*r3-3*r4+3*r2*r2
    print(n,'den3',1-3*r2+2*r3,'det4',a1*b2-a2*b1, 'terms', a1*b2, a2*b1)
