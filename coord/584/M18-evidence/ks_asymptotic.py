"""health_ks.rs @3d174eac1: asymptotic_two_sided_p (Smirnov + Stephens' correction), used where n1 != n2 and
n1*n2 > 250,000, against scipy's exact two-sample p-value, on both sides of the switch.
Also: what the in-tree test's check (abs gap < 1e-3 against scipy 'asymp') can see."""
import numpy as np, math
from scipy import stats
from scipy.stats._stats_py import _compute_outer_prob_inside_method, _attempt_exact_2kssamp
def asym(n1,n2,d):
    if d<=0: return 1.0
    if d>=1: return 0.0
    en=math.sqrt(n1*n2/(n1+n2)); z=(en+0.12+0.11/en)*d
    if z>=0.7:
        s=0.0
        for k in range(1,201):
            t=math.exp(-2*z*z*k*k); s+= t if k%2==1 else -t
            if t<=0.25*2.220446049250313e-16*abs(s): break
        return min(max(2*s,0),1)
    a=math.pi**2/(8*z*z); s=0.0
    for k in range(1,201):
        m=2*k-1; t=math.exp(-m*m*a); s+=t
        if t<=0.25*2.220446049250313e-16*s: break
    return min(max(1-math.sqrt(2*math.pi)/z*s,0),1)
def exact(n1,n2,d):
    g=math.gcd(n1,n2); ok,dd,p=_attempt_exact_2kssamp(n1,n2,g,d,'two-sided'); assert ok; return p
print("n1 n2 product  D      exact p      rheon asymptotic   ratio    scipy 'asymp'")
for (n1,n2) in [(625,400),(626,400),(800,400),(1000,300),(5000,51),(20000,13),(32000,8),(30000,9)]:
    lcm=n1*n2//math.gcd(n1,n2)
    for target in [0.5,0.05,0.01,1e-4]:
        # find the lattice D whose exact p is nearest the target
        en=math.sqrt(n1*n2/(n1+n2)); d0=stats.kstwobign.isf(target)/en
        h=max(1,round(d0*lcm)); d=h/lcm
        pe=exact(n1,n2,d); pa=asym(n1,n2,d)
        ps=stats.kstwo.sf(d,np.round(n1*n2/(n1+n2)))
        used = "exact" if n1*n2<=250000 else "asymptotic"
        print(f"{n1:6d} {n2:4d} {n1*n2:8d} {d:.5f} {pe:.6g}  {pa:.6g}  {(pa/pe if pe>0 else float("nan")):6.3f}  {ps:.6g}   [{used} is used]")
