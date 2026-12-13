"""Port of Breaks (crates/rheon-core/src/breaks.rs @3d174eac1), lags > 0, no indicator:
how large does cusum get on rows where the null lag-0 variance is positive but nearly cancelled?"""
import numpy as np
SCALE_ROWS = 10.0
class Breaks:
    def __init__(s, lags):
        s.lags=lags; s.p1=[0.0]*lags; s.ring1=[]; s.g1=0.0
        s.s1=s.s2=s.z1=s.z2=0.0; s.v1=s.v2=s.vq=0.0
    def studentized(s, v):
        if s.v2<=0 or s.v1*s.v1 < SCALE_ROWS*s.v2: return None
        ms=s.vq/s.v1
        return v/np.sqrt(ms) if ms>0 else None
    def age(s, lam):
        l2=lam*lam
        s.g1*=l2; s.s1*=lam; s.s2*=l2; s.z1*=lam; s.z2*=lam
        s.v1*=lam; s.v2*=l2; s.vq*=lam
        s.p1=[p*l2 for p in s.p1]; s.ring1=[r*lam for r in s.ring1]
    def update(s, v, lam, w=1.0):
        z=s.studentized(v)
        s.age(lam)
        if z is not None:
            s.z1+=w*z
            u1=w*z; s.g1+=u1*u1
            for l,b in enumerate(s.ring1): s.p1[l]+=u1*b
            s.ring1.insert(0,u1); s.ring1=s.ring1[:s.lags]
            s.s1+=w; s.s2+=w*w; s.z2+=w*z*z
        s.v1+=w; s.v2+=w*w; s.vq+=w*v*v
    def bart(s):
        l1=s.lags+1.0
        return sum((1-(l+1)/l1)*v for l,v in enumerate(s.p1))
    def factors(s):
        if s.s2<=0: return None
        null=1+2*s.bart()/s.s2
        emp=(s.g1+2*s.bart())/s.s2
        return null, emp
    def cusum(s, r=1.0):
        f=s.factors()
        if f is None: return None
        null,emp=f
        used = null if null>0 else emp
        if used<=0: return None
        return s.z1/np.sqrt(r*s.s2*used), s.z1/np.sqrt(r*s.s2*emp) if emp>0 else None, null, emp

def run(seed, lags, hl, n=4000, ar=None, h=None):
    """Stationary stream; h: overlapping h-step target residuals (MA(h-1)); returns rows where null in (0, small)."""
    rng=np.random.default_rng(seed); lam=0.5**(1/hl)
    b=Breaks(lags); out=[]
    e=rng.standard_normal(n+ (h or 1))
    for i in range(n):
        v = e[i:i+h].sum()/np.sqrt(h) if h else e[i]
        b.update(v, lam)
        c=b.cusum()
        if c: out.append((i,)+c)
    return out

if __name__=="__main__":
    # the review test's own scenario: 300 normal rows then +-5 alternating, lags 4, half-life 20
    rng=np.random.default_rng(5); lam=0.5**(1/20); b=Breaks(4)
    print("alternating shocks (the in-tree test's scenario): row, cusum(used), cusum(empirical lag0), null factor, empirical factor")
    for i in range(340):
        v = rng.standard_normal() if i<300 else (5.0 if i%2==0 else -5.0)
        b.update(v, lam)
        c=b.cusum()
        if i>=298 and c: print(i, *(None if x is None else round(float(x),4) for x in c))
    # stationary null streams: the distribution of the null factor and the largest |cusum| while null factor is small
    print("\nstationary null streams, h-step overlapping residuals, L=2h, memory = half-life hl")
    for (h,hl) in [(5,20),(10,20),(20,20),(20,50),(5,200),(20,200)]:
        worst=[];small=0;rows=0;rej_used=0;rej_emp=0;neg=0
        for seed in range(40):
            for (i,cu,ce,null,emp) in run(seed, 2*h, hl, n=3000, h=h)[200:]:
                rows+=1
                if null<=0: neg+=1
                if 0<null<0.1:
                    small+=1; worst.append(abs(cu))
                rej_used+= abs(cu)>1.96
                rej_emp += (ce is not None and abs(ce)>1.96)
        print(f"h={h} L={2*h} hl={hl}: rows={rows} null<=0: {neg/rows:.4f}  0<null<0.1: {small/rows:.4f} max|cusum| there={max(worst) if worst else None}  P(|cusum|>1.96) used={rej_used/rows:.3f} emp-lag0={rej_emp/rows:.3f}")
