"""Port of Coverage (calibration.rs @3d174eac1) under a horizon: the binomial Wald with the null lag 0
where positive and the empirical lag 0 otherwise. How does it behave on calibrated streams?"""
import numpy as np
from scipy import stats
class Coverage:
    def __init__(s,q,lags): s.q=q; s.lags=lags; s.w=s.w2=s.d=0.0; s.p=[0.0]*lags; s.ring=[]; s.g=0.0
    def update(s, below, lam, w=1.0):
        l2=lam*lam
        s.g*=l2; s.w*=lam; s.w2*=l2; s.d*=lam; s.p=[v*l2 for v in s.p]; s.ring=[v*lam for v in s.ring]
        d=(1.0 if below else 0.0)-s.q
        s.w+=w; s.w2+=w*w; s.d+=w*d
        u=w*d; s.g+=u*u
        for l,b in enumerate(s.ring): s.p[l]+=u*b
        s.ring.insert(0,u); s.ring=s.ring[:s.lags]
    def parts(s):
        l1=s.lags+1.0
        lagged=sum((1-(l+1)/l1)*v for l,v in enumerate(s.p))
        null=s.q*(1-s.q)*s.w2+2*lagged
        emp=s.g+2*lagged
        return null, emp
    def wald(s):
        null,emp=s.parts()
        var = null if null>0 else emp
        return (s.d*s.d/var if var>0 else None), (s.d*s.d/emp if emp>0 else None), null, emp

def stream(rng, n, q, h):
    """Calibrated q-quantile of an h-step overlapping sum: y below the true quantile."""
    e=rng.standard_normal(n+h)
    y=np.array([e[i:i+h].sum()/np.sqrt(h) for i in range(n)])
    return y < stats.norm.ppf(q)

if __name__=="__main__":
    crit=stats.chi2.ppf(0.95,1)
    print("calibrated streams: share of rows with wald > chi2(1) 5% value (3.84), the largest wald, and the rows with 0 < null variance < 5% of the empirical one")
    for (q,h,hl) in [(0.9,5,np.inf),(0.9,5,50),(0.9,20,50),(0.95,20,100),(0.5,5,50),(0.99,5,200),(0.9,20,200)]:
        lam = 1.0 if np.isinf(hl) else 0.5**(1/hl)
        rows=rej=rej_e=tiny=0; worst=0.0; worst_at=None; early_rej=0; early=0
        for seed in range(60):
            rng=np.random.default_rng(seed)
            c=Coverage(q,2*h)
            for i,b in enumerate(stream(rng, 1500, q, h)):
                c.update(b, lam)
                w,we,null,emp=c.wald()
                if w is None: continue
                rows+=1; rej+= w>crit; rej_e += (we is not None and we>crit)
                if 0<null<0.05*emp: tiny+=1
                if w>worst: worst, worst_at = w,(seed,i,null,emp,c.d)
                if i<4*h: early+=1; early_rej+= w>crit
        print(f"q={q} h={h} L={2*h} hl={hl}: P(reject) used={rej/rows:.3f} emp-lag0={rej_e/rows:.3f}; first 4h rows: {early_rej/max(early,1):.3f}; rows with tiny positive null var={tiny/rows:.5f}; max wald={worst:.1f} at (seed,row,null,emp,d)={worst_at}")
