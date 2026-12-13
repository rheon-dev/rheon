"""Three long-run variances for Coverage's Wald under a horizon, on calibrated and miscalibrated streams:
used   = null lag 0 + 2*lagged where positive, else empirical lag 0 + 2*lagged   (the code @3d174eac1)
emp    = empirical lag 0 + 2*lagged                                          (Newey-West, always >= 0)
ratio  = null lag 0 * (empirical lag 0 + 2*lagged) / empirical lag 0          (null level x empirical long-run factor)"""
import numpy as np
from scipy import stats
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from coverage_switch import Coverage
crit=stats.chi2.ppf(0.95,1)
def stream(rng,n,q_true,q_pred,h):
    e=rng.standard_normal(n+h); y=np.array([e[i:i+h].sum()/np.sqrt(h) for i in range(n)])
    return y < stats.norm.ppf(q_pred)   # prediction is the q_pred quantile; nominal level q_true
for (q,h,hl,qp) in [(0.9,5,50,0.9),(0.9,5,200,0.9),(0.9,20,200,0.9),(0.95,20,400,0.95),(0.9,5,200,0.8),(0.9,20,200,0.8)]:
    lam=0.5**(1/hl); n=np.zeros(3); rows=0; mx=np.zeros(3)
    for seed in range(60):
        rng=np.random.default_rng(1000+seed); c=Coverage(q,2*h)
        for b in stream(rng,2000,q,qp,h):
            c.update(b,lam)
            null,emp=c.parts()
            if c.w2<=0: continue
            lagged=(emp-c.g)/2; null0=q*(1-q)*c.w2
            used = null if null>0 else emp
            ratio = null0*emp/c.g if c.g>0 else 0
            ws=[c.d**2/v if v>0 else 0 for v in (used,emp,ratio)]
            rows+=1; n+=np.array(ws)>crit; mx=np.maximum(mx,ws)
    print(f"q={q} h={h} hl={hl} predicted quantile={qp}: P(wald>3.84) used/emp/ratio = {np.round(n/rows,3)}  max = {np.round(mx,1)}")
