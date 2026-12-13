"""Breaks' long-run factor under a horizon: the code's (1 + 2B/S2 where positive, else (G1 + 2B)/S2) against
the ratio form (G1 + 2B)/G1 (the terms' own long-run factor on the null's lag 0), which is >= 0 for any terms."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from breaks_switch import Breaks
def cus(b):
    if b.s2<=0: return None
    B=b.bart(); null=1+2*B/b.s2; emp=(b.g1+2*B)/b.s2
    used = null if null>0 else emp
    ratio=(b.g1+2*B)/b.g1 if b.g1>0 else None
    return (b.z1/np.sqrt(b.s2*used) if used>0 else np.nan, b.z1/np.sqrt(b.s2*ratio) if ratio and ratio>0 else np.nan)
for (h,hl,shift) in [(5,200,0),(20,200,0),(5,50,0),(5,200,1.0),(20,200,1.0),(5,200,1000.0),(20,20,1000.0)]:
    lam=0.5**(1/hl); rej=np.zeros(2); rows=0; first=[]
    for seed in range(40):
        rng=np.random.default_rng(seed); b=Breaks(2*h); n=2400
        e=rng.standard_normal(n+h)
        for i in range(n):
            v=e[i:i+h].sum()/np.sqrt(h) + (shift if i>=2000 else 0.0)
            b.update(v,lam); c=cus(b)
            if c is None: continue
            if shift==0 and i>300: rows+=1; rej+=np.abs(c)>1.96
            if shift!=0 and 2000<=i<2000+4*h: rows+=1; rej+=np.abs(c)>1.96
            if shift!=0 and i==2000: first.append(c)
    extra = "" if not first else f"  the break's own row (median) used/ratio = {np.round(np.median(np.array(first),axis=0),1)}"
    print(f"h={h} L={2*h} hl={hl} shift={shift}: P(|cusum|>1.96) used/ratio = {np.round(rej/rows,3)}{extra}")
