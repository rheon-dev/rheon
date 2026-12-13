"""DDM as drift/ddm.rs @3d174eac1 (and river's binary.DDM) computes it, on stationary error streams:
flags per stream, and the same with the minimum moved only where the deviation s is above 0."""
import math, numpy as np
from river.drift import binary
def ddm(errs, warm=30, thr=3.0, need_s=False):
    n=0; p=0.0; pmin=smin=psmin=math.inf; flags=0
    for x in errs:
        n+=1; p+=(1.0/n)*((1.0 if x else 0.0)-p); s=math.sqrt(p*(1-p)/n)
        if n>warm:
            if p+s<=psmin and (s>0 or not need_s): pmin,smin=p,s; psmin=p+s
            if pmin!=math.inf and p+s>pmin+thr*smin:
                flags+=1; n=0; p=0.0; pmin=smin=psmin=math.inf
    return flags
rng=np.random.default_rng(21)
# the port against river on one stream
e=rng.random(100_000)<0.002
d=binary.DDM(); f=0
for v in e: d.update(bool(v)); f+=d.drift_detected
print("port against river, error rate 0.002, 100,000 rows:", ddm(e), "and", f, "flags")
N=100_000
for rate in [0.05,0.01,0.0027,0.001]:
    a=[]; b=[]
    for rep in range(40):
        e=rng.random(N)<rate
        a.append(ddm(e)); b.append(ddm(e,need_s=True))
    a=np.array(a); b=np.array(b)
    print(f"error rate {rate}: errors per stream {N*rate:.0f}; flags per stream as coded: mean {a.mean():.1f}, median {np.median(a):.0f}, max {a.max()}; with the minimum only where s > 0: mean {b.mean():.2f}, max {b.max()}")
