"""ReliabilityBins (class_metrics.rs @3d174eac1) assigns p to bin min(floor(p*B), B-1). sklearn's
calibration_curve (strategy='uniform') assigns by np.searchsorted(np.linspace(0,1,B+1)[1:-1], p).
Where do they part on probabilities that sit on a bin edge (the in-tree discrete grid, linspace(0.05,0.95,19))?"""
import numpy as np, math
from sklearn.calibration import calibration_curve
B=10
grid=np.linspace(0.05,0.95,19)
edges=np.linspace(0.0,1.0,B+1)
print("p                      rheon bin  sklearn bin")
diff=0
for p in list(grid)+[0.1,0.2,0.3,0.6,0.7,1.0,0.0]:
    rb=min(math.floor(p*B),B-1); sb=int(np.searchsorted(edges[1:-1],p))
    mark = "  <-- differ" if rb!=sb else ""
    diff+= rb!=sb
    if abs(p*B-round(p*B))<1e-9: print(f"{p!r:22} {rb:9d} {sb:11d}{mark}")
print("on-edge values that differ:", diff)
# ECE on a stream of one-decimal probabilities, both rules
rng=np.random.default_rng(0); p=np.round(rng.random(20000),1); y=(rng.random(20000)<np.clip(p+0.03,0,1)).astype(float)
def ece(binid):
    tot=0.0
    for b in range(B):
        m=binid==b
        if m.any(): tot+=m.mean()*abs(y[m].mean()-p[m].mean())
    return tot
rb=np.minimum(np.floor(p*B).astype(int),B-1); sb=np.searchsorted(edges[1:-1],p)
print("one-decimal probabilities: ECE rheon rule", round(ece(rb),5), " sklearn rule", round(ece(sb),5), " rows binned differently:", int((rb!=sb).sum()), "of", len(p))
