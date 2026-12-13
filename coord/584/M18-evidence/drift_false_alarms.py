"""False alarms of the row-counted detectors on stationary streams, with river (the library's oracle for
their flags) at river's defaults, which are rheon's."""
import numpy as np
from river import drift
from river.drift import binary
rng=np.random.default_rng(11)
N=200_000
x=np.abs(rng.standard_normal(N))
k=drift.KSWIN(alpha=0.005, window_size=100, stat_size=30, seed=1)
f=0
for v in x[:100_000]:
    k.update(float(v)); f+=k.drift_detected
print(f"KSWIN defaults on 100,000 i.i.d. |N(0,1)|: {f} flags, one per {100_000/max(f,1):.0f} rows")
# with the paper's correction alpha/stat_size
k=drift.KSWIN(alpha=0.005/30, window_size=100, stat_size=30, seed=1); f=0
for v in x[:100_000]:
    k.update(float(v)); f+=k.drift_detected
print(f"KSWIN at alpha/stat_size on the same rows: {f} flags")
a=drift.ADWIN(); f=0
for v in x: a.update(float(v)); f+=a.drift_detected
print(f"ADWIN defaults on {N} i.i.d. |N(0,1)|: {f} flags")
for p in [0.3,0.1,0.01,0.001]:
    e=rng.random(N)<p
    d=binary.DDM(); f=0
    for v in e: d.update(bool(v)); f+=d.drift_detected
    ed=binary.EDDM(); g=0
    for v in e: ed.update(bool(v)); g+=ed.drift_detected
    print(f"error rate {p}: DDM {f} flags in {N} rows (one per {N/max(f,1):.0f}); EDDM {g} flags (one per {N/max(g,1):.0f})")
