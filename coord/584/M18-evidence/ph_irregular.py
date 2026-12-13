"""Page-Hinkley as drift.rs @3d174eac1 computes it (delta 0.5, threshold 20, the defaults without a clock),
on i.i.d. |N(0,1)| errors, no decay: false alarms at steps of 1, steps ~ Exp(1), and steps of 0.1 nine
times in ten and 9.1 otherwise (each of mean 1) -- the three clocks the CUSUM's docstring measures."""
import numpy as np
def run(steps, e, delta=0.5, thr=20.0):
    w=mean=cum=mn=0.0; flags=0
    for d,x in zip(steps,e):
        w=w+1.0; mean+=(x-mean)/w; cum+=d*(x-mean-delta)
        if cum<mn: mn=cum
        if cum-mn>thr:
            flags+=1; w=mean=cum=mn=0.0
    return flags
rng=np.random.default_rng(5); N=600_000
e=np.abs(rng.standard_normal(N))
print("unit steps:", run(np.ones(N),e), "flags in", N)
print("Exp(1) steps:", run(rng.exponential(1.0,N),e), "flags in", N)
print("0.1 / 9.1 steps:", run(np.where(rng.random(N)<0.9,0.1,9.1),e), "flags in", N)
