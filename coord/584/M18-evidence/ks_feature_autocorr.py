"""feature_ks_window_rows / feature_ks_recent_rows: the share of rows whose ks_p falls under 0.01 on a
stationary feature, i.i.d. and AR(1). The two-sample KS null is two i.i.d. samples."""
import numpy as np
from scipy import stats
rng=np.random.default_rng(3)
for (window,recent) in [(60,20),(600,200)]:
    for rho in [0.0,0.5,0.9,0.95]:
        hits=tot=0
        for rep in range(6):
            n=window*8; e=rng.standard_normal(n); x=np.empty(n); x[0]=e[0]
            for i in range(1,n): x[i]=rho*x[i-1]+np.sqrt(1-rho*rho)*e[i]
            for t in range(window, n, max(1,recent//4)):
                ring=x[t-window:t]
                p=stats.ks_2samp(ring[:-recent], ring[-recent:], method="exact").pvalue
                hits+=p<0.01; tot+=1
        print(f"window {window}, recent {recent}, AR(1) at {rho}: ks_p < 0.01 on {hits/tot:.3f} of rows")
