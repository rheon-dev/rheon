"""SignedConformal (conformal_variants.rs @3d174eac1): m_hi and m_lo step apart, with no clamp; the shown
interval is [pred - m_lo*sigma, pred + m_hi*sigma]. How often is lo > hi (m_lo + m_hi < 0)?
The tracker's own coverage un-crosses the bounds before it scores; step_conformal_multi writes them as they are."""
import numpy as np
from scipy import stats
def run(s, alpha=0.1, rate=0.05):
    z=stats.norm.ppf(1-alpha/2); mlo=mhi=z; crossed=0; n=0
    for r in s:
        if mlo+mhi<0: crossed+=1
        n+=1
        miss_hi = r>mhi; miss_lo = -r>mlo
        mhi+=rate*(float(miss_hi)-alpha/2); mlo+=rate*(float(miss_lo)-alpha/2)
    return crossed/n
rng=np.random.default_rng(2)
N=200_000
print("scaled residual r/sigma constant at 1 (a biased fit of a noiseless target): lo > hi on", f"{run(np.ones(N)):.3f}", "of rows")
for sd in [0.001,0.01,0.05,0.2]:
    print(f"r/sigma = 1 + {sd} N(0,1) (bias {1/sd:.0f} times the noise): lo > hi on {run(1+sd*rng.standard_normal(N)):.4f} of rows; at conformal_rate 0.5: {run(1+sd*rng.standard_normal(N), rate=0.5):.4f}")
print("r/sigma = N(0,1):", run(rng.standard_normal(N)))
