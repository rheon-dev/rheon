from skt import *
import sys
N=6000; HL=1500.0; lam_d = 0.5**(1/HL)
import os; lams = [float(x) for x in os.environ["LAMS"].split(",")]
modes = [("end",0.2),("anchor",0.2),("mean",0.2),("min",0.2),("end",0.8),("none",0.2)]
for lam in lams:
  agg = {m: dict(nc=0, n=0, checks=0, ex_le1=0, c3=0, c1=0, w1=0, w03=0, re=0) for m in modes}
  for seed in range(3):
    y = hansen_rvs(N, 5, lam, np.random.default_rng(300+seed))
    for m in modes:
        f = SkewTFit(radius2=m[1], radius_mode=m[0]); a = agg[m]
        for i,x in enumerate(y):
            c = f.conv(); a['n'] += 1; a['nc'] += (not c)
            if f.theta is not None and i % 50 == 0 and i >= 100:
                om = lam_d**np.arange(i-1, -1, -1.0)
                ex = f.exact_ratio(y[:i], om)
                if ex is not None:
                    a['checks'] += 1; a['ex_le1'] += ex <= 1
                    a['c3'] += c and ex > 3; a['c1'] += c and ex > 1; a['w1'] += (not c) and ex <= 1; a['w03'] += (not c) and ex <= 0.3
            f.step(x, 1.0, lam_d)
        a['re'] += f.tr.reanchors
  for m in modes:
    a = agg[m]
    print(f"lambda {lam} radius {m[0]:6s} r2 {m[1]}: withheld rows {a['nc']/a['n']:.3f} | checks {a['checks']} exact<=1x {a['ex_le1']} | converged&exact>3x {a['c3']} converged&exact>1x {a['c1']} | withheld&exact<=1x {a['w1']} (<=0.3x {a['w03']}) | reanchors {a['re']}", flush=True)
