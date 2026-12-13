from scipy import stats
from nig import *
from tfit import TFit
from skt import SkewTFit, hansen_rvs
N=4000
for HL in [20.0, 100.0]:
  lam_d = 0.5**(1/HL)
  for name, mk, gen in [("t on t4", lambda: TFit(), lambda r: stats.t(4).rvs(N, random_state=r)),
                      ("skewt on hansen(5,.4)", lambda: SkewTFit(), lambda r: hansen_rvs(N, 5, 0.4, r)),
                      ("jsu on jsu(.5,1.5)", lambda: Fit4(JsuFam, moved=True), lambda r: stats.johnsonsu(a=0.5, b=1.5).rvs(N, random_state=r)),
                      ("nig on nig(1.5,.5)", lambda: Fit4(NigFam, moved=True), lambda r: stats.norminvgauss(a=1.5, b=0.5).rvs(N, random_state=r))]:
    tot = dict(n=0, nc=0, chk=0, ex1=0, w1=0, c1=0, c3=0, share_fail=0, re=0)
    for seed in range(2):
        y = gen(np.random.default_rng(500+seed)); f = mk()
        for i,x in enumerate(y):
            if hasattr(f, "conv"): c = f.conv()
            else: c = f.verdict() != "nc"
            if i >= 200:
                tot['n'] += 1; tot['nc'] += (not c)
                if f.theta is not None and i % 10 == 0:
                    k = min(i, int(60*HL)); om = lam_d**np.arange(k-1, -1, -1.0)
                    ex = f.exact_ratio(y[i-k:i], om)
                    if ex is not None:
                        tot['chk'] += 1; tot['ex1'] += ex <= 1; tot['w1'] += (not c) and ex <= 1; tot['c1'] += c and ex > 1; tot['c3'] += c and ex > 3
                        tot['share_fail'] += (not c) and (f.tr.w < 0.5*f.mom.w)
            f.step(x, 1.0, lam_d)
        tot['re'] += f.tr.reanchors
    print(f"half-life {HL:5.0f} {name:22s}: withheld {tot['nc']/tot['n']:.3f} | checks {tot['chk']} exact<=1x {tot['ex1']} | withheld&exact<=1x {tot['w1']} (of which trusted share under half: {tot['share_fail']}) | converged&exact>1x {tot['c1']} >3x {tot['c3']} | reanchors {tot['re']}", flush=True)
