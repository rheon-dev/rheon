from scipy import stats
from tfit import TFit
from skt import SkewTFit, hansen_rvs
import trusted
N=4000
def mk(cls, k):
    f = cls(); f.adapt_k = k; return f
for HL in [20.0, 60.0, 200.0]:
  lam_d = 0.5**(1/HL)
  for name, cls, gen in [("t on t4", TFit, lambda r: stats.t(4).rvs(N, random_state=r)), ("skewt on hansen(5,.4)", SkewTFit, lambda r: hansen_rvs(N, 5, 0.4, r))]:
    for k in [None, 2.0, 4.0]:
      tot = dict(n=0, nc=0, chk=0, ex1=0, w1=0, c1=0, c3=0, re=0)
      for seed in range(3):
        y = gen(np.random.default_rng(500+seed)); f = mk(cls, k)
        for i,x in enumerate(y):
            c = f.conv() if hasattr(f, "conv") else f.verdict() != "nc"
            if i >= 200:
                tot['n'] += 1; tot['nc'] += (not c)
                if f.theta is not None and i % 10 == 0:
                    kk = min(i, int(60*HL)); om = lam_d**np.arange(kk-1, -1, -1.0)
                    ex = f.exact_ratio(y[i-kk:i], om)
                    if ex is not None:
                        tot['chk'] += 1; tot['ex1'] += ex <= 1; tot['w1'] += (not c) and ex <= 1; tot['c1'] += c and ex > 1; tot['c3'] += c and ex > 3
            f.step(x, 1.0, lam_d)
        tot['re'] += f.tr.reanchors
      print(f"half-life {HL:5.0f} {name:22s} radius2 {'0.2' if k is None else 'max(0.2, %g*bound/W)' % k:22s}: withheld {tot['nc']/tot['n']:.3f} | checks {tot['chk']} exact<=1x {tot['ex1']} | withheld&exact<=1x {tot['w1']} | converged&exact>1x {tot['c1']} >3x {tot['c3']} | reanchors {tot['re']}", flush=True)
