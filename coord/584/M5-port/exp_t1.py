from scipy import stats
from tfit import *
N=20000
def pareto_half(n, rng):
    u = rng.uniform(size=n); s = np.where(rng.uniform(size=n) < 0.5, -1.0, 1.0)
    return s * u**-2.0
def gen(name, rng):
    if name == "pareto1/2": return pareto_half(N, rng)
    if name == "cauchy": return stats.t(1).rvs(N, random_state=rng)
    if name == "t1.5": return stats.t(1.5).rvs(N, random_state=rng)
    if name == "t4": return stats.t(4).rvs(N, random_state=rng)
    if name == "t4+1e3@5": y = stats.t(4).rvs(N, random_state=rng); y[5] = 1e3; return y
    if name == "t4+1e6@5": y = stats.t(4).rvs(N, random_state=rng); y[5] = 1e6; return y
    if name == "norm": return rng.standard_normal(N)
for name in ["pareto1/2","cauchy","t1.5","t4","t4+1e3@5","t4+1e6@5","norm"]:
  for seed in range(3):
    y = gen(name, np.random.default_rng(200+seed))
    for start in ["moment","buffered"]:
        f = TFit(start=start); v=[]; first_ok=None; lns0=None; srow=None; chk=[]
        for i,x in enumerate(y):
            v.append(f.verdict())
            if f.theta is not None and lns0 is None: lns0 = f.theta[1]; srow = i
            if f.theta is not None and i % 50 == 0 and i > 0:
                ex = f.exact_ratio(y[:i], np.ones(i))
                chk.append((i, v[-1], ex))
                if first_ok is None and ex is not None and ex <= 1: first_ok = i
            f.step(x)
        v=np.array(v)
        cb3 = sum(1 for c in chk if c[1]!="nc" and c[2] is not None and c[2]>3)
        ok = sum(1 for c in chk if c[2] is not None and c[2]<=1)
        print(f"{name:10s} s{seed} {start:8s} start row {srow} lnscale0 {lns0:.2f} -> end {f.theta[1]:.2f} eta {f.theta[2]:.3f} | first exact<=1 at row {first_ok} | exact<=1 on {ok}/{len(chk)} checks | nc rows {(v=='nc').mean():.3f} | conv>3x {cb3} | end exact {chk[-1][2]:.3g}", flush=True)
