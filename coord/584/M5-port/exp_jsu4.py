from scipy import stats
from jsu import *
for seed in [1,3]:
    y = stats.norm().rvs(30000, random_state=np.random.default_rng(100+seed))
    f = JsuFit(moved=True)
    prev=None; big=[]
    for i,x in enumerate(y):
        th0 = None if f.theta is None else f.theta.copy(); info0 = None if f.theta is None else f.info.copy()
        f.step(x)
        if th0 is not None:
            d = f.theta-th0; r2 = d@info0@d
            if r2 > 1e-3 or abs(d[3])>0.3:
                big.append((i, x, r2, th0, f.theta.copy()))
    print("seed", seed, "rows with a step of radius2>1e-3 (information at the fit before) or |d ln delta|>0.3:", len(big))
    for (i,x,r2,a,b) in big[-12:]:
        ev = np.linalg.eigvalsh(expected_info(a))
        print("  row %d y %.3f radius2 %.2e  before xi %.2f lnlam %.2f gam %.2f lndel %.2f -> after xi %.2f lnlam %.2f gam %.2f lndel %.2f | info eig min %.2e max %.2e" % (i,x,r2,*a,*b, ev[0], ev[-1]))
