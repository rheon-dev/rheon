from scipy import stats
from jsu import *
for seed in [1,3,0]:
    y = stats.norm().rvs(30000, random_state=np.random.default_rng(100+seed))
    f = JsuFit(moved=True)
    for i,x in enumerate(y):
        f.step(x)
        if i in (50,200,1000,5000,29999):
            th=f.theta; dl=math.exp(th[3]); lam=math.exp(th[1]); om=math.exp(1/dl**2); Om=th[2]/dl
            mean = th[0]-lam*math.sqrt(om)*math.sinh(Om); var=0.5*lam*lam*(om-1)*(om*math.cosh(2*Om)+1)
            ll = logpdf(y[:i+1], th).mean(); lln = stats.norm(y[:i+1].mean(), y[:i+1].std()).logpdf(y[:i+1]).mean()
            print(seed, i, "xi %.3f lam %.3f gamma %.3f delta %.3f | mean %.3f sd %.3f | mean ll %.5f normal ll %.5f diff*n %.2f" % (th[0], lam, th[2], dl, mean, math.sqrt(var), ll, lln, (ll-lln)*(i+1)))
