from scipy import stats
import time
n=20000
y = stats.norminvgauss(a=1.5,b=0.5).rvs(n, random_state=np.random.default_rng(1))
for fam in ["normal","t","skewt","ged","johnsonsu","nig"]:
    for kw,label in [({"quantiles":[0.05,0.95],"es_levels":[0.05]},"2q+1es"),({}, "no levels"), ({"quantiles":[0.01,0.05,0.25,0.5,0.75,0.95,0.99],"es_levels":[0.01,0.05]},"7q+2es")]:
        fit = rp.spec.dist_fit("d", targets=["y"], family=fam, half_life=2000.0, **kw)
        df = pl.DataFrame({"y": y})
        b = rp.ModelBank([fit])
        t0=time.perf_counter(); out=b.fit_predict(df); dt=time.perf_counter()-t0
        print(f"{fam:10s} {label:10s} {dt/n*1e6:8.2f} us/row")
