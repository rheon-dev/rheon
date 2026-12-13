from scipy import stats
n=20000
def frac(out, lo=0):
    s = out["withheld_reason_y"][lo:]
    vc = dict(s.value_counts().iter_rows()); tot=len(s)
    return {str(k): round(v/tot,3) for k,v in vc.items()}
for fam, dist in [("johnsonsu", stats.johnsonsu(a=0.0, b=1.2)), ("johnsonsu", stats.johnsonsu(a=-0.5, b=1.5)), ("johnsonsu", stats.norm()),
                  ("nig", stats.norminvgauss(a=1.5,b=0.3)), ("nig", stats.norm()), ("t", stats.t(4)), ("t", stats.norm()), ("ged", stats.gennorm(1.3)), ("skewt", stats.t(5))]:
  for hl in [20.0, 500.0, float("inf")]:
    res=[]
    for seed in range(4):
        y = dist.rvs(n, random_state=np.random.default_rng(100+seed))
        out = run(fam, y, half_life=hl)
        res.append(frac(out, 5000).get("not_converged",0.0))
    print(fam, dist.dist.name, dist.args, dist.kwds, "hl", hl, "not_converged frac (rows 5000+):", res)
