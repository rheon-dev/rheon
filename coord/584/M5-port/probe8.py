from scipy import stats
n=20000
for fam in ["t","skewt","ged","johnsonsu","nig"]:
  for big in [None, 30.0, 1e3]:
    res=[]
    for seed in range(3):
        y = stats.t(4).rvs(n, random_state=np.random.default_rng(200+seed))
        if big: y[5] = big
        out = run(fam, y)
        r = out["withheld_reason_y"].cast(pl.String).fill_null("ok").to_numpy()
        res.append(round(float((r[1000:]=="not_converged").mean()),3))
    print(f"{fam:10s} t(4), value {big} at row 5, no decay: not_converged share of rows 1000-20000 over 3 seeds: {res}")
