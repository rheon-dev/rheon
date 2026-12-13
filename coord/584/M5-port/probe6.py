from scipy import stats
n=100000
for fam in ["johnsonsu","nig"]:
  for seed in range(4):
    y = stats.norm().rvs(n, random_state=np.random.default_rng(100+seed))
    out = run(fam, y, half_life=float("inf"))
    r = out["withheld_reason_y"].cast(pl.String).fill_null("ok").to_numpy()
    segs=[]
    for lo,hi in [(0,1000),(1000,5000),(5000,20000),(20000,50000),(50000,100000)]:
        s=r[lo:hi]; segs.append({k:int((s==k).sum()) for k in np.unique(s)})
    sc = out["scale_y"].to_numpy()
    print(fam, seed, segs)
    idx=[999,4999,19999,49999,99999]
    print("   scale at", idx, [None if sc[i] is None else float(sc[i]) for i in idx], "loc", [out["loc_y"][i] for i in idx])
