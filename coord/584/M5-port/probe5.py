from scipy import stats
rng = np.random.default_rng(5)
n=60000
for fam in ["normal","t","skewt","ged","johnsonsu","nig"]:
  for big in [1e76, 1e78]:
    y = stats.t(4).rvs(n, random_state=np.random.default_rng(7))
    clean = run(fam, y, half_life=20.0)
    y2 = y.copy(); y2[5] = big
    dirty = run(fam, y2, half_life=20.0)
    print(fam, big, "clean last 5000:", dict(clean["withheld_reason_y"].tail(5000).value_counts().iter_rows()),
          "| outlier at row 5:", dict(dirty["withheld_reason_y"].tail(5000).value_counts().iter_rows()),
          "scale", clean["scale_y"][-1], dirty["scale_y"][-1])
