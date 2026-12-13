from scipy import stats
rng = np.random.default_rng(3)
n=40000
for fam in ["t","johnsonsu","nig","skewt"]:
  for big in [1e70, 1e80]:
    y = stats.johnsonsu(a=0.0, b=1.2).rvs(n, random_state=rng)
    clean = run(fam, y, half_life=20.0)
    y2 = y.copy(); y2[300] = big
    dirty = run(fam, y2, half_life=20.0)
    print(fam, big, "clean last 5000:", dict(clean["withheld_reason_y"].tail(5000).value_counts().iter_rows()),
          "| with outlier at row 300, last 5000:", dict(dirty["withheld_reason_y"].tail(5000).value_counts().iter_rows()),
          "scale", clean["scale_y"][-1], dirty["scale_y"][-1])
