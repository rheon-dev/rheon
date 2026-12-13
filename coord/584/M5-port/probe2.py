rng = np.random.default_rng(2)
for fam in ["t","skewt","ged","johnsonsu","nig"]:
    for hl in [float("inf"), 200.0]:
        y = rng.standard_t(4, 6000)
        y[5] = 1e80      # one usable outlier (|y| <= 1e100) before the start
        out = run(fam, y, half_life=hl)
        vc = dict(out["withheld_reason_y"].tail(3000).value_counts().iter_rows())
        y3 = rng.standard_t(4, 6000); y3[3000] = 1e80   # after the start
        out3 = run(fam, y3, half_life=hl)
        vc3 = dict(out3["withheld_reason_y"].tail(2000).value_counts().iter_rows())
        print(fam, hl, "early outlier, last 3000:", vc, "| outlier at 3000, last 2000:", vc3, "last scale", out3["scale_y"][-1], out3["loc_y"][-1])
