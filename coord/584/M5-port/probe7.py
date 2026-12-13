from scipy import stats
n=4000
y = stats.t(4).rvs(n, random_state=np.random.default_rng(3))
for fam in ["t","skewt","ged","johnsonsu","nig"]:
    for wv in [1.0, 1e-100, 1e-160, 1e-200, 1e90]:
        out = run(fam, y, w=np.full(n, wv), half_life=1000.0)
        vc = dict(out["withheld_reason_y"].cast(pl.String).fill_null("ok").value_counts().iter_rows())
        first = out["withheld_reason_y"].cast(pl.String).fill_null("ok").to_list()
        first_started = next((i for i,r in enumerate(first) if r not in ("no_weight","degenerate_variance","not_converged")), None)
        print(f"{fam:10s} weight {wv:8.0e}: {vc}  first reporting row {first_started}  last loc {out['loc_y'][-1]} scale {out['scale_y'][-1]}")
