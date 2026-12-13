import json, numpy as np
o, n = json.load(open("old-wild.json")), json.load(open("new-wild.json"))
truth = np.array([1.0, 2.0, -1.0])
for seed in (22, 3, 49):
    for c in ("2000", "8000"):
        print(f"seed {seed:2d} at {c}: OLS {np.round(o[c]['ols'][seed], 2)} (to truth {o[c]['ols_to_truth'][seed]:.2f}) | 1.6.0 {np.round(o[c]['coef'][seed], 2)} to OLS {o[c]['to_ols'][seed]:.2f} to truth {o[c]['to_truth'][seed]:.2f} | cc-D {np.round(n[c]['coef'][seed], 2)} to OLS {n[c]['to_ols'][seed]:.2f} to truth {n[c]['to_truth'][seed]:.2f}")
for c in ("2000", "8000"):
    for tag, d in (("1.6.0", o), ("cc-D", n)):
        co, ol = np.asarray(d[c]["coef"]), np.asarray(d[c]["ols"])
        which = np.argmax(np.abs(co - ol), axis=1)
        print(f"{c} {tag}: the coefficient carrying the gap to OLS: intercept in {int((which == 0).sum())} of 50 seeds; fit's intercept to truth, mean |.| {np.mean(np.abs(co[:,0]-1)):.3f}; OLS's intercept to truth, mean {np.mean(ol[:,0]-1):.3f} (3e4/n = {3e4/int(c):.2f}); slopes to truth, mean |.| {np.mean(np.abs(co[:,1:]-truth[1:])):.3f}; OLS's slopes to truth {np.mean(np.abs(ol[:,1:]-truth[1:])):.3f}")
    a, b = np.asarray(o[c]["to_truth"]), np.asarray(n[c]["to_truth"])
    print(f"{c}: gap to truth: 1.6.0 worst {a.max():.2f} p95 {np.quantile(a,.95):.2f} median {np.median(a):.2f} mean {a.mean():.2f} | cc-D worst {b.max():.2f} p95 {np.quantile(b,.95):.2f} median {np.median(b):.2f} mean {b.mean():.2f}; closer to the truth than OLS is: 1.6.0 {int((a < np.asarray(o[c]['ols_to_truth'])).sum())}/50, cc-D {int((b < np.asarray(n[c]['ols_to_truth'])).sum())}/50")
o, n = json.load(open("old-wild128k.json")), json.load(open("new-wild128k.json"))
print("fifty other streams (drawn at 128,000 rows), worst gap to OLS by rows:", {c: (round(max(o[c]["to_ols"]), 3), round(max(n[c]["to_ols"]), 3)) for c in o})
print("  times rows / 3e4:", {c: (round(max(o[c]["to_ols"]) * int(c) / 3e4, 3), round(max(n[c]["to_ols"]) * int(c) / 3e4, 3)) for c in o})
print("  median gap to truth by rows:", {c: (round(float(np.median(o[c]["to_truth"])), 3), round(float(np.median(n[c]["to_truth"])), 3)) for c in o})
