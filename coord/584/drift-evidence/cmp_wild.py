import json, numpy as np
import sys
P = sys.argv[1] if len(sys.argv) > 1 else "wild"
o = json.load(open(f"old-{P}.json")); n = json.load(open(f"new-{P}.json"))
def s(v):
    v = np.asarray(v); return f"worst {v.max():9.4g} (seed {int(v.argmax()):2d})  p95 {np.quantile(v, .95):9.4g}  median {np.median(v):9.4g}  mean {v.mean():9.4g}"
for c in o:
    print(f"--- {c} rows")
    for k in ("to_ols", "to_truth", "ols_to_truth", "clean_to_ols"):
        print(f"  {k:13s} old {s(o[c][k])}\n  {'':13s} new {s(n[c][k])}")
    a, b = np.asarray(o[c]["to_ols"]), np.asarray(n[c]["to_ols"])
    r = b / a
    print(f"  new/old per seed, gap to OLS: median {np.median(r):.3f}, quartiles {np.quantile(r, .25):.3f} {np.quantile(r, .75):.3f}, min {r.min():.3f} max {r.max():.3f}; seeds worse {int((r > 1).sum())}/50; geometric mean {np.exp(np.log(r).mean()):.3f}")
    a, b = np.asarray(o[c]["to_truth"]), np.asarray(n[c]["to_truth"])
    r = b / a
    print(f"  new/old per seed, gap to truth: median {np.median(r):.3f}, geometric mean {np.exp(np.log(r).mean()):.3f}; seeds worse {int((r > 1).sum())}/50")
# which coefficient carries the gap, and the sign
for c in ("2000", "8000"):
    for tag, d in (("old", o), ("new", n)):
        diff = np.asarray(d[c]["coef"]) - np.asarray(d[c]["ols"])
        print(c, tag, "mean |coef - ols| by coefficient", np.abs(diff).mean(0).round(3), "mean signed", diff.mean(0).round(3))
i = int(np.argmax(n["2000"]["to_ols"]))
print("new worst seed at 2000:", i, "old value there", o["2000"]["to_ols"][i], "new", n["2000"]["to_ols"][i])
print(" coef new", np.round(n["2000"]["coef"][i], 3), "old", np.round(o["2000"]["coef"][i], 3), "ols", np.round(n["2000"]["ols"][i], 3))
i = int(np.argmax(o["2000"]["to_ols"]))
print("old worst seed at 2000:", i, "old", o["2000"]["to_ols"][i], "new value there", n["2000"]["to_ols"][i])
