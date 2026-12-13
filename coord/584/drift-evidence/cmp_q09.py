import json, sys, numpy as np
P = sys.argv[1] if len(sys.argv) > 1 else "q09"
o = json.load(open(f"old-{P}.json")); n = json.load(open(f"new-{P}.json"))
def s(v):
    v = np.asarray(v); return f"worst {v.max():.6f} (seed {int(v.argmax()):2d})  p95 {np.quantile(v, .95):.6f}  median {np.median(v):.6f}  mean {v.mean():.6f}"
print(f"sgd quantile ({P}), inv_scaling (power 0.5) from 0.5, no decay: excess check loss over QuantReg on the rows so far")
for m in o:
    a, b = np.asarray(o[m]["excess"]), np.asarray(n[m]["excess"]); r = b / a
    print(f"{m:>6s} rows old {s(a)}\n{'':>11s} new {s(b)}\n{'':>11s} new/old per seed: median {np.median(r):.3f}, quartiles {np.quantile(r,.25):.3f} {np.quantile(r,.75):.3f}, min {r.min():.3f} max {r.max():.3f}, geometric mean {np.exp(np.log(r).mean()):.3f}, worse {int((r>1).sum())}/50")
    print(f"{'':>11s} top five old: {[(int(i), round(float(a[i]), 6)) for i in np.argsort(a)[::-1][:5]]}")
    print(f"{'':>11s} top five new: {[(int(i), round(float(b[i]), 6)) for i in np.argsort(b)[::-1][:5]]}")
    # the intercept's and the slopes' distance to the optimum
    co, cn, op = np.asarray(o[m]["coef"]), np.asarray(n[m]["coef"]), np.asarray(o[m]["opt"])
    print(f"{'':>11s} mean signed intercept - optimum's: old {np.mean(co[:,0]-op[:,0]):+.4f} new {np.mean(cn[:,0]-op[:,0]):+.4f}; mean |.|: old {np.mean(np.abs(co[:,0]-op[:,0])):.4f} new {np.mean(np.abs(cn[:,0]-op[:,0])):.4f}; slopes' mean |.|: old {np.mean(np.abs(co[:,1:]-op[:,1:])):.4f} new {np.mean(np.abs(cn[:,1:]-op[:,1:])):.4f}")
