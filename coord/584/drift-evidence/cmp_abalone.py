import json, numpy as np
o = json.load(open("old-abalone.json")); n = json.load(open("new-abalone.json"))
print("abalone: n", o["n"], "optimum's MSE", round(o["best"], 4))
for label in ("inv_scaling", "adagrad"):
    a, b = np.asarray(o[label]["excess"]), np.asarray(n[label]["excess"])
    print(f"--- sgd {label}: excess MSE over the batch optimum after each pass, 10 orders")
    print(" pass  old worst  new worst  ratio | old median new median ratio | per-order new/old min..max | orders worse")
    for p in range(a.shape[1]):
        r = b[:, p] / a[:, p]
        print(f" {p+1:3d}  {a[:, p].max():9.5f}  {b[:, p].max():9.5f}  {b[:, p].max()/a[:, p].max():5.3f} | {np.median(a[:, p]):9.5f} {np.median(b[:, p]):9.5f} {np.median(b[:, p])/np.median(a[:, p]):5.3f} | {r.min():.3f}..{r.max():.3f} | {int((r > 1).sum())}/10")
a, b = np.asarray(o["inv_scaling"]["excess"]), np.asarray(n["inv_scaling"]["excess"])
print("inv_scaling by order, passes 1 and 4: old, new, ratio")
for s in range(10):
    print(f"  order {s}: pass 1 {a[s,0]:.4f} {b[s,0]:.4f} {b[s,0]/a[s,0]:.3f} | pass 4 {a[s,3]:.4f} {b[s,3]:.4f} {b[s,3]/a[s,3]:.3f} | pass 16 {a[s,15]:.4f} {b[s,15]:.4f} {b[s,15]/a[s,15]:.3f}")
print("mean over orders by pass (1,2,3,4,8,16): old", a.mean(0)[[0,1,2,3,7,15]].round(4), "new", b.mean(0)[[0,1,2,3,7,15]].round(4), "ratio", (b.mean(0)/a.mean(0))[[0,1,2,3,7,15]].round(3))
