"""Every one of the 11 sgd ledger numbers, reproduced on both builds with the ledger's own summary
(worst = the largest gap; p95 = the nearest-rank 95th percentile of the gaps), beside the seeds' distribution."""
import json, math, numpy as np
V200 = {  # oracles.toml at v2.0.0 and at cc-D (linux-x86_64's numbers)
 "convergence.sgd_quantile.break_level_at_12.p95": (0.031926, 0.0362264),
 "convergence.sgd_squared.wild_inf_at_2000.worst": (18.7262, 26.2483),
 "convergence.sgd_squared.wild_inf_at_8000.worst": (4.9441, 6.31843),
 "learning_rate.libsvm_passes.abalone_sgd_inv_scaling_pass_1.worst": (0.397802, 0.455988),
 "learning_rate.libsvm_passes.abalone_sgd_inv_scaling_pass_2.worst": (0.36907, 0.417747),
 "learning_rate.libsvm_passes.abalone_sgd_inv_scaling_pass_3.worst": (0.330394, 0.368108),
 "learning_rate.schedules.sgd_quantile_0p9_inv_scaling_at_1000.worst": (0.0307295, 0.038734),
 "learning_rate.schedules.sgd_quantile_0p9_inv_scaling_at_10000.worst": (0.00146736, 0.00163477),
}
def p95(v):
    v = np.sort(np.asarray(v)); return float(v[math.ceil(0.95 * len(v)) - 1])
def L(tag, part): return json.load(open(f"{tag}-{part}.json"))
rows = []
ow, nw = L("old", "wild"), L("new", "wild")
for c in ("2000", "8000"):
    rows.append((f"convergence.sgd_squared.wild_inf_at_{c}", ow[c]["to_ols"], nw[c]["to_ols"]))
ob, nb = L("old", "break_level"), L("new", "break_level")
rows.append(("convergence.sgd_quantile.break_level_at_12", ob["12"]["to_oracle"], nb["12"]["to_oracle"]))
oa, na = L("old", "abalone"), L("new", "abalone")
for p in range(4):
    rows.append((f"learning_rate.libsvm_passes.abalone_sgd_inv_scaling_pass_{p+1}", [e[p] for e in oa["inv_scaling"]["excess"]], [e[p] for e in na["inv_scaling"]["excess"]]))
oq, nq = L("old", "q09"), L("new", "q09")
for m in ("1000", "10000", "100000"):
    rows.append((f"learning_rate.schedules.sgd_quantile_0p9_inv_scaling_at_{m}", oq[m]["excess"], nq[m]["excess"]))
print(f"{'case':66s} {'stat':6s} {'1.6.0 build':>11s} {'cc-D build':>11s} {'move':>7s}   ledger v2.0.0 -> cc-D")
for name, a, b in rows:
    a, b = np.asarray(a), np.asarray(b); r = b / a
    for stat, f in (("worst", np.max), ("p95", p95), ("median", np.median), ("mean", np.mean)):
        led = V200.get(f"{name}.{stat}")
        print(f"{name:66s} {stat:6s} {f(a):11.6g} {f(b):11.6g} {(f(b)/f(a)-1)*100:+6.1f}%   " + (f"{led[0]:.6g} -> {led[1]:.6g}" if led else ""))
    print(f"{'':66s} per seed new/old: median {np.median(r):.3f}, geometric mean {np.exp(np.log(r).mean()):.3f}, range {r.min():.3f}..{r.max():.3f}, worse on {int((r>1).sum())} of {len(r)}; worst seed {int(a.argmax())} -> {int(b.argmax())}")
