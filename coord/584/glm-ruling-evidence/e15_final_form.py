"""The consistency cases under the term exactly as the ruling specifies it (replica2 mode "rho":
v = min(rho (q - sum P a^2), 1/16), y_eff = y - mu v / 2), by the ledger's own summary."""
import sys
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence")
import numpy as np
import replica as rp, replica2 as r2
CUTS = [2000, 8000, 32000]
LED = {2000: (0.00364724, 0.00163478), 8000: (0.00128203, 0.000600322), 32000: (0.000417268, 0.000253538)}
z = np.load("/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence/e1_actual_gap.npz")
for nm, truth in (("plus", np.array([0.5, 0.3, -0.2])), ("minus", np.array([-0.5, 0.3, -0.2]))):
    orc = z[nm + "_O"][:, 1:] + truth
    streams = [rp.poisson_stream(CUTS[-1], s, truth) for s in range(50)]
    print(f"intercept {truth[0]:+}")
    for mode in ("built", "rho"):
        rep, _ = r2.run(streams, CUTS, np.inf, mode)
        for ci, c in enumerate(CUTS):
            D = rep[:, ci] - orc[:, ci]; g = np.sort(np.abs(D).max(axis=1))
            print(f"  {mode:5s} n={c:6d} worst {g[-1]:.6g} p95 {g[47]:.6g}" + (f" | of the ledger {g[-1]/LED[c][0]:.3f} {g[47]/LED[c][1]:.3f}" if nm == "plus" else "") + f" | intercept's mean signed gap x n {D[:, 0].mean() * c:+.2f}")
