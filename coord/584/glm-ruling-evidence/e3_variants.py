"""Gap to statsmodels' MLE (e1's oracle on the same streams) for each score variant, by the
ledger's own summary (worst seed; nearest-rank 95th of 50)."""
import numpy as np, sys
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence")
import replica as rp
CUTS = [500, 2000, 8000, 32000]
LED = {500: (0.0135284, 0.00757233), 2000: (0.00364724, 0.00163478), 8000: (0.00128203, 0.000600322), 32000: (0.000417268, 0.000253538)}
z = np.load("/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence/e1_actual_gap.npz")
for nm, truth in (("plus", np.array([0.5, 0.3, -0.2])), ("minus", np.array([-0.5, 0.3, -0.2]))):
    oracle = z[nm + "_O"] + truth
    streams = [rp.poisson_stream(CUTS[-1], s, truth) for s in range(50)]
    print(f"== intercept {truth[0]:+} ==")
    for variant in ("built", "old", "so", "so_exp"):
        rep, n0 = rp.run(streams, CUTS, variant)
        for ci, c in enumerate(CUTS[1:], start=1):
            D = rep[:, ci] - oracle[:, ci]
            g = np.sort(np.abs(D).max(axis=1))
            led = LED[c] if nm == "plus" else (np.nan, np.nan)
            print(f"  {variant:7s} n={c:6d} worst {g[-1]:.6g} p95 {g[47]:.6g} median {np.median(g):.3g}"
                  + (f" | over ledger {g[-1]/led[0]:.3f} {g[47]/led[1]:.3f}" if nm == "plus" else "")
                  + f" | mean signed x n {np.round(D.mean(axis=0)*c, 2)} | mean max|to truth| {np.abs(rep[:, ci]-truth).max(axis=1).mean():.5f}")
