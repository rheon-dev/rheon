"""The replica against the built branch wheel's coefficients (e1_actual_gap.npz), seed by seed."""
import numpy as np, sys
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence")
import replica as rp
CUTS = [500, 2000, 8000, 32000]
z = np.load("/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence/e1_actual_gap.npz")
for nm, truth in (("plus", np.array([0.5, 0.3, -0.2])), ("minus", np.array([-0.5, 0.3, -0.2]))):
    actual = z[nm + "_D"] + z[nm + "_O"] + truth
    streams = [rp.poisson_stream(CUTS[-1], s, truth) for s in range(50)]
    rep, n0 = rp.run(streams, CUTS, "built")
    print(nm, "commit rows", np.bincount(n0)[np.bincount(n0) > 0], sorted(set(n0)))
    for ci, c in enumerate(CUTS):
        print(f"  n={c}: max |replica - built| over seeds and coefs {np.abs(rep[:, ci] - actual[:, ci]).max():.3e}")
