"""The one-parameter family, where the claim can be checked exactly: a Gamma stream with no informative feature
(its one feature 0 on every row), inverse link. The batch fit's mean is the targets' mean, so each prediction
should be the mean of the targets before it. Wheel named by argv[1] (after = slot 3, before = integration's).
Reported: |ln(prediction / running mean)| over the rows after the refit's commit (median, max), and at the end,
plain and with row 1,500's target times 1,000."""
import sys
which = sys.argv[1]
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
if which == "before":
    sys.path.insert(0, f"{HERE}/before_pkg/python")
import numpy as np, polars as pl
from rheon import polars as rp
for label, far in (("plain", False), ("row 1,500 times 1,000", True)):
    med, mx, end, jump = [], [], [], []
    for seed in range(20):
        rng = np.random.default_rng([99, seed]); n = 3000
        y = rng.gamma(2.0, 1.0, n)
        if far: y[1500] *= 1000.0
        s = rp.spec.glm("m", targets=["y"], features=["x"], half_life=float("inf"), family="gamma", link="inverse")
        bank = rp.ModelBank([s])
        pred = bank.fit_predict(pl.DataFrame({"x": np.zeros(n), "y": y}))["m"].struct.field("pred_y").to_numpy()
        run = np.concatenate([[np.nan], np.cumsum(y)[:-1] / np.arange(1, n)])
        e = np.abs(np.log(pred[600:] / run[600:]))
        med.append(np.median(e)); mx.append(e.max()); end.append(np.log(pred[-1] / run[-1]))
        jump.append((pred[1501] / pred[1500], run[1501] / run[1500]))
    j = np.array(jump)
    print(f"{which:6s} {label:22s}: |ln(pred / running mean)| rows 600+: median {np.median(med):.2e}, worst seed's max {max(mx):.3f}; at the end: mean {np.mean(end):+.4f}, worst {max(np.abs(end)):.4f}"
          + (f" | the far row's step, mean after / before: wheel {np.median(j[:,0]):.3f} (range {j[:,0].min():.3f}-{j[:,0].max():.1f}), running mean {np.median(j[:,1]):.3f}" if far else ""))
