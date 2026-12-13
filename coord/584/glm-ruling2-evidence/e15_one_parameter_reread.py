"""e14's stream in the replica: the pooled step as built, and with the rows' curvature along the step re-read at
the fit after it (G += (W(u)/W(eta) - 1) (G a)(G a)'/(a'G a), the row at W(u)). ln(prediction / running mean)
at the end and its worst over rows 600+, 20 seeds, row 1,500's target times 1,000."""
import sys
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE)
import numpy as np, replica
for vn, kw in (("quadratic", dict(pull="quadratic")), ("pooled (as built)", dict(pull="pooled")), ("pooled, re-read", dict(pull="pooled", reread=True))):
    end, mx = [], []
    for seed in range(20):
        rng = np.random.default_rng([99, seed]); n = 3000
        y = rng.gamma(2.0, 1.0, n); y[1500] *= 1000.0
        X = np.column_stack([np.ones(n), np.zeros(n)])
        m, pred = replica.run(X, y, **kw)
        run = np.concatenate([[np.nan], np.cumsum(y)[:-1] / np.arange(1, n)])
        e = np.log(pred[600:] / run[600:]); end.append(e[-1]); mx.append(np.abs(e).max())
    print(f"{vn:18s}: ln(pred / running mean) at the end: mean {np.mean(end):+.4f}, worst {np.max(np.abs(end)):.4f}; worst over rows 600+: {max(mx):.4f}")
