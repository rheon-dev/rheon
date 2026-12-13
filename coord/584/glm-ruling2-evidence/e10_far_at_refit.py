"""first_y_huge and outlier_at_row_30, seed by seed (replica, the gated pooled step): the checks (rows, largest
leverage, whether installed / committed), the far row's share of the committed fit, and the path after the
commit: the median over a fixed probe of x of ln(online mean / batch-of-the-rows-so-far mean) at rows 300, 500,
1000, 2000, 2999; the test's drift at the end."""
import sys, pickle
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
name = sys.argv[1]; seeds = [int(s) for s in sys.argv[2:]] or range(20)
kw = dict(pull="determined")
probe = np.column_stack([np.ones(400), np.random.default_rng(1).uniform(-1, 1, (400, 2))])
marks = (300, 500, 1000, 2000, 2999)
for seed in seeds:
    p, X, y, w, hl = t.CASES[name](seed)
    m = replica.Glm(2, **kw); path = {}; pred = np.empty(len(y))
    for i in range(len(y)):
        pred[i] = m.step(X[i, 1:], y[i])
        if i in marks:
            bb, _ = t.batch(2.0, X[:i + 1], y[:i + 1], np.ones(i + 1))
            eo = probe @ m.beta; eb = probe @ bb
            ok = (eo > 0) & (eb > 0)
            path[i] = (float(np.median(np.log(eb[ok] / eo[ok]))), int((eo <= 0).sum()), float(np.median(1 / eb[eb > 0])))
    b, se = t.batch(2.0, X, y, np.ones(len(y)))
    tail = slice(2000, None); ratio = pred[tail] * (X[tail] @ b); ok = np.isfinite(ratio)
    drift = float(np.log(np.median(ratio[ok])))
    chk = "; ".join(f"{d['n']}:h{d['h_max']:.2f}{'C' if d['commit'] else ('i' if d['installed'] else '-')}" for r, e, d in m.log if e == "check")
    print(f"seed {seed:2d} drift {drift:+7.2f} | checks {chk} | " + " ".join(f"@{i}: {path[i][0]:+6.2f} (no mean at {path[i][1]}/400; batch median mean {path[i][2]:.3g})" for i in marks))
