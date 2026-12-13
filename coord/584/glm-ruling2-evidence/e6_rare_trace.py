"""rare_category_near_0, one seed: the rare category's rows as the two steps take them. For each rare row:
eta before, the row's target against the fit's mean, n (the rows the pull stands for at the row), the pooled
step's eta, the quadratic's from the same state, and the category's slope after. Then the end against statsmodels."""
import sys, pickle
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
seed = int(sys.argv[1]); name = sys.argv[2] if len(sys.argv) > 2 else "rare_category_near_0"
p, X, y, w, hl = t.CASES[name](seed)
b, se = t.batch(p, X, y, np.ones(len(y)))
print(f"seed {seed}: statsmodels {np.round(b, 4)} se {np.round(se, 4)}; rare rows {int(X[:,2].sum())}")
for pull in ("pooled", "quadratic"):
    m = replica.Glm(2, pull=pull)
    recs = []
    def after(mm, x, eta, u, recs=recs):
        pass
    cnt = 0
    for i in range(len(y)):
        x = X[i]
        rare = X[i, 2] == 1.0
        if rare and (m.done or m.tried > 0):
            eta = float(m.beta @ x)
            pen = np.concatenate([[m.R], np.where(m.xsq > 0, m.R * m.xsq, m.R)])
            # the penalty the step will use includes this row's mean-square update; close enough for the print
            A = np.linalg.inv(m.G + np.diag(pen)); q = float(x @ A @ x); d = A @ x
            rho = (q - float((pen * d * d).sum())) / q
            n = rho * eta * eta / q if eta > 0 else float("nan")
        m.step(X[i, 1:], y[i])
        if rare and (m.done or m.tried > 0):
            cnt += 1
            recs.append((i, cnt, eta, y[i] * eta if eta > 0 else np.nan, n, rho, float(m.beta @ x), m.beta[2], m.beta[0]))
    z = (m.beta - b) / se
    print(f"-- {pull}: end {np.round(m.beta, 4)} gap in SE {np.round(z, 3)}; checks: " + "; ".join(f"row {r} n={d['n']} commit={d['commit']} inst={d['installed']} h_max={d['h_max']:.3f}" for r, e, d in m.log if e == 'check'))
    if len(sys.argv) > 3:
        print("   row  #rare  eta_before  y/mu0     n      rho    eta_after  slope_after  intercept")
        for r in recs:
            print(f"  {r[0]:5d} {r[1]:4d}  {r[2]:9.5f} {r[3]:8.3f} {r[4]:8.3f} {r[5]:6.3f} {r[6]:9.5f}  {r[7]:9.5f}  {r[8]:8.5f}")
