"""outlier_at_row_1500: what the far target's own row does, against what statsmodels' fit does when the row
joins it. At row 1500, at the row's x: the mean before (online; batch of rows 0..1499), the mean after the row
(pooled step; quadratic step; batch of rows 0..1500), and n, the rows the pull stands for. Also the true
third-order share kappa = sum_i w W_i t_i^3 (eta/eta_i) / sum_i w W_i t_i^2 of the rows' profile along the
step (1 if every past row sat at this x; 0 for a quadratic), from the rows themselves at the batch fit."""
import sys
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
print("seed | y/mu0 |  n   | mean at x0 after / before: pooled  quadratic  batch(1501 rows)/batch(1500) | median over all x of mean ratio: pooled quad batch | kappa")
for seed in range(20):
    p, X, y, w, hl = t.CASES["outlier_at_row_1500"](seed)
    r = 1500
    out = {}
    for pull in ("pooled", "quadratic"):
        m = replica.Glm(2, pull=pull)
        for i in range(r): m.step(X[i, 1:], y[i])
        b0 = m.beta.copy(); G0 = m.G.copy()
        x = X[r]; eta = float(b0 @ x)
        pen = np.concatenate([[1.0], m.xsq]); A = np.linalg.inv(G0 + np.diag(pen)); a = A @ x; q = float(x @ a)
        rho = (q - float((pen * a * a).sum())) / q; n = rho * eta * eta / q
        m.step(X[r, 1:], y[r])
        out[pull] = (eta, float(m.beta @ x), n, np.median((X[:r] @ b0) / (X[:r] @ m.beta)))
    bb0, _ = t.batch(2.0, X[:r], y[:r], np.ones(r)); bb1, _ = t.batch(2.0, X[:r + 1], y[:r + 1], np.ones(r + 1))
    # kappa from the rows at the batch fit before
    e_i = X[:r] @ bb0; Gb = (X[:r] / (e_i ** 2)[:, None]).T @ X[:r]; ab = np.linalg.solve(Gb, X[r]); qb = float(X[r] @ ab)
    t_i = (X[:r] @ ab) / qb; e0 = float(X[r] @ bb0)
    kappa = float(((t_i ** 3) * e0 / e_i ** 3).sum() / ((t_i ** 2) / e_i ** 2).sum())
    eta0 = out["pooled"][0]
    print(f"{seed:4d} | {y[r] * eta0:6.0f} | {out['pooled'][2]:5.0f} | {eta0 / out['pooled'][1]:8.2f} {out['quadratic'][0] / out['quadratic'][1]:10.1f} {float(X[r] @ bb0) / float(X[r] @ bb1):10.2f}"
          f" | {out['pooled'][3]:6.2f} {out['quadratic'][3]:8.1f} {np.median((X[:r] @ bb0) / (X[:r] @ bb1)):6.2f} | {kappa:5.2f}")
