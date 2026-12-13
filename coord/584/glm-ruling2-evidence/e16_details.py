"""Three details for the ruling (replica).
(a) rare_category_near_0, the grid's 20 seeds, gated step with and without the veto: gap and commit row a seed.
(b) seed 31, row 347 (the pooled step's worst of 200 seeds): the batch fit's own move at the row's x when the
    row joins, beside the pooled, quadratic and gated steps; kappa, the rows' third-order share along the step.
(c) first_y_huge with the refit's cap at 512 rows and the veto: the drift once the cap has forced the commit."""
import sys
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica, pickle
import test_second_opinion_glm_canonical as t
from e11_veto import make_veto
B = pickle.load(open(f"{HERE}/e1_batch.pkl", "rb"))
print("(a) rare_category_near_0: seed | gated: gap, committed at | with the veto: gap, committed at")
for seed in range(20):
    p, X, y, w, hl = t.CASES["rare_category_near_0"](seed); b, se = B[("rare_category_near_0", seed)]
    row = []
    for kw in (dict(pull="determined"), dict(pull="determined", hooks={"commit_veto": make_veto("student")})):
        m, pred = replica.run(X, y, **kw)
        com = [d["n"] for r, e, d in m.log if e == "check" and d["commit"]]
        row.append((float(np.abs((m.beta - b) / se).max()), com[0] if com else 0, int(X[:com[0], 2].sum()) if com else -1))
    flag = "  <--" if abs(row[0][0] - row[1][0]) > 0.02 else ""
    print(f"   {seed:2d} | {row[0][0]:.3f} at {row[0][1]:4d} ({row[0][2]} rare rows in it) | {row[1][0]:.3f} at {row[1][1]:4d} ({row[1][2]} rare rows){flag}")
print("(b) seed 31, row 347")
p, X, y, w, hl = t.CASES["rare_category_near_0"](31); r = 347
bb0, _ = t.batch(2.0, X[:r], y[:r], np.ones(r)); bb1, _ = t.batch(2.0, X[:r + 1], y[:r + 1], np.ones(r + 1))
print(f"   x = {X[r]}, target {y[r]:.3f}; truth's mean there {1 / (X[r] @ [0.5, 0.1, -0.35]):.1f}")
print(f"   statsmodels, rows 0..346: mean at x {1 / (X[r] @ bb0):.1f}; with the row: {1 / (X[r] @ bb1):.1f}  (eta {X[r] @ bb0:.5f} -> {X[r] @ bb1:.5f})")
for vn, kw in (("pooled (as built)", dict(pull="pooled")), ("quadratic", dict(pull="quadratic")), ("gated", dict(pull="determined"))):
    m = replica.Glm(2, **kw)
    for i in range(r): m.step(X[i, 1:], y[i])
    e0 = float(m.beta @ X[r]); m.step(X[r, 1:], y[r]); e1 = float(m.beta @ X[r])
    print(f"   {vn:18s}: mean at x {1 / e0:9.1f} -> {1 / e1:7.1f}  (eta {e0:.5f} -> {e1:.5f})")
e_i = X[:r] @ bb0; Gb = (X[:r] / (e_i ** 2)[:, None]).T @ X[:r]; ab = np.linalg.solve(Gb, X[r]); qb = float(X[r] @ ab)
t_i = (X[:r] @ ab) / qb; e0 = float(X[r] @ bb0)
print(f"   kappa at the batch fit: {float(((t_i ** 3) * e0 / e_i ** 3).sum() / ((t_i ** 2) / e_i ** 2).sum()):.3f}; rows the batch fit's curvature stands for at x, eta^2/q: {e0 * e0 / qb:.2f}; rows of the category so far: {int(X[:r, 2].sum())}")
print("(c) first_y_huge, the refit's cap at 512 rows, the veto on: drift over the last third of 3,000 rows")
d = []
for seed in range(20):
    p, X, y, w, hl = t.CASES["first_y_huge"](seed); b, se = B[("first_y_huge", seed)]
    m, pred = replica.run(X, y, pull="determined", cap_rows=512, hooks={"commit_veto": make_veto("student")})
    tail = slice(2000, None); ratio = pred[tail] * (X[tail] @ b); ok = np.isfinite(ratio)
    d.append(float(np.log(np.median(ratio[ok]))))
d = np.sort(d)
print(f"   median {np.median(d):+.3f}, p95 {d[18]:+.3f}, worst {d[19]:+.3f}   (the lock's own figure, ln(3000/512)/2 = {0.5 * np.log(3000 / 512):.3f})")
