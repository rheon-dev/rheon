"""What the veto leaves: first_y_huge at 30,000 rows (the grid's stream, longer), 8 seeds. The refit's cap is
8,192 rows at two features (256 KB), where it commits whatever the rows say; after it the recursion is the
frozen-curvature one. The drift ln(median online mean / batch mean) over the last third, at 3,000, 10,000 and
30,000 rows (each against statsmodels' fit of the rows so far), as gated and with the veto."""
import sys
from multiprocessing import Pool
HERE = "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling2-evidence"
sys.path.insert(0, HERE); sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np, replica
import test_second_opinion_glm_canonical as t
from e11_veto import make_veto
N = 30000; marks = (3000, 10000, 30000)
def one(seed):
    X, y, _ = t.draws(seed, n=N); y[0] = 1e6
    out = {}
    for vn, kw in (("as gated", dict(pull="determined")), ("veto", dict(pull="determined", hooks={"commit_veto": make_veto("student")}))):
        m = replica.Glm(2, **kw); pred = np.empty(N)
        for i in range(N): pred[i] = m.step(X[i, 1:], y[i])
        d = []
        for n in marks:
            b, _ = t.batch(2.0, X[:n], y[:n], np.ones(n))
            tail = slice(2 * n // 3, n); r = pred[tail] * (X[tail] @ b); ok = np.isfinite(r)
            d.append(float(np.log(np.median(r[ok]))))
        com = [dd["n"] for r, e, dd in m.log if e == "check" and dd["commit"]]
        out[vn] = (d, com[0] if com else 0, int((~np.isfinite(pred)).sum()))
    return seed, out
if __name__ == "__main__":
    with Pool(8) as pool: res = dict(pool.map(one, range(8)))
    for vn in ("as gated", "veto"):
        print(vn)
        for s in range(8):
            d, com, un = res[s][vn]
            print(f"   seed {s}: committed at {com:5d} | drift at 3,000 / 10,000 / 30,000 rows: {d[0]:+6.2f} {d[1]:+6.2f} {d[2]:+6.2f} | unpredicted {un}")
