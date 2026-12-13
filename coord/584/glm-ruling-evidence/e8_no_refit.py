"""The no-refit, no-cap path (the log_link_guard grid's Poisson case, 100 seeds of 300 rows):
the wheel, the test file's own longhand (calibration), and the longhand with the term
y_eff = y - (1/2) mu min(max(q - sum P a^2, 0), 1/16). Gap to statsmodels in its standard errors."""
import sys
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
import numpy as np
from scipy.optimize import brentq
import test_second_opinion_glm as t

def longhand_term(fam, X, y, term):
    k = X.shape[1]; b = np.zeros(k); G = np.zeros((k, k)); pen = t.Penalty(k)
    P_before = np.zeros((k, k)); waited = 0; path = []
    for i in range(len(y)):
        x = X[i]; P_row = pen.take(x)
        if waited is not None:
            waited += 1
            if t.level_identified(fam, y[:waited]):
                b, G = t.level_start(fam, X[:waited], y[:waited], P_row); waited = None
            P_before = P_row; path.append(b.copy()); continue
        b = t.resolve(G, P_before, P_row, b); P_before = P_row
        eta = float(np.clip(x @ b, -30.0, 30.0)); mu = float(np.exp(eta))
        before = G + P_row
        a = np.linalg.solve(before, x); q = float(x @ a)
        v = min(max(q - float(a @ P_row @ a), 0.0), 1 / 16) if term else 0.0
        ye = y[i] - 0.5 * mu * v
        G = G + mu * np.outer(x, x)
        d = np.linalg.solve(G + P_row, (ye - mu) * x); delta = float(x @ d)
        if ye > mu and delta > 0:
            u = brentq(lambda s: s - eta - q * (ye - np.exp(s)), eta, float(np.log(ye)), xtol=t.XTOL, rtol=t.RTOL)
            d = d * ((u - eta) / delta)
        b = b + d; path.append(b.copy())
    return np.array(path)

fam = t.log_family("poisson", 1.0)
rows = []
for seed in range(100):
    X, y = t.log_design("poisson", 1.0, 300, seed)
    want, se = t.sm_fit("poisson", 1.0, X, y)
    got = t.rheon_path("poisson", 1.0, X, y, refit_rows=0, max_step=float("inf"))[-1]
    lh = longhand_term(fam, X, y, False)[-1]; lt = longhand_term(fam, X, y, True)[-1]
    rows.append((np.abs(got - want).max() if False else np.max(np.abs(got - want) / se), np.max(np.abs(lh - want) / se), np.max(np.abs(lt - want) / se), np.abs(lh - got).max(), (lh - want)[0] / se[0], (lt - want)[0] / se[0]))
r = np.array(rows)
def tails(g):
    g = np.sort(g); return f"worst {g[-1]:.4f} p95 {g[94]:.4f} median {np.median(g):.4f} mean {g.mean():.4f}"
print("wheel            ", tails(r[:, 0]))
print("longhand built   ", tails(r[:, 1]), f"| longhand - wheel {r[:, 3].max():.2e}")
print("longhand + term  ", tails(r[:, 2]))
print("intercept's signed gap / SE, mean over seeds: built %.4f, term %.4f" % (r[:, 4].mean(), r[:, 5].mean()))
print("seeds where the term is worse:", int((r[:, 2] > r[:, 1]).sum()), "of 100")
