import sys; sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
from rt import *
import numpy as np, warnings, math
from scipy.optimize import minimize, lsq_linear
rng = np.random.default_rng(7)
n, k = 400, 4
X = rng.normal(size=(n, k)) * np.array([1.0, 5.0, 0.2, 3.0]) + np.array([10.0, -3.0, 0.5, 2.0])
y = X @ np.array([0.5, -0.2, 2.0, 0.1]) + 1.5 + rng.normal(size=n) * 0.3
df = pl.DataFrame({f"x{i}": X[:, i] for i in range(k)} | {"y": y})
def gram_of(intercept=True, df=df, feats=None):
    feats = feats or [f"x{i}" for i in range(k)]
    spec = rp.spec.ewridge("m", targets=["y"], features=feats, half_life=float("inf"), fit_intercept=intercept)
    b = rp.ModelBank([spec]); b.fit_predict(df)
    g = b.gram("m")
    return g[0] if isinstance(g, list) else g
g = gram_of()
print("columns", g["columns"], "targets", g.get("targets"))
G = rheon.gram
def kkt(Xc, yc, ridge, R, r, s=None):
    # min 0.5/n ||yc - Xc b||^2 + 0.5 ridge ||s*b||^2  s.t. R b = r   (weights sum to 1 in the Gram)
    kk = Xc.shape[1]; s = np.ones(kk) if s is None else s
    H = Xc.T @ Xc / len(yc) + ridge * np.diag(s**2); c = Xc.T @ yc / len(yc)
    K = np.block([[H, R.T], [R, np.zeros((R.shape[0],)*2)]])
    return np.linalg.solve(K, np.r_[c, r])[:kk]
Xc = X - X.mean(0); yc = y - y.mean()
R = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -2.0]]); r = np.array([0.3, 0.0])
for ridge in (0.0, 0.5):
    got = G.solve(g, ridge=ridge, constraints=(R, r))
    names = g["columns"]; sl = [names.index(f"x{i}") for i in range(k)]
    ref = kkt(Xc, yc, ridge, R, r)
    print("constraints ridge", ridge, "max abs diff vs KKT", np.abs(got[sl] - ref).max(), "R b - r", R @ got[sl] - r)
    s = Xc.std(0)
    got = G.solve(g, ridge=ridge, constraints=(R, r), standardize=True)
    ref = kkt(Xc, yc, ridge, R, r, s=s)
    print("  standardized: max abs diff vs KKT", np.abs(got[sl] - ref).max())
# no intercept
g0 = gram_of(intercept=False)
got = G.solve(g0, ridge=0.2, constraints=(R, r)); sl0 = [g0["columns"].index(f"x{i}") for i in range(k)]
print("no intercept: diff vs KKT", np.abs(got[sl0] - kkt(X, y, 0.2, R, r)).max())
# collinear features, ridge 0, a constraint that identifies the fit
df2 = df.with_columns(x4=pl.col("x0"))
g2 = gram_of(df=df2, feats=["x0", "x1", "x2", "x3", "x4"])
R2 = np.array([[1.0, 0, 0, 0, -1.0]]); r2 = np.array([0.0])
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    got = G.solve(g2, ridge=0.0, constraints=(R2, r2))
print("collinear x0 = x4, constraint b0 = b4, ridge 0 ->", got)
X2 = np.c_[Xc, Xc[:, 0]]
K = np.block([[X2.T @ X2 / n, R2.T], [R2, np.zeros((1, 1))]]); ref = np.linalg.solve(K, np.r_[X2.T @ yc / n, r2])[:5]
print("   the KKT system is nonsingular; its solution:", ref, "cond", np.linalg.cond(K))
print("   unconstrained ridge 0 on the same Gram:", G.solve(g2, ridge=0.0))
# bounds vs scipy
lo, hi = [0.0, -0.1, 0.0, 0.0], [0.4, 0.0, 1.0, np.inf]
for ridge in (0.0, 0.3):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = G.solve(g, ridge=ridge, coef_min=lo, coef_max=hi)
    A = np.r_[Xc / math.sqrt(n), math.sqrt(ridge) * np.eye(k)]; bb = np.r_[yc / math.sqrt(n), np.zeros(k)]
    ref = lsq_linear(A, bb, bounds=(lo, hi), tol=1e-14).x
    print("bounds ridge", ridge, "diff vs scipy lsq_linear", np.abs(got[sl] - ref).max(), [str(x.message)[:60] for x in w])
got = G.solve(g, ridge=0.1, coef_min=0.0, coef_sum=1.0)
f = lambda b: 0.5 * np.mean((yc - Xc @ b) ** 2) + 0.05 * b @ b
ref = minimize(f, np.full(k, 0.25), bounds=[(0, None)] * k, constraints=[{"type": "eq", "fun": lambda b: b.sum() - 1}], method="SLSQP", options={"ftol": 1e-15, "maxiter": 500}).x
print("coef_min=0, coef_sum=1 vs SLSQP", np.abs(got[sl] - ref).max(), "sum", got[sl].sum(), "intercept", got[names.index("intercept")] if "intercept" in names else None, "ybar - m.b", y.mean() - X.mean(0) @ got[sl])
# error paths
def tryit(label, **kw):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            out = G.solve(g, ridge=0.1, **kw)
        print(f"[{label}] ok {np.round(out, 4)} {[str(x.message)[:80] for x in w]}")
    except Exception as ex:
        print(f"[{label}] {type(ex).__name__}: {str(ex)[:260]}")
tryit("coef_min wrong length", coef_min=[0.0, 0.0])
tryit("coef_min > coef_max", coef_min=1.0, coef_max=0.0)
tryit("coef_sum nan", coef_sum=float("nan"))
tryit("coef_sum inf", coef_sum=float("inf"))
tryit("coef_sum infeasible", coef_min=0.0, coef_max=0.1, coef_sum=1.0)
tryit("coef_min nan", coef_min=float("nan"))
tryit("all trivial", coef_min=-np.inf, coef_max=np.inf)
tryit("bounds + features subset", coef_min=0.0, features=["x0", "x1"])
tryit("constraints + features subset", constraints=([[1.0, 1.0]], [0.3]), features=["x0", "x1"])
tryit("constraints q = k", constraints=(np.eye(4), [0.1, 0.2, 0.3, 0.4]))
tryit("constraints dependent", constraints=([[1.0, 1, 0, 0], [2.0, 2, 0, 0]], [0.3, 0.6]))
tryit("constraints numpy int rhs", constraints=([[1, 1, 0, 0]], [1]))
tryit("constraints as list of two rows (ambiguous)", constraints=[[1.0, 1, 0, 0], [0.3]])
tryit("constraints generator", constraints=np.array([[1.0, 1, 0, 0]]))
# ridge array + scalar shape
print(np.shape(G.solve(g, ridge=[0.0, 0.1, 1.0], constraints=(R, r))), np.shape(G.solve(g, ridge=[0.1], coef_min=0.0)))
# within-pooled Gram with bounds: the intercept
gw = G.merge([g, g], within=True)
print("within, unconstrained:", G.solve(gw, ridge=0.1))
try: print("within, bounds:", G.solve(gw, ridge=0.1, coef_min=0.0))
except Exception as ex: print("within bounds:", type(ex).__name__, str(ex)[:200])
try: print("within, constraints:", G.solve(gw, ridge=0.1, constraints=(R, r)))
except Exception as ex: print("within constraints:", type(ex).__name__, str(ex)[:200])
# standardize with a constant column and a constraint on it
df3 = df.with_columns(x4=pl.lit(1.0))
g3 = gram_of(df=df3, feats=["x0", "x1", "x2", "x3", "x4"])
print("constant column, constraint b0 + b4 = 0.3, standardize:", G.solve(g3, ridge=0.1, standardize=True, constraints=([[1.0, 0, 0, 0, 1.0]], [0.3])))
print("constant column alone constrained b4 = 0.3, standardize:", G.solve(g3, ridge=0.1, standardize=True, constraints=([[0.0, 0, 0, 0, 1.0]], [0.3])))
