import sys, time, math
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/P6-evidence")
import load; load.setup()
import numpy as np, polars as pl
from scipy.interpolate import BSpline
B = load.mod("rheon.polars._basis")

rng = np.random.default_rng(0)
# 1. bspline vs scipy design_matrix, many degrees/knots
worst = 0.0
for deg in range(0, 11):
    for K in (2, 3, 5, 9):
        if deg == 0 and K == 2: continue
        knots = np.sort(rng.uniform(-3, 7, K)); 
        x = np.concatenate([rng.uniform(knots[0], knots[-1], 200), knots])
        t = np.r_[[knots[0]]*deg, knots, [knots[-1]]*deg]
        ref = BSpline.design_matrix(x, t, deg).toarray()
        out = pl.DataFrame({"x": x}).select(B.bspline("x", list(knots), degree=deg, include_bias=True)).to_numpy()
        worst = max(worst, np.abs(out-ref).max())
print("bspline vs scipy worst abs err", worst)

# 2. natural spline: second derivative zero at ends, linear outside, span = natural spline space (dim K)
def ns_eval(x, knots, bias):
    return pl.DataFrame({"x": x}).select(B.natural_spline("x", list(knots), include_bias=bias)).to_numpy()
for K in (2,3,4,7,12):
    knots = np.sort(rng.uniform(-3, 7, K))
    h = 1e-4*(knots[-1]-knots[0])
    for bias in (True, False):
        for edge in (knots[0], knots[-1]):
            sgn = 1.0 if edge == knots[0] else -1.0
            d2s = []
            for hh in (h, h/10):
                inner = edge + sgn*2*hh
                v = ns_eval(np.array([inner - hh, inner, inner + hh]), knots, bias)
                d2s.append(np.abs((v[0]-2*v[1]+v[2])/hh**2).max())
            # f'' -> 0 linearly as the point nears the edge
            assert d2s[1] < 0.2*d2s[0] + 1e-3, (K,bias,edge,d2s)
        # outside linear: second difference zero
        xo = np.array([knots[-1]+1.0, knots[-1]+2.0, knots[-1]+3.0, knots[0]-1.0, knots[0]-2.0, knots[0]-3.0])
        v = ns_eval(xo, knots, bias)
        assert np.abs(v[0]-2*v[1]+v[2]).max() < 1e-9 and np.abs(v[3]-2*v[4]+v[5]).max() < 1e-9
        # C1 continuity at the boundary
        e = 1e-7
        for edge in (knots[0], knots[-1]):
            v = ns_eval(np.array([edge-e, edge, edge+e]), knots, bias)
            assert np.abs((v[2]-v[1]) - (v[1]-v[0])).max() < 1e-9, (K,bias)
        ncol = ns_eval(np.array([0.0]), knots, bias).shape[1]
        assert ncol == (K if bias else K-1), (K, bias, ncol)
        # orthonormal Z? columns: rank
        xs = np.linspace(knots[0]-1, knots[-1]+1, 400)
        M = ns_eval(xs, knots, bias)
        assert np.linalg.matrix_rank(M) == ncol
        # span: a natural cubic spline interpolant from scipy lies in span([1, N]) 
        from scipy.interpolate import CubicSpline
        yk = rng.normal(size=K)
        if K >= 2:
            cs = CubicSpline(knots, yk, bc_type="natural") if K>2 else None
            if cs is not None:
                xi = np.linspace(knots[0], knots[-1], 300)
                A = np.c_[np.ones(len(xi)), ns_eval(xi, knots, bias)] if not bias else ns_eval(xi, knots, bias)
                res = np.linalg.lstsq(A, cs(xi), rcond=None)
                fit = A@res[0]
                assert np.abs(fit-cs(xi)).max() < 1e-9, (K,bias,np.abs(fit-cs(xi)).max())
print("natural spline properties ok")

# 2b. natural spline vs patsy? patsy has cr (different basis). compare vs R ns formula in numpy (QR via numpy)
def r_ns(x, knots, intercept):
    deg=3; t = np.r_[[knots[0]]*4, knots[1:-1], [knots[-1]]*4]
    xin = np.clip(x, knots[0], knots[-1])
    basis = BSpline.design_matrix(xin, t, 3).toarray()
    # linear extrapolation
    def der(xv, nu):
        n = len(t)-4; out = np.zeros((len(xv), n))
        for i in range(n):
            c = np.zeros(n); c[i]=1
            out[:, i] = BSpline(t, c, 3)(xv, nu=nu)
        return out
    lo = x < knots[0]; hi = x > knots[-1]
    tt = der(np.array([knots[0], knots[-1]]), 1)
    basis[lo] = basis[lo] + (x[lo]-knots[0])[:,None]*tt[0]
    basis[hi] = basis[hi] + (x[hi]-knots[-1])[:,None]*tt[1]
    const = der(np.array([knots[0], knots[-1]]), 2)
    if not intercept:
        const = const[:,1:]; basis = basis[:,1:]
    q, r = np.linalg.qr(const.T, mode="complete")
    return basis @ q[:, 2:]
for K in (3,5,8):
    knots = np.sort(rng.uniform(-3, 7, K)); x = rng.uniform(knots[0]-2, knots[-1]+2, 100)
    for bias in (True, False):
        a = ns_eval(x, knots, bias); b = r_ns(x, knots, bias)
        # LAPACK sign per column may differ
        diff = np.minimum(np.abs(a-b).max(axis=0), np.abs(a+b).max(axis=0)).max()
        print("ns vs numpy-QR R formula K", K, "bias", bias, "max diff up to sign", diff, "exact-sign diff", np.abs(a-b).max())

# 3. special values
df = pl.DataFrame({"x": [None, float("nan"), float("inf"), float("-inf"), 0.5]})
for ex in ("constant","linear","null"):
    print(ex, df.select(B.bspline("x",[0.0,0.5,1.0],extrapolation=ex)).rows())
print("ns", df.select(B.natural_spline("x",[0.0,0.5,1.0])).rows())
print("hinge", df.select(B.hinge("x",[0.0,0.5])).rows())
# int input / int col overflow
print(pl.DataFrame({"x":[1,2,3]}).select(B.hinge("x",[2])).rows())
# 4. size / time
for deg, K in ((3,10),(3,50),(10,20)):
    t0=time.time(); ex = B.bspline("x", list(np.linspace(0,1,K)), degree=deg); t1=time.time()
    d = pl.DataFrame({"x": rng.uniform(-0.1,1.1,200_000)})
    o = d.select(ex); t2=time.time()
    o2 = d.lazy().select(ex).collect(engine="streaming"); t3=time.time()
    print("bspline deg",deg,"K",K,"build",round(t1-t0,3),"eager eval",round(t2-t1,3),"streaming",round(t3-t2,3))
for K in (5, 10, 20, 50):
    t0=time.time(); ex = B.natural_spline("x", list(np.linspace(0,1,K))); t1=time.time()
    d = pl.DataFrame({"x": rng.uniform(-0.1,1.1,200_000)})
    o = d.select(ex); t2=time.time()
    o2 = d.lazy().select(ex).collect(engine="streaming"); t3=time.time()
    print("ns K",K,"build",round(t1-t0,3),"eager eval",round(t2-t1,3),"streaming",round(t3-t2,3))
# 5. interactions vs sklearn
from sklearn.preprocessing import PolynomialFeatures
X = rng.normal(size=(20,4)); d = pl.DataFrame(X, schema=list("abcd"))
for deg in (2,3,4):
    for self_ in (False, True):
        pf = PolynomialFeatures(degree=deg, interaction_only=not self_, include_bias=False).fit(X)
        ref = pf.transform(X)[:, 4:]
        got = d.select(B.interactions(list("abcd"), degree=deg, include_self=self_)).to_numpy()
        assert got.shape == ref.shape and np.abs(got-ref).max() < 1e-12, (deg,self_)
print("interactions vs sklearn ok")
# 6. interactions: output name colliding with an input column
d = pl.DataFrame({"a":[1.0,2.0],"b":[3.0,4.0],"a_x_b":[10.0,20.0]})
try:
    print(d.with_columns(B.interactions(["a","b","a_x_b"])))
except Exception as e: print("ERR", type(e).__name__, e)
# 7. str input regex / wildcard
try:
    print(pl.DataFrame({"a":[1.0],"b":[2.0]}).select(B.hinge("*",[0.0])))
except Exception as e: print("ERR", type(e).__name__, str(e)[:200])
try:
    print(pl.DataFrame({"a":[1.0],"ab":[2.0]}).select(B.hinge("^a.*$",[0.0])))
except Exception as e: print("ERR", type(e).__name__, str(e)[:200])
