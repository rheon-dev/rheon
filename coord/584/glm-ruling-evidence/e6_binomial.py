"""The binomial (logit) recursion: wheel, replica, and the replica with the term
y_eff = y - (1/2) mu''(eta) v, mu'' = mu (1 - mu)(1 - 2 mu). Gap to statsmodels' Binomial fit on
tests/convergence.py's logistic stream and on a rare-event one (intercept -4), 50 seeds, no decay."""
import sys
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/slots/3/tests")
sys.path.insert(0, "/Users/hgilde/dev/polars-online/.claude/coord/584/glm-ruling-evidence")
import numpy as np, statsmodels.api as sm, polars as pl
import convergence as cv
import replica as rp
from rheon import polars as rpl

R = 1.0; CUT = 1 / 16

def expit(e): return 1 / (1 + np.exp(-e))

def pen_fit(X, y, pen):
    b = np.zeros(X.shape[1]); m = y.mean(); b[0] = np.log(m / (1 - m))
    for _ in range(200):
        mu = expit(X @ b)
        d = np.linalg.solve((X * (mu * (1 - mu))[:, None]).T @ X + np.diag(pen), X.T @ (y - mu) - pen * b)
        b += d
        if np.abs(d).max() < 1e-14: break
    return b

def commit(X, y):
    n = 16; k = X.shape[1]
    while n <= len(y):
        Xb, yb = X[:n], y[:n]
        if 0 < yb.sum() < n:
            pen = np.concatenate([[0.0], R * (Xb[:, 1:] ** 2).mean(axis=0)])
            b = pen_fit(Xb, yb, pen); mu = expit(Xb @ b); W = mu * (1 - mu)
            G = (Xb * W[:, None]).T @ Xb; A = np.linalg.inv(G + np.diag(pen))
            share = max(pen[e] * A[e, e] for e in range(1, k))
            quad = np.einsum("ij,jk,ik->i", Xb, A, Xb); h = np.minimum(W * quad, 1.0); edf = h.sum(); hi = h > CUT / 2
            primary = share <= CUT and quad.max() <= CUT and h.max() <= CUT and n >= 16 * edf
            Gb = (Xb[~hi] * W[~hi, None]).T @ Xb[~hi]
            try:
                Ab = np.linalg.inv(Gb + np.diag(pen)); edf_alone = k - sum(pen[e] * Ab[e, e] for e in range(k))
            except np.linalg.LinAlgError:
                edf_alone = 0.0
            qb = quad[~hi].max() if (~hi).any() else 0.0
            bulk = share <= CUT and qb <= CUT and 20 * hi.sum() <= n and n >= 16 * edf and 2 * edf_alone >= edf
            if primary or bulk or n >= 8192: return n, G, b  # 8192: the 256 KB cap's rows at 2 features
        n *= 2
    raise RuntimeError

def run(streams, cuts, term):
    S = len(streams); n = len(streams[0][1]); k = 3
    X = np.stack([s[0] for s in streams]); Y = np.stack([s[1] for s in streams])
    G = np.zeros((S, k, k)); B = np.zeros((S, k)); n0 = np.zeros(S, int)
    for i in range(S): n0[i], G[i], B[i] = commit(X[i], Y[i])
    csq = np.cumsum(X[:, :, 1:] ** 2, axis=1); out = np.zeros((S, len(cuts), k))
    eye0 = np.zeros((k, k)); eye0[0, 0] = 1; I = np.eye(k)
    for t in range(int(n0.min()), n):
        act = t >= n0; x = X[:, t]; y = Y[:, t]
        pb = np.concatenate([np.zeros((S, 1)), R * csq[:, t - 1] / t], axis=1)
        pa = np.concatenate([np.zeros((S, 1)), R * csq[:, t] / (t + 1)], axis=1)
        Pa = np.einsum("si,ij->sij", pa, I)
        H = R * R / (R + np.maximum(G[:, 0, 0], 0))
        Bn = B - rp.solve3(G + Pa + H[:, None, None] * eye0, (pa - pb) * B)
        mu = expit(np.einsum("si,si->s", x, Bn)); W = mu * (1 - mu)
        a = rp.solve3(G + Pa, x); q = np.einsum("si,si->s", x, a)
        v = np.clip(q - (pa * a * a).sum(axis=1), 0, CUT) if term else 0.0
        yeff = y - 0.5 * W * (1 - 2 * mu) * v
        Gn = G + W[:, None, None] * np.einsum("si,sj->sij", x, x)
        Bn = Bn + (yeff - mu)[:, None] * rp.solve3(Gn + Pa, x)
        G = np.where(act[:, None, None], Gn, G); B = np.where(act[:, None], Bn, B)
        if (t + 1) in cuts: out[:, cuts.index(t + 1)] = B
    return out, n0

def stream(n, seed, coef):
    rng = np.random.default_rng(seed); x0, x1 = cv.features(rng, n)
    p = expit(coef[0] + coef[1] * x0 + coef[2] * x1); y = (rng.random(n) < p).astype(float)
    return np.column_stack([np.ones(n), x0, x1]), y

def wheel(X, y, cuts):
    f = pl.DataFrame({"x0": X[:, 1], "x1": X[:, 2], "y": y})
    spec = rpl.spec.glm("m", targets=["y"], features=["x0", "x1"], family="binomial", half_life=float("inf"))
    return cv.fit(spec, f, cuts)

for label, coef, cuts in (("logistic (0.3, 1.0, -0.7)", np.array([0.3, 1.0, -0.7]), [2000, 8000, 32000]),
                          ("rare (-4, 1.0, -0.7)", np.array([-4.0, 1.0, -0.7]), [32000, 128000])):
    S = 50; data = [stream(cuts[-1], s, coef) for s in range(S)]
    orc = np.array([[sm.GLM(y[:c], X[:c], family=sm.families.Binomial()).fit(tol=1e-12, maxiter=200).params for c in cuts] for X, y in data])
    se = np.array([[sm.GLM(y[:c], X[:c], family=sm.families.Binomial()).fit().bse for c in cuts] for X, y in data])
    built = np.array([[wheel(X, y, cuts)[c] for c in cuts] for X, y in data])
    print(label)
    for term in (False, True):
        rep, n0 = run(data, cuts, term)
        if not term: print(f"  replica - wheel, by cut {[float('%.2e' % np.abs(rep[:, i] - built[:, i]).max()) for i in range(len(cuts))]}; commit rows {sorted(set(n0))} (a cut before a seed's commit row is not the replica's to give)")
        for ci, c in enumerate(cuts):
            D = rep[:, ci] - orc[:, ci]; g = np.sort(np.abs(D).max(axis=1)); gs = np.sort((np.abs(D) / se[:, ci]).max(axis=1))
            print(f"  {'term' if term else 'built'} n={c:6d} worst {g[-1]:.6g} p95 {g[47]:.6g} | in SEs worst {gs[-1]:.3f} p95 {gs[47]:.3f} | mean signed x n {np.round(D.mean(axis=0) * c, 2)}")
