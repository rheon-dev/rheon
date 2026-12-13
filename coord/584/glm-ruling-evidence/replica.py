"""numpy replica of glm's default path on the Poisson/log consistency stream, as the
branch has it at b6ebef9b4 (crates/rheon-core/src/glm.rs): adaptive refit (checks at
16, 32, 64, ... rows; commit rule primary / bulk_settled), then per row
learn_scales -> rescale (intercept held by R^2/(R+G00)) -> Fisher step with the exact
upward log-link step. Vectorized over seeds. `variant` selects the row score:

  "built"   s = y - mu                              (the branch)
  "so"      s = y - mu - (1/2) mu q                 (second-order term: q = x'(G_{t-1}+P)^{-1}x)
  "so_exp"  s = y - mu exp(q/2)                     (the same, the lognormal mean)
  "old"     the branch's recursion with the intercept also penalized by R in every solve
            (not the old code line for line: a stand-in for 'the old ridge on the intercept')

Not the Rust build's numbers; calibrated against them by e2_calibrate.py.
"""
import numpy as np

R = 1.0
CUT = 1.0 / 16.0


def features(rng, n):
    x0 = rng.standard_normal(n)
    x1 = 0.5 * x0 + np.sqrt(0.75) * rng.standard_normal(n)
    return x0, x1


def poisson_stream(n, seed, coef):
    rng = np.random.default_rng(seed)
    x0, x1 = features(rng, n)
    y = rng.poisson(np.exp(coef[0] + coef[1] * x0 + coef[2] * x1)).astype(float)
    X = np.column_stack([np.ones(n), x0, x1])
    return X, y


def pen_fit(X, y, pen, b0=None, passes=200):
    """Penalized Poisson IRLS to convergence, start (ln ybar, 0, ...)."""
    k = X.shape[1]
    b = np.zeros(k)
    b[0] = np.log(y.mean()) if b0 is None else b0
    P = np.diag(pen)
    for _ in range(passes):
        mu = np.exp(X @ b)
        g = X.T @ (y - mu) - pen * b
        H = (X * mu[:, None]).T @ X + P
        d = np.linalg.solve(H, g)
        # step halving on the penalized deviance
        def F(bb):
            e = X @ bb
            return -(y * e - np.exp(e)).sum() + 0.5 * (pen * bb * bb).sum()
        t, f0 = 1.0, F(b)
        while F(b + t * d) > f0 and t > 1e-12:
            t *= 0.5
        b = b + t * d
        if np.max(np.abs(d)) <= 4 * np.finfo(float).eps * (1 + np.max(np.abs(b))):
            break
    return b


def commit_state(X, y, pen0=0.0):
    """The adaptive refit's commit row and state (G, beta) for one stream."""
    n = 16
    k = X.shape[1]
    while True:
        Xb, yb = X[:n], y[:n]
        if yb.sum() > 0:
            msq = (Xb[:, 1:] ** 2).mean(axis=0)
            pen = np.concatenate([[pen0], R * msq])
            b = pen_fit(Xb, yb, pen)
            mu = np.exp(Xb @ b)
            G = (Xb * mu[:, None]).T @ Xb
            A = np.linalg.inv(G + np.diag(pen))
            share = max(pen[e] * A[e, e] for e in range(1, k))
            quad = np.einsum("ij,jk,ik->i", Xb, A, Xb)
            h = np.minimum(mu * quad, 1.0)
            edf = h.sum()
            hi = h > 0.5 * CUT
            determined = share <= CUT
            primary = determined and quad.max() <= CUT and h.max() <= CUT and n >= 16 * edf
            Gb = (Xb[~hi] * mu[~hi, None]).T @ Xb[~hi]
            try:
                Ab = np.linalg.inv(Gb + np.diag(pen))
                edf_alone = k - sum(pen[e] * Ab[e, e] for e in range(k))
            except np.linalg.LinAlgError:
                edf_alone = 0.0
            qb = quad[~hi].max() if (~hi).any() else 0.0
            bulk = (determined and qb <= CUT and 20 * hi.sum() <= n and n >= 16 * edf
                    and 2 * edf_alone >= edf)
            if primary or bulk:
                return n, G, b
        n *= 2
        if n > len(y):
            raise RuntimeError("no commit")


def solve3(A, b):
    return np.linalg.solve(A, b[..., None])[..., 0]


def run(streams, cuts, variant="built", kish=None):
    """streams: list of (X, y), equal lengths. Returns coef[seed, cut, k] and commit rows."""
    S = len(streams)
    n = len(streams[0][1])
    k = streams[0][0].shape[1]
    X = np.stack([s[0] for s in streams])  # S, n, k
    Y = np.stack([s[1] for s in streams])  # S, n
    pen0 = R if variant == "old" else 0.0
    n0 = np.zeros(S, dtype=int)
    G = np.zeros((S, k, k)); B = np.zeros((S, k))
    for i in range(S):
        n0[i], G[i], B[i] = commit_state(X[i], Y[i], pen0)
    csq = np.cumsum(X[:, :, 1:] ** 2, axis=1)  # running sums of squares
    out = np.zeros((S, len(cuts), k))
    eye0 = np.zeros((k, k)); eye0[0, 0] = 1.0
    nexact = 0
    for t in range(int(n0.min()), n):  # row index t (0-based) is row t+1
        act = t >= n0  # rows after the commit row
        if t in [c for c in cuts]:
            pass
        x = X[:, t]; y = Y[:, t]
        msq_b = csq[:, t - 1] / t
        msq_a = csq[:, t] / (t + 1)
        pen_b = np.concatenate([np.full((S, 1), pen0), R * msq_b], axis=1)
        pen_a = np.concatenate([np.full((S, 1), pen0), R * msq_a], axis=1)
        Pa = np.einsum("si,ij->sij", pen_a, np.eye(k))
        # rescale
        s = (pen_a - pen_b) * B
        H = R * R / (R + np.maximum(G[:, 0, 0], 0.0))
        if variant == "old":
            H = np.zeros(S)
        d = solve3(G + Pa + H[:, None, None] * eye0, s)
        Bn = B - d
        eta = np.einsum("si,si->s", x, Bn)
        mu = np.exp(eta)
        c = mu
        # q before the row, at the row's penalty
        Ax0 = solve3(G + Pa, x)
        q = np.einsum("si,si->s", x, Ax0)
        if variant == "so":
            f = 1.0 if kish is None else kish
            sc = y - mu - 0.5 * mu * q * f
        elif variant == "so_exp":
            sc = y - mu * np.exp(0.5 * q)
        else:
            sc = y - mu
        Gn = G + c[:, None, None] * np.einsum("si,sj->sij", x, x)
        Ax = solve3(Gn + Pa, x)
        qp = np.einsum("si,si->s", x, Ax)
        moved = sc * qp
        # the exact upward step (p = 1): root of d - q (y - exp(eta + d)) = 0 in (0, ln y - eta]
        up = (y > mu) & (moved > 0)
        delta = moved.copy()
        if up.any():
            qq = q[up]; ee = eta[up]; yy = y[up]
            # the correction rides the same direction: fold it into the proximal problem as a
            # shifted start (variants so/so_exp): d - q (y_eff - exp(eta + d)) = 0
            yeff = yy if variant in ("built", "old") else (sc[up] + mu[up])
            dd = np.minimum(np.log(yy) - ee, qq * (yeff - mu[up]))
            for _ in range(60):
                hval = dd - qq * (yeff - np.exp(ee + dd))
                dd = dd - hval / (1.0 + qq * np.exp(ee + dd))
            delta[up] = dd
            nexact += up.sum()
        Bn = Bn + delta[:, None] / qp[:, None] * Ax
        G = np.where(act[:, None, None], Gn, G)
        B = np.where(act[:, None], Bn, B)
        if (t + 1) in cuts:
            out[:, cuts.index(t + 1)] = B
    return out, n0
